mod codec;
mod debug_reader;
use crate::{
    Result, SoftBodyAsset3d, SoftBodyLod3d, finite,
    hair::RenderStrandBinding3d,
    require,
    skinning::ClothProxySkinning3d,
    state::{Frame, Pin, count_bits, is_bit_set},
};
use alloc::vec::Vec;
use baryx_3d::{BodyPose3d, DVec3, Quat, Vec3, WorldPos3};
use baryx_foundation::{hash::CanonicalHasher, math::flush_subnormal_f32};
use codec::max_wire_words;
const HEADER_WORDS: usize = 18;
const PARTICLE_STRIDE: usize = 12;
const SKINNED_STRIDE: usize = 9;

const FLAG_SLEEPING: u32 = 1 << 0;
const FLAG_SKINNED_INIT: u32 = 1 << 1;
const FLAG_SKINNED_HAS_PREV: u32 = 1 << 2;

const SEC_TEARS: u32 = 1 << 0;
const SEC_LOCAL_SPACE: u32 = 1 << 1;
const SEC_RODS: u32 = 1 << 2;
const SEC_LOCAL_COLLIDERS: u32 = 1 << 3;
const SEC_WIND_ZONES: u32 = 1 << 4;
const SEC_LOD: u32 = 1 << 5;
const SEC_PLASTICITY: u32 = 1 << 6;
const SEC_VERTEX_SPLIT: u32 = 1 << 7;
const SEC_ANIM_TARGETS: u32 = 1 << 8;
const SEC_FRAME_META: u32 = 1 << 9;
const ALL_SECTIONS: u32 = SEC_TEARS
    | SEC_LOCAL_SPACE
    | SEC_RODS
    | SEC_LOCAL_COLLIDERS
    | SEC_WIND_ZONES
    | SEC_LOD
    | SEC_PLASTICITY
    | SEC_VERTEX_SPLIT
    | SEC_ANIM_TARGETS
    | SEC_FRAME_META;

const LOCAL_SPACE_WORDS: usize = 33;
const LOD_WORDS: usize = 4;
const FRAME_META_WORDS: usize = 7; // initial_rot(4) + recenter_offset(3)
const SPARE_PARTICLE_STRIDE: usize = 15; // tag, body.idx, body.gen, x(3), vel(3), anchor(3), inv_mass, radius, parent

/// All readback paths borrow the same simulation frame, including split topology.
pub(crate) struct FrameView<'a, P> {
    pub asset: &'a SoftBodyAsset3d,
    pub frame: &'a Frame<P>,
}
impl<P> core::ops::Deref for FrameView<'_, P> {
    type Target = Frame<P>;
    fn deref(&self) -> &Frame<P> {
        self.frame
    }
}
impl<P: WorldPos3> FrameView<'_, P> {
    pub fn is_edge_torn(&self, i: usize) -> bool {
        i < self.active_edges && crate::tearing::is_dyn_edge_torn(self, i)
    }
    pub fn is_face_torn(&self, i: usize) -> bool {
        is_bit_set(&self.torn_faces, i)
    }
    pub fn torn_edge_count(&self) -> usize {
        count_bits(
            self.torn_edges
                .iter()
                .chain(&self.dyn_extra_torn_edges)
                .copied(),
        )
    }
    pub fn torn_face_count(&self) -> usize {
        count_bits(self.torn_faces.iter().copied())
    }
    pub fn lod_state(&self) -> SoftBodyLod3d {
        SoftBodyLod3d {
            blend: self.lod_blend,
            step_interval: self.lod_step_interval,
        }
    }
    pub fn reference_frame(&self) -> Option<BodyPose3d<P>> {
        self.local_frame_active
            .then_some(BodyPose3d::new(self.origin, self.ref_rot))
    }
    fn load_blended_local_x(&self, index: usize) -> Vec3 {
        let sim_x = self.x[index];
        let blend = self.lod_blend;
        if blend >= 1.0 {
            return sim_x;
        }
        let anim_x = self.load_anim_target(index);
        if blend <= 0.0 {
            anim_x
        } else {
            anim_x.lerp(sim_x, blend).flush_subnormal()
        }
    }

    fn load_anim_target(&self, i: usize) -> Vec3 {
        self.anim_target_local(self.asset, i)
    }
    fn load_oriented_x(&self, index: usize) -> Vec3 {
        let local = self.load_blended_local_x(index);
        if self.local_frame_active {
            self.ref_rot.rotate(local).flush_subnormal()
        } else {
            local
        }
    }

    fn load_face(&self, i: usize) -> [usize; 3] {
        if self.split_dirty {
            self.dyn_faces[i].map(|v| v as usize)
        } else {
            self.asset.faces[i]
        }
    }
    fn load_edge(&self, i: usize) -> [usize; 2] {
        if self.split_dirty {
            self.dyn_edges[i].map(|v| v as usize)
        } else {
            self.asset.distances[i].vertices
        }
    }
    fn load_bend(&self, i: usize) -> [usize; 4] {
        if self.split_dirty {
            self.dyn_bends[i].map(|v| v as usize)
        } else {
            self.asset.bends[i].vertices
        }
    }
    pub fn particle_position(&self, index: usize) -> P {
        let origin = self.origin;
        let x = self.load_oriented_x(index);
        origin.add_f32(x)
    }

    pub fn particle_velocity(&self, index: usize) -> Vec3 {
        let v = self.velocity[index];
        if self.local_frame_active {
            self.ref_rot.rotate(v).flush_subnormal()
        } else {
            v
        }
    }

    pub fn read_positions(&self, out: &mut [P]) -> Result<usize> {
        let count = self.active_particles;
        require(out.len() >= count)?;
        let origin = self.origin;
        for (i, dst) in out[..count].iter_mut().enumerate() {
            let x = self.load_oriented_x(i);
            *dst = origin.add_f32(x);
        }
        Ok(count)
    }

    pub fn read_local_positions(&self, out: &mut [Vec3]) -> Result<usize> {
        let count = self.active_particles;
        require(out.len() >= count)?;
        for (i, dst) in out[..count].iter_mut().enumerate() {
            *dst = self.load_blended_local_x(i);
        }
        Ok(count)
    }

    pub fn read_velocities(&self, out: &mut [Vec3]) -> Result<usize> {
        let count = self.active_particles;
        require(out.len() >= count)?;
        let local_active = self.local_frame_active;
        let q = self.ref_rot;
        for (i, dst) in out[..count].iter_mut().enumerate() {
            let v = self.velocity[i];
            *dst = if local_active {
                q.rotate(v).flush_subnormal()
            } else {
                v
            };
        }
        Ok(count)
    }

    pub fn read_positions_relative_to(&self, origin: P, out: &mut [Vec3]) -> Result<usize> {
        self.relative(origin, out)
    }

    // Positions, tear flags and split indices must come from the same publication.
    pub fn read_render_snapshot(
        &self,
        origin: P,
        out: &mut [Vec3],
        faces: &mut [[usize; 3]],
    ) -> Result<usize> {
        require(faces.len() == self.asset.faces.len())?;
        let count = self.relative(origin, out)?;
        for (i, face) in faces.iter_mut().enumerate() {
            *face = if self.is_face_torn(i) {
                [usize::MAX; 3]
            } else {
                self.load_face(i)
            };
        }
        Ok(count)
    }

    fn relative(&self, origin: P, out: &mut [Vec3]) -> Result<usize> {
        let count = self.active_particles;
        require(out.len() >= count)?;
        let frame_origin = self.origin;
        let shift = frame_origin.to_dvec3() - origin.to_dvec3();
        finite(shift.is_finite())?;
        for i in 0..count {
            let x = self.load_oriented_x(i);
            let rel = DVec3::new(
                shift.x + f64::from(x.x),
                shift.y + f64::from(x.y),
                shift.z + f64::from(x.z),
            )
            .sub_to_f32(DVec3::ZERO);
            finite(rel.is_finite())?;
        }
        for (i, dst) in out[..count].iter_mut().enumerate() {
            let x = self.load_oriented_x(i);
            *dst = DVec3::new(
                shift.x + f64::from(x.x),
                shift.y + f64::from(x.y),
                shift.z + f64::from(x.z),
            )
            .sub_to_f32(DVec3::ZERO);
        }
        Ok(count)
    }

    fn blended_rod(&self, i: usize, local: bool) -> Quat {
        let q = self.rod_rotations[i];
        let blend = self.lod_blend;
        if blend >= 1.0 {
            return q;
        }
        let bishop = self.asset.rods[i].bishop;
        let rest = if local {
            bishop
        } else {
            (self.initial_rot * bishop).normalize()
        };
        let rest = if self.anim_targets_active {
            let [a, b] = self.asset.rods[i].vertices;
            let tangent = (self.load_anim_target(b) - self.load_anim_target(a)).normalize_or_zero();
            if tangent == Vec3::ZERO {
                rest
            } else {
                crate::hair::parallel_transport_bishop(rest, tangent)
            }
        } else {
            rest
        };
        rest.slerp(q, blend)
    }

    pub fn read_rod_rotations(&self, out: &mut [Quat]) -> Result<usize> {
        let count = self.asset.rods.len();
        require(out.len() >= count)?;
        if count == 0 {
            return Ok(0);
        }
        let local_active = self.local_frame_active;
        let ref_q = self.ref_rot;
        for (i, dst) in out[..count].iter_mut().enumerate() {
            let q = self.blended_rod(i, local_active);
            *dst = if local_active {
                (ref_q * q).normalize()
            } else {
                q
            };
        }
        Ok(count)
    }

    pub fn interpolate_render_strands(
        &self,
        binding: &RenderStrandBinding3d,
        out: &mut [P],
    ) -> Result<usize> {
        let count = binding.render_vertex_count();
        require(out.len() >= count)?;
        let origin = self.origin;
        let local_active = self.local_frame_active;
        let ref_q = self.ref_rot;
        let initial_rot = self.initial_rot;
        let has_rods = !self.asset.rods.is_empty();
        let guide_n = self.active_particles;

        for (out_p, row) in out[..count].iter_mut().zip(&binding.influences) {
            let mut accum = Vec3::ZERO;
            for inf in row {
                if inf.weight <= 0.0 || inf.guide_vertex == u32::MAX {
                    continue;
                }
                let gv = inf.guide_vertex as usize;
                require(gv < guide_n)?;
                let gpos = self.load_blended_local_x(gv);
                let grot = if has_rods && (inf.guide_rod as usize) < self.asset.rods.len() {
                    self.blended_rod(inf.guide_rod as usize, local_active)
                } else if local_active {
                    Quat::IDENTITY
                } else {
                    initial_rot
                };
                accum += (gpos + grot.rotate(inf.local_offset)) * inf.weight;
            }
            let oriented = if local_active {
                ref_q.rotate(accum).flush_subnormal()
            } else {
                accum.flush_subnormal()
            };
            *out_p = origin.add_f32(oriented);
        }
        Ok(count)
    }

    pub fn evaluate_render_positions(
        &self,
        skinning: &ClothProxySkinning3d,
        out: &mut [P],
    ) -> Result<usize> {
        let count = skinning.render_vertex_count();
        require(out.len() >= count)?;
        let face_count = self.asset.faces.len();
        let origin = self.origin;
        for (out_p, b) in out[..count].iter_mut().zip(&skinning.bindings) {
            let fi = b.face_index as usize;
            require(fi < face_count)?;
            let [i0, i1, i2] = self.load_face(fi);
            let p0 = self.load_oriented_x(i0);
            let p1 = self.load_oriented_x(i1);
            let p2 = self.load_oriented_x(i2);
            let base = p0 * b.barycentric[0] + p1 * b.barycentric[1] + p2 * b.barycentric[2];
            let pos = if b.normal_offset != 0.0 {
                let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
                (base + n * b.normal_offset).flush_subnormal()
            } else {
                base.flush_subnormal()
            };
            *out_p = origin.add_f32(pos);
        }
        Ok(count)
    }

    pub fn edge_rest_length(&self, i: usize) -> Result<f32> {
        require(i < self.active_edges)?;
        Ok(if i >= self.base_edges {
            self.dyn_edge_rest[i]
        } else {
            self.plastic_edge_rest
                .get(i)
                .copied()
                .unwrap_or(self.asset.distances[i].rest_length)
        })
    }
    pub fn bend_rest_angle(&self, i: usize) -> Result<f32> {
        require(i < self.asset.bends.len())?;
        Ok(self
            .plastic_bend_rest
            .get(i)
            .copied()
            .unwrap_or(self.asset.bends[i].rest_angle))
    }
    pub fn total_mass(&self) -> f32 {
        let mut sum = 0.0_f64;
        for i in 0..self.active_particles {
            let w = self.effective_inv_mass(self.asset, i);
            if w > 0. {
                sum += 1.0 / f64::from(w);
            }
        }
        sum as f32
    }
    pub fn read_active_faces(&self, out: &mut [[usize; 3]]) -> Result<usize> {
        let count = self.asset.faces.len();
        require(out.len() >= count)?;
        for (fi, dst) in out[..count].iter_mut().enumerate() {
            *dst = self.load_face(fi);
        }
        Ok(count)
    }

    pub fn min_neo_hookean_det_f(&self) -> Option<f32> {
        if self.asset.neo_hookean_tets.is_empty() {
            return None;
        }
        let mut min_det = f32::INFINITY;
        for tet in &self.asset.neo_hookean_tets {
            let p = tet.vertices.map(|i| self.load_blended_local_x(i));
            let ds = baryx_foundation::math::Mat3 {
                x_axis: p[1] - p[0],
                y_axis: p[2] - p[0],
                z_axis: p[3] - p[0],
            };
            let inv_dm = tet.inv_rest_matrix;
            let f0 = ds.mul_vec3(inv_dm.x_axis);
            let f1 = ds.mul_vec3(inv_dm.y_axis);
            let f2 = ds.mul_vec3(inv_dm.z_axis);
            let det = f0.cross(f1).dot(f2);
            if det < min_det {
                min_det = det;
            }
        }
        Some(min_det)
    }
}

impl<P: WorldPos3> Frame<P> {
    pub(crate) fn rebase(&mut self, delta: DVec3) -> Result {
        finite(delta.is_finite())?;
        let f = self;
        let shift = |pos: P| {
            let p = pos.to_dvec3();
            P::from_dvec3(DVec3::new(p.x - delta.x, p.y - delta.y, p.z - delta.z))
        };
        f.origin = shift(f.origin);
        if f.local_frame_active {
            f.ref_pos = shift(f.ref_pos);
            f.prev_ref_pos = shift(f.prev_ref_pos);
        }
        for z in &mut f.wind_zones[..f.wind_zone_count] {
            z.shift_origin(delta)?;
        }
        f.validate()
    }
    pub(crate) fn capture(&self, asset: &SoftBodyAsset3d, config: &[u8; 32], out: &mut Vec<u8>) {
        // Include the optional manual-pin mask and its trailing presence byte.
        out.reserve(33 + 4 * (max_wire_words(asset, self) + asset.particle_count().div_ceil(32)));
        out.extend_from_slice(config);
        self.encode_canonical(asset, self.section_mask(asset), &mut [0; 9], |w| {
            out.extend_from_slice(&w.to_le_bytes())
        });
    }
    pub(crate) fn hash(&self, asset: &SoftBodyAsset3d, config: &[u8; 32], h: &mut CanonicalHasher) {
        for w in config.as_chunks::<4>().0 {
            h.push_u32(u32::from_le_bytes(*w));
        }
        self.encode_canonical(asset, self.section_mask(asset), &mut [0; 9], |w| {
            h.push_u32(w)
        });
    }
    pub(crate) fn decode_checked(
        &mut self,
        asset: &SoftBodyAsset3d,
        config: &[u8; 32],
        bytes: &[u8],
    ) -> Result {
        if bytes.len() < 32 || !(bytes.len() - 32).is_multiple_of(4) {
            return Err(baryx_3d::PhysicsError::InvalidParameter);
        }
        require(bytes.starts_with(config))?;
        let word_count = (bytes.len() - 32) / 4;
        require(word_count > 0 && word_count <= max_wire_words(asset, self))?;

        let mut words = bytes[32..]
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes);

        self.decode_canonical(asset, word_count, words.clone())?;
        self.validate()?;

        if !self.split_dirty {
            // When vertex-split has not rewritten faces/bends, tear dependencies remain exact;
            // unconditionally rebuild from torn_edges to reject forged torn faces/bends even when
            // torn_edges is all zeros.
            let f = &mut *self;
            f.torn_faces.fill(0);
            f.torn_bends.fill(0);
            for (i, &word) in f.torn_edges.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    let edge = i * 32 + bits.trailing_zeros() as usize;
                    asset
                        .tears
                        .mark_dependents(edge, &mut f.torn_faces, &mut f.torn_bends);
                    bits &= bits - 1;
                }
            }
        }

        // Reject noncanonical tags, unused payload bits, forged masks, and narrowing overflow.
        let mask = self.section_mask(asset);
        let mut dummy_offsets = [0u32; 9];
        let mut valid = true;
        self.encode_canonical(asset, mask, &mut dummy_offsets, |w| {
            valid &= words.next() == Some(w);
        });
        require(valid && words.next().is_none())?;
        Ok(())
    }
}
fn xyz(p: Vec3) -> [u32; 3] {
    [p.x, p.y, p.z].map(|v| flush_subnormal_f32(v).to_bits())
}

fn xyzw(q: Quat) -> [u32; 4] {
    [q.x, q.y, q.z, q.w].map(|v| flush_subnormal_f32(v).to_bits())
}
