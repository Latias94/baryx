use crate::{
    Result, SoftBodyAsset3d, SoftBodyLod3d, SoftBodyRayHit3d, finite,
    hair::RenderStrandBinding3d,
    require,
    skinning::ClothProxySkinning3d,
    state::{Frame, count_bits, is_bit_set},
};
use baryx_3d::{Aabb3, BodyPose3d, DVec3, Quat, Vec3, WorldPos3};
use baryx_foundation::math::{abs_f64, clamp_f64, flush_subnormal_f32, min_f64, sqrt_f64};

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
    pub(crate) fn load_blended_local_x(&self, index: usize) -> Vec3 {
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

    pub(crate) fn load_anim_target(&self, i: usize) -> Vec3 {
        self.anim_target_local(self.asset, i)
    }
    pub(crate) fn load_oriented_x(&self, index: usize) -> Vec3 {
        let local = self.load_blended_local_x(index);
        if self.local_frame_active {
            self.ref_rot.rotate(local).flush_subnormal()
        } else {
            local
        }
    }

    pub(crate) fn load_face(&self, i: usize) -> [usize; 3] {
        if self.split_dirty {
            self.dyn_faces[i].map(|v| v as usize)
        } else {
            self.asset.faces[i]
        }
    }
    pub(crate) fn load_edge(&self, i: usize) -> [usize; 2] {
        if self.split_dirty {
            self.dyn_edges[i].map(|v| v as usize)
        } else {
            self.asset.distances[i].vertices
        }
    }
    pub(crate) fn load_bend(&self, i: usize) -> [usize; 4] {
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

    fn read_particles<T>(&self, out: &mut [T], value: impl Fn(usize) -> T) -> Result<usize> {
        let count = self.active_particles;
        require(out.len() >= count)?;
        for (i, dst) in out[..count].iter_mut().enumerate() {
            *dst = value(i);
        }
        Ok(count)
    }

    pub fn read_positions(&self, out: &mut [P]) -> Result<usize> {
        self.read_particles(out, |i| self.particle_position(i))
    }

    pub fn read_local_positions(&self, out: &mut [Vec3]) -> Result<usize> {
        self.read_particles(out, |i| self.load_blended_local_x(i))
    }

    pub fn read_velocities(&self, out: &mut [Vec3]) -> Result<usize> {
        self.read_particles(out, |i| self.particle_velocity(i))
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
        let shift = self.origin.to_dvec3() - origin.to_dvec3();
        finite(shift.is_finite())?;
        let relative = |i| (shift + DVec3::from(self.load_oriented_x(i))).sub_to_f32(DVec3::ZERO);
        // Preserve the caller's output on narrowing overflow.
        finite((0..count).all(|i| relative(i).is_finite()))?;
        self.read_particles(out, relative)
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

    pub fn world_aabb(&self, radii: &[f32], margin: f32) -> Aabb3 {
        let origin = self.origin;
        let count = self.active_particles;
        let first_x = self.load_oriented_x(0);
        let mut lo = first_x;
        let mut hi = first_x;
        for i in 0..count {
            let x = self.load_oriented_x(i);
            let r = if let Some(&rad) = radii.get(i) {
                rad
            } else {
                self.dyn_radii[i]
            };
            let pad = Vec3::splat(r + margin);
            lo = lo.min(x - pad);
            hi = hi.max(x + pad);
        }
        origin.conservative_world_aabb(Aabb3::new(lo, hi))
    }

    /// Zero-allocation double-precision Moller-Trumbore raycast against surface triangles.
    pub fn cast_ray(
        &self,
        faces: &[[usize; 3]],
        ray_origin: P,
        dir: Vec3,
        max_t: f32,
    ) -> Result<Option<SoftBodyRayHit3d<P>>> {
        finite(ray_origin.to_dvec3().is_finite() && dir.is_finite() && max_t.is_finite())?;
        require(dir != Vec3::ZERO && max_t >= 0.0)?;
        if faces.is_empty() {
            return Ok(None);
        }
        let count = self.active_particles;
        if count == 0 {
            return Ok(None);
        }
        let frame_origin = self.origin;
        let o = ray_origin.to_dvec3() - frame_origin.to_dvec3();
        let d = DVec3::from(dir);
        let mut best_t = f64::from(max_t);

        // Coarse local AABB slab reject before scanning triangles.
        let mut lo = self.load_oriented_x(0);
        let mut hi = lo;
        for i in 1..count {
            let p = self.load_oriented_x(i);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        if !ray_aabb_intersects(o, d, best_t, lo, hi) {
            return Ok(None);
        }

        let mut best: Option<(f64, usize, [f32; 3], Vec3, bool)> = None;
        for face_index in 0..faces.len() {
            if self.is_face_torn(face_index) {
                continue;
            }
            let [a, b, c] = self
                .load_face(face_index)
                .map(|i| DVec3::from(self.load_oriented_x(i)));
            let e1 = b - a;
            let e2 = c - a;
            let pvec = d.cross(e2);
            let det = e1.dot(pvec);
            if abs_f64(det) < 1e-18 {
                continue;
            }
            let inv_det = 1.0 / det;
            let tvec = o - a;
            let u = tvec.dot(pvec) * inv_det;
            if !(-1e-9..=1.0 + 1e-9).contains(&u) {
                continue;
            }
            let qvec = tvec.cross(e1);
            let v = d.dot(qvec) * inv_det;
            if v < -1e-9 || u + v > 1.0 + 1e-9 {
                continue;
            }
            let t = e2.dot(qvec) * inv_det;
            if t < 0.0 || t > best_t || !t.is_finite() {
                continue;
            }
            if best.is_some_and(|(bt, bi, _, _, _)| t > bt || (t == bt && face_index >= bi)) {
                continue;
            }
            let raw_n = e1.cross(e2);
            let n_len = sqrt_f64(raw_n.dot(raw_n));
            if n_len < 1e-18 {
                continue;
            }
            let inv_n = 1.0 / n_len;
            let back_face = det < 0.0;
            let sign = if back_face { -1.0 } else { 1.0 };
            let normal = Vec3::new(
                (raw_n.x * inv_n * sign) as f32,
                (raw_n.y * inv_n * sign) as f32,
                (raw_n.z * inv_n * sign) as f32,
            )
            .flush_subnormal();
            let bu = clamp_f64(u, 0.0, 1.0);
            let bv = clamp_f64(v, 0.0, 1.0 - bu);
            let bw = 1.0 - bu - bv;
            best_t = t;
            best = Some((
                t,
                face_index,
                [bw as f32, bu as f32, bv as f32],
                normal,
                back_face,
            ));
        }

        Ok(best.map(|(t, face_index, barycentric, normal, back_face)| {
            let local_hit = DVec3::new(o.x + d.x * t, o.y + d.y * t, o.z + d.z * t);
            let world_hit = P::from_dvec3(frame_origin.to_dvec3() + local_hit);
            SoftBodyRayHit3d {
                t: flush_subnormal_f32(t as f32),
                point: world_hit,
                normal,
                face_index,
                barycentric,
                back_face,
            }
        }))
    }
}

fn ray_aabb_intersects(o: DVec3, d: DVec3, max_t: f64, lo: Vec3, hi: Vec3) -> bool {
    let mut tmin = 0.0_f64;
    let mut tmax = max_t;
    for (oc, dc, minc, maxc) in [
        (o.x, d.x, f64::from(lo.x) - 1e-5, f64::from(hi.x) + 1e-5),
        (o.y, d.y, f64::from(lo.y) - 1e-5, f64::from(hi.y) + 1e-5),
        (o.z, d.z, f64::from(lo.z) - 1e-5, f64::from(hi.z) + 1e-5),
    ] {
        if dc == 0.0 {
            if oc < minc || oc > maxc {
                return false;
            }
        } else {
            let inv = 1.0 / dc;
            let (t0, t1) = if inv >= 0.0 {
                ((minc - oc) * inv, (maxc - oc) * inv)
            } else {
                ((maxc - oc) * inv, (minc - oc) * inv)
            };
            if t0 > tmin {
                tmin = t0;
            }
            tmax = min_f64(tmax, t1);
            if tmin > tmax {
                return false;
            }
        }
    }
    true
}
