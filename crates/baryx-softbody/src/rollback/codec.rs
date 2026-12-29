use super::{
    ALL_SECTIONS, FLAG_SKINNED_HAS_PREV, FLAG_SKINNED_INIT, FLAG_SLEEPING, FRAME_META_WORDS,
    HEADER_WORDS, LOCAL_SPACE_WORDS, LOD_WORDS, PARTICLE_STRIDE, SEC_ANIM_TARGETS, SEC_FRAME_META,
    SEC_LOCAL_COLLIDERS, SEC_LOCAL_SPACE, SEC_LOD, SEC_MANUAL_PINS, SEC_PLASTICITY, SEC_RODS,
    SEC_TEARS, SEC_VERTEX_SPLIT, SEC_WIND_ZONES, SKINNED_STRIDE, SPARE_PARTICLE_STRIDE, xyz, xyzw,
};
use crate::{
    LocalSpaceConfig3d, Result, SoftBodyAsset3d, WindZone3d,
    local_collider::LocalColliderState,
    require,
    state::{Frame, Pin, is_bit_set},
};
use baryx_3d::{BodyId, DVec3, Quat, Vec3, WorldPos3};
use baryx_foundation::math::{canonicalize_zero_f64, flush_subnormal_f32};

pub(super) fn max_wire_words<P>(a: &SoftBodyAsset3d, f: &Frame<P>) -> usize {
    let base_words =
        HEADER_WORDS + f.base_particles * PARTICLE_STRIDE + f.skinned_curr.len() * SKINNED_STRIDE;
    let mask_word = 1;
    let tear_words = f.torn_edges.len() + f.torn_bends.len() + f.torn_faces.len();
    let sec_local = LOCAL_SPACE_WORDS;
    let sec_rods = a.rods.len() * 7; // quat(4) + ang_vel(3)
    let sec_colliders = 1 + f.max_local_colliders * LocalColliderState::WORDS_PER_ENTRY;
    let sec_wind = 2 + f.max_wind_zones * WindZone3d::WORDS_PER_ENTRY;
    let sec_lod = LOD_WORDS;
    let sec_plast = 2 + f.plastic_edge_rest.len() + f.plastic_bend_rest.len();
    let sec_split = if f.split_capacity > 0 {
        2 + f.split_capacity * SPARE_PARTICLE_STRIDE
            + f.base_particles
            + f.dyn_faces.len() * 3
            + f.dyn_edges.len() * 2
            + f.extra_edge_capacity * 2
            + f.dyn_extra_torn_edges.len()
            + f.dyn_bends.len() * 4
            + f.split_edge_marks.len()
    } else {
        0
    };
    let sec_anim = 1 + f.base_particles * 6;
    let sec_meta = FRAME_META_WORDS;
    base_words
        + f.manual_pins.len()
        + mask_word
        + tear_words
        + sec_local
        + sec_rods
        + sec_colliders
        + sec_wind
        + sec_lod
        + sec_plast
        + sec_split
        + sec_anim
        + sec_meta
}

struct WordEmitter<F> {
    pos: u32,
    emit: F,
}

impl<F: FnMut(u32)> WordEmitter<F> {
    #[inline]
    fn push(&mut self, w: u32) {
        (self.emit)(w);
        self.pos += 1;
    }

    #[inline]
    fn push_slice(&mut self, slice: impl IntoIterator<Item = u32>) {
        for w in slice {
            self.push(w);
        }
    }

    fn push_dvec3<P: WorldPos3>(&mut self, pos: P) {
        let p = pos.to_dvec3();
        for v in [p.x, p.y, p.z] {
            let bits = canonicalize_zero_f64(v).to_bits();
            self.push(bits as u32);
            self.push((bits >> 32) as u32);
        }
    }
}

struct WordReader<I> {
    remaining: usize,
    iter: I,
}

impl<I: Iterator<Item = u32>> WordReader<I> {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.remaining = self.remaining.saturating_sub(1);
        self.iter.next().unwrap_or_default()
    }

    #[inline]
    fn next_dvec3<P: WorldPos3>(&mut self) -> P {
        let mut wide = || {
            let lo = u64::from(self.next_u32());
            let hi = u64::from(self.next_u32());
            f64::from_bits(lo | (hi << 32))
        };
        P::from_dvec3(DVec3::new(wide(), wide(), wide()))
    }

    #[inline]
    fn next_vec3(&mut self) -> Vec3 {
        Vec3::new(
            f32::from_bits(self.next_u32()),
            f32::from_bits(self.next_u32()),
            f32::from_bits(self.next_u32()),
        )
    }

    #[inline]
    fn next_quat(&mut self) -> Quat {
        Quat::from_xyzw(
            f32::from_bits(self.next_u32()),
            f32::from_bits(self.next_u32()),
            f32::from_bits(self.next_u32()),
            f32::from_bits(self.next_u32()),
        )
    }
}

impl<P: WorldPos3> Frame<P> {
    pub(crate) fn section_mask(&self, a: &SoftBodyAsset3d) -> u32 {
        let mut mask = 0u32;
        if self.manual_pins.iter().any(|&word| word != 0) {
            mask |= SEC_MANUAL_PINS;
        }
        if self.has_any_tears() {
            mask |= SEC_TEARS;
        }
        if self.local_frame_active || self.local_space != self.default_local_space {
            mask |= SEC_LOCAL_SPACE;
        }
        if !self.rod_rotations.is_empty() {
            mask |= SEC_RODS;
        }
        if self.local_collider_count > 0 {
            mask |= SEC_LOCAL_COLLIDERS;
        }
        if self.wind_zone_count > 0 || self.wind_time != 0.0 {
            mask |= SEC_WIND_ZONES;
        }
        if self.lod_blend != 1.0
            || self.lod_step_interval != 1
            || self.lod_tick_accum != 0
            || self.lod_dt_accum != 0.0
        {
            mask |= SEC_LOD;
        }
        if self.has_plasticity_delta(a) {
            mask |= SEC_PLASTICITY;
        }
        if self.split_dirty {
            mask |= SEC_VERTEX_SPLIT;
        }
        if self.anim_targets_active {
            mask |= SEC_ANIM_TARGETS;
        }
        if xyzw(self.initial_rot) != xyzw(Quat::IDENTITY) || xyz(self.recenter_offset) != [0; 3] {
            mask |= SEC_FRAME_META;
        }
        mask
    }

    fn has_any_tears(&self) -> bool {
        self.torn_edges
            .iter()
            .chain(&self.torn_bends)
            .chain(&self.torn_faces)
            .any(|&w| w != 0)
    }

    pub(super) fn encode_canonical(
        &self,
        _a: &SoftBodyAsset3d,
        section_mask: u32,
        offsets: &mut [u32; 9],
        emit_raw: impl FnMut(u32),
    ) {
        let mut out = WordEmitter {
            pos: 0,
            emit: emit_raw,
        };

        out.push_dvec3(self.origin);
        let tick = self.tick.unwrap_or_default();
        out.push(self.tick.is_some() as u32);
        out.push(tick as u32);
        out.push((tick >> 32) as u32);
        out.push_slice(xyz(self.wind));
        out.push_slice(xyz(self.last_gravity));
        out.push(flush_subnormal_f32(self.sleep_timer).to_bits());
        out.push(flush_subnormal_f32(self.skinned_scale).to_bits());
        let mut flags = 0u32;
        if self.sleeping {
            flags |= FLAG_SLEEPING;
        }
        if self.skinned_initialized {
            flags |= FLAG_SKINNED_INIT;
        }
        if self.skinned_has_prev {
            flags |= FLAG_SKINNED_HAS_PREV;
        }
        out.push(flags);

        for i in 0..self.base_particles {
            let (tag, body, anchor) = match self.pins[i] {
                Pin::Free => (0, BodyId::NULL, Vec3::ZERO),
                Pin::Fixed(p) => (1, BodyId::NULL, p),
                Pin::Body(id, p) => (2, id, p),
            };
            out.push(tag);
            out.push(body.index);
            out.push(body.generation);
            for v in [self.x[i], self.velocity[i], anchor] {
                out.push_slice(xyz(v));
            }
        }
        for k in 0..self.skinned_curr.len() {
            for v in [
                self.skinned_curr[k],
                self.skinned_prev[k],
                self.skinned_normals[k],
            ] {
                out.push_slice(xyz(v));
            }
        }

        out.push(section_mask);

        if (section_mask & SEC_TEARS) != 0 {
            for mask in [&self.torn_edges, &self.torn_bends, &self.torn_faces] {
                out.push_slice(mask.iter().copied());
            }
        }

        if (section_mask & SEC_LOCAL_SPACE) != 0 {
            offsets[0] = out.pos;
            out.push((self.local_frame_active as u32) | ((self.ref_has_delta as u32) << 1));
            for v in [
                self.local_space.linear_inertia_scale,
                self.local_space.angular_inertia_scale,
                self.local_space.max_frame_linear_velocity,
                self.local_space.max_frame_angular_velocity,
                self.local_space.induced_wind_scale,
                self.ref_step_dt,
            ] {
                out.push(flush_subnormal_f32(v).to_bits());
            }
            out.push_dvec3(self.ref_pos);
            out.push_slice(xyzw(self.ref_rot));
            out.push_dvec3(self.prev_ref_pos);
            out.push_slice(xyzw(self.prev_ref_rot));
            out.push_slice(xyz(self.ref_lin_vel));
            out.push_slice(xyz(self.ref_ang_vel));
        }

        if (section_mask & SEC_RODS) != 0 {
            offsets[1] = out.pos;
            for r in 0..self.rod_rotations.len() {
                out.push_slice(xyzw(self.rod_rotations[r]));
                out.push_slice(xyz(self.rod_ang_vel[r]));
            }
        }

        if (section_mask & SEC_LOCAL_COLLIDERS) != 0 {
            offsets[2] = out.pos;
            out.push(self.local_collider_count as u32);
            for c in &self.local_colliders[..self.local_collider_count] {
                c.encode(|w| out.push(w));
            }
        }

        if (section_mask & SEC_WIND_ZONES) != 0 {
            offsets[3] = out.pos;
            out.push(self.wind_zone_count as u32);
            out.push(flush_subnormal_f32(self.wind_time).to_bits());
            for z in &self.wind_zones[..self.wind_zone_count] {
                z.encode(|w| out.push(w));
            }
        }

        if (section_mask & SEC_LOD) != 0 {
            offsets[4] = out.pos;
            out.push(flush_subnormal_f32(self.lod_blend).to_bits());
            out.push(self.lod_step_interval);
            out.push(self.lod_tick_accum);
            out.push(flush_subnormal_f32(self.lod_dt_accum).to_bits());
        }

        if (section_mask & SEC_PLASTICITY) != 0 {
            offsets[5] = out.pos;
            out.push(self.plastic_edge_rest.len() as u32);
            out.push(self.plastic_bend_rest.len() as u32);
            for &r in &self.plastic_edge_rest {
                out.push(flush_subnormal_f32(r).to_bits());
            }
            for &r in &self.plastic_bend_rest {
                out.push(flush_subnormal_f32(r).to_bits());
            }
        }

        if (section_mask & SEC_VERTEX_SPLIT) != 0 {
            offsets[6] = out.pos;
            out.push(self.active_particles as u32);
            out.push(self.active_edges as u32);
            for i in self.base_particles..self.active_particles {
                let (tag, body, anchor) = match self.pins[i] {
                    Pin::Free => (0, BodyId::NULL, Vec3::ZERO),
                    Pin::Fixed(p) => (1, BodyId::NULL, p),
                    Pin::Body(id, p) => (2, id, p),
                };
                out.push(tag);
                out.push(body.index);
                out.push(body.generation);
                for v in [self.x[i], self.velocity[i], anchor] {
                    out.push_slice(xyz(v));
                }
                out.push(flush_subnormal_f32(self.dyn_inv_mass[i]).to_bits());
                out.push(flush_subnormal_f32(self.dyn_radii[i]).to_bits());
                out.push(self.split_parent[i - self.base_particles]);
            }
            for &w in &self.dyn_inv_mass[..self.base_particles] {
                out.push(flush_subnormal_f32(w).to_bits());
            }
            for &[f0, f1, f2] in &self.dyn_faces {
                out.push(f0);
                out.push(f1);
                out.push(f2);
            }
            for &[e0, e1] in &self.dyn_edges[..self.active_edges] {
                out.push(e0);
                out.push(e1);
            }
            for i in self.base_edges..self.active_edges {
                out.push(flush_subnormal_f32(self.dyn_edge_rest[i]).to_bits());
                out.push(flush_subnormal_f32(self.dyn_edge_comp[i]).to_bits());
            }
            for &w in &self.dyn_extra_torn_edges {
                out.push(w);
            }
            for &b in &self.dyn_bends {
                out.push_slice(b);
            }
            for &w in &self.split_edge_marks {
                out.push(w);
            }
        }

        if (section_mask & SEC_ANIM_TARGETS) != 0 {
            offsets[7] = out.pos;
            out.push(self.anim_targets_has_prev as u32 | ((self.skeleton_bound as u32) << 1));
            for &p in &self.anim_targets_curr {
                out.push_slice(xyz(p));
            }
            for &p in &self.anim_targets_prev {
                out.push_slice(xyz(p));
            }
        }

        if (section_mask & SEC_FRAME_META) != 0 {
            offsets[8] = out.pos;
            out.push_slice(xyzw(self.initial_rot));
            out.push_slice(xyz(self.recenter_offset));
        }
        if section_mask & SEC_MANUAL_PINS != 0 {
            for &word in &self.manual_pins {
                out.push(word);
            }
        }
    }

    pub(super) fn decode_canonical(
        &mut self,
        a: &SoftBodyAsset3d,
        total_words: usize,
        words: impl Iterator<Item = u32>,
    ) -> Result {
        let base_words = HEADER_WORDS
            + self.base_particles * PARTICLE_STRIDE
            + self.skinned_curr.len() * SKINNED_STRIDE;
        require(total_words > base_words)?;
        let mut rd = WordReader {
            remaining: total_words,
            iter: words,
        };

        self.origin = rd.next_dvec3();
        let present = rd.next_u32();
        let tick = u64::from(rd.next_u32()) | (u64::from(rd.next_u32()) << 32);
        self.tick = (present == 1).then_some(tick);
        self.wind = rd.next_vec3();
        self.last_gravity = rd.next_vec3();
        self.sleep_timer = f32::from_bits(rd.next_u32());
        self.skinned_scale = f32::from_bits(rd.next_u32());
        let flags = rd.next_u32();
        self.sleeping = (flags & FLAG_SLEEPING) != 0;
        self.skinned_initialized = (flags & FLAG_SKINNED_INIT) != 0;
        self.skinned_has_prev = (flags & FLAG_SKINNED_HAS_PREV) != 0;

        for i in 0..self.base_particles {
            let tag = rd.next_u32();
            let id = BodyId::from_raw(rd.next_u32(), rd.next_u32());
            self.x[i] = rd.next_vec3();
            self.velocity[i] = rd.next_vec3();
            let anchor = rd.next_vec3();
            self.pins[i] = match tag {
                1 => Pin::Fixed(anchor),
                2 if !id.is_null() => Pin::Body(id, anchor),
                _ => Pin::Free,
            };
        }
        for k in 0..self.skinned_curr.len() {
            self.skinned_curr[k] = rd.next_vec3();
            self.skinned_prev[k] = rd.next_vec3();
            self.skinned_normals[k] = rd.next_vec3();
        }

        self.reset_optional_sections(a);
        let section_mask = rd.next_u32();
        require((section_mask & !ALL_SECTIONS) == 0)?;

        if (section_mask & SEC_TEARS) != 0 {
            let tear_words = self.torn_edges.len() + self.torn_bends.len() + self.torn_faces.len();
            require(tear_words > 0 && rd.remaining >= tear_words)?;
            for mask in [
                &mut self.torn_edges,
                &mut self.torn_bends,
                &mut self.torn_faces,
            ] {
                for dst in mask {
                    *dst = rd.next_u32();
                }
            }
        }

        if (section_mask & SEC_LOCAL_SPACE) != 0 {
            require(rd.remaining >= LOCAL_SPACE_WORDS)?;
            let ls_flags = rd.next_u32();
            require((ls_flags & !0b11) == 0)?;
            self.local_frame_active = (ls_flags & 1) != 0;
            self.ref_has_delta = (ls_flags & 2) != 0;
            self.local_space = LocalSpaceConfig3d {
                linear_inertia_scale: f32::from_bits(rd.next_u32()),
                angular_inertia_scale: f32::from_bits(rd.next_u32()),
                max_frame_linear_velocity: f32::from_bits(rd.next_u32()),
                max_frame_angular_velocity: f32::from_bits(rd.next_u32()),
                induced_wind_scale: f32::from_bits(rd.next_u32()),
            };
            self.ref_step_dt = f32::from_bits(rd.next_u32());
            self.ref_pos = rd.next_dvec3();
            self.ref_rot = rd.next_quat();
            self.prev_ref_pos = rd.next_dvec3();
            self.prev_ref_rot = rd.next_quat();
            self.ref_lin_vel = rd.next_vec3();
            self.ref_ang_vel = rd.next_vec3();
        }

        if (section_mask & SEC_RODS) != 0 {
            let need = self.rod_rotations.len() * 7;
            require(need > 0 && rd.remaining >= need)?;
            for r in 0..self.rod_rotations.len() {
                self.rod_rotations[r] = rd.next_quat();
                self.rod_ang_vel[r] = rd.next_vec3();
            }
        } else if !self.rod_rotations.is_empty() {
            return Err(baryx_3d::PhysicsError::InvalidParameter);
        }

        if (section_mask & SEC_LOCAL_COLLIDERS) != 0 {
            require(rd.remaining >= 1)?;
            let count = rd.next_u32() as usize;
            require(
                count > 0
                    && count <= self.max_local_colliders
                    && rd.remaining >= count * LocalColliderState::WORDS_PER_ENTRY,
            )?;
            self.local_collider_count = count;
            for c in &mut self.local_colliders[..count] {
                *c = LocalColliderState::decode(&mut || rd.next_u32())?;
            }
        }

        if (section_mask & SEC_WIND_ZONES) != 0 {
            require(rd.remaining >= 2)?;
            let count = rd.next_u32() as usize;
            self.wind_time = f32::from_bits(rd.next_u32());
            require(
                (count > 0 || self.wind_time > 0.0)
                    && count <= self.max_wind_zones
                    && rd.remaining >= count * WindZone3d::WORDS_PER_ENTRY,
            )?;
            self.wind_zone_count = count;
            for z in &mut self.wind_zones[..count] {
                *z = WindZone3d::decode(&mut || rd.next_u32())?;
            }
        }

        if (section_mask & SEC_LOD) != 0 {
            require(rd.remaining >= LOD_WORDS)?;
            self.lod_blend = f32::from_bits(rd.next_u32());
            self.lod_step_interval = rd.next_u32();
            self.lod_tick_accum = rd.next_u32();
            self.lod_dt_accum = f32::from_bits(rd.next_u32());
        }

        if (section_mask & SEC_PLASTICITY) != 0 {
            require(rd.remaining >= 2)?;
            let edge_n = rd.next_u32() as usize;
            let bend_n = rd.next_u32() as usize;
            require(
                edge_n == self.plastic_edge_rest.len()
                    && bend_n == self.plastic_bend_rest.len()
                    && rd.remaining >= edge_n + bend_n,
            )?;
            for dst in &mut self.plastic_edge_rest {
                *dst = f32::from_bits(rd.next_u32());
            }
            for dst in &mut self.plastic_bend_rest {
                *dst = f32::from_bits(rd.next_u32());
            }
            if !self.dyn_edge_rest.is_empty() && edge_n == self.base_edges {
                self.dyn_edge_rest[..self.base_edges].copy_from_slice(&self.plastic_edge_rest);
            }
        }

        if (section_mask & SEC_VERTEX_SPLIT) != 0 {
            require(self.split_capacity > 0 && rd.remaining >= 2)?;
            let active_p = rd.next_u32() as usize;
            let active_e = rd.next_u32() as usize;
            require(
                active_p >= self.base_particles
                    && active_p <= self.x.len()
                    && active_e >= self.base_edges
                    && active_e <= self.dyn_edges.len(),
            )?;
            let spare_p = active_p - self.base_particles;
            let extra_e = active_e - self.base_edges;
            let need = spare_p * SPARE_PARTICLE_STRIDE
                + self.base_particles
                + self.dyn_faces.len() * 3
                + active_e * 2
                + extra_e * 2
                + self.dyn_extra_torn_edges.len()
                + self.dyn_bends.len() * 4
                + self.split_edge_marks.len();
            require(rd.remaining >= need)?;
            self.active_particles = active_p;
            self.active_edges = active_e;
            self.split_dirty = true;
            for i in self.base_particles..active_p {
                let tag = rd.next_u32();
                let id = BodyId::from_raw(rd.next_u32(), rd.next_u32());
                self.x[i] = rd.next_vec3();
                self.velocity[i] = rd.next_vec3();
                let anchor = rd.next_vec3();
                self.pins[i] = match tag {
                    1 => Pin::Fixed(anchor),
                    2 if !id.is_null() => Pin::Body(id, anchor),
                    _ => Pin::Free,
                };
                self.dyn_inv_mass[i] = f32::from_bits(rd.next_u32());
                self.dyn_radii[i] = f32::from_bits(rd.next_u32());
                self.split_parent[i - self.base_particles] = rd.next_u32();
            }
            for dst in &mut self.dyn_inv_mass[..self.base_particles] {
                *dst = f32::from_bits(rd.next_u32());
            }
            for dst in &mut self.dyn_faces {
                *dst = [rd.next_u32(), rd.next_u32(), rd.next_u32()];
            }
            for dst in &mut self.dyn_edges[..active_e] {
                *dst = [rd.next_u32(), rd.next_u32()];
            }
            for i in self.base_edges..active_e {
                self.dyn_edge_rest[i] = f32::from_bits(rd.next_u32());
                self.dyn_edge_comp[i] = f32::from_bits(rd.next_u32());
            }
            for dst in &mut self.dyn_extra_torn_edges {
                *dst = rd.next_u32();
            }
            for dst in &mut self.dyn_bends {
                *dst = [rd.next_u32(), rd.next_u32(), rd.next_u32(), rd.next_u32()];
            }
            for dst in &mut self.split_edge_marks {
                *dst = rd.next_u32();
            }
            if !self.extra_edge_capacity.is_multiple_of(32) && !self.dyn_extra_torn_edges.is_empty()
            {
                let last = self.extra_edge_capacity / 32;
                require(self.dyn_extra_torn_edges[last] >> (self.extra_edge_capacity % 32) == 0)?;
            }
            for idx in extra_e..self.extra_edge_capacity {
                require(!is_bit_set(&self.dyn_extra_torn_edges, idx))?;
            }
            let total_cap_edges = self.base_edges + self.extra_edge_capacity;
            if !total_cap_edges.is_multiple_of(32) && !self.split_edge_marks.is_empty() {
                let last = total_cap_edges / 32;
                require(self.split_edge_marks[last] >> (total_cap_edges % 32) == 0)?;
            }
            for idx in active_e..total_cap_edges {
                require(!is_bit_set(&self.split_edge_marks, idx))?;
            }
        }

        if (section_mask & SEC_ANIM_TARGETS) != 0 {
            let need = 1 + self.base_particles * 6;
            require(rd.remaining >= need)?;
            let hp = rd.next_u32();
            require(hp <= 3)?;
            self.anim_targets_active = true;
            self.anim_targets_has_prev = hp & 1 != 0;
            self.skeleton_bound = hp & 2 != 0;
            for dst in &mut self.anim_targets_curr {
                *dst = rd.next_vec3();
            }
            for dst in &mut self.anim_targets_prev {
                *dst = rd.next_vec3();
            }
        }

        if (section_mask & SEC_FRAME_META) != 0 {
            require(rd.remaining >= FRAME_META_WORDS)?;
            self.initial_rot = rd.next_quat();
            self.recenter_offset = rd.next_vec3();
        }

        if section_mask & SEC_MANUAL_PINS != 0 {
            require(rd.remaining == self.manual_pins.len())?;
            for (k, word) in self.manual_pins.iter_mut().enumerate() {
                *word = rd.next_u32();
                let mut bits = *word;
                while bits != 0 {
                    let i = k * 32 + bits.trailing_zeros() as usize;
                    require(
                        a.weights.get(i) == Some(&0.)
                            && matches!(self.pins.get(i), Some(Pin::Fixed(_))),
                    )?;
                    bits &= bits - 1;
                }
            }
        }
        require(rd.remaining == 0)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SoftBodyController3d;
    use crate::{SoftBodyAsset3d, SoftBodyConfig3d, state::mark_edge_torn};
    use alloc::{sync::Arc, vec::Vec};
    use baryx_3d::{BodyPose3d, PhysicsError, Quat};
    use baryx_core::RollbackParticipant;

    #[test]
    fn noncanonical_wind_time_is_rejected_before_clearing_zones() {
        use crate::WindZone3d;
        let asset = SoftBodyAsset3d::cloth_grid(2, 2, 1., 1., 0., 0.).unwrap();
        let mut controller = SoftBodyController3d::new(
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d::default(),
        )
        .unwrap();
        controller.frame.wind_zone_count = 1;
        controller.frame.wind_time = 0.25;
        let mut wind = Vec::new();
        controller.capture_state(&mut wind);
        controller.validate_state(&wind).unwrap();
        let offset = wind.len() - 4 * (1 + WindZone3d::WORDS_PER_ENTRY);
        assert_eq!(wind[offset..offset + 4], 0.25f32.to_le_bytes());
        for time in [-1., -0., f32::from_bits(1), 1e-21] {
            wind[offset..offset + 4].copy_from_slice(&time.to_le_bytes());
            assert!(controller.validate_state(&wind).is_err());
            assert!(controller.restore_state(&wind).is_err());
            assert_eq!(controller.frame.wind_time, 0.25);
        }
        controller.clear_wind_zones();
        controller.capture_state(&mut wind);
        controller.restore_state(&wind).unwrap();
        let mut encoded = Vec::new();
        controller.capture_state(&mut encoded);
        assert_eq!(encoded, wind);
    }

    #[test]
    fn forged_tail_bits_are_rejected_without_publishing() {
        let asset = Arc::new(SoftBodyAsset3d::cloth_grid(2, 2, 1., 1., 0., 0.).unwrap());
        let mut frame = Frame::new(
            &asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d::default(),
        )
        .unwrap();
        let mut ext = SoftBodyController3d::new(
            (*asset).clone(),
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d::default(),
        )
        .unwrap();
        let base_words = HEADER_WORDS
            + frame.base_particles * PARTICLE_STRIDE
            + frame.skinned_curr.len() * SKINNED_STRIDE;
        let edges = base_words + 1;
        let bends = edges + frame.torn_edges.len();
        let faces = bends + frame.torn_bends.len();
        let mut clean = Vec::new();
        ext.capture_state(&mut clean);
        assert!(mark_edge_torn(&asset, &mut frame, 0));
        ext.frame.copy_from(&frame);
        let mut cut = Vec::new();
        ext.capture_state(&mut cut);
        assert!(clean.len() < cut.len());
        assert_eq!(frame.torn_bends, [1]); // Side of the face, not the hinge itself.
        assert_eq!(frame.torn_faces, [2]);
        // Noncanonical all-zero tear section (SEC_TEARS set with zero words) and trailing bytes
        // must be rejected without modifying live state.
        let mut zero_suffix = clean.clone();
        zero_suffix.resize(cut.len(), 0);
        assert_eq!(
            ext.restore_state(&zero_suffix),
            Err(PhysicsError::InvalidParameter)
        );
        let mask_off = 32 + base_words * 4;
        zero_suffix[mask_off..mask_off + 4].copy_from_slice(&SEC_TEARS.to_le_bytes());
        assert_eq!(
            ext.restore_state(&zero_suffix),
            Err(PhysicsError::InvalidParameter)
        );
        let mut unknown_bit = clean.clone();
        unknown_bit[mask_off..mask_off + 4].copy_from_slice(&(1u32 << 31).to_le_bytes());
        assert_eq!(
            ext.restore_state(&unknown_bit),
            Err(PhysicsError::InvalidParameter)
        );
        for offset in [edges, bends, faces] {
            let mut invalid = cut.clone();
            invalid[32 + offset * 4 + 3] |= 0x80;
            assert_eq!(
                ext.restore_state(&invalid),
                Err(PhysicsError::InvalidParameter)
            );
            let mut actual = Vec::new();
            ext.capture_state(&mut actual);
            assert_eq!(actual, cut);
        }
        ext.restore_state(&clean).unwrap();
        assert_eq!(ext.torn_edge_count(), 0);
        ext.restore_state(&cut).unwrap();
        assert_eq!(ext.torn_face_count(), 1);
    }

    #[test]
    fn inconsistent_tear_dependencies_are_rejected_without_publishing() {
        let asset = Arc::new(SoftBodyAsset3d::cloth_grid(3, 3, 1., 1., 0., 0.).unwrap());
        let mut frame = Frame::new(
            &asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d::default(),
        )
        .unwrap();
        let mut ext = SoftBodyController3d::new(
            (*asset).clone(),
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d::default(),
        )
        .unwrap();
        let base_words = HEADER_WORDS
            + frame.base_particles * PARTICLE_STRIDE
            + frame.skinned_curr.len() * SKINNED_STRIDE;
        let edges = base_words + 1;
        let bends = edges + frame.torn_edges.len();
        let faces = bends + frame.torn_bends.len();
        let mut clean = Vec::new();
        ext.capture_state(&mut clean);
        assert!(mark_edge_torn(&asset, &mut frame, 0));
        ext.frame.copy_from(&frame);
        let mut cut = Vec::new();
        ext.capture_state(&mut cut);
        ext.restore_state(&clean).unwrap();
        for offset in [faces, bends] {
            // Flip every in-range bit independently, including missing and spurious tears.
            for bit in 0..8 {
                let mut forged = cut.clone();
                forged[32 + 4 * offset] ^= 1 << bit;
                assert_eq!(
                    ext.restore_state(&forged),
                    Err(PhysicsError::InvalidParameter)
                );
                let mut live = Vec::new();
                ext.capture_state(&mut live);
                assert_eq!(live, clean);
            }
        }
        ext.restore_state(&cut).unwrap();
        assert_eq!(ext.torn_edge_count(), 1);
    }

    #[test]
    fn single_section_tier1_roundtrips_and_local_space_33_word_layout() {
        use crate::{
            HairStrandDesc3d, LocalCollider3d, LocalSpaceConfig3d, PlasticityConfig3d, TearMode,
            WindZone3d, tearing::split_vertex_at_edge,
        };
        use baryx_3d::Vec3;

        let make_pair = |asset: Arc<SoftBodyAsset3d>,
                         pose: BodyPose3d<Vec3>,
                         cfg: SoftBodyConfig3d|
         -> (Frame<Vec3>, SoftBodyController3d<Vec3>) {
            let frame = Frame::new(&asset, pose, cfg).unwrap();
            let ext = SoftBodyController3d::new((*asset).clone(), pose, cfg).unwrap();
            (frame, ext)
        };
        let verify_single_section = |asset: Arc<SoftBodyAsset3d>,
                                     pose: BodyPose3d<Vec3>,
                                     cfg: SoftBodyConfig3d,
                                     expected_mask: u32,
                                     mutate: &dyn Fn(&SoftBodyAsset3d, &mut Frame<Vec3>)|
         -> usize {
            let (mut frame, mut ext) = make_pair(asset.clone(), pose, cfg);
            let mut clean = Vec::new();
            ext.capture_state(&mut clean);

            mutate(&asset, &mut frame);
            frame.validate().unwrap();
            assert_eq!(
                frame.section_mask(&asset),
                expected_mask,
                "expected single section mask {expected_mask:#x}"
            );
            ext.frame.copy_from(&frame);

            let mut snap = Vec::new();
            ext.capture_state(&mut snap);
            let total_words = (snap.len() - 32) / 4;
            let base_words = HEADER_WORDS
                + frame.base_particles * PARTICLE_STRIDE
                + frame.skinned_curr.len() * SKINNED_STRIDE;
            let payload_words = total_words - base_words - 1;

            // Restore back to clean, then restore single-section snapshot, then re-capture!
            ext.restore_state(&clean).unwrap();
            ext.restore_state(&snap).unwrap();
            let mut re = Vec::new();
            ext.capture_state(&mut re);
            assert_eq!(re, snap, "single-section mask {expected_mask:#x} drifted");
            payload_words
        };

        let cloth = Arc::new(
            SoftBodyAsset3d::cloth_grid(3, 3, 0.2, 0.02, 1e-4, 1e-3)
                .unwrap()
                .with_max_split_vertices(4)
                .unwrap(),
        );
        let id_pose = BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY);

        // 1. SEC_LOCAL_SPACE alone — must emit EXACTLY LOCAL_SPACE_WORDS (33) words!
        let ls_words = verify_single_section(
            cloth.clone(),
            id_pose,
            SoftBodyConfig3d::default(),
            SEC_LOCAL_SPACE,
            &|_, f| {
                f.local_frame_active = true;
                f.ref_has_delta = true;
                f.local_space = LocalSpaceConfig3d {
                    linear_inertia_scale: 0.4,
                    angular_inertia_scale: 0.6,
                    max_frame_linear_velocity: 12.0,
                    max_frame_angular_velocity: 8.0,
                    induced_wind_scale: 0.25,
                };
                f.ref_step_dt = 1.0 / 60.0;
                f.ref_pos = Vec3::new(1.0, 2.0, 3.0);
                f.ref_rot = Quat::from_axis_angle(Vec3::Y, 0.5).normalize();
                f.prev_ref_pos = Vec3::new(0.5, 2.0, 3.0);
                f.prev_ref_rot = Quat::IDENTITY;
                f.ref_lin_vel = Vec3::new(30.0, 0.0, 0.0);
                f.ref_ang_vel = Vec3::new(0.0, 1.5, 0.0);
            },
        );
        assert_eq!(ls_words, LOCAL_SPACE_WORDS);
        assert_eq!(LOCAL_SPACE_WORDS, 33);

        // 2. SEC_RODS alone
        let hair_desc = HairStrandDesc3d::new(
            (0..4)
                .map(|k| Vec3::new(0.0, -(k as f32) * 0.1, 0.0))
                .collect(),
            0.01,
        );
        let hair = Arc::new(SoftBodyAsset3d::hair_strands(&[hair_desc]).unwrap());
        let rod_words = verify_single_section(
            hair.clone(),
            id_pose,
            SoftBodyConfig3d::default(),
            SEC_RODS,
            &|_, f| {
                f.rod_rotations[0] = Quat::from_axis_angle(Vec3::Z, 0.3).normalize();
                f.rod_ang_vel[0] = Vec3::new(0.1, -0.2, 0.3);
            },
        );
        assert_eq!(rod_words, hair.rods.len() * 7);

        // 3. SEC_LOCAL_COLLIDERS alone
        let col_words = verify_single_section(
            cloth.clone(),
            id_pose,
            SoftBodyConfig3d::default(),
            SEC_LOCAL_COLLIDERS,
            &|_, f| {
                let c = LocalCollider3d::plane(Vec3::new(1.0, 1.0, 0.0), 0.25)
                    .validated()
                    .unwrap();
                f.local_colliders[0] = LocalColliderState {
                    curr: c,
                    prev_shape: c.shape,
                };
                f.local_collider_count = 1;
            },
        );
        assert_eq!(col_words, 1 + LocalColliderState::WORDS_PER_ENTRY);

        // 4. SEC_WIND_ZONES alone
        let wz_words = verify_single_section(
            cloth.clone(),
            id_pose,
            SoftBodyConfig3d::default(),
            SEC_WIND_ZONES,
            &|_, f| {
                f.wind_zones[0] = WindZone3d::Vortex {
                    center: Vec3::new(0.2, 0.1, 0.0),
                    axis: Vec3::new(1.0, 1.0, 0.0),
                    tangential_speed: 6.0,
                    inward_pull: 1.0,
                    radius: 1.5,
                }
                .validated()
                .unwrap();
                f.wind_zone_count = 1;
                f.wind_time = 0.25;
            },
        );
        assert_eq!(wz_words, 2 + WindZone3d::WORDS_PER_ENTRY);

        // 5. SEC_LOD alone
        let lod_words = verify_single_section(
            cloth.clone(),
            id_pose,
            SoftBodyConfig3d::default(),
            SEC_LOD,
            &|_, f| {
                f.lod_blend = 0.75;
                f.lod_step_interval = 4;
                f.lod_tick_accum = 2;
                f.lod_dt_accum = 2.0 / 60.0;
            },
        );
        assert_eq!(lod_words, LOD_WORDS);

        // 6. SEC_PLASTICITY alone
        let pl_cfg = SoftBodyConfig3d {
            plasticity: PlasticityConfig3d {
                yield_strain: 0.05,
                yield_angle: 0.1,
                creep_rate: 4.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let pl_words =
            verify_single_section(cloth.clone(), id_pose, pl_cfg, SEC_PLASTICITY, &|_, f| {
                f.plastic_edge_rest[0] *= 1.15;
                if !f.plastic_bend_rest.is_empty() {
                    f.plastic_bend_rest[0] += 0.2;
                }
            });
        assert_eq!(pl_words, 2 + cloth.distances.len() + cloth.bends.len());

        // 7. SEC_VERTEX_SPLIT (with any tears recorded via SEC_TEARS when hinges break)
        let vs_cfg = SoftBodyConfig3d {
            tear_mode: TearMode::VertexSplit,
            max_split_vertices: 4,
            ..Default::default()
        };
        let (mut vs_frame, mut vs_ext) = make_pair(cloth.clone(), id_pose, vs_cfg);
        let mut vs_clean = Vec::new();
        vs_ext.capture_state(&mut vs_clean);
        let mut vs_scratch = crate::tearing::VertexSplitScratch::new(
            cloth.particle_count() + vs_frame.split_capacity,
            cloth.faces.len(),
        );
        assert!(split_vertex_at_edge(
            &cloth,
            &mut vs_frame,
            &mut vs_scratch,
            4
        ));
        vs_frame.validate().unwrap();
        let vs_mask = vs_frame.section_mask(&cloth);
        assert_ne!(vs_mask & SEC_VERTEX_SPLIT, 0);
        assert_eq!(vs_mask & !(SEC_TEARS | SEC_VERTEX_SPLIT), 0);
        vs_ext.frame.copy_from(&vs_frame);
        let mut vs_snap = Vec::new();
        vs_ext.capture_state(&mut vs_snap);
        vs_ext.restore_state(&vs_clean).unwrap();
        vs_ext.restore_state(&vs_snap).unwrap();
        let mut vs_re = Vec::new();
        vs_ext.capture_state(&mut vs_re);
        assert_eq!(vs_re, vs_snap);

        // 8. SEC_ANIM_TARGETS alone
        let anim_words = verify_single_section(
            cloth.clone(),
            id_pose,
            SoftBodyConfig3d::default(),
            SEC_ANIM_TARGETS,
            &|_, f| {
                f.anim_targets_active = true;
                f.anim_targets_has_prev = true;
                f.anim_targets_curr[0] = Vec3::new(0.0, 0.1, 0.2);
                f.anim_targets_prev[0] = Vec3::new(0.0, 0.05, 0.1);
            },
        );
        assert_eq!(anim_words, 1 + cloth.particle_count() * 6);

        // 9. SEC_FRAME_META alone (default config + non-identity initial_rot, no other section active)
        let meta_words = verify_single_section(
            cloth,
            id_pose,
            SoftBodyConfig3d::default(),
            SEC_FRAME_META,
            &|_, f| {
                f.initial_rot =
                    Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2).normalize();
            },
        );
        assert_eq!(meta_words, FRAME_META_WORDS);
    }

    #[test]
    fn hostile_tier1_forgeries_are_rejected_without_publishing() {
        use crate::{TearMode, tearing::split_vertex_at_edge};
        use baryx_3d::Vec3;

        let patch_word = |bytes: &mut [u8], word_idx: usize, val: u32| {
            let off = 32 + word_idx * 4;
            bytes[off..off + 4].copy_from_slice(&val.to_le_bytes());
        };
        let read_word = |bytes: &mut [u8], word_idx: usize| -> u32 {
            let off = 32 + word_idx * 4;
            u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
        };

        let asset = Arc::new(
            SoftBodyAsset3d::cloth_grid(3, 3, 0.2, 0.02, 1e-4, 1e-3)
                .unwrap()
                .with_max_split_vertices(4)
                .unwrap(),
        );
        let cfg = SoftBodyConfig3d {
            tear_mode: TearMode::VertexSplit,
            max_split_vertices: 4,
            ..Default::default()
        };
        let mut frame =
            Frame::new(&asset, BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), cfg).unwrap();
        let mut ext = SoftBodyController3d::new(
            (*asset).clone(),
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            cfg,
        )
        .unwrap();
        let base_words = HEADER_WORDS
            + frame.base_particles * PARTICLE_STRIDE
            + frame.skinned_curr.len() * SKINNED_STRIDE;
        let edges = base_words + 1;
        let bends = edges + frame.torn_edges.len();
        let faces = bends + frame.torn_bends.len();

        let mut clean = Vec::new();
        ext.capture_state(&mut clean);

        let assert_rejected =
            |ext: &mut SoftBodyController3d<Vec3>, forged: &[u8], baseline: &[u8]| {
                assert_eq!(
                    ext.restore_state(forged),
                    Err(PhysicsError::InvalidParameter),
                    "hostile Tier-1 payload must be rejected"
                );
                let mut live = Vec::new();
                ext.capture_state(&mut live);
                assert_eq!(
                    live, baseline,
                    "rejected payload must not mutate live state"
                );
            };

        // A. SEC_LOCAL_SPACE forgeries: non-unit ref_rot/prev_ref_rot & ref_has_delta when inactive,
        //    AND forged torn_faces / torn_bends while torn_edges == 0 in a (!split_dirty) payload!
        frame.local_frame_active = true;
        frame.ref_has_delta = true;
        frame.ref_step_dt = 1.0 / 60.0;
        frame.ref_rot = Quat::IDENTITY;
        frame.prev_ref_rot = Quat::IDENTITY;
        ext.frame.copy_from(&frame);
        let mut ls_snap = Vec::new();
        ext.capture_state(&mut ls_snap);
        ext.restore_state(&clean).unwrap();

        let ls_start = base_words + 1;
        // 1. Non-unit ref_rot (offset +13..+17 inside SEC_LOCAL_SPACE: flags(1)+6 f32+ref_pos(6) = 13)
        let mut bad_ref_rot = ls_snap.clone();
        patch_word(&mut bad_ref_rot, ls_start + 13, 2.0f32.to_bits());
        assert_rejected(&mut ext, &bad_ref_rot, &clean);

        // 2. Non-unit prev_ref_rot (offset +23..+27: +13+4+6 = 23)
        let mut bad_prev_rot = ls_snap.clone();
        patch_word(&mut bad_prev_rot, ls_start + 23, 2.0f32.to_bits());
        assert_rejected(&mut ext, &bad_prev_rot, &clean);

        // 3. ref_has_delta=true while local_frame_active=false (ls_flags = 0b10)
        let mut bad_delta_flag = ls_snap.clone();
        patch_word(&mut bad_delta_flag, ls_start, 0b10);
        assert_rejected(&mut ext, &bad_delta_flag, &clean);

        // 4. Forged torn_faces & torn_bends while torn_edges is all-zeros in !split_dirty!
        let tear_words = faces + frame.torn_faces.len() - edges;
        for off in [faces, bends] {
            let mut forged_tear = Vec::with_capacity(ls_snap.len() + tear_words * 4);
            let split_byte = 32 + (base_words + 1) * 4;
            forged_tear.extend_from_slice(&ls_snap[..split_byte]);
            forged_tear.resize(split_byte + tear_words * 4, 0);
            forged_tear.extend_from_slice(&ls_snap[split_byte..]);
            patch_word(&mut forged_tear, base_words, SEC_TEARS | SEC_LOCAL_SPACE);
            patch_word(&mut forged_tear, off, 1);
            assert_rejected(&mut ext, &forged_tear, &clean);
        }

        // B. SEC_LOD forgeries: tick_accum >= interval, interval==1 with accum>0, frozen with accum>0
        let mut lod_frame =
            Frame::new(&asset, BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), cfg).unwrap();
        lod_frame.lod_blend = 0.5;
        lod_frame.lod_step_interval = 3;
        lod_frame.lod_tick_accum = 1;
        lod_frame.lod_dt_accum = 1.0 / 60.0;
        ext.frame.copy_from(&lod_frame);
        let mut lod_snap = Vec::new();
        ext.capture_state(&mut lod_snap);
        ext.restore_state(&clean).unwrap();

        let lod_start = base_words + 1;
        // 1. lod_tick_accum == lod_step_interval (3 >= 3)
        let mut bad_accum = lod_snap.clone();
        patch_word(&mut bad_accum, lod_start + 2, 3);
        assert_rejected(&mut ext, &bad_accum, &clean);

        // 2. lod_step_interval == 1 with non-zero tick_accum
        let mut bad_int1 = lod_snap.clone();
        patch_word(&mut bad_int1, lod_start + 1, 1);
        patch_word(&mut bad_int1, lod_start + 2, 1);
        assert_rejected(&mut ext, &bad_int1, &clean);

        // 3. lod_blend == 0.0 (frozen) with non-zero tick_accum / dt_accum
        let mut bad_frozen = lod_snap.clone();
        patch_word(&mut bad_frozen, lod_start, 0.0f32.to_bits());
        assert_rejected(&mut ext, &bad_frozen, &clean);

        // C. SEC_FRAME_META forgery: non-unit initial_rot
        let mut meta_frame =
            Frame::new(&asset, BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), cfg).unwrap();
        meta_frame.initial_rot =
            Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2).normalize();
        ext.frame.copy_from(&meta_frame);
        let mut meta_snap = Vec::new();
        ext.capture_state(&mut meta_snap);
        ext.restore_state(&clean).unwrap();

        let meta_start = base_words + 1;
        let mut bad_init_rot = meta_snap.clone();
        patch_word(&mut bad_init_rot, meta_start, 3.0f32.to_bits());
        assert_rejected(&mut ext, &bad_init_rot, &clean);

        // D. SEC_VERTEX_SPLIT forgeries: dyn_edge_rest <= 0, dyn_edge_comp < 0, duplicate vertices
        let mut vs_frame =
            Frame::new(&asset, BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), cfg).unwrap();
        let mut scratch = crate::tearing::VertexSplitScratch::new(
            asset.particle_count() + vs_frame.split_capacity,
            asset.faces.len(),
        );
        assert!(split_vertex_at_edge(&asset, &mut vs_frame, &mut scratch, 4));
        assert!(vs_frame.active_edges > vs_frame.base_edges);
        ext.frame.copy_from(&vs_frame);
        let mut offsets = [0; 9];
        vs_frame.encode_canonical(&asset, vs_frame.section_mask(&asset), &mut offsets, |_| {});
        let vs_start = offsets[6] as usize;
        let mut vs_snap = Vec::new();
        ext.capture_state(&mut vs_snap);
        ext.restore_state(&clean).unwrap();

        let active_p = read_word(&mut vs_snap, vs_start) as usize;
        let active_e = read_word(&mut vs_snap, vs_start + 1) as usize;
        let spare_p = active_p - vs_frame.base_particles;
        let faces_off = vs_start + 2 + spare_p * SPARE_PARTICLE_STRIDE + vs_frame.base_particles;
        let edges_off = faces_off + vs_frame.dyn_faces.len() * 3;
        let extra_params_off = edges_off + active_e * 2;
        let extra_torn_off = extra_params_off + (active_e - vs_frame.base_edges) * 2;
        let bends_off = extra_torn_off + vs_frame.dyn_extra_torn_edges.len();

        // 1. Duplicate vertex in dyn_faces ([v0, v0, v2])
        let mut dup_face = vs_snap.clone();
        let f0 = read_word(&mut dup_face, faces_off);
        patch_word(&mut dup_face, faces_off + 1, f0);
        assert_rejected(&mut ext, &dup_face, &clean);

        // 2. Duplicate vertex in dyn_edges ([e0, e0])
        let mut dup_edge = vs_snap.clone();
        let e0 = read_word(&mut dup_edge, edges_off);
        patch_word(&mut dup_edge, edges_off + 1, e0);
        assert_rejected(&mut ext, &dup_edge, &clean);

        // 3. dyn_edge_rest <= 0.0 on extra edge
        let mut zero_rest = vs_snap.clone();
        patch_word(&mut zero_rest, extra_params_off, 0.0f32.to_bits());
        assert_rejected(&mut ext, &zero_rest, &clean);

        // 4. dyn_edge_comp < 0.0 on extra edge
        let mut neg_comp = vs_snap.clone();
        patch_word(&mut neg_comp, extra_params_off + 1, (-1e-4f32).to_bits());
        assert_rejected(&mut ext, &neg_comp, &clean);

        // 5. Duplicate vertex in dyn_bends ([b0, b0, b2, b3])
        if !vs_frame.dyn_bends.is_empty() {
            let mut dup_bend = vs_snap.clone();
            let b0 = read_word(&mut dup_bend, bends_off);
            patch_word(&mut dup_bend, bends_off + 1, b0);
            assert_rejected(&mut ext, &dup_bend, &clean);
        }
    }
}
