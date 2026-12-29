use super::*;
use crate::{
    LocalCollider3d, LocalColliderShape3d as Shape, LocalSpaceConfig3d, WindZone3d,
    local_collider::LocalColliderState,
    state::{Pin, is_bit_set},
};
use baryx_3d::{BodyId, Quat, Vec3};
use baryx_foundation::math::{canonicalize_zero_f64, flush_subnormal_f32};

// One field order for the snapshot, deterministic hash and canonical comparison.
pub(super) trait Fields {
    fn uint(&mut self, v: u32) -> Result;
    fn wide(&mut self, v: u64) -> Result;
    fn scalar(&mut self, v: f32) -> Result {
        self.uint(flush_subnormal_f32(v).to_bits())
    }
    fn position(&mut self, p: impl WorldPos3) -> Result {
        let p = p.to_dvec3();
        for v in [p.x, p.y, p.z] {
            self.wide(canonicalize_zero_f64(v).to_bits())?;
        }
        Ok(())
    }
    fn vector(&mut self, v: Vec3) -> Result {
        self.scalar(v.x)?;
        self.scalar(v.y)?;
        self.scalar(v.z)
    }
    fn rotation(&mut self, q: Quat) -> Result {
        self.vector(Vec3::new(q.x, q.y, q.z))?;
        self.scalar(q.w)
    }
    fn indices(&mut self, values: &[u32]) -> Result {
        for &v in values {
            self.uint(v)?;
        }
        Ok(())
    }
}
impl Fields for BinaryWriter<'_> {
    fn uint(&mut self, v: u32) -> Result {
        self.u32(v)
    }
    fn wide(&mut self, v: u64) -> Result {
        self.u64(v)
    }
}
impl Fields for CanonicalHasher {
    fn uint(&mut self, v: u32) -> Result {
        self.push_u32(v);
        Ok(())
    }
    fn wide(&mut self, v: u64) -> Result {
        self.push_u64(v);
        Ok(())
    }
}
impl Fields for BinaryReader<'_> {
    fn uint(&mut self, v: u32) -> Result {
        require(self.u32()? == v)
    }
    fn wide(&mut self, v: u64) -> Result {
        require(self.u64()? == v)
    }
}

fn vector(r: &mut BinaryReader<'_>) -> Result<Vec3> {
    Ok(Vec3::new(r.finite_f32()?, r.finite_f32()?, r.finite_f32()?))
}
fn rotation(r: &mut BinaryReader<'_>) -> Result<Quat> {
    Ok(Quat::from_xyzw(
        r.finite_f32()?,
        r.finite_f32()?,
        r.finite_f32()?,
        r.finite_f32()?,
    ))
}
fn position<P: WorldPos3>(r: &mut BinaryReader<'_>) -> Result<P> {
    Ok(P::from_dvec3(DVec3::new(
        r.finite_f64()?,
        r.finite_f64()?,
        r.finite_f64()?,
    )))
}
fn indices(r: &mut BinaryReader<'_>, values: &mut [u32]) -> Result {
    for dst in values {
        *dst = r.u32()?;
    }
    Ok(())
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
        if crate::state::flush_quat(self.initial_rot) != Quat::IDENTITY
            || self.recenter_offset.flush_subnormal() != Vec3::ZERO
        {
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

    fn write_particle(&self, i: usize, w: &mut impl Fields) -> Result {
        let (tag, body, anchor) = match self.pins[i] {
            Pin::Free => (0, BodyId::NULL, Vec3::ZERO),
            Pin::Fixed(p) => (1, BodyId::NULL, p),
            Pin::Body(id, p) => (2, id, p),
        };
        w.indices(&[tag, body.index, body.generation])?;
        w.vector(self.x[i])?;
        w.vector(self.velocity[i])?;
        w.vector(anchor)
    }

    pub(super) fn encode(&self, a: &SoftBodyAsset3d, w: &mut impl Fields) -> Result {
        w.position(self.origin)?;
        w.uint(self.tick.is_some() as u32)?;
        w.wide(self.tick.unwrap_or_default())?;
        w.vector(self.wind)?;
        w.vector(self.last_gravity)?;
        w.scalar(self.sleep_timer)?;
        w.scalar(self.skinned_scale)?;
        w.uint(
            self.sleeping as u32
                | ((self.skinned_initialized as u32) << 1)
                | ((self.skinned_has_prev as u32) << 2),
        )?;
        for i in 0..self.base_particles {
            self.write_particle(i, w)?;
        }
        for i in 0..self.skinned_curr.len() {
            w.vector(self.skinned_curr[i])?;
            w.vector(self.skinned_prev[i])?;
            w.vector(self.skinned_normals[i])?;
        }
        let mask = self.section_mask(a);
        w.uint(mask)?;
        if mask & SEC_TEARS != 0 {
            w.indices(&self.torn_edges)?;
            w.indices(&self.torn_bends)?;
            w.indices(&self.torn_faces)?;
        }
        if mask & SEC_LOCAL_SPACE != 0 {
            w.uint(self.local_frame_active as u32 | ((self.ref_has_delta as u32) << 1))?;
            let cfg = self.local_space;
            for v in [
                cfg.linear_inertia_scale,
                cfg.angular_inertia_scale,
                cfg.max_frame_linear_velocity,
                cfg.max_frame_angular_velocity,
                cfg.induced_wind_scale,
                self.ref_step_dt,
            ] {
                w.scalar(v)?;
            }
            w.position(self.ref_pos)?;
            w.rotation(self.ref_rot)?;
            w.position(self.prev_ref_pos)?;
            w.rotation(self.prev_ref_rot)?;
            w.vector(self.ref_lin_vel)?;
            w.vector(self.ref_ang_vel)?;
        }
        for (&q, &v) in self.rod_rotations.iter().zip(&self.rod_ang_vel) {
            w.rotation(q)?;
            w.vector(v)?;
        }
        if mask & SEC_LOCAL_COLLIDERS != 0 {
            w.uint(self.local_collider_count as u32)?;
            for c in &self.local_colliders[..self.local_collider_count] {
                w.uint(c.curr.collision_group)?;
                w.scalar(c.curr.friction)?;
                write_shape(w, c.curr.shape)?;
                write_shape(w, c.prev_shape)?;
            }
        }
        if mask & SEC_WIND_ZONES != 0 {
            w.uint(self.wind_zone_count as u32)?;
            w.scalar(self.wind_time)?;
            for &zone in &self.wind_zones[..self.wind_zone_count] {
                write_zone(w, zone)?;
            }
        }
        if mask & SEC_LOD != 0 {
            w.scalar(self.lod_blend)?;
            w.uint(self.lod_step_interval)?;
            w.uint(self.lod_tick_accum)?;
            w.scalar(self.lod_dt_accum)?;
        }
        if mask & SEC_PLASTICITY != 0 {
            w.uint(self.plastic_edge_rest.len() as u32)?;
            w.uint(self.plastic_bend_rest.len() as u32)?;
            for &v in self.plastic_edge_rest.iter().chain(&self.plastic_bend_rest) {
                w.scalar(v)?;
            }
        }
        if mask & SEC_VERTEX_SPLIT != 0 {
            w.uint(self.active_particles as u32)?;
            w.uint(self.active_edges as u32)?;
            for i in self.base_particles..self.active_particles {
                self.write_particle(i, w)?;
                w.scalar(self.dyn_inv_mass[i])?;
                w.scalar(self.dyn_radii[i])?;
                w.uint(self.split_parent[i - self.base_particles])?;
            }
            for &v in &self.dyn_inv_mass[..self.base_particles] {
                w.scalar(v)?;
            }
            w.indices(self.dyn_faces.as_flattened())?;
            w.indices(self.dyn_edges[..self.active_edges].as_flattened())?;
            for i in self.base_edges..self.active_edges {
                w.scalar(self.dyn_edge_rest[i])?;
                w.scalar(self.dyn_edge_comp[i])?;
            }
            w.indices(&self.dyn_extra_torn_edges)?;
            w.indices(self.dyn_bends.as_flattened())?;
            w.indices(&self.split_edge_marks)?;
        }
        if mask & SEC_ANIM_TARGETS != 0 {
            w.uint(self.anim_targets_has_prev as u32 | ((self.skeleton_bound as u32) << 1))?;
            for &p in self.anim_targets_curr.iter().chain(&self.anim_targets_prev) {
                w.vector(p)?;
            }
        }
        if mask & SEC_FRAME_META != 0 {
            w.rotation(self.initial_rot)?;
            w.vector(self.recenter_offset)?;
        }
        if mask & SEC_MANUAL_PINS != 0 {
            w.indices(&self.manual_pins)?;
        }
        Ok(())
    }

    fn read_particle(&mut self, i: usize, r: &mut BinaryReader<'_>) -> Result {
        let tag = r.u32()?;
        let id = BodyId::from_raw(r.u32()?, r.u32()?);
        self.x[i] = vector(r)?;
        self.velocity[i] = vector(r)?;
        let anchor = vector(r)?;
        self.pins[i] = match tag {
            0 => Pin::Free,
            1 => Pin::Fixed(anchor),
            2 if crate::state::valid_pin_body(id) => Pin::Body(id, anchor.flush_subnormal()),
            _ => return Err(PhysicsError::InvalidParameter),
        };
        Ok(())
    }
    pub(super) fn decode(&mut self, a: &SoftBodyAsset3d, r: &mut BinaryReader<'_>) -> Result {
        self.origin = position(r)?;
        let present = r.u32()?;
        let tick = r.u64()?;
        self.tick = (present == 1).then_some(tick);
        self.wind = vector(r)?;
        self.last_gravity = vector(r)?;
        self.sleep_timer = r.finite_f32()?;
        self.skinned_scale = r.finite_f32()?;
        let flags = r.u32()?;
        self.sleeping = (flags & FLAG_SLEEPING) != 0;
        self.skinned_initialized = (flags & FLAG_SKINNED_INIT) != 0;
        self.skinned_has_prev = (flags & FLAG_SKINNED_HAS_PREV) != 0;

        for i in 0..self.base_particles {
            self.read_particle(i, r)?;
        }
        for k in 0..self.skinned_curr.len() {
            self.skinned_curr[k] = vector(r)?;
            self.skinned_prev[k] = vector(r)?;
            self.skinned_normals[k] = vector(r)?;
        }

        self.reset_optional_sections(a);
        let mask = r.u32()?;
        require((mask & !ALL_SECTIONS) == 0)?;

        if (mask & SEC_TEARS) != 0 {
            indices(r, &mut self.torn_edges)?;
            indices(r, &mut self.torn_bends)?;
            indices(r, &mut self.torn_faces)?;
        }

        if (mask & SEC_LOCAL_SPACE) != 0 {
            let ls_flags = r.u32()?;
            require((ls_flags & !0b11) == 0)?;
            self.local_frame_active = (ls_flags & 1) != 0;
            self.ref_has_delta = (ls_flags & 2) != 0;
            self.local_space = LocalSpaceConfig3d {
                linear_inertia_scale: r.finite_f32()?,
                angular_inertia_scale: r.finite_f32()?,
                max_frame_linear_velocity: r.finite_f32()?,
                max_frame_angular_velocity: r.finite_f32()?,
                induced_wind_scale: r.finite_f32()?,
            };
            self.ref_step_dt = r.finite_f32()?;
            self.ref_pos = position(r)?;
            self.ref_rot = rotation(r)?;
            self.prev_ref_pos = position(r)?;
            self.prev_ref_rot = rotation(r)?;
            self.ref_lin_vel = vector(r)?;
            self.ref_ang_vel = vector(r)?;
        }

        if (mask & SEC_RODS) != 0 {
            for i in 0..self.rod_rotations.len() {
                self.rod_rotations[i] = rotation(r)?;
                self.rod_ang_vel[i] = vector(r)?;
            }
        } else if !self.rod_rotations.is_empty() {
            return Err(baryx_3d::PhysicsError::InvalidParameter);
        }

        if (mask & SEC_LOCAL_COLLIDERS) != 0 {
            let count = r.u32()? as usize;
            require(
                count <= self.local_colliders.len() && count <= r.remaining() / COLLIDER_BYTES,
            )?;
            self.local_collider_count = count;
            for c in &mut self.local_colliders[..count] {
                let collision_group = r.u32()?;
                let friction = r.finite_f32()?;
                require(friction >= 0.)?;
                let curr = LocalCollider3d {
                    shape: read_shape(r)?,
                    collision_group,
                    friction,
                };
                *c = LocalColliderState {
                    curr,
                    prev_shape: read_shape(r)?,
                };
            }
        }

        if (mask & SEC_WIND_ZONES) != 0 {
            let count = r.u32()? as usize;
            self.wind_time = r.finite_f32()?;
            require(count <= self.wind_zones.len() && count <= r.remaining() / WIND_ZONE_BYTES)?;
            self.wind_zone_count = count;
            for z in &mut self.wind_zones[..count] {
                *z = read_zone(r)?;
            }
        }

        if (mask & SEC_LOD) != 0 {
            self.lod_blend = r.finite_f32()?;
            self.lod_step_interval = r.u32()?;
            self.lod_tick_accum = r.u32()?;
            self.lod_dt_accum = r.finite_f32()?;
        }

        if (mask & SEC_PLASTICITY) != 0 {
            let edge_n = r.u32()? as usize;
            let bend_n = r.u32()? as usize;
            require(
                edge_n == self.plastic_edge_rest.len() && bend_n == self.plastic_bend_rest.len(),
            )?;
            for dst in &mut self.plastic_edge_rest {
                *dst = r.finite_f32()?;
            }
            for dst in &mut self.plastic_bend_rest {
                *dst = r.finite_f32()?;
            }
            if !self.dyn_edge_rest.is_empty() && edge_n == self.base_edges {
                self.dyn_edge_rest[..self.base_edges].copy_from_slice(&self.plastic_edge_rest);
            }
        }

        if (mask & SEC_VERTEX_SPLIT) != 0 {
            require(self.split_capacity > 0)?;
            let active_p = r.u32()? as usize;
            let active_e = r.u32()? as usize;
            require(
                active_p > self.base_particles
                    && active_p <= self.x.len()
                    && active_e >= self.base_edges
                    && active_e <= self.dyn_edges.len(),
            )?;
            let extra_e = active_e - self.base_edges;
            self.active_particles = active_p;
            self.active_edges = active_e;
            self.split_dirty = true;
            for i in self.base_particles..active_p {
                self.read_particle(i, r)?;
                self.dyn_inv_mass[i] = r.finite_f32()?;
                self.dyn_radii[i] = r.finite_f32()?;
                self.split_parent[i - self.base_particles] = r.u32()?;
            }
            for dst in &mut self.dyn_inv_mass[..self.base_particles] {
                *dst = r.finite_f32()?;
            }
            indices(r, self.dyn_faces.as_flattened_mut())?;
            indices(r, self.dyn_edges[..active_e].as_flattened_mut())?;
            for i in self.base_edges..active_e {
                self.dyn_edge_rest[i] = r.finite_f32()?;
                self.dyn_edge_comp[i] = r.finite_f32()?;
            }
            indices(r, &mut self.dyn_extra_torn_edges)?;
            indices(r, self.dyn_bends.as_flattened_mut())?;
            indices(r, &mut self.split_edge_marks)?;
            for i in extra_e..self.dyn_extra_torn_edges.len() * 32 {
                require(!is_bit_set(&self.dyn_extra_torn_edges, i))?;
            }
        }

        if (mask & SEC_ANIM_TARGETS) != 0 {
            let hp = r.u32()?;
            require(hp <= 3)?;
            self.anim_targets_active = true;
            self.anim_targets_has_prev = hp & 1 != 0;
            self.skeleton_bound = hp & 2 != 0;
            for dst in &mut self.anim_targets_curr {
                *dst = vector(r)?;
            }
            for dst in &mut self.anim_targets_prev {
                *dst = vector(r)?;
            }
        }

        if (mask & SEC_FRAME_META) != 0 {
            self.initial_rot = rotation(r)?;
            self.recenter_offset = vector(r)?;
        }

        if mask & SEC_MANUAL_PINS != 0 {
            for (k, word) in self.manual_pins.iter_mut().enumerate() {
                *word = r.u32()?;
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
        Ok(())
    }
}

fn write_shape(w: &mut impl Fields, shape: Shape) -> Result {
    w.uint(shape.tag())?;
    let (a, b, r0, r1) = match shape {
        Shape::Sphere { center, radius } => (center, Vec3::ZERO, radius, 0.0),
        Shape::Capsule { a, b, radius } => (a, b, radius, 0.0),
        Shape::TaperedCapsule {
            a,
            b,
            radius_a,
            radius_b,
        } => (a, b, radius_a, radius_b),
        Shape::Plane { normal, offset } => (normal, Vec3::ZERO, offset, 0.0),
        Shape::InsideSphere { center, radius } => (center, Vec3::ZERO, radius, 0.0),
        Shape::InsideCapsule { a, b, radius } => (a, b, radius, 0.0),
    };
    w.vector(a)?;
    w.vector(b)?;
    w.scalar(r0)?;
    w.scalar(r1)
}
fn read_shape(r: &mut BinaryReader<'_>) -> Result<Shape> {
    let tag = r.u32()?;
    let a = vector(r)?;
    let b = vector(r)?;
    let radius = r.finite_f32()?;
    let extra = r.finite_f32()?;
    let shape = match tag {
        0 => Shape::Sphere { center: a, radius },
        1 => Shape::Capsule { a, b, radius },
        2 => Shape::TaperedCapsule {
            a,
            b,
            radius_a: radius,
            radius_b: extra,
        },
        3 => Shape::Plane {
            normal: a,
            offset: radius,
        },
        4 => Shape::InsideSphere { center: a, radius },
        5 => Shape::InsideCapsule { a, b, radius },
        _ => return Err(PhysicsError::InvalidParameter),
    };
    shape.validate_decoded()?;
    Ok(shape)
}
fn write_zone(w: &mut impl Fields, zone: WindZone3d) -> Result {
    use WindZone3d::*;
    let (tag, a, b, x, y, extra) = match zone {
        Directional { velocity } => (0, velocity, Vec3::ZERO, 0., 0., 0),
        Radial {
            center,
            strength,
            falloff,
        } => (1, center, Vec3::new(strength, falloff, 0.), 0., 0., 0),
        Vortex {
            center,
            axis,
            tangential_speed,
            inward_pull,
            radius,
        } => (
            2,
            center,
            axis,
            tangential_speed,
            inward_pull,
            flush_subnormal_f32(radius).to_bits(),
        ),
        Turbulence {
            strength,
            frequency,
            speed,
            seed,
        } => (
            3,
            Vec3::new(strength, frequency, speed),
            Vec3::ZERO,
            0.,
            0.,
            seed,
        ),
    };
    w.uint(tag)?;
    w.vector(a)?;
    w.vector(b)?;
    w.scalar(x)?;
    w.scalar(y)?;
    w.uint(extra)
}
fn read_zone(r: &mut BinaryReader<'_>) -> Result<WindZone3d> {
    use WindZone3d::*;
    let tag = r.u32()?;
    let a = vector(r)?;
    let b = vector(r)?;
    let x = r.finite_f32()?;
    let y = r.finite_f32()?;
    let extra = r.u32()?;
    let zone = match tag {
        0 => Directional { velocity: a },
        1 => Radial {
            center: a,
            strength: b.x,
            falloff: b.y,
        },
        2 => Vortex {
            center: a,
            axis: b,
            tangential_speed: x,
            inward_pull: y,
            radius: f32::from_bits(extra),
        },
        3 => Turbulence {
            strength: a.x,
            frequency: a.y,
            speed: a.z,
            seed: extra,
        },
        _ => return Err(PhysicsError::InvalidParameter),
    };
    zone.validate_decoded()?;
    Ok(zone)
}
