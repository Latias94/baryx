use super::*;

impl<P: WorldPos3 + 'static> SoftBodyController3d<P> {
    /// Updates local-space inertia scaling and velocity caps at runtime (rollback-tracked).
    pub fn set_local_space_config(&mut self, config: LocalSpaceConfig3d) -> Result {
        let config = config.flushed();
        config.validate()?;
        self.frame.local_space = config;
        self.frame.wake();
        Ok(())
    }

    fn enter_local_frame(&mut self) -> Result {
        // Convert existing world-oriented local offsets into the initial reference orientation.
        let q0_inv = self.frame.initial_rot.conjugate();
        let active_n = self.frame.active_particles;
        for i in 0..active_n {
            self.frame.x[i] = q0_inv
                .rotate(self.frame.x[i] + self.frame.recenter_offset)
                .flush_subnormal();
            self.frame.velocity[i] = q0_inv.rotate(self.frame.velocity[i]).flush_subnormal();
            if let Pin::Fixed(ref mut fp) = self.frame.pins[i] {
                *fp = q0_inv
                    .rotate(*fp + self.frame.recenter_offset)
                    .flush_subnormal();
            }
        }
        for p in &mut self.frame.skinned_curr {
            *p = q0_inv
                .rotate(*p + self.frame.recenter_offset)
                .flush_subnormal();
        }
        for p in &mut self.frame.skinned_prev {
            *p = q0_inv
                .rotate(*p + self.frame.recenter_offset)
                .flush_subnormal();
        }
        for n in &mut self.frame.skinned_normals {
            *n = q0_inv.rotate(*n).flush_subnormal();
        }
        if self.frame.anim_targets_active {
            for p in &mut self.frame.anim_targets_curr {
                *p = q0_inv
                    .rotate(*p + self.frame.recenter_offset)
                    .flush_subnormal();
            }
            for p in &mut self.frame.anim_targets_prev {
                *p = q0_inv
                    .rotate(*p + self.frame.recenter_offset)
                    .flush_subnormal();
            }
        }
        if self.frame.local_collider_count > 0
            && (q0_inv != Quat::IDENTITY || self.frame.recenter_offset != Vec3::ZERO)
        {
            let tf = Transform3 {
                p: q0_inv.rotate(self.frame.recenter_offset),
                q: q0_inv,
            };
            for c in &mut self.frame.local_colliders[..self.frame.local_collider_count] {
                c.curr.shape = c.curr.shape.transformed(tf).validated()?;
                c.prev_shape = c.prev_shape.transformed(tf).validated()?;
            }
        }
        for r in 0..self.frame.rod_rotations.len() {
            self.frame.rod_rotations[r] = (q0_inv * self.frame.rod_rotations[r]).normalize();
            self.frame.rod_ang_vel[r] = q0_inv.rotate(self.frame.rod_ang_vel[r]).flush_subnormal();
        }
        self.frame.recenter_offset = Vec3::ZERO;
        self.frame.local_frame_active = true;
        self.frame.wake();
        Ok(())
    }

    /// Runs the soft body inside a character's moving local reference frame `transform`,
    /// transmitting linear and angular inertia according to [`LocalSpaceConfig3d`] and
    /// per-vertex `world_transform_influence` over timestep `dt`.
    /// The first call establishes the spawn pose without inferring a velocity. Supply the
    /// initial pose before streaming motion samples to include the first moving interval.
    pub fn set_reference_frame(&mut self, transform: BodyPose3d<P>, dt: f32) -> Result {
        self.transaction(|this| {
            let _fp = DeterministicFpGuard::enter();
            let dt = flush_subnormal_f32(dt);
            let transform =
                BodyPose3d::new(transform.p.add_f32(Vec3::ZERO), flush_quat(transform.q));
            finite(
                transform.p.to_dvec3().is_finite()
                    && transform.q.is_finite()
                    && transform.q.dot(transform.q).is_finite()
                    && dt.is_finite(),
            )?;
            require(transform.q.dot(transform.q) > 1e-12 && dt > 0.0)?;
            let q = flush_quat(transform.q.normalize());
            let was_local = this.frame.local_frame_active;

            if !was_local {
                this.enter_local_frame()?;
                this.frame.prev_ref_pos = transform.p;
                this.frame.prev_ref_rot = q;
            }

            let world_dp = transform.p.sub_to_f32(this.frame.prev_ref_pos);
            finite(world_dp.is_finite())?;

            // Do NOT overwrite `ref_lin_vel` / `ref_ang_vel` here: they hold the last-SOLVED carried
            // frame velocities currently inside `f.velocity` / `f.rod_ang_vel` (used by `on_teleport`).
            let moved = world_dp != Vec3::ZERO || this.frame.prev_ref_rot != q;
            this.frame.origin = transform.p;
            this.frame.ref_pos = transform.p;
            this.frame.ref_rot = q;
            this.frame.ref_step_dt = dt;
            this.frame.ref_has_delta = moved;
            if moved {
                this.frame.wake();
            }
            if was_local {
                this.frame.validate_reference_frame_update()?;
            } else {
                this.frame.validate()?;
            }
            Ok(())
        })
    }

    /// Teleports the character's local reference frame to `transform`, resetting frame history
    /// cleanly with zero residual velocity spike or constraint stretch.
    pub fn on_teleport(&mut self, transform: BodyPose3d<P>) -> Result {
        self.transaction(|this| {
            let _fp = DeterministicFpGuard::enter();
            let transform =
                BodyPose3d::new(transform.p.add_f32(Vec3::ZERO), flush_quat(transform.q));
            finite(
                transform.p.to_dvec3().is_finite()
                    && transform.q.is_finite()
                    && transform.q.dot(transform.q).is_finite(),
            )?;
            require(transform.q.dot(transform.q) > 1e-12)?;
            let q = flush_quat(transform.q.normalize());

            let active_n = this.frame.active_particles;
            if !this.frame.local_frame_active {
                this.enter_local_frame()?;
                this.frame.velocity[..active_n].fill(Vec3::ZERO);
                this.frame.rod_ang_vel.fill(Vec3::ZERO);
            } else {
                // Strip last-solved carried linear AND angular inertial velocities from particles and rods
                // so teleporting out of a sprint or spin causes zero fling (and calling on_teleport without
                // an intervening moving step subtracts zero).
                let prev_v = this.frame.ref_lin_vel;
                let prev_w = this.frame.ref_ang_vel;
                if prev_v != Vec3::ZERO || prev_w != Vec3::ZERO {
                    let ls = this.frame.local_space;
                    let base_n = this.frame.base_particles;
                    for i in 0..active_n {
                        if matches!(this.frame.pins[i], Pin::Fixed(_)) {
                            continue;
                        }
                        let w_inf = this.asset.weight_map.as_ref().map_or(1.0, |wm| {
                            wm.world_transform_influence
                                [base_vertex(i, base_n, &this.frame.split_parent)]
                        });
                        let inf = clamp_f32(w_inf, 0.0, 1.0);
                        let k_lin = clamp_f32(ls.linear_inertia_scale * inf, 0.0, 1.0);
                        let k_ang = clamp_f32(ls.angular_inertia_scale * inf, 0.0, 1.0);
                        let carried = prev_v * k_lin + prev_w.cross(this.frame.x[i]) * k_ang;
                        this.frame.velocity[i] =
                            (this.frame.velocity[i] - carried).flush_subnormal();
                    }
                    if prev_w != Vec3::ZERO {
                        for r in 0..this.frame.rod_ang_vel.len() {
                            if this.asset.rods[r].inv_mass <= 0.0 {
                                continue;
                            }
                            let r_inf = clamp_f32(rod_world_influence(&this.asset, r), 0.0, 1.0);
                            let k_ang = clamp_f32(ls.angular_inertia_scale * r_inf, 0.0, 1.0);
                            this.frame.rod_ang_vel[r] =
                                (this.frame.rod_ang_vel[r] - prev_w * k_ang).flush_subnormal();
                        }
                    }
                }
            }

            this.frame.origin = transform.p;
            this.frame.ref_pos = transform.p;
            this.frame.prev_ref_pos = transform.p;
            this.frame.ref_rot = q;
            this.frame.prev_ref_rot = q;
            this.frame.lod_tick_accum = 0;
            this.frame.lod_dt_accum = 0.0;
            crate::solver::commit_local_collider_prevs(&mut this.frame);
            crate::solver::commit_skinned_prevs(&mut this.frame);
            this.frame.ref_step_dt = 0.0;
            this.frame.ref_lin_vel = Vec3::ZERO;
            this.frame.ref_ang_vel = Vec3::ZERO;
            this.frame.ref_has_delta = false;
            this.frame.wake();
            this.frame.validate()?;
            Ok(())
        })
    }

    /// Returns the active character local reference frame, or `None` if running in world space.
    pub fn reference_frame(&self) -> Option<BodyPose3d<P>> {
        self.view().reference_frame()
    }

    /// Copies current local-space particle positions (in character reference frame when active)
    /// into `out[..self.particle_count()]` with zero allocations.
    pub fn read_local_positions(&self, out: &mut [Vec3]) -> Result<usize> {
        self.view().read_local_positions(out)
    }

    // Collider inputs always use asset coordinates. Only world-mode storage is oriented
    // and shifted, just like particle positions. Undo both when entering local mode.
    pub(super) fn collider_to_sim(
        &self,
        shape: LocalColliderShape3d,
    ) -> Result<LocalColliderShape3d> {
        if self.frame.local_frame_active {
            return Ok(shape);
        }
        let tf = Transform3 {
            p: -self.frame.recenter_offset,
            q: self.frame.initial_rot,
        };
        if tf.q == Quat::IDENTITY && tf.p == Vec3::ZERO {
            return Ok(shape);
        }
        shape.transformed(tf).validated()
    }

    /// All shapes are supplied in character (asset) coordinates, even before frame activation.
    /// Replaces the controller's lightweight local proxy collider list (zero allocations up to
    /// `config.max_local_colliders`). Preserves previous collider poses for smooth substep sweeping
    /// when length and shape variant tags match the existing list.
    pub fn set_local_colliders(&mut self, colliders: &[LocalCollider3d]) -> Result {
        self.transaction(|this| {
            if colliders.len() > this.frame.max_local_colliders {
                return Err(baryx_3d::PhysicsError::CapacityExceeded);
            }
            // Validate all colliders before mutating live state.
            for &c in colliders {
                let _ = c.validated()?;
            }
            let old_count = this.frame.local_collider_count;
            let preserve_prev = colliders.len() == old_count
                && colliders
                    .iter()
                    .zip(&this.frame.local_colliders[..old_count])
                    .all(|(n, old)| n.shape.tag() == old.curr.shape.tag());
            let lod_pending = this.frame.lod_tick_accum > 0;
            for (i, &c) in colliders.iter().enumerate() {
                let mut validated = c.validated()?;
                validated.shape = this.collider_to_sim(validated.shape)?;
                let prev_shape = if preserve_prev {
                    if lod_pending {
                        this.frame.local_colliders[i].prev_shape
                    } else {
                        this.frame.local_colliders[i].curr.shape
                    }
                } else {
                    validated.shape
                };
                this.frame.local_colliders[i] = LocalColliderState {
                    curr: validated,
                    prev_shape,
                };
            }
            this.frame.local_collider_count = colliders.len();
            this.frame.wake();
            Ok(())
        })
    }

    /// Updates the asset-local shape/pose of proxy collider `index` in-place while retaining its
    /// previous tick pose for smooth substep sweeping (zero allocations).
    pub fn update_local_collider_pose(
        &mut self,
        index: usize,
        shape: LocalColliderShape3d,
    ) -> Result {
        let mut validated = shape.validated()?;
        require(index < self.frame.local_collider_count)?;
        validated = self.collider_to_sim(validated)?;
        let lod_pending = self.frame.lod_tick_accum > 0;
        let entry = &mut self.frame.local_colliders[index];
        if entry.curr.shape.tag() == validated.tag() {
            if !lod_pending {
                entry.prev_shape = entry.curr.shape;
            }
        } else {
            entry.prev_shape = validated;
        }
        entry.curr.shape = validated;
        self.frame.wake();
        Ok(())
    }

    /// Number of active local proxy colliders.
    pub fn local_collider_count(&self) -> usize {
        self.view().local_collider_count
    }

    /// Replaces the controller's local wind zone list (zero allocations up to `config.max_wind_zones`).
    pub fn set_wind_zones(&mut self, zones: &[WindZone3d]) -> Result {
        if zones.len() > self.frame.max_wind_zones {
            return Err(baryx_3d::PhysicsError::CapacityExceeded);
        }
        for &z in zones {
            let _ = z.validated()?;
        }
        for (i, &z) in zones.iter().enumerate() {
            self.frame.wind_zones[i] = z.validated()?;
        }
        self.frame.wind_zone_count = zones.len();
        self.frame.wake();
        Ok(())
    }

    /// Removes all local wind zones.
    pub fn clear_wind_zones(&mut self) {
        if self.frame.wind_zone_count > 0 {
            self.frame.wind_zone_count = 0;
            self.frame.wake();
        }
    }

    /// Sets distance-based LOD blend (`0.0 = animation-only frozen`, `1.0 = full simulation`)
    /// and simulation step cadence (`step_interval >= 1`).
    pub fn set_lod_state(&mut self, blend: f32, step_interval: u32) -> Result {
        self.transaction(|this| {
            let blend = flush_subnormal_f32(blend);
            let lod = SoftBodyLod3d {
                blend,
                step_interval,
            };
            lod.validate()?;
            this.frame.lod_blend = blend;
            this.frame.lod_step_interval = step_interval;
            if blend <= 0.0 || step_interval == 1 {
                this.frame.lod_tick_accum = 0;
                this.frame.lod_dt_accum = 0.0;
            } else if this.frame.lod_tick_accum >= step_interval {
                this.frame.lod_tick_accum = step_interval - 1;
            }
            this.frame.wake();
            this.frame.validate()?;
            Ok(())
        })
    }

    /// Current distance-based LOD state.
    pub fn lod_state(&self) -> SoftBodyLod3d {
        self.view().lod_state()
    }
}
