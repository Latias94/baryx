//! 2D shape attachment, body extent bounds, and fixture mass-property recomputation.

use super::*;

impl<Pos: WorldPos2> storage::World2d<Pos> {
    pub(super) fn prepare_shape(
        &self,
        body_id: BodyId,
        desc: ShapeDesc2d,
    ) -> Result<(ShapeRecord2d, BodyType), PhysicsError> {
        if !self.body_ids.is_valid(body_id.index, body_id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        let b_idx = body_id.index as usize;
        let body_type = self
            .body_slots
            .get(b_idx)
            .map(|s| s.body_type())
            .unwrap_or(BodyType::Static);
        let body = &self.bodies[b_idx];
        if body.quarantined {
            return Err(PhysicsError::InvalidParameter);
        }
        let shape = Self::fixture_record(
            body_id,
            desc,
            body_type,
            body,
            self.bodies.fixture_frame(b_idx, self.local_origin(), false),
        )?;
        Ok((shape, body_type))
    }
    pub(super) fn fixture_record(
        body_id: BodyId,
        desc: ShapeDesc2d,
        body_type: BodyType,
        body: &BodyData2d,
        body_tf: precision::FixtureFrame,
    ) -> Result<ShapeRecord2d, PhysicsError> {
        let (shape, local_tf, aabb) = Self::validate_fixture(&desc, body_type, body_tf)?;
        let shape = ShapeRecord2d {
            attached_at: 0,
            one_way: None,
            alive: true,
            body_id,
            shape,
            material: desc.material_id,
            local_transform: local_tf,
            density: desc.density,
            friction: desc.friction,
            sqrt_friction: baryx_foundation::math::sqrt_f32(desc.friction),
            restitution: desc.restitution,
            friction_combine_rule: desc.friction_combine_rule,
            restitution_combine_rule: desc.restitution_combine_rule,
            rolling_resistance: desc.rolling_resistance,
            tangent_speed: desc.tangent_speed,
            filter: desc.filter,
            is_sensor: desc.is_sensor,
            enable_hit_events: desc.enable_hit_events,
            enable_contact_hooks: desc.enable_contact_hooks,
            user_data: desc.user_data,
            aabb,
            next_body_shape: body.first_shape,
        };
        Ok(shape)
    }
    pub(super) fn check_shape_capacity(&self, additional: usize) -> Result<(), PhysicsError> {
        baryx_core::capacity::check_dense_growth(
            self.shape_ids.live_count(),
            additional,
            self.limits.map(|l| l.1),
            self.shape_ids.next_slot(),
        )
    }
    /// Attaches a shape to `body_id` (`1:N` topology) and recomputes body mass properties.
    /// The first non-sensor shape on a dynamic body must supply positive mass.
    pub fn attach_shape(
        &mut self,
        body_id: BodyId,
        desc: ShapeDesc2d,
    ) -> Result<ShapeId, PhysicsError> {
        let (shape, body_type) = self.prepare_shape(body_id, desc)?;
        let b_idx = body_id.index as usize;
        let mut body = self.bodies[b_idx];
        if body_type == BodyType::Dynamic && !shape.is_sensor {
            self.recompute_body_mass(&mut body, &shape, false)?;
        }
        self.check_shape_capacity(1)?;
        let (index, generation) = self.shape_ids.try_alloc()?;
        let s_idx = index as usize;
        if self.shapes.len() <= s_idx {
            self.shapes.resize(s_idx + 1, ShapeRecord2d::default());
        }
        body.first_shape = index;
        self.commit_fixture_mass(body_id, body);
        self.islands.box_cache.axes.clear();
        Arc::make_mut(&mut self.shape_revision);
        self.shapes[s_idx] = shape;
        self.finish_attach(body_id, body_type, 1);
        Ok(ShapeId::from_raw(index, generation))
    }
    pub(super) fn finish_attach(&mut self, body_id: BodyId, body_type: BodyType, count: u32) {
        let b_idx = body_id.index as usize;
        let mut body = self.bodies[b_idx];
        self.refresh_body_extents(&mut body);
        self.bodies[b_idx].max_extent = body.max_extent;
        self.bodies[b_idx].sweep_extent = body.sweep_extent;
        self.bodies[b_idx].sweep_threshold = body.sweep_threshold;

        if let Some(slot) = self.body_slots.get_mut_pooled(b_idx, &mut self.slot_pool) {
            slot.shape_count += count;
        }

        let mut cursor = body.first_shape;
        let mut sensors_only = true;

        // The intrusive list starts at the last fixture attached.
        for offset in 0..count {
            let s = &mut self.shapes[cursor as usize];
            if s.attached_at == 0 {
                s.attached_at = self.shape_ids.epoch() - u64::from(offset);
            }
            self.sensor_count += usize::from(s.is_sensor);
            self.hooked_shape_count += u32::from(s.enable_contact_hooks);
            sensors_only &= s.is_sensor;
            let id = cursor;
            cursor = s.next_body_shape;
            if !body.disabled {
                self.stage_shape(id);
            }
        }

        if body.disabled {
            return;
        }
        if sensors_only {
            if body_type == BodyType::Static {
                self.static_bvh_dirty = true;
            } else if body.awake {
                self.awake_bvh_dirty = true;
            } else {
                self.sleeping_bvh_dirty = true;
            }
        } else if body_type == BodyType::Static {
            self.wake_joint_neighbors(body_id);
            if self.has_sleeping_dynamic_shape() {
                self.mark_static_changed(b_idx);
            }
            self.static_bvh_dirty = true;
        } else if body.awake {
            self.awake_bvh_dirty = true;
            self.wake_body_internal(b_idx);
        } else if self.unstepped_start_asleep.contains(body_id.index) {
            self.sleeping_bvh_dirty = true;
        } else {
            // Auto-slept or manually-slept dynamic body gained a fixture: wake it.
            self.wake_body_internal(b_idx);
            self.awake_bvh_dirty = true;
        }
    }

    pub(super) fn refresh_body_extents(&self, b: &mut BodyData2d) {
        let mut max_ext = 0.0f32;
        let mut sweep_extent = 0.;
        let mut min_sweep = f32::INFINITY;
        let mut cursor = b.first_shape;
        while let Some(s) = self.shapes.get(cursor as usize) {
            if s.alive {
                let aabb = baryx_geom2d::compute_validated_aabb_2d(&s.shape, s.local_transform);
                let ext = (aabb.max - b.local_center)
                    .abs()
                    .max((aabb.min - b.local_center).abs())
                    .length();
                if ext.is_finite() {
                    max_ext = max_f32(max_ext, ext);
                    let orbit = ccd::circle_orbit(s, b);
                    if orbit != Some(0.) {
                        sweep_extent = max_f32(sweep_extent, max_f32(ext, orbit.unwrap_or(0.)));
                    }
                }
                if !s.is_sensor {
                    min_sweep = min_f32(min_sweep, super::ccd::sweep_threshold_2d(&s.shape));
                }
            }
            cursor = s.next_body_shape;
        }
        b.max_extent = max_ext;
        b.sweep_extent = sweep_extent;
        b.sweep_threshold = min_sweep;
    }

    pub(super) fn recompute_all_max_extents(&mut self) {
        for i in 0..self.bodies.len() {
            if self.body_slots.get(i).is_some_and(|s| s.is_alive()) {
                let mut b_copy = self.bodies[i];
                self.refresh_body_extents(&mut b_copy);
                self.bodies[i].max_extent = b_copy.max_extent;
                self.bodies[i].sweep_extent = b_copy.sweep_extent;
                self.bodies[i].sweep_threshold = b_copy.sweep_threshold;
            }
        }
    }

    // A cached impulse belongs to the previous inverse mass matrix. Keep
    // witnesses and lifecycle flags on every unaffected fixture pair.
    pub(super) fn commit_fixture_mass(&mut self, owner: BodyId, next: BodyData2d) {
        let old = core::mem::replace(&mut self.bodies[owner.index as usize], next);
        if (old.mass, old.inertia, old.local_center) == (next.mass, next.inertia, next.local_center)
        {
            return;
        }
        if let Some(slot) = self
            .body_slots
            .get_mut_pooled(owner.index as usize, &mut self.slot_pool)
        {
            slot.set_flags(slot.flags() & !body_flags::MASS_OVERRIDE);
        }
        self.reset_constraints(owner);
    }

    /// Stage the new head and both mass passes before allocating a handle or mutating the world.
    pub(super) fn recompute_body_mass(
        &self,
        b: &mut BodyData2d,
        head: &ShapeRecord2d,
        allow_empty: bool,
    ) -> Result<(), PhysicsError> {
        let fixed = self
            .body_slots
            .get(head.body_id.index as usize)
            .is_some_and(|s| s.flags() & body_flags::FIXED_ROTATION != 0);
        self.compute_mass(b, head, allow_empty, fixed)
    }
    pub(super) fn compute_mass(
        &self,
        b: &mut BodyData2d,
        head: &ShapeRecord2d,
        allow_empty: bool,
        fixed: bool,
    ) -> Result<(), PhysicsError> {
        let parts =
            core::iter::successors(Some(head), |s| self.shapes.get(s.next_body_shape as usize))
                .filter(|s| s.alive && !s.is_sensor && s.density > 0.0)
                .map(|s| {
                    let mp = s.shape.try_mass_properties(s.density)?;
                    let center = s.local_transform.p + s.local_transform.q.rotate(mp.center);
                    Ok::<_, PhysicsError>((mp, center))
                });
        let (mut total, mut x, mut y) = (0.0, 0.0, 0.0);
        for part in parts.clone() {
            let (mp, c) = part?;
            if !c.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            let mass = f64::from(mp.mass);
            total += mass;
            x += mass * f64::from(c.x);
            y += mass * f64::from(c.y);
        }
        // A zero-density fixture may decorate a massive compound, but cannot
        // supply the first physical mass of a dynamic body.
        if total == 0.0 {
            if allow_empty
                && !core::iter::successors(Some(head), |s| {
                    self.shapes.get(s.next_body_shape as usize)
                })
                .any(|s| s.alive && !s.is_sensor)
            {
                b.lin_vel = Vec2::ZERO;
                b.ang_vel = 0.;
                b.force = Vec2::ZERO;
                b.torque = 0.;
                b.local_center = Vec2::ZERO;
                b.world_center = b.transform.p;
                b.mass = 0.;
                b.inv_mass = 0.;
                b.inertia = 0.;
                b.inv_inertia = 0.;
                return Ok(());
            }
            return Err(PhysicsError::InvalidParameter);
        }
        b.mass = total as f32;
        b.inv_mass = 1.0 / b.mass;
        let old_local_center = b.local_center;
        b.local_center = Vec2::new((x / total) as f32, (y / total) as f32);
        let mut inertia = 0.0;
        for part in parts {
            let (mp, c) = part?;
            let dx = f64::from(c.x) - f64::from(b.local_center.x);
            let dy = f64::from(c.y) - f64::from(b.local_center.y);
            inertia += f64::from(mp.inertia) + f64::from(mp.mass) * (dx * dx + dy * dy);
        }
        let inertia = inertia as f32;
        if !inertia.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if fixed {
            b.inertia = 0.;
            b.inv_inertia = 0.;
        } else {
            b.inertia = inertia;
            b.inv_inertia = 1.0 / inertia;
        }
        let center = b.transform.p + b.transform.q.rotate(b.local_center);
        // Subtract in local space before a large world translation can round away the edit.
        let shift = b.transform.q.rotate(b.local_center - old_local_center);
        b.lin_vel += Vec2::new(-b.ang_vel * shift.y, b.ang_vel * shift.x);
        b.lin_vel = b.linear_locks.mask(b.lin_vel);
        b.world_center = center;
        if !b.mass.is_finite()
            || !b.inv_mass.is_finite()
            || !b.inv_inertia.is_finite()
            || !b.local_center.is_finite()
            || !center.is_finite()
            || !b.lin_vel.is_finite()
        {
            return Err(PhysicsError::NonFinite);
        }
        Ok(())
    }
}

impl<Pos: WorldPos2> storage::World2d<Pos> {
    pub(super) fn validate_fixture(
        desc: &ShapeDesc2d,

        body_type: BodyType,
        body_tf: precision::FixtureFrame,
    ) -> Result<(ValidatedShape2d, Transform2, Aabb2), PhysicsError> {
        let shape = ValidatedShape2d::try_new(desc.shape.clone())?;
        if !desc.local_transform.p.is_finite()
            || !desc.local_transform.q.is_finite()
            || !desc.density.is_finite()
            || !desc.friction.is_finite()
            || !desc.restitution.is_finite()
            || !desc.rolling_resistance.is_finite()
            || !desc.tangent_speed.is_finite()
        {
            return Err(PhysicsError::NonFinite);
        }
        if desc.density < 0.0
            || desc.friction < 0.0
            || !(0.0..=1.0).contains(&desc.restitution)
            || desc.rolling_resistance < 0.0
        {
            return Err(PhysicsError::InvalidParameter);
        }
        if body_type == BodyType::Dynamic
            && matches!(
                shape.primitive(),
                Shape2d::Segment(_) | Shape2d::ChainSegment(_)
            )
        {
            return Err(PhysicsError::DegenerateShape);
        }

        let local_tf = Transform2 {
            p: desc.local_transform.p,
            q: bodies::validate_rot2(desc.local_transform.q)?,
        };
        let world_tf = body_tf.compose(local_tf);
        let aabb = baryx_geom2d::compute_validated_aabb_2d(&shape, world_tf);

        if !aabb.min.is_finite() || !aabb.max.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok((shape, local_tf, aabb))
    }
}
