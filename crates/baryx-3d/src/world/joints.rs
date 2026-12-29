use super::*;

impl<P: WorldPos3> World3dCore<P> {
    /// Register an immutable cubic Hermite spline path (control points in `m`) for use with
    /// [`PathConstraint3d`].
    ///
    /// # Errors
    /// - [`PhysicsError::CapacityExceeded`] if the path ID pool or backing registry cannot grow.
    pub fn register_path(&mut self, path: Arc<PathConstraintPathHermite3d>) -> Res<PathId> {
        Arc::make_mut(&mut self.s.paths).register(path)
    }
    /// Unregister a spline path that is no longer referenced by any live joint.
    ///
    /// # Errors
    /// - [`PhysicsError::InvalidHandle`] if `id` is not a currently registered path handle.
    /// - [`PhysicsError::InvalidParameter`] if any live awake or sleeping [`JointKind3d::Path`]
    ///   joint still references `id`.
    pub fn unregister_path(&mut self, id: PathId) -> Res {
        if self.s.paths.get(id).is_none() {
            return Err(BAD);
        }
        let in_use = self
            .s
            .links
            .iter()
            .chain(
                self.s
                    .sets
                    .sleeping_directory()
                    .iter()
                    .flatten()
                    .flat_map(|slab| &slab.joints),
            )
            .any(|j| matches!(j.desc.kind, JointKind3d::Path(pc) if pc.path_id == id));
        if in_use {
            return Err(PhysicsError::InvalidParameter);
        }
        Arc::make_mut(&mut self.s.paths).unregister(id)
    }
    /// Look up a registered cubic Hermite spline path by handle.
    pub fn path(&self, id: PathId) -> Option<&Arc<PathConstraintPathHermite3d>> {
        self.s.paths.get(id)
    }
    /// Update the along-path motor (`target_speed` in `m/s`, `max_force` in `N`, `frequency` in
    /// `Hz`) on a live [`JointKind3d::Path`] joint without resetting its perpendicular rail warm
    /// starts or current path fraction.
    ///
    /// # Errors
    /// - [`PhysicsError::InvalidHandle`] if `id` is not a live joint handle or its path handle is
    ///   missing.
    /// - [`PhysicsError::InvalidParameter`] if `id` is not a [`JointKind3d::Path`] joint or the
    ///   new motor parameters (such as negative `max_force`, non-positive `frequency`, or
    ///   out-of-range `target_fraction`) fail validation against the registered path.
    /// - [`PhysicsError::NonFinite`] if any motor parameter is `NaN` or infinite.
    /// - [`PhysicsError::CapacityExceeded`] if waking either connected sleeping island exceeds
    ///   reserved rollback capacity.
    pub fn set_path_motor(&mut self, id: JointId, motor: Option<PathMotor3d>) -> Res {
        let mut d = *self.joint_desc(id).ok_or(BAD)?;
        let JointKind3d::Path(pc) = &mut d.kind else {
            return Err(PhysicsError::InvalidParameter);
        };
        pc.motor = motor;
        d.validate()?;
        if let JointKind3d::Path(pc) = &mut d.kind {
            let path = self.s.paths.get(pc.path_id).ok_or(BAD)?;
            pc.validate_against_path(path)?;
        }
        self.preflight_wake(d.body_a)?;
        self.preflight_wake(d.body_b)?;
        self.wake_body(d.body_a)?;
        self.wake_body(d.body_b)?;
        let idx = self.joint_index(id)?;
        let link = &mut self.s.links[idx];
        link.desc.kind = d.kind;
        if motor.is_none() {
            link.cache.rows[2] = 0.0;
        }
        Ok(())
    }
    /// Returns the last solved path fraction for a live [`JointKind3d::Path`] joint.
    pub fn path_joint_fraction(&self, id: JointId) -> Option<f32> {
        self.s
            .links
            .iter()
            .chain(
                self.s
                    .sets
                    .sleeping_directory()
                    .iter()
                    .flatten()
                    .flat_map(|slab| &slab.joints),
            )
            .find(|j| j.id == id && matches!(j.desc.kind, JointKind3d::Path(_)))
            .map(|j| j.cache.phase)
    }

    /// Validate both endpoints and insert a joint.
    pub fn create_joint(&mut self, mut d: JointDesc3d) -> Res<JointId> {
        d.validate()?;
        let sa = self.s.slot(d.body_a)?;
        let sb = self.s.slot(d.body_b)?;
        let initial_phase = if let JointKind3d::Path(pc) = &mut d.kind {
            let path = self.s.paths.get(pc.path_id).ok_or(BAD)?;
            pc.validate_against_path(path)?;
            let ba = self.s.sim(sa);
            let bb = self.s.sim(sb);
            let qa = ba.rotation * d.frame.local_rot_a;
            let delta = bb.position.sub_to_f32(ba.position)
                + bb.rotation.rotate(d.frame.local_anchor_b)
                - ba.rotation.rotate(d.frame.local_anchor_a);
            path.closest_point(qa.inv_rotate(delta), 0.0)
        } else {
            0.0
        };
        self.preflight_wake(d.body_a)?;
        self.preflight_wake(d.body_b)?;
        self.wake_body(d.body_a)?;
        self.wake_body(d.body_b)?;
        let (i, g) = Arc::make_mut(&mut self.s.ids).joint.try_alloc()?;
        let id = JointId::from_raw(i, g);
        self.broad.relink = true;
        self.broad.link_order = Default::default();
        let pos = self.s.links.partition_point(|j| j.id < id);
        self.s.links.insert(
            pos,
            Link {
                id,
                desc: d,
                cache: Cache {
                    phase: initial_phase,
                    ..Default::default()
                },
            },
        );
        Ok(id)
    }
    pub(super) fn joint_index(&mut self, id: JointId) -> Res<usize> {
        if !self.s.ids.joint.is_valid(id.index, id.generation) {
            return Err(BAD);
        }
        if let Some(b) = self
            .s
            .sets
            .sleeping_directory()
            .iter()
            .flatten()
            .find_map(|s| s.joints.iter().find(|j| j.id == id).map(|_| s.bodies[0].id))
        {
            self.wake_body(b)?;
        }
        self.s.links.iter().position(|j| j.id == id).ok_or(BAD)
    }
    /// Retire a joint.
    pub fn destroy_joint(&mut self, id: JointId) -> Res {
        let i = self.joint_index(id)?;
        self.broad.link_order = Default::default();
        let j = self.s.links.remove(i);
        self.unlink(j.desc.body_a, j.desc.body_b);
        Arc::make_mut(&mut self.s.ids)
            .joint
            .free(id.index, id.generation);
        Ok(())
    }
    /// Toggle endpoint collision suppression.
    pub fn set_joint_collide_connected(&mut self, id: JointId, v: bool) -> Res {
        let i = self.joint_index(id)?;
        let d = self.s.links[i].desc;
        if d.collide_connected != v {
            self.preflight_wake(d.body_a)?;
            self.preflight_wake(d.body_b)?;
            self.wake_body(d.body_a)?;
            self.wake_body(d.body_b)?;
            self.s.links[i].desc.collide_connected = v;
            self.broad.link_order.suppressed_dirty = true;
            self.broad.relink = true;
            self.solver.invalidate_plan();
        }
        Ok(())
    }
}
