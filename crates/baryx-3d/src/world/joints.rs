use super::*;

impl<P: WorldPos3> World3dCore<P> {
    /// Register an immutable cubic Hermite spline path for use with [`PathConstraint3d`].
    pub fn register_path(&mut self, path: Arc<PathConstraintPathHermite3d>) -> Res<PathId> {
        Arc::make_mut(&mut self.s.paths).register(path)
    }
    /// Unregister a spline path that is no longer referenced by any live joint.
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
    /// Update the along-path motor on a live [`JointKind3d::Path`] joint without resetting its
    /// perpendicular rail warm starts or current path fraction.
    pub fn set_path_motor(&mut self, id: JointId, motor: Option<PathMotor3d>) -> Res {
        let mut d = *self.joint_desc(id).ok_or(BAD)?;
        let JointKind3d::Path(pc) = &mut d.kind else {
            return Err(PhysicsError::InvalidParameter);
        };
        pc.motor = motor;
        let checked_pc = *pc;
        d.validate()?;
        let path = self.s.paths.get(checked_pc.path_id).ok_or(BAD)?;
        checked_pc.validate_against_path(path)?;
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
        let initial_phase = if let JointKind3d::Path(pc) = d.kind {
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
        self.s.links.push(Link {
            id,
            desc: d,
            cache: Cache {
                phase: initial_phase,
                ..Default::default()
            },
        });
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
        let j = self.s.links.swap_remove(i);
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
            self.broad.relink = true;
            self.solver.invalidate_plan();
        }
        Ok(())
    }
}
