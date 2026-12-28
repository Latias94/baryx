//! Fixture replacement and removal share mass validation and cache retirement.
use super::*;

// Built on the first destruction in an edit batch. The flat edge space is
// joints, active contacts, then parked contacts. Reverse insertion preserves
// ascending joint free order and contact visitation within each stream.
#[derive(Clone, Debug, Default)]
pub(super) struct RemovalIndex {
    // (active position, first incident edge), indexed by body slot. Empty
    // means invalid. Appends update positions, sorting or contact migration
    // invalidates all links. Joint slots cannot be reused without invalidation.
    heads: Vec<(usize, usize)>,
    next: Vec<[usize; 2]>,
    pub(super) retired: bool,
}
impl RemovalIndex {
    pub(super) fn invalidate(&mut self) {
        self.heads.clear();
    }
    pub(super) fn record_active(&mut self, i: usize, pos: usize) {
        if let Some(head) = self.heads.get_mut(i) {
            head.0 = pos;
        }
    }
    fn link(&mut self, edge: usize, a: BodyId, b: BodyId) {
        for (side, body) in [a, b].into_iter().enumerate() {
            self.next[edge][side] =
                core::mem::replace(&mut self.heads[body.index as usize].1, edge);
        }
    }
}

impl World2d {
    pub(super) fn push_active(&mut self, i: usize) {
        self.removals.record_active(i, self.active.len());
        self.active.push(i);
    }
    pub(super) fn compact_contacts(&mut self) {
        self.removals.invalidate();
        if core::mem::take(&mut self.removals.retired) {
            self.contacts.retain(|c| !c.retired);
            self.sleeping_contacts.retain(|c| !c.retired);
        }
    }
    pub(super) fn copy_live_contacts(
        &self,
        dst: &mut Vec<ContactRecord2d>,
        src: &[ContactRecord2d],
    ) {
        dst.clear();
        if self.removals.retired {
            dst.extend(src.iter().filter(|c| !c.retired).copied());
        } else {
            dst.extend_from_slice(src);
        }
    }
    fn index_body_edges(&mut self) {
        let index = &mut self.removals;
        if !index.heads.is_empty() {
            return;
        }
        index
            .heads
            .resize(self.bodies.len(), (usize::MAX, usize::MAX));
        for (pos, &i) in self.active.iter().enumerate() {
            index.heads[i].0 = pos;
        }
        let joints = self.joints.len();
        index.next.resize(
            joints + self.contacts.len() + self.sleeping_contacts.len(),
            [usize::MAX; 2],
        );
        for (k, c) in self.sleeping_contacts.iter().enumerate().rev() {
            if !c.retired {
                index.link(joints + self.contacts.len() + k, c.body_a, c.body_b);
            }
        }
        for (k, c) in self.contacts.iter().enumerate().rev() {
            if !c.retired {
                index.link(joints + k, c.body_a, c.body_b);
            }
        }
        for (k, j) in self.joints.iter().enumerate().rev() {
            if j.alive {
                index.link(k, j.desc.body_a, j.desc.body_b);
            }
        }
    }
    pub(super) fn remove_body_edges(&mut self, i: usize) {
        self.index_body_edges();
        let (pos, mut edge) =
            core::mem::replace(&mut self.removals.heads[i], (usize::MAX, usize::MAX));
        if pos != usize::MAX {
            // The dirty awake BVH sorts the active set before the next solve.
            self.active.swap_remove(pos);
            if let Some(&moved) = self.active.get(pos) {
                self.removals.record_active(moved, pos);
            }
        }
        while edge != usize::MAX {
            let (a, b, live) = if edge < self.joints.len() {
                let j = &mut self.joints[edge];
                let (a, b) = (j.desc.body_a, j.desc.body_b);
                let live = core::mem::take(&mut j.alive);
                if live {
                    if !j.desc.collide_connected {
                        let other = if a.index as usize == i { b } else { a };
                        let count =
                            &mut self.bodies[other.index as usize].non_colliding_joint_count;
                        *count = count.saturating_sub(1);
                    }
                    if let Some(g) = self.joint_ids.generation_of(edge as u32) {
                        self.joint_ids.free(edge as u32, g);
                    }
                }
                (a, b, live)
            } else {
                let k = edge - self.joints.len();
                let c = if k < self.contacts.len() {
                    &mut self.contacts[k]
                } else {
                    &mut self.sleeping_contacts[k - self.contacts.len()]
                };
                let live = !c.retired;
                if live && c.touching {
                    // finalize_with_pending sorts both streams once at publication.
                    emit_pending_end(&mut self.pending_lifecycle_events, c);
                }
                c.retired = true;
                self.removals.retired = true;
                (c.body_a, c.body_b, live && !c.is_sensor)
            };
            let second = b.index as usize == i;
            edge = self.removals.next[edge][usize::from(second)];
            if live {
                let partner = if second { a } else { b };
                self.wake_body_internal(partner.index as usize);
            }
        }
    }
}

impl World2d {
    /// Detach a fixture and retire its generational handle.
    pub fn detach_shape(&mut self, id: ShapeId) -> Result<(), PhysicsError> {
        self.change_fixture(id, None)
    }
    /// Replace a fixture in place, retaining the handle and clearing its passage policy.
    pub fn replace_shape(&mut self, id: ShapeId, desc: ShapeDesc2d) -> Result<(), PhysicsError> {
        self.change_fixture(id, Some(desc))
    }
    fn change_fixture(
        &mut self,
        id: ShapeId,
        desc: Option<ShapeDesc2d>,
    ) -> Result<(), PhysicsError> {
        if !self.shape_ids.is_valid(id.index, id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        let i = id.index as usize;
        let owner = self.shapes[i].body_id;
        let mut replacement = if let Some(desc) = desc {
            self.prepare_shape(owner, desc)?.0
        } else {
            ShapeRecord2d {
                body_id: owner,
                ..Default::default()
            }
        };
        replacement.attached_at = self.shapes[i].attached_at;
        replacement.next_body_shape = self.shapes[i].next_body_shape;
        // Keep the old link in place for both mass passes, skipping an inactive slot.
        // Detaching or replacing a pure sensor fixture never changes body mass properties,
        // preserving any custom `set_body_mass_properties` override (`LC-03`, matching `attach_shape`).
        let old = core::mem::replace(&mut self.shapes[i], replacement);
        let pure_sensor_edit = old.is_sensor && (!self.shapes[i].alive || self.shapes[i].is_sensor);
        let old_tf = compose_transform_2d(
            self.bodies[owner.index as usize].transform,
            old.local_transform,
        );
        let old_aabb = old.shape.compute_aabb(old_tf);
        if let Err(e) = self.finish_fixture_change(
            id,
            old_aabb,
            pure_sensor_edit,
            pure_sensor_edit
                || (self.shapes[i].alive
                    && self
                        .body_slots
                        .get(owner.index as usize)
                        .is_some_and(|slot| slot.flags() & body_flags::MASS_OVERRIDE != 0)),
        ) {
            self.shapes[i] = old;
            return Err(e);
        }
        self.one_way_count -= usize::from(old.one_way.is_some());
        Ok(())
    }

    // Validate mass before committing any changes beyond the staged fixture itself.
    pub(super) fn finish_fixture_change(
        &mut self,
        id: ShapeId,
        old_aabb: Aabb2,
        pure_sensor_edit: bool,
        keep_mass: bool,
    ) -> Result<(), PhysicsError> {
        let i = id.index as usize;
        let owner = self.shapes[i].body_id;
        let bi = owner.index as usize;
        let mut body = self.bodies[bi];
        let kind = self.body_type(owner).ok_or(PhysicsError::InvalidHandle)?;
        if kind == BodyType::Dynamic && !keep_mass {
            self.recompute_body_mass(
                &mut body,
                &self.shapes[self.bodies[bi].first_shape as usize],
                true,
            )?;
        }
        if !self.shapes[i].alive {
            let next = self.shapes[i].next_body_shape;
            if body.first_shape == id.index {
                body.first_shape = next
            } else {
                let mut cursor = body.first_shape;
                while let Some(s) = self.shapes.get_mut(cursor as usize) {
                    if s.next_body_shape == id.index {
                        s.next_body_shape = next;
                        break;
                    }
                    cursor = s.next_body_shape;
                }
            }
            self.shape_ids.free(id.index, id.generation);
            if !self.compounds.0.is_empty() {
                Arc::make_mut(&mut self.compounds).detach(owner, id);
            }
            if let Some(slot) = self.body_slots.get_mut_pooled(bi, &mut self.slot_pool) {
                slot.shape_count -= 1;
            }
        }
        Arc::make_mut(&mut self.shape_revision);
        body.max_extent = self.compute_body_max_extent(&body);
        self.commit_fixture_mass(owner, body);
        let affected_aabb = if self.shapes[i].alive {
            old_aabb.union(self.shapes[i].aabb)
        } else {
            old_aabb
        };
        let wake_pad = Vec2::splat(max_f32(
            self.config.speculative_distance,
            self.config.linear_slop,
        ));
        let wake_area = Aabb2::new(affected_aabb.min - wake_pad, affected_aabb.max + wake_pad);
        self.passages.retain(|p| {
            p.surface != id && p.trigger != Some(id) && !(p.trigger.is_none() && p.body == owner)
        });
        self.latches.retain(|l| l.a != id && l.b != id);
        self.prune_passages(true);
        if !pure_sensor_edit {
            if kind == BodyType::Static {
                self.wake_shape_contact_neighbors(id);
            } else {
                self.wake_body_internal(bi);
                self.wake_contact_neighbors(owner);
                self.wake_joint_neighbors(owner);
            }
            self.wake_sleepers_in_aabb(wake_area);
        }
        self.resume_contacts();
        for list in [&mut self.contacts, &mut self.sleeping_contacts] {
            list.retain(|c| {
                if c.shape_a != id && c.shape_b != id {
                    return true;
                }
                if !c.retired && c.touching {
                    emit_pending_end(&mut self.pending_lifecycle_events, c)
                }
                false
            });
        }
        self.pending_lifecycle_events.sort_canonical();
        self.stage_shape(id.index);
        self.publish_edits();
        if kind == BodyType::Static {
            self.static_bvh_dirty = true
        } else if !body.awake && pure_sensor_edit {
            self.sleeping_bvh_dirty = true;
        } else {
            self.awake_bvh_dirty = true
        }
        Ok(())
    }
}
#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Retire a fixture and its passage policy.
    pub fn detach_shape(&mut self, id: ShapeId) -> Result<(), PhysicsError> {
        self.inner.detach_shape(id)
    }
    /// Replace a fixture, keeping the shape handle.
    pub fn replace_shape(&mut self, id: ShapeId, d: ShapeDesc2d) -> Result<(), PhysicsError> {
        self.inner.replace_shape(id, d)
    }

    /// Validate configuration before creating a hybrid world.
    pub fn try_with_config(g: Vec2, c: SolverConfig) -> Result<Self, PhysicsError> {
        Self::try_with_origin(DVec2::ZERO, g, c)
    }
    /// Create a body with a position relative to the current origin.
    pub fn create_body(&mut self, d: BodyDesc2d) -> Result<BodyId, PhysicsError> {
        self.create_body_f64(self.origin.offset(d.position), d)
    }
    /// Teleport to an authoritative position.
    pub fn set_body_transform(
        &mut self,
        id: BodyId,
        t: WorldTransform2F64,
    ) -> Result<(), PhysicsError> {
        self.set_body_transform_f64(id, t)
    }
    /// Authoritative position and orientation.
    pub fn body_transform(&self, id: BodyId) -> Option<WorldTransform2F64> {
        self.body_transform_f64(id)
    }
    /// Assign velocity in world axes.
    pub fn set_body_velocity(&mut self, id: BodyId, v: Vec2, a: f32) -> Result<(), PhysicsError> {
        self.inner.set_body_velocity(id, v, a)
    }
    /// Apply a force at the center of mass.
    pub fn apply_force(&mut self, id: BodyId, v: Vec2) -> Result<(), PhysicsError> {
        self.inner.apply_force(id, v)
    }
    /// Apply a linear impulse.
    pub fn apply_impulse(&mut self, id: BodyId, v: Vec2) -> Result<(), PhysicsError> {
        self.inner.apply_impulse(id, v)
    }
    /// Apply a world-space impulse at an authoritative world point.
    pub fn apply_impulse_at_point(
        &mut self,
        id: BodyId,
        impulse: Vec2,
        world_point: DVec2,
    ) -> Result<(), PhysicsError> {
        if !world_point.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let i = self.inner.dynamic_index(id)?;
        let b = &self.inner.bodies[i];
        let arm =
            world_point.sub_to_f32(self.world_positions[i]) - b.transform.q.rotate(b.local_center);
        self.inner.apply_impulse_with_arm(id, impulse, arm)
    }
    /// Apply a continuous scalar torque for the next step.
    pub fn apply_torque(&mut self, id: BodyId, torque: f32) -> Result<(), PhysicsError> {
        self.inner.apply_torque(id, torque)
    }
    /// Apply an instantaneous angular impulse.
    pub fn apply_angular_impulse(&mut self, id: BodyId, impulse: f32) -> Result<(), PhysicsError> {
        self.inner.apply_angular_impulse(id, impulse)
    }
    /// Wake a live body and its sleeping island.
    pub fn wake_body(&mut self, id: BodyId) -> Result<(), PhysicsError> {
        self.inner.wake_body(id)
    }
    /// Put a dynamic body's island to sleep (`sleeping == true`) or wake it (`sleeping == false`).
    pub fn set_body_sleeping(&mut self, id: BodyId, sleeping: bool) -> Result<(), PhysicsError> {
        self.inner.set_body_sleeping(id, sleeping)
    }
    /// Wake every sleeping body currently touching or jointed to `id`.
    pub fn wake_touching(&mut self, id: BodyId) -> Result<(), PhysicsError> {
        self.inner.wake_touching(id)
    }
    /// Set acceleration due to gravity.
    pub fn set_gravity(&mut self, g: Vec2) -> Result<(), PhysicsError> {
        self.inner.set_gravity(g)
    }
}
// Preserve read-only local-space APIs alongside the authoritative f64 queries.
#[cfg(feature = "f64-world")]
impl core::ops::Deref for World2dF64 {
    type Target = World2d;
    fn deref(&self) -> &World2d {
        &self.inner
    }
}

impl World2d {
    // Preserve the handle, passage policy and all unrelated fixture fields.
    fn edit_fixture(
        &mut self,
        id: ShapeId,
        affects_mass: bool,
        edit: impl FnOnce(&mut ShapeDesc2d),
    ) -> Result<(), PhysicsError> {
        let mut desc = self.shape(id).ok_or(PhysicsError::InvalidHandle)?;
        edit(&mut desc);
        let i = id.index as usize;
        let s = &self.shapes[i];
        if desc.is_sensor && s.one_way.is_some() {
            return Err(PhysicsError::InvalidParameter);
        }
        let bi = s.body_id.index as usize;
        if self.bodies[bi].quarantined {
            return Err(PhysicsError::NonFinite);
        }
        let desc_pose_unchanged = desc.local_transform == s.local_transform;
        let mut next = self.prepare_shape(s.body_id, desc)?.0;
        next.attached_at = s.attached_at;
        if desc_pose_unchanged {
            next.local_transform = s.local_transform;
            next.aabb = s.shape.compute_aabb(compose_transform_2d(
                self.bodies[bi].transform,
                s.local_transform,
            ));
        }
        next.one_way = s.one_way;
        next.next_body_shape = s.next_body_shape;
        let pure_sensor_edit = s.is_sensor && next.is_sensor;
        let keep_mass = !affects_mass || pure_sensor_edit;
        let old_bounds = s.shape.compute_aabb(compose_transform_2d(
            self.bodies[bi].transform,
            s.local_transform,
        ));
        let old = core::mem::replace(&mut self.shapes[i], next);
        if let Err(error) = self.finish_fixture_change(id, old_bounds, pure_sensor_edit, keep_mass)
        {
            self.shapes[i] = old;
            return Err(error);
        }
        Ok(())
    }
    /// Move a fixture relative to its owner, retaining its one-way policy.
    pub fn set_shape_local_transform(
        &mut self,
        id: ShapeId,
        t: Transform2,
    ) -> Result<(), PhysicsError> {
        self.edit_fixture(id, true, |d| d.local_transform = t)
    }
    /// Replace collision masks without recomputing mass.
    pub fn set_shape_filter(
        &mut self,
        id: ShapeId,
        f: baryx_foundation::bvh::CollisionFilter,
    ) -> Result<(), PhysicsError> {
        self.edit_fixture(id, false, |d| d.filter = f)
    }
    /// Change sensor participation. Clear one-way behavior before enabling a sensor.
    pub fn set_shape_sensor(&mut self, id: ShapeId, sensor: bool) -> Result<(), PhysicsError> {
        if self.shape_ids.is_valid(id.index, id.generation)
            && self.shapes[id.index as usize].is_sensor == sensor
        {
            return Ok(());
        }
        self.edit_fixture(id, true, |d| d.is_sensor = sensor)
    }
    /// Change density, recomputing mass only for solid fixtures.
    pub fn set_shape_density(&mut self, id: ShapeId, density: f32) -> Result<(), PhysicsError> {
        self.edit_fixture(id, true, |d| d.density = density)
    }
    /// Update conveyor speed without retiring contacts.
    pub fn set_shape_tangent_speed(&mut self, id: ShapeId, speed: f32) -> Result<(), PhysicsError> {
        let s = self.shape(id).ok_or(PhysicsError::InvalidHandle)?;
        self.set_shape_material(id, s.friction, s.restitution, s.rolling_resistance, speed)
    }
}
