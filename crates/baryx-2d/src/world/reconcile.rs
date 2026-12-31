//! Authoritative corrections and read-only checkpoint queries.
use super::*;
use crate::OverThresholdAction;
use baryx_foundation::math::atan2;

// Empty directory handles let expired slots detach without allocating a new Arc.
#[derive(Clone, Debug, Default)]
pub(super) struct EmptyRoots<Pos: WorldPos2> {
    bodies: BodyStore<Pos>,
    slots: PagedCowVec<BodySlot, 256>,
    joints: Arc<Vec<JointRecord2d>>,
    compounds: Arc<compound::Bindings>,
    sleeping_contacts: storage::SharedRows<ContactRecord2d>,
    users: PagedCowVec<u64, 512>,
    ignored: baryx_core::IgnoredPairs,
}

impl<Pos: WorldPos2> World2dCoreSnapshot<Pos> {
    fn body(&self, id: BodyId) -> Option<&BodyData2d> {
        if !self.valid || !self.body_ids.is_valid(id.index, id.generation) {
            return None;
        }
        self.bodies.get(id.index as usize)
    }
    /// Captured simulation tick, or zero for an empty slot.
    pub fn tick(&self) -> u64 {
        self.step_index
    }
    /// Captured linear and angular velocity.
    pub fn body_velocity(&self, id: BodyId) -> Option<(Vec2, f32)> {
        let b = self.body(id)?;
        Some((b.lin_vel, b.ang_vel))
    }
    /// Captured awake membership.
    pub fn is_body_awake(&self, id: BodyId) -> Option<bool> {
        Some(self.body(id)?.awake)
    }
    /// Captured pose of this exact generation in the world's authoritative precision.
    pub fn body_transform(&self, id: BodyId) -> Option<Pos::Transform> {
        Pos::snapshot_pose(self, id)
    }
    /// Compare this generation with the current world without restoring it.
    pub fn body_change_flags(&self, current: &World2dCore<Pos>, id: BodyId) -> BodyChangeFlags {
        BodyChangeFlags::between(
            self.body_transform(id)
                .and_then(|p| Some((p, self.body_velocity(id)?, self.is_body_awake(id)?))),
            current
                .body_transform(id)
                .and_then(|p| Some((p, current.body_velocity(id)?, current.is_body_awake(id)?))),
        )
    }
}
impl World2dSnapshot {
    pub(super) fn f32_body_transform(&self, id: BodyId) -> Option<Transform2> {
        Some(self.body(id)?.transform)
    }
}
#[cfg(feature = "f64-world")]
impl World2dF64Snapshot {
    pub(super) fn f64_body_transform(&self, id: BodyId) -> Option<WorldTransform2F64> {
        let q = self.body(id)?.transform.q;
        Some(WorldTransform2F64 {
            p: self.bodies.position(id.index as usize),
            q,
        })
    }
}
impl<Pos: WorldPos2> storage::World2d<Pos> {
    /// Invalidate an evicted checkpoint and release shared directories. The 2D
    /// engine uses reference-counted pages without a fixed page budget. Hot
    /// buffers and immutable geometry remain available for the next capture.
    pub fn recycle_snapshot(&mut self, snap: &mut World2dCoreSnapshot<Pos>) {
        snap.valid = false;
        snap.step_index = 0;
        snap.body_slots
            .restore_from_pooled(&self.empty_roots.slots, &mut self.slot_pool);
        snap.body_user_data
            .restore_from_pooled(&self.empty_roots.users, &mut self.user_pool);
        snap.joints.clone_from(&self.empty_roots.joints);
        snap.compounds.clone_from(&self.empty_roots.compounds);
        snap.sleeping_contacts
            .clone_from(&self.empty_roots.sleeping_contacts);
        snap.ignored.clone_from(&self.empty_roots.ignored);
        self.empty_roots.bodies.copy_into(&mut snap.bodies);
    }
    fn reconcile_local(
        &mut self,
        id: BodyId,
        pose: Transform2,
        absolute: Option<DVec2>,
        delta: DVec2,
        velocity: (Vec2, f32),
        policy: ReconcilePolicy,
    ) -> Result<ReconcileOutcome, PhysicsError> {
        policy.validate()?;
        let i = id.index as usize;
        let slot = self.body_slots.get(i).ok_or(PhysicsError::InvalidHandle)?;
        let b = &self.bodies[i];
        if slot.body_type() == BodyType::Static || b.disabled || b.quarantined {
            return Err(PhysicsError::InvalidParameter);
        }
        let (v, w) = velocity;
        if !pose.p.is_finite() || !pose.q.is_finite() || !v.is_finite() || !w.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let q = if pose.q == b.transform.q {
            pose.q
        } else {
            bodies::validate_rot2(pose.q)?
        };
        self.validate_pose_bounds(
            i,
            pose.p,
            q,
            absolute.map(|p| (p.into(), self.local_origin())),
            false,
        )?;
        let center = pose.p + q.rotate(b.local_center);
        if !center.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let (v, w) = b.constrained_velocity(slot.body_type(), slot.flags(), v, w);
        let rot = b.transform.q.inv_mul(q);
        let moved = delta != DVec2::ZERO || q != b.transform.q;
        if !policy.allows_soft(
            delta.x * delta.x + delta.y * delta.y,
            abs_f32(atan2(rot.sin, rot.cos)),
        ) {
            if policy.on_exceed_threshold == OverThresholdAction::RejectWithoutMutation {
                return Ok(ReconcileOutcome::ExceededThreshold);
            }
            self.local_sync_body_transform(id, pose, absolute, true)?;
            for c in self.contacts.iter_mut().chain(&mut self.sleeping_contacts) {
                if !c.retired && (c.body_a == id || c.body_b == id) {
                    if c.touching {
                        emit_pending_end(&mut self.pending_lifecycle_events, c);
                    }
                    c.retired = true;
                    self.removals.retired = true;
                }
            }
            self.count_parked();
            self.set_body_velocity(id, v, w)?;
            return Ok(ReconcileOutcome::Teleported);
        }
        let wake = !policy.preserve_sleep
            || (v - b.lin_vel).length() > policy.wake_velocity_threshold
            || abs_f32(w - b.ang_vel) > policy.wake_velocity_threshold;
        if !moved
            && ((b.awake && v == b.lin_vel && w == b.ang_vel) || (!b.awake && !wake))
            && self.target(id).is_none()
        {
            return Ok(ReconcileOutcome::Skipped);
        }
        if wake {
            self.wake_body_internal(i);
        }
        self.cancel_target(id);
        let old_transform = self.bodies.fixture_frame(i, self.local_origin(), false);
        if let Some(p) = absolute {
            self.bodies.set_position(i, p);
        }

        let b = &mut self.bodies[i];
        if moved {
            b.reset_sleep();
            b.transform = Transform2 { p: pose.p, q };
            b.world_center = center;
            if b.awake {
                self.awake_bvh_dirty = true;
            }
        }
        if moved && !b.awake {
            if b.non_colliding_joint_count > 0 {
                self.refresh_joints();
            }
            // Only this body's leaves are stale, and the overlap test excludes them.
            let needs_wake = self.soft_reconciled_sleeper_needs_wake(id, i, old_transform);
            self.sleeping_bvh_dirty = true;
            if needs_wake {
                self.wake_body_internal(i);
            }
        }
        // Geometry may have woken a sleeper even below the velocity threshold.
        if self.bodies[i].awake {
            let b = &mut self.bodies[i];
            b.lin_vel = v;
            b.ang_vel = w;
        }
        if moved {
            self.stage_body(i);
        }
        Ok(ReconcileOutcome::SoftReconciled)
    }

    /// Checks whether a soft-reconciled sleeping dynamic body transitioned any sensor overlap,
    /// lost contact with a support, penetrated an existing support deeper than before (beyond `linear_slop`), or struck a new
    /// static/sleeping collider.
    fn soft_reconciled_sleeper_needs_wake(
        &self,
        id: BodyId,
        bi: usize,
        old_transform: precision::FixtureFrame,
    ) -> bool {
        let slop = self.config.linear_slop;
        // 1. Check existing parked/active contacts & sensors incident to `id`.
        for c in self.sleeping_contacts.iter().chain(&self.contacts) {
            if c.retired || (c.body_a != id && c.body_b != id) {
                continue;
            }
            let sa = &self.shapes[c.key.shape_a as usize];
            let sb = &self.shapes[c.key.shape_b as usize];
            if !sa.alive || !sb.alive {
                continue;
            }
            let (tf_a, tf_b) =
                self.bodies
                    .pair_fixture_transforms(sa, sb, self.local_origin(), false);
            let m = collide_validated_shapes_2d(
                &sa.shape,
                tf_a,
                &sb.shape,
                tf_b,
                if c.is_sensor { 0.0 } else { slop },
            );
            if c.is_sensor {
                let touching = m.point_count > 0 && m.points().iter().any(|p| p.separation <= 0.0);
                if touching != c.touching {
                    return true;
                }
            } else {
                let new_min_sep = m
                    .points()
                    .iter()
                    .map(|p| p.separation)
                    .fold(f32::INFINITY, min_f32);
                if c.touching && new_min_sep > slop {
                    return true;
                }
                if new_min_sep < -slop {
                    let prior = |s: &ShapeRecord2d| {
                        if s.body_id == id {
                            old_transform
                        } else {
                            self.bodies.fixture_frame(
                                s.body_id.index as usize,
                                self.local_origin(),
                                false,
                            )
                        }
                    };
                    let (a, b) = (prior(sa), prior(sb));
                    let (old_tf_a, old_tf_b) = if Pos::DOUBLE {
                        let (_, ta, tb) = a.relative_pair(sa, b, sb);
                        (ta, tb)
                    } else {
                        (a.compose(sa.local_transform), b.compose(sb.local_transform))
                    };
                    let old_m =
                        collide_validated_shapes_2d(&sa.shape, old_tf_a, &sb.shape, old_tf_b, slop);
                    let old_min_sep = old_m
                        .points()
                        .iter()
                        .map(|p| p.separation)
                        .fold(f32::INFINITY, min_f32);
                    if new_min_sep < min_f32(old_min_sep - 1.0e-4, -slop) {
                        return true;
                    }
                }
            }
        }
        // 2. Check for new overlaps against static or sleeping bodies at the updated pose.
        let body = &self.bodies[bi];
        let pad = Vec2::splat(slop);
        let has_existing = |key: ContactKey2d| {
            self.sleeping_contacts
                .iter()
                .chain(&self.contacts)
                .any(|c| !c.retired && c.key == key)
        };
        let mut s_id = body.first_shape;
        while let Some(s) = self.shapes.get(s_id as usize) {
            if !s.alive {
                s_id = s.next_body_shape;
                continue;
            }
            let query_aabb = if Pos::DOUBLE {
                let q = body.transform.q * s.local_transform.q;
                let bounds = baryx_geom2d::compute_validated_aabb_2d(
                    &s.shape,
                    Transform2 { p: Vec2::ZERO, q },
                );
                Aabb2::from_f64_offset(
                    Aabb2::new(bounds.min - pad, bounds.max + pad),
                    self.fixture_offset(s, self.local_origin()),
                )
            } else {
                let bounds =
                    baryx_geom2d::compute_validated_aabb_2d(&s.shape, self.fixture_transform(s));
                Aabb2::new(bounds.min - pad, bounds.max + pad)
            };
            let test_other = |other: u32| -> bool {
                let o = &self.shapes[other as usize];
                let oj = o.body_id.index as usize;
                if !o.alive
                    || oj == bi
                    || !s.filter.matches(o.filter)
                    || self.ignored.contains(id, o.body_id)
                {
                    return false;
                }
                let ob = &self.bodies[oj];
                if ob.disabled || ob.quarantined || (ob.awake && !s.is_sensor && !o.is_sensor) {
                    return false;
                }
                if body.non_colliding_joint_count > 0
                    && ob.non_colliding_joint_count > 0
                    && self
                        .excluded_joints
                        .binary_search(&(
                            id.index.min(o.body_id.index),
                            id.index.max(o.body_id.index),
                        ))
                        .is_ok()
                {
                    return false;
                }
                let key = ContactKey2d::new(s_id, other);
                if has_existing(key) {
                    return false;
                }
                let (tf_s, tf_o) =
                    self.bodies
                        .pair_fixture_transforms(s, o, self.local_origin(), false);
                let is_sensor = s.is_sensor || o.is_sensor;
                let m = collide_validated_shapes_2d(
                    &s.shape,
                    tf_s,
                    &o.shape,
                    tf_o,
                    if is_sensor { 0.0 } else { slop },
                );
                if is_sensor {
                    m.point_count > 0 && m.points().iter().any(|p| p.separation <= 0.0)
                } else {
                    m.point_count > 0 && m.points().iter().any(|p| p.separation <= slop)
                }
            };
            {
                let mut hit = false;
                self.visit_aabb_layers(contacts::LAYER_ALL, query_aabb, s.filter, |other| {
                    if !hit && test_other(other) {
                        hit = true;
                    }
                });
                if hit {
                    return true;
                }
            }
            s_id = s.next_body_shape;
        }
        false
    }
    fn reconcile_exceeds_threshold_local(
        &self,
        id: BodyId,
        pose: Transform2,
        absolute: Option<DVec2>,
        delta: DVec2,
        velocity: (Vec2, f32),
        policy: ReconcilePolicy,
    ) -> Result<bool, PhysicsError> {
        policy.validate()?;
        let i = id.index as usize;
        let slot = self.body_slots.get(i).ok_or(PhysicsError::InvalidHandle)?;
        let b = &self.bodies[i];
        if slot.body_type() == BodyType::Static || b.disabled || b.quarantined {
            return Err(PhysicsError::InvalidParameter);
        }
        let (v, w) = velocity;
        if !pose.p.is_finite() || !pose.q.is_finite() || !v.is_finite() || !w.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let q = if pose.q == b.transform.q {
            pose.q
        } else {
            bodies::validate_rot2(pose.q)?
        };
        self.validate_pose_bounds(
            i,
            pose.p,
            q,
            absolute.map(|p| (p.into(), self.local_origin())),
            false,
        )?;
        let center = pose.p + q.rotate(b.local_center);
        if !center.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let rot = b.transform.q.inv_mul(q);
        Ok(!policy.allows_soft(
            delta.x * delta.x + delta.y * delta.y,
            abs_f32(atan2(rot.sin, rot.cos)),
        ))
    }

    /// Apply a correction and an optional authoritative sleep decision atomically.
    /// A sleeping body has zero velocity. None keeps the policy's normal wake rules.
    ///
    /// When [`ReconcilePolicy::on_exceed_threshold`] is [`OverThresholdAction::RejectWithoutMutation`]
    /// and the authoritative delta exceeds soft tolerances, returns
    /// [`ReconcileOutcome::ExceededThreshold`] without mutating the body or capturing a rollback
    /// snapshot.
    pub fn reconcile_body_state_with_sleep(
        &mut self,
        id: BodyId,
        pose: Pos::Transform,
        lin_vel: Vec2,
        ang_vel: f32,
        mut policy: ReconcilePolicy,
        authoritative_sleeping: Option<bool>,
    ) -> Result<ReconcileOutcome, PhysicsError> {
        let Some(sleep) = authoritative_sleeping else {
            return self.reconcile_body_state(id, pose, lin_vel, ang_vel, policy);
        };
        if !sleep {
            policy.preserve_sleep = false;
            return self.reconcile_body_state(id, pose, lin_vel, ang_vel, policy);
        }
        if policy.on_exceed_threshold == OverThresholdAction::RejectWithoutMutation
            && Pos::reconcile_exceeds_threshold(self, id, pose, lin_vel, ang_vel, policy)?
        {
            return Ok(ReconcileOutcome::ExceededThreshold);
        }
        let mut checkpoint = self
            .reconcile_checkpoint
            .take()
            .unwrap_or_else(|| Box::new(rollback::CoreCheckpoint2d::default()));
        let result = self.try_core_transaction(&mut checkpoint, |world| {
            let outcome = world.reconcile_body_state(id, pose, lin_vel, ang_vel, policy)?;
            if outcome == ReconcileOutcome::ExceededThreshold {
                return Ok(outcome);
            }
            let changed = world.is_body_awake(id) == Some(true);
            world.set_body_sleeping(id, true)?;
            Ok(if changed && outcome == ReconcileOutcome::Skipped {
                ReconcileOutcome::SoftReconciled
            } else {
                outcome
            })
        });
        self.reconcile_checkpoint = Some(checkpoint);
        result
    }

    /// Apply an authoritative pose and velocities to a live movable body. Small
    /// corrections retain contact impulses. Call [Self::sync_queries] after edits.
    pub fn reconcile_body_state(
        &mut self,
        id: BodyId,
        pose: Pos::Transform,
        lin_vel: Vec2,
        ang_vel: f32,
        policy: ReconcilePolicy,
    ) -> Result<ReconcileOutcome, PhysicsError> {
        Pos::reconcile(self, id, pose, lin_vel, ang_vel, policy)
    }
}
impl World2d {
    pub(super) fn reconcile_body_state_f32(
        &mut self,
        id: BodyId,
        pose: Transform2,
        lin_vel: Vec2,
        ang_vel: f32,
        policy: ReconcilePolicy,
    ) -> Result<ReconcileOutcome, PhysicsError> {
        let old = self.body_transform(id).ok_or(PhysicsError::InvalidHandle)?;
        let delta = DVec2::from(pose.p) - DVec2::from(old.p);
        self.reconcile_local(id, pose, None, delta, (lin_vel, ang_vel), policy)
    }
    pub(super) fn reconcile_exceeds_threshold_f32(
        &self,
        id: BodyId,
        pose: Transform2,
        lin_vel: Vec2,
        ang_vel: f32,
        policy: ReconcilePolicy,
    ) -> Result<bool, PhysicsError> {
        let old = self.body_transform(id).ok_or(PhysicsError::InvalidHandle)?;
        let delta = DVec2::from(pose.p) - DVec2::from(old.p);
        self.reconcile_exceeds_threshold_local(id, pose, None, delta, (lin_vel, ang_vel), policy)
    }
}

#[cfg(feature = "f64-world")]
impl World2dF64 {
    pub(super) fn reconcile_body_state_f64(
        &mut self,
        id: BodyId,
        pose: WorldTransform2F64,
        lin_vel: Vec2,
        ang_vel: f32,
        policy: ReconcilePolicy,
    ) -> Result<ReconcileOutcome, PhysicsError> {
        self.body_transform_f64(id)
            .ok_or(PhysicsError::InvalidHandle)?;
        let local = Transform2 {
            p: pose.p.sub_to_f32(self.origin),
            q: pose.q,
        };
        self.reconcile_local(
            id,
            local,
            Some(precision::canonical_position(pose.p)),
            precision::WidePosition2d::from(pose.p)
                .relative(self.bodies.history(id.index as usize).current),
            (lin_vel, ang_vel),
            policy,
        )
    }
    pub(super) fn reconcile_exceeds_threshold_f64(
        &self,
        id: BodyId,
        pose: WorldTransform2F64,
        lin_vel: Vec2,
        ang_vel: f32,
        policy: ReconcilePolicy,
    ) -> Result<bool, PhysicsError> {
        self.body_transform_f64(id)
            .ok_or(PhysicsError::InvalidHandle)?;
        let local = Transform2 {
            p: pose.p.sub_to_f32(self.origin),
            q: pose.q,
        };
        self.reconcile_exceeds_threshold_local(
            id,
            local,
            Some(precision::canonical_position(pose.p)),
            precision::WidePosition2d::from(pose.p)
                .relative(self.bodies.history(id.index as usize).current),
            (lin_vel, ang_vel),
            policy,
        )
    }
}
