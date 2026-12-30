//! Regression tests for transactional edits, sleep, and hybrid precision.
use baryx_2d::{foundation::hash::CanonicalHasher, *};

const DT: f32 = 1. / 60.;
fn world() -> World2d {
    World2d::try_with_config(Vec2::ZERO, Default::default()).unwrap()
}
fn disk() -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()))
}
fn at(x: f32) -> Transform2 {
    Transform2 {
        p: Vec2::X * x,
        q: Rot2::IDENTITY,
    }
}

#[derive(Clone)]
struct Counter([BodyId; 1], u8);
impl UserConstraint2d for Counter {
    fn prevents_sleep(&self) -> bool {
        false
    }
    fn jacobian(&self, _: usize, _: BodyId) -> (Vec2, f32) {
        (Vec2::X, 0.)
    }
    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u32(self.1.into());
        Ok(())
    }
}
impl UserConstraint for Counter {
    fn bodies(&self) -> &[BodyId] {
        &self.0
    }
    fn prepare_step(&mut self, _: &mut ConstraintStageContext<'_>) {
        self.1 += 1;
    }
    fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        if ctx.step == 2 {
            ctx.rows_mut()[0].impulse = 0.25;
        }
    }
}

#[test]
fn alternating_captures_reuse_filtered_sleeping_contacts() {
    crate::measure();
    let mut a = world();
    let mut supports = Vec::new();
    for x in [0., 4.] {
        let p = Vec2::X * x;
        let support = a.create_body(BodyDesc2d::static_at(p)).unwrap();
        let ball = a.create_body(BodyDesc2d::dynamic_at(p + Vec2::Y)).unwrap();
        a.attach_shape(support, disk()).unwrap();
        a.attach_shape(ball, disk()).unwrap();
        supports.push((support, ball));
    }
    a.step(DT).unwrap();
    for &(_, ball) in &supports {
        a.set_body_sleeping(ball, true).unwrap();
    }
    let mut b = a.clone();
    b.destroy_body(supports[0].0).unwrap();
    let mut slot = World2dSnapshot::default();
    let mut capture = || {
        a.capture_snapshot(&mut slot);
        b.capture_snapshot(&mut slot);
    };
    for _ in 0..4 {
        capture();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..64 {
        capture();
    }
    assert_eq!(crate::ALLOC.counts(), before);
    a.restore_snapshot(&slot).unwrap();
    assert_eq!(diff_world_state_2d(&a, &b), None);
}

#[test]
fn failed_world_replacement_preserves_constraint_handles() {
    crate::measure();
    let mut w = world();
    let id = w.create_body(BodyDesc2d::default()).unwrap();
    let key = w.register_user_constraint(Counter([id], 7)).unwrap();
    let mut empty = Vec::new();
    world().encode_binary_state(&mut empty).unwrap();
    let result: Result<(), _> = w.try_sync_transaction(|trial| {
        trial.decode_binary_state(&empty)?;
        Err(PhysicsError::InvalidParameter)
    });
    assert_eq!(
        result,
        Err(baryx_2d::TransactionError::Operation(
            PhysicsError::InvalidParameter
        ))
    );
    assert_eq!(w.user_constraint::<Counter>(key).unwrap().1, 7);
}

#[test]
fn ignored_pair_diff_includes_layer_mask() {
    crate::measure();
    let mut a = world();
    let i = a.create_body(BodyDesc2d::default()).unwrap();
    let j = a.create_body(BodyDesc2d::default()).unwrap();
    let mut b = a.clone();
    a.ignore_pair_in_layer(i, j, 1).unwrap();
    b.ignore_pair_in_layer(i, j, 2).unwrap();
    assert!(matches!(
        diff_world_state_2d(&a, &b),
        Some(WorldStateDiff2d::IgnoredPair { .. })
    ));
    #[cfg(feature = "f64-world")]
    {
        let mut a = World2dF64::new();
        let i = a
            .create_body_f64(DVec2::ZERO, BodyDesc2d::default())
            .unwrap();
        let j = a.create_body_f64(DVec2::X, BodyDesc2d::default()).unwrap();
        let mut b = a.clone();
        a.ignore_pair_in_layer(i, j, 1).unwrap();
        b.ignore_pair_in_layer(i, j, 2).unwrap();
        assert!(matches!(
            diff_world_state_2d_f64(&a, &b),
            Some(WorldStateDiff2d::IgnoredPair { .. })
        ));
    }
}

fn dropped_trial_restores_owned_constraint_payload() {
    let mut w = world();
    let id = w.create_body(BodyDesc2d::default()).unwrap();
    w.attach_shape(id, disk()).unwrap();
    let key = w.register_user_constraint(Counter([id], 7)).unwrap();
    {
        let mut step = w.begin_step(DT).unwrap();
        while step.continue_step().unwrap() {}
    }
    assert_eq!(w.user_constraint::<Counter>(key).unwrap().1, 7);
    w.step(DT).unwrap();
    assert_eq!(w.user_constraint::<Counter>(key).unwrap().1, 8);

    w.set_body_sleeping(id, true).unwrap();
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    w.user_constraint_mut::<Counter>(key).unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.user_constraint::<Counter>(key).unwrap().1, 9);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(w.user_constraint::<Counter>(key).unwrap().1, 8);
    assert_eq!(w.is_body_awake(id), Some(false));
}

fn failed_sleep_preserves_teleported_contacts_and_events() {
    for blocked_by_neighbor in [false, true] {
        let mut w = world();
        let ground = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let id = w
            .create_body(BodyDesc2d {
                enable_sleep: blocked_by_neighbor,
                ..BodyDesc2d::dynamic_at(Vec2::X)
            })
            .unwrap();
        for body in [ground, id] {
            w.attach_shape(body, disk()).unwrap();
        }
        w.step(DT).unwrap();
        assert_eq!(w.events().contacts[0].kind, ContactEventKind::Begin);
        w.set_body_transform(id, at(4.)).unwrap();
        if blocked_by_neighbor {
            let other = w
                .create_body(BodyDesc2d {
                    enable_sleep: false,
                    ..BodyDesc2d::dynamic_at(Vec2::X * 6.)
                })
                .unwrap();
            w.create_joint(JointDesc2d::filter(id, other)).unwrap();
        }
        let mut before = Vec::new();
        w.encode_binary_state(&mut before).unwrap();
        assert_eq!(
            w.set_body_sleeping(id, true),
            Err(PhysicsError::InvalidParameter)
        );
        let mut after = Vec::new();
        w.encode_binary_state(&mut after).unwrap();
        assert!(before == after, "failed sleep changed world state");
        w.step(DT).unwrap();
        assert_eq!(w.events().contacts.len(), 1);
        assert_eq!(w.events().contacts[0].kind, ContactEventKind::End);
    }
}

#[cfg(feature = "std")]
fn unstepped_static_edits_stop_allocating() {
    let mut w = world();
    let id = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    w.attach_shape(id, disk()).unwrap();
    w.set_body_transform(id, at(1.)).unwrap();
    let before = crate::ALLOC.counts();
    for x in 2..1024 {
        w.set_body_transform(id, at(x as f32)).unwrap();
    }
    assert_eq!(crate::ALLOC.counts(), before);
}

fn soft_reconcile_respects_joint_exclusions_and_real_sleeping_overlaps() {
    for synced in [false, true] {
        for excluded in [false, true] {
            let mut w = world();
            let a = w.create_body(BodyDesc2d::default()).unwrap();
            let b = w
                .create_body(BodyDesc2d::dynamic_at(Vec2::X * 1.02))
                .unwrap();
            for id in [a, b] {
                w.attach_shape(id, disk()).unwrap();
            }
            if excluded {
                w.create_joint(JointDesc2d::filter(a, b)).unwrap();
            }
            w.set_body_sleeping(a, true).unwrap();
            w.set_body_sleeping(b, true).unwrap();
            if synced {
                w.sync_queries().unwrap();
            }
            assert_eq!(
                w.reconcile_body_state(b, at(0.98), Vec2::ZERO, 0., Default::default()),
                Ok(ReconcileOutcome::SoftReconciled)
            );
            assert_eq!(w.is_body_awake(b), Some(!excluded));
        }
    }
}

#[cfg(feature = "f64-world")]
mod hybrid {
    use super::*;
    fn moving_world() -> World2dF64 {
        let mut w = World2dF64::try_with_config(Vec2::ZERO, Default::default()).unwrap();
        let id = w
            .create_body_f64(DVec2::X * 1e8, BodyDesc2d::default())
            .unwrap();
        w.attach_shape(id, disk()).unwrap();
        w.set_body_velocity(id, Vec2::X, 0.).unwrap();
        w.step(DT).unwrap();
        assert_eq!(w.moved_bodies_f64().len(), 1);
        w
    }
    #[test]
    fn previous_position_tracks_static_and_reused_slots() {
        crate::measure();
        let mut w = World2dF64::new();
        let p = DVec2::X * 100_000_001.;
        let id = w
            .create_body_f64(p, BodyDesc2d::static_at(Vec2::ZERO))
            .unwrap();
        w.step(DT).unwrap();
        let encoded = bytes(&w);
        w.decode_binary_state(&encoded).unwrap();
        assert_eq!(bytes(&w), encoded);
        assert_eq!(w.body_prev_transform(id).unwrap().p, p);
        w.destroy_body(id).unwrap();
        let next = w
            .create_body_f64(p + DVec2::X, BodyDesc2d::default())
            .unwrap();
        assert_eq!(next.index, id.index);
        assert_eq!(w.body_prev_transform(id), None);
        assert_eq!(w.body_prev_transform(next).unwrap().p, p + DVec2::X);
    }
    #[test]
    fn snapshot_keeps_exact_previous_position_without_move_records() {
        crate::measure();
        let mut w = moving_world();
        let id = w.moved_bodies_f64()[0].body_id;
        let prev = w.body_prev_transform(id).unwrap();
        assert_eq!(prev.p, DVec2::X * 1e8);
        assert_ne!(prev.p, w.body_transform_f64(id).unwrap().p);
        let mut snapshot = World2dF64Snapshot::default();
        w.capture_snapshot(&mut snapshot);
        w.step(DT).unwrap();
        w.restore_snapshot(&snapshot).unwrap();
        assert!(w.moved_bodies_f64().is_empty());
        assert_eq!(w.body_prev_transform(id), Some(prev));
    }
    fn bytes(w: &World2dF64) -> Vec<u8> {
        let mut out = Vec::new();
        w.encode_binary_state(&mut out).unwrap();
        out
    }
    pub(super) fn sync_error_preserves_decodable_move_history() {
        let mut w = moving_world();
        let before = bytes(&w);
        let result: Result<(), _> = w.try_sync_transaction(|trial| {
            trial.step(DT)?;
            Err(PhysicsError::InvalidParameter)
        });
        assert_eq!(
            result,
            Err(baryx_2d::TransactionError::Operation(
                PhysicsError::InvalidParameter
            ))
        );
        let after = bytes(&w);
        World2dF64::new().decode_binary_state(&after).unwrap();
        assert!(before == after);
    }
    pub(super) fn dropped_finalized_step_restores_previous_positions() {
        let mut w = moving_world();
        let before = bytes(&w);
        {
            let mut step = w.begin_step(DT).unwrap();
            while step.continue_step().unwrap() {}
            assert!(step.is_complete());
        }
        assert!(before == bytes(&w));
    }
    pub(super) fn point_impulse_preserves_sub_ulp_lever_arm() {
        let mut w = World2dF64::new();
        let position = DVec2::X * 1e8;
        let id = w.create_body_f64(position, BodyDesc2d::default()).unwrap();
        w.set_body_mass_properties(id, 1., Vec2::X * 0.25, 2.)
            .unwrap();
        w.apply_impulse_at_point(id, Vec2::Y, position + DVec2::X * 0.75)
            .unwrap();
        assert_eq!(w.body_velocity(id), Some((Vec2::Y, 0.25)));
    }
}

#[test]
fn world_2d_transactional_sleep_and_f64() {
    #[cfg(feature = "std")]
    crate::measure();
    #[cfg(feature = "std")]
    unstepped_static_edits_stop_allocating();
    dropped_trial_restores_owned_constraint_payload();
    failed_sleep_preserves_teleported_contacts_and_events();
    soft_reconcile_respects_joint_exclusions_and_real_sleeping_overlaps();
    #[cfg(feature = "f64-world")]
    {
        hybrid::sync_error_preserves_decodable_move_history();
        hybrid::dropped_finalized_step_restores_previous_positions();
        hybrid::point_impulse_preserves_sub_ulp_lever_arm();
    }
}

#[test]
fn static_teleport_replay_reuses_retired_snapshot_pages() {
    crate::measure();
    let mut w = world();
    let id = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    w.attach_shape(id, disk()).unwrap();
    w.set_body_transform(id, at(1.)).unwrap();
    let mut anchor = World2dSnapshot::default();
    w.capture_snapshot(&mut anchor);
    let mut ring: [World2dSnapshot; 16] = Default::default();
    let mut replay = || {
        for slot in &mut ring {
            w.restore_snapshot(&anchor).unwrap();
            w.step(DT).unwrap();
            assert!(
                w.moved_bodies()
                    .iter()
                    .any(|m| m.body_id == id && m.teleported)
            );
            w.capture_snapshot(slot);
        }
    };
    for _ in 0..4 {
        replay();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..8 {
        replay();
    }
    assert_eq!(crate::ALLOC.counts(), before);
}

#[test]
fn recycled_shape_order_and_mixed_contact_diff_need_no_warmup() {
    crate::measure();
    let mut w = world();
    let fixed = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let mut extra = disk();
    extra.local_transform.p = Vec2::X * -5.;
    let first = w.attach_shape(fixed, extra.clone()).unwrap();
    let mut balls = Vec::new();
    for i in 0..128 {
        let p = Vec2::X * (i as f32 * 3.);
        let mut support = disk();
        support.local_transform.p = p;
        w.attach_shape(fixed, support).unwrap();
        let b = w.create_body(BodyDesc2d::dynamic_at(p + Vec2::Y)).unwrap();
        w.attach_shape(b, disk()).unwrap();
        balls.push(b);
    }
    w.step(DT).unwrap();
    for &id in balls.iter().step_by(2) {
        w.set_body_sleeping(id, true).unwrap();
    }
    w.detach_shape(first).unwrap();
    let next = w.attach_shape(fixed, extra).unwrap();
    assert_eq!(first.index, next.index);
    // Un-synced read-only diff and digest match a restored snapshot bit-for-bit.
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut copy = world();
    copy.restore_snapshot(&snap).unwrap();
    assert_eq!(diff_world_state_2d(&copy, &w), None);
    assert_eq!(
        copy.state_digest(DigestMode::ExactInternal).unwrap(),
        w.state_digest(DigestMode::ExactInternal).unwrap()
    );
    // Publishing derived caches via sync_queries makes diff + digest 0-alloc with no warmup.
    w.sync_queries().unwrap();
    let before = crate::ALLOC.counts();
    assert_eq!(diff_world_state_2d(&copy, &w), None);
    assert_eq!(
        copy.state_digest(DigestMode::ExactInternal).unwrap(),
        w.state_digest(DigestMode::ExactInternal).unwrap()
    );
    assert_eq!(crate::ALLOC.counts(), before);
}
