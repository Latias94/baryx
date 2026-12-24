//! A single test keeps the process-wide allocation counter isolated.
#![forbid(unsafe_code)]
use baryx_2d::*;
#[cfg(feature = "std")]
#[global_allocator]
static COUNTER: core::disjoint::CountingSystem = core::disjoint::CountingSystem::new();

#[test]
fn netcode_reconcile() {
    let mut w = World2d::new();
    let ground = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let id = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::Y * 0.99))
        .unwrap();
    for b in [ground, id] {
        w.attach_shape(
            b,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
        )
        .unwrap();
    }
    w.step_default(1. / 60.).unwrap();
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    assert_eq!(snap.tick(), 1);
    let mut p = snap.body_transform(id).unwrap();
    let policy = ReconcilePolicy::default();
    let load = |w: &World2d| {
        let mut value = None;
        w.visit_contact_manifolds(|_, _, m| value = Some(m.points[0].normal_impulse));
        value
    };
    let impulse = load(&w);
    assert!(impulse.unwrap() > 0.);
    w.set_body_velocity(id, Vec2::X, 0.).unwrap();
    assert_eq!(snap.body_change_flags(&w, id), BodyChangeFlags::VELOCITY);
    assert!(
        w.reconcile_body_state(ground, p, Vec2::ZERO, 0., policy)
            .is_err()
    );
    assert!(
        w.reconcile_body_state(
            id,
            Transform2 {
                q: Rot2 { sin: 0., cos: 0. },
                ..p
            },
            Vec2::ZERO,
            0.,
            policy
        )
        .is_err()
    );
    assert_eq!(snap.body_change_flags(&w, id), BodyChangeFlags::VELOCITY);
    p.p.x += 0.001;
    assert_eq!(
        w.reconcile_body_state(id, p, Vec2::ZERO, 0., policy),
        Ok(ReconcileOutcome::SoftReconciled)
    );
    assert_eq!(load(&w), impulse);
    let mut forced = w.clone();
    let reset = ReconcilePolicy {
        preserve_warm_start: false,
        ..policy
    };
    assert_eq!(
        forced.reconcile_body_state(id, p, Vec2::ZERO, 0., reset),
        Ok(ReconcileOutcome::Teleported)
    );
    assert_eq!(load(&forced), None);
    w.step_default(1. / 60.).unwrap();
    assert!(w.moved_bodies().iter().all(|m| !m.teleported));
    w.set_body_sleeping(id, true).unwrap();
    let p = w.body_transform(id).unwrap();
    assert!(
        snap.body_change_flags(&w, id)
            .contains(BodyChangeFlags::SLEEP)
    );
    let soft = Transform2 {
        p: p.p + Vec2::X * 0.002,
        ..p
    };
    assert_eq!(
        w.reconcile_body_state(id, soft, Vec2::ZERO, 0., policy),
        Ok(ReconcileOutcome::SoftReconciled)
    );
    assert_eq!(w.is_body_awake(id), Some(false));
    let mut forced = w.clone();
    let wake = ReconcilePolicy {
        preserve_sleep: false,
        ..policy
    };
    assert_eq!(
        forced.reconcile_body_state(id, soft, Vec2::ZERO, 0., wake),
        Ok(ReconcileOutcome::SoftReconciled)
    );
    assert_eq!(forced.is_body_awake(id), Some(true));
    let far = Transform2 {
        p: p.p + Vec2::X,
        ..p
    };
    assert_eq!(
        w.reconcile_body_state(id, far, Vec2::ZERO, 0., policy),
        Ok(ReconcileOutcome::Teleported)
    );
    assert_eq!(w.is_body_awake(id), Some(true));
    assert_eq!(load(&w), None);
    w.destroy_body(id).unwrap();
    let new = w.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
    assert_eq!(
        snap.body_change_flags(&w, id),
        BodyChangeFlags::TOPOLOGY | BodyChangeFlags::DESTROYED
    );
    assert_eq!(
        snap.body_change_flags(&w, new),
        BodyChangeFlags::TOPOLOGY | BodyChangeFlags::CREATED
    );
    w.restore_snapshot(&snap).unwrap();
    w.recycle_snapshot(&mut snap);
    assert_eq!(snap.body_transform(id), None);
    assert!(w.restore_snapshot(&snap).is_err());
    #[cfg(feature = "std")]
    let before = COUNTER.counts();
    for _ in 0..100 {
        w.capture_snapshot(&mut snap);
        w.recycle_snapshot(&mut snap);
    }
    #[cfg(feature = "std")]
    assert_eq!(COUNTER.counts(), before);
    #[cfg(feature = "f64-world")]
    hybrid();
}

#[cfg(feature = "f64-world")]
fn hybrid() {
    use foundation::math::{DVec2, WorldTransform2F64};
    let mut w = World2dF64::new();
    let start = DVec2::new(100_000.001, 3.);
    let id = w
        .create_body_f64(start, BodyDesc2d::kinematic_at(Vec2::ZERO))
        .unwrap();
    let mut snap = World2dF64Snapshot::default();
    w.capture_snapshot(&mut snap);
    let pose = WorldTransform2F64 {
        p: start.offset(Vec2::X * 0.001),
        q: Rot2::IDENTITY,
    };
    assert_eq!(
        w.reconcile_body_state(id, pose, Vec2::ZERO, 0., Default::default()),
        Ok(ReconcileOutcome::SoftReconciled)
    );
    assert_eq!(snap.body_transform(id), Some((start, Rot2::IDENTITY)));
    assert_eq!(snap.body_change_flags(&w, id), BodyChangeFlags::POSE);
    w.set_origin(start).unwrap();
    w.shift_origin(DVec2::ONE).unwrap();
    w.shift_origin(-DVec2::ONE).unwrap();
    assert_eq!(w.origin(), start);
    assert_eq!(w.body_transform(id), Some(pose));
    w.restore_snapshot(&snap).unwrap();
    assert!(snap.body_change_flags(&w, id).is_empty());
    w.recycle_snapshot(&mut snap);
    assert_eq!(snap.body_transform(id), None);
}
