//! In-place mobility, host batches and persistent motion options.
use LockedAxes2d as Locks;
use baryx_2d::prelude::*;
const DT: f32 = 1. / 60.;

fn disk() -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()))
}
fn bytes(w: &World2d) -> Vec<u8> {
    let mut out = Vec::new();
    w.encode_binary_state(&mut out).unwrap();
    out
}
#[test]
fn toggling_locks_keeps_contact_witnesses_joints_and_mass() {
    let mut w = World2d::new();
    let floor = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let a = w.attach_shape(floor, disk()).unwrap();
    let id = w
        .create_body(BodyDesc2d {
            fixed_rotation: true,
            locked_axes: Locks::LOCK_LIN_X,
            ..BodyDesc2d::dynamic_at(Vec2::Y * 0.99)
        })
        .unwrap();
    let b = w.attach_shape(id, disk()).unwrap();
    let pin = w.create_body(BodyDesc2d::static_at(Vec2::Y)).unwrap();
    let joint = w
        .create_joint(JointDesc2d::revolute(pin, id, Vec2::ZERO, Vec2::ZERO))
        .unwrap();
    assert_eq!(
        w.body_locked_axes(id),
        Some(Locks::LOCK_ROT | Locks::LOCK_LIN_X)
    );
    w.step(DT).unwrap();
    assert_eq!(w.manifold_count(a, b), 1);
    for locks in [
        Locks::LOCK_ROT,
        Locks::LOCK_LIN_X,
        Locks::LOCK_LIN_Y,
        Locks::ALL_LOCKED,
        Locks::NONE,
    ] {
        w.set_body_locked_axes(id, Locks::NONE).unwrap();
        w.set_body_angular_velocity(id, 3.).unwrap();
        w.set_body_linear_velocity(id, Vec2::new(1., 2.)).unwrap();
        w.set_body_locked_axes(id, locks).unwrap();
        assert_eq!(w.body_locked_axes(id), Some(locks));
        assert_eq!(w.shape_owner(b), Some(id));
        assert!(w.joint_desc(joint).is_some());
        assert_eq!(w.manifold_count(a, b), 1);
        let (_, m, inv) = w.body_mobility_world(id).unwrap();
        let (v, spin) = w.body_velocity(id).unwrap();
        assert_eq!(m.x == 0., locks.contains(Locks::LOCK_LIN_X));
        assert_eq!(m.y == 0., locks.contains(Locks::LOCK_LIN_Y));
        assert_eq!(inv == 0., locks.contains(Locks::LOCK_ROT));
        assert_eq!(v.x, if m.x == 0. { 0. } else { 1. });
        assert_eq!(v.y, if m.y == 0. { 0. } else { 2. });
        assert_eq!(spin, if inv == 0. { 0. } else { 3. });
    }
    w.set_body_mass_properties(id, 3., Vec2::ZERO, 4.).unwrap();
    w.set_body_locked_axes(id, Locks::ALL_LOCKED).unwrap();
    w.set_body_locked_axes(id, Locks::NONE).unwrap();
    assert_eq!(w.body_mobility_world(id).unwrap().2, 0.25);
    assert_eq!(
        w.set_body_locked_axes(id, Locks(8)),
        Err(PhysicsError::InvalidParameter)
    );
}

#[test]
fn locked_contacts_and_pins_only_transfer_impulses_to_mobile_axes() {
    for (axis, lock) in [(Vec2::X, Locks::LOCK_LIN_X), (Vec2::Y, Locks::LOCK_LIN_Y)] {
        let mut w = World2d::try_with_config(Vec2::ZERO, Default::default()).unwrap();
        let id = w.create_body(BodyDesc2d::default()).unwrap();
        w.attach_shape(id, disk()).unwrap();
        w.set_body_locked_axes(id, lock).unwrap();
        let other = w.create_body(BodyDesc2d::dynamic_at(axis)).unwrap();
        w.attach_shape(other, disk()).unwrap();
        w.set_body_linear_velocity(other, -axis * 6.).unwrap();
        w.apply_impulse(id, axis * 3.).unwrap();
        w.apply_force(id, axis * 60.).unwrap();
        w.step(DT).unwrap();
        assert_eq!(w.body_transform(id).unwrap().p, Vec2::ZERO);
        assert_eq!(w.body_velocity(id).unwrap().0, Vec2::ZERO);
        assert!(w.body_velocity(other).unwrap().0.dot(axis) > -0.1);
        w.destroy_body(other).unwrap();
        let pin = w
            .create_body(BodyDesc2d::static_at(Vec2::splat(1.)))
            .unwrap();
        w.create_joint(JointDesc2d::revolute(pin, id, Vec2::ZERO, Vec2::ZERO))
            .unwrap();
        w.step(DT).unwrap();
        let p = w.body_transform(id).unwrap().p;
        assert_eq!(p.dot(axis), 0.);
        assert!(p.length() > 0.);
        w.set_body_locked_axes(id, Locks::NONE).unwrap();
        w.step(DT).unwrap();
        assert!(w.body_transform(id).unwrap().p.dot(axis) > 0.);
    }
}

#[test]
fn options_round_trip_and_branch_replay_exactly() {
    let mut w = World2d::try_with_config(Vec2::ZERO, Default::default()).unwrap();
    let id = w
        .create_body(BodyDesc2d {
            start_asleep: true,
            ..Default::default()
        })
        .unwrap();
    w.set_body_locked_axes(id, Locks::LOCK_LIN_X).unwrap();
    assert_eq!(w.is_body_awake(id), Some(true));
    let base = w.clone();
    assert_eq!(w.body_velocity_limits(id), Some((f32::MAX, f32::MAX)));
    for (l, a, e) in [
        (f32::NAN, 0., PhysicsError::NonFinite),
        (0., f32::INFINITY, PhysicsError::NonFinite),
        (-1., 2., PhysicsError::InvalidParameter),
    ] {
        assert_eq!(w.set_body_velocity_limits(id, l, a), Err(e));
    }
    assert_eq!(
        w.set_body_linear_velocity(id, Vec2::splat(f32::NAN)),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(
        w.set_body_angular_velocity(id, f32::INFINITY),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(bytes(&base), bytes(&w));
    w.set_body_velocity_limits(id, 2., 1.).unwrap();
    assert!(diff_world_state_2d(&base, &w).is_some());
    assert_ne!(
        base.state_digest(DigestMode::ExactInternal),
        w.state_digest(DigestMode::ExactInternal)
    );
    w.set_body_velocity_limits(id, f32::MAX, f32::MAX).unwrap();
    assert_eq!(bytes(&base), bytes(&w));
    w.set_body_velocity_limits(id, 2., 1.).unwrap();
    w.set_body_linear_velocity(id, Vec2::splat(10.)).unwrap();
    w.set_body_angular_velocity(id, -4.).unwrap();
    let mut snapshot = World2dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    let saved = bytes(&w);
    let mut restored = World2d::new();
    restored.decode_binary_state(&saved).unwrap();
    assert_eq!(bytes(&restored), saved);
    assert_eq!(diff_world_state_2d(&w, &restored), None);
    w.set_body_locked_axes(id, Locks::NONE).unwrap();
    w.set_body_velocity_limits(id, 0., 0.).unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.body_velocity(id), Some((Vec2::ZERO, 0.)));
    w.restore_snapshot(&snapshot).unwrap();
    assert_eq!(w.body_locked_axes(id), Some(Locks::LOCK_LIN_X));
    assert_eq!(w.body_velocity_limits(id), Some((2., 1.)));
    w.step(DT).unwrap();
    restored.step(DT).unwrap();
    assert_eq!(w.body_velocity(id), Some((Vec2::Y * 2., -1.)));
    // Public snapshot restore advances the query epoch independently of the simulation.
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        restored.state_digest(DigestMode::ExactInternal).unwrap()
    );
    assert_eq!(w.moved_bodies(), restored.moved_bodies());
    assert!(w.moved_bodies()[0].woke_up);
}

#[test]
fn batch_failures_preserve_output_publication_and_generations() {
    let mut w = World2d::new();
    let initial = bytes(&w);
    w.reserve_rollback_capacity(8, 8, 16, 4).unwrap();
    assert_eq!(bytes(&w), initial);
    let good = BodyBatchItem2d {
        body: BodyDesc2d::dynamic_at(Vec2::Y),
        shapes: &[disk()],
        enabled: true,
    };
    let mut ids = vec![BodyId::NULL];
    let mut bad = good;
    bad.body.gravity_scale = f32::NAN;
    assert_eq!(
        w.create_bodies_batch(&[good, bad, good], &mut ids),
        Err(PhysicsError::NonFinite)
    );
    let mut invalid = disk();
    invalid.density = 0.;
    let fixtures = [invalid];
    bad = BodyBatchItem2d {
        shapes: &fixtures,
        ..good
    };
    assert!(w.create_bodies_batch(&[good, bad, good], &mut ids).is_err());
    assert_eq!(ids, [BodyId::NULL]);
    assert_eq!(bytes(&w), initial);
    let second = BodyBatchItem2d {
        body: BodyDesc2d::dynamic_at(Vec2::X),
        enabled: false,
        ..good
    };
    w.create_bodies_batch(&[good, second], &mut ids).unwrap();
    let (a, b) = (ids[1], ids[2]);
    assert_eq!(w.body_transform(a).unwrap().p, Vec2::Y);
    assert_eq!(w.body_transform(b).unwrap().p, Vec2::X);
    assert_eq!(w.is_body_awake(b), Some(false));
    assert_eq!(
        w.set_body_velocity_limits(b, 1., 1.),
        Err(PhysicsError::InvalidParameter)
    );
    assert!(w.estimated_tier1_bytes() > 0);
    assert!(w.reserve_rollback_capacity(1, 8, 16, 4).is_err());
    assert!(w.reserve_rollback_capacity(8, 1, 16, 4).is_err());
    w.step(DT).unwrap();
    let before = bytes(&w);
    assert_eq!(
        w.destroy_bodies_batch(&[a, b, a]),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w.destroy_bodies_batch(&[b, BodyId::NULL, a]),
        Err(PhysicsError::InvalidHandle)
    );
    assert_eq!(bytes(&w), before);
    let shape = w.attach_shape(a, disk()).unwrap();
    w.destroy_bodies_batch(&[a]).unwrap();
    let c = w.create_body(BodyDesc2d::default()).unwrap();
    w.attach_shape(c, disk()).unwrap();
    w.attach_shape(c, disk()).unwrap();
    assert_eq!(w.shape_owner(shape), None);
    let before = bytes(&w);
    assert!(w.destroy_bodies_batch(&[b, a, c]).is_err());
    assert_eq!(before, bytes(&w));
    w.destroy_bodies_batch(&[c, b]).unwrap();
    assert_eq!(w.body_count(), 0);
}

#[cfg(feature = "std")]
#[test]
fn mixed_lock_contacts_are_bit_exact_across_workers_and_widths() {
    let run = |simd_mode, pool: &dyn TaskScheduler| {
        let mut w = World2d::try_with_config(
            Vec2::new(1., -4.),
            SolverConfig {
                simd_mode,
                min_parallel_color_constraints: 1,
                ..Default::default()
            },
        )
        .unwrap();
        for row in 0..64 {
            let p = Vec2::Y * (row as f32 * 3.);
            for i in 0..2 {
                let id = w
                    .create_body(BodyDesc2d::dynamic_at(p + Vec2::new(0.8, 0.5) * i as f32))
                    .unwrap();
                w.attach_shape(id, disk()).unwrap();
                w.set_body_locked_axes(id, Locks((row + i) % 4)).unwrap();
                w.set_body_velocity_limits(id, 3., 1.).unwrap();
                w.set_body_linear_velocity(id, Vec2::X * (1. - 2. * i as f32))
                    .unwrap();
            }
        }
        for _ in 0..3 {
            w.step_with_scheduler(DT, pool).unwrap();
        }
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };
    let expected = run(SimdMode::Scalar4, &InlineScheduler);
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            assert_eq!(run(mode, &pool), expected, "{mode:?}, {workers}");
        }
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn hybrid_batch_options_and_moves_preserve_absolute_coordinates() {
    let origin = DVec2::new(1.0e9, -1.0e9);
    let mut w = World2dF64::try_with_origin(origin, Vec2::ZERO, Default::default()).unwrap();
    let pos = DVec2::new(origin.x + 0.125, origin.y + 3.125);
    let item = BodyBatchItem2d {
        body: BodyDesc2d::dynamic_at(pos),
        shapes: &[disk()],
        enabled: true,
    };
    let mut ids = Vec::new();
    let mut bad = item;
    bad.body.position.y = f64::NAN;
    assert!(w.create_bodies_batch(&[item, bad], &mut ids).is_err());
    assert!(ids.is_empty());
    assert_eq!(w.body_count(), 0);
    w.create_bodies_batch(&[item], &mut ids).unwrap();
    let id = ids[0];
    assert_eq!(w.body_transform(id).unwrap().p, pos);
    let initial = w.clone();
    w.set_body_locked_axes(id, Locks::LOCK_LIN_Y).unwrap();
    assert!(diff_world_state_2d_f64(&w, &initial).is_some());
    let locked = w.clone();
    w.set_body_velocity_limits(id, 2., 1.).unwrap();
    assert!(diff_world_state_2d_f64(&w, &locked).is_some());
    w.set_body_linear_velocity(id, Vec2::splat(6.)).unwrap();
    w.set_body_angular_velocity(id, 3.).unwrap();
    w.step(DT).unwrap();
    let mut moves = Vec::new();
    w.copy_moved_bodies_into(&mut moves);
    assert_eq!(moves, w.moved_bodies_f64());
    assert_eq!(moves[0].transform.p.y, pos.y);
    assert!(moves[0].transform.p.x > pos.x);
    assert_eq!(w.body_velocity(id), Some((Vec2::X * 2., 1.)));
    let mut snapshot = World2dF64Snapshot::default();
    w.capture_snapshot(&mut snapshot);
    let mut saved = Vec::new();
    w.encode_binary_state(&mut saved).unwrap();
    let mut restored = World2dF64::new();
    restored.decode_binary_state(&saved).unwrap();
    let mut again = Vec::new();
    restored.encode_binary_state(&mut again).unwrap();
    assert_eq!(again, saved);
    assert_eq!(restored.body_velocity_limits(id), Some((2., 1.)));
    assert_eq!(restored.body_locked_axes(id), Some(Locks::LOCK_LIN_Y));
    w.destroy_bodies_batch(&ids).unwrap();
    w.restore_snapshot(&snapshot).unwrap();
    assert_eq!(diff_world_state_2d_f64(&w, &restored), None);
    w.step(DT).unwrap();
    restored.step(DT).unwrap();
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal),
        restored.state_digest(DigestMode::ExactInternal)
    );
}

#[test]
fn locked_kinematic_targets_and_rotation_alias_preserve_v1_layout() {
    let mut a = World2d::new();
    let mut b = World2d::new();
    let id = a
        .create_body(BodyDesc2d {
            fixed_rotation: true,
            ..BodyDesc2d::kinematic_at(Vec2::X)
        })
        .unwrap();
    b.create_body(BodyDesc2d {
        locked_axes: Locks::LOCK_ROT,
        ..BodyDesc2d::kinematic_at(Vec2::X)
    })
    .unwrap();
    assert_eq!(bytes(&a), bytes(&b));
    a.set_body_locked_axes(id, Locks::LOCK_LIN_X | Locks::LOCK_ROT)
        .unwrap();
    a.set_kinematic_target(id, Vec2::Y, Rot2::from_radians(1.))
        .unwrap();
    let target = a.pending_kinematic_target(id).unwrap();
    assert_eq!(target.p, Vec2::splat(1.));
    assert_eq!(target.q, Rot2::IDENTITY);
    b.decode_binary_state(&bytes(&a)).unwrap();
    b.step(DT).unwrap();
    assert_eq!(b.body_transform(id), Some(target));
    assert_eq!(
        b.set_body_velocity_limits(id, 1., 2.),
        Err(PhysicsError::InvalidParameter)
    );
}
