use super::*;

fn logged() -> World3d {
    World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_determinism_log: true,
            ..Default::default()
        },
    )
    .unwrap()
}
fn restored(w: &mut World3d) -> World3d {
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut other = World3d::new();
    other.restore_snapshot(&snap).unwrap();
    assert_eq!(digest(w), digest(&other));
    other
}
fn bullet(p: Vec3, v: Vec3) -> BodyDesc3d {
    let mut d = BodyDesc3d::dynamic_at(p);
    d.is_bullet = true;
    d.linear_velocity = v;
    d
}
#[test]
fn equal_toi_survives_reordered_bvh_restore() {
    let mut w = logged();
    let (dummy, _) = add(&mut w, BodyDesc3d::static_at(Vec3::Y * 10.), ball());
    let (_, a) = add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), ball());
    let mut bounce = ball();
    bounce.restitution = 1.;
    let (_, b) = add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), bounce);
    w.sync_queries().unwrap();
    w.destroy_body(dummy).unwrap();
    let mut shot = ball();
    shot.enable_hit_events = true;
    let (id, m) = add(&mut w, bullet(-Vec3::X * 2., Vec3::X * 240.), shot);
    w.sync_queries().unwrap();
    let mut other = restored(&mut w);
    for world in [&mut w, &mut other] {
        tick(world, 1);
        let hit = world
            .events()
            .contacts
            .iter()
            .find(|e| matches!(e.kind, ContactEventKind::Hit { .. }))
            .unwrap();
        assert_eq!([hit.shape_a, hit.shape_b], [a.min(m), a.max(m)]);
        assert_ne!(a, b);
        assert!(abs_f32(world.body_velocity(id).unwrap().0.x) < 0.001);
    }
    assert_eq!(digest(&w), digest(&other));
}
#[test]
fn suppressed_bullet_without_initial_candidates() {
    let mut w = logged();
    let (a, _) = add(
        &mut w,
        BodyDesc3d::static_at(Vec3::ZERO),
        cube(Vec3::new(0.005, 2., 2.)),
    );
    let (b, _) = add(&mut w, bullet(-Vec3::X * 2., Vec3::X * 240.), ball());
    let mut j = JointDesc3d::generic_6dof(a, b, Default::default(), [JointAxis3d::Free; 6]);
    j.collide_connected = false;
    w.create_joint(j).unwrap();
    tick(&mut w, 1);
    assert_eq!(w.step_profile().candidates, 0);
    assert!(pos(&w, b).x > 1.9);
}
#[test]
fn positive_microscopic_ccd_gap() {
    for axis in [Vec3::X, -Vec3::X, Vec3::Y, Vec3::Z] {
        let mut w = logged();
        let mut c = *w.config();
        c.speculative_distance = 0.;
        w.set_config(c).unwrap();
        add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), ball());
        let (b, _) = add(&mut w, bullet(-axis * 1.000005, axis * 240.), ball());
        tick(&mut w, 1);
        assert!(pos(&w, b).dot(axis) < -0.999, "{:?}", pos(&w, b));
    }
}
#[test]
fn tight_pair_capacity_and_log_survive_restore() {
    let mut w = logged();
    w.reserve_rollback_capacity(2, 2, 0, 2).unwrap();
    add(&mut w, BodyDesc3d::static_at(Vec3::X * 1.25), unit());
    let mut d = BodyDesc3d::default();
    d.linear_velocity = Vec3::X * 6.;
    add(&mut w, d, unit());
    tick(&mut w, 1);
    let mut other = restored(&mut w);
    for expected in [Ok(()), Ok(()), Err(PhysicsError::CapacityExceeded)] {
        assert_eq!(w.step(DT), expected);
        assert_eq!(other.step(DT), expected);
        assert_eq!(
            w.last_determinism_log().entries(),
            other.last_determinism_log().entries()
        );
        assert_eq!(digest(&w), digest(&other));
    }
}
#[test]
fn coloring_ignores_previous_awake_high_water() {
    let mut w = logged();
    let mut other = logged();
    for _ in 0..40 {
        other.create_body(BodyDesc3d::default()).unwrap();
    }
    tick(&mut other, 1);
    for x in [0., 1., 4.] {
        add(&mut w, BodyDesc3d::dynamic_at(Vec3::X * x), unit());
    }
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    other.restore_snapshot(&snap).unwrap();
    tick(&mut w, 1);
    tick(&mut other, 1);
    assert_eq!(
        w.last_determinism_log().entries(),
        other.last_determinism_log().entries()
    );
}
#[cfg(feature = "f64-world")]
#[test]
fn distant_ordinary_and_chunk_rays() {
    for mixed in [false, true] {
        let mut w = World3dF64::new();
        let far = DVec3::new(50000.001, 0., 0.);
        if mixed {
            w.mount_static_chunk(chunk(far, Vec3::splat(0.5))).unwrap();
        } else {
            let id = w.create_body(BodyDesc3d::static_at(far)).unwrap();
            w.attach_shape(id, unit()).unwrap();
        }
        let id = w
            .create_body(BodyDesc3d::static_at(DVec3::new(50000., 0., 0.)))
            .unwrap();
        let near = w.attach_shape(id, unit()).unwrap();
        w.sync_queries().unwrap();
        let cast = |limit| {
            w.cast_ray_f64(DVec3::ZERO, Vec3::X, limit, QueryFilter3d::ALL)
                .unwrap()
        };
        assert!(cast(49999.49999).is_none());
        let hit = cast(50001.).unwrap();
        assert_eq!(hit.shape_id, near);
        assert_eq!(hit.t, 49999.5);
    }
}
#[test]
fn static_edits_wake_only_overlapping_sleepers() {
    for case in 0..5 {
        let mut w = logged();
        let (a, sh) = add(&mut w, BodyDesc3d::static_at(Vec3::X * 5.), unit());
        if case == 3 {
            w.set_body_enabled(a, false).unwrap();
            w.set_body_transform(a, Vec3::ZERO, Quat::IDENTITY).unwrap();
        }
        let (b, _) = add(&mut w, BodyDesc3d::default(), unit());
        let (far, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 8.), unit());
        tick(&mut w, 60);
        assert_eq!(w.is_body_awake(b), Some(false));
        match case {
            0 => w.set_body_transform(a, Vec3::ZERO, Quat::IDENTITY).unwrap(),
            1 => {
                w.mount_static_chunk(chunk(DVec3::ZERO, Vec3::splat(0.5)))
                    .unwrap();
            }
            2 => {
                add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), unit());
            }
            3 => w.set_body_enabled(a, true).unwrap(),
            _ => w
                .set_shape_local_transform(
                    sh,
                    Transform3 {
                        p: -Vec3::X * 5.,
                        q: Quat::IDENTITY,
                    },
                )
                .unwrap(),
        }
        assert_eq!(w.is_body_awake(b), Some(true), "case {case}");
        assert_eq!(w.is_body_awake(far), Some(false));
    }
}
#[test]
fn atomic_compounds_and_proxy_edits() {
    let mut w = logged();
    let mut heavy = unit();
    heavy.density = 2e19;
    let (b, _) = add(&mut w, BodyDesc3d::default(), heavy.clone());
    heavy.local_transform.p = Vec3::X;
    let sh = w.attach_shape(b, heavy).unwrap();
    assert!(w.inverse_mass_at_point(b, Vec3::ZERO, Vec3::Y).unwrap() > 0.);
    let before = digest(&w);
    let mut bad = unit();
    bad.local_transform.p = Vec3::splat(1e30);
    assert!(w.attach_shape(b, bad.clone()).is_err());
    assert!(
        w.set_shape_local_transform(sh, bad.local_transform)
            .is_err()
    );
    assert_eq!(digest(&w), before);
    let (a, s) = add(&mut w, BodyDesc3d::static_at(Vec3::X * 2e38), unit());
    w.sync_queries().unwrap();
    let mut huge = unit();
    huge.local_transform.p = Vec3::X * 2e38;
    let before = digest(&w);
    assert_eq!(
        w.attach_shape(a, huge.clone()),
        Err(PhysicsError::NonFinite)
    );
    assert!(
        w.set_shape_local_transform(s, huge.local_transform)
            .is_err()
    );
    assert_eq!(before, digest(&w));
    w.set_body_transform(a, Vec3::ZERO, Quat::IDENTITY).unwrap();
    w.attach_shape(a, huge).unwrap();
    w.sync_queries().unwrap();
    let before = digest(&w);
    assert!(
        w.set_body_transform(a, Vec3::X * 2e38, Quat::IDENTITY)
            .is_err()
    );
    assert!(w.set_body_type(a, BodyType::Dynamic).is_err());
    assert_eq!(before, digest(&w));
    assert!(w.query_view().is_ok());
}
#[test]
fn command_overflow_is_atomic_and_retryable() {
    for op in [
        BodyWrite3d::Force(Vec3::X * f32::MAX),
        BodyWrite3d::Torque(Vec3::X * f32::MAX),
    ] {
        let mut w = logged();
        let (b, _) = add(&mut w, BodyDesc3d::default(), unit());
        let before = digest(&w);
        let mut buffers = [CommandBuffer3d::new(0, 0, 1), CommandBuffer3d::new(0, 0, 2)];
        let new = buffers[0].create_body(BodyDesc3d::default());
        buffers[0].push(b, op.clone());
        buffers[1].push(b, op);
        assert_eq!(
            w.apply_batch_ordered(&mut buffers),
            Err(PhysicsError::NonFinite)
        );
        assert_eq!(digest(&w), before);
        assert!(buffers[0].resolve(new).is_none());
        buffers[1].clear(0);
        w.apply_batch_ordered(&mut buffers).unwrap();
        assert!(buffers[0].resolve(new).is_some());
    }
}
#[test]
fn hard_cow_budget_precedes_mutation() {
    let mut w = logged();
    w.reserve_rollback_capacity(300, 300, 0, 0).unwrap();
    let (b, sh) = add(&mut w, BodyDesc3d::default(), unit());
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let before = digest(&w);
    assert_eq!(
        w.set_body_locked_axes(b, LockedAxes3d(1)),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(w.detach_shape(sh), Err(PhysicsError::CapacityExceeded));
    assert_eq!(
        w.create_body(BodyDesc3d::default()),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(digest(&w), before);
    w.reserve_rollback_capacity(300, 300, 0, 1).unwrap();
    let before = digest(&w);
    let mut buf = CommandBuffer3d::new(1, 0, 0);
    for _ in 0..257 {
        buf.create_body(BodyDesc3d::default());
    }
    assert_eq!(
        w.apply_batch_ordered(&mut [buf]),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(before, digest(&w));
}

#[test]
fn paired_staggered_slice_backend_parity() {
    let run = |mode| {
        let mut w = world(-Vec3::Y * 9.81);
        let mut c = *w.config();
        c.simd_mode = mode;
        w.set_config(c).unwrap();
        floor(&mut w);
        let mut ids = Vec::new();
        for y in 0..2 {
            for x in 0..21 - y {
                let p = Vec3::new((x as f32 - 10. + y as f32 * 0.5) * 1.05, y as f32 + 0.5, 0.);
                ids.push((add(&mut w, BodyDesc3d::dynamic_at(p), unit()).0, p));
            }
        }
        tick(&mut w, 30);
        for (id, p) in ids {
            let drift = pos(&w, id) - p;
            assert!(drift.length() < 0.005, "{drift:?}");
        }
        digest(&w)
    };
    let reference = run(SimdMode::Scalar4);
    assert_eq!(reference, run(SimdMode::Wide4));
    #[cfg(target_arch = "x86_64")]
    assert_eq!(reference, run(SimdMode::Avx2));
}
#[test]
fn zero_load_and_extreme_friction() {
    for (height, locks) in [(0.505, 0), (0.49, 58)] {
        let mut w = logged();
        let mut ground = unit();
        ground.friction = 1e30;
        let (_, a) = add(
            &mut w,
            BodyDesc3d::static_at(-Vec3::Y * 0.5),
            ground.clone(),
        );
        let mut d = BodyDesc3d::dynamic_at(Vec3::Y * height);
        d.locked_axes = LockedAxes3d(locks);
        d.linear_velocity = Vec3::X;
        ground.tangent_speed = 1e20;
        let (_, b) = add(&mut w, d, ground);
        tick(&mut w, 1);
        let c = w.contact_impulse(a, b, 0).unwrap();
        assert_eq!(c.load, 0.);
        assert_eq!(c.friction, Vec3::ZERO);
        assert!(w.events().quarantined.is_empty());
    }
}
#[test]
fn partial_locks_keep_tangent_and_rolling_response() {
    let mut w = world(-Vec3::Y * 9.81);
    let mut d = BodyDesc3d::dynamic_at(Vec3::Y * 0.5);
    d.linear_velocity = Vec3::X;
    d.angular_velocity = Vec3::X;
    d.locked_axes = LockedAxes3d(4 | 16 | 32);
    let (_, a) = add(&mut w, BodyDesc3d::static_at(-Vec3::Y * 0.5), unit());
    let mut sh = unit();
    sh.rolling_resistance = 0.1;
    let (_, b) = add(&mut w, d, sh);
    tick(&mut w, 1);
    let c = w.contact_impulse(a, b, 0).unwrap();
    assert!(c.friction.x < 0. && c.rolling.x < 0.);
    assert_eq!(c.rolling.z, 0.);
}
fn joint_world(kind: JointKind3d, desc: BodyDesc3d, frame: JointFrame3d) -> (World3d, BodyId) {
    let mut w = logged();
    let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let (b, _) = add(&mut w, desc, unit());
    w.create_joint(JointDesc3d::new(a, b, frame, kind)).unwrap();
    (w, b)
}
#[test]
fn eccentric_and_partial_lock_joints() {
    use JointKind3d::*;
    for kind in [
        Fixed,
        Prismatic(None, None),
        Motor(Vec3::ZERO, Vec3::Y, 1., 100.),
    ] {
        let mut desc = BodyDesc3d::default();
        desc.locked_axes = LockedAxes3d(8);
        desc.rotation = Quat::from_axis_angle(Vec3::Y, 0.25);
        let (mut w, b) = joint_world(kind, desc, Default::default());
        tick(&mut w, 30);
        if matches!(kind, Motor(..)) {
            assert!(w.body_velocity(b).unwrap().1.y > 0.9);
        } else {
            assert!(abs_f32(w.body_transform(b).unwrap().q.y) < 0.001);
        }
    }
    let mut d = BodyDesc3d::default();
    d.locked_axes = LockedAxes3d(7);
    d.angular_velocity = Vec3::X;
    let frame = JointFrame3d {
        local_anchor_a: Vec3::splat(1.),
        local_anchor_b: Vec3::splat(1.),
        ..Default::default()
    };
    let (mut w, b) = joint_world(Spherical, d, frame);
    tick(&mut w, 1);
    let v = w.body_velocity(b).unwrap().1;
    assert!((v - Vec3::splat(1. / 3.)).length() < 0.001, "{v:?}");
}
#[test]
fn limits_win_over_servo_and_wrap_short_arc() {
    use JointKind3d::*;
    let drive = Some(JointDrive3d {
        speed: 1.,
        max_effort: 1000.,
    });
    for kind in [
        Prismatic(Some((0., 0.)), drive),
        Revolute(Some((-0.01, 0.01)), drive),
    ] {
        let (mut w, b) = joint_world(kind, Default::default(), Default::default());
        tick(&mut w, 10);
        assert!(abs_f32(pos(&w, b).x) < 1e-6);
        assert!(abs_f32(w.body_transform(b).unwrap().q.twist_angle(Vec3::X)) < 0.01001);
    }
    let mut d = BodyDesc3d::default();
    d.rotation = Quat::from_axis_angle(Vec3::X, -3.13);
    let (mut w, b) = joint_world(Revolute(Some((3.13, 3.13)), None), d, Default::default());
    tick(&mut w, 1);
    let q = w.body_transform(b).unwrap().q;
    assert!(abs_f32(q.dot(d.rotation)) > 0.999);
    assert!(q.inv_mul(d.rotation).twist_angle(Vec3::X) > 0.);
    let (mut w, b) = joint_world(
        Distance(0., 1.),
        bullet(Vec3::ZERO, -Vec3::X),
        Default::default(),
    );
    tick(&mut w, 1);
    assert_eq!(w.body_velocity(b).unwrap().0, -Vec3::X);
}
#[test]
fn soft_residual_prevents_sleep() {
    let mut w = logged();
    let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::X), unit());
    let mut j = JointDesc3d::spherical(a, b, Default::default());
    j.hertz = 0.1;
    j.zeta = 1.;
    w.create_joint(j).unwrap();
    tick(&mut w, 60);
    let x = pos(&w, b).x;
    tick(&mut w, 60);
    assert!(pos(&w, b).x < x && x < 1.);
    assert_eq!(w.is_body_awake(b), Some(true));
}
#[test]
fn quarantined_anchor_with_and_without_detlog() {
    let run = |log| {
        let frame = JointFrame3d {
            local_anchor_b: Vec3::X * 1e38,
            ..Default::default()
        };
        let (mut w, b) = joint_world(JointKind3d::Spherical, Default::default(), frame);
        let mut c = *w.config();
        c.enable_determinism_log = log;
        w.set_config(c).unwrap();
        tick(&mut w, 1);
        assert_eq!(w.events().quarantined.len(), 1);
        assert_eq!(w.events().quarantined[0].body_id, b);
        if log {
            assert_eq!(w.last_determinism_log().entries().len(), 6);
        }
        c.enable_determinism_log = false;
        w.set_config(c).unwrap();
        digest(&w)
    };
    assert_eq!(run(false), run(true));
}
#[test]
fn kinematic_target_cancelled_on_new_locks() {
    let mut w = logged();
    let b = w.create_body(BodyDesc3d::kinematic_at(Vec3::ZERO)).unwrap();
    let q = Quat::from_axis_angle(Vec3::Y, std::f32::consts::PI);
    w.set_kinematic_target(b, Vec3::X, q).unwrap();
    w.set_body_locked_axes(b, LockedAxes3d(17)).unwrap();
    tick(&mut w, 1);
    assert_eq!(pos(&w, b), Vec3::ZERO);
    assert_eq!(w.body_transform(b).unwrap().q, Quat::IDENTITY);
    w.set_body_locked_axes(b, LockedAxes3d(0)).unwrap();
    let mut c = *w.config();
    c.substeps = 1;
    w.set_config(c).unwrap();
    w.set_kinematic_target(b, Vec3::ZERO, q).unwrap();
    tick(&mut w, 1);
    assert!(abs_f32(w.body_transform(b).unwrap().q.dot(q)) > 0.99999);
}
#[test]
fn parameter_and_geometry_errors_are_distinct() {
    let mut w = logged();
    let b = w.create_body(BodyDesc3d::default()).unwrap();
    assert_eq!(w.step(0.), Err(PhysicsError::InvalidParameter));
    assert_eq!(w.step(f32::NAN), Err(PhysicsError::NonFinite));
    let mut bad = unit();
    bad.friction = -1.;
    assert_eq!(w.attach_shape(b, bad), Err(PhysicsError::InvalidParameter));
    let bad = ShapeDesc3d::new(Shape3d::Box(Box3d {
        half_extents: Vec3::ZERO,
    }));
    assert_eq!(w.attach_shape(b, bad), Err(PhysicsError::DegenerateShape));
    w.state_digest(core::rollback::DigestMode::Semantic)
        .unwrap();
}

#[test]
fn failed_static_wake_keeps_old_proxy_and_sleep_set() {
    let mut w = logged();
    w.reserve_rollback_capacity(300, 4, 1, 1).unwrap();
    let (a, sh) = add(&mut w, BodyDesc3d::static_at(Vec3::Y * 10.), unit());
    for _ in 1..256 {
        w.create_body(BodyDesc3d::static_at(Vec3::Y * 20.)).unwrap();
    }
    let (b, _) = add(&mut w, BodyDesc3d::default(), unit());
    tick(&mut w, 60);
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let before = digest(&w);
    assert_eq!(
        w.set_body_transform(a, Vec3::ZERO, Quat::IDENTITY),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(digest(&w), before);
    assert_eq!(w.is_body_awake(b), Some(false));
    let mut hits = Vec::new();
    w.query_view()
        .unwrap()
        .overlap_point(Vec3::Y * 10., CollisionFilter::ALL, &mut hits)
        .unwrap();
    assert_eq!(hits, [sh]);
}
#[test]
fn hard_restore_does_not_detach_shape_pages_for_local_proxy_ids() {
    let mut w = logged();
    w.reserve_rollback_capacity(6, 6, 4, 0).unwrap();
    let (a, _) = add(&mut w, BodyDesc3d::static_at(Vec3::X * 12.), unit());
    add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), unit());
    let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y), unit());
    w.destroy_body(a).unwrap();
    w.sync_queries().unwrap();
    let mut other = restored(&mut w);
    tick(&mut w, 1);
    tick(&mut other, 1);
    assert_eq!(w.body_velocity(b), other.body_velocity(b));
    assert_eq!(digest(&w), digest(&other));
}

#[test]
fn lowered_page_ceiling_survives_restore() {
    let mut w = logged();
    assert_eq!(
        w.reserve_rollback_capacity(usize::MAX, 0, 0, 0),
        Err(PhysicsError::InvalidParameter)
    );
    w.reserve_rollback_capacity(8, 8, 8, 2).unwrap();
    let (b, _) = add(&mut w, BodyDesc3d::default(), unit());
    w.reserve_rollback_capacity(8, 8, 8, 0).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut other = logged();
    other.reserve_rollback_capacity(8, 8, 8, 2).unwrap();
    other.restore_snapshot(&snap).unwrap();
    for world in [&mut w, &mut other] {
        assert_eq!(
            world.set_body_locked_axes(b, LockedAxes3d(1)),
            Err(PhysicsError::CapacityExceeded)
        );
    }
}

#[test]
fn dynamic_conversion_validates_sensors_before_migration() {
    let mut w = logged();
    let (a, _) = add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), unit());
    let mut sensor = unit();
    sensor.is_sensor = true;
    sensor.density = 1e-40;
    w.attach_shape(a, sensor).unwrap();
    let before = digest(&w);
    assert!(w.set_body_type(a, BodyType::Dynamic).is_err());
    assert_eq!(before, digest(&w));
}

#[test]
fn static_compound_edits_wake_only_the_edited_footprint() {
    let mut w = World3d::try_with_config(-Vec3::Y * 9.81, SolverConfig::default()).unwrap();
    let (ground, first) = add(&mut w, BodyDesc3d::static_at(-Vec3::Y), unit());
    let mut tile = unit();
    tile.local_transform.p = Vec3::X * 5.;
    w.attach_shape(ground, tile.clone()).unwrap();
    let (a, _) = add(&mut w, BodyDesc3d::default(), unit());
    let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::X * 5.), unit());
    tick(&mut w, 120);
    assert_eq!(w.is_body_awake(a), Some(false));
    assert_eq!(w.is_body_awake(b), Some(false));
    tile.local_transform.p = Vec3::X * 10.;
    w.attach_shape(ground, tile).unwrap();
    assert_eq!(w.is_body_awake(a), Some(false));
    w.detach_shape(first).unwrap();
    assert_eq!(w.is_body_awake(a), Some(true));
    assert_eq!(w.is_body_awake(b), Some(false));
}

#[test]
fn sleep_capacity_error_precedes_integration() {
    let mut w = logged();
    let mut cfg = *w.config();
    cfg.sleep_time_threshold = DT;
    w.set_config(cfg).unwrap();
    w.reserve_rollback_capacity(300, 2, 0, 1).unwrap();
    add(&mut w, BodyDesc3d::default(), unit());
    for _ in 0..255 {
        w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    }
    add(&mut w, BodyDesc3d::dynamic_at(Vec3::X * 3.), unit());
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let before = digest(&w);
    assert_eq!(w.step(DT), Err(PhysicsError::CapacityExceeded));
    assert_eq!(digest(&w), before);
    w.reserve_rollback_capacity(300, 2, 0, 2).unwrap();
    tick(&mut w, 1);
}

#[test]
fn mixed_rank_joint_batches_match_across_widths() {
    use JointKind3d::*;
    let run = |mode| {
        let mut w = logged();
        let mut cfg = *w.config();
        cfg.simd_mode = mode;
        w.set_config(cfg).unwrap();
        for i in 0..37 {
            let p = Vec3::X * (i * 4) as f32;
            let a = w.create_body(BodyDesc3d::static_at(p)).unwrap();
            let mut desc = BodyDesc3d::dynamic_at(p);
            desc.locked_axes = LockedAxes3d([7, 8, 10, 32, 0][i % 5]);
            desc.angular_velocity = Vec3::X;
            desc.linear_velocity = Vec3::Y;
            let (b, _) = add(&mut w, desc, unit());
            let frame = JointFrame3d {
                local_anchor_a: Vec3::splat(1.),
                local_anchor_b: Vec3::splat(1.),
                ..Default::default()
            };
            let kind = [
                Spherical,
                Fixed,
                Prismatic(None, None),
                Motor(Vec3::X * 1e20, Vec3::Y, 3., 1.),
                Generic6Dof([JointAxis3d::Locked; 6]),
            ][i / 8];
            w.create_joint(JointDesc3d::new(a, b, frame, kind)).unwrap();
        }
        tick(&mut w, 8);
        assert!(w.events().quarantined.is_empty());
        digest(&w)
    };
    let expected = run(SimdMode::Scalar4);
    assert_eq!(run(SimdMode::Wide4), expected);
    #[cfg(target_arch = "x86_64")]
    assert_eq!(run(SimdMode::Avx2), expected);
}

#[test]
fn dirty_queries_skip_reserved_slots_and_reject_unknown_type_bits() {
    let mut w = logged();
    w.reserve_rollback_capacity(16, 512, 16, 1).unwrap();
    let (_, sh) = add(&mut w, BodyDesc3d::default(), unit());
    let mut hits = Vec::new();
    w.overlap_point(Vec3::ZERO, QueryFilter3d::ALL, &mut hits)
        .unwrap();
    assert_eq!(hits, [sh]);
    let mut filter = QueryFilter3d::ALL;
    filter.body_types = 8;
    assert_eq!(
        w.overlap_point(Vec3::ZERO, filter, &mut hits),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(hits, [sh]);
    assert!(matches!(
        w.cast_ray_f64(DVec3::ZERO, Vec3::X, 1., filter),
        Err(PhysicsError::InvalidParameter)
    ));
}

#[test]
fn restore_reconciles_both_enabled_transitions() {
    for enabled in [true, false] {
        let mut w = logged();
        let (id, sh) = add(&mut w, BodyDesc3d::default(), unit());
        w.set_body_enabled(id, enabled).unwrap();
        w.sync_queries().unwrap();
        let mut snap = World3dSnapshot::default();
        w.capture_snapshot(&mut snap);
        let before = digest(&w);
        w.set_body_enabled(id, !enabled).unwrap();
        w.sync_queries().unwrap();
        w.restore_snapshot(&snap).unwrap();
        assert_eq!(before, digest(&w));
        let mut hits = Vec::new();
        w.query_view()
            .unwrap()
            .overlap_point(Vec3::ZERO, CollisionFilter::ALL, &mut hits)
            .unwrap();
        assert_eq!(hits, if enabled { vec![sh] } else { vec![] });
        w.set_body_enabled(id, true).unwrap();
        tick(&mut w, 1);
        w.overlap_point(Vec3::ZERO, CollisionFilter::ALL, &mut hits)
            .unwrap();
        assert_eq!(hits, [sh]);
    }
}
#[test]
fn chunk_speculation_is_independent_of_fat_proxy_history() {
    let mut w = logged();
    w.set_config(SolverConfig {
        speculative_distance: 0.02,
        ..*w.config()
    })
    .unwrap();
    w.reserve_rollback_capacity(2, 2, 0, 2).unwrap();
    w.mount_static_chunk(chunk(DVec3::ZERO, Vec3::splat(0.5)))
        .unwrap();
    add(
        &mut w,
        bullet(Vec3::X * 1.052, -Vec3::X * (0.036 / DT)),
        unit(),
    );
    tick(&mut w, 1);
    let mut branch = restored(&mut w);
    for expected in [Err(PhysicsError::CapacityExceeded), Ok(())] {
        if expected.is_ok() {
            for world in [&mut w, &mut branch] {
                world.reserve_rollback_capacity(2, 2, 1, 2).unwrap();
            }
        }
        let published = w.last_determinism_log().entries().to_vec();
        let restored = branch.last_determinism_log().entries().to_vec();
        assert_eq!(w.step(DT), expected);
        assert_eq!(branch.step(DT), expected);
        if expected.is_err() {
            assert!(!published.is_empty());
            assert_eq!(w.last_determinism_log().entries(), published);
            assert_eq!(branch.last_determinism_log().entries(), restored);
        } else {
            assert_eq!(
                w.last_determinism_log().entries(),
                branch.last_determinism_log().entries()
            );
        }
        assert_eq!(digest(&w), digest(&branch));
    }
}
#[test]
fn five_independent_pairs_do_not_share_hit_measurement() {
    let run = |mode| {
        let mut w = logged();
        w.set_config(SolverConfig {
            simd_mode: mode,
            ..*w.config()
        })
        .unwrap();
        for i in 0..5 {
            let p = Vec3::X * (i as f32 * 10.);
            let mut base = BodyDesc3d::kinematic_at(p + Vec3::new(0.7, 0.7, 0.));
            if i == 0 {
                base.linear_velocity = Vec3::new(-3e38, -3e38, 0.);
            }
            let mut sphere = ball();
            sphere.friction = 0.;
            sphere.enable_hit_events = i == 4;
            add(&mut w, base, sphere.clone());
            let mut d = BodyDesc3d::dynamic_at(p);
            d.locked_axes = LockedAxes3d(59);
            d.linear_velocity = Vec3::Z;
            add(&mut w, d, sphere);
        }
        tick(&mut w, 1);
        assert_eq!(w.step_profile().active, 5);
        assert!(w.events().quarantined.is_empty());
        (w.events().quarantined.clone(), digest(&w))
    };
    let oracle = run(SimdMode::Scalar4);
    assert_eq!(oracle, run(SimdMode::Wide4));
    #[cfg(target_arch = "x86_64")]
    assert_eq!(oracle, run(SimdMode::Avx2));
}
#[test]
fn locked_cube_resolves_opposite_corner_velocities() {
    let mut w = logged();
    floor(&mut w);
    let mut shape = unit();
    shape.density = 1.5;
    shape.friction = 0.;
    let mut d = BodyDesc3d::dynamic_at(Vec3::Y * 0.5);
    d.angular_velocity = Vec3::X * 2.;
    d.locked_axes = LockedAxes3d(55);
    let (id, _) = add(&mut w, d, shape);
    tick(&mut w, 1);
    assert_eq!(w.body_velocity(id).unwrap().1, Vec3::ZERO);
    // With effective-mass angular contact compliance (M2-04 / CPR-P1-8), the locked
    // cube stops its opposite-corner rotation within a tiny compliant tilt (< 1e-4 rad).
    let q = w.body_transform(id).unwrap().q;
    assert!(q.x.abs() < 1e-4 && q.y == 0. && q.z == 0., "{q:?}");
}
#[test]
fn eccentric_centimetre_joint_keeps_free_translation() {
    let mut w = logged();
    let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let (b, _) = add(&mut w, BodyDesc3d::default(), cube(Vec3::splat(0.005)));
    w.set_body_linear_velocity(b, Vec3::X).unwrap();
    w.create_joint(JointDesc3d::spherical(
        a,
        b,
        JointFrame3d {
            local_anchor_a: Vec3::X * 3.,
            local_anchor_b: Vec3::X * 3.,
            ..Default::default()
        },
    ))
    .unwrap();
    tick(&mut w, 3);
    assert!(w.body_velocity(b).unwrap().0.x.abs() < 0.01);
    assert!(pos(&w, b).x.abs() < 0.001);
    assert!(w.events().quarantined.is_empty());
}
fn zero_margin() -> World3d {
    let mut w = logged();
    w.set_config(SolverConfig {
        speculative_distance: 0.,
        ..*w.config()
    })
    .unwrap();
    w
}
#[test]
fn eccentric_ccd_preserves_microscopic_gap() {
    let mut w = zero_margin();
    add(&mut w, BodyDesc3d::static_at(Vec3::X * 1.000005), ball());
    let mut sh = ball();
    sh.local_transform.p = Vec3::X * 128.;
    let (id, _) = add(&mut w, bullet(-Vec3::X * 128., Vec3::X * 240.), sh);
    tick(&mut w, 1);
    assert!(pos(&w, id).x < -127.99);
    assert!(w.body_velocity(id).unwrap().0.x.abs() < 0.001);
    assert_eq!(w.events().contacts.len(), 1);
}
#[test]
fn microscopic_grazing_gap_is_not_contact() {
    let mut w = zero_margin();
    add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), ball());
    let (id, _) = add(
        &mut w,
        bullet(-Vec3::X * 1.000005, Vec3::new(0.002, 1., 0.) * (1. / DT)),
        ball(),
    );
    tick(&mut w, 1);
    assert!((pos(&w, id).y - 1.).abs() < 1e-6);
    assert!(w.events().contacts.is_empty());
}
#[test]
fn ray_keeps_exact_f32_endpoint_only() {
    let mut w = logged();
    add(
        &mut w,
        BodyDesc3d::static_at(Vec3::ZERO),
        cube(Vec3::splat(0.7)),
    );
    w.sync_queries().unwrap();
    let ray = |t| {
        w.cast_ray_f64(DVec3::new(-1., 0., 0.), Vec3::X, t, CollisionFilter::ALL)
            .unwrap()
    };
    let t = 0.3_f32 as f64;
    assert_eq!(ray(t).unwrap().t, t);
    assert!(ray(t.next_down()).is_none());
}
#[test]
fn ccd_overflow_is_quarantined_with_or_without_tracing() {
    let run = |trace| {
        let mut w = zero_margin();
        w.set_config(SolverConfig {
            enable_determinism_log: trace,
            ..*w.config()
        })
        .unwrap();
        add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), ball());
        let mut sh = ball();
        sh.density = 1e20;
        sh.enable_hit_events = true;
        let (id, sid) = add(&mut w, bullet(-Vec3::X * 2., Vec3::X * 1e19), sh);
        w.step(DT).unwrap();
        assert!(w.events().contacts.is_empty());
        assert_eq!(w.events().quarantined.len(), 1);
        assert_eq!(w.events().quarantined[0].body_id, id);
        let result = digest(&w);
        let pose = w.body_transform(id).unwrap();
        let mut snap = World3dSnapshot::default();
        w.capture_snapshot(&mut snap);
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes).unwrap();
        let mut restored = World3d::new();
        restored.restore_snapshot(&snap).unwrap();
        let mut decoded = World3d::new();
        decoded.decode_binary_state(&bytes).unwrap();
        let mut again = Vec::new();
        decoded.encode_binary_state(&mut again).unwrap();
        assert_eq!(again, bytes);
        for world in [&mut w, &mut restored, &mut decoded] {
            assert_eq!(world.is_body_quarantined(id), Some(true));
            assert_eq!(world.is_body_enabled(id), Some(false));
            assert_eq!(world.is_body_awake(id), Some(false));
            let err = Err(PhysicsError::InvalidParameter);
            assert_eq!(world.set_body_enabled(id, true), err);
            assert_eq!(world.set_body_sleeping(id, true), err);
            assert_eq!(world.wake_body(id), err);
            assert_eq!(world.apply_force(id, Vec3::X), err);
            assert_eq!(world.set_body_velocity(id, Vec3::X, Vec3::ZERO), err);
            assert_eq!(world.set_body_transform(id, Vec3::Y, Quat::IDENTITY), err);
            assert_eq!(world.set_shape_material(sid, 0.5, 0., 0.), err);
            assert_eq!(
                world.reconcile_body_state(id, pose, Vec3::ZERO, Vec3::ZERO, Default::default()),
                Err(PhysicsError::InvalidParameter)
            );
            world.step(DT).unwrap();
            assert_eq!(world.body_transform(id), Some(pose));
            assert!(world.events().quarantined.is_empty());
            let mut hits = Vec::new();
            world
                .sync_queries()
                .unwrap()
                .overlap_point(pose.p, CollisionFilter::ALL, &mut hits)
                .unwrap();
            assert!(hits.is_empty());
            world.destroy_body(id).unwrap();
            assert_eq!(world.is_body_quarantined(id), None);
        }
        result
    };
    assert_eq!(run(false), run(true));
}
#[test]
fn unmount_preflights_separated_geometric_sleeper() {
    let mut w = logged();
    w.reserve_rollback_capacity(300, 4, 1, 1).unwrap();
    let mount = w
        .mount_static_chunk(chunk(DVec3::ZERO, Vec3::splat(0.5)))
        .unwrap();
    for _ in 1..256 {
        w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    }
    let (id, _) = add(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::new(0.9, 0.9, 0.)),
        ball(),
    );
    tick(&mut w, 60);
    assert_eq!(w.is_body_awake(id), Some(false));
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let before = (digest(&w), w.static_revision());
    assert_eq!(
        w.unmount_static_chunk(mount),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(before, (digest(&w), w.static_revision()));
    let mut hits = Vec::new();
    w.query_view()
        .unwrap()
        .overlap_point(Vec3::ZERO, CollisionFilter::ALL, &mut hits)
        .unwrap();
    assert_eq!(hits.len(), 1);
    w.reserve_rollback_capacity(300, 4, 1, 2).unwrap();
    w.unmount_static_chunk(mount).unwrap();
    assert_eq!(w.is_body_awake(id), Some(true));
}
#[test]
fn separated_sleeping_sensor_retires_its_cached_contact() {
    let mut w = zero_margin();
    w.set_config(SolverConfig {
        sleep_time_threshold: DT,
        ..*w.config()
    })
    .unwrap();
    let mut sensor = unit();
    sensor.is_sensor = true;
    let (_, sh) = add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), sensor);
    let mut d = BodyDesc3d::dynamic_at(Vec3::X * 0.9999);
    d.linear_velocity = Vec3::X * 0.03;
    let (id, other) = add(&mut w, d, unit());
    tick(&mut w, 1);
    assert!(w.events().sensors[0].entered);
    assert_eq!(w.is_body_awake(id), Some(false));
    assert!(pos(&w, id).x > 1.);
    w.detach_shape(sh).unwrap();
    assert_eq!(w.is_body_awake(id), Some(true));
    tick(&mut w, 1);
    assert_eq!(w.events().sensors.len(), 1);
    let exit = w.events().sensors[0];
    assert!(!exit.entered);
    assert_eq!(exit.sensor_shape, sh);
    assert_eq!(w.manifold_count(sh, other), 0);
    let mut branch = restored(&mut w);
    branch.wake_body(id).unwrap();
    tick(&mut branch, 1);
    assert!(branch.events().sensors.is_empty());
}
#[test]
fn detection_budget_fails_before_waking_two_box_island() {
    let mut w = logged();
    w.reserve_rollback_capacity(3, 3, 1, 3).unwrap();
    let (a, _) = add(&mut w, BodyDesc3d::default(), unit());
    let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::X), unit());
    tick(&mut w, 60);
    let (c, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::X * 2.), unit());
    let before = digest(&w);
    assert_eq!(w.step(DT), Err(PhysicsError::CapacityExceeded));
    assert_eq!(before, digest(&w));
    assert_eq!(
        [a, b, c].map(|id| w.is_body_awake(id).unwrap()),
        [false, false, true]
    );
    w.reserve_rollback_capacity(3, 3, 2, 3).unwrap();
    tick(&mut w, 1);
    assert_eq!(w.awake_dynamic_body_count(), 3);
}
#[test]
fn batch_rejects_overflow_in_free_axis_displacement() {
    let mut w = logged();
    let mut desc = BodyDesc3d::kinematic_at(-Vec3::X * (f32::MAX / 10.));
    desc.locked_axes = LockedAxes3d(2);
    let id = w.create_body(desc).unwrap();
    let before = digest(&w);
    let mut buf = CommandBuffer3d::default();
    buf.create_body(BodyDesc3d::default());
    buf.push(id, BodyWrite3d::Target(Vec3::X * f32::MAX, Quat::IDENTITY));
    assert_eq!(
        w.apply_batch_ordered(&mut [buf]),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(digest(&w), before);
}
#[test]
fn destroy_skips_degenerate_intermediate_mass() {
    let mut w = logged();
    let sphere = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.).unwrap()));
    let (id, a) = add(&mut w, BodyDesc3d::default(), sphere.clone());
    let b = w.attach_shape(id, sphere.clone()).unwrap();
    let c = w.attach_shape(id, sphere).unwrap();
    w.set_shape_density(a, 1e-22).unwrap();
    w.destroy_body(id).unwrap();
    assert_eq!(w.body_count(), 0);
    for sh in [a, b, c] {
        assert!(w.shape(sh).is_none());
    }
    tick(&mut w, 1);
}
#[test]
fn target_checks_bounds_and_cannot_escape_quarantine() {
    let mut w = logged();
    let mut sh = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.).unwrap()));
    let p = Vec3::X * 2e38;
    sh.local_transform.p = p;
    let (id, _) = add(&mut w, BodyDesc3d::kinematic_at(Vec3::ZERO), sh);
    let before = digest(&w);
    assert_eq!(
        w.set_kinematic_target(id, p, Quat::IDENTITY),
        Err(PhysicsError::NonFinite)
    );
    let mut buf = CommandBuffer3d::default();
    buf.push(id, BodyWrite3d::Target(p, Quat::IDENTITY));
    assert_eq!(
        w.apply_batch_ordered(&mut [buf]),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(digest(&w), before);
    w.set_kinematic_target(id, -p, Quat::IDENTITY).unwrap();
    tick(&mut w, 1);
    assert_eq!(w.events().quarantined.len(), 1);
    assert_eq!(pos(&w, id), Vec3::ZERO);
    tick(&mut w, 1);
    assert!(w.events().quarantined.is_empty());
}
#[test]
fn invalid_batch_preserves_last_spare_page() {
    let mut w = logged();
    w.reserve_rollback_capacity(257, 0, 0, 1).unwrap();
    let ids: Vec<_> = (0..257)
        .map(|_| w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap())
        .collect();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    for p in [f32::NAN, 1.] {
        let mut buf = CommandBuffer3d::default();
        for &id in &[ids[0], ids[256]] {
            buf.push(id, BodyWrite3d::Pose(Vec3::X * p, Quat::IDENTITY));
        }
        assert_eq!(
            w.apply_batch_ordered(&mut [buf]),
            Err(if p.is_nan() {
                PhysicsError::NonFinite
            } else {
                PhysicsError::CapacityExceeded
            })
        );
    }
    w.set_body_locked_axes(ids[256], LockedAxes3d(1)).unwrap();
}
#[test]
fn restore_sizes_spares_for_wider_directories() {
    let mut w = logged();
    w.reserve_rollback_capacity(8192, 0, 0, 1).unwrap();
    let id = w.create_body(BodyDesc3d::default()).unwrap();
    w.reserve_rollback_capacity(1, 0, 0, 1).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut other = logged();
    other.reserve_rollback_capacity(1, 0, 0, 1).unwrap();
    other.restore_snapshot(&snap).unwrap();
    other.set_body_locked_axes(id, LockedAxes3d(1)).unwrap();
}
#[test]
fn restored_or_invalidated_pairs_do_not_block_shrink() {
    let mut w = logged();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let (a, _) = add(&mut w, BodyDesc3d::default(), ball());
    add(&mut w, BodyDesc3d::dynamic_at(Vec3::X), ball());
    tick(&mut w, 1);
    w.set_body_enabled(a, false).unwrap();
    w.reserve_rollback_capacity(2, 2, 0, 1).unwrap();
    w.set_body_enabled(a, true).unwrap();
    w.reserve_rollback_capacity(2, 2, 1, 1).unwrap();
    tick(&mut w, 1);
    w.restore_snapshot(&snap).unwrap();
    w.reserve_rollback_capacity(0, 0, 0, 0).unwrap();
}

#[test]
fn failed_due_mount_or_detection_preserves_publication_and_queue() {
    let mut w = logged();
    let (a, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y), unit());
    add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), unit());
    w.set_body_linear_velocity(a, Vec3::X).unwrap();
    w.step(DT).unwrap();
    assert!(!w.events().contacts.is_empty());
    assert!(!w.moved_bodies().is_empty());
    let terrain = HeightField3d::try_new(3, 3, Vec3::splat(1.), vec![0.; 9], None, None).unwrap();
    let blob = prepare_static_chunk_heightfield(terrain, DVec3::new(100., 0., 0.)).unwrap();
    let tick = w.step_index();
    w.queue_static_chunk_mount(tick, 7, 1, blob).unwrap();
    add(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y + Vec3::X * 0.8),
        unit(),
    );
    let ray = Ray3d {
        origin: Vec3::Y * 4.,
        dir: -Vec3::Y,
        max_t: 8.,
    };
    let epoch = w.sync_queries().unwrap().epoch;
    assert_eq!(w.query_view().unwrap().kind, QueryEpoch3d::Synced);
    let hit = w.cast_ray(ray, QueryFilter3d::ALL).unwrap().unwrap();
    let events = w.events().clone();
    let log = w.last_determinism_log().entries().to_vec();
    let moves = w.moved_bodies().to_vec();
    for limit in [3, 4] {
        w.reserve_rollback_capacity(limit, limit, 1, 4).unwrap();
        let before = digest(&w);
        assert_eq!(w.step(DT), Err(PhysicsError::CapacityExceeded));
        assert_eq!(w.step_index(), tick);
        assert_eq!(digest(&w), before);
        assert_eq!(w.static_chunk(7), None);
        assert_eq!(w.events().contacts, events.contacts);
        assert_eq!(w.events().sensors, events.sensors);
        assert_eq!(w.events().quarantined, events.quarantined);
        assert_eq!(w.last_determinism_log().entries(), log);
        assert_eq!(w.moved_bodies(), moves);
        let view = w.query_view().unwrap();
        assert_eq!((view.epoch, view.kind), (epoch, QueryEpoch3d::Synced));
        let after = view.cast_ray(ray, QueryFilter3d::ALL).unwrap().unwrap();
        assert_eq!(
            (after.t, after.body_id, after.shape_id, after.point),
            (hit.t, hit.body_id, hit.shape_id, hit.point)
        );
    }
    w.reserve_rollback_capacity(4, 4, 6, 4).unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.static_chunk(7).unwrap().1, 1);
    assert_eq!(w.query_view().unwrap().kind, QueryEpoch3d::Committed);
}

#[test]
fn finite_large_kinematic_escape_updates_the_published_proxy() {
    let mut w = logged();
    let (body, shape) = add(&mut w, BodyDesc3d::kinematic_at(Vec3::ZERO), unit());
    let p = Vec3::X * (f32::MAX * 0.75);
    w.set_kinematic_target(body, p, Quat::IDENTITY).unwrap();
    w.step(1.).unwrap();
    assert_eq!(pos(&w, body), p);
    let mut hits = Vec::new();
    w.query_view()
        .unwrap()
        .overlap_point(p, CollisionFilter::ALL, &mut hits)
        .unwrap();
    assert_eq!(hits, [shape]);
    w.overlap_point(Vec3::ZERO, CollisionFilter::ALL, &mut hits)
        .unwrap();
    assert!(hits.is_empty());
}

#[test]
fn parked_or_converted_bodies_never_reapply_old_loads() {
    for change in 0..4 {
        let mut w = logged();
        let (b, _) = add(&mut w, BodyDesc3d::default(), unit());
        w.apply_force(b, Vec3::X).unwrap();
        w.apply_torque(b, Vec3::Z).unwrap();
        match change {
            0 => w.clear_body_forces(b).unwrap(),
            1 => {
                w.set_body_enabled(b, false).unwrap();
                w.set_body_enabled(b, true).unwrap();
            }
            _ => {
                w.set_body_type(
                    b,
                    if change == 2 {
                        BodyType::Kinematic
                    } else {
                        BodyType::Static
                    },
                )
                .unwrap();
                w.set_body_type(b, BodyType::Dynamic).unwrap();
            }
        }
        w.step(DT).unwrap();
        assert_eq!(w.body_velocity(b), Some((Vec3::ZERO, Vec3::ZERO)));
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn locked_translation_preserves_every_free_target_bit() {
    let mut w = World3dF64::new();
    let mut desc = BodyDesc3d::kinematic_at(DVec3::ZERO);
    desc.locked_axes = LockedAxes3d(1);
    let b = w.create_body(desc).unwrap();
    let y = 1. + 1. / (1u64 << 30) as f64;
    w.set_kinematic_target(b, DVec3::new(5., y, 0.), Quat::IDENTITY)
        .unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.body_transform(b).unwrap().p, DVec3::new(0., y, 0.));
}

#[test]
fn mounted_chunk_uses_body_precision_across_rebase() {
    fn check<P: WorldPos3>(expected: f32) {
        let mut w = World3dCore::<P>::new();
        w.mount_static_chunk(chunk(DVec3::new(100_000_003., 0., 0.), Vec3::splat(0.5)))
            .unwrap();
        w.shift_origin(P::from_dvec3(DVec3::new(100_000_000., 0., 0.)))
            .unwrap();
        let ray = |x| Ray3d {
            origin: Vec3::new(x, 2., 0.),
            dir: -Vec3::Y,
            max_t: 4.,
        };
        let hit = w
            .cast_ray(ray(expected), QueryFilter3d::ALL)
            .unwrap()
            .unwrap();
        assert_eq!(
            w.body_transform(hit.body_id).unwrap().p.to_dvec3().x,
            f64::from(expected)
        );
        assert!(
            w.cast_ray(ray(3. - expected), QueryFilter3d::ALL)
                .unwrap()
                .is_none()
        );
    }
    check::<Vec3>(0.);
    #[cfg(feature = "f64-world")]
    check::<DVec3>(3.);
}

#[test]
fn locked_axes_restrict_world_inertia_before_inversion() {
    for locks in [16, 16 | 32] {
        let mut w = world(Vec3::ZERO);
        let mut d = BodyDesc3d::default();
        d.locked_axes = LockedAxes3d(locks);
        let (id, _) = add(&mut w, d, unit());
        let inertia = SymMat3 {
            xx: 2.,
            yy: 2.,
            zz: 2.,
            xy: 1.,
            xz: 0.,
            yz: 0.,
        };
        w.set_body_mass_properties(id, 1., Vec3::ZERO, inertia)
            .unwrap();
        w.apply_angular_impulse(id, Vec3::X + Vec3::Y).unwrap();
        assert_eq!(w.body_velocity(id).unwrap().1, Vec3::X * 0.5);
    }
}

#[test]
fn fixture_mass_changes_preserve_origin_velocity_once() {
    let mut w = world(Vec3::ZERO);
    let mut d = BodyDesc3d::dynamic_at(Vec3::X);
    d.angular_velocity = Vec3::Z * 2.;
    d.rotation = Quat::from_axis_angle(Vec3::Z, 0.42);
    d.linear_velocity = Vec3::Y;
    let (id, _) = add(&mut w, d, unit());
    let check = |w: &World3d| {
        assert!((w.velocity_at_point(id, d.position).unwrap() - Vec3::Y).length() < 1e-5)
    };
    let mut shape = unit();
    shape.local_transform.p = Vec3::X * 2.;
    let other = w.attach_shape(id, shape).unwrap();
    check(&w);
    w.set_shape_density(other, 2.).unwrap();
    check(&w);
    w.set_shape_local_transform(
        other,
        Transform3 {
            p: Vec3::Y,
            ..Transform3::IDENTITY
        },
    )
    .unwrap();
    check(&w);
    w.detach_shape(other).unwrap();
    check(&w);
    w.set_body_mass_properties(id, 2., Vec3::X, SymMat3::from_diagonal(Vec3::splat(2.)))
        .unwrap();
    check(&w);
    d.locked_axes = LockedAxes3d(3);
    let (locked, _) = add(&mut w, d, unit());
    w.set_body_mass_properties(locked, 1., Vec3::X, SymMat3::from_diagonal(Vec3::splat(1.)))
        .unwrap();
    assert_eq!(w.body_velocity(locked).unwrap().0, Vec3::ZERO);
}

#[test]
fn fast_asymmetric_midpoint_preserves_kinetic_energy() {
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            substeps: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let mut d = BodyDesc3d::default();
    d.angular_velocity = Vec3::new(32., 48., 40.);
    let (id, _) = add(&mut w, d, unit());
    let inertia = SymMat3::from_diagonal(Vec3::new(1., 4., 5.));
    w.set_body_mass_properties(id, 1., Vec3::ZERO, inertia)
        .unwrap();
    let energy = |v: Vec3| v.dot(inertia.mul_vec3(v));
    for _ in 0..20 {
        tick(&mut w, 1);
        let local = w
            .body_transform(id)
            .unwrap()
            .q
            .inv_rotate(w.body_velocity(id).unwrap().1);
        let drift = energy(local) / energy(d.angular_velocity) - 1.;
        assert!(drift.abs() < 5e-5, "{drift}");
    }
}

#[test]
fn sensor_overlap_does_not_join_or_wake_sleep_islands() {
    for manual in [true, false] {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                sleep_time_threshold: 2. * DT,
                ..Default::default()
            },
        )
        .unwrap();
        let (a, _) = add(&mut w, BodyDesc3d::default(), unit());
        let mut d = BodyDesc3d::dynamic_at(Vec3::X * 2.);
        d.enable_sleep = false;
        let (b, _) = add(&mut w, d, unit());
        let mut sensor = cube(Vec3::splat(3.));
        sensor.is_sensor = true;
        w.attach_shape(b, sensor).unwrap();
        tick(&mut w, 1);
        assert_eq!(w.events().sensors.len(), 1);
        if manual {
            w.set_body_sleeping(a, true).unwrap();
        }
        tick(&mut w, 3);
        assert_eq!(w.is_body_awake(a), Some(false));
        assert_eq!(w.is_body_awake(b), Some(true));
        assert!(w.events().sensors.is_empty());
    }
}

#[test]
fn gravity_changes_reset_timers_and_slow_free_fall_never_sleeps() {
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            sleep_time_threshold: 3. * DT,
            ..Default::default()
        },
    )
    .unwrap();
    let (a, _) = add(&mut w, BodyDesc3d::default(), unit());
    let mut d = BodyDesc3d::dynamic_at(Vec3::X * 3.);
    d.gravity_scale = 0.;
    let (b, _) = add(&mut w, d, unit());
    tick(&mut w, 2);
    w.set_gravity(-Vec3::Y * 0.01).unwrap();
    tick(&mut w, 1);
    assert_eq!(w.is_body_awake(b), Some(true));
    tick(&mut w, 4);
    assert_eq!(w.is_body_awake(a), Some(true));
    assert_eq!(w.is_body_awake(b), Some(false));
    w.set_gravity(-Vec3::Y).unwrap();
    assert_eq!(w.is_body_awake(b), Some(true));
}

#[test]
fn slack_joint_and_speculative_floor_do_not_support_free_fall() {
    let mut w = World3d::try_with_config(
        -Vec3::Y * 0.01,
        SolverConfig {
            sleep_time_threshold: DT,
            speculative_distance: 0.02,
            ..Default::default()
        },
    )
    .unwrap();
    let ground = floor(&mut w);
    let (id, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 0.51), unit());
    let mut joint = JointDesc3d::distance(ground, id, Default::default(), 0., 2.);
    joint.collide_connected = true;
    w.create_joint(joint).unwrap();
    tick(&mut w, 3);
    assert_eq!(w.is_body_awake(id), Some(true));
    assert!(w.body_velocity(id).unwrap().0.y < 0.);
}

#[test]
fn ccd_oncoming_dynamic_pair_shares_toi_and_momentum() {
    for both in [false, true] {
        let mut w = logged();
        let mut target = bullet(Vec3::X * 2., -Vec3::X * 240.);
        target.is_bullet = both;
        target.extra_substeps = 3;
        let (b, _) = add(&mut w, target, ball());
        let (a, _) = add(&mut w, bullet(-Vec3::X * 2., Vec3::X * 240.), ball());
        tick(&mut w, 1);
        for (id, x) in [(a, -0.5), (b, 0.5)] {
            assert!((pos(&w, id).x - x).abs() < 1e-4, "{:?}", pos(&w, id));
            assert!(w.body_velocity(id).unwrap().0.length() < 1e-3);
        }
    }
}

#[test]
fn ccd_wakes_and_transfers_impulse_to_sleeping_target() {
    let mut w = logged();
    let (target, _) = add(&mut w, BodyDesc3d::default(), ball());
    tick(&mut w, 90);
    assert_eq!(w.is_body_awake(target), Some(false));
    let (a, _) = add(&mut w, bullet(-Vec3::X * 2., Vec3::X * 240.), ball());
    tick(&mut w, 1);
    assert_eq!(w.is_body_awake(target), Some(true));
    for id in [a, target] {
        assert!((w.body_velocity(id).unwrap().0.x - 120.).abs() < 1e-3);
    }
}

fn thin_wall(w: &mut World3d, x: f32) {
    add(
        w,
        BodyDesc3d::static_at(Vec3::X * x),
        cube(Vec3::new(0.005, 3., 3.)),
    );
}

#[test]
fn ccd_reversed_end_velocity_still_clamps_the_earlier_hit() {
    let mut w = world(-Vec3::X * 18000.);
    thin_wall(&mut w, 0.);
    let (a, _) = add(&mut w, bullet(-Vec3::X * 1.1, Vec3::X * 240.), ball());
    tick(&mut w, 1);
    assert!((pos(&w, a).x + 0.505).abs() < 1e-4, "{:?}", pos(&w, a));
    assert!(w.body_velocity(a).unwrap().0.x < -59.);
}

#[test]
fn ccd_flush_and_high_spin_spheres_stop_at_thin_wall() {
    for (start, speed, spin) in [(0.505, 240., 0.), (0.512, 2.4, 360.)] {
        let mut w = logged();
        w.set_config(SolverConfig {
            speculative_distance: 0.,
            ..*w.config()
        })
        .unwrap();
        thin_wall(&mut w, 0.);
        let mut d = bullet(-Vec3::X * start, Vec3::X * speed);
        d.angular_velocity = Vec3::X * spin;
        let (a, _) = add(&mut w, d, ball());
        tick(&mut w, 1);
        assert!(
            (pos(&w, a).x + 0.505).abs() < 1e-4,
            "{spin} {:?}",
            pos(&w, a)
        );
    }
}

#[test]
fn ccd_thin_plate_spin_and_large_slop_cannot_hide_impacts() {
    for spin in [true, false] {
        let mut w = logged();
        w.set_config(SolverConfig {
            speculative_distance: 0.,
            linear_slop: if spin { 0.005 } else { 0.5 },
            ..*w.config()
        })
        .unwrap();
        thin_wall(&mut w, 0.);
        let mut d = bullet(-Vec3::X * 0.0095, Vec3::ZERO);
        if spin {
            d.angular_velocity = Vec3::Z * 0.2;
        } else {
            d.linear_velocity = Vec3::X * 3.;
        }
        let (a, _) = add(&mut w, d, cube(Vec3::new(0.0025, 1., 0.5)));
        tick(&mut w, 1);
        let t = w.body_transform(a).unwrap();
        let edge = t.p + t.q.rotate(Vec3::new(0.0025, -1., 0.));
        assert!((edge.x + 0.005).abs() < 1e-4, "{spin} {edge:?}");
    }
}

#[test]
fn ccd_flat_impact_has_no_tipping_impulse() {
    for shape in [
        unit(),
        ShapeDesc3d::new(Shape3d::Cylinder(Cylinder3d::try_new(0.5, 0.4).unwrap())),
    ] {
        let mut w = logged();
        floor(&mut w);
        let (a, _) = add(&mut w, bullet(Vec3::Y * 2., -Vec3::Y * 240.), shape);
        tick(&mut w, 1);
        let (v, spin) = w.body_velocity(a).unwrap();
        assert!(
            (pos(&w, a).y - 0.5).abs() < 1e-4 && spin.length() < 1e-3 && v.length() < 1e-3,
            "{v:?} {spin:?}"
        );
    }
}

#[test]
fn ccd_kinematic_carry_stops_at_opposing_wall() {
    let mut w = logged();
    thin_wall(&mut w, 1.5);
    let (plate, _) = add(
        &mut w,
        BodyDesc3d::kinematic_at(-Vec3::X * 2.),
        cube(Vec3::new(0.1, 2., 2.)),
    );
    let (a, _) = add(&mut w, bullet(Vec3::ZERO, Vec3::ZERO), ball());
    w.set_kinematic_target(plate, Vec3::X * 3., Quat::IDENTITY)
        .unwrap();
    tick(&mut w, 1);
    assert!((pos(&w, a).x - 0.995).abs() < 1e-4, "{:?}", pos(&w, a));
    assert!(w.body_velocity(a).unwrap().0.x < 1e-3);
}

#[test]
fn ccd_iteration_cap_cannot_advance_through_the_last_safe_pose() {
    let mut w = logged();
    w.set_config(SolverConfig {
        speculative_distance: 0.,
        ..*w.config()
    })
    .unwrap();
    thin_wall(&mut w, 0.);
    let wall = cube(Vec3::new(0.005, 3., 3.));
    let start = Transform3 {
        p: -Vec3::X * 0.512,
        q: Quat::IDENTITY,
    };
    for (shape, status) in [
        (unit(), ShapeCastStatus::IterationCap),
        (ball(), ShapeCastStatus::Hit),
    ] {
        let mut cast = None;
        geom::visit_pivot_hits_3d(
            &shape.shape,
            start,
            Vec3::X * 0.01,
            Vec3::X * 1.5,
            Vec3::ZERO,
            &wall.shape,
            Transform3::IDENTITY,
            Vec3::ZERO,
            Vec3::ZERO,
            1.,
            SimdMode::Scalar4,
            |hit| cast = Some(hit),
        );
        let hit = cast.unwrap();
        assert_eq!(hit.status, status);
        if status == ShapeCastStatus::Hit {
            continue;
        }
        let mut d = bullet(start.p, Vec3::X * 2.4);
        d.angular_velocity = Vec3::X * 360.;
        let (id, _) = add(&mut w, d, shape);
        tick(&mut w, 1);
        assert!(w.events().contacts.is_empty());
        assert_eq!(w.body_velocity(id).unwrap().0.x, 2.4);
        assert!(
            (pos(&w, id).x - (start.p.x + 0.01 * hit.fraction)).abs() < 1e-5,
            "{:?}",
            pos(&w, id)
        );
    }
}

#[test]
fn ccd_earliest_bullet_controls_shared_target_pose() {
    for reverse in [false, true] {
        let mut w = logged();
        let mut d = BodyDesc3d::dynamic_at(Vec3::ZERO);
        d.linear_velocity = Vec3::X * 60.;
        d.angular_velocity = Vec3::Y * 3.;
        let (target, _) = add(&mut w, d, ball());
        let mut shots = [
            bullet(-Vec3::X * 2., Vec3::X * 240.),
            bullet(Vec3::X * 4., -Vec3::X * 240.),
        ];
        if reverse {
            shots.reverse();
        }
        for shot in shots {
            add(&mut w, shot, ball());
        }
        tick(&mut w, 1);
        let pose = w.body_transform(target).unwrap();
        assert!((pose.p.x - 1. / 3.).abs() < 1e-4, "{pose:?}");
        assert!((pose.q.twist_angle(Vec3::Y) - DT).abs() < 1e-4);
    }
}

#[test]
fn ccd_off_center_dynamic_hit_uses_target_inertia() {
    let mut w = logged();
    let (target, _) = add(&mut w, BodyDesc3d::default(), unit());
    let (a, _) = add(
        &mut w,
        bullet(Vec3::new(-2., 0.25, 0.), Vec3::X * 240.),
        ball(),
    );
    tick(&mut w, 1);
    let (v, spin) = w.body_velocity(target).unwrap();
    let shot = w.body_velocity(a).unwrap().0;
    assert!(v.x > 0. && spin.z < 0.);
    assert!(
        (shot.x - (v.x - 0.25 * spin.z)).abs() < 1e-3,
        "{shot:?} {v:?} {spin:?}"
    );
    assert!((spin.z + 1.5 * v.x).abs() < 1e-3);
}

#[test]
fn ccd_wakes_target_outside_the_initial_velocity_sweep() {
    let mut w = logged();
    let (target, _) = add(&mut w, BodyDesc3d::default(), ball());
    tick(&mut w, 90);
    assert_eq!(w.is_body_awake(target), Some(false));
    let (a, _) = add(&mut w, bullet(-Vec3::X * 2., Vec3::ZERO), ball());
    // The pre-solver wake sweep sees zero velocity. Only the integrated
    // trajectory reaches the sleeping island.
    w.apply_force(a, Vec3::X * 6000.).unwrap();
    tick(&mut w, 1);
    assert_eq!(w.is_body_awake(target), Some(true));
    assert!((pos(&w, a).x + 1.).abs() < 1e-4);
    let speed = w.body_velocity(target).unwrap().0.x;
    assert!(speed > 0. && (w.body_velocity(a).unwrap().0.x - speed).abs() < 1e-3);
    tick(&mut w, 1);
    assert!(pos(&w, target).x > 0.);
}

fn ccd_one_step(slop: f32) -> World3d {
    World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            substeps: 1,
            linear_slop: slop,
            speculative_distance: 0.,
            ..Default::default()
        },
    )
    .unwrap()
}
fn frictionless_ground(w: &mut World3d) {
    let mut ground = ShapeDesc3d::new(Shape3d::HalfSpace(
        HalfSpace3d::try_new(Vec3::Y, 0.).unwrap(),
    ));
    ground.friction = 0.;
    add(w, BodyDesc3d::static_at(Vec3::ZERO), ground);
}
#[test]
fn ccd_spinning_box_switches_support_corner() {
    let mut w = ccd_one_step(0.005);
    frictionless_ground(&mut w);
    let mut d = bullet(Vec3::Y * 0.66, -Vec3::Y * (0.63 / DT));
    d.rotation = Quat::from_axis_angle(Vec3::Z, -0.6);
    d.angular_velocity = Vec3::Z * (0.7 / DT);
    let (id, _) = add(&mut w, d, cube(Vec3::new(1., 0.1, 0.1)));
    tick(&mut w, 1);
    let p = w.body_transform(id).unwrap();
    let bottom = p.p.y - p.q.rotate(Vec3::X).y.abs() - 0.1 * p.q.rotate(Vec3::Y).y.abs();
    assert!(
        (-0.005..=0.005).contains(&bottom) && p.p.y < 0.66,
        "{bottom} {p:?}"
    );
}
#[test]
fn ccd_close_impact_cannot_push_target_through_thin_wall() {
    let mut w = ccd_one_step(0.005);
    thin_wall(&mut w, 1.005);
    let (id, _) = add(&mut w, BodyDesc3d::default(), ball());
    let (shot, _) = add(&mut w, bullet(-Vec3::X * 1.003, Vec3::X * 240.), ball());
    tick(&mut w, 1);
    // Target is pushed into the thin wall (at x = 1.0 - 0.5 = 0.5) and stopped
    // cleanly without crossing it; the bullet also stays behind the wall.
    assert!(
        pos(&w, id).x > 0. && pos(&w, id).x <= 0.505,
        "{:?}",
        pos(&w, id)
    );
    assert!(pos(&w, shot).x <= 0.505, "{:?}", pos(&w, shot));
}
#[test]
fn ccd_full_turn_eccentric_kinematic_bar_strikes_mid_arc() {
    for sign in [-1., 1.] {
        let mut w = ccd_one_step(0.005);
        let mut bar = BodyDesc3d::kinematic_at(Vec3::ZERO);
        bar.angular_velocity = Vec3::Z * (sign * std::f32::consts::TAU / DT);
        let mut shape = cube(Vec3::new(0.75, 0.05, 0.05));
        shape.local_transform.p = Vec3::X * 1.25;
        add(&mut w, bar, shape);
        let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 1.5), ball());
        tick(&mut w, 1);
        let v = w.body_velocity(b).unwrap().0;
        assert!(v.x * sign < -1., "{v:?}");
    }
}
#[test]
fn ccd_filtered_kinematics_do_not_correct_unrelated_penetration() {
    let run = |filtered| {
        let mut w = ccd_one_step(0.005);
        let (a, _) = add(&mut w, BodyDesc3d::default(), ball());
        let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::X * 0.8), ball());
        if filtered {
            let mut platform = BodyDesc3d::kinematic_at(-Vec3::X * 2.);
            platform.linear_velocity = Vec3::X * 240.;
            let mut sh = unit();
            sh.filter = CollisionFilter::NONE;
            add(&mut w, platform, sh);
        }
        tick(&mut w, 1);
        [pos(&w, a), pos(&w, b)]
    };
    assert_eq!(run(true), run(false));
}
#[test]
fn ccd_zero_slop_pure_normal_spin_preserves_rotation() {
    let mut w = ccd_one_step(0.);
    frictionless_ground(&mut w);
    let mut d = bullet(Vec3::Y * 0.5, Vec3::ZERO);
    d.angular_velocity = Vec3::Y * (0.7 / DT);
    let (id, _) = add(&mut w, d, unit());
    tick(&mut w, 1);
    let pose = w.body_transform(id).unwrap();
    assert!(
        (pose.q.rotate(Vec3::X) - Quat::from_axis_angle(Vec3::Y, 0.7).rotate(Vec3::X)).length()
            < 1e-5,
        "{pose:?}"
    );
    assert_eq!(pose.p.y, 0.5);
}

#[test]
fn ccd_carry_tests_sibling_shelf_in_both_creation_orders() {
    for reverse in [false, true] {
        let mut w = ccd_one_step(0.005);
        let mut d = BodyDesc3d::kinematic_at(-Vec3::X * 2.);
        d.linear_velocity = Vec3::X * 300.;
        let pusher = w.create_body(d).unwrap();
        let wall = cube(Vec3::new(0.1, 2., 2.));
        let mut shelf = cube(Vec3::new(1., 0.05, 2.));
        shelf.local_transform.p = Vec3::new(1., 1.5, 0.);
        let mut shapes = [wall, shelf];
        if reverse {
            shapes.reverse();
        }
        for shape in shapes {
            w.attach_shape(pusher, shape).unwrap();
        }
        let (b, _) = add(&mut w, bullet(Vec3::ZERO, Vec3::Y * 120.), ball());
        tick(&mut w, 1);
        let p = pos(&w, b);
        assert!(p.x > 0.5 && (p.y - 0.95).abs() < 1e-4, "{p:?}");
    }
}
#[test]
fn ccd_iteration_cap_inside_slop_still_stops() {
    let mut w = ccd_one_step(0.005);
    thin_wall(&mut w, 0.);
    let mut d = bullet(-Vec3::X * 0.506, Vec3::X * (0.002 / DT));
    d.angular_velocity = Vec3::X * (1.5 / DT);
    let (b, _) = add(&mut w, d, unit());
    tick(&mut w, 1);
    // Even the full displacement would fit the 2.5 mm wall budget.
    assert!(pos(&w, b).x < -0.505, "{:?}", pos(&w, b));
    assert!(w.events().contacts.is_empty());
}

#[test]
fn huge_finite_velocity_is_clamped_or_quarantined_before_translation() {
    for angular in [false, true] {
        for speed in [2e15, 1e19, f32::MAX] {
            let mut w = world(Vec3::ZERO);
            let b = add(&mut w, BodyDesc3d::default(), unit()).0;
            let velocity = Vec3::X * speed;
            if angular {
                w.set_body_angular_velocity(b, velocity).unwrap();
            } else {
                w.set_body_linear_velocity(b, velocity).unwrap();
                if speed == 2e15 {
                    assert_eq!(w.try_predicted_step_velocity(b, DT).unwrap().0.x, 400.);
                }
            }
            w.step(DT).unwrap();
            if speed == 2e15 {
                assert!(w.events().quarantined.is_empty());
                let (linear, spin) = w.body_velocity(b).unwrap();
                if angular {
                    assert!(
                        spin.x > 0.
                            && spin.x
                                <= std::f32::consts::FRAC_PI_2 * w.config().substeps as f32 / DT
                    );
                } else {
                    assert_eq!(linear.x, 400.);
                    assert!((pos(&w, b).x - 400. * DT).abs() < 1e-5);
                }
            } else {
                assert_eq!(w.events().quarantined.len(), 1);
                assert_eq!(pos(&w, b), Vec3::ZERO);
            }
        }
    }
}

#[test]
fn state_diff_reports_each_motion_option_and_ignored_layer() {
    let build = |desc, layer| {
        let mut w = world(Vec3::ZERO);
        let a = add(&mut w, desc, unit()).0;
        let b = add(&mut w, BodyDesc3d::dynamic_at(Vec3::X * 3.), unit()).0;
        w.ignore_pair_in_layer(a, b, layer).unwrap();
        w
    };
    let d = BodyDesc3d::default();
    let a = build(d, 1);
    let mut variants = [d; 5];
    variants[0].max_linear_velocity = 3.;
    variants[1].max_angular_velocity = 4.;
    variants[2].apply_gyroscopic_force = !d.apply_gyroscopic_force;
    variants[3].enhanced_internal_edge_removal = !d.enhanced_internal_edge_removal;
    for (i, desc) in variants.into_iter().enumerate() {
        let b = build(desc, if i == 4 { 2 } else { 1 });
        assert_ne!(digest(&a), digest(&b));
        assert!(diff_world_state_3d(&a, &b).is_some());
    }
}
