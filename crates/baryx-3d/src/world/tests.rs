use super::*;
#[test]
fn equal_time_hits_ignore_opposite_leaf_orders() {
    let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    let sphere = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
    let mut targets = Vec::new();
    for i in 0..12 {
        let p = match i {
            0 => Vec3::Y * 20.,
            1 => -Vec3::Y * 20.,
            _ => Vec3::Y * (i as f32 * 2. - 13.) + Vec3::Z * 5.,
        };
        let b = w.create_body(BodyDesc3d::static_at(p)).unwrap();
        let mut d = sphere.clone();
        d.restitution = if i == 1 { 1. } else { 0. };
        let sh = w.attach_shape(b, d).unwrap();
        targets.push((b, sh));
    }
    w.sync_queries().unwrap();
    for &(b, _) in &targets[..2] {
        w.set_body_transform(b, Vec3::ZERO, Quat::IDENTITY).unwrap();
    }
    let mut d = BodyDesc3d::dynamic_at(-Vec3::X * 2.);
    d.linear_velocity = Vec3::X * 240.;
    d.is_bullet = true;
    let bullet = w.create_body(d).unwrap();
    w.attach_shape(bullet, sphere).unwrap();
    w.sync_queries().unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut other = World3d::new();
    other.restore_snapshot(&snap).unwrap();
    let order = |world: &World3d| {
        let mut ids = Vec::new();
        world.layers.static_tree.snapshot().query_aabb_with(
            Aabb3::new(-Vec3::splat(1.), Vec3::splat(1.)),
            CollisionFilter::ALL,
            SimdMode::Scalar4,
            |i| ids.push(i),
        );
        ids
    };
    assert_eq!(order(&w).len(), 2);
    assert_ne!(order(&w), order(&other));
    for world in [&mut w, &mut other] {
        world.step(1. / 60.).unwrap();
        assert_eq!(world.events().contacts[0].shape_a, targets[0].1);
        assert!(abs_f32(world.body_velocity(bullet).unwrap().0.x) < 0.001);
    }
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        other.state_digest(DigestMode::ExactInternal).unwrap()
    );
}
#[test]
fn kinematic_half_turn_is_integrated_before_finalize() {
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            substeps: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let id = w.create_body(BodyDesc3d::kinematic_at(Vec3::ZERO)).unwrap();
    let q = Quat::from_axis_angle(Vec3::Z, ::core::f32::consts::PI);
    w.set_kinematic_target(id, Vec3::ZERO, q).unwrap();
    w.solve(
        1. / 60.,
        &InlineScheduler,
        #[cfg(feature = "articulation")]
        trees::Policy {
            filter: &AllowAllContactFilter,
            hooks: None,
            combiners: hooks::MaterialCombiners::default(),
            pairs: usize::MAX,
        },
    )
    .unwrap();
    let st = w.s.state(w.s.slot(id).unwrap());
    assert!(abs_f32(st.delta_rot.dot(q)) > 0.99999);
    assert!(abs_f32(st.ang_vel.length() / 60. - ::core::f32::consts::PI) < 1e-5);
}
#[test]
fn soft_reconcile_preserves_impulses_and_updates_gear_and_rack_phase() {
    for sleeping in [false, true] {
        for gear in [false, true] {
            let mut w = World3d::new();
            let a = w.create_body(BodyDesc3d::default()).unwrap();
            let b = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
            let desc = if gear {
                JointDesc3d::gear(b, a, Vec3::Z, Vec3::Z, 2.)
            } else {
                JointDesc3d::rack_and_pinion(a, b, Vec3::X, Vec3::Z, 0.5)
            };
            w.create_joint(desc).unwrap();
            w.s.links[0].cache.rows[0] = 3.;
            if sleeping {
                w.set_body_sleeping(a, true).unwrap();
            }
            let mut snap = World3dSnapshot::default();
            w.capture_snapshot(&mut snap);
            let pose = BodyPose3d::new(Vec3::X * 0.03, Quat::from_axis_angle(Vec3::Z, 0.04));
            assert_eq!(
                w.reconcile_body_state(a, pose, Vec3::ZERO, Vec3::ZERO, ReconcilePolicy::default()),
                Ok(ReconcileOutcome::SoftReconciled)
            );
            assert_eq!(w.is_body_awake(a), Some(!sleeping));
            if sleeping {
                w.set_body_sleeping(a, false).unwrap();
            }
            let cache = w.s.links[0].cache;
            assert_eq!(cache.rows[0], 3.);
            let expected = if gear { 0.08 } else { 0.03 };
            assert!(abs_f32(cache.phase - expected) < 1e-5, "{cache:?}");
            w.restore_snapshot(&snap).unwrap();
            if sleeping {
                w.set_body_sleeping(a, false).unwrap();
            }
            assert_eq!(w.s.links[0].cache.phase, 0.);
        }
    }
}
#[test]
fn ccd_corrects_mechanical_phase_to_committed_bullet_pose() {
    let dt = 1. / 60.;
    for gear in [false, true] {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                substeps: 1,
                speculative_distance: 0.,
                ..Default::default()
            },
        )
        .unwrap();
        let wall = w
            .create_body(BodyDesc3d::static_at(Vec3::X * 0.75))
            .unwrap();
        w.attach_shape(
            wall,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(0.005, 1., 1.)).unwrap(),
            )),
        )
        .unwrap();
        let mut rack = BodyDesc3d::dynamic_at(Vec3::ZERO);
        rack.is_bullet = true;
        rack.linear_velocity = Vec3::X * (1. / dt);
        if gear {
            rack.angular_velocity = -Vec3::Z * (1. / dt);
        }
        let a = w.create_body(rack).unwrap();
        let sphere = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()));
        w.attach_shape(a, sphere.clone()).unwrap();
        let mut shaft = BodyDesc3d::dynamic_at(Vec3::Y * 4.);
        shaft.angular_velocity = Vec3::Z * (1. / dt);
        let b = w.create_body(shaft).unwrap();
        w.attach_shape(b, sphere).unwrap();
        w.create_joint(if gear {
            JointDesc3d::gear(a, b, Vec3::Z, Vec3::Z, 1.)
        } else {
            JointDesc3d::rack_and_pinion(a, b, Vec3::X, Vec3::Z, 1.)
        })
        .unwrap();
        w.step(dt).unwrap();
        let pose = w.body_transform(a).unwrap();
        assert!(abs_f32(pose.p.x - 0.495) < 1e-4);
        let angle = w.body_transform(b).unwrap().q.twist_angle(Vec3::Z);
        let expected = if gear {
            pose.q.twist_angle(Vec3::Z) + angle
        } else {
            pose.p.x - angle
        };
        assert!(abs_f32(expected) > 0.4);
        assert!(
            abs_f32(w.s.links[0].cache.phase - expected) < 1e-5,
            "{} vs {expected}",
            w.s.links[0].cache.phase
        );
    }
}
#[test]
fn mechanical_sleep_uses_phase_and_weighted_rope_error() {
    let mut w = World3d::new();
    let a = w.create_body(BodyDesc3d::default()).unwrap();
    let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::X * 3.)).unwrap();
    let bodies = [a, b].map(|id| w.s.sim(w.s.slot(id).unwrap()));
    let blocks =
        |d: JointDesc3d, phase| d.prevents_sleep(bodies[0], bodies[1], phase, 0.005, &w.s.paths);
    for joint in [
        JointDesc3d::gear(a, b, Vec3::X, Vec3::X, 1.),
        JointDesc3d::rack_and_pinion(a, b, Vec3::X, Vec3::Z, 1.),
    ] {
        assert!(!blocks(joint, 0.));
        assert!(blocks(joint, -0.2));
    }
    let rope = |length, slack| {
        JointDesc3d::pulley(
            a,
            b,
            Vec3::Y,
            Vec3::X * 3. + Vec3::Y,
            Vec3::ZERO,
            Vec3::ZERO,
            2.,
            length,
            slack,
        )
    };
    assert!(!blocks(rope(3., false), 0.));
    assert!(blocks(rope(2., true), 0.));
    assert!(!blocks(rope(4., true), 0.));
    assert!(blocks(rope(4., false), 0.));
}
#[test]
fn edits_retire_joint_warm_cache() {
    let mut w = World3d::new();
    let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let b = w.create_body(BodyDesc3d::default()).unwrap();
    let sh = w
        .attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.).unwrap())),
        )
        .unwrap();
    w.create_joint(JointDesc3d::fixed(a, b, Default::default()))
        .unwrap();
    for edit in 0..7 {
        w.s.links[0].cache = Cache {
            linear: Vec3::X,
            angular: Vec3::Y,
            rows: [1.; 7],
            phase: 0.,
            last_h: 0.,
        };
        match edit {
            0 => w.set_body_transform(b, Vec3::Z, Quat::IDENTITY),
            1 => w.set_shape_density(sh, 2.),
            2 => w.set_body_locked_axes(b, LockedAxes3d(1)),
            3 => w.set_body_enabled(b, false),
            4 => w.set_body_enabled(b, true),
            5 => w.set_body_type(b, BodyType::Kinematic),
            _ => w.detach_shape(sh),
        }
        .unwrap();
        let c = w.s.links[0].cache;
        assert_eq!(
            (c.linear, c.angular, c.rows),
            (Vec3::ZERO, Vec3::ZERO, [0.; 7])
        );
    }
}
#[test]
fn dynamic_tree_rejected_before_mount() {
    let mut w = World3d::new();
    let mut tree = DynamicBvh4_3d::default();
    tree.insert_proxy(
        Aabb3::new(-Vec3::X, Vec3::splat(1.)),
        Vec3::ZERO,
        CollisionFilter::ALL,
        1,
        1,
    )
    .unwrap();
    tree.commit_updates(1.);
    assert!(
        w.mount_static_chunk(StaticChunkBvh4_3d {
            origin: DVec3::ZERO,
            tree: tree.snapshot()
        })
        .is_err()
    );
    assert_eq!(w.body_count(), 0);
}

#[test]
fn awake_bvh_margin_syncs_across_config_and_rollback() {
    let mut w = World3d::new();
    assert_eq!(w.layers.awake.margin(), 0.04);
    let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::Y)).unwrap();
    w.attach_shape(
        b,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap())),
    )
    .unwrap();
    let mut before = Snapshot::default();
    w.capture_snapshot(&mut before);
    w.set_config(SolverConfig {
        speculative_distance: 0.1,
        ..*w.config()
    })
    .unwrap();
    assert_eq!(w.layers.awake.margin(), 0.2);
    w.restore_snapshot(&before).unwrap();
    assert_eq!(w.layers.awake.margin(), 0.04);
}
