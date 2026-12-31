use super::*;
fn slider(
    tree: &mut ArticulationTree,
    parent: usize,
    limits: Option<(f32, f32)>,
    drive: Option<Drive>,
) -> usize {
    tree.add_link(
        parent,
        at(Vec3::ZERO),
        mass(1.),
        ArticulationJoint::Prismatic {
            axis: Vec3::X,
            limits,
            drive,
        },
        JointState::default(),
    )
    .unwrap()
}
fn motor(speed: f32, cap: f32) -> Drive {
    Drive {
        damping: 1000.,
        target_vel: Vec3::X * speed,
        max_force: cap,
        ..Default::default()
    }
}
fn fixed() -> ArticulationTree {
    ArticulationTree::new(Base::Fixed, at(Vec3::ZERO)).unwrap()
}
#[test]
fn saturated_child_preserves_parent_implicit_damping() {
    let mut tree = fixed();
    let parent = slider(&mut tree, 0, None, Some(motor(0., 1e9)));
    slider(&mut tree, parent, None, Some(motor(0.1, 0.)));
    tree.substep(0.01, Vec3::ZERO).unwrap();
    assert_eq!(tree.link_velocity(parent).unwrap().linear, Vec3::ZERO);
    assert_eq!(tree.joint_state(2).unwrap().velocity, Vec3::ZERO);
}
#[test]
fn spherical_twist_crosses_correct_stop_in_both_directions() {
    for sign in [-1., 1.] {
        let mut tree = fixed();
        let limits = if sign > 0. { (0., 3.1) } else { (-3.1, 0.) };
        tree.add_link(
            0,
            at(Vec3::ZERO),
            mass(1.),
            ArticulationJoint::Spherical {
                swing_limit: None,
                twist_limit: Some(limits),
                drive: None,
            },
            JointState {
                orientation: Quat::from_axis_angle(Vec3::X, sign * 3.),
                velocity: Vec3::X * (sign * 4.),
                ..Default::default()
            },
        )
        .unwrap();
        tree.substep(0.1, Vec3::ZERO).unwrap();
        let q = tree.joint_state(1).unwrap();
        assert!(
            (q.orientation.twist_angle(Vec3::X) - sign * 3.1).abs() < 1e-5,
            "{q:?}"
        );
        assert_eq!(q.velocity, Vec3::ZERO);
    }
}
#[test]
fn reject_rank_deficient_root_at_construction() {
    let b = LinkBody::from_diagonal(1., Vec3::X * 1e9, Vec3::splat(1.));
    assert!(matches!(
        ArticulationTree::new(Base::Floating(b), at(Vec3::ZERO)),
        Err(PhysicsError::InvalidParameter)
    ));
}
#[test]
fn locked_slider_and_outward_stop_have_no_impulse_response() {
    for hi in [0., 1.] {
        let mut tree = fixed();
        slider(&mut tree, 0, Some((0., hi)), None);
        assert_eq!(
            tree.link_impulse_response(1, Vec3::ZERO, -Vec3::X).unwrap(),
            0.
        );
        assert_eq!(
            tree.link_impulse_response(1, Vec3::ZERO, Vec3::X).unwrap(),
            hi
        );
        tree.apply_external_impulse(1, Vec3::ZERO, -Vec3::X, Vec3::ZERO)
            .unwrap();
        assert_eq!(tree.joint_state(1).unwrap().velocity, Vec3::ZERO);
    }
    let mut w = world(Vec3::ZERO);
    let mut tree = fixed();
    slider(&mut tree, 0, Some((0., 0.)), None);
    let id = w.create_articulation(tree).unwrap();
    let l = w.articulation_link(id, 1).unwrap();
    w.attach_articulation_shape(l, ball()).unwrap();
    let b = add(&mut w, BodyDesc3d::dynamic_at(Vec3::X), ball()).0;
    w.set_body_linear_velocity(b, -Vec3::X).unwrap();
    tick(&mut w, 1);
    assert!(w.body_velocity(b).unwrap().0.x.abs() < 1e-6);
    assert_eq!(w.articulation_link_velocity(l).unwrap().linear, Vec3::ZERO);
}
#[test]
fn eccentric_free_rotation_preserves_com() {
    let b = LinkBody::from_diagonal(1., Vec3::X, Vec3::splat(1.));
    let mut tree = ArticulationTree::new(Base::Floating(b), at(Vec3::ZERO)).unwrap();
    tree.apply_external_impulse(0, Vec3::ZERO, Vec3::ZERO, Vec3::Z)
        .unwrap();
    for _ in 0..100 {
        tree.substep(0.01, Vec3::ZERO).unwrap();
        let p = tree.link_world_pose(0).unwrap().transform_point(Vec3::X);
        assert!((p - Vec3::X).length() < 2e-6, "{p:?}");
    }
}
#[test]
fn huge_drive_clamps_before_narrowing() {
    let mut tree = fixed();
    slider(
        &mut tree,
        0,
        None,
        Some(Drive {
            damping: 1.,
            ..motor(1e20, 1.)
        }),
    );
    tree.substep(0.01, Vec3::ZERO).unwrap();
    assert_eq!(tree.joint_state(1).unwrap().velocity, Vec3::X * 0.01);
}
fn floating(
    w: &mut World3d,
    p: Vec3,
    v: Vec3,
    d: ShapeDesc3d,
) -> (ArticulationId, ArticulationLinkId) {
    let id = w
        .create_articulation(ArticulationTree::new(Base::Floating(mass(1.)), at(p)).unwrap())
        .unwrap();
    let l = w.articulation_link(id, 0).unwrap();
    w.attach_articulation_shape(l, d).unwrap();
    w.apply_articulation_link_impulse(l, p, v, Vec3::ZERO)
        .unwrap();
    (id, l)
}
fn speed(w: &World3d, l: ArticulationLinkId) -> Vec3 {
    w.articulation_link_velocity(l).unwrap().linear
}
fn single() -> World3d {
    let mut w = world(Vec3::ZERO);
    w.set_config(SolverConfig {
        substeps: 1,
        speculative_distance: 0.05,
        ..*w.config()
    })
    .unwrap();
    w
}
#[test]
fn co_moving_spheres_share_four_substeps() {
    let mut w = world(Vec3::ZERO);
    let v = Vec3::X * 2.;
    let b = add(&mut w, BodyDesc3d::dynamic_at(Vec3::ZERO), ball()).0;
    w.set_body_linear_velocity(b, v).unwrap();
    let l = floating(&mut w, Vec3::X * 1.05, v, ball()).1;
    w.step(0.1).unwrap();
    assert_eq!(speed(&w, l), v);
    assert_eq!(w.body_velocity(b).unwrap().0, v);
    assert!((w.articulation_link_pose(l).unwrap().p.x - pos(&w, b).x - 1.05).abs() < 1e-6);
}
#[test]
fn speculative_gap_allows_falling_before_restitution() {
    let mut w = single();
    floor(&mut w);
    let v = -Vec3::Y * 1.2;
    let l = floating(&mut w, Vec3::Y * 0.53, v, ball()).1;
    w.step(0.01).unwrap();
    assert_eq!(speed(&w, l), v);
    assert!((w.articulation_link_pose(l).unwrap().p.y - 0.518).abs() < 1e-6);
}
#[test]
fn distinct_trees_collide_conserve_momentum_and_are_queryable() {
    let mut w = single();
    let mut d = ball();
    d.restitution = 1.;
    let a = floating(&mut w, -Vec3::X * 0.5, Vec3::X * 2., d.clone()).1;
    let b = floating(&mut w, Vec3::X * 0.5, -Vec3::X, d).1;
    w.step(0.01).unwrap();
    assert!((speed(&w, a).x + 1.).abs() < 1e-5);
    assert!((speed(&w, a) + speed(&w, b) - Vec3::X).length() < 1e-6);
    let f = CollisionFilter::ALL;
    let hit = w
        .cast_ray_articulation(
            Ray3d {
                origin: -Vec3::X * 3.,
                dir: Vec3::X,
                max_t: 5.,
            },
            f,
        )
        .unwrap()
        .unwrap();
    assert_eq!(hit.0, a);
    assert_eq!(
        w.cast_shape_articulation(&ball().shape, at(Vec3::X * 3.), -Vec3::X * 4., f)
            .unwrap()
            .unwrap()
            .0,
        b
    );
    let mut out = vec![];
    w.overlap_shape_articulation(&ball().shape, at(Vec3::ZERO), f, &mut out)
        .unwrap();
    assert_eq!(out, [a, b]);
}
struct Reject;
impl PureParallelContactFilter for Reject {
    fn should_collide(&self, _: ShapeId, _: BodyId, a: u64, _: ShapeId, _: BodyId, b: u64) -> bool {
        a != 42 && b != 42
    }
}
struct Edit(bool, f32, f32, f32);
impl PhysicsHooks3d for Edit {
    fn hook_scope(&self) -> ContactHookScope {
        ContactHookScope::All
    }
    fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
        assert_eq!(c.articulation_links.iter().flatten().count(), 1);
        c.enabled = self.0;
        c.friction = self.1;
        c.restitution = self.2;
        c.tangent_velocity = self.3;
    }
}
fn landing() -> (World3d, ArticulationLinkId) {
    let mut w = single();
    floor(&mut w);
    let mut d = ball();
    d.user_data = 42;
    let l = floating(&mut w, Vec3::Y * 0.5, Vec3::new(1., -2., 0.), d).1;
    (w, l)
}
#[test]
fn link_filter_and_disabled_hook_skip_contact() {
    let (mut w, l) = landing();
    w.step_with_filter(0.01, &InlineScheduler, &Reject).unwrap();
    assert_eq!(speed(&w, l).y, -2.);
    let (mut w, l) = landing();
    w.step_with_hooks(0.01, &baryx_3d::InlineScheduler, &Edit(false, 0., 0., 0.))
        .unwrap();
    assert_eq!(speed(&w, l).y, -2.);
}
#[test]
fn link_hook_controls_friction_bounce_and_conveyor() {
    let run = |f, r, t| {
        let (mut w, l) = landing();
        w.step_with_hooks(0.01, &baryx_3d::InlineScheduler, &Edit(true, f, r, t))
            .unwrap();
        speed(&w, l)
    };
    assert_eq!(run(0., 1., 0.), Vec3::new(1., 2., 0.));
    let sliding = run(1., 0., 0.);
    assert!(sliding.x < 0.99);
    assert!((sliding - run(1., 0., 0.5)).length() > 0.01);
}
fn platform() -> (World3d, ShapeId) {
    let mut w = single();
    let shape = add(
        &mut w,
        BodyDesc3d::static_at(Vec3::ZERO),
        cube(Vec3::new(4., 0.05, 4.)),
    )
    .1;
    w.set_one_way_surface(shape, Some(OneWaySurface3d { normal: Vec3::Y }))
        .unwrap();
    (w, shape)
}
#[test]
fn rising_synced_one_way_platform_supports_link_from_above() {
    let start = -Vec3::Y * 0.05;
    for desc in [
        BodyDesc3d::static_at(start),
        BodyDesc3d::kinematic_at(start),
    ] {
        for teleported in [false, true] {
            let mut w = single();
            let (body, shape) = add(&mut w, desc, cube(Vec3::new(4., 0.05, 4.)));
            w.set_one_way_surface(shape, Some(OneWaySurface3d { normal: Vec3::Y }))
                .unwrap();
            let (_, link) = floating(&mut w, Vec3::Y * 0.505, -Vec3::Y, ball());
            w.sync_body_transform(body, -Vec3::Y * 0.02, Quat::IDENTITY, teleported)
                .unwrap();
            w.step(DT).unwrap();
            let vy = speed(&w, link).y;
            if teleported {
                assert_eq!(vy, -1.);
            } else {
                assert!(vy >= 0., "rising platform lost support: {vy}");
            }
        }
    }
}
#[test]
fn slow_link_passage_survives_center_crossing_and_rewind() {
    let (mut w, platform) = platform();
    let (id, l) = floating(&mut w, -Vec3::Y * 0.6, Vec3::Y * 0.25, ball());
    for _ in 0..130 {
        w.step(0.02).unwrap();
    }
    assert!((w.articulation_link_pose(l).unwrap().p.y - 0.05).abs() < 1e-5);
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let run = |w: &mut World3d| {
        for _ in 0..110 {
            w.step(0.02).unwrap();
        }
        assert!((w.articulation_link_pose(l).unwrap().p.y - 0.6).abs() < 1e-5);
        assert_eq!(speed(w, l).y, 0.25);
        w.apply_articulation_link_impulse(l, Vec3::ZERO, -Vec3::Y * 0.5, Vec3::ZERO)
            .unwrap();
        for _ in 0..20 {
            w.step(0.02).unwrap();
        }
        assert!(speed(w, l).y.abs() < 1e-5);
        digest(w)
    };
    let expected = run(&mut w);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(run(&mut w), expected);
    w.request_articulation_drop_through(l, platform).unwrap();
    assert_ne!(digest(&w), expected);
    w.apply_articulation_link_impulse(l, Vec3::ZERO, -Vec3::Y, Vec3::ZERO)
        .unwrap();
    w.step(0.01).unwrap();
    assert!(speed(&w, l).y < -0.9);
    w.destroy_articulation(id).unwrap();
    assert!(w.request_articulation_drop_through(l, platform).is_err());
    w.step(0.01).unwrap();
}
#[test]
fn subdivision_budget_clamps_without_aborting_bodies_or_trees() {
    let mut w = world(-Vec3::Y * 9.81);
    add(&mut w, BodyDesc3d::dynamic_at(Vec3::X * 10.), ball());
    floating(&mut w, Vec3::ZERO, Vec3::Y, ball());
    let mut tree = fixed();
    slider(&mut tree, 0, None, None);
    tree.add_link(
        1,
        at(Vec3::Y),
        mass(1e15),
        ArticulationJoint::Fixed,
        JointState::default(),
    )
    .unwrap();
    w.create_articulation(tree).unwrap();
    let h = digest(&w);
    w.step(DT).unwrap();
    assert_ne!(digest(&w), h);
    assert_eq!(w.step_index(), 1);
    assert!(w.events().quarantined.is_empty());
}
#[test]
fn mid_step_failure_rolls_back_earlier_substeps() {
    let mut w = world(Vec3::ZERO);
    floor(&mut w);
    let rigid = add(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::X * 5. + Vec3::Y * 2.),
        unit(),
    )
    .0;
    w.set_body_linear_velocity(rigid, Vec3::X).unwrap();
    floating(&mut w, Vec3::Y * 5., Vec3::Y, ball());
    floating(&mut w, Vec3::Y * 0.55, -Vec3::Y, ball());
    let h = digest(&w);
    assert_eq!(
        w.step_with_hooks(
            0.1,
            &baryx_3d::InlineScheduler,
            &Edit(true, f32::NAN, 0., 0.)
        ),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(digest(&w), h);
    w.step(0.1).unwrap();
    assert!(pos(&w, rigid).x > 5.);
}
#[test]
fn every_accepted_link_descriptor_field_is_hashed() {
    let hash = |d| {
        let mut w = single();
        floating(&mut w, Vec3::ZERO, Vec3::ZERO, d);
        digest(&w)
    };
    let original = hash(ball());
    let edits: [fn(&mut ShapeDesc3d); 12] = [
        |d| d.shape = unit().shape,
        |d| d.local_transform.p = Vec3::X,
        |d| d.local_transform.q = Quat::from_axis_angle(Vec3::Y, 1.),
        |d| d.density = 2.,
        |d| d.restitution = 0.1,
        |d| d.friction = 0.1,
        |d| d.rolling_resistance = 0.1,
        |d| d.twist_resistance = 0.1,
        |d| d.tangent_speed = 0.1,
        |d| d.enable_hit_events = true,
        |d| d.filter.filters = 1,
        |d| d.filter.memberships = 1,
    ];
    for edit in edits {
        let mut d = ball();
        edit(&mut d);
        assert_ne!(hash(d), original);
    }
    let mut d = ball();
    d.user_data = 1;
    assert_ne!(hash(d), original);
}
#[test]
fn rolling_twist_and_tangent_speed_affect_link_response() {
    let run = |roll, spin, speed| {
        let mut w = single();
        floor(&mut w);
        let mut d = ball();
        d.rolling_resistance = roll;
        d.twist_resistance = spin;
        d.tangent_speed = speed;
        let p = Vec3::Y * 0.5;
        let l = floating(&mut w, p, -Vec3::Y * 2., d).1;
        w.apply_articulation_link_impulse(l, p, Vec3::ZERO, (Vec3::X + Vec3::Y) * 0.2)
            .unwrap();
        w.step(0.01).unwrap();
        w.articulation_link_velocity(l).unwrap()
    };
    let base = run(0., 0., 0.);
    assert!(run(1., 0., 0.).angular.x.abs() < base.angular.x.abs());
    assert!(run(0., 1., 0.).angular.y.abs() < base.angular.y.abs());
    assert_ne!(run(0., 0., 1.).linear, base.linear);
}
#[test]
fn articulation_only_divergence_is_logged_at_integration() {
    let trace = |cap| {
        let mut w = single();
        w.set_config(SolverConfig {
            enable_determinism_log: true,
            ..*w.config()
        })
        .unwrap();
        let mut t = fixed();
        slider(&mut t, 0, None, Some(motor(0., cap)));
        w.create_articulation(t).unwrap();
        w.step(0.01).unwrap();
        w.last_determinism_log().clone()
    };
    let (a, b) = (trace(1.), trace(2.));
    assert_eq!(a.entries().len(), 6);
    assert_eq!(
        a.first_divergence(&b).unwrap().expected.stage,
        foundation::hash::DeterminismStage::PostIntegration
    );
    assert_ne!(a.entries()[5], b.entries()[5]);
}

#[test]
fn active_swing_stop_rejects_only_outward_torque() {
    let mut tree = fixed();
    tree.add_link(
        0,
        at(Vec3::ZERO),
        mass(1.),
        ArticulationJoint::Spherical {
            swing_limit: Some(0.5),
            twist_limit: None,
            drive: None,
        },
        JointState {
            orientation: Quat::from_axis_angle(Vec3::Z, 0.5),
            ..Default::default()
        },
    )
    .unwrap();
    tree.apply_external_impulse(1, Vec3::ZERO, Vec3::ZERO, Vec3::Z)
        .unwrap();
    assert!(tree.link_velocity(1).unwrap().angular.length() < 1e-5);
    tree.apply_external_impulse(1, Vec3::ZERO, Vec3::ZERO, -Vec3::Z)
        .unwrap();
    assert!(tree.link_velocity(1).unwrap().angular.z < -4.9);
}
#[test]
fn unhooked_late_capacity_failure_rolls_back_the_tick() {
    let mut w = world(Vec3::ZERO);
    let b = add(&mut w, BodyDesc3d::dynamic_at(Vec3::X * 5.), unit()).0;
    w.set_body_linear_velocity(b, Vec3::Y).unwrap();
    floating(&mut w, Vec3::ZERO, Vec3::X, ball());
    floating(&mut w, Vec3::X * 1.06, -Vec3::X, ball());
    w.reserve_rollback_capacity(8, 8, 0, 8).unwrap();
    let before = digest(&w);
    assert_eq!(w.step(0.1), Err(PhysicsError::CapacityExceeded));
    assert_eq!(digest(&w), before);
    w.reserve_rollback_capacity(8, 8, 4, 8).unwrap();
    w.step(0.1).unwrap();
}

#[test]
fn disabled_link_patch_preserves_sleep_and_hook_latch() {
    struct Ignore(std::cell::RefCell<Vec<u64>>);
    impl PhysicsHooks3d for Ignore {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            self.0.borrow_mut().push(c.latch_state);
            c.latch_state += 1;
            c.enabled = false;
        }
    }
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let b = add(&mut w, BodyDesc3d::default(), ball()).0;
    tick(&mut w, 90);
    assert_eq!(w.is_body_awake(b), Some(false));
    let (id, _) = floating(&mut w, Vec3::Y * 0.99, Vec3::ZERO, ball());
    let h = Ignore(Default::default());
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &h)
        .unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &h)
        .unwrap();
    w.restore_snapshot(&snap).unwrap();
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &h)
        .unwrap();
    assert_eq!(*h.0.borrow(), [0, 1, 1]);
    assert_eq!(w.is_body_awake(b), Some(false));
    w.destroy_articulation(id).unwrap();
    w.step(DT).unwrap();
}

#[test]
fn coaxial_stops_redistribute_momentum_and_dissipate_energy() {
    for angular in [false, true] {
        for sign in [-1., 1.] {
            let mut tree = fixed();
            let mut parent = 0;
            for i in 0..2 {
                let limits = (i == 1).then_some((-0.05, 0.05));
                let joint = if angular {
                    ArticulationJoint::Revolute {
                        axis: Vec3::X,
                        limits,
                        drive: None,
                    }
                } else {
                    ArticulationJoint::Prismatic {
                        axis: Vec3::X,
                        limits,
                        drive: None,
                    }
                };
                parent = tree
                    .add_link(
                        parent,
                        at(Vec3::ZERO),
                        LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::splat(1.)),
                        joint,
                        JointState {
                            velocity: Vec3::X * (if i == 0 { 10. * sign } else { -10. * sign }),
                            ..Default::default()
                        },
                    )
                    .unwrap();
            }
            tree.substep(0.01, Vec3::ZERO).unwrap();
            let [a, b] = [1, 2].map(|i| {
                let v = tree.link_velocity(i).unwrap();
                if angular { v.angular.x } else { v.linear.x }
            });
            assert_eq!(tree.joint_state(2).unwrap().velocity, Vec3::ZERO);
            assert!((a + b - 10. * sign).abs() < 1e-5);
            assert!((0.5 * (a * a + b * b) - 25.).abs() < 1e-4);
        }
    }
}

#[test]
fn ball_drive_uses_allowed_twist_path_with_swing() {
    for sign in [-1., 1.] {
        let mut tree = fixed();
        let joint = ArticulationJoint::Spherical {
            swing_limit: Some(0.5),
            twist_limit: Some((-2.9, 2.9)),
            drive: Some(Drive {
                target_pos: -Vec3::X * (sign * 2.7),
                stiffness: 5.,
                damping: 1.,
                max_force: 100.,
                ..Default::default()
            }),
        };
        let orientation =
            Quat::from_axis_angle(Vec3::Y, 0.15) * Quat::from_axis_angle(Vec3::X, sign * 2.7);
        tree.add_link(
            0,
            at(Vec3::ZERO),
            mass(1.),
            joint,
            JointState {
                orientation,
                ..Default::default()
            },
        )
        .unwrap();
        tree.substep(0.01, Vec3::ZERO).unwrap();
        let q = tree.joint_state(1).unwrap();
        assert!(q.velocity.x * sign < 0. && q.orientation.twist_angle(Vec3::X) * sign < 2.7);
    }
}

#[cfg(feature = "std")]
#[test]
fn late_link_contact_conserves_rigid_impulse_across_widths_and_workers() {
    let run = |simd_mode, workers| {
        let mut w = world(Vec3::ZERO);
        w.set_config(SolverConfig {
            simd_mode,
            substeps: 4,
            speculative_distance: 0.02,
            ..*w.config()
        })
        .unwrap();
        let body = add(&mut w, BodyDesc3d::dynamic_at(Vec3::ZERO), ball()).0;
        w.set_body_mass_properties(
            body,
            1.,
            Vec3::ZERO,
            SymMat3::from_diagonal(Vec3::splat(0.1)),
        )
        .unwrap();
        let link = floating(&mut w, -Vec3::X * 1.03, Vec3::X * 8., ball()).1;
        w.step_with_scheduler(DT, &ScopedThreadScheduler::new(workers))
            .unwrap();
        let rigid = w.body_velocity(body).unwrap().0;
        let v = speed(&w, link);
        assert!(
            rigid.x > 0. && (rigid + v - Vec3::X * 8.).length() < 1e-5,
            "{rigid:?} {v:?}"
        );
        (rigid, v, digest(&w))
    };
    let expected = run(SimdMode::Scalar4, 1);
    for workers in [1, 8] {
        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            assert_eq!(run(mode, workers), expected);
        }
    }
}

#[test]
fn link_bounds_keep_sub_ulp_offset_after_large_origin_cancellation() {
    let mut w = world(Vec3::ZERO);
    let far = Vec3::X * 8_388_608.;
    let tree = ArticulationTree::new(Base::Fixed, at(far)).unwrap();
    let id = w.create_articulation_at(tree, -far).unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    let mut sphere = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.05).unwrap()));
    sphere.local_transform.p = Vec3::X * 0.25;
    w.attach_articulation_shape(link, sphere).unwrap();
    let ray = Ray3d {
        origin: Vec3::new(0.25, 1., 0.),
        dir: -Vec3::Y,
        max_t: 2.,
    };
    let hit = w
        .sync_queries()
        .unwrap()
        .cast_ray_articulation(ray, CollisionFilter::ALL)
        .unwrap()
        .unwrap();
    assert_eq!(hit.0, link);
}

#[test]
fn long_link_cast_keeps_query_radius_at_cancelled_endpoint() {
    let mut w = world(Vec3::ZERO);
    let id = w
        .create_articulation(ArticulationTree::new(Base::Fixed, at(Vec3::X * 0.2)).unwrap())
        .unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    w.attach_articulation_shape(
        link,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.05).unwrap())),
    )
    .unwrap();
    let start = -Vec3::X * 8_388_608.;
    let query = Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap());
    let view = w.sync_queries().unwrap();
    assert_eq!(
        view.cast_shape_articulation(&query, at(start), -start, CollisionFilter::ALL)
            .unwrap()
            .unwrap()
            .0,
        link
    );
    assert_eq!(
        view.cast_shape_all_targets(&query, at(start), -start, QueryFilter3d::ALL)
            .unwrap()
            .unwrap()
            .target,
        QueryTarget3d::ArticulationLink(link)
    );
}
