//! Track C2 analytical counterexamples and world lifecycle regressions.
use baryx_3d::*;
use std::f32::consts::PI;
const H: f32 = 1. / 60.;
fn at(p: Vec3) -> Transform3 {
    Transform3 {
        p,
        q: Quat::IDENTITY,
    }
}

fn body(m: f32) -> LinkBody {
    LinkBody::from_diagonal(m, Vec3::ZERO, Vec3::splat(0.625))
}

fn fixed() -> ArticulationTree {
    ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap()
}

fn floating(p: Vec3, v: Vec3, w: Vec3) -> ArticulationTree {
    let mut t = ArticulationTree::new(Base::Floating(body(1.25)), at(p)).unwrap();
    t.set_base_state(
        at(p),
        SpatialVec6 {
            linear: v,
            angular: w,
        },
    )
    .unwrap();
    t
}

fn ball(radius: f32) -> ShapeDesc3d {
    let mut d = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(radius).unwrap()));
    d.friction = 0.;
    d.restitution = 0.;
    d
}

fn world() -> World3d {
    World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            substeps: 1,
            enable_sleeping: false,
            enable_warm_starting: true,
            ..Default::default()
        },
    )
    .unwrap()
}

fn attach(w: &mut World3d, t: ArticulationTree, i: usize) -> (ArticulationId, ArticulationLinkId) {
    let id = w.create_articulation(t).unwrap();
    let l = w.articulation_link(id, i).unwrap();
    w.attach_articulation_shape(l, ball(0.5)).unwrap();
    (id, l)
}

fn slider(
    t: &mut ArticulationTree,
    m: f32,
    limits: Option<(f32, f32)>,
    drive: Option<Drive>,
) -> usize {
    t.add_link(
        t.link_count() - 1,
        at(Vec3::ZERO),
        body(m),
        ArticulationJoint::Prismatic {
            axis: Vec3::X,
            limits,
            drive,
        },
        JointState::default(),
    )
    .unwrap()
}

fn sphere(
    t: &mut ArticulationTree,
    b: LinkBody,
    swing_limit: Option<f32>,
    twist_limit: Option<(f32, f32)>,
    velocity: Vec3,
) {
    t.add_link(
        0,
        at(Vec3::ZERO),
        b,
        ArticulationJoint::Spherical {
            swing_limit,
            twist_limit,
            drive: None,
        },
        JointState {
            velocity,
            ..Default::default()
        },
    )
    .unwrap();
}

fn roundtrip(w: &World3d) {
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut other = World3d::new();
    other.decode_binary_state(&bytes).unwrap();
    let mut copy = Vec::new();
    other.encode_binary_state(&mut copy).unwrap();
    assert_eq!(bytes, copy);
}

#[test]
fn p0_1_soft_ball_all_lock_combinations() {
    for swing in [None, Some(0.)] {
        for twist in [None, Some((0., 0.))] {
            let mut t = fixed();
            sphere(&mut t, body(2.5), swing, twist, Vec3::ZERO);
            t.set_joint_soft_limit(1, ArticulationSoftLimit::new(1250., 12.))
                .unwrap();
            t.set_joint_state(1, JointState::default()).unwrap();
            t.set_joint_state(
                1,
                JointState {
                    velocity: Vec3::new(2., 3., 4.),
                    ..Default::default()
                },
            )
            .unwrap();
            let v = t.joint_state(1).unwrap().velocity;
            assert_eq!(v.x, if twist.is_some() { 0. } else { 2. });
            assert_eq!(
                (v.y, v.z),
                if swing.is_some() { (0., 0.) } else { (3., 4.) }
            );
            let mut w = world();
            w.create_articulation(t).unwrap();
            roundtrip(&w);
        }
    }
}

#[test]
fn p0_2_destroy_and_restore_smaller_contact_set() {
    let mut w = world();
    let mut snap = World3dSnapshot::default();
    attach(&mut w, floating(Vec3::ZERO, Vec3::ZERO, Vec3::ZERO), 0);
    w.capture_snapshot(&mut snap);
    for restore in [false, true] {
        let (id, _) = attach(&mut w, floating(Vec3::X * 0.99, Vec3::ZERO, Vec3::ZERO), 0);
        w.step(H).unwrap();
        if restore {
            w.restore_snapshot(&snap).unwrap();
        } else {
            w.destroy_articulation(id).unwrap();
        }
        w.step(H).unwrap();
    }
}

#[test]
fn p1_1_free_symmetric_top_keeps_transverse_energy() {
    for hz in [60, 120] {
        let mut t = fixed();
        sphere(
            &mut t,
            LinkBody::from_diagonal(1.25, Vec3::ZERO, Vec3::new(0.5, 0.5, 1.)),
            None,
            None,
            Vec3::new(1., 0., 30.),
        );
        for _ in 0..hz {
            t.substep(1. / hz as f32, Vec3::ZERO).unwrap();
        }
        let e = t.total_mechanical_energy(Vec3::ZERO).unwrap();
        assert!((e - 450.25).abs() < 0.002, "{e}");
    }
}

#[test]
fn p1_2_nearly_collinear_loaded_chain_conserves_energy() {
    for h in [H, H * 0.5] {
        let mut t = fixed();
        for (i, m, com, inertia, position, speed) in
            [(0, 0.1, 0.25, 0.001, 0., 10.), (1, 100., 0.5, 0.1, 0.1, 0.)]
        {
            t.add_link(
                i,
                at(Vec3::X * (i as f32 * 0.5)),
                LinkBody::from_diagonal(m, Vec3::X * com, Vec3::splat(inertia)),
                ArticulationJoint::Revolute {
                    axis: Vec3::Z,
                    limits: None,
                    drive: None,
                },
                JointState {
                    position,
                    velocity: Vec3::X * speed,
                    ..Default::default()
                },
            )
            .unwrap();
        }
        let e = t.total_mechanical_energy(Vec3::ZERO).unwrap();
        let mut w = world();
        let id = w.create_articulation(t.clone()).unwrap();
        w.step(h).unwrap();
        let mut saved = fixed();
        w.save_articulation_state(id, &mut saved).unwrap();
        assert!((saved.total_mechanical_energy(Vec3::ZERO).unwrap() / e - 1.).abs() < 0.001);
        t.substep(h, Vec3::ZERO).unwrap();
        let after = t.total_mechanical_energy(Vec3::ZERO).unwrap();
        assert!((after / e - 1.).abs() < 0.001, "{e} -> {after}");
    }
}

#[test]
fn p1_3_coupled_friction_ball_stops_or_dissipates() {
    for friction in [60., 2.5] {
        let mut t = fixed();
        sphere(
            &mut t,
            LinkBody {
                inertia: SymMat3 {
                    xx: 0.6875,
                    yy: 0.6875,
                    zz: 0.6875,
                    xy: -0.3125,
                    xz: -0.3125,
                    yz: -0.3125,
                },
                ..body(1.25)
            },
            None,
            None,
            Vec3::ONE,
        );
        t.set_joint_dynamics(
            1,
            ArticulationJointDynamics {
                friction,
                ..Default::default()
            },
        )
        .unwrap();
        t.substep(H, Vec3::ZERO).unwrap();
        let expected = foundation::math::max_zero_f32(
            1. - 16. * H * friction / foundation::math::sqrt_f32(3.),
        );
        assert!((t.joint_state(1).unwrap().velocity - Vec3::splat(expected)).length() < 1e-5);
    }
}

#[test]
fn p1_4_coupled_motor_releases_spurious_saturation() {
    for h in [H, H * 0.5] {
        for cap in [0., 0.75] {
            let mut t = fixed();
            for (speed, max_force) in [(0., 115.), (10., cap)] {
                slider(
                    &mut t,
                    1.25,
                    None,
                    Some(Drive {
                        damping: 60.,
                        max_force,
                        target_vel: Vec3::X * speed,
                        ..Default::default()
                    }),
                );
            }
            t.substep(h, Vec3::ZERO).unwrap();
            let v = t.joint_state(1).unwrap().velocity.x;
            assert!((v + cap * h / (1.25 + 60. * h)).abs() < 1e-6, "{v}");
        }
    }
}

#[test]
fn p1_5_implicit_first_crossing_includes_acceleration() {
    for h in [H, H * 0.5] {
        let mut t = fixed();
        slider(&mut t, 1.25, Some((-1.5, 0.)), None);
        t.set_joint_soft_limit(1, ArticulationSoftLimit::new(1e6, 0.))
            .unwrap();
        t.set_joint_feedforward_torque(1, Vec3::X * 60.).unwrap();
        t.substep(h, Vec3::ZERO).unwrap();
        let q = t.joint_state(1).unwrap();
        let v = h * 60. / (1.25 + h * h * 1e6);
        assert!((q.velocity.x - v).abs() < 1e-7);
        assert!((q.position - h * v).abs() < 1e-8);
    }
}

#[test]
fn p1_6_static_friction_precedes_pose() {
    let mut t = fixed();
    slider(&mut t, 1.25, None, None);
    t.set_joint_dynamics(
        1,
        ArticulationJointDynamics {
            friction: 10.,
            ..Default::default()
        },
    )
    .unwrap();
    t.set_joint_feedforward_torque(1, Vec3::X * 8.).unwrap();
    for _ in 0..60 {
        t.substep(H, Vec3::ZERO).unwrap();
    }
    assert_eq!(t.joint_state(1).unwrap(), JointState::default());
}

#[test]
fn p1_7_locked_child_transmits_load_without_iteration_error() {
    for both in [true, false] {
        let mut t = fixed();
        slider(&mut t, 0.1, both.then_some((0., 0.)), None);
        slider(&mut t, 100., Some((0., 0.)), None);
        t.set_external_wrench(
            2,
            SpatialVec6 {
                linear: Vec3::X * 6000.,
                angular: Vec3::ZERO,
            },
        )
        .unwrap();
        t.substep(H, Vec3::ZERO).unwrap();
        let v = if both { 0. } else { H * 6000. / 100.1 };
        assert_eq!(t.joint_state(2).unwrap(), JointState::default());
        assert!((t.joint_state(1).unwrap().position - v * H).abs() < 1e-7);
        assert!((t.link_velocity(2).unwrap().linear.x - v).abs() < 1e-6);
    }
}

#[test]
fn p1_8_single_and_paired_stops_release_parent() {
    for paired in [false, true] {
        let mut t = fixed();
        for (i, range) in [(0, (-1.5, 0.)), (1, (0., 1.5))] {
            t.add_link(
                i,
                at(Vec3::X * i as f32),
                LinkBody::from_diagonal(1.25, Vec3::ZERO, Vec3::splat(1.25)),
                ArticulationJoint::Revolute {
                    axis: Vec3::Z,
                    limits: Some(range),
                    drive: None,
                },
                JointState::default(),
            )
            .unwrap();
        }
        let p = -Vec3::X * 2.;
        let k = if paired {
            t.paired_impulse_response(2, p, 0, p, Vec3::Y)
        } else {
            t.link_impulse_response(2, p, Vec3::Y)
        }
        .unwrap();
        assert!((k - 4. / 3.75).abs() < 1e-6, "{k}");
        if paired {
            t.apply_paired_impulse(2, p, 0, p, Vec3::Y, Vec3::ZERO)
        } else {
            t.apply_external_impulse(2, p, Vec3::Y, Vec3::ZERO)
        }
        .unwrap();
        assert!((t.joint_state(1).unwrap().velocity.x + 2. / 3.75).abs() < 1e-6);
        assert_eq!(t.joint_state(2).unwrap().velocity, Vec3::ZERO);
    }
}

#[test]
fn p1_9_warm_start_cannot_pull_off_unilateral_stop() {
    let mut w = world();
    let mut t = fixed();
    slider(&mut t, 1.25, Some((-1.5, 0.)), None);
    let (_, l) = attach(&mut w, t, 1);
    let b = w.create_body(BodyDesc3d::dynamic_at(-Vec3::X)).unwrap();
    w.attach_shape(b, ball(0.5)).unwrap();
    w.set_body_linear_velocity(b, Vec3::X * 1.25).unwrap();
    for _ in 0..3 {
        w.step(H).unwrap();
        assert!(w.body_velocity(b).unwrap().0.length() < 1e-5);
        assert_eq!(
            w.articulation_joint_state(l).unwrap(),
            JointState::default()
        );
    }
}

fn platform(w: &mut World3d) -> (BodyId, ShapeId) {
    let b = w
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.25))
        .unwrap();
    let mut shape = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(8., 0.25, 8.)).unwrap(),
    ));
    shape.friction = 0.;
    shape.restitution = 0.;
    let id = w.attach_shape(b, shape).unwrap();
    (b, id)
}

#[test]
fn p1_10_spinning_translation_has_zero_contact_normal_speed() {
    let mut w = world();
    platform(&mut w);
    let (_, l) = attach(
        &mut w,
        floating(Vec3::Y * 0.5, Vec3::X * 6., Vec3::Z * 30.),
        0,
    );
    w.step(H).unwrap();
    let p = w.articulation_link_pose(l).unwrap().p;
    assert!((p - Vec3::new(0.1, 0.5, 0.)).length() < 1e-6, "{p:?}");
    assert!(w.articulation_link_velocity(l).unwrap().linear.y.abs() < 1e-5);
}

#[test]
fn rotated_near_null_projection_retains_small_linear_loads() {
    let q = Quat {
        x: 0.,
        y: 0.,
        z: 0.930_417_6,
        w: 0.366_501_2,
    };
    let mut t = ArticulationTree::new(Base::Fixed, Transform3 { q, p: Vec3::ZERO }).unwrap();
    slider(&mut t, 0.1, None, None);
    let n = q.rotate(Vec3::Y);
    // The rounded world axis has a small, real component along the slider.
    let k = t.link_impulse_response(1, Vec3::ZERO, n).unwrap();
    assert!(k > 0. && k < 1e-12);
    t.apply_external_impulse(1, Vec3::ZERO, n, Vec3::ZERO)
        .unwrap();
    let v = t.joint_state(1).unwrap().velocity;
    assert_ne!(v, Vec3::ZERO);
    t.apply_external_impulse(1, Vec3::ZERO, n * 1024., Vec3::ZERO)
        .unwrap();
    assert!((t.joint_state(1).unwrap().velocity - v * 1025.).length() < 1e-10);
    assert!(
        t.link_impulse_response(
            1,
            Vec3::ZERO,
            (n + q.rotate(Vec3::X) * 0.001).normalize_or_zero()
        )
        .unwrap()
            > 0.
    );
}

#[test]
fn p1_12_body_budget_propagates_through_touching_trees() {
    for reverse in [false, true] {
        let mut w = world();
        let mut links = Vec::new();
        for i in 0..3 {
            let x = if reverse { 2 - i } else { i };
            let mut t = ArticulationTree::new(Base::Fixed, at(Vec3::X * x as f32)).unwrap();
            slider(&mut t, 1.25, None, None);
            t.set_joint_state(
                1,
                JointState {
                    velocity: Vec3::X * 6.,
                    ..Default::default()
                },
            )
            .unwrap();
            t.set_joint_feedforward_torque(1, Vec3::X * 15.).unwrap();
            links.push(attach(&mut w, t, 1).1);
        }
        let mut d = BodyDesc3d::dynamic_at(-Vec3::X);
        d.extra_substeps = 3;
        d.linear_velocity = Vec3::X * 6.;
        let b = w.create_body(d).unwrap();
        w.attach_shape(b, ball(0.5)).unwrap();
        w.step(H).unwrap();
        for l in links {
            let q = w.articulation_joint_state(l).unwrap();
            let expected = 6. * H + 12. * H * H * 0.625;
            assert!((q.position - expected).abs() < 1e-5, "{q:?}");
        }
    }
}

#[test]
fn p1_13_single_tree_restore_recovers_origin_and_queries() {
    let mut w = world();
    let (id, l) = attach(
        &mut w,
        floating(Vec3::X * 15.25, Vec3::X * 120., Vec3::ZERO),
        0,
    );
    let mut snap = fixed();
    let (sleep, time) = w.save_articulation_state(id, &mut snap).unwrap();
    w.step(H).unwrap();
    assert!(w.articulation_link_pose(l).unwrap().p.x > 17.);
    w.restore_articulation_state(id, &snap, sleep, time)
        .unwrap();
    assert_eq!(w.articulation_link_pose(l).unwrap().p.x, 15.25);
    assert_eq!(
        w.cast_ray_articulation(
            Ray3d {
                origin: Vec3::X * 14.,
                dir: Vec3::X,
                max_t: 0.8
            },
            CollisionFilter::ALL
        )
        .unwrap()
        .unwrap()
        .0,
        l
    );
}

#[test]
fn p1_14_sleeping_support_removal_and_drop_through() {
    for drop in [false, true] {
        let mut w = World3d::new();
        let (base, shape) = platform(&mut w);
        if drop {
            w.set_one_way_surface(shape, Some(OneWaySurface3d { normal: Vec3::Y }))
                .unwrap();
        }
        let (id, l) = attach(&mut w, floating(Vec3::Y * 0.5, Vec3::ZERO, Vec3::ZERO), 0);
        for _ in 0..90 {
            w.step(H).unwrap();
        }
        assert_eq!(w.is_articulation_sleeping(id), Some(true));
        if drop {
            w.request_articulation_drop_through(l, shape).unwrap();
            assert_eq!(w.is_articulation_sleeping(id), Some(false));
        } else {
            w.destroy_body(base).unwrap();
        }
        for _ in 0..60 {
            w.step(H).unwrap();
        }
        assert!(w.articulation_link_pose(l).unwrap().p.y < -4.3);
        assert!((w.articulation_link_velocity(l).unwrap().linear.y + 9.81).abs() < 1e-3);
    }
}

#[test]
fn p2_1_half_turn_stays_at_correct_endpoint() {
    for sign in [-1., 1.] {
        let mut t = fixed();
        let range = if sign > 0. { (0., PI) } else { (-PI, 0.) };
        sphere(&mut t, body(1.5), None, Some(range), Vec3::ZERO);
        t.set_joint_state(
            1,
            JointState {
                orientation: Quat::from_axis_angle(Vec3::X, sign * 3.1),
                velocity: Vec3::X * (sign * 4.),
                ..Default::default()
            },
        )
        .unwrap();
        for _ in 0..4 {
            t.substep(H, Vec3::ZERO).unwrap();
            let q = t.joint_state(1).unwrap();
            assert!(q.orientation.w.abs() < 1e-6);
            assert_eq!(q.velocity, Vec3::ZERO);
        }
        let mut w = world();
        w.create_articulation(t).unwrap();
        roundtrip(&w);
    }
}

#[test]
fn p2_2_rank_one_spatial_response_is_a_gram_matrix() {
    let mut t = fixed();
    t.add_link(
        0,
        at(Vec3::ZERO),
        LinkBody::from_diagonal(1.5, Vec3::ZERO, Vec3::ONE),
        ArticulationJoint::Revolute {
            axis: Vec3::Z,
            limits: None,
            drive: None,
        },
        JointState::default(),
    )
    .unwrap();
    let p = Vec3::X * 1.3;
    let r = p.x as f64;
    for m in [
        t.link_spatial_impulse_response(1, p).unwrap(),
        t.paired_spatial_impulse_response(1, p, 0, p).unwrap(),
    ] {
        assert_eq!(m[1][5], m[5][1]);
        assert_eq!(m[1][1], r * r);
        assert!(m[1][1] - 2. * r * m[1][5] + r * r * m[5][5] >= 0.);
    }
}

#[test]
fn p2_3_fast_light_translation_has_no_angular_bias() {
    let mut t = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(0.1, Vec3::ZERO, Vec3::splat(1e-5))),
        at(Vec3::ZERO),
    )
    .unwrap();
    t.set_base_state(
        at(Vec3::ZERO),
        SpatialVec6 {
            linear: Vec3::new(-29.254_158, 27.279_936, 0.),
            angular: Vec3::ZERO,
        },
    )
    .unwrap();
    t.substep(H, Vec3::ZERO).unwrap();
    assert!(t.link_world_pose(0).unwrap().q.z.abs() < 1e-9);
}
#[cfg(feature = "f64-world")]
#[test]
fn p2_4_large_plane_offset_cancels_before_narrowing() {
    let mut w = World3dF64::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            substeps: 1,
            linear_slop: 0.0001,
            ..Default::default()
        },
    )
    .unwrap();
    let b = w
        .create_body(BodyDesc3d::static_at(DVec3::new(0., 1_048_576.062_5, 0.)))
        .unwrap();
    w.attach_shape(
        b,
        ShapeDesc3d::new(Shape3d::HalfSpace(
            HalfSpace3d::try_new(Vec3::Y, -1_048_576.).unwrap(),
        )),
    )
    .unwrap();
    let id = w
        .create_articulation(floating(Vec3::Y * 0.56, Vec3::ZERO, Vec3::ZERO))
        .unwrap();
    let l = w.articulation_link(id, 0).unwrap();
    w.attach_articulation_shape(l, ball(0.5)).unwrap();
    w.step(H).unwrap();
    assert!(w.articulation_link_pose(l).unwrap().p.y > 0.5601);
}
#[cfg(feature = "f64-world")]
#[test]
fn p2_5_wide_ray_clip_and_sweep_order() {
    let mut w = World3dF64::new();
    for x in [100_000.003_906_25, 100_000.] {
        let id = w
            .create_articulation_at(fixed(), DVec3::new(x, 0., 0.))
            .unwrap();
        let l = w.articulation_link(id, 0).unwrap();
        w.attach_articulation_shape(
            l,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.0625)).unwrap())),
        )
        .unwrap();
        let ray = Ray3d {
            origin: Vec3::X * 99_999.,
            dir: Vec3::X,
            max_t: 0.9375,
        };
        let hit = w.cast_ray_articulation(ray, CollisionFilter::ALL).unwrap();
        if x > 100_000. {
            assert!(hit.is_none());
        } else {
            assert_eq!(hit.unwrap().0, l);
        }
        let hit = w
            .cast_shape_articulation(
                &ball(0.03125).shape,
                BodyPose3d::new(DVec3::ZERO, Quat::IDENTITY),
                Vec3::X * 131_072.,
                CollisionFilter::ALL,
            )
            .unwrap()
            .unwrap();
        assert_eq!(hit.0, l);
    }
}

#[test]
fn p2_7_oblique_joint_axes_survive_reconfiguration_and_binary() {
    let mut w = world();
    let mut t = fixed();
    let axis = Vec3::new(1., 1., 0.);
    for joint in [
        ArticulationJoint::Prismatic {
            axis,
            limits: None,
            drive: None,
        },
        ArticulationJoint::Revolute {
            axis,
            limits: None,
            drive: None,
        },
    ] {
        t.add_link(0, at(Vec3::ZERO), body(1.25), joint, JointState::default())
            .unwrap();
    }
    let id = w.create_articulation(t).unwrap();
    roundtrip(&w);
    for i in 1..=2 {
        let l = w.articulation_link(id, i).unwrap();
        w.set_articulation_joint_limits(l, Some((-1.25, 1.25)), None)
            .unwrap();
        roundtrip(&w);
    }
}

#[test]
fn p1_5_contact_driven_crossing_uses_the_same_compliance() {
    let mut w = world();
    let mut t = fixed();
    slider(&mut t, 1.25, Some((-1.5, 0.)), None);
    t.set_joint_soft_limit(1, ArticulationSoftLimit::new(1e6, 0.))
        .unwrap();
    let (_, l) = attach(&mut w, t, 1);
    let b = w.create_body(BodyDesc3d::dynamic_at(-Vec3::X)).unwrap();
    w.attach_shape(b, ball(0.5)).unwrap();
    w.set_body_linear_velocity(b, Vec3::X * 2.5).unwrap();
    w.step(H).unwrap();
    let q = w.articulation_joint_state(l).unwrap();
    assert!(q.position > 0. && q.position < 0.00025, "{q:?}");
}

#[test]
fn p1_12_gravity_split_reaches_far_end_of_tree_chain() {
    for reverse in [true, false] {
        let mut w = world();
        w.set_gravity(-Vec3::Y * 10.).unwrap();
        let mut links = Vec::new();
        for i in 0..3 {
            let x = if reverse { 2 - i } else { i };
            let mut t = ArticulationTree::new(Base::Fixed, at(Vec3::X * x as f32)).unwrap();
            slider(&mut t, 1.25, None, None);
            if x == 2 {
                t.add_link(
                    0,
                    at(Vec3::ZERO),
                    LinkBody::from_diagonal(0.1, Vec3::ZERO, Vec3::splat(0.00005)),
                    ArticulationJoint::Fixed,
                    JointState::default(),
                )
                .unwrap();
            }
            t.set_joint_state(
                1,
                JointState {
                    velocity: Vec3::X * 6.,
                    ..Default::default()
                },
            )
            .unwrap();
            t.set_joint_feedforward_torque(1, Vec3::X * 15.).unwrap();
            links.push(attach(&mut w, t, 1).1);
        }
        w.step(H).unwrap();
        for link in links {
            let q = w.articulation_joint_state(link).unwrap();
            assert!((q.position - (6. * H + 9. * H * H)).abs() < 1e-6, "{q:?}");
        }
    }
}
#[cfg(feature = "f64-world")]
#[test]
fn p1_13_single_tree_snapshot_preserves_fractional_world_origin() {
    let mut w = World3dF64::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    let origin = DVec3::new(1_048_576.062_5, 0., 0.);
    let id = w
        .create_articulation_at(floating(Vec3::X * 15., Vec3::X * 120., Vec3::ZERO), origin)
        .unwrap();
    let l = w.articulation_link(id, 0).unwrap();
    let mut saved = fixed();
    let (sleep, time) = w.save_articulation_state(id, &mut saved).unwrap();
    w.step(H).unwrap();
    w.restore_articulation_state(id, &saved.clone(), sleep, time)
        .unwrap();
    assert_eq!(w.articulation_link_pose(l).unwrap().p.x, origin.x + 15.);
}

// The narrow-phase contract used by the moving-link CCD caller. Candidate
// selection and the origin-relative sweep callback are tested in coupling.rs.

#[test]
fn p2_6_transverse_moving_link_relative_toi() {
    let mut w = world();
    let tree = floating(-Vec3::Y, Vec3::Y * 120., Vec3::ZERO);
    let id = w.create_articulation(tree).unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    let shape = ball(0.1);
    w.attach_articulation_shape(link, shape.clone()).unwrap();
    let start = w.articulation_link_pose(link).unwrap();
    w.step(H).unwrap();
    let end = w.articulation_link_pose(link).unwrap();
    let mut fraction = None;
    geom::visit_pivot_hits_3d(
        &shape.shape,
        at(-Vec3::X),
        Vec3::X * 2. - (end.p - start.p),
        Vec3::ZERO,
        Vec3::ZERO,
        &shape.shape,
        at(start.p),
        Vec3::ZERO,
        Vec3::ZERO,
        1.,
        SolverConfig::default().simd_mode,
        |hit| fraction = Some(hit.fraction),
    );
    let expected = 0.5 * (1. - 0.2 * std::f32::consts::FRAC_1_SQRT_2);
    assert!((fraction.unwrap() - expected).abs() < 1e-4);
}

#[test]
fn p2_6_bullet_intercepts_transverse_moving_link_end_to_end() {
    let mut w = world();
    let tree = floating(-Vec3::Y, Vec3::Y * 120., Vec3::ZERO);
    let id = w.create_articulation(tree).unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    let shape = ball(0.1);
    w.attach_articulation_shape(link, shape.clone()).unwrap();

    let mut bullet_desc = BodyDesc3d::dynamic_at(-Vec3::X);
    bullet_desc.linear_velocity = Vec3::X * 120.;
    bullet_desc.is_bullet = true;
    let bullet = w.create_body(bullet_desc).unwrap();
    w.attach_shape(bullet, shape).unwrap();

    w.step(H).unwrap();
    let bp = w.body_transform(bullet).unwrap().p;
    // Endpoints without mid-step sweep would be (+1, 0, 0) and (0, +1, 0), missing completely.
    // With swept link CCD, the bullet stops at impact fraction ~0.4293 (x ~ -0.1414).
    let expected_x = -1. + 2. * 0.5 * (1. - 0.2 * std::f32::consts::FRAC_1_SQRT_2);
    assert!(
        (bp.x - expected_x).abs() < 0.02,
        "bullet tunneled past transverse moving link: pos={bp:?}, expected_x={expected_x}"
    );
    let bv = w.body_velocity(bullet).unwrap().0;
    assert!(bv.x < 110., "bullet velocity was not deflected: {bv:?}");
}

#[test]
fn calm_link_loads_preserve_sleep() {
    let mut w = World3d::new();
    let tree = floating(-Vec3::Y, Vec3::ZERO, Vec3::ZERO);
    let (id, l) = attach(&mut w, tree.clone(), 0);
    w.restore_articulation_state(id, &tree, true, 1.).unwrap();
    let water = BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, 0.001).unwrap();
    w.apply_articulation_buoyancy(l, &water, H).unwrap();
    assert_eq!(w.is_articulation_sleeping(id), Some(true));
    let mut areas = PhysicsAreaSystem3d::new();
    areas
        .add_area(PhysicsAreaDesc3d {
            shape: PhysicsAreaShape3d::Sphere { radius: 4. },
            gravity: AreaGravityMode3d::Additive(Vec3::X * 0.001),
            ..Default::default()
        })
        .unwrap();
    areas.apply(&mut w, H).unwrap();
    assert_eq!(w.is_articulation_sleeping(id), Some(true));
}

#[test]
fn explosion_link_error_is_atomic() {
    let mut w = world();
    let b = w.create_body(BodyDesc3d::dynamic_at(-Vec3::X)).unwrap();
    w.attach_shape(b, ball(0.125)).unwrap();
    let tree = ArticulationTree::new(Base::Floating(body(0.01)), at(Vec3::X)).unwrap();
    attach(&mut w, tree, 0);
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    assert!(
        w.explode(ExplosionDesc3d::new(Vec3::ZERO, 4., 0., 1.0e37))
            .is_err()
    );
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
}

#[test]
fn static_trigger_preserves_sleeping_link() {
    for detach in [true, false] {
        let mut w = World3d::new();
        let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let mut trigger = ball(2.);
        trigger.is_sensor = true;
        let sh = w.attach_shape(a, trigger).unwrap();
        let t = floating(Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
        let (id, _) = attach(&mut w, t.clone(), 0);
        w.restore_articulation_state(id, &t, true, 1.).unwrap();
        if detach {
            w.detach_shape(sh).unwrap();
        } else {
            w.set_shape_filter(sh, CollisionFilter::new(2, 0)).unwrap();
        }
        assert_eq!(w.is_articulation_sleeping(id), Some(true));
    }
}

#[test]
fn constrained_trials_respect_unilateral_stops_and_do_not_mutate_world() {
    let mut w = world();
    let mut t = fixed();
    slider(&mut t, 1., Some((0., 1.)), None);
    let id = w.create_articulation(t).unwrap();
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    let mut scratch = ArticulationPredictScratch::default();
    let mut velocities = [(Vec3::ZERO, Vec3::ZERO); 2];
    assert!(
        !w.trial_articulation_impulses(
            id,
            &[(1, -Vec3::X, Vec3::ZERO)],
            &mut scratch,
            &mut velocities
        )
        .unwrap()
    );
    assert_eq!(velocities[1].0, Vec3::ZERO);
    assert!(
        w.trial_articulation_impulses(
            id,
            &[(1, Vec3::X, Vec3::ZERO)],
            &mut scratch,
            &mut velocities
        )
        .unwrap()
    );
    assert_eq!(velocities[1].0, Vec3::X);
    let mut poses = [Transform3::IDENTITY; 2];
    w.predict_articulation_substep_poses(id, H, -Vec3::X, &mut scratch, &mut poses)
        .unwrap();
    assert_eq!(poses[1].p.x, 0.);
    assert!(
        w.trial_articulation_impulses(
            id,
            &[(2, Vec3::X, Vec3::ZERO)],
            &mut scratch,
            &mut velocities
        )
        .is_err()
    );
    assert!(
        w.predict_articulation_substep_poses(id, H, Vec3::ZERO, &mut scratch, &mut poses[..1])
            .is_err()
    );
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
}
