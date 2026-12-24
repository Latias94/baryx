use super::*;
fn at(p: Vec3) -> Transform3 {
    Transform3 {
        p,
        q: Quat::IDENTITY,
    }
}
fn mass(m: f32) -> LinkBody {
    LinkBody {
        mass: m,
        inertia: Vec3::splat(m * 0.2),
        com: Vec3::ZERO,
    }
}
#[test]
fn payload_chain_drive_limits_and_generation() {
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    for i in 0..4 {
        let mut b = mass(if i == 3 { 1000. } else { 1. });
        b.com = -Vec3::Y;
        tree.add_link(
            i,
            at(-Vec3::Y),
            b,
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: None,
                drive: None,
            },
            JointState {
                position: if i == 0 { 0.3 } else { 0. },
                ..Default::default()
            },
        )
        .unwrap();
    }
    let mut w = World3d::new();
    let id = w.create_articulation(tree).unwrap();
    let first = w.articulation_link(id, 1).unwrap();
    let before = digest(&w);
    w.set_articulation_joint_limits(first, Some((-0.5, 0.5)), None)
        .unwrap();
    w.set_articulation_joint_drive(
        first,
        Some(Drive {
            stiffness: 10.,
            damping: 2.,
            max_force: 20.,
            ..Default::default()
        }),
    )
    .unwrap();
    assert_ne!(before, digest(&w));
    for _ in 0..60 {
        tick(&mut w, 1);
        let mut p = Vec3::ZERO;
        for j in 0..=4 {
            let t = w
                .articulation_link_pose(w.articulation_link(id, j).unwrap())
                .unwrap();
            assert!((p - t.p).length() < 1e-6);
            p = t.p - t.q.rotate(Vec3::Y);
        }
    }
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let expected = digest(&w);
    w.destroy_articulation(id).unwrap();
    let next = w
        .create_articulation(ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap())
        .unwrap();
    assert_ne!(id, next);
    assert!(w.articulation_link_pose(first).is_err());
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(expected, digest(&w));
    assert!(w.articulation_link_pose(first).is_ok());
}
fn falling(grid: bool, mode: SimdMode, scheduler: &dyn TaskScheduler, frames: usize) -> [u8; 32] {
    let mut w = world(-Vec3::Y * 9.81);
    w.set_config(SolverConfig {
        simd_mode: mode,
        ..*w.config()
    })
    .unwrap();
    if grid {
        let hf = HeightField3d::try_new(3, 3, Vec3::splat(1.), vec![0.; 9], None, None).unwrap();
        w.queue_static_chunk_mount(
            0,
            1,
            1,
            prepare_static_chunk_heightfield(hf, DVec3::ZERO).unwrap(),
        )
        .unwrap();
    } else {
        floor(&mut w);
    }
    let mut tree = ArticulationTree::new(
        Base::Floating(mass(1.)),
        at(Vec3::new(0.75, if frames > 10 { 2. } else { 1.5 }, 0.5)),
    )
    .unwrap();
    tree.add_link(
        0,
        at(-Vec3::Y),
        mass(1.),
        ArticulationJoint::Spherical {
            drive: None,
            swing_limit: None,
            twist_limit: None,
        },
        JointState::default(),
    )
    .unwrap();
    let id = w.create_articulation(tree).unwrap();
    let link = w.articulation_link(id, 1).unwrap();
    w.attach_articulation_shape(link, ball()).unwrap();
    w.attach_articulation_shape(w.articulation_link(id, 0).unwrap(), ball())
        .unwrap();
    for _ in 0..frames {
        w.step_with_scheduler(DT, scheduler).unwrap();
    }
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    for _ in 0..3 {
        w.step_with_scheduler(DT, scheduler).unwrap();
    }
    let h = digest(&w);
    w.restore_snapshot(&snap).unwrap();
    for _ in 0..3 {
        w.step_with_scheduler(DT, scheduler).unwrap();
    }
    assert_eq!(h, digest(&w));
    let y = w.articulation_link_pose(link).unwrap().p.y;
    assert!((y - 0.5).abs() < 0.01, "{y}");
    h
}
#[test]
fn floating_chain_lands_on_box_and_terrain() {
    for grid in [false, true] {
        falling(grid, SimdMode::Scalar4, &InlineScheduler, 60);
    }
}
#[cfg(feature = "std")]
#[test]
fn tree_replay_width_and_worker_parity() {
    let reference = falling(true, SimdMode::Scalar4, &InlineScheduler, 2);
    for n in 1..=16 {
        let pool = ResidentThreadPool::new(n);
        for mode in [
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            assert_eq!(reference, falling(true, mode, &pool, 2));
        }
    }
}
#[test]
fn link_reaction_transfers_momentum_to_dynamic_body() {
    let mut w = world(Vec3::ZERO);
    let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::ZERO), unit());
    let id = w
        .create_articulation(ArticulationTree::new(Base::Floating(mass(1.)), at(Vec3::Y)).unwrap())
        .unwrap();
    let l = w.articulation_link(id, 0).unwrap();
    w.attach_articulation_shape(l, ball()).unwrap();
    w.apply_articulation_link_impulse(l, Vec3::Y, -Vec3::Y, Vec3::ZERO)
        .unwrap();
    tick(&mut w, 1);
    let speed = w.body_velocity(b).unwrap().0.y;
    assert!(speed < -0.1);
    assert!((speed + w.articulation_link_velocity(l).unwrap().linear.y + 1.).abs() < 1e-5);
}

#[cfg(feature = "f64-world")]
#[test]
fn far_origin_impulse_and_joint_configuration_rewind() {
    let mut w = World3dF64::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let origin = DVec3::new(100_000_000.000_1, 0., 0.);
    let mut tree = ArticulationTree::new(Base::Floating(mass(1.)), Transform3::IDENTITY).unwrap();
    tree.add_link(
        0,
        at(Vec3::Y),
        mass(1.),
        ArticulationJoint::Prismatic {
            axis: Vec3::X,
            drive: None,
            limits: None,
        },
        JointState::default(),
    )
    .unwrap();
    let id = w.create_articulation_at(tree, origin).unwrap();
    let child = w.articulation_link(id, 1).unwrap();
    let mut snap = World3dF64Snapshot::default();
    w.capture_snapshot(&mut snap);
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    let run = |w: &mut World3dF64| {
        w.set_articulation_joint_limits(child, Some((-0.02, 0.02)), None)
            .unwrap();
        w.set_articulation_joint_drive(
            child,
            Some(Drive {
                max_force: 1.,
                damping: 1.,
                ..Default::default()
            }),
        )
        .unwrap();
        w.apply_articulation_link_impulse(
            child,
            origin.offset(Vec3::Y),
            Vec3::X * 0.06,
            Vec3::ZERO,
        )
        .unwrap();
        w.step(DT).unwrap();
        let dx = w.articulation_link_pose(child).unwrap().p.x - origin.x;
        assert!((0.0008..0.0011).contains(&dx));
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };
    let after = run(&mut w);
    assert_ne!(after, before);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
    assert_eq!(run(&mut w), after);
}

#[path = "articulation_audit.rs"]
mod audit;

#[cfg(feature = "f64-world")]
#[test]
fn unified_link_cast_keeps_sub_ulp_time_and_witness() {
    let mut w = World3dF64::new();
    let x = 100_000_002. + 1. / 16_777_216.;
    let tree = ArticulationTree::new(Base::Floating(mass(1.)), Transform3::IDENTITY).unwrap();
    let id = w
        .create_articulation_at(tree, DVec3::new(x, 0., 0.))
        .unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    let shape = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
    w.attach_articulation_shape(link, ShapeDesc3d::new(shape.clone()))
        .unwrap();
    let start = BodyPose3d::new(DVec3::new(100_000_000., 0., 0.), Quat::IDENTITY);
    let hit = w
        .sync_queries()
        .unwrap()
        .cast_shape_all_targets(&shape, start, Vec3::X * 4., QueryFilter3d::ALL)
        .unwrap()
        .unwrap();
    assert_eq!(hit.target, QueryTarget3d::ArticulationLink(link));
    // The quadratic root can round one binary64 ULP away from the linear oracle.
    let expected = (x - start.p.x - 1.) / 4.;
    assert!(hit.fraction.to_bits().abs_diff(expected.to_bits()) <= 1);
    assert_eq!(hit.witness_target.x, x - 0.5);
    assert_eq!(hit.witness_query.x, x - 0.5);
}

#[test]
fn floating_and_rooted_links_land_on_half_space() {
    for rooted in [false, true] {
        let mut w = world(-Vec3::Y * 9.81);
        add(
            &mut w,
            BodyDesc3d::static_at(Vec3::ZERO),
            ShapeDesc3d::new(Shape3d::HalfSpace(
                HalfSpace3d::try_new(Vec3::Y, 0.).unwrap(),
            )),
        );
        let base = if rooted {
            Base::Fixed
        } else {
            Base::Floating(mass(1.))
        };
        let mut tree = ArticulationTree::new(base, at(Vec3::Y * 2.)).unwrap();
        let index = if rooted {
            tree.add_link(
                0,
                Transform3::IDENTITY,
                mass(1.),
                ArticulationJoint::Prismatic {
                    axis: Vec3::Y,
                    limits: None,
                    drive: None,
                },
                JointState::default(),
            )
            .unwrap()
        } else {
            0
        };
        let tree = w.create_articulation(tree).unwrap();
        let link = w.articulation_link(tree, index).unwrap();
        w.attach_articulation_shape(link, ball()).unwrap();
        tick(&mut w, 100);
        let y = w.articulation_link_pose(link).unwrap().p.y;
        assert!((y - 0.5).abs() < 0.01, "rooted={rooted} y={y}");
    }
}
