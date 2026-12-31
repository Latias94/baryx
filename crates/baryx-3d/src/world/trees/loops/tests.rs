use super::*;
use crate::{Base, LinkBody};
fn scene() -> World3d {
    World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            substeps: 2,
            extra_solver_iterations: 3,
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap()
}
fn mass() -> LinkBody {
    LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE)
}
fn floating(w: &mut World3d, p: Vec3) -> ArticulationLinkId {
    let tree = ArticulationTree::new(
        Base::Floating(mass()),
        Transform3 {
            p,
            q: Quat::IDENTITY,
        },
    )
    .unwrap();
    let id = w.create_articulation(tree).unwrap();
    w.articulation_link(id, 0).unwrap()
}
fn desc(a: ArticulationLinkId, b: ArticulationLoopEndpoint3d) -> ArticulationLoopDesc3d {
    ArticulationLoopDesc3d {
        endpoints: [Link(a), b],
        frames: [Transform3::IDENTITY; 2],
        kind: ArticulationLoopKind3d::Spherical,
        linear_stiffness: 1e5,
        linear_damping: 300.,
        max_force: 1e4,
        angular_stiffness: 1e5,
        angular_damping: 300.,
        max_torque: 1e4,
    }
}
fn dynamic(w: &mut World3d) -> BodyId {
    let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::X)).unwrap();
    w.set_body_mass_properties(id, 1., Vec3::ZERO, SymMat3::from_diagonal(Vec3::ONE))
        .unwrap();
    id
}
fn coupled() -> (World3d, ArticulationLinkId, BodyId) {
    let mut w = scene();
    let a = floating(&mut w, Vec3::ZERO);
    let b = dynamic(&mut w);
    let mut d = desc(a, Body(b));
    d.kind = ArticulationLoopKind3d::Weld;
    d.frames[0].p = Vec3::Y * 0.2;
    d.frames[1].q = Quat::from_axis_angle(Vec3::Z, 0.4);
    w.create_articulation_loop(d).unwrap();
    (w, a, b)
}
fn step(w: &mut World3d, n: usize) {
    for _ in 0..n {
        w.step(1. / 60.).unwrap();
        assert!(w.events.quarantined.is_empty());
    }
}
fn bytes(w: &World3d) -> Vec<u8> {
    let mut out = Vec::new();
    w.encode_binary_state(&mut out).unwrap();
    out
}
#[test]
fn weld_and_spherical_anchor_accuracy() {
    let (mut w, a, b) = coupled();
    step(&mut w, 45);
    let pa = w.articulation_link_pose(a).unwrap();
    let pb = w.body_transform(b).unwrap();
    assert!((pa.p + pa.q.rotate(Vec3::Y * 0.2) - pb.p).length() < 1e-4);
    assert!(abs_f32(pa.q.dot(pb.q * Quat::from_axis_angle(Vec3::Z, 0.4))) > 0.99999);
    for moving in [false, true] {
        let mut w = scene();
        let l = floating(&mut w, Vec3::ZERO);
        let body = if moving {
            let mut d = BodyDesc3d::kinematic_at(Vec3::X);
            d.linear_velocity = Vec3::Y;
            d
        } else {
            BodyDesc3d::static_at(Vec3::X)
        };
        let b = w.create_body(body).unwrap();
        w.create_articulation_loop(desc(l, Body(b))).unwrap();
        step(&mut w, 30);
        let target = w.body_transform(b).unwrap().p;
        assert_eq!(target.x, 1.);
        if moving {
            assert!(target.y > 0.49);
        }
        assert!((w.articulation_link_pose(l).unwrap().p - target).length() < 1e-4);
    }
}
#[test]
fn cross_tree_center_and_owner_retirement() {
    let mut w = scene();
    let a = floating(&mut w, -Vec3::X);
    let b = floating(&mut w, Vec3::X);
    let id = w.create_articulation_loop(desc(a, Link(b))).unwrap();
    step(&mut w, 30);
    for l in [a, b] {
        assert!(w.articulation_link_pose(l).unwrap().p.length() < 1e-4);
    }
    w.destroy_articulation(b.0).unwrap();
    assert_eq!(w.articulation_loop_count(), 0);
    assert_eq!(w.destroy_articulation_loop(id), Err(BAD));
    let body = dynamic(&mut w);
    let id = w.create_articulation_loop(desc(a, Body(body))).unwrap();
    w.destroy_body(body).unwrap();
    assert_eq!(w.articulation_loop_count(), 0);
    assert_eq!(w.destroy_articulation_loop(id), Err(BAD));
    let before = bytes(&w);
    for bad in [Link(a), Link(b), Body(body)] {
        assert!(w.create_articulation_loop(desc(a, bad)).is_err());
        assert_eq!(before, bytes(&w));
    }
    let body = dynamic(&mut w);
    let valid = desc(a, Body(body));
    let live = bytes(&w);
    for invalid in [
        ArticulationLoopDesc3d {
            linear_damping: -1.,
            ..valid
        },
        ArticulationLoopDesc3d {
            max_torque: f32::INFINITY,
            ..valid
        },
        ArticulationLoopDesc3d {
            endpoints: [Body(body); 2],
            ..valid
        },
    ] {
        assert!(w.create_articulation_loop(invalid).is_err());
        assert_eq!(live, bytes(&w));
    }
    assert!(!before.windows(4).any(|x| x == b"ALP1"));
    let id = w.create_articulation_loop(valid).unwrap();
    w.destroy_articulation_loop(id).unwrap();
    assert_eq!(live, bytes(&w));
}
#[test]
fn saturated_weld_is_passive_and_bounded() {
    let mut w = scene();
    let l = floating(&mut w, Vec3::ZERO);
    let b = w.create_body(BodyDesc3d::static_at(Vec3::X)).unwrap();
    let mut d = desc(l, Body(b));
    d.frames[0].p = Vec3::Y * 2.;
    d.linear_stiffness = 0.;
    d.angular_stiffness = 0.;
    d.kind = ArticulationLoopKind3d::Weld;
    d.max_force = 2.;
    d.max_torque = 0.5;
    w.create_articulation_loop(d).unwrap();
    w.apply_articulation_link_impulse(l, Vec3::ZERO, Vec3::X * 4., Vec3::Z)
        .unwrap();
    let mut energy = 17.;
    for _ in 0..20 {
        step(&mut w, 1);
        let v = w.articulation_link_velocity(l).unwrap();
        let now = v.linear.length_squared() + v.angular.length_squared();
        assert!(now <= energy + 1e-5);
        energy = now;
        let warm = w.s.trees.loops.joints[0].warm;
        assert!(
            warm.lambda[0].length() <= 2.00001 * warm.h
                && warm.lambda[1].length() <= 0.50001 * warm.h
        );
    }
    assert!(energy < 16.);
}
#[test]
fn replay_and_hostile_loop_suffix() {
    let (mut w, _, _) = coupled();
    step(&mut w, 2);
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let encoded = bytes(&w);
    let mut copy = scene();
    copy.decode_binary_state(&encoded).unwrap();
    assert_eq!(encoded, bytes(&copy));
    for mode in [DigestMode::ExactInternal, DigestMode::Semantic] {
        assert_eq!(w.state_digest(mode), copy.state_digest(mode));
    }
    step(&mut w, 5);
    step(&mut copy, 5);
    let branch = bytes(&w);
    assert_eq!(branch, bytes(&copy));
    w.restore_snapshot(&snap).unwrap();
    step(&mut w, 5);
    // Snapshot restore advances the query publication epoch (OUTP). Solver
    // state and gameplay digests must still match the uninterrupted branch.
    for mode in [DigestMode::ExactInternal, DigestMode::Semantic] {
        assert_eq!(w.state_digest(mode), copy.state_digest(mode));
    }
    let branch = bytes(&w);
    let mut limits = crate::default_binary_limits_3d();
    limits.max_joints = 0;
    assert!(w.decode_binary_state_with_limits(&encoded, limits).is_err());
    use foundation::binary::{WorldKind, decode_frame, encode_frame};
    let frame = decode_frame(
        &encoded,
        WorldKind::World3d,
        crate::default_binary_limits_3d(),
    )
    .unwrap();
    let pos = frame.payload.windows(4).position(|x| x == b"ALP1").unwrap();
    for offset in [0, 12, 28, 30, 38, 75, 119] {
        let mut payload = frame.payload.to_vec();
        payload[pos + offset] ^= 0xff;
        let mut corrupt = Vec::new();
        encode_frame(
            &mut corrupt,
            frame.world_kind,
            frame.required_capabilities,
            &payload,
        )
        .unwrap();
        assert!(w.decode_binary_state(&corrupt).is_err());
        assert_eq!(branch, bytes(&w));
    }
}
#[cfg(feature = "std")]
#[test]
fn widths_workers_and_warm_storage() {
    let run = |simd_mode, n| {
        let (mut w, _, _) = coupled();
        w.set_config(SolverConfig {
            simd_mode,
            ..*w.config()
        })
        .unwrap();
        let pool = ScopedThreadScheduler::new(n);
        for h in [0.01, 0.008, 0.02] {
            w.step_with_scheduler(h, &pool).unwrap();
        }
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };
    let expected = run(SimdMode::Scalar4, 1);
    for mode in [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        for n in 1..=16 {
            assert_eq!(run(mode, n), expected);
        }
    }
}
#[cfg(feature = "std")]
#[test]
fn steady_step_capture_restore_are_allocation_free() {
    extern crate std;
    let isolated = std::env::args().any(|arg| arg == "--exact");
    let (mut w, _, _) = coupled();
    let mut snap = World3dSnapshot::default();
    for i in 0..20 {
        let before = COUNTER.counts();
        w.capture_snapshot(&mut snap);
        step(&mut w, 1);
        w.restore_snapshot(&snap).unwrap();
        step(&mut w, 1);
        if i >= 10 && isolated {
            assert_eq!(COUNTER.counts(), before);
        }
    }
}

#[test]
fn paired_warm_start_preserves_the_cross_anchor_couple() {
    // A welded pair has no internal mobility. Equal and opposite forces at
    // different heights must nevertheless spin the entire floating base.
    let mut w = scene();
    let mut model = ArticulationTree::new(Base::Floating(mass()), Transform3::IDENTITY).unwrap();
    model
        .add_link(
            0,
            Transform3 {
                p: Vec3::X,
                q: Quat::IDENTITY,
            },
            mass(),
            ArticulationJoint::Fixed,
            JointState::default(),
        )
        .unwrap();
    let id = w.create_articulation(model).unwrap();
    let a = w.articulation_link(id, 0).unwrap();
    let b = w.articulation_link(id, 1).unwrap();
    let mut d = desc(a, Link(b));
    d.frames[0].p = -Vec3::X;
    d.linear_stiffness = 0.;
    d.max_force = 120.;
    w.create_articulation_loop(d).unwrap();
    step(&mut w, 1);
    let t = &mut w.s.trees;
    let block = &mut t.loops.blocks[0];
    let h = block.warm.h;
    block.before = Warm {
        lambda: [Vec3::Y, Vec3::ZERO],
        h: h * 2.,
    };
    t.run_until(
        &mut 0,
        usize::MAX,
        &mut [],
        w.s.config,
        solver::Pass::Warm,
        0,
        &mut w.events,
    )
    .unwrap();
    let TreeStep::Coupled(target) = t.targets[0] else {
        panic!()
    };
    assert_eq!(target, [0., 0., -1., 0., 0., 0.]);
    assert_eq!(t.loops.blocks[0].warm.lambda[0], Vec3::Y * 0.5);
    t.entries[0].tree.integrate_poses(h, target).unwrap();
    let mut momentum = Vec3::ZERO;
    let mut spin = Vec3::ZERO;
    for l in [a, b] {
        let v = w.articulation_link_velocity(l).unwrap();
        momentum += v.linear;
        spin += v.angular + w.articulation_link_pose(l).unwrap().p.cross(v.linear);
    }
    assert!(momentum.length() < 1e-6 && (spin + Vec3::Z).length() < 1e-5);
}
#[test]
fn loop_failure_restores_body_and_cached_impulses() {
    let (mut w, _, _) = coupled();
    step(&mut w, 1);
    let t = &mut w.s.trees;
    let before = t.loops.blocks[0].before;
    let mut states = [BodyState3d::default()];
    t.run_until(
        &mut 0,
        usize::MAX,
        &mut states,
        w.s.config,
        solver::Pass::Push,
        0,
        &mut w.events,
    )
    .unwrap();
    assert_ne!(states[0].lin_vel, Vec3::ZERO);
    if let End::Link { arm, .. } = &mut t.loops.blocks[0].ends[0] {
        arm.x = f32::NAN;
    }
    t.run_until(
        &mut 0,
        usize::MAX,
        &mut states,
        w.s.config,
        solver::Pass::Push,
        1,
        &mut w.events,
    )
    .unwrap();
    t.store_loops();
    assert!(t.entries[0].quarantined);
    assert_eq!(states[0].lin_vel, Vec3::ZERO);
    assert_eq!(states[0].ang_vel, Vec3::ZERO);
    assert_eq!(t.loops.joints[0].warm.lambda, before.lambda);
    assert_eq!(t.loops.joints[0].warm.h, before.h);
}
#[test]
fn loop_stop_projection_keeps_slider_inside_its_travel() {
    let mut w = scene();
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    tree.add_link(
        0,
        Transform3::IDENTITY,
        mass(),
        ArticulationJoint::Prismatic {
            axis: Vec3::X,
            limits: Some((-1., 0.)),
            drive: None,
        },
        JointState::default(),
    )
    .unwrap();
    let id = w.create_articulation(tree).unwrap();
    let l = w.articulation_link(id, 1).unwrap();
    let b = w.create_body(BodyDesc3d::static_at(Vec3::X)).unwrap();
    w.create_articulation_loop(desc(l, Body(b))).unwrap();
    step(&mut w, 4);
    assert_eq!(w.articulation_joint_state(l).unwrap().position, 0.);
    w.set_body_transform(b, -Vec3::X * 0.5, Quat::IDENTITY)
        .unwrap();
    step(&mut w, 12);
    assert!(abs_f32(w.articulation_joint_state(l).unwrap().position + 0.5) < 0.001);
}
