use baryx_3d::*;
use baryx_ragdoll::{ClosedLoopEndpoint3d as End, ClosedLoopJoint3d};
const DT: f32 = 1. / 60.;
fn grip(link: ArticulationLinkId, bar: BodyId, x: f32) -> ClosedLoopJoint3d {
    ClosedLoopJoint3d::spherical(
        End::ArticulationLink {
            link,
            local_anchor: Vec3::Y * 0.3,
            local_rot: Quat::IDENTITY,
        },
        End::RigidBody {
            body: bar,
            local_anchor: Vec3::X * x,
            local_rot: Quat::IDENTITY,
        },
        50000.,
        250.,
        3000.,
    )
    .unwrap()
}
fn two_hands(native: bool, reverse: bool) -> (f32, [Vec3; 3]) {
    let mut w = World3d::try_with_config(
        -Vec3::Y * 9.81,
        SolverConfig {
            substeps: 4,
            extra_solver_iterations: 5,
            enable_sleeping: false,
            hit_event_speed_threshold: 0.001,
            ..Default::default()
        },
    )
    .unwrap();
    let floor = w
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.1))
        .unwrap();
    w.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(2., 0.1, 2.)).unwrap(),
        )),
    )
    .unwrap();
    let bar = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 0.4))
        .unwrap();
    w.attach_shape(
        bar,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.5, 0.05, 0.05)).unwrap(),
        )),
    )
    .unwrap();
    w.set_body_mass_properties(
        bar,
        1.,
        Vec3::ZERO,
        SymMat3::from_diagonal(Vec3::splat(0.1)),
    )
    .unwrap();
    let xs = [-0.4, 0.4];
    let hands = xs.map(|x| {
        let base = Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE));
        let tree = ArticulationTree::new(
            base,
            Transform3 {
                p: Vec3::new(x, 0.1, 0.),
                q: Quat::IDENTITY,
            },
        )
        .unwrap();
        let id = w.create_articulation(tree).unwrap();
        let l = w.articulation_link(id, 0).unwrap();
        let mut shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap()));
        shape.enable_hit_events = true;
        w.attach_articulation_shape(l, shape).unwrap();
        w.apply_articulation_link_impulse(l, Vec3::new(x, 0.1, 0.), -Vec3::Y, Vec3::ZERO)
            .unwrap();
        l
    });
    let order = if reverse { [1, 0] } else { [0, 1] };
    let joints = order.map(|i| grip(hands[i], bar, xs[i]));
    if native {
        for j in &joints {
            j.attach_native(&mut w).unwrap();
        }
    }
    let mut peak = 0.;
    let mut contact = false;
    for tick in 0..30 {
        if tick % 6 == 0 {
            w.apply_impulse_at_point(
                bar,
                -Vec3::Y,
                w.body_transform(bar).unwrap().p + Vec3::X * 0.25,
            )
            .unwrap();
        }
        if !native {
            for j in &joints {
                j.solve(&mut w, DT).unwrap();
            }
        }
        w.step(DT).unwrap();
        assert!(w.events().quarantined.is_empty());
        contact |= w
            .events()
            .contacts
            .iter()
            .filter(|e| e.body_a == floor || e.body_b == floor)
            .count()
            >= 2;
        let b = w.body_transform(bar).unwrap();
        for (link, x) in hands.into_iter().zip(xs) {
            let p = w.articulation_link_pose(link).unwrap();
            let gap = (p.p + p.q.rotate(Vec3::Y * 0.3) - b.p - b.q.rotate(Vec3::X * x)).length();
            if gap > peak {
                peak = gap;
            }
        }
    }
    assert!(contact);
    if native {
        let mut snap = World3dSnapshot::default();
        w.capture_snapshot(&mut snap);
        let mut wire = Vec::new();
        w.encode_binary_state(&mut wire).unwrap();
        let mut replica = World3d::new();
        replica.decode_binary_state(&wire).unwrap();
        let mut encoded = Vec::new();
        replica.encode_binary_state(&mut encoded).unwrap();
        assert_eq!(wire, encoded);
        w.step(DT).unwrap();
        replica.step(DT).unwrap();
        let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
        assert_eq!(
            digest,
            replica.state_digest(DigestMode::ExactInternal).unwrap()
        );
        w.restore_snapshot(&snap).unwrap();
        w.step(DT).unwrap();
        assert_eq!(digest, w.state_digest(DigestMode::ExactInternal).unwrap());
    }
    (
        peak,
        [
            w.articulation_link_pose(hands[0]).unwrap().p,
            w.articulation_link_pose(hands[1]).unwrap().p,
            w.body_transform(bar).unwrap().p,
        ],
    )
}
#[test]
fn native_loop_two_hand_floor_contacts() {
    let legacy = two_hands(false, false);
    let native = two_hands(true, false);
    assert_eq!(native, two_hands(true, true));
    assert!(
        native.0 < legacy.0 * 0.6 && native.0 < 0.01,
        "native {} manual {}",
        native.0,
        legacy.0
    );
}
#[test]
fn native_loop_wakes_and_retires_with_bar() {
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: true,
            sleep_time_threshold: 0.05,
            ..Default::default()
        },
    )
    .unwrap();
    let bar = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 0.3))
        .unwrap();
    let id = w
        .create_articulation(
            ArticulationTree::new(
                Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE)),
                Transform3::IDENTITY,
            )
            .unwrap(),
        )
        .unwrap();
    let l = w.articulation_link(id, 0).unwrap();
    let joint = grip(l, bar, 0.);
    let sleep = |w: &mut World3d| {
        for _ in 0..10 {
            w.step(DT).unwrap();
        }
        assert_eq!(w.is_articulation_sleeping(id), Some(true));
        assert_eq!(w.is_body_awake(bar), Some(false));
    };
    sleep(&mut w);
    let handle = joint.attach_native(&mut w).unwrap();
    assert_eq!(w.is_articulation_sleeping(id), Some(false));
    assert_eq!(w.is_body_awake(bar), Some(true));
    sleep(&mut w);
    w.wake_articulation(id).unwrap();
    assert_eq!(w.is_body_awake(bar), Some(true));
    sleep(&mut w);
    w.wake_body(bar).unwrap();
    assert_eq!(w.is_articulation_sleeping(id), Some(false));
    sleep(&mut w);
    w.destroy_articulation_loop(handle).unwrap();
    assert_eq!(w.is_body_awake(bar), Some(true));
    joint.attach_native(&mut w).unwrap();
    sleep(&mut w);
    w.destroy_body(bar).unwrap();
    assert_eq!(w.articulation_loop_count(), 0);
    assert_eq!(w.is_articulation_sleeping(id), Some(false));
}

#[test]
fn native_loop_four_bar_under_repeated_transverse_load() {
    let run = |native: bool| {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                substeps: 4,
                extra_solver_iterations: 3,
                ..Default::default()
            },
        )
        .unwrap();
        let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
        let mut hinge = |parent, offset: Vec3, center| {
            tree.add_link(
                parent,
                Transform3 {
                    p: offset,
                    q: Quat::IDENTITY,
                },
                LinkBody::from_diagonal(1., center, Vec3::splat(0.05)),
                ArticulationJoint::Revolute {
                    axis: Vec3::Z,
                    limits: None,
                    drive: None,
                },
                JointState::default(),
            )
            .unwrap()
        };
        let left = hinge(0, -Vec3::X * 0.3, Vec3::Y * 0.25);
        let bar = hinge(left, Vec3::Y * 0.5, Vec3::X * 0.3);
        let right = hinge(0, Vec3::X * 0.3, Vec3::Y * 0.25);
        let id = w.create_articulation(tree).unwrap();
        let a = w.articulation_link(id, bar).unwrap();
        let b = w.articulation_link(id, right).unwrap();
        let point = |link, local_anchor| End::ArticulationLink {
            link,
            local_anchor,
            local_rot: Quat::IDENTITY,
        };
        let x = Vec3::X * 0.6;
        let y = Vec3::Y * 0.5;
        let joint =
            ClosedLoopJoint3d::spherical(point(a, x), point(b, y), 50000., 200., 1000.).unwrap();
        if native {
            joint.attach_native(&mut w).unwrap();
        }
        let mut peak = 0.;
        for tick in 0..60 {
            if tick % 5 == 0 {
                let p = w.articulation_link_pose(a).unwrap();
                let f = if tick % 10 == 0 { 1. } else { -1. };
                w.apply_articulation_link_impulse(a, p.p + p.q.rotate(x), Vec3::Y * f, Vec3::ZERO)
                    .unwrap();
            }
            if !native {
                joint.solve(&mut w, DT).unwrap();
            }
            w.step(DT).unwrap();
            assert!(w.events().quarantined.is_empty());
            let l = w.articulation_link_pose(a).unwrap();
            let r = w.articulation_link_pose(b).unwrap();
            let gap = (l.p + l.q.rotate(x) - r.p - r.q.rotate(y)).length();
            if gap > peak {
                peak = gap;
            }
        }
        peak
    };
    let manual = run(false);
    let native = run(true);
    assert!(
        native < manual && native < 0.001,
        "native {native} manual {manual}"
    );
}
