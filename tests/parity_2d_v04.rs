//! Regression coverage for 2D fracture, editable fixtures and fluid response.
#![cfg(feature = "2d")]
#![forbid(unsafe_code)]
use baryx_2d::prelude::*;
use std::f64::consts::PI;
const DT: f32 = 1. / 60.;
fn at(p: Vec2) -> Transform2 {
    Transform2 {
        p,
        q: Rot2::IDENTITY,
    }
}
fn square() -> Shape2d {
    Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap())
}
fn block(w: &mut World2d, p: Vec2) -> BodyId {
    let b = w.create_body(BodyDesc2d::dynamic_at(p)).unwrap();
    w.attach_shape(b, ShapeDesc2d::new(square())).unwrap();
    b
}
fn digest(w: &World2d) -> [u8; 32] {
    w.canonical_digest(DigestMode::ExactInternal).unwrap()
}
fn roundtrip(w: &World2d) -> World2d {
    let mut bytes = vec![];
    w.encode_binary_state(&mut bytes).unwrap();
    let mut out = World2d::new();
    out.decode_binary_state(&bytes).unwrap();
    assert_eq!(diff_world_state_2d(w, &out), None);
    assert_eq!(digest(w), digest(&out));
    assert_eq!(w.broken_joints(), out.broken_joints());
    let mut again = vec![];
    out.encode_binary_state(&mut again).unwrap();
    assert_eq!(bytes, again);
    out
}
#[test]
fn chain_fracture_wakes_and_replays() {
    let mut w = World2d::new();
    let ground = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let a = block(&mut w, -Vec2::Y);
    let b = block(&mut w, -Vec2::Y * 3.);
    let support = w
        .create_joint(JointDesc2d::revolute(ground, a, -Vec2::Y, Vec2::ZERO).with_break_force(100.))
        .unwrap();
    w.create_joint(JointDesc2d::weld(a, b, -Vec2::Y, Vec2::Y))
        .unwrap();
    for _ in 0..90 {
        w.step_default(DT).unwrap();
        assert!(w.broken_joints().is_empty());
    }
    assert_eq!(w.is_body_awake(b), Some(false));
    let before = roundtrip(&w);
    for bad in [0., -1., f32::NAN, f32::INFINITY] {
        assert!(w.set_joint_break_limits(support, Some(bad), None).is_err());
    }
    assert_eq!(digest(&w), digest(&before));
    w.set_joint_break_limits(support, Some(1.), None).unwrap();
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut copy = roundtrip(&w);
    let run = |w: &mut World2d| {
        w.step_default(DT).unwrap();
        let [e] = w.broken_joints() else {
            panic!("expected fracture on tick 91")
        };
        let e = *e;
        assert_eq!(
            (e.joint_id, e.body_a, e.body_b, e.torque),
            (support, ground, a, 0.)
        );
        assert!(e.force > 1.);
        assert!(w.joint_desc(support).is_none());
        assert_eq!(w.is_body_awake(b), Some(true));
        roundtrip(w);
        let y = w.body_transform(b).unwrap().p.y;
        for _ in 0..10 {
            w.step_default(DT).unwrap();
            assert!(w.broken_joints().is_empty());
        }
        assert!(w.body_transform(b).unwrap().p.y < y - 0.05);
        (e, digest(w))
    };
    let expected = run(&mut w);
    assert_eq!(run(&mut copy), expected);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(run(&mut w), expected);
}
#[test]
fn torque_overflow_and_limit_diff() {
    let mut w = World2d::new();
    w.set_gravity(Vec2::ZERO).unwrap();
    let hub = block(&mut w, Vec2::ZERO);
    let mut links = vec![];
    for i in 1..=40 {
        let p = Vec2::X * (2. * i as f32);
        let b = block(&mut w, p);
        w.set_body_velocity(b, Vec2::ZERO, if i % 2 == 1 { 3. } else { -3. })
            .unwrap();
        let j = w
            .create_joint(JointDesc2d::weld(hub, b, p, Vec2::ZERO).with_break_torque(0.001))
            .unwrap();
        links.push(j);
    }
    let mut copy = roundtrip(&w);
    copy.set_joint_break_limits(links[0], None, None).unwrap();
    assert!(matches!(
        diff_world_state_2d(&w, &copy),
        Some(WorldStateDiff2d::JointField {
            field: "break_torque",
            ..
        })
    ));
    assert_ne!(digest(&w), digest(&copy));
    w.step_default(DT).unwrap();
    let events = w.broken_joints();
    assert_eq!(events.len(), 40);
    for (e, j) in events.iter().zip(links) {
        assert_eq!(e.joint_id, j);
        assert!(e.torque > 0.001);
    }
}
#[cfg(feature = "std")]
#[test]
fn pin_fracture_is_lane_and_worker_invariant() {
    let mut template = World2d::new();
    let ground = template
        .create_body(BodyDesc2d::static_at(Vec2::ZERO))
        .unwrap();
    for i in 0..1031 {
        let p = Vec2::X * (i as f32 * 2.);
        let b = block(&mut template, p);
        let limit = if i % 3 == 0 { 1. } else { 25. };
        template
            .create_joint(JointDesc2d::revolute(ground, b, p, Vec2::ZERO).with_break_force(limit))
            .unwrap();
    }
    let mut expected = None;
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        for simd_mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            let mut w = template.clone();
            w.set_config(SolverConfig {
                simd_mode,
                min_parallel_color_constraints: 1,
                enable_sleeping: false,
                ..Default::default()
            })
            .unwrap();
            w.step(DT, &pool).unwrap();
            assert_eq!(w.broken_joints().len(), 344);
            let fracture_digest = digest(&w);
            let events = w.broken_joints().to_vec();
            for (i, e) in events.iter().enumerate() {
                assert_eq!(e.joint_id.index, i as u32 * 3);
                assert!((e.force - 9.81).abs() < 0.01, "{e:?}");
            }
            w.step(DT, &pool).unwrap();
            assert!(w.broken_joints().is_empty());
            let sample = (fracture_digest, digest(&w), events);
            assert_eq!(&sample, expected.get_or_insert_with(|| sample.clone()));
        }
    }
}
#[test]
fn fixture_bindings_survive_detach_reuse_and_rollback() {
    let mut w = World2d::new();
    w.set_gravity(Vec2::ZERO).unwrap();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let hole = w.attach_shape(b, ShapeDesc2d::new(square())).unwrap();
    w.detach_shape(hole).unwrap();
    let mut c = MutableCompoundShape2d::new();
    let left = c.add_child(square(), at(-Vec2::X), 1.).unwrap();
    let right = c.add_child(square(), at(Vec2::X), 1.).unwrap();
    let h = w.attach_mutable_compound(b, &c).unwrap();
    let id = w.compound_child_shape_id(h, left).unwrap();
    assert_eq!(id.index, hole.index);
    assert_ne!(hole, id);
    w.step_default(DT).unwrap();
    assert_eq!(w.inverse_mass_at_point(b, Vec2::ZERO, Vec2::Y), Some(0.5));
    let old = roundtrip(&w);
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    w.update_compound_child_transform(h, right, at(Vec2::X * 3.))
        .unwrap();
    assert_eq!(w.inverse_mass_at_point(b, Vec2::X, Vec2::Y), Some(0.5));
    assert!(w.inverse_mass_at_point(b, Vec2::ZERO, Vec2::Y).unwrap() > 0.5);
    w.detach_shape(id).unwrap();
    assert!(w.compound_child_shape_id(h, left).is_err());
    assert_eq!(w.inverse_mass_at_point(b, Vec2::X * 3., Vec2::Y), Some(1.));
    let fresh = w
        .add_compound_child(h, CompoundChild2d::new(square(), at(-Vec2::X), 3.))
        .unwrap();
    assert_eq!(fresh.index, left.index);
    assert_ne!(fresh, left);
    assert_eq!(w.inverse_mass_at_point(b, Vec2::ZERO, Vec2::Y), Some(0.25));
    w.remove_compound_child(h, right).unwrap();
    w.step_default(DT).unwrap();
    let mut copy = roundtrip(&w);
    assert!(copy.compound_child_shape_id(h, fresh).is_ok());
    copy.attach_mutable_compound(b, &MutableCompoundShape2d::new())
        .unwrap();
    assert!(matches!(
        diff_world_state_2d(&w, &copy),
        Some(WorldStateDiff2d::GlobalField {
            field: "compounds.len",
            ..
        })
    ));
    assert_ne!(digest(&w), digest(&copy));
    w.destroy_body(b).unwrap();
    assert!(w.compound_child_shape_id(h, fresh).is_err());
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(digest(&w), digest(&old));
    assert_eq!(w.compound_child_shape_id(h, left), Ok(id));
}
#[test]
fn analytic_displacement_and_compound_centroid() {
    let circle = Shape2d::Circle(Circle2d::try_new(1.).unwrap());
    let capsule = Shape2d::Capsule(Capsule2d::try_vertical(1., 1.).unwrap());
    let polygon = Shape2d::Polygon(Box2d::try_new(Vec2::splat(0.5)).unwrap().to_polygon());
    let scaled = Shape2d::Scaled(
        ScaledShape2d::try_new(square(), Vec2::new(3., 2.))
            .unwrap()
            .into(),
    );
    for (shape, area, y) in [
        (circle.clone(), PI, -4. / (3. * PI)),
        (square(), 1., -0.25),
        (polygon, 1., -0.25),
        (scaled, 6., -0.5),
        (capsule, 4. + PI, -(1. + PI / 2. + 2. / 3.) / (2. + PI / 2.)),
    ] {
        let part = submerged_area_2d(&shape, Transform2::IDENTITY, Vec2::ZERO, Vec2::Y).unwrap();
        assert!(part.exact);
        assert!((part.total_area - area).abs() < 1e-12);
        assert!((part.submerged_area - area / 2.).abs() < 1e-12);
        assert!((part.center_of_buoyancy.y as f64 - y).abs() < 1e-6);
    }
    let mut c = MutableCompoundShape2d::new();
    c.add_child(circle, at(-Vec2::X), 3.).unwrap();
    c.add_child(square(), at(Vec2::X), 1.).unwrap();
    let a = c
        .submerged_area(Transform2::IDENTITY, Vec2::ZERO, Vec2::Y)
        .unwrap();
    assert!((a.submerged_area - (PI + 1.) / 2.).abs() < 1e-12);
    assert!((a.center_of_buoyancy.x as f64 - (1. - PI) / (1. + PI)).abs() < 1e-6);
    let mut w = World2d::new();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    w.attach_mutable_compound(b, &c).unwrap();
    let surface = BuoyancySurface2d::try_new(Vec2::ZERO, Vec2::Y, 1.).unwrap();
    let q = w.query_buoyancy(b, &surface).unwrap();
    assert_eq!(q.submerged_area, a.submerged_area);
    assert!((q.center_of_buoyancy - a.center_of_buoyancy).length() < 1e-6);
}
#[test]
fn floating_draft_and_sleep_policy() {
    let mut w = World2d::new();
    let b = block(&mut w, Vec2::Y * 0.2);
    let mut s = BuoyancySurface2d::try_new(Vec2::ZERO, Vec2::Y, 2.).unwrap();
    s.linear_drag = 6.;
    for _ in 0..480 {
        w.apply_buoyancy_impulse(b, &s, DT).unwrap();
        w.step_default(DT).unwrap();
    }
    let y = w.body_transform(b).unwrap().p.y;
    assert!(y.abs() < 1e-4, "{y}");
    w.set_body_sleeping(b, true).unwrap();
    let q = w.query_buoyancy(b, &s).unwrap();
    assert!(
        !w.apply_buoyancy_impulse_from_area(b, q, &s, DT)
            .unwrap()
            .applied
    );
    assert_eq!(w.is_body_awake(b), Some(false));
    assert!(
        w.apply_buoyancy_with_options(b, q, &s, DT, BuoyancyWakePolicy::Wake, 0.)
            .unwrap()
            .applied
    );
    assert_eq!(w.is_body_awake(b), Some(true));
}
#[test]
fn eccentric_drag_never_increases_energy() {
    let mut w = World2d::new();
    let b = block(&mut w, Vec2::ZERO);
    let mut s = BuoyancySurface2d::try_new(Vec2::ZERO, Vec2::Y, 2.).unwrap();
    s.buoyancy_scale = 0.;
    let q = w.query_buoyancy(b, &s).unwrap();
    let energy = |(v, r): (Vec2, f32)| {
        f64::from(v.x).powi(2)
            + f64::from(v.y).powi(2)
            + f64::from(r).powi(2) * f64::from(1.0f32 / 6.)
    };
    for k in [0.00001, 1., 100., 1e10] {
        s.linear_drag = k;
        for angular in [0., k] {
            s.angular_drag = angular;
            for x in [-1., -0.25000003, -0.25, -0.24999999, 0., 1.] {
                w.set_body_velocity(b, Vec2::new(x, 0.01), 1.).unwrap();
                let old = energy(w.body_velocity(b).unwrap());
                let r = w
                    .apply_buoyancy_with_options(b, q, &s, DT, BuoyancyWakePolicy::Wake, 0.2)
                    .unwrap();
                assert!(r.applied);
                assert!(energy(w.body_velocity(b).unwrap()) <= old);
            }
        }
    }
}
#[cfg(feature = "f64-world")]
#[test]
fn far_origin_preserves_submillimetre_draft() {
    let mut w = World2dF64::new();
    let p = DVec2::splat(1e6);
    let b = w
        .create_body_f64(p, BodyDesc2d::dynamic_at(Vec2::ZERO))
        .unwrap();
    let mut c = MutableCompoundShape2d::new();
    let child = c.add_child(square(), Transform2::IDENTITY, 1.).unwrap();
    let h = w.attach_mutable_compound(b, &c).unwrap();
    let mut s = BuoyancySurface2dF64::try_new(DVec2::new(p.x, p.y + 0.00025), Vec2::Y, 2.).unwrap();
    let q = w.query_buoyancy(b, &s).unwrap();
    assert!((q.submerged_area - 0.50025).abs() < 1e-9);
    assert!((q.center_of_buoyancy.y - p.y + 0.249875).abs() < 2e-8);
    w.shift_origin(p).unwrap();
    assert_eq!(q, w.query_buoyancy(b, &s).unwrap());
    let a = w
        .create_body_f64(p, BodyDesc2d::static_at(Vec2::ZERO))
        .unwrap();
    let j = w
        .create_joint(JointDesc2d::revolute(a, b, Vec2::ZERO, Vec2::ZERO))
        .unwrap();
    w.set_joint_break_limits(j, Some(1.), None).unwrap();
    let mut bytes = vec![];
    w.encode_binary_state(&mut bytes).unwrap();
    let mut copy = World2dF64::new();
    copy.decode_binary_state(&bytes).unwrap();
    assert_eq!(diff_world_state_2d_f64(&w, &copy), None);
    assert_eq!(
        copy.compound_child_shape_id(h, child),
        w.compound_child_shape_id(h, child)
    );
    assert!(w.apply_buoyancy_impulse(b, &s, DT).unwrap().applied);
    copy.step(DT, &InlineScheduler).unwrap();
    assert_eq!(copy.broken_joints()[0].joint_id, j);
    s.shift_origin(p).unwrap();
    let rel = c
        .submerged_area_relative(
            DVec2::ZERO,
            Rot2::IDENTITY,
            s.surface_point,
            s.surface_normal,
        )
        .unwrap();
    assert_eq!(q.submerged_area, rel.submerged_area);
}

#[cfg(feature = "std")]
#[global_allocator]
static COUNTER: baryx_core::disjoint::CountingSystem = baryx_core::disjoint::CountingSystem::new();

#[cfg(feature = "std")]
#[test]
fn warmed_fluid_and_fracture_replay_allocate_nothing() {
    // The allocator counts every thread. Under libtest isolate this measurement
    // just as nextest does by default.
    if std::env::var_os("NEXTEST").is_none()
        && std::env::var_os("BARYX_ISOLATED_ALLOC_CHECK").is_none()
    {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .env("BARYX_ISOLATED_ALLOC_CHECK", "1")
            .args([
                "--exact",
                "warmed_fluid_and_fracture_replay_allocate_nothing",
            ])
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let mut w = World2d::new();
    let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let mut c = MutableCompoundShape2d::new();
    c.add_child(square(), Transform2::IDENTITY, 1.).unwrap();
    c.add_child(
        Shape2d::Capsule(Capsule2d::try_vertical(0.5, 0.25).unwrap()),
        at(Vec2::X),
        1.,
    )
    .unwrap();
    w.attach_mutable_compound(b, &c).unwrap();
    w.create_joint(JointDesc2d::revolute(a, b, Vec2::ZERO, Vec2::ZERO).with_break_force(0.1))
        .unwrap();
    let mut s = BuoyancySurface2d::try_new(Vec2::ZERO, Vec2::Y, 0.5).unwrap();
    s.linear_drag = 1.;
    s.angular_drag = 2.;
    let mut snap = World2dSnapshot::default();
    let mut replay = || {
        w.capture_snapshot(&mut snap);
        w.apply_buoyancy_impulse(b, &s, DT).unwrap();
        w.step_default(DT).unwrap();
        assert_eq!(w.broken_joints().len(), 1);
        w.restore_snapshot(&snap).unwrap();
    };
    for _ in 0..4 {
        replay();
    }
    let before = COUNTER.counts();
    for _ in 0..32 {
        replay();
    }
    assert_eq!(before, COUNTER.counts());
}

#[test]
fn only_last_broken_link_releases_collision_suppression() {
    let mut w = World2d::new();
    let p = Vec2::Y * 0.95;
    let ground = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    w.attach_shape(ground, ShapeDesc2d::new(square())).unwrap();
    let b = block(&mut w, p);
    let pin = JointDesc2d::revolute(ground, b, p, Vec2::ZERO);
    let first = w.create_joint(pin.with_break_force(0.1)).unwrap();
    let last = w.create_joint(pin).unwrap();
    w.step_default(DT).unwrap();
    assert_eq!(w.broken_joints()[0].joint_id, first);
    w.step_default(DT).unwrap();
    assert!(w.events().contacts.is_empty());
    w.set_joint_break_limits(last, Some(0.1), None).unwrap();
    w.step_default(DT).unwrap();
    assert_eq!(w.broken_joints()[0].joint_id, last);
    w.step_default(DT).unwrap();
    assert!(
        w.events()
            .contacts
            .iter()
            .any(|c| matches!(c.kind, ContactEventKind::Begin))
    );
}

#[test]
fn mixed_surface_compound_rejects_dynamic_attachment_atomically() {
    let mut w = World2d::new();
    let b = block(&mut w, Vec2::ZERO);
    let mut c = MutableCompoundShape2d::new_static();
    c.add_child(square(), Transform2::IDENTITY, 1.).unwrap();
    let edge = Shape2d::Segment(Segment2d::try_new(-Vec2::X, Vec2::X).unwrap());
    c.add_child(edge, Transform2::IDENTITY, 1.).unwrap();
    let before = digest(&w);
    assert!(w.attach_mutable_compound(b, &c).is_err());
    assert_eq!(digest(&w), before);
    let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    w.attach_mutable_compound(a, &c).unwrap();
    let mut sensor = ShapeDesc2d::new(square());
    sensor.is_sensor = true;
    w.attach_shape(a, sensor).unwrap();
    let s = BuoyancySurface2d::try_new(Vec2::Y, Vec2::Y, 1.).unwrap();
    assert_eq!(w.query_buoyancy(a, &s).unwrap().total_area, 1.);
}

#[test]
fn first_substep_peak_survives_cleared_impulses() {
    let mut w = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            substeps: 4,
            enable_warm_starting: false,
            ..Default::default()
        },
    )
    .unwrap();
    let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let b = block(&mut w, Vec2::ZERO);
    let pin = JointDesc2d::revolute(a, b, Vec2::ZERO, Vec2::ZERO);
    assert!(w.create_joint(pin.with_break_torque(f32::NAN)).is_err());
    let j = w
        .create_joint(pin.with_break_force(100.).with_break_torque(1.))
        .unwrap();
    w.apply_impulse(b, Vec2::X).unwrap();
    w.step_default(DT).unwrap();
    let [e] = w.broken_joints() else {
        panic!("the first substep must exceed the force limit")
    };
    assert_eq!(e.joint_id, j);
    assert!(e.force > 100.);
    assert_eq!(e.torque, 0.);
    let new = w.create_joint(pin).unwrap();
    assert_eq!(new.index, j.index);
    assert_ne!(new, j);
    roundtrip(&w);
}
