//! Physical oracles independent of solver caches and iteration traces.
#![forbid(unsafe_code)]
use baryx_2d::*;
use baryx_2d::{
    core::solver_sets::SolverConfig,
    foundation::math::{Rot2, Vec2},
    geom::{Box2d, Shape2d},
};
fn solid(size: Vec2, density: f32) -> ShapeDesc2d {
    let mut d = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(size * 0.5).unwrap()));
    d.density = density;
    d.friction = 1.;
    d
}
fn world(g: Vec2) -> World2d {
    World2d::try_with_config(
        g,
        SolverConfig {
            substeps: 4,
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap()
}
#[test]
fn buoyancy_light_cork_dt_convergence() {
    for (length, height, _depth, rho) in [
        (0.8, 0.04, 0.4, 150.),
        (0.6, 0.12, 0.3, 700.),
        (0.8, 0.04, 0.4, 30.),
    ] {
        let ys = [60, 120].map(|hz| {
            let dt = 1. / hz as f32;
            let mut w = world(-Vec2::Y * 9.81);
            let b = w
                .create_body(BodyDesc2d::dynamic_at(Vec2::Y * 0.12))
                .unwrap();
            w.attach_shape(b, solid(Vec2::new(length, height), rho))
                .unwrap();
            let mut fluid = BuoyancySurface2d::try_new(Vec2::ZERO, Vec2::Y, 1000.).unwrap();
            fluid.linear_drag = 1.5;
            let mut apex = f32::NEG_INFINITY;
            let mut wet = false;
            for i in 1..=2 * hz {
                let r = w.apply_buoyancy_impulse(b, &fluid, dt).unwrap();
                if r.waterline_width > 0. {
                    assert!(
                        (r.waterline_width as f32 - length).abs() < 1e-5,
                        "{rho} {hz} {i} {r:?}"
                    );
                    wet = true;
                }
                w.step_default(dt).unwrap();
                if i > hz / 5 {
                    apex =
                        baryx_2d::foundation::math::max_f32(apex, w.body_transform(b).unwrap().p.y);
                }
            }
            let y = w.body_transform(b).unwrap().p.y;
            let eq = height * (0.5 - rho / 1000.);
            assert!(
                wet && apex < 0.12 && (y - eq).abs() < 0.005,
                "rho={rho} hz={hz} apex={apex} y={y} expected={eq}"
            );
            y
        });
        assert!((ys[0] - ys[1]).abs() < 0.006, "{ys:?}");
    }
}

#[test]
fn mutable_compound_heavy_detach_zero_hop_and_se3_ramp_and_empty_arrest() {
    for (origin, frame, ramp) in [
        (Vec2::ZERO, Rot2::IDENTITY, 0.),
        (
            Vec2::new(13.7, -4.2),
            Rot2::from_radians(137_f32.to_radians()),
            25_f32.to_radians(),
        ),
    ] {
        let q = frame * Rot2::from_radians(ramp);
        let n = q.rotate(Vec2::Y);
        let mut w = world(frame.rotate(-Vec2::Y * 9.81));
        let mut floor = BodyDesc2d::static_at(origin - n * 0.5);
        floor.rotation = q;
        let a = w.create_body(floor).unwrap();
        w.attach_shape(a, solid(Vec2::new(12., 1.), 1.)).unwrap();
        let mut desc = BodyDesc2d::dynamic_at(origin + n * 0.4);
        desc.rotation = q;
        let b = w.create_body(desc).unwrap();
        let h = w
            .attach_mutable_compound(b, &MutableCompoundShape2d::new())
            .unwrap();
        let size = Vec2::new(1.2, 0.8);
        w.add_compound_child(h, solid(size, 150.)).unwrap();
        let mut steel = solid(size, 7850.);
        steel.local_transform.p = Vec2::Y * 0.8;
        let heavy = w.add_compound_child(h, steel).unwrap();
        for _ in 0..120 {
            w.step_default(1. / 60.).unwrap();
        }
        let rest = w.body_transform(b).unwrap().p;
        assert!(((rest - origin).dot(n) - 0.4).abs() < 0.01);
        let load = |w: &World2d| {
            let mut sum = 0.;
            let mut count = 0;
            w.visit_contact_manifolds(|_, _, m| {
                count += 1;
                for p in m.points() {
                    sum += p.normal_impulse;
                    if p.normal_impulse == 0. {
                        assert_eq!(p.tangent_impulse, 0.);
                    }
                }
            });
            assert_eq!(count, 1);
            sum
        };
        assert!(load(&w) > 0.);
        w.remove_compound_child(h, heavy).unwrap();
        assert_eq!(load(&w), 0.);
        for i in 0..60 {
            w.step_default(1. / 60.).unwrap();
            let hop = (w.body_transform(b).unwrap().p - rest).dot(n);
            let speed = w.body_velocity(b).unwrap().0.dot(n);
            assert!(
                hop < 0.002 && speed.abs() < 0.02,
                "ramp={ramp} tick={i} hop={hop} speed={speed}"
            );
            assert!(w.events().contacts.is_empty(), "{:?}", w.events().contacts);
        }
    }
    let mut w = world(-Vec2::Y * 9.81);
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let h = w
        .attach_mutable_compound(b, &MutableCompoundShape2d::new())
        .unwrap();
    let mut d = solid(Vec2::splat(1.), 150.);
    d.local_transform.p = Vec2::X * 1.5;
    let child = w.add_compound_child(h, d).unwrap();
    w.set_body_velocity(b, Vec2::Y, 4.).unwrap();
    w.remove_compound_child(h, child).unwrap();
    for _ in 0..4 {
        assert_eq!(w.body_velocity(b), Some((Vec2::ZERO, 0.)));
        w.step_default(1. / 60.).unwrap();
    }
    assert_eq!(w.body_transform(b).unwrap().p, Vec2::ZERO);
}
#[test]
fn suspended_cable_heavy_detach() {
    let mut w = world(-Vec2::Y * 9.81);
    let a = w.create_body(BodyDesc2d::static_at(Vec2::Y * 3.)).unwrap();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let h = w
        .attach_mutable_compound(b, &MutableCompoundShape2d::new())
        .unwrap();
    let size = Vec2::new(1.2, 0.8);
    w.add_compound_child(h, solid(size, 150.)).unwrap();
    let mut d = solid(size, 7850.);
    d.local_transform.p = -Vec2::Y * 0.8;
    let steel = w.add_compound_child(h, d).unwrap();
    w.create_joint(JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 3.))
        .unwrap();
    for _ in 0..120 {
        w.step_default(1. / 60.).unwrap();
    }
    let rest = w.body_transform(b).unwrap().p.y;
    w.remove_compound_child(h, steel).unwrap();
    for _ in 0..60 {
        w.step_default(1. / 60.).unwrap();
        assert!((w.body_transform(b).unwrap().p.y - rest).abs() < 0.002);
        assert!(w.body_velocity(b).unwrap().0.y.abs() < 0.02);
    }
}
#[test]
fn wheel_joint_2d_dt_and_se2_invariance() {
    let run = |p: Vec2, angle: f32, hz: usize| {
        let dt = 1. / hz as f32;
        let q = Rot2::from_radians(angle);
        let n = q.rotate(Vec2::Y);
        let mut w = world(-n * 9.81);
        let mut base = BodyDesc2d::static_at(p);
        base.rotation = q;
        let a = w.create_body(base).unwrap();
        let b = w.create_body(BodyDesc2d::dynamic_at(p - n * 0.2)).unwrap();
        w.attach_shape(b, solid(Vec2::splat(0.4), 10.)).unwrap();
        let mut d = JointDesc2d::wheel(a, b, Vec2::ZERO, Vec2::ZERO, Vec2::Y);
        if let JointKind2d::Wheel {
            spring_hertz,
            spring_damping_ratio,
            enable_motor,
            motor_speed,
            max_motor_torque,
            ..
        } = &mut d.kind
        {
            *spring_hertz = 2.5;
            *spring_damping_ratio = 0.15;
            *enable_motor = true;
            *motor_speed = 6.;
            *max_motor_torque = 2.;
        }
        w.create_joint(d).unwrap();
        let omega = std::f32::consts::TAU * 2.5;
        let expected = 9.81 / (omega * omega);
        let mut prev = -0.2 + expected;
        let mut times = Vec::new();
        let mut y = 0.;
        for i in 0..4 * hz {
            w.step_default(dt).unwrap();
            let pos = q.inv_rotate(w.body_transform(b).unwrap().p - p);
            assert!(pos.x.abs() < 1e-4);
            y = pos.y;
            let cur = y + expected;
            if prev < 0. && cur >= 0. {
                times.push((i as f32 - prev / (cur - prev)) * dt);
            }
            prev = cur;
        }
        assert!(times.len() >= 3);
        let frequency = 2. / (times[2] - times[0]);
        let spin = w.body_velocity(b).unwrap().1;
        assert!(
            (frequency - 2.5).abs() < 0.12
                && (y + expected).abs() < 0.001
                && (spin - 6.).abs() < 1e-4,
            "{y} {frequency} {spin}"
        );
        (y, frequency, spin)
    };
    let reference = run(Vec2::ZERO, 0., 60);
    for hz in [60, 120] {
        for (p, a) in [
            (Vec2::ZERO, 0.),
            (Vec2::new(13.7, -4.2), 137_f32.to_radians()),
        ] {
            let (y, f, w) = run(p, a, hz);
            assert!(
                (y - reference.0).abs() < 0.0002
                    && (f - reference.1).abs() < 0.03
                    && (w - reference.2).abs() < 1e-4
            );
        }
    }
}
#[test]
fn breakable_joint_2d_extra_iters_no_false_overshoot_break() {
    // Preload 7.5% above nominal. Iteration zero still carries this load,
    // while the fifth pass must settle below the 5% safety margin.
    let mut w = World2d::try_with_config(
        -Vec2::Y * 10.55,
        SolverConfig {
            extra_solver_iterations: 4,
            substeps: 4,
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let mut a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let mut links = Vec::new();
    for i in 1..=4 {
        let b = w
            .create_body(BodyDesc2d::dynamic_at(-Vec2::Y * i as f32))
            .unwrap();
        w.set_body_mass_properties(b, 15., Vec2::ZERO, 1.).unwrap();
        let id = w
            .create_joint(JointDesc2d::revolute(a, b, -Vec2::Y, Vec2::ZERO))
            .unwrap();
        links.push(id);
        a = b;
    }
    for _ in 0..120 {
        w.step_default(1. / 60.).unwrap();
    }
    w.set_gravity(-Vec2::Y * 9.81).unwrap();
    let load = 4. * 15. * 9.81;
    w.set_joint_break_limits(links[0], Some(1.05 * load), None)
        .unwrap();
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let replay = |w: &mut World2d| {
        for _ in 0..60 {
            w.step_default(1. / 60.).unwrap();
            assert!(w.broken_joints().is_empty(), "{:?}", w.broken_joints());
        }
        w.canonical_digest(DigestMode::ExactInternal).unwrap()
    };
    let digest = replay(&mut w);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(digest, replay(&mut w));
    w.set_joint_break_limits(links[0], Some(0.99 * load), None)
        .unwrap();
    w.step_default(1. / 60.).unwrap();
    assert_eq!(w.broken_joints().len(), 1);
    assert!((w.broken_joints()[0].force - load).abs() < 1.);
}

#[test]
fn compound_drag_uses_one_projected_width() {
    let drag = |count| {
        let mut w = world(Vec2::ZERO);
        let b = w.create_body(BodyDesc2d::dynamic_at(-Vec2::Y)).unwrap();
        let h = w
            .attach_mutable_compound(b, &MutableCompoundShape2d::new())
            .unwrap();
        let width = 4. / count as f32;
        for i in 0..count {
            let mut d = solid(Vec2::new(width, 1.), 700.);
            d.local_transform.p = Vec2::X * ((i as f32 + 0.5) * width - 2.);
            w.add_compound_child(h, d).unwrap();
        }
        w.set_body_velocity(b, Vec2::X * 4., 0.).unwrap();
        let f = BuoyancySurface2d::try_new(Vec2::ZERO, Vec2::Y, 1000.).unwrap();
        let r = w.query_buoyancy(b, &f).unwrap();
        assert_eq!(r.waterline_width, 0.);
        -w.apply_buoyancy_with_options(b, r, &f, 1. / 60., BuoyancyWakePolicy::PreserveSleep, 1.)
            .unwrap()
            .linear_drag_impulse
            .x
    };
    let one = drag(1);
    assert!(one > 0. && (drag(8) / one - 1.).abs() < 0.01);
}

#[test]
fn breakage_wake_updates_sleep_profile_and_queries() {
    for pull in [false, true] {
        let mut w = World2d::try_with_config(
            -Vec2::Y * 9.81,
            SolverConfig {
                sleep_time_threshold: 0.001,
                ..Default::default()
            },
        )
        .unwrap();
        let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        let shape = w.attach_shape(b, solid(Vec2::splat(1.), 10.)).unwrap();
        w.create_joint(JointDesc2d::revolute(a, b, Vec2::ZERO, Vec2::ZERO).with_break_force(1.))
            .unwrap();
        if pull {
            let mut step = w.begin_step(1. / 60.).unwrap();
            assert!((0..8).any(|_| !step.continue_step_batched(128).unwrap()));
            step.finish_step().unwrap();
        } else {
            w.step_default(1. / 60.).unwrap();
        }
        assert_eq!(w.broken_joints().len(), 1);
        assert_eq!(w.is_body_awake(b), Some(true));
        assert_eq!(w.step_profile().sleeping_bodies, 0);
        let ray = baryx_2d::foundation::bvh::Ray2d {
            origin: -Vec2::X,
            dir: Vec2::X,
            max_t: 2.,
        };
        assert_eq!(w.cast_ray(ray, QueryFilter2d::ALL).unwrap().shape_id, shape);
    }
}
