//! Scalar numerical oracles for the stability gates in bench/README.md.
use crate::{body::*, contact::*, joints::*, world::*};
use baryx_foundation::math::*;

fn grid(ticks: usize) {
    let mut w = World::default();
    for y in 0..100 {
        for x in 0..100 {
            let pos = Vec3::new(x as f32, -(y as f32), 0.0);
            let radius = 0.4;
            let mass = if y == 0 { 0.0 } else { 1.0 };
            w.bodies.push(BodySim3d::new(
                pos,
                mass,
                Vec3::splat(0.4 * mass * radius * radius),
            ));
            let i = y * 100 + x;
            for (connect, offset, r) in [(x > 0, 1, Vec3::X * 0.5), (y > 0, 100, -Vec3::Y * 0.5)] {
                if connect {
                    let frame = JointFrame3d {
                        local_anchor_a: r,
                        local_anchor_b: -r,
                        ..Default::default()
                    };
                    let mut j = Joint::new([i - offset, i], frame, JointKind::Spherical);
                    j.hertz = 75.0;
                    j.zeta = 2.0;
                    w.joints.push(j);
                }
            }
        }
    }
    assert_eq!(w.joints.len(), 19800);
    w.bodies[100].substeps = 10;
    let mut peak = 0.0;
    let mut peak_rms = 0.0;
    let mut pre_tail = 0.0;
    for tick in 0..ticks {
        w.step().unwrap();
        assert!(w.bodies.iter().all(|b| b.position.is_finite()
            && b.rotation.is_finite()
            && b.state.lin_vel.is_finite()
            && b.state.ang_vel.is_finite()));
        let mut sum = 0.0;
        let mut max = 0.0;
        for j in &w.joints {
            let sq = j.gap(&w.bodies).unwrap().length_squared();
            assert!(sq.is_finite());
            sum += sq;
            max = max_f32(max, sq);
        }
        let rms = sqrt_f32(sum / 19800.0);
        if tick % 100 == 99 {
            eprintln!("tick {} rms={rms} max={}", tick + 1, sqrt_f32(max));
        }
        if ticks >= 1200 && (ticks - 1200..ticks - 600).contains(&tick) {
            pre_tail = max_f32(pre_tail, rms);
        }
        if tick >= ticks.saturating_sub(600) {
            peak = max_f32(peak, sqrt_f32(max));
            peak_rms = max_f32(peak_rms, rms);
        }
    }
    eprintln!("B6 worst RMS {peak_rms}, max {peak}");
    assert!(peak_rms <= 0.010 && peak <= 0.050);
    if ticks >= 1200 {
        assert!(peak_rms <= pre_tail + 0.0005, "growing RMS envelope");
    }
}
#[test]
fn b6_grid_300() {
    grid(300)
}
#[test]
#[ignore = "full 3600-tick release gate"]
fn b6_grid_soak() {
    grid(3600)
}

const H: f32 = 1.0 / 240.0;
fn ground() -> BodySim3d {
    BodySim3d::new(Vec3::ZERO, 0.0, Vec3::ZERO)
}
fn patch(pair: [usize; 2], half: Vec3, top: f32) -> Contact {
    let anchors = [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)].map(|(x, z)| {
        let corner = Vec3::new(x * half.x, 0.0, z * half.z);
        [corner + Vec3::Y * top, corner - Vec3::Y * half.y]
    });
    Contact::new(pair, Vec3::Y, &anchors).unwrap()
}
#[test]
fn b7_heavy_on_light() {
    for (mass, steps, limit) in [(100.0, 4, 0.01), (1000.0, 16, 0.02)] {
        let half = Vec3::splat(0.5);
        let mut w = World {
            bodies: vec![
                ground(),
                BodySim3d::cuboid(Vec3::Y * 0.5, 1.0, half),
                BodySim3d::cuboid(Vec3::Y * 1.5, mass, half),
            ],
            ..Default::default()
        };
        w.bodies[2].substeps = steps;
        w.contacts = vec![patch([0, 1], half, 0.0), patch([1, 2], half, 0.5)];
        if steps > 4 {
            for c in &mut w.contacts {
                c.hertz = 0.125 * 60.0 * steps as f32;
            }
        }
        let mut peak = 0.0;
        for i in 0..3600 {
            w.step().unwrap();
            for b in &w.bodies {
                assert!(b.position.is_finite() && b.state.lin_vel.is_finite());
            }
            if i >= 3000 {
                for c in &w.contacts {
                    peak = max_f32(peak, c.penetration(&w.bodies).unwrap());
                }
            }
        }
        eprintln!(
            "B7 {mass}:1 max={peak} positions {:?} {:?}",
            w.bodies[1].position, w.bodies[2].position
        );
        assert!(peak <= limit);
    }
}
#[test]
fn b8_naive_poisson_counterexample() {
    let mut a = ground();
    let mut b = BodySim3d::cuboid(Vec3::Y * 0.5, 1.0, Vec3::splat(0.5));
    b.state.lin_vel = -Vec3::Y * 2.0;
    let mut c = patch([0, 1], Vec3::splat(0.5), 0.0);
    c.mode = RestitutionMode::NaivePerPoint;
    c.restitution = 1.0;
    c.hertz = 5.0;
    c.zeta = 0.7;
    c.prepare(&a, &b, H);
    c.warm_normal(&mut a, &mut b);
    c.normals(&mut a, &mut b, H, true);
    for _ in 0..2 {
        c.normals(&mut a, &mut b, H, false);
    }
    let mut corrected = b.clone();
    c.bounce(&mut a, &mut b);
    let gain = (b.energy() / 2.0 - 1.0) * 100.0;
    eprintln!("naive Poisson gain {gain}%");
    assert!(abs_f32(gain - 0.717) < 0.001);
    c.mode = RestitutionMode::EnergyBounded;
    c.bounce(&mut a, &mut corrected);
    assert!(corrected.energy() <= 2.000001);
}
#[test]
fn b8_flat_impacts() {
    for half in [
        Vec3::splat(0.5),
        Vec3::new(0.5, 2.0, 0.5),
        Vec3::new(2.0, 0.25, 2.0),
    ] {
        for e in [0.0, 0.5, 1.0] {
            for v in [2.0, 10.0, 50.0] {
                let mut b = BodySim3d::cuboid(Vec3::Y * half.y, 1.0, half);
                b.state.lin_vel = -Vec3::Y * v;
                let mut c = patch([0, 1], half, 0.0);
                c.restitution = e;
                let mut w = World {
                    gravity: Vec3::ZERO,
                    bodies: vec![ground(), b],
                    contacts: vec![c],
                    ..Default::default()
                };
                w.step().unwrap();
                let b = &w.bodies[1];
                assert!(b.energy() / (0.5 * v * v) <= 1.001);
                assert!(
                    abs_f32(b.state.lin_vel.y - e * v) <= 0.01 * v,
                    "{half:?} {e} {v} {:?}",
                    b.state
                );
                assert!(b.state.ang_vel.length() <= 0.01);
            }
        }
    }
}
#[test]
fn local_normals_match_direct_transform() {
    let a = BodyState3d {
        delta_pos: Vec3::Z,
        delta_rot: Quat::from_axis_angle(Vec3::Y, 0.9),
        ..Default::default()
    };
    let b = BodyState3d {
        delta_pos: -Vec3::Y,
        delta_rot: Quat::from_axis_angle(Vec3::X, -1.8),
        ..Default::default()
    };
    let n = Vec3::new(2.0, -3.0, 1.0).normalize_or_zero();
    for ra in [Vec3::X, Vec3::Z, Vec3::splat(0.2)] {
        let rb = Vec3::new(0.3, -0.4, 0.6);
        let direct = n
            .dot((b.delta_pos + b.delta_rot.rotate(rb)) - (a.delta_pos + a.delta_rot.rotate(ra)))
            + 0.25;
        assert!(abs_f32(direct - separation(&a, &b, n, ra, rb, 0.25)) < 1e-6);
    }
}
#[test]
fn b9_conservation_and_precession() {
    let symmetric = Vec3::new(1.0, 1.0, 1.5);
    let asymmetric = Vec3::new(1.0, 2.0, 3.0);
    for (i, w0) in [
        (symmetric, Vec3::new(2.0, 0.0, 24.0)),
        (symmetric, Vec3::new(2.0, 0.0, 120.0)),
        (asymmetric, Vec3::new(2.0, 4.0, 6.0)),
        (asymmetric, Vec3::new(0.05, 10.0, 0.0)),
    ] {
        for mode in [
            GyroMode::ImplicitEuler1Iter,
            GyroMode::ImplicitEulerMomentumRestore,
            GyroMode::ImplicitMidpoint,
        ] {
            let mut b = BodySim3d::new(Vec3::ZERO, 1.0, i);
            b.state.ang_vel = w0;
            let inertia = SymMat3::from_diagonal(i);
            let l0 = inertia.mul_vec3(w0).length();
            let e0 = b.energy();
            let mut world = World {
                gravity: Vec3::ZERO,
                gyro: mode,
                bodies: vec![b],
                ..Default::default()
            };
            let (mut de, mut dl, mut da) = (0.0, 0.0, 0.0);
            let mut flipped = false;
            let mut phase_error = 0.0;
            for tick in 1..=600 {
                world.step().unwrap();
                let b = &world.bodies[0];
                let w = b.rotation.inv_rotate(b.state.ang_vel);
                assert!(w.is_finite() && b.rotation.is_finite() && b.energy().is_finite());
                de = max_f32(de, abs_f32(b.energy() / e0 - 1.0));
                dl = max_f32(dl, abs_f32(inertia.mul_vec3(w).length() / l0 - 1.0));
                if i == symmetric {
                    // Euler top has body-frame frequency (Iz/Ix - 1) wz.
                    let (sn, cs) = sin_cos(0.5 * w0.z * (tick as f32 / 60.0));
                    phase_error = max_f32(
                        phase_error,
                        (Vec2::new(w.x, w.y) * 0.5 - Vec2::new(cs, sn)).length(),
                    );
                    da = max_f32(da, abs_f32(Vec2::new(w.x, w.y).length() / 2.0 - 1.0));
                }
                flipped |= w.y < -9.0;
            }
            eprintln!("B9 {mode:?} {w0:?} dE={de} dL={dl} amplitude={da} flip={flipped}");
            if mode == GyroMode::default() {
                assert!(de <= 0.01 && dl <= 0.01 && da <= 0.02);
                if w0.z == 24.0 {
                    assert!(phase_error < 0.03, "{phase_error}");
                }
                if w0.y == 10.0 {
                    assert!(flipped);
                }
            }
        }
    }
}

fn joint_scene(kind: JointKind, pos: Vec3) -> World {
    World {
        gravity: Vec3::ZERO,
        bodies: vec![ground(), BodySim3d::new(pos, 1.0, Vec3::splat(1.0))],
        joints: vec![Joint::new([0, 1], JointFrame3d::default(), kind)],
        ..Default::default()
    }
}
fn advance(w: &mut World, n: usize) {
    for _ in 0..n {
        w.step().unwrap();
    }
}
#[test]
fn spherical_coupled_eccentric_anchor() {
    let mut w = joint_scene(JointKind::Spherical, Vec3::new(1.0, 0.2, 0.3));
    w.joints[0] = Joint::new(
        [0, 1],
        JointFrame3d {
            local_anchor_b: -Vec3::X,
            ..Default::default()
        },
        JointKind::Spherical,
    );
    advance(&mut w, 90);
    assert!(w.joints[0].gap(&w.bodies).unwrap().length() < 1e-4);
}
#[test]
fn distance_spring_zero_and_limits() {
    for (x, min, max, expected) in [
        (0.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 1.0, 1.0),
        (2.0, 0.5, 1.0, 1.0),
        (0.2, 0.5, 1.0, 0.5),
        (0.8, 0.5, 1.0, 0.8),
    ] {
        let mut w = joint_scene(JointKind::Distance(min, max), Vec3::X * x);
        w.joints[0].hertz = 12.0;
        advance(&mut w, 120);
        assert!(
            abs_f32(w.bodies[1].position.length() - expected) < 1e-3,
            "{x} {:?}",
            w.bodies[1].position
        );
    }
}
#[test]
fn hinge_crosses_pi_and_stops_at_wrapped_limit() {
    let motor = Drive {
        speed: 1.0,
        max_effort: 5.0,
    };
    let mut w = joint_scene(
        JointKind::Revolute(Some((2.8, -2.8)), Some(motor)),
        Vec3::Y * 0.1,
    );
    w.bodies[1].rotation = Quat::from_axis_angle(Vec3::X, 3.05);
    w.bodies[1].state.ang_vel = Vec3::Y * 0.2;
    advance(&mut w, 90);
    let b = &w.bodies[1];
    let x = b.rotation.twist_angle(Vec3::X);
    assert!(abs_f32(x + 2.8) < 0.01, "{x}");
    assert!(b.position.length() < 1e-4);
    assert!((b.rotation.rotate(Vec3::X) - Vec3::X).length() < 1e-3);
}
#[test]
fn prismatic_drive_stops_at_limit() {
    let mut w = joint_scene(
        JointKind::Prismatic(
            Some((-0.2, 0.2)),
            Some(Drive {
                speed: 1.0,
                max_effort: 10.0,
            }),
        ),
        Vec3::Y,
    );
    w.bodies[1].rotation = Quat::from_axis_angle(Vec3::Y, 0.5);
    advance(&mut w, 60);
    let b = &w.bodies[1];
    assert!(
        (b.position - Vec3::X * 0.2).length() < 0.005,
        "{:?}",
        b.position
    );
    assert!(b.rotation.w > 0.99999);
}
#[test]
fn eccentric_heavy_weld_shortest_arc() {
    let mut w = joint_scene(JointKind::Fixed, Vec3::new(1.0, 0.1, 0.0));
    w.bodies[1] = BodySim3d::cuboid(w.bodies[1].position, 1000.0, Vec3::splat(0.5));
    w.bodies[1].rotation = Quat::from_axis_angle(Vec3::Z, 0.2);
    w.bodies[1].iterations = 8;
    w.joints[0] = Joint::new(
        [0, 1],
        JointFrame3d {
            local_anchor_b: -Vec3::X,
            local_rot_a: -Quat::IDENTITY,
            ..Default::default()
        },
        JointKind::Fixed,
    );
    advance(&mut w, 120);
    assert!(w.joints[0].gap(&w.bodies).unwrap().length() < 0.001);
    assert!(w.bodies[1].rotation.w > 0.99999);
}
#[test]
fn motor_budgets_survive_relax() {
    let mut w = joint_scene(
        JointKind::Motor(Vec3::splat(5.0), Vec3::Z * 5.0, 6.0, 3.0),
        Vec3::ZERO,
    );
    w.bodies[1].iterations = 3;
    w.step().unwrap();
    let s = w.bodies[1].state;
    assert!(abs_f32(s.lin_vel.length() - 0.1) < 1e-6 && abs_f32(s.ang_vel.length() - 0.05) < 1e-6);
}
#[test]
fn generic_mixed_axes() {
    use Axis::*;
    let mut w = joint_scene(
        JointKind::Generic6Dof([
            Free,
            Locked,
            Limited(-0.5, 0.5),
            Motorized(Drive {
                speed: 0.5,
                max_effort: 5.0,
            }),
            Locked,
            Free,
        ]),
        Vec3::splat(1.0),
    );
    advance(&mut w, 60);
    let b = &w.bodies[1];
    assert!((b.position - Vec3::new(1.0, 0.0, 0.5)).length() < 1e-3);
    assert!((b.state.ang_vel - Vec3::X * 0.5).length() < 1e-4);
}

fn check_cone(c: &Contact) {
    assert!(c.sliding_impulse().length() <= c.friction * c.compression() + 1e-5);
    assert!(c.rolling_impulse().length() <= c.rolling * c.compression() + 1e-5);
    assert!(abs_f32(c.rolling_impulse().dot(c.normal)) < 1e-6);
}
#[test]
fn b10_slider_and_incline() {
    // Work in slope coordinates, rotating gravity instead of the plane.
    for (angle, v0) in [(0.0, 8.0), (0.25, 0.0), (0.65, 0.0)] {
        let (sin, cos) = sin_cos(angle);
        let mu = 0.5;
        let half = Vec3::new(1.0, 0.25, 1.0);
        let mut b = BodySim3d::cuboid(Vec3::Y * half.y, 1.0, half);
        b.state.lin_vel = Vec3::X * v0;
        b.iterations = 8;
        let mut w = World {
            gravity: Vec3::new(sin, -cos, 0.0) * 9.81,
            bodies: vec![ground(), b],
            contacts: vec![patch([0, 1], half, 0.0)],
            ..Default::default()
        };
        for tick in 1..=60 {
            let before = w.bodies[1].energy();
            w.step().unwrap();
            check_cone(&w.contacts[0]);
            let b = &w.bodies[1];
            let expected = max_f32(0.0, v0 + 9.81 * (sin - mu * cos) * (tick as f32 / 60.0));
            assert!(
                abs_f32(b.state.lin_vel.x - expected) < 0.005,
                "{angle} {tick} {expected} {:?}",
                b.state
            );
            if angle == 0.0 {
                assert!(b.energy() <= before + 1e-6);
            }
        }
        if angle == 0.25 {
            // Static friction cancels tangential displacement as well as velocity.
            let creep = abs_f32(w.bodies[1].position.x);
            eprintln!("static incline creep={creep}");
            assert!(creep <= 0.0001);
        }
    }
}
#[test]
fn b10_disk_and_top() {
    for disk in [true, false] {
        let mut c = if disk {
            patch([0, 1], Vec3::new(0.5, 0.05, 0.5), 0.0)
        } else {
            Contact::new([0, 1], Vec3::Y, &[[Vec3::ZERO, -Vec3::Y * 0.5]]).unwrap()
        };
        c.twist = if disk { 0.02 } else { 0.001 };
        c.rolling = 0.01;
        let mut b = BodySim3d::new(
            Vec3::Y * if disk { 0.05 } else { 0.5 },
            1.0,
            Vec3::new(0.065, 0.125, 0.065),
        );
        b.state.ang_vel = Vec3::Y * 24.0;
        let start = b.position;
        let mut w = World {
            bodies: vec![ground(), b],
            contacts: vec![c],
            ..Default::default()
        };
        for tick in 1..=600 {
            let before = w.bodies[1].energy();
            w.step().unwrap();
            let b = &w.bodies[1];
            let c = &w.contacts[0];
            check_cone(c);
            assert!(b.energy() <= before + 1e-6);
            assert!((b.position - start).length() <= 0.01);
            let expected = 24.0 - 9.81 * c.twist / 0.125 * (tick as f32 / 60.0);
            assert!(
                abs_f32(b.state.ang_vel.y - expected) < 0.003,
                "{disk} {tick} {expected} {:?}",
                b.state
            );
        }
    }
}
#[test]
fn b10_oblique_rolling_and_twist_one_to_four_points() {
    let n = Vec3::new(1.0, 2.0, -2.0).normalize_or_zero();
    let (u, v) = build_orthonormal_basis(n);
    for count in 1..=4 {
        let offsets = match count {
            1 => [Vec3::ZERO; 4],
            2 => [u, -u, Vec3::ZERO, Vec3::ZERO],
            3 => [u, v, -u - v, Vec3::ZERO],
            _ => [u, -u, v, -v],
        };
        let anchors = offsets.map(|r| [r * 0.25, r * 0.25 - n * 0.5]);
        let mut c = Contact::new([0, 1], n, &anchors[..count]).unwrap();
        c.twist = 0.03;
        c.rolling = 0.05;
        let mut a = ground();
        let mut b = BodySim3d::new(n * 0.5, 1.0, Vec3::new(1.0, 2.0, 3.0));
        b.state.lin_vel = u * 3.0 + v - n * 2.0;
        b.state.ang_vel = u + v + n * 5.0;
        let start = b.energy();
        c.prepare(&a, &b, H);
        c.warm_normal(&mut a, &mut b);
        c.normals(&mut a, &mut b, H, true);
        assert_eq!(c.sliding_impulse(), Vec3::ZERO);
        c.warm_friction(&mut a, &mut b);
        for _ in 0..4 {
            c.normals(&mut a, &mut b, H, false);
            c.friction(&mut a, &mut b);
            check_cone(&c);
        }
        assert!(b.energy() < start && c.rolling_impulse().length() > 0.0);
        let saved = c.sliding_impulse();
        let old = b.state.lin_vel;
        c.prepare(&a, &b, H);
        c.warm_friction(&mut a, &mut b);
        assert!((b.state.lin_vel - old - saved).length() < 1e-6);
    }
}

#[test]
fn invalid_pairs_are_rejected_before_integration() {
    let mut w = joint_scene(JointKind::Spherical, Vec3::X);
    for pair in [[1, 1], [0, 2]] {
        w.joints[0] = Joint::new(pair, JointFrame3d::default(), JointKind::Fixed);
        assert_eq!(w.step(), Err(InvalidPair(pair)));
        assert_eq!(w.bodies[1].position, Vec3::X);
    }
}
#[test]
fn gyro_locks_scaling_and_speed_limit() {
    let w = Vec3::new(0.0, 4.0, 6.0);
    for i in [Vec3::new(0.0, 2.0, 3.0), Vec3::splat(2.0)] {
        let mut b = BodySim3d::new(Vec3::ZERO, 1.0, i);
        b.state.ang_vel = w;
        b.velocities(Vec3::ZERO, H, GyroMode::default());
        assert_eq!(b.state.ang_vel, w);
        b.state.ang_vel = Vec3::new(1e-25, 1e5, 0.0);
        b.velocities(Vec3::ZERO, H, GyroMode::default());
        assert_eq!(b.state.ang_vel.x.to_bits(), 0);
        assert!(b.state.ang_vel.length() * H <= 1.571);
    }
    let step = |scale| {
        let mut b = BodySim3d::new(Vec3::ZERO, 1.0, Vec3::new(1.0, 2.0, 3.0) * scale);
        b.state.ang_vel = w;
        b.velocities(Vec3::ZERO, H, GyroMode::default());
        b.state.ang_vel
    };
    assert!((step(1e-12) - step(1e12)).length() < 1e-6);
}
#[test]
fn b8_quadratic_projection_and_eccentric_two_body_impacts() {
    for (v, k) in [(-1.0, 8.0), (-2.0, 1.0), (1.0, 2.0), (-1.0, 0.0)] {
        let alpha = energy_scale(v, k);
        assert!((0.0..=1.0).contains(&alpha));
        assert!(alpha * v + 0.5 * alpha * alpha * k <= 0.0);
        if alpha < 1.0 {
            let larger = alpha + 0.001;
            assert!(larger * v + 0.5 * larger * larger * k > 0.0);
        }
    }
    let half = Vec3::splat(0.5);
    for spin in [-4.0, 0.5, 3.0] {
        let mut a = BodySim3d::cuboid(-Vec3::Y * 0.5, 2.0, half);
        let mut b = BodySim3d::cuboid(Vec3::Y * 0.5, 1.0, half);
        a.state.lin_vel = Vec3::Y;
        b.state.lin_vel = -Vec3::Y * 2.0;
        b.state.ang_vel = Vec3::X * spin;
        let energy = a.energy() + b.energy();
        let mut c = patch([0, 1], half, 0.5);
        c.restitution = 1.0;
        c.prepare(&a, &b, H);
        c.warm_normal(&mut a, &mut b);
        for push in [true, false] {
            c.normals(&mut a, &mut b, H, push);
        }
        c.bounce(&mut a, &mut b);
        assert!(a.energy() + b.energy() <= energy * 1.000001);
        assert!((a.state.lin_vel * 2.0 + b.state.lin_vel).length() < 1e-6);
    }
}
#[test]
fn friction_center_moves_continuously_as_a_point_lifts() {
    let center = |d: f32| {
        let mut c = Contact::new(
            [0, 1],
            Vec3::Y,
            &[[-Vec3::X, -Vec3::X], [Vec3::X, Vec3::X + Vec3::Y * d]],
        )
        .unwrap();
        c.prepare(
            &ground(),
            &BodySim3d::new(Vec3::ZERO, 1.0, Vec3::splat(1.0)),
            H,
        );
        c.friction_center()[0].x
    };
    assert_eq!(center(-0.001), 0.0);
    assert!(abs_f32(center(1e-8)) < 1e-5);
    assert!(center(0.002) < center(0.001) && center(0.001) < 0.0);
}
#[test]
fn pure_rolling_resistance_does_not_damp_twist() {
    let mut c = Contact::new([0, 1], Vec3::Y, &[[Vec3::ZERO, -Vec3::Y]]).unwrap();
    c.rolling = 0.1;
    c.friction = 0.0;
    let mut w = World {
        bodies: vec![ground(), BodySim3d::new(Vec3::Y, 1.0, Vec3::splat(1.0))],
        contacts: vec![c],
        ..Default::default()
    };
    w.bodies[1].state.ang_vel = Vec3::new(2.0, 3.0, 0.0);
    // Use the instantaneous manifold so the support normal remains fixed.
    let [a, b] = w.bodies.get_disjoint_mut([0, 1]).unwrap();
    let c = &mut w.contacts[0];
    b.state.lin_vel = -Vec3::Y;
    c.prepare(a, b, H);
    c.warm_normal(a, b);
    c.normals(a, b, H, false);
    c.friction(a, b);
    assert!((b.state.ang_vel - Vec3::new(1.9, 3.0, 0.0)).length() < 1e-6);
}

/// Vertical-first edges, greedy dynamic colors, then ground.
#[test]
#[cfg_attr(debug_assertions, ignore = "full-size release grid")]
fn wave1a_grid_four_substeps() {
    let mut world = World::default();
    let mut masks = [0u32; 10000];
    let mut colors: [Vec<Joint>; 5] = Default::default();
    for i in 0..10000 {
        let p = Vec3::new((i % 100) as f32, -((i / 100) as f32), 0.);
        let m = if i < 100 { 0. } else { 1. };
        world
            .bodies
            .push(BodySim3d::new(p, m, Vec3::splat(m * 0.064)));
        if i < 100 {
            continue;
        }
        for a in [i - 100, i - 1] {
            if a == i - 1 && i % 100 == 0 {
                continue;
            }
            let color = if a < 100 {
                4
            } else {
                (masks[a] | masks[i]).trailing_ones() as usize
            };
            masks[a] |= 1 << color;
            masks[i] |= 1 << color;
            let arm = (p - world.bodies[a].position) * 0.5;
            let frame = JointFrame3d {
                local_anchor_a: arm,
                local_anchor_b: -arm,
                ..Default::default()
            };
            let mut joint = Joint::new([a, i], frame, JointKind::Spherical);
            joint.hertz = 0.;
            colors[color].push(joint);
        }
    }
    assert_eq!(
        colors.each_ref().map(Vec::len),
        [4950, 4949, 4900, 4802, 100]
    );
    world.joints.extend(colors.into_iter().flatten());
    for tick in 1..=180 {
        world.step().unwrap();
        if tick <= 120 {
            continue;
        }
        let mut sum = 0.;
        for joint in &world.joints {
            let sq = joint.gap(&world.bodies).unwrap().length_squared();
            assert!(sq <= 0.05 * 0.05);
            sum += sq;
        }
        assert!(sum <= 0.01 * 0.01 * world.joints.len() as f32);
    }
}

#[test]
fn b3_gear_effective_inertia() {
    for r in [0.5, 2.] {
        let mut v = [0.; 2];
        for _ in 0..240 {
            v[0] += 6. * H / 3.;
            project_mechanism(&mut v, [1. / 3., 1. / 2.], r, None, H);
        }
        let wa = 6. / (3. + 2. / (r * r));
        let err = max_f32(abs_f32(v[0] - wa), abs_f32(v[1] + wa / r));
        eprintln!("gear r={r} max velocity error {err} rad/s");
        assert!(err < 1e-5);
    }
}
#[test]
fn b3_rack_travel() {
    let r = 0.25;
    let mut v = [0., 18.];
    let mut q = Quat::IDENTITY;
    let (mut angle, mut travel) = (0., 0.);
    for _ in 0..480 {
        project_mechanism(&mut v, [0.5, 1.], -r, None, H);
        let next = (q * Quat::from_axis_angle(Vec3::Z, v[1] * H))
            .normalize()
            .canonical_hemisphere();
        angle += q.inv_mul(next).twist_angle(Vec3::Z);
        travel += v[0] * H;
        q = next;
    }
    let err = abs_f32(travel - r * angle);
    eprintln!("rack angle {angle} rad, travel error {err} m");
    assert!(angle > 25. && err < 1e-4);
}
#[test]
fn b3_atwood_and_free_fall() {
    // With L_a + r L_b fixed, choose downward travel of B as the
    // generalized coordinate. Its mass is m1, A moves by -r times it.
    let (m1, m2, g) = (5., 2., 9.81);
    for r in [1., 2.] {
        for slack in [false, true] {
            let mut v = [g * H; 2];
            let impulse = project_mechanism(
                &mut v,
                [1. / m2, 1. / m1],
                r,
                Some(if slack { 1. } else { 0. }),
                H,
            );
            let acc = if slack {
                g
            } else {
                g * (m1 - r * m2) / (m1 + r * r * m2)
            };
            let other = if slack { g } else { -r * acc };
            let err = max_f32(abs_f32(v[1] / H - acc), abs_f32(v[0] / H - other));
            eprintln!("Atwood r={r} slack={slack} max acceleration error {err} m/s^2");
            assert_eq!(impulse == 0., slack);
            assert!(err < 5e-6);
        }
    }
}
#[test]
fn b3_breakable_load() {
    let mut w = World::default();
    for m in [0., 2.] {
        w.bodies.push(BodySim3d::new(Vec3::ZERO, m, Vec3::splat(m)));
    }
    w.joints
        .push(Joint::new([0, 1], Default::default(), JointKind::Spherical));
    let mut broken = None;
    let mut err = 0.;
    for tick in 1..=605 {
        let g = if tick <= 600 {
            9.
        } else if tick == 601 {
            10.
        } else {
            11.
        };
        w.gravity = -Vec3::Y * g;
        w.step().unwrap();
        let load = w.joints[0].peak_force();
        err = max_f32(err, abs_f32(load - 2. * g));
        if load > 20. {
            broken = Some(tick);
            break;
        }
    }
    eprintln!("break tick {broken:?}, max load error {err} N");
    assert_eq!(broken, Some(602));
    assert!(err < 5e-6);
}
