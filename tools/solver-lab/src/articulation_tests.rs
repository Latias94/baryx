use super::*;
const H: f32 = 1. / 240.;
const G: Vec3 = Vec3::new(0., -9.81, 0.);
fn at(p: Vec3) -> Transform3 {
    Transform3 {
        p,
        q: Quat::IDENTITY,
    }
}
fn body(mass: f32, com: Vec3) -> LinkBody {
    LinkBody {
        mass,
        com,
        inertia: Vec3::splat(0.2 * mass),
    }
}
fn hinge() -> ArticulationJoint {
    Revolute {
        axis: Vec3::Z,
        limits: None,
        drive: None,
    }
}
fn ball(drive: Option<Drive>) -> ArticulationJoint {
    Spherical {
        swing_limit: None,
        twist_limit: None,
        drive,
    }
}
fn angle(position: f32) -> JointState {
    JointState {
        position,
        ..JointState::default()
    }
}
fn fixed() -> ArticulationTree {
    ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap()
}

// Independent COM and spin sums from public point velocities. Never use
// the solver's spatial inertia, momentum correction or acceleration cache.
fn totals(
    tree: &ArticulationTree,
    first: usize,
    bodies: &[LinkBody],
    gravity: Vec3,
    floor: f32,
) -> (Vec3, Vec3, f64) {
    let (mut p, mut l, mut e) = (Vec3::ZERO, Vec3::ZERO, 0.);
    for (i, b) in bodies.iter().enumerate() {
        let id = first + i;
        let t = tree.link_world_pose(id).unwrap();
        let c = t.transform_point(b.com);
        let v = tree.link_velocity_at_point(id, c).unwrap();
        let omega = tree.link_velocity(id).unwrap().angular;
        let spin =
            t.q.rotate(SymMat3::from_diagonal(b.inertia).mul_vec3(t.q.inv_rotate(omega)));
        p += v * b.mass;
        l += spin + c.cross(v * b.mass);
        e += 0.5 * (b.mass * v.dot(v) + omega.dot(spin)) as f64
            - b.mass as f64 * gravity.dot(c - Vec3::Y * (floor * (i + 1) as f32)) as f64;
    }
    (p, l, e)
}
fn chain(n: usize, tip: f32, length: f32) -> (ArticulationTree, Vec<LinkBody>) {
    let mut tree = fixed();
    let mut bodies = Vec::new();
    let r = -Vec3::Y * length;
    for i in 0..n {
        let b = body(if i + 1 == n { tip } else { 1. }, r);
        let q = if i == 0 {
            0.55
        } else if i == 1 && n == 2 {
            0.18
        } else {
            0.
        };
        tree.add_link(
            i,
            at(if i == 0 { Vec3::ZERO } else { r }),
            b,
            hinge(),
            angle(q),
        )
        .unwrap();
        bodies.push(b);
    }
    (tree, bodies)
}
fn stretch(tree: &ArticulationTree, bodies: &[LinkBody]) -> f32 {
    let mut peak = 0.;
    let mut anchor = tree.link_world_pose(0).unwrap().p;
    for (i, b) in bodies.iter().enumerate() {
        let t = tree.link_world_pose(i + 1).unwrap();
        peak = max_f32(peak, (t.p - anchor).length());
        anchor = t.transform_point(b.com);
    }
    peak
}
#[test]
fn pendulum_energy_and_anchor_closure() {
    for n in [1, 2] {
        let length = 2.25;
        let (mut t, b) = chain(n, 1., length);
        let energy = |t: &ArticulationTree| totals(t, 1, &b, G, -length).2;
        let e0 = energy(&t);
        let mut peak = 0.;
        for _ in 0..600 {
            for _ in 0..4 {
                t.substep(H, G).unwrap();
                assert_eq!(stretch(&t, &b), 0.);
                peak = max_f64(peak, abs_f64(energy(&t) / e0 - 1.));
            }
        }
        println!(
            "pendulum {n} peak={peak:.9e} final={:.9e} stretch=0",
            energy(&t) / e0 - 1.
        );
        assert!(peak < 0.005);
    }
}
#[test]
fn payload_chain() {
    for mass in [1000., 10000.] {
        let (mut t, b) = chain(10, mass, 0.8);
        let energy = |t: &ArticulationTree| totals(t, 1, &b, G, -0.8).2;
        let e0 = energy(&t);
        let (mut gap, mut peak, mut speed) = (0., 0., 0.);
        let steps = t.subdivisions(H, G).unwrap();
        for _ in 0..2400 {
            t.substep(H, G).unwrap();
            gap = max_f32(gap, stretch(&t, &b));
            peak = max_f64(peak, abs_f64(energy(&t) / e0 - 1.));
            speed = max_f32(
                speed,
                t.link_velocity_at_point(
                    10,
                    t.link_world_pose(10).unwrap().transform_point(b[9].com),
                )
                .unwrap()
                .length(),
            );
        }
        println!(
            "payload {mass} subdivisions={steps} stretch={gap:e} peak_dE={peak:.9e} tip speed={speed}"
        );
        assert!(gap < 1e-6 && peak < 0.05 && (1.0..10.).contains(&speed));
    }
}
fn drive(target_pos: Vec3) -> Drive {
    Drive {
        stiffness: 50.,
        damping: 15.,
        target_pos,
        target_vel: Vec3::ZERO,
        max_force: 12.,
    }
}
fn creature() -> (ArticulationTree, [LinkBody; 4]) {
    let b = [
        body(3., Vec3::Y * 0.1),
        LinkBody {
            inertia: Vec3::new(0.3, 0.4, 0.5),
            ..body(1., Vec3::X * 0.45)
        },
        body(1., Vec3::Y * 0.4),
        body(0.7, -Vec3::X * 0.3),
    ];
    let mut t = ArticulationTree::new(Base::Floating(b[0]), at(Vec3::Y)).unwrap();
    let motor = Some(drive(Vec3::new(0.6, -0.45, 0.8)));
    t.add_link(0, at(Vec3::X), b[1], ball(motor), angle(0.))
        .unwrap();
    t.add_link(
        1,
        at(Vec3::X),
        b[2],
        Revolute {
            axis: Vec3::Y,
            limits: None,
            drive: motor,
        },
        angle(-0.3),
    )
    .unwrap();
    t.add_link(
        0,
        at(-Vec3::X),
        b[3],
        Prismatic {
            axis: Vec3::Z,
            limits: None,
            drive: motor,
        },
        angle(0.),
    )
    .unwrap();
    (t, b)
}
#[test]
fn floating_motor_momentum() {
    let (mut t, b) = creature();
    let (mut dp, mut dl, mut speed) = (0., 0., 0.);
    for _ in 0..2400 {
        t.substep(H, Vec3::ZERO).unwrap();
        let (p, l, _) = totals(&t, 0, &b, Vec3::ZERO, 0.);
        dp = max_f32(dp, p.length());
        dl = max_f32(dl, l.length());
        speed = max_f32(speed, t.link_velocity(0).unwrap().angular.length());
    }
    println!("floating peak |P|={dp:.9e} |L|={dl:.9e} root speed={speed}");
    assert!(dp < 1e-4 && dl < 1e-4 && speed > 0.1);
    assert!(
        (t.joint_state(1)
            .unwrap()
            .orientation
            .inv_mul(exp(Vec3::new(0.6, -0.45, 0.8)).unwrap()))
        .w > 0.9999
    );
}

fn contact_error(t: &mut ArticulationTree, link: usize, p: Vec3, n: Vec3, j: f32) -> f32 {
    let v = t.link_velocity_at_point(link, p).unwrap();
    let k = t.link_impulse_response(link, p, n).unwrap();
    assert!(k > 0.);
    assert_eq!(v, t.link_velocity_at_point(link, p).unwrap());
    t.apply_external_impulse(link, p, n * j, Vec3::ZERO)
        .unwrap();
    let delta = t.link_velocity_at_point(link, p).unwrap() - v;
    abs_f32(delta.dot(n) / (j * k) - 1.)
}
#[test]
fn analytical_point_mass_and_branched_impulses() {
    let mut t =
        ArticulationTree::new(Base::Floating(body(2., Vec3::ZERO)), at(Vec3::ZERO)).unwrap();
    t.add_link(0, at(Vec3::X), body(1., Vec3::X * 0.5), hinge(), angle(0.))
        .unwrap();
    // Independent planar reduction in (hinge speed, absolute tip spin).
    // Parent's apparent mass at the hinge is 1 / (1/2 + 1/0.4).
    let a = 1. + 1. / 3.;
    let b = 0.5;
    let c = 0.2 + b * b;
    let r = 0.9;
    let k = (c - 2. * r * b + r * r * a) / (a * c - b * b);
    let point = Vec3::X * (1. + r);
    let measured = t.link_impulse_response(1, point, Vec3::Y).unwrap();
    assert!(abs_f32(measured / k - 1.) < 1e-6);
    let mut peak = contact_error(&mut t, 1, point, Vec3::Y, 2.4);
    let (mut t, bodies) = creature();
    for _ in 0..50 {
        t.substep(H, G).unwrap();
    }
    let before = t.link_velocity(3).unwrap();
    for link in [2, 3, 1, 0] {
        let p = t
            .link_world_pose(link)
            .unwrap()
            .transform_point(Vec3::new(0.1, 0.2, -0.3));
        let n = Vec3::new(-2., 5., 3.).normalize_or_zero();
        peak = max_f32(peak, contact_error(&mut t, link, p, n, -1.75));
        if link == 2 {
            assert!((before.linear - t.link_velocity(3).unwrap().linear).length() > 0.01);
        }
    }
    let (p0, l0, _) = totals(&t, 0, &bodies, Vec3::ZERO, 0.);
    let torque = Vec3::new(0.45, -0.7, 0.9);
    t.apply_external_impulse(2, Vec3::ZERO, Vec3::ZERO, torque)
        .unwrap();
    let (p, l, _) = totals(&t, 0, &bodies, Vec3::ZERO, 0.);
    assert!((p - p0).length() < 1e-5 && (l - l0 - torque).length() < 1e-5);
    println!("analytical k={k} measured={measured} peak relative dv={peak:.9e}");
    assert!(peak < 1e-4);
}
#[test]
fn floor_landing() {
    // Three point contacts on a horizontal articulated chain. Kick gravity
    // at the COMs, drift to the floor and solve the three coupled normals.
    let bodies = [
        body(2., Vec3::ZERO),
        body(1., Vec3::X * 0.5),
        body(1., Vec3::X * 0.5),
    ];
    let mut t = ArticulationTree::new(Base::Floating(bodies[0]), at(Vec3::Y * 2.)).unwrap();
    for (i, b) in bodies.iter().enumerate().skip(1) {
        t.add_link(i - 1, at(Vec3::X * 0.5), *b, hinge(), angle(0.))
            .unwrap();
    }
    let e0 = totals(&t, 0, &bodies, G, 0.).2;
    let mut peak = 0.;
    let mut min_height = 2.;
    let mut impact = 0.;
    let mut hits = 0;
    for _ in 0..480 {
        let points: [Vec3; 3] =
            array::from_fn(|i| t.link_world_pose(i).unwrap().transform_point(bodies[i].com));
        for (i, p) in points.into_iter().enumerate() {
            t.apply_external_impulse(i, p, G * (H * bodies[i].mass), Vec3::ZERO)
                .unwrap();
        }

        // Drift to first impact, then solve inelastic unilateral rows at the
        // common time of impact. Keep a small contact skin at rest.
        let mut toi = H;
        for (i, p) in points.iter().enumerate() {
            let vn = t.link_velocity_at_point(i, *p).unwrap().y;
            if vn < 0. {
                toi = min_f32(toi, max_zero_f32(p.y) / -vn);
            }
        }
        if toi > 0. {
            t.substep(toi, Vec3::ZERO).unwrap();
        }
        if toi == H {
            continue;
        }
        let points: [Vec3; 3] =
            array::from_fn(|i| t.link_world_pose(i).unwrap().transform_point(bodies[i].com));
        let incoming = totals(&t, 0, &bodies, G, 0.).2;
        let mut lambda = [0.; 3];
        for _ in 0..10 {
            for (i, p) in points.into_iter().enumerate() {
                let vn = t.link_velocity_at_point(i, p).unwrap().y;
                if p.y > 1e-5 {
                    continue;
                }
                let target = 0.;
                if vn < target || lambda[i] > 0. {
                    let k = t.link_impulse_response(i, p, Vec3::Y).unwrap();
                    let next = max_zero_f32(lambda[i] + (target - vn) / k);
                    let j = next - lambda[i];
                    lambda[i] = next;
                    if j == 0. {
                        continue;
                    }
                    t.apply_external_impulse(i, p, Vec3::Y * j, Vec3::ZERO)
                        .unwrap();
                    let dv = t.link_velocity_at_point(i, p).unwrap().y - vn;
                    // Include every nonzero correction, even late iterations.
                    let error = abs_f32(dv / (j * k) - 1.);
                    assert!(error < 1e-4, "dv={dv} impulse={j} inverse mass={k}");
                    peak = max_f32(peak, error);
                    impact = max_f32(impact, -vn);
                    hits += 1;
                }
            }
        }
        let outgoing = totals(&t, 0, &bodies, G, 0.).2;
        assert!(outgoing <= incoming + 1e-6);
        t.substep(H - toi, Vec3::ZERO).unwrap();
        for (i, b) in bodies.iter().enumerate() {
            min_height = min_f32(
                min_height,
                t.link_world_pose(i).unwrap().transform_point(b.com).y,
            );
        }
    }
    let energy = totals(&t, 0, &bodies, G, 0.).2;
    let kinetic = totals(&t, 0, &bodies, Vec3::ZERO, 0.).2;
    println!(
        "floor E_in={e0} E_out={energy} KE={kinetic} min_height={min_height} peak relative dv={peak:.9e} impact={impact} hits={hits}"
    );
    assert!(impact > 5. && peak < 1e-4 && min_height > -1e-4 && energy <= e0 && kinetic < 1e-4);
}

#[test]
fn scalar_pd_limits_and_impulse_cap() {
    for slider in [true, false] {
        for target in [0.35, 1., -1.] {
            let drive = Some(drive(Vec3::X * target));
            let limits = Some((-0.5, 0.5));
            let joint = if slider {
                Prismatic {
                    axis: Vec3::Z,
                    limits,
                    drive,
                }
            } else {
                Revolute {
                    axis: Vec3::X,
                    limits,
                    drive,
                }
            };
            let mut t = fixed();
            t.add_link(0, at(Vec3::ZERO), body(1., Vec3::ZERO), joint, angle(0.))
                .unwrap();
            let goal = clamp_f32(target, -0.5, 0.5);
            let mut prev = angle(0.);
            for step in 0..1200 {
                t.substep(H, Vec3::ZERO).unwrap();
                let q = t.joint_state(1).unwrap();
                let inertia = if slider { 1. } else { 0.2 };
                if step == 0 {
                    assert!(abs_f32(abs_f32(q.velocity.x) * inertia - 12. * H) < 1e-6);
                }
                assert!(
                    abs_f32(q.position) <= 0.5
                        && (q.position - prev.position) * goal >= 0.
                        && (goal - q.position) * goal >= -1e-6
                );
                prev = q;
            }
            println!(
                "slider={slider} target={target} error={} speed={}",
                abs_f32(prev.position - goal),
                prev.velocity.x
            );
            assert!(abs_f32(prev.position - goal) < 1e-5 && abs_f32(prev.velocity.x) < 1e-5);
        }
    }
}
#[test]
fn quaternion_turns_and_swing_twist_limits() {
    for sign in [-1., 1.] {
        let axis = Vec3::new(1., 2., 3.).normalize_or_zero();
        let mut t = fixed();
        let q = JointState {
            velocity: axis * (sign * 4.),
            ..angle(0.)
        };
        t.add_link(0, at(Vec3::ZERO), body(1., Vec3::ZERO), ball(None), q)
            .unwrap();
        let mut turns = 0;
        let mut prev = Quat::IDENTITY;
        for i in 1..=1200 {
            t.substep(H, Vec3::ZERO).unwrap();
            let s = t.joint_state(1).unwrap();
            let expected = Quat::from_axis_angle(axis, i as f32 * H * sign * 4.);
            assert!(s.orientation.w >= 0. && abs_f32(s.orientation.dot(expected)) > 0.99999);
            assert!((s.velocity - q.velocity).length() < 1e-5);
            if s.orientation.dot(prev) < 0. {
                turns += 1;
            }
            prev = s.orientation;
        }
        assert_eq!(turns, 3);
        let mut t = fixed();
        let joint = Spherical {
            swing_limit: Some(0.45),
            twist_limit: Some((-0.3, 0.3)),
            drive: Some(drive(Vec3::new(sign, 0.8, 0.2))),
        };
        t.add_link(0, at(Vec3::ZERO), body(1., Vec3::ZERO), joint, angle(0.))
            .unwrap();
        for _ in 0..480 {
            t.substep(H, Vec3::ZERO).unwrap();
            let q = t.joint_state(1).unwrap().orientation;
            assert!(
                abs_f32(q.twist_angle(Vec3::X)) <= 0.30001 && acos(q.rotate(Vec3::X).x) <= 0.45001
            );
        }
        let q = t.joint_state(1).unwrap().orientation;
        assert!(q.twist_angle(Vec3::X) * sign > 0.299 && acos(q.rotate(Vec3::X).x) > 0.449);
    }
}
fn trace(n: usize) -> (Vec<u32>, [usize; 3]) {
    let (mut t, _) = chain(n, 1., 0.4);
    let mut bits = Vec::new();
    let mut counts = [0; 3];
    for _ in 0..24 {
        KERNELS.set(0);
        t.substep(H, G).unwrap();
        counts[0] += KERNELS.replace(0);
        let p = t.link_world_pose(n).unwrap().transform_point(Vec3::X * 0.3);
        let k = t.link_impulse_response(n, p, Vec3::Y).unwrap();
        counts[1] += KERNELS.replace(0);
        t.apply_external_impulse(n, p, Vec3::Y * 0.01, Vec3::ZERO)
            .unwrap();
        counts[2] += KERNELS.replace(0);
        bits.push(k.to_bits());
        for s in &t.states {
            let p = s.world.p;
            let q = s.world.q;
            let v = s.v;
            bits.extend(
                [
                    s.joint.position,
                    s.joint.velocity.x,
                    p.x,
                    p.y,
                    p.z,
                    q.x,
                    q.y,
                    q.z,
                    q.w,
                    v.angular.x,
                    v.angular.y,
                    v.angular.z,
                    v.linear.x,
                    v.linear.y,
                    v.linear.z,
                ]
                .map(f32::to_bits),
            );
        }
    }
    (bits, counts.map(|v| v / 24))
}
#[test]
fn repeat_bits_and_linear_kernel_counts() {
    let mut prev = [0; 3];
    for n in [8, 16, 32, 64] {
        let (bits, counts) = trace(n);
        assert_eq!((bits, counts), trace(n));
        println!("N={n} six-lane dot/axpy counts [dynamics,probe,apply]={counts:?}");
        for (a, b) in counts.into_iter().zip(prev) {
            assert!(a > 0 && (b == 0 || (a * 10 >= b * 18 && a * 10 <= b * 21)));
        }
        prev = counts;
    }
}
#[test]
fn plucker_duality_rank_and_invalid_inputs() {
    let x = SpatialMat6::motion_map(Transform3 {
        p: Vec3::new(0.2, 0.4, -1.),
        q: Quat::from_axis_angle(Vec3::Y, 1.2),
    })
    .unwrap();
    let v = SpatialVec6 {
        angular: Vec3::X,
        linear: Vec3::Y,
    };
    let f = SpatialVec6 {
        angular: Vec3::Z,
        linear: -Vec3::Y,
    };
    let m = x.motion(v).unwrap();
    assert!(
        abs_f64(dot(m.wide(), f.wide()) - dot(v.wide(), x.force_to_parent(f).unwrap().wide()))
            < 1e-6
    );
    assert!(
        abs_f64(
            dot(v.cross_motion(m).unwrap().wide(), f.wide())
                + dot(m.wide(), v.cross_force(f).unwrap().wide())
        ) < 1e-6
    );
    let mut d = SpatialMat6::default();
    for (i, row) in d.0.iter_mut().enumerate() {
        row[i] = if i < 3 { 1e-10 } else { 1e10 };
    }
    let inverse = d.inverse(6).unwrap();
    let y = inverse.mul(d.mul([1.; 6]));
    assert!(y.iter().all(|v| abs_f64(*v - 1.) < 1e-12));
    d.0[1] = d.0[0];
    assert!(d.inverse(3).is_err());
    let mut t = fixed();
    let b = body(1., Vec3::ZERO);
    assert_eq!(
        t.add_link(1, at(Vec3::ZERO), b, Fixed, angle(0.)),
        Err(PhysicsError::InvalidHandle)
    );
    assert!(
        t.add_link(0, at(Vec3::ZERO), body(0., Vec3::ZERO), Fixed, angle(0.))
            .is_err()
    );
    assert!(
        t.add_link(
            0,
            at(Vec3::ZERO),
            b,
            Revolute {
                axis: Vec3::ZERO,
                limits: None,
                drive: None
            },
            angle(0.)
        )
        .is_err()
    );
    assert!(
        t.add_link(
            0,
            at(Vec3::ZERO),
            b,
            Prismatic {
                axis: Vec3::X,
                limits: Some((1., -1.)),
                drive: None
            },
            angle(0.)
        )
        .is_err()
    );
    assert!(
        t.add_link(
            0,
            at(Vec3::ZERO),
            b,
            ball(Some(drive(Vec3::splat(f32::NAN)))),
            angle(0.)
        )
        .is_err()
    );
    assert!(t.substep(0., G).is_err());
    assert!(t.substep(H, Vec3::splat(f32::INFINITY)).is_err());
    assert!(t.link_impulse_response(0, Vec3::ZERO, Vec3::ZERO).is_err());
    assert!(
        t.apply_external_impulse(usize::MAX, Vec3::ZERO, G, G)
            .is_err()
    );
    t.add_link(0, at(Vec3::ZERO), b, hinge(), angle(-0.))
        .unwrap();
    t.add_link(1, at(Vec3::X), b, Fixed, angle(0.)).unwrap();
    assert_eq!(t.joint_state(1).unwrap().position.to_bits(), 0);
    assert!(
        t.apply_external_impulse(2, Vec3::X, Vec3::splat(f32::NAN), G)
            .is_err()
    );
    t.set_external_wrench(
        2,
        SpatialVec6 {
            angular: Vec3::ZERO,
            linear: Vec3::Y,
        },
    )
    .unwrap();
    t.substep(H, Vec3::ZERO).unwrap();
    assert!(abs_f32(t.joint_state(1).unwrap().velocity.x - H / 1.4) < 1e-7);
}

#[test]
fn double_pendulum_matches_lagrange_equations_in_motion() {
    // Solve in absolute angles independently of the relative-coordinate ABA.
    let (a, b, wa, wb) = (0.7, -0.5, 1.3, -0.8);
    let (sin, cos) = sin_cos(a - b);
    let m11 = 2.2;
    let m22 = 1.2;
    let f1 = 2. * G.y * sin_cos(a).0 - sin * wb * wb;
    let f2 = G.y * sin_cos(b).0 + sin * wa * wa;
    let det = m11 * m22 - cos * cos;
    let aa = (m22 * f1 - cos * f2) / det;
    let ab = (m11 * f2 - cos * f1) / det;
    let mut t = fixed();
    for (i, (q, w)) in [(a, wa), (b - a, wb - wa)].into_iter().enumerate() {
        let initial = JointState {
            velocity: Vec3::X * w,
            ..angle(q)
        };
        t.add_link(
            i,
            at(-Vec3::Y * i as f32),
            body(1., -Vec3::Y),
            hinge(),
            initial,
        )
        .unwrap();
    }
    t.substep(H, G).unwrap();
    for (i, expected) in [(1, wa + H * aa), (2, wb + H * ab)] {
        let measured = t.link_velocity(i).unwrap().angular.z;
        assert!(
            abs_f32(measured - expected) < 1e-6,
            "{measured} vs {expected}"
        );
    }
}

// Two collinear sliders. M = [[5,3],[3,3]], J1 = [1,0], J2 = [1,1].
fn sliders(limit: Option<(f32, f32)>) -> ArticulationTree {
    let mut t = fixed();
    for (parent, mass, limits) in [(0, 2., limit), (1, 3., None)] {
        t.add_link(
            parent,
            at(Vec3::ZERO),
            body(mass, Vec3::ZERO),
            Prismatic {
                axis: Vec3::X,
                limits,
                drive: None,
            },
            angle(0.),
        )
        .unwrap();
    }
    t
}
fn slider_load(i: usize, f: f32) -> (usize, Vec3, Vec3, Vec3) {
    (i, Vec3::ZERO, Vec3::X * f, Vec3::ZERO)
}
fn column(t: &mut ArticulationTree, i: usize) -> [f64; 2] {
    t.project_loads(&[slider_load(i, 1.)]).unwrap();
    [t.work[1].qdd[0], t.work[2].qdd[0]]
}
#[test]
fn prepared_columns_and_paired_superposition() {
    let mut t = sliders(None);
    let a = column(&mut t, 1);
    let b = column(&mut t, 2);
    for (i, w, k) in [(1, a, 0.5), (2, b, 1. / 3.)] {
        let v = [w[0], w[0] + w[1]];
        assert!((v[i - 1] - k).abs() < 1e-12 && v[2 - i].abs() < 1e-12);
        assert_eq!(
            k as f32,
            t.link_impulse_response(i, Vec3::ZERO, Vec3::X).unwrap()
        );
    }
    t.project_loads(&[slider_load(1, 1.), slider_load(2, -1.)])
        .unwrap();
    for i in 0..2 {
        assert!((t.work[i + 1].qdd[0] - (a[i] - b[i])).abs() < 1e-12);
    }
    assert!((-t.work[2].qdd[0] - 5. / 6.).abs() < 1e-12);
    let (mut branch, _) = creature();
    let loads = [
        (1, Vec3::X, Vec3::Y, Vec3::Z),
        (2, -Vec3::Y, -Vec3::Y, -Vec3::Z),
        (1, Vec3::Z, Vec3::X, Vec3::ZERO),
    ];
    branch.project_loads(&loads).unwrap();
    let grouped: Vec<_> = branch.work.iter().map(|w| w.qdd).collect();
    let mut sum = vec![ZERO; grouped.len()];
    for load in loads {
        branch.project_loads(&[load]).unwrap();
        for (v, w) in sum.iter_mut().zip(&branch.work) {
            add_scaled(v, w.qdd, 1.);
        }
    }
    for (x, y) in grouped.iter().flatten().zip(sum.iter().flatten()) {
        assert!((x - y).abs() < 1e-11);
    }
}
#[test]
fn slider_stop_requires_fresh_active_set() {
    // Compare cached unconstrained linear response against active-set stop-aware
    // response before contact with the stop, pushing into the stop, and releasing
    // away from the stop.
    let mut t = sliders(Some((-1., 0.)));
    let free_col = column(&mut t, 1);
    let stop_aware_col = |t: &mut ArticulationTree, speed: f32, impulse: f64| -> [f64; 2] {
        t.states[1].joint.velocity.x = speed;
        let mut trial = column(t, 1);
        for v in &mut trial {
            *v *= impulse;
        }
        let at_upper = t.states[1].joint.position >= -1e-6;
        if at_upper && (speed as f64 + trial[0]) > 0.0 {
            let saved = t.links[1];
            t.links[1].n = 0;
            t.links[1].st = SpatialMat6::default();
            let mut locked = column(t, 1);
            for v in &mut locked {
                *v *= impulse;
            }
            t.links[1] = saved;
            locked
        } else {
            trial
        }
    };
    // 1. Interior pose (q = -0.5): unconstrained linear column matches stop-aware response.
    t.states[1].joint.position = -0.5;
    assert_eq!(stop_aware_col(&mut t, 0.0, 1.0)[0], free_col[0]);
    // 2. At upper stop (q = 0.0) pushed outward (+1): reusing free_col would violate stop!
    t.states[1].joint.position = 0.0;
    assert!(free_col[0] > 0.4);
    assert_eq!(stop_aware_col(&mut t, 0.0, 1.0)[0], 0.0);
    // 3. At upper stop (q = 0.0) pulling inward (-1) or with inward velocity (-1): stop releases.
    assert_eq!(stop_aware_col(&mut t, -1.0, 1.0)[0], 0.5);
    assert_eq!(stop_aware_col(&mut t, 0.0, -1.0)[0], -0.5);
}

#[test]
fn two_hands_against_ground_and_motors() {
    // Independent prismatic hands close on a unit-mass bar. With the
    // floor active, v_bar = 0 gives two independent analytical solutions.
    let mut x = [-0.0001_f64, -0.00015];
    let mut v = [0_f64; 2];
    let mut lambda = [0_f64; 2];
    let mut last_h = 0.;
    for tick in 0..120 {
        let h = if tick % 2 == 0 { 1. / 240. } else { 1. / 120. };
        let (k, c) = (40000., 400.);
        let gamma = 1. / (h * (c + h * k));
        let bias = x.map(|d| d * k / (c + h * k));
        let inv = [0.5, 1. / 3.];
        let mut bar = -9.81 * h;
        let mut normal = 0_f64;
        let mut exact = [0.; 2];
        let target = [-0.1, -0.15];
        let motor_gamma = 1. / (30. * h);
        let mut motor = [0.; 2];
        for i in 0..2 {
            // Eliminate the velocity motor analytically using
            // motor = (target - v_final) / motor_gamma.
            let a = inv[i] / motor_gamma;
            exact[i] = -(v[i] + a * target[i] + (1. + a) * bias[i]) / (inv[i] + (1. + a) * gamma);
            lambda[i] *= if last_h > 0. { h / last_h } else { 0. };
            if tick >= 80 {
                assert!((lambda[i] - exact[i]).abs() < 1e-9);
            }
            v[i] += inv[i] * lambda[i];
            bar -= lambda[i];
        }
        for _ in 0..160 {
            let next = if normal > bar { normal - bar } else { 0. };
            bar += next - normal;
            normal = next;
            for i in 0..2 {
                let dm = (target[i] - v[i] - motor_gamma * motor[i]) / (inv[i] + motor_gamma);
                v[i] += inv[i] * dm;
                motor[i] += dm;
                let dl = -(v[i] - bar + bias[i] + gamma * lambda[i]) / (inv[i] + 1. + gamma);
                lambda[i] += dl;
                v[i] += inv[i] * dl;
                bar -= dl;
            }
        }
        assert!(normal > 0. && bar.abs() < 1e-10);
        for i in 0..2 {
            assert!((lambda[i] - exact[i]).abs() < 1e-10);
            x[i] += h * (v[i] - bar);
        }
        last_h = h;
    }
    for (d, force) in x.into_iter().zip([3., 4.5]) {
        assert!((40000. * d + force).abs() < 1e-8);
    }

    // Paired impulses at separated anchors transfer a pure couple to the base.
    let b = [body(2., Vec3::ZERO), body(1., Vec3::ZERO)];
    let mut tree = ArticulationTree::new(Base::Floating(b[0]), at(Vec3::ZERO)).unwrap();
    tree.add_link(0, at(Vec3::X), b[1], hinge(), angle(0.))
        .unwrap();
    tree.project_loads(&[
        (0, -Vec3::X, Vec3::Y, Vec3::ZERO),
        (1, Vec3::X, -Vec3::Y, Vec3::ZERO),
    ])
    .unwrap();
    tree.integrate(1., false).unwrap();
    core::mem::swap(&mut tree.states, &mut tree.next);
    let (p, l, _) = totals(&tree, 0, &b, Vec3::ZERO, 0.);
    assert!(p.length() < 1e-6 && (l + Vec3::Z * 2.).length() < 1e-6);
}
