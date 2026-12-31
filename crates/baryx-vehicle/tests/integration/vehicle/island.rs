use super::*;

fn ferry(w: &mut World3d) -> (BodyId, VehicleController3d) {
    floor(w);
    let deck = box_body(
        w,
        BodyDesc3d::dynamic_at(Vec3::Y * 0.1),
        Vec3::new(3., 0.1, 5.),
        40.,
    );
    let id = box_body(
        w,
        BodyDesc3d::dynamic_at(Vec3::Y * (RIDE + 0.2)),
        Vec3::new(0.8, 0.2, 1.45),
        MASS,
    );
    (
        deck,
        VehicleController3d::register(w, 1, id, settings(MODES[0])).unwrap(),
    )
}
#[test]
fn light_ferry_settles_sleeps_wakes_and_loses_only_transient_support() {
    for throttle in [false, true] {
        let mut w = world();
        let (deck, mut car) = ferry(&mut w);
        advance(&mut w, &mut car, 240, Default::default());
        let y = position(&w, &car).y - w.body_transform(deck).unwrap().p.y;
        near(y, RIDE + 0.1, 0.01);
        for id in [car.chassis(), deck] {
            assert_eq!(
                w.is_body_awake(id),
                Some(false),
                "{id:?} {:?} {:?}",
                w.body_velocity(id),
                car.wheel_state(&w, 0)
            );
        }
        if !throttle {
            w.apply_impulse(deck, Vec3::Z * 40.).unwrap();
        }
        advance(
            &mut w,
            &mut car,
            1,
            VehicleInput {
                throttle: if throttle { 1. } else { 0. },
                ..Default::default()
            },
        );
        for id in [car.chassis(), deck] {
            assert_eq!(w.is_body_awake(id), Some(true));
        }
        if throttle {
            advance(
                &mut w,
                &mut car,
                20,
                VehicleInput {
                    throttle: 1.,
                    ..Default::default()
                },
            );
            assert!(velocity(&w, &car).z > 0.);
        }
        w.destroy_body(deck).unwrap();
        advance(&mut w, &mut car, 120, Default::default());
        assert_ne!(car.wheel_state(&w, 0).unwrap().contact_body, Some(deck));
        near(position(&w, &car).y, RIDE, 0.01);
    }
}
#[test]
fn two_supports_disable_destroy_reuse_and_exclusions() {
    let mut w = world();
    let mut plank = |x| {
        let mut body = BodyDesc3d::dynamic_at(Vec3::new(x, -0.1, 0.));
        body.gravity_scale = 0.;
        box_body(&mut w, body, Vec3::new(0.65, 0.1, 3.), 5000.)
    };
    let l = plank(-0.82);
    let r = plank(0.82);
    let mut car = car(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y * RIDE),
        settings(MODES[0]),
    );
    advance(&mut w, &mut car, 1, Default::default());
    assert_eq!(car.wheel_state(&w, 0).unwrap().contact_body, Some(l));
    w.set_body_enabled(l, false).unwrap();
    advance(&mut w, &mut car, 1, Default::default());
    assert!(!car.wheel_state(&w, 0).unwrap().grounded);
    assert_eq!(car.wheel_state(&w, 1).unwrap().contact_body, Some(r));
    w.destroy_body(l).unwrap();
    let new = box_body(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::new(-0.82, -0.1, 0.)),
        Vec3::new(0.65, 0.1, 3.),
        5000.,
    );
    car.set_excluded_bodies(&mut w, &[l, r]).unwrap();
    advance(&mut w, &mut car, 1, Default::default());
    assert_eq!(car.wheel_state(&w, 0).unwrap().contact_body, Some(new));
    assert!(!car.wheel_state(&w, 1).unwrap().grounded);
}
#[test]
fn prepared_deep_compression_binary_snapshot_and_reconciliation() {
    let build = || {
        let mut w = world();
        floor(&mut w);
        let car = car(
            &mut w,
            BodyDesc3d::dynamic_at(Vec3::Y * 0.7),
            VehicleDesc3d::new(vec![WheelDesc3d::new(-Vec3::Y * 0.8)]),
        );
        let mut registry = CustomConstraintRegistry3d::new();
        car.register_codec(&mut registry).unwrap();
        (w, car, registry)
    };
    let (mut w, mut car, reg) = build();
    car.prepare_step(&mut w, DT, Default::default()).unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state_with_registry(&mut bytes, &reg)
        .unwrap();
    assert!(bytes.starts_with(b"BARYXWLD"));
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut b = World3d::new();
    let mut reg = CustomConstraintRegistry3d::new();
    reg.register(VehicleCodec3d::<Vec3>::default()).unwrap();
    b.decode_binary_state_with_registry(&bytes, &reg).unwrap();
    let id = b.constraint_handle(car.constraint_id().raw()).unwrap();
    let mut peer = VehicleController3d::rebind(&b, id, Default::default()).unwrap();
    let mut again = Vec::new();
    b.encode_binary_state_with_registry(&mut again, &reg)
        .unwrap();
    assert_eq!(bytes, again);
    peer.prepare_step(&mut b, DT, Default::default()).unwrap();
    b.step(DT).unwrap();
    for _ in 0..2 {
        w.restore_snapshot(&snap).unwrap();
        w.step(DT).unwrap();
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal),
            b.state_digest(DigestMode::ExactInternal)
        );
    }
    let s = car.wheel_state(&w, 0).unwrap();
    assert_eq!(peer.wheel_state(&b, 0).unwrap(), s);
    assert!(s.compression > 0.4);
    let pose = w.body_transform(car.chassis()).unwrap();
    let (v, a) = w.body_velocity(car.chassis()).unwrap();
    car.reconcile_state(
        &mut w,
        pose,
        v,
        a,
        &[WheelCorrection3d {
            compression: s.compression,
            angular_velocity: s.angular_velocity,
            spin_angle: s.spin_angle,
        }],
        Default::default(),
    )
    .unwrap();
    assert_eq!(car.wheel_state(&w, 0).unwrap().compression, s.compression);
}
#[test]
fn crosses_asphalt_ice_and_zero_grip_without_cached_traction() {
    let mut w = world();
    let mut road = |z, mu| {
        let ground = w
            .create_body(BodyDesc3d::static_at(Vec3::new(0., -0.5, z)))
            .unwrap();
        let mut s = box_shape(Vec3::new(8., 0.5, 4.), 0.);
        s.friction = mu;
        w.attach_shape(ground, s).unwrap()
    };
    let ids = [road(-4., 1.), road(4., 0.05), road(12., 0.)];
    let mut body = BodyDesc3d::dynamic_at(Vec3::new(0., RIDE, -5.));
    body.linear_velocity = Vec3::Z * 5.;
    let mut car = car(&mut w, body, settings(MODES[0]));
    let mut slip = [0.0f32; 3];
    let mut seen = [false; 3];
    for _ in 0..180 {
        car.step(
            &mut w,
            DT,
            VehicleInput {
                throttle: 0.8,
                ..Default::default()
            },
        )
        .unwrap();
        let s = car.wheel_state(&w, 2).unwrap();
        let i = ids.iter().position(|&x| Some(x) == s.shape_id).unwrap();
        seen[i] = true;
        near(
            s.friction,
            [1., foundation::math::sqrt_f32(0.05), 0.][i],
            1e-6,
        );
        assert!(s.longitudinal_force.abs() <= s.friction * s.suspension_force + 0.001);
        slip[i] = s.longitudinal_slip;
        if i == 2 {
            assert_eq!((s.longitudinal_force, s.lateral_force), (0., 0.));
            break;
        }
    }
    assert!(
        seen.iter().all(|x| *x) && slip[1] > slip[0] + 0.1,
        "{slip:?}"
    );
}
#[test]
fn climbing_idlers_share_belt_speed_and_reconcile() {
    let mut w = world();
    floor(&mut w);
    let hull = box_body(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y * 0.69),
        Vec3::new(0.88, 0.22, 1.5),
        1600.,
    );
    let mut desc = TrackedVehicleDesc3d::default();
    for (i, x) in [(0, -0.9), (4, 0.9)] {
        let mut d = desc.roadwheel;
        d.mount = Vec3::new(x, 0.15, 1.6);
        d.radius = 0.24;
        desc.wheels[i] = Some(d);
    }
    let mut t = TrackedVehicleController3d::register(&mut w, 1, hull, desc).unwrap();
    for _ in 0..30 {
        t.step(
            &mut w,
            DT,
            TrackedVehicleInput3d::from_throttle_steer(0.6, 0.),
        )
        .unwrap();
    }
    let s = t.telemetry(&w).unwrap();
    assert!(s.left.belt_velocity > 0.);
    assert_eq!(s.left.belt_velocity, s.right.belt_velocity);
    near(
        s.left.front.angular_velocity * 0.24,
        s.left.belt_velocity,
        1e-5,
    );
    near(
        s.left.rear.angular_velocity * 0.35,
        s.left.belt_velocity,
        1e-5,
    );
    let mut samples = std::array::from_fn::<_, 8, _>(|i| {
        let wheel = t.wheel_state(&w, i).unwrap();
        WheelCorrection3d {
            angular_velocity: wheel.angular_velocity,
            compression: wheel.compression,
            spin_angle: wheel.spin_angle,
        }
    });
    let pose = w.body_transform(hull).unwrap();
    let (v, a) = w.body_velocity(hull).unwrap();
    t.reconcile_state(&mut w, pose, v, a, &samples, Default::default())
        .unwrap();
    samples[0].angular_velocity = samples[1].angular_velocity;
    assert!(
        t.reconcile_state(&mut w, pose, v, a, &samples, Default::default())
            .is_err()
    );
}
#[test]
fn braked_tracks_hold_eighteen_degree_cross_slope() {
    let mut w = world();
    let q = Quat::from_axis_angle(Vec3::Z, std::f32::consts::PI / 10.);
    let mut ground = BodyDesc3d::static_at(q.rotate(-Vec3::Y * 0.5));
    ground.rotation = q;
    box_body(&mut w, ground, Vec3::new(40., 0.5, 40.), 0.);
    let mut body = BodyDesc3d::dynamic_at(q.rotate(Vec3::Y * 0.69));
    body.rotation = q;
    body.enable_sleep = false;
    let id = box_body(&mut w, body, Vec3::new(0.88, 0.22, 1.5), 1600.);
    let mut t = TrackedVehicleController3d::register(&mut w, 1, id, Default::default()).unwrap();
    let mut start = 0.;
    for i in 0..300 {
        t.step(
            &mut w,
            DT,
            TrackedVehicleInput3d {
                left_brake: 1.,
                right_brake: 1.,
                ..Default::default()
            },
        )
        .unwrap();
        let x = w.body_transform(id).unwrap().p.dot(q.rotate(Vec3::X));
        if i == 119 {
            start = x;
        }
        if i >= 120 {
            near(x, start, 1e-3);
        }
    }
}
#[test]
fn straight_cylinder_tread_is_centered_on_pitched_ramp() {
    let mut w = world();
    let q = Quat::from_axis_angle(Vec3::X, -std::f32::consts::PI / 12.);
    let mut slope = BodyDesc3d::static_at(q.rotate(-Vec3::Y * 0.5));
    slope.rotation = q;
    box_body(&mut w, slope, Vec3::new(20., 0.5, 20.), 0.);
    let mut d = WheelDesc3d::new(Vec3::ZERO);
    d.probe = WheelProbeMode::CylinderCast;
    d.width = 0.4;
    let mut desc = VehicleDesc3d::new(vec![d]);
    desc.differentials.push(DifferentialDesc::single(0, 1.));
    let mut body = BodyDesc3d::dynamic_at(Vec3::Y * 0.69);
    body.locked_axes = LockedAxes3d::LOCK_ANG_X;
    body.linear_velocity = q.rotate(Vec3::Z * 4.);
    let id = box_body(&mut w, body, Vec3::splat(0.2), 300.);
    let mut car = VehicleController3d::register(&mut w, 1, id, desc).unwrap();
    for _ in 0..45 {
        car.step(
            &mut w,
            DT,
            VehicleInput {
                throttle: 0.4,
                ..Default::default()
            },
        )
        .unwrap();
        let s = car.wheel_state(&w, 0).unwrap();
        assert!(s.grounded && s.contact_point.x.abs() < 1e-4, "{s:?}");
        assert!(w.body_transform(id).unwrap().q.rotate(Vec3::X).y.abs() < 1e-4);
    }
    assert!(position(&w, &car).z > 2.);
}
#[test]
fn effective_spring_and_steering_geometry_ignore_vertical_walls() {
    let mut w = world();
    box_body(
        &mut w,
        BodyDesc3d::static_at(-Vec3::X * 1.6),
        Vec3::new(0.5, 4., 4.),
        0.,
    );
    let mut d = WheelDesc3d::new(Vec3::ZERO);
    d.steer = true;
    d.mount = -Vec3::X * 0.6;
    d.suspension_direction = -Vec3::X;
    d.steering_axis = Vec3::Z;
    d.force_point = Some(Vec3::ZERO);
    d.suspension.spring = SpringSettings::EffectiveFrequency {
        frequency_hz: 2.,
        damping_ratio: 0.9,
    };
    let mut desc = VehicleDesc3d::new(vec![d]);
    desc.gravity_override = Some(Vec3::Z * 3.);
    desc.max_pitch_roll_angle = Some(0.2);
    let mut body = BodyDesc3d::dynamic_at(Vec3::ZERO);
    body.rotation = Quat::from_axis_angle(Vec3::X, 0.1);
    let mut car = car(&mut w, body, desc);
    car.step(
        &mut w,
        DT,
        VehicleInput {
            steer: 0.4,
            ..Default::default()
        },
    )
    .unwrap();
    let s = car.wheel_state(&w, 0).unwrap();
    assert!(!s.grounded && s.steer_angle > 0.);
    near(velocity(&w, &car).z, 3. * DT, 1e-5);
    near(velocity(&w, &car).y, 0., 1e-5);
}
#[test]
fn locked_diff_and_manual_clutch_respect_reconciled_spin() {
    let mut w = world();
    let mut d = settings(MODES[0]);
    d.differentials[0].kind = DifferentialKind::Locked;
    d.transmission.mode = TransmissionMode::Manual;
    let mut c = car(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 3.), d);
    let pose = w.body_transform(c.chassis()).unwrap();
    let mut samples = [WheelCorrection3d::default(); 4];
    samples[2].angular_velocity = -120.;
    assert!(
        c.reconcile_state(
            &mut w,
            pose,
            Vec3::ZERO,
            Vec3::ZERO,
            &samples,
            Default::default()
        )
        .is_err()
    );
    samples[3] = samples[2];
    c.reconcile_state(
        &mut w,
        pose,
        Vec3::ZERO,
        Vec3::ZERO,
        &samples,
        Default::default(),
    )
    .unwrap();
    let drive = VehicleInput {
        throttle: 1.,
        ..Default::default()
    };
    c.set_clutch(&mut w, 1.).unwrap();
    c.step(&mut w, DT, drive).unwrap();
    near(
        c.wheel_state(&w, 2).unwrap().angular_velocity,
        -120. / (1. + 0.1 * DT),
        1e-5,
    );
    c.set_clutch(&mut w, 0.).unwrap();
    c.step(&mut w, DT, drive).unwrap();
    assert!(c.wheel_state(&w, 2).unwrap().angular_velocity > -115.);
    let engine = c.drivetrain_state(&w).unwrap();
    assert_eq!(engine.gear, Gear::Forward(1));
    assert!((850.0..=6500.).contains(&engine.engine_rpm));
}

#[test]
fn prepared_support_removed_before_island_build_has_no_phantom_load() {
    for destroy in [false, true] {
        let mut w = world();
        let (deck, mut car) = ferry(&mut w);
        car.prepare_step(&mut w, DT, Default::default()).unwrap();
        if destroy {
            w.destroy_body(deck).unwrap()
        } else {
            w.set_body_enabled(deck, false).unwrap()
        }
        w.step(DT).unwrap();
        near(velocity(&w, &car).y, -G * DT, 1e-5);
        for i in 0..4 {
            assert!(!car.wheel_state(&w, i).unwrap().grounded)
        }
    }
}

#[test]
fn cross_shaft_projects_unequal_inertias_without_adding_energy() {
    for (l, r, brake) in [
        (1., 0.5, 0.),
        (0., 0., 0.),
        (1., -1., 0.),
        (1., 0., 0.),
        (0., 0., 1.),
    ] {
        let mut w = World3d::try_with_config(Vec3::ZERO, Default::default()).unwrap();
        let id = box_body(&mut w, BodyDesc3d::dynamic_at(Vec3::ZERO), Vec3::ONE, 1000.);
        let mut d = TrackedVehicleDesc3d::new(2, 2., 2.);
        d.drive_torque = 0.;
        d.roadwheel.angular_damping = 0.;
        d.roadwheel.radius = 0.5;
        d.roadwheel.inertia = 1.;
        for i in [2, 3] {
            let mut heavy = d.roadwheel;
            heavy.inertia = 3.;
            d.wheels[i] = Some(heavy);
        }
        let mut t = TrackedVehicleController3d::register(&mut w, 2, id, d).unwrap();
        let pose = w.body_transform(id).unwrap();
        let samples = [8., 8., 4., 4.].map(|angular_velocity| WheelCorrection3d {
            angular_velocity,
            ..Default::default()
        });
        t.reconcile_state(
            &mut w,
            pose,
            Vec3::ZERO,
            Vec3::ZERO,
            &samples,
            Default::default(),
        )
        .unwrap();
        let input = TrackedVehicleInput3d {
            left_drive: l,
            right_drive: r,
            right_brake: brake,
            ..Default::default()
        };
        let mut energy = 4. * 4. + 3. * 2. * 2.;
        for _ in 0..8 {
            t.step(&mut w, DT, input).unwrap();
            let v = t.telemetry(&w).unwrap();
            let (a, b) = (v.left.belt_velocity, v.right.belt_velocity);
            let next = f64::from(a) * f64::from(a) + 3. * f64::from(b) * f64::from(b);
            assert!(next <= energy, "{next} > {energy}");
            energy = next;
            if brake > 0. {
                assert_eq!((a, b), (4., 0.));
            } else if (l == 0.) != (r == 0.) {
                assert_eq!((a, b), (4., 2.));
            } else if l == 0. {
                assert_eq!((a, b), (2.5, 2.5));
            } else {
                let speed = (l * 4. + 3. * r * 2.) / (l * l + 3. * r * r);
                near(a, l * speed, 1e-5);
                near(b, r * speed, 1e-5);
            }
        }
    }
}

#[test]
fn grip_hooks_are_ordered_transactional_and_apply_to_the_solver() {
    let mut w = world();
    floor(&mut w);
    let mut c = car(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y * RIDE),
        settings(MODES[0]),
    );
    let before = w.state_digest(DigestMode::ExactInternal);
    assert!(
        c.step_with_hooks(
            &mut w,
            DT,
            Default::default(),
            |_| {},
            |_, g| g[0][1] = -1.,
            |_| panic!()
        )
        .is_err()
    );
    assert_eq!(before, w.state_digest(DigestMode::ExactInternal));
    let mut done = false;
    c.step_with_hooks(
        &mut w,
        DT,
        Default::default(),
        |cmd| cmd.throttle = 1.,
        |ws, g| {
            assert!(ws[2].grounded && ws[2].angular_velocity > 0.);
            g.fill([0., 1.]);
        },
        |ws| {
            done = true;
            assert_eq!(ws[2].longitudinal_force, 0.);
            assert!(ws[2].longitudinal_slip > 0.);
        },
    )
    .unwrap();
    assert!(done);
    near(velocity(&w, &c).z, 0., 1e-6);
}

#[test]
fn center_bias_favors_supported_axle_and_signed_drive_switches_ranges() {
    let run = |bias| {
        let mut w = world();
        floor(&mut w);
        let mut d = settings(MODES[0]);
        d.center_bias_ratio = bias;
        d.transmission.auto_reverse = true;
        for wheel in &mut d.wheels[..2] {
            wheel.mount.y = 1.;
        }
        d.differentials.push(DifferentialDesc {
            left: 0,
            right: 1,
            kind: DifferentialKind::Open,
            torque_share: 1.,
        });
        let mut c = car(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * RIDE), d);
        c.step(&mut w, DT, Default::default()).unwrap();
        let cmd = VehicleInput {
            throttle: 1.,
            ..Default::default()
        };
        c.prepare_step(&mut w, DT, cmd).unwrap();
        let a = c.wheel_state(&w, 0).unwrap();
        let b = c.wheel_state(&w, 2).unwrap();
        assert!(!a.grounded && b.grounded);
        w.step(DT).unwrap();
        c.step(
            &mut w,
            DT,
            VehicleInput {
                throttle: -1.,
                ..cmd
            },
        )
        .unwrap();
        assert_eq!(c.drivetrain_state(&w).unwrap().gear, Gear::Reverse);
        c.step(&mut w, DT, cmd).unwrap();
        assert_eq!(c.drivetrain_state(&w).unwrap().gear, Gear::Forward(1));
        (a.angular_velocity, b.angular_velocity)
    };
    let even = run(1.);
    let biased = run(4.);
    assert!(
        biased.0 < even.0 && biased.1 > even.1,
        "{even:?} {biased:?}"
    );
}

#[test]
fn braking_when_dynamic_support_disappears_round_trips_through_both_snapshots() {
    for destroy in [false, true] {
        let mut w = world();
        let (deck, mut car) = ferry(&mut w);
        let pose = w.body_transform(car.chassis()).unwrap();
        let wheels = [WheelCorrection3d {
            angular_velocity: 50.,
            ..Default::default()
        }; 4];
        car.reconcile_state(
            &mut w,
            pose,
            Vec3::ZERO,
            Vec3::ZERO,
            &wheels,
            Default::default(),
        )
        .unwrap();
        car.prepare_step(
            &mut w,
            DT,
            VehicleInput {
                brake: 0.3,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(car.wheel_state(&w, 0).unwrap().contact_body, Some(deck));
        if destroy {
            w.destroy_body(deck).unwrap();
        } else {
            w.set_body_enabled(deck, false).unwrap();
        }
        w.step(DT).unwrap();
        let sample = car.wheel_state(&w, 0).unwrap();
        assert!(!sample.grounded && (0.0..49.0).contains(&sample.angular_velocity));
        let mut snap = World3dSnapshot::default();
        w.capture_snapshot(&mut snap);
        let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
        car.step(&mut w, DT, Default::default()).unwrap();
        w.restore_snapshot(&snap).unwrap();
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), digest);
        let mut registry = CustomConstraintRegistry3d::new();
        registry
            .register(VehicleCodec3d::<Vec3>::default())
            .unwrap();
        let mut bytes = Vec::new();
        w.encode_binary_state_with_registry(&mut bytes, &registry)
            .unwrap();
        let mut peer = World3d::new();
        peer.decode_binary_state_with_registry(&bytes, &registry)
            .unwrap();
        assert_eq!(
            peer.state_digest(DigestMode::ExactInternal).unwrap(),
            digest
        );
    }
}

#[test]
fn translating_dynamic_ferry_wakes_sleeping_chassis_during_prepare() {
    let mut w = world();
    let (deck, mut car) = ferry(&mut w);
    // Establish the same four witnesses before the deck starts operating.
    // A pre-existing dynamic island would wake both bodies on velocity edit.
    w.set_body_type(deck, BodyType::Static).unwrap();
    car.step(&mut w, DT, Default::default()).unwrap();
    w.set_body_sleeping(car.chassis(), true).unwrap();
    w.set_body_type(deck, BodyType::Dynamic).unwrap();
    w.set_body_velocity(deck, Vec3::X * 2., Vec3::ZERO).unwrap();
    assert_eq!(w.is_body_awake(deck), Some(true));
    assert_eq!(w.is_body_awake(car.chassis()), Some(false));
    car.prepare_step(&mut w, DT, Default::default()).unwrap();
    assert_eq!(w.is_body_awake(car.chassis()), Some(true));
    assert_eq!(car.wheel_state(&w, 0).unwrap().contact_body, Some(deck));
    w.step(DT).unwrap();
    assert!(velocity(&w, &car).x > 0.);
}

#[test]
fn parked_post_step_impulse_refreshes_suspension_and_wakes_ferry() {
    struct Kick;
    impl VehicleStepHooks for Kick {
        fn post_step(&mut self, ctx: &mut VehicleHookContext<'_>) {
            ctx.add_chassis_impulse(Vec3::X * MASS);
        }
    }
    let mut w = world();
    let (deck, mut c) = ferry(&mut w);
    advance(&mut w, &mut c, 240, Default::default());
    let old = c.wheel_state(&w, 0).unwrap();
    for id in [deck, c.chassis()] {
        assert_eq!(w.is_body_awake(id), Some(false));
    }
    // Parked frames now refresh every tick. Move the chassis so a stale witness
    // would be observable even when both bodies settled at an identical pose.
    let pose = w.body_transform(c.chassis()).unwrap();
    let shift = 0.25;
    w.set_body_transform(c.chassis(), pose.p + Vec3::X * shift, pose.q)
        .unwrap();
    for id in [deck, c.chassis()] {
        w.set_body_sleeping(id, true).unwrap();
        assert_eq!(w.is_body_awake(id), Some(false));
    }
    c.step_with_stage_hooks(&mut w, DT, Default::default(), &mut Kick)
        .unwrap();
    assert!(velocity(&w, &c).x > 0.99);
    for id in [deck, c.chassis()] {
        assert_eq!(w.is_body_awake(id), Some(true));
    }
    let fresh = c.wheel_state(&w, 0).unwrap();
    assert_eq!(fresh.contact_body, Some(deck));
    near(fresh.contact_point.x, old.contact_point.x + shift, 1e-5);
}

#[test]
fn parked_reconcile_and_rebase_preserve_sleep() {
    for rebase in [true, false] {
        let mut w = world();
        let (_, mut c) = ferry(&mut w);
        advance(&mut w, &mut c, 240, Default::default());
        let id = c.chassis();
        assert_eq!(w.is_body_awake(id), Some(false));
        if rebase {
            w.shift_origin(Vec3::X).unwrap();
            c.shift_origin(&mut w, Vec3::X).unwrap();
        } else {
            let pose = w.body_transform(id).unwrap();
            let (v, a) = w.body_velocity(id).unwrap();
            let samples = [0, 1, 2, 3].map(|i| {
                let x = c.wheel_state(&w, i).unwrap();
                WheelCorrection3d {
                    compression: x.compression,
                    spin_angle: x.spin_angle,
                    angular_velocity: x.angular_velocity,
                }
            });
            c.reconcile_state(&mut w, pose, v, a, &samples, Default::default())
                .unwrap();
        }
        assert_eq!(w.is_body_awake(id), Some(false), "rebase={rebase}");
    }
}

#[test]
fn wheel_mesh_matches_pose_on_first_sleep_tick() {
    let mut w = world();
    let (_, mut c) = ferry(&mut w);
    for _ in 0..240 {
        c.step(&mut w, DT, Default::default()).unwrap();
        if w.is_body_awake(c.chassis()) == Some(false) {
            for i in 0..4 {
                assert_eq!(
                    c.wheel_state(&w, i).unwrap().world_wheel_transform,
                    c.wheel_transform(&w, i).unwrap()
                );
            }
            return;
        }
    }
    panic!("vehicle never slept");
}

#[test]
fn locked_axle_mud_drag_is_symmetric_and_additive() {
    let run = |mud: [bool; 2]| {
        let mut w = world();
        for (x, drag) in [-1., 1.].into_iter().zip(mud) {
            let road = w
                .create_body(BodyDesc3d::static_at(Vec3::new(x, -0.5, 0.)))
                .unwrap();
            let mut shape = box_shape(Vec3::new(1., 0.5, 5.), 0.);
            shape.material_id = u16::from(drag);
            shape.friction = 0.;
            w.attach_shape(road, shape).unwrap();
        }
        let mut desc = settings(MODES[0]);
        desc.differentials[0].kind = DifferentialKind::Locked;
        desc.engine.clutch_strength = 0.;
        desc.surface_table = Some(Arc::new(
            VehicleSurfaceTable3d::new(
                vec![VehicleSurface3d {
                    material_id: 1,
                    rolling_resistance: 0.1,
                    viscous_drag: 20.,
                    ..Default::default()
                }],
                Default::default(),
            )
            .unwrap(),
        ));
        let mut c = car(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * RIDE), desc);
        let pose = w.body_transform(c.chassis()).unwrap();
        let samples = [WheelCorrection3d {
            angular_velocity: 30.,
            spin_angle: 0.,
            compression: 0.,
        }; 4];
        c.reconcile_state(
            &mut w,
            pose,
            Vec3::ZERO,
            Vec3::ZERO,
            &samples,
            Default::default(),
        )
        .unwrap();
        c.step(&mut w, DT, Default::default()).unwrap();
        let speed = c.wheel_state(&w, 2).unwrap().angular_velocity;
        assert_eq!(speed, c.wheel_state(&w, 3).unwrap().angular_velocity);
        speed
    };
    let clean = run([false, false]);
    let left = run([true, false]);
    assert!(left < clean);
    assert_eq!(left, run([false, true]));
    assert!((2. * left - clean - run([true, true])).abs() < 1e-4);
}

#[derive(Clone)]
struct PlankSpeedProbe {
    bodies: [BodyId; 1],
    link: ArticulationLinkId,
    velocity: f32,
    substeps: [f32; 4],
}

impl UserConstraint for PlankSpeedProbe {
    fn bodies(&self) -> &[BodyId] {
        &self.bodies
    }

    fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        if let Some(sample) = self.substeps.get_mut(ctx.substep as usize) {
            *sample = self.velocity;
        }
    }
}

impl UserConstraint3d for PlankSpeedProbe {
    fn articulation_support_links(&self, out: &mut Vec<ArticulationLinkId>) {
        out.push(self.link);
    }

    fn link_jacobian(&self, _: usize, _: ArticulationLinkId) -> (Vec3, Vec3) {
        (Vec3::Y, Vec3::ZERO)
    }

    fn jacobian(&self, _: usize, _: BodyId) -> (Vec3, Vec3) {
        (Vec3::ZERO, Vec3::ZERO)
    }

    fn row_velocity(&mut self, _: usize, velocity: f32) {
        self.velocity = velocity;
    }

    fn encode_deterministic(
        &self,
        hash: &mut baryx_3d::foundation::hash::CanonicalHasher,
    ) -> Result<(), PhysicsError> {
        hash.push_u64(self.link.articulation().raw());
        hash.push_u64(self.link.link_index() as u64);
        hash.push_f32(self.velocity)?;
        for speed in self.substeps {
            hash.push_f32(speed)?;
        }
        Ok(())
    }
}

#[test]
fn articulated_bridge_supports_all_wheel_probes_and_replays_exactly() {
    for mode in MODES {
        let mut w = world();
        w.set_gravity(Vec3::ZERO).unwrap();
        let tree = ArticulationTree::new(
            Base::Floating(LinkBody::from_diagonal(
                5000.,
                Vec3::ZERO,
                Vec3::splat(8000.),
            )),
            Transform3::IDENTITY,
        )
        .unwrap();
        let id = w.create_articulation(tree).unwrap();
        let link = w.articulation_link(id, 0).unwrap();
        let mut road = box_shape(Vec3::new(4., 0.1, 5.), 0.);
        road.material_id = 4;
        road.user_data = 9999;
        w.attach_articulation_shape(link, road).unwrap();
        if mode == WheelProbeMode::Raycast {
            // A nearly vertical fixture intersects the ray but cannot support the wheel.
            let curb = w
                .create_body(BodyDesc3d::static_at(Vec3::new(-0.82, 0.38, 1.25)))
                .unwrap();
            let mut side = box_shape(Vec3::new(0.15, 0.005, 0.1), 0.);
            side.local_transform.q = Quat::from_axis_angle(Vec3::Z, 1.47);
            w.attach_shape(curb, side).unwrap();
        }
        let mut b = BodyDesc3d::dynamic_at(Vec3::Y * (RIDE + 0.1));
        b.linear_velocity = Vec3::Z * 4.;
        let mut c = car(&mut w, b, settings(mode));
        let probe = w
            .register_user_constraint(PlankSpeedProbe {
                bodies: [c.chassis()],
                link,
                velocity: 0.,
                substeps: [0.; 4],
            })
            .unwrap();
        let mut snapshot = World3dSnapshot::default();
        w.capture_snapshot(&mut snapshot);
        let run = |w: &mut World3d, c: &mut VehicleController3d| {
            c.step(w, DT, Default::default()).unwrap();
            let wheel = c.wheel_state(w, 0).unwrap();
            assert!(wheel.grounded && wheel.suspension_force > 0., "{mode:?}");
            assert_eq!(wheel.material_id, 4);
            assert_eq!(
                w.articulation_shape(wheel.shape_id.unwrap()).unwrap().0,
                link
            );
            let v = w.articulation_link_velocity(link).unwrap().linear;
            let speeds = w
                .user_constraint::<PlankSpeedProbe>(probe)
                .unwrap()
                .substeps;
            assert!(
                speeds[0] < 0. && speeds.windows(2).all(|pair| pair[1] < pair[0]),
                "{mode:?} {speeds:?}"
            );
            assert!(
                v.y < 0. && v.z > 0. && velocity(w, c).y > 0.,
                "{mode:?} {v:?}"
            );
            w.state_digest(DigestMode::ExactInternal).unwrap()
        };
        let expected = run(&mut w, &mut c);
        w.restore_snapshot(&snapshot).unwrap();
        assert_eq!(expected, run(&mut w, &mut c));
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn prepared_link_witness_survives_f64_binary_import() {
    let origin = DVec3::new(50_000.111, -50_000.225, 50_000.321);
    for mode in MODES.into_iter().chain([WheelProbeMode::MultiRayPatch]) {
        let mut w = World3dF64::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        let tree = ArticulationTree::new(
            Base::Floating(LinkBody::from_diagonal(
                5000.,
                Vec3::ZERO,
                Vec3::splat(8000.),
            )),
            Transform3::IDENTITY,
        )
        .unwrap();
        let id = w.create_articulation_at(tree.clone(), origin).unwrap();
        let link = w.articulation_link(id, 0).unwrap();
        w.attach_articulation_shape(link, box_shape(Vec3::new(4., 0.125, 5.), 0.))
            .unwrap();
        let mut saved = tree;
        w.save_articulation_state(id, &mut saved).unwrap();
        w.restore_articulation_state(id, &saved, true, 1.).unwrap();
        let mut c = car(
            &mut w,
            BodyDesc3d::dynamic_at(origin.offset(Vec3::Y * (RIDE + 0.125))),
            settings(mode),
        );
        assert_eq!(w.is_articulation_sleeping(id), Some(true));
        c.prepare_step(&mut w, DT, Default::default()).unwrap();
        assert_eq!(w.is_articulation_sleeping(id), Some(false));
        let wheel = c.wheel_state(&w, 0).unwrap();
        assert!(
            (wheel.contact_point.y - origin.y - 0.125).abs() < 3e-7,
            "{mode:?}"
        );
        assert_eq!(
            w.articulation_link_velocity(link).unwrap().linear,
            Vec3::ZERO
        );
        let mut registry = CustomConstraintRegistry3d::new();
        c.register_codec(&mut registry).unwrap();
        let mut bytes = Vec::new();
        w.encode_binary_state_with_registry(&mut bytes, &registry)
            .unwrap();
        let mut peer = World3dF64::new();
        peer.decode_binary_state_with_registry(&bytes, &registry)
            .unwrap();
        let mut roundtrip = Vec::new();
        peer.encode_binary_state_with_registry(&mut roundtrip, &registry)
            .unwrap();
        assert_eq!(bytes, roundtrip);
        let peer_id = peer.constraint_handle(c.constraint_id().raw()).unwrap();
        let mut peer_car = VehicleController3d::rebind(&peer, peer_id, Default::default()).unwrap();
        peer_car
            .prepare_step(&mut peer, DT, Default::default())
            .unwrap();
        w.step(DT).unwrap();
        peer.step(DT).unwrap();
        assert!(w.articulation_link_velocity(link).unwrap().linear.y < 0.);
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            peer.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }
}

#[cfg(feature = "std")]
#[test]
fn car_drives_onto_articulated_plank_with_repeatable_reaction() {
    let run = |mode, workers| {
        let mut w = World3d::try_with_config(
            -Vec3::Y * G,
            SolverConfig {
                simd_mode: mode,
                substeps: 4,
                ..Default::default()
            },
        )
        .unwrap();
        box_body(
            &mut w,
            BodyDesc3d::static_at(Vec3::new(0., -0.5, -10.)),
            Vec3::new(4., 0.5, 5.),
            0.,
        );
        let link = bridge(&mut w, 60_000., Vec3::new(0.1, -0.05, 0.2));
        let mut chassis = BodyDesc3d::dynamic_at(Vec3::new(0., RIDE, -6.5));
        chassis.linear_velocity = Vec3::Z * 5.;
        let mut car = car(&mut w, chassis, settings(WheelProbeMode::Raycast));
        let scheduler = ScopedThreadScheduler::new(workers);
        let mut snapshot = World3dSnapshot::default();
        w.capture_snapshot(&mut snapshot);
        let trace = |w: &mut World3d, car: &mut VehicleController3d| {
            let mut previous = Vec3::ZERO;
            let mut landed = false;
            let mut all_supported = false;
            let mut reacted = false;
            let digests = (0..52).map(|_| {
                car.step_with_scheduler(w, DT, VehicleInput { throttle: 0.2, ..Default::default() }, &scheduler).unwrap();
                let on_plank = |i| car.wheel_state(w, i).unwrap().shape_id
                    .and_then(|id| w.resolve_query_target(id))
                    .is_some_and(|target| matches!(target, ResolvedQueryTarget3d::ArticulationLink { link: support, .. } if support == link));
                landed |= on_plank(0) && on_plank(1);
                all_supported |= (0..4).all(on_plank);
                let velocity = w.articulation_link_velocity(link).unwrap().linear;
                let reaction = velocity - previous;
                reacted |= landed && reaction.y < -0.0001;
                assert!(reaction.y.abs() < 0.05 && reaction.z.abs() < 0.05, "{reaction:?}");
                previous = velocity;
                w.state_digest(DigestMode::ExactInternal).unwrap()
            }).collect::<Vec<_>>();
            assert!(landed && all_supported && reacted);
            digests
        };
        let expected = trace(&mut w, &mut car);
        w.restore_snapshot(&snapshot).unwrap();
        assert_eq!(expected, trace(&mut w, &mut car));
        expected
    };
    let scalar = run(SimdMode::Scalar4, 1);
    for workers in 1..=16 {
        assert_eq!(run(SimdMode::Scalar4, workers), scalar);
        assert_eq!(run(SimdMode::Wide4, workers), scalar);
        #[cfg(target_arch = "x86_64")]
        assert_eq!(run(SimdMode::Avx2, workers), scalar);
    }
}
