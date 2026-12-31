//! Isolated allocator test including the world, control, terrain queries and rollback.

use std::sync::Arc;

use crate::COUNTER;
use baryx_3d::*;
use baryx_vehicle::*;

#[test]
fn warmed_articulated_car_prepare_step_and_rollback_do_not_allocate() {
    let _guard = crate::MEASURE.lock().unwrap();
    let mut world = World3d::new();
    world.reserve_rollback_capacity(8, 8, 16, 12).unwrap();
    let model = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(
            100_000.,
            Vec3::ZERO,
            Vec3::splat(1_000_000.),
        )),
        Transform3::IDENTITY,
    )
    .unwrap();
    let tree = world.create_articulation(model).unwrap();
    let link = world.articulation_link(tree, 0).unwrap();
    world
        .set_articulation_link_external_wrench(
            link,
            SpatialVec6 {
                linear: -world.gravity() * 100_000.,
                angular: Vec3::ZERO,
            },
        )
        .unwrap();
    let mut plank = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(4., 0.1, 15.)).unwrap(),
    ));
    plank.local_transform.p = -Vec3::Y * 0.1;
    world.attach_articulation_shape(link, plank).unwrap();
    let mut body = BodyDesc3d::dynamic_at(Vec3::Y * 0.65);
    body.enable_sleep = false;
    let chassis = world.create_body(body).unwrap();
    let mut hull = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(0.8, 0.2, 1.45)).unwrap(),
    ));
    hull.density = 650.;
    world.attach_shape(chassis, hull).unwrap();
    let wheels = [(-0.82, 1.25), (0.82, 1.25), (-0.82, -1.25), (0.82, -1.25)]
        .map(|(x, z)| WheelDesc3d::new(Vec3::new(x, 0., z)));
    let mut car =
        VehicleController3d::register(&mut world, 1, chassis, VehicleDesc3d::new(wheels.into()))
            .unwrap();
    let mut snapshot = World3dSnapshot::default();
    let mut advance = || {
        let dt = 1. / 60.;
        car.prepare_step(&mut world, dt, Default::default())
            .unwrap();
        world.capture_snapshot(&mut snapshot);
        world.restore_snapshot(&snapshot).unwrap();
        world.step(dt).unwrap();
        let wheel = car.wheel_state(&world, 0).unwrap();
        assert!(
            wheel.grounded && wheel.suspension_force > 0.,
            "tick={} wheel={wheel:?}",
            world.step_index()
        );
        assert_eq!(
            world.articulation_shape(wheel.shape_id.unwrap()).unwrap().0,
            link
        );
    };
    for _ in 0..32 {
        advance();
    }
    let before = COUNTER.counts();
    for _ in 0..60 {
        advance();
    }
    assert_eq!(COUNTER.counts(), before);
}

#[test]
fn warmed_vehicle_step_snapshot_and_restore_do_not_allocate() {
    let _guard = crate::MEASURE.lock().unwrap();
    warmed_motorcycle_and_tracks(4);
    warmed_motorcycle_and_tracks(16);
    warmed_dynamic_support();
    warmed_v04_features_do_not_allocate();
    for (mode, shoulder) in [
        (WheelProbeMode::Raycast, 0.),
        (WheelProbeMode::SphereCast, 0.),
        (WheelProbeMode::CylinderCast, 0.),
        (WheelProbeMode::CylinderCast, 0.04),
        (WheelProbeMode::MultiRayPatch, 0.),
    ] {
        let mut world = World3d::new();
        world.reserve_rollback_capacity(16, 8, 16, 12).unwrap();
        let ground = world
            .create_body(BodyDesc3d::static_at(Vec3::new(-8.0, 0.0, -8.0)))
            .unwrap();
        let terrain =
            HeightField3d::try_new(5, 5, Vec3::splat(4.0), vec![0.0; 25], None, None).unwrap();
        world
            .attach_shape(
                ground,
                ShapeDesc3d::new(Shape3d::HeightField(Arc::new(terrain))),
            )
            .unwrap();
        let mut body = BodyDesc3d::dynamic_at(Vec3::Y * 0.66);
        body.enable_sleep = false;
        let id = world.create_body(body).unwrap();
        let mut shape = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.8, 0.2, 1.45)).unwrap(),
        ));
        shape.density = 650.0;
        world.attach_shape(id, shape).unwrap();
        let wheels = [(-0.82, 1.25), (0.82, 1.25), (-0.82, -1.25), (0.82, -1.25)].map(|(x, z)| {
            let mut wheel = WheelDesc3d::new(Vec3::new(x, 0.0, z));
            wheel.probe = mode;
            wheel.shoulder_radius = shoulder;
            wheel.steer = z > 0.0;
            wheel
        });
        let mut desc = VehicleDesc3d::new(wheels.into());
        desc.differentials.push(DifferentialDesc {
            left: 2,
            right: 3,
            kind: DifferentialKind::Open,
            torque_share: 1.0,
        });
        let mut vehicle = VehicleController3d::register(&mut world, 1, id, desc).unwrap();
        let excluded: [BodyId; 12] = std::array::from_fn(|i| {
            world
                .create_body(BodyDesc3d::static_at(Vec3::X * (50. + i as f32)))
                .unwrap()
        });
        let mut unsorted_excluded = Vec::with_capacity(excluded.len() + 2);
        unsorted_excluded.extend(excluded.iter().rev().copied());
        unsorted_excluded.push(excluded[0]);
        unsorted_excluded.push(id);
        vehicle.set_excluded_bodies(&mut world, &excluded).unwrap();
        let mut ring = RollbackRing::<World3dSnapshot>::try_with_capacity(4).unwrap();
        let mut advance = || {
            vehicle.set_excluded_bodies(&mut world, &excluded).unwrap();
            vehicle
                .set_excluded_bodies(&mut world, &unsorted_excluded)
                .unwrap();
            vehicle
                .step(
                    &mut world,
                    1.0 / 60.0,
                    VehicleInput {
                        throttle: 0.45,
                        steer: 0.12,
                        ..Default::default()
                    },
                )
                .unwrap();
            let state = vehicle.capture_state(&world).unwrap();
            vehicle.restore_state(&mut world, &state).unwrap();
            let tick = world.step_index();
            world.capture_snapshot(ring.capture_slot_for_step(tick));
            world
                .restore_snapshot(ring.find_step(tick).unwrap())
                .unwrap();
            assert_eq!(
                vehicle.wheel_state(&world, 0).unwrap().contact_body,
                Some(ground)
            );
        };
        for _ in 0..32 {
            advance();
        }
        let before = COUNTER.counts();
        for _ in 0..100 {
            advance();
        }
        assert_eq!(COUNTER.counts(), before, "{mode:?}");
        assert!(world.body_transform(id).unwrap().p.z > 1.0, "{mode:?}");
    }
}

fn warmed_motorcycle_and_tracks(per_side: usize) {
    let mut w = World3d::new();
    w.reserve_rollback_capacity(8, 8, 16, 12).unwrap();
    let mut spawn = |body, half, mass| {
        let id = w.create_body(body).unwrap();
        let mut hull = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half).unwrap()));
        hull.density = mass / (8.0 * half.x * half.y * half.z);
        w.attach_shape(id, hull).unwrap();
        id
    };
    spawn(
        BodyDesc3d::static_at(-Vec3::Y * 0.5),
        Vec3::new(60.0, 0.5, 60.0),
        1000.0,
    );
    let bike = spawn(
        BodyDesc3d::dynamic_at(Vec3::new(-5.0, 0.71, 0.0)),
        Vec3::new(0.18, 0.32, 0.76),
        240.0,
    );
    let hull = spawn(
        BodyDesc3d::dynamic_at(Vec3::new(5.0, 0.69, 0.0)),
        Vec3::new(0.88, 0.22, 1.5),
        1600.0,
    );
    let mut b = MotorcycleController3d::register(&mut w, 1, bike, Default::default()).unwrap();
    let mut desc = TrackedVehicleDesc3d::new(per_side, 1.8, 2.6);
    desc.roadwheel.probe = WheelProbeMode::SphereCast;
    let mut t = TrackedVehicleController3d::register(&mut w, 2, hull, desc).unwrap();
    let mut snap = World3dSnapshot::default();
    let mut tick = || {
        b.prepare_step(
            &mut w,
            1.0 / 60.0,
            MotorcycleInput3d {
                throttle: 0.55,
                steer: 0.08,
                brake: 0.0,
            },
        )
        .unwrap();
        t.prepare_step(
            &mut w,
            1.0 / 60.0,
            TrackedVehicleInput3d::from_throttle_steer(0.6, 0.2),
        )
        .unwrap();
        w.step(1.0 / 60.0).unwrap();
        let bike = b.capture_state(&w).unwrap();
        let tank = t.capture_state(&w).unwrap();
        b.restore_state(&mut w, &bike).unwrap();
        t.restore_state(&mut w, &tank).unwrap();
        w.capture_snapshot(&mut snap);
        w.restore_snapshot(&snap).unwrap();
        assert!(b.telemetry(&w).unwrap().balance_active);
        assert_eq!(t.telemetry(&w).unwrap().right.grounded_wheels, per_side);
    };
    for _ in 0..32 {
        tick();
    }
    let before = COUNTER.counts();
    for _ in 0..64 {
        tick();
    }
    assert_eq!(COUNTER.counts(), before);

    #[derive(Default)]
    struct Sink {
        lines: usize,
        points: usize,
    }
    impl DebugDraw3d for Sink {
        fn line(&mut self, a: Vec3, b: Vec3, _: u32) {
            assert!(a.is_finite() && b.is_finite());
            self.lines += 1;
        }
        fn point(&mut self, p: Vec3, size: f32, _: u32) {
            assert!(p.is_finite() && size.is_finite());
            self.points += 1;
        }
    }
    let mut sink = Sink::default();
    let before_draw = COUNTER.counts();
    for _ in 0..16 {
        b.debug_draw_relative_to(&w, Vec3::ZERO, &mut sink);
        t.debug_draw_relative_to(&w, Vec3::ZERO, &mut sink);
    }
    assert_eq!(COUNTER.counts(), before_draw);
    assert!(sink.lines > 0 && sink.points > 0);
}

fn warmed_dynamic_support() {
    let mut w = World3d::new();
    w.reserve_rollback_capacity(8, 8, 16, 12).unwrap();
    let mut spawn = |body, half| {
        let id = w.create_body(body).unwrap();
        let mut hull = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half).unwrap()));
        hull.density = 600.;
        w.attach_shape(id, hull).unwrap();
        id
    };
    spawn(
        BodyDesc3d::static_at(-Vec3::Y * 0.5),
        Vec3::new(20., 0.5, 20.),
    );
    let plank = spawn(
        BodyDesc3d::dynamic_at(Vec3::Y * 0.1),
        Vec3::new(4., 0.1, 8.),
    );
    let mut body = BodyDesc3d::dynamic_at(Vec3::Y * 0.86);
    body.enable_sleep = false;
    let id = spawn(body, Vec3::new(0.8, 0.2, 1.4));
    let desc = VehicleDesc3d::new(
        [(-0.8, 1.), (0.8, 1.), (-0.8, -1.), (0.8, -1.)]
            .map(|(x, z)| WheelDesc3d::new(Vec3::new(x, 0., z)))
            .into(),
    );
    let mut c = VehicleController3d::register(&mut w, 3, id, desc).unwrap();
    let mut snap = World3dSnapshot::default();
    let mut run = || {
        c.step(&mut w, 1. / 60., Default::default()).unwrap();
        assert_eq!(c.wheel_state(&w, 0).unwrap().contact_body, Some(plank));
        w.capture_snapshot(&mut snap);
        w.restore_snapshot(&snap).unwrap();
    };
    for _ in 0..64 {
        run()
    }
    let before = COUNTER.counts();
    for _ in 0..64 {
        run()
    }
    assert_eq!(COUNTER.counts(), before);

    #[derive(Default)]
    struct CarSink {
        lines: usize,
        points: usize,
    }
    impl DebugDraw3d for CarSink {
        fn line(&mut self, a: Vec3, b: Vec3, _: u32) {
            assert!(a.is_finite() && b.is_finite());
            self.lines += 1;
        }
        fn point(&mut self, p: Vec3, size: f32, _: u32) {
            assert!(p.is_finite() && size.is_finite());
            self.points += 1;
        }
    }
    let mut car_sink = CarSink::default();
    let before_draw = COUNTER.counts();
    for _ in 0..16 {
        c.debug_draw_relative_to(&w, Vec3::ZERO, &mut car_sink);
    }
    assert_eq!(COUNTER.counts(), before_draw);
    assert!(car_sink.lines > 0 && car_sink.points > 0);
}

fn warmed_v04_features_do_not_allocate() {
    let mut w = World3d::new();
    w.reserve_rollback_capacity(12, 12, 32, 16).unwrap();
    let mut spawn = |body, half, mass| {
        let id = w.create_body(body).unwrap();
        let mut hull = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half).unwrap()));
        if mass > 0.0 {
            hull.density = mass / (8.0 * half.x * half.y * half.z);
        }
        w.attach_shape(id, hull).unwrap();
        id
    };
    spawn(
        BodyDesc3d::static_at(-Vec3::Y * 0.5),
        Vec3::new(120.0, 0.5, 120.0),
        0.0,
    );
    let mut body = BodyDesc3d::dynamic_at(Vec3::Y * 0.66);
    body.enable_sleep = false;
    body.linear_velocity = Vec3::Z * 6.0;
    let id = spawn(body, Vec3::new(0.8, 0.2, 1.45), 1200.0);
    let mut trailer_body = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.66, -3.8));
    trailer_body.enable_sleep = false;
    trailer_body.linear_velocity = Vec3::Z * 6.0;
    let trailer_id = spawn(trailer_body, Vec3::new(0.75, 0.2, 1.5), 600.0);
    let wheels = [(-0.82, 1.25), (0.82, 1.25), (-0.82, -1.25), (0.82, -1.25)]
        .into_iter()
        .enumerate()
        .map(|(i, (x, z))| {
            let mut wheel = WheelDesc3d::new(Vec3::new(x, 0.0, z));
            wheel.steer = i < 2;
            wheel.tire.load_sensitivity = 0.25;
            wheel.tire.reference_load = 3_000.0;
            wheel.tire.pneumatic_trail = 0.035;
            wheel
        })
        .collect();
    let mut desc = VehicleDesc3d::new(wheels);
    desc.differentials.push(DifferentialDesc {
        left: 2,
        right: 3,
        kind: DifferentialKind::Open,
        torque_share: 1.0,
    });
    desc.aero = AeroSettings {
        drag_coefficient: 0.35,
        downforce_coefficient: 1.2,
        frontal_area: 2.2,
        air_density: 1.225,
        pressure_center_local: Vec3::new(0.0, 0.0, -0.1),
    };
    desc.self_righting = SelfRightingSettings::with_torque(12_000.0);
    desc.rubble_mass_ratio_threshold = 10.0;
    desc.min_solver_substeps = 8;
    desc.max_wheel_impulse = Some(180.0);

    let mut car = VehicleController3d::register(&mut w, 7, id, desc).unwrap();
    car.set_friction_combiner(Some(Arc::new(|c: &WheelSurfaceContact| {
        (
            c.tire_longitudinal_friction * 0.9,
            c.tire_lateral_friction * 0.9,
        )
    })));
    car.set_tire_force_callback(Some(Arc::new(
        PacejkaTireParams::default().with_static_floor(0.1),
    )));

    let trailer_wheels = [(-0.8, -0.8), (0.8, -0.8)]
        .into_iter()
        .map(|(x, z)| WheelDesc3d::new(Vec3::new(x, 0.0, z)))
        .collect();
    let mut trailer =
        VehicleController3d::register(&mut w, 8, trailer_id, VehicleDesc3d::new(trailer_wheels))
            .unwrap();
    couple_trailer_controllers(
        &mut w,
        &mut car,
        &mut trailer,
        TrailerHitchDesc3d {
            tractor_anchor: Vec3::new(0.0, 0.0, -1.6),
            trailer_anchor: Vec3::new(0.0, 0.0, 2.2),
            ..TrailerHitchDesc3d::default()
        },
    )
    .unwrap();

    let mut assist = AbsTcsEscAssist::default();
    let mut snap = World3dSnapshot::default();
    let mut step_once = |tick: usize| {
        let cmd = VehicleInput {
            throttle: if tick % 20 < 12 { 0.7 } else { 0.0 },
            brake: if tick % 20 >= 12 { 0.8 } else { 0.0 },
            steer: 0.2,
            ..Default::default()
        };
        car.prepare_step_with_hooks(&mut w, 1.0 / 60.0, cmd, &mut assist)
            .unwrap();
        trailer
            .prepare_step(&mut w, 1.0 / 60.0, VehicleInput::default())
            .unwrap();
        w.step(1.0 / 60.0).unwrap();
        w.capture_snapshot(&mut snap);
        w.restore_snapshot(&snap).unwrap();
    };
    for tick in 0..40 {
        step_once(tick);
    }
    let before = COUNTER.counts();
    for tick in 40..120 {
        step_once(tick);
    }
    assert_eq!(COUNTER.counts(), before);

    // Also verify `step_with_stage_hooks` (which captures and recycles a reusable full
    // `Snapshot<P>` for atomic multi-vehicle rollback) allocates zero bytes in steady state.
    let mut stage_step = |tick: usize| {
        let cmd = VehicleInput {
            throttle: if tick % 20 < 12 { 0.7 } else { 0.0 },
            brake: if tick % 20 >= 12 { 0.8 } else { 0.0 },
            steer: 0.2,
            ..Default::default()
        };
        trailer
            .prepare_step(&mut w, 1.0 / 60.0, VehicleInput::default())
            .unwrap();
        car.step_with_stage_hooks(&mut w, 1.0 / 60.0, cmd, &mut assist)
            .unwrap();
    };
    for tick in 0..40 {
        stage_step(tick);
    }
    let before_stage = COUNTER.counts();
    for tick in 40..120 {
        stage_step(tick);
    }
    assert_eq!(COUNTER.counts(), before_stage);
}
