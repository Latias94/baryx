use super::*;

#[cfg(feature = "std")]
#[test]
fn single_block_wheel_and_track_counts_match_all_workers_and_backends() {
    let run = |n: usize, tracked: bool, simd_mode, workers| {
        let mut w = World3d::try_with_config(
            -Vec3::Y * G,
            SolverConfig {
                simd_mode,
                ..Default::default()
            },
        )
        .unwrap();
        floor(&mut w);
        let scheduler = ScopedThreadScheduler::new(workers);
        let body = BodyDesc3d::dynamic_at(Vec3::Y * RIDE);
        let mut trace = Vec::new();
        let id = if tracked {
            let chassis = box_body(&mut w, body, Vec3::new(0.8, 0.2, 1.5), MASS);
            let mut t = TrackedVehicleController3d::register(
                &mut w,
                1,
                chassis,
                TrackedVehicleDesc3d::new(n / 2, 1.8, 2.6),
            )
            .unwrap();
            for tick in 0..3 {
                t.step_with_scheduler(
                    &mut w,
                    DT,
                    TrackedVehicleInput3d::from_throttle_steer(0.7, 0.2),
                    &scheduler,
                )
                .unwrap();
                if tick == 0 {
                    assert!(t.wheel_state(&w, n - 1).unwrap().grounded);
                }
                trace.push(w.state_digest(DigestMode::ExactInternal).unwrap());
            }
            t.constraint_id()
        } else {
            let mut d = settings(MODES[0]);
            for i in 4..n {
                let z = 2.0 * i as f32 / n as f32 - 1.;
                d.wheels.push(WheelDesc3d::new(Vec3::new(
                    if i % 2 == 0 { 0.8 } else { -0.8 },
                    0.,
                    z,
                )));
            }
            let mut c = car(&mut w, body, d);
            for tick in 0..3 {
                c.step_with_scheduler(
                    &mut w,
                    DT,
                    VehicleInput {
                        throttle: 0.6,
                        steer: 0.2,
                        ..Default::default()
                    },
                    &scheduler,
                )
                .unwrap();
                if tick == 0 {
                    assert!(c.wheel_state(&w, n - 1).unwrap().grounded);
                }
                trace.push(w.state_digest(DigestMode::ExactInternal).unwrap());
            }
            c.constraint_id()
        };
        assert_eq!(w.constraint_handle(id.raw()), Some(id));
        assert!(w.constraint_handle(id.raw() + 1).is_none());
        trace
    };
    for n in [14, 15, 16, 24, 32] {
        for tracked in [false, true] {
            if tracked && n % 2 != 0 {
                continue;
            }
            let expected = run(n, tracked, SimdMode::Scalar4, 1);
            for workers in 1..=16 {
                for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
                    assert_eq!(
                        run(n, tracked, mode, workers),
                        expected,
                        "{n} wheels, tracks {tracked}, {workers} workers, {mode:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn registered_road_friction_drives_grip_and_custom_combiner() {
    for mode in MODES {
        let mut w = world();
        let road = w
            .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
            .unwrap();
        let mut shape = box_shape(Vec3::new(10., 0.5, 10.), 0.);
        shape.material_id = 19;
        shape.friction = 1.;
        w.attach_shape(road, shape).unwrap();
        let mut d = settings(mode);
        d.wheels[0].tire.friction = 1.;
        let mut c = car(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * RIDE), d);
        c.step(&mut w, DT, Default::default()).unwrap();
        let base = c.wheel_state(&w, 0).unwrap();
        assert_eq!(base.friction, 1.);
        w.register_material(
            19u16,
            PhysicsMaterial3d {
                friction: 0.25,
                ..Default::default()
            },
        )
        .unwrap();
        c.step(&mut w, DT, Default::default()).unwrap();
        let ice = c.wheel_state(&w, 0).unwrap();
        assert_eq!(ice.friction, 0.5);
        assert_eq!(ice.grip, base.grip.map(|x| x * 0.5));
        c.set_friction_combiner(Some(Arc::new(|hit: &WheelSurfaceContact| {
            assert_eq!(hit.ground_material_id, 19);
            (hit.ground_friction, hit.ground_friction)
        })));
        c.step(&mut w, DT, Default::default()).unwrap();
        assert_eq!(c.wheel_state(&w, 0).unwrap().friction, 0.25);
        w.remove_material(19u16).unwrap();
        c.step(&mut w, DT, Default::default()).unwrap();
        assert_eq!(c.wheel_state(&w, 0).unwrap().friction, 1.);
    }
}

#[test]
fn box_road_material_ignores_gameplay_user_data() {
    let mut w = world();
    let road = w
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
        .unwrap();
    let mut shape = box_shape(Vec3::new(10., 0.5, 10.), 0.);
    shape.material_id = 4;
    shape.user_data = 9999;
    w.attach_shape(road, shape).unwrap();
    let mut c = car(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y * RIDE),
        settings(WheelProbeMode::Raycast),
    );
    c.step(&mut w, DT, Default::default()).unwrap();
    assert_eq!(c.wheel_state(&w, 0).unwrap().material_id, 4);
}
