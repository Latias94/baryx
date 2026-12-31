use super::*;

fn failure_fixture(pages: usize) -> (World3d, VehicleController3d, ShapeId) {
    let mut w = World3d::try_with_config(
        -Vec3::Y * G,
        SolverConfig {
            enable_determinism_log: true,
            ..Default::default()
        },
    )
    .unwrap();
    w.reserve_rollback_capacity(12, 12, 32, pages).unwrap();
    let road = w
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
        .unwrap();
    let road_shape = w
        .attach_shape(road, box_shape(Vec3::new(8.0, 0.5, 8.0), 0.0))
        .unwrap();
    // Keep a published rigid-body contact and a sensor event away from the vehicle.
    let remote = Vec3::X * 32.0;
    let sphere = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
    let static_body = w.create_body(BodyDesc3d::static_at(remote)).unwrap();
    let dynamic_body = w
        .create_body(BodyDesc3d::dynamic_at(remote + Vec3::Y * 0.99))
        .unwrap();
    for id in [static_body, dynamic_body] {
        w.attach_shape(id, ShapeDesc3d::new(sphere.clone()))
            .unwrap();
    }
    let mut sensor = ShapeDesc3d::new(sphere);
    sensor.is_sensor = true;
    w.attach_shape(static_body, sensor).unwrap();
    let mut desc = settings(WheelProbeMode::Raycast);
    desc.wheels[3].tire.friction = f32::MAX;
    let vehicle = car(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * RIDE), desc);
    w.step(DT).unwrap();
    assert!(!w.events().contacts.is_empty());
    assert!(!w.events().sensors.is_empty());
    assert!(!w.last_determinism_log().entries().is_empty());
    (w, vehicle, road_shape)
}

#[test]
fn failed_solve_restores_world_state_and_can_retry_at_the_same_tick() {
    let (mut w, mut vehicle, _) = failure_fixture(1);
    let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
    let wheel = vehicle.wheel_state(&w, 0).unwrap();
    let drive = vehicle.drivetrain_state(&w).unwrap();
    let epoch = w.query_view().unwrap().epoch;
    let events = w.events().clone();
    let log = w.last_determinism_log().entries().to_vec();
    let tick = w.step_index();

    assert_eq!(
        vehicle.step(&mut w, DT, VehicleInput::default()),
        Err(PhysicsError::NonFinite)
    );

    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), digest);
    assert_eq!(vehicle.wheel_state(&w, 0).unwrap(), wheel);
    assert_eq!(vehicle.drivetrain_state(&w).unwrap(), drive);
    assert_eq!(w.query_view().unwrap().epoch, epoch);
    assert_eq!(w.events().contacts, events.contacts);
    assert_eq!(w.events().sensors, events.sensors);
    assert_eq!(w.last_determinism_log().entries(), log);
    assert_eq!(w.step_index(), tick);
    // A smaller dt keeps friction times normal impulse representable on the same road.
    vehicle
        .step(&mut w, 1.0e-6, VehicleInput::default())
        .unwrap();
    assert_eq!(w.step_index(), tick + 1);
    assert!(vehicle.wheel_state(&w, 3).unwrap().grounded);
}

#[test]
fn failed_prepare_preserves_published_events_log_and_epoch() {
    let (mut w, mut vehicle, _) = failure_fixture(0);
    let before = w.events().clone();
    let log = w.last_determinism_log().entries().to_vec();
    let epoch = w.query_view().unwrap().epoch;

    assert_eq!(
        vehicle.prepare_step(&mut w, DT, VehicleInput::default()),
        Err(PhysicsError::NonFinite)
    );

    assert_eq!(w.events().contacts, before.contacts);
    assert_eq!(w.events().sensors, before.sensors);
    assert_eq!(w.events().quarantined, before.quarantined);
    assert_eq!(w.last_determinism_log().entries(), log);
    assert_eq!(w.query_view().unwrap().epoch, epoch);
}

#[test]
fn failed_and_successful_vehicle_calls_release_rollback_pages() {
    for pages in [0, 1] {
        let (mut w, mut vehicle, shape) = failure_fixture(pages);
        let chassis = vehicle.chassis();
        assert_eq!(
            vehicle.step(&mut w, DT, VehicleInput::default()),
            Err(PhysicsError::NonFinite)
        );
        w.set_body_locked_axes(chassis, LockedAxes3d::LOCK_LIN_X)
            .unwrap();
        w.set_shape_sensor(shape, true).unwrap();
        w.set_shape_sensor(shape, false).unwrap();

        vehicle
            .step(&mut w, 1.0e-6, VehicleInput::default())
            .unwrap();

        w.set_body_locked_axes(chassis, LockedAxes3d::LOCK_LIN_Z)
            .unwrap();
        w.set_shape_sensor(shape, true).unwrap();
        let extra = w
            .create_body(BodyDesc3d::static_at(Vec3::Y * 10.0))
            .unwrap();
        w.attach_shape(extra, box_shape(Vec3::splat(0.25), 0.0))
            .unwrap();
        assert_eq!(w.body_locked_axes(chassis), Some(LockedAxes3d::LOCK_LIN_Z));
    }
}

#[test]
fn world_failure_after_load_submission_restores_telemetry_and_allows_retry() {
    let mut w = World3d::try_with_config(
        -Vec3::Y * G,
        SolverConfig {
            sleep_time_threshold: DT,
            ..Default::default()
        },
    )
    .unwrap();
    floor(&mut w);
    let mut vehicle = car(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y * RIDE),
        settings(WheelProbeMode::Raycast),
    );
    // A separate sleeper needs a writable slot page only during host integration.
    w.create_body(BodyDesc3d::dynamic_at(Vec3::X * 100.))
        .unwrap();
    w.reserve_rollback_capacity(4, 4, 16, 0).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let input = VehicleInput {
        throttle: 0.5,
        ..Default::default()
    };
    vehicle.prepare_step(&mut w, DT, input).unwrap();
    assert!(vehicle.wheel_state(&w, 0).unwrap().suspension_force > 0.);
    w.restore_snapshot(&snap).unwrap();
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        vehicle.step(&mut w, DT, input),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
    assert_eq!(vehicle.wheel_state(&w, 0).unwrap().suspension_force, 0.);
    w.reserve_rollback_capacity(4, 4, 16, 4).unwrap();
    vehicle.step(&mut w, DT, input).unwrap();
    assert!(vehicle.wheel_state(&w, 0).unwrap().suspension_force > 0.);
}

#[test]
fn sleeping_fixtureless_chassis_rolls_back_when_wheel_wake_runs_out_of_pages() {
    let mut w = world();
    let chassis = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    w.set_body_mass_properties(
        chassis,
        MASS,
        Vec3::ZERO,
        SymMat3::from_diagonal(Vec3::splat(MASS)),
    )
    .unwrap();
    let mut vehicle =
        VehicleController3d::register(&mut w, 42, chassis, settings(WheelProbeMode::Raycast))
            .unwrap();
    w.set_body_sleeping(chassis, true).unwrap();
    w.reserve_rollback_capacity(4, 4, 16, 0).unwrap();
    let mut snapshot = World3dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
    let pose = w.body_transform(chassis).unwrap();
    let velocity = w.body_velocity(chassis);
    let mut target = pose;
    target.p += Vec3::X * 0.01;
    let wheels = [WheelCorrection3d {
        angular_velocity: 1.,
        ..Default::default()
    }; 4];
    assert_eq!(
        vehicle.reconcile_state_with_sleep(
            &mut w,
            target,
            Vec3::ZERO,
            Vec3::ZERO,
            &wheels,
            ReconcilePolicy {
                preserve_sleep: true,
                ..Default::default()
            },
            None,
            WheelReconcileTolerance::ZERO,
        ),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(w.body_transform(chassis), Some(pose));
    assert_eq!(w.body_velocity(chassis), velocity);
    assert_eq!(w.is_body_awake(chassis), Some(false));
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), digest);
    drop(snapshot);
}
