//! Regressions for prepared cells and bounded chunk publication.
use baryx_3d::*;

fn prepared_cell() -> PreparedPhysicsCell3d {
    PreparedPhysicsCell3d {
        key: CellKey3d(7),
        bodies: vec![PreparedBody3d {
            body: BodyDesc3d::dynamic_at(Vec3::new(0.0, 2.0, 0.0)),
            shapes: vec![ShapeDesc3d::new(Shape3d::Sphere(
                Sphere3d::try_new(0.5).unwrap(),
            ))],
        }],
        joints: Vec::new(),
    }
}

fn jointed_cell() -> PreparedPhysicsCell3d {
    let mut cell = prepared_cell();
    let mut second = cell.bodies[0].clone();
    second.body.position.x = 2.;
    cell.bodies.push(second);
    cell.joints.push(PreparedJoint3d {
        joint: JointDesc3d::fixed(BodyId::NULL, BodyId::NULL, JointFrame3d::default()),
        body_a: LocalBodyId(0),
        body_b: LocalBodyId(1),
    });
    cell
}

#[test]
fn prepared_cell_resolves_local_handles_and_unloads_atomically() {
    #[cfg(feature = "std")]
    crate::measure();
    let cell = jointed_cell();
    assert_eq!(
        cell.validate().unwrap(),
        CellCapacityRequirements3d {
            bodies: 2,
            shapes: 2,
            joints: 1
        }
    );
    let mut world = World3d::new();
    let mounted = world.commit_prepared_cell(&cell).unwrap();
    assert_eq!(mounted.key, cell.key);
    let joint = mounted.joint(LocalJointId(0)).unwrap();
    let desc = world.joint_desc(joint).unwrap();
    assert_eq!(Some(desc.body_a), mounted.body(LocalBodyId(0)));
    assert_eq!(Some(desc.body_b), mounted.body(LocalBodyId(1)));
    assert!(
        world
            .shape(mounted.shape(LocalShapeId(1)).unwrap())
            .is_some()
    );
    world.sync_queries().unwrap();
    let before = world.state_digest(DigestMode::ExactInternal).unwrap();
    // Reverse unload has already removed the joint and second shape at this point.
    let mut stale = mounted.clone();
    stale.shapes[0] = ShapeId::NULL;
    assert!(world.unload_cell(&stale).is_err());
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        before
    );
    assert!(world.query_view().is_ok());
    assert!(world.joint_desc(joint).is_some());
    world.unload_cell(&mounted).unwrap();
    assert_eq!(world.body_count(), 0);
    assert_eq!(world.stats().shape_count, 0);
    assert_eq!(world.stats().joint_count, 0);
    // Every generational handle is now retired. Repeating the unload is harmless.
    world.unload_cell(&mounted).unwrap();
}

#[test]
fn prepared_cell_rejects_invalid_descriptors_and_rolls_back_capacity_errors() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut invalid = jointed_cell();
    invalid.bodies[0].shapes[0].density = -1.0;
    assert!(invalid.validate().is_err());
    invalid = jointed_cell();
    invalid.joints[0].body_b = LocalBodyId(2);
    assert!(invalid.validate().is_err());
    invalid.joints[0].body_b = LocalBodyId(1);
    invalid.joints[0].joint.frame.local_anchor_b.y = f32::NAN;
    assert!(invalid.validate().is_err());

    let mut world = World3d::new();
    let existing = world.commit_prepared_cell(&prepared_cell()).unwrap();
    world.reserve_rollback_capacity(3, 2, 8, 8).unwrap();
    world.sync_queries().unwrap();
    let before = world.state_digest(DigestMode::ExactInternal).unwrap();
    // Both new bodies fit, but the second new shape exceeds the reserved limit.
    assert!(matches!(
        world.commit_prepared_cell(&jointed_cell()),
        Err(PhysicsError::CapacityExceeded)
    ));
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        before
    );
    assert!(world.query_view().is_ok());
    assert_eq!(world.body_count(), 1);
    assert_eq!(world.stats().shape_count, 1);
    world.unload_cell(&existing).unwrap();
}

#[cfg(feature = "f64-world")]
#[test]
fn prepared_cell_preserves_double_precision_positions() {
    #[cfg(feature = "std")]
    crate::measure();
    let p = DVec3::new(1e9 + 0.125, 0., 0.);
    let cell = PreparedPhysicsCell3d {
        key: CellKey3d(91),
        bodies: vec![PreparedBody3d {
            body: BodyDesc3d::dynamic_at(p),
            shapes: prepared_cell().bodies.remove(0).shapes,
        }],
        joints: vec![],
    };
    let mut world = World3dF64::new();
    let mounted = world.commit_prepared_cell(&cell).unwrap();
    assert_eq!(world.body_transform(mounted.bodies[0]).unwrap().p, p);
    world.unload_cell(&mounted).unwrap();
    assert_eq!(world.body_count(), 0);
}

#[test]
fn budgeted_chunk_commit_respects_work_units() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut world = World3d::new();
    for key in 0..3 {
        let grid = HeightField3d::try_new(2, 2, Vec3::ONE, vec![0.0; 4], None, None).unwrap();
        world
            .queue_static_chunk_mount(
                0,
                key,
                1,
                prepare_static_chunk_heightfield(grid, DVec3::new(key as f64 * 4.0, 0.0, 0.0))
                    .unwrap(),
            )
            .unwrap();
    }
    world.queue_static_chunk_unmount(1, 0, 2).unwrap();
    let queued = world.streaming_memory_stats();
    assert_eq!(queued.queued_operations, 4);
    assert!(queued.capacity_bytes > 0);
    assert_eq!(
        world
            .commit_due_budgeted(StreamingBudget3d { work_units: 0 })
            .unwrap(),
        0
    );
    assert_eq!(world.streaming_memory_stats(), queued);
    assert_eq!(
        world
            .commit_due_budgeted(StreamingBudget3d { work_units: 2 })
            .unwrap(),
        2
    );
    assert!(world.static_chunk(0).is_some());
    assert!(world.static_chunk(1).is_some());
    assert!(world.static_chunk(2).is_none());
    assert_eq!(
        world
            .commit_due_budgeted(StreamingBudget3d { work_units: 2 })
            .unwrap(),
        1
    );
    let stats = world.streaming_memory_stats();
    assert_eq!((stats.mounted_chunks, stats.queued_operations), (3, 1));
    assert!(stats.capacity_bytes > queued.capacity_bytes);
    assert_eq!(
        world
            .commit_due_budgeted(StreamingBudget3d { work_units: 2 })
            .unwrap(),
        0
    );
    world.step(1. / 60.).unwrap();
    assert_eq!(
        world
            .commit_due_budgeted(StreamingBudget3d { work_units: 1 })
            .unwrap(),
        1
    );
    assert!(world.static_chunk(0).is_none());
    assert_eq!(world.streaming_memory_stats().queued_operations, 0);
}

#[test]
fn failed_budgeted_batch_restores_the_mount_and_due_queue() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut world = World3d::new();
    let grid = HeightField3d::try_new(2, 2, Vec3::ONE, vec![0.; 4], None, None).unwrap();
    let blob = prepare_static_chunk_heightfield(grid, DVec3::ZERO).unwrap();
    world
        .queue_static_chunk_mount(0, 0, 1, blob.clone())
        .unwrap();
    world.commit_static_chunks().unwrap();
    world.reserve_rollback_capacity(1, 1, 8, 8).unwrap();
    world.sync_queries().unwrap();
    let original = world.static_chunk(0);
    world
        .queue_static_chunk_mount(0, 0, 2, blob.clone())
        .unwrap();
    world.queue_static_chunk_mount(0, 1, 1, blob).unwrap();
    let before = world.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        world.commit_due_budgeted(StreamingBudget3d { work_units: 2 }),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        before
    );
    assert_eq!(world.static_chunk(0), original);
    assert!(world.query_view().is_ok());
    assert_eq!(world.streaming_memory_stats().queued_operations, 2);
    assert_eq!(
        world
            .commit_due_budgeted(StreamingBudget3d { work_units: 1 })
            .unwrap(),
        1
    );
    assert_eq!(world.static_chunk(0).unwrap().1, 2);
    assert_eq!(world.streaming_memory_stats().queued_operations, 1);
}

#[test]
fn replacing_sixty_four_chunks_rebuilds_once_and_only_queries_local_awake_proxies() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut world = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    for i in 0..65 {
        let p = Vec3::new(0.5 - i as f32 * 8., 1.125, 0.5);
        let body = world.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
        let mut sensor = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()));
        sensor.is_sensor = true;
        world.attach_shape(body, sensor).unwrap();
    }
    world.sync_queries().unwrap();
    let grid = HeightField3d::try_new(2, 2, Vec3::ONE, vec![0.0; 4], None, None).unwrap();
    for revision in 1..=2 {
        for key in 0..64 {
            let blob = prepare_static_chunk_heightfield(
                grid.clone(),
                DVec3::new(key as f64 * 4.0, 1.0, 0.0),
            )
            .unwrap();
            world
                .queue_static_chunk_mount(world.step_index(), key, revision, blob)
                .unwrap();
        }
        let queries = world.streaming_awake_queries();
        let before = world.streaming_tlas_rebuilds();
        world.commit_static_chunks().unwrap();
        assert_eq!(world.streaming_tlas_rebuilds() - before, 1);
        assert_eq!(world.streaming_memory_stats().mounted_chunks, 64);
        assert_eq!(world.static_revision(), revision);
        for key in 0..64 {
            assert_eq!(world.static_chunk(key).unwrap().1, revision);
        }
        world.sync_queries().unwrap();
        assert_eq!(world.streaming_awake_queries() - queries, 1);
        world.step(1.0 / 60.0).unwrap();
        assert_eq!(
            world.events().sensors.iter().filter(|e| e.entered).count(),
            1
        );
    }
}

#[test]
fn chunk_only_wall_blocks_speculative_contact_like_standalone_wall() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut standalone = Vec::new();
    for (wall_present, mounted) in [(false, false), (true, false), (true, true)] {
        let mut world = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        let mesh = TriMesh3d::try_new(
            vec![
                Vec3::new(0., -3., -3.),
                Vec3::new(0., 0., 3.),
                Vec3::new(0., 3., -3.),
            ],
            vec![[0, 1, 2]],
        )
        .unwrap();
        if mounted {
            world
                .queue_static_chunk_mount(
                    0,
                    0,
                    1,
                    prepare_static_chunk_mesh(mesh, DVec3::ZERO).unwrap(),
                )
                .unwrap();
        } else if wall_present {
            let wall = world
                .create_body(BodyDesc3d::static_at(Vec3::ZERO))
                .unwrap();
            world
                .attach_shape(wall, ShapeDesc3d::new(Shape3d::TriMesh(mesh.into())))
                .unwrap();
        }
        let mut moving = BodyDesc3d::dynamic_at(Vec3::X * -0.205);
        moving.linear_velocity = Vec3::X * 2.0;
        let mover = world.create_body(moving).unwrap();
        let visitor = world
            .create_body(BodyDesc3d::dynamic_at(Vec3::X * 0.205))
            .unwrap();
        let [a, b] = [mover, visitor].map(|body| {
            world
                .attach_shape(
                    body,
                    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.2).unwrap())),
                )
                .unwrap()
        });
        for frame in 0..20 {
            world.step(1.0 / 60.0).unwrap();
            if !wall_present {
                // The positive gap must actually generate a speculative contact.
                assert_eq!(world.manifold_count(a, b), 1);
                break;
            }
            let count = world.manifold_count(a, b);
            // Only the initial witness straddles the wall. Once the mover
            // touches it the ray starts on the surface, outside the open segment.
            if frame == 0 {
                assert_eq!(count, 0, "mounted={mounted}");
            }
            let state = (
                count,
                world.body_transform(mover).unwrap().p.x.to_bits(),
                world.body_velocity(mover).unwrap().0.x.to_bits(),
            );
            if mounted {
                assert_eq!(state, standalone[frame]);
            } else {
                standalone.push(state);
            }
            assert_eq!(
                world.body_velocity(visitor).unwrap().0,
                Vec3::ZERO,
                "mounted={mounted}"
            );
        }
    }
}

#[cfg(feature = "std")]
#[test]
fn local_sensor_among_ten_thousand_sleepers() {
    crate::measure();
    let mut world = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    let geometry = Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap());
    let mut sensor_desc = ShapeDesc3d::new(geometry.clone());
    sensor_desc.is_sensor = true;
    let sensor = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    world.attach_shape(sensor, sensor_desc).unwrap();
    for index in 0..10_000 {
        let mut desc = BodyDesc3d::dynamic_at(Vec3::X * (index as f32 * 3.0));
        desc.start_asleep = true;
        let body = world.create_body(desc).unwrap();
        world
            .attach_shape(body, ShapeDesc3d::new(geometry.clone()))
            .unwrap();
    }
    world.step(1.0 / 60.0).unwrap();
    assert_eq!(world.stats().sleeping_dynamic_body_count, 10_000);
    assert_eq!(world.events().sensors.len(), 1);
    let enter = world.events().sensors[0];
    assert!(enter.entered);
    assert_eq!(enter.sensor_body, sensor);
    for _ in 0..8 {
        world.step(1.0 / 60.0).unwrap();
    }
    let scans = world.cold_directory_scans();
    let allocations = crate::ALLOC.counts();
    for _ in 0..16 {
        world.step(1.0 / 60.0).unwrap();
        assert!(world.events().sensors.is_empty());
    }
    let after = crate::ALLOC.counts();
    assert_eq!(after, allocations);
    assert_eq!(world.cold_directory_scans(), scans);
    // Preserve the overlap history so a teleport cannot synthesize the exit.
    world
        .sync_body_transform(sensor, Vec3::Y, Quat::IDENTITY, false)
        .unwrap();
    world.step(1.0 / 60.0).unwrap();
    assert_eq!(world.events().sensors.len(), 1);
    let exit = world.events().sensors[0];
    assert!(!exit.entered);
    assert_eq!(exit.sensor_shape, enter.sensor_shape);
    assert_eq!(exit.visitor_shape, enter.visitor_shape);
    assert_eq!(world.stats().sleeping_dynamic_body_count, 10_000);
    assert_eq!(world.cold_directory_scans(), scans);
}

#[test]
fn sleeping_visitors_and_sensors_find_planes_and_mounted_chunks() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut world = World3d::new();
    let plane = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    let mut desc = ShapeDesc3d::new(Shape3d::HalfSpace(
        HalfSpace3d::try_new(Vec3::Y, 0.).unwrap(),
    ));
    desc.is_sensor = true;
    let plane_shape = world.attach_shape(plane, desc).unwrap();
    let grid = HeightField3d::try_new(2, 2, Vec3::ONE, vec![0.; 4], None, None).unwrap();
    world
        .queue_static_chunk_mount(
            0,
            0,
            1,
            prepare_static_chunk_heightfield(grid, DVec3::ZERO).unwrap(),
        )
        .unwrap();
    world.commit_static_chunks().unwrap();
    for (x, sensor) in [(0.5, true), (3., false)] {
        let mut body = BodyDesc3d::dynamic_at(Vec3::new(x, 0.1, 0.5));
        body.start_asleep = true;
        let id = world.create_body(body).unwrap();
        let mut shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()));
        shape.is_sensor = sensor;
        world.attach_shape(id, shape).unwrap();
    }
    world.step(1. / 60.).unwrap();
    let events = &world.events().sensors;
    assert_eq!(events.len(), 3, "{events:?}");
    assert_eq!(
        events
            .iter()
            .filter(|e| e.sensor_shape == plane_shape)
            .count(),
        2
    );
    assert_eq!(world.stats().sleeping_dynamic_body_count, 2);
    world.step(1. / 60.).unwrap();
    assert!(world.events().sensors.is_empty());
}

#[cfg(feature = "std")]
#[test]
fn prepared_cell_worker_parity() {
    crate::measure();
    fn run(mode: SimdMode, scheduler: &dyn TaskScheduler) -> ([u8; 32], [u8; 32]) {
        let config = SolverConfig {
            simd_mode: mode,
            ..SolverConfig::default()
        };
        let mut world = World3d::try_with_config(Vec3::ZERO, config).unwrap();
        let mut cell = prepared_cell();
        for index in 1..288 {
            let mut body = cell.bodies[0].clone();
            body.body.position.x = index as f32 * 0.75;
            cell.bodies.push(body);
        }
        let mounted = world.commit_prepared_cell(&cell).unwrap();
        let grid = HeightField3d::try_new(2, 2, Vec3::ONE, vec![0.; 4], None, None).unwrap();
        world
            .queue_static_chunk_mount(
                0,
                7,
                1,
                prepare_static_chunk_heightfield(grid, DVec3::new(0., 1.55, 0.)).unwrap(),
            )
            .unwrap();
        world.step_with_scheduler(1.0 / 60.0, scheduler).unwrap();
        let digest = world.state_digest(DigestMode::ExactInternal).unwrap();
        world.unload_cell(&mounted).unwrap();
        (
            digest,
            world.state_digest(DigestMode::ExactInternal).unwrap(),
        )
    }
    let reference = run(SimdMode::Scalar4, &InlineScheduler);
    for mode in [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        for count in 1..=16 {
            assert_eq!(
                reference,
                run(mode, &ResidentThreadPool::new(count)),
                "{mode:?}, {count} workers"
            );
        }
    }
}
