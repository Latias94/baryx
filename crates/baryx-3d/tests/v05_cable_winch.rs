//! Cable solver, wrapping, rollback and determinism contracts.
#![forbid(unsafe_code)]

use baryx_3d::*;
use std::sync::Mutex;

#[cfg(feature = "std")]
#[global_allocator]
static ALLOCATOR: core::disjoint::CountingSystem = core::disjoint::CountingSystem::new();

static SERIAL: Mutex<()> = Mutex::new(());
const DT: f32 = 1.0 / 60.0;

fn payload<P: WorldPos3>(world: &mut World3dCore<P>, point: P, mass: f32) -> BodyId {
    let body = world.create_body(BodyDesc3d::dynamic_at(point)).unwrap();
    world
        .set_body_mass_properties(
            body,
            mass,
            Vec3::ZERO,
            SymMat3::from_diagonal(Vec3::splat(mass)),
        )
        .unwrap();
    body
}

fn local<P: WorldPos3>(body: BodyId) -> CableEndpoint3d<P> {
    CableEndpoint3d::Body {
        body,
        local_anchor: Vec3::ZERO,
    }
}

#[test]
fn inextensible_cable_100k_mass_ratio_zero_sag() {
    let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
    for static_anchor in [false, true] {
        let mut world = World3d::new();
        let anchor = if static_anchor {
            world
                .create_body(BodyDesc3d::static_at(Vec3::ZERO))
                .unwrap()
        } else {
            let anchor = payload(&mut world, Vec3::ZERO, 1.0);
            world.set_body_gravity_scale(anchor, 0.0).unwrap();
            anchor
        };
        let load = payload(&mut world, -Vec3::Y * 4.0, 100_000.0);
        let cable = world
            .create_cable(CableDesc3d::new(local(anchor), local(load), 4.0))
            .unwrap();
        for _ in 0..240 {
            if !static_anchor {
                world.apply_force(anchor, Vec3::Y * 981_000.0).unwrap();
            }
            world.step(DT).unwrap();
            let error = (cable.current_length(&world) - cable.max_length()).abs();
            assert!(
                error < 0.001,
                "extension {error}, tension {}",
                cable.tension()
            );
        }
        assert!(world.body_transform(load).unwrap().p.y < -3.99);
        assert!((cable.tension() - 981_000.0).abs() < 2_000.0);
    }
    let mut world = World3d::new();
    let load = payload(&mut world, Vec3::ZERO, 1_000.0);
    let cable = world
        .create_cable(CableDesc3d::new(
            CableEndpoint3d::World(Vec3::ZERO),
            local(load),
            0.0,
        ))
        .unwrap();
    for _ in 0..10 {
        world.step(DT).unwrap();
        assert!(cable.current_length(&world) < 0.001);
    }
}

#[test]
fn winch_reeling_in_and_paying_out_lifts_and_lowers_payload() {
    let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
    let mut world = World3d::new();
    let load = payload(&mut world, -Vec3::Y * 5.0, 20_000.0);
    let cable = world
        .create_cable(CableDesc3d::new(
            CableEndpoint3d::World(Vec3::ZERO),
            local(load),
            5.0,
        ))
        .unwrap();
    for (speed, stop, upper) in [(-1.0, 4.2, 5.0), (0.8, 4.8, 4.8)] {
        cable.set_reel(speed, 4.2, upper).unwrap();
        let mut previous = world.body_transform(load).unwrap().p.y;
        for tick in 0..40 {
            world.step(DT).unwrap();
            let height = world.body_transform(load).unwrap().p.y;
            assert!((height - previous) * speed <= 0.000_01);
            if speed < 0.0 || tick >= 16 {
                assert!(((height - previous) / DT + speed).abs() < 0.005);
            }
            assert!(cable.current_length(&world) <= cable.max_length() + 0.001);
            previous = height;
        }
        for _ in 0..80 {
            world.step(DT).unwrap();
        }
        assert_eq!(cable.max_length(), stop);
        assert!((cable.current_length(&world) - stop).abs() < 0.001);
    }
}

fn pillar<P: WorldPos3>(world: &mut World3dCore<P>, desc: BodyDesc3d<P>) -> BodyId {
    let body = world.create_body(desc).unwrap();
    let shape = Shape3d::Box(Box3d::try_new(Vec3::new(0.5, 3.0, 0.5)).unwrap());
    world.attach_shape(body, ShapeDesc3d::new(shape)).unwrap();
    body
}

#[test]
fn cable_wraps_and_unwraps_around_obstacle_pillar() {
    let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
    for obstacle in [
        BodyDesc3d::static_at(Vec3::ZERO),
        BodyDesc3d::kinematic_at(Vec3::ZERO),
    ] {
        let config = SolverConfig {
            substeps: 1,
            ..SolverConfig::default()
        };
        let mut world = World3d::try_with_config(Vec3::ZERO, config).unwrap();
        let post = pillar(&mut world, obstacle);
        let start = Vec3::new(-3.0, 0.0, 0.0);
        let clear = Vec3::new(1.8, 0.0, 1.5);
        let occluded = Vec3::new(2.0, 0.0, 0.7);
        let load = payload(&mut world, clear, 10.0);
        let cable = world
            .create_cable(CableDesc3d::new(
                CableEndpoint3d::World(start),
                local(load),
                5.5,
            ))
            .unwrap();
        assert_eq!(
            cable
                .update_wrapping(&world.sync_queries().unwrap())
                .unwrap(),
            0
        );
        world
            .set_body_linear_velocity(load, (occluded - clear) * (1.0 / DT))
            .unwrap();
        world.step(DT).unwrap();
        world.set_body_linear_velocity(load, Vec3::ZERO).unwrap();
        assert_eq!(
            cable
                .update_wrapping(&world.sync_queries().unwrap())
                .unwrap(),
            1
        );
        assert_eq!(
            cable.update_wrapping(&world.query_view().unwrap()).unwrap(),
            1
        );
        let mut saved = World3dSnapshot::default();
        world.capture_snapshot(&mut saved);
        let mut points = [Vec3::ZERO; MAX_CABLE_NODES];
        assert_eq!(cable.nodes_world(&world, &mut points), 3);
        let direct = (occluded - start).length();
        assert!(cable.current_length(&world) > direct);
        if obstacle.body_type == BodyType::Kinematic {
            let old = points[1];
            world
                .set_body_transform(post, Vec3::Y * 0.25, Quat::IDENTITY)
                .unwrap();
            assert_eq!(cable.nodes_world(&world, &mut points), 3);
            assert!((points[1] - old - Vec3::Y * 0.25).length() < 1e-5);
            cable.sync_geometry(&world).unwrap();
        }
        cable.set_max_length(direct - 0.005).unwrap();
        world.step(DT).unwrap();
        assert!(cable.tension() > 0.0);
        assert!(cable.current_length(&world) - cable.max_length() < 0.001);
        assert!((world.body_transform(load).unwrap().p - start).length() < direct);
        let position = world.body_transform(load).unwrap().p;
        world
            .set_body_linear_velocity(load, (clear - position) * (1.0 / DT))
            .unwrap();
        world.step(DT).unwrap();
        assert_eq!(
            cable
                .update_wrapping(&world.sync_queries().unwrap())
                .unwrap(),
            0
        );
        assert!((cable.current_length(&world) - (clear - start).length()).abs() < 1e-5);
        world.restore_snapshot(&saved).unwrap();
        assert_eq!(cable.nodes_world(&world, &mut points), 3);
        assert!((points[2] - occluded).length() < 1e-5);
    }
}

#[test]
fn breakable_cable_snaps_above_max_tension_and_reports_tension() {
    let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
    let mut world = World3d::new();
    let load = payload(&mut world, -Vec3::Y * 2.0, 1_000.0);
    let mut desc = CableDesc3d::new(CableEndpoint3d::World(Vec3::ZERO), local(load), 3.0);
    desc.max_tension = 5_000.0;
    let cable = world.create_cable(desc).unwrap();
    world.step(DT).unwrap();
    assert_eq!(cable.tension(), 0.0);
    assert!(!cable.is_broken());
    let mut saved = World3dSnapshot::default();
    world.capture_snapshot(&mut saved);
    cable.set_max_length(cable.current_length(&world)).unwrap();
    world.step(DT).unwrap();
    assert!(cable.is_broken());
    let tension = cable.tension();
    assert!(tension > desc.max_tension);
    let before = world.body_transform(load).unwrap().p.y;
    for _ in 0..20 {
        world.step(DT).unwrap();
    }
    assert_eq!(cable.tension(), tension);
    assert!(world.body_transform(load).unwrap().p.y < before - 0.3);
    world.restore_snapshot(&saved).unwrap();
    assert!(!cable.is_broken());
    assert_eq!(cable.tension(), 0.0);
    assert_eq!(cable.max_length(), 3.0);
}

#[cfg(feature = "std")]
fn digest<P: WorldPos3>(mode: SimdMode, workers: usize) -> [u8; 32] {
    let config = SolverConfig {
        simd_mode: mode,
        substeps: 2,
        min_parallel_color_constraints: 1,
        ..SolverConfig::default()
    };
    let mut world = World3dCore::<P>::try_with_config(Vec3::ZERO, config).unwrap();
    let start = P::from_dvec3(DVec3::new(-3.0, 0.0, 0.0));
    let load = payload(&mut world, P::from_dvec3(DVec3::new(2.0, 0.0, 0.7)), 10.0);
    let post = pillar(&mut world, BodyDesc3d::dynamic_at(P::default()));
    let cable = world
        .create_cable(CableDesc3d::new(
            CableEndpoint3d::World(start),
            local(load),
            4.95,
        ))
        .unwrap();
    let shape = Shape3d::Sphere(Sphere3d::try_new(0.3).unwrap());
    for index in 0..130 {
        let x = 20.0 + index as f64 * 2.0;
        for (y, desc) in [
            (0.0, BodyDesc3d::static_at as fn(P) -> BodyDesc3d<P>),
            (0.56, BodyDesc3d::dynamic_at),
        ] {
            let body = world
                .create_body(desc(P::from_dvec3(DVec3::new(x, y, 0.0))))
                .unwrap();
            world
                .attach_shape(body, ShapeDesc3d::new(shape.clone()))
                .unwrap();
        }
    }
    assert_eq!(
        cable
            .update_wrapping(&world.sync_queries().unwrap())
            .unwrap(),
        1
    );
    let scheduler = ScopedThreadScheduler::new(workers);
    for _ in 0..3 {
        cable.sync_geometry(&world).unwrap();
        world.step_with_scheduler(DT, &scheduler).unwrap();
    }
    assert_ne!(world.body_velocity(post).unwrap().0, Vec3::ZERO);
    world.state_digest(DigestMode::ExactInternal).unwrap()
}

#[cfg(all(feature = "std", feature = "f64-world"))]
fn rollback_and_allocations() {
    let origin = DVec3::new(4_294_967_296.0, -100.0, 0.0);
    let mut world = World3dF64::new();
    world.reserve_rollback_capacity(8, 8, 16, 8).unwrap();
    let anchor = origin + DVec3::new(0.125, 0.0, 0.0);
    let load = payload(&mut world, anchor + DVec3::new(0.0, -3.0, 0.0), 1_000.0);
    let cable = world
        .create_cable(CableDesc3d::new(
            CableEndpoint3d::World(anchor),
            local(load),
            3.0,
        ))
        .unwrap();
    cable.set_reel(-0.25, 2.5, 4.0).unwrap();
    let mut before = World3dF64Snapshot::default();
    world.capture_snapshot(&mut before);
    let previous = world.state_digest(DigestMode::ExactInternal).unwrap();
    world.shift_origin(origin).unwrap();
    let mut nodes = [DVec3::ZERO; MAX_CABLE_NODES];
    assert_eq!(cable.nodes_world(&world, &mut nodes), 2);
    assert_eq!(nodes[0], DVec3::new(0.125, 0.0, 0.0));
    assert_eq!(cable.current_length(&world), 3.0);
    world.step(DT).unwrap();
    assert!(cable.max_length() < 3.0);
    world.restore_snapshot(&before).unwrap();
    assert_eq!(
        previous,
        world.state_digest(DigestMode::ExactInternal).unwrap()
    );
    assert_eq!(cable.nodes_world(&world, &mut nodes), 2);
    assert_eq!(nodes[0], anchor);
    assert_eq!(cable.max_length(), 3.0);
    world.shift_origin(origin).unwrap();
    let mut registry = CustomConstraintRegistry3d::new();
    cable.register_codec(&mut registry).unwrap();
    let mut bytes = Vec::new();
    world
        .encode_binary_state_with_registry(&mut bytes, &registry)
        .unwrap();
    let mut receiver = World3dF64::new();
    let receiver_load = payload(&mut receiver, DVec3::ZERO, 1.0);
    let received = receiver
        .create_cable(CableDesc3d::new(
            CableEndpoint3d::World(DVec3::ZERO),
            local(receiver_load),
            1.0,
        ))
        .unwrap();
    let mut receiver_registry = CustomConstraintRegistry3d::new();
    received.register_codec(&mut receiver_registry).unwrap();
    receiver
        .decode_binary_state_with_registry(&bytes, &receiver_registry)
        .unwrap();
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        receiver.state_digest(DigestMode::ExactInternal).unwrap()
    );
    assert_eq!(received.max_length(), cable.max_length());
    let mut reused = World3dF64Snapshot::default();
    assert_allocation_free(|| {
        world.step(DT).unwrap();
        assert_eq!(
            cable.update_wrapping(&world.query_view().unwrap()).unwrap(),
            0
        );
        world.capture_snapshot(&mut reused);
        world.restore_snapshot(&reused).unwrap();
    });
}

#[cfg(feature = "std")]
fn assert_allocation_free(mut tick: impl FnMut()) {
    for _ in 0..32 {
        tick();
    }
    let counts = ALLOCATOR.counts();
    for _ in 0..32 {
        tick();
    }
    assert_eq!(ALLOCATOR.counts(), counts);
}

#[cfg(feature = "std")]
fn wrapped_replay_allocations() {
    let mut world = World3d::new();
    world.set_gravity(Vec3::ZERO).unwrap();
    world.reserve_rollback_capacity(8, 8, 16, 8).unwrap();
    pillar(&mut world, BodyDesc3d::dynamic_at(Vec3::ZERO));
    let load = payload(&mut world, Vec3::new(2.0, 0.0, 0.7), 10.0);
    let cable = world
        .create_cable(CableDesc3d::new(
            CableEndpoint3d::World(Vec3::new(-3.0, 0.0, 0.0)),
            local(load),
            5.5,
        ))
        .unwrap();
    assert_eq!(
        cable
            .update_wrapping(&world.sync_queries().unwrap())
            .unwrap(),
        1
    );
    let mut reused = World3dSnapshot::default();
    assert_allocation_free(|| {
        world.step(DT).unwrap();
        assert_eq!(
            cable.update_wrapping(&world.query_view().unwrap()).unwrap(),
            1
        );
        world.capture_snapshot(&mut reused);
        world.restore_snapshot(&reused).unwrap();
    });
}

#[cfg(feature = "std")]
#[test]
fn cable_rollback_shift_origin_f64_and_cross_isa_zero_alloc_parity() {
    let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
    wrapped_replay_allocations();
    let modes = [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ];
    let baseline = digest::<Vec3>(SimdMode::Scalar4, 1);
    for mode in modes {
        for workers in 1..=16 {
            assert_eq!(
                digest::<Vec3>(mode, workers),
                baseline,
                "{mode:?}, {workers} workers"
            );
        }
    }
    #[cfg(feature = "f64-world")]
    {
        let baseline = digest::<DVec3>(SimdMode::Scalar4, 1);
        for mode in modes {
            for workers in 1..=16 {
                assert_eq!(
                    digest::<DVec3>(mode, workers),
                    baseline,
                    "f64 {mode:?}, {workers} workers"
                );
            }
        }
        rollback_and_allocations();
    }
}

#[test]
fn wave5d_foreign_or_detached_cable_cannot_remove_local_constraints() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let make = || {
        let mut w = World3d::new();
        let a = payload(&mut w, Vec3::ZERO, 1.);
        let b = payload(&mut w, Vec3::Y, 1.);
        let handle = w
            .create_cable(CableDesc3d::new(local(a), local(b), 1.))
            .unwrap();
        (w, handle)
    };
    let (mut a, foreign) = make();
    let (mut b, local) = make();
    assert_eq!(foreign.constraint_id(), local.constraint_id());
    assert_eq!(foreign.extension_id(), local.extension_id());
    assert_eq!(b.remove_cable(&foreign), Err(PhysicsError::InvalidHandle));
    a.remove_cable(&foreign).unwrap();
    assert_eq!(b.remove_cable(&foreign), Err(PhysicsError::InvalidHandle));
    b.unregister_extension(local.extension_id()).unwrap();
    assert_eq!(b.remove_cable(&local), Err(PhysicsError::InvalidHandle));
    b.remove_user_constraint(local.constraint_id()).unwrap();
}
