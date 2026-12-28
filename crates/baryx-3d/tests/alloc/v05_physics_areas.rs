//! Persistent area loads, read-only command replay, and rollback.
use baryx_3d::*;

const DT: f32 = 1. / 120.;

fn cube() -> Shape3d {
    Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())
}

fn body<P: WorldPos3>(world: &mut World3dCore<P>, desc: BodyDesc3d<P>, density: f32) -> BodyId {
    let id = world.create_body(desc).unwrap();
    let mut shape = ShapeDesc3d::new(cube());
    shape.density = density;
    world.attach_shape(id, shape).unwrap();
    id
}

fn box_area<P: WorldPos3>(position: P, half_extents: Vec3) -> PhysicsAreaDesc3d<P> {
    PhysicsAreaDesc3d {
        pose: BodyPose3d::new(position, Quat::IDENTITY),
        shape: PhysicsAreaShape3d::Box { half_extents },
        ..Default::default()
    }
}

#[test]
fn priority_and_exclusive_zero_g_and_planetary_gravity() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut world = World3d::new();
    world.set_gravity(-Vec3::Y * 8.).unwrap();
    let mut desc = BodyDesc3d::dynamic_at(Vec3::ZERO);
    desc.gravity_scale = 2.;
    let room = body(&mut world, desc, 1.);
    let orbit = body(&mut world, BodyDesc3d::dynamic_at(Vec3::X * 6.), 1.);
    let ordinary = body(&mut world, BodyDesc3d::dynamic_at(Vec3::Z * 25.), 1.);
    let idle = body(&mut world, BodyDesc3d::dynamic_at(Vec3::Y * 10.), 1.);
    world.set_body_sleeping(idle, true).unwrap();
    let mut areas = PhysicsAreaSystem3d::with_capacity(5);
    areas
        .add_area(PhysicsAreaDesc3d {
            shape: PhysicsAreaShape3d::Sphere { radius: 8. },
            gravity: AreaGravityMode3d::PointGravity {
                center_local: Vec3::ZERO,
                acceleration: 40.,
                falloff_radius: 6.,
                max_acceleration: 4.,
            },
            ..Default::default()
        })
        .unwrap();
    let zero = areas
        .add_area(PhysicsAreaDesc3d {
            gravity: AreaGravityMode3d::Override(Vec3::ZERO),
            priority: 10,
            exclusive: true,
            ..box_area(Vec3::ZERO, Vec3::splat(2.))
        })
        .unwrap();
    areas
        .add_area(PhysicsAreaDesc3d {
            gravity: AreaGravityMode3d::Override(Vec3::Y * 50.),
            priority: 10,
            ..box_area(Vec3::ZERO, Vec3::splat(2.))
        })
        .unwrap();
    areas
        .add_area(PhysicsAreaDesc3d {
            linear_force: Vec3::Z * 100.,
            priority: -1,
            ..box_area(Vec3::ZERO, Vec3::splat(3.))
        })
        .unwrap();
    let weak = areas
        .add_area(PhysicsAreaDesc3d {
            linear_force: Vec3::X * 0.01,
            ..box_area(Vec3::Y * 10., Vec3::ONE)
        })
        .unwrap();
    assert_eq!(areas.apply(&mut world, DT).unwrap(), 2);
    assert_eq!(world.is_body_awake(idle), Some(false));
    world.step(DT).unwrap();
    assert_eq!(world.body_velocity(room).unwrap().0, Vec3::ZERO);
    assert_eq!(world.body_gravity_scale(room), Some(2.));
    let v = world.body_velocity(orbit).unwrap().0;
    assert!((v.x + 4. * DT).abs() < 1e-6);
    assert!((v.y + 8. * DT).abs() < 1e-6);
    assert!(world.body_velocity(ordinary).unwrap().0.y < 0.);

    let mut invalid = areas.area(weak).unwrap().clone();
    invalid.shape = PhysicsAreaShape3d::Sphere { radius: f32::NAN };
    assert_eq!(
        areas.set_area_desc(weak, invalid),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(areas.area(weak).unwrap().linear_force, Vec3::X * 0.01);
    let mut strong = areas.area(weak).unwrap().clone();
    strong.linear_force = Vec3::X * 20.;
    areas.set_area_desc(weak, strong).unwrap();
    areas.set_area_enabled(zero, false).unwrap();
    areas.apply(&mut world, DT).unwrap();
    assert_eq!(world.is_body_awake(idle), Some(true));
    world.step(DT).unwrap();
    assert!(world.body_velocity(room).unwrap().0.y > 0.);
    assert_eq!(world.body_gravity_scale(room), Some(2.));
}

#[test]
fn bounded_water_pool_buoyancy_and_wind_tunnel() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut world = World3d::new();
    let floater = body(&mut world, BodyDesc3d::dynamic_at(Vec3::Y * 0.25), 500.);
    let outside = body(&mut world, BodyDesc3d::dynamic_at(Vec3::X * -10.), 500.);
    let mut desc = BodyDesc3d::dynamic_at(Vec3::X * 10.);
    desc.gravity_scale = 0.;
    let flyer = body(&mut world, desc, 1.);
    let mut areas = PhysicsAreaSystem3d::new();
    areas
        .add_area(PhysicsAreaDesc3d {
            buoyancy: Some(AreaBuoyancy3d {
                linear_drag: 4.,
                angular_drag: 3.,
                quadratic_drag: 0.7,
                surface_offset_local: 2.,
                ..Default::default()
            }),
            ..box_area(-Vec3::Y * 2., Vec3::new(4., 2., 4.))
        })
        .unwrap();
    areas
        .add_area(PhysicsAreaDesc3d {
            wind: Some(AreaWind3d {
                velocity: Vec3::X * 3.,
                air_density: 1.2,
                drag_coefficient: 1.,
                gust_amplitude: Vec3::X * 0.1,
            }),
            ..box_area(Vec3::X * 20., Vec3::new(12., 2., 2.))
        })
        .unwrap();
    assert_eq!(areas.apply(&mut world, DT).unwrap(), 2);
    world.step(DT).unwrap();
    for _ in 0..479 {
        areas.apply(&mut world, DT).unwrap();
        world.step(DT).unwrap();
    }
    let draft = world.body_transform(floater).unwrap().p.y;
    assert!(draft.abs() < 0.003, "draft {draft}");
    assert!(world.body_velocity(floater).unwrap().0.length() < 0.01);
    assert!(world.body_transform(outside).unwrap().p.y < -30.);
    assert_eq!(world.body_transform(outside).unwrap().p.x, -10.);
    assert!(world.body_transform(flyer).unwrap().p.x > 15.);
    assert!(world.body_velocity(flyer).unwrap().0.x > 0.);
}

#[cfg(feature = "std")]
#[test]
fn evaluate_to_commands_matches_apply_and_zero_steady_state_allocs() {
    crate::measure();
    // Preserve the isolated-process audit and also run it in the shared process.
    const TEST: &str =
        "v05_physics_areas::evaluate_to_commands_matches_apply_and_zero_steady_state_allocs";
    const CHILD: &str = "BARYX_AREA_ALLOC_AUDIT";
    if std::env::var_os("NEXTEST").is_none() && std::env::var_os(CHILD).is_none() {
        assert!(
            std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--test-threads=1", "--exact", TEST])
                .env(CHILD, "1")
                .status()
                .unwrap()
                .success()
        );
    }

    fn scene(mode: SimdMode) -> (World3d, PhysicsAreaSystem3d) {
        let mut world = World3d::new();
        let config = SolverConfig {
            simd_mode: mode,
            min_parallel_color_constraints: 1,
            ..*world.config()
        };
        world.set_config(config).unwrap();
        for i in 0..12 {
            let x = i as f32 * 2. - 11.;
            let id = body(
                &mut world,
                BodyDesc3d::dynamic_at(Vec3::new(x, 0.45, 0.)),
                1.,
            );
            body(
                &mut world,
                BodyDesc3d::static_at(Vec3::new(x, -0.5, 0.)),
                1.,
            );
            world.set_body_angular_velocity(id, Vec3::X * 0.1).unwrap();
        }
        let mut areas = PhysicsAreaSystem3d::new();
        areas
            .add_area(PhysicsAreaDesc3d {
                shape: PhysicsAreaShape3d::Cylinder {
                    half_height: 3.,
                    radius: 14.,
                },
                gravity: AreaGravityMode3d::Additive(Vec3::new(0.05, 0.75, 0.)),
                linear_damping: 0.8,
                angular_damping: 0.6,
                wind: Some(AreaWind3d {
                    velocity: Vec3::X,
                    air_density: 1.2,
                    drag_coefficient: 0.5,
                    gust_amplitude: Vec3::Z * 0.1,
                }),
                buoyancy: Some(AreaBuoyancy3d {
                    fluid_density: 0.5,
                    linear_drag: 0.4,
                    angular_drag: 0.2,
                    quadratic_drag: 0.3,
                    surface_offset_local: 0.75,
                    ..Default::default()
                }),
                ..Default::default()
            })
            .unwrap();
        world.sync_queries().unwrap();
        (world, areas)
    }

    let (mut direct, mut a) = scene(SimdMode::Scalar4);
    let (mut replay, mut b) = scene(SimdMode::Scalar4);
    let mut commands = [CommandBuffer3d::default()];
    let mut snapshot = PhysicsAreaState3d::default();
    let mut tick = |audit: bool| {
        let before = crate::ALLOC.counts();
        let n = a.apply(&mut direct, DT).unwrap();
        let applied = crate::ALLOC.counts();
        let evaluated = b
            .evaluate_to_commands(
                &replay.query_view().unwrap(),
                replay.gravity(),
                DT,
                &mut commands[0],
            )
            .unwrap();
        let commanded = crate::ALLOC.counts();
        a.capture_state(&mut snapshot);
        b.restore_state(&snapshot).unwrap();
        if audit {
            assert_eq!(before, applied, "direct loads");
            assert_eq!(applied, commanded, "command evaluation");
            assert_eq!(commanded, crate::ALLOC.counts(), "area rollback");
        }
        assert_eq!(n, 12);
        assert_eq!(evaluated, n);
        replay.apply_batch_ordered(&mut commands).unwrap();
        assert_eq!(
            direct.state_digest(DigestMode::ExactInternal).unwrap(),
            replay.state_digest(DigestMode::ExactInternal).unwrap()
        );
        direct.step(DT).unwrap();
        replay.step(DT).unwrap();
        assert_eq!(
            direct.state_digest(DigestMode::ExactInternal).unwrap(),
            replay.state_digest(DigestMode::ExactInternal).unwrap()
        );
    };
    for i in 0..12 {
        tick(i >= 3);
    }
    let expected = direct.state_digest(DigestMode::ExactInternal).unwrap();
    for mode in [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        for workers in 1..=16 {
            let scheduler = ScopedThreadScheduler::new(workers);
            let (mut world, mut areas) = scene(mode);
            for _ in 0..12 {
                areas.apply(&mut world, DT).unwrap();
                world.step_with_scheduler(DT, &scheduler).unwrap();
            }
            assert_eq!(
                world.state_digest(DigestMode::ExactInternal).unwrap(),
                expected,
                "{mode:?} with {workers} workers"
            );
        }
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn shift_origin_f64_and_snapshot_rollback_bit_exact() {
    #[cfg(feature = "std")]
    crate::measure();
    fn run(origin: DVec3) -> [u8; 32] {
        let mut world = World3dF64::new();
        body(
            &mut world,
            BodyDesc3d::dynamic_at(origin + DVec3::Y * (1. / 1024.)),
            500.,
        );
        let mut areas = PhysicsAreaSystem3dF64::new();
        let id = areas
            .add_area(PhysicsAreaDesc3d {
                buoyancy: Some(AreaBuoyancy3d {
                    linear_drag: 3.,
                    ..Default::default()
                }),
                gravity: AreaGravityMode3d::PointGravity {
                    center_local: -Vec3::Y,
                    acceleration: 1.,
                    falloff_radius: 1.,
                    max_acceleration: 2.,
                },
                ..box_area(origin, Vec3::splat(3.))
            })
            .unwrap();
        assert_eq!(areas.apply(&mut world, DT).unwrap(), 1);
        world.shift_origin(origin).unwrap();
        areas.shift_origin(origin).unwrap();
        assert_eq!(areas.area(id).unwrap().pose.p, DVec3::ZERO);
        world.step(DT).unwrap();
        let mut world_state = World3dF64Snapshot::default();
        let mut area_state = PhysicsAreaState3d::default();
        world.capture_snapshot(&mut world_state);
        areas.capture_state(&mut area_state);
        let advance = |world: &mut World3dF64, areas: &mut PhysicsAreaSystem3dF64| {
            let new_id = areas
                .add_area(PhysicsAreaDesc3d {
                    enabled: false,
                    ..Default::default()
                })
                .unwrap();
            for _ in 0..32 {
                assert_eq!(areas.apply(world, DT).unwrap(), 1);
                world.step(DT).unwrap();
            }
            (
                new_id,
                world.state_digest(DigestMode::ExactInternal).unwrap(),
            )
        };
        let (added, expected) = advance(&mut world, &mut areas);
        areas
            .set_area_pose(id, BodyPose3d::new(DVec3::X, Quat::IDENTITY))
            .unwrap();
        areas.remove_area(id).unwrap();
        areas.clear();
        world.restore_snapshot(&world_state).unwrap();
        areas.restore_state(&area_state).unwrap();
        assert_eq!(areas.area_count(), 1);
        assert_eq!(advance(&mut world, &mut areas), (added, expected));
        expected
    }
    assert_eq!(
        run(DVec3::ZERO),
        run(DVec3::new(100_000_000., -100_000_000., 100_000_000.))
    );
}

#[test]
fn buoyancy_rejects_nonfinite_external_center_and_invalid_fraction() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut world = World3d::new();
    let id = body(&mut world, BodyDesc3d::dynamic_at(Vec3::ZERO), 500.);
    let surface = BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, 1000.).unwrap();
    let valid = world.query_buoyancy(id, &surface).unwrap();
    let before = world.state_digest(DigestMode::ExactInternal).unwrap();
    for (center, fraction, error) in [
        (
            Vec3::splat(f32::INFINITY),
            valid.submerged_fraction,
            PhysicsError::NonFinite,
        ),
        (
            Vec3::splat(f32::NAN),
            valid.submerged_fraction,
            PhysicsError::NonFinite,
        ),
        (valid.center_of_buoyancy, f32::NAN, PhysicsError::NonFinite),
        (
            valid.center_of_buoyancy,
            -0.01,
            PhysicsError::InvalidParameter,
        ),
        (
            valid.center_of_buoyancy,
            1.01,
            PhysicsError::InvalidParameter,
        ),
    ] {
        let sample = BuoyancyResult3d {
            center_of_buoyancy: center,
            submerged_fraction: fraction,
            ..valid
        };
        assert_eq!(
            world.apply_buoyancy_with_options(
                id,
                sample,
                &surface,
                DT,
                BuoyancyWakePolicy::PreserveSleep,
                0.
            ),
            Err(error)
        );
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            before
        );
    }
}

#[test]
fn two_ms2_wind_wakes_sleeper() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::new();
    let id = body(&mut w, BodyDesc3d::dynamic_at(Vec3::ZERO), 1.);
    w.set_body_sleeping(id, true).unwrap();
    let mut areas = PhysicsAreaSystem3d::new();
    areas
        .add_area(PhysicsAreaDesc3d {
            wind: Some(AreaWind3d {
                velocity: Vec3::X * 2.,
                air_density: 1.,
                drag_coefficient: 1.,
                gust_amplitude: Vec3::ZERO,
            }),
            ..box_area(Vec3::ZERO, Vec3::splat(2.))
        })
        .unwrap();
    areas.apply(&mut w, DT).unwrap();
    assert_eq!(w.is_body_awake(id), Some(true));
}

#[test]
fn downward_area_allows_supported_sleep() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::new();
    body(&mut w, BodyDesc3d::static_at(-Vec3::Y), 1.);
    let id = body(&mut w, BodyDesc3d::dynamic_at(Vec3::ZERO), 10.);
    let mut areas = PhysicsAreaSystem3d::new();
    areas
        .add_area(PhysicsAreaDesc3d {
            gravity: AreaGravityMode3d::Additive(-Vec3::Y * 2.),
            ..box_area(Vec3::ZERO, Vec3::splat(2.))
        })
        .unwrap();
    for tick in 0..360 {
        areas.apply(&mut w, DT).unwrap();
        w.step(DT).unwrap();
        if tick >= 220 {
            assert_eq!(w.is_body_awake(id), Some(false));
        }
    }
}
