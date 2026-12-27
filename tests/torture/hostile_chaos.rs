//! "Adversarial Numerics & Scale Torture": atomic rejection across every extension, degenerate
//! VHACD inputs, subnormal sweeps, hypersonic CCD impacts, 1000:1 mass ratios, and scale extremes.

use std::sync::Arc;

use baryx::character::{CharacterSettings3d, CharacterVirtual3d, UpdateSettings};
use baryx::d3::{
    BodyDesc3d, BodyId, BodyPose3d, Box3d, BuoyancySurface3d, CommandBuffer3d, CompoundChild3d,
    CompoundChildId, DigestMode, HalfSpace3d, InlineScheduler, JointDesc3d, JointFrame3d,
    MutableCompoundShape3d, Quat, ReconcilePolicy, Shape3d, ShapeDesc3d, SimdMode, SolverConfig,
    Sphere3d, Transform3, Vec3, VoxelGrid3d, World3d,
};
use baryx::ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};
use baryx::softbody::{SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d};
use baryx::vehicle::{
    MotorcycleController3d, MotorcycleDesc3d, MotorcycleInput3d, TrackedVehicleController3d,
    TrackedVehicleDesc3d, TrackedVehicleInput3d, VehicleController3d, VehicleDesc3d, VehicleInput,
    WheelCorrection3d,
};
use baryx::vhacd::{VhacdParams, decompose_mesh};

use crate::helpers::{
    assert_world_all_finite, boat_compound, cached_boat_hulls, four_wheel_car_desc,
    spawn_vehicle_chassis,
};
use crate::{DT, GRAVITY_3D};

#[test]
fn hostile_atomic_rejection_all_extensions() {
    let mut world = World3d::new();
    let floor = world
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.25, 0.0)))
        .unwrap();
    world
        .attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(25.0, 0.25, 25.0)).unwrap(),
            )),
        )
        .unwrap();

    // Boat mutable compound.
    let boat = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(-8.0, 1.0, 0.0)))
        .unwrap();
    let boat_desc = boat_compound(500.0);
    let boat_child = boat_desc.children().next().unwrap().0;
    let boat_handle = world.attach_mutable_compound(boat, &boat_desc).unwrap();

    // All three vehicles.
    let car_chassis = spawn_vehicle_chassis(
        &mut world,
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.85, 0.25, 1.55),
        500.0,
    );
    let mut car =
        VehicleController3d::register(&mut world, 301, car_chassis, four_wheel_car_desc()).unwrap();

    let bike_chassis = spawn_vehicle_chassis(
        &mut world,
        Vec3::new(4.0, 1.0, 0.0),
        Vec3::new(0.25, 0.3, 0.95),
        450.0,
    );
    let mut bike = MotorcycleController3d::register(
        &mut world,
        302,
        bike_chassis,
        MotorcycleDesc3d::default(),
    )
    .unwrap();

    let tank_chassis = spawn_vehicle_chassis(
        &mut world,
        Vec3::new(8.0, 1.0, 0.0),
        Vec3::new(1.0, 0.35, 1.6),
        650.0,
    );
    let mut tank = TrackedVehicleController3d::register(
        &mut world,
        303,
        tank_chassis,
        TrackedVehicleDesc3d::default(),
    )
    .unwrap();

    // Character.
    let mut character =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(-4.0, 1.0, 0.0)).unwrap();
    let mut cmds = CommandBuffer3d::new(0, 0, 1);

    // Ragdoll pool.
    let rag_asset = RagdollAsset3d::humanoid_preset().unwrap();
    let rag_origin = BodyPose3d::new(Vec3::new(14.0, 1.5, 0.0), Quat::IDENTITY);
    let mut ragdoll = RagdollPool3d::new(&mut world, rag_asset.clone(), 1, rag_origin).unwrap();
    let mut rag_poses = vec![rag_origin; rag_asset.bones().len()];
    rag_asset
        .write_bind_poses(rag_origin, &mut rag_poses)
        .unwrap();
    let rag_slot = ragdoll
        .spawn(&mut world, RagdollMode::Dynamic, &rag_poses, &rag_poses, DT)
        .unwrap();

    // Softbody.
    let sb_asset = SoftBodyAsset3d::cloth_grid(3, 3, 0.25, 0.05, 1e-5, 1e-3).unwrap();
    let mut softbody = SoftBodyController3d::new(
        sb_asset,
        BodyPose3d::new(Vec3::new(-12.0, 2.0, 0.0), Quat::IDENTITY),
        SoftBodyConfig3d::default(),
    )
    .unwrap();

    // Warm up one clean tick so contact/query caches exist.
    world.sync_queries().unwrap();
    car.prepare_step(&mut world, DT, VehicleInput::default())
        .unwrap();
    bike.prepare_step(&mut world, DT, MotorcycleInput3d::default())
        .unwrap();
    tank.prepare_step(&mut world, DT, TrackedVehicleInput3d::default())
        .unwrap();
    ragdoll.prepare_step(&mut world, DT).unwrap();
    softbody
        .prepare_step(&mut world, DT, &InlineScheduler)
        .unwrap();
    world
        .step_with_options(DT, &InlineScheduler, &ragdoll.collision_filter(), None)
        .unwrap();
    world.sync_queries().unwrap();

    let baseline_world = world.state_digest(DigestMode::ExactInternal).unwrap();
    let baseline_sb = softbody.state_digest();
    let baseline_char_pos = character.position();
    let baseline_car_w0 = car.wheel_state(&world, 0).unwrap();
    let baseline_bike = bike.telemetry(&world).unwrap();
    let baseline_tank = tank.telemetry(&world).unwrap();

    let assert_unchanged = |world: &World3d,
                            sb: &SoftBodyController3d,
                            ch: &CharacterVirtual3d,
                            car: &VehicleController3d,
                            bike: &MotorcycleController3d,
                            tank: &TrackedVehicleController3d,
                            label: &str| {
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            baseline_world,
            "{label}: world digest mutated on rejected hostile input"
        );
        assert_eq!(
            sb.state_digest(),
            baseline_sb,
            "{label}: softbody digest mutated on rejected hostile input"
        );
        assert_eq!(
            ch.position(),
            baseline_char_pos,
            "{label}: character position mutated"
        );
        assert_eq!(
            car.wheel_state(world, 0).unwrap(),
            baseline_car_w0,
            "{label}: car state mutated"
        );
        assert_eq!(
            bike.telemetry(world).unwrap(),
            baseline_bike,
            "{label}: bike state mutated"
        );
        assert_eq!(
            tank.telemetry(world).unwrap(),
            baseline_tank,
            "{label}: tank state mutated"
        );
    };

    let bad_scalars = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];

    // 1. SoftBodyController3d & asset/config hostile inputs.
    for s in bad_scalars {
        assert!(softbody.set_wind(Vec3::new(s, 0.0, 0.0)).is_err());
        assert!(
            softbody
                .set_particle_pin(0, Vec3::new(0.0, s, 0.0))
                .is_err()
        );
        assert!(
            softbody
                .attach_particle_to_body(0, car_chassis, Vec3::new(s, 0.0, 0.0))
                .is_err()
        );
        assert!(
            softbody
                .prepare_step(&mut world, s, &InlineScheduler)
                .is_err()
        );
        let mut rel = vec![Vec3::ZERO; softbody.particle_count()];
        assert!(
            softbody
                .read_positions_relative_to(Vec3::new(s, 0.0, 0.0), &mut rel)
                .is_err()
        );
        assert!(SoftBodyAsset3d::cloth_grid(3, 3, s, 0.1, 1e-5, 1e-3).is_err());
        assert!(SoftBodyAsset3d::tetrahedral_box(2, 2, 2, s, 0.1, 1e-5, 1e-5).is_err());
    }
    assert!(softbody.set_particle_pin(999, Vec3::ZERO).is_err());
    assert!(softbody.clear_particle_pin(999).is_err());
    assert!(
        softbody
            .attach_particle_to_body(999, car_chassis, Vec3::ZERO)
            .is_err()
    );
    assert!(
        softbody
            .attach_particle_to_body(0, BodyId::NULL, Vec3::ZERO)
            .is_err()
    );
    assert!(
        softbody
            .prepare_step(&mut world, 0.0, &InlineScheduler)
            .is_err()
    );
    assert!(
        softbody
            .prepare_step(&mut world, -DT, &InlineScheduler)
            .is_err()
    );
    assert!(
        softbody
            .prepare_step(&mut world, 1e4, &InlineScheduler)
            .is_err()
    );
    assert!(
        SoftBodyController3d::new(
            SoftBodyAsset3d::cloth_grid(2, 2, 0.2, 0.1, 1e-5, 1e-3).unwrap(),
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                substeps: 0,
                ..Default::default()
            },
        )
        .is_err()
    );
    assert_unchanged(
        &world,
        &softbody,
        &character,
        &car,
        &bike,
        &tank,
        "softbody-hostile",
    );

    // 2. VehicleController3d hostile inputs.
    for s in bad_scalars {
        assert!(
            car.prepare_step(&mut world, s, VehicleInput::default())
                .is_err()
        );
        assert!(
            car.prepare_step(
                &mut world,
                DT,
                VehicleInput {
                    throttle: s,
                    ..Default::default()
                }
            )
            .is_err()
        );
        assert!(
            car.prepare_step(
                &mut world,
                DT,
                VehicleInput {
                    steer: s,
                    ..Default::default()
                }
            )
            .is_err()
        );
        assert!(
            car.shift_origin(&mut world, Vec3::new(s, 0.0, 0.0))
                .is_err()
        );
        let bad_w = [WheelCorrection3d {
            spin_angle: s,
            angular_velocity: 0.0,
            compression: 0.0,
        }; 4];
        assert!(
            car.reconcile_state(
                &mut world,
                BodyPose3d::new(Vec3::Y, Quat::IDENTITY),
                Vec3::ZERO,
                Vec3::ZERO,
                &bad_w,
                ReconcilePolicy::default(),
            )
            .is_err()
        );
    }
    for bad_in in [
        VehicleInput {
            throttle: 1.5,
            ..Default::default()
        },
        VehicleInput {
            throttle: -0.1,
            ..Default::default()
        },
        VehicleInput {
            brake: 2.0,
            ..Default::default()
        },
        VehicleInput {
            handbrake: -0.5,
            ..Default::default()
        },
        VehicleInput {
            steer: 1.2,
            ..Default::default()
        },
    ] {
        assert!(car.prepare_step(&mut world, DT, bad_in).is_err());
    }
    assert!(
        car.prepare_step(&mut world, 0.0, VehicleInput::default())
            .is_err()
    );
    assert!(
        car.prepare_step(&mut world, -DT, VehicleInput::default())
            .is_err()
    );
    assert!(VehicleDesc3d::new(Vec::new()).validate().is_err());
    assert!(
        car.reconcile_state(
            &mut world,
            BodyPose3d::new(Vec3::Y, Quat::IDENTITY),
            Vec3::ZERO,
            Vec3::ZERO,
            &[WheelCorrection3d::default(); 2],
            ReconcilePolicy::default(),
        )
        .is_err()
    );
    assert!(
        car.reconcile_state(
            &mut world,
            BodyPose3d::new(Vec3::Y, Quat::IDENTITY),
            Vec3::ZERO,
            Vec3::ZERO,
            &[WheelCorrection3d {
                compression: -0.1,
                ..Default::default()
            }; 4],
            ReconcilePolicy::default(),
        )
        .is_err()
    );
    assert_unchanged(
        &world,
        &softbody,
        &character,
        &car,
        &bike,
        &tank,
        "car-hostile",
    );

    // 3. MotorcycleController3d & TrackedVehicleController3d hostile inputs.
    for s in bad_scalars {
        assert!(
            bike.set_input(
                &mut world,
                MotorcycleInput3d {
                    throttle: s,
                    brake: 0.0,
                    steer: 0.0
                }
            )
            .is_err()
        );
        assert!(
            bike.prepare_step(&mut world, s, MotorcycleInput3d::default())
                .is_err()
        );
        assert!(
            bike.shift_origin(&mut world, Vec3::new(0.0, s, 0.0))
                .is_err()
        );
        assert!(
            tank.set_input(
                &mut world,
                TrackedVehicleInput3d {
                    left_drive: s,
                    ..Default::default()
                }
            )
            .is_err()
        );
        assert!(
            tank.prepare_step(&mut world, s, TrackedVehicleInput3d::default())
                .is_err()
        );
        assert!(
            tank.shift_origin(&mut world, Vec3::new(0.0, 0.0, s))
                .is_err()
        );
    }
    assert!(
        bike.set_input(
            &mut world,
            MotorcycleInput3d {
                throttle: 2.0,
                brake: 0.0,
                steer: 0.0
            }
        )
        .is_err()
    );
    assert!(
        tank.set_input(
            &mut world,
            TrackedVehicleInput3d {
                left_drive: -1.5,
                right_drive: 0.0,
                left_brake: 0.0,
                right_brake: 0.0
            }
        )
        .is_err()
    );
    // Mismatched bank wheel speeds must be rejected by TrackedVehicleController3d::reconcile_state.
    let mut bad_track_wheels = vec![WheelCorrection3d::default(); 8];
    bad_track_wheels[1].angular_velocity = 5.0;
    let tank_pose = world.body_transform(tank_chassis).unwrap();
    assert!(
        tank.reconcile_state(
            &mut world,
            tank_pose,
            Vec3::ZERO,
            Vec3::ZERO,
            &bad_track_wheels,
            ReconcilePolicy::default(),
        )
        .is_err()
    );
    assert_unchanged(
        &world,
        &softbody,
        &character,
        &car,
        &bike,
        &tank,
        "bike-tank-hostile",
    );

    // 4. RagdollPool3d hostile inputs.
    for s in bad_scalars {
        let mut bad_poses = rag_poses.clone();
        bad_poses[0].p = Vec3::new(s, 1.0, 0.0);
        assert!(
            ragdoll
                .activate(
                    &mut world,
                    rag_slot,
                    RagdollMode::Dynamic,
                    &bad_poses,
                    &rag_poses,
                    DT
                )
                .is_err()
        );
        assert!(
            ragdoll
                .set_mode(
                    &mut world,
                    rag_slot,
                    RagdollMode::ActiveDrive {
                        stiffness: s,
                        damping: 10.0,
                        max_torque: 50.0,
                    },
                )
                .is_err()
        );
        assert!(ragdoll.prepare_step(&mut world, s).is_err());
    }
    assert!(
        ragdoll
            .set_mode(&mut world, 99, RagdollMode::Dynamic,)
            .is_err()
    );
    assert!(
        ragdoll
            .set_mode(
                &mut world,
                rag_slot,
                RagdollMode::ActiveDrive {
                    stiffness: -1.0,
                    damping: 10.0,
                    max_torque: 50.0,
                },
            )
            .is_err()
    );
    assert!(ragdoll.set_active_target(rag_slot, &[]).is_err());
    assert!(
        ragdoll
            .drive_kinematic(&mut world, rag_slot, &rag_poses, &rag_poses, DT)
            .is_err()
    );
    assert!(ragdoll.prepare_step(&mut world, 0.0).is_err());
    assert!(ragdoll.prepare_step(&mut world, -DT).is_err());
    assert_unchanged(
        &world,
        &softbody,
        &character,
        &car,
        &bike,
        &tank,
        "ragdoll-hostile",
    );

    // 5. CharacterVirtual3d hostile inputs.
    for s in bad_scalars {
        assert!(character.set_position(Vec3::new(s, 0.0, 0.0)).is_err());
        assert!(
            character
                .set_linear_velocity(Vec3::new(0.0, s, 0.0))
                .is_err()
        );
        assert!(
            character
                .set_relative_velocity(Vec3::new(0.0, 0.0, s))
                .is_err()
        );
        assert!(character.shift_origin(Vec3::new(s, 0.0, 0.0)).is_err());
        assert!(
            character
                .reconcile_state(
                    Vec3::new(s, 0.0, 0.0),
                    Vec3::ZERO,
                    ReconcilePolicy::default(),
                )
                .is_err()
        );
        assert!(
            character
                .reconcile_state(
                    baseline_char_pos,
                    Vec3::new(s, 0.0, 0.0),
                    ReconcilePolicy::default(),
                )
                .is_err()
        );
        let q = world.query_view().unwrap();
        assert!(character.walk_stairs(Vec3::new(s, 0.0, 0.0), &q).is_err());
        assert!(
            character
                .extended_update(s, GRAVITY_3D, UpdateSettings::default(), &q, &mut cmds)
                .is_err()
        );
        assert!(
            character
                .extended_update(
                    DT,
                    Vec3::new(s, -9.81, 0.0),
                    UpdateSettings::default(),
                    &q,
                    &mut cmds,
                )
                .is_err()
        );
    }
    {
        let mut other_char =
            CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::ZERO).unwrap();
        let foreign_shape_id = other_char
            .register_shape(Shape3d::Box(Box3d::try_new(Vec3::splat(0.25)).unwrap()))
            .unwrap();
        let q = world.query_view().unwrap();
        assert!(character.set_shape(foreign_shape_id, &q).is_err());
        assert!(
            character
                .extended_update(0.0, GRAVITY_3D, UpdateSettings::default(), &q, &mut cmds)
                .is_err()
        );
        assert!(
            character
                .extended_update(1e5, GRAVITY_3D, UpdateSettings::default(), &q, &mut cmds)
                .is_err()
        );
    }
    assert!(
        character
            .register_shape(Shape3d::HalfSpace(
                HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap()
            ))
            .is_err()
    );
    assert_unchanged(
        &world,
        &softbody,
        &character,
        &car,
        &bike,
        &tank,
        "character-hostile",
    );

    // 6. BuoyancySurface3d hostile inputs.
    for s in bad_scalars {
        assert!(BuoyancySurface3d::try_new(Vec3::new(s, 0.0, 0.0), Vec3::Y, 1000.0).is_err());
        assert!(BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::new(s, 1.0, 0.0), 1000.0).is_err());
        assert!(BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, s).is_err());
        let mut surf = BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, 1000.0).unwrap();
        assert!(surf.shift_origin(Vec3::new(s, 0.0, 0.0)).is_err());
        surf.linear_drag = s;
        assert!(world.apply_buoyancy_impulse(boat, &surf, DT).is_err());
        let good = BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, 1000.0).unwrap();
        assert!(world.apply_buoyancy_impulse(boat, &good, s).is_err());
    }
    assert!(BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::ZERO, 1000.0).is_err());
    assert!(BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, -10.0).is_err());
    let good_surf = BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, 1000.0).unwrap();
    assert!(world.apply_buoyancy_impulse(boat, &good_surf, 0.0).is_err());
    assert!(world.apply_buoyancy_impulse(boat, &good_surf, -DT).is_err());
    assert_unchanged(
        &world,
        &softbody,
        &character,
        &car,
        &bike,
        &tank,
        "buoyancy-hostile",
    );

    // 7. MutableCompoundShape3d & world compound hostile inputs.
    assert!(MutableCompoundShape3d::from_hulls(&[]).is_err());
    for s in bad_scalars {
        assert!(MutableCompoundShape3d::from_hulls_with_density(cached_boat_hulls(), s).is_err());
        let mut c = MutableCompoundShape3d::new();
        assert!(
            c.add_child(
                Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()),
                Transform3 {
                    p: Vec3::new(s, 0.0, 0.0),
                    q: Quat::IDENTITY,
                },
                1.0,
            )
            .is_err()
        );
        assert!(
            world
                .update_compound_child_transform(
                    boat_handle,
                    boat_child,
                    Transform3 {
                        p: Vec3::new(s, 0.0, 0.0),
                        q: Quat::IDENTITY,
                    },
                )
                .is_err()
        );
    }
    {
        let mut c = MutableCompoundShape3d::new();
        assert!(
            c.add_child_desc(CompoundChild3d::new(
                Shape3d::HalfSpace(HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap()),
                Transform3::IDENTITY,
                1.0,
            ))
            .is_err()
        );
        assert!(
            c.add_child(
                Shape3d::Voxels(Arc::new(
                    VoxelGrid3d::try_from_coords(Vec3::ONE, &[[0, 0, 0]]).unwrap()
                )),
                Transform3::IDENTITY,
                1.0,
            )
            .is_err()
        );
    }
    let stale_child = CompoundChildId {
        index: 999,
        generation: 1,
    };
    assert!(
        world
            .remove_compound_child(boat_handle, stale_child)
            .is_err()
    );
    assert!(
        world
            .add_compound_child(
                boat_handle,
                ShapeDesc3d::new(Shape3d::HalfSpace(
                    HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap()
                )),
            )
            .is_err()
    );
    assert_unchanged(
        &world,
        &softbody,
        &character,
        &car,
        &bike,
        &tank,
        "compound-hostile",
    );

    // Verify clean tick still runs normally after the entire hostile gauntlet.
    car.prepare_step(&mut world, DT, VehicleInput::default())
        .unwrap();
    bike.prepare_step(&mut world, DT, MotorcycleInput3d::default())
        .unwrap();
    tank.prepare_step(&mut world, DT, TrackedVehicleInput3d::default())
        .unwrap();
    ragdoll.prepare_step(&mut world, DT).unwrap();
    softbody
        .prepare_step(&mut world, DT, &InlineScheduler)
        .unwrap();
    world
        .step_with_options(DT, &InlineScheduler, &ragdoll.collision_filter(), None)
        .unwrap();
    assert_world_all_finite(&world, "post-hostile-recovery");
}

#[test]
fn hostile_vhacd_degenerate_and_extreme_meshes() {
    let default_params = VhacdParams {
        resolution: 16,
        max_convex_hulls: 4,
        ..Default::default()
    };

    // Empty & out-of-bounds.
    assert!(decompose_mesh(&[], &[], &default_params).is_err());
    assert!(decompose_mesh(&[Vec3::ZERO, Vec3::X, Vec3::Y], &[], &default_params).is_err());
    assert!(
        decompose_mesh(
            &[Vec3::ZERO, Vec3::X, Vec3::Y],
            &[[0, 1, 9]],
            &default_params
        )
        .is_err()
    );

    // Non-finite vertices.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let verts = [Vec3::new(bad, 0.0, 0.0), Vec3::X, Vec3::Y];
        assert!(decompose_mesh(&verts, &[[0, 1, 2]], &default_params).is_err());
    }

    // Collinear / zero-area / coincident triangles.
    let collinear = [Vec3::ZERO, Vec3::X, Vec3::X * 2.0];
    let _ = decompose_mesh(&collinear, &[[0, 1, 2]], &default_params);
    let coincident = [Vec3::ZERO, Vec3::ZERO, Vec3::ZERO];
    assert!(decompose_mesh(&coincident, &[[0, 1, 2]], &default_params).is_err());

    // Razor-thin sliver triangle (must not panic; if Ok, hulls must validate & cook).
    let sliver = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(10.0, 0.0, 0.0),
        Vec3::new(5.0, 1e-7, 0.0),
    ];
    if let Ok(out) = decompose_mesh(&sliver, &[[0, 1, 2]], &default_params) {
        for hull in &out.hulls {
            let s = Shape3d::ConvexHull(Arc::new(hull.clone()));
            s.validate().unwrap();
            assert!(s.compute_aabb(Transform3::IDENTITY).min.is_finite());
        }
        let _ = MutableCompoundShape3d::from_hulls(&out.hulls);
    }

    // Subnormal & huge coordinates (zero panics; if Ok, hulls must validate).
    for scale in [1e-35_f32, 1e6_f32, 1e20_f32, 1e35_f32] {
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        crate::helpers::append_box_mesh(
            &mut verts,
            &mut tris,
            Vec3::splat(-scale),
            Vec3::splat(scale),
        );
        if let Ok(out) = decompose_mesh(&verts, &tris, &default_params) {
            for hull in &out.hulls {
                let s = Shape3d::ConvexHull(Arc::new(hull.clone()));
                s.validate().unwrap();
                let aabb = s.compute_aabb(Transform3::IDENTITY);
                assert!(aabb.min.is_finite() && aabb.max.is_finite());
            }
        }
    }

    // Invalid VhacdParams.
    let cube_v = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z];
    let cube_t = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]];
    for bad_params in [
        VhacdParams {
            resolution: 0,
            ..Default::default()
        },
        VhacdParams {
            resolution: 512,
            ..Default::default()
        },
        VhacdParams {
            max_voxels: 0,
            ..Default::default()
        },
        VhacdParams {
            max_convex_hulls: 0,
            ..Default::default()
        },
        VhacdParams {
            concavity: f64::NAN,
            ..Default::default()
        },
        VhacdParams {
            concavity: -0.1,
            ..Default::default()
        },
        VhacdParams {
            convex_radius: f32::NAN,
            ..Default::default()
        },
        VhacdParams {
            convex_radius: -0.5,
            ..Default::default()
        },
    ] {
        assert!(decompose_mesh(&cube_v, &cube_t, &bad_params).is_err());
    }
}

#[test]
fn hostile_extreme_finite_numerics_speed_mass_ratio_and_scale() {
    // 1. Subnormal sweep (1e-35) across rigid + extensions + Scalar4 vs Auto bit-exact parity.
    let run_subnormal = |mode: SimdMode| {
        let cfg = SolverConfig {
            simd_mode: mode,
            ..Default::default()
        };
        let mut world = World3d::try_with_config(GRAVITY_3D, cfg).unwrap();
        let floor = world
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        world
            .attach_shape(
                floor,
                ShapeDesc3d::new(Shape3d::HalfSpace(
                    HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
                )),
            )
            .unwrap();

        let sub = 1e-35_f32;
        let mut bdesc = BodyDesc3d::dynamic_at(Vec3::new(sub, 0.5 + sub, -sub));
        bdesc.linear_velocity = Vec3::splat(sub);
        bdesc.angular_velocity = Vec3::new(-sub, sub, -sub);
        let body = world.create_body(bdesc).unwrap();
        world
            .attach_shape(
                body,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
            )
            .unwrap();

        let mut ch = CharacterVirtual3d::new(
            CharacterSettings3d::default(),
            Vec3::new(3.0 + sub, 0.85, sub),
        )
        .unwrap();
        let mut cmds = CommandBuffer3d::new(0, 0, 1);

        let mut sb = SoftBodyController3d::new(
            SoftBodyAsset3d::cloth_grid(3, 3, 0.25, 0.05, 1e-5, 1e-3).unwrap(),
            BodyPose3d::new(Vec3::new(-3.0, 2.0, sub), Quat::IDENTITY),
            SoftBodyConfig3d::default(),
        )
        .unwrap();
        sb.set_wind(Vec3::splat(sub)).unwrap();

        let mut surf =
            BuoyancySurface3d::try_new(Vec3::new(0.0, 0.4, 0.0), Vec3::Y, 1000.0).unwrap();
        surf.fluid_velocity = Vec3::splat(sub);
        surf.linear_drag = 1.0;

        for tick in 0..15u64 {
            world.apply_buoyancy_impulse(body, &surf, DT).unwrap();
            let q = world.sync_queries().unwrap();
            cmds.clear(tick);
            ch.set_relative_velocity(Vec3::splat(sub)).unwrap();
            ch.extended_update(DT, GRAVITY_3D, UpdateSettings::default(), &q, &mut cmds)
                .unwrap();
            world
                .apply_batch_ordered(core::slice::from_mut(&mut cmds))
                .unwrap();
            sb.prepare_step(&mut world, DT, &InlineScheduler).unwrap();
            world.step(DT).unwrap();
            assert_world_all_finite(&world, "subnormal-sweep");
        }
        (
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            sb.state_digest(),
        )
    };
    assert_eq!(
        run_subnormal(SimdMode::Scalar4),
        run_subnormal(SimdMode::Auto),
        "subnormal inputs must stay bit-exact across Scalar4 and Auto"
    );

    // 2. Hypersonic 1e4 m/s CCD bullets slamming into HalfSpace3d, VoxelGrid3d, VHACD hulls, and cloth.
    {
        let mut world = World3d::new();
        let hs = world
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -1.0, 0.0)))
            .unwrap();
        world
            .attach_shape(
                hs,
                ShapeDesc3d::new(Shape3d::HalfSpace(
                    HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
                )),
            )
            .unwrap();
        let vox = world
            .create_body(BodyDesc3d::static_at(Vec3::new(5.0, 0.0, -2.0)))
            .unwrap();
        let vox_grid = VoxelGrid3d::try_from_coords(
            Vec3::splat(1.0),
            &[
                [0, 0, 0],
                [0, 1, 0],
                [0, 2, 0],
                [0, 0, 1],
                [0, 1, 1],
                [0, 2, 1],
            ],
        )
        .unwrap();
        world
            .attach_shape(vox, ShapeDesc3d::new(Shape3d::Voxels(Arc::new(vox_grid))))
            .unwrap();

        let vhacd_target = world
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 1.0, 4.0)))
            .unwrap();
        world
            .attach_mutable_compound(vhacd_target, &boat_compound(500.0))
            .unwrap();

        let mut cloth = SoftBodyController3d::new(
            SoftBodyAsset3d::cloth_grid(4, 4, 0.25, 0.05, 1e-5, 1e-3).unwrap(),
            BodyPose3d::new(Vec3::new(-4.0, 1.8, -4.0), Quat::IDENTITY),
            SoftBodyConfig3d::default(),
        )
        .unwrap();

        let shots = [
            (Vec3::new(0.0, 5.0, 0.0), Vec3::new(0.0, -1e4, 0.0)), // into HalfSpace3d
            (Vec3::new(-2.0, 1.2, -1.0), Vec3::new(1e4, 0.0, 0.0)), // into VoxelGrid3d
            (Vec3::new(-6.0, 1.0, 4.0), Vec3::new(1e4, 0.0, 0.0)), // into VHACD compound
            (Vec3::new(-3.6, 1.4, -7.0), Vec3::new(0.0, 0.0, 1e4)), // through cloth
        ];
        for (pos, vel) in shots {
            let mut bd = BodyDesc3d::dynamic_at(pos);
            bd.is_bullet = true;
            bd.linear_velocity = vel;
            let id = world.create_body(bd).unwrap();
            world
                .attach_shape(
                    id,
                    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.2).unwrap())),
                )
                .unwrap();
        }
        for tick in 0..12u64 {
            cloth
                .prepare_step(&mut world, DT, &InlineScheduler)
                .unwrap();
            world.step(DT).unwrap();
            assert_world_all_finite(&world, &format!("hypersonic-tick-{tick}"));
            for p in cloth.particle_positions() {
                assert!(p.is_finite(), "non-finite cloth pos under 1e4 m/s bullet");
            }
            for v in cloth.particle_velocities() {
                assert!(v.is_finite(), "non-finite cloth vel under 1e4 m/s bullet");
            }
        }
    }

    // 3. 1000:1 mass ratio on breakable joints + attached softbody.
    {
        let mut world = World3d::new();
        let anchor = world
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, 6.0, 0.0)))
            .unwrap();
        let light = world
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 4.5, 0.0)))
            .unwrap();
        let mut light_s = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
        light_s.density = 1.0; // 1 m^3 -> 1 kg
        world.attach_shape(light, light_s).unwrap();

        let heavy = world
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 2.5, 0.0)))
            .unwrap();
        let mut heavy_s = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
        heavy_s.density = 1000.0; // 1 m^3 -> 1000 kg (1000:1 ratio)
        world.attach_shape(heavy, heavy_s).unwrap();

        world
            .create_joint(
                JointDesc3d::revolute(
                    anchor,
                    light,
                    JointFrame3d {
                        local_anchor_a: Vec3::ZERO,
                        local_anchor_b: Vec3::new(0.0, 1.5, 0.0),
                        ..Default::default()
                    },
                    None,
                    None,
                )
                .with_break_force(50_000.0),
            )
            .unwrap();
        world
            .create_joint(
                JointDesc3d::fixed(
                    light,
                    heavy,
                    JointFrame3d {
                        local_anchor_a: Vec3::new(0.0, -1.0, 0.0),
                        local_anchor_b: Vec3::new(0.0, 1.0, 0.0),
                        ..Default::default()
                    },
                )
                .with_break_force(15_000.0),
            )
            .unwrap();

        let mut cloth = SoftBodyController3d::new(
            SoftBodyAsset3d::cloth_grid(3, 3, 0.25, 0.05, 1e-5, 1e-3).unwrap(),
            BodyPose3d::new(Vec3::new(0.5, 4.5, 0.0), Quat::IDENTITY),
            SoftBodyConfig3d::default(),
        )
        .unwrap();
        cloth
            .attach_particle_to_body(0, light, Vec3::new(0.5, 0.0, 0.0))
            .unwrap();
        cloth.clear_particle_pin(1).unwrap();
        cloth.clear_particle_pin(2).unwrap();

        for tick in 0..40u64 {
            cloth
                .prepare_step(&mut world, DT, &InlineScheduler)
                .unwrap();
            world.step(DT).unwrap();
            assert_world_all_finite(&world, &format!("mass-ratio-1000-tick-{tick}"));
            for p in cloth.particle_positions() {
                assert!(p.is_finite());
            }
        }
    }

    // 4. Extreme scale disparity: 1e-2 m tiny bodies/cloth colliding against 1e3 m mega-slab.
    {
        let mut world = World3d::new();
        let mega = world
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -1000.0, 0.0)))
            .unwrap();
        world
            .attach_shape(
                mega,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(1000.0, 1000.0, 1000.0)).unwrap(),
                )),
            )
            .unwrap();

        for i in 0..4 {
            let tiny = world
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(
                    (i as f32) * 0.05,
                    0.05 + (i as f32) * 0.02,
                    0.0,
                )))
                .unwrap();
            world
                .attach_shape(
                    tiny,
                    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.01).unwrap())),
                )
                .unwrap();
        }
        let mut mini_cloth = SoftBodyController3d::new(
            SoftBodyAsset3d::cloth_grid(3, 3, 0.02, 0.005, 1e-4, 1e-3).unwrap(),
            BodyPose3d::new(Vec3::new(0.5, 0.08, 0.0), Quat::IDENTITY),
            SoftBodyConfig3d::default(),
        )
        .unwrap();
        mini_cloth.clear_particle_pin(1).unwrap();

        for tick in 0..30u64 {
            mini_cloth
                .prepare_step(&mut world, DT, &InlineScheduler)
                .unwrap();
            world.step(DT).unwrap();
            assert_world_all_finite(&world, &format!("extreme-scale-tick-{tick}"));
            for p in mini_cloth.particle_positions() {
                assert!(p.is_finite());
            }
        }
    }
}
