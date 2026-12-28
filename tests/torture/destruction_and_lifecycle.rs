//! "Rug-Pull Torture": mid-step destruction, disabling, shape replacement, compound child removal,
//! voxel excavation, rollback resurrection, and 2D/2D-f64 one-way chain drop + `BARYXWLD` forks.

use crate::helpers::HostState;
use baryx::character::{CharacterSettings3d, CharacterVirtual3d, GroundState, UpdateSettings};
use baryx::d3::{
    BodyDesc3d, BodyPose3d, Box3d, CommandBuffer3d, DigestMode, InlineScheduler,
    MutableCompoundShape3d, PhysicsError, Quat, RollbackRing, Shape3d, ShapeDesc3d, Sphere3d,
    Transform3, Vec3, VoxelGrid3d, World3d, World3dSnapshot,
};
use baryx::ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};
use baryx::softbody::{SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d};
use baryx::vehicle::{VehicleController3d, VehicleInput};
use std::sync::Arc;

use crate::helpers::{assert_world_all_finite, four_wheel_car_desc, spawn_vehicle_chassis};
use crate::{DT, GRAVITY_3D};

#[test]
fn rug_pull_support_under_character_vehicle_and_softbody() {
    let mut world = World3d::new();

    // Compound support slab under standing character & rolling vehicle.
    let support_body = world
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.25, 0.0)))
        .unwrap();
    let mut support_compound = MutableCompoundShape3d::new();
    let char_tile = support_compound
        .add_child(
            Shape3d::Box(Box3d::try_new(Vec3::new(2.0, 0.25, 2.0)).unwrap()),
            Transform3 {
                p: Vec3::new(0.0, 0.0, 0.0),
                q: Quat::IDENTITY,
            },
            1.0,
        )
        .unwrap();
    let car_tile = support_compound
        .add_child(
            Shape3d::Box(Box3d::try_new(Vec3::new(4.0, 0.25, 4.0)).unwrap()),
            Transform3 {
                p: Vec3::new(8.0, 0.0, 0.0),
                q: Quat::IDENTITY,
            },
            1.0,
        )
        .unwrap();
    let support_handle = world
        .attach_mutable_compound(support_body, &support_compound)
        .unwrap();

    // Secondary support body under softbody cloth + replaceable shape under character fallback.
    let lower_support = world
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -1.6, 0.0)))
        .unwrap();
    let lower_shape = world
        .attach_shape(
            lower_support,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(14.0, 0.25, 6.0)).unwrap(),
            )),
        )
        .unwrap();

    // Dynamic anchor body to which softbody cloth corner is pinned.
    let anchor_body = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(-6.0, 1.5, 0.0)))
        .unwrap();
    world
        .attach_shape(
            anchor_body,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap())),
        )
        .unwrap();
    let cloth_floor = world
        .create_body(BodyDesc3d::static_at(Vec3::new(-6.0, -0.25, 0.0)))
        .unwrap();
    world
        .attach_shape(
            cloth_floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(3.0, 0.25, 3.0)).unwrap(),
            )),
        )
        .unwrap();

    // Register CharacterVirtual3d, VehicleController3d, and SoftBodyController3d.
    let mut character =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.0, 0.82, 0.0)).unwrap();
    let mut char_cmds = CommandBuffer3d::new(0, 0, 1);

    let car_chassis = spawn_vehicle_chassis(
        &mut world,
        Vec3::new(8.0, 0.85, 0.0),
        Vec3::new(0.85, 0.25, 1.55),
        500.0,
    );
    let mut car =
        VehicleController3d::register(&mut world, 12, car_chassis, four_wheel_car_desc()).unwrap();

    let cloth_asset = SoftBodyAsset3d::cloth_grid(4, 4, 0.25, 0.05, 1e-5, 1e-3).unwrap();
    let mut cloth = SoftBodyController3d::new(
        cloth_asset,
        BodyPose3d::new(Vec3::new(-6.0, 1.5, 0.0), Quat::IDENTITY),
        SoftBodyConfig3d::default(),
    )
    .unwrap();
    cloth
        .attach_particle_to_body(0, anchor_body, Vec3::ZERO)
        .unwrap();
    for idx in 1..4 {
        cloth.clear_particle_pin(idx).unwrap();
    }

    // Settle all three on their respective supports.
    for tick in 0..10u64 {
        let q = world.sync_queries().unwrap();
        char_cmds.clear(tick);
        character.set_relative_velocity(Vec3::ZERO).unwrap();
        character
            .extended_update(
                DT,
                GRAVITY_3D,
                UpdateSettings::default(),
                &q,
                &mut char_cmds,
            )
            .unwrap();
        world
            .apply_batch_ordered(core::slice::from_mut(&mut char_cmds))
            .unwrap();
        car.prepare_step(&mut world, DT, VehicleInput::default())
            .unwrap();
        cloth
            .prepare_step(&mut world, DT, &InlineScheduler)
            .unwrap();
        world.step(DT).unwrap();
    }
    assert_eq!(character.ground_state(), GroundState::OnGround);
    assert_eq!(character.ground_body(), Some(support_body));
    assert!(
        (0..4).any(|i| car.wheel_state(&world, i).unwrap().grounded),
        "car should be grounded on its compound tile"
    );

    // Mode A: remove_compound_child directly underneath standing character and rolling car wheels.
    world
        .remove_compound_child(support_handle, char_tile)
        .unwrap();
    world
        .remove_compound_child(support_handle, car_tile)
        .unwrap();
    let q = world.sync_queries().unwrap();
    character.update_ground_velocity(&q).unwrap();
    char_cmds.clear(100);
    character
        .extended_update(
            DT,
            GRAVITY_3D,
            UpdateSettings::default(),
            &q,
            &mut char_cmds,
        )
        .unwrap();
    assert_eq!(
        character.ground_state(),
        GroundState::InAir,
        "character must cleanly transition to InAir after compound child removal"
    );
    world
        .apply_batch_ordered(core::slice::from_mut(&mut char_cmds))
        .unwrap();
    car.prepare_step(
        &mut world,
        DT,
        VehicleInput {
            throttle: 0.4,
            ..Default::default()
        },
    )
    .unwrap();
    for i in 0..4 {
        assert!(
            !car.wheel_state(&world, i).unwrap().grounded,
            "car wheel {i} should become ungrounded after removing its support child"
        );
    }
    cloth
        .prepare_step(&mut world, DT, &InlineScheduler)
        .unwrap();
    world.step(DT).unwrap();
    assert_world_all_finite(&world, "rug-pull-mode-a");

    // Let character and car land on lower_support, then exercise Mode B (disable) & Mode C (replace_shape).
    for tick in 101..155u64 {
        let q = world.sync_queries().unwrap();
        char_cmds.clear(tick);
        let vy = character.relative_velocity().y;
        character
            .set_relative_velocity(Vec3::new(0.0, vy, 0.0))
            .unwrap();
        character
            .extended_update(
                DT,
                GRAVITY_3D,
                UpdateSettings::default(),
                &q,
                &mut char_cmds,
            )
            .unwrap();
        world
            .apply_batch_ordered(core::slice::from_mut(&mut char_cmds))
            .unwrap();
        car.prepare_step(&mut world, DT, VehicleInput::default())
            .unwrap();
        cloth
            .prepare_step(&mut world, DT, &InlineScheduler)
            .unwrap();
        world.step(DT).unwrap();
    }
    assert_eq!(character.ground_body(), Some(lower_support));

    // Mode B: disable lower_support + disable softbody-pinned anchor_body.
    world.set_body_enabled(lower_support, false).unwrap();
    world.set_body_enabled(anchor_body, false).unwrap();

    // Softbody pinned to disabled anchor must fail atomically with InvalidParameter.
    let world_before = world.state_digest(DigestMode::ExactInternal).unwrap();
    let cloth_before = cloth.state_digest();
    assert_eq!(
        cloth.prepare_step(&mut world, DT, &InlineScheduler),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        world_before
    );
    assert_eq!(cloth.state_digest(), cloth_before);

    // Character & vehicle handle disabled lower_support gracefully without panic or NaN.
    let q = world.sync_queries().unwrap();
    character.update_ground_velocity(&q).unwrap();
    char_cmds.clear(200);
    character
        .extended_update(
            DT,
            GRAVITY_3D,
            UpdateSettings::default(),
            &q,
            &mut char_cmds,
        )
        .unwrap();
    assert_eq!(character.ground_state(), GroundState::InAir);

    // Re-enable both, land again, then Mode C: replace_shape shrinks lower_support away.
    world.set_body_enabled(lower_support, true).unwrap();
    world.set_body_enabled(anchor_body, true).unwrap();
    world
        .replace_shape(
            lower_shape,
            Shape3d::Box(Box3d::try_new(Vec3::new(0.1, 0.1, 0.1)).unwrap()),
        )
        .unwrap();
    let q = world.sync_queries().unwrap();
    char_cmds.clear(201);
    character
        .extended_update(
            DT,
            GRAVITY_3D,
            UpdateSettings::default(),
            &q,
            &mut char_cmds,
        )
        .unwrap();
    world
        .apply_batch_ordered(core::slice::from_mut(&mut char_cmds))
        .unwrap();
    car.prepare_step(&mut world, DT, VehicleInput::default())
        .unwrap();
    cloth
        .prepare_step(&mut world, DT, &InlineScheduler)
        .unwrap();
    world.step(DT).unwrap();
    assert_world_all_finite(&world, "rug-pull-mode-c");

    // Mode D: destroy lower_support, cloth_floor, AND softbody-pinned anchor_body!
    world.destroy_body(lower_support).unwrap();
    world.destroy_body(cloth_floor).unwrap();
    world.destroy_body(anchor_body).unwrap();

    // Softbody pinned to destroyed anchor must fail atomically with InvalidHandle.
    let world_before_d = world.state_digest(DigestMode::ExactInternal).unwrap();
    let cloth_before_d = cloth.state_digest();
    assert_eq!(
        cloth.prepare_step(&mut world, DT, &InlineScheduler),
        Err(PhysicsError::InvalidHandle)
    );
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        world_before_d
    );
    assert_eq!(cloth.state_digest(), cloth_before_d);

    // Clear the dangling pin -> softbody, character, and vehicle all step cleanly!
    cloth.clear_particle_pin(0).unwrap();
    let q = world.sync_queries().unwrap();
    character.update_ground_velocity(&q).unwrap();
    char_cmds.clear(202);
    character
        .extended_update(
            DT,
            GRAVITY_3D,
            UpdateSettings::default(),
            &q,
            &mut char_cmds,
        )
        .unwrap();
    world
        .apply_batch_ordered(core::slice::from_mut(&mut char_cmds))
        .unwrap();
    car.prepare_step(&mut world, DT, VehicleInput::default())
        .unwrap();
    cloth
        .prepare_step(&mut world, DT, &InlineScheduler)
        .unwrap();
    world.step(DT).unwrap();
    assert_world_all_finite(&world, "rug-pull-mode-d");
    for p in cloth.particle_positions() {
        assert!(p.is_finite());
    }

    // Mode E: Character inner kinematic proxy disabled & destroyed mid-run -> atomic rejection.
    let proxy = world
        .create_body(BodyDesc3d::kinematic_at(Vec3::new(15.0, 2.0, 0.0)))
        .unwrap();
    world
        .attach_shape(
            proxy,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.3).unwrap())),
        )
        .unwrap();
    let proxy_settings = CharacterSettings3d {
        enable_inner_body: Some(proxy),
        ..Default::default()
    };
    let mut proxy_char =
        CharacterVirtual3d::new(proxy_settings, Vec3::new(15.0, 2.0, 0.0)).unwrap();
    let pos_saved = proxy_char.position();

    world.set_body_enabled(proxy, false).unwrap();
    let q = world.sync_queries().unwrap();
    let mut proxy_cmds = CommandBuffer3d::new(0, 0, 1);
    assert_eq!(
        proxy_char.extended_update(
            DT,
            GRAVITY_3D,
            UpdateSettings::default(),
            &q,
            &mut proxy_cmds,
        ),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        proxy_char.sync_inner_body(&q, &mut proxy_cmds),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(proxy_char.position(), pos_saved);

    world.destroy_body(proxy).unwrap();
    let q = world.sync_queries().unwrap();
    assert_eq!(
        proxy_char.extended_update(
            DT,
            GRAVITY_3D,
            UpdateSettings::default(),
            &q,
            &mut proxy_cmds,
        ),
        Err(PhysicsError::InvalidHandle)
    );
    assert_eq!(proxy_char.position(), pos_saved);
}

fn build_voxel_slab(excavated: bool) -> Arc<VoxelGrid3d> {
    let mut coords = Vec::new();
    for x in 0..16u32 {
        for z in 0..16u32 {
            if excavated && (4..12).contains(&x) && (4..12).contains(&z) {
                continue;
            }
            coords.push([x, 0, z]);
        }
    }
    Arc::new(VoxelGrid3d::try_from_coords(Vec3::new(1.0, 0.5, 1.0), &coords).unwrap())
}

#[test]
fn rug_pull_destroy_chassis_ragdoll_bone_and_voxel_excavation_rollback() {
    let mut world = World3d::new();

    // Solid VoxelGrid3d floor covering x in [0, 16], y in [0, 0.5], z in [0, 16].
    let voxel_body = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    let voxel_shape = world
        .attach_shape(
            voxel_body,
            ShapeDesc3d::new(Shape3d::Voxels(build_voxel_slab(false))),
        )
        .unwrap();

    // Vehicle driving across the center of the voxel floor (x=8, z=8).
    let car_chassis = spawn_vehicle_chassis(
        &mut world,
        Vec3::new(8.0, 1.35, 8.0),
        Vec3::new(0.85, 0.25, 1.55),
        500.0,
    );
    let mut car =
        VehicleController3d::register(&mut world, 21, car_chassis, four_wheel_car_desc()).unwrap();

    // Fast CCD bullet skimming down toward the center of the voxel floor.
    let mut bullet_desc = BodyDesc3d::dynamic_at(Vec3::new(6.0, 2.5, 6.0));
    bullet_desc.is_bullet = true;
    bullet_desc.linear_velocity = Vec3::new(4.0, -18.0, 4.0);
    let bullet = world.create_body(bullet_desc).unwrap();
    world
        .attach_shape(
            bullet,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.2).unwrap())),
        )
        .unwrap();

    // Active RagdollPool3d on the voxel floor.
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let rag_origin = BodyPose3d::new(Vec3::new(13.0, 1.8, 13.0), Quat::IDENTITY);
    let mut ragdoll = RagdollPool3d::new(&mut world, asset.clone(), 1, rag_origin).unwrap();
    let mut poses = vec![rag_origin; asset.bones().len()];
    asset.write_bind_poses(rag_origin, &mut poses).unwrap();
    let slot = ragdoll
        .spawn(&mut world, RagdollMode::Dynamic, &poses, &poses, DT)
        .unwrap();
    let ragdoll_limb = ragdoll.instance(slot).unwrap().body_ids()[1];

    let mut ring = RollbackRing::<World3dSnapshot>::try_with_capacity(12).unwrap();

    let step_clean =
        |world: &mut World3d, car: &mut VehicleController3d, ragdoll: &mut RagdollPool3d| {
            car.prepare_step(
                world,
                DT,
                VehicleInput {
                    throttle: 0.6,
                    ..Default::default()
                },
            )
            .unwrap();
            ragdoll.prepare_step(world, DT).unwrap();
            world
                .step_with_options(DT, &InlineScheduler, &ragdoll.collision_filter(), None)
                .unwrap();
        };

    // Run ticks 0..12 recording snapshots, saving expected digests for ticks 5..12.
    let mut expected_digests = Vec::new();
    let mut expected_wheels = Vec::new();
    let mut host = Vec::new();
    for tick in 0..12u64 {
        let s = ring.capture_slot_for_step(tick);
        world.capture_snapshot(s);
        host.push(HostState::capture::<Vec3>(&[&ragdoll]));
        step_clean(&mut world, &mut car, &mut ragdoll);
        if tick >= 5 {
            expected_digests.push(world.state_digest(DigestMode::ExactInternal).unwrap());
            expected_wheels.push(
                (0..4)
                    .map(|i| car.wheel_state(&world, i).unwrap())
                    .collect::<Vec<_>>(),
            );
        }
    }

    // Rewind to tick 5 and run a destructive timeline:
    // 1) Excavate voxel crater under wheels & bullet via replace_shape
    // 2) Destroy vehicle chassis & ragdoll limb mid-run
    world.restore_snapshot(ring.find_step(5).unwrap()).unwrap();
    host[5].restore::<Vec3>(&mut [&mut ragdoll]);
    world
        .replace_shape(voxel_shape, Shape3d::Voxels(build_voxel_slab(true)))
        .unwrap();
    for _ in 0..3 {
        step_clean(&mut world, &mut car, &mut ragdoll);
    }
    assert_world_all_finite(&world, "post-voxel-excavation");

    // Destroy vehicle chassis -> controller must reject cleanly with InvalidHandle, zero panic.
    world.destroy_body(car_chassis).unwrap();
    let before_car_err = world.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        car.prepare_step(&mut world, DT, VehicleInput::default()),
        Err(PhysicsError::InvalidHandle)
    );
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        before_car_err
    );

    // Destroy ragdoll limb -> ragdoll pool must reject cleanly with InvalidHandle, zero panic.
    world.destroy_body(ragdoll_limb).unwrap();
    let before_rag_err = world.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        ragdoll.prepare_step(&mut world, DT),
        Err(PhysicsError::InvalidHandle)
    );
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        before_rag_err
    );

    // Resurrect everything from RollbackRing tick 5!
    world.restore_snapshot(ring.find_step(5).unwrap()).unwrap();
    host[5].restore::<Vec3>(&mut [&mut ragdoll]);
    ring.truncate_after(5);
    assert!(
        world.body_transform(car_chassis).is_some(),
        "vehicle chassis handle must resurrect after rollback"
    );
    assert!(
        world.body_transform(ragdoll_limb).is_some(),
        "ragdoll limb handle must resurrect after rollback"
    );

    // Replay ticks 5..12 and verify 0-bit match with clean baseline.
    for (idx, tick) in (5..12u64).enumerate() {
        let s = ring.capture_slot_for_step(tick);
        world.capture_snapshot(s);
        step_clean(&mut world, &mut car, &mut ragdoll);
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            expected_digests[idx],
            "resurrected replay world digest diverged at tick {tick}"
        );
        let wheels: Vec<_> = (0..4)
            .map(|i| car.wheel_state(&world, i).unwrap())
            .collect();
        assert_eq!(
            wheels, expected_wheels[idx],
            "resurrected replay wheel telemetry diverged at tick {tick}"
        );
    }
}

#[cfg(feature = "2d")]
#[test]
fn rug_pull_2d_and_f64_character_one_way_chain_reconcile_and_fork() {
    use baryx::character::{
        CharacterSettings2d, CharacterVirtual2d, GroundState2d, OneWaySurfaces2d,
    };
    use baryx::d2::{
        BodyDesc2d, Box2d, ChainSegment2d, DigestMode as DigestMode2d,
        InlineScheduler as InlineScheduler2d, OneWaySurface2d, ReconcileOutcome as Outcome2d,
        ReconcilePolicy as Policy2d, RollbackRing as Ring2d, Rot2, Shape2d, ShapeDesc2d,
        Transform2, Vec2, World2d, World2dSnapshot,
    };

    use crate::GRAVITY_2D;

    // --- Part A: World2d ---
    let mut world = World2d::new();
    let lower_floor = world
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -2.0)))
        .unwrap();
    let lower_shape = world
        .attach_shape(
            lower_floor,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(12.0, 0.25)).unwrap())),
        )
        .unwrap();

    // One-way platform built from a ChainSegment2d.
    let chain_body = world
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, 0.0)))
        .unwrap();
    let chain = ChainSegment2d::try_new(
        Vec2::new(-8.0, 0.0),
        Vec2::new(-4.0, 0.0),
        Vec2::new(4.0, 0.0),
        Vec2::new(8.0, 0.0),
    )
    .unwrap();
    let one_way_rule = OneWaySurface2d {
        normal: Vec2::Y,
        tolerance: 0.02,
    };
    let chain_desc = ShapeDesc2d::new(Shape2d::ChainSegment(chain));
    let chain_shape = world.attach_shape(chain_body, chain_desc.clone()).unwrap();
    world
        .set_one_way_surface(chain_shape, Some(one_way_rule))
        .unwrap();

    let mut surfaces = OneWaySurfaces2d::default();
    surfaces
        .insert(chain_shape, one_way_rule, Rot2::IDENTITY)
        .unwrap();

    let crate_body = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(1.5, -1.2)))
        .unwrap();
    world
        .attach_shape(
            crate_body,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.3)).unwrap())),
        )
        .unwrap();

    let mut player = CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.0, 0.85))
        .and_then(|player| player.try_with_one_way_surfaces(surfaces.clone()))
        .unwrap();
    let mut cmds = baryx::d2::CommandBuffer2d::default();
    let mut ring = Ring2d::<World2dSnapshot>::try_with_capacity(16).unwrap();
    world.sync_queries().unwrap();

    // Settle on the one-way ChainSegment2d platform (preserve vertical gravity while airborne).
    for tick in 0..16u64 {
        let slot = ring.capture_slot_for_step(tick);
        world.capture_snapshot(slot);
        let vy = if player.ground_state() == GroundState2d::OnGround {
            0.0
        } else {
            player.relative_velocity().y
        };
        player.set_relative_velocity(Vec2::new(0.0, vy)).unwrap();
        player
            .extended_update(
                DT,
                GRAVITY_2D,
                UpdateSettings::default(),
                &world.query_view().unwrap(),
                &mut cmds,
            )
            .unwrap();
        world
            .apply_batch_ordered(core::slice::from_mut(&mut cmds))
            .unwrap();
        cmds.clear(world.step_index());
        world.step_with_scheduler(DT, &InlineScheduler2d).unwrap();
    }
    assert_eq!(player.ground_state(), GroundState2d::OnGround);
    assert_eq!(player.ground_body(), Some(chain_body));

    // Request drop-through on the one-way ChainSegment2d!
    assert!(
        player.request_drop_through(),
        "character standing on one-way ChainSegment2d must drop through"
    );
    for tick in 16..64u64 {
        let slot = ring.capture_slot_for_step(tick);
        world.capture_snapshot(slot);
        let vy = if player.ground_state() == GroundState2d::OnGround {
            0.0
        } else {
            player.relative_velocity().y
        };
        player.set_relative_velocity(Vec2::new(0.8, vy)).unwrap();
        player
            .extended_update(
                DT,
                GRAVITY_2D,
                UpdateSettings::default(),
                &world.query_view().unwrap(),
                &mut cmds,
            )
            .unwrap();
        world
            .apply_batch_ordered(core::slice::from_mut(&mut cmds))
            .unwrap();
        cmds.clear(world.step_index());
        world.step_with_scheduler(DT, &InlineScheduler2d).unwrap();
    }
    assert_eq!(
        player.ground_body(),
        Some(lower_floor),
        "character should pass cleanly through one-way ChainSegment2d and land on lower floor"
    );

    // Reconcile crate and character (soft + teleport).
    let policy = Policy2d::default();
    let crate_tf = world.body_transform(crate_body).unwrap();
    let (cv, cw) = world.body_velocity(crate_body).unwrap();
    assert_eq!(
        world
            .reconcile_body_state(
                crate_body,
                Transform2 {
                    p: crate_tf.p + Vec2::new(0.02, 0.0),
                    q: crate_tf.q
                },
                cv,
                cw,
                policy,
            )
            .unwrap(),
        Outcome2d::SoftReconciled
    );
    assert_eq!(
        world
            .reconcile_body_state(
                crate_body,
                Transform2 {
                    p: crate_tf.p + Vec2::new(0.5, 0.1),
                    q: crate_tf.q
                },
                cv,
                cw,
                policy,
            )
            .unwrap(),
        Outcome2d::Teleported
    );
    let p_pos = player.position();
    assert_eq!(
        player
            .reconcile_state(
                p_pos + Vec2::new(0.02, 0.0),
                player.linear_velocity(),
                policy
            )
            .unwrap(),
        Outcome2d::SoftReconciled
    );

    // Save pre-rug-pull checkpoint into ring, then rug-pull lower_floor via replace_shape + destroy_body.
    let pre_rug_tick = world.step_index();
    world.capture_snapshot(ring.capture_slot_for_step(pre_rug_tick));
    let saved = HostState::capture(&[&player]);
    world
        .replace_shape(
            lower_shape,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.1, 0.1)).unwrap())),
        )
        .unwrap();
    world.destroy_body(lower_floor).unwrap();
    world.sync_queries().unwrap();
    player
        .update_ground_velocity(&world.query_view().unwrap())
        .unwrap();
    player
        .extended_update(
            DT,
            GRAVITY_2D,
            UpdateSettings::default(),
            &world.query_view().unwrap(),
            &mut cmds,
        )
        .unwrap();
    assert_eq!(player.ground_state(), GroundState2d::InAir);

    // Rewind via RollbackRing, shift_origin, then BARYXWLD fork + 30-tick 0-bit parity!
    world
        .restore_snapshot(ring.find_step(pre_rug_tick).unwrap())
        .unwrap();
    saved.restore(&mut [&mut player]);
    cmds.clear(world.step_index());
    assert_eq!(player.ground_body(), Some(lower_floor));
    let shift = Vec2::new(11.5, -3.25);
    let pos_before_shift = player.position();
    world.shift_origin(shift).unwrap();
    player.shift_origin(shift).unwrap();
    assert_eq!(player.position(), pos_before_shift - shift);
    world.sync_queries().unwrap();

    let mut binary = Vec::new();
    world.encode_binary_state(&mut binary).unwrap();
    let mut fork = World2d::new();
    let mut fork_player = CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::ZERO)
        .and_then(|player| player.try_with_one_way_surfaces(surfaces.clone()))
        .unwrap();
    fork.decode_binary_state(&binary).unwrap();
    HostState::capture(&[&player]).restore(&mut [&mut fork_player]);
    let mut reencoded = Vec::new();
    fork.encode_binary_state(&mut reencoded).unwrap();
    assert_eq!(
        reencoded, binary,
        "2D BARYXWLD re-encode must be byte-identical"
    );

    let mut fork_cmds = baryx::d2::CommandBuffer2d::default();
    for tick in 0..30u64 {
        let vel = if tick == 10 {
            Vec2::new(1.5, 3.2)
        } else {
            Vec2::X * 1.4
        };
        for (w, p, c) in [
            (&mut world, &mut player, &mut cmds),
            (&mut fork, &mut fork_player, &mut fork_cmds),
        ] {
            p.set_relative_velocity(vel).unwrap();
            p.extended_update(
                DT,
                GRAVITY_2D,
                UpdateSettings::default(),
                &w.query_view().unwrap(),
                c,
            )
            .unwrap();
            w.apply_batch_ordered(core::slice::from_mut(c)).unwrap();
            c.clear(w.step_index());
            w.step_with_scheduler(DT, &InlineScheduler2d).unwrap();
        }
        assert_eq!(
            fork.canonical_digest(DigestMode2d::ExactInternal).unwrap(),
            world.canonical_digest(DigestMode2d::ExactInternal).unwrap(),
            "2D BARYXWLD fork diverged at tick {tick}"
        );
        assert_eq!(fork_player.position(), player.position());
        assert_eq!(fork_player.ground_state(), player.ground_state());
    }

    // --- Part B: World2dF64 at 50 km ---
    #[cfg(feature = "f64-world")]
    {
        use baryx::character::CharacterVirtual2dF64;
        use baryx::d2::{DVec2, World2dF64, World2dF64Snapshot, WorldTransform2F64};

        let origin = DVec2::new(50_000.0, -50_000.0);
        let mut w64 = World2dF64::new();
        let floor64 = w64
            .create_body_f64(
                origin.offset(Vec2::new(0.0, -2.0)),
                BodyDesc2d::static_at(Vec2::ZERO),
            )
            .unwrap();
        w64.attach_shape(
            floor64,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(12.0, 0.25)).unwrap())),
        )
        .unwrap();
        let chain64_body = w64
            .create_body_f64(origin, BodyDesc2d::static_at(Vec2::ZERO))
            .unwrap();
        let chain64_shape = w64.attach_shape(chain64_body, chain_desc).unwrap();
        w64.set_one_way_surface(chain64_shape, Some(one_way_rule))
            .unwrap();
        let mut surf64 = OneWaySurfaces2d::default();
        surf64
            .insert(chain64_shape, one_way_rule, Rot2::IDENTITY)
            .unwrap();

        let crate64 = w64
            .create_body_f64(
                origin.offset(Vec2::new(1.5, -1.2)),
                BodyDesc2d::dynamic_at(Vec2::ZERO),
            )
            .unwrap();
        w64.attach_shape(
            crate64,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.3)).unwrap())),
        )
        .unwrap();
        w64.set_origin(origin).unwrap();
        w64.sync_queries().unwrap();

        let mut p64 = CharacterVirtual2dF64::new(
            CharacterSettings2d::default(),
            origin.offset(Vec2::new(0.0, 0.85)),
        )
        .and_then(|player| player.try_with_one_way_surfaces(surf64.clone()))
        .unwrap();
        let mut cmds64 = baryx::d2::CommandBuffer2d::default();
        let mut ring64 = Ring2d::<World2dF64Snapshot>::try_with_capacity(8).unwrap();

        for tick in 0..16u64 {
            w64.capture_snapshot(ring64.capture_slot_for_step(tick));
            let vy = if p64.ground_state() == GroundState2d::OnGround {
                0.0
            } else {
                p64.relative_velocity().y
            };
            p64.set_relative_velocity(Vec2::new(0.0, vy)).unwrap();
            p64.extended_update(
                DT,
                GRAVITY_2D,
                UpdateSettings::default(),
                &w64.query_view().unwrap(),
                &mut cmds64,
            )
            .unwrap();
            w64.apply_batch_ordered(core::slice::from_mut(&mut cmds64))
                .unwrap();
            cmds64.clear(w64.step_index());
            w64.step_with_scheduler(DT, &InlineScheduler2d).unwrap();
        }
        assert_eq!(p64.ground_body(), Some(chain64_body));
        assert!(p64.request_drop_through());
        for tick in 16..64u64 {
            w64.capture_snapshot(ring64.capture_slot_for_step(tick));
            let vy = if p64.ground_state() == GroundState2d::OnGround {
                0.0
            } else {
                p64.relative_velocity().y
            };
            p64.set_relative_velocity(Vec2::new(0.8, vy)).unwrap();
            p64.extended_update(
                DT,
                GRAVITY_2D,
                UpdateSettings::default(),
                &w64.query_view().unwrap(),
                &mut cmds64,
            )
            .unwrap();
            w64.apply_batch_ordered(core::slice::from_mut(&mut cmds64))
                .unwrap();
            cmds64.clear(w64.step_index());
            w64.step_with_scheduler(DT, &InlineScheduler2d).unwrap();
        }
        assert_eq!(p64.ground_body(), Some(floor64));

        // Reconcile, rebase the solver frame, then translate both world and character.
        let ctf = w64.body_transform_f64(crate64).unwrap();
        let (cv, cw) = w64.body_velocity(crate64).unwrap();
        assert_eq!(
            w64.reconcile_body_state(
                crate64,
                WorldTransform2F64 {
                    p: ctf.p + DVec2::new(0.02, 0.0),
                    q: ctf.q,
                },
                cv,
                cw,
                policy,
            )
            .unwrap(),
            Outcome2d::SoftReconciled
        );
        let pre_shift = p64.position();
        let crate_position = w64.body_transform(crate64).unwrap().p;
        let rebase = DVec2::new(64.0, -32.0);
        w64.rebase_local_origin(rebase).unwrap();
        assert_eq!(w64.origin(), origin + rebase);
        assert_eq!(w64.body_transform(crate64).unwrap().p, crate_position);
        assert_eq!(p64.position(), pre_shift);
        let shift = DVec2::new(11.5, -3.25);
        w64.shift_origin(shift).unwrap();
        p64.shift_origin(shift).unwrap();
        assert_eq!(
            w64.body_transform(crate64).unwrap().p,
            crate_position - shift
        );
        assert_eq!(p64.position(), pre_shift - shift);
        assert_eq!(p64.ground_body(), Some(floor64));
        w64.sync_queries().unwrap();

        let mut bin64 = Vec::new();
        w64.encode_binary_state(&mut bin64).unwrap();
        let mut fork64 = World2dF64::new();
        let mut fork_p64 = CharacterVirtual2dF64::new(CharacterSettings2d::default(), DVec2::ZERO)
            .and_then(|player| player.try_with_one_way_surfaces(surf64))
            .unwrap();
        fork64.decode_binary_state(&bin64).unwrap();
        HostState::capture(&[&p64]).restore(&mut [&mut fork_p64]);
        let mut re64 = Vec::new();
        fork64.encode_binary_state(&mut re64).unwrap();
        assert_eq!(re64, bin64, "World2dF64 BARYXWLD re-encode must match");

        let mut fork_cmds64 = baryx::d2::CommandBuffer2d::default();
        for tick in 0..25u64 {
            let vel = Vec2::X * 1.2;
            for (w, p, c) in [
                (&mut w64, &mut p64, &mut cmds64),
                (&mut fork64, &mut fork_p64, &mut fork_cmds64),
            ] {
                p.set_relative_velocity(vel).unwrap();
                p.extended_update(
                    DT,
                    GRAVITY_2D,
                    UpdateSettings::default(),
                    &w.query_view().unwrap(),
                    c,
                )
                .unwrap();
                w.apply_batch_ordered(core::slice::from_mut(c)).unwrap();
                c.clear(w.step_index());
                w.step_with_scheduler(DT, &InlineScheduler2d).unwrap();
            }
            assert_eq!(
                fork64
                    .canonical_digest(DigestMode2d::ExactInternal)
                    .unwrap(),
                w64.canonical_digest(DigestMode2d::ExactInternal).unwrap(),
                "World2dF64 BARYXWLD fork diverged at tick {tick}"
            );
            assert_eq!(fork_p64.position(), p64.position());
        }
    }
}
