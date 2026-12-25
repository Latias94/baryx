//! One test owns the process-wide counters for pool transitions, simulation and rollback.
#![cfg(feature = "std")]
#![forbid(unsafe_code)]

use baryx_3d::{
    BodyDesc3d, BodyPose3d, PhysicsError, Quat, Shape3d, ShapeDesc3d, SolverConfig, Sphere3d, Vec3,
    World3d, WorldExtension,
};
#[cfg(feature = "f64-world")]
use baryx_3d::{DVec3, Transform3, World3dF64, World3dF64Snapshot};
use baryx_core::disjoint::CountingSystem;
use baryx_ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};

#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();

#[test]
fn warmed_pool_operations_reuse_storage() {
    one_page_transitions();
    failed_multi_body_transitions();
    #[cfg(feature = "f64-world")]
    high_precision_active_ragdoll_readback_and_rollback_do_not_allocate();
    ragdoll_debug_draw_zero_alloc();
}

struct RejectRestore;

impl WorldExtension for RejectRestore {
    fn extension_id(&self) -> u32 {
        42
    }
    fn capture_tier1(&self, _: &mut Vec<u8>) {
        panic!("pool operation captured an unrelated extension")
    }
    fn restore_tier1(&mut self, _: &[u8]) -> Result<(), PhysicsError> {
        Err(PhysicsError::InvalidParameter)
    }
    fn encode_deterministic(&self, _: &mut baryx_foundation::hash::CanonicalHasher) {}
}

fn one_page_transitions() {
    let mut world = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_determinism_log: true,
            ..Default::default()
        },
    )
    .unwrap();
    world.reserve_rollback_capacity(8, 8, 8, 1).unwrap();
    world.register_extension(Box::new(RejectRestore)).unwrap();
    for mut desc in [
        BodyDesc3d::static_at(Vec3::ZERO),
        BodyDesc3d::dynamic_at(Vec3::Y * 0.99),
    ] {
        // Keep the unrelated contact fixture from creating its first sleeping slab mid-run.
        desc.enable_sleep = false;
        let id = world.create_body(desc).unwrap();
        world
            .attach_shape(
                id,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
            )
            .unwrap();
    }
    let dt = 1.0 / 60.0;
    let from = [BodyPose3d::new(Vec3::Y * 5.0, Quat::IDENTITY)];
    let to = [BodyPose3d::new(from[0].p + Vec3::X * 0.01, Quat::IDENTITY)];
    let root = RagdollAsset3d::humanoid_preset().unwrap().bones()[0].clone();
    let asset = RagdollAsset3d::new(vec![root], &[]).unwrap();
    let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 1, from[0]).unwrap();
    world.step(dt).unwrap();
    let events = world.events().contacts.clone();
    let log = world.last_determinism_log().entries().to_vec();
    assert!(!events.is_empty() && !log.is_empty());
    // Registration fails after creating and parking another body inside the transaction.
    let count = world.body_count();
    assert!(matches!(
        RagdollPool3d::new(&mut world, asset, 1, from[0]),
        Err(PhysicsError::DuplicateOrderKey)
    ));
    assert_eq!(world.body_count(), count);
    assert_eq!(world.events().contacts, events);
    assert_eq!(world.last_determinism_log().entries(), log);
    let id = pool.instance(0).unwrap().body_ids()[0];
    let mut cycle = |index: usize| {
        let (from, to) = if index.is_multiple_of(2) {
            (from, to)
        } else {
            (to, from)
        };
        pool.activate(&mut world, 0, RagdollMode::Kinematic, &to, &from, dt)
            .unwrap();
        assert_eq!(
            world.body_velocity(id).unwrap().0,
            (from[0].p - to[0].p) * (1.0 / dt)
        );
        pool.drive_kinematic(&mut world, 0, &from, &to, dt).unwrap();
        pool.step(&mut world, dt).unwrap();
        assert_eq!(world.body_transform(id), Some(to[0]));
        pool.set_mode(&mut world, 0, RagdollMode::Dynamic).unwrap();
        pool.set_mode(&mut world, 0, RagdollMode::Kinematic)
            .unwrap();
        pool.park(&mut world, 0).unwrap();
    };
    for i in 0..8 {
        cycle(i);
    }
    let before = COUNTER.counts();
    for i in 0..100 {
        cycle(i);
    }
    assert_eq!(COUNTER.counts(), before);
}

fn failed_multi_body_transitions() {
    let mut world = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_determinism_log: true,
            ..Default::default()
        },
    )
    .unwrap();
    world.reserve_rollback_capacity(8, 8, 8, 1).unwrap();
    world.register_extension(Box::new(RejectRestore)).unwrap();
    let dt = 1.0 / 60.0;
    let from = BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY);
    let preset = RagdollAsset3d::humanoid_preset().unwrap();
    let pair = RagdollAsset3d::new(preset.bones()[..2].to_vec(), &[]).unwrap();
    let mut poses = [from; 2];
    pair.write_bind_poses(from, &mut poses).unwrap();
    let mut pair_pool = RagdollPool3d::with_extension_id(&mut world, pair, 1, from, 43).unwrap();
    let ids = pair_pool.instance(0).unwrap().body_ids();
    let (first, last) = (ids[0], ids[1]);
    for _ in 0..8 {
        pair_pool
            .activate(&mut world, 0, RagdollMode::Kinematic, &poses, &poses, dt)
            .unwrap();
        pair_pool.park(&mut world, 0).unwrap();
        // A checkpoint retaining the disabled set would force Arc::make_mut to copy it.
        let before = COUNTER.counts();
        world.set_body_transform(first, from.p, from.q).unwrap();
        assert_eq!(COUNTER.counts(), before);
    }
    pair_pool
        .activate(&mut world, 0, RagdollMode::Kinematic, &poses, &poses, dt)
        .unwrap();
    // A one-way surface prevents only the second migration to dynamic.
    let blocker = world
        .attach_shape(
            last,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap())),
        )
        .unwrap();
    world
        .set_one_way_surface(blocker, Some(baryx_3d::OneWaySurface3d { normal: Vec3::Y }))
        .unwrap();
    let prop = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::X * 0.3))
        .unwrap();
    world
        .attach_shape(
            prop,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.15).unwrap())),
        )
        .unwrap();
    pair_pool.step(&mut world, dt).unwrap();
    let events = world.events().contacts.clone();
    let log = world.last_determinism_log().entries().to_vec();
    assert!(!events.is_empty() && !log.is_empty());
    let digest = world
        .state_digest(baryx_3d::DigestMode::ExactInternal)
        .unwrap();
    for activate in [false, true] {
        let result = if activate {
            pair_pool.activate(&mut world, 0, RagdollMode::Dynamic, &poses, &poses, dt)
        } else {
            pair_pool.set_mode(&mut world, 0, RagdollMode::Dynamic)
        };
        assert_eq!(result, Err(PhysicsError::InvalidParameter));
        assert_eq!(
            pair_pool.instance(0).unwrap().mode(),
            RagdollMode::Kinematic
        );
        assert_eq!(world.body_type(first), Some(baryx_3d::BodyType::Kinematic));
        assert_eq!(
            world
                .state_digest(baryx_3d::DigestMode::ExactInternal)
                .unwrap(),
            digest
        );
        assert_eq!(world.events().contacts, events);
        assert_eq!(world.last_determinism_log().entries(), log);
    }
}

#[cfg(feature = "f64-world")]
fn high_precision_active_ragdoll_readback_and_rollback_do_not_allocate() {
    const DT: f32 = 1.0 / 120.0;
    let mut world = World3dF64::new();
    let origin = DVec3::new(50_000.0, 50_000.0, -50_000.0);
    let start = BodyPose3d::new(origin, Quat::IDENTITY);
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let count = asset.bones().len();
    let mut current = vec![start; count];
    let mut previous = vec![start; count];
    let delta = 0.0004;
    asset.write_bind_poses(start, &mut current).unwrap();
    asset
        .write_bind_poses(
            BodyPose3d::new(origin.offset(-Vec3::X * delta), Quat::IDENTITY),
            &mut previous,
        )
        .unwrap();
    let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 1, start).unwrap();
    world.reserve_rollback_capacity(32, 32, 256, 12).unwrap();
    let mode = RagdollMode::ActiveDrive {
        stiffness: 260.0,
        damping: 36.0,
        max_torque: 80.0,
    };
    pool.activate(&mut world, 0, mode, &previous, &current, DT)
        .unwrap();
    let root = pool.instance(0).unwrap().body_ids()[0];
    assert!((world.body_velocity(root).unwrap().0.x - delta / DT).abs() < 1e-6);
    let mut target: Vec<_> = asset.bones().iter().map(|bone| bone.bind_pose).collect();
    let mut output = vec![Transform3::IDENTITY; count];
    let mut snapshot = World3dF64Snapshot::default();
    let mut last = target.clone();
    last[5].q = Quat::from_axis_angle(Vec3::X, -0.55);
    let mapper = baryx_ragdoll::SkeletonMapper::new(
        &asset,
        asset.bind_poses(),
        &(0..count).collect::<Vec<_>>(),
    )
    .unwrap();
    let mut mapped = target.clone();
    let mut initial = World3dF64Snapshot::default();
    world.capture_snapshot(&mut initial);
    let mut frame = 0;
    let mut advance = |world: &mut World3dF64| {
        frame += 1;
        let angle = if frame % 2 == 0 { -0.55 } else { -0.42 };
        target[5].q = Quat::from_axis_angle(Vec3::X, angle);
        pool.set_active_target_with_velocity(0, &last, &target, DT)
            .unwrap();
        last.copy_from_slice(&target);
        mapper.render_to_physics(&target, &mut mapped).unwrap();
        mapper.physics_to_render(&mapped, &mut output).unwrap();
        asset
            .local_to_world_poses(start, &target, &mut previous)
            .unwrap();
        pool.step(world, DT).unwrap();
        world.capture_snapshot(&mut snapshot);
        world.restore_snapshot(&snapshot).unwrap();
        let instance = pool.instance(0).unwrap();
        instance
            .read_world_poses_relative_to(world, origin, &mut output)
            .unwrap();
        assert!(output[0].p.x > 0.0 && output[0].p.y.is_finite());
        instance
            .read_local_bone_poses_relative_to(world, origin, &mut output)
            .unwrap();
        assert!((output[1].p - asset.bones()[1].bind_pose.p).length() < 1e-3);
        assert!(
            !pool
                .collision_filter()
                .should_collide_bodies(root, instance.body_ids()[1])
        );
    };
    // Warm both the initial run and the rewind path before measuring complete replays.
    for run in 0..4 {
        let before = COUNTER.counts();
        for _ in 0..128 {
            advance(&mut world);
        }
        world.restore_snapshot(&initial).unwrap();
        if run >= 2 {
            assert_eq!(COUNTER.counts(), before);
        }
    }
}

fn ragdoll_debug_draw_zero_alloc() {
    #[derive(Default)]
    struct RagSink {
        lines: usize,
        points: usize,
    }
    impl baryx_3d::DebugDraw3d for RagSink {
        fn line(&mut self, a: Vec3, b: Vec3, _: u32) {
            assert!(a.is_finite() && b.is_finite());
            self.lines += 1;
        }
        fn point(&mut self, p: Vec3, size: f32, _: u32) {
            assert!(p.is_finite() && size.is_finite());
            self.points += 1;
        }
    }

    let dt = 1.0 / 60.0;
    let mut world = World3d::new();
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let origin = BodyPose3d::new(Vec3::Y * 2.0, Quat::IDENTITY);
    let mut poses = vec![origin; asset.bones().len()];
    asset.write_bind_poses(origin, &mut poses).unwrap();
    let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 1, origin).unwrap();
    let mode = RagdollMode::ActiveDrive {
        stiffness: 120.0,
        damping: 18.0,
        max_torque: 50.0,
    };
    let slot = pool.spawn(&mut world, mode, &poses, &poses, dt).unwrap();
    let local: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
    pool.set_active_target(slot, &local).unwrap();
    pool.step(&mut world, dt).unwrap();

    #[cfg(feature = "articulation")]
    let articulated = {
        let art_origin = BodyPose3d::new(Vec3::new(3.0, 2.0, 0.0), Quat::IDENTITY);
        let art = baryx_ragdoll::ArticulatedRagdoll3d::spawn(&mut world, asset.clone(), art_origin)
            .unwrap();
        art.set_active_target(
            &mut world,
            &local,
            baryx_ragdoll::RagdollDrive3d {
                stiffness: 120.0,
                damping: 18.0,
                max_torque: 50.0,
            },
        )
        .unwrap();
        world.step(dt).unwrap();
        art
    };

    let mut sink = RagSink::default();
    let before = COUNTER.counts();
    for _ in 0..16 {
        pool.debug_draw_relative_to(&world, Vec3::ZERO, &mut sink);
        #[cfg(feature = "articulation")]
        articulated.debug_draw_relative_to(&world, Vec3::ZERO, &mut sink);
    }
    assert_eq!(COUNTER.counts(), before);
    assert!(sink.lines > 0 && sink.points > 0);
}
