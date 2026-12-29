//! One test owns the process-wide counters for pool transitions, simulation and rollback.

use crate::COUNTER;
use baryx_3d::{
    BodyDesc3d, BodyPose3d, PhysicsError, Quat, Shape3d, ShapeDesc3d, SolverConfig, Sphere3d, Vec3,
    World3d,
};
#[cfg(feature = "f64-world")]
use baryx_3d::{DVec3, Transform3, World3dF64, World3dF64Snapshot};
use baryx_ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};

#[test]
fn warmed_pool_operations_reuse_storage() {
    let _guard = crate::MEASURE.lock().unwrap();
    one_page_transitions();
    failed_multi_body_transitions();
    #[cfg(feature = "f64-world")]
    high_precision_active_ragdoll_readback_and_rollback_do_not_allocate();
    ragdoll_debug_draw_zero_alloc();
    fifty_cycle_spawn_simulate_park_respawn_zero_alloc();
    #[cfg(feature = "articulation")]
    rnea_and_ik_steady_state_zero_alloc();
    #[cfg(feature = "articulation")]
    articulated_step_control_steady_state_zero_alloc();
    #[cfg(feature = "articulation")]
    articulated_default_spawn_step_control_with_snapshot_zero_alloc();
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
    // Invalid capacity must not change the live host.
    let count = world.body_count();
    assert!(matches!(
        RagdollPool3d::new(&mut world, asset, usize::MAX, from[0]),
        Err(PhysicsError::CapacityExceeded)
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

    let dt = 1.0 / 60.0;
    let from = BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY);
    let preset = RagdollAsset3d::humanoid_preset().unwrap();
    let pair = RagdollAsset3d::new(preset.bones()[..2].to_vec(), &[]).unwrap();
    let mut poses = [from; 2];
    pair.write_bind_poses(from, &mut poses).unwrap();
    let mut pair_pool = RagdollPool3d::new(&mut world, pair, 1, from).unwrap();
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
    pair_pool.prepare_step(&mut world, dt).unwrap();
    world.step(dt).unwrap();
    let before = COUNTER.counts();
    pair_pool.finish_step(&mut world).unwrap();
    assert_eq!(COUNTER.counts(), before);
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
    use baryx_core::RollbackParticipant;
    let mut initial_state = Vec::new();
    pool.capture_state(&mut initial_state);
    let mut payload = Vec::new();
    let mut frame = 0;
    let mut advance = |world: &mut World3dF64, pool: &mut RagdollPool3d<DVec3>| {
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
        payload.clear();
        pool.capture_state(&mut payload);
        pool.validate_state(&payload).unwrap();
        pool.restore_state(&payload).unwrap();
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
            advance(&mut world, &mut pool);
        }
        world.restore_snapshot(&initial).unwrap();
        pool.restore_state(&initial_state).unwrap();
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

fn fifty_cycle_spawn_simulate_park_respawn_zero_alloc() {
    let dt = 1.0 / 120.0;
    let mut world = World3d::new();
    world.reserve_rollback_capacity(32, 32, 256, 16).unwrap();
    let asset = RagdollAsset3d::humanoid_preset()
        .unwrap()
        .calculate_constraint_priorities(0)
        .unwrap();
    let origin = BodyPose3d::new(Vec3::Y * 2.0, Quat::IDENTITY);
    let mut poses = vec![origin; asset.bones().len()];
    asset.write_bind_poses(origin, &mut poses).unwrap();
    let local_bind: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
    let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 1, origin).unwrap();
    pool.set_physics_control(
        0,
        baryx_ragdoll::PhysicsControlSettings3d {
            enabled: true,
            gravity_compensation: 1.0,
            world_controls: vec![baryx_ragdoll::WorldSpaceControl3d::upright_pelvis()],
            bone_controls: Vec::new(),
        },
    )
    .unwrap();
    let active = RagdollMode::ActiveDrive {
        stiffness: 600.0,
        damping: 40.0,
        max_torque: 160.0,
    };
    let run_cycle = |world: &mut World3d, pool: &mut RagdollPool3d| {
        let slot = pool.spawn(world, active, &poses, &poses, dt).unwrap();
        pool.set_active_target(slot, &local_bind).unwrap();
        pool.set_world_control_poses(slot, &poses).unwrap();
        pool.step(world, dt).unwrap();
        pool.apply_hit_reaction(world, slot, 2, Vec3::new(0.0, 0.0, 8.0), 0.7, 0.2)
            .unwrap();
        pool.step(world, dt).unwrap();
        pool.project_joint_positions(world, 2).unwrap();
        let ids = pool.instance(slot).unwrap().body_ids();
        assert!(
            !pool
                .collision_filter()
                .should_collide_bodies(ids[0], ids[1])
        );
        pool.park(world, slot).unwrap();
    };
    // Warm up internal world caches and rollback buffers.
    for _ in 0..4 {
        run_cycle(&mut world, &mut pool);
    }
    let before = COUNTER.counts();
    for _ in 0..50 {
        run_cycle(&mut world, &mut pool);
    }
    assert_eq!(
        COUNTER.counts(),
        before,
        "50x spawn->simulate->park->respawn allocated on heap"
    );
}

#[cfg(feature = "articulation")]
fn rnea_and_ik_steady_state_zero_alloc() {
    use baryx_3d::{
        ArticulationJoint, ArticulationTree, Base, IkSettings3d, IkTarget3d, JointState, LinkBody,
        Transform3,
    };
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let body = LinkBody::from_diagonal(1.5, Vec3::new(0.5, 0.0, 0.0), Vec3::splat(0.15));
    for i in 0..3 {
        tree.add_link(
            i,
            Transform3 {
                p: if i == 0 {
                    Vec3::ZERO
                } else {
                    Vec3::new(1.0, 0.0, 0.0)
                },
                q: Quat::IDENTITY,
            },
            body,
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: Some((-1.5, 1.5)),
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
    }
    let mut tau = [0.0f32; 3];
    let mut deltas = [0.0f32; 3];
    let g = Vec3::new(0.0, -9.81, 0.0);
    // Warm up once, then verify 0 steady-state heap allocations for RNEA + IK.
    tree.compute_generalized_gravity_force(g, &mut tau).unwrap();
    tree.compute_coriolis_and_centrifugal_force(&mut tau)
        .unwrap();
    tree.compute_inverse_dynamics(g, None, &mut tau).unwrap();
    tree.solve_ik_target(
        IkTarget3d::position(3, Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.8, 1.0, 0.0)),
        IkSettings3d::default(),
        Some(&mut deltas),
    )
    .unwrap();
    let before = COUNTER.counts();
    for _ in 0..32 {
        tree.compute_generalized_gravity_force(g, &mut tau).unwrap();
        tree.compute_coriolis_and_centrifugal_force(&mut tau)
            .unwrap();
        tree.compute_inverse_dynamics(g, None, &mut tau).unwrap();
        tree.solve_ik_target(
            IkTarget3d::position(3, Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.6, 1.2, 0.0)),
            IkSettings3d::default(),
            Some(&mut deltas),
        )
        .unwrap();
    }
    assert_eq!(
        COUNTER.counts(),
        before,
        "RNEA / IK allocated in steady state"
    );
}

#[cfg(feature = "articulation")]
fn articulated_step_control_steady_state_zero_alloc() {
    use baryx_ragdoll::{
        ArticulatedRagdoll3d, BoneControl3d, PhysicsControlSettings3d, RagdollDrive3d,
        WorldSpaceControl3d,
    };

    let dt = 1.0 / 120.0;
    let mut world = World3d::new();
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let origin = BodyPose3d::new(Vec3::Y * 2.0, Quat::IDENTITY);
    let mut poses = vec![origin; asset.bones().len()];
    asset.write_bind_poses(origin, &mut poses).unwrap();
    let mut local_bind: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
    let mut bone_controls = vec![BoneControl3d::default(); asset.bones().len()];
    bone_controls[5].gravity_compensation_scale = 0.0;
    let mut art = ArticulatedRagdoll3d::spawn_with_control(
        &mut world,
        asset,
        origin,
        false,
        &[],
        &[],
        PhysicsControlSettings3d {
            enabled: true,
            gravity_compensation: 1.0,
            world_controls: vec![WorldSpaceControl3d::upright_pelvis()],
            bone_controls,
        },
    )
    .unwrap();
    art.set_world_control_poses(&poses).unwrap();
    let gains = RagdollDrive3d {
        stiffness: 600.0,
        damping: 40.0,
        max_torque: 160.0,
    };
    let mut output = local_bind.clone();
    let target = baryx_3d::IkTarget3d::position(5, Vec3::ZERO, poses[5].p);
    let mut tau = vec![0.; art.dof_count()];
    for _ in 0..4 {
        art.solve_ik(&world, target, Default::default(), &mut output)
            .unwrap();
        art.compute_gravity_torques(&world, &mut tau).unwrap();
        art.compute_coriolis_torques(&world, &mut tau).unwrap();
        art.apply_hit_reaction(&mut world, 2, Vec3::new(0.0, 0.0, 5.0), 0.7, 0.2)
            .unwrap();
        art.step_control(&mut world, &local_bind, gains, dt)
            .unwrap();
    }
    use baryx_core::RollbackParticipant;
    let mut payload = Vec::new();
    art.capture_state(&mut payload);
    let before = COUNTER.counts();
    for tick in 0..32 {
        local_bind[5].q = Quat::from_axis_angle(Vec3::X, 0.002 * tick as f32);
        payload.clear();
        art.capture_state(&mut payload);
        art.validate_state(&payload).unwrap();
        art.restore_state(&payload).unwrap();
        art.set_world_control_poses(&poses).unwrap();
        art.solve_ik(&world, target, Default::default(), &mut output)
            .unwrap();
        art.compute_gravity_torques(&world, &mut tau).unwrap();
        art.compute_coriolis_torques(&world, &mut tau).unwrap();
        art.apply_hit_reaction(&mut world, 2, Vec3::new(0.0, 0.0, 2.0), 0.5, 0.1)
            .unwrap();
        art.step_control(&mut world, &local_bind, gains, dt)
            .unwrap();
    }
    assert_eq!(
        COUNTER.counts(),
        before,
        "ArticulatedRagdoll3d::step_control allocated in steady state"
    );
}

#[cfg(feature = "articulation")]
fn articulated_default_spawn_step_control_with_snapshot_zero_alloc() {
    use baryx_3d::World3dSnapshot;
    use baryx_ragdoll::{ArticulatedRagdoll3d, RagdollDrive3d};

    let dt = 1.0 / 120.0;
    let mut world = World3d::new();
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let origin = BodyPose3d::new(Vec3::Y * 2.0, Quat::IDENTITY);
    let mut local_bind: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
    let mut art = ArticulatedRagdoll3d::spawn(&mut world, asset, origin).unwrap();
    let gains = RagdollDrive3d {
        stiffness: 400.0,
        damping: 30.0,
        max_torque: 120.0,
    };
    let mut snapshot = World3dSnapshot::default();
    for tick in 0..4 {
        local_bind[5].q = Quat::from_axis_angle(Vec3::X, 0.01 * tick as f32);
        world.capture_snapshot(&mut snapshot);
        art.step_control(&mut world, &local_bind, gains, dt)
            .unwrap();
    }
    let before = COUNTER.counts();
    for tick in 0..32 {
        local_bind[5].q = Quat::from_axis_angle(Vec3::X, 0.05 + 0.01 * tick as f32);
        world.capture_snapshot(&mut snapshot);
        art.step_control(&mut world, &local_bind, gains, dt)
            .unwrap();
    }
    assert_eq!(
        COUNTER.counts(),
        before,
        "default-spawn ArticulatedRagdoll3d::step_control allocated while World3dSnapshot was live"
    );
}
