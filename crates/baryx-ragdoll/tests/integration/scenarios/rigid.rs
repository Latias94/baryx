use super::*;
use baryx_3d::{
    ContactEventKind, DVec3, DigestMode, HeightField3d, InlineScheduler, PhysicsError,
    PureParallelContactFilter, ShapeId, Sphere3d, World3dSnapshot,
    prepare_static_chunk_heightfield,
};
use baryx_core::RollbackParticipant;
use baryx_ragdoll::{RagdollCollisionFilter, RagdollMode, RagdollPool3d};

#[test]
fn humanoid_falls_and_settles_on_floor_and_heightfield() {
    for terrain in [false, true] {
        let mut world = World3d::new();
        if terrain {
            let heights = (0..81).map(|index| (index % 9) as f32 * 0.015).collect();
            let grid = HeightField3d::try_new(9, 9, Vec3::splat(1.0), heights, None, None).unwrap();
            let chunk =
                prepare_static_chunk_heightfield(grid, DVec3::new(-4.0, 0.0, -4.0)).unwrap();
            world.queue_static_chunk_mount(0, 1, 1, chunk).unwrap();
            world.commit_static_chunks().unwrap();
        } else {
            floor(&mut world);
        }
        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let origin = drop_pose();
        let animation = bind(&asset, origin);
        let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 1, origin).unwrap();
        pool.activate(
            &mut world,
            0,
            RagdollMode::Dynamic,
            &animation,
            &animation,
            DT,
        )
        .unwrap();
        let body_ids = pool.instance(0).unwrap().body_ids().to_vec();
        let mut output = vec![Transform3::IDENTITY; body_ids.len()];
        let mut touched_ground = false;
        let mut settled_streak = 0u32;
        // Side-lying passive ragdolls have a suspended head with zero joint friction
        // (body damping only); require a full 0.5 s streak (> half pendulum period)
        // below the velocity cap so zero-crossings cannot pass spuriously.
        for step in 0..1200 {
            pool.step(&mut world, DT).unwrap();
            pool.instance(0)
                .unwrap()
                .read_world_poses(&world, &mut output)
                .unwrap();
            assert_coherent(&asset, &output, 0.125);
            assert!(world.events().quarantined.is_empty());
            for event in &world.events().contacts {
                assert!(
                    pool.collision_filter()
                        .should_collide_bodies(event.body_a, event.body_b)
                );
                touched_ground |=
                    body_ids.contains(&event.body_a) != body_ids.contains(&event.body_b);
            }
            let calm = body_ids.iter().all(|&body| {
                let (linear, angular) = world.body_velocity(body).unwrap();
                linear.length() < 0.2 && angular.length() < 1.0
            });
            settled_streak = if calm { settled_streak + 1 } else { 0 };
            if step >= 659 && settled_streak >= 60 {
                break;
            }
        }
        assert!(touched_ground, "terrain: {terrain}");
        assert!(
            (0.07..0.65).contains(&output[0].p.y),
            "terrain: {terrain}, root {:?}",
            output[0]
        );
        assert!(
            settled_streak >= 60,
            "terrain: {terrain}, failed to hold settled velocities for 0.5 s (streak {settled_streak})"
        );
        for body in body_ids {
            let (linear, angular) = world.body_velocity(body).unwrap();
            assert!(
                linear.length() < 0.2 && angular.length() < 1.0,
                "terrain: {terrain}, velocities {linear:?} {angular:?}"
            );
        }
    }
}

#[test]
fn composed_pool_filters_suppress_only_their_own_disabled_pairs() {
    let mut world = World3d::new();
    world.set_gravity(Vec3::ZERO).unwrap();
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let origin = drop_pose();
    let animation = bind(&asset, origin);
    let mut first = RagdollPool3d::new(&mut world, asset.clone(), 2, origin).unwrap();
    let mut second = RagdollPool3d::new(&mut world, asset.clone(), 1, origin).unwrap();
    assert_eq!(
        first
            .spawn(&mut world, RagdollMode::Dynamic, &animation, &animation, DT)
            .unwrap(),
        0
    );
    assert_eq!(
        first
            .spawn(&mut world, RagdollMode::Dynamic, &animation, &animation, DT)
            .unwrap(),
        1
    );
    assert_eq!(
        first.spawn(&mut world, RagdollMode::Dynamic, &animation, &animation, DT),
        Err(PhysicsError::CapacityExceeded)
    );
    second
        .activate(
            &mut world,
            0,
            RagdollMode::Dynamic,
            &animation,
            &animation,
            DT,
        )
        .unwrap();
    let matrix = asset.disabled_pairs();
    let first_bodies = first.instance(0).unwrap().body_ids();
    let second_bodies = first.instance(1).unwrap().body_ids();
    let third_bodies = second.instance(0).unwrap().body_ids();
    fn send_sync<T: Send + Sync>(_: &T) {}
    let filters = [first.collision_filter(), second.collision_filter()];
    send_sync(&filters);
    let filter = |a, b| {
        filters
            .iter()
            .all(|f: &RagdollCollisionFilter<'_>| f.should_collide_bodies(a, b))
    };
    let shape = ShapeId::from_raw(0, 1);
    for &(parent, child) in matrix {
        for bodies in [first_bodies, second_bodies, third_bodies] {
            assert!(!filters.iter().all(|f| f.should_collide(
                shape,
                bodies[child],
                0,
                shape,
                bodies[parent],
                0
            )));
        }
        assert!(filter(first_bodies[parent], third_bodies[child]));
    }
    let policies = [&filters[1] as &dyn PureParallelContactFilter];
    let combined =
        baryx_core::FilterAnd(first.collision_filter(), baryx_core::AllFilters(&policies));
    world
        .step_with_filter(DT, &InlineScheduler, &combined)
        .unwrap();
    assert!(
        world
            .events()
            .contacts
            .iter()
            .all(|event| filter(event.body_a, event.body_b))
    );
    assert!(world.events().contacts.iter().any(|event| {
        first_bodies.contains(&event.body_a) && third_bodies.contains(&event.body_b)
    }));
}

#[test]
fn velocity_handoff_park_and_replay_preserve_ids_and_exact_state() {
    let mut world = World3d::new();
    floor(&mut world);
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let origin = drop_pose();
    let current = bind(&asset, origin);
    let delta = 0.006;
    let previous: Vec<_> = current
        .iter()
        .map(|pose| {
            BodyPose3d::new(
                pose.p - Vec3::X * (2.0 * DT),
                -(Quat::from_axis_angle(Vec3::Z, -delta) * pose.q),
            )
        })
        .collect();
    let mut pool = RagdollPool3d::new(&mut world, asset, 1, origin).unwrap();
    let bodies = pool.instance(0).unwrap().body_ids().to_vec();
    let joints = pool.instance(0).unwrap().joint_ids().to_vec();
    let count = world.body_count();
    pool.activate(
        &mut world,
        0,
        RagdollMode::Kinematic,
        &current,
        &current,
        DT,
    )
    .unwrap();
    pool.activate(&mut world, 0, RagdollMode::Dynamic, &previous, &current, DT)
        .unwrap();
    for &body in &bodies {
        let (linear, angular) = world.body_velocity(body).unwrap();
        assert!((linear - Vec3::X * 2.0).length() < 1e-5);
        assert!((angular - Vec3::Z * (delta / DT)).length() < 1e-5);
    }
    for _ in 0..17 {
        pool.step(&mut world, DT).unwrap();
    }
    let mut snapshot = World3dSnapshot::default();
    world.capture_snapshot(&mut snapshot);
    let mut snapshot_payload = Vec::new();
    pool.capture_state(&mut snapshot_payload);
    let before = world.state_digest(DigestMode::ExactInternal).unwrap();
    let mut poses = vec![Transform3::IDENTITY; bodies.len()];
    let mut trace = Vec::new();
    for _ in 0..120 {
        pool.step(&mut world, DT).unwrap();
        pool.instance(0)
            .unwrap()
            .read_world_poses(&world, &mut poses)
            .unwrap();
        trace.push((
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            poses.clone(),
        ));
    }
    pool.park(&mut world, 0).unwrap();
    assert_eq!(pool.instance(0).unwrap().mode(), RagdollMode::Parked);
    assert_eq!(world.awake_dynamic_body_count(), 0);
    assert_eq!(world.body_count(), count);
    pool.step(&mut world, DT).unwrap();
    assert!(
        world
            .events()
            .contacts
            .iter()
            .all(|event| event.kind == ContactEventKind::End)
    );
    pool.step(&mut world, DT).unwrap();
    assert!(world.events().contacts.is_empty());

    world.restore_snapshot(&snapshot).unwrap();
    pool.restore_state(&snapshot_payload).unwrap();
    assert_eq!(pool.instance(0).unwrap().mode(), RagdollMode::Dynamic);
    assert_eq!(
        before,
        world.state_digest(DigestMode::ExactInternal).unwrap()
    );
    assert_eq!(pool.instance(0).unwrap().body_ids(), bodies);
    assert_eq!(pool.instance(0).unwrap().joint_ids(), joints);
    for (expected, saved) in trace {
        pool.step(&mut world, DT).unwrap();
        pool.instance(0)
            .unwrap()
            .read_world_poses(&world, &mut poses)
            .unwrap();
        assert_eq!(
            expected,
            world.state_digest(DigestMode::ExactInternal).unwrap()
        );
        assert_eq!(poses, saved);
    }
}

#[test]
fn kinematic_sweep_reaches_animation_target_and_pushes_props() {
    let mut world = World3d::new();
    world.set_gravity(Vec3::ZERO).unwrap();
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let asset = RagdollAsset3d::new(vec![asset.bones()[0].clone()], &[]).unwrap();
    let origin = BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY);
    let mut pool = RagdollPool3d::new(&mut world, asset, 1, origin).unwrap();
    let prop = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::X * 0.355))
        .unwrap();
    world
        .attach_shape(
            prop,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.125).unwrap())),
        )
        .unwrap();
    pool.activate(
        &mut world,
        0,
        RagdollMode::Kinematic,
        &[origin],
        &[origin],
        DT,
    )
    .unwrap();
    let target = BodyPose3d::new(Vec3::X * 0.06, Quat::IDENTITY);
    pool.drive_kinematic(&mut world, 0, &[origin], &[target], DT)
        .unwrap();
    pool.step(&mut world, DT).unwrap();
    let limb = pool.instance(0).unwrap().body_ids()[0];
    assert_eq!(world.body_transform(limb), Some(target));
    assert!(world.body_velocity(prop).unwrap().0.x > 0.5);
}

#[test]
fn active_drive_tracks_with_host_balance_and_restores_cached_targets() {
    let mut world = World3d::new();
    let ground = floor(&mut world);
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let origin = BodyPose3d::new(Vec3::Y * 0.876, Quat::IDENTITY);
    let animation = bind(&asset, origin);
    let mut target: Vec<_> = asset.bones().iter().map(|bone| bone.bind_pose).collect();
    let mode = RagdollMode::ActiveDrive {
        stiffness: 1400.0,
        damping: 75.0,
        max_torque: 290.0,
    };
    let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 1, origin).unwrap();
    pool.activate(&mut world, 0, mode, &animation, &animation, DT)
        .unwrap();
    target[5].q = Quat::from_axis_angle(Vec3::X, -0.55);
    pool.set_active_target(0, &target).unwrap();
    let bodies = pool.instance(0).unwrap().body_ids();
    let root = bodies[0];
    let foot_indices = [10, 13];
    let feet = foot_indices.map(|index| bodies[index]);
    let balanced_step = |world: &mut World3d, pool: &mut RagdollPool3d| {
        let pose = world.body_transform(root).unwrap();
        let (linear, angular) = world.body_velocity(root).unwrap();
        let force =
            Vec3::new(pose.p.x, 0.0, pose.p.z) * -300.0 - Vec3::new(linear.x, 0.0, linear.z) * 90.0;
        let forward = pose.q.rotate(Vec3::Z);
        let torque = pose.q.rotate(Vec3::Y).cross(Vec3::Y) * 150.0 + Vec3::Y * (-forward.x * 80.0)
            - angular * 7.0;
        world.apply_force(root, force).unwrap();
        world.apply_torque(root, torque).unwrap();
        pool.step(world, DT).unwrap();
    };
    let mut landed_feet = [false; 2];
    for _ in 0..40 {
        balanced_step(&mut world, &mut pool);
        for (foot, landed) in feet.into_iter().zip(&mut landed_feet) {
            *landed |= world.events().contacts.iter().any(|event| {
                event.kind == ContactEventKind::Begin
                    && ((event.body_a == ground && event.body_b == foot)
                        || (event.body_b == ground && event.body_a == foot))
            });
        }
    }
    assert_eq!(landed_feet, [true; 2]);
    let mut snapshot = World3dSnapshot::default();
    world.capture_snapshot(&mut snapshot);
    let mut snapshot_payload = Vec::new();
    pool.capture_state(&mut snapshot_payload);
    let before = world.state_digest(DigestMode::ExactInternal).unwrap();
    let mut poses = vec![Transform3::IDENTITY; asset.bones().len()];
    let mut replay = |world: &mut World3d, pool: &mut RagdollPool3d| {
        world.apply_impulse(root, Vec3::new(1.8, 0.0, 0.6)).unwrap();
        for _ in 0..160 {
            balanced_step(world, pool);
            assert!(world.body_transform(root).unwrap().p.y > 0.74);
        }
        for (index, foot) in foot_indices.into_iter().zip(feet) {
            let bone = &asset.bones()[index];
            let pose = world.body_transform(foot).unwrap();
            let bounds = bone.shape.compute_aabb(
                Transform3 {
                    p: pose.p,
                    q: pose.q,
                } * bone.shape_local_pose,
            );
            assert!(bounds.min.y.abs() < 0.01);
        }
        let (linear, angular) = world.body_velocity(root).unwrap();
        assert!(linear.length() < 0.5 && angular.length() < 2.0);
        let instance = pool.instance(0).unwrap();
        instance.read_local_bone_poses(world, &mut poses).unwrap();
        assert!(
            poses[0].p.y > 0.74 && poses[0].q.rotate(Vec3::Y).y > 0.90,
            "root {:?}",
            poses[0]
        );
        assert!(
            poses[5].q.dot(target[5].q).abs() > 0.995,
            "elbow {:?}",
            poses[5]
        );
        (
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            poses.clone(),
        )
    };
    let expected = replay(&mut world, &mut pool);
    let mut original = Vec::new();
    pool.capture_state(&mut original);
    pool.set_active_target(0, &vec![Transform3::IDENTITY; asset.bones().len()])
        .unwrap();
    let mut changed = Vec::new();
    pool.capture_state(&mut changed);
    assert_ne!(original, changed);
    assert_eq!(
        expected.0,
        world.state_digest(DigestMode::ExactInternal).unwrap()
    );
    pool.park(&mut world, 0).unwrap();
    world.restore_snapshot(&snapshot).unwrap();
    pool.restore_state(&snapshot_payload).unwrap();
    assert_eq!(
        before,
        world.state_digest(DigestMode::ExactInternal).unwrap()
    );
    assert_eq!(pool.instance(0).unwrap().mode(), mode);
    assert_eq!(expected, replay(&mut world, &mut pool));
}

#[cfg(feature = "std")]
#[test]
fn impulses_and_contacts_match_simd_widths_and_worker_counts() {
    use baryx_3d::{ResidentThreadPool, SimdMode};
    let run = |mode: SimdMode, workers| {
        let mut world = World3d::new();
        let mut config = *world.config();
        config.simd_mode = mode;
        world.set_config(config).unwrap();
        let scheduler = ResidentThreadPool::new(workers);
        floor(&mut world);
        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let origin = BodyPose3d::new(Vec3::Y, Quat::from_axis_angle(Vec3::Z, 0.25));
        let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 3, origin).unwrap();
        for index in 0..3 {
            let animation = bind(
                &asset,
                BodyPose3d::new(origin.p + Vec3::X * (index as f32 * 3.0 - 3.0), origin.q),
            );
            let mode = if index == 1 {
                RagdollMode::ActiveDrive {
                    stiffness: 600.0,
                    damping: 45.0,
                    max_torque: 160.0,
                }
            } else {
                RagdollMode::Dynamic
            };
            pool.activate(&mut world, index, mode, &animation, &animation, DT)
                .unwrap();
            if index == 1 {
                let mut target: Vec<_> = asset.bones().iter().map(|bone| bone.bind_pose).collect();
                target[5].q = Quat::from_axis_angle(Vec3::X, -0.65);
                pool.set_active_target(index, &target).unwrap();
            }
        }
        for _ in 0..36 {
            pool.step_with_scheduler(&mut world, DT, &scheduler)
                .unwrap();
        }
        world.state_digest(DigestMode::ExactInternal).unwrap()
    };
    let reference = run(SimdMode::Scalar4, 1);
    for mode in [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        for workers in 1..=16 {
            assert_eq!(
                reference,
                run(mode, workers),
                "{mode:?} with {workers} workers"
            );
        }
    }
}

fn offset_handoff<P: baryx_3d::WorldPos3>(origin: P) {
    use baryx_3d::World3dCore;
    let mut world = World3dCore::<P>::new();
    let mut bone = RagdollAsset3d::humanoid_preset().unwrap().bones()[0].clone();
    let center = Vec3::new(0.25, 0.0003, 0.0);
    bone.shape_local_pose.p = center;
    let asset = RagdollAsset3d::new(vec![bone], &[]).unwrap();
    let delta = Vec3::new(0.0004, 0.0002, -0.0001);
    let previous = [BodyPose3d::new(origin, Quat::IDENTITY)];
    let current = [BodyPose3d::new(
        origin.add_f32(delta),
        Quat::from_xyzw(0.0, 0.0, 1.0, 0.0),
    )];
    let mut pool = RagdollPool3d::new(&mut world, asset, 1, previous[0]).unwrap();
    let id = pool.instance(0).unwrap().body_ids()[0];
    let dt = 0.125;
    let origin_velocity = delta * (1.0 / dt);
    let omega = Vec3::Z * (core::f32::consts::PI / dt);
    let check = |world: &World3dCore<P>, expected: Vec3| {
        let (v, w) = world.body_velocity(id).unwrap();
        assert!((v - expected).length() < 1e-6, "{v:?} vs {expected:?}");
        assert!((w - omega).length() < 1e-5, "{w:?}");
    };
    for mode in [
        RagdollMode::Dynamic,
        RagdollMode::ActiveDrive {
            stiffness: 1.0,
            damping: 1.0,
            max_torque: 1.0,
        },
    ] {
        pool.activate(&mut world, 0, mode, &previous, &current, dt)
            .unwrap();
        check(&world, (delta - center * 2.0) * (1.0 / dt));
        pool.activate(
            &mut world,
            0,
            RagdollMode::Kinematic,
            &previous,
            &current,
            dt,
        )
        .unwrap();
        check(&world, origin_velocity);
        pool.set_mode(&mut world, 0, mode).unwrap();
        check(&world, origin_velocity + omega.cross(-center));
        pool.set_mode(&mut world, 0, RagdollMode::Kinematic)
            .unwrap();
        check(&world, origin_velocity);
        pool.drive_kinematic(&mut world, 0, &previous, &current, dt)
            .unwrap();
        check(&world, origin_velocity);
    }
}

#[test]
fn offset_com_handoff_at_origin() {
    offset_handoff(Vec3::ZERO);
}

#[cfg(feature = "f64-world")]
#[test]
fn offset_com_handoff_keeps_submillimeter_motion_at_50_km() {
    offset_handoff(DVec3::new(50_000.0, -50_000.0, 50_000.0));
}
