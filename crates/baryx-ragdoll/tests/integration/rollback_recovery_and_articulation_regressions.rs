//! Rollback, recovery, and articulation compatibility regressions.
use baryx_3d::{BodyPose3d, DigestMode, Quat, Transform3, Vec3, World3d, World3dSnapshot};
use baryx_core::RollbackParticipant;
use baryx_ragdoll::*;

const DT: f32 = 1. / 60.;
fn asset(n: usize) -> RagdollAsset3d {
    RagdollAsset3d::new(
        RagdollAsset3d::humanoid_preset().unwrap().bones()[..n].to_vec(),
        &[],
    )
    .unwrap()
}
fn pose(x: f32) -> BodyPose3d {
    BodyPose3d::new(Vec3::new(x, 2., 0.), Quat::IDENTITY)
}
#[cfg(feature = "articulation")]
#[test]
fn articulated_control_prepares_once_per_tick_across_rollback() {
    let mut world = World3d::new();
    let asset = asset(2);
    let local: Vec<_> = asset.bones().iter().map(|bone| bone.bind_pose).collect();
    let mut ragdoll = ArticulatedRagdoll3d::spawn(&mut world, asset, pose(0.)).unwrap();
    let gains = RagdollDrive3d {
        stiffness: 100.,
        damping: 10.,
        max_torque: 50.,
    };
    let mut unprepared = Vec::new();
    ragdoll.capture_state(&mut unprepared);
    ragdoll
        .prepare_control(&mut world, &local, gains, DT)
        .unwrap();
    let mut prepared = Vec::new();
    ragdoll.capture_state(&mut prepared);
    assert_ne!(prepared, unprepared);
    let mut snapshot = World3dSnapshot::default();
    world.capture_snapshot(&mut snapshot);
    let expected = world.state_digest(DigestMode::ExactInternal).unwrap();

    world.step(DT).unwrap();
    ragdoll.step_control(&mut world, &local, gains, DT).unwrap();
    world.restore_snapshot(&snapshot).unwrap();
    ragdoll.restore_state(&prepared).unwrap();
    assert_eq!(
        ragdoll.prepare_control(&mut world, &local, gains, DT),
        Err(baryx_3d::PhysicsError::InvalidParameter)
    );
    assert_eq!(
        ragdoll.step_control(&mut world, &local, gains, DT),
        Err(baryx_3d::PhysicsError::InvalidParameter)
    );
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        expected
    );
    let mut restored = Vec::new();
    ragdoll.capture_state(&mut restored);
    assert_eq!(restored, prepared);

    ragdoll.restore_state(&unprepared).unwrap();
    ragdoll
        .prepare_control(&mut world, &local, gains, DT)
        .unwrap();
}

fn support(pool: &mut RagdollPool3d) {
    pool.set_physics_control(
        0,
        PhysicsControlSettings3d {
            enabled: true,
            world_controls: vec![WorldSpaceControl3d::upright_pelvis()],
            ..Default::default()
        },
    )
    .unwrap();
}
#[test]
fn implicit_targets_survive_activation_and_origin_shift_replay() {
    for (spawn, shift) in [(12., 0.), (0., 512.), (12., 512.)] {
        let mut world = World3d::new();
        world.set_gravity(Vec3::ZERO).unwrap();
        let mut pool = RagdollPool3d::new(&mut world, asset(1), 2, pose(0.)).unwrap();
        pool.activate(
            &mut world,
            0,
            RagdollMode::Dynamic,
            &[pose(spawn)],
            &[pose(spawn)],
            DT,
        )
        .unwrap();
        if shift != 0. {
            world.shift_origin(Vec3::X * shift).unwrap();
            pool.shift_origin(Vec3::X * shift).unwrap();
        }
        let mut snapshot = World3dSnapshot::default();
        world.capture_snapshot(&mut snapshot);
        let mut snapshot_payload = Vec::new();
        pool.capture_state(&mut snapshot_payload);
        let replay = |world: &mut World3d, pool: &mut RagdollPool3d| {
            support(pool);
            pool.step(world, DT).unwrap();
            let body = pool.instance(0).unwrap().body_ids()[0];
            assert_eq!(world.body_transform(body).unwrap().p.x, spawn - shift);
            world.state_digest(DigestMode::ExactInternal).unwrap()
        };
        let expected = replay(&mut world, &mut pool);
        pool.set_world_control_poses(0, &[pose(123.)]).unwrap();
        world.restore_snapshot(&snapshot).unwrap();
        pool.restore_state(&snapshot_payload).unwrap();
        assert_eq!(expected, replay(&mut world, &mut pool));
    }
}
#[test]
fn detached_limb_falls_while_pelvis_is_supported() {
    let mut world = World3d::new();
    let asset = asset(2);
    let mut bind = [pose(0.); 2];
    asset.write_bind_poses(pose(0.), &mut bind).unwrap();
    let mut pool = RagdollPool3d::new(&mut world, asset, 1, pose(0.)).unwrap();
    pool.spawn(&mut world, RagdollMode::Dynamic, &bind, &bind, DT)
        .unwrap();
    pool.detach_limb(&mut world, 0, 1).unwrap();
    // Separate the overlapping bind colliders so only gravity acts on the limb.
    world
        .set_body_transform(
            pool.instance(0).unwrap().body_ids()[1],
            Vec3::X * 5.,
            Quat::IDENTITY,
        )
        .unwrap();
    support(&mut pool);
    pool.step(&mut world, DT).unwrap();
    let ids = pool.instance(0).unwrap().body_ids();
    assert!(world.body_velocity(ids[0]).unwrap().0.y.abs() < 0.01);
    assert!(world.body_velocity(ids[1]).unwrap().0.y < -0.1);
}
#[test]
fn vertical_facing_jitter_preserves_heading_and_clock_is_canonical() {
    for sign in [-1., 1.] {
        for jitter in [-0.015, 0., 0.015] {
            let q = Quat::from_axis_angle(Vec3::X, sign * core::f32::consts::FRAC_PI_2 + jitter);
            let root = compute_aligned_root(Transform3 { p: Vec3::ZERO, q }, Vec3::Y);
            assert!(root.q.rotate(Vec3::X).dot(Vec3::X) > 0.999);
        }
    }
    for t in [-0.0f32, 1e-25] {
        let mut clock = GetUpTransition3d::from_bits([t.to_bits(), 1f32.to_bits()]).unwrap();
        assert_eq!(clock.to_bits()[0], 0);
        clock.advance(1e-25, true).unwrap();
        assert_eq!(clock.to_bits()[0], 0);
    }
    assert!(GetUpTransition3d::new(1e-25).is_err());
}
#[cfg(feature = "f64-world")]
#[test]
fn recovery_preserves_wide_position() {
    use baryx_3d::{Capsule3d, DVec3, QueryFilter3d, World3dF64};
    let mut world = World3dF64::new();
    world.sync_queries().unwrap();
    let p = DVec3::new(1e9 + 0.25, 2., 0.);
    let root = compute_aligned_root_pose(BodyPose3d::new(p, Quat::IDENTITY), Vec3::Y);
    assert_eq!(p, root.p);
    assert!(
        check_stand_clearance(
            &world,
            root,
            Capsule3d {
                a: Vec3::ZERO,
                b: Vec3::Y,
                radius: 0.2
            },
            QueryFilter3d::ALL
        )
        .unwrap()
    );
}
#[cfg(feature = "articulation")]
#[test]
fn simultaneous_slots_zero_generation_515_and_34_generation_one() {
    let mut world = World3d::new();
    let asset = asset(1);
    let spawn =
        |world: &mut World3d| ArticulatedRagdoll3d::spawn(world, asset.clone(), pose(0.)).unwrap();
    let mut first = spawn(&mut world);
    while first.id().raw() < 515 {
        first.destroy(&mut world).unwrap();
        first = spawn(&mut world);
    }
    assert_eq!(first.id().raw(), 515);
    for slot in 1..=34u64 {
        let next = spawn(&mut world);
        assert_eq!(next.id().raw(), (slot << 32) | 1);
    }
    let mut snapshot = World3dSnapshot::default();
    world.capture_snapshot(&mut snapshot);
    let mut snapshot_payload = Vec::new();
    first.capture_state(&mut snapshot_payload);
    world.restore_snapshot(&snapshot).unwrap();
    first.restore_state(&snapshot_payload).unwrap();
}
#[cfg(feature = "articulation")]
#[test]
fn changed_drive_invalidates_articulated_snapshot() {
    let mut a = World3d::new();
    let mut b = World3d::new();
    let asset = asset(2);
    let mut bones = asset.bones().to_vec();
    bones[1].joint.as_mut().unwrap().drive.stiffness += 1.;
    let source = ArticulatedRagdoll3d::spawn(&mut a, asset, pose(0.)).unwrap();
    let mut target =
        ArticulatedRagdoll3d::spawn(&mut b, RagdollAsset3d::new(bones, &[]).unwrap(), pose(0.))
            .unwrap();
    let mut snapshot = Vec::new();
    source.capture_state(&mut snapshot);
    assert!(target.restore_state(&snapshot).is_err());
}

#[test]
fn soak_yaw_pitch_preserves_tier1_target_bits() {
    let mut w = World3d::new();
    let mut pool = RagdollPool3d::new(&mut w, asset(1), 1, pose(0.)).unwrap();
    let q = Quat::from_axis_angle(Vec3::Y, 0.8) * Quat::from_axis_angle(Vec3::X, 0.18);
    let target = BodyPose3d::new(Vec3::Y * 2., q);
    pool.activate(&mut w, 0, RagdollMode::Dynamic, &[target], &[target], DT)
        .unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut data = Vec::new();
    pool.capture_state(&mut data);
    let q = q.normalize().canonical_hemisphere();
    let bits = [q.x, q.y, q.z, q.w].map(f32::to_le_bytes).concat();
    assert_eq!(&data[data.len() - 40..data.len() - 24], bits);
    pool.park(&mut w, 0).unwrap();
    pool.validate_state(&data).unwrap();
    assert_eq!(pool.instance(0).unwrap().mode(), RagdollMode::Parked);
    let mut bad = data.clone();
    bad.pop();
    assert!(pool.restore_state(&bad).is_err());
    assert_eq!(pool.instance(0).unwrap().mode(), RagdollMode::Parked);
    w.restore_snapshot(&snap).unwrap();
    pool.restore_state(&data).unwrap();
    let mut again = Vec::new();
    pool.capture_state(&mut again);
    assert_eq!(data, again);
    for word in [(-0.0f32).to_bits(), 1, f32::NAN.to_bits(), 2f32.to_bits()] {
        let mut invalid = data.clone();
        let offset = data.len() - 40;
        invalid[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
        assert!(pool.restore_state(&invalid).is_err());
        again.clear();
        pool.capture_state(&mut again);
        assert_eq!(data, again);
    }
}

#[test]
fn detachment_releases_only_the_ragdoll_layer() {
    let mut w = World3d::new();
    let asset = RagdollAsset3d::new(asset(2).bones().to_vec(), &[(0, 1)]).unwrap();
    let mut bind = [pose(0.); 2];
    asset.write_bind_poses(pose(0.), &mut bind).unwrap();
    let mut pool = RagdollPool3d::new(&mut w, asset, 1, pose(0.)).unwrap();
    let ids = pool.instance(0).unwrap().body_ids();
    let (a, b) = (ids[0], ids[1]);
    w.ignore_body_pair(a, b).unwrap();
    pool.spawn(&mut w, RagdollMode::Dynamic, &bind, &bind, DT)
        .unwrap();
    assert!(!pool.collision_filter().should_collide_bodies(a, b));
    pool.detach_limb(&mut w, 0, 1).unwrap();
    assert!(pool.collision_filter().should_collide_bodies(a, b));
    assert!(w.is_body_pair_ignored(a, b));
    pool.park(&mut w, 0).unwrap();
    assert!(w.is_body_pair_ignored(a, b));
    pool.spawn(&mut w, RagdollMode::Dynamic, &bind, &bind, DT)
        .unwrap();
    w.remove_ignored_body_pair(a, b).unwrap();
    assert!(w.is_body_pair_ignored(a, b));
    pool.detach_limb(&mut w, 0, 1).unwrap();
    assert!(!w.is_body_pair_ignored(a, b));
}

#[test]
fn explosion_projection_preserves_velocity_and_skips_severed_joints() {
    let mut w = World3d::new();
    let asset = asset(2);
    let mut bind = [pose(0.); 2];
    asset.write_bind_poses(pose(0.), &mut bind).unwrap();
    let mut pool = RagdollPool3d::new(&mut w, asset, 1, pose(0.)).unwrap();
    pool.spawn(&mut w, RagdollMode::Dynamic, &bind, &bind, DT)
        .unwrap();
    let inst = pool.instance(0).unwrap();
    let joint = *w.joint_desc(inst.joint_ids()[0]).unwrap();
    let limb = joint.body_b;
    let separation = |w: &World3d| {
        let a = w.body_transform(joint.body_a).unwrap();
        let b = w.body_transform(limb).unwrap();
        (a.p + a.q.rotate(joint.frame.local_anchor_a)
            - b.p
            - b.q.rotate(joint.frame.local_anchor_b))
        .length()
    };
    w.apply_impulse(limb, Vec3::X * 9000.).unwrap();
    pool.step(&mut w, DT).unwrap();
    let p = w.body_transform(limb).unwrap();
    w.set_body_transform(limb, p.p + Vec3::X * 20., p.q)
        .unwrap();
    let velocity = w.body_velocity(limb);
    let before = separation(&w);
    assert!(before > 10.);
    pool.project_joint_positions(&mut w, 0).unwrap();
    assert_eq!(before, separation(&w));
    pool.project_joint_positions(&mut w, 4).unwrap();
    assert!(separation(&w) < 1e-4);
    assert_eq!(velocity, w.body_velocity(limb));
    pool.detach_limb(&mut w, 0, 1).unwrap();
    w.set_body_transform(limb, p.p, p.q).unwrap();
    let detached = w.body_transform(limb);
    pool.project_joint_positions(&mut w, 4).unwrap();
    assert_eq!(detached, w.body_transform(limb));
}

#[test]
fn ragdoll_rollback_rejects_noncanonical_targets() {
    let mut world = World3d::new();
    let mut subject = RagdollPool3d::new(&mut world, asset(1), 1, pose(0.)).unwrap();
    support(&mut subject);
    let mut bytes = Vec::new();
    subject.capture_state(&mut bytes);
    let rotation = 32 + 12 + 16;
    let pos = bytes.len() - 16 * 4;
    for (offset, bad) in [
        (0, -0.0f32),
        (4, f32::from_bits(1)),
        (12, -1.),
        (12, 2.),
        (12, 1.00002),
        (16, -0.),
        (20, 1e-25),
    ] {
        let mut corrupt = bytes.clone();
        let i = rotation + offset;
        corrupt[i..i + 4].copy_from_slice(&bad.to_le_bytes());
        assert_eq!(
            subject.validate_state(&corrupt),
            Err(baryx_3d::PhysicsError::InvalidParameter)
        );
    }
    for bad in [-0.0, f64::from_bits(1), 13.25000000001] {
        let mut corrupt = bytes.clone();
        corrupt[pos..pos + 8].copy_from_slice(&bad.to_le_bytes());
        assert_eq!(
            subject.restore_state(&corrupt),
            Err(baryx_3d::PhysicsError::InvalidParameter)
        );
    }
    subject.restore_state(&bytes).unwrap();
    let mut restored = Vec::new();
    subject.capture_state(&mut restored);
    assert_eq!(bytes, restored);
}

#[test]
fn ragdoll_rejects_signed_zero_and_tiny_hit_reaction_words() {
    let mut world = World3d::new();
    let mut pool = RagdollPool3d::new(&mut world, asset(1), 1, pose(0.)).unwrap();
    pool.spawn(
        &mut world,
        RagdollMode::Dynamic,
        &[pose(0.)],
        &[pose(0.)],
        DT,
    )
    .unwrap();
    pool.apply_hit_reaction(&mut world, 0, 0, Vec3::ZERO, 0.5, 1.)
        .unwrap();
    let mut bytes = Vec::new();
    pool.capture_state(&mut bytes);
    let i = bytes.len() - 16;
    assert_eq!(bytes[i..i + 4], 0.5f32.to_le_bytes());
    for bad in [-0.0f32, f32::from_bits(1), 1e-25] {
        bytes[i..i + 4].copy_from_slice(&bad.to_le_bytes());
        assert_eq!(
            pool.validate_state(&bytes),
            Err(baryx_3d::PhysicsError::InvalidParameter)
        );
    }
}

#[cfg(feature = "articulation")]
#[test]
fn articulated_default_targets_bind_the_spawn_origin() {
    let spawn = |x| ArticulatedRagdoll3d::spawn(&mut World3d::new(), asset(2), pose(x)).unwrap();
    let source = spawn(0.);
    let mut other = spawn(10.);
    let mut bytes = Vec::new();
    let mut shifted = Vec::new();
    source.capture_state(&mut bytes);
    other.capture_state(&mut shifted);
    assert_ne!(&bytes[..32], &shifted[..32]);
    assert_ne!(&bytes[32..], &shifted[32..]);
    assert!(other.validate_state(&bytes).is_err());
    assert!(other.restore_state(&bytes).is_err());
    spawn(0.).restore_state(&bytes).unwrap();
}

#[test]
fn pool_default_targets_bind_the_spawn_origin() {
    let mut world = World3d::new();
    let mut empty = World3dSnapshot::default();
    world.capture_snapshot(&mut empty);
    let mut spawn = |x| {
        world.restore_snapshot(&empty).unwrap();
        let asset = asset(2);
        let mut bind = [pose(x); 2];
        asset.write_bind_poses(pose(x), &mut bind).unwrap();
        let mut pool = RagdollPool3d::new(&mut world, asset, 1, pose(x)).unwrap();
        pool.spawn(&mut world, RagdollMode::Dynamic, &bind, &bind, DT)
            .unwrap();
        pool
    };
    let source = spawn(0.);
    let mut bytes = Vec::new();
    source.capture_state(&mut bytes);
    spawn(0.).restore_state(&bytes).unwrap();
    let mut other = spawn(10.);
    let mut before = Vec::new();
    other.capture_state(&mut before);
    // Default control omits the world targets. Only the binding digest distinguishes them.
    assert_eq!(&bytes[32..], &before[32..]);
    assert!(other.validate_state(&bytes).is_err());
    assert!(other.restore_state(&bytes).is_err());
    let mut after = Vec::new();
    other.capture_state(&mut after);
    assert_eq!(after, before);
}

#[test]
fn reverse_reattachment_order_restores_exact_joint_bindings_across_branches() {
    let mut world = World3d::new();
    let asset = asset(2);
    let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 2, pose(0.)).unwrap();
    let activate = |pool: &mut RagdollPool3d, world: &mut World3d, slot| {
        let origin = pose(slot as f32 * 10.);
        let mut bind = [origin; 2];
        asset.write_bind_poses(origin, &mut bind).unwrap();
        pool.activate(world, slot, RagdollMode::Dynamic, &bind, &bind, DT)
            .unwrap();
    };
    let handles =
        |pool: &RagdollPool3d| [0, 1].map(|s| pool.instance(s).unwrap().live_joint_id(0).unwrap());
    let capture = |pool: &RagdollPool3d| {
        let mut bytes = Vec::new();
        pool.capture_state(&mut bytes);
        bytes
    };
    for slot in [0, 1] {
        activate(&mut pool, &mut world, slot);
        pool.detach_limb(&mut world, slot, 1).unwrap();
    }
    let mut detached = World3dSnapshot::default();
    world.capture_snapshot(&mut detached);
    let base = capture(&pool);
    for slot in [0, 1] {
        activate(&mut pool, &mut world, slot);
    }
    let mut branch = World3dSnapshot::default();
    world.capture_snapshot(&mut branch);
    let expected = world.state_digest(DigestMode::ExactInternal).unwrap();
    let a = capture(&pool);
    let [first, second] = handles(&pool);

    world.restore_snapshot(&detached).unwrap();
    pool.restore_state(&base).unwrap();
    for slot in [1, 0] {
        activate(&mut pool, &mut world, slot);
    }
    assert_eq!(handles(&pool), [second, first]);
    let b = capture(&pool);
    let mut swapped = b.clone();
    swapped[..32].copy_from_slice(&a[..32]);
    assert!(pool.restore_state(&swapped).is_err());
    // A has a valid binding digest, but B's world assigns its IDs to opposite slots.
    assert!(pool.restore_with_world(&world, &a).is_err());
    assert_eq!(capture(&pool), b);

    world.restore_snapshot(&branch).unwrap();
    pool.validate_state(&a).unwrap();
    pool.restore_state(&a).unwrap();
    assert_eq!(handles(&pool), [first, second]);
    assert_eq!(capture(&pool), a);
    pool.restore_state(&b).unwrap();
    assert!(pool.detach_limb(&mut world, 0, 1).is_err());
    assert_eq!(capture(&pool), b);
    pool.restore_with_world(&world, &a).unwrap();
    assert_eq!(capture(&pool), a);
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        expected
    );
}

#[test]
fn swapped_live_joints_are_rejected_before_either_slot_changes() {
    let mut world = World3d::new();
    let asset = asset(2);
    let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 2, pose(0.)).unwrap();
    for x in [0., 10.] {
        let mut bind = [pose(x); 2];
        asset.write_bind_poses(pose(x), &mut bind).unwrap();
        pool.spawn(&mut world, RagdollMode::Dynamic, &bind, &bind, DT)
            .unwrap();
    }
    let mut original = Vec::new();
    pool.capture_state(&mut original);
    let ids = [0, 1].map(|s| pool.instance(s).unwrap().live_joint_id(0).unwrap());
    let mut swapped = original.clone();
    // Slot mode, two targets, two bone modes.
    let first = 44 + 4 * (4 + 2 * 8 + 2 * 4);
    let second = first + 4 * (4 + 2 * 8 + 2 * 4 + 2 + 4 + 1);
    for (offset, id) in [(first, ids[0]), (second, ids[1])] {
        assert_eq!(original[offset..offset + 4], id.index.to_le_bytes());
        assert_eq!(
            original[offset + 4..offset + 8],
            id.generation.to_le_bytes()
        );
    }
    swapped[first..first + 8].copy_from_slice(&original[second..second + 8]);
    swapped[second..second + 8].copy_from_slice(&original[first..first + 8]);
    assert!(pool.validate_state(&swapped).is_err());
    assert!(pool.restore_state(&swapped).is_err());
    let mut after = Vec::new();
    pool.capture_state(&mut after);
    assert_eq!(after, original);
    pool.detach_limb(&mut world, 0, 1).unwrap();
    assert!(world.joint_desc(ids[0]).is_none());
    assert!(world.joint_desc(ids[1]).is_some());
    pool.park(&mut world, 0).unwrap();
    let mut bind = [pose(0.); 2];
    asset.write_bind_poses(pose(0.), &mut bind).unwrap();
    pool.spawn(&mut world, RagdollMode::Dynamic, &bind, &bind, DT)
        .unwrap();
    let replacement = pool.instance(0).unwrap().live_joint_id(0).unwrap();
    assert_ne!(replacement, ids[0]);
    let mut reattached = Vec::new();
    pool.capture_state(&mut reattached);
    pool.restore_state(&original).unwrap();
    assert_eq!(pool.instance(0).unwrap().live_joint_id(0), Some(ids[0]));
    pool.restore_state(&reattached).unwrap();
    assert_eq!(
        pool.instance(0).unwrap().live_joint_id(0),
        Some(replacement)
    );
}

#[test]
fn pool_capture_replaces_one_snapshot_and_trait_appends() {
    let mut pool = RagdollPool3d::new(&mut World3d::new(), asset(1), 1, pose(0.)).unwrap();
    let mut bytes = Vec::new();
    pool.capture_state(&mut bytes);
    let first = bytes.clone();
    assert!(!first.is_empty());
    pool.capture_state(&mut bytes);
    assert_eq!(bytes, first);
    pool.restore_state(&bytes).unwrap();
    RollbackParticipant::capture_state(&pool, &mut bytes);
    assert_eq!(
        bytes.split_at(first.len()),
        (first.as_slice(), first.as_slice())
    );
}

#[cfg(feature = "articulation")]
#[test]
fn articulated_capture_replaces_one_snapshot_and_trait_appends() {
    let mut ragdoll = ArticulatedRagdoll3d::spawn(&mut World3d::new(), asset(2), pose(0.)).unwrap();
    let mut bytes = Vec::new();
    ragdoll.capture_state(&mut bytes);
    let first = bytes.clone();
    assert!(!first.is_empty());
    ragdoll.capture_state(&mut bytes);
    assert_eq!(bytes, first);
    ragdoll.restore_state(&bytes).unwrap();
    RollbackParticipant::capture_state(&ragdoll, &mut bytes);
    assert_eq!(
        bytes.split_at(first.len()),
        (first.as_slice(), first.as_slice())
    );
}

#[test]
fn split_step_breakage_round_trips_before_the_next_prepare() {
    let mut world = World3d::new();
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let mut bind = vec![pose(0.); asset.bones().len()];
    asset.write_bind_poses(pose(0.), &mut bind).unwrap();
    let mut pool = RagdollPool3d::new(&mut world, asset, 1, pose(0.)).unwrap();
    let slot = pool
        .spawn(&mut world, RagdollMode::Dynamic, &bind, &bind, DT)
        .unwrap();
    pool.set_limb_break_thresholds(&mut world, slot, 5, Some(50.), Some(10.))
        .unwrap();
    let forearm = pool.instance(slot).unwrap().body_ids()[5];
    world.apply_impulse(forearm, -Vec3::X * 40.).unwrap();
    pool.prepare_step(&mut world, DT).unwrap();
    world.step(DT).unwrap();
    assert!(!world.events().broken_joints.is_empty());
    pool.finish_step(&mut world).unwrap();
    assert_eq!(pool.instance(slot).unwrap().live_joint_id(4), None);
    let mut snapshot = World3dSnapshot::default();
    let mut bytes = Vec::new();
    world.capture_snapshot(&mut snapshot);
    pool.capture_state(&mut bytes);
    pool.park(&mut world, slot).unwrap();
    world.restore_snapshot(&snapshot).unwrap();
    pool.restore_with_world(&world, &bytes).unwrap();
    assert_eq!(pool.is_limb_detached(slot, 5), Some(true));
    let mut restored = Vec::new();
    pool.capture_state(&mut restored);
    assert_eq!(bytes, restored);
}

#[test]
fn failed_limb_cleanup_rolls_back_earlier_slots_and_collision_exclusions() {
    let mut world = World3d::new();
    let preset = RagdollAsset3d::humanoid_preset().unwrap();
    let asset = RagdollAsset3d::new(preset.bones()[..2].to_vec(), &[(0, 1)]).unwrap();
    let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 2, pose(0.)).unwrap();
    for x in [0., 5.] {
        let mut bind = [pose(x); 2];
        asset.write_bind_poses(pose(x), &mut bind).unwrap();
        pool.spawn(&mut world, RagdollMode::Dynamic, &bind, &bind, DT)
            .unwrap();
    }
    world
        .destroy_joint(pool.instance(0).unwrap().live_joint_id(0).unwrap())
        .unwrap();
    world
        .destroy_body(pool.instance(1).unwrap().body_ids()[1])
        .unwrap();
    assert!(world.events().broken_joints.is_empty());
    let digest = world.state_digest(DigestMode::ExactInternal).unwrap();
    let mut before = Vec::new();
    pool.capture_state(&mut before);
    assert_eq!(
        pool.finish_step(&mut world),
        Err(baryx_3d::PhysicsError::InvalidHandle)
    );
    let mut after = Vec::new();
    pool.capture_state(&mut after);
    assert_eq!(after, before);
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        digest
    );
}

#[test]
fn parked_joint_removal_round_trips_and_respawn_reattaches() {
    let mut world = World3d::new();
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let mut bind = vec![pose(0.); asset.bones().len()];
    asset.write_bind_poses(pose(0.), &mut bind).unwrap();
    let mut pool = RagdollPool3d::new(&mut world, asset, 1, pose(0.)).unwrap();
    world
        .destroy_joint(pool.instance(0).unwrap().live_joint_id(0).unwrap())
        .unwrap();
    pool.finish_step(&mut world).unwrap();
    let mut bytes = Vec::new();
    pool.capture_state(&mut bytes);
    pool.restore_with_world(&world, &bytes).unwrap();
    assert_eq!(pool.is_limb_detached(0, 1), Some(true));
    pool.spawn(&mut world, RagdollMode::Dynamic, &bind, &bind, DT)
        .unwrap();
    assert_eq!(pool.is_limb_detached(0, 1), Some(false));
}

#[test]
fn parked_pool_rejects_restored_joint_with_foreign_owners_before_stepping() {
    let mut world = World3d::new();
    let mut pool = RagdollPool3d::new(&mut world, asset(2), 1, pose(0.)).unwrap();
    let mut bytes = Vec::new();
    pool.capture_state(&mut bytes);
    let id = pool.instance(0).unwrap().live_joint_id(0).unwrap();
    let desc = *world.joint_desc(id).unwrap();
    // A separately restored world can reuse the joint handle on another pair.
    let mut peer = World3d::new();
    RagdollPool3d::new(&mut peer, asset(1), 2, pose(0.)).unwrap();
    let foreign = RagdollPool3d::new(&mut peer, asset(2), 1, pose(5.)).unwrap();
    assert_eq!(foreign.instance(0).unwrap().live_joint_id(0), Some(id));
    assert_ne!(peer.joint_desc(id).unwrap().body_a, desc.body_a);
    pool.restore_state(&bytes).unwrap();
    let before = peer.state_digest(DigestMode::ExactInternal).unwrap();
    let error = Err(baryx_3d::PhysicsError::InvalidParameter);
    assert_eq!(pool.prepare_step(&mut peer, DT), error);
    assert_eq!(pool.step(&mut peer, DT), error);
    assert_eq!(
        peer.state_digest(DigestMode::ExactInternal).unwrap(),
        before
    );
    assert!(peer.joint_desc(id).is_some());
}
