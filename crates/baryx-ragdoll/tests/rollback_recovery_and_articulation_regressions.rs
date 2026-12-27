//! Rollback, recovery, and articulation compatibility regressions.
#![forbid(unsafe_code)]
use baryx_3d::{BodyPose3d, DigestMode, Quat, Transform3, Vec3, World3d, World3dSnapshot};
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
        }
        let mut snapshot = World3dSnapshot::default();
        world.capture_snapshot(&mut snapshot);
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
    world.restore_snapshot(&snapshot).unwrap();
}
#[cfg(feature = "articulation")]
#[test]
fn changed_drive_invalidates_articulated_snapshot() {
    let mut a = World3d::new();
    let mut b = World3d::new();
    let asset = asset(2);
    let mut bones = asset.bones().to_vec();
    bones[1].joint.as_mut().unwrap().drive.stiffness += 1.;
    ArticulatedRagdoll3d::spawn(&mut a, asset, pose(0.)).unwrap();
    ArticulatedRagdoll3d::spawn(&mut b, RagdollAsset3d::new(bones, &[]).unwrap(), pose(0.))
        .unwrap();
    let mut snapshot = World3dSnapshot::default();
    a.capture_snapshot(&mut snapshot);
    assert!(b.restore_snapshot(&snapshot).is_err());
}
