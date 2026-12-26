//! A single test isolates process-wide allocation counts.
#![cfg(feature = "std")]
#![forbid(unsafe_code)]
use baryx_3d::{
    BodyDesc3d, BodyPose3d, Box3d, Capsule3d, Quat, QueryFilter3d, Shape3d, ShapeDesc3d,
    Transform3, Vec3, World3d,
};
use baryx_core::disjoint::CountingSystem;
use baryx_ragdoll::*;
#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();
#[test]
fn physical_animation_and_get_up() {
    mixer();
    clearance();
    handoff();
}
fn mixer() {
    let anim = [Transform3::IDENTITY; 3];
    let mut sim = anim;
    sim[1] = Transform3 {
        p: Vec3::Y * 2.,
        q: -Quat::from_axis_angle(Vec3::X, 1.),
    };
    let mut mixer = PoseMixer3d::new(&[BoneBlend3d::default(); 3]).unwrap();
    mixer.apply_hit_impulse_mask(&[1, 2], 0.5, 0., 1.).unwrap();
    assert!(mixer.apply_hit_impulse_mask(&[1, 3], 1., 1., 2.).is_err());
    let mut out = anim;
    mixer.mix_parent_space_poses(&anim, &sim, &mut out).unwrap();
    assert_eq!(out[1].p, Vec3::Y);
    assert!(out[1].q.dot(Quat::from_axis_angle(Vec3::X, 0.5)) > 0.99999);
    assert_eq!(out[0], anim[0]);
    let asset = asset();
    let mapper = SkeletonMapper3d::new(&asset, &anim, &[1]).unwrap();
    let mut controls = [BoneControl3d::default()];
    mixer.write_drive_weights(&mapper, &mut controls).unwrap();
    assert_eq!(controls[0].stiffness_scale, 0.);
    assert_eq!(controls[0].damping_scale, 1.);
    let mut anim = anim;
    anim[2].q = -Quat::IDENTITY;
    let mut tick = || {
        mixer.mix_parent_space_poses(&anim, &sim, &mut out).unwrap();
        mixer
            .mix_world_poses_via_mapper(&mapper, &anim, &[sim[1]], &mut out)
            .unwrap();
        assert_eq!(out[2], anim[2]);
        assert_eq!(out[0], anim[0]);
        assert_eq!(out[1].p, Vec3::Y);
        mixer.step_recovery(0.).unwrap();
    };
    tick();
    let before = COUNTER.counts();
    for _ in 0..128 {
        tick();
    }
    assert_eq!(before, COUNTER.counts());
    mixer.step_recovery(0.25).unwrap();
    assert_eq!(mixer.weights()[1].physics_weight, 0.25);
    assert_eq!(mixer.weights()[1].drive_weight, 0.25);
    mixer.step_recovery(1.).unwrap();
    assert_eq!(mixer.weights()[1], BoneBlend3d::default());
}
fn asset() -> RagdollAsset3d {
    RagdollAsset3d::new(
        vec![RagdollAsset3d::humanoid_preset().unwrap().bones()[0].clone()],
        &[],
    )
    .unwrap()
}
fn clearance() {
    use LyingOrientation3d::*;
    for (axis, orientation) in [
        (-Vec3::X, Supine),
        (Vec3::X, Prone),
        (Vec3::Z, LeftSide),
        (-Vec3::Z, RightSide),
    ] {
        let q = Quat::from_axis_angle(axis, core::f32::consts::FRAC_PI_2);
        assert_eq!(classify_lying_orientation(q, Vec3::Y), orientation);
        let aligned = compute_aligned_root(Transform3 { p: Vec3::X, q }, Vec3::Y);
        assert_eq!(aligned.p, Vec3::X);
        assert!((aligned.q.rotate(Vec3::Y) - Vec3::Y).length() < 1e-5);
    }
    let mut world = World3d::new();
    let roof = world
        .create_body(BodyDesc3d::static_at(Vec3::Y * 1.5))
        .unwrap();
    world
        .attach_shape(
            roof,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(2., 0.1, 2.)).unwrap(),
            )),
        )
        .unwrap();
    world.sync_queries().unwrap();
    let capsule = Capsule3d {
        a: Vec3::Y * 0.3,
        b: Vec3::Y * 1.5,
        radius: 0.3,
    };
    let clear = |x| {
        check_stand_clearance(
            &world,
            Transform3 {
                p: Vec3::X * x,
                q: Quat::IDENTITY,
            },
            capsule,
            QueryFilter3d::ALL,
        )
        .unwrap()
    };
    assert!(!clear(0.));
    assert!(clear(3.));
}
fn handoff() {
    let mut world = World3d::new();
    let pose = BodyPose3d::new(Vec3::Y, Quat::IDENTITY);
    let mut pool = RagdollPool3d::new(&mut world, asset(), 1, pose).unwrap();
    pool.spawn(&mut world, RagdollMode::Dynamic, &[pose], &[pose], 0.01)
        .unwrap();
    let body = pool.instance(0).unwrap().body_ids()[0];
    world.set_body_linear_velocity(body, Vec3::Z).unwrap();
    let drive = RagdollDrive3d {
        stiffness: 100.,
        damping: 5.,
        max_torque: 10.,
    };
    let mut clock = GetUpTransition3d::new(1.).unwrap();
    clock.advance(0.5, false).unwrap();
    assert_eq!(clock.blend_alpha(), 0.);
    clock
        .step_pool(&mut pool, &mut world, 0, drive, 0.5, true)
        .unwrap();
    assert_eq!(clock.blend_alpha(), 0.5);
    assert!(matches!(
        pool.instance(0).unwrap().mode(),
        RagdollMode::ActiveDrive { .. }
    ));
    let mut replay = GetUpTransition3d::from_bits(clock.to_bits()).unwrap();
    replay.advance(0.5, true).unwrap();
    clock
        .step_pool(&mut pool, &mut world, 0, drive, 0.5, true)
        .unwrap();
    assert_eq!(clock, replay);
    assert_eq!(pool.instance(0).unwrap().mode(), RagdollMode::Kinematic);
    assert_eq!(world.body_velocity(body).unwrap(), (Vec3::Z, Vec3::ZERO));
}
