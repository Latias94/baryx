//! Permanent Debug (`opt-level = 0`) stack-budget and inline-footprint contract gates.
//!
//! Windows main threads default to a 1 MiB stack; downstream engines (ECS, winit, renderer)
//! consume part of that budget before calling into Baryx. These gates enforce compact inline
//! footprints on worlds, snapshots, checkpoints, and extension controllers, and execute full
//! 2D/3D/f64-world initialization, CoW page reservation, mesh/heightfield stepping, rollback
//! capture/restore, binary roundtrip, and extension controllers inside a tight 256 KiB OS thread.

use core::mem::size_of;

use baryx::core::graph::ConstraintGraph;
use baryx::d2::{
    BodyDesc2d, Box2d, Shape2d, ShapeDesc2d, SolverConfig as SolverConfig2d, Vec2, World2d,
    World2dCoreCheckpoint, World2dSnapshot,
};
use baryx::d3::{
    BodyDesc3d, Box3d, DigestMode, HeightField3d, Shape3d, ShapeDesc3d, SolverConfig, Sphere3d,
    TriMesh3d, Vec3, World3d, World3dCoreCheckpoint, World3dSnapshot,
};

#[cfg(feature = "f64-world")]
use baryx::d2::{World2dF64, World2dF64Snapshot};
#[cfg(feature = "f64-world")]
use baryx::d3::{World3dF64, World3dF64Snapshot};

use crate::DT;

const DEBUG_THREAD_STACK_BYTES: usize = 256 * 1024;

#[test]
fn public_world_and_controller_inline_size_ceilings() {
    let w3 = size_of::<World3d>();
    let s3 = size_of::<World3dSnapshot>();
    let c3 = size_of::<World3dCoreCheckpoint>();
    let w2 = size_of::<World2d>();
    let s2 = size_of::<World2dSnapshot>();
    let c2 = size_of::<World2dCoreCheckpoint>();
    let mesh_scratch = size_of::<baryx::d3::geom::MeshContactScratch3d>();
    let graph = size_of::<ConstraintGraph>();

    assert!(w3 <= 1536, "World3d inline size regressed to {w3} B");
    assert!(s3 <= 128, "World3dSnapshot inline size regressed to {s3} B");
    assert!(
        c3 <= 1024,
        "World3dCoreCheckpoint inline size regressed to {c3} B"
    );
    assert!(w2 <= 4096, "World2d inline size regressed to {w2} B");
    assert!(
        s2 <= 2560,
        "World2dSnapshot inline size regressed to {s2} B"
    );
    assert!(
        c2 <= 4096,
        "World2dCoreCheckpoint inline size regressed to {c2} B"
    );
    assert!(
        mesh_scratch <= 64,
        "MeshContactScratch3d inline size regressed to {mesh_scratch} B"
    );
    assert!(
        graph <= 512,
        "ConstraintGraph inline size regressed to {graph} B"
    );

    #[cfg(feature = "f64-world")]
    {
        let w3_f64 = size_of::<World3dF64>();
        let s3_f64 = size_of::<World3dF64Snapshot>();
        let w2_f64 = size_of::<World2dF64>();
        let s2_f64 = size_of::<World2dF64Snapshot>();
        assert!(w3_f64 <= 1536, "World3dF64 regressed to {w3_f64} B");
        assert!(s3_f64 <= 128, "World3dF64Snapshot regressed to {s3_f64} B");
        assert!(w2_f64 <= 4096, "World2dF64 regressed to {w2_f64} B");
        assert!(s2_f64 <= 2560, "World2dF64Snapshot regressed to {s2_f64} B");
    }

    #[cfg(feature = "character")]
    {
        let ch3 = size_of::<baryx::character::CharacterVirtual3d>();
        let ch2 = size_of::<baryx::character::CharacterVirtual2d>();
        assert!(ch3 <= 2048, "CharacterVirtual3d regressed to {ch3} B");
        assert!(ch2 <= 2048, "CharacterVirtual2d regressed to {ch2} B");
    }

    #[cfg(feature = "vehicle")]
    {
        let car = size_of::<baryx::vehicle::VehicleController3d>();
        let bike = size_of::<baryx::vehicle::MotorcycleController3d>();
        let tank = size_of::<baryx::vehicle::TrackedVehicleController3d>();
        assert!(car <= 2048, "VehicleController3d regressed to {car} B");
        assert!(bike <= 2048, "MotorcycleController3d regressed to {bike} B");
        assert!(
            tank <= 2048,
            "TrackedVehicleController3d regressed to {tank} B"
        );
    }

    #[cfg(feature = "ragdoll")]
    {
        let pool = size_of::<baryx::ragdoll::RagdollPool3d>();
        assert!(pool <= 2048, "RagdollPool3d regressed to {pool} B");

        #[cfg(feature = "articulation")]
        {
            let art = size_of::<baryx::ragdoll::ArticulatedRagdoll3d>();
            assert!(art <= 3072, "ArticulatedRagdoll3d regressed to {art} B");
        }
    }

    #[cfg(feature = "softbody")]
    {
        let sb = size_of::<baryx::softbody::SoftBodyController3d>();
        assert!(sb <= 4096, "SoftBodyController3d regressed to {sb} B");
    }
}

fn exercise_3d_world() {
    let mut world = World3d::try_with_config(Vec3::new(0.0, -9.81, 0.0), SolverConfig::default())
        .expect("valid 3d config");
    world
        .reserve_rollback_capacity(64, 64, 128, 16)
        .expect("reserve rollback capacity");

    // Static trimesh floor + heightfield patch to exercise MeshContactScratch3d reuse paths.
    let mesh = TriMesh3d::try_new(
        vec![
            Vec3::new(-10.0, 0.0, -10.0),
            Vec3::new(-10.0, 0.0, 10.0),
            Vec3::new(10.0, 0.0, -10.0),
            Vec3::new(10.0, 0.0, 10.0),
        ],
        vec![[0, 1, 2], [2, 1, 3]],
    )
    .expect("valid trimesh");
    let ground = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .expect("ground body");
    world
        .attach_shape(ground, ShapeDesc3d::new(Shape3d::TriMesh(mesh.into())))
        .expect("attach trimesh");

    let hf = HeightField3d::try_new(3, 3, Vec3::new(2.0, 1.0, 2.0), vec![0.0; 9], None, None)
        .expect("valid heightfield");
    let hf_body = world
        .create_body(BodyDesc3d::static_at(Vec3::new(20.0, 0.0, 0.0)))
        .expect("hf body");
    world
        .attach_shape(hf_body, ShapeDesc3d::new(Shape3d::HeightField(hf.into())))
        .expect("attach heightfield");

    let box_shape = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).expect("box"));
    let sphere_shape = Shape3d::Sphere(Sphere3d::try_new(0.4).expect("sphere"));
    let b1 = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.52, 0.0)))
        .expect("box body");
    world
        .attach_shape(b1, ShapeDesc3d::new(box_shape.clone()))
        .expect("attach box");
    let b2 = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(22.0, 0.45, 2.0)))
        .expect("sphere body");
    world
        .attach_shape(b2, ShapeDesc3d::new(sphere_shape))
        .expect("attach sphere");

    let mut snap = World3dSnapshot::default();
    let mut checkpoint = World3dCoreCheckpoint::default();
    world.capture_snapshot(&mut snap);
    world.step(DT).expect("step 3d");
    let expected = world
        .state_digest(DigestMode::ExactInternal)
        .expect("digest");
    world.restore_snapshot(&snap).expect("restore 3d");
    world.step(DT).expect("replay 3d");
    assert_eq!(
        world
            .state_digest(DigestMode::ExactInternal)
            .expect("digest"),
        expected
    );

    world
        .try_core_transaction(&mut checkpoint, |w| w.step(DT))
        .expect("core transaction");

    let mut bytes = Vec::new();
    world.encode_binary_state(&mut bytes).expect("encode 3d");
    let mut decoded = World3d::new();
    decoded.decode_binary_state(&bytes).expect("decode 3d");
    assert_eq!(
        decoded
            .state_digest(DigestMode::ExactInternal)
            .expect("decoded digest"),
        world
            .state_digest(DigestMode::ExactInternal)
            .expect("live digest")
    );
}

fn exercise_2d_world() {
    let mut world = World2d::try_with_config(Vec2::new(0.0, -9.81), SolverConfig2d::default())
        .expect("valid 2d config");
    let floor = world
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .expect("2d floor");
    world
        .attach_shape(
            floor,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(10.0, 0.5)).unwrap())),
        )
        .expect("attach 2d floor");
    let body = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.6)))
        .expect("2d box");
    world
        .attach_shape(
            body,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap())),
        )
        .expect("attach 2d box");

    let mut snap = World2dSnapshot::default();
    world.capture_snapshot(&mut snap);
    world.step(DT).expect("step 2d");
    let expected = world
        .state_digest(DigestMode::ExactInternal)
        .expect("digest");
    world.restore_snapshot(&snap).expect("restore 2d");
    world.step(DT).expect("replay 2d");
    assert_eq!(
        world
            .state_digest(DigestMode::ExactInternal)
            .expect("digest"),
        expected
    );

    let mut bytes = Vec::new();
    world.encode_binary_state(&mut bytes).expect("encode 2d");
    let mut decoded = World2d::new();
    decoded.decode_binary_state(&bytes).expect("decode 2d");
    assert_eq!(
        decoded
            .state_digest(DigestMode::ExactInternal)
            .expect("decoded 2d digest"),
        expected
    );
}

#[cfg(feature = "f64-world")]
fn exercise_f64_worlds() {
    let mut w3 = World3dF64::try_with_config(Vec3::new(0.0, -9.81, 0.0), SolverConfig::default())
        .expect("valid 3d f64");
    w3.step(DT).expect("step 3d f64");
    let mut w2 = World2dF64::try_with_config(Vec2::new(0.0, -9.81), SolverConfig2d::default())
        .expect("valid 2d f64");
    w2.step(DT).expect("step 2d f64");
}

#[cfg(feature = "vehicle")]
fn exercise_vehicle() {
    use baryx::vehicle::{VehicleController3d, VehicleDesc3d, WheelDesc3d};
    let mut world = World3d::new();
    let chassis = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 1.0, 0.0)))
        .expect("chassis");
    world
        .attach_shape(
            chassis,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(0.8, 0.3, 1.6)).unwrap(),
            )),
        )
        .expect("chassis shape");
    let wheels = vec![
        WheelDesc3d::new(Vec3::new(-0.8, -0.2, 1.1)),
        WheelDesc3d::new(Vec3::new(0.8, -0.2, 1.1)),
        WheelDesc3d::new(Vec3::new(-0.8, -0.2, -1.1)),
        WheelDesc3d::new(Vec3::new(0.8, -0.2, -1.1)),
    ];
    let mut car = VehicleController3d::register(&mut world, 1, chassis, VehicleDesc3d::new(wheels))
        .expect("register car");
    car.step(&mut world, DT, Default::default())
        .expect("step car");
}

#[cfg(feature = "character")]
fn exercise_character() {
    use baryx::character::{CharacterSettings3d, CharacterVirtual3d};
    use baryx::d3::CommandBuffer3d;
    let mut world = World3d::new();
    let mut ch = CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.0, 1.5, 0.0))
        .expect("character");
    let queries = world.sync_queries().expect("queries");
    let mut cmds = CommandBuffer3d::new(0, 0, 0);
    ch.update(DT, Vec3::new(0.0, -9.81, 0.0), &queries, &mut cmds)
        .expect("update character");
}

#[cfg(feature = "ragdoll")]
fn exercise_ragdoll() {
    use baryx::d3::{BodyPose3d, Quat, Transform3};
    use baryx::ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};
    let mut world = World3d::new();
    let asset = RagdollAsset3d::humanoid_preset().expect("humanoid preset");
    let origin = BodyPose3d::new(Vec3::new(0.0, 2.0, 0.0), Quat::IDENTITY);
    let mut poses = vec![origin; asset.bones().len()];
    asset
        .write_bind_poses(origin, &mut poses)
        .expect("bind poses");
    let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 1, origin).expect("ragdoll pool");
    pool.spawn(&mut world, RagdollMode::Dynamic, &poses, &poses, DT)
        .expect("spawn ragdoll");
    pool.step(&mut world, DT).expect("step ragdoll");

    #[cfg(feature = "articulation")]
    {
        use baryx::ragdoll::{ArticulatedRagdoll3d, RagdollDrive3d};
        let bone_count = asset.bones().len();
        let mut art = ArticulatedRagdoll3d::spawn(
            &mut world,
            asset,
            BodyPose3d::new(Vec3::new(4.0, 2.0, 0.0), Quat::IDENTITY),
        )
        .expect("spawn articulated ragdoll");
        let targets = vec![Transform3::IDENTITY; bone_count];
        art.step_control(&mut world, &targets, RagdollDrive3d::default(), DT)
            .expect("step articulated ragdoll");
    }
}

#[cfg(feature = "softbody")]
fn exercise_softbody() {
    use baryx::d3::{BodyPose3d, Quat};
    use baryx::softbody::{SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d};
    let mut world = World3d::new();
    let asset = SoftBodyAsset3d::cloth_grid(3, 3, 0.5, 0.25, 0.001, 0.01).expect("cloth grid");
    let mut sb = SoftBodyController3d::new(
        asset,
        BodyPose3d::new(Vec3::new(0.0, 2.0, 0.0), Quat::IDENTITY),
        SoftBodyConfig3d::default(),
    )
    .expect("softbody");
    sb.step(&mut world, DT).expect("step softbody");
}

#[test]
fn worlds_and_extensions_run_within_256kib_debug_stack_budget() {
    let handle = std::thread::Builder::new()
        .name("baryx-debug-stack-budget".into())
        .stack_size(DEBUG_THREAD_STACK_BYTES)
        .spawn(|| {
            exercise_3d_world();
            exercise_2d_world();
            #[cfg(feature = "f64-world")]
            exercise_f64_worlds();
            #[cfg(feature = "character")]
            exercise_character();
            #[cfg(feature = "vehicle")]
            exercise_vehicle();
            #[cfg(feature = "ragdoll")]
            exercise_ragdoll();
            #[cfg(feature = "softbody")]
            exercise_softbody();
        })
        .expect("spawn 256 KiB stack budget thread");

    handle
        .join()
        .expect("256 KiB debug stack budget thread panicked or overflowed");
}
