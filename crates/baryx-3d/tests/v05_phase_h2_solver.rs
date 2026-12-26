//! Compare the local multi-substep path with the logged global color solver.
#![cfg(feature = "std")]
#![forbid(unsafe_code)]
use baryx_3d::core::disjoint::CountingSystem;
use baryx_3d::*;
use std::sync::Arc;

#[global_allocator]
static ALLOC: CountingSystem = CountingSystem::new();

fn corner() -> Shape3d {
    Shape3d::TriMesh(Arc::new(
        TriMesh3d::try_new(
            vec![
                Vec3::new(0., -3., -5.),
                Vec3::new(0., 4., 0.),
                Vec3::new(0., -3., 5.),
                Vec3::new(-4., 0., -3.),
                Vec3::new(0., 0., 3.),
                Vec3::new(4., 0., -3.),
            ],
            vec![[0, 1, 2], [3, 4, 5]],
        )
        .unwrap(),
    ))
}

fn mesh_drop(mode: SimdMode, global: bool, scheduler: &dyn TaskScheduler) -> Vec<[u8; 32]> {
    let mut world = World3d::try_with_config(
        -Vec3::Y * 9.81,
        SolverConfig {
            simd_mode: mode,
            enable_determinism_log: global,
            substeps: 3,
            min_parallel_color_constraints: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let mesh = corner();
    let mut pairs = Vec::new();
    for i in 0..67 {
        let origin = Vec3::Z * (i as f32 * 16.);
        let ground = world.create_body(BodyDesc3d::static_at(origin)).unwrap();
        let mut desc = BodyDesc3d::dynamic_at(origin + Vec3::new(0.24, 0.19, 0.));
        desc.angular_velocity = Vec3::new(0.6, -1.5, 2.3);
        desc.linear_velocity = Vec3::new(-0.5, -1.1, 0.25);
        desc.extra_substeps = i % 2;
        desc.extra_solver_iterations = i % 3;
        let id = world.create_body(desc).unwrap();
        let mut shape = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.25, 0.2, 0.3)).unwrap(),
        ));
        shape.restitution = if i % 5 == 0 { 0.3 } else { 0. };
        let floor = ShapeDesc3d::new(mesh.clone());
        let (a, b) = if i % 2 == 0 {
            (
                world.attach_shape(ground, floor).unwrap(),
                world.attach_shape(id, shape).unwrap(),
            )
        } else {
            (
                world.attach_shape(id, shape).unwrap(),
                world.attach_shape(ground, floor).unwrap(),
            )
        };
        world.apply_torque(id, Vec3::new(0.1, 0.2, -0.3)).unwrap();
        pairs.push((a, b));
    }
    let mut digests = Vec::new();
    for tick in 0..3 {
        world.step_with_scheduler(1. / 60., scheduler).unwrap();
        if tick == 0 {
            assert!(pairs.iter().any(|&(a, b)| world.manifold_count(a, b) >= 2));
        }
        digests.push(world.state_digest(DigestMode::ExactInternal).unwrap());
    }
    digests
}

#[test]
fn static_contact_groups_match_global_gyro_mesh_worker_parity() {
    // Keep the process-wide allocator audit in this single-test binary.
    static_mesh_allocations();
    let expected = mesh_drop(SimdMode::Scalar4, true, &InlineScheduler);
    let modes = [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ];
    for mode in modes {
        assert_eq!(mesh_drop(mode, true, &InlineScheduler), expected);
    }
    for n in 1..=16 {
        let pool = ResidentThreadPool::new(n);
        for mode in modes {
            assert_eq!(
                mesh_drop(mode, false, &pool),
                expected,
                "{mode:?}, workers {n}"
            );
        }
    }
}

fn static_mesh_allocations() {
    let pool = ResidentThreadPool::new(4);
    let mut world = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: false,
            min_parallel_color_constraints: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let mesh = corner();
    let mut shapes = Vec::new();
    for i in 0..131 {
        let p = Vec3::Z * (i as f32 * 16.);
        let fixed = world.create_body(BodyDesc3d::static_at(p)).unwrap();
        let body = world
            .create_body(BodyDesc3d::dynamic_at(p + Vec3::new(0.25, 0.25, 0.)))
            .unwrap();
        let a = world
            .attach_shape(fixed, ShapeDesc3d::new(mesh.clone()))
            .unwrap();
        let b = world
            .attach_shape(
                body,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap())),
            )
            .unwrap();
        shapes.push((a, b));
    }
    for _ in 0..4 {
        world.step_with_scheduler(1. / 60., &pool).unwrap();
    }
    assert!(shapes.iter().all(|&(a, b)| world.manifold_count(a, b) == 2));
    let before = ALLOC.counts();
    for _ in 0..4 {
        world.step_with_scheduler(1. / 60., &pool).unwrap();
    }
    assert_eq!(ALLOC.counts(), before);
}
