//! Strict process-wide allocation verification for both dimensions.
#![forbid(unsafe_code)]
use baryx::core::scheduler::InlineScheduler;
use baryx::core::solver_sets::SolverConfig;
use baryx::d2::geom::{Box2d, Circle2d, Shape2d};
use baryx::d2::{BodyDesc2d, ShapeDesc2d, World2d, World2dSnapshot};
use baryx::foundation::bvh::{CollisionFilter, Ray2d};
use baryx::foundation::id::ShapeId;
use baryx::foundation::math::{Aabb2, Vec2};
use baryx_bench::{ALLOCATOR, allocation_gate};

#[test]
fn step_snapshot_restore_and_raycast_perform_zero_steady_state_allocations() {
    let config = SolverConfig {
        enable_sleeping: false,
        ..SolverConfig::default()
    };
    let mut world = World2d::try_with_config(Vec2::new(0.0, -9.81), config).unwrap();

    let floor = world
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    world
        .attach_shape(
            floor,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(20.0, 0.5)).unwrap())),
        )
        .unwrap();

    let box_shape = Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.5)).unwrap());
    let circle_shape = Shape2d::Circle(Circle2d::try_new(0.45).unwrap());

    for row in 0..4usize {
        for col in 0..4usize {
            let x = -2.0 + (col as f32) * 1.1;
            let y = 0.6 + (row as f32) * 1.05;
            let b = world
                .create_body(BodyDesc2d::dynamic_at(Vec2::new(x, y)))
                .unwrap();
            let shape = if (row + col) % 2 == 0 {
                box_shape.clone()
            } else {
                circle_shape.clone()
            };
            world.attach_shape(b, ShapeDesc2d::new(shape)).unwrap();
        }
    }

    let sched = InlineScheduler;
    let mut snap = World2dSnapshot::default();
    let ray = Ray2d {
        origin: Vec2::new(-10.0, 1.5),
        dir: Vec2::X,
        max_t: 25.0,
    };

    // Warm up internal scratch buffers, contact caches, BVH pools, and snapshot capacity.
    let mut query_out: Vec<ShapeId> = Vec::with_capacity(64);
    let query_box = Aabb2::new(Vec2::new(-3.0, -1.0), Vec2::new(3.0, 5.0));
    for _ in 0..40 {
        world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();
    }
    world.capture_snapshot(&mut snap);
    world.restore_snapshot(&snap).unwrap();
    let _ = world.cast_ray(ray, CollisionFilter::ALL).unwrap();
    world
        .query_aabb(query_box, CollisionFilter::ALL, &mut query_out)
        .unwrap();
    world
        .overlap_point(Vec2::new(0.0, -0.5), CollisionFilter::ALL, &mut query_out)
        .unwrap();

    // Warm the entire rollback interval, including the contact high-water mark
    // reached after tick 40. Audit exactly the same frames and operations.
    let mut checkpoint = World2dSnapshot::default();
    world.capture_snapshot(&mut checkpoint);
    let mut replay = |world: &mut World2d| {
        for _ in 0..10 {
            world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();
            let hit = world.cast_ray(ray, CollisionFilter::ALL).unwrap();
            assert!(hit.is_some());
            world
                .query_aabb(query_box, CollisionFilter::ALL, &mut query_out)
                .unwrap();
            assert!(!query_out.is_empty());
            world
                .overlap_point(Vec2::new(0.0, -0.5), CollisionFilter::ALL, &mut query_out)
                .unwrap();
            assert!(!query_out.is_empty());
        }
        world.capture_snapshot(&mut snap);
        for _ in 0..5 {
            world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();
        }
        world.restore_snapshot(&snap).unwrap();
        let post_rb_hit = world.cast_ray(ray, CollisionFilter::ALL).unwrap();
        assert!(post_rb_hit.is_some());
        for _ in 0..5 {
            world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();
        }
    };
    replay(&mut world);
    world.restore_snapshot(&checkpoint).unwrap();
    let before = ALLOCATOR.counts();
    replay(&mut world);
    assert_eq!(ALLOCATOR.counts(), before);
    // A single test keeps libtest's process-wide allocator observations isolated.
    for lifecycle in [false, true] {
        assert!(allocation_gate(lifecycle, baryx::d3::SimdMode::Auto));
    }
}
