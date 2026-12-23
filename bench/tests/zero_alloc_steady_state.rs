//! Strict steady-state zero-allocation verification gate for `World2d` (`AGENTS.md` / ADR-0008).
//!
//! Uses a custom counting `#[global_allocator]` to prove that `step()`, `capture_snapshot()`,
//! `restore_snapshot()`, and `cast_ray()` execute with literally **0 heap allocations** once
//! internal scratch buffers are warmed up.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use baryx::core::scheduler::InlineScheduler;
use baryx::core::solver_sets::SolverConfig;
use baryx::d2::geom::{Box2d, Circle2d, Shape2d};
use baryx::d2::{BodyDesc2d, ShapeDesc2d, World2d, World2dSnapshot};
use baryx::foundation::bvh::{CollisionFilter, Ray2d};
use baryx::foundation::id::ShapeId;
use baryx::foundation::math::{Aabb2, Vec2};

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `std::alloc::System` while incrementing an atomic counter.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Delegates unmodified layout to `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Delegates unmodified ptr/layout to `System`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Delegates unmodified args to `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

#[test]
fn step_snapshot_restore_and_raycast_perform_zero_steady_state_allocations() {
    let config = SolverConfig {
        enable_sleeping: false,
        ..SolverConfig::default()
    };
    let mut world = World2d::with_config(Vec2::new(0.0, -9.81), config);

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
                box_shape
            } else {
                circle_shape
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
        world.step(1.0 / 60.0, &sched).unwrap();
    }
    world.capture_snapshot(&mut snap);
    world.restore_snapshot(&snap);
    let _ = world.cast_ray(ray, CollisionFilter::ALL);
    world.query_aabb(query_box, CollisionFilter::ALL, &mut query_out);
    world.overlap_point(Vec2::new(0.0, -0.5), CollisionFilter::ALL, &mut query_out);

    // Begin strict steady-state zero-allocation audit.
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);

    for _ in 0..10 {
        world.step(1.0 / 60.0, &sched).unwrap();
        let hit = world.cast_ray(ray, CollisionFilter::ALL);
        assert!(hit.is_some());
        world.query_aabb(query_box, CollisionFilter::ALL, &mut query_out);
        assert!(!query_out.is_empty());
        world.overlap_point(Vec2::new(0.0, -0.5), CollisionFilter::ALL, &mut query_out);
        assert!(!query_out.is_empty());
    }
    world.capture_snapshot(&mut snap);
    for _ in 0..5 {
        world.step(1.0 / 60.0, &sched).unwrap();
    }
    world.restore_snapshot(&snap);
    let post_rb_hit = world.cast_ray(ray, CollisionFilter::ALL);
    assert!(post_rb_hit.is_some());
    for _ in 0..5 {
        world.step(1.0 / 60.0, &sched).unwrap();
    }

    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        allocs, 0,
        "steady-state step/snapshot/restore/raycast/query_aabb/overlap_point performed {allocs} heap allocation(s); expected 0"
    );
}
