//! Cross-scheduler replay of packed 2D contacts, pins and live proxy edits.
#![cfg(all(feature = "2d", feature = "std"))]
#![forbid(unsafe_code)]

use baryx::d2::*;

const DT: f32 = 1. / 60.;
fn square() -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap()))
}
fn scene() -> World2d {
    World2d::try_with_config(
        -Vec2::Y * 9.81,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap()
}
fn pyramid() -> World2d {
    let mut w = scene();
    let floor = w
        .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.5))
        .unwrap();
    w.attach_shape(
        floor,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(32., 0.5)).unwrap())),
    )
    .unwrap();
    for row in 0..32 {
        for col in 0..32 - row {
            let p = Vec2::new(
                (col as f32 + 0.5 * row as f32 - 15.5) * 1.05,
                row as f32 + 0.5,
            );
            let id = w.create_body(BodyDesc2d::dynamic_at(p)).unwrap();
            w.attach_shape(id, square()).unwrap();
        }
    }
    w
}
fn grid() -> World2d {
    let mut w = scene();
    let mut ids = Vec::new();
    let mut fixture = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap()));
    fixture.filter = CollisionFilter::NONE;
    for y in 0..25 {
        for x in 0..34 {
            let p = Vec2::new(x as f32, -(y as f32));
            let b = w
                .create_body(if y == 0 {
                    BodyDesc2d::static_at(p)
                } else {
                    BodyDesc2d::dynamic_at(p)
                })
                .unwrap();
            w.attach_shape(b, fixture.clone()).unwrap();
            if y != 0 {
                let mut pin = |offset, axis: Vec2| {
                    w.create_joint(JointDesc2d::revolute(
                        ids[ids.len() - offset],
                        b,
                        axis * 0.5,
                        axis * -0.5,
                    ))
                    .unwrap();
                };
                pin(34, -Vec2::Y);
                if x != 0 {
                    pin(1, Vec2::X);
                }
            }
            ids.push(b);
        }
    }
    w
}
fn replay(base: &World2d, scheduler: &dyn TaskScheduler, simd_mode: SimdMode) -> Vec<[u8; 32]> {
    let mut w = base.clone();
    w.set_config(SolverConfig {
        simd_mode,
        ..*w.config()
    })
    .unwrap();
    let mut snap = World2dSnapshot::default();
    let mut hashes = Vec::new();
    for tick in 0..8 {
        if tick == 4 {
            w.capture_snapshot(&mut snap);
        }
        w.step_with_scheduler(DT, scheduler).unwrap();
        hashes.push(w.state_digest(DigestMode::ExactInternal).unwrap());
    }
    w.restore_snapshot(&snap).unwrap();
    for expected in &hashes[4..] {
        w.step_with_scheduler(DT, scheduler).unwrap();
        assert_eq!(
            &w.state_digest(DigestMode::ExactInternal).unwrap(),
            expected
        );
    }
    hashes
}
fn compare(base: World2d) {
    let reference = replay(&base, &InlineScheduler, SimdMode::Scalar4);
    for workers in [1, 2, 4, 8, 16] {
        let pool = ResidentThreadPool::new(workers);
        for mode in [SimdMode::Wide4, SimdMode::Auto] {
            assert_eq!(reference, replay(&base, &pool, mode), "{workers}T {mode:?}");
        }
    }
}
#[test]
fn pyramid_rollback_across_widths_and_workers() {
    compare(pyramid());
}
#[test]
fn grid_rollback_across_widths_and_workers() {
    compare(grid());
}

#[test]
fn empty_proxy_set_observes_filter_edits_and_late_attachment() {
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let a = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let b = w
        .create_body(BodyDesc2d::static_at(Vec2::X * 0.99))
        .unwrap();
    let mut off = square();
    off.filter = CollisionFilter::NONE;
    let shape = w.attach_shape(a, off).unwrap();
    w.step(DT).unwrap();
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    for attach_first in [true, false] {
        w.restore_snapshot(&snap).unwrap();
        for attach in [attach_first, !attach_first] {
            if attach {
                w.attach_shape(b, square()).unwrap();
            } else {
                w.set_shape_filter(shape, CollisionFilter::ALL).unwrap();
            }
            w.step(DT).unwrap();
            assert_eq!(
                w.step_profile().narrowphase_manifolds,
                usize::from(attach != attach_first)
            );
        }
        w.set_shape_filter(shape, CollisionFilter::NONE).unwrap();
        w.step(DT).unwrap();
        assert_eq!(w.step_profile().narrowphase_manifolds, 0);
    }
}
