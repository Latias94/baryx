//! Facade allocation and steady-state regression tests.

#![forbid(unsafe_code)]

#[cfg(feature = "std")]
use baryx::core::disjoint::CountingSystem;
use std::sync::Mutex;

#[cfg(feature = "std")]
#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();

// The counter includes other test threads, even during setup and teardown.
static MEASURE: Mutex<()> = Mutex::new(());

#[cfg(any(feature = "2d", feature = "3d"))]
mod delta_sync_regressions;
#[cfg(all(
    feature = "std",
    feature = "2d",
    feature = "3d",
    feature = "character",
    feature = "softbody",
    feature = "articulation"
))]
mod orthogonal_torture;
#[cfg(feature = "2d")]
mod parity_2d_v04;
#[cfg(all(feature = "std", feature = "2d", feature = "3d", feature = "character"))]
mod reelback_zero_alloc;
#[cfg(feature = "softbody")]
mod softbody_tearing;

#[cfg(all(feature = "std", feature = "3d"))]
#[test]
fn reserved_static_query_accepts_newly_eligible_leaf_without_allocating() {
    use baryx::d3::*;
    let _guard = MEASURE.lock().unwrap();
    let mut w = World3d::new();
    let b = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mut desc = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::ONE).unwrap()));
    desc.local_transform.p = Vec3::X;
    let id = w.attach_shape(b, desc).unwrap();
    w.reserve_rollback_capacity(8, 8, 8, 8).unwrap();
    for _ in 0..4 {
        w.step(1. / 60.).unwrap();
    }
    w.set_shape_local_transform(id, Transform3::IDENTITY)
        .unwrap();
    let before = COUNTER.counts();
    w.step(1. / 60.).unwrap();
    assert_eq!(COUNTER.counts(), before);
}
