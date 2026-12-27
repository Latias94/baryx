//! Isolated zero-allocation contract for incremental 2D and 3D `DynamicBvh4` churn.
#![cfg(feature = "std")]
#![forbid(unsafe_code)]

use baryx_core::disjoint::CountingSystem;
use baryx_foundation::{
    bvh::{Bvh4Leaf2d, Bvh4Leaf3d, CollisionFilter, DynamicBvh4_2d, DynamicBvh4_3d},
    math::{Aabb2, Aabb3, Vec2, Vec3},
};

#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();

#[test]
fn reserved_incremental_bvh4_churn_allocates_zero_blocks() {
    macro_rules! exercise {
        ($manager:ident, $leaf:ident, $box:ident, $vec:ident) => {{
            let mut tree = $manager::default();
            tree.reserve(2048).unwrap();
            let leaf = |i: u32| {
                let x = $vec::X * i as f32;
                $leaf {
                    bounds: $box::new(x, x + $vec::ONE),
                    leaf_id: i,
                    tie_key: i as u64,
                    filter: CollisionFilter::ALL,
                }
            };
            for i in 0..1024 {
                tree.insert_leaf(leaf(i)).unwrap();
            }
            tree.commit_sparse_updates();
            let mover = tree.active_proxy(0).unwrap();
            let storage = |tree: &$manager| {
                let t = tree.committed();
                (t.nodes().as_ptr(), t.leaves().as_ptr())
            };
            let ptrs = storage(&tree);
            let before = COUNTER.counts();
            for _ in 0..4096 {
                let id = tree.insert_leaf(leaf(1024)).unwrap();
                assert!(tree.remove_leaf(id));
            }
            for i in 0..512 {
                let old = tree.snapshot();
                let id = tree.insert_leaf(leaf(1024 + i)).unwrap();
                tree.update_leaf(mover, leaf(5000 + i).bounds).unwrap();
                tree.commit_sparse_updates();
                assert_eq!(old.leaf_count(), 1024);
                drop(old);
                let next = tree.snapshot();
                assert!(tree.remove_leaf(id));
                tree.commit_sparse_updates();
                assert_eq!(next.leaf_count(), 1025);
                assert_eq!(storage(&tree), ptrs);
            }
            assert_eq!(COUNTER.counts(), before);
            assert_eq!(tree.rebuild_count(), 1);
        }};
    }
    exercise!(DynamicBvh4_2d, Bvh4Leaf2d, Aabb2, Vec2);
    exercise!(DynamicBvh4_3d, Bvh4Leaf3d, Aabb3, Vec3);
}
