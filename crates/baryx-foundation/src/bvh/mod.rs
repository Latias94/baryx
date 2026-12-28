//! 128-byte 4-wide SoA `Bvh4` broadphase, chunk-local BLAS, SIMD queries, and dual-tree BVTT (ADR-0005).

mod dynamic2d;
mod dynamic3d;
mod node;
mod slab;
mod tree2d;
mod tree3d;

pub use dynamic2d::{DynamicBvh4_2d, DynamicProxy2d};
pub use dynamic3d::{DynamicBvh4_3d, DynamicProxy3d};
pub use node::{
    ALL_FILTERS_OPEN_BIT, Bvh4Node2d, Bvh4Node3d, CHILD_INDEX_MASK, CollisionFilter, EMPTY_SLOT,
    IS_LEAF_BIT, MOVED_BIT,
};
pub use tree2d::{
    Bvh4BuildScratch2d, Bvh4Leaf2d, Bvh4Tree2d, Ray2d, RayHit2d, RayHit2dF64, StaticChunkBvh4_2d,
};
pub use tree3d::{
    Bvh4BuildScratch3d, Bvh4Leaf3d, Bvh4Tree3d, Ray3d, RayHit3d, RayHit3dF64, StaticChunkBvh4_3d,
};

/// Manager-local proxy slot. Invalid after removal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct DynamicProxyId(pub u32);

/// Controls an ordered BVH traversal. Clips are inclusive so ties remain visible.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VisitControl {
    /// Keep the current search interval.
    Continue,
    /// Tighten the upper bound. Negative, non-finite and larger values are ignored.
    Clip(f32),
    /// End traversal immediately.
    Stop,
}

// A split can leave at most three siblings pending per level. SAH switches to
// quarters after 12 levels and incremental insertion also caps descent.
const TRAVERSAL_STACK_CAP: usize = 128;

fn visit_ordered<L>(
    leaves: &[L],
    mut limit: f32,
    bound: impl Fn(f32) -> f32,
    mut children: impl FnMut(usize, f32) -> ([u32; 4], [f32; 4], u32),
    mut visit: impl FnMut(&L, f32, f32) -> VisitControl,
) {
    let mut stack = [(0u32, 0.0f32); TRAVERSAL_STACK_CAP];
    let mut len = 1;
    let mut cutoff = bound(limit);
    while len > 0 {
        len -= 1;
        let (child, entry) = stack[len];
        if entry > cutoff {
            continue;
        }
        let index = (child & CHILD_INDEX_MASK) as usize;
        if child & IS_LEAF_BIT != 0 {
            match visit(&leaves[index], entry, limit) {
                VisitControl::Stop => return,
                VisitControl::Clip(next) if next >= 0.0 && next < limit => {
                    limit = crate::math::canonicalize_zero_f32(next);
                    cutoff = bound(limit);
                }
                _ => {}
            }
            continue;
        }
        let (ids, entries, mut mask) = children(index, cutoff);
        let start = len;
        while mask != 0 {
            let slot = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let distance = entries[slot];
            if ids[slot] == EMPTY_SLOT || distance > cutoff {
                continue;
            }
            // Insertion-sort just these siblings. Equal entries pop in slot order.
            let mut i = len;
            while i > start && stack[i - 1].1 <= distance {
                stack[i] = stack[i - 1];
                i -= 1;
            }
            stack[i] = (ids[slot], distance);
            len += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        math::{Aabb2, Aabb3, Vec2, Vec3},
        simd::SimdMode,
    };
    use alloc::vec::Vec;

    macro_rules! visitor_test {
        ($name:ident, $tree:ident, $manager:ident, $leaf:ident, $area:ident, $vec:ident, $ray:ident) => {
            #[test]
            fn $name() {
                let mut manager = $manager::new(0.0);
                let mut leaves = Vec::new();
                // Reverse insertion order and reject the two nearest lanes on
                // opposite sides of the bilateral filter.
                for id in (1..=32).rev() {
                    let p = $vec::X * (id as f32);
                    let leaf = $leaf {
                        bounds: $area::new(p, p + $vec::X),
                        filter: match id {
                            1 => CollisionFilter::new(1, 2),
                            2 => CollisionFilter::new(2, 1),
                            _ => CollisionFilter::ALL,
                        },
                        leaf_id: id,
                        tie_key: id as u64,
                    };
                    leaves.push(leaf);
                    manager.insert_leaf(leaf).unwrap();
                }
                manager.commit_updates(0.0);
                let sah = $tree::build_sah(leaves);
                let filter = CollisionFilter::new(1, 1);
                let ray = $ray {
                    origin: $vec::ZERO,
                    dir: $vec::X,
                    max_t: 40.0,
                };
                for tree in [&sah, manager.committed()] {
                    for mode in [
                        SimdMode::Scalar4,
                        SimdMode::Wide4,
                        SimdMode::Auto,
                        #[cfg(target_arch = "x86_64")]
                        SimdMode::Avx2,
                    ] {
                        let mut hits = Vec::new();
                        tree.visit_ray(ray, filter, mode, |leaf, entry, limit| {
                            hits.push((leaf.leaf_id, entry, limit));
                            VisitControl::Clip(4.0)
                        });
                        assert_eq!(hits, [(3, 3.0, 40.0), (4, 4.0, 4.0)]);
                        let mut first = None;
                        tree.visit_ray(ray, filter, mode, |leaf, _, _| {
                            assert_eq!(first.replace(leaf.leaf_id), None);
                            VisitControl::Stop
                        });
                        assert_eq!(first, Some(3));
                    }
                    let mut hits = Vec::new();
                    tree.visit_closest_point($vec::ZERO, 100.0, filter, |leaf, distance, limit| {
                        hits.push((leaf.leaf_id, distance, limit));
                        VisitControl::Clip(16.0)
                    });
                    assert_eq!(hits, [(3, 9.0, 100.0), (4, 16.0, 16.0)]);
                    let mut count = 0;
                    tree.visit_closest_point($vec::ZERO, f32::INFINITY, filter, |_, _, _| {
                        count += 1;
                        VisitControl::Stop
                    });
                    assert_eq!(count, 1);
                }
            }
        };
    }
    visitor_test!(
        ordered_visitors_2d,
        Bvh4Tree2d,
        DynamicBvh4_2d,
        Bvh4Leaf2d,
        Aabb2,
        Vec2,
        Ray2d
    );
    visitor_test!(
        ordered_visitors_3d,
        Bvh4Tree3d,
        DynamicBvh4_3d,
        Bvh4Leaf3d,
        Aabb3,
        Vec3,
        Ray3d
    );
}
