//! 128-byte 4-wide SoA `Bvh4` broadphase, chunk-local BLAS, SIMD queries, and dual-tree BVTT (ADR-0005).

mod node;
mod tree2d;
mod tree3d;

pub use node::{
    ALL_FILTERS_OPEN_BIT, Bvh4Node2d, Bvh4Node3d, CHILD_INDEX_MASK, CollisionFilter, EMPTY_SLOT,
    IS_LEAF_BIT, MOVED_BIT,
};
pub use tree2d::{Bvh4BuildScratch2d, Bvh4Leaf2d, Bvh4Tree2d, Ray2d, RayHit2d, StaticChunkBvh4_2d};
pub use tree3d::{
    Bvh4BuildScratch3d, Bvh4Leaf3d, Bvh4Tree3d, Ray3d, RayHit3d, RayHit3dF64, StaticChunkBvh4_3d,
};
