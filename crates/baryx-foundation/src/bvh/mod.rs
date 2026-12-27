//! 128-byte 4-wide SoA `Bvh4` broadphase, chunk-local BLAS, SIMD queries, and dual-tree BVTT (ADR-0005).

mod dynamic2d;
mod dynamic3d;
mod node;
mod slab;
mod tree2d;
mod tree3d;

pub use dynamic2d::{DynamicBvh4_2d, DynamicProxy2d};
pub use dynamic3d::{Bvh4Tree3d, DynamicBvh4_3d, DynamicProxy3d, StaticChunkBvh4_3d};
pub use node::{
    ALL_FILTERS_OPEN_BIT, Bvh4Node2d, Bvh4Node3d, CHILD_INDEX_MASK, CollisionFilter, EMPTY_SLOT,
    IS_LEAF_BIT, MOVED_BIT,
};
pub use tree2d::{
    Bvh4BuildScratch2d, Bvh4Leaf2d, Bvh4Tree2d, Ray2d, RayHit2d, RayHit2dF64, StaticChunkBvh4_2d,
};
pub use tree3d::{Bvh4BuildScratch3d, Bvh4Leaf3d, Ray3d, RayHit3d, RayHit3dF64};

/// Manager-local proxy slot. Invalid after removal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct DynamicProxyId(pub u32);
