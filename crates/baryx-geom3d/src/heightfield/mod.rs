//! Regular terrain with a BVH4 over 4 by 4 cell blocks.
use crate::{
    BackFaceMode, MIN_SHAPE_THICKNESS_3D, Manifold3d, RayCastOptions3d, Shape3d, ShapeRayHit3d,
    local,
    manifold::triangle_patch_with_options,
    precision::{closest_segment, narrow, rotate, unit, wide},
    relative_pair,
    trimesh::{SurfaceTriangle, dihedral, triangle_normal},
    unit_or, valid_tf,
};
use alloc::{vec, vec::Vec};
use baryx_foundation::{
    bvh::{
        Bvh4Leaf3d, Bvh4Node3d, Bvh4Tree3d, CHILD_INDEX_MASK, CollisionFilter, EMPTY_SLOT,
        IS_LEAF_BIT, Ray3d,
    },
    error::PhysicsError,
    math::{
        Aabb3, DVec3, Transform3, Vec3, flush_subnormal_f32, max_f32, max_f64, min_f32, min_f64,
    },
    simd::{Simd4, Simd4Dispatch, SimdMode, dispatch_simd4},
};
const BLOCK: u32 = 4;

mod blocks;
mod collide;
mod grid;
mod query;
mod ray;

pub(crate) use blocks::TerrainBvh4;
pub use collide::*;
pub use grid::HeightField3d;
pub(crate) use query::*;
pub use ray::*;

pub(crate) enum Grid<'a> {
    Heights(&'a HeightField3d),
    Voxels(&'a crate::VoxelGrid3d),
}
