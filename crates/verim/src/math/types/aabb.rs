//! Deterministic 2D and 3D axis-aligned bounding boxes (`Aabb2`, `Aabb3`).

use super::super::scalar::{narrow_down_f32, narrow_up_f32};
use super::{DVec2, DVec3, Vec2, Vec3};

/// 2D axis-aligned bounding box (`f32`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Aabb2 {
    /// Lower corner.
    pub min: Vec2,
    /// Upper corner.
    pub max: Vec2,
}

impl Default for Aabb2 {
    #[inline(always)]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Aabb2 {
    /// Midpoint, avoiding overflow when both endpoints are large.
    pub fn center(&self) -> Vec2 {
        self.min * 0.5 + self.max * 0.5
    }

    /// Inverted empty bounding box (`[+INF, -INF]`).
    pub const EMPTY: Self = Self {
        min: Vec2::splat(f32::INFINITY),
        max: Vec2::splat(f32::NEG_INFINITY),
    };

    /// Constructs a bounding box from `min` and `max`.
    #[inline(always)]
    pub const fn new(min: Vec2, max: Vec2) -> Self {
        Self { min, max }
    }

    /// Union of two 2D AABBs.
    #[inline(always)]
    pub fn union(self, rhs: Self) -> Self {
        Self::new(self.min.min(rhs.min), self.max.max(rhs.max))
    }

    /// Returns `true` if `self` and `rhs` overlap (inclusive boundaries).
    #[inline(always)]
    pub fn intersects(self, rhs: Self) -> bool {
        self.min.x <= rhs.max.x
            && self.max.x >= rhs.min.x
            && self.min.y <= rhs.max.y
            && self.max.y >= rhs.min.y
    }

    /// Half-perimeter (`w + h`) used for 2D SAH costs.
    #[inline(always)]
    pub fn half_perimeter(self) -> f32 {
        let e = self.max - self.min;
        e.x + e.y
    }

    /// Conservative `f32` AABB enclosing `local` translated by `origin: DVec2`.
    #[inline(always)]
    pub fn from_f64_offset(local: Self, origin: DVec2) -> Self {
        Self::new(
            Vec2::new(
                narrow_down_f32(origin.x + (local.min.x as f64)),
                narrow_down_f32(origin.y + (local.min.y as f64)),
            ),
            Vec2::new(
                narrow_up_f32(origin.x + (local.max.x as f64)),
                narrow_up_f32(origin.y + (local.max.y as f64)),
            ),
        )
    }
}

/// 3D axis-aligned bounding box (`f32`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Aabb3 {
    /// Lower corner.
    pub min: Vec3,
    /// Upper corner.
    pub max: Vec3,
}

impl Default for Aabb3 {
    #[inline(always)]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Aabb3 {
    /// Inverted empty bounding box (`[+INF, -INF]`).
    pub const EMPTY: Self = Self {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    /// Constructs a bounding box from `min` and `max`.
    #[inline(always)]
    pub const fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    /// Union of two 3D AABBs.
    #[inline(always)]
    pub fn union(self, rhs: Self) -> Self {
        Self::new(self.min.min(rhs.min), self.max.max(rhs.max))
    }

    /// Returns `true` if `self` and `rhs` overlap (inclusive boundaries).
    #[inline(always)]
    pub fn intersects(self, rhs: Self) -> bool {
        self.min.x <= rhs.max.x
            && self.max.x >= rhs.min.x
            && self.min.y <= rhs.max.y
            && self.max.y >= rhs.min.y
            && self.min.z <= rhs.max.z
            && self.max.z >= rhs.min.z
    }

    /// Half surface area (`xy + yz + zx`) used for 3D SAH costs.
    #[inline(always)]
    pub fn half_area(self) -> f32 {
        let e = self.max - self.min;
        ((e.x * e.y) + (e.y * e.z)) + (e.z * e.x)
    }

    /// Center point `(min + max) * 0.5`.
    #[inline(always)]
    pub fn center(self) -> Vec3 {
        self.min * 0.5 + self.max * 0.5
    }

    /// Conservative `f32` AABB enclosing `local` translated by `origin: DVec3`.
    #[inline(always)]
    pub fn from_f64_offset(local: Self, origin: DVec3) -> Self {
        Self::new(
            Vec3::new(
                narrow_down_f32(origin.x + (local.min.x as f64)),
                narrow_down_f32(origin.y + (local.min.y as f64)),
                narrow_down_f32(origin.z + (local.min.z as f64)),
            ),
            Vec3::new(
                narrow_up_f32(origin.x + (local.max.x as f64)),
                narrow_up_f32(origin.y + (local.max.y as f64)),
                narrow_up_f32(origin.z + (local.max.z as f64)),
            ),
        )
    }
}
