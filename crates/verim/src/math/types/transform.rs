//! Rigid 2D/3D transforms and hybrid binary64 world poses.

use core::ops::Mul;

use super::{DVec2, DVec3, Quat, Rot2, Vec2, Vec3};

/// 2D rigid transform (`f32` position + `Rot2`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Transform2 {
    /// Translation.
    pub p: Vec2,
    /// Orientation.
    pub q: Rot2,
}

impl Transform2 {
    /// Identity 2D rigid transform.
    pub const IDENTITY: Self = Self {
        p: Vec2::ZERO,
        q: Rot2::IDENTITY,
    };

    /// Transforms a local point into world space (`self.p + self.q.rotate(point)`).
    #[inline(always)]
    pub fn transform_point(self, point: Vec2) -> Vec2 {
        self.p + self.q.rotate(point)
    }

    /// Transforms a world point into local space (`self.q.inv_rotate(point - self.p)`).
    #[inline(always)]
    pub fn inv_transform_point(self, point: Vec2) -> Vec2 {
        self.q.inv_rotate(point - self.p)
    }

    /// Relative transform `self^{-1} * rhs`.
    #[inline(always)]
    pub fn inv_mul(self, rhs: Self) -> Self {
        Self {
            p: self.q.inv_rotate(rhs.p - self.p),
            q: self.q.inv_mul(rhs.q).normalize(),
        }
    }
}

impl Mul for Transform2 {
    type Output = Self;

    /// Composes `self * rhs`.
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self {
            p: self.p + self.q.rotate(rhs.p),
            q: (self.q * rhs.q).normalize(),
        }
    }
}

/// 3D rigid transform (`f32` position + `Quat`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Transform3 {
    /// Translation.
    pub p: Vec3,
    /// Orientation.
    pub q: Quat,
}

impl Transform3 {
    /// Identity 3D rigid transform.
    pub const IDENTITY: Self = Self {
        p: Vec3::ZERO,
        q: Quat::IDENTITY,
    };

    /// Transforms a local point into world space (`self.p + self.q.rotate(point)`).
    #[inline(always)]
    pub fn transform_point(self, point: Vec3) -> Vec3 {
        self.p + self.q.rotate(point)
    }

    /// Transforms a world point into local space (`self.q.inv_rotate(point - self.p)`).
    #[inline(always)]
    pub fn inv_transform_point(self, point: Vec3) -> Vec3 {
        self.q.inv_rotate(point - self.p)
    }

    /// Relative transform `self^{-1} * rhs`.
    #[inline(always)]
    pub fn inv_mul(self, rhs: Self) -> Self {
        Self {
            p: self.q.inv_rotate(rhs.p - self.p),
            q: self.q.inv_mul(rhs.q).normalize(),
        }
    }
}

impl Mul for Transform3 {
    type Output = Self;

    /// Composes `self * rhs`.
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self {
            p: self.p + self.q.rotate(rhs.p),
            q: (self.q * rhs.q).normalize(),
        }
    }
}

/// Hybrid double-precision 2D world transform (`f64` position + `f32` `Rot2`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct WorldTransform2F64 {
    /// World translation in `f64`.
    pub p: DVec2,
    /// Orientation in `f32`.
    pub q: Rot2,
}

impl WorldTransform2F64 {
    /// Identity 2D double-precision world transform.
    pub const IDENTITY: Self = Self {
        p: DVec2::ZERO,
        q: Rot2::IDENTITY,
    };
}

/// Hybrid double-precision 3D world transform (`f64` position + `f32` `Quat`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct WorldTransform3F64 {
    /// World translation in `f64`.
    pub p: DVec3,
    /// Orientation in `f32`.
    pub q: Quat,
}

impl WorldTransform3F64 {
    /// Identity 3D double-precision world transform.
    pub const IDENTITY: Self = Self {
        p: DVec3::ZERO,
        q: Quat::IDENTITY,
    };
}

const _: () = assert!(core::mem::size_of::<WorldTransform2F64>() == 24);
const _: () = assert!(core::mem::size_of::<WorldTransform3F64>() == 40);
