//! Lightweight character local proxy colliders bypassing full-world BVH queries.

use crate::{Result, finite, require};
use alloc::vec::Vec;
use baryx_3d::{Transform3, Vec3};
use baryx_foundation::math::{
    abs_f32, build_orthonormal_basis, clamp_f32, flush_subnormal_f32, max_f32, min_f32, sqrt_f32,
};

/// Default preallocated local proxy collider capacity per controller.
pub const DEFAULT_MAX_LOCAL_COLLIDERS: usize = 64;

/// Geometric shape of a lightweight character local proxy collider.
///
/// All coordinates live in the soft body's simulation space (local character space when
/// [`crate::SoftBodyController3d::set_reference_frame`] is active, or soft-body local origin
/// space otherwise).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LocalColliderShape3d {
    /// Solid sphere pushing particles outward (`|p - center| >= radius + r_particle`).
    Sphere {
        /// Sphere center.
        center: Vec3,
        /// Sphere radius in metres (`>= 0.0`).
        radius: f32,
    },
    /// Solid capsule pushing particles outside segment `(a, b)` inflated by `radius`.
    Capsule {
        /// Segment start point.
        a: Vec3,
        /// Segment end point.
        b: Vec3,
        /// Capsule radius in metres (`>= 0.0`).
        radius: f32,
    },
    /// Solid tapered capsule (exact convex hull of spheres `(a, radius_a)` and `(b, radius_b)`).
    TaperedCapsule {
        /// First sphere center.
        a: Vec3,
        /// Second sphere center.
        b: Vec3,
        /// Radius at `a` in metres (`>= 0.0`).
        radius_a: f32,
        /// Radius at `b` in metres (`>= 0.0`).
        radius_b: f32,
    },
    /// Half-space plane keeping particles on the positive side (`p.dot(normal) >= offset + r_particle`).
    Plane {
        /// Unit outward normal.
        normal: Vec3,
        /// Signed plane offset along `normal` (`p.dot(normal) = offset`).
        offset: f32,
    },
    /// Inverted containment sphere keeping particles *inside* a safe bubble (`|p - center| <= radius - r_particle`).
    InsideSphere {
        /// Bubble center.
        center: Vec3,
        /// Containment radius in metres (`> 0.0`).
        radius: f32,
    },
    /// Inverted containment capsule keeping particles *inside* a safe envelope around segment `(a, b)`.
    InsideCapsule {
        /// Segment start point.
        a: Vec3,
        /// Segment end point.
        b: Vec3,
        /// Containment radius in metres (`> 0.0`).
        radius: f32,
    },
}

impl LocalColliderShape3d {
    /// Validates shape parameters and returns a normalized copy (unit plane normals).
    pub(crate) fn validated(self) -> Result<Self> {
        match self {
            Self::Sphere { center, radius } => {
                finite(center.is_finite() && radius.is_finite())?;
                let radius = flush_subnormal_f32(radius);
                require(radius >= 0.0)?;
                Ok(Self::Sphere {
                    center: center.flush_subnormal(),
                    radius,
                })
            }
            Self::Capsule { a, b, radius } => {
                finite(a.is_finite() && b.is_finite() && radius.is_finite())?;
                let radius = flush_subnormal_f32(radius);
                require(radius >= 0.0)?;
                Ok(Self::Capsule {
                    a: a.flush_subnormal(),
                    b: b.flush_subnormal(),
                    radius,
                })
            }
            Self::TaperedCapsule {
                a,
                b,
                radius_a,
                radius_b,
            } => {
                finite(
                    a.is_finite() && b.is_finite() && radius_a.is_finite() && radius_b.is_finite(),
                )?;
                let radius_a = flush_subnormal_f32(radius_a);
                let radius_b = flush_subnormal_f32(radius_b);
                require(radius_a >= 0.0 && radius_b >= 0.0)?;
                Ok(Self::TaperedCapsule {
                    a: a.flush_subnormal(),
                    b: b.flush_subnormal(),
                    radius_a,
                    radius_b,
                })
            }
            Self::Plane { normal, offset } => {
                finite(normal.is_finite() && offset.is_finite())?;
                let n = normal.normalize_or_zero();
                require(n != Vec3::ZERO)?;
                Ok(Self::Plane {
                    normal: n.flush_subnormal(),
                    offset: flush_subnormal_f32(offset),
                })
            }
            Self::InsideSphere { center, radius } => {
                finite(center.is_finite() && radius.is_finite())?;
                let radius = flush_subnormal_f32(radius);
                require(radius > 0.0)?;
                Ok(Self::InsideSphere {
                    center: center.flush_subnormal(),
                    radius,
                })
            }
            Self::InsideCapsule { a, b, radius } => {
                finite(a.is_finite() && b.is_finite() && radius.is_finite())?;
                let radius = flush_subnormal_f32(radius);
                require(radius > 0.0)?;
                Ok(Self::InsideCapsule {
                    a: a.flush_subnormal(),
                    b: b.flush_subnormal(),
                    radius,
                })
            }
        }
    }

    /// Validates a decoded shape strictly in-place without re-normalizing unit vectors
    /// (preventing 1-ULP normal drift on Tier-1 capture -> restore -> capture roundtrips).
    pub(crate) fn validate_decoded(self) -> Result {
        let is_canon = |v: f32| v.is_finite() && flush_subnormal_f32(v).to_bits() == v.to_bits();
        let is_canon_v = |v: Vec3| is_canon(v.x) && is_canon(v.y) && is_canon(v.z);
        match self {
            Self::Sphere { center, radius } => {
                finite(center.is_finite() && radius.is_finite())?;
                require(is_canon_v(center) && is_canon(radius) && radius >= 0.0)
            }
            Self::Capsule { a, b, radius } => {
                finite(a.is_finite() && b.is_finite() && radius.is_finite())?;
                require(is_canon_v(a) && is_canon_v(b) && is_canon(radius) && radius >= 0.0)
            }
            Self::TaperedCapsule {
                a,
                b,
                radius_a,
                radius_b,
            } => {
                finite(
                    a.is_finite() && b.is_finite() && radius_a.is_finite() && radius_b.is_finite(),
                )?;
                require(
                    is_canon_v(a)
                        && is_canon_v(b)
                        && is_canon(radius_a)
                        && is_canon(radius_b)
                        && radius_a >= 0.0
                        && radius_b >= 0.0,
                )
            }
            Self::Plane { normal, offset } => {
                finite(normal.is_finite() && offset.is_finite())?;
                require(
                    is_canon_v(normal)
                        && is_canon(offset)
                        && abs_f32(normal.length_squared() - 1.0) < 1e-2,
                )
            }
            Self::InsideSphere { center, radius } => {
                finite(center.is_finite() && radius.is_finite())?;
                require(is_canon_v(center) && is_canon(radius) && radius > 0.0)
            }
            Self::InsideCapsule { a, b, radius } => {
                finite(a.is_finite() && b.is_finite() && radius.is_finite())?;
                require(is_canon_v(a) && is_canon_v(b) && is_canon(radius) && radius > 0.0)
            }
        }
    }

    /// Translates this shape by `shift` in simulation space (preserving unit plane normals bit-for-bit).
    pub(crate) fn translated(self, shift: Vec3) -> Self {
        match self {
            Self::Sphere { center, radius } => Self::Sphere {
                center: (center + shift).flush_subnormal(),
                radius,
            },
            Self::Capsule { a, b, radius } => Self::Capsule {
                a: (a + shift).flush_subnormal(),
                b: (b + shift).flush_subnormal(),
                radius,
            },
            Self::TaperedCapsule {
                a,
                b,
                radius_a,
                radius_b,
            } => Self::TaperedCapsule {
                a: (a + shift).flush_subnormal(),
                b: (b + shift).flush_subnormal(),
                radius_a,
                radius_b,
            },
            Self::Plane { normal, offset } => Self::Plane {
                normal,
                offset: flush_subnormal_f32(offset + normal.dot(shift)),
            },
            Self::InsideSphere { center, radius } => Self::InsideSphere {
                center: (center + shift).flush_subnormal(),
                radius,
            },
            Self::InsideCapsule { a, b, radius } => Self::InsideCapsule {
                a: (a + shift).flush_subnormal(),
                b: (b + shift).flush_subnormal(),
                radius,
            },
        }
    }

    /// Returns a copy of this collider shape rigidly transformed by `tf`.
    pub fn transformed(self, tf: Transform3) -> Self {
        match self {
            Self::Sphere { center, radius } => Self::Sphere {
                center: tf.transform_point(center),
                radius,
            },
            Self::Capsule { a, b, radius } => Self::Capsule {
                a: tf.transform_point(a),
                b: tf.transform_point(b),
                radius,
            },
            Self::TaperedCapsule {
                a,
                b,
                radius_a,
                radius_b,
            } => Self::TaperedCapsule {
                a: tf.transform_point(a),
                b: tf.transform_point(b),
                radius_a,
                radius_b,
            },
            Self::Plane { normal, offset } => {
                let n = tf.q.rotate(normal).normalize_or_zero();
                let pt = tf.transform_point(normal * offset);
                Self::Plane {
                    normal: n,
                    offset: pt.dot(n),
                }
            }
            Self::InsideSphere { center, radius } => Self::InsideSphere {
                center: tf.transform_point(center),
                radius,
            },
            Self::InsideCapsule { a, b, radius } => Self::InsideCapsule {
                a: tf.transform_point(a),
                b: tf.transform_point(b),
                radius,
            },
        }
    }

    /// Stable discriminant tag for binary wire encoding.
    pub(crate) const fn tag(self) -> u32 {
        match self {
            Self::Sphere { .. } => 0,
            Self::Capsule { .. } => 1,
            Self::TaperedCapsule { .. } => 2,
            Self::Plane { .. } => 3,
            Self::InsideSphere { .. } => 4,
            Self::InsideCapsule { .. } => 5,
        }
    }

    /// Linearly interpolates between `prev` and `curr` at `alpha in [0, 1]` when tags match.
    pub(crate) fn lerp(prev: Self, curr: Self, alpha: f32) -> Self {
        if alpha >= 1.0 {
            return curr;
        }
        match (prev, curr) {
            (
                Self::Sphere {
                    center: c0,
                    radius: r0,
                },
                Self::Sphere {
                    center: c1,
                    radius: r1,
                },
            ) => Self::Sphere {
                center: c0.lerp(c1, alpha),
                radius: r0 + (r1 - r0) * alpha,
            },
            (
                Self::Capsule {
                    a: a0,
                    b: b0,
                    radius: r0,
                },
                Self::Capsule {
                    a: a1,
                    b: b1,
                    radius: r1,
                },
            ) => Self::Capsule {
                a: a0.lerp(a1, alpha),
                b: b0.lerp(b1, alpha),
                radius: r0 + (r1 - r0) * alpha,
            },
            (
                Self::TaperedCapsule {
                    a: a0,
                    b: b0,
                    radius_a: ra0,
                    radius_b: rb0,
                },
                Self::TaperedCapsule {
                    a: a1,
                    b: b1,
                    radius_a: ra1,
                    radius_b: rb1,
                },
            ) => Self::TaperedCapsule {
                a: a0.lerp(a1, alpha),
                b: b0.lerp(b1, alpha),
                radius_a: ra0 + (ra1 - ra0) * alpha,
                radius_b: rb0 + (rb1 - rb0) * alpha,
            },
            (
                Self::Plane {
                    normal: n0,
                    offset: o0,
                },
                Self::Plane {
                    normal: n1,
                    offset: o1,
                },
            ) => {
                let n = n0.lerp(n1, alpha).normalize_or_zero();
                Self::Plane {
                    normal: if n == Vec3::ZERO { n1 } else { n },
                    offset: o0 + (o1 - o0) * alpha,
                }
            }
            (
                Self::InsideSphere {
                    center: c0,
                    radius: r0,
                },
                Self::InsideSphere {
                    center: c1,
                    radius: r1,
                },
            ) => Self::InsideSphere {
                center: c0.lerp(c1, alpha),
                radius: r0 + (r1 - r0) * alpha,
            },
            (
                Self::InsideCapsule {
                    a: a0,
                    b: b0,
                    radius: r0,
                },
                Self::InsideCapsule {
                    a: a1,
                    b: b1,
                    radius: r1,
                },
            ) => Self::InsideCapsule {
                a: a0.lerp(a1, alpha),
                b: b0.lerp(b1, alpha),
                radius: r0 + (r1 - r0) * alpha,
            },
            _ => curr,
        }
    }

    /// Evaluates the exact signed clearance (negative means penetrating) and unit pushout normal
    /// for a particle at `p` with collision radius `particle_radius`.
    ///
    /// Returns `Some((normal, penetration_depth, surface_param_t))` when penetrating (`depth > 0`),
    /// where pushing `p += normal * depth` resolves the contact exactly.
    pub fn evaluate_contact(self, p: Vec3, particle_radius: f32) -> Option<(Vec3, f32, f32)> {
        match self {
            Self::Sphere { center, radius } => {
                let target = radius + particle_radius;
                let d = p - center;
                let d2 = d.length_squared();
                if d2 < target * target {
                    let dist = sqrt_f32(d2);
                    let normal = if dist > 1e-12 {
                        d * (1.0 / dist)
                    } else {
                        Vec3::Y
                    };
                    Some((normal, target - dist, 0.5))
                } else {
                    None
                }
            }
            Self::Capsule { a, b, radius } => {
                let target = radius + particle_radius;
                let ab = b - a;
                let len_sq = ab.length_squared();
                let t = if len_sq > 1e-12 {
                    clamp_f32((p - a).dot(ab) / len_sq, 0.0, 1.0)
                } else {
                    0.0
                };
                let closest = a + ab * t;
                let d = p - closest;
                let d2 = d.length_squared();
                if d2 < target * target {
                    let dist = sqrt_f32(d2);
                    let normal = if dist > 1e-12 {
                        d * (1.0 / dist)
                    } else if len_sq > 1e-12 {
                        build_orthonormal_basis(ab * (1.0 / sqrt_f32(len_sq))).0
                    } else {
                        Vec3::Y
                    };
                    Some((normal, target - dist, t))
                } else {
                    None
                }
            }
            Self::TaperedCapsule {
                a,
                b,
                radius_a,
                radius_b,
            } => {
                let ab = b - a;
                let len = ab.length();
                let dr = radius_a - radius_b;
                // Degenerate or one sphere encloses the other -> exact larger sphere.
                if len <= 1e-6 || abs_f32(dr) >= len * (1.0 - 1e-6) {
                    let (center, radius, param) = if radius_a >= radius_b {
                        (a, radius_a, 0.0)
                    } else {
                        (b, radius_b, 1.0)
                    };
                    let target = radius + particle_radius;
                    let d = p - center;
                    let d2 = d.length_squared();
                    return if d2 < target * target {
                        let dist = sqrt_f32(d2);
                        let normal = if dist > 1e-12 {
                            d * (1.0 / dist)
                        } else {
                            Vec3::Y
                        };
                        Some((normal, target - dist, param))
                    } else {
                        None
                    };
                }
                let inv_len = 1.0 / len;
                let u = ab * inv_len;
                let sin_a = dr * inv_len;
                let cos_a = sqrt_f32(max_f32(1e-12, 1.0 - sin_a * sin_a));
                let ap = p - a;
                let z = ap.dot(u);
                let radial = ap - u * z;
                let rho = radial.length();
                // Exact analytical minimizer of |p - (a + t*ab)| - (r_a + t*(r_b - r_a)) on [0, 1].
                let t = clamp_f32((z - rho * (sin_a / cos_a)) * inv_len, 0.0, 1.0);
                let center = a + ab * t;
                let r_t = radius_a + (radius_b - radius_a) * t;
                let d = p - center;
                let dist = d.length();
                let signed_dist = if t > 0.0 && t < 1.0 {
                    // On the conical frustum, true perpendicular distance to the hull surface is
                    // (rho * cos_a + (z - t*len) * sin_a) - r_t == dist * cos_a? Let's verify!
                    // Actually dist = |p - (a + t*ab)| = rho / cos_a, while perpendicular distance
                    // from p to the tangent cone is (rho * cos_a + z * sin_a - radius_a * ...):
                    // Note: (p - a) . n_cone = z * sin_a + rho * cos_a; distance to cone surface
                    // is (p - a) . n_cone - radius_a!
                    (z * sin_a + rho * cos_a) - radius_a
                } else {
                    dist - r_t
                };
                let pen = particle_radius - signed_dist;
                if pen > 0.0 {
                    let normal = if t > 0.0 && t < 1.0 {
                        let r_hat = if rho > 1e-12 {
                            radial * (1.0 / rho)
                        } else {
                            build_orthonormal_basis(u).0
                        };
                        (r_hat * cos_a + u * sin_a).normalize_or_zero()
                    } else if dist > 1e-12 {
                        d * (1.0 / dist)
                    } else if t <= 0.0 {
                        // Degenerate center of endpoint `a` cap: outward axial direction `-u`
                        // guarantees exact single-shot projection to `signed_distance >= 0`.
                        -u
                    } else {
                        // Degenerate center of endpoint `b` cap: outward axial direction `+u`
                        // guarantees exact single-shot projection to `signed_distance >= 0`.
                        u
                    };
                    let n = if normal == Vec3::ZERO {
                        Vec3::Y
                    } else {
                        normal
                    };
                    Some((n, pen, t))
                } else {
                    None
                }
            }
            Self::Plane { normal, offset } => {
                let sd = p.dot(normal) - offset;
                let pen = particle_radius - sd;
                if pen > 0.0 {
                    Some((normal, pen, 0.0))
                } else {
                    None
                }
            }
            Self::InsideSphere { center, radius } => {
                let max_r = max_f32(0.0, radius - particle_radius);
                let d = p - center;
                let d2 = d.length_squared();
                if d2 > max_r * max_r {
                    let dist = sqrt_f32(d2);
                    let normal = if dist > 1e-12 {
                        -d * (1.0 / dist)
                    } else {
                        -Vec3::Y
                    };
                    Some((normal, dist - max_r, 0.5))
                } else {
                    None
                }
            }
            Self::InsideCapsule { a, b, radius } => {
                let max_r = max_f32(0.0, radius - particle_radius);
                let ab = b - a;
                let len_sq = ab.length_squared();
                let t = if len_sq > 1e-12 {
                    clamp_f32((p - a).dot(ab) / len_sq, 0.0, 1.0)
                } else {
                    0.0
                };
                let closest = a + ab * t;
                let d = p - closest;
                let d2 = d.length_squared();
                if d2 > max_r * max_r {
                    let dist = sqrt_f32(d2);
                    let normal = if dist > 1e-12 {
                        -d * (1.0 / dist)
                    } else {
                        -Vec3::Y
                    };
                    Some((normal, dist - max_r, t))
                } else {
                    None
                }
            }
        }
    }

    /// Computes the signed distance from a point `p` to this collider surface (negative = inside
    /// a solid collider or outside an inside-containment collider).
    pub fn signed_distance(self, p: Vec3) -> f32 {
        match self.evaluate_contact(p, 0.0) {
            Some((_, pen, _)) => -pen,
            None => match self {
                Self::Sphere { center, radius } => (p - center).length() - radius,
                Self::Capsule { a, b, radius } => {
                    let ab = b - a;
                    let l2 = ab.length_squared();
                    let t = if l2 > 1e-12 {
                        clamp_f32((p - a).dot(ab) / l2, 0.0, 1.0)
                    } else {
                        0.0
                    };
                    (p - (a + ab * t)).length() - radius
                }
                Self::TaperedCapsule {
                    a,
                    b,
                    radius_a,
                    radius_b,
                } => {
                    let ab = b - a;
                    let len = ab.length();
                    let dr = radius_a - radius_b;
                    if len <= 1e-6 || abs_f32(dr) >= len * (1.0 - 1e-6) {
                        let (c, r) = if radius_a >= radius_b {
                            (a, radius_a)
                        } else {
                            (b, radius_b)
                        };
                        return (p - c).length() - r;
                    }
                    let inv_len = 1.0 / len;
                    let u = ab * inv_len;
                    let sin_a = dr * inv_len;
                    let cos_a = sqrt_f32(max_f32(1e-12, 1.0 - sin_a * sin_a));
                    let ap = p - a;
                    let z = ap.dot(u);
                    let rho = (ap - u * z).length();
                    let t = clamp_f32((z - rho * (sin_a / cos_a)) * inv_len, 0.0, 1.0);
                    if t > 0.0 && t < 1.0 {
                        (z * sin_a + rho * cos_a) - radius_a
                    } else {
                        let r_t = radius_a + (radius_b - radius_a) * t;
                        (p - (a + ab * t)).length() - r_t
                    }
                }
                Self::Plane { normal, offset } => p.dot(normal) - offset,
                Self::InsideSphere { center, radius } => radius - (p - center).length(),
                Self::InsideCapsule { a, b, radius } => {
                    let ab = b - a;
                    let l2 = ab.length_squared();
                    let t = if l2 > 1e-12 {
                        clamp_f32((p - a).dot(ab) / l2, 0.0, 1.0)
                    } else {
                        0.0
                    };
                    radius - (p - (a + ab * t)).length()
                }
            },
        }
    }

    /// Approximate linear velocity of the collider surface at parameter `t` over tick duration `dt`.
    pub(crate) fn surface_velocity(prev: Self, curr: Self, param_t: f32, inv_dt: f32) -> Vec3 {
        match (prev, curr) {
            (Self::Sphere { center: c0, .. }, Self::Sphere { center: c1, .. })
            | (Self::InsideSphere { center: c0, .. }, Self::InsideSphere { center: c1, .. }) => {
                (c1 - c0) * inv_dt
            }
            (Self::Capsule { a: a0, b: b0, .. }, Self::Capsule { a: a1, b: b1, .. })
            | (
                Self::TaperedCapsule { a: a0, b: b0, .. },
                Self::TaperedCapsule { a: a1, b: b1, .. },
            )
            | (
                Self::InsideCapsule { a: a0, b: b0, .. },
                Self::InsideCapsule { a: a1, b: b1, .. },
            ) => {
                let p0 = a0.lerp(b0, param_t);
                let p1 = a1.lerp(b1, param_t);
                (p1 - p0) * inv_dt
            }
            (
                Self::Plane {
                    normal: n0,
                    offset: o0,
                },
                Self::Plane {
                    normal: n1,
                    offset: o1,
                },
            ) => (n1 * o1 - n0 * o0) * inv_dt,
            _ => Vec3::ZERO,
        }
    }
}

/// Lightweight per-controller local proxy collider with group filtering and friction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalCollider3d {
    /// Collider geometry.
    pub shape: LocalColliderShape3d,
    /// Bitmask group tested against per-vertex/strand `collider_mask` (`(group & mask) != 0`).
    pub collision_group: u32,
    /// Coulomb sliding friction coefficient (`>= 0.0`, default `0.2`).
    pub friction: f32,
}

impl LocalCollider3d {
    /// Creates a solid sphere local proxy collider.
    pub const fn sphere(center: Vec3, radius: f32) -> Self {
        Self {
            shape: LocalColliderShape3d::Sphere { center, radius },
            collision_group: 1,
            friction: 0.2,
        }
    }

    /// Creates a solid capsule local proxy collider.
    pub const fn capsule(a: Vec3, b: Vec3, radius: f32) -> Self {
        Self {
            shape: LocalColliderShape3d::Capsule { a, b, radius },
            collision_group: 1,
            friction: 0.2,
        }
    }

    /// Creates a solid tapered capsule local proxy collider.
    pub const fn tapered_capsule(a: Vec3, b: Vec3, radius_a: f32, radius_b: f32) -> Self {
        Self {
            shape: LocalColliderShape3d::TaperedCapsule {
                a,
                b,
                radius_a,
                radius_b,
            },
            collision_group: 1,
            friction: 0.2,
        }
    }

    /// Creates a half-space plane local proxy collider.
    pub const fn plane(normal: Vec3, offset: f32) -> Self {
        Self {
            shape: LocalColliderShape3d::Plane { normal, offset },
            collision_group: 1,
            friction: 0.2,
        }
    }

    /// Creates an inverted containment sphere keeping particles inside a safe bubble.
    pub const fn inside_sphere(center: Vec3, radius: f32) -> Self {
        Self {
            shape: LocalColliderShape3d::InsideSphere { center, radius },
            collision_group: 1,
            friction: 0.2,
        }
    }

    /// Creates an inverted containment capsule keeping particles inside a safe envelope.
    pub const fn inside_capsule(a: Vec3, b: Vec3, radius: f32) -> Self {
        Self {
            shape: LocalColliderShape3d::InsideCapsule { a, b, radius },
            collision_group: 1,
            friction: 0.2,
        }
    }

    /// Sets the collision group bitmask for this collider.
    pub const fn with_group(mut self, collision_group: u32) -> Self {
        self.collision_group = collision_group;
        self
    }

    /// Sets the Coulomb friction coefficient for this collider.
    pub const fn with_friction(mut self, friction: f32) -> Self {
        self.friction = friction;
        self
    }

    pub(crate) fn validated(self) -> Result<Self> {
        finite(self.friction.is_finite())?;
        require(self.friction >= 0.0)?;
        let shape = self.shape.validated()?;
        Ok(Self {
            shape,
            collision_group: self.collision_group,
            friction: flush_subnormal_f32(self.friction),
        })
    }
}

/// Persistent collider entry inside `Frame` tracking previous shape for smooth substep sweeping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LocalColliderState {
    pub curr: LocalCollider3d,
    pub prev_shape: LocalColliderShape3d,
}

impl LocalColliderState {
    pub const ZERO: Self = Self {
        curr: LocalCollider3d::sphere(Vec3::ZERO, 0.0),
        prev_shape: LocalColliderShape3d::Sphere {
            center: Vec3::ZERO,
            radius: 0.0,
        },
    };

    pub const WORDS_PER_ENTRY: usize = 20;

    pub fn encode(&self, mut emit: impl FnMut(u32)) {
        emit(self.curr.collision_group);
        emit(flush_subnormal_f32(self.curr.friction).to_bits());
        encode_shape(self.curr.shape, &mut emit);
        encode_shape(self.prev_shape, &mut emit);
    }

    pub fn decode(next: &mut impl FnMut() -> u32) -> Result<Self> {
        let collision_group = next();
        let friction = f32::from_bits(next());
        let curr_shape = decode_shape(next)?;
        let prev_shape = decode_shape(next)?;
        finite(friction.is_finite())?;
        require(friction >= 0.0 && flush_subnormal_f32(friction).to_bits() == friction.to_bits())?;
        curr_shape.validate_decoded()?;
        prev_shape.validate_decoded()?;
        let curr = LocalCollider3d {
            shape: curr_shape,
            collision_group,
            friction,
        };
        Ok(Self { curr, prev_shape })
    }
}

fn encode_shape(shape: LocalColliderShape3d, emit: &mut impl FnMut(u32)) {
    emit(shape.tag());
    let (a, b, r0, r1) = match shape {
        LocalColliderShape3d::Sphere { center, radius } => (center, Vec3::ZERO, radius, 0.0),
        LocalColliderShape3d::Capsule { a, b, radius } => (a, b, radius, 0.0),
        LocalColliderShape3d::TaperedCapsule {
            a,
            b,
            radius_a,
            radius_b,
        } => (a, b, radius_a, radius_b),
        LocalColliderShape3d::Plane { normal, offset } => (normal, Vec3::ZERO, offset, 0.0),
        LocalColliderShape3d::InsideSphere { center, radius } => (center, Vec3::ZERO, radius, 0.0),
        LocalColliderShape3d::InsideCapsule { a, b, radius } => (a, b, radius, 0.0),
    };
    for v in [a.x, a.y, a.z, b.x, b.y, b.z, r0, r1] {
        emit(flush_subnormal_f32(v).to_bits());
    }
}

fn decode_shape(next: &mut impl FnMut() -> u32) -> Result<LocalColliderShape3d> {
    let tag = next();
    let f = [
        f32::from_bits(next()),
        f32::from_bits(next()),
        f32::from_bits(next()),
        f32::from_bits(next()),
        f32::from_bits(next()),
        f32::from_bits(next()),
        f32::from_bits(next()),
        f32::from_bits(next()),
    ];
    let a = Vec3::new(f[0], f[1], f[2]);
    let b = Vec3::new(f[3], f[4], f[5]);
    match tag {
        0 => Ok(LocalColliderShape3d::Sphere {
            center: a,
            radius: f[6],
        }),
        1 => Ok(LocalColliderShape3d::Capsule { a, b, radius: f[6] }),
        2 => Ok(LocalColliderShape3d::TaperedCapsule {
            a,
            b,
            radius_a: f[6],
            radius_b: f[7],
        }),
        3 => Ok(LocalColliderShape3d::Plane {
            normal: a,
            offset: f[6],
        }),
        4 => Ok(LocalColliderShape3d::InsideSphere {
            center: a,
            radius: f[6],
        }),
        5 => Ok(LocalColliderShape3d::InsideCapsule { a, b, radius: f[6] }),
        _ => Err(baryx_3d::PhysicsError::InvalidParameter),
    }
}

#[derive(Clone, Copy)]
enum PreparedGeom {
    Sphere {
        center: Vec3,
        radius: f32,
    },
    Capsule {
        a: Vec3,
        ab: Vec3,
        len_sq: f32,
        radius: f32,
        aabb_min: Vec3,
        aabb_max: Vec3,
    },
    TaperedCapsule {
        a: Vec3,
        ab: Vec3,
        radius_a: f32,
        radius_b: f32,
        inv_len: f32,
        u: Vec3,
        sin_a: f32,
        cos_a: f32,
        tan_a: f32,
        aabb_min: Vec3,
        aabb_max: Vec3,
    },
    DegenerateTaperedSphere {
        center: Vec3,
        radius: f32,
        param: f32,
    },
    Plane {
        normal: Vec3,
        offset: f32,
    },
    InsideSphere {
        center: Vec3,
        radius: f32,
    },
    InsideCapsule {
        a: Vec3,
        ab: Vec3,
        len_sq: f32,
        radius: f32,
    },
}

/// Substep-hoisted local collider with pre-lerped shape, AABB, and capsule/cone constants.
#[derive(Clone, Copy)]
pub(crate) struct PreparedLocalCollider {
    geom: PreparedGeom,
    sweep: Option<crate::local_ccd::Sweep>,
    prev_shape: LocalColliderShape3d,
    curr_shape: LocalColliderShape3d,
    pub(crate) collision_group: u32,
    friction: f32,
}

impl PreparedLocalCollider {
    #[inline]
    fn from_state(c: &LocalColliderState, prev_alpha: f32, alpha: f32) -> Self {
        let shape = LocalColliderShape3d::lerp(c.prev_shape, c.curr.shape, alpha);
        let geom = match shape {
            LocalColliderShape3d::Sphere { center, radius } => {
                PreparedGeom::Sphere { center, radius }
            }
            LocalColliderShape3d::Capsule { a, b, radius } => {
                let pad = Vec3::splat(radius + 1e-5);
                PreparedGeom::Capsule {
                    a,
                    ab: b - a,
                    len_sq: (b - a).length_squared(),
                    radius,
                    aabb_min: a.min(b) - pad,
                    aabb_max: a.max(b) + pad,
                }
            }
            LocalColliderShape3d::TaperedCapsule {
                a,
                b,
                radius_a,
                radius_b,
            } => {
                let ab = b - a;
                let len = ab.length();
                let dr = radius_a - radius_b;
                if len <= 1e-6 || abs_f32(dr) >= len * (1.0 - 1e-6) {
                    let (center, radius, param) = if radius_a >= radius_b {
                        (a, radius_a, 0.0)
                    } else {
                        (b, radius_b, 1.0)
                    };
                    PreparedGeom::DegenerateTaperedSphere {
                        center,
                        radius,
                        param,
                    }
                } else {
                    let inv_len = 1.0 / len;
                    let u = ab * inv_len;
                    let sin_a = dr * inv_len;
                    let cos_a = sqrt_f32(max_f32(1e-12, 1.0 - sin_a * sin_a));
                    let tan_a = sin_a / cos_a;
                    let pa_r = Vec3::splat(radius_a + 1e-5);
                    let pb_r = Vec3::splat(radius_b + 1e-5);
                    PreparedGeom::TaperedCapsule {
                        a,
                        ab,
                        radius_a,
                        radius_b,
                        inv_len,
                        u,
                        sin_a,
                        cos_a,
                        tan_a,
                        aabb_min: (a - pa_r).min(b - pb_r),
                        aabb_max: (a + pa_r).max(b + pb_r),
                    }
                }
            }
            LocalColliderShape3d::Plane { normal, offset } => {
                PreparedGeom::Plane { normal, offset }
            }
            LocalColliderShape3d::InsideSphere { center, radius } => {
                PreparedGeom::InsideSphere { center, radius }
            }
            LocalColliderShape3d::InsideCapsule { a, b, radius } => {
                let ab = b - a;
                PreparedGeom::InsideCapsule {
                    a,
                    ab,
                    len_sq: ab.length_squared(),
                    radius,
                }
            }
        };
        Self {
            geom,
            sweep: crate::local_ccd::Sweep::new(
                LocalColliderShape3d::lerp(c.prev_shape, c.curr.shape, prev_alpha),
                shape,
            ),
            prev_shape: c.prev_shape,
            curr_shape: c.curr.shape,
            collision_group: c.curr.collision_group,
            friction: c.curr.friction,
        }
    }

    #[inline(always)]
    pub(crate) fn evaluate_contact(
        &self,
        p: Vec3,
        particle_radius: f32,
    ) -> Option<(Vec3, f32, f32)> {
        match self.geom {
            PreparedGeom::Sphere { center, radius } => {
                let target = radius + particle_radius;
                let d = p - center;
                let d2 = d.length_squared();
                if d2 < target * target {
                    let dist = sqrt_f32(d2);
                    let normal = if dist > 1e-12 {
                        d * (1.0 / dist)
                    } else {
                        Vec3::Y
                    };
                    Some((normal, target - dist, 0.5))
                } else {
                    None
                }
            }
            PreparedGeom::DegenerateTaperedSphere {
                center,
                radius,
                param,
            } => {
                let target = radius + particle_radius;
                let d = p - center;
                let d2 = d.length_squared();
                if d2 < target * target {
                    let dist = sqrt_f32(d2);
                    let normal = if dist > 1e-12 {
                        d * (1.0 / dist)
                    } else {
                        Vec3::Y
                    };
                    Some((normal, target - dist, param))
                } else {
                    None
                }
            }
            PreparedGeom::Capsule {
                a,
                ab,
                len_sq,
                radius,
                aabb_min,
                aabb_max,
            } => {
                if p.x < aabb_min.x - particle_radius
                    || p.x > aabb_max.x + particle_radius
                    || p.y < aabb_min.y - particle_radius
                    || p.y > aabb_max.y + particle_radius
                    || p.z < aabb_min.z - particle_radius
                    || p.z > aabb_max.z + particle_radius
                {
                    return None;
                }
                let target = radius + particle_radius;
                let t = if len_sq > 1e-12 {
                    clamp_f32((p - a).dot(ab) / len_sq, 0.0, 1.0)
                } else {
                    0.0
                };
                let closest = a + ab * t;
                let d = p - closest;
                let d2 = d.length_squared();
                if d2 < target * target {
                    let dist = sqrt_f32(d2);
                    let normal = if dist > 1e-12 {
                        d * (1.0 / dist)
                    } else if len_sq > 1e-12 {
                        build_orthonormal_basis(ab * (1.0 / sqrt_f32(len_sq))).0
                    } else {
                        Vec3::Y
                    };
                    Some((normal, target - dist, t))
                } else {
                    None
                }
            }
            PreparedGeom::TaperedCapsule {
                a,
                ab,
                radius_a,
                radius_b,
                inv_len,
                u,
                sin_a,
                cos_a,
                tan_a,
                aabb_min,
                aabb_max,
            } => {
                if p.x < aabb_min.x - particle_radius
                    || p.x > aabb_max.x + particle_radius
                    || p.y < aabb_min.y - particle_radius
                    || p.y > aabb_max.y + particle_radius
                    || p.z < aabb_min.z - particle_radius
                    || p.z > aabb_max.z + particle_radius
                {
                    return None;
                }
                let ap = p - a;
                let z = ap.dot(u);
                let radial = ap - u * z;
                let rho = radial.length();
                let t = clamp_f32((z - rho * tan_a) * inv_len, 0.0, 1.0);
                let center = a + ab * t;
                let r_t = radius_a + (radius_b - radius_a) * t;
                let d = p - center;
                let dist = d.length();
                let signed_dist = if t > 0.0 && t < 1.0 {
                    (z * sin_a + rho * cos_a) - radius_a
                } else {
                    dist - r_t
                };
                let pen = particle_radius - signed_dist;
                if pen > 0.0 {
                    let normal = if t > 0.0 && t < 1.0 {
                        let r_hat = if rho > 1e-12 {
                            radial * (1.0 / rho)
                        } else {
                            build_orthonormal_basis(u).0
                        };
                        (r_hat * cos_a + u * sin_a).normalize_or_zero()
                    } else if dist > 1e-12 {
                        d * (1.0 / dist)
                    } else if t <= 0.0 {
                        -u
                    } else {
                        u
                    };
                    let n = if normal == Vec3::ZERO {
                        Vec3::Y
                    } else {
                        normal
                    };
                    Some((n, pen, t))
                } else {
                    None
                }
            }
            PreparedGeom::Plane { normal, offset } => {
                let sd = p.dot(normal) - offset;
                let pen = particle_radius - sd;
                if pen > 0.0 {
                    Some((normal, pen, 0.0))
                } else {
                    None
                }
            }
            PreparedGeom::InsideSphere { center, radius } => {
                let max_r = max_f32(0.0, radius - particle_radius);
                let d = p - center;
                let d2 = d.length_squared();
                if d2 > max_r * max_r {
                    let dist = sqrt_f32(d2);
                    let normal = if dist > 1e-12 {
                        -d * (1.0 / dist)
                    } else {
                        -Vec3::Y
                    };
                    Some((normal, dist - max_r, 0.5))
                } else {
                    None
                }
            }
            PreparedGeom::InsideCapsule {
                a,
                ab,
                len_sq,
                radius,
            } => {
                let max_r = max_f32(0.0, radius - particle_radius);
                let t = if len_sq > 1e-12 {
                    clamp_f32((p - a).dot(ab) / len_sq, 0.0, 1.0)
                } else {
                    0.0
                };
                let closest = a + ab * t;
                let d = p - closest;
                let d2 = d.length_squared();
                if d2 > max_r * max_r {
                    let dist = sqrt_f32(d2);
                    let normal = if dist > 1e-12 {
                        -d * (1.0 / dist)
                    } else {
                        -Vec3::Y
                    };
                    Some((normal, dist - max_r, t))
                } else {
                    None
                }
            }
        }
    }
}

/// Pre-interpolates all local proxy colliders ONCE per substep into a preallocated scratch buffer.
pub(crate) fn prepare_local_colliders(
    colliders: &[LocalColliderState],
    prev_alpha: f32,
    alpha: f32,
    out: &mut Vec<PreparedLocalCollider>,
) {
    out.clear();
    for c in colliders {
        out.push(PreparedLocalCollider::from_state(c, prev_alpha, alpha));
    }
}

/// Pure position clearance pass against substep-prepared local proxy colliders.
pub(crate) fn project_local_colliders_clearance(
    colliders: &[PreparedLocalCollider],
    x: &mut [Vec3],
    w: &[f32],
    radii: &[f32],
    margin: f32,
    collider_mask: impl Fn(usize) -> u32,
) {
    if colliders.is_empty() {
        return;
    }
    for (i, pos) in x.iter_mut().enumerate() {
        if w[i] <= 0.0 {
            continue;
        }
        let mask = collider_mask(i);
        if mask == 0 {
            continue;
        }
        let r = radii[i] + margin;
        for c in colliders {
            if (c.collision_group & mask) == 0 {
                continue;
            }
            if let Some((normal, depth, _)) = c.evaluate_contact(*pos, r) {
                *pos = (*pos + normal * depth).flush_subnormal();
            }
        }
    }
}

/// Single split-impulse projection and Coulomb impulse per particle/collider pair.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_local_colliders_velocity(
    colliders: &[PreparedLocalCollider],
    tick_dt: f32,
    previous: &[Vec3],
    x: &mut [Vec3],
    vel: &mut [Vec3],
    w: &[f32],
    radii: &[f32],
    margin: f32,
    collider_mask: impl Fn(usize) -> u32,
    carried_vel: impl Fn(usize, Vec3) -> Vec3,
) {
    if colliders.is_empty() {
        return;
    }
    let inv_dt = if tick_dt > 1e-12 { 1.0 / tick_dt } else { 0.0 };
    let apply_impulse = |v: &mut Vec3, normal: Vec3, v_surf: Vec3, friction: f32| {
        let v_rel = *v - v_surf;
        let vn = v_rel.dot(normal);
        if vn < 0.0 {
            let v_norm = normal * vn;
            let v_tan = v_rel - v_norm;
            let vt_len = v_tan.length();
            let mut dv = -v_norm;
            if vt_len > 1e-10 && friction > 0.0 {
                let frac = min_f32(1.0, friction * (-vn) / vt_len);
                dv -= v_tan * frac;
            }
            *v = (*v + dv).flush_subnormal();
        }
    };

    for i in 0..x.len() {
        if w[i] <= 0.0 {
            continue;
        }
        let mask = collider_mask(i);
        if mask == 0 {
            continue;
        }
        let r = radii[i] + margin;
        for c in colliders {
            if (c.collision_group & mask) == 0 {
                continue;
            }
            let discrete = c.evaluate_contact(x[i], r);
            let swept = c.sweep.and_then(|s| s.contact(previous[i], x[i], r));
            // Keep the exact end-pose normal for shallow contacts on the entry side.
            let hit = match (discrete, swept) {
                (Some(d), Some(s)) if d.0.dot(s.0) > 0.0 => Some(d),
                _ => swept.or(discrete),
            };
            if let Some((normal, depth, param_t)) = hit {
                x[i] = (x[i] + normal * depth).flush_subnormal();
                let v_surf_local = LocalColliderShape3d::surface_velocity(
                    c.prev_shape,
                    c.curr_shape,
                    param_t,
                    inv_dt,
                );
                let v_surf = (v_surf_local + carried_vel(i, x[i])).flush_subnormal();
                apply_impulse(&mut vel[i], normal, v_surf, c.friction);
            }
        }
    }
}
