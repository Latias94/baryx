//! Validated diagonal transforms with baked local winding and normals.
use crate::{
    Box2d, Capsule2d, ChainSegment2d, Circle2d, MIN_SHAPE_THICKNESS_2D, Manifold2d,
    MassProperties2d, Segment2d, Shape2d, ShapeCastHit2d, ShapeRayHit2d, cast_shape_2d,
    collide_shape_2d, raycast_shape_2d,
};
use baryx_foundation::{
    bvh::Ray2d,
    error::PhysicsError::{self, *},
    math::{Aabb2, Rot2, Transform2, Vec2},
    simd::SimdMode,
};
/// Tests whether a signed parent scale stays diagonal in the rotated child frame.
/// Like Jolt, this tests shear only (absolute tolerance 1e-6), not minimum size.
pub fn can_scale_be_rotated(rotation: Rot2, scale: Vec2) -> bool {
    let shear = (f64::from(scale.y) - f64::from(scale.x))
        * f64::from(rotation.cos)
        * f64::from(rotation.sin);
    crate::valid_tf(Transform2 {
        p: Vec2::ZERO,
        q: rotation,
    }) && shear.abs() < 1e-6
}

/// Repairs a compound parent scale for one child rotation. Clamp magnitudes to
/// Jolt's 1e-6 minimum, then try uniform magnitudes before using X's sign for
/// both axes. Non-finite scales yield identity. Shape-specific limits still apply.
pub fn make_scale_valid(rotation: Rot2, scale: Vec2) -> Vec2 {
    if !scale.is_finite() {
        return Vec2::ONE;
    }
    let sign = Vec2::new(scale.x.signum(), scale.y.signum());
    let mag = scale.abs().max(Vec2::splat(1e-6));
    let clamped = Vec2::new(sign.x * mag.x, sign.y * mag.y);
    if can_scale_be_rotated(rotation, clamped) {
        return clamped;
    }
    let uniform = sign * uniform_radius_scale(mag);
    if can_scale_be_rotated(rotation, uniform) {
        uniform
    } else {
        Vec2::splat(uniform.x)
    }
}

/// Scaled geometry ready for use by ordinary 2D queries. Uniform magnitudes are
/// required for circular skins. Reflections reverse segment and ghost order and
/// rebuild polygon normals from the transformed CCW boundary.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaledShape2d {
    shape: Shape2d,
    scale: Vec2,
}
// Compare relative magnitudes in f64 so large finite scales cannot overflow the square.
fn near_equal_scale(a: f32, b: f32) -> bool {
    let d = f64::from(a) - f64::from(b);
    let m = f64::from(baryx_foundation::math::max_f32(a, b));
    d * d <= 1e-8 * m * m
}
// A circular skin uses the mean absolute scale within the uniformity tolerance.
fn uniform_radius_scale(s: Vec2) -> f32 {
    ((f64::from(s.x) + f64::from(s.y)) * 0.5) as f32
}
fn checked_magnitudes(scale: Vec2) -> Result<Vec2, PhysicsError> {
    let s = scale.abs();
    if !s.is_finite() {
        return Err(NonFinite);
    }
    if s.x < 1e-4 || s.y < 1e-4 {
        return Err(InvalidParameter);
    }
    Ok(s)
}
impl ScaledShape2d {
    /// Validates the input and the final absolute thickness.
    pub fn try_new(shape: Shape2d, scale: Vec2) -> Result<Self, PhysicsError> {
        let s = checked_magnitudes(scale)?;
        if let Shape2d::Scaled(inner) = shape {
            let combined =
                Vec2::new(inner.scale.x * scale.x, inner.scale.y * scale.y).flush_subnormal();
            checked_magnitudes(combined)?;
            let baked = Self::try_new(inner.shape.clone(), scale)?;
            return Self::from_baked(baked.shape, combined);
        }
        shape.validate()?;
        let mul = |v: Vec2| Vec2::new(v.x * scale.x, v.y * scale.y).flush_subnormal();
        let mirror = (scale.x < 0.) ^ (scale.y < 0.);
        let segment = |a: Vec2, b: Vec2| {
            let mut ends = [mul(a), mul(b)];
            if mirror {
                ends.reverse()
            }
            if (ends[1] - ends[0]).length() < MIN_SHAPE_THICKNESS_2D {
                return Err(DegenerateShape);
            }
            Ok(ends)
        };
        let shape = match shape {
            Shape2d::Circle(c) if near_equal_scale(s.x, s.y) => Shape2d::Circle(
                Circle2d::try_new_at(mul(c.center), c.radius * uniform_radius_scale(s))?,
            ),
            Shape2d::Capsule(c) if near_equal_scale(s.x, s.y) => {
                Shape2d::Capsule(Capsule2d::try_from_segment(
                    mul(c.a),
                    mul(c.b),
                    c.radius * uniform_radius_scale(s),
                )?)
            }
            Shape2d::Box(b) => Shape2d::Box(Box2d::try_new(mul(b.half_extents).abs())?),
            Shape2d::Polygon(p) if p.radius == 0. || near_equal_scale(s.x, s.y) => {
                // Keep every source edge, including very shallow corners which
                // a new hull search might merge after anisotropic scaling.
                let mut poly = p;
                let count = p.count as usize;
                poly.radius *= uniform_radius_scale(s);
                for v in &mut poly.vertices[..count] {
                    *v = mul(*v)
                }
                if mirror {
                    poly.vertices[1..count].reverse()
                }
                for i in 0..count {
                    let e = poly.vertices[(i + 1) % count] - poly.vertices[i];
                    poly.normals[i] = Vec2::new(e.y, -e.x).normalize_or_zero().flush_subnormal();
                }
                poly.validate()?;
                Shape2d::Polygon(poly)
            }
            Shape2d::Segment(c) => {
                let [a, b] = segment(c.a, c.b)?;
                Shape2d::Segment(Segment2d::try_new(a, b)?)
            }
            Shape2d::ChainSegment(c) => {
                let [a, b] = segment(c.a, c.b)?;
                let mut g = [mul(c.ghost1), mul(c.ghost2)];
                if mirror {
                    g.reverse()
                }
                Shape2d::ChainSegment(ChainSegment2d::try_new(g[0], a, b, g[1])?)
            }
            _ => return Err(InvalidParameter),
        };
        Self::finish_baked(shape, scale)
    }
    /// Constructs a scaled shape directly from already-baked local geometry and
    /// signed scale without unscaling and re-cooking.
    pub fn from_baked(shape: Shape2d, scale: Vec2) -> Result<Self, PhysicsError> {
        let s = checked_magnitudes(scale)?;
        shape.validate()?;
        match &shape {
            Shape2d::Circle(_) | Shape2d::Capsule(_) if near_equal_scale(s.x, s.y) => {}
            Shape2d::Box(_) => {}
            Shape2d::Polygon(p) if p.radius == 0. || near_equal_scale(s.x, s.y) => {}
            Shape2d::Segment(c) => {
                if (c.b - c.a).length() < MIN_SHAPE_THICKNESS_2D {
                    return Err(DegenerateShape);
                }
            }
            Shape2d::ChainSegment(c) => {
                if (c.b - c.a).length() < MIN_SHAPE_THICKNESS_2D {
                    return Err(DegenerateShape);
                }
            }
            _ => return Err(InvalidParameter),
        }
        Self::finish_baked(shape, scale)
    }
    fn finish_baked(shape: Shape2d, scale: Vec2) -> Result<Self, PhysicsError> {
        let b = shape.compute_aabb(Transform2::default());
        if !b.min.is_finite() || !b.max.is_finite() || !(b.max - b.min).length_squared().is_finite()
        {
            return Err(NonFinite);
        }
        // Solid mass and both tensors must be representable at unit density.
        if !matches!(shape, Shape2d::Segment(_) | Shape2d::ChainSegment(_)) {
            let m = shape.compute_mass_properties(1.);
            if !m.center.is_finite()
                || ![m.mass, m.inv_mass, m.inertia, m.inv_inertia]
                    .iter()
                    .all(|&v| v.is_finite() && v > 0.)
            {
                return Err(NonFinite);
            }
        }
        Ok(Self { shape, scale })
    }
    /// Signed instance scale.
    pub fn scale(&self) -> Vec2 {
        self.scale
    }
    /// Whether handedness changed.
    pub fn is_mirrored(&self) -> bool {
        (self.scale.x < 0.) ^ (self.scale.y < 0.)
    }
    /// Whether both magnitudes agree within squared relative tolerance 1e-8.
    pub fn is_uniform(&self) -> bool {
        let s = self.scale.abs();
        near_equal_scale(s.x, s.y)
    }
    /// Baked local geometry, usable on either side of a query.
    pub fn shape(&self) -> &Shape2d {
        &self.shape
    }
    /// World bounds.
    pub fn world_aabb(&self, tf: Transform2) -> Aabb2 {
        if crate::valid_tf(tf) {
            self.shape.compute_aabb(tf)
        } else {
            Aabb2::EMPTY
        }
    }
    /// Scaled uniform-density mass properties.
    pub fn mass_properties(&self, density: f32) -> MassProperties2d {
        self.shape.compute_mass_properties(density)
    }
    /// Checked solid mass and inverse inertia.
    pub fn try_mass_properties(&self, density: f32) -> Result<MassProperties2d, PhysicsError> {
        self.shape.try_mass_properties(density)
    }
    /// World ray test.
    pub fn raycast(&self, tf: Transform2, ray: Ray2d) -> Option<ShapeRayHit2d> {
        raycast_shape_2d(self.shape(), tf, ray)
    }
    /// Predictive patch from query to this target.
    pub fn collide(
        &self,
        a: &Shape2d,
        ta: Transform2,
        tb: Transform2,
        margin: f32,
        mode: SimdMode,
    ) -> Manifold2d {
        collide_shape_2d(a, ta, self.shape(), tb, margin, mode)
    }
    /// Cast a convex query against this target.
    pub fn cast(
        &self,
        a: &Shape2d,
        ta: Transform2,
        d: Vec2,
        tb: Transform2,
        end: f32,
        mode: SimdMode,
    ) -> Option<ShapeCastHit2d> {
        cast_shape_2d(a, ta, d, self.shape(), tb, end, mode)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_scale_checks_composition_before_baking_geometry() {
        let shape = Shape2d::Circle(Circle2d::try_new(1.).unwrap());
        let inner = ScaledShape2d::try_new(shape, Vec2::splat(0.01)).unwrap();
        let s = Shape2d::Scaled(inner.into());
        assert!(core::ptr::eq(s.baked(), s.primitive()));
        assert!(matches!(s.baked(), Shape2d::Circle(c) if c.radius == 0.01));
        // Baking first would instead fail the minimum radius check.
        assert_eq!(
            ScaledShape2d::try_new(s, Vec2::splat(0.001)),
            Err(InvalidParameter)
        );
        let rect = Shape2d::Box(Box2d::try_new(Vec2::ONE).unwrap());
        let large = ScaledShape2d::from_baked(rect, Vec2::splat(f32::MAX)).unwrap();
        assert_eq!(
            ScaledShape2d::try_new(Shape2d::Scaled(large.into()), Vec2::splat(2.)),
            Err(NonFinite)
        );
    }

    #[test]
    fn signed_compound_scale_in_child_frame() {
        let diagonal = Rot2::from_radians(core::f32::consts::FRAC_PI_4);
        let swap = Rot2::from_radians(core::f32::consts::FRAC_PI_2);
        let s = Vec2::new(-2., 4.);
        assert!(can_scale_be_rotated(Rot2::IDENTITY, s));
        assert_eq!(make_scale_valid(swap, s), s);
        assert!(!can_scale_be_rotated(diagonal, s));
        assert_eq!(make_scale_valid(diagonal, s), Vec2::splat(-3.));
        assert_eq!(make_scale_valid(diagonal, s.abs()), Vec2::splat(3.));
        assert!(can_scale_be_rotated(diagonal, Vec2::new(1., 1.000001)));
        assert!(!can_scale_be_rotated(diagonal, Vec2::new(1., 1.000004)));
        assert_eq!(make_scale_valid(diagonal, Vec2::ZERO), Vec2::splat(1e-6));
        assert!(!can_scale_be_rotated(diagonal, Vec2::splat(f32::NAN)));
        assert_eq!(
            make_scale_valid(diagonal, Vec2::splat(f32::INFINITY)),
            Vec2::ONE
        );
        for scale in [s, s.abs(), Vec2::splat(f32::MAX)] {
            let fixed = make_scale_valid(diagonal, scale);
            assert!(can_scale_be_rotated(diagonal, fixed));
            assert_eq!(make_scale_valid(diagonal, fixed), fixed);
        }
    }
}
