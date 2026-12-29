use super::*;
use baryx_foundation::math::{Aabb2, sqrt_f64};

/// Linear capsule cast in a frame centered on the initial query position.
/// When the segment is parallel to the motion, the first contact is on the
/// leading cap of the capsule against the radius-expanded target rectangle.
#[derive(Clone, Copy, Debug)]
pub struct LinearRoundedBoxSweep2d {
    lead: DVec2,
    rotation_error: f64,
    endpoint: u8,
    radius: f32,
    motion: Vec2,
    vertical: bool,
    outward: Vec2,
    bounds: Aabb2,
}
impl LinearRoundedBoxSweep2d {
    /// Prepare an axis-aligned linear cast. Other casts use conservative advancement.
    #[inline]
    pub fn new(shape: &Shape2d, q: Rot2, d: Vec2) -> Option<Self> {
        let Shape2d::Capsule(cap) = shape.primitive() else {
            return None;
        };
        if !valid_tf(Transform2 { p: Vec2::ZERO, q })
            || !d.is_finite()
            || cap.validate().is_err()
            || (d.x == 0.) == (d.y == 0.)
        {
            return None;
        }
        let vertical = d.x == 0.;
        let axis = if vertical { Vec2::Y } else { Vec2::X };
        let outward = if d.dot(axis) < 0. { axis } else { -axis };
        // A rounded endpoint can shift a grazing corner across the entire
        // contact interval. Widen before multiplying, including for the axis test.
        let rotate = |p: Vec2| {
            let p = wide(p);
            let (c, s) = (f64::from(q.cos), f64::from(q.sin));
            DVec2::new(c * p.x - s * p.y, s * p.x + c * p.y)
        };
        let (a, b) = (rotate(cap.a), rotate(cap.b));
        if !a.is_finite()
            || !b.is_finite()
            || (if vertical { a.x != b.x } else { a.y != b.y })
            || (a - b).length_squared() <= 1.0e-10
        {
            return None;
        }
        let (lead, endpoint) = if a.dot(wide(outward)) < b.dot(wide(outward)) {
            (a, 0)
        } else {
            (b, 1)
        };
        let scale = cap.a.abs().max(cap.b.abs());
        let rotation_error = 4. * f64::EPSILON * (f64::from(scale.x) + f64::from(scale.y));
        let r = f64::from(cap.radius) + rotation_error;
        let bounds = crate::precision::outward(a.min(b), a.max(b), r, r);
        if !bounds.min.is_finite() || !bounds.max.is_finite() {
            return None;
        }
        Some(Self {
            lead,
            rotation_error,
            endpoint,
            radius: cap.radius,
            motion: d,
            vertical,
            outward,
            bounds,
        })
    }
    /// Local bounds at fraction zero, before broadphase rounding padding.
    pub fn bounds(&self) -> Aabb2 {
        self.bounds
    }

    /// Outer None requests the general cast (initial contact, grazing, or
    /// uncertain feature). Inner None denotes a certified miss.
    #[inline]
    pub fn cast_box(&self, rect: crate::Box2d, offset: DVec2) -> Option<Option<ShapeCastHit2d>> {
        self.cast_relative(rect, offset, Vec2::ZERO, 1.)
    }

    pub(super) fn cast_relative(
        &self,
        rect: crate::Box2d,
        offset: DVec2,
        origin: Vec2,
        end: f32,
    ) -> Option<Option<ShapeCastHit2d>> {
        const EPS: f32 = 4.0e-6;
        let h = rect.half_extents;
        let n = self.outward;
        let (speed, center, extent, side, width, sign, face) = if self.vertical {
            (
                self.motion.y.abs(),
                offset.y,
                h.y,
                self.lead.x - offset.x,
                h.x,
                n.y,
                if n.y > 0. { 2 } else { 0 },
            )
        } else {
            (
                self.motion.x.abs(),
                offset.x,
                h.x,
                self.lead.y - offset.y,
                h.y,
                n.x,
                if n.x > 0. { 1 } else { 3 },
            )
        };
        let r = f64::from(self.radius);
        let lateral = side.abs() - f64::from(width);
        let pad = self.rotation_error
            + f64::from(EPS)
            + f64::from(f32::EPSILON)
                * (center.abs() + side.abs() + f64::from(width) + f64::from(extent) + r);
        if !offset.is_finite() || !h.is_finite() || h.x <= 0. || h.y <= 0. {
            return None;
        }
        if lateral > r + pad {
            return Some(None);
        }
        if lateral.abs() <= pad || lateral >= r - pad {
            return None;
        }
        let reach = if lateral < 0. {
            r
        } else {
            sqrt_f64(max_f64(0., r * r - lateral * lateral))
        };
        let gap = self.lead.dot(wide(n)) - f64::from(extent) - center * f64::from(sign) - reach;
        if gap <= pad {
            return None;
        }
        let travel = f64::from(speed) * f64::from(end);
        if gap > travel {
            return (gap > travel + pad).then_some(None);
        }
        let t = (gap / f64::from(speed)).next_down();
        let shift = wide(self.motion) * t;
        let target = offset - shift;
        // Construct the same local anchor pair as the polygon/capsule
        // manifold. The lower numbered adjacent edge owns a corner tie.
        let (normal, feature, separation, anchor) = if lateral < 0. {
            let sep = ((self.lead - target).dot(wide(n)) - f64::from(extent) - r) as f32;
            (
                n,
                FeatureId::new(face, self.endpoint, true),
                sep,
                self.lead - wide(n) * (f64::from(sep) + r) - target,
            )
        } else {
            let side_sign = if side < 0. { -1. } else { 1. };
            let corner = if self.vertical {
                Vec2::new(side_sign * h.x, sign * h.y)
            } else {
                Vec2::new(sign * h.x, side_sign * h.y)
            };
            let edge = if corner.y < 0. {
                0
            } else if corner.x > 0. {
                1
            } else {
                2
            };
            let diff = narrow(self.lead - target - wide(corner));
            let distance = diff.length();
            if distance <= EPS {
                return None;
            }
            (
                diff * (1. / distance),
                FeatureId::new(edge, 2, true),
                distance - self.radius,
                wide(corner),
            )
        };
        if !separation.is_finite() || separation.abs() > EPS {
            return None;
        }
        let translate = |p: DVec2| narrow(wide(origin) + shift + p);
        let witness_query = translate(self.lead - wide(normal) * r);
        let witness_target = translate(target + anchor);
        if !witness_query.is_finite() || !witness_target.is_finite() {
            return None;
        }
        let normal = normal.flush_subnormal();
        Some(Some(ShapeCastHit2d {
            fraction: flush_subnormal_f32(narrow_down_f32(t)),
            witness_query,
            witness_target,
            contact_normal: normal,
            surface_normal: normal,
            separation: flush_subnormal_f32(separation),
            translation: Some(self.motion),
            target_id: 0,
            subshape: 0,
            feature,
            status: ShapeCastStatus2d::Hit,
            back_face: false,
        }))
    }
}
