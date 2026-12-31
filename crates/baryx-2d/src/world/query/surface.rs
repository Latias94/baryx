//! Surface-only queries against the inner side of a convex boundary.
use super::*;
use baryx_foundation::simd::SimdMode;
use baryx_geom2d::PointProjection2d;

pub(super) struct Clearance {
    pub(super) gap: f32,
    projection: PointProjection2d,
    witness: Vec2,
}
impl Clearance {
    pub(super) fn write(&self, hit: &mut ShapeCastHit2d, fraction: f32, status: ShapeCastStatus2d) {
        hit.fraction = fraction;
        hit.contact_normal = -self.projection.normal;
        hit.surface_normal = hit.contact_normal;
        hit.witness_query = self.witness;
        hit.witness_target = self.projection.point;
        hit.feature = self.projection.feature_id;
        hit.separation = self.gap;
        hit.status = status;
        hit.back_face = true;
    }
}

// A convex query is contained iff each core vertex has room for its rounding disk.
pub(super) fn clearance(
    a: &Shape2d,
    ta: Transform2,
    b: &Shape2d,
    tb: Transform2,
    mode: SimdMode,
) -> Option<Clearance> {
    if matches!(
        b.primitive(),
        Shape2d::Segment(_) | Shape2d::ChainSegment(_)
    ) {
        return None;
    }
    let mut nearest: Option<Clearance> = None;
    let mut sample = |v: Vec2, r: f32| {
        let center = ta.p + ta.q.rotate(v);
        let p = project_point_2d(b, tb, center, mode);
        let gap = -p.signed_distance() - r;
        if nearest.as_ref().is_none_or(|x| gap < x.gap) {
            nearest = Some(Clearance {
                gap,
                projection: p,
                witness: center + p.normal * r,
            });
        }
    };
    match a.primitive() {
        Shape2d::Circle(c) => sample(c.center, c.radius),
        Shape2d::Box(b) => {
            for &v in b.to_polygon().vertices() {
                sample(v, 0.)
            }
        }
        Shape2d::Polygon(p) => {
            for &v in p.vertices() {
                sample(v, p.radius)
            }
        }
        Shape2d::Capsule(c) => {
            sample(c.a, c.radius);
            sample(c.b, c.radius);
        }
        Shape2d::Segment(c) => {
            sample(c.a, 0.);
            sample(c.b, 0.);
        }
        Shape2d::ChainSegment(c) => {
            sample(c.a, 0.);
            sample(c.b, 0.);
        }
        Shape2d::Scaled(_) => return None,
    }
    nearest.filter(|x| x.gap.is_finite())
}

// Reuse the solid cast's sample and motion metadata. Only an initial containment
// needs a different time of impact. Linear containment is an interval in time.
pub(super) fn adjust_sweep(
    (a, ta): (&ValidatedShape2d, Transform2),
    (b, tb): (&Shape2d, Transform2),
    d: Vec2,
    angle: f32,
    mode: SimdMode,
    hit: &mut ShapeCastHit2d,
) -> bool {
    if hit.fraction != 0. {
        return true;
    }
    let at = |time: f32| {
        let q = if angle == 0. || time == 0. {
            ta.q
        } else {
            (Rot2::from_radians(angle * time) * ta.q).normalize()
        };
        clearance(
            a,
            Transform2 {
                p: ta.p + d * time,
                q,
            },
            b,
            tb,
            mode,
        )
    };
    let Some(mut x) = at(0.) else {
        return true;
    };
    if x.gap < 0. {
        return true;
    }
    if x.gap == 0. {
        let status = if d == Vec2::ZERO && angle == 0. {
            ShapeCastStatus2d::ZeroMotion
        } else if d.dot(x.projection.normal) < 0. {
            ShapeCastStatus2d::Separating
        } else {
            ShapeCastStatus2d::Hit
        };
        x.write(hit, 0., status);
        return true;
    }
    if angle == 0. {
        let Some(mut end) = at(1.) else {
            return false;
        };
        if end.gap > 0. {
            return false;
        }
        // Positive floats sort by their bits. This brackets even tiny impact
        // fractions on long casts in at most 30 probes.
        let (mut lo, mut hi) = (0, 1_f32.to_bits());
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            let Some(sample) = at(f32::from_bits(mid)) else {
                return false;
            };
            if sample.gap > 0. {
                lo = mid;
            } else {
                hi = mid;
                end = sample;
            }
        }
        end.write(hit, f32::from_bits(hi), ShapeCastStatus2d::Hit);
        return true;
    }
    // Rotation can exit and re-enter. Advance by a conservative bound on the
    // speed of every vertex, with the same cap as the solid cast.
    let bounds = baryx_geom2d::compute_validated_aabb_2d(a, ta);
    let speed = d.length() + angle.abs() * bounds.min.abs().max(bounds.max.abs()).length();
    let mut t = 0.;
    for _ in 0..64 {
        if x.gap <= 4.0e-6 {
            x.write(hit, t, ShapeCastStatus2d::Hit);
            return true;
        }
        t += x.gap / speed;
        if t > 1. {
            return false;
        }
        let Some(sample) = at(t) else {
            return false;
        };
        x = sample;
    }
    x.write(hit, t, ShapeCastStatus2d::IterationCap);
    true
}
