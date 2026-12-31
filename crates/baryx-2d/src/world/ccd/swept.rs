//! Support envelopes and penetration limits for constant-twist motion.
use super::*;

// Broadphase still uses the solver frame. Enclose the wide endpoint outwards.
pub(super) fn fixture_bounds<P: WorldPos2>(
    s: &ShapeRecord2d,
    tf: Transform2,
    p: WidePosition2d,
    origin: DVec2,
) -> Aabb2 {
    if !P::DOUBLE {
        return baryx_geom2d::compute_validated_aabb_2d(&s.shape, tf);
    }
    let local = baryx_geom2d::compute_validated_aabb_2d(
        &s.shape,
        Transform2 {
            p: Vec2::ZERO,
            q: tf.q,
        },
    );
    Aabb2::from_f64_offset(local, p.relative(origin.into()))
}

pub(super) fn width(s: &Shape2d) -> f32 {
    match s.primitive() {
        Shape2d::Circle(c) => 2. * c.radius,
        Shape2d::Box(b) => 2. * min_f32(b.half_extents.x, b.half_extents.y),
        Shape2d::Capsule(c) => 2. * c.radius,
        // Zero-thickness surfaces allow half the minimum solid thickness,
        // still capped by a quarter of the actual moving shape's width.
        Shape2d::Segment(_) | Shape2d::ChainSegment(_) => 2. * MIN_SHAPE_THICKNESS_2D,
        Shape2d::Polygon(p) => {
            // A minimum-width supporting strip is parallel to a hull edge.
            // Project relative to that edge to avoid cancellation on offset fixtures.
            let mut width = f32::INFINITY;
            for (&point, &normal) in p.vertices().iter().zip(p.normals()) {
                let depth = p
                    .vertices()
                    .iter()
                    .map(|&v| (point - v).dot(normal))
                    .fold(0., max_f32);
                width = min_f32(width, depth);
            }
            width + 2. * p.radius
        }
        Shape2d::Scaled(_) => MIN_SHAPE_THICKNESS_2D, // primitive() unwraps baked assets.
    }
}

pub(super) fn penetration_budget(a: &Shape2d, b: &Shape2d, slop: f32) -> f32 {
    min_f32(slop, 0.25 * min_f32(width(a), width(b)))
}

/// Core penetration allowance for an already-overlapping (`InitialOverlap`)
/// non-bullet body against a static or kinematic surface.
///
/// Mirrors Box2D v3's `0.5 * minExtent` (`= 0.25 * min_width`) core-cast
/// invariant: normal settling/rolling compression solved by discrete TGS Soft
/// is never falsely clamped, while thin walls and core-crossing impacts remain
/// bounded against tunneling. Subtracting any existing penetration keeps the
/// total overlap within the core cap (floored at `slop_budget`).
pub(super) fn initial_overlap_budget(
    a: &Shape2d,
    b: &Shape2d,
    slop_budget: f32,
    existing_penetration: f32,
) -> f32 {
    let core_cap = 0.25 * min_f32(width(a), width(b));
    max_f32(slop_budget, core_cap - max_f32(0.0, existing_penetration))
}

// A separating witness can switch corners during a rotation. Track the
// support envelope in the original contact normal throughout the sweep.
#[derive(Clone, Copy)]
pub(super) struct Support<'a> {
    pub(super) shape: &'a Shape2d,
    pub(super) offset: Vec2,
    pub(super) rotation: Rot2,
    pub(super) angle: f32,
}
impl Support<'_> {
    fn local_support(&self, d: Vec2) -> Vec2 {
        match self.shape.primitive() {
            Shape2d::Circle(c) => c.center,
            Shape2d::Box(b) => Vec2::new(
                if d.x >= 0. {
                    b.half_extents.x
                } else {
                    -b.half_extents.x
                },
                if d.y >= 0. {
                    b.half_extents.y
                } else {
                    -b.half_extents.y
                },
            ),
            Shape2d::Capsule(c) => {
                if d.dot(c.a) >= d.dot(c.b) {
                    c.a
                } else {
                    c.b
                }
            }
            Shape2d::Segment(s) => {
                if d.dot(s.a) >= d.dot(s.b) {
                    s.a
                } else {
                    s.b
                }
            }
            Shape2d::ChainSegment(s) => {
                if d.dot(s.a) >= d.dot(s.b) {
                    s.a
                } else {
                    s.b
                }
            }
            Shape2d::Polygon(p) => {
                let mut best = p.vertices()[0];
                let mut best_d = d.dot(best);
                for &v in &p.vertices()[1..] {
                    let dv = d.dot(v);
                    if dv > best_d {
                        best_d = dv;
                        best = v;
                    }
                }
                best
            }
            Shape2d::Scaled(s) => Self {
                shape: s.shape(),
                ..*self
            }
            .local_support(d),
        }
    }
    fn height(&self, n: Vec2, t: f32) -> f32 {
        let q = Rot2::from_radians(self.angle * t) * self.rotation;
        let d = q.inv_rotate(n);
        // Round radii cancel in the difference of two support heights.
        d.dot(self.offset + self.local_support(d))
    }
    pub(super) fn support_arm(&self, n: Vec2, t: f32) -> Vec2 {
        let q = Rot2::from_radians(self.angle * t) * self.rotation;
        let d = q.inv_rotate(n);
        q.rotate(self.offset + self.local_support(d))
    }
    fn curvature(&self) -> f32 {
        if self.angle == 0. {
            return 0.;
        }
        let bounds = baryx_geom2d::compute_validated_aabb_2d(
            self.shape,
            Transform2 {
                p: self.offset,
                q: Rot2::IDENTITY,
            },
        );
        self.angle * self.angle * radius(bounds, Vec2::ZERO)
    }
}
pub(super) fn fraction_plus_slop(
    hit: &ShapeCastHit2d,
    relative: Vec2,
    (arm, angle): (Vec2, f32),
    (target_arm, target_angle): (Vec2, f32),
    plane_query: Option<Support<'_>>,
    budget: f32,
) -> f32 {
    let rest = 1. - hit.fraction;
    let n = hit.contact_normal;
    // Fixed orientations make both support heights and both levers constant.
    // Preserve the endpoint evaluation and interpolation order of first_crossing.
    if angle == 0. && target_angle == 0. {
        let closing = -n.dot(relative * rest);
        return if closing > budget {
            hit.fraction + rest * (budget / closing)
        } else {
            1.
        };
    }
    if let Some(a) = plane_query {
        let ha = a.height(-n, hit.fraction);
        let intrusion = |u: f32| {
            let t = u * rest;
            let at = hit.fraction + t;
            let dt = Rot2::from_radians(target_angle * t).rotate(target_arm) - target_arm;
            -n.dot(relative * t - dt) + (a.height(-n, at) - ha)
        };
        // Each vertex arc lies below its chord plus this error. Taking the
        // maximum over vertices preserves that upper bound across switches.
        let error = (a.curvature() + target_angle * target_angle * target_arm.length())
            * rest
            * rest
            * 0.125;
        first_crossing(&intrusion, budget, (0., 0.), (1., intrusion(1.)), error, 16)
            .map_or(1., |u| hit.fraction + rest * u)
    } else {
        let intrusion = |u: f32| {
            let t = u * rest;
            let dr = Rot2::from_radians(angle * t).rotate(arm) - arm;
            let dt = Rot2::from_radians(target_angle * t).rotate(target_arm) - target_arm;
            -n.dot(relative * t + dr - dt)
        };
        let error = (angle * angle * arm.length()
            + target_angle * target_angle * target_arm.length())
            * rest
            * rest
            * 0.125;
        first_crossing(&intrusion, budget, (0., 0.), (1., intrusion(1.)), error, 16)
            .map_or(1., |u| hit.fraction + rest * u)
    }
}

// First crossing of a normal displacement budget on one constant-twist arc.
// Linear motion gives Jolt's budget / closing_distance exactly. For rotation,
// the chord error is bounded by max |d''| / 8. Split only ambiguous arcs,
// left first, so an excursion that returns before the endpoint still blocks.
fn first_crossing(
    at: &impl Fn(f32) -> f32,
    budget: f32,
    lo: (f32, f32),
    hi: (f32, f32),
    error: f32,
    depth: u32,
) -> Option<f32> {
    if max_f32(lo.1, hi.1) + error <= budget {
        return None;
    }
    if error == 0. {
        return Some(lo.0 + (hi.0 - lo.0) * ((budget - lo.1) / (hi.1 - lo.1)));
    }
    if depth == 0 {
        return Some(lo.0);
    }
    let t = (lo.0 + hi.0) * 0.5;
    let mid = (t, at(t));
    first_crossing(at, budget, lo, mid, error * 0.25, depth - 1)
        .or_else(|| first_crossing(at, budget, mid, hi, error * 0.25, depth - 1))
}

#[test]
fn polygon_budget_uses_minimum_support_width_and_skin() {
    let polygon = |radius| {
        Shape2d::Polygon(
            baryx_geom2d::ConvexPolygon2d::try_from_points(
                &[Vec2::new(4., 2.), Vec2::new(7., 2.), Vec2::new(4., 6.)],
                radius,
            )
            .unwrap(),
        )
    };
    for r in [0., 0.1] {
        let p = polygon(r);
        // Altitude to the hypotenuse of a 3-4-5 triangle.
        assert!(abs_f32(penetration_budget(&p, &p, 1.) - (2.4 + 2. * r) * 0.25) < 1e-6);
        assert_eq!(penetration_budget(&p, &p, 0.005), 0.005);
    }
}
