//! Deterministic 2D narrowphase contact manifolds, Sutherland-Hodgman clipping, persistent
//! `FeatureId` matching, and ghost-vertex `ChainSegment2d` filtering (ADR-0006).

use baryx_foundation::math::{Transform2, Vec2};

use crate::shape::Shape2d;

mod chain;
mod polygon;
mod primitives;
#[cfg(test)]
mod tests;

use chain::{collide_chain_capsule, collide_chain_circle, collide_chain_polygon};
use polygon::{
    collide_polygon_capsule, collide_polygon_circle, collide_polygons, collide_segment_polygon,
};
use primitives::{
    collide_capsule_circle, collide_capsules, collide_circles, collide_segment_capsule,
    collide_segment_circle,
};

/// Persistent topological feature key matching contact points across frames for warm starting.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct FeatureId(pub u16);

impl FeatureId {
    /// Non-topological constant feature key used by rotationally symmetric primitives
    /// (such as circle-circle contacts) that require anchor-proximity validation on warm start.
    pub const CONSTANT: Self = Self::new(0x7F, 0xFF, false);

    /// Encodes `(idx_a, idx_b, flip)` into a canonical 16-bit feature key.
    #[inline(always)]
    pub const fn new(idx_a: u8, idx_b: u8, flip: bool) -> Self {
        let f = if flip { 0x8000u16 } else { 0u16 };
        Self(f | (((idx_a & 0x7F) as u16) << 8) | (idx_b as u16))
    }

    /// Returns `true` for non-topological constant feature IDs (regardless of flip bit).
    #[inline(always)]
    pub const fn is_constant(self) -> bool {
        (self.0 & 0x7FFF) == (Self::CONSTANT.0 & 0x7FFF)
    }
}

/// Single 2D contact point inside a [`Manifold2d`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ManifoldPoint2d {
    /// Contact point in body A's local frame (relative to `tf_a.p`).
    pub local_anchor_a: Vec2,
    /// Contact point in body B's local frame (relative to `tf_b.p`).
    pub local_anchor_b: Vec2,
    /// Contact point in world coordinates (midpoint of surface anchors).
    pub point: Vec2,
    /// Signed separation along [`Manifold2d::normal`] (`< 0` penetration, `> 0` speculative gap).
    pub separation: f32,
    /// Cached normal impulse for warm starting.
    pub normal_impulse: f32,
    /// Cached tangent impulse for warm starting.
    pub tangent_impulse: f32,
    /// Persistent topological feature ID.
    pub feature_id: FeatureId,
}

/// 2D contact manifold containing `0..=2` points with unit normal pointing from shape A toward B.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Manifold2d {
    /// Unit contact normal pointing from shape A toward shape B.
    pub normal: Vec2,
    /// Number of valid points (`0`, `1`, or `2`).
    pub point_count: u8,
    /// Contact point slots.
    pub points: [ManifoldPoint2d; 2],
    /// Cached rolling resistance impulse.
    pub rolling_impulse: f32,
}

impl Manifold2d {
    /// Active contact point slice (clamped to `2` so mutated counts never panic).
    #[inline(always)]
    pub fn points(&self) -> &[ManifoldPoint2d] {
        let n = (self.point_count as usize).min(2);
        &self.points[..n]
    }

    /// Mutable active contact point slice (clamped to `2` so mutated counts never panic).
    #[inline(always)]
    pub fn points_mut(&mut self) -> &mut [ManifoldPoint2d] {
        let n = (self.point_count as usize).min(2);
        &mut self.points[..n]
    }

    /// Transfers cached warm-start impulses from `prev` onto matching [`FeatureId`] points.
    ///
    /// Rejects stale caches when the contact normal rotated past `~25°` (`dot < 0.9`), and
    /// enforces a `20 mm` local-anchor proximity guard for non-topological constant feature IDs.
    pub fn match_warm_start(&mut self, prev: &Self) {
        self.match_warm_start_with_anchor_tol(prev, 0.02);
    }

    /// Transfers cached warm-start impulses from `prev` onto matching [`FeatureId`] points,
    /// guarding non-topological constant feature IDs by `max_anchor_dist` (meters).
    pub fn match_warm_start_with_anchor_tol(&mut self, prev: &Self, max_anchor_dist: f32) {
        let max_anchor_dist_sq = max_anchor_dist * max_anchor_dist;
        if self.point_count == 0 || prev.point_count == 0 || self.normal.dot(prev.normal) < 0.9 {
            self.rolling_impulse = 0.0;
            for pt in self.points_mut() {
                pt.normal_impulse = 0.0;
                pt.tangent_impulse = 0.0;
            }
            return;
        }
        self.rolling_impulse = prev.rolling_impulse;
        for pt in self.points_mut() {
            pt.normal_impulse = 0.0;
            pt.tangent_impulse = 0.0;
            let constant = pt.feature_id.is_constant();
            for old in prev.points() {
                if pt.feature_id == old.feature_id {
                    if constant
                        && ((pt.local_anchor_a - old.local_anchor_a).length_squared()
                            > max_anchor_dist_sq
                            || (pt.local_anchor_b - old.local_anchor_b).length_squared()
                                > max_anchor_dist_sq)
                    {
                        continue;
                    }
                    pt.normal_impulse = old.normal_impulse;
                    pt.tangent_impulse = old.tangent_impulse;
                    break;
                }
            }
        }
    }

    /// Swaps shape A and shape B conventions on a generated manifold.
    #[inline]
    pub fn flip(mut self) -> Self {
        self.normal = -self.normal;
        self.rolling_impulse = -self.rolling_impulse;
        for pt in self.points_mut() {
            core::mem::swap(&mut pt.local_anchor_a, &mut pt.local_anchor_b);
            pt.feature_id = FeatureId(pt.feature_id.0 ^ 0x8000);
        }
        self
    }
}

/// Computes a deterministic 2D contact manifold between `shape_a` and `shape_b`, retaining points
/// within `separation <= speculative_distance`.
///
/// Rebases coordinates relative to `tf_a.p` before narrowphase SAT and clipping so large-coordinate
/// worlds preserve full `f32` precision. Two-sided segment pairs report only a zero-depth
/// intersection witness, regardless of speculative distance. For collinear
/// overlap, the first shared endpoint in A-start, A-end, B-start, B-end order wins.
pub fn collide_shapes_2d(
    shape_a: &Shape2d,
    tf_a: Transform2,
    shape_b: &Shape2d,
    tf_b: Transform2,
    speculative_distance: f32,
) -> Manifold2d {
    if shape_a.validate().is_err() || shape_b.validate().is_err() {
        return Manifold2d::default();
    }
    collide_validated_shapes_2d(shape_a, tf_a, shape_b, tf_b, speculative_distance)
}

#[doc(hidden)]
pub use polygon::{PreparedPolygon2d, prepare_polygon_2d};

/// Internal boundary for immutable, already validated world fixtures.
#[doc(hidden)]
pub fn collide_validated_shapes_2d(
    shape_a: &Shape2d,
    tf_a: Transform2,
    shape_b: &Shape2d,
    tf_b: Transform2,
    speculative_distance: f32,
) -> Manifold2d {
    collide_prepared_shapes_2d(
        shape_a,
        tf_a,
        shape_b,
        tf_b,
        speculative_distance,
        [None, None],
    )
}

/// Each supplied rotation cache must correspond to the same shape and pose.
#[doc(hidden)]
pub fn collide_prepared_shapes_2d(
    shape_a: &Shape2d,
    tf_a: Transform2,
    shape_b: &Shape2d,
    tf_b: Transform2,
    speculative_distance: f32,
    prepared: [Option<&PreparedPolygon2d>; 2],
) -> Manifold2d {
    if !crate::valid_tf(tf_a)
        || !crate::valid_tf(tf_b)
        || !speculative_distance.is_finite()
        || speculative_distance < 0.
    {
        return Manifold2d::default();
    }
    let (shape_a, shape_b) = (shape_a.primitive(), shape_b.primitive());
    if !crate::valid_core_count(shape_a) || !crate::valid_core_count(shape_b) {
        return Manifold2d::default();
    }
    if let (Shape2d::Segment(a), Shape2d::Segment(b)) = (shape_a, shape_b) {
        return segment_intersection(*a, tf_a, *b, tf_b);
    }
    let origin = tf_a.p;
    let (tf_a, tf_b) = if origin != Vec2::ZERO {
        let offset = tf_b.p - origin;
        if !offset.is_finite() {
            return Manifold2d::default();
        }
        (
            Transform2 {
                p: Vec2::ZERO,
                q: tf_a.q,
            },
            Transform2 {
                p: offset,
                q: tf_b.q,
            },
        )
    } else {
        (tf_a, tf_b)
    };
    let mut m = match (shape_a, shape_b) {
        (Shape2d::Circle(a), Shape2d::Circle(b)) => {
            collide_circles(*a, tf_a, *b, tf_b, speculative_distance)
        }
        (Shape2d::Circle(a), Shape2d::Box(b)) => {
            collide_polygon_circle(&b.to_polygon(), tf_b, *a, tf_a, speculative_distance).flip()
        }
        (Shape2d::Box(a), Shape2d::Circle(b)) => {
            collide_polygon_circle(&a.to_polygon(), tf_a, *b, tf_b, speculative_distance)
        }
        (Shape2d::Circle(a), Shape2d::Polygon(b)) => {
            collide_polygon_circle(b, tf_b, *a, tf_a, speculative_distance).flip()
        }
        (Shape2d::Polygon(a), Shape2d::Circle(b)) => {
            collide_polygon_circle(a, tf_a, *b, tf_b, speculative_distance)
        }
        (Shape2d::Box(a), Shape2d::Box(b)) => collide_polygons(
            &a.to_polygon(),
            tf_a,
            &b.to_polygon(),
            tf_b,
            speculative_distance,
            prepared,
        ),
        (Shape2d::Box(a), Shape2d::Polygon(b)) => collide_polygons(
            &a.to_polygon(),
            tf_a,
            b,
            tf_b,
            speculative_distance,
            prepared,
        ),
        (Shape2d::Polygon(a), Shape2d::Box(b)) => collide_polygons(
            a,
            tf_a,
            &b.to_polygon(),
            tf_b,
            speculative_distance,
            prepared,
        ),
        (Shape2d::Polygon(a), Shape2d::Polygon(b)) => {
            collide_polygons(a, tf_a, b, tf_b, speculative_distance, prepared)
        }
        (Shape2d::Capsule(a), Shape2d::Circle(b)) => {
            collide_capsule_circle(*a, tf_a, *b, tf_b, speculative_distance)
        }
        (Shape2d::Circle(a), Shape2d::Capsule(b)) => {
            collide_capsule_circle(*b, tf_b, *a, tf_a, speculative_distance).flip()
        }
        (Shape2d::Capsule(a), Shape2d::Capsule(b)) => {
            collide_capsules(*a, tf_a, *b, tf_b, speculative_distance)
        }
        (Shape2d::Polygon(a), Shape2d::Capsule(b)) => {
            collide_polygon_capsule(a, tf_a, *b, tf_b, speculative_distance)
        }
        (Shape2d::Capsule(a), Shape2d::Polygon(b)) => {
            collide_polygon_capsule(b, tf_b, *a, tf_a, speculative_distance).flip()
        }
        (Shape2d::Box(a), Shape2d::Capsule(b)) => {
            collide_polygon_capsule(&a.to_polygon(), tf_a, *b, tf_b, speculative_distance)
        }
        (Shape2d::Capsule(a), Shape2d::Box(b)) => {
            collide_polygon_capsule(&b.to_polygon(), tf_b, *a, tf_a, speculative_distance).flip()
        }
        (Shape2d::Segment(a), Shape2d::Circle(b)) => {
            collide_segment_circle(*a, tf_a, *b, tf_b, speculative_distance)
        }
        (Shape2d::Circle(a), Shape2d::Segment(b)) => {
            collide_segment_circle(*b, tf_b, *a, tf_a, speculative_distance).flip()
        }
        (Shape2d::Segment(a), Shape2d::Capsule(b)) => {
            collide_segment_capsule(*a, tf_a, *b, tf_b, speculative_distance)
        }
        (Shape2d::Capsule(a), Shape2d::Segment(b)) => {
            collide_segment_capsule(*b, tf_b, *a, tf_a, speculative_distance).flip()
        }
        (Shape2d::Segment(a), Shape2d::Box(b)) => {
            collide_segment_polygon(*a, tf_a, &b.to_polygon(), tf_b, speculative_distance)
        }
        (Shape2d::Box(a), Shape2d::Segment(b)) => {
            collide_segment_polygon(*b, tf_b, &a.to_polygon(), tf_a, speculative_distance).flip()
        }
        (Shape2d::Segment(a), Shape2d::Polygon(b)) => {
            collide_segment_polygon(*a, tf_a, b, tf_b, speculative_distance)
        }
        (Shape2d::Polygon(a), Shape2d::Segment(b)) => {
            collide_segment_polygon(*b, tf_b, a, tf_a, speculative_distance).flip()
        }
        (Shape2d::ChainSegment(a), Shape2d::Circle(b)) => {
            collide_chain_circle(*a, tf_a, *b, tf_b, speculative_distance)
        }
        (Shape2d::Circle(a), Shape2d::ChainSegment(b)) => {
            collide_chain_circle(*b, tf_b, *a, tf_a, speculative_distance).flip()
        }
        (Shape2d::ChainSegment(a), Shape2d::Capsule(b)) => {
            collide_chain_capsule(*a, tf_a, *b, tf_b, speculative_distance)
        }
        (Shape2d::Capsule(a), Shape2d::ChainSegment(b)) => {
            collide_chain_capsule(*b, tf_b, *a, tf_a, speculative_distance).flip()
        }
        (Shape2d::ChainSegment(a), Shape2d::Box(b)) => {
            collide_chain_polygon(*a, tf_a, &b.to_polygon(), tf_b, speculative_distance)
        }
        (Shape2d::Box(a), Shape2d::ChainSegment(b)) => {
            collide_chain_polygon(*b, tf_b, &a.to_polygon(), tf_a, speculative_distance).flip()
        }
        (Shape2d::ChainSegment(a), Shape2d::Polygon(b)) => {
            collide_chain_polygon(*a, tf_a, b, tf_b, speculative_distance)
        }
        (Shape2d::Polygon(a), Shape2d::ChainSegment(b)) => {
            collide_chain_polygon(*b, tf_b, a, tf_a, speculative_distance).flip()
        }
        // Chain surfaces do not form contacts with other surfaces.
        _ => Manifold2d::default(),
    };
    for pt in m.points_mut() {
        pt.point = (pt.point + origin).flush_subnormal();
    }
    m
}

// Zero-thickness query pairs have an intersection witness but no penetration depth.
fn segment_intersection(
    a: crate::Segment2d,
    ta: Transform2,
    b: crate::Segment2d,
    tb: Transform2,
) -> Manifold2d {
    use crate::precision::{narrow, wide};
    let x = wide(ta.q.rotate(a.a));
    let offset = wide(tb.p) - wide(ta.p);
    let y = wide(tb.q.rotate(b.a));
    let z = wide(tb.q.rotate(b.b));
    let pair = crate::distance::closest_points_segments_2d(
        x,
        wide(ta.q.rotate(a.b)),
        offset + y,
        offset + z,
    );
    if pair.a != pair.b {
        return Manifold2d::default();
    }
    let p = pair.a;
    let v = narrow(z - y);
    let mut m = Manifold2d {
        normal: Vec2::new(v.y, -v.x).normalize_or_zero(),
        point_count: 1,
        ..Default::default()
    };
    m.points[0].local_anchor_a = ta.q.inv_rotate(narrow(p));
    m.points[0].local_anchor_b = tb.q.inv_rotate(narrow(p - offset));
    m.points[0].point = narrow(wide(ta.p) + p);
    m
}

#[inline]
fn world_to_local(tf: Transform2, world_pt: Vec2) -> Vec2 {
    tf.q.inv_rotate(world_pt - tf.p)
}

#[inline]
fn local_to_world(tf: Transform2, local_pt: Vec2) -> Vec2 {
    tf.p + tf.q.rotate(local_pt)
}

#[inline]
fn make_point(
    tf_a: Transform2,
    tf_b: Transform2,
    world_a: Vec2,
    world_b: Vec2,
    separation: f32,
    feature_id: FeatureId,
) -> ManifoldPoint2d {
    ManifoldPoint2d {
        local_anchor_a: world_to_local(tf_a, world_a),
        local_anchor_b: world_to_local(tf_b, world_b),
        point: (world_a + world_b) * 0.5,
        separation,
        normal_impulse: 0.0,
        tangent_impulse: 0.0,
        feature_id,
    }
}
