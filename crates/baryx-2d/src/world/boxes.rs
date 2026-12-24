//! Four-face SAT specialization for unrounded boxes. Keep face order,
//! hysteresis, clipping order and feature IDs identical to polygon contacts.
use super::*;
use baryx_geom2d::{FeatureId, Manifold2d, ManifoldPoint2d};

struct Rect {
    tf: Transform2,
    half: Vec2,
    corners: [Vec2; 4],
    normals: [Vec2; 4],
}
impl Rect {
    #[inline(always)]
    fn new(tf: Transform2, half: Vec2) -> Self {
        let x = tf.q.rotate(Vec2::X);
        let y = tf.q.rotate(Vec2::Y);
        let r = tf.q.rotate(half);
        let l = tf.q.rotate(Vec2::new(-half.x, half.y));
        Self {
            tf,
            half,
            corners: [tf.p - r, tf.p - l, tf.p + r, tf.p + l],
            normals: [-y, x, y, -x],
        }
    }
    #[inline(always)]
    fn support(&self, n: Vec2) -> Vec2 {
        // Comparing rounded projections preserves first-vertex ties even for
        // nearly parallel normals and high aspect ratios.
        let d = self.tf.q.inv_rotate(n);
        let x = d.x * self.half.x;
        let y = d.y * self.half.y;
        let p = x + y;
        let q = x - y;
        let i = if q < -p { 1 } else { 0 };
        let j = if -q < p { 3 } else { 2 };
        self.corners[if min_f32(p, -q) < min_f32(-p, q) {
            j
        } else {
            i
        }]
    }
    #[inline(always)]
    fn face(&self, other: &Rect) -> (usize, f32) {
        let mut face = 0;
        let mut best = f32::NEG_INFINITY;
        for i in 0..4 {
            let n = self.normals[i];
            let gap = n.dot(other.support(n) - self.corners[i]);
            if gap > best {
                face = i;
                best = gap;
            }
        }
        (face, best)
    }
}

#[inline(always)]
fn clip(edge: &mut [(Vec2, usize); 2], n: Vec2, limit: f32) -> bool {
    let a = n.dot(edge[0].0) - limit;
    let b = n.dot(edge[1].0) - limit;
    if a <= 0. && b <= 0. {
        return true;
    }
    if a * b >= 0. {
        return false;
    }
    let t = if abs_f32(a - b) > 1.0e-20 {
        baryx_foundation::math::clamp_f32(a / (a - b), 0., 1.)
    } else {
        0.5
    };
    let hit = edge[0].0 + (edge[1].0 - edge[0].0) * t;
    if a > 0. {
        edge.swap(0, 1);
    }
    edge[1].0 = hit;
    true
}

#[inline]
pub(super) fn collide(
    a: &Shape2d,
    ta: Transform2,
    b: &Shape2d,
    tb: Transform2,
    margin: f32,
) -> Manifold2d {
    let generic = || collide_shapes_2d(a, ta, b, tb, margin);
    let (Shape2d::Box(ba), Shape2d::Box(bb)) = (a, b) else {
        return generic();
    };
    let ra = Rect::new(ta, ba.half_extents);
    let rb = Rect::new(tb, bb.half_extents);
    let (ia, da) = ra.face(&rb);
    if da > margin {
        return Manifold2d::default();
    }
    let (ib, db) = rb.face(&ra);
    if db > margin {
        return Manifold2d::default();
    }
    let flip = db > 0.98 * da + 0.001;
    let (reference, incident, i) = if flip { (&rb, &ra, ib) } else { (&ra, &rb, ia) };
    let n = reference.normals[i];
    let mut j = 0;
    let mut dot = f32::INFINITY;
    for (k, &axis) in incident.normals.iter().enumerate() {
        let d = n.dot(axis);
        if d < dot {
            dot = d;
            j = k;
        }
    }
    let k = (j + 1) & 3;
    let mut edge = [(incident.corners[j], j), (incident.corners[k], k)];
    let start = reference.corners[i];
    let end = reference.corners[(i + 1) & 3];
    let tangent = (end - start).normalize_or_zero();
    // Leave single-vertex and degenerate side clips to the generic path.
    if !clip(&mut edge, -tangent, -tangent.dot(start))
        || !clip(&mut edge, tangent, tangent.dot(end))
    {
        return generic();
    }
    let mut m = Manifold2d::default();
    let plane = n.dot(start);
    for (p, id) in edge {
        let separation = n.dot(p) - plane;
        if separation <= margin {
            let projected = p - n * separation;
            m.points[m.point_count as usize] = ManifoldPoint2d {
                local_anchor_a: reference.tf.q.inv_rotate(projected - reference.tf.p),
                local_anchor_b: incident.tf.q.inv_rotate(p - incident.tf.p),
                point: (projected + p) * 0.5,
                separation,
                feature_id: FeatureId::new(i as u8, id as u8, false),
                ..Default::default()
            };
            m.point_count += 1;
        }
    }
    if m.point_count != 0 {
        m.normal = n;
        if flip {
            return m.flip();
        }
    }
    m
}
