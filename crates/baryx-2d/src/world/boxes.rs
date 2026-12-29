//! Four-face SAT specialization for unrounded boxes. Keep face order,
//! hysteresis, clipping order and feature IDs identical to polygon contacts.
use super::*;
use baryx_geom2d::{FeatureId, Manifold2d, ManifoldPoint2d};

/// Pure geometry only. Anchors, hooks and impulses are applied to a copy.
#[derive(Clone, Copy, Debug)]
pub(super) struct Memo {
    key: [[u32; 6]; 2],
    limit: u32,
    patch: Manifold2d,
}

pub(super) fn cached(
    slot: &mut Option<Memo>,
    a: &Shape2d,
    ta: Transform2,
    b: &Shape2d,
    tb: Transform2,
    limit: f32,
) -> Manifold2d {
    let (Shape2d::Box(left), Shape2d::Box(right)) = (a, b) else {
        return collide_shapes_2d(a, ta, b, tb, limit);
    };
    let bits = |half: Vec2, t: Transform2| {
        [half.x, half.y, t.p.x, t.p.y, t.q.cos, t.q.sin].map(f32::to_bits)
    };
    let key = [bits(left.half_extents, ta), bits(right.half_extents, tb)];
    if let Some(saved) = slot
        && saved.key == key
        && saved.limit == limit.to_bits()
    {
        return saved.patch;
    }
    let patch = collide(a, ta, b, tb, limit);
    *slot = Some(Memo {
        key,
        limit: limit.to_bits(),
        patch,
    });
    patch
}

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
    fn supports(&self, n: Vec2) -> (Vec2, Vec2) {
        // Opposite faces share the same rounded projections, with signs
        // reversed. Break ties independently in original vertex order.
        let d = self.tf.q.inv_rotate(n);
        let x = d.x * self.half.x;
        let y = d.y * self.half.y;
        let p = x + y;
        let q = x - y;
        // Corner projections in order are [-p, q, p, -q]. The last
        // two beat the first two exactly when p < q. Strict inequalities
        // keep the first corner when either projection rounds to a tie.
        let left = usize::from(q < -p);
        let right = usize::from(q > -p);
        let lo = if p < q { 2 + right } else { left };
        let hi = if p > q { 2 + left } else { right };
        (self.corners[lo], self.corners[hi])
    }
    #[inline(always)]
    fn face(&self, other: &Rect, aligned: bool) -> (usize, f32) {
        let support = if aligned {
            // Identity rotations, with vertex ties resolved in face order.
            let [a, b, c, _] = other.corners;
            [c, a, a, b]
        } else {
            let (bottom, top) = other.supports(self.normals[0]);
            let (right, left) = other.supports(self.normals[1]);
            [bottom, right, top, left]
        };
        let mut face = 0;
        let mut best = f32::NEG_INFINITY;
        for (i, p) in support.into_iter().enumerate() {
            let gap = self.normals[i].dot(p - self.corners[i]);
            if gap > best {
                face = i;
                best = gap;
            }
        }
        (face, best)
    }
}

const SIDE_CLIP_TOL: f32 = 1.0e-5;

#[inline(always)]
fn clip(edge: &mut [(Vec2, usize); 2], n: Vec2, limit: f32) -> bool {
    let a = n.dot(edge[0].0) - limit;
    let b = n.dot(edge[1].0) - limit;
    if a <= SIDE_CLIP_TOL && b <= SIDE_CLIP_TOL {
        return true;
    }
    if (a > SIDE_CLIP_TOL) == (b > SIDE_CLIP_TOL) {
        return false;
    }
    let t = if abs_f32(a - b) > 1.0e-20 {
        baryx_foundation::math::clamp_f32(a / (a - b), 0., 1.)
    } else {
        0.5
    };
    let hit = edge[0].0 + (edge[1].0 - edge[0].0) * t;
    if a > SIDE_CLIP_TOL {
        edge.swap(0, 1);
    }
    edge[1].0 = hit;
    true
}

#[inline(always)]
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
    let origin = ta.p;
    let rebased = origin != Vec2::ZERO;
    let (ta_rel, tb_rel) = if rebased {
        (
            Transform2 {
                p: Vec2::ZERO,
                q: ta.q,
            },
            Transform2 {
                p: tb.p - origin,
                q: tb.q,
            },
        )
    } else {
        (ta, tb)
    };
    let ra = Rect::new(ta_rel, ba.half_extents);
    let rb = Rect::new(tb_rel, bb.half_extents);
    let aligned = ta_rel.q == Rot2::IDENTITY && tb_rel.q == Rot2::IDENTITY;
    let (ia, da) = ra.face(&rb, aligned);
    if da > margin {
        return Manifold2d::default();
    }
    let (ib, db) = rb.face(&ra, aligned);
    if db > margin {
        return Manifold2d::default();
    }
    // Defer separated speculative corner pairs (`> 0.1 * linear_slop`) to the generic polygon
    // path so Box2D v3's vertex-vertex diagonal normal override applies identically.
    if margin > 0. && max_f32(da, db) > 0.0005 {
        return generic();
    }
    let flip = db > 0.98 * da + 0.001;
    let (reference, incident, i) = if flip { (&rb, &ra, ib) } else { (&ra, &rb, ia) };
    let n = reference.normals[i];
    let mut j = (i + 2) & 3;
    if !aligned {
        j = 0;
        let mut dot = f32::INFINITY;
        for (k, &axis) in incident.normals.iter().enumerate() {
            let d = n.dot(axis);
            if d < dot {
                dot = d;
                j = k;
            }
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
            let mid = (projected + p) * 0.5;
            m.points[m.point_count as usize] = ManifoldPoint2d {
                local_anchor_a: reference.tf.q.inv_rotate(projected - reference.tf.p),
                local_anchor_b: incident.tf.q.inv_rotate(p - incident.tf.p),
                point: if rebased { mid + origin } else { mid },
                separation,
                feature_id: FeatureId::new(i as u8, id as u8, false),
                ..Default::default()
            };
            m.point_count += 1;
        }
    }
    if m.point_count == 0 && margin > 0. && max_f32(da, db) > 0. {
        return generic();
    }
    if m.point_count != 0 {
        m.normal = n;
        if flip {
            return m.flip();
        }
    }
    m
}
