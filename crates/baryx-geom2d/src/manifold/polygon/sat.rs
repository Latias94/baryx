//! One face per lane. Only support selection is in the incident local frame.
use super::{Placed, SimdLevel};
use baryx_foundation::simd::{Simd, SimdDispatch, dispatch_simd};

type Face = (usize, f32);

#[inline]
fn separation(a: &Placed<'_>, b: &Placed<'_>, i: usize) -> f32 {
    let n = a.rotated.normals.get(i);
    let axis = b.tf.q.inv_rotate(n);
    let mut min_proj = f32::INFINITY;
    let mut support = 0;
    for (j, &v) in b.poly.vertices().iter().enumerate() {
        let proj = v.dot(axis);
        if proj < min_proj {
            min_proj = proj;
            support = j;
        }
    }
    n.dot(b.vertex(support) - a.vertex(i))
}

fn scalar(a: &Placed<'_>, b: &Placed<'_>, limit: f32) -> Face {
    let mut best = (0, f32::NEG_INFINITY);
    for i in 0..a.poly.vertices().len() {
        let sep = separation(a, b, i);
        if sep > limit {
            return (i, sep);
        }
        if sep > best.1 {
            best = (i, sep);
        }
    }
    best
}

pub(super) fn faces(
    a: &Placed<'_>,
    b: &Placed<'_>,
    limit: f32,
    level: Option<SimdLevel>,
    hint: &mut u8,
) -> Option<[Face; 2]> {
    if *hint != 0 {
        let side = (*hint - 1) as usize;
        let (x, y, i) = if side < 8 {
            (a, b, side)
        } else {
            (b, a, side - 8)
        };
        if i < x.poly.vertices().len() && separation(x, y, i) > limit {
            return None;
        }
    }
    let common = |p: &Placed<'_>| matches!(p.poly.vertices().len(), 4 | 6 | 8);
    let [left, right] = if let Some(level) = level
        && common(a)
        && common(b)
    {
        dispatch_simd(level, Axes(a, b, limit))
    } else {
        let left = scalar(a, b, limit);
        [
            left,
            if left.1 > limit {
                left
            } else {
                scalar(b, a, limit)
            },
        ]
    };
    *hint = if left.1 > limit {
        1 + left.0 as u8
    } else if right.1 > limit {
        9 + right.0 as u8
    } else {
        0
    };
    (*hint == 0).then_some([left, right])
}

struct Axes<'a>(&'a Placed<'a>, &'a Placed<'a>, f32);
impl SimdDispatch for Axes<'_> {
    type Output = [Face; 2];
    #[inline(always)]
    fn call<S: Simd>(self, s: S) -> Self::Output {
        let Self(a, b, limit) = self;
        let left = wide(s, a, b, limit);
        [
            left,
            if left.1 > limit {
                left
            } else {
                wide(s, b, a, limit)
            },
        ]
    }
}

#[inline(always)]
fn dot2<S: Simd>(s: S, x: S::F32s, y: S::F32s, u: S::F32s, v: S::F32s) -> S::F32s {
    s.add(s.mul(x, u), s.mul(y, v))
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn project_vertex<S: Simd>(
    s: S,
    b: &Placed<'_>,
    i: usize,
    ax: S::F32s,
    ay: S::F32s,
    min_proj: &mut S::F32s,
    x: &mut S::F32s,
    y: &mut S::F32s,
) {
    let local = b.poly.vertices[i];
    let proj = dot2(s, s.splat_f32(local.x), s.splat_f32(local.y), ax, ay);
    // Strict ordered comparison preserves the first support even on +/-0 ties.
    let take = s.cmp_lt(proj, *min_proj);
    *min_proj = s.select(take, proj, *min_proj);
    *x = s.select(take, s.splat_f32(b.rotated.vertices.x[i]), *x);
    *y = s.select(take, s.splat_f32(b.rotated.vertices.y[i]), *y);
}

#[inline(always)]
fn wide<S: Simd>(s: S, a: &Placed<'_>, b: &Placed<'_>, limit: f32) -> Face {
    let count = a.poly.vertices().len();
    let mut best = (0, f32::NEG_INFINITY);
    // Keep wide SAT free of closures so Release builds inline completely inside
    // the caller's AVX2 target-feature boundary.
    // The prepared arrays have eight initialized entries, including tail lanes.
    let q = b.tf.q;
    let q_cos = s.splat_f32(q.cos);
    let q_sin = s.splat_f32(q.sin);
    let q_neg_sin = s.splat_f32(-q.sin);
    let b_px = s.splat_f32(b.tf.p.x);
    let b_py = s.splat_f32(b.tf.p.y);
    let a_px = s.splat_f32(a.tf.p.x);
    let a_py = s.splat_f32(a.tf.p.y);
    for start in (0..count).step_by(S::LANES) {
        let nx = s.load_f32s(&a.rotated.normals.x[start..]);
        let ny = s.load_f32s(&a.rotated.normals.y[start..]);
        let ax = dot2(s, q_cos, q_sin, nx, ny);
        let ay = dot2(s, q_neg_sin, q_cos, nx, ny);
        let mut min_proj = s.splat_f32(f32::INFINITY);
        let mut x = s.splat_f32(b.rotated.vertices.x[0]);
        let mut y = s.splat_f32(b.rotated.vertices.y[0]);
        // All three specialized sizes share the first four projections.
        // Keep support comparisons in vertex order, including the short tails.
        project_vertex(s, b, 0, ax, ay, &mut min_proj, &mut x, &mut y);
        project_vertex(s, b, 1, ax, ay, &mut min_proj, &mut x, &mut y);
        project_vertex(s, b, 2, ax, ay, &mut min_proj, &mut x, &mut y);
        project_vertex(s, b, 3, ax, ay, &mut min_proj, &mut x, &mut y);
        if b.poly.count >= 6 {
            project_vertex(s, b, 4, ax, ay, &mut min_proj, &mut x, &mut y);
            project_vertex(s, b, 5, ax, ay, &mut min_proj, &mut x, &mut y);
        }
        if b.poly.count == 8 {
            project_vertex(s, b, 6, ax, ay, &mut min_proj, &mut x, &mut y);
            project_vertex(s, b, 7, ax, ay, &mut min_proj, &mut x, &mut y);
        }
        let dx = s.sub(
            s.add(b_px, x),
            s.add(a_px, s.load_f32s(&a.rotated.vertices.x[start..])),
        );
        let dy = s.sub(
            s.add(b_py, y),
            s.add(a_py, s.load_f32s(&a.rotated.vertices.y[start..])),
        );
        let mut lanes = [0.; 8];
        s.store_f32s(dot2(s, nx, ny, dx, dy), &mut lanes);
        for (lane, &sep) in lanes[..S::LANES.min(count - start)].iter().enumerate() {
            if sep > limit {
                return (start + lane, sep);
            }
            if sep > best.1 {
                best = (start + lane, sep);
            }
        }
    }
    best
}
