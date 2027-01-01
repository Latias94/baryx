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
fn wide<S: Simd>(s: S, a: &Placed<'_>, b: &Placed<'_>, limit: f32) -> Face {
    let count = a.poly.vertices().len();
    let splat = |v| s.splat_f32(v);
    let dot = |x, y, u, v| s.add(s.mul(x, u), s.mul(y, v));
    let mut best = (0, f32::NEG_INFINITY);
    // The prepared arrays have eight initialized entries, including tail lanes.
    for start in (0..count).step_by(S::LANES) {
        let load = |v: &[f32; 8]| s.load_f32s(&v[start..]);
        let nx = load(&a.rotated.normals.x);
        let ny = load(&a.rotated.normals.y);
        let q = b.tf.q;
        let ax = dot(splat(q.cos), splat(q.sin), nx, ny);
        let ay = dot(splat(-q.sin), splat(q.cos), nx, ny);
        let mut min_proj = splat(f32::INFINITY);
        let mut x = splat(b.rotated.vertices.x[0]);
        let mut y = splat(b.rotated.vertices.y[0]);
        let mut project = |i: usize| {
            let local = b.poly.vertices[i];
            let rotated = b.rotated.vertices.get(i);
            let proj = dot(splat(local.x), splat(local.y), ax, ay);
            // Strict ordered comparison preserves the first support even on +/-0 ties.
            let take = s.cmp_lt(proj, min_proj);
            min_proj = s.select(take, proj, min_proj);
            x = s.select(take, splat(rotated.x), x);
            y = s.select(take, splat(rotated.y), y);
        };
        // All three specialized sizes share the first four projections.
        // Keep support comparisons in vertex order, including the short tails.
        for i in 0..4 {
            project(i);
        }
        if b.poly.count >= 6 {
            project(4);
            project(5);
        }
        if b.poly.count == 8 {
            project(6);
            project(7);
        }
        let dx = s.sub(
            s.add(splat(b.tf.p.x), x),
            s.add(splat(a.tf.p.x), load(&a.rotated.vertices.x)),
        );
        let dy = s.sub(
            s.add(splat(b.tf.p.y), y),
            s.add(splat(a.tf.p.y), load(&a.rotated.vertices.y)),
        );
        let mut lanes = [0.; 8];
        s.store_f32s(dot(nx, ny, dx, dy), &mut lanes);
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
