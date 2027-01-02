//! One face per lane using world-space direct-min SAT with precomputed plane offsets.
use super::{Placed, SimdLevel};
use baryx_foundation::math::min_f32;
use baryx_foundation::simd::{Simd, SimdDispatch, dispatch_simd};

type Face = (usize, f32);

#[inline(always)]
fn separation(a: &Placed<'_>, b: &Placed<'_>, i: usize) -> f32 {
    let nx = a.rotated.normals.x[i];
    let ny = a.rotated.normals.y[i];
    let bx = &b.rotated.vertices.x;
    let by = &b.rotated.vertices.y;
    let b_count = b.rotated.count();
    let mut min_proj = nx * bx[0] + ny * by[0];
    let mut j = 1;
    while j < b_count {
        let proj = nx * bx[j] + ny * by[j];
        min_proj = min_f32(min_proj, proj);
        j += 1;
    }
    let dx = b.tf.p.x - a.tf.p.x;
    let dy = b.tf.p.y - a.tf.p.y;
    (min_proj + (nx * dx + ny * dy)) - a.rotated.plane_offsets[i]
}

fn scalar(a: &Placed<'_>, b: &Placed<'_>, limit: f32) -> Face {
    let mut best = (0, f32::NEG_INFINITY);
    for i in 0..a.rotated.count() {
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

#[inline(always)]
fn hint_separates(a: &Placed<'_>, b: &Placed<'_>, limit: f32, hint: u8) -> bool {
    if hint == 0 {
        return false;
    }
    let side = (hint - 1) as usize;
    let (x, y, i) = if side < 8 {
        (a, b, side)
    } else {
        (b, a, side - 8)
    };
    i < x.rotated.count() && separation(x, y, i) > limit
}

pub(super) fn faces(
    a: &Placed<'_>,
    b: &Placed<'_>,
    limit: f32,
    level: Option<SimdLevel>,
    hint: &mut u8,
) -> Option<[Face; 2]> {
    if hint_separates(a, b, limit, *hint) {
        return None;
    }
    let [left, right] = if let Some(level) = level {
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

#[inline(always)]
pub(super) fn faces_simd<S: Simd>(
    s: S,
    a: &Placed<'_>,
    b: &Placed<'_>,
    limit: f32,
    hint: &mut u8,
) -> Option<[Face; 2]> {
    if hint_separates(a, b, limit, *hint) {
        return None;
    }
    let left = wide(s, a, b, limit);
    let right = if left.1 > limit {
        left
    } else {
        wide(s, b, a, limit)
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
fn wide<S: Simd>(s: S, a: &Placed<'_>, b: &Placed<'_>, limit: f32) -> Face {
    let count = a.rotated.count();
    let b_count = b.rotated.count();
    let mut best = (0, f32::NEG_INFINITY);
    // Keep wide SAT free of closures so Release builds inline completely inside
    // the caller's AVX2 target-feature boundary.
    // The prepared arrays have eight initialized entries, including tail lanes.
    let dx = s.splat_f32(b.tf.p.x - a.tf.p.x);
    let dy = s.splat_f32(b.tf.p.y - a.tf.p.y);
    let bx = &b.rotated.vertices.x;
    let by = &b.rotated.vertices.y;
    for start in (0..count).step_by(S::LANES) {
        let nx = s.load_f32s(&a.rotated.normals.x[start..]);
        let ny = s.load_f32s(&a.rotated.normals.y[start..]);
        // Valid convex polygons have 3..=8 vertices; branch-unrolled for zero loop overhead.
        let mut min_proj = dot2(s, nx, ny, s.splat_f32(bx[0]), s.splat_f32(by[0]));
        min_proj = s.min(
            min_proj,
            dot2(s, nx, ny, s.splat_f32(bx[1]), s.splat_f32(by[1])),
        );
        min_proj = s.min(
            min_proj,
            dot2(s, nx, ny, s.splat_f32(bx[2]), s.splat_f32(by[2])),
        );
        if b_count >= 4 {
            min_proj = s.min(
                min_proj,
                dot2(s, nx, ny, s.splat_f32(bx[3]), s.splat_f32(by[3])),
            );
            if b_count >= 5 {
                min_proj = s.min(
                    min_proj,
                    dot2(s, nx, ny, s.splat_f32(bx[4]), s.splat_f32(by[4])),
                );
                if b_count >= 6 {
                    min_proj = s.min(
                        min_proj,
                        dot2(s, nx, ny, s.splat_f32(bx[5]), s.splat_f32(by[5])),
                    );
                    if b_count >= 7 {
                        min_proj = s.min(
                            min_proj,
                            dot2(s, nx, ny, s.splat_f32(bx[6]), s.splat_f32(by[6])),
                        );
                        if b_count == 8 {
                            min_proj = s.min(
                                min_proj,
                                dot2(s, nx, ny, s.splat_f32(bx[7]), s.splat_f32(by[7])),
                            );
                        }
                    }
                }
            }
        }
        let d_dot = dot2(s, nx, ny, dx, dy);
        let offset = s.load_f32s(&a.rotated.plane_offsets[start..]);
        let sep = s.sub(s.add(min_proj, d_dot), offset);
        let mut lanes = [0.; 8];
        s.store_f32s(sep, &mut lanes);
        for (lane, &val) in lanes[..S::LANES.min(count - start)].iter().enumerate() {
            if val > limit {
                return (start + lane, val);
            }
            if val > best.1 {
                best = (start + lane, val);
            }
        }
    }
    best
}
