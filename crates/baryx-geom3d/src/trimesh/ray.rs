//! Closest-only traversal. Collectors must still be allowed to reject a hit.
use super::{
    TriMesh3d,
    qbvh::{Accel, EMPTY, LEAF, Node, Packet, STACK, xyz},
};
use crate::{
    BackFaceMode,
    precision::{rotate, wide},
    unit_or, valid_tf,
};
use baryx_foundation::{
    math::{DVec3, Transform3, Vec3, max_f64, min_f64, narrow_up_f32},
    simd::{Simd4, Simd4Dispatch, SimdMode, dispatch_simd4},
};

struct Cast<'a> {
    mesh: &'a TriMesh3d,
    origin: DVec3,
    dir: DVec3,
    axis: usize,
    ray: crate::precision::TriangleRay,
    transverse: [usize; 2],
    shear: [f32; 3],
    exact_axial: bool,
    limit: f64,
    pad: [f32; 3],
    reciprocal: [f32; 3],
    accurate: bool,
    back_face_mode: BackFaceMode,
}
impl TriMesh3d {
    /// Closest two-sided hit in the original ray parameterization. Returns
    /// the time, oriented world normal and original (pre-compaction) ordinal.
    pub fn closest_ray_f64(
        &self,
        tf: Transform3,
        origin: DVec3,
        dir: Vec3,
        limit: f64,
        mode: SimdMode,
    ) -> Option<(f64, Vec3, u32)> {
        let (t, n, id, _) = self.closest_ray_f64_with_mode(
            tf,
            origin,
            dir,
            limit,
            BackFaceMode::CollideWithBackFaces,
            mode,
        )?;
        Some((t, n, id))
    }
    /// Closest hit honoring `back_face_mode`. Returns `(t, oriented_world_normal, original_subshape_id, back_face)`.
    pub fn closest_ray_f64_with_mode(
        &self,
        tf: Transform3,
        origin: DVec3,
        dir: Vec3,
        limit: f64,
        back_face_mode: BackFaceMode,
        mode: SimdMode,
    ) -> Option<(f64, Vec3, u32, bool)> {
        if !valid_tf(tf)
            || !origin.is_finite()
            || !dir.is_finite()
            || !limit.is_finite()
            || limit < 0.
        {
            return None;
        }
        let inv = tf.q.conjugate();
        let (o, d) = if tf.q == Transform3::IDENTITY.q {
            ((origin - wide(tf.p)), wide(dir))
        } else {
            (rotate(inv, origin - wide(tf.p)), rotate(inv, wide(dir)))
        };
        let (t, n, i, back) = self.closest_local_with_mode(o, d, limit, back_face_mode, mode)?;
        Some((
            t,
            unit_or(tf.q.rotate(n), Vec3::Y),
            self.originals[i as usize],
            back,
        ))
    }
    pub(crate) fn closest_local_with_mode(
        &self,
        origin: DVec3,
        dir: DVec3,
        limit: f64,
        back_face_mode: BackFaceMode,
        mode: SimdMode,
    ) -> Option<(f64, Vec3, u32, bool)> {
        let d = [dir.x, dir.y, dir.z];
        let mut axis = 0;
        for k in 1..3 {
            if d[k].abs() > d[axis].abs() {
                axis = k;
            }
        }
        if d[axis] == 0. || !origin.is_finite() || !dir.is_finite() {
            return None;
        }
        let root = self.local_bounds();
        let extent = xyz(root.min.abs().max(root.max.abs()));
        let o = [origin.x, origin.y, origin.z];
        // In the fast domain, all reciprocal products fit in f32. Bound the
        // subtraction, rounded origin/direction, reciprocal and multiplication
        // errors in position units before division. Use f64 outside it.
        let accurate = limit > 1e30
            || (0..3).any(|k| {
                extent[k] > 1e16
                    || o[k].abs() > 1e16
                    || (d[k] != 0. && !(1e-16..=1e16).contains(&d[k].abs()))
            });
        let pad = core::array::from_fn(|k| {
            (extent[k] + o[k].abs() as f32) * (16. * f32::EPSILON) + 1e-20
        });
        let transverse = [(axis + 1) % 3, (axis + 2) % 3];
        let (t, i) = dispatch_simd4(
            mode,
            Cast {
                mesh: self,
                origin,
                dir,
                axis,
                ray: crate::precision::TriangleRay::with_axis(origin, dir, axis, limit),
                transverse,
                shear: d.map(|v| (v / d[axis]) as f32),
                exact_axial: transverse
                    .iter()
                    .all(|&k| d[k] == 0. && o[k] as f32 as f64 == o[k]),
                limit,
                pad,
                reciprocal: d.map(|v| if v == 0. { 0. } else { (1. / v) as f32 }),
                accurate,
                back_face_mode,
            },
        )?;
        let n = self.normals[i as usize];
        let back = wide(n).dot(dir) > 0.;
        Some((t, if back { -n } else { n }, i, back))
    }
}
impl Cast<'_> {
    #[cold]
    fn precise_children<S: Simd4>(&self, s: S, tree: &Accel, node: &Node) -> (u32, [f64; 4]) {
        let o = [self.origin.x, self.origin.y, self.origin.z];
        let d = [self.dir.x, self.dir.y, self.dir.z];
        let mut enter = [0.; 4];
        let mut exit = [self.limit; 4];
        let mut mask = 15;
        for k in 0..3 {
            let (lo, hi) = tree.slab(s, node, k);
            let (mut a, mut b) = ([0.; 4], [0.; 4]);
            s.store_f32s(lo, &mut a);
            s.store_f32s(hi, &mut b);
            for l in 0..4 {
                let x = (a[l] as f64 - o[k]).next_down();
                let y = (b[l] as f64 - o[k]).next_up();
                if d[k] == 0. {
                    if x > 0. || y < 0. {
                        mask &= !(1 << l);
                    }
                } else {
                    enter[l] = max_f64(enter[l], min_f64(x / d[k], y / d[k]).next_down());
                    exit[l] = min_f64(exit[l], max_f64(x / d[k], y / d[k]).next_up());
                    if enter[l] > exit[l] {
                        mask &= !(1 << l);
                    }
                }
            }
        }
        (mask, enter)
    }
    fn candidates<S: Simd4>(&self, s: S, p: &Packet) -> u32 {
        if self.accurate {
            return p.valid;
        }
        let k = self.axis;
        let [i, j] = self.transverse;
        let d = [self.dir.x, self.dir.y, self.dir.z];
        let o = [self.origin.x, self.origin.y, self.origin.z];
        let [a, b, c] = p.v.each_ref().map(|v| {
            let relative = |r: usize| s.sub(s.load_f32s(&v[r]), s.splat_f32(o[r] as f32));
            let project = |r: usize| {
                if d[r] == 0. {
                    relative(r)
                } else {
                    s.sub(relative(r), s.mul(relative(k), s.splat_f32(self.shear[r])))
                }
            };
            [project(i), project(j)]
        });
        let edge = |a: [S::F32s; 2], b: [S::F32s; 2]| s.sub(s.mul(a[0], b[1]), s.mul(a[1], b[0]));
        let (x, y, z) = (edge(a, b), edge(b, c), edge(c, a));
        // Bound determinant roundoff with local coordinates for exactly
        // representable axial origins. General shears can cancel, so bound
        // their inputs before subtraction using the whole mesh extents.
        let eps = if self.exact_axial {
            let extent = |r: usize| s.max(s.abs(a[r]), s.max(s.abs(b[r]), s.abs(c[r])));
            s.add(
                s.splat_f32(1e-20),
                s.mul(s.splat_f32(16. * f32::EPSILON), s.mul(extent(0), extent(1))),
            )
        } else {
            let scale = (self.pad[0] + self.pad[1] + self.pad[2]) / (16. * f32::EPSILON);
            s.splat_f32(scale * scale * (64. * f32::EPSILON) + 1e-20)
        };
        let mixed = s.mask_and(
            s.cmp_gt(s.max(x, s.max(y, z)), eps),
            s.cmp_lt(s.min(x, s.min(y, z)), s.neg(eps)),
        );
        p.valid & !s.bitmask(mixed)
    }

    #[inline(always)]
    fn test_packet<S: Simd4>(&mut self, s: S, p: &Packet, best: &mut Option<(f64, u32)>) {
        let mut mask = self.candidates(s, p);
        while mask != 0 {
            let l = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if self.back_face_mode == BackFaceMode::IgnoreBackFaces
                && wide(p.normal(l)).dot(self.dir) > 0.0
            {
                continue;
            }
            let i = p.ids[l];
            if let Some(t) = self.ray.triangle(p.vertices(l))
                && t <= self.limit
                && best.is_none_or(|(_, old)| {
                    t < self.limit
                        || self.mesh.originals[i as usize] < self.mesh.originals[old as usize]
                })
            {
                *best = Some((t, i));
                self.limit = t;
            }
        }
    }

    #[cold]
    fn call_accurate<S: Simd4>(mut self, s: S) -> Option<(f64, u32)> {
        let tree = &self.mesh.accel;
        let mut stack = [(0.0_f64, 0u32); STACK];
        stack[0] = (0., (tree.nodes.len() - 1) as u32);
        let mut len = 1;
        let mut best = None;
        while len != 0 {
            len -= 1;
            let (entry, id) = stack[len];
            if entry > self.limit {
                continue;
            }
            if id & LEAF != 0 {
                let p = &tree.packets[(id & !LEAF) as usize];
                self.test_packet(s, p, &mut best);
            } else {
                let node = &tree.nodes[id as usize];
                let (mut mask, times) = self.precise_children(s, tree, node);
                let base = len;
                while mask != 0 {
                    let l = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    if node.child[l] == EMPTY {
                        continue;
                    }
                    let mut pos = len;
                    while pos > base && stack[pos - 1].0 <= times[l] {
                        stack[pos] = stack[pos - 1];
                        pos -= 1;
                    }
                    stack[pos] = (times[l], node.child[l]);
                    len += 1;
                }
            }
        }
        best
    }
}
// Invert the actual monotone two-rounding decoder, including plateaus.
// For a nonempty interval [lo, hi], decode(lo) <= x <= decode(hi) iff
// lo <= last_le and hi >= first_ge. Division only proposes a bracket:
// strict comparisons prove both inequalities. On equality or cancellation
// find the two outward ends by bounded binary search (at most 16 steps).
#[derive(Clone, Copy)]
struct Threshold {
    last_le: u16,
    first_ge: u16,
}
impl Threshold {
    #[inline]
    fn new(base: f32, step: f32, x: f32) -> Option<Self> {
        let decode = |q: u16| base + step * f32::from(q);
        if x < base || x > decode(u16::MAX) {
            return None;
        }
        if step == 0. {
            return Some(Self {
                last_le: u16::MAX,
                first_ge: 0,
            });
        }
        let q = ((x - base) / step) as u16;
        if q < u16::MAX && decode(q) < x && x < decode(q + 1) {
            return Some(Self {
                last_le: q,
                first_ge: q + 1,
            });
        }
        let mut first = 0u16;
        let mut last = 0u16;
        for bit in (0..16).rev() {
            let inc = 1 << bit;
            if decode((first | inc) - 1) < x {
                first |= inc;
            }
            if decode(last | inc) <= x {
                last |= inc;
            }
        }
        Some(Self {
            last_le: last,
            first_ge: first,
        })
    }
    #[inline(always)]
    fn mask<S: Simd4>(self, s: S, n: &Node, k: usize) -> S::Mask {
        // Every u16 is exactly representable in f32, including both endpoints.
        s.mask_and(
            s.cmp_le(
                s.load_f32s(&n.lo[k].map(f32::from)),
                s.splat_f32(f32::from(self.last_le)),
            ),
            s.cmp_ge(
                s.load_f32s(&n.hi[k].map(f32::from)),
                s.splat_f32(f32::from(self.first_ge)),
            ),
        )
    }
}
impl Simd4Dispatch for Cast<'_> {
    type Output = Option<(f64, u32)>;
    fn call<S: Simd4>(mut self, s: S) -> Self::Output {
        if self.accurate {
            return self.call_accurate(s);
        }
        let tree = &self.mesh.accel;
        let fast_quant = tree.fast_quant_params().map(|(base, step)| {
            (
                [
                    s.splat_f32(base[0]),
                    s.splat_f32(base[1]),
                    s.splat_f32(base[2]),
                ],
                [
                    s.splat_f32(step[0]),
                    s.splat_f32(step[1]),
                    s.splat_f32(step[2]),
                ],
            )
        });
        let d = [self.dir.x, self.dir.y, self.dir.z];
        let o_v = [
            s.splat_f32(self.origin.x as f32),
            s.splat_f32(self.origin.y as f32),
            s.splat_f32(self.origin.z as f32),
        ];
        let inv_v = [
            s.splat_f32(self.reciprocal[0]),
            s.splat_f32(self.reciprocal[1]),
            s.splat_f32(self.reciprocal[2]),
        ];
        let pad_v = [
            s.splat_f32(self.pad[0]),
            s.splat_f32(self.pad[1]),
            s.splat_f32(self.pad[2]),
        ];
        let zero_v = s.splat_f32(0.);
        let [a1, a2] = self.transverse;
        let axial = d[a1] == 0. && d[a2] == 0.;
        let axis = self.axis;
        let axis_neg = d[axis] < 0.;
        let thresholds = if axial && let Some((base, step)) = tree.fast_quant_params() {
            let o = [self.origin.x, self.origin.y, self.origin.z];
            let threshold = |k: usize| Threshold::new(base[k], step[k], o[k] as f32);
            Some([threshold(a1)?, threshold(a2)?])
        } else {
            None
        };
        // Three deferred siblings per level fit even at maximum build depth.
        let mut stack = [(0.0_f32, 0u32); STACK];
        let mut len = 0usize;
        let mut id = (tree.nodes.len() - 1) as u32;
        let mut best = None;
        let mut limit_f32 = narrow_up_f32(self.limit);
        let mut limit_v = s.splat_f32(limit_f32);

        loop {
            if id & LEAF != 0 {
                let p = &tree.packets[(id & !LEAF) as usize];
                let old_limit = self.limit;
                self.test_packet(s, p, &mut best);
                if self.limit < old_limit {
                    limit_f32 = narrow_up_f32(self.limit);
                    limit_v = s.splat_f32(limit_f32);
                }
            } else {
                let node = &tree.nodes[id as usize];
                let decode_slab = |k: usize| -> (S::F32s, S::F32s) {
                    if let Some((ref base_v, ref step_v)) = fast_quant {
                        let lo = s.add(
                            base_v[k],
                            s.mul(step_v[k], s.load_f32s(&node.lo[k].map(f32::from))),
                        );
                        let hi = s.add(
                            base_v[k],
                            s.mul(step_v[k], s.load_f32s(&node.hi[k].map(f32::from))),
                        );
                        (lo, hi)
                    } else {
                        tree.slab(s, node, k)
                    }
                };
                let (mut mask, times) = if axial {
                    let inside = if let Some([u, v]) = thresholds {
                        s.mask_and(u.mask(s, node, a1), v.mask(s, node, a2))
                    } else {
                        let inside = |k: usize| {
                            let (lo, hi) = decode_slab(k);
                            s.mask_and(s.cmp_le(lo, o_v[k]), s.cmp_ge(hi, o_v[k]))
                        };
                        s.mask_and(inside(a1), inside(a2))
                    };
                    let (lo, hi) = decode_slab(axis);
                    let a = s.mul(s.sub(s.sub(lo, o_v[axis]), pad_v[axis]), inv_v[axis]);
                    let b = s.mul(s.add(s.sub(hi, o_v[axis]), pad_v[axis]), inv_v[axis]);
                    let (near, far) = if axis_neg { (b, a) } else { (a, b) };
                    let segment = s.mask_and(s.cmp_ge(far, zero_v), s.cmp_le(near, limit_v));
                    let mut times = [0.0_f32; 4];
                    s.store_f32s(near, &mut times);
                    (s.bitmask(s.mask_and(inside, segment)), times)
                } else {
                    let mut near = zero_v;
                    let mut far = limit_v;
                    let mut mask = 15u32;
                    for k in 0..3 {
                        let (lo, hi) = decode_slab(k);
                        if d[k] == 0. {
                            mask &=
                                s.bitmask(s.mask_and(s.cmp_le(lo, o_v[k]), s.cmp_ge(hi, o_v[k])));
                        } else {
                            let a = s.mul(s.sub(s.sub(lo, o_v[k]), pad_v[k]), inv_v[k]);
                            let b = s.mul(s.add(s.sub(hi, o_v[k]), pad_v[k]), inv_v[k]);
                            near = s.max(near, s.min(a, b));
                            far = s.min(far, s.max(a, b));
                        }
                    }
                    let mut times = [0.0_f32; 4];
                    s.store_f32s(near, &mut times);
                    (mask & s.bitmask(s.cmp_le(near, far)), times)
                };
                // Some unused quantized slots can intersect a zero coordinate.
                // Never descend through the EMPTY sentinel.
                if mask != 0 {
                    let l = mask.trailing_zeros() as usize;
                    let rest = mask & (mask - 1);
                    if rest == 0 && node.child[l] != EMPTY {
                        id = node.child[l];
                        continue;
                    }
                    if rest.is_power_of_two() {
                        let r = rest.trailing_zeros() as usize;
                        let (near, far) = if times[l] < times[r] { (l, r) } else { (r, l) };
                        if node.child[near] != EMPTY {
                            if node.child[far] != EMPTY {
                                stack[len] = (times[far], node.child[far]);
                                len += 1;
                            }
                            id = node.child[near];
                            continue;
                        }
                    }
                    let base = len;
                    while mask != 0 {
                        let l = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let child = node.child[l];
                        if child == EMPTY {
                            continue;
                        }
                        let mut pos = len;
                        while pos > base && stack[pos - 1].0 <= times[l] {
                            stack[pos] = stack[pos - 1];
                            pos -= 1;
                        }
                        stack[pos] = (times[l], child);
                        len += 1;
                    }
                }
            }
            loop {
                if len == 0 {
                    return best;
                }
                len -= 1;
                let (entry, child) = stack[len];
                if f64::from(entry) <= self.limit {
                    id = child;
                    break;
                }
            }
        }
    }
}
