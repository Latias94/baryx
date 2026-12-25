//! Closest-only traversal. Collectors must still be allowed to reject a hit.
use super::{
    TriMesh3d,
    qbvh::{Accel, EMPTY, LEAF, Node, Packet, STACK, xyz},
};
use crate::{
    BackFaceMode,
    precision::{Vector64, rotate, wide},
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
            (origin.sub(wide(tf.p)), wide(dir))
        } else {
            (rotate(inv, origin.sub(wide(tf.p))), rotate(inv, wide(dir)))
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
        let root = self.bvh.root_bounds();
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
        let (t, i) = dispatch_simd4(
            mode,
            Cast {
                mesh: self,
                origin,
                dir,
                axis,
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
    // Match the watertight dominant-axis predicate used by the surface visitor.
    fn triangle(&self, vertices: [Vec3; 3]) -> Option<f64> {
        let k = self.axis;
        let i = (k + 1) % 3;
        let j = (k + 2) % 3;
        let d = [self.dir.x, self.dir.y, self.dir.z];
        let [a, b, c] = vertices.map(|v| {
            let v = wide(v).sub(self.origin);
            let p = [v.x, v.y, v.z];
            [p[i] * d[k] - p[k] * d[i], p[j] * d[k] - p[k] * d[j], p[k]]
        });
        let edge = |a: [f64; 3], b: [f64; 3]| a[0] * b[1] - a[1] * b[0];
        let (u, v, w) = (edge(b, c), edge(c, a), edge(a, b));
        if (u < 0. || v < 0. || w < 0.) && (u > 0. || v > 0. || w > 0.) {
            return None;
        }
        let det = u + v + w;
        if det == 0. {
            return None;
        }
        // Cancel the opposite area at a vertex so all incident triangles
        // produce exactly the same time for the packed-ID tie break.
        let t = match (u == 0., v == 0., w == 0.) {
            _ if a[2] == b[2] && b[2] == c[2] => a[2] / d[k],
            (_, true, true) => a[2] / d[k],
            (true, _, true) => b[2] / d[k],
            (true, true, _) => c[2] / d[k],
            _ => (u * a[2] + v * b[2] + w * c[2]) / (det * d[k]),
        };
        (t >= 0. && t <= self.limit).then_some(t)
    }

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
    #[inline]
    fn children<S: Simd4>(&self, s: S, tree: &Accel, node: &Node) -> (u32, [f64; 4]) {
        let o = [self.origin.x, self.origin.y, self.origin.z];
        let d = [self.dir.x, self.dir.y, self.dir.z];
        if self.accurate {
            return self.precise_children(s, tree, node);
        }
        // A strictly axial ray only needs two point-in-interval tests
        // and one moving slab. Maintain its entry for nearest-first pruning.
        if d[(self.axis + 1) % 3] == 0. && d[(self.axis + 2) % 3] == 0. {
            let axis = self.axis;
            let parallel = |k: usize| {
                let (lo, hi) = tree.slab(s, node, k);
                let origin = s.splat_f32(o[k] as f32);
                s.mask_and(s.cmp_le(lo, origin), s.cmp_ge(hi, origin))
            };
            let inside = s.mask_and(parallel((axis + 1) % 3), parallel((axis + 2) % 3));
            let (lo, hi) = tree.slab(s, node, axis);
            let origin = s.splat_f32(o[axis] as f32);
            let inv = s.splat_f32(self.reciprocal[axis]);
            let pad = s.splat_f32(self.pad[axis]);
            let a = s.mul(s.sub(s.sub(lo, origin), pad), inv);
            let b = s.mul(s.add(s.sub(hi, origin), pad), inv);
            let (near, far) = if d[axis] < 0. { (b, a) } else { (a, b) };
            let segment = s.mask_and(
                s.cmp_ge(far, s.splat_f32(0.)),
                s.cmp_le(near, s.splat_f32(narrow_up_f32(self.limit))),
            );
            let mut times = [0.; 4];
            s.store_f32s(near, &mut times);
            return (s.bitmask(s.mask_and(inside, segment)), times.map(f64::from));
        }
        let mut near = s.splat_f32(0.);
        let mut far = s.splat_f32(narrow_up_f32(self.limit));
        let mut mask = 15;
        for k in 0..3 {
            let (lo, hi) = tree.slab(s, node, k);
            let origin = s.splat_f32(o[k] as f32);
            if d[k] == 0. {
                // Rounding is monotone and both bounds are already f32.
                mask &= s.bitmask(s.mask_and(s.cmp_le(lo, origin), s.cmp_ge(hi, origin)));
            } else {
                let inv = s.splat_f32(self.reciprocal[k]);
                let pad = s.splat_f32(self.pad[k]);
                let a = s.mul(s.sub(s.sub(lo, origin), pad), inv);
                let b = s.mul(s.add(s.sub(hi, origin), pad), inv);
                near = s.max(near, s.min(a, b));
                far = s.min(far, s.max(a, b));
            }
        }
        let mut times = [0.; 4];
        s.store_f32s(near, &mut times);
        (mask & s.bitmask(s.cmp_le(near, far)), times.map(f64::from))
    }
    fn candidates<S: Simd4>(&self, s: S, p: &Packet) -> u32 {
        if self.accurate {
            return p.valid;
        }
        let k = self.axis;
        let i = (k + 1) % 3;
        let j = (k + 2) % 3;
        let d = [self.dir.x, self.dir.y, self.dir.z];
        let o = [self.origin.x, self.origin.y, self.origin.z];
        let [a, b, c] = p.v.each_ref().map(|v| {
            let relative = |r: usize| s.sub(s.load_f32s(&v[r]), s.splat_f32(o[r] as f32));
            let project = |r: usize| {
                if d[r] == 0. {
                    relative(r)
                } else {
                    s.sub(
                        relative(r),
                        s.mul(relative(k), s.splat_f32((d[r] / d[k]) as f32)),
                    )
                }
            };
            [project(i), project(j)]
        });
        let edge = |a: [S::F32s; 2], b: [S::F32s; 2]| s.sub(s.mul(a[0], b[1]), s.mul(a[1], b[0]));
        let (x, y, z) = (edge(a, b), edge(b, c), edge(c, a));
        // Bound determinant roundoff with local coordinates for exactly
        // representable axial origins. General shears can cancel, so bound
        // their inputs before subtraction using the whole mesh extents.
        let eps =
            if d[i] == 0. && d[j] == 0. && o[i] as f32 as f64 == o[i] && o[j] as f32 as f64 == o[j]
            {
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
}
impl Simd4Dispatch for Cast<'_> {
    type Output = Option<(f64, u32)>;
    fn call<S: Simd4>(mut self, s: S) -> Self::Output {
        let tree = &self.mesh.accel;
        let mut stack = [(0., 0); STACK];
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
                    if let Some(t) = self.triangle(p.vertices(l))
                        && best.is_none_or(|(_, old)| {
                            t < self.limit
                                || self.mesh.originals[i as usize]
                                    < self.mesh.originals[old as usize]
                        })
                    {
                        best = Some((t, i));
                        self.limit = t;
                    }
                }
            } else {
                let node = &tree.nodes[id as usize];
                let (mut mask, times) = self.children(s, tree, node);
                // Insertion sort at most four siblings, nearest at the top.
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
