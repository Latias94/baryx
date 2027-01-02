//! Closest-only traversal. Collectors must still be allowed to reject a hit.
use super::{
    TriMesh3d,
    qbvh::{
        Accel, EMPTY, LEAF, Node, ObliqueEntry, Packet, PacketMeta, STACK, Threshold,
        quantize_interval, xyz,
    },
};
use crate::{
    BackFaceMode,
    precision::{rotate, wide},
    unit_or, valid_tf,
};
use baryx_foundation::{
    math::{DVec3, Transform3, Vec3, max_f32, max_f64, min_f64, narrow_down_f32, narrow_up_f32},
    simd::{Simd4, Simd4Dispatch, SimdMode, dispatch_simd4},
};

struct Cast<'a> {
    mesh: &'a TriMesh3d,
    origin: DVec3,
    dir: DVec3,
    axis: usize,
    transverse: [usize; 2],
    ray: crate::precision::TriangleRay,
    extent: [f32; 3],
    limit: f64,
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
        let identity_q = tf.q == Transform3::IDENTITY.q;
        let (o, d) = if identity_q {
            (origin - wide(tf.p), wide(dir))
        } else {
            let inv = tf.q.conjugate();
            (rotate(inv, origin - wide(tf.p)), rotate(inv, wide(dir)))
        };
        let (t, n, i, back) = self.closest_local_with_mode(o, d, limit, back_face_mode, mode)?;
        let world_n = if identity_q {
            unit_or(n, Vec3::Y)
        } else {
            unit_or(tf.q.rotate(n), Vec3::Y)
        };
        let original = if self.originals.len() == self.original_count {
            debug_assert_eq!(self.originals[i as usize], i);
            i
        } else {
            self.originals[i as usize]
        };
        Some((t, world_n, original, back))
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
        let transverse = [(axis + 1) % 3, (axis + 2) % 3];
        let (t, i, n) = dispatch_simd4(
            mode,
            Cast {
                mesh: self,
                origin,
                dir,
                axis,
                transverse,
                ray: crate::precision::TriangleRay::with_axis(origin, dir, axis, limit),
                extent,
                limit,
                accurate,
                back_face_mode,
            },
        )?;
        let back = wide(n).dot(dir) > 0.;
        Some((t, if back { -n } else { n }, i, back))
    }
}

struct GeneralSetup<S: Simd4> {
    o_i: S::F32s,
    o_j: S::F32s,
    o_k: S::F32s,
    shear_i: S::F32s,
    shear_j: S::F32s,
    eo_i: S::F32s,
    eo_j: S::F32s,
    eo_k: S::F32s,
}

// Slab entries are finite and clamped to zero. Clear the sign of -0,
// break ties by lane and move masked lanes behind every live entry.
#[inline(always)]
fn sorted_lanes(mask: u32, times: [f32; 4]) -> [usize; 4] {
    let key = |i: usize| {
        let inactive = u64::from((!mask >> i) & 1);
        (inactive << 33) | (u64::from(times[i].abs().to_bits()) << 2) | i as u64
    };
    let pair = |a: u64, b: u64| (a.min(b), a.max(b));
    let (a, b) = pair(key(0), key(1));
    let (c, d) = pair(key(2), key(3));
    let (a, c) = pair(a, c);
    let (b, d) = pair(b, d);
    let (b, c) = pair(b, c);
    [a, b, c, d].map(|k| (k & 3) as usize)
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

    #[inline(always)]
    fn candidates<
        S: Simd4,
        const K: usize,
        const I: usize,
        const J: usize,
        const EXACT_ORIGIN: bool,
    >(
        &self,
        s: S,
        p: &Packet,
        setup: &GeneralSetup<S>,
    ) -> u32 {
        let d = [self.dir.x, self.dir.y, self.dir.z];
        let rk0 = s.sub(s.load_f32s(&p.v[0][K]), setup.o_k);
        let rk1 = s.sub(s.load_f32s(&p.v[1][K]), setup.o_k);
        let rk2 = s.sub(s.load_f32s(&p.v[2][K]), setup.o_k);
        let [a0, b0, c0] = {
            let r0 = s.sub(s.load_f32s(&p.v[0][I]), setup.o_i);
            let r1 = s.sub(s.load_f32s(&p.v[1][I]), setup.o_i);
            let r2 = s.sub(s.load_f32s(&p.v[2][I]), setup.o_i);
            if d[I] == 0. {
                [r0, r1, r2]
            } else {
                [
                    s.sub(r0, s.mul(rk0, setup.shear_i)),
                    s.sub(r1, s.mul(rk1, setup.shear_i)),
                    s.sub(r2, s.mul(rk2, setup.shear_i)),
                ]
            }
        };
        let [a1, b1, c1] = {
            let r0 = s.sub(s.load_f32s(&p.v[0][J]), setup.o_j);
            let r1 = s.sub(s.load_f32s(&p.v[1][J]), setup.o_j);
            let r2 = s.sub(s.load_f32s(&p.v[2][J]), setup.o_j);
            if d[J] == 0. {
                [r0, r1, r2]
            } else {
                [
                    s.sub(r0, s.mul(rk0, setup.shear_j)),
                    s.sub(r1, s.mul(rk1, setup.shear_j)),
                    s.sub(r2, s.mul(rk2, setup.shear_j)),
                ]
            }
        };
        let x = s.sub(s.mul(a0, b1), s.mul(a1, b0));
        let y = s.sub(s.mul(b0, c1), s.mul(b1, c0));
        let z = s.sub(s.mul(c0, a1), s.mul(c1, a0));

        // Strictly conservative per-packet local cancellation bound: tracks exact origin
        // rounding error plus local projected-coordinate and shear-distance error.
        let m0 = s.max(s.abs(a0), s.max(s.abs(b0), s.abs(c0)));
        let m1 = s.max(s.abs(a1), s.max(s.abs(b1), s.abs(c1)));
        let rk = s.max(s.abs(rk0), s.max(s.abs(rk1), s.abs(rk2)));
        let eps4 = s.splat_f32(4. * f32::EPSILON);
        let eps8 = s.splat_f32(8. * f32::EPSILON);
        let d0 = if EXACT_ORIGIN {
            if d[I] == 0. {
                s.mul(eps4, m0)
            } else {
                s.mul(eps8, s.add(m0, rk))
            }
        } else if d[I] == 0. {
            s.add(setup.eo_i, s.mul(eps4, m0))
        } else {
            s.add(s.add(setup.eo_i, setup.eo_k), s.mul(eps8, s.add(m0, rk)))
        };
        let d1 = if EXACT_ORIGIN {
            if d[J] == 0. {
                s.mul(eps4, m1)
            } else {
                s.mul(eps8, s.add(m1, rk))
            }
        } else if d[J] == 0. {
            s.add(setup.eo_j, s.mul(eps4, m1))
        } else {
            s.add(s.add(setup.eo_j, setup.eo_k), s.mul(eps8, s.add(m1, rk)))
        };
        let cross_err = s.mul(
            s.splat_f32(4.),
            s.add(s.add(s.mul(m0, d1), s.mul(m1, d0)), s.mul(d0, d1)),
        );
        let det_err = s.mul(s.splat_f32(16. * f32::EPSILON), s.mul(m0, m1));
        let eps = s.add(s.splat_f32(1e-20), s.add(cross_err, det_err));

        let mixed = s.mask_and(
            s.cmp_gt(s.max(x, s.max(y, z)), eps),
            s.cmp_lt(s.min(x, s.min(y, z)), s.neg(eps)),
        );
        p.valid & !s.bitmask(mixed)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn candidates_axial<S: Simd4, const I: usize, const J: usize>(
        &self,
        s: S,
        p: &Packet,
        oi: S::F32s,
        oj: S::F32s,
        errors: Option<(S::F32s, S::F32s)>,
    ) -> u32 {
        let a0 = s.sub(s.load_f32s(&p.v[0][I]), oi);
        let a1 = s.sub(s.load_f32s(&p.v[0][J]), oj);
        let b0 = s.sub(s.load_f32s(&p.v[1][I]), oi);
        let b1 = s.sub(s.load_f32s(&p.v[1][J]), oj);
        let c0 = s.sub(s.load_f32s(&p.v[2][I]), oi);
        let c1 = s.sub(s.load_f32s(&p.v[2][J]), oj);
        let x = s.sub(s.mul(a0, b1), s.mul(a1, b0));
        let y = s.sub(s.mul(b0, c1), s.mul(b1, c0));
        let z = s.sub(s.mul(c0, a1), s.mul(c1, a0));
        let m0 = s.max(s.abs(a0), s.max(s.abs(b0), s.abs(c0)));
        let m1 = s.max(s.abs(a1), s.max(s.abs(b1), s.abs(c1)));
        let det_err = s.mul(s.splat_f32(16. * f32::EPSILON), s.mul(m0, m1));
        let eps = if let Some((eo_i, eo_j)) = errors {
            let eps4 = s.splat_f32(4. * f32::EPSILON);
            let d0 = s.add(eo_i, s.mul(eps4, m0));
            let d1 = s.add(eo_j, s.mul(eps4, m1));
            let cross_err = s.mul(
                s.splat_f32(4.),
                s.add(s.add(s.mul(m0, d1), s.mul(m1, d0)), s.mul(d0, d1)),
            );
            s.add(s.splat_f32(1e-20), s.add(cross_err, det_err))
        } else {
            s.add(s.splat_f32(1e-20), det_err)
        };
        let mixed = s.mask_and(
            s.cmp_gt(s.max(x, s.max(y, z)), eps),
            s.cmp_lt(s.min(x, s.min(y, z)), s.neg(eps)),
        );
        p.valid & !s.bitmask(mixed)
    }

    #[inline(always)]
    fn test_packet_mask(
        &mut self,
        p: &Packet,
        meta: &PacketMeta,
        mut mask: u32,
        best: &mut Option<(f64, u32, Vec3)>,
    ) {
        while mask != 0 {
            let l = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if self.back_face_mode == BackFaceMode::IgnoreBackFaces
                && wide(meta.normal(l)).dot(self.dir) > 0.0
            {
                continue;
            }
            let i = p.ids[l];
            if let Some(t) = self.ray.triangle(p.vertices(l))
                && t <= self.limit
                && best.is_none_or(|(_, old, _)| t < self.limit || i < old)
            {
                *best = Some((t, i, meta.normal(l)));
                self.limit = t;
            }
        }
    }

    #[inline(always)]
    fn test_packet_general<const K: usize, const I: usize, const J: usize>(
        &mut self,
        p: &Packet,
        meta: &PacketMeta,
        mut mask: u32,
        best: &mut Option<(f64, u32, Vec3)>,
    ) {
        while mask != 0 {
            let l = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if self.back_face_mode == BackFaceMode::IgnoreBackFaces
                && wide(meta.normal(l)).dot(self.dir) > 0.0
            {
                continue;
            }
            let i = p.ids[l];
            if let Some(t) = self.ray.triangle_packet::<I, J, K>(&p.v, l, self.limit)
                && best.is_none_or(|(_, old, _)| t < self.limit || i < old)
            {
                *best = Some((t, i, meta.normal(l)));
                self.limit = t;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn test_packet_axial<S: Simd4, const I: usize, const J: usize, const K: usize>(
        &mut self,
        s: S,
        p: &Packet,
        meta: &PacketMeta,
        oi: S::F32s,
        oj: S::F32s,
        errors: Option<(S::F32s, S::F32s)>,
        best: &mut Option<(f64, u32, Vec3)>,
    ) {
        let mut mask = self.candidates_axial::<S, I, J>(s, p, oi, oj, errors);
        let dk = [self.dir.x, self.dir.y, self.dir.z][K];
        while mask != 0 {
            let l = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if self.back_face_mode == BackFaceMode::IgnoreBackFaces
                && f64::from(meta.normal[K][l]) * dk > 0.0
            {
                continue;
            }
            let i = p.ids[l];
            if let Some(t) = self.ray.triangle_axial::<I, J, K>(&p.v, l, self.limit)
                && best.is_none_or(|(_, old, _)| t < self.limit || i < old)
            {
                *best = Some((t, i, meta.normal(l)));
                self.limit = t;
            }
        }
    }

    #[cold]
    fn call_accurate<S: Simd4>(mut self, s: S) -> Option<(f64, u32, Vec3)> {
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
                let idx = (id & !LEAF) as usize;
                let p = &tree.packets[idx];
                self.test_packet_mask(p, &tree.packet_meta[idx], p.valid, &mut best);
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

    #[inline(always)]
    fn walk_axial_u16<
        S: Simd4,
        const A1: usize,
        const A2: usize,
        const AXIS: usize,
        const NEGATIVE: bool,
    >(
        mut self,
        s: S,
        base: [f32; 3],
        step: [f32; 3],
    ) -> Option<(f64, u32, Vec3)> {
        let o = [self.origin.x, self.origin.y, self.origin.z];
        let dk = [self.dir.x, self.dir.y, self.dir.z][AXIS];

        let (min_a1, max_a1) = quantize_interval(
            base[A1],
            step[A1],
            self.mesh.accel.inverse[A1],
            narrow_down_f32(o[A1]),
            narrow_up_f32(o[A1]),
        )?;
        let (min_a2, max_a2) = quantize_interval(
            base[A2],
            step[A2],
            self.mesh.accel.inverse[A2],
            narrow_down_f32(o[A2]),
            narrow_up_f32(o[A2]),
        )?;

        let tree = &self.mesh.accel;
        let mut id = tree.axial_entry(AXIS, (min_a1, max_a1), (min_a2, max_a2));
        let mut best = None;
        let oi_f32 = o[A1] as f32;
        let oj_f32 = o[A2] as f32;
        let oi_v = s.splat_f32(oi_f32);
        let oj_v = s.splat_f32(oj_f32);
        let eo_i = narrow_up_f32((o[A1] - f64::from(oi_f32)).abs());
        let eo_j = narrow_up_f32((o[A2] - f64::from(oj_f32)).abs());
        let errors = (eo_i != 0. || eo_j != 0.).then(|| (s.splat_f32(eo_i), s.splat_f32(eo_j)));

        // The guarded tile excludes every sibling along the entire column.
        // The packet test already enforces the original f64 segment limit.
        if id & LEAF != 0 {
            let idx = (id & !LEAF) as usize;
            self.test_packet_axial::<S, A1, A2, AXIS>(
                s,
                &tree.packets[idx],
                &tree.packet_meta[idx],
                oi_v,
                oj_v,
                errors,
                &mut best,
            );
            return best;
        }

        let axis_base = base[AXIS];
        let axis_step = step[AXIS];
        let axis_top = axis_base + axis_step * f32::from(u16::MAX);
        let axis_span = f64::from(axis_top - axis_base).abs()
            + baryx_foundation::math::max_f64(
                f64::from(axis_base).abs(),
                f64::from(axis_top).abs(),
            );
        // Single conservative axial endpoint bound covering both `o + dk * t`
        // and barycentric `t` rounding error for initial quantization and post-hit tightening.
        let axial_end_slack = |limit: f64| -> f64 {
            32.0 * f64::EPSILON * (1.0 + o[AXIS].abs() + (dk * limit).abs() + axis_span)
        };
        let (seg_lo, seg_hi) = if NEGATIVE {
            let slack = axial_end_slack(self.limit);
            let end = if self.limit == 0.0 {
                o[AXIS] - slack
            } else {
                ((o[AXIS] + (dk * self.limit).next_down()).next_down() - slack).next_down()
            };
            (
                narrow_down_f32(end),
                narrow_up_f32((o[AXIS] + slack).next_up()),
            )
        } else {
            let slack = axial_end_slack(self.limit);
            let end = if self.limit == 0.0 {
                o[AXIS] + slack
            } else {
                ((o[AXIS] + (dk * self.limit).next_up()).next_up() + slack).next_up()
            };
            (
                narrow_down_f32((o[AXIS] - slack).next_down()),
                narrow_up_f32(end),
            )
        };
        let (min_k, max_k) = quantize_interval(
            axis_base,
            axis_step,
            self.mesh.accel.inverse[AXIS],
            seg_lo,
            seg_hi,
        )?;

        let mut min_q = [0u16; 3];
        let mut max_q = [0u16; 3];
        min_q[A1] = min_a1;
        max_q[A1] = max_a1;
        min_q[A2] = min_a2;
        max_q[A2] = max_a2;
        min_q[AXIS] = min_k;
        max_q[AXIS] = max_k;

        let mut stack = [(0u16, 0u32); STACK];
        let mut len = 0usize;
        loop {
            if id & LEAF != 0 {
                let idx = (id & !LEAF) as usize;
                let old_limit = self.limit;
                self.test_packet_axial::<S, A1, A2, AXIS>(
                    s,
                    &tree.packets[idx],
                    &tree.packet_meta[idx],
                    oi_v,
                    oj_v,
                    errors,
                    &mut best,
                );
                if len == 0 {
                    return best;
                }
                if self.limit < old_limit && axis_step != 0.0 {
                    let slack = axial_end_slack(self.limit);
                    if NEGATIVE {
                        let end = if self.limit == 0.0 {
                            o[AXIS] - slack
                        } else {
                            ((o[AXIS] + (dk * self.limit).next_down()).next_down() - slack)
                                .next_down()
                        };
                        let lo = narrow_down_f32(end);
                        if lo > axis_top {
                            return best;
                        }
                        min_q[AXIS] = if lo <= axis_base {
                            0
                        } else {
                            Threshold::first_ge(axis_base, axis_step, tree.inverse[AXIS], lo)
                        };
                    } else {
                        let end = if self.limit == 0.0 {
                            o[AXIS] + slack
                        } else {
                            ((o[AXIS] + (dk * self.limit).next_up()).next_up() + slack).next_up()
                        };
                        let hi = narrow_up_f32(end);
                        if hi < axis_base {
                            return best;
                        }
                        max_q[AXIS] = if hi >= axis_top {
                            u16::MAX
                        } else {
                            Threshold::last_le(axis_base, axis_step, tree.inverse[AXIS], hi)
                        };
                    }
                }
            } else {
                let node = &tree.nodes[id as usize];
                let mut mask = s.aabb_overlap_u16x4(&node.planes[0], &node.planes[1], min_q, max_q);
                if mask != 0 {
                    let l = mask.trailing_zeros() as usize;
                    let rest = mask & (mask - 1);
                    if rest == 0 {
                        let child = node.child[l];
                        if child != EMPTY {
                            id = child;
                            continue;
                        }
                    } else {
                        let keys = if NEGATIVE {
                            node.planes[1][AXIS]
                        } else {
                            node.planes[0][AXIS]
                        };
                        if rest.is_power_of_two() {
                            let r = rest.trailing_zeros() as usize;
                            let l_nearer = if NEGATIVE {
                                keys[l] > keys[r]
                            } else {
                                keys[l] < keys[r]
                            };
                            let (near, far) = if l_nearer { (l, r) } else { (r, l) };
                            let near_child = node.child[near];
                            if near_child != EMPTY {
                                let far_child = node.child[far];
                                if far_child != EMPTY {
                                    stack[len] = (keys[far], far_child);
                                    len += 1;
                                }
                                id = near_child;
                                continue;
                            }
                            let far_child = node.child[far];
                            if far_child != EMPTY {
                                id = far_child;
                                continue;
                            }
                        } else {
                            let base_len = len;
                            while mask != 0 {
                                let lane = mask.trailing_zeros() as usize;
                                mask &= mask - 1;
                                let child = node.child[lane];
                                if child == EMPTY {
                                    continue;
                                }
                                let key = keys[lane];
                                let mut pos = len;
                                if NEGATIVE {
                                    while pos > base_len && stack[pos - 1].0 > key {
                                        stack[pos] = stack[pos - 1];
                                        pos -= 1;
                                    }
                                } else {
                                    while pos > base_len && stack[pos - 1].0 < key {
                                        stack[pos] = stack[pos - 1];
                                        pos -= 1;
                                    }
                                }
                                stack[pos] = (key, child);
                                len += 1;
                            }
                        }
                    }
                }
            }
            loop {
                if len == 0 {
                    return best;
                }
                len -= 1;
                let (entry, child) = stack[len];
                let keep = if NEGATIVE {
                    entry >= min_q[AXIS]
                } else {
                    entry <= max_q[AXIS]
                };
                if keep {
                    id = child;
                    break;
                }
            }
        }
    }

    #[inline(always)]
    fn walk_subtree<
        S: Simd4,
        const K: usize,
        const I: usize,
        const J: usize,
        const EXACT_ORIGIN: bool,
    >(
        &mut self,
        s: S,
        start_id: u32,
        setup: &GeneralSetup<S>,
        children: &impl Fn(&Node, S::F32s) -> (u32, S::F32s),
        best: &mut Option<(f64, u32, Vec3)>,
    ) {
        let tree = &self.mesh.accel;
        if start_id & LEAF != 0 {
            let idx = (start_id & !LEAF) as usize;
            let p = &tree.packets[idx];
            let mask = self.candidates::<S, K, I, J, EXACT_ORIGIN>(s, p, setup);
            if mask != 0 {
                self.test_packet_general::<K, I, J>(p, &tree.packet_meta[idx], mask, best);
            }
            return;
        }
        // Three deferred siblings per level fit even at maximum build depth.
        let mut stack = [(0.0_f32, 0u32); STACK];
        let mut len = 0usize;
        let mut id = start_id;
        let mut limit_f32 = narrow_up_f32(self.limit);
        let mut limit_v = s.splat_f32(limit_f32);

        loop {
            if id & LEAF != 0 {
                let idx = (id & !LEAF) as usize;
                let p = &tree.packets[idx];
                let mask = self.candidates::<S, K, I, J, EXACT_ORIGIN>(s, p, setup);
                if mask != 0 {
                    let old_limit = self.limit;
                    self.test_packet_general::<K, I, J>(p, &tree.packet_meta[idx], mask, best);
                    if self.limit < old_limit {
                        limit_f32 = narrow_up_f32(self.limit);
                        limit_v = s.splat_f32(limit_f32);
                    }
                }
            } else {
                let node = &tree.nodes[id as usize];
                let (mask, near) = children(node, limit_v);
                // Some unused quantized slots can intersect a zero coordinate.
                // Never descend through the EMPTY sentinel.
                if mask != 0 {
                    let l = mask.trailing_zeros() as usize;
                    let rest = mask & (mask - 1);
                    if rest == 0 {
                        let child = node.child[l];
                        if child != EMPTY {
                            id = child;
                            continue;
                        }
                    } else {
                        let mut times = [0.0_f32; 4];
                        s.store_f32s(near, &mut times);
                        if rest.is_power_of_two() {
                            let r = rest.trailing_zeros() as usize;
                            let (near_l, far_l) = if times[l] < times[r] { (l, r) } else { (r, l) };
                            if node.child[near_l] != EMPTY {
                                if node.child[far_l] != EMPTY {
                                    stack[len] = (times[far_l], node.child[far_l]);
                                    len += 1;
                                }
                                id = node.child[near_l];
                                continue;
                            }
                            if node.child[far_l] != EMPTY {
                                id = node.child[far_l];
                                continue;
                            }
                        } else {
                            let order = sorted_lanes(mask, times);
                            // Push far to near so the lowest lane wins equal entries.
                            for lane in order.into_iter().take(mask.count_ones() as usize).rev() {
                                let child = node.child[lane];
                                if child != EMPTY {
                                    stack[len] = (times[lane], child);
                                    len += 1;
                                }
                            }
                        }
                    }
                }
            }
            loop {
                if len == 0 {
                    return;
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

    #[inline(always)]
    fn walk_fast<
        S: Simd4,
        const K: usize,
        const I: usize,
        const J: usize,
        const EXACT_ORIGIN: bool,
    >(
        mut self,
        s: S,
        entry: ObliqueEntry,
        setup: &GeneralSetup<S>,
        children: impl Fn(&Node, S::F32s) -> (u32, S::F32s),
    ) -> Option<(f64, u32, Vec3)> {
        let mut best = None;
        match entry {
            ObliqueEntry::Single(id) => {
                self.walk_subtree::<S, K, I, J, EXACT_ORIGIN>(s, id, setup, &children, &mut best);
            }
            ObliqueEntry::Split {
                near,
                far,
                t_split_min,
            } => {
                self.walk_subtree::<S, K, I, J, EXACT_ORIGIN>(s, near, setup, &children, &mut best);
                if self.limit >= t_split_min {
                    self.walk_subtree::<S, K, I, J, EXACT_ORIGIN>(
                        s, far, setup, &children, &mut best,
                    );
                }
            }
        }
        best
    }

    #[inline(always)]
    fn dispatch_walk_fast<S: Simd4>(
        self,
        s: S,
        entry: ObliqueEntry,
        exact_origin: bool,
        setup: &GeneralSetup<S>,
        children: impl Fn(&Node, S::F32s) -> (u32, S::F32s),
    ) -> Option<(f64, u32, Vec3)> {
        match (self.axis, exact_origin) {
            (0, true) => self.walk_fast::<S, 0, 1, 2, true>(s, entry, setup, children),
            (0, false) => self.walk_fast::<S, 0, 1, 2, false>(s, entry, setup, children),
            (1, true) => self.walk_fast::<S, 1, 2, 0, true>(s, entry, setup, children),
            (1, false) => self.walk_fast::<S, 1, 2, 0, false>(s, entry, setup, children),
            (_, true) => self.walk_fast::<S, 2, 0, 1, true>(s, entry, setup, children),
            (_, false) => self.walk_fast::<S, 2, 0, 1, false>(s, entry, setup, children),
        }
    }
}

impl Simd4Dispatch for Cast<'_> {
    type Output = Option<(f64, u32, Vec3)>;

    #[inline(always)]
    fn call<S: Simd4>(self, s: S) -> Self::Output {
        if self.accurate {
            return self.call_accurate(s);
        }
        let tree = &self.mesh.accel;
        let [a1, a2] = self.transverse;
        let axis = self.axis;
        let d = [self.dir.x, self.dir.y, self.dir.z];
        let quant = tree.fast_quant_params();

        if d[a1] == 0.
            && d[a2] == 0.
            && let Some((base, step)) = quant
        {
            return match (axis, d[axis] < 0.) {
                (0, true) => self.walk_axial_u16::<S, 1, 2, 0, true>(s, base, step),
                (0, false) => self.walk_axial_u16::<S, 1, 2, 0, false>(s, base, step),
                (1, true) => self.walk_axial_u16::<S, 2, 0, 1, true>(s, base, step),
                (1, false) => self.walk_axial_u16::<S, 2, 0, 1, false>(s, base, step),
                (_, true) => self.walk_axial_u16::<S, 0, 1, 2, true>(s, base, step),
                (_, false) => self.walk_axial_u16::<S, 0, 1, 2, false>(s, base, step),
            };
        }

        let o = [self.origin.x, self.origin.y, self.origin.z];
        // Root-AABB `[t_enter, t_exit]` clip: fast miss reject and tight oblique footprint.
        let (t_enter, t_exit) = tree.clip_root_ray(self.origin, self.dir, self.limit)?;

        let o_f32 = [o[0] as f32, o[1] as f32, o[2] as f32];
        let eo = core::array::from_fn::<f32, 3, _>(|k| {
            narrow_up_f32((o[k] - f64::from(o_f32[k])).abs())
        });
        let exact_origin = eo == [0.0; 3];
        let setup = GeneralSetup {
            o_i: s.splat_f32(o_f32[a1]),
            o_j: s.splat_f32(o_f32[a2]),
            o_k: s.splat_f32(o_f32[axis]),
            shear_i: s.splat_f32((d[a1] / d[axis]) as f32),
            shear_j: s.splat_f32((d[a2] / d[axis]) as f32),
            eo_i: s.splat_f32(eo[a1]),
            eo_j: s.splat_f32(eo[a2]),
            eo_k: s.splat_f32(eo[axis]),
        };
        let pad = core::array::from_fn::<f32, 3, _>(|k| {
            (self.extent[k] + o[k].abs() as f32) * (16. * f32::EPSILON) + 1e-20
        });

        // Pre-folded `(scale, bias_near, bias_far)` with sign-selected near/far slabs
        // when the quantized grid is in fast f32 range and all affine factors stay finite.
        if let Some((base, step)) = quant {
            let entry = tree.oblique_entry(self.origin, self.dir, t_enter, t_exit, base, step)?;
            let mut scale_f = [0.0_f32; 3];
            let mut bias_near_f = [0.0_f32; 3];
            let mut bias_far_f = [0.0_f32; 3];
            let mut min_q_zero = [0u16; 3];
            let mut max_q_zero = [u16::MAX; 3];
            let mut ok = true;
            for k in 0..3 {
                if d[k] == 0. {
                    let (lo_q, hi_q) = quantize_interval(
                        base[k],
                        step[k],
                        self.mesh.accel.inverse[k],
                        narrow_down_f32(o[k]),
                        narrow_up_f32(o[k]),
                    )?;
                    min_q_zero[k] = lo_q;
                    max_q_zero[k] = hi_q;
                } else {
                    let scale_64 = f64::from(step[k]) / d[k];
                    let sc = scale_64 as f32;
                    let scale_err = (f64::from(sc) - scale_64).abs() * 65535.0;
                    let base_t = (f64::from(base[k]) - o[k]) / d[k];
                    let max_t_mag = f64::from(sc.abs()) * 65535.0 + base_t.abs();
                    let t_pad = (f64::from(pad[k]) / d[k].abs())
                        + scale_err
                        + max_t_mag * (8. * f64::from(f32::EPSILON))
                        + 1e-20;
                    let b_near = narrow_down_f32(base_t - t_pad);
                    let b_far = narrow_up_f32(base_t + t_pad);
                    let max_eval = sc.abs() * 65535.0 + max_f32(b_near.abs(), b_far.abs());
                    if !(sc.is_finite()
                        && b_near.is_finite()
                        && b_far.is_finite()
                        && max_eval.is_finite())
                    {
                        ok = false;
                        break;
                    }
                    scale_f[k] = sc;
                    bias_near_f[k] = b_near;
                    bias_far_f[k] = b_far;
                }
            }
            if ok {
                let scale_v = scale_f.map(|v| s.splat_f32(v));
                let bias_near_v = bias_near_f.map(|v| s.splat_f32(v));
                let bias_far_v = bias_far_f.map(|v| s.splat_f32(v));
                let zero_v = s.splat_f32(0.);
                let near_plane = d.map(|v| usize::from(v < 0.));
                let far_plane = near_plane.map(|i| i ^ 1);
                let slab = |node: &Node, k: usize| {
                    let near = s.load_u16x4_f32(&node.planes[near_plane[k]][k]);
                    let far = s.load_u16x4_f32(&node.planes[far_plane[k]][k]);
                    (
                        s.add(s.mul(near, scale_v[k]), bias_near_v[k]),
                        s.add(s.mul(far, scale_v[k]), bias_far_v[k]),
                    )
                };
                // Axial rays returned above. At most one slab is parallel,
                // so select the two moving axes once outside the traversal.
                if let Some(k) = d.iter().position(|&v| v == 0.) {
                    let i = (k + 1) % 3;
                    let j = (k + 2) % 3;
                    let min_q = s.splat_f32(f32::from(min_q_zero[k]));
                    let max_q = s.splat_f32(f32::from(max_q_zero[k]));
                    let children = |node: &Node, limit_v: S::F32s| {
                        let lo = s.load_u16x4_f32(&node.planes[0][k]);
                        let hi = s.load_u16x4_f32(&node.planes[1][k]);
                        let inside = s.mask_and(s.cmp_le(lo, max_q), s.cmp_ge(hi, min_q));
                        let (ni, fi) = slab(node, i);
                        let (nj, fj) = slab(node, j);
                        let near = s.max(zero_v, s.max(ni, nj));
                        let far = s.min(limit_v, s.min(fi, fj));
                        let mask = s.bitmask(s.mask_and(s.cmp_le(near, far), inside));
                        (mask, near)
                    };
                    return match self.axis {
                        0 => self.walk_fast::<S, 0, 1, 2, false>(s, entry, &setup, children),
                        1 => self.walk_fast::<S, 1, 2, 0, false>(s, entry, &setup, children),
                        _ => self.walk_fast::<S, 2, 0, 1, false>(s, entry, &setup, children),
                    };
                }
                return self.dispatch_walk_fast(s, entry, exact_origin, &setup, |node, limit_v| {
                    let (nx, fx) = slab(node, 0);
                    let (ny, fy) = slab(node, 1);
                    let (nz, fz) = slab(node, 2);
                    let near = s.max(s.max(zero_v, nx), s.max(ny, nz));
                    let far = s.min(s.min(limit_v, fx), s.min(fy, fz));
                    (s.bitmask(s.cmp_le(near, far)), near)
                });
            }
        }

        self.call_accurate(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{sync::Arc, vec, vec::Vec};
    use baryx_foundation::math::Aabb3;

    #[test]
    fn sorting_network_matches_stable_slab_order() {
        for mask in [7_u32, 11, 13, 14, 15] {
            for code in 0..625 {
                let times = core::array::from_fn(|i| {
                    [-0.0_f32, 0., 1., 1.0_f32.next_up(), f32::MAX][code / 5usize.pow(i as u32) % 5]
                });
                let mut expected = [0, 1, 2, 3];
                expected.sort_by_key(|&i| (mask & (1 << i) == 0, times[i].abs().to_bits()));
                assert_eq!(sorted_lanes(mask, times), expected);
            }
        }
    }

    #[test]
    fn oblique_and_axial_mesh_rays_match_general_walker_and_simd_modes() {
        // 32x32 wavy terrain (2048 triangles, > 500 QBVH nodes) exercises top-level BFS packing,
        // axial u16 traversal, oblique pre-folded slabs, tight local eps, and cooked roundtrip.
        let n = 33usize;
        let mut verts = Vec::with_capacity(n * n);
        let mut idx = Vec::with_capacity((n - 1) * (n - 1) * 2 + 2);
        for z in 0..n {
            for x in 0..n {
                let fx = x as f32 - 16.0;
                let fz = z as f32 - 16.0;
                let y = ((x * 7 + z * 13) % 11) as f32 * 0.15;
                verts.push(Vec3::new(fx, y, fz));
            }
        }
        // Prepend a degenerate triangle to exercise compacted `originals` too.
        idx.push([0, 0, 1]);
        for z in 0..(n - 1) {
            for x in 0..(n - 1) {
                let i = (z * n + x) as u32;
                let j = ((z + 1) * n + x) as u32;
                idx.push([i, j, i + 1]);
                idx.push([i + 1, j, j + 1]);
            }
        }
        let mesh = Arc::new(TriMesh3d::try_new(verts, idx).unwrap());
        let cooked = crate::CookedMeshBlob::cook(&mesh)
            .verify_and_load()
            .unwrap();
        assert_eq!(cooked.accel.nodes, mesh.accel.nodes);

        let shape = crate::Shape3d::TriMesh(mesh.clone());
        let rays = [
            (
                DVec3::new(0.25, 10.0, 0.75),
                Vec3::new(0.0, -1.0, 0.0),
                20.0,
            ),
            (
                DVec3::new(0.250_000_1, -5.0, 0.750_000_2),
                Vec3::new(0.0, 1.0, 0.0),
                20.0,
            ),
            (DVec3::new(-20.0, 0.5, 3.0), Vec3::new(1.0, 0.0, 0.0), 40.0),
            (DVec3::new(20.0, 0.5, -3.0), Vec3::new(-1.0, 0.0, 0.0), 40.0),
            (DVec3::new(2.0, 0.5, -20.0), Vec3::new(0.0, 0.0, 1.0), 40.0),
            (DVec3::new(-2.0, 0.5, 20.0), Vec3::new(0.0, 0.0, -1.0), 40.0),
            // Oblique rays (3D diagonal and 2D diagonal with one zero component)
            (
                DVec3::new(-10.0, 8.0, -9.0),
                Vec3::new(0.55, -0.7, 0.45),
                35.0,
            ),
            (
                DVec3::new(11.3, 6.0, -7.2),
                Vec3::new(-0.4, -0.8, 0.3),
                35.0,
            ),
            (
                DVec3::new(-5.125, 5.0, 1.25),
                Vec3::new(0.6, -0.8, 0.0),
                30.0,
            ),
            (DVec3::new(0.0, 5.0, -8.5), Vec3::new(0.0, -0.7, 0.7), 30.0),
        ];

        for &(origin, dir, limit) in &rays {
            for face in [
                BackFaceMode::CollideWithBackFaces,
                BackFaceMode::IgnoreBackFaces,
            ] {
                let mut expected = None;
                crate::visit_surface_ray_3d_with_mode(
                    &shape,
                    Transform3::IDENTITY,
                    origin,
                    dir,
                    limit,
                    face,
                    |t, n, id, b| {
                        if expected.is_none_or(|(ot, _, oi, _)| (t, id) < (ot, oi)) {
                            expected = Some((t, n, id, b));
                        }
                    },
                );
                let bits = |(t, n, id, b): (f64, Vec3, u32, bool)| {
                    (t.to_bits(), [n.x, n.y, n.z].map(f32::to_bits), id, b)
                };
                for mode in [
                    SimdMode::Scalar4,
                    SimdMode::Wide4,
                    SimdMode::Auto,
                    #[cfg(target_arch = "x86_64")]
                    SimdMode::Avx2,
                ] {
                    let got = mesh.closest_ray_f64_with_mode(
                        Transform3::IDENTITY,
                        origin,
                        dir,
                        limit,
                        face,
                        mode,
                    );
                    assert_eq!(
                        got.map(bits),
                        expected.map(bits),
                        "mismatch for origin={origin:?} dir={dir:?} face={face:?} mode={mode:?}"
                    );
                }
            }
        }

        // Verify `overlaps_local_aabb` early-out agrees with `visit_packets(..., plane=true)`.
        for area in [
            Aabb3::new(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 2.0, 1.0)),
            Aabb3::new(Vec3::new(-1.0, 5.0, -1.0), Vec3::new(1.0, 6.0, 1.0)),
            Aabb3::new(Vec3::new(50.0, 0.0, 50.0), Vec3::new(51.0, 1.0, 51.0)),
        ] {
            let mut any = false;
            mesh.visit_packets(area, SimdMode::Scalar4, true, None, |_| any = true);
            assert_eq!(mesh.overlaps_local_aabb(area, SimdMode::Scalar4), any);
            assert_eq!(mesh.overlaps_local_aabb(area, SimdMode::Wide4), any);
        }
    }

    #[test]
    fn uncompacted_surface_by_subshape_matches_materials() {
        let mesh = TriMesh3d::try_new(
            vec![Vec3::ZERO, Vec3::Z, Vec3::X, Vec3::Z + Vec3::X],
            vec![[0, 1, 2], [2, 1, 3]],
        )
        .unwrap()
        .with_triangle_materials(vec![11, 22])
        .unwrap();
        assert_eq!(mesh.surface_by_subshape(0), Some((Vec3::Y, 11)));
        assert_eq!(mesh.surface_by_subshape(1), Some((Vec3::Y, 22)));
        assert_eq!(mesh.surface_by_subshape(2), None);
        assert_eq!(mesh.surface_by_subshape(u32::MAX), None);
    }

    #[test]
    fn axial_shared_edge_tiebreak_and_zero_distance_sign_parity() {
        // 5-triangle mesh where SAH places face 0 in lane 0 and faces 1..4 in lane 1;
        // shared edge at z=0 ties at t=6.999999999999998 and face 0 must win (and remain
        // reachable on inclusive re-query at that exact t).
        let verts = vec![
            Vec3::new(0.0, -1.0, 2.0),
            Vec3::new(5.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 2.0),
            Vec3::new(0.0, 0.125, 0.0),
            Vec3::new(5.0, 0.125, 0.0),
            Vec3::new(0.0, 0.25, 0.0),
            Vec3::new(5.0, 0.25, 0.0),
            Vec3::new(0.0, 0.375, 0.0),
            Vec3::new(5.0, 0.375, 0.0),
        ];
        let idx = vec![[0, 1, 2], [3, 2, 1], [3, 4, 5], [3, 6, 7], [3, 8, 9]];
        let mesh = Arc::new(
            TriMesh3d::try_new(verts, idx)
                .unwrap()
                .with_triangle_materials(vec![10, 20, 30, 40, 50])
                .unwrap(),
        );
        let shape = crate::Shape3d::TriMesh(mesh.clone());
        let origin = DVec3::new(0.4, 0.0, -7.0);
        let dir = Vec3::Z;
        let face = BackFaceMode::CollideWithBackFaces;
        let mut oracle = None;
        crate::visit_surface_ray_3d_with_mode(
            &shape,
            Transform3::IDENTITY,
            origin,
            dir,
            10.0,
            face,
            |t, n, id, b| {
                if oracle.is_none_or(|(ot, _, oi, _)| (t, id) < (ot, oi)) {
                    oracle = Some((t, n, id, b));
                }
            },
        );
        let (expected_t, _, expected_id, _) = oracle.expect("oracle hit");
        assert_eq!(expected_id, 0);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            let hit = mesh
                .closest_ray_f64_with_mode(Transform3::IDENTITY, origin, dir, 10.0, face, mode)
                .expect("axial hit");
            assert_eq!(hit.2, 0, "face 0 must win shared-edge tie");
            assert_eq!(hit.0.to_bits(), expected_t.to_bits());
            // Inclusive re-query at the exact returned `t` must still find face 0.
            let requery = mesh
                .closest_ray_f64_with_mode(Transform3::IDENTITY, origin, dir, hit.0, face, mode)
                .expect("inclusive requery hit");
            assert_eq!(requery.2, 0);
            assert_eq!(requery.0.to_bits(), hit.0.to_bits());
        }

        // Zero-distance hit with `-0.0` transverse direction must yield canonical `+0.0`
        // across both axial (`limit = 1.0`) and general (`limit = 1e31`) paths.
        let single = TriMesh3d::try_new(
            vec![
                Vec3::new(-1.0, -1.0, -1.0),
                Vec3::new(-1.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
            ],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let neg_zero_dir = Vec3::new(0.0, -0.0, -1.0);
        let fast = single
            .closest_ray_f64_with_mode(
                Transform3::IDENTITY,
                DVec3::ZERO,
                neg_zero_dir,
                1.0,
                face,
                SimdMode::Wide4,
            )
            .expect("zero-dist fast hit");
        let acc = single
            .closest_ray_f64_with_mode(
                Transform3::IDENTITY,
                DVec3::ZERO,
                neg_zero_dir,
                1.0e31,
                face,
                SimdMode::Wide4,
            )
            .expect("zero-dist accurate hit");
        assert_eq!(fast.0.to_bits(), 0.0_f64.to_bits());
        assert_eq!(acc.0.to_bits(), 0.0_f64.to_bits());
    }
}
