//! Wide-SIMD 2D contact warm-start, speculative push, velocity solve, and 2x2 block LCP kernels.

use super::*;

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn push_single<S: Simd>(
    s: S,
    n_mass: S::F32s,
    ms: S::F32s,
    vn: S::F32s,
    vb: S::F32s,
    is: S::F32s,
    old: S::F32s,
) -> S::F32s {
    s.max(
        s.sub(
            s.mul(s.neg(n_mass), s.add(s.mul(ms, vn), vb)),
            s.mul(is, old),
        ),
        s.neg(old),
    )
}

#[inline(always)]
fn relax_single<S: Simd>(s: S, n_mass: S::F32s, vn: S::F32s, sb: S::F32s, old: S::F32s) -> S::F32s {
    s.max(s.mul(s.neg(n_mass), s.add(vn, sb)), s.neg(old))
}

#[inline(always)]
fn accumulate<S: Simd>(
    s: S,
    point: &mut SimdContactPoint2d,
    off: usize,
    old: S::F32s,
    delta: S::F32s,
) -> S::F32s {
    let next = s.add(old, delta);
    let total = s.add(s.load_f32s(&point.total_normal_impulse[off..]), delta);
    s.store_f32s(next, &mut point.normal_impulse[off..]);
    s.store_f32s(total, &mut point.total_normal_impulse[off..]);
    next
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn solve_friction_point<S: Simd>(
    s: S,
    pt: &mut SimdContactPoint2d,
    off: usize,
    n_imp: S::F32s,
    tx: S::F32s,
    ty: S::F32s,
    friction: S::F32s,
    tangent_speed: S::F32s,
    m_a: S::F32s,
    m_ay: S::F32s,
    i_a: S::F32s,
    m_b: S::F32s,
    m_by: S::F32s,
    i_b: S::F32s,
    v_ax: &mut S::F32s,
    v_ay: &mut S::F32s,
    w_a: &mut S::F32s,
    v_bx: &mut S::F32s,
    v_by: &mut S::F32s,
    w_b: &mut S::F32s,
) {
    let rax = s.load_f32s(&pt.r_ax[off..]);
    let ray = s.load_f32s(&pt.r_ay[off..]);
    let rbx = s.load_f32s(&pt.r_bx[off..]);
    let rby = s.load_f32s(&pt.r_by[off..]);
    let rt_a = s.sub(s.mul(rax, ty), s.mul(ray, tx));
    let rt_b = s.sub(s.mul(rbx, ty), s.mul(rby, tx));

    let dvx = s.sub(*v_bx, *v_ax);
    let dvy = s.sub(*v_by, *v_ay);
    let vtc = s.sub(s.add(s.mul(dvx, tx), s.mul(dvy, ty)), tangent_speed);
    let vt = s.sub(s.add(vtc, s.mul(*w_b, rt_b)), s.mul(*w_a, rt_a));

    let t_mass = s.load_f32s(&pt.tangent_mass[off..]);
    let old_t = s.load_f32s(&pt.tangent_impulse[off..]);
    let max_f = s.mul(friction, n_imp);
    let cand_t = s.sub(old_t, s.mul(t_mass, vt));
    let next_t = s.min(s.max(cand_t, s.neg(max_f)), max_f);
    let d_t = s.sub(next_t, old_t);
    s.store_f32s(next_t, &mut pt.tangent_impulse[off..]);

    let px = s.mul(d_t, tx);
    let py = s.mul(d_t, ty);
    *v_ax = s.sub(*v_ax, s.mul(m_a, px));
    *v_ay = s.sub(*v_ay, s.mul(m_ay, py));
    *w_a = s.sub(*w_a, s.mul(i_a, s.mul(d_t, rt_a)));
    *v_bx = s.add(*v_bx, s.mul(m_b, px));
    *v_by = s.add(*v_by, s.mul(m_by, py));
    *w_b = s.add(*w_b, s.mul(i_b, s.mul(d_t, rt_b)));
}

/// Apply the previous substep's normal, tangent and rolling impulses together.
pub(super) struct WarmStart2dKernel<'a> {
    pub(super) static_a: bool,
    pub(super) static_b: bool,
    pub(super) slice: DisjointColorSlice<'a, BodyState2d, SimdContactBatch2d, WIDE>,
}

impl SimdDispatch for WarmStart2dKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(mut self, s: S) {
        visit_contacts(
            &mut self.slice,
            self.static_a,
            self.static_b,
            #[inline(always)]
            |batch, sa, sb| {
                let [mut vax, mut vay, mut wa] = gather_velocity(sa.as_ref(), batch.lane_count);
                let [mut vbx, mut vby, mut wb] = gather_velocity(sb.as_ref(), batch.lane_count);

                let mut off = 0usize;
                while off < batch.lane_count as usize {
                    let mut v_ax = s.load_f32s(&vax[off..]);
                    let mut v_ay = s.load_f32s(&vay[off..]);
                    let mut w_a = s.load_f32s(&wa[off..]);
                    let mut v_bx = s.load_f32s(&vbx[off..]);
                    let mut v_by = s.load_f32s(&vby[off..]);
                    let mut w_b = s.load_f32s(&wb[off..]);

                    let nx = s.load_f32s(&batch.normal_x[off..]);
                    let ny = s.load_f32s(&batch.normal_y[off..]);

                    let m_a = s.load_f32s(&batch.inv_mass_ax[off..]);
                    let m_ay = if batch.isotropic {
                        m_a
                    } else {
                        s.load_f32s(&batch.inv_mass_ay[off..])
                    };
                    let i_a = s.load_f32s(&batch.inv_i_a[off..]);
                    let m_b = s.load_f32s(&batch.inv_mass_bx[off..]);
                    let m_by = if batch.isotropic {
                        m_b
                    } else {
                        s.load_f32s(&batch.inv_mass_by[off..])
                    };
                    let i_b = s.load_f32s(&batch.inv_i_b[off..]);

                    let count = batch.point_count();
                    for pt in &mut batch.points[..count] {
                        let pn = s.load_f32s(&pt.normal_impulse[off..]);
                        let prev_tot = s.load_f32s(&pt.total_normal_impulse[off..]);
                        s.store_f32s(s.add(prev_tot, pn), &mut pt.total_normal_impulse[off..]);

                        let tangent = s.load_f32s(&pt.tangent_impulse[off..]);
                        let px = s.add(s.mul(pn, nx), s.mul(tangent, ny));
                        let py = s.sub(s.mul(pn, ny), s.mul(tangent, nx));

                        let rax = s.load_f32s(&pt.r_ax[off..]);
                        let ray = s.load_f32s(&pt.r_ay[off..]);
                        let rbx = s.load_f32s(&pt.r_bx[off..]);
                        let rby = s.load_f32s(&pt.r_by[off..]);

                        let cross_a = s.sub(s.mul(rax, py), s.mul(ray, px));
                        let cross_b = s.sub(s.mul(rbx, py), s.mul(rby, px));

                        v_ax = s.sub(v_ax, s.mul(m_a, px));
                        v_ay = s.sub(v_ay, s.mul(m_ay, py));
                        w_a = s.sub(w_a, s.mul(i_a, cross_a));

                        v_bx = s.add(v_bx, s.mul(m_b, px));
                        v_by = s.add(v_by, s.mul(m_by, py));
                        w_b = s.add(w_b, s.mul(i_b, cross_b));
                    }

                    if batch.needs_rolling {
                        let roll = s.load_f32s(&batch.rolling_impulse[off..]);
                        w_a = s.sub(w_a, s.mul(i_a, roll));
                        w_b = s.add(w_b, s.mul(i_b, roll));
                    }
                    if sa.is_some() {
                        s.store_f32s(v_ax, &mut vax[off..]);
                        s.store_f32s(v_ay, &mut vay[off..]);
                        s.store_f32s(w_a, &mut wa[off..]);
                    }
                    if sb.is_some() {
                        s.store_f32s(v_bx, &mut vbx[off..]);
                        s.store_f32s(v_by, &mut vby[off..]);
                        s.store_f32s(w_b, &mut wb[off..]);
                    }
                    off += S::LANES;
                }
                scatter(sa, &vax, &vay, &wa);
                scatter(sb, &vbx, &vby, &wb);
            },
        );
    }
}

/// Branchless exact 2×2 SPD LCP solver for `K * x - b >= 0, x >= 0, x^T (K*x - b) = 0`,
/// matching Box2D's 4-case active-set block solver with explicit `empty` detection and sequential
/// Gauss-Seidel fallback so `f32` boundary rounding never silently zeroes both normal impulses.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_block_lcp_2x2_simd<S: Simd>(
    s: S,
    k00: S::F32s,
    k01: S::F32s,
    k11: S::F32s,
    inv_k00: S::F32s,
    inv_k11: S::F32s,
    inv_det: S::F32s,
    b0: S::F32s,
    b1: S::F32s,
) -> (S::F32s, S::F32s) {
    let zero = s.splat_f32(0.0);

    // Case 1: both contact points active (`x0 >= 0 && x1 >= 0`).
    let c1_x0 = s.mul(s.sub(s.mul(k11, b0), s.mul(k01, b1)), inv_det);
    let c1_x1 = s.mul(s.sub(s.mul(k00, b1), s.mul(k01, b0)), inv_det);
    let ok1 = s.mask_and(s.cmp_ge(c1_x0, zero), s.cmp_ge(c1_x1, zero));

    if !s.any_true(s.mask_not(ok1)) {
        return (c1_x0, c1_x1);
    }

    // Case 2: only point 0 active (`x1 = 0`, `x0 >= 0`, `k01 * x0 - b1 >= 0`).
    let c2_x0 = s.mul(b0, inv_k00);
    let ok2 = s.mask_and(
        s.cmp_ge(c2_x0, zero),
        s.cmp_ge(s.sub(s.mul(k01, c2_x0), b1), zero),
    );

    // Case 3: only point 1 active (`x0 = 0`, `x1 >= 0`, `k01 * x1 - b0 >= 0`).
    let c3_x1 = s.mul(b1, inv_k11);
    let ok3 = s.mask_and(
        s.cmp_ge(c3_x1, zero),
        s.cmp_ge(s.sub(s.mul(k01, c3_x1), b0), zero),
    );

    // Case 4: both inactive (`b0 <= 0 && b1 <= 0`).
    let empty = s.mask_and(s.cmp_le(b0, zero), s.cmp_le(b1, zero));
    let solved = s.mask_or(empty, s.mask_or(ok1, s.mask_or(ok2, ok3)));

    // Priority select: Case 1 -> Case 2 -> Case 3 -> Case 4 (0, 0).
    let x1_34 = s.select(ok3, c3_x1, zero);
    let x0_234 = s.select(ok2, c2_x0, zero);
    let x1_234 = s.select(ok2, zero, x1_34);
    let mut x0 = s.select(ok1, c1_x0, x0_234);
    let mut x1 = s.select(ok1, c1_x1, x1_234);

    // Rounding hole fallback: sequential projected Gauss-Seidel never drops support to (0, 0).
    if s.any_true(s.mask_not(solved)) {
        let fb_x0 = s.max_zero(c2_x0);
        let fb_x1 = s.max_zero(s.mul(s.sub(b1, s.mul(k01, fb_x0)), inv_k11));
        x0 = s.select(solved, x0, fb_x0);
        x1 = s.select(solved, x1, fb_x1);
    }
    (x0, x1)
}

/// Scalar 2×2 SPD LCP matching [`solve_block_lcp_2x2_simd`] bit-for-bit for two-point restitution.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_block_lcp_2x2_scalar(
    k00: f32,
    k01: f32,
    k11: f32,
    inv_k00: f32,
    inv_k11: f32,
    inv_det: f32,
    b0: f32,
    b1: f32,
) -> (f32, f32) {
    let c1_x0 = ((k11 * b0) - (k01 * b1)) * inv_det;
    let c1_x1 = ((k00 * b1) - (k01 * b0)) * inv_det;
    if c1_x0 >= 0.0 && c1_x1 >= 0.0 {
        return (c1_x0, c1_x1);
    }
    let c2_x0 = b0 * inv_k00;
    if c2_x0 >= 0.0 && ((k01 * c2_x0) - b1) >= 0.0 {
        return (c2_x0, 0.0);
    }
    let c3_x1 = b1 * inv_k11;
    if c3_x1 >= 0.0 && ((k01 * c3_x1) - b0) >= 0.0 {
        return (0.0, c3_x1);
    }
    if b0 <= 0.0 && b1 <= 0.0 {
        return (0.0, 0.0);
    }
    let fb_x0 = max_f32(c2_x0, 0.0);
    let fb_x1 = max_f32((b1 - (k01 * fb_x0)) * inv_k11, 0.0);
    (fb_x0, fb_x1)
}

pub(super) struct PushContacts2dKernel<'a> {
    pub(super) cold: &'a [ColdContactBatch2d],
    pub(super) static_a: bool,
    pub(super) static_b: bool,
    pub(super) slice: DisjointColorSlice<'a, BodyState2d, SimdContactBatch2d, WIDE>,
    pub(super) inv_h: f32,
    pub(super) max_push_speed: f32,
}

impl SimdDispatch for PushContacts2dKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(mut self, s: S) {
        let inv_h_v = s.splat_f32(self.inv_h);
        let neg_max_push = s.splat_f32(-self.max_push_speed);
        let zero = s.splat_f32(0.0);
        let one = s.splat_f32(1.0);

        visit_contacts(
            &mut self.slice,
            self.static_a,
            self.static_b,
            #[inline(always)]
            |batch, sa, sb| {
                let [mut vax, mut vay, mut wa] = gather_velocity(sa.as_ref(), batch.lane_count);
                let [mut vbx, mut vby, mut wb] = gather_velocity(sb.as_ref(), batch.lane_count);

                let mut off = 0usize;
                while off < batch.lane_count as usize {
                    let mut v_ax = s.load_f32s(&vax[off..]);
                    let mut v_ay = s.load_f32s(&vay[off..]);
                    let mut w_a = s.load_f32s(&wa[off..]);
                    let mut v_bx = s.load_f32s(&vbx[off..]);
                    let mut v_by = s.load_f32s(&vby[off..]);
                    let mut w_b = s.load_f32s(&wb[off..]);

                    let nx = s.load_f32s(&batch.normal_x[off..]);
                    let ny = s.load_f32s(&batch.normal_y[off..]);
                    let m_a = s.load_f32s(&batch.inv_mass_ax[off..]);
                    let m_ay = if batch.isotropic {
                        m_a
                    } else {
                        s.load_f32s(&batch.inv_mass_ay[off..])
                    };
                    let i_a = s.load_f32s(&batch.inv_i_a[off..]);
                    let m_b = s.load_f32s(&batch.inv_mass_bx[off..]);
                    let m_by = if batch.isotropic {
                        m_b
                    } else {
                        s.load_f32s(&batch.inv_mass_by[off..])
                    };
                    let i_b = s.load_f32s(&batch.inv_i_b[off..]);

                    let (bias_rate, soft_ms, soft_is) = if batch.uniform_softness {
                        (
                            s.splat_f32(batch.uniform_bias_rate),
                            s.splat_f32(batch.uniform_mass_scale),
                            s.splat_f32(batch.uniform_impulse_scale),
                        )
                    } else {
                        let soft = &self.cold[batch.index];
                        (
                            s.load_f32s(&soft.bias_rate[off..]),
                            s.load_f32s(&soft.mass_scale[off..]),
                            s.load_f32s(&soft.impulse_scale[off..]),
                        )
                    };

                    let rax0 = s.load_f32s(&batch.points[0].r_ax[off..]);
                    let ray0 = s.load_f32s(&batch.points[0].r_ay[off..]);
                    let rbx0 = s.load_f32s(&batch.points[0].r_bx[off..]);
                    let rby0 = s.load_f32s(&batch.points[0].r_by[off..]);
                    let rn_a0 = s.sub(s.mul(rax0, ny), s.mul(ray0, nx));
                    let rn_b0 = s.sub(s.mul(rbx0, ny), s.mul(rby0, nx));
                    let sep0 = s.load_f32s(&batch.points[0].separation[off..]);
                    let spec0 = s.cmp_gt(sep0, zero);
                    let vb0 = s.select(
                        spec0,
                        s.mul(sep0, inv_h_v),
                        s.max(
                            s.mul(s.mul(soft_ms, bias_rate), s.min(sep0, zero)),
                            neg_max_push,
                        ),
                    );
                    let ms0 = s.select(spec0, one, soft_ms);
                    let is0 = s.select(spec0, zero, soft_is);

                    let n_mass0 = s.load_f32s(&batch.points[0].normal_mass[off..]);
                    let old0 = s.load_f32s(&batch.points[0].normal_impulse[off..]);
                    let dvx = s.sub(v_bx, v_ax);
                    let dvy = s.sub(v_by, v_ay);
                    let vnc = s.add(s.mul(dvx, nx), s.mul(dvy, ny));
                    let vn0 = s.sub(s.add(vnc, s.mul(w_b, rn_b0)), s.mul(w_a, rn_a0));

                    let (imp0, imp1, rn_a1, rn_b1) = if batch.single {
                        (
                            push_single(s, n_mass0, ms0, vn0, vb0, is0, old0),
                            zero,
                            zero,
                            zero,
                        )
                    } else {
                        let rax1 = s.load_f32s(&batch.points[1].r_ax[off..]);
                        let ray1 = s.load_f32s(&batch.points[1].r_ay[off..]);
                        let rbx1 = s.load_f32s(&batch.points[1].r_bx[off..]);
                        let rby1 = s.load_f32s(&batch.points[1].r_by[off..]);

                        let rn_a1 = s.sub(s.mul(rax1, ny), s.mul(ray1, nx));
                        let rn_b1 = s.sub(s.mul(rbx1, ny), s.mul(rby1, nx));

                        let sep1 = s.load_f32s(&batch.points[1].separation[off..]);
                        let spec1 = s.cmp_gt(sep1, zero);
                        let vb1 = s.select(
                            spec1,
                            s.mul(sep1, inv_h_v),
                            s.max(
                                s.mul(s.mul(soft_ms, bias_rate), s.min(sep1, zero)),
                                neg_max_push,
                            ),
                        );
                        let ms1 = s.select(spec1, one, soft_ms);
                        let is1 = s.select(spec1, zero, soft_is);

                        let n_mass1 = s.load_f32s(&batch.points[1].normal_mass[off..]);
                        let old1 = s.load_f32s(&batch.points[1].normal_impulse[off..]);

                        let vn1 = s.sub(s.add(vnc, s.mul(w_b, rn_b1)), s.mul(w_a, rn_a1));

                        let k00 = s.load_f32s(&batch.k00[off..]);
                        let k01 = s.load_f32s(&batch.k01[off..]);
                        let k11 = s.load_f32s(&batch.k11[off..]);
                        let inv_det = s.load_f32s(&batch.inv_det[off..]);
                        let use_block = s.cmp_gt(inv_det, zero);
                        let ka0 = s.add(s.mul(k00, old0), s.mul(k01, old1));
                        let ka1 = s.add(s.mul(k01, old0), s.mul(k11, old1));
                        let b0 = s.sub(s.mul(ms0, s.sub(ka0, vn0)), vb0);
                        let b1 = s.sub(s.mul(ms1, s.sub(ka1, vn1)), vb1);
                        let (blk_x0, blk_x1) = solve_block_lcp_2x2_simd(
                            s, k00, k01, k11, n_mass0, n_mass1, inv_det, b0, b1,
                        );
                        let blk_d0 = s.sub(blk_x0, old0);
                        let blk_d1 = s.sub(blk_x1, old1);

                        // Sequential 1-point fallback for ill-conditioned two-point lanes.
                        let (imp0, imp1) =
                            if !batch.simple_block && s.any_true(s.mask_not(use_block)) {
                                let seq_d0 = push_single(s, n_mass0, ms0, vn0, vb0, is0, old0);
                                let vn1_after = s.add(vn1, s.mul(k01, seq_d0));
                                let seq_d1 = s.max(
                                    s.sub(
                                        s.mul(s.neg(n_mass1), s.add(s.mul(ms1, vn1_after), vb1)),
                                        s.mul(is1, old1),
                                    ),
                                    s.neg(old1),
                                );

                                (
                                    s.select(use_block, blk_d0, seq_d0),
                                    s.select(use_block, blk_d1, seq_d1),
                                )
                            } else {
                                (blk_d0, blk_d1)
                            };

                        accumulate(s, &mut batch.points[1], off, old1, imp1);
                        (imp0, imp1, rn_a1, rn_b1)
                    };
                    accumulate(s, &mut batch.points[0], off, old0, imp0);
                    let imp_sum = s.add(imp0, imp1);
                    let px = s.mul(imp_sum, nx);
                    let py = s.mul(imp_sum, ny);
                    let ang_a = s.add(s.mul(imp0, rn_a0), s.mul(imp1, rn_a1));
                    let ang_b = s.add(s.mul(imp0, rn_b0), s.mul(imp1, rn_b1));
                    v_ax = s.sub(v_ax, s.mul(m_a, px));
                    v_ay = s.sub(v_ay, s.mul(m_ay, py));
                    w_a = s.sub(w_a, s.mul(i_a, ang_a));
                    v_bx = s.add(v_bx, s.mul(m_b, px));
                    v_by = s.add(v_by, s.mul(m_by, py));
                    w_b = s.add(w_b, s.mul(i_b, ang_b));

                    if sa.is_some() {
                        s.store_f32s(v_ax, &mut vax[off..]);
                        s.store_f32s(v_ay, &mut vay[off..]);
                        s.store_f32s(w_a, &mut wa[off..]);
                    }
                    if sb.is_some() {
                        s.store_f32s(v_bx, &mut vbx[off..]);
                        s.store_f32s(v_by, &mut vby[off..]);
                        s.store_f32s(w_b, &mut wb[off..]);
                    }
                    off += S::LANES;
                }
                scatter(sa, &vax, &vay, &wa);
                scatter(sb, &vbx, &vby, &wb);
            },
        );
    }
}

pub(super) struct SolveContacts2dKernel<'a> {
    pub(super) cold: &'a [ColdContactBatch2d],
    pub(super) static_a: bool,
    pub(super) static_b: bool,
    pub(super) slice: DisjointColorSlice<'a, BodyState2d, SimdContactBatch2d, WIDE>,
    pub(super) inv_h: f32,
}

impl SimdDispatch for SolveContacts2dKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(mut self, s: S) {
        let inv_h_v = s.splat_f32(self.inv_h);
        let zero = s.splat_f32(0.0);

        visit_contacts(
            &mut self.slice,
            self.static_a,
            self.static_b,
            #[inline(always)]
            |batch, sa, sb| {
                let UnpackedStates8 {
                    vx: mut vax,
                    vy: mut vay,
                    w: mut wa,
                    dpx: dpax,
                    dpy: dpay,
                    drc: dqac,
                    drs: dqas,
                } = gather(sa.as_ref(), true, true);
                let UnpackedStates8 {
                    vx: mut vbx,
                    vy: mut vby,
                    w: mut wb,
                    dpx: dpbx,
                    dpy: dpby,
                    drc: dqbc,
                    drs: dqbs,
                } = gather(sb.as_ref(), true, true);

                let mut off = 0usize;
                while off < batch.lane_count as usize {
                    let mut v_ax = s.load_f32s(&vax[off..]);
                    let mut v_ay = s.load_f32s(&vay[off..]);
                    let mut w_a = s.load_f32s(&wa[off..]);
                    let mut v_bx = s.load_f32s(&vbx[off..]);
                    let mut v_by = s.load_f32s(&vby[off..]);
                    let mut w_b = s.load_f32s(&wb[off..]);

                    let dpx = s.sub(s.load_f32s(&dpbx[off..]), s.load_f32s(&dpax[off..]));
                    let dpy = s.sub(s.load_f32s(&dpby[off..]), s.load_f32s(&dpay[off..]));
                    // Apply (R - I) to each arm. An unchanged rotation contributes
                    // exactly zero even when a distant fixture has a huge arm.
                    let one = s.splat_f32(1.0);
                    let qac = s.sub(s.load_f32s(&dqac[off..]), one);
                    let qas = s.load_f32s(&dqas[off..]);
                    let qbc = s.sub(s.load_f32s(&dqbc[off..]), one);
                    let qbs = s.load_f32s(&dqbs[off..]);

                    let nx = s.load_f32s(&batch.normal_x[off..]);
                    let ny = s.load_f32s(&batch.normal_y[off..]);

                    let m_a = s.load_f32s(&batch.inv_mass_ax[off..]);
                    let m_ay = if batch.isotropic {
                        m_a
                    } else {
                        s.load_f32s(&batch.inv_mass_ay[off..])
                    };
                    let i_a = s.load_f32s(&batch.inv_i_a[off..]);
                    let m_b = s.load_f32s(&batch.inv_mass_bx[off..]);
                    let m_by = if batch.isotropic {
                        m_b
                    } else {
                        s.load_f32s(&batch.inv_mass_by[off..])
                    };
                    let i_b = s.load_f32s(&batch.inv_i_b[off..]);

                    // Unbiased 2×2 Block LCP normal relaxation pass (speculative bias only if `sep > 0`).
                    let rax0 = s.load_f32s(&batch.points[0].r_ax[off..]);
                    let ray0 = s.load_f32s(&batch.points[0].r_ay[off..]);
                    let rbx0 = s.load_f32s(&batch.points[0].r_bx[off..]);
                    let rby0 = s.load_f32s(&batch.points[0].r_by[off..]);
                    let rn_a0 = s.sub(s.mul(rax0, ny), s.mul(ray0, nx));
                    let rn_b0 = s.sub(s.mul(rbx0, ny), s.mul(rby0, nx));
                    let (srax0, sray0, srbx0, srby0) = if batch.shared_arms {
                        (rax0, ray0, rbx0, rby0)
                    } else {
                        let arms = &self.cold[batch.index].arms[0];
                        (
                            s.load_f32s(&arms.r_ax[off..]),
                            s.load_f32s(&arms.r_ay[off..]),
                            s.load_f32s(&arms.r_bx[off..]),
                            s.load_f32s(&arms.r_by[off..]),
                        )
                    };
                    let rot_ax0 = s.sub(s.mul(qac, srax0), s.mul(qas, sray0));
                    let rot_ay0 = s.add(s.mul(qas, srax0), s.mul(qac, sray0));
                    let rot_bx0 = s.sub(s.mul(qbc, srbx0), s.mul(qbs, srby0));
                    let rot_by0 = s.add(s.mul(qbs, srbx0), s.mul(qbc, srby0));
                    let dsx0 = s.add(dpx, s.sub(rot_bx0, rot_ax0));
                    let dsy0 = s.add(dpy, s.sub(rot_by0, rot_ay0));
                    let sep0 = s.add(
                        s.load_f32s(&batch.points[0].base_sep[off..]),
                        s.add(s.mul(dsx0, nx), s.mul(dsy0, ny)),
                    );
                    s.store_f32s(sep0, &mut batch.points[0].separation[off..]);
                    let sb0 = s.select(s.cmp_gt(sep0, zero), s.mul(sep0, inv_h_v), zero);

                    let n_mass0 = s.load_f32s(&batch.points[0].normal_mass[off..]);
                    let old0 = s.load_f32s(&batch.points[0].normal_impulse[off..]);
                    let dvx = s.sub(v_bx, v_ax);
                    let dvy = s.sub(v_by, v_ay);
                    let vnc = s.add(s.mul(dvx, nx), s.mul(dvy, ny));
                    let vn0 = s.sub(s.add(vnc, s.mul(w_b, rn_b0)), s.mul(w_a, rn_a0));

                    let mut next1 = zero;
                    let (imp0, imp1, rn_a1, rn_b1) = if batch.single {
                        (relax_single(s, n_mass0, vn0, sb0, old0), zero, zero, zero)
                    } else {
                        let rax1 = s.load_f32s(&batch.points[1].r_ax[off..]);
                        let ray1 = s.load_f32s(&batch.points[1].r_ay[off..]);
                        let rbx1 = s.load_f32s(&batch.points[1].r_bx[off..]);
                        let rby1 = s.load_f32s(&batch.points[1].r_by[off..]);

                        let rn_a1 = s.sub(s.mul(rax1, ny), s.mul(ray1, nx));
                        let rn_b1 = s.sub(s.mul(rbx1, ny), s.mul(rby1, nx));

                        let (srax1, sray1, srbx1, srby1) = if batch.shared_arms {
                            (rax1, ray1, rbx1, rby1)
                        } else {
                            let arms = &self.cold[batch.index].arms[1];
                            (
                                s.load_f32s(&arms.r_ax[off..]),
                                s.load_f32s(&arms.r_ay[off..]),
                                s.load_f32s(&arms.r_bx[off..]),
                                s.load_f32s(&arms.r_by[off..]),
                            )
                        };
                        let rot_ax1 = s.sub(s.mul(qac, srax1), s.mul(qas, sray1));
                        let rot_ay1 = s.add(s.mul(qas, srax1), s.mul(qac, sray1));
                        let rot_bx1 = s.sub(s.mul(qbc, srbx1), s.mul(qbs, srby1));
                        let rot_by1 = s.add(s.mul(qbs, srbx1), s.mul(qbc, srby1));
                        let dsx1 = s.add(dpx, s.sub(rot_bx1, rot_ax1));
                        let dsy1 = s.add(dpy, s.sub(rot_by1, rot_ay1));
                        let sep1 = s.add(
                            s.load_f32s(&batch.points[1].base_sep[off..]),
                            s.add(s.mul(dsx1, nx), s.mul(dsy1, ny)),
                        );
                        s.store_f32s(sep1, &mut batch.points[1].separation[off..]);
                        let sb1 = s.select(s.cmp_gt(sep1, zero), s.mul(sep1, inv_h_v), zero);

                        let n_mass1 = s.load_f32s(&batch.points[1].normal_mass[off..]);
                        let old1 = s.load_f32s(&batch.points[1].normal_impulse[off..]);

                        let vn1 = s.sub(s.add(vnc, s.mul(w_b, rn_b1)), s.mul(w_a, rn_a1));

                        let k00 = s.load_f32s(&batch.k00[off..]);
                        let k01 = s.load_f32s(&batch.k01[off..]);
                        let k11 = s.load_f32s(&batch.k11[off..]);
                        let inv_det = s.load_f32s(&batch.inv_det[off..]);
                        let use_block = s.cmp_gt(inv_det, zero);
                        let ka0 = s.add(s.mul(k00, old0), s.mul(k01, old1));
                        let ka1 = s.add(s.mul(k01, old0), s.mul(k11, old1));
                        let b0 = s.sub(s.sub(ka0, vn0), sb0);
                        let b1 = s.sub(s.sub(ka1, vn1), sb1);
                        let (blk_x0, blk_x1) = solve_block_lcp_2x2_simd(
                            s, k00, k01, k11, n_mass0, n_mass1, inv_det, b0, b1,
                        );
                        let blk_d0 = s.sub(blk_x0, old0);
                        let blk_d1 = s.sub(blk_x1, old1);

                        let (imp0, imp1) =
                            if !batch.simple_block && s.any_true(s.mask_not(use_block)) {
                                let seq_d0 = relax_single(s, n_mass0, vn0, sb0, old0);
                                let vn1_after = s.add(vn1, s.mul(k01, seq_d0));
                                let seq_d1 = s
                                    .max(s.mul(s.neg(n_mass1), s.add(vn1_after, sb1)), s.neg(old1));

                                (
                                    s.select(use_block, blk_d0, seq_d0),
                                    s.select(use_block, blk_d1, seq_d1),
                                )
                            } else {
                                (blk_d0, blk_d1)
                            };

                        next1 = accumulate(s, &mut batch.points[1], off, old1, imp1);
                        (imp0, imp1, rn_a1, rn_b1)
                    };
                    let next0 = accumulate(s, &mut batch.points[0], off, old0, imp0);
                    let imp_sum = s.add(imp0, imp1);
                    let px = s.mul(imp_sum, nx);
                    let py = s.mul(imp_sum, ny);
                    let ang_a = s.add(s.mul(imp0, rn_a0), s.mul(imp1, rn_a1));
                    let ang_b = s.add(s.mul(imp0, rn_b0), s.mul(imp1, rn_b1));
                    v_ax = s.sub(v_ax, s.mul(m_a, px));
                    v_ay = s.sub(v_ay, s.mul(m_ay, py));
                    w_a = s.sub(w_a, s.mul(i_a, ang_a));
                    v_bx = s.add(v_bx, s.mul(m_b, px));
                    v_by = s.add(v_by, s.mul(m_by, py));
                    w_b = s.add(w_b, s.mul(i_b, ang_b));

                    if batch.needs_rolling {
                        let total_n_imp = s.add(next0, next1);
                        let roll_res =
                            s.load_f32s(&self.cold[batch.index].rolling_resistance[off..]);
                        let roll_mass = s.load_f32s(&self.cold[batch.index].rolling_mass[off..]);
                        let old_roll = s.load_f32s(&batch.rolling_impulse[off..]);
                        let max_roll = s.mul(roll_res, total_n_imp);
                        let cand_roll = s.sub(old_roll, s.mul(roll_mass, s.sub(w_b, w_a)));
                        let next_roll = s.min(s.max(cand_roll, s.neg(max_roll)), max_roll);
                        let d_roll = s.sub(next_roll, old_roll);
                        s.store_f32s(next_roll, &mut batch.rolling_impulse[off..]);
                        w_a = s.sub(w_a, s.mul(i_a, d_roll));
                        w_b = s.add(w_b, s.mul(i_b, d_roll));
                    }
                    // Coulomb tangent friction reusing updated normal impulses.
                    let tx = ny;
                    let ty = s.neg(nx);
                    let friction = s.load_f32s(&batch.friction[off..]);
                    let tangent_speed = s.load_f32s(&batch.tangent_speed[off..]);
                    solve_friction_point(
                        s,
                        &mut batch.points[0],
                        off,
                        next0,
                        tx,
                        ty,
                        friction,
                        tangent_speed,
                        m_a,
                        m_ay,
                        i_a,
                        m_b,
                        m_by,
                        i_b,
                        &mut v_ax,
                        &mut v_ay,
                        &mut w_a,
                        &mut v_bx,
                        &mut v_by,
                        &mut w_b,
                    );
                    if !batch.single {
                        solve_friction_point(
                            s,
                            &mut batch.points[1],
                            off,
                            next1,
                            tx,
                            ty,
                            friction,
                            tangent_speed,
                            m_a,
                            m_ay,
                            i_a,
                            m_b,
                            m_by,
                            i_b,
                            &mut v_ax,
                            &mut v_ay,
                            &mut w_a,
                            &mut v_bx,
                            &mut v_by,
                            &mut w_b,
                        );
                    }

                    if sa.is_some() {
                        s.store_f32s(v_ax, &mut vax[off..]);
                        s.store_f32s(v_ay, &mut vay[off..]);
                        s.store_f32s(w_a, &mut wa[off..]);
                    }
                    if sb.is_some() {
                        s.store_f32s(v_bx, &mut vbx[off..]);
                        s.store_f32s(v_by, &mut vby[off..]);
                        s.store_f32s(w_b, &mut wb[off..]);
                    }
                    off += S::LANES;
                }
                scatter(sa, &vax, &vay, &wa);
                scatter(sb, &vbx, &vby, &wb);
            },
        );
    }
}

// Specialize both orientations without swapping normals, arm order, or the
// block complementarity problem. Kinematic endpoints are never dummy lanes.
#[inline(always)]
fn visit_contacts(
    slice: &mut DisjointColorSlice<'_, BodyState2d, SimdContactBatch2d, WIDE>,
    static_a: bool,
    static_b: bool,
    mut kernel: impl FnMut(&mut SimdContactBatch2d, Option<StateIo<'_>>, Option<StateIo<'_>>),
) {
    if static_b {
        slice.for_each_batch_io(
            #[inline(always)]
            |batch, a, _| kernel(batch, Some(a), None),
        );
    } else {
        visit_wide(
            slice,
            static_a,
            #[inline(always)]
            |batch, a, b| kernel(batch, a, Some(b)),
        );
    }
}
