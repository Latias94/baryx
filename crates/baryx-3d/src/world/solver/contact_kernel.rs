use super::*;

#[inline(always)]
pub(super) fn ge_simd<S: Simd>(a: X<S>, b: X<S>) -> S::Mask {
    a.0.mask_or(a.gt(b), a.eq(b))
}

// Scale before taking minors so the rank test remains relative to trace.
// Every choice, including the two single-row active sets, is lane-local.
#[inline(always)]
pub(super) fn normal_block<S: Simd>(
    s: S,
    x: X<S>,
    c: X<S>,
    y: X<S>,
    r: X<S>,
    t: X<S>,
) -> [X<S>; 2] {
    let z = X::splat(s, 0.);
    let one = X::splat(s, 1.);
    #[inline(always)]
    fn safe<S: Simd>(v: X<S>) -> X<S> {
        v.when(v.gt(X::splat(v.0, 0.)), X::splat(v.0, 1.))
    }
    // inv_x and inv_y are independent (pipelined) and yield scale = min(inv_x, inv_y)
    // with zero extra division for scale and zero divisions for l, h, or fallback q.
    let inv_x = one / safe(x);
    let inv_y = one / safe(y);
    let scale = inv_x.when(x.gt(y), inv_y);
    let (a, b, d) = (x * scale, c * scale, y * scale);
    let trace = a + d;
    let det = a * d - b * b;
    let full = det.gt(X::splat(s, 8. * f32::EPSILON) * trace * trace);
    let inv = one / safe(det.when(full, trace * trace));
    let off = (-b).when(full, b) * inv;
    let (rx, ty) = (r * scale, t * scale);
    let u = d.when(full, a) * inv * rx + off * ty;
    let v = off * rx + a.when(full, d) * inv * ty;
    let l = (r * inv_x).when(x.gt(z), z);
    let h = (t * inv_y).when(y.gt(z), z);
    let left = s.mask_and(l.gt(z), ge_simd(c * l, t));
    let right = s.mask_and(h.gt(z), ge_simd(c * h, r));
    let both = s.mask_and(left, right);
    let mut minimum = s.mask_and(both, s.mask_and(c.gt(z), s.mask_not(full)));
    if s.any_true(minimum) {
        // A rank-truncated candidate must still satisfy both active equations.
        #[inline(always)]
        fn residual<S: Simd>(p: X<S>, q: X<S>, rhs: X<S>) -> S::Mask {
            #[inline(always)]
            fn abs<S: Simd>(v: X<S>) -> X<S> {
                v.max(-v)
            }
            let s = p.0;
            ge_simd(
                X::splat(s, 16. * f32::EPSILON) * (abs(p) + abs(q) + abs(rhs)),
                abs(p + q - rhs),
            )
        }
        minimum = s.mask_and(
            minimum,
            s.mask_and(residual(a * u, b * v, rx), residual(b * u, d * v, ty)),
        );
    }
    let empty = s.mask_and(ge_simd(z, r), ge_simd(z, t));
    let interior = s.mask_and(ge_simd(u, z), ge_simd(v, z));
    let single = s.mask_or(left, right);
    let use_pair = s.mask_and(
        interior,
        s.mask_or(minimum, s.mask_and(full, s.mask_not(single))),
    );
    let fallback = s.mask_not(s.mask_or(empty, s.mask_or(use_pair, single)));
    let p = l.max(z);
    let q = ((t - c * p) * inv_y).max(z).when(y.gt(z), z);
    [
        p.when(fallback, z.when(empty, u.when(use_pair, l.when(left, z))))
            .flush(),
        q.when(
            fallback,
            z.when(
                empty,
                v.when(use_pair, h.when(s.mask_and(right, s.mask_not(left)), z)),
            ),
        )
        .flush(),
    ]
}

pub(super) struct Gap<S: Simd> {
    pub(super) translation: X<S>,
    pub(super) da: V<S>,
    pub(super) db: V<S>,
}
impl<S: Simd> Gap<S> {
    #[inline(always)]
    fn separated(&self, d: X<S>, lambda: X<S>) -> S::Mask {
        let s = d.0;
        let z = X::splat(s, 0.);
        s.mask_or(
            d.gt(X::splat(s, policy::ENGAGED_GAP)),
            s.mask_and(d.gt(z), s.mask_not(lambda.gt(z))),
        )
    }
    #[inline(always)]
    pub(super) fn at(&self, x: V<S>, y: V<S>, separation: X<S>) -> X<S> {
        separation + (self.translation + (self.db.dot(y) - self.da.dot(x)))
    }
}
// Keep every vector operation inside the caller's target-feature boundary.
// In particular, outlining a row closure on baseline x86 loses AVX2.
pub(super) struct Sweep<S: Simd> {
    pub(super) h: X<S>,
    pub(super) rate: X<S>,
    pub(super) sm: X<S>,
    pub(super) si: X<S>,
    pub(super) limit: X<S>,
}
pub(super) struct SweepRow<S: Simd> {
    pub(super) diag: X<S>,
    pub(super) rhs: X<S>,
    pub(super) ra: V<S>,
    pub(super) rb: V<S>,
    pub(super) gap: X<S>,
}
impl<S: Simd> Sweep<S> {
    #[inline(always)]
    pub(super) fn update_push(
        &self,
        v: X<S>,
        d: X<S>,
        m: X<S>,
        inv_mass: X<S>,
        old: X<S>,
        count_scale: X<S>,
    ) -> X<S> {
        let Self {
            h,
            rate,
            sm,
            si,
            limit,
        } = *self;
        let s = h.0;
        let z = X::splat(s, 0.);
        let one = X::splat(s, 1.);

        let spec = d.gt(z);
        let bias = (d / h).when(spec, (d * rate).max(limit));
        let mass = one.when(spec, sm);
        // Bound both the N-point common linear/hinge mode (`m * center_k * count_scale`,
        // continuous across `inv_mass -> 0+`) and the pure-tilt / single-point modes
        // (`max(1, count_scale / 2)`) so every active mode respects the prepared `Softness`.
        let min_scale = (count_scale * X::splat(s, 0.5)).max(one);
        let k_scale = (m * inv_mass * count_scale).max(min_scale);
        let decay = z.when(spec, si * k_scale);
        let denom = mass + decay;
        let safe_denom = denom.when(denom.gt(z), one);
        // Factor the compliance term before rounding the new accumulated load.
        // Subtracting a nearly equal decay impulse loses the residual at lift-off.
        ((mass / safe_denom) * (old - m * (v + bias)))
            .max(z)
            .when(s.mask_and(m.gt(z), denom.gt(z)), z)
            .flush()
    }
    #[inline(always)]
    pub(super) fn update_relax(&self, v: X<S>, d: X<S>, m: X<S>, old: X<S>) -> X<S> {
        let s = self.h.0;
        let z = X::splat(s, 0.);
        // Keep the continuous Box2D v3 speculative bias `max(0, d / h)` across
        // `d = 0`. A touching witness (`d <= 0`) or one engaged in Push within
        // f32 integration roundoff (`old > 0 && d <= 1e-4`) solves freely; a
        // genuinely separated airborne witness may unload stale load but never
        // gains new compressive impulse mid-air.
        let spec = d.gt(z);
        let bias = (d / self.h).when(spec, z);
        let engaged = s.mask_or(
            s.mask_not(spec),
            s.mask_and(
                old.gt(z),
                s.mask_not(d.gt(X::splat(s, policy::ENGAGED_GAP))),
            ),
        );
        let next = (old - m * (v + bias)).max(z);
        next.when(engaged, next.min(old)).when(m.gt(z), z).flush()
    }
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn row<C: ContactMass<S>, A: SideA<S, C>, const W: usize>(
        &self,
        p: &PointColumns<W>,
        gap: &Gap<S>,
        a: &A,
        b: &ContactBody<S, C>,
        n: V<S>,
        inv_mass: X<S>,
        ratio: X<S>,
        zero_stiff: S::Mask,
        cross: X<S>,
        old: X<S>,
        other: X<S>,
        relax: bool,
    ) -> SweepRow<S> {
        let s = self.h.0;
        let z = X::splat(s, 0.);
        let (x, y) = p.arms(s);
        let diag = p.mass.read(s);
        let d = gap.at(x, y, p.separation.read(s));
        let spec = d.gt(z);
        let bias = if relax {
            (d / self.h).when(spec, z)
        } else {
            (d / self.h).when(spec, (d * self.rate).max(self.limit))
        };
        let active_row = if relax {
            diag.gt(z)
        } else {
            s.mask_and(diag.gt(z), s.mask_or(spec, s.mask_not(zero_stiff)))
        };
        let rhs = diag * old + cross * other - (n.dot(a.rel_vel(b, x, y)) + bias);
        let diag_eff = if relax {
            diag
        } else {
            // Bound both the 4-point common linear/hinge mode (`4 * center_k`, continuous across
            // `inv_mass -> 0+`) and the 2-corner tilt / wide-slab modes (`2 * diag`) so both
            // sequential 2x2 blocks stay strictly passive across all aspect ratios and axis locks.
            let k_scale = (inv_mass * X::splat(s, 4.0)).max(diag * X::splat(s, 2.0));
            (diag + z.when(spec, k_scale * ratio)).when(active_row, z)
        };
        SweepRow {
            diag: diag_eff,
            rhs: rhs.when(active_row, z),
            ra: x,
            rb: y,
            gap: d,
        }
    }
}
#[inline(always)]
pub(super) fn friction_limit<S: Simd>(load: X<S>, coefficient: X<S>) -> X<S> {
    let z = X::splat(load.0, 0.);
    (load * coefficient)
        .min(X::splat(load.0, f32::MAX))
        .when(load.gt(z), z)
}
#[inline(always)]
pub(super) fn plane_clamp_uv<S: Simd>(
    x: X<S>,
    y: X<S>,
    cap: X<S>,
    need_rem: bool,
) -> (X<S>, X<S>, X<S>, S::Mask) {
    let s = cap.0;
    let z = X::splat(s, 0.);
    let one = X::splat(s, 1.);

    let scale = x.max(-x).max(y.max(-y));
    let nonzero = scale.gt(z);
    let positive = cap.gt(z);
    if !s.any_true(nonzero) {
        return (z, z, one.when(positive, z), z.gt(one));
    }
    let denom = scale.when(nonzero, one);
    let inv_denom = one / denom;
    let (sx, sy) = (x * inv_denom, y * inv_denom);
    let len = X(s, s.sqrt((sx * sx + sy * sy).1));
    let mag = scale * len;
    let clamp = mag.gt(cap);
    let (nx, ny) = if s.any_true(clamp) {
        let limit = cap / len.when(len.gt(z), one);
        (
            (sx * limit).when(clamp, x).when(positive, z).flush(),
            (sy * limit).when(clamp, y).when(positive, z).flush(),
        )
    } else {
        (x.when(positive, z).flush(), y.when(positive, z).flush())
    };
    let changed = s.mask_or(clamp, s.mask_and(s.mask_not(positive), nonzero));
    if !need_rem {
        return (nx, ny, z, changed);
    }
    // Normalize first to avoid overflow in cap^2. A clamped trial uses the
    // entire sliding budget, even if rounding shortens the result by an ulp.
    let inv_cap = one / cap.when(positive, one);
    let (rx, ry) = (nx * inv_cap, ny * inv_cap);
    let free = (one - (rx * rx + ry * ry)).max(z);
    let rem = X(s, s.sqrt(free.1)).when(s.mask_and(positive, s.mask_not(clamp)), z);
    (nx, ny, rem, changed)
}
#[inline(always)]
pub(super) fn plane_clamp<S: Simd>(
    u: V<S>,
    v: V<S>,
    x: X<S>,
    y: X<S>,
    cap: X<S>,
    need_rem: bool,
) -> (V<S>, X<S>) {
    let (nx, ny, rem, _) = plane_clamp_uv(x, y, cap, need_rem);
    ((u * nx + v * ny).flush(), rem)
}
#[inline(always)]
pub(super) fn plane<S: Simd>(
    u: V<S>,
    v: V<S>,
    old: V<S>,
    speed: V<S>,
    [xx, xy, yy]: [X<S>; 3],
    cap: X<S>,
    need_rem: bool,
) -> (V<S>, X<S>) {
    let dx = u.dot(speed);
    let dy = v.dot(speed);
    let x = u.dot(old) - (xx * dx + xy * dy);
    let y = v.dot(old) - (xy * dx + yy * dy);
    plane_clamp(u, v, x, y, cap, need_rem)
}
#[inline(always)]
pub(super) fn plane_retract<S: Simd>(
    u: V<S>,
    v: V<S>,
    old: V<S>,
    cap: X<S>,
    need_rem: bool,
) -> (V<S>, X<S>) {
    plane_clamp(u, v, u.dot(old), v.dot(old), cap, need_rem)
}
/// Builds the relative normal-gap projector for a contact patch at the current substep pose.
#[inline(always)]
pub(super) fn build_gap<S: Simd, C: ContactMass<S>, A: SideA<S, C>, const W: usize>(
    s: S,
    c: &Patch<W>,
    a: &A,
    b: &ContactBody<S, C>,
    n: V<S>,
    pose: bool,
) -> Gap<S> {
    let z = X::splat(s, 0.);
    let zero = V(z, z, z);
    // n dot (R - I) r = ((R^T - I) n) dot r. Project only the change
    // in each arm, so an unchanged pose preserves the measured gap exactly.
    let (da, db, mut translation) = if pose {
        (
            a.inverse_rotation_delta(n),
            b.inverse_rotation_delta(n),
            n.dot(a.sub_p(b.p)),
        )
    } else {
        (zero, zero, z)
    };
    if pose
        && c.has_skin_radius
        && let Some(cold) = c.cold.as_deref()
    {
        translation = translation + cold.rad_b.read(s) * db.dot(n) + cold.rad_a.read(s) * da.dot(n);
    }
    Gap {
        translation,
        da,
        db,
    }
}

/// Restitution-propagation pre-pass (`Pass::Propagate`).
#[cfg_attr(not(debug_assertions), inline(always))]
#[allow(clippy::too_many_arguments)]
pub(super) fn patch_propagate<S: Simd, C: ContactMass<S>, A: SideA<S, C>, const W: usize>(
    s: S,
    c: &mut Patch<W>,
    a: &mut A,
    b: &mut ContactBody<S, C>,
    iter: u32,
    h: X<S>,
    cfg: SolverConfig,
    active: &[bool; W],
    pose: bool,
) {
    if !c.has_restitution {
        return;
    }
    if iter == 0
        && let Some(cold_mut) = c.cold.as_deref_mut()
    {
        for (i, &is_active) in active.iter().enumerate() {
            if is_active {
                cold_mut.propagate_lambda.0[i] = 0.0;
                cold_mut.propagate_twist_load.0[i] = 0.0;
            }
        }
    }
    let Some(cold) = c.cold.as_deref() else {
        return;
    };
    let z = X::splat(s, 0.);
    let one = X::splat(s, 1.);
    let zero = V(z, z, z);
    let n = c.normal.read(s);
    let count = c.max_points;
    let gap = build_gap(s, c, a, b, n, pose);

    let e_col = cold.restitution.read(s);
    let has_e = e_col.gt(z);
    let mut sum_ra = zero;
    let mut sum_rb = zero;
    let mut sum_vn = z;
    let mut sum_arm = z;
    let mut hit_count = z;
    let mut max_speed = z;
    let mut any_hit = z.gt(one);
    let mut hit_points = [z.gt(one); 4];
    for (k, hit_point) in hit_points.iter_mut().enumerate().take(count) {
        let live = c.count.read(s).gt(X::splat(s, k as f32));
        let (x, y) = c.points[k].arms(s);
        let vn = n.dot(a.rel_vel(b, x, y));
        let g = gap.at(x, y, c.points[k].separation.read(s));
        // Only pre-force approach and impulses propagated by other rows bounce.
        let impact = policy::impact_speed(-vn, cold.force_delta[k].read(s));
        let closing = s.mask_and(
            live,
            s.mask_and(
                has_e,
                s.mask_and(
                    policy::restitution_mask(impact, cfg),
                    s.mask_not((g + vn * h).gt(z)),
                ),
            ),
        );
        *hit_point = closing;
        any_hit = s.mask_or(any_hit, closing);
        let w = one.when(closing, z);
        sum_ra = sum_ra + x * w;
        sum_rb = sum_rb + y * w;
        sum_vn = sum_vn + policy::bounce_delta(vn, e_col, impact).when(closing, z);
        sum_arm = sum_arm + c.points[k].arm.read(s).when(closing, z);
        hit_count = hit_count + w;
        max_speed = max_speed.max(impact.when(closing, z));
    }
    if !s.any_true(any_hit) {
        return;
    }
    let inv_n = one / hit_count.when(any_hit, one);
    let avg_ra = sum_ra * inv_n;
    let avg_rb = sum_rb * inv_n;
    let avg_speed = sum_vn * inv_n;
    let avg_arm = sum_arm * inv_n;
    let k_eff = a.point_normal_inv_mass(b, n, avg_ra, avg_rb);
    let valid = s.mask_and(any_hit, k_eff.gt(z));
    if !s.any_true(valid) {
        return;
    }
    let dp = (avg_speed / k_eff.when(valid, one)).when(valid, z).flush();
    a.impulse_pair_masked(b, avg_ra, avg_rb, n * dp, valid);
    let mut shares = [[0.; W]; 4];
    let share = dp * inv_n;
    for (dst, hit) in shares.iter_mut().zip(hit_points) {
        *dst = share.when(hit, z).lanes::<W>();
    }
    let dp_l = dp.lanes::<W>();
    let arm_l = avg_arm.lanes::<W>();
    let spd_l = max_speed.lanes::<W>();
    let valid_l = one.when(valid, z).lanes::<W>();
    let Some(cold_mut) = c.cold.as_deref_mut() else {
        return;
    };
    for i in 0..W {
        if !active[i] || valid_l[i] == 0.0 {
            continue;
        }
        let total_prop = flush_subnormal_f32(cold_mut.propagate_lambda.0[i] + dp_l[i]);
        cold_mut.bounced[i] = true;
        cold_mut.propagate_lambda.0[i] = total_prop;
        cold_mut.propagate_twist_load.0[i] =
            flush_subnormal_f32(cold_mut.propagate_twist_load.0[i] + dp_l[i] * arm_l[i]);
        c.substep_peak.0[i] = max_f32(c.substep_peak.0[i], total_prop);
        if c.any_measure {
            cold_mut.approach.0[i] = max_f32(cold_mut.approach.0[i], spd_l[i]);
        }
        for (k, share) in shares.iter().enumerate().take(count) {
            c.points[k].extra_load.0[i] += share[i];
            cold_mut.incoming[k].0[i] = 0.0;
            c.points[k].lambda.0[i] = 0.0;
        }
        c.tangent_u.0[i] = 0.0;
        c.tangent_v.0[i] = 0.0;
        c.spin.0[i] = 0.0;
        if c.has_rolling {
            cold_mut.roll.set(i, Vec3::ZERO);
        }
    }
}

impl<const W: usize> Patch<W> {
    // Keep all four loads inside the dispatch target-feature boundary.
    #[inline(always)]
    fn read_lambdas<S: Simd>(&self, s: S) -> [X<S>; 4] {
        [
            self.points[0].lambda.read(s),
            self.points[1].lambda.read(s),
            self.points[2].lambda.read(s),
            self.points[3].lambda.read(s),
        ]
    }
}

/// Restitution (`iter == 0`) and final inelastic projection + reporting (`iter != 0`, `Pass::Finish`).
#[cfg_attr(not(debug_assertions), inline(always))]
#[allow(clippy::too_many_arguments)]
pub(super) fn patch_finish<S: Simd, C: ContactMass<S>, A: SideA<S, C>, const W: usize>(
    s: S,
    c: &mut Patch<W>,
    a: &mut A,
    b: &mut ContactBody<S, C>,
    iter: u32,
    cfg: SolverConfig,
    active: &[bool; W],
    pose: bool,
) {
    let z = X::splat(s, 0.);
    let one = X::splat(s, 1.);
    let zero = V(z, z, z);
    let n = c.normal.read(s);
    let ra = c.center_ra.read(s);
    let rb = c.center_rb.read(s);
    let count = c.max_points;
    let lambda = c.read_lambdas(s);
    if iter == 0 {
        if cfg.enable_restitution_propagation || !c.has_restitution {
            return;
        }
        let Some(cold) = c.cold.as_deref() else {
            return;
        };

        let mut sum = z;
        let (mut ta, mut tb) = (zero, zero);
        let mut any_eligible = z.gt(one);
        for (k, &l) in lambda.iter().enumerate().take(count) {
            let eligible = policy::restitution_mask(cold.incoming[k].read(s), cfg);
            let lk = l.when(eligible, z);
            let (x, y) = c.points[k].arms(s);
            sum = sum + lk;
            ta = ta + x.cross(n) * lk;
            tb = tb + y.cross(n) * lk;
            any_eligible = s.mask_or(any_eligible, s.mask_and(eligible, lk.gt(z)));
        }
        if !s.any_true(any_eligible) {
            return;
        }
        let e = one + cold.restitution.read(s);
        let (bounced, delta) = a.finish_impulse(b, n, sum, ta, tb, e, any_eligible);
        if s.any_true(bounced) {
            let bounced_l = one.when(bounced, z).lanes::<W>();
            let multipliers = (one + delta).lanes::<W>();
            let loads = (sum + sum * delta).lanes::<W>();
            let Some(cold) = c.cold.as_deref_mut() else {
                return;
            };
            for i in 0..W {
                if !active[i] || bounced_l[i] == 0.0 {
                    continue;
                }
                cold.bounced[i] = true;
                c.substep_peak.0[i] = max_f32(c.substep_peak.0[i], loads[i]);
                let mut remaining_load = 0.0;
                for k in 0..count {
                    if policy::can_bounce(cold.incoming[k].0[i], cfg) {
                        cold.incoming[k].0[i] = 0.0;
                        c.points[k].extra_load.0[i] += c.points[k].lambda.0[i] * multipliers[i];
                        c.points[k].lambda.0[i] = 0.0;
                    } else {
                        remaining_load += c.points[k].lambda.0[i];
                    }
                }
                if remaining_load <= 0.0 {
                    c.tangent_u.0[i] = 0.0;
                    c.tangent_v.0[i] = 0.0;
                    c.spin.0[i] = 0.0;
                    if c.has_rolling {
                        cold.roll.set(i, Vec3::ZERO);
                    }
                }
            }
        }
        return;
    }
    // Pass 1 (iter == 1): pure inelastic non-penetration propagation so resting
    // lower contacts pushed down by an upper rebound never end the substep with v_n < 0.
    let mut projected = [z; 4];
    let gap = build_gap(s, c, a, b, n, pose);
    // A symmetric four-point support must not acquire a torque from
    // the order of its corners in this final projection.
    let mut balanced = z.gt(one);
    if c.has_balanced
        && let Some(cold) = c.cold.as_deref()
    {
        let speed = n.dot(a.rel_vel(b, ra, rb));
        balanced = cold.balanced.read(s).gt(z);
        for pt in &c.points {
            let (x, y) = pt.arms(s);
            balanced = s.mask_and(
                balanced,
                s.mask_and(
                    n.dot(a.rel_vel(b, x, y)).eq(speed),
                    s.mask_not(gap.at(x, y, pt.separation.read(s)).gt(z)),
                ),
            );
        }
        let k = a.normal_inv_mass(b, n);
        let hit = s.mask_and(balanced, s.mask_and(z.gt(speed), k.gt(z)));
        if s.any_true(hit) {
            let dp = (-speed / k.when(hit, one)).when(hit, z);
            a.impulse_pair_masked(b, ra, rb, n * dp, hit);
            let share = dp / c.count.read(s).max(one);
            for (k, load) in projected.iter_mut().take(count).enumerate() {
                *load = share.when(c.count.read(s).gt(X::splat(s, k as f32)), z);
            }
        }
    }
    let all_balanced =
        c.has_balanced && !s.any_true(s.mask_and(c.count.read(s).gt(z), s.mask_not(balanced)));
    if !all_balanced {
        let paired = if c.has_paired {
            c.paired.read(s).gt(z)
        } else {
            z.gt(one)
        };
        if c.has_paired {
            let block = s.mask_and(paired, s.mask_not(balanced));
            if s.any_true(block) {
                for k in [0, 2] {
                    let (x0, y0) = c.points[k].arms(s);
                    let (x1, y1) = c.points[k + 1].arms(s);
                    let d0 = gap.at(x0, y0, c.points[k].separation.read(s));
                    let d1 = gap.at(x1, y1, c.points[k + 1].separation.read(s));
                    let v0 = n.dot(a.rel_vel(b, x0, y0));
                    let v1 = n.dot(a.rel_vel(b, x1, y1));
                    let diag0 = c.points[k].mass.read(s);
                    let diag1 = c.points[k + 1].mass.read(s);
                    let act0 = s.mask_and(block, s.mask_and(s.mask_not(d0.gt(z)), diag0.gt(z)));
                    let act1 = s.mask_and(block, s.mask_and(s.mask_not(d1.gt(z)), diag1.gt(z)));
                    let hit = s.mask_or(s.mask_and(act0, z.gt(v0)), s.mask_and(act1, z.gt(v1)));
                    if s.any_true(hit) {
                        let cross = c.coupling[k / 2].read(s).when(s.mask_and(act0, act1), z);
                        let [l0, l1] = normal_block(
                            s,
                            diag0.when(act0, z),
                            cross,
                            diag1.when(act1, z),
                            (-v0).when(act0, z),
                            (-v1).when(act1, z),
                        );
                        let u = l0.when(block, z);
                        let v = l1.when(block, z);
                        a.impulse_block(b, n * (u + v), x0 * u + x1 * v, y0 * u + y1 * v, n);
                        projected[k] = projected[k] + u;
                        projected[k + 1] = projected[k + 1] + v;
                    }
                }
            }
        }
        let point_mask = if c.has_paired {
            s.mask_and(
                c.count.read(s).gt(z),
                s.mask_and(s.mask_not(paired), s.mask_not(balanced)),
            )
        } else {
            s.mask_and(c.count.read(s).gt(z), s.mask_not(balanced))
        };
        if !c.has_paired || s.any_true(point_mask) {
            for (k, projection) in projected.iter_mut().enumerate().take(count) {
                let (x, y) = c.points[k].arms(s);
                let d = gap.at(x, y, c.points[k].separation.read(s));
                let v_rel = n.dot(a.rel_vel(b, x, y));
                let live = s.mask_and(point_mask, c.count.read(s).gt(X::splat(s, k as f32)));
                let m = c.points[k].mass.read(s);
                let hit = s.mask_and(
                    live,
                    s.mask_and(s.mask_not(d.gt(z)), s.mask_and(z.gt(v_rel), m.gt(z))),
                );
                if s.any_true(hit) {
                    let dp = (-(m * v_rel)).max(z).when(hit, z).flush();
                    a.impulse_pair_masked(b, x, y, n * dp, hit);
                    *projection = *projection + dp;
                }
            }
        }
    }
    let mut any_projected = false;
    for p in &projected {
        if s.any_true(p.gt(z)) {
            any_projected = true;
            break;
        }
    }
    if any_projected {
        // A multi-point patch may still have separated witnesses even
        // when one corner projects. Use the same eligibility as Relax.
        let mut eligible = [[true; W]; 4];
        if count > 1 {
            for (k, point) in c.points.iter().enumerate().take(count) {
                let (x, y) = point.arms(s);
                eligible[k] = z
                    .when(
                        gap.separated(gap.at(x, y, point.separation.read(s)), lambda[k]),
                        one,
                    )
                    .lanes::<W>()
                    .map(|value| value > 0.);
            }
        }
        let mut lanes = [[0.; W]; 4];
        for (dst, p) in lanes.iter_mut().zip(projected) {
            *dst = p.lanes::<W>();
        }
        let projected = lanes;
        for (i, &enabled) in active.iter().enumerate() {
            // Another lane's projection cannot turn speculative warm impulses into a hit.
            if !enabled || !projected[..count].iter().any(|p| p[i] > 0.) {
                continue;
            }
            let mut load = 0.;
            for (k, point) in c.points.iter_mut().enumerate().take(count) {
                point.extra_load.0[i] += projected[k][i];
                if eligible[k][i] {
                    load += point.lambda.0[i] + point.extra_load.0[i];
                }
            }
            c.substep_peak.0[i] = max_f32(c.substep_peak.0[i], load);
        }
    }
    // Finish(1) runs exactly once per active substep. Keep the final lambda
    // for warm starting, and report the sum of completed substeps separately.
    for (i, &live) in active.iter().enumerate() {
        if live {
            c.peak.0[i] += ::core::mem::take(&mut c.substep_peak.0[i]);
            for p in &mut c.points[..count] {
                p.reported.0[i] += p.lambda.0[i] + ::core::mem::take(&mut p.extra_load.0[i]);
            }
        }
    }
    // Clear propagated-bounce-only friction warm cache after Relax so velocities retain the
    // bounce friction impulse while the next substep/tick never warm-starts stale separation drag.
    if cfg.enable_restitution_propagation
        && c.has_restitution
        && let Some(cold_mut) = c.cold.as_deref_mut()
    {
        for (i, &is_active) in active.iter().enumerate() {
            if !is_active || cold_mut.propagate_lambda.0[i] <= 0.0 {
                continue;
            }
            let mut remaining_load = 0.0;
            for pt in c.points.iter().take(count) {
                remaining_load += pt.lambda.0[i];
            }
            if remaining_load <= 0.0 {
                c.tangent_u.0[i] = 0.0;
                c.tangent_v.0[i] = 0.0;
                c.spin.0[i] = 0.0;
                if c.has_rolling {
                    cold_mut.roll.set(i, Vec3::ZERO);
                }
            }
            cold_mut.propagate_lambda.0[i] = 0.0;
            cold_mut.propagate_twist_load.0[i] = 0.0;
        }
    }
}

/// Warm-start contact kernel (`Pass::Warm`).
#[cfg_attr(not(debug_assertions), inline(always))]
#[allow(clippy::too_many_arguments)]
pub(super) fn patch_warm<S: Simd, C: ContactMass<S>, A: SideA<S, C>, const W: usize>(
    s: S,
    c: &mut Patch<W>,
    a: &mut A,
    b: &mut ContactBody<S, C>,
    step: u32,
    h: X<S>,
    active: &[bool; W],
    pose: bool,
) {
    let z = X::splat(s, 0.);
    let one = X::splat(s, 1.);
    let four = X::splat(s, 4.);
    let zero = V(z, z, z);
    let n = c.normal.read(s);
    let ra = c.center_ra.read(s);
    let rb = c.center_rb.read(s);
    let count = c.max_points;
    let lambda = c.read_lambdas(s);
    if !(c.any_measure && step > 0) && !c.has_rolling {
        let mut empty = c.tangent_u.read(s).eq(z);
        empty = s.mask_and(empty, c.tangent_v.read(s).eq(z));
        empty = s.mask_and(empty, c.spin.read(s).eq(z));
        for l in &lambda[..count] {
            empty = s.mask_and(empty, l.eq(z));
        }
        if !s.any_true(s.mask_not(empty)) {
            return;
        }
    }
    // Warming a pair uses its combined linear and angular impulses, just as
    // the paired push/relax sweep does. Keep the uniform centre path first.
    let mut uniform = if c.has_balanced
        && let Some(cold) = c.cold.as_deref()
    {
        cold.balanced.read(s).gt(z)
    } else {
        z.gt(one)
    };
    let mut speeds = [z; 4];
    if c.any_measure && step > 0 {
        let gap = build_gap(s, c, a, b, n, pose);
        for (k, &l) in lambda.iter().enumerate().take(count) {
            let (x, y) = c.points[k].arms(s);
            let v = n.dot(a.rel_vel(b, x, y));
            let g = gap.at(x, y, c.points[k].separation.read(s));
            let live = c.count.read(s).gt(X::splat(s, k as f32));
            let mid_hit = s.mask_and(live, s.mask_and(l.eq(z), s.mask_not((g + v * h).gt(z))));
            speeds[k] = (-v).max(z).when(mid_hit, z);
            if c.has_balanced {
                uniform = s.mask_and(uniform, l.eq(lambda[0]));
            }
        }
    } else if c.has_balanced {
        for l in &lambda[1..] {
            uniform = s.mask_and(uniform, l.eq(lambda[0]));
        }
    }
    let all_uniform =
        c.has_balanced && !s.any_true(s.mask_and(c.count.read(s).gt(z), s.mask_not(uniform)));
    if c.has_balanced {
        a.impulse_pair(b, ra, rb, n * ((four * lambda[0]).when(uniform, z)));
    }
    if !all_uniform {
        let paired = if c.has_paired {
            c.paired.read(s).gt(z)
        } else {
            z.gt(one)
        };
        if c.has_paired {
            let block = s.mask_and(paired, s.mask_not(uniform));
            if s.any_true(block) {
                let mut sum = z;
                let (mut moment_a, mut moment_b) = (zero, zero);
                for (k, l) in lambda.iter().enumerate() {
                    let (x, y) = c.points[k].arms(s);
                    let l = l.when(block, z);
                    sum = sum + l;
                    moment_a = moment_a + x * l;
                    moment_b = moment_b + y * l;
                }
                a.impulse_block(b, n * sum, moment_a, moment_b, n);
            }
        }
        if !c.has_paired || s.any_true(s.mask_and(c.count.read(s).gt(z), s.mask_not(paired))) {
            for (k, &l) in lambda.iter().enumerate().take(count) {
                let (x, y) = c.points[k].arms(s);
                let w = if c.has_paired { z.when(paired, l) } else { l };
                a.impulse_pair(b, x, y, n * w);
            }
        }
    }
    // Integrate the cached angular and linear friction impulses together.
    let tx = c.tangent_u.read(s);
    let ty = c.tangent_v.read(s);
    let has_t = s.mask_or(s.mask_not(tx.eq(z)), s.mask_not(ty.eq(z)));
    if s.any_true(has_t) {
        let u = c.u.read(s);
        let v = n.cross(u).flush();
        let tangent = (u * tx + v * ty).flush();
        a.impulse_pair_masked(b, ra, rb, tangent, has_t);
    }
    if c.resistance {
        let spin = c.spin.read(s);
        if c.has_rolling {
            if let Some(cold) = c.cold.as_deref() {
                let p = cold.roll.read(s) + n * spin;
                a.impulse_torque(b, p);
            }
        } else {
            let has_spin = s.mask_not(spin.eq(z));
            if s.any_true(has_spin) {
                a.impulse_torque_masked(b, n * spin, has_spin);
            }
        }
    }
    if c.any_measure && step > 0 {
        c.record_point_speeds(&speeds, active);
    }
}

/// Shared normal-impulse sweep for `Push` (`RELAX = false`) and `Relax` (`RELAX = true`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn solve_normal_sweep<
    S: Simd,
    C: ContactMass<S>,
    A: SideA<S, C>,
    const W: usize,
    const RELAX: bool,
>(
    s: S,
    c: &mut Patch<W>,
    a: &mut A,
    b: &mut ContactBody<S, C>,
    n: V<S>,
    ra: V<S>,
    rb: V<S>,
    h: X<S>,
    cfg: SolverConfig,
    active: &[bool; W],
    all_active: bool,
    pose: bool,
) -> (X<S>, [X<S>; 4]) {
    let z = X::splat(s, 0.);
    let one = X::splat(s, 1.);
    let four = X::splat(s, 4.);
    let count = c.max_points;
    let mut lambda = c.read_lambdas(s);
    let mut uniform = if c.has_balanced
        && let Some(cold) = c.cold.as_deref()
    {
        cold.balanced.read(s).gt(z)
    } else {
        z.gt(one)
    };
    let inv_mass = a.normal_inv_mass(b, n);
    let gap = build_gap(s, c, a, b, n, pose);
    // Off-centre patches can never take the balanced four-point path.
    // Avoid a second walk over their velocities and gaps in Push and Relax.
    let (mut speed, mut d) = (z, z);
    if c.has_balanced {
        let (x, y) = c.points[0].arms(s);
        speed = n.dot(a.rel_vel(b, x, y));
        d = gap.at(x, y, c.points[0].separation.read(s));
        for (k, &l) in lambda.iter().enumerate().take(count).skip(1) {
            let (x, y) = c.points[k].arms(s);
            let v = n.dot(a.rel_vel(b, x, y));
            uniform = s.mask_and(
                uniform,
                s.mask_and(
                    v.eq(speed),
                    gap.at(x, y, c.points[k].separation.read(s)).eq(d),
                ),
            );
            uniform = s.mask_and(uniform, l.eq(lambda[0]));
        }
    }
    let all_uniform =
        c.has_balanced && !s.any_true(s.mask_and(c.count.read(s).gt(z), s.mask_not(uniform)));
    let (rate, sm, si) = if !RELAX {
        if c.uniform_soft {
            (
                X::splat(s, c.soft_scalar[0]),
                X::splat(s, c.soft_scalar[1]),
                X::splat(s, c.soft_scalar[2]),
            )
        } else if let Some(cold) = c.cold.as_deref() {
            (
                cold.soft_bias_rate.read(s),
                cold.soft_mass_scale.read(s),
                cold.soft_impulse_scale.read(s),
            )
        } else {
            (z, one, z)
        }
    } else {
        (z, one, z)
    };
    let sweep = Sweep {
        h,
        rate,
        sm,
        si,
        limit: X::splat(s, -cfg.max_contact_push_speed),
    };
    let old = four * lambda[0];
    let next = if c.has_balanced {
        let m_bal = (one / inv_mass.when(inv_mass.gt(z), one)).when(inv_mass.gt(z), z);
        if RELAX {
            sweep.update_relax(speed, d, m_bal, old)
        } else {
            sweep.update_push(speed, d, m_bal, inv_mass, old, one)
        }
    } else {
        z
    };
    let share = (next * X::splat(s, 0.25)).flush();
    if c.has_balanced {
        let applied = four * share;
        a.impulse_pair(b, ra, rb, n * (applied - old).when(uniform, z));
    }
    if all_uniform {
        lambda.fill(share);
    } else {
        // Include centroid angular response (`center_k = inv_mass + (r_c x n)^T I^-1 (r_c x n)`)
        // so locked-translation hinges stay continuous across `inv_mass -> 0+` and match `inv_mass`
        // on centered patches.
        let center_k = if !RELAX {
            a.point_normal_inv_mass(b, n, ra, rb)
        } else {
            inv_mass
        };
        let paired = if c.has_paired {
            c.paired.read(s).gt(z)
        } else {
            z.gt(one)
        };
        if c.has_paired {
            let block = s.mask_and(paired, s.mask_not(uniform));
            if s.any_true(block) {
                let eps = X::splat(s, 1e-20);
                let has_stiff = sm.gt(eps);
                let zero_stiff = s.mask_not(has_stiff);
                let ratio = if RELAX {
                    z
                } else {
                    si * (one / sm.when(has_stiff, one))
                };
                for k in [0, 2] {
                    let cross = c.coupling[k / 2].read(s);
                    // Both rows see the same pre-impulse velocities.
                    let row0 = sweep.row(
                        &c.points[k],
                        &gap,
                        a,
                        b,
                        n,
                        center_k,
                        ratio,
                        zero_stiff,
                        cross,
                        lambda[k],
                        lambda[k + 1],
                        RELAX,
                    );
                    let row1 = sweep.row(
                        &c.points[k + 1],
                        &gap,
                        a,
                        b,
                        n,
                        center_k,
                        ratio,
                        zero_stiff,
                        cross,
                        lambda[k + 1],
                        lambda[k],
                        RELAX,
                    );
                    let [mut l0, mut l1] =
                        normal_block(s, row0.diag, cross, row1.diag, row0.rhs, row1.rhs);
                    if RELAX {
                        let tol = X::splat(s, policy::ENGAGED_GAP);
                        let engaged0 = s.mask_or(
                            s.mask_not(row0.gap.gt(z)),
                            s.mask_and(lambda[k].gt(z), s.mask_not(row0.gap.gt(tol))),
                        );
                        let engaged1 = s.mask_or(
                            s.mask_not(row1.gap.gt(z)),
                            s.mask_and(lambda[k + 1].gt(z), s.mask_not(row1.gap.gt(tol))),
                        );
                        l0 = l0.when(engaged0, l0.min(lambda[k]));
                        l1 = l1.when(engaged1, l1.min(lambda[k + 1]));
                    }
                    let u = (l0 - lambda[k]).when(block, z);
                    let v = (l1 - lambda[k + 1]).when(block, z);
                    a.impulse_block(
                        b,
                        n * (u + v),
                        row0.ra * u + row1.ra * v,
                        row0.rb * u + row1.rb * v,
                        n,
                    );
                    lambda[k] = l0.when(block, lambda[k]);
                    lambda[k + 1] = l1.when(block, lambda[k + 1]);
                }
            }
        }
        let point = if c.has_paired {
            s.mask_and(c.count.read(s).gt(z), s.mask_not(paired))
        } else {
            c.count.read(s).gt(z)
        };
        if !c.has_paired || s.any_true(point) {
            let point_count = c.count.read(s);
            for (k, l) in lambda.iter_mut().enumerate().take(count) {
                let (x, y) = c.points[k].arms(s);
                let mass = c.points[k].mass.read(s);
                let v_rel = n.dot(a.rel_vel(b, x, y));
                let g = gap.at(x, y, c.points[k].separation.read(s));
                let new = if RELAX {
                    sweep.update_relax(v_rel, g, mass, *l)
                } else {
                    sweep.update_push(v_rel, g, mass, center_k, *l, point_count)
                };
                a.impulse_pair(b, x, y, n * (new - *l).when(point, z));
                *l = new.when(point, *l);
            }
        }
        if c.has_balanced {
            for l in &mut lambda {
                *l = share.when(uniform, *l);
            }
        }
    }
    let mut load = z;
    for l in lambda {
        load = load + l;
    }
    // Only witnesses that reached the surface at the integrated pose
    // contribute to Hit or restitution. Keep the warm cache independent.
    let mut compression = z;
    if RELAX
        && c.any_measure
        && let Some(cold) = c.cold.as_deref_mut()
    {
        for (k, l) in lambda.iter().enumerate().take(count) {
            let (x, y) = c.points[k].arms(s);
            let separated = gap.separated(gap.at(x, y, c.points[k].separation.read(s)), *l);
            compression = compression + z.when(separated, *l);
            let inc = cold.incoming[k].read(s);
            let next_inc = z.when(separated, inc);
            if all_active {
                cold.incoming[k].store(s, next_inc);
            } else {
                let eligible = next_inc.lanes::<W>();
                for (i, &live) in active.iter().enumerate() {
                    if live {
                        cold.incoming[k].0[i] = eligible[i];
                    }
                }
            }
        }
    }
    if all_active {
        for (k, &l) in lambda.iter().enumerate().take(count) {
            c.points[k].lambda.store(s, l);
        }
        if RELAX && c.any_measure {
            c.substep_peak
                .store(s, c.substep_peak.read(s).max(compression));
        }
    } else {
        let values = [
            lambda[0].lanes::<W>(),
            lambda[1].lanes::<W>(),
            lambda[2].lanes::<W>(),
            lambda[3].lanes::<W>(),
        ];
        let loads = if RELAX && c.any_measure {
            compression.lanes::<W>()
        } else {
            [0.0; W]
        };
        for i in 0..W {
            if active[i] {
                for (k, v) in values.iter().enumerate().take(count) {
                    c.points[k].lambda.0[i] = v[i];
                }
                if RELAX && c.any_measure {
                    c.substep_peak.0[i] = max_f32(c.substep_peak.0[i], loads[i]);
                }
            }
        }
    }
    (load, lambda)
}

/// Soft-bias normal solve with stale-friction retraction (`Pass::Push`).
#[cfg_attr(not(debug_assertions), inline(always))]
#[allow(clippy::too_many_arguments)]
pub(super) fn patch_push<S: Simd, C: ContactMass<S>, A: SideA<S, C>, const W: usize>(
    s: S,
    c: &mut Patch<W>,
    a: &mut A,
    b: &mut ContactBody<S, C>,
    h: X<S>,
    cfg: SolverConfig,
    active: &[bool; W],
    all_active: bool,
    pose: bool,
) {
    let z = X::splat(s, 0.);
    let n = c.normal.read(s);
    let ra = c.center_ra.read(s);
    let rb = c.center_rb.read(s);
    let count = c.max_points;
    let (load, lambda) = solve_normal_sweep::<S, C, A, W, false>(
        s, c, a, b, n, ra, rb, h, cfg, active, all_active, pose,
    );
    // Push must retract stale friction before the pose is integrated.
    let tx = c.tangent_u.read(s);
    let ty = c.tangent_v.read(s);
    let friction = c.friction.read(s);
    let slide_cap = friction_limit(load, friction);
    let spin = c.spin.read(s);
    let has_spin = c.resistance && s.any_true(s.mask_not(spin.eq(z)));
    let (nx, ny, remaining, t_changed) = plane_clamp_uv(tx, ty, slide_cap, has_spin);
    if s.any_true(t_changed) {
        let u = c.u.read(s);
        let v = n.cross(u).flush();
        let dt = (u * (nx - tx) + v * (ny - ty)).flush();
        a.impulse_pair_masked(b, ra, rb, dt, t_changed);
        if all_active {
            c.tangent_u.store(s, nx);
            c.tangent_v.store(s, ny);
        } else {
            let nx_l = nx.lanes::<W>();
            let ny_l = ny.lanes::<W>();
            for i in 0..W {
                if active[i] {
                    c.tangent_u.0[i] = nx_l[i];
                    c.tangent_v.0[i] = ny_l[i];
                }
            }
        }
    }
    if !c.resistance {
        return;
    }
    if has_spin {
        let mut twist_load = z;
        for (k, &l) in lambda.iter().enumerate().take(count) {
            twist_load = twist_load + c.points[k].arm.read(s) * l;
        }
        let patch_cap = remaining * friction_limit(twist_load, friction);
        let cap = if c.has_twist {
            if let Some(cold) = c.cold.as_deref() {
                friction_limit(load, cold.twist.read(s)) + patch_cap
            } else {
                patch_cap
            }
        } else {
            patch_cap
        };
        let twist = spin.min(cap).max(-cap).flush();
        let tw_changed = s.mask_not(twist.eq(spin));
        if s.any_true(tw_changed) {
            a.impulse_torque_masked(b, n * (twist - spin), tw_changed);
            if all_active {
                c.spin.store(s, twist);
            } else {
                let tw_l = twist.lanes::<W>();
                for i in 0..W {
                    if active[i] {
                        c.spin.0[i] = tw_l[i];
                    }
                }
            }
        }
    }
    if !c.has_rolling {
        return;
    }
    let Some(cold) = c.cold.as_deref_mut() else {
        return;
    };
    let u = c.u.read(s);
    let v = n.cross(u).flush();
    let roll = cold.roll.read(s);
    let roll_cap = friction_limit(load, cold.rolling.read(s));
    let (r, _) = plane_retract(u, v, roll, roll_cap, false);
    a.impulse_torque(b, r - roll);
    if all_active {
        cold.roll.store(s, r);
    } else {
        let r = r.lanes::<W>();
        for i in 0..W {
            if active[i] {
                cold.roll.set(i, r[i]);
            }
        }
    }
}

/// Velocity-relaxation normal + friction + twist + rolling solve (`Pass::Relax`).
#[cfg_attr(not(debug_assertions), inline(always))]
#[allow(clippy::too_many_arguments)]
pub(super) fn patch_relax<S: Simd, C: ContactMass<S>, A: SideA<S, C>, const W: usize>(
    s: S,
    c: &mut Patch<W>,
    a: &mut A,
    b: &mut ContactBody<S, C>,
    h: X<S>,
    cfg: SolverConfig,
    active: &[bool; W],
    all_active: bool,
    pose: bool,
) {
    let z = X::splat(s, 0.);
    let n = c.normal.read(s);
    let ra = c.center_ra.read(s);
    let rb = c.center_rb.read(s);
    let count = c.max_points;
    let (load, lambda) = solve_normal_sweep::<S, C, A, W, true>(
        s, c, a, b, n, ra, rb, h, cfg, active, all_active, pose,
    );
    // When Pass::Propagate already applied a normal bounce impulse, carry it
    // into Relax as a friction cone floor (`max(lambda, propagate_lambda)`).
    let tx = c.tangent_u.read(s);
    let ty = c.tangent_v.read(s);
    let friction = c.friction.read(s);
    let friction_load = if c.has_restitution
        && let Some(cold) = c.cold.as_deref()
    {
        load.max(cold.propagate_lambda.read(s))
    } else {
        load
    };
    let slide_cap = friction_limit(friction_load, friction);
    let u = c.u.read(s);
    let v = n.cross(u).flush();
    let base_rel = a.rel_vel(b, ra, rb);
    let rel = if c.has_speed {
        if let Some(cold) = c.cold.as_deref() {
            base_rel - u * cold.speed.read(s) - v * cold.speed_v.read(s)
        } else {
            base_rel
        }
    } else {
        base_rel
    };
    let dx = u.dot(rel);
    let dy = v.dot(rel);
    let trial_x = tx - (c.tangent_mass_xx.read(s) * dx + c.tangent_mass_xy.read(s) * dy);
    let trial_y = ty - (c.tangent_mass_xy.read(s) * dx + c.tangent_mass_yy.read(s) * dy);
    let (nx, ny, remaining, _) = plane_clamp_uv(trial_x, trial_y, slide_cap, c.resistance);
    let dt = (u * (nx - tx) + v * (ny - ty)).flush();
    a.impulse_pair(b, ra, rb, dt);
    if !c.resistance {
        if all_active {
            c.tangent_u.store(s, nx);
            c.tangent_v.store(s, ny);
        } else {
            let nx_l = nx.lanes::<W>();
            let ny_l = ny.lanes::<W>();
            for i in 0..W {
                if active[i] {
                    c.tangent_u.0[i] = nx_l[i];
                    c.tangent_v.0[i] = ny_l[i];
                }
            }
        }
        return;
    }
    let spin = c.spin.read(s);
    let mut twist_load = z;
    for (k, &l) in lambda.iter().enumerate().take(count) {
        twist_load = twist_load + c.points[k].arm.read(s) * l;
    }
    if c.has_restitution
        && let Some(cold) = c.cold.as_deref()
    {
        twist_load = twist_load.max(cold.propagate_twist_load.read(s));
    }
    let patch_cap = remaining * friction_limit(twist_load, friction);
    let cap = if c.has_twist {
        if let Some(cold) = c.cold.as_deref() {
            friction_limit(friction_load, cold.twist.read(s)) + patch_cap
        } else {
            patch_cap
        }
    } else {
        patch_cap
    };
    let rel_w = a.rel_w(b.w);
    let mut twist_speed = n.dot(rel_w);
    if c.has_speed
        && let Some(cold) = c.cold.as_deref()
    {
        twist_speed = twist_speed - cold.spin_speed.read(s);
    }
    let trial = spin - c.spin_mass.read(s) * twist_speed;
    let twist = trial.min(cap).max(-cap).flush();
    a.impulse_torque(b, n * (twist - spin));
    if !c.has_rolling {
        if all_active {
            c.tangent_u.store(s, nx);
            c.tangent_v.store(s, ny);
            c.spin.store(s, twist);
        } else {
            let nx_l = nx.lanes::<W>();
            let ny_l = ny.lanes::<W>();
            let twist_l = twist.lanes::<W>();
            for i in 0..W {
                if active[i] {
                    c.tangent_u.0[i] = nx_l[i];
                    c.tangent_v.0[i] = ny_l[i];
                    c.spin.0[i] = twist_l[i];
                }
            }
        }
        return;
    }
    let Some(cold) = c.cold.as_deref_mut() else {
        return;
    };
    let roll = cold.roll.read(s);
    let roll_cap = friction_limit(friction_load, cold.rolling.read(s));
    let (r, _) = plane(
        u,
        v,
        roll,
        rel_w,
        [
            cold.roll_mass_xx.read(s),
            cold.roll_mass_xy.read(s),
            cold.roll_mass_yy.read(s),
        ],
        roll_cap,
        false,
    );
    a.impulse_torque(b, r - roll);
    if all_active {
        c.tangent_u.store(s, nx);
        c.tangent_v.store(s, ny);
        c.spin.store(s, twist);
        cold.roll.store(s, r);
    } else {
        let nx_l = nx.lanes::<W>();
        let ny_l = ny.lanes::<W>();
        let twist_l = twist.lanes::<W>();
        let r = r.lanes::<W>();
        for i in 0..W {
            if active[i] {
                c.tangent_u.0[i] = nx_l[i];
                c.tangent_v.0[i] = ny_l[i];
                c.spin.0[i] = twist_l[i];
                cold.roll.set(i, r[i]);
            }
        }
    }
}
