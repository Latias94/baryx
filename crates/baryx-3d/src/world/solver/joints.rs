use super::*;

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn inv_k_fallback<const W: usize>(
    fb: [f32; W],
    k_raw: [[f32; W]; 6],
    linear: [Vec3; W],
    arm_a: [Vec3; W],
    arm_b: [Vec3; W],
    tensor_a: [SymMat3; W],
    tensor_b: [SymMat3; W],
    out: &mut [[f32; W]; 6],
) {
    for i in 0..W {
        if fb[i] > 0.0 {
            let m = crate::mass::anchor_inverse(
                linear[i],
                [arm_a[i], arm_b[i]],
                [tensor_a[i], tensor_b[i]],
            )
            .unwrap_or_else(|| {
                crate::mass::solve_spd3(SymMat3 {
                    xx: k_raw[0][i],
                    xy: k_raw[1][i],
                    xz: k_raw[2][i],
                    yy: k_raw[3][i],
                    yz: k_raw[4][i],
                    zz: k_raw[5][i],
                })
            });
            out[0][i] = m.xx;
            out[1][i] = m.xy;
            out[2][i] = m.xz;
            out[3][i] = m.yy;
            out[4][i] = m.yz;
            out[5][i] = m.zz;
        }
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn compute_inv_k<S: Simd, C: ContactMass<S>, A: SideA<S, C>, const W: usize>(
    s: S,
    a: &A,
    b: &ContactBody<S, C>,
    ra: V<S>,
    rb: V<S>,
    active: &[bool; W],
    all_active: bool,
) -> [X<S>; 6] {
    let z = X::splat(s, 0.);
    let one = X::splat(s, 1.);
    let (lin, entries) = a.anchor_k(b, ra, rb);
    let [kxx, _kxy, _kxz, kyy, _kyz, kzz] = entries;
    let scale = kxx.max(kyy.max(kzz));
    // A generic array map or fold can be outlined outside the AVX2 boundary.
    let mut pos = scale.gt(z);
    for k in &entries {
        pos = s.mask_and(pos, s.is_finite(k.1));
    }
    let inv_s = one / scale.when(pos, one);
    let pos = s.mask_and(pos, s.is_finite(inv_s.1));
    let inv_s = inv_s.when(pos, z);
    let mut scaled = entries;
    for k in &mut scaled {
        *k = k.when(pos, z) * inv_s;
    }
    let [xx, xy, xz, yy, yz, zz] = scaled;
    let cxx = yy * zz - yz * yz;
    let cxy = xz * yz - xy * zz;
    let cxz = xy * yz - xz * yy;
    let cyy = xx * zz - xz * xz;
    let cyz = xy * xz - xx * yz;
    let czz = xx * yy - xy * xy;
    let t = xx + yy + zz;
    let cof_tr = cxx + cyy + czz;
    let det = xx * cxx + xy * cxy + xz * cxz;
    let full = s.mask_and(
        s.mask_and(
            pos,
            s.mask_and(det.gt(z), cof_tr.gt(X::splat(s, 1e-6) * t * t)),
        ),
        s.mask_and(det.gt(X::splat(s, 1e-3) * t * cof_tr), s.is_finite(det.1)),
    );
    let scaled_inverse = inv_s / det.when(full, one);
    let full = s.mask_and(full, s.is_finite(scaled_inverse.1));
    let inv_det = scaled_inverse.when(full, z);
    let inv_cols = [
        cxx * inv_det,
        cxy * inv_det,
        cxz * inv_det,
        cyy * inv_det,
        cyz * inv_det,
        czz * inv_det,
    ];
    let mut full = full;
    for m in &inv_cols {
        full = s.mask_and(full, s.is_finite(m.1));
    }
    let need_fallback = if all_active {
        s.mask_not(full)
    } else {
        let act = X::load::<W>(s, |i| if active[i] { 1. } else { 0. }).gt(z);
        s.mask_and(act, s.mask_not(full))
    };
    if !s.any_true(need_fallback) {
        return inv_cols;
    }
    let fb = one.when(need_fallback, z).lanes::<W>();
    let mut k_raw = [[0.; W]; 6];
    let mut out = [[0.; W]; 6];
    for i in 0..6 {
        k_raw[i] = entries[i].lanes::<W>();
        out[i] = inv_cols[i].lanes::<W>();
    }
    inv_k_fallback::<W>(
        fb,
        k_raw,
        lin.lanes::<W>(),
        ra.lanes::<W>(),
        rb.lanes::<W>(),
        a.tensors_a::<W>(),
        b.m.tensors::<W>(),
        &mut out,
    );
    let mut result = inv_cols;
    for i in 0..6 {
        result[i] = X(s, s.load_f32s(&out[i]));
    }
    result
}

#[cfg_attr(not(debug_assertions), inline(always))]
#[allow(clippy::too_many_arguments)]
pub(super) fn spherical_kernel<S: Simd, C: ContactMass<S>, A: SideA<S, C>, const W: usize>(
    s: S,
    j: &mut Anchors<W>,
    cols: &AnchorSoftCols<W>,
    a: &mut A,
    b: &mut ContactBody<S, C>,
    pass: Pass,
    step: u32,
    active: &[bool; W],
    all_active: bool,
) {
    let pose_id = step + u32::from(pass == Pass::Relax);
    if pass == Pass::Warm {
        debug_assert_eq!(j.pose_epoch, pose_id);
        let ra = j.cur_ra.read(s);
        let rb = j.cur_rb.read(s);
        let old = j.linear.read(s);
        a.impulse_pair(b, ra, rb, old);
        return;
    }
    let (ra, rb, inv_k) = if j.pose_epoch != pose_id {
        let ra = a.rotate_fwd(j.ra.read(s));
        let rb = b.rotate(j.rb.read(s));
        let gap = j.base.read(s) + a.sub_p(b.p) + (rb - ra);
        j.cur_ra.store(s, ra);
        j.cur_rb.store(s, rb);
        j.cur_gap.store(s, gap);
        j.pose_epoch = pose_id;
        let inv_k = compute_inv_k::<S, C, A, W>(s, a, b, ra, rb, active, all_active);
        for (dst, col) in j.inv_k.iter_mut().zip(inv_k) {
            dst.store(s, col);
        }
        j.k_epoch = pose_id;
        (ra, rb, inv_k)
    } else {
        let ra = j.cur_ra.read(s);
        let rb = j.cur_rb.read(s);
        let inv_k = if j.k_epoch != pose_id {
            let inv_k = compute_inv_k::<S, C, A, W>(s, a, b, ra, rb, active, all_active);
            for (dst, col) in j.inv_k.iter_mut().zip(inv_k) {
                dst.store(s, col);
            }
            j.k_epoch = pose_id;
            inv_k
        } else {
            let mut cols = [X::splat(s, 0.); 6];
            for (dst, src) in cols.iter_mut().zip(&j.inv_k) {
                *dst = src.read(s);
            }
            cols
        };
        (ra, rb, inv_k)
    };
    let old = j.linear.read(s);
    let v = a.rel_vel(b, ra, rb);
    let m_inv = M(
        V(inv_k[0], inv_k[1], inv_k[2]),
        V(inv_k[1], inv_k[3], inv_k[4]),
        V(inv_k[2], inv_k[4], inv_k[5]),
    );
    let d = if pass == Pass::Relax && !j.has_soft_relax {
        m_inv.mul(v * X::splat(s, -1.))
    } else if j.uniform_soft {
        let rate = X::splat(s, j.soft_scalar[0]);
        let scale = X::splat(s, j.soft_scalar[1]);
        let decay = X::splat(s, j.soft_scalar[2]);
        let gap = j.cur_gap.read(s);
        m_inv.mul(v + gap * rate) * scale - old * decay
    } else {
        let z = X::splat(s, 0.);
        let neg_one = X::splat(s, -1.);

        let (rate, scale, decay) = if pass == Pass::Relax {
            let soft = cols.soft_relax.read(s).gt(z);
            (
                cols.rate.read(s).when(soft, z),
                cols.scale.read(s).when(soft, neg_one),
                cols.decay.read(s).when(soft, z),
            )
        } else {
            (cols.rate.read(s), cols.scale.read(s), cols.decay.read(s))
        };
        let gap = j.cur_gap.read(s);
        m_inv.mul(v + gap * rate) * scale - old * decay
    };
    let next = (old + d).flush();
    if all_active {
        j.linear.store(s, next);
    } else {
        let l = next.lanes::<W>();
        for i in 0..W {
            if active[i] {
                j.linear.set(i, l[i]);
            }
        }
    }
    a.impulse_pair(b, ra, rb, d);
}

// Keep the ordinary, unbreakable path free of per-lane reaction work.
pub(super) struct Peaks<const W: usize> {
    pub(super) any: bool,
    pub(super) lanes: [breakage::Peak; W],
}
impl<const W: usize> Default for Peaks<W> {
    fn default() -> Self {
        Self {
            any: false,
            lanes: [breakage::Peak::default(); W],
        }
    }
}
// Reaction is homogeneous in the impulse columns. Rescale by an exact
// power of two if a finite vector overflowed the f32 squared norm.
pub(super) fn reaction_impulses(j: &Joint, linear: Vec3, qa: Quat, qb: Quat) -> (f64, f64) {
    let (f, t) = j.reaction(linear, qa, qb);
    if f.is_finite() && t.is_finite() {
        return (f.into(), t.into());
    }
    let scale = f32::from_bits((127 - 72) << 23);
    let mut scaled = *j;
    scaled.angular = j.angular * scale;
    scaled.rows = scaled.rows.map(|x| x * scale);
    let (fs, ts) = scaled.reaction(linear * scale, qa, qb);
    let recover = |v: f32, small: f32| {
        if v.is_finite() {
            f64::from(v)
        } else {
            f64::from(small) / f64::from(scale)
        }
    };
    (recover(f, fs), recover(t, ts))
}
impl<const W: usize> Peaks<W> {
    pub(super) fn set(&mut self, lane: usize, peak: breakage::Peak) {
        self.any |= peak.enabled;
        self.lanes[lane] = peak;
    }
}
#[derive(Default)]
pub(super) struct AnchorSoftCols<const W: usize> {
    pub(super) rate: Column<W>,
    pub(super) scale: Column<W>,
    pub(super) decay: Column<W>,
    pub(super) soft_relax: Column<W>,
}

// The high-volume spherical path caches rotated lever arms, gap, and 3x3
// inverse effective mass across Relax(step) -> Warm(step+1) -> Push(step+1).
// Optional breakage peaks and mixed-softness columns live out-of-line so hot
// batches stay compact in L2/L3.
pub(super) struct Anchors<const W: usize> {
    pub(super) cur_ra: Triplet<W>,
    pub(super) cur_rb: Triplet<W>,
    pub(super) linear: Triplet<W>,
    pub(super) inv_k: [Column<W>; 6],
    pub(super) cur_gap: Triplet<W>,
    pub(super) soft_scalar: [f32; 3],
    pub(super) pose_epoch: u32,
    pub(super) k_epoch: u32,
    pub(super) isotropic: bool,
    pub(super) has_soft: bool,
    pub(super) uniform_soft: bool,
    pub(super) all_soft: bool,
    pub(super) has_soft_relax: bool,
    pub(super) ra: Triplet<W>,
    pub(super) rb: Triplet<W>,
    pub(super) base: Triplet<W>,
}
impl<const W: usize> Default for Anchors<W> {
    fn default() -> Self {
        Self {
            cur_ra: Triplet::default(),
            cur_rb: Triplet::default(),
            linear: Triplet::default(),
            inv_k: [Column::default(); 6],
            cur_gap: Triplet::default(),
            soft_scalar: [0.0; 3],
            pose_epoch: 0,
            k_epoch: u32::MAX,
            isotropic: false,
            has_soft: false,
            uniform_soft: true,
            all_soft: false,
            has_soft_relax: false,
            ra: Triplet::default(),
            rb: Triplet::default(),
            base: Triplet::default(),
        }
    }
}
impl<const W: usize> Anchors<W> {
    pub(super) fn reset(&mut self, cols: &mut AnchorSoftCols<W>, len: usize) {
        self.pose_epoch = 0;
        self.k_epoch = u32::MAX;
        self.has_soft = false;
        self.uniform_soft = true;
        self.all_soft = false;
        self.has_soft_relax = false;
        self.soft_scalar = [0.0; 3];
        {
            for i in len..W {
                cols.rate.0[i] = 0.0;
                cols.scale.0[i] = 0.0;
                cols.decay.0[i] = 0.0;
                cols.soft_relax.0[i] = 0.0;
            }
        }
        for i in len..W {
            self.ra.set(i, Vec3::ZERO);
            self.rb.set(i, Vec3::ZERO);
            self.base.set(i, Vec3::ZERO);
            self.cur_ra.set(i, Vec3::ZERO);
            self.cur_rb.set(i, Vec3::ZERO);
            self.cur_gap.set(i, Vec3::ZERO);
            self.linear.set(i, Vec3::ZERO);
        }
    }
    // As in Joint::prepare, bounded spherical rows need no scalar inverse.
    // The SIMD kernel evaluates K at the current pose, including after Relax.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_spherical(
        &mut self,
        cols: &mut AnchorSoftCols<W>,
        i: usize,
        a: &Rigid,
        b: &Rigid,
        base: Vec3,
        frame: JointFrame3d,
        linear: Vec3,
        d: &JointDesc3d,
        h: f32,
    ) -> Res<bool> {
        let ra = a.rotation.rotate(frame.local_anchor_a);
        let rb = b.rotation.rotate(frame.local_anchor_b);
        let m = a.inv_mass + b.inv_mass;
        let bounded = |r: Vec3, t: SymMat3| {
            r.length_squared() < 1e12
                && if self.isotropic {
                    abs_f32(t.xx) < 1e12
                } else {
                    [t.xx, t.xy, t.xz, t.yy, t.yz, t.zz]
                        .into_iter()
                        .all(|x| abs_f32(x) < 1e12)
                }
        };
        let regular = [m.x, m.y, m.z]
            .into_iter()
            .all(|x| (1e-12..1e12).contains(&x))
            && bounded(ra, a.inv_i)
            && bounded(rb, b.inv_i);
        let soft = if d.hertz == 0.0 {
            Softness::rigid_joint(h)
        } else {
            Softness::from_hertz_zeta(d.hertz, d.zeta, h)
        };
        if !ra.length_squared().is_finite()
            || !rb.length_squared().is_finite()
            || !(base + rb - ra).length_squared().is_finite()
            || (!regular && !finite_tensor(anchor_mass(a, b, ra, rb)))
            || !soft.mass_scale.is_finite()
            || !soft.bias_rate.is_finite()
            || !soft.impulse_scale.is_finite()
        {
            return Ok(false);
        }
        self.set_row(cols, i, ra, rb, base, linear, soft, d.hertz > 0.0)?;
        Ok(true)
    }
    pub(super) fn try_set(&mut self, cols: &mut AnchorSoftCols<W>, i: usize, j: &Joint) -> Res {
        self.set_row(cols, i, j.ra, j.rb, j.base, j.linear, j.soft, j.is_soft())?;
        if matches!(j.kind, JointKind3d::Fixed)
            || matches!(j.kind, JointKind3d::Revolute(r) if r.is_plain())
        {
            self.set_inverse(i, j.mass);
            self.k_epoch = 0;
        }
        Ok(())
    }
    fn set_inverse(&mut self, i: usize, m: SymMat3) {
        for (col, x) in self
            .inv_k
            .iter_mut()
            .zip([m.xx, m.xy, m.xz, m.yy, m.yz, m.zz])
        {
            col.0[i] = x;
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn set_row(
        &mut self,
        cols: &mut AnchorSoftCols<W>,
        i: usize,
        ra: Vec3,
        rb: Vec3,
        base: Vec3,
        linear: Vec3,
        soft: Softness,
        is_soft: bool,
    ) -> Res {
        self.ra.set(i, ra);
        self.rb.set(i, rb);
        self.base.set(i, base);
        self.cur_ra.set(i, ra);
        self.cur_rb.set(i, rb);
        self.cur_gap.set(i, base + (rb - ra));
        self.linear.set(i, linear);
        let soft_arr = [soft.bias_rate, -soft.mass_scale, soft.impulse_scale];
        if !self.has_soft {
            self.soft_scalar = soft_arr;
            self.all_soft = is_soft;
            self.has_soft_relax = is_soft;
            self.has_soft = true;
        } else {
            self.has_soft_relax |= is_soft;
            if self.uniform_soft && (soft_arr != self.soft_scalar || is_soft != self.all_soft) {
                let prev_soft = if self.all_soft { 1.0 } else { 0.0 };
                cols.rate = Column([self.soft_scalar[0]; W]);
                cols.scale = Column([self.soft_scalar[1]; W]);
                cols.decay = Column([self.soft_scalar[2]; W]);
                cols.soft_relax = Column([prev_soft; W]);
                cols.rate.0[i] = soft_arr[0];
                cols.scale.0[i] = soft_arr[1];
                cols.decay.0[i] = soft_arr[2];
                cols.soft_relax.0[i] = if is_soft { 1.0 } else { 0.0 };
                self.uniform_soft = false;
                self.all_soft = false;
            } else if !self.uniform_soft {
                cols.rate.0[i] = soft_arr[0];
                cols.scale.0[i] = soft_arr[1];
                cols.decay.0[i] = soft_arr[2];
                cols.soft_relax.0[i] = if is_soft { 1.0 } else { 0.0 };
            }
        }
        Ok(())
    }
}
#[derive(Default)]
pub(super) struct MassExtra<const W: usize> {
    pub(super) linear_yz: [Column<W>; 2],
    pub(super) angular_rest: [Column<W>; 5],
}
#[derive(Default)]
pub(super) struct MassBase<const W: usize> {
    pub(super) linear_x: Column<W>,
    pub(super) angular_xx: Column<W>,
}
pub(super) struct Mass<'a, const W: usize> {
    pub(super) linear_x: &'a Column<W>,
    pub(super) angular_xx: &'a Column<W>,
    extra: &'a MassExtra<W>,
}
impl<const W: usize> Mass<'_, W> {
    #[inline(always)]
    pub(super) fn read_linear<S: Simd>(&self, s: S) -> V<S> {
        let lx = self.linear_x.read(s);
        let ex = self.extra;
        V(lx, ex.linear_yz[0].read(s), ex.linear_yz[1].read(s))
    }
    #[inline(always)]
    pub(super) fn read_inertia<S: Simd>(&self, s: S) -> M<S> {
        let xx = self.angular_xx.read(s);
        let ex = self.extra;
        let mut rest = [xx; 5];
        for (dst, src) in rest.iter_mut().zip(&ex.angular_rest) {
            *dst = src.read(s);
        }
        let [xy, xz, yy, yz, zz] = rest;
        M(V(xx, xy, xz), V(xy, yy, yz), V(xz, yz, zz))
    }
    pub(super) fn rigid(&self, i: usize, rotation: Quat, state: BodyState3d) -> Rigid {
        let lx = self.linear_x.0[i];
        let xx = self.angular_xx.0[i];
        let ex = self.extra;
        Rigid {
            inv_mass: Vec3::new(lx, ex.linear_yz[0].0[i], ex.linear_yz[1].0[i]),
            inv_i: SymMat3 {
                xx,
                xy: ex.angular_rest[0].0[i],
                xz: ex.angular_rest[1].0[i],
                yy: ex.angular_rest[2].0[i],
                yz: ex.angular_rest[3].0[i],
                zz: ex.angular_rest[4].0[i],
            },
            rotation,
            state,
        }
    }
}
impl<const W: usize> MassBase<W> {
    #[inline(always)]
    pub(super) fn with_extra<'a>(&'a self, extra: &'a MassExtra<W>) -> Mass<'a, W> {
        Mass {
            linear_x: &self.linear_x,
            angular_xx: &self.angular_xx,
            extra,
        }
    }
    #[inline(always)]
    pub(super) fn set_inv_i(&mut self, extra: &mut MassExtra<W>, i: usize, tensor: SymMat3) {
        self.angular_xx.0[i] = tensor.xx;
        extra.angular_rest[0].0[i] = tensor.xy;
        extra.angular_rest[1].0[i] = tensor.xz;
        extra.angular_rest[2].0[i] = tensor.yy;
        extra.angular_rest[3].0[i] = tensor.yz;
        extra.angular_rest[4].0[i] = tensor.zz;
    }
    #[inline(always)]
    pub(super) fn set(&mut self, extra: &mut MassExtra<W>, i: usize, body: &Rigid) {
        self.linear_x.0[i] = body.inv_mass.x;
        extra.linear_yz[0].0[i] = body.inv_mass.y;
        extra.linear_yz[1].0[i] = body.inv_mass.z;
        self.set_inv_i(extra, i, body.inv_i);
    }
}
#[derive(Default)]
pub(super) struct Patches<const W: usize> {
    pub(super) first: Patch<W>,
    pub(super) extra_start: u32,
    pub(super) extra_len: u32,
}
pub(super) struct Joints<const W: usize> {
    pub(super) kind: Kind,
    pub(super) anchors: Anchors<W>,
    pub(super) joint: [Joint; W],
    pub(super) a: [Quat; W],
    pub(super) b: [Quat; W],
}
impl<const W: usize> Default for Joints<W> {
    fn default() -> Self {
        Self {
            kind: Kind::Joint,
            anchors: Default::default(),
            joint: [Joint::default(); W],
            a: [Quat::IDENTITY; W],
            b: [Quat::IDENTITY; W],
        }
    }
}
impl<const W: usize> Joints<W> {
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn solve_wide<S: Simd>(
        &mut self,
        cols: &AnchorSoftCols<W>,
        s: S,
        a: &mut DynSideA<S, FullMass<S>>,
        b: &mut ContactBody<S, FullMass<S>>,
        x: &impl LaneIo<W>,
        y: &impl LaneIo<W>,
        h: X<S>,
        pass: Pass,
        step: u32,
        active: &[bool; W],
        all_active: bool,
    ) {
        let z = X::splat(s, 0.);
        let one = X::splat(s, 1.);
        let warm = pass == Pass::Warm;
        let (rate, scale, decay) = if pass == Pass::Relax && !self.anchors.has_soft_relax {
            (z, -one, z)
        } else if self.anchors.uniform_soft {
            (
                X::splat(s, self.anchors.soft_scalar[0]),
                X::splat(s, self.anchors.soft_scalar[1]),
                X::splat(s, self.anchors.soft_scalar[2]),
            )
        } else {
            if pass == Pass::Relax {
                let soft = cols.soft_relax.read(s).gt(z);
                (
                    cols.rate.read(s).when(soft, z),
                    cols.scale.read(s).when(soft, -one),
                    cols.decay.read(s).when(soft, z),
                )
            } else {
                (cols.rate.read(s), cols.scale.read(s), cols.decay.read(s))
            }
        };
        let mut ra = a.0.rotate(self.anchors.ra.read(s));
        let rb = b.rotate(self.anchors.rb.read(s));
        let gap = self.anchors.base.read(s) + (b.p - a.0.p) + (rb - ra);
        let mut qa = [Quat::IDENTITY; W];
        let mut err = [Vec3::ZERO; W];
        let mut hinge_axes = [[Vec3::ZERO; 2]; W];
        let mut hinge_errs = [[0.0; 2]; W];
        if self.kind != Kind::Distance && !(warm && self.kind == Kind::Fixed) {
            for i in 0..W {
                if active[i] {
                    qa[i] = (x.lane(i).delta_rot * self.a[i]) * self.joint[i].frame.local_rot_a;
                    let qb = (y.lane(i).delta_rot * self.b[i]) * self.joint[i].frame.local_rot_b;
                    if self.kind == Kind::Hinge {
                        (hinge_axes[i], hinge_errs[i]) =
                            crate::joint::hinge_perpendicular_rows(qa[i], qb);
                    } else {
                        err[i] = angular_error(qa[i], qb);
                    }
                }
            }
        }
        if matches!(self.kind, Kind::Fixed | Kind::Rail) {
            let old = V::load::<W>(s, |i| self.joint[i].angular);
            let p = if warm {
                old
            } else {
                let k = |i: usize| self.joint[i].angular_mass;
                let mass = M(
                    V::load::<W>(s, |i| Vec3::new(k(i).xx, k(i).xy, k(i).xz)),
                    V::load::<W>(s, |i| Vec3::new(k(i).xy, k(i).yy, k(i).yz)),
                    V::load::<W>(s, |i| Vec3::new(k(i).xz, k(i).yz, k(i).zz)),
                );
                let residual = from_fn::<_, W, _>(|i| qa[i].rotate(err[i]));
                let dp = mass.mul(b.w - a.0.w + V::load::<W>(s, |i| residual[i]) * rate) * scale
                    - old * decay;
                let next = (old + dp).flush().lanes::<W>();
                for i in 0..W {
                    if active[i] {
                        self.joint[i].angular = next[i];
                    }
                }
                dp
            };
            a.impulse_torque(b, p);
        } else if self.kind == Kind::Hinge {
            // Match solve_angular_pair_2x2, including the off-diagonal term
            // for anisotropic bodies and a single combined warm impulse.
            let n0 = V::load::<W>(s, |i| hinge_axes[i][0]);
            let n1 = V::load::<W>(s, |i| hinge_axes[i][1]);
            let old0 = X::load::<W>(s, |i| self.joint[i].rows[4]);
            let old1 = X::load::<W>(s, |i| self.joint[i].rows[5]);
            let (dp0, dp1) = if warm {
                (old0, old1)
            } else {
                let k = M(
                    a.0.m.inertia.0 + b.m.inertia.0,
                    a.0.m.inertia.1 + b.m.inertia.1,
                    a.0.m.inertia.2 + b.m.inertia.2,
                );
                let k0 = k.mul(n0);
                let xx = n0.dot(k0).lanes::<W>();
                let xy = n1.dot(k0).lanes::<W>();
                let yy = n1.dot(k.mul(n1)).lanes::<W>();
                let mass = from_fn::<_, W, _>(|i| {
                    crate::mass::solve_spd2(SymMat2 {
                        xx: xx[i],
                        xy: xy[i],
                        yy: yy[i],
                    })
                });
                let xx = X::load::<W>(s, |i| mass[i].xx);
                let xy = X::load::<W>(s, |i| mass[i].xy);
                let yy = X::load::<W>(s, |i| mass[i].yy);
                let w = b.w - a.0.w;
                let rhs0 = n0.dot(w) + X::load::<W>(s, |i| hinge_errs[i][0]) * rate;
                let rhs1 = n1.dot(w) + X::load::<W>(s, |i| hinge_errs[i][1]) * rate;
                let dp0 = (xx * rhs0 + xy * rhs1) * scale - old0 * decay;
                let dp1 = (xy * rhs0 + yy * rhs1) * scale - old1 * decay;
                let next0 = (old0 + dp0).flush().lanes::<W>();
                let next1 = (old1 + dp1).flush().lanes::<W>();
                for i in 0..W {
                    if active[i] {
                        self.joint[i].rows[4] = next0[i];
                        self.joint[i].rows[5] = next1[i];
                    }
                }
                (dp0, dp1)
            };
            a.impulse_torque(b, n0 * dp0 + n1 * dp1);
        }
        if matches!(self.kind, Kind::Fixed | Kind::Hinge) {
            // Use the same inverse as Joint::solve. The generic spherical
            // kernel otherwise uses an f32 cofactor inverse for regular lanes.
            let pose = step + u32::from(pass == Pass::Relax);
            let j = &mut self.anchors;
            if j.pose_epoch != pose {
                j.cur_ra.store(s, ra);
                j.cur_rb.store(s, rb);
                j.cur_gap.store(s, gap);
                j.pose_epoch = pose;
                let ma = a.0.m.mass.lanes::<W>();
                let mb = b.m.mass.lanes::<W>();
                let ia = a.0.m.tensors::<W>();
                let ib = b.m.tensors::<W>();
                let ra = ra.lanes::<W>();
                let rb = rb.lanes::<W>();
                for i in 0..W {
                    if active[i] {
                        let a = Rigid {
                            inv_mass: ma[i],
                            inv_i: ia[i],
                            ..Default::default()
                        };
                        let b = Rigid {
                            inv_mass: mb[i],
                            inv_i: ib[i],
                            ..Default::default()
                        };
                        j.set_inverse(i, anchor_mass(&a, &b, ra[i], rb[i]));
                    }
                }
                j.k_epoch = pose;
            }
            return spherical_kernel::<S, FullMass<S>, DynSideA<S, FullMass<S>>, W>(
                s, j, cols, a, b, pass, step, active, all_active,
            );
        }
        let distance = self.kind == Kind::Distance;
        if !distance {
            // The rail normal co-rotates with A, contributing omega_a x gap.
            ra = ra + gap;
        }
        for axis in 0..if distance { 1 } else { 2 } {
            let index = if distance { 0 } else { 1 + axis };
            let old = X::load::<W>(s, |i| self.joint[i].rows[index]);
            let relative = b.vel(rb) - a.0.vel(ra);
            let mut lo = X::splat(s, -f32::MAX);
            let mut hi = X::splat(s, f32::MAX);
            let mut target = z;
            let mut enabled = one.gt(z);
            let mut speculative = z.gt(one);
            let (n, error) = if distance {
                let len = X(s, s.sqrt(gap.dot(gap).1));
                let regular = len.gt(X::splat(s, 1e-8));
                let mut n = gap * (one / len.when(regular, one));
                let bounds = |i: usize| match self.joint[i].kind {
                    JointKind3d::Distance(l, u) => (l, u),
                    _ => (0., 0.),
                };
                let min = X::load::<W>(s, |i| bounds(i).0);
                let max = X::load::<W>(s, |i| bounds(i).1);
                // Coincident rope endpoints have no radial direction. Predict
                // the upper stop along the free relative velocity in those lanes.
                if s.any_true(s.mask_not(regular)) {
                    let mut normals = n.lanes::<W>();
                    let lengths = len.lanes::<W>();
                    let speeds = relative.lanes::<W>();
                    let mut live = [1.; W];
                    for i in 0..W {
                        if active[i] && lengths[i] <= 1e-8 {
                            let (l, _) = bounds(i);
                            if speeds[i].length_squared() > 1e-16 {
                                normals[i] = speeds[i].normalize_or_zero();
                            } else if l != 0. {
                                normals[i] = ((x.lane(i).delta_rot * self.a[i])
                                    * self.joint[i].frame.local_rot_a)
                                    .rotate(Vec3::X);
                            } else {
                                live[i] = 0.;
                                normals[i] = Vec3::ZERO;
                            }
                        }
                    }
                    enabled = X::load::<W>(s, |i| live[i]).gt(z);
                    n = V::load::<W>(s, |i| normals[i]);
                }
                // A coincident pair already separating fast enough can reach the
                // interval this step. Enforce its far stop on the predicted ray.
                let separating =
                    s.mask_and(s.mask_not(regular), s.mask_not(min.gt(n.dot(relative) * h)));
                let lower = min.when(s.mask_and(min.gt(z), s.mask_not(separating)), lo);
                let fixed = lower.eq(max);
                let below = lower.gt(len);
                let above = len.gt(max);
                let inside = s.mask_not(s.mask_or(fixed, s.mask_or(below, above)));
                let dl = len - lower;
                let du = len - max;
                let travel = n.dot(relative) * h;
                let hit_lower = (-dl).gt(travel);
                let hit_upper = travel.gt(-du);
                speculative = inside;
                let active_inside =
                    s.mask_or(s.mask_or(hit_lower, hit_upper), s.mask_not(old.eq(z)));
                let inside_lower =
                    s.mask_or(hit_lower, s.mask_and(s.mask_not(hit_upper), old.gt(z)));
                if warm {
                    enabled = s.mask_and(enabled, s.mask_not(inside));
                } else {
                    enabled = s.mask_and(enabled, s.mask_or(s.mask_not(inside), active_inside));
                }
                let lower_side = s.mask_or(below, s.mask_and(inside, inside_lower));
                lo = lo.when(s.mask_or(fixed, s.mask_not(lower_side)), z);
                hi = hi.when(s.mask_or(fixed, lower_side), z);
                target = ((-dl).when(inside_lower, -du) / h).when(inside, z);
                (n, z.when(inside, dl.when(s.mask_or(fixed, below), du)))
            } else {
                let e = [Vec3::Y, Vec3::Z][axis];
                let normals = from_fn::<_, W, _>(|i| qa[i].rotate(e));
                let n = V::load::<W>(s, |i| normals[i]);
                (n, gap.dot(n))
            };
            let (next, p) = if warm {
                let p = old.max(lo).min(hi).when(enabled, z);
                (p, p)
            } else {
                let k = n.had(a.0.m.mass + b.m.mass)
                    + a.0.m.inertia.mul(ra.cross(n)).cross(ra)
                    + b.m.inertia.mul(rb.cross(n)).cross(rb);
                let den = n.dot(k);
                let valid = s.mask_and(enabled, den.gt(z));
                let dp = (-one).when(speculative, scale)
                    * (n.dot(relative) - target + rate * error)
                    / den.when(valid, one)
                    - z.when(speculative, decay) * old;
                let mut next = (old + dp).max(lo).min(hi).flush().when(valid, old);
                if distance {
                    // A coincident slack rope explicitly drops its stale cache.
                    next = z.when(s.mask_and(s.mask_not(enabled), n.dot(n).eq(z)), next);
                }
                (next, (next - old).when(valid, z))
            };
            let cache = next.lanes::<W>();
            for i in 0..W {
                if active[i] {
                    self.joint[i].rows[index] = cache[i];
                }
            }
            a.impulse_pair(b, ra, rb, n * p);
        }
    }
}

pub(super) enum View<'a, const W: usize> {
    Contact(&'a mut Patches<W>, ContactCols<'a, W>),
    Spherical(&'a mut Anchors<W>, AnchorCols<'a, W>),
    Joint(&'a mut Joints<W>, AnchorCols<'a, W>),
}
pub(super) trait Rows<const W: usize>: Default + Send + 'static {
    const KIND: Kind;
    type Arena: Default;
    type Columns<'a>: Send;
    fn view<'a>(&'a mut self, cols: &'a mut Self::Columns<'_>) -> View<'a, W>;
}
impl<const W: usize> Rows<W> for Patches<W> {
    const KIND: Kind = Kind::Contact;
    type Arena = ContactArena<W>;
    type Columns<'a> = ContactCols<'a, W>;
    #[inline(always)]
    fn view<'a>(&'a mut self, cols: &'a mut ContactCols<'_, W>) -> View<'a, W> {
        View::Contact(
            self,
            ContactCols {
                first: cols.first,
                extra: cols.extra,
                cold: cols.cold,
            },
        )
    }
}
impl<const W: usize> Rows<W> for Anchors<W> {
    const KIND: Kind = Kind::Spherical;
    type Arena = AnchorArena<W>;
    type Columns<'a> = AnchorCols<'a, W>;
    #[inline(always)]
    fn view<'a>(&'a mut self, cols: &'a mut AnchorCols<'_, W>) -> View<'a, W> {
        View::Spherical(
            self,
            AnchorCols {
                soft: cols.soft,
                peaks: cols.peaks,
            },
        )
    }
}
impl<const W: usize> Rows<W> for Joints<W> {
    const KIND: Kind = Kind::Joint;
    type Arena = AnchorArena<W>;
    type Columns<'a> = AnchorCols<'a, W>;
    #[inline(always)]
    fn view<'a>(&'a mut self, cols: &'a mut AnchorCols<'_, W>) -> View<'a, W> {
        View::Joint(
            self,
            AnchorCols {
                soft: cols.soft,
                peaks: cols.peaks,
            },
        )
    }
}

#[cfg(test)]
mod fixture {
    use super::*;

    #[derive(Default)]
    pub(super) struct Side<const W: usize> {
        hot: MassBase<W>,
        extra: MassExtra<W>,
    }
    impl<const W: usize> Side<W> {
        pub(super) fn set_fast(&mut self, lane: usize, body: &Rigid, _: bool) {
            self.hot.set(&mut self.extra, lane, body);
        }
    }
    #[derive(Default)]
    pub(super) struct TestAnchors<const W: usize> {
        rows: Anchors<W>,
        soft: AnchorSoftCols<W>,
    }
    impl<const W: usize> TestAnchors<W> {
        pub(super) fn reset(&mut self, len: usize) {
            self.rows.reset(&mut self.soft, len);
        }
        pub(super) fn set(&mut self, lane: usize, joint: &Joint) {
            self.rows.try_set(&mut self.soft, lane, joint).unwrap();
        }
    }
    impl<const W: usize> ::core::ops::Deref for TestAnchors<W> {
        type Target = Anchors<W>;
        fn deref(&self) -> &Self::Target {
            &self.rows
        }
    }
    #[derive(Default)]
    pub(super) struct TestRows<const W: usize, D> {
        pub(super) anchors: TestAnchors<W>,
        data: D,
    }
    impl<const W: usize, D> ::core::ops::Deref for TestRows<W, D> {
        type Target = D;
        fn deref(&self) -> &D {
            &self.data
        }
    }
    impl<const W: usize, D> ::core::ops::DerefMut for TestRows<W, D> {
        fn deref_mut(&mut self) -> &mut D {
            &mut self.data
        }
    }
    impl<const W: usize, D: Default> Default for Batch<W, D> {
        fn default() -> Self {
            Self {
                len: 0,
                h: Column::default(),
                rate: [Rate::default(); W],
                a: Default::default(),
                b: Default::default(),
                data: Default::default(),
            }
        }
    }
    pub(super) struct Batch<const W: usize, D> {
        pub(super) len: usize,
        pub(super) h: Column<W>,
        pub(super) rate: [Rate; W],
        pub(super) a: Side<W>,
        pub(super) b: Side<W>,
        pub(super) data: TestRows<W, D>,
    }
    impl<const W: usize> Batch<W, Joints<W>> {
        #[allow(clippy::too_many_arguments)]
        pub(super) fn run<S: Simd>(
            &mut self,
            simd: S,
            left: &mut impl LaneIo<W>,
            right: &mut impl LaneIo<W>,
            pass: Pass,
            step: u32,
            iter: u32,
            cfg: SolverConfig,
            paths: &crate::path::PathRegistry,
        ) {
            use ::core::mem::take;
            let mut batch = super::super::Batch {
                len: self.len,
                h: self.h,
                rate: self.rate,
                a: take(&mut self.a.hot),
                b: take(&mut self.b.hot),
                data: take(&mut self.data.data),
                ..Default::default()
            };
            batch.data.anchors = take(&mut self.data.anchors.rows);
            let mut masses = [take(&mut self.a.extra), take(&mut self.b.extra)];
            Work {
                batch: &mut batch,
                masses: &mut masses,
                cols: AnchorCols {
                    soft: &mut self.data.anchors.soft,
                    peaks: &mut Peaks::default(),
                },
            }
            .run(simd, left, right, pass, step, iter, cfg, paths);
            self.data.anchors.rows = take(&mut batch.data.anchors);
            self.data.data = batch.data;
            self.a.hot = batch.a;
            self.b.hot = batch.b;
            [self.a.extra, self.b.extra] = masses;
        }
    }
}
#[cfg(test)]
use fixture::Batch;
#[cfg(test)]
mod tests;
