use super::*;

#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn solve_anchor_simd<S: Simd, const W: usize>(
    a: &Body<S>,
    b: &Body<S>,
    ra: V<S>,
    rb: V<S>,
    rhs: V<S>,
    active: &[bool; W],
    isotropic: bool,
) -> V<S> {
    let s = rhs.0.0;
    let z = X::splat(s, 0.);
    let one = X::splat(s, 1.);
    let lin = a.mass + b.mass;
    let ax = V(z, ra.2, -ra.1);
    let ay = V(-ra.2, z, ra.0);
    let az = V(ra.1, -ra.0, z);
    let bx = V(z, rb.2, -rb.1);
    let by = V(-rb.2, z, rb.0);
    let bz = V(rb.1, -rb.0, z);
    // Scale before taking dot products, exactly as in the tensor path.
    let [ia_ax, ia_ay, ia_az, ib_bx, ib_by, ib_bz] = if isotropic {
        let ia = a.inertia.0.0;
        let ib = b.inertia.0.0;
        [ax * ia, ay * ia, az * ia, bx * ib, by * ib, bz * ib]
    } else {
        [
            a.inertia.mul(ax),
            a.inertia.mul(ay),
            a.inertia.mul(az),
            b.inertia.mul(bx),
            b.inertia.mul(by),
            b.inertia.mul(bz),
        ]
    };
    let kxx = lin.0 + ax.dot(ia_ax) + bx.dot(ib_bx);
    let kxy = ax.dot(ia_ay) + bx.dot(ib_by);
    let kxz = ax.dot(ia_az) + bx.dot(ib_bz);
    let kyy = lin.1 + ay.dot(ia_ay) + by.dot(ib_by);
    let kyz = ay.dot(ia_az) + by.dot(ib_bz);
    let kzz = lin.2 + az.dot(ia_az) + bz.dot(ib_bz);
    let scale = kxx.max(kyy.max(kzz));
    let entries = [kxx, kxy, kxz, kyy, kyz, kzz];
    let pos = entries
        .iter()
        .fold(scale.gt(z), |ok, k| s.mask_and(ok, s.is_finite(k.1)));
    let inv_s = one / scale.when(pos, one);
    let pos = s.mask_and(pos, s.is_finite(inv_s.1));
    let inv_s = inv_s.when(pos, z);
    let [xx, xy, xz, yy, yz, zz] = entries.map(|k| k.when(pos, z) * inv_s);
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
    let out = V(
        (cxx * rhs.0 + cxy * rhs.1 + cxz * rhs.2) * inv_det,
        (cxy * rhs.0 + cyy * rhs.1 + cyz * rhs.2) * inv_det,
        (cxz * rhs.0 + cyz * rhs.1 + czz * rhs.2) * inv_det,
    );
    let act = X::load::<W>(s, |i| if active[i] { 1. } else { 0. }).gt(z);
    let need_fallback = s.mask_and(act, s.mask_not(full));
    if !s.any_true(need_fallback) {
        return out;
    }
    let fb = X::splat(s, 1.).when(need_fallback, z).lanes::<W>();
    let [lxx, lxy, lxz, lyy, lyz, lzz] = [
        kxx.lanes::<W>(),
        kxy.lanes::<W>(),
        kxz.lanes::<W>(),
        kyy.lanes::<W>(),
        kyz.lanes::<W>(),
        kzz.lanes::<W>(),
    ];
    let linear = lin.lanes::<W>();
    let [arm_a, arm_b] = [ra, rb].map(V::lanes::<W>);
    let [tensor_a, tensor_b] = [a.inertia, b.inertia].map(|m| {
        let [x, y, z] = [m.0, m.1, m.2].map(V::lanes::<W>);
        from_fn::<_, W, _>(|i| SymMat3 {
            xx: x[i].x,
            xy: x[i].y,
            xz: x[i].z,
            yy: y[i].y,
            yz: y[i].z,
            zz: z[i].z,
        })
    });
    let rhs_l = rhs.lanes::<W>();
    let mut res = out.lanes::<W>();
    for i in 0..W {
        if fb[i] > 0. {
            let m = crate::mass::anchor_inverse(
                linear[i],
                [arm_a[i], arm_b[i]],
                [tensor_a[i], tensor_b[i]],
            )
            .unwrap_or_else(|| {
                crate::mass::solve_spd3(SymMat3 {
                    xx: lxx[i],
                    xy: lxy[i],
                    xz: lxz[i],
                    yy: lyy[i],
                    yz: lyz[i],
                    zz: lzz[i],
                })
            });
            res[i] = m.mul_vec3(rhs_l[i]);
        }
    }
    V::load::<W>(s, |i| res[i])
}
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn spherical<S: Simd, const W: usize>(
    s: S,
    j: &mut Anchors<W>,
    a: &mut Body<S>,
    b: &mut Body<S>,
    pass: Pass,
    active: &[bool; W],
) {
    let ra = a.rotate(j.ra.read(s), false);
    let rb = b.rotate(j.rb.read(s), false);
    let old = j.linear.read(s);
    let p = if pass == Pass::Warm {
        old
    } else {
        let v = b.vel(rb) - a.vel(ra);
        let d = if pass == Pass::Relax && !j.has_soft_relax {
            solve_anchor_simd::<S, W>(a, b, ra, rb, v * X::splat(s, -1.), active, j.isotropic)
        } else {
            let z = X::splat(s, 0.);
            let neg_one = X::splat(s, -1.);
            let (rate, scale, decay) = if pass == Pass::Relax {
                let soft = j.soft_relax.read(s).gt(z);
                (
                    j.rate.read(s).when(soft, z),
                    j.scale.read(s).when(soft, neg_one),
                    j.decay.read(s).when(soft, z),
                )
            } else {
                (j.rate.read(s), j.scale.read(s), j.decay.read(s))
            };
            let gap = j.base.read(s) + (b.p - a.p) + (rb - ra);
            solve_anchor_simd::<S, W>(a, b, ra, rb, v + gap * rate, active, j.isotropic) * scale
                - old * decay
        };
        let l = (old + d).flush().lanes::<W>();
        for i in 0..W {
            if active[i] {
                j.linear.set(i, l[i]);
            }
        }
        d
    };
    impulse(a, b, ra, rb, p);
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
    pub(super) fn set(&mut self, i: usize, peak: breakage::Peak) {
        self.any = peak.enabled || (i != 0 && self.any);
        self.lanes[i] = peak;
    }
}
// The high-volume spherical path stores tick-start lever arms, bias,
// impulse columns and optional reaction peaks. Rotated lever arms and
// the instantaneous 3x3 effective mass are formed per substep.
#[derive(Default)]
pub(super) struct Anchors<const W: usize> {
    pub(super) peaks: Peaks<W>,
    pub(super) isotropic: bool,
    pub(super) has_soft_relax: bool,
    pub(super) ra: Triplet<W>,
    pub(super) rb: Triplet<W>,
    pub(super) base: Triplet<W>,
    pub(super) linear: Triplet<W>,
    pub(super) rate: Column<W>,
    pub(super) scale: Column<W>,
    pub(super) decay: Column<W>,
    pub(super) soft_relax: Column<W>,
}
impl<const W: usize> Anchors<W> {
    pub(super) fn set(&mut self, i: usize, j: &Joint) {
        self.ra.set(i, j.ra);
        self.rb.set(i, j.rb);
        self.base.set(i, j.base);
        self.linear.set(i, j.linear);
        self.rate.0[i] = j.soft.bias_rate;
        self.scale.0[i] = -j.soft.mass_scale;
        self.decay.0[i] = j.soft.impulse_scale;
        let soft = j.is_soft();
        self.soft_relax.0[i] = if soft { 1.0 } else { 0.0 };
        self.has_soft_relax = (i != 0 && self.has_soft_relax) || soft;
    }
}
#[derive(Default)]
pub(super) struct MassExtra<const W: usize> {
    pub(super) linear_yz: [Column<W>; 2],
    pub(super) angular_rest: [Column<W>; 5],
}
#[derive(Default)]
pub(super) struct Mass<const W: usize> {
    pub(super) linear_x: Column<W>,
    pub(super) angular_xx: Column<W>,
    // Lazily allocated only when a lane has anisotropic mass or inertia (-216 B/side inline).
    pub(super) extra: Option<Box<MassExtra<W>>>,
}
impl<const W: usize> Mass<W> {
    #[inline(always)]
    pub(super) fn ensure_extra(&mut self) -> &mut MassExtra<W> {
        let lx = self.linear_x;
        let xx = self.angular_xx;
        self.extra.get_or_insert_with(|| {
            Box::new(MassExtra {
                linear_yz: [lx, lx],
                angular_rest: [
                    Column::default(),
                    Column::default(),
                    xx,
                    Column::default(),
                    xx,
                ],
            })
        })
    }
    #[inline(always)]
    pub(super) fn read_linear<S: Simd>(&self, s: S) -> V<S> {
        let lx = self.linear_x.read(s);
        if let Some(ex) = self.extra.as_deref() {
            V(lx, ex.linear_yz[0].read(s), ex.linear_yz[1].read(s))
        } else {
            V(lx, lx, lx)
        }
    }
    #[inline(always)]
    pub(super) fn read_inertia<S: Simd>(&self, s: S) -> M<S> {
        let xx = self.angular_xx.read(s);
        if let Some(ex) = self.extra.as_deref() {
            let [xy, xz, yy, yz, zz] = ex.angular_rest.map(|c| c.read(s));
            M(V(xx, xy, xz), V(xy, yy, yz), V(xz, yz, zz))
        } else {
            let z = X::splat(s, 0.);
            M(V(xx, z, z), V(z, xx, z), V(z, z, xx))
        }
    }
    pub(super) fn rigid(&self, i: usize, rotation: Quat, state: BodyState3d) -> Rigid {
        let lx = self.linear_x.0[i];
        let xx = self.angular_xx.0[i];
        if let Some(ex) = self.extra.as_deref() {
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
        } else {
            Rigid {
                inv_mass: Vec3::splat(lx),
                inv_i: SymMat3 {
                    xx,
                    xy: 0.,
                    xz: 0.,
                    yy: xx,
                    yz: 0.,
                    zz: xx,
                },
                rotation,
                state,
            }
        }
    }
    #[inline(always)]
    pub(super) fn set_inv_i(&mut self, i: usize, m: SymMat3) {
        self.angular_xx.0[i] = m.xx;
        if self.extra.is_some() || !isotropic(m) {
            let ex = self.ensure_extra();
            ex.angular_rest[0].0[i] = m.xy;
            ex.angular_rest[1].0[i] = m.xz;
            ex.angular_rest[2].0[i] = m.yy;
            ex.angular_rest[3].0[i] = m.yz;
            ex.angular_rest[4].0[i] = m.zz;
        }
    }
    #[inline(always)]
    pub(super) fn set_fast(&mut self, i: usize, r: &Rigid, iso: bool) {
        self.linear_x.0[i] = r.inv_mass.x;
        self.angular_xx.0[i] = r.inv_i.xx;
        if self.extra.is_some() || !iso {
            let ex = self.ensure_extra();
            ex.linear_yz[0].0[i] = r.inv_mass.y;
            ex.linear_yz[1].0[i] = r.inv_mass.z;
            ex.angular_rest[0].0[i] = r.inv_i.xy;
            ex.angular_rest[1].0[i] = r.inv_i.xz;
            ex.angular_rest[2].0[i] = r.inv_i.yy;
            ex.angular_rest[3].0[i] = r.inv_i.yz;
            ex.angular_rest[4].0[i] = r.inv_i.zz;
        }
    }
    #[inline(always)]
    pub(super) fn set_zero(&mut self, i: usize) {
        self.linear_x.0[i] = 0.;
        self.angular_xx.0[i] = 0.;
        if let Some(ex) = self.extra.as_deref_mut() {
            ex.linear_yz[0].0[i] = 0.;
            ex.linear_yz[1].0[i] = 0.;
            for c in &mut ex.angular_rest {
                c.0[i] = 0.;
            }
        }
    }
}
#[derive(Default)]
pub(super) struct Patches<const W: usize> {
    pub(super) first: Patch<W>,
    pub(super) extra: Vec<Patch<W>>,
    pub(super) extra_len: usize,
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
        s: S,
        a: &mut Body<S>,
        b: &mut Body<S>,
        x: &[BodyState3d; W],
        y: &[BodyState3d; W],
        h: X<S>,
        pass: Pass,
        active: &[bool; W],
    ) {
        let z = X::splat(s, 0.);
        let one = X::splat(s, 1.);
        let warm = pass == Pass::Warm;
        let (rate, scale, decay) = if pass == Pass::Relax {
            if self.anchors.has_soft_relax {
                let soft = self.anchors.soft_relax.read(s).gt(z);
                (
                    self.anchors.rate.read(s).when(soft, z),
                    self.anchors.scale.read(s).when(soft, -one),
                    self.anchors.decay.read(s).when(soft, z),
                )
            } else {
                (z, -one, z)
            }
        } else {
            (
                self.anchors.rate.read(s),
                self.anchors.scale.read(s),
                self.anchors.decay.read(s),
            )
        };
        if matches!(self.kind, Kind::Hinge | Kind::Fixed) {
            spherical(s, &mut self.anchors, a, b, pass, active);
        }
        let mut ra = a.rotate(self.anchors.ra.read(s), false);
        let rb = b.rotate(self.anchors.rb.read(s), false);
        let gap = self.anchors.base.read(s) + (b.p - a.p) + (rb - ra);
        let mut qa = [Quat::IDENTITY; W];
        let mut err = [Vec3::ZERO; W];
        let mut hinge_axes = [[Vec3::ZERO; 2]; W];
        let mut hinge_errs = [[0.0; 2]; W];
        if self.kind != Kind::Distance && !(warm && self.kind == Kind::Fixed) {
            for i in 0..W {
                if active[i] {
                    qa[i] = (x[i].delta_rot * self.a[i]) * self.joint[i].frame.local_rot_a;
                    let qb = (y[i].delta_rot * self.b[i]) * self.joint[i].frame.local_rot_b;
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
                let dp = mass.mul(b.w - a.w + V::load::<W>(s, |i| residual[i]) * rate) * scale
                    - old * decay;
                let next = (old + dp).flush().lanes::<W>();
                for i in 0..W {
                    if active[i] {
                        self.joint[i].angular = next[i];
                    }
                }
                dp
            };
            a.w = a.w - a.inertia.mul(p);
            b.w = b.w + b.inertia.mul(p);
            if self.kind == Kind::Fixed {
                return;
            }
            // The rail normal co-rotates with A, contributing omega_a x gap.
            ra = ra + gap;
        }
        let angular = self.kind == Kind::Hinge;
        let distance = self.kind == Kind::Distance;
        for axis in 0..if distance { 1 } else { 2 } {
            let index = if distance {
                0
            } else if angular {
                4 + axis
            } else {
                1 + axis
            };
            let old = X::load::<W>(s, |i| self.joint[i].rows[index]);
            let relative = if angular {
                b.w - a.w
            } else {
                b.vel(rb) - a.vel(ra)
            };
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
                                normals[i] = ((x[i].delta_rot * self.a[i])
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
            } else if angular {
                let n = V::load::<W>(s, |i| hinge_axes[i][axis]);
                (n, X::load::<W>(s, |i| hinge_errs[i][axis]))
            } else {
                let e = [Vec3::Y, Vec3::Z][axis];
                let normals = from_fn::<_, W, _>(|i| qa[i].rotate(e));
                let n = V::load::<W>(s, |i| normals[i]);
                (n, gap.dot(n))
            };
            let clamp = |v: X<S>| v.max(lo).min(hi);
            let (next, p) = if warm {
                let p = clamp(old).when(enabled, z);
                (p, p)
            } else {
                let k = if angular {
                    M(
                        a.inertia.0 + b.inertia.0,
                        a.inertia.1 + b.inertia.1,
                        a.inertia.2 + b.inertia.2,
                    )
                    .mul(n)
                } else {
                    n.had(a.mass + b.mass)
                        + a.inertia.mul(ra.cross(n)).cross(ra)
                        + b.inertia.mul(rb.cross(n)).cross(rb)
                };
                let den = n.dot(k);
                let valid = s.mask_and(enabled, den.gt(z));
                let dp = (-one).when(speculative, scale)
                    * (n.dot(relative) - target + rate * error)
                    / den.when(valid, one)
                    - z.when(speculative, decay) * old;
                let mut next = clamp(old + dp).flush().when(valid, old);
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
            let p = n * p;
            if angular {
                a.w = a.w - a.inertia.mul(p);
                b.w = b.w + b.inertia.mul(p);
            } else {
                impulse(a, b, ra, rb, p);
            }
        }
    }
}

// Only the transient borrow is tagged. Each backing vector has its own stride.
pub(super) enum View<'a, const W: usize> {
    Contact(&'a mut Patches<W>),
    Spherical(&'a mut Anchors<W>),
    Joint(&'a mut Joints<W>),
}
pub(super) trait Rows<const W: usize>: Default + Send {
    const KIND: Kind;
    fn view(&mut self) -> View<'_, W>;
}
impl<const W: usize> Rows<W> for Patches<W> {
    const KIND: Kind = Kind::Contact;
    #[inline(always)]
    fn view(&mut self) -> View<'_, W> {
        View::Contact(self)
    }
}
impl<const W: usize> Rows<W> for Anchors<W> {
    const KIND: Kind = Kind::Spherical;
    #[inline(always)]
    fn view(&mut self) -> View<'_, W> {
        View::Spherical(self)
    }
}
impl<const W: usize> Rows<W> for Joints<W> {
    const KIND: Kind = Kind::Joint;
    #[inline(always)]
    fn view(&mut self) -> View<'_, W> {
        View::Joint(self)
    }
}
