//! Anchor- and lock-constrained passive angular friction for 3D revolute and swing-twist joints.
//!
//! Solves all free passive angular axes as one coupled SPD Schur-complement block against the
//! linear point anchor (and any locked angular axes), applying the accompanying pivot/lock
//! reactions directly to body velocities without polluting bilateral warm-start caches.
use super::*;

#[inline]
fn to_f64(v: Vec3) -> [f64; 3] {
    [v.x as f64, v.y as f64, v.z as f64]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn sym_mul(m: SymMat3, v: [f64; 3]) -> [f64; 3] {
    [
        m.xx as f64 * v[0] + m.xy as f64 * v[1] + m.xz as f64 * v[2],
        m.xy as f64 * v[0] + m.yy as f64 * v[1] + m.yz as f64 * v[2],
        m.xz as f64 * v[0] + m.yz as f64 * v[1] + m.zz as f64 * v[2],
    ]
}

/// Solves an `n x n` (`n <= 3`) symmetric positive definite system via Cholesky in `f64`.
fn solve_spd_small(mut a: [[f64; 3]; 3], mut b: [f64; 3], n: usize) -> Option<[f64; 3]> {
    for i in 0..n {
        for j in 0..=i {
            let mut x = a[i][j];
            for k in 0..j {
                x -= a[i][k] * a[j][k];
            }
            if i == j {
                if x <= 1e-20 || !x.is_finite() {
                    return None;
                }
                a[i][i] = sqrt_f64(x);
            } else {
                a[i][j] = x / a[j][j];
                b[i] -= a[i][j] * b[j];
            }
        }
        b[i] /= a[i][i];
    }
    for i in (0..n).rev() {
        for j in i + 1..n {
            b[i] -= a[j][i] * b[j];
        }
        b[i] /= a[i][i];
    }
    Some(b)
}

#[inline]
fn clamp_disk_f64(x: f64, y: f64, cap: f64) -> (f64, f64) {
    let sq = x * x + y * y;
    let limit = cap * cap;
    if sq > limit && sq > 0.0 {
        let s = cap / sqrt_f64(sq);
        (x * s, y * s)
    } else {
        (x, y)
    }
}

/// Coupled Schur-complement basis for 3 orthonormal joint axes `(e0, e1, e2)`.
struct PassiveBasis {
    axes: [[f64; 3]; 3],
    /// Anchor reaction per unit torque along each axis `e_k`: `p_k = -M_anchor * g_k`.
    p_unit: [[f64; 3]; 3],
    /// Free passive axis indices in `0..3` (`free_len` valid).
    free: [usize; 3],
    free_len: usize,
    /// Locked bilateral angular axis indices in `0..3` (`locked_len` valid).
    locked: [usize; 2],
    locked_len: usize,
    /// `k_eff` over `free[..free_len]` with `locked[..locked_len]` eliminated.
    k_eff: [[f64; 3]; 3],
    /// Locked-axis reaction coefficients `locked_coeff[l][f]` per unit free torque `f`.
    locked_coeff: [[f64; 3]; 2],
}

struct PassiveSpec {
    axes: [Vec3; 3],
    free: [bool; 3],
    locked: [bool; 3],
    cap: f32,
    swing_disk: bool,
    warm: bool,
}

impl PassiveBasis {
    fn build(a: &Rigid, b: &Rigid, arms: [Vec3; 2], anchor_m: SymMat3, spec: &PassiveSpec) -> Self {
        let [ra, rb] = arms;
        let axes = spec.axes.map(to_f64);
        let free_mask = spec.free;
        let locked_mask = spec.locked;
        let ra6 = to_f64(ra);
        let rb6 = to_f64(rb);
        let ang_k = a.inv_i + b.inv_i;

        let mut g = [[0.0; 3]; 3];
        let mut p_unit = [[0.0; 3]; 3];
        for i in 0..3 {
            let gb = cross3(sym_mul(b.inv_i, axes[i]), rb6);
            let ga = cross3(sym_mul(a.inv_i, axes[i]), ra6);
            g[i] = [gb[0] + ga[0], gb[1] + ga[1], gb[2] + ga[2]];
            let mp = sym_mul(anchor_m, g[i]);
            p_unit[i] = [-mp[0], -mp[1], -mp[2]];
        }

        let mut k_tilde = [[0.0; 3]; 3];
        for i in 0..3 {
            let ki = sym_mul(ang_k, axes[i]);
            for j in i..3 {
                let v = dot3(axes[j], ki) + dot3(g[j], p_unit[i]);
                k_tilde[i][j] = v;
                k_tilde[j][i] = v;
            }
        }

        let mut free = [0usize; 3];
        let mut free_len = 0usize;
        let mut locked = [0usize; 2];
        let mut locked_len = 0usize;
        for i in 0..3 {
            if free_mask[i] {
                free[free_len] = i;
                free_len += 1;
            } else if locked_mask[i] && locked_len < 2 {
                locked[locked_len] = i;
                locked_len += 1;
            }
        }

        let mut k_eff = [[0.0; 3]; 3];
        for i in 0..free_len {
            for j in 0..free_len {
                k_eff[i][j] = k_tilde[free[i]][free[j]];
            }
        }

        let mut locked_coeff = [[0.0; 3]; 2];
        if locked_len > 0 && free_len > 0 {
            let mut b_mat = [[0.0; 3]; 3];
            for i in 0..locked_len {
                for j in 0..locked_len {
                    b_mat[i][j] = k_tilde[locked[i]][locked[j]];
                }
            }
            for f in 0..free_len {
                let mut rhs = [0.0; 3];
                for l in 0..locked_len {
                    rhs[l] = -k_tilde[locked[l]][free[f]];
                }
                if let Some(sol) = solve_spd_small(b_mat, rhs, locked_len) {
                    for l in 0..locked_len {
                        locked_coeff[l][f] = sol[l];
                    }
                    for i in 0..free_len {
                        let mut corr = 0.0;
                        for l in 0..locked_len {
                            corr += k_tilde[free[i]][locked[l]] * sol[l];
                        }
                        k_eff[i][f] += corr;
                    }
                }
            }
            // Enforce exact symmetry after floating-point elimination.
            for i in 0..free_len {
                for j in (i + 1)..free_len {
                    let sym = 0.5 * (k_eff[i][j] + k_eff[j][i]);
                    k_eff[i][j] = sym;
                    k_eff[j][i] = sym;
                }
            }
        }

        Self {
            axes,
            p_unit,
            free,
            free_len,
            locked,
            locked_len,
            k_eff,
            locked_coeff,
        }
    }

    fn apply(&self, a: &mut Rigid, b: &mut Rigid, ra: Vec3, rb: Vec3, d_free: [f64; 3]) {
        let mut coeffs = [0.0; 3];
        for f in 0..self.free_len {
            coeffs[self.free[f]] += d_free[f];
            for l in 0..self.locked_len {
                coeffs[self.locked[l]] += self.locked_coeff[l][f] * d_free[f];
            }
        }
        let mut tau = [0.0; 3];
        let mut dp = [0.0; 3];
        for k in 0..3 {
            let c = coeffs[k];
            if c == 0.0 {
                continue;
            }
            for d in 0..3 {
                tau[d] += self.axes[k][d] * c;
                dp[d] += self.p_unit[k][d] * c;
            }
        }
        let dp_v = Vec3::new(dp[0] as f32, dp[1] as f32, dp[2] as f32);
        let tau_v = Vec3::new(tau[0] as f32, tau[1] as f32, tau[2] as f32);
        if dp_v != Vec3::ZERO {
            apply(a, b, ra, rb, dp_v);
        }
        if tau_v != Vec3::ZERO {
            torque(a, b, tau_v);
        }
    }

    fn solve_step(
        &self,
        a: &mut Rigid,
        b: &mut Rigid,
        arms: [Vec3; 2],
        stored: &mut [f32; 3],
        spec: &PassiveSpec,
    ) {
        let [ra, rb] = arms;
        let (cap, swing_disk, warm) = (spec.cap, spec.swing_disk, spec.warm);
        if self.free_len == 0 || cap <= 0.0 {
            return;
        }
        let cap64 = cap as f64;
        let project = |mut x: [f64; 3]| -> [f64; 3] {
            if swing_disk {
                // In SwingTwist: axis 0 is twist (1D interval), axes 1 & 2 form the swing disk.
                let mut twist_slot = None;
                let mut y_slot = None;
                let mut z_slot = None;
                for (f, &axis_idx) in self.free.iter().enumerate().take(self.free_len) {
                    match axis_idx {
                        0 => twist_slot = Some(f),
                        1 => y_slot = Some(f),
                        2 => z_slot = Some(f),
                        _ => {}
                    }
                }
                if let Some(t) = twist_slot {
                    x[t] = clamp_f64(x[t], -cap64, cap64);
                }
                match (y_slot, z_slot) {
                    (Some(y), Some(z)) => {
                        let (ny, nz) = clamp_disk_f64(x[y], x[z], cap64);
                        x[y] = ny;
                        x[z] = nz;
                    }
                    (Some(y), None) => x[y] = clamp_f64(x[y], -cap64, cap64),
                    (None, Some(z)) => x[z] = clamp_f64(x[z], -cap64, cap64),
                    (None, None) => {}
                }
            } else {
                for v in x.iter_mut().take(self.free_len) {
                    *v = clamp_f64(*v, -cap64, cap64);
                }
            }
            x
        };

        let mut old = [0.0; 3];
        for f in 0..self.free_len {
            old[f] = stored[self.free[f]] as f64;
        }
        if warm {
            let clamped = project(old);
            let mut applied = [0.0; 3];
            for f in 0..self.free_len {
                let v = flush_subnormal_f32(clamped[f] as f32);
                stored[self.free[f]] = v;
                applied[f] = v as f64;
            }
            self.apply(a, b, ra, rb, applied);
            return;
        }

        let w_rel = to_f64(b.state.ang_vel - a.state.ang_vel);
        let mut w_free = [0.0; 3];
        for f in 0..self.free_len {
            let mut k_old = 0.0;
            for g in 0..self.free_len {
                k_old += self.k_eff[f][g] * old[g];
            }
            w_free[f] = dot3(self.axes[self.free[f]], w_rel) - k_old;
        }

        let rhs = [-w_free[0], -w_free[1], -w_free[2]];
        let Some(unclamped) = solve_spd_small(self.k_eff, rhs, self.free_len) else {
            return;
        };
        let mut cand = project(unclamped);

        // Passivity work guard: total kinetic energy change of `cand` from `w_free` is
        // dT = cand^T w_free + 0.5 * cand^T K_eff cand. Shorten along its ray if anisotropic
        // clamping could ever inject energy.
        let mut drive = 0.0;
        let mut quad = 0.0;
        for i in 0..self.free_len {
            drive -= cand[i] * w_free[i];
            for j in 0..self.free_len {
                quad += cand[i] * self.k_eff[i][j] * cand[j];
            }
        }
        if drive <= 0.0 {
            cand = [0.0; 3];
        } else if quad > 0.0 && quad > drive {
            // `t = drive / quad` minimizes dT along the ray and guarantees dT <= 0.
            let t = drive / quad;
            for v in cand.iter_mut().take(self.free_len) {
                *v *= t;
            }
        }

        let mut delta = [0.0; 3];
        for f in 0..self.free_len {
            let next = flush_subnormal_f32(cand[f] as f32);
            let prev = stored[self.free[f]];
            stored[self.free[f]] = next;
            delta[f] = next as f64 - prev as f64;
        }
        self.apply(a, b, ra, rb, delta);
    }
}

impl Joint {
    pub(super) fn solve_passive_friction(
        &mut self,
        a: &mut Rigid,
        b: &mut Rigid,
        ra: Vec3,
        rb: Vec3,
        h: f32,
        phase: Phase,
    ) {
        let warm = matches!(phase, Phase::Warm);
        match self.kind {
            JointKind3d::Revolute(r) => {
                if r.drive.is_some_and(|d| d.max_effort > 0.0) || r.max_friction_torque <= 0.0 {
                    return;
                }
                if r.limits.is_some_and(|(l, u)| l == u) {
                    self.rows[6] = 0.0;
                    return;
                }
                let qa = (a.state.delta_rot * a.rotation) * self.frame.local_rot_a;
                let qb = (b.state.delta_rot * b.rotation) * self.frame.local_rot_b;
                let relative = qa.inv_mul(if qa.dot(qb) < 0. { -qb } else { qb });
                let (q_swing, _) = decompose_swing_twist_x(relative);
                let axis_x = (qa * q_swing).rotate(Vec3::X);
                let (axes_2, _) = hinge_perpendicular_rows(qa, qb);
                let anchor_m = self.cached_anchor_mass(a, b, ra, rb);
                let spec = PassiveSpec {
                    axes: [axis_x, axes_2[0], axes_2[1]],
                    free: [true, false, false],
                    locked: [false, true, true],
                    cap: r.max_friction_torque * h,
                    swing_disk: false,
                    warm,
                };
                let basis = PassiveBasis::build(a, b, [ra, rb], anchor_m, &spec);
                let mut stored = [self.rows[6], 0.0, 0.0];
                basis.solve_step(a, b, [ra, rb], &mut stored, &spec);
                self.rows[6] = stored[0];
            }
            JointKind3d::SwingTwist(st) => {
                if st.max_friction_torque <= 0.0 {
                    return;
                }
                let y_locked = st.plane_half_cone_angle <= 1e-4;
                let z_locked = st.normal_half_cone_angle <= 1e-4;
                let twist_locked = matches!(
                    normalize_angular_limits(st.twist_min, st.twist_max),
                    AngularLimitRange3d::Locked(_)
                );
                let m = st.motor.unwrap_or_default();
                let free = [
                    m.twist.max_torque <= 0.0 && !twist_locked,
                    m.swing.max_torque <= 0.0 && !y_locked,
                    m.swing.max_torque <= 0.0 && !z_locked,
                ];
                if !free.iter().any(|&v| v) {
                    return;
                }
                let qa = (a.state.delta_rot * a.rotation) * self.frame.local_rot_a;
                let qb = (b.state.delta_rot * b.rotation) * self.frame.local_rot_b;
                let relative = qa.inv_mul(if qa.dot(qb) < 0. { -qb } else { qb });
                let (q_swing, _) = decompose_swing_twist_x(relative);
                let twist_to_world = qa * q_swing;
                let axes = [
                    twist_to_world.rotate(Vec3::X),
                    twist_to_world.rotate(Vec3::Y),
                    twist_to_world.rotate(Vec3::Z),
                ];
                let anchor_m = self.cached_anchor_mass(a, b, ra, rb);
                let spec = PassiveSpec {
                    axes,
                    free,
                    locked: [twist_locked, y_locked, z_locked],
                    cap: st.max_friction_torque * h,
                    swing_disk: true,
                    warm,
                };
                let basis = PassiveBasis::build(a, b, [ra, rb], anchor_m, &spec);
                let mut stored = [self.angular.x, self.angular.y, self.angular.z];
                basis.solve_step(a, b, [ra, rb], &mut stored, &spec);
                self.angular = Vec3::new(stored[0], stored[1], stored[2]);
            }
            _ => {}
        }
    }
}
