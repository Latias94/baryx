use super::types::{ShapeCastHit3d, ShapeCastStatus};
use crate::{
    Box3d, FeatureId3d, Shape3d,
    precision::{Vector64, rotate, sqrt, wide},
    valid_tf,
};
use baryx_foundation::math::{
    DVec3, Quat, Transform3, Vec3, abs_f64, clamp_f64, flush_subnormal_f32, max_f64, min_f64,
    narrow_down_f32,
};

/// Prevalidated linear sphere or capsule sweep against arbitrary `Box3d` targets.
///
/// Uses the exact Minkowski identity `Box(h) + Sphere(r) = RoundedBox(h, r)` and
/// `Box(h) + Segment(+-hh * e_k) + Sphere(r) = RoundedBox(h + hh * e_k, r)` whenever
/// a capsule's segment aligns with one of the target box's local axes.
#[derive(Clone, Copy, Debug)]
pub struct LinearRoundedBoxSweep3d {
    start_center: DVec3,
    start_q: Quat,
    local_half_segment: DVec3,
    is_capsule: bool,
    d: Vec3,
    v: DVec3,
    radius: f64,
    radius2: f64,
    world_axial: Option<usize>,
    local_capsule_axis: Option<(usize, f64, bool, f64)>,
    world_capsule_axis: Option<(usize, f64, bool, f64)>,
}

impl LinearRoundedBoxSweep3d {
    /// Prepares a validated linear sweep for a sphere or capsule query shape.
    ///
    /// Returns `None` for other shape families or invalid transforms/displacements.
    #[inline]
    pub fn new(shape: &Shape3d, start: Transform3, d: Vec3) -> Option<Self> {
        Self::new_with_extra(shape, start, d, 0.0)
    }

    /// Prepares a validated linear sweep with an extra convex inflation radius.
    #[inline]
    pub fn new_with_extra(
        shape: &Shape3d,
        start: Transform3,
        d: Vec3,
        extra_convex_radius: f32,
    ) -> Option<Self> {
        let shape = shape.baked();
        if shape.validate().is_err()
            || !valid_tf(start)
            || !d.is_finite()
            || !extra_convex_radius.is_finite()
            || extra_convex_radius < 0.0
        {
            return None;
        }
        Self::new_unchecked(shape, start, d, extra_convex_radius)
    }

    #[inline]
    fn new_unchecked(
        shape: &Shape3d,
        start: Transform3,
        d: Vec3,
        extra_convex_radius: f32,
    ) -> Option<Self> {
        let start_p = wide(start.p);
        let identity_q = start.q == Quat::IDENTITY;
        let extra = f64::from(extra_convex_radius);
        let (
            start_center,
            local_half_segment,
            is_capsule,
            radius,
            local_capsule_axis,
            world_capsule_axis,
        ) = match shape.baked() {
            Shape3d::Sphere(s) => {
                let offset = if s.center == Vec3::ZERO {
                    DVec3::ZERO
                } else if identity_q {
                    wide(s.center)
                } else {
                    rotate(start.q, wide(s.center))
                };
                (
                    start_p.add(offset),
                    DVec3::ZERO,
                    false,
                    f64::from(s.radius) + extra,
                    None,
                    None,
                )
            }
            Shape3d::Capsule(c) => {
                let mid = wide(c.a).add(wide(c.b)).scale(0.5);
                let half = wide(c.b).sub(wide(c.a)).scale(0.5);
                let offset = if mid == DVec3::ZERO {
                    DVec3::ZERO
                } else if identity_q {
                    mid
                } else {
                    rotate(start.q, mid)
                };
                let r = f64::from(c.radius) + extra;
                if half == DVec3::ZERO {
                    (start_p.add(offset), DVec3::ZERO, false, r, None, None)
                } else {
                    let local_ax = aligned_axis(half);
                    let world_ax = if identity_q {
                        local_ax
                    } else {
                        aligned_axis(rotate(start.q, half))
                    };
                    (start_p.add(offset), half, true, r, local_ax, world_ax)
                }
            }
            _ => return None,
        };
        let v = wide(d);
        Some(Self {
            start_center,
            start_q: start.q,
            local_half_segment,
            is_capsule,
            d,
            v,
            radius,
            radius2: radius * radius,
            world_axial: single_nonzero_axis(v),
            local_capsule_axis,
            world_capsule_axis,
        })
    }

    /// Analytically sweeps the prepared shape against `cube` at `(target_position, target_q)`
    /// over `t in [0.0, max_fraction]`.
    ///
    /// Returns `Some(Some(hit))` on contact/overlap, `Some(None)` on an exact miss, or
    /// `None` when a capsule is oblique to `cube`'s local axes (caller falls back to GJK).
    #[inline]
    pub fn cast_box(
        &self,
        cube: Box3d,
        target_position: DVec3,
        target_q: Quat,
        max_fraction: f64,
    ) -> Option<Option<ShapeCastHit3d>> {
        if !max_fraction.is_finite() || !(0.0..=1.0).contains(&max_fraction) {
            return Some(None);
        }
        let identity_q = target_q == Quat::IDENTITY;
        let rel = self.start_center.sub(target_position);
        let (p0, v, capsule_axis, axial) = if identity_q {
            let cap_ax = if self.is_capsule {
                Some(self.world_capsule_axis?)
            } else {
                None
            };
            (rel, self.v, cap_ax, self.world_axial)
        } else {
            let inv_q = target_q.conjugate();
            let cap_ax = if self.is_capsule {
                let ax = if target_q == self.start_q {
                    self.local_capsule_axis
                } else {
                    let rel_q = inv_q * self.start_q;
                    aligned_axis(rotate(rel_q, self.local_half_segment))
                };
                Some(ax?)
            } else {
                None
            };
            let lv = rotate(inv_q, self.v);
            (rotate(inv_q, rel), lv, cap_ax, single_nonzero_axis(lv))
        };

        let h = [
            f64::from(cube.half_extents.x),
            f64::from(cube.half_extents.y),
            f64::from(cube.half_extents.z),
        ];
        // Every point on the segment lies within residual of its axial
        // projection. Only reject outside that expanded swept envelope.
        if let Some((k, hh, _, residual)) = capsule_axis
            && residual > 0.0
        {
            let end = p0 + v * max_fraction;
            let extent = self.radius + residual;
            for (i, (a, b)) in [(p0.x, end.x), (p0.y, end.y), (p0.z, end.z)]
                .into_iter()
                .enumerate()
            {
                let half = h[i] + extent + if i == k { hh } else { 0.0 };
                if (a > half && b > half) || (a < -half && b < -half) {
                    return Some(None);
                }
            }
            return None;
        }
        let capsule_axis = capsule_axis.map(|(k, hh, pos, _)| (k, hh, pos));
        let mut he = h;
        if let Some((k, hh, _)) = capsule_axis {
            he[k] += hh;
        }
        let p_arr = [p0.x, p0.y, p0.z];
        let v_arr = [v.x, v.y, v.z];

        // Fast exact sub-path when displacement aligns with a local axis of the box.
        if let Some(m) = axial {
            let j1 = (m + 1) % 3;
            let j2 = (m + 2) % 3;
            let d1 = max_f64(abs_f64(p_arr[j1]) - he[j1], 0.0);
            let d2 = max_f64(abs_f64(p_arr[j2]) - he[j2], 0.0);
            let trans2 = d1 * d1 + d2 * d2;
            if trans2 > self.radius2 {
                return Some(None);
            }
            let reach = if trans2 == 0.0 {
                self.radius
            } else {
                sqrt(max_f64(self.radius2 - trans2, 0.0))
            };
            let lead_sign = if v_arr[m] < 0.0 { 1.0 } else { -1.0 };
            let speed = abs_f64(v_arr[m]);
            let signed_p = lead_sign * p_arr[m];
            let surf = he[m] + reach;
            if signed_p < -surf {
                return Some(None);
            }
            if signed_p > surf {
                let gap = signed_p - surf;
                if gap > speed * max_fraction {
                    return Some(None);
                }
                let t_hit = gap / speed;
                if t_hit > max_fraction {
                    return Some(None);
                }
                let mut p_hit = p_arr;
                p_hit[m] = lead_sign * surf;
                let mut n_arr = [0.0; 3];
                if trans2 == 0.0 {
                    n_arr[m] = lead_sign;
                } else {
                    let inv_r = 1.0 / self.radius;
                    n_arr[m] = lead_sign * (reach * inv_r);
                    if d1 > 0.0 {
                        n_arr[j1] = (if p_arr[j1] < 0.0 { -d1 } else { d1 }) * inv_r;
                    }
                    if d2 > 0.0 {
                        n_arr[j2] = (if p_arr[j2] < 0.0 { -d2 } else { d2 }) * inv_r;
                    }
                }
                return Some(build_rounded_box_hit(
                    t_hit,
                    0.0,
                    ShapeCastStatus::Hit,
                    p_hit,
                    n_arr,
                    None,
                    h,
                    he,
                    capsule_axis,
                    self.d,
                    target_position,
                    target_q,
                    identity_q,
                    trans2 == 0.0,
                    m,
                    lead_sign > 0.0,
                ));
            }
        }

        Some(self.cast_box_general(
            p_arr,
            v_arr,
            h,
            he,
            capsule_axis,
            target_position,
            target_q,
            identity_q,
            max_fraction,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn cast_box_general(
        &self,
        p_arr: [f64; 3],
        v_arr: [f64; 3],
        h: [f64; 3],
        he: [f64; 3],
        capsule_axis: Option<(usize, f64, bool)>,
        target_position: DVec3,
        target_q: Quat,
        identity_q: bool,
        max_fraction: f64,
    ) -> Option<ShapeCastHit3d> {
        // Check initial contact or overlap at t = 0.
        let q0 = [
            clamp_f64(p_arr[0], -he[0], he[0]),
            clamp_f64(p_arr[1], -he[1], he[1]),
            clamp_f64(p_arr[2], -he[2], he[2]),
        ];
        let d0 = [p_arr[0] - q0[0], p_arr[1] - q0[1], p_arr[2] - q0[2]];
        let dist2_0 = d0[0] * d0[0] + d0[1] * d0[1] + d0[2] * d0[2];
        if dist2_0 <= self.radius2 {
            if dist2_0 == 0.0 {
                let gx = he[0] - abs_f64(p_arr[0]);
                let gy = he[1] - abs_f64(p_arr[1]);
                let gz = he[2] - abs_f64(p_arr[2]);
                let (axis, face_gap) = if gx <= gy && gx <= gz {
                    (0, gx)
                } else if gy <= gz {
                    (1, gy)
                } else {
                    (2, gz)
                };
                let sign = if p_arr[axis] < 0.0 { -1.0 } else { 1.0 };
                let mut n_arr = [0.0; 3];
                n_arr[axis] = sign;
                let gap = -(face_gap + self.radius);
                return build_rounded_box_hit(
                    0.0,
                    gap,
                    ShapeCastStatus::InitialOverlap,
                    p_arr,
                    n_arr,
                    Some((axis, sign)),
                    h,
                    he,
                    capsule_axis,
                    self.d,
                    target_position,
                    target_q,
                    identity_q,
                    true,
                    axis,
                    sign > 0.0,
                );
            }
            let (gap, inv_d) = if dist2_0 == self.radius2 {
                (0.0, 1.0 / self.radius)
            } else {
                let dist = sqrt(dist2_0);
                (dist - self.radius, 1.0 / dist)
            };
            let n_arr = [d0[0] * inv_d, d0[1] * inv_d, d0[2] * inv_d];
            let status = if gap < 0.0 {
                ShapeCastStatus::InitialOverlap
            } else if self.d == Vec3::ZERO {
                ShapeCastStatus::ZeroMotion
            } else if n_arr[0] * v_arr[0] + n_arr[1] * v_arr[1] + n_arr[2] * v_arr[2] > 0.0 {
                ShapeCastStatus::Separating
            } else {
                ShapeCastStatus::Hit
            };
            let (flat, f_axis, f_pos) = classify_normal_face(d0);
            return build_rounded_box_hit(
                0.0,
                gap,
                status,
                p_arr,
                n_arr,
                None,
                h,
                he,
                capsule_axis,
                self.d,
                target_position,
                target_q,
                identity_q,
                flat,
                f_axis,
                f_pos,
            );
        }

        if self.d == Vec3::ZERO {
            return None;
        }

        // Outer bounding slab test against Box(he + r).
        let mut t_enter = 0.0_f64;
        let mut t_exit = max_fraction;
        let mut enter_axis = 0usize;
        let mut enter_pos = true;
        for i in 0..3 {
            let outer = he[i] + self.radius;
            if v_arr[i] == 0.0 {
                if abs_f64(p_arr[i]) > outer {
                    return None;
                }
            } else {
                let inv = 1.0 / v_arr[i];
                let t0 = (-outer - p_arr[i]) * inv;
                let t1 = (outer - p_arr[i]) * inv;
                let (lo, hi) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
                if lo > t_enter {
                    t_enter = lo;
                    enter_axis = i;
                    enter_pos = v_arr[i] < 0.0;
                }
                t_exit = min_f64(t_exit, hi);
                if t_enter > t_exit {
                    return None;
                }
            }
        }

        // Flat face shortcut at slab entry.
        let p_enter = [
            p_arr[0] + v_arr[0] * t_enter,
            p_arr[1] + v_arr[1] * t_enter,
            p_arr[2] + v_arr[2] * t_enter,
        ];
        let de = [
            p_enter[0] - clamp_f64(p_enter[0], -he[0], he[0]),
            p_enter[1] - clamp_f64(p_enter[1], -he[1], he[1]),
            p_enter[2] - clamp_f64(p_enter[2], -he[2], he[2]),
        ];
        let de2 = de[0] * de[0] + de[1] * de[1] + de[2] * de[2];
        if de2 <= self.radius2 {
            let (n_arr, flat, f_axis, f_pos) = normal_from_diff(de, de2, enter_axis, enter_pos);
            return build_rounded_box_hit(
                t_enter,
                0.0,
                ShapeCastStatus::Hit,
                p_enter,
                n_arr,
                None,
                h,
                he,
                capsule_axis,
                self.d,
                target_position,
                target_q,
                identity_q,
                flat,
                f_axis,
                f_pos,
            );
        }

        // Exact Voronoi-region breakpoint walk across p_i(t) = +-he_i inside (t_enter, t_exit).
        let mut ts = [0.0_f64; 8];
        ts[0] = t_enter;
        let mut count = 1usize;
        for i in 0..3 {
            if v_arr[i] != 0.0 {
                let inv = 1.0 / v_arr[i];
                for bound in [-he[i], he[i]] {
                    let tb = (bound - p_arr[i]) * inv;
                    if tb > t_enter && tb < t_exit {
                        ts[count] = tb;
                        count += 1;
                    }
                }
            }
        }
        // Insertion-sort interior breakpoints (at most 6 values).
        for i in 2..count {
            let key = ts[i];
            let mut j = i;
            while j > 1 && ts[j - 1] > key {
                ts[j] = ts[j - 1];
                j -= 1;
            }
            ts[j] = key;
        }
        ts[count] = t_exit;
        count += 1;

        let mut hit_time = None;
        for idx in 0..(count - 1) {
            let t_a = ts[idx];
            let t_b = ts[idx + 1];
            if t_b <= t_a {
                continue;
            }
            let span = t_b - t_a;
            let t_mid = t_a + 0.5 * span;
            let mut w = [0.0; 3];
            let mut dv = [0.0; 3];
            for i in 0..3 {
                let p_mid = p_arr[i] + v_arr[i] * t_mid;
                if p_mid > he[i] {
                    w[i] = (p_arr[i] + v_arr[i] * t_a) - he[i];
                    dv[i] = v_arr[i];
                } else if p_mid < -he[i] {
                    w[i] = (p_arr[i] + v_arr[i] * t_a) + he[i];
                    dv[i] = v_arr[i];
                }
            }
            let c = w[0] * w[0] + w[1] * w[1] + w[2] * w[2] - self.radius2;
            if c <= 0.0 {
                hit_time = Some(t_a);
                break;
            }
            let b = w[0] * dv[0] + w[1] * dv[1] + w[2] * dv[2];
            if b >= 0.0 {
                return None;
            }
            let a = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2];
            let disc = b * b - a * c;
            if disc >= 0.0 {
                let dt = c / (-b + sqrt(disc));
                if dt <= span {
                    hit_time = Some(min_f64(t_a + dt, t_b));
                    break;
                }
            } else if -b <= a * span {
                return None;
            }
        }

        let t_hit = match hit_time {
            Some(t) => t,
            None => {
                let p_exit = [
                    p_arr[0] + v_arr[0] * t_exit,
                    p_arr[1] + v_arr[1] * t_exit,
                    p_arr[2] + v_arr[2] * t_exit,
                ];
                let dx = p_exit[0] - clamp_f64(p_exit[0], -he[0], he[0]);
                let dy = p_exit[1] - clamp_f64(p_exit[1], -he[1], he[1]);
                let dz = p_exit[2] - clamp_f64(p_exit[2], -he[2], he[2]);
                if dx * dx + dy * dy + dz * dz <= self.radius2 {
                    t_exit
                } else {
                    return None;
                }
            }
        };

        let p_hit = [
            p_arr[0] + v_arr[0] * t_hit,
            p_arr[1] + v_arr[1] * t_hit,
            p_arr[2] + v_arr[2] * t_hit,
        ];
        let diff = [
            p_hit[0] - clamp_f64(p_hit[0], -he[0], he[0]),
            p_hit[1] - clamp_f64(p_hit[1], -he[1], he[1]),
            p_hit[2] - clamp_f64(p_hit[2], -he[2], he[2]),
        ];
        let diff2 = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
        let (n_arr, flat, f_axis, f_pos) = normal_from_diff(diff, diff2, enter_axis, enter_pos);
        build_rounded_box_hit(
            t_hit,
            0.0,
            ShapeCastStatus::Hit,
            p_hit,
            n_arr,
            None,
            h,
            he,
            capsule_axis,
            self.d,
            target_position,
            target_q,
            identity_q,
            flat,
            f_axis,
            f_pos,
        )
    }
}

#[inline(always)]
fn single_nonzero_axis(v: DVec3) -> Option<usize> {
    match (v.x == 0.0, v.y == 0.0, v.z == 0.0) {
        (false, true, true) => Some(0),
        (true, false, true) => Some(1),
        (true, true, false) => Some(2),
        _ => None,
    }
}

#[inline(always)]
fn aligned_axis(u: DVec3) -> Option<(usize, f64, bool, f64)> {
    let ax = abs_f64(u.x);
    let ay = abs_f64(u.y);
    let az = abs_f64(u.z);
    if ay == 0.0 && az == 0.0 {
        (ax > 0.0).then_some((0, ax, u.x >= 0.0, 0.0))
    } else if ax == 0.0 && az == 0.0 {
        (ay > 0.0).then_some((1, ay, u.y >= 0.0, 0.0))
    } else if ax == 0.0 && ay == 0.0 {
        (az > 0.0).then_some((2, az, u.z >= 0.0, 0.0))
    } else {
        let (k, main, off2) = if ax >= ay && ax >= az {
            (0, ax, ay * ay + az * az)
        } else if ay >= az {
            (1, ay, ax * ax + az * az)
        } else {
            (2, az, ax * ax + ay * ay)
        };
        let sign = [u.x, u.y, u.z][k] >= 0.0;
        let tol = 4.0 * f64::from(f32::EPSILON);
        (main > 0.0 && off2 <= tol * tol * main * main).then_some((k, main, sign, sqrt(off2)))
    }
}

#[inline(always)]
fn classify_normal_face(diff: [f64; 3]) -> (bool, usize, bool) {
    let nz = (diff[0] != 0.0) as u8 + (diff[1] != 0.0) as u8 + (diff[2] != 0.0) as u8;
    if nz == 1 {
        let ax = if diff[0] != 0.0 {
            0
        } else if diff[1] != 0.0 {
            1
        } else {
            2
        };
        (true, ax, diff[ax] > 0.0)
    } else {
        (false, 0, true)
    }
}

#[inline(always)]
fn normal_from_diff(
    diff: [f64; 3],
    diff2: f64,
    fallback_axis: usize,
    fallback_pos: bool,
) -> ([f64; 3], bool, usize, bool) {
    let (flat, f_axis, f_pos) = classify_normal_face(diff);
    if flat {
        let mut n = [0.0; 3];
        n[f_axis] = if f_pos { 1.0 } else { -1.0 };
        (n, true, f_axis, f_pos)
    } else if diff2 > 0.0 {
        let inv = 1.0 / sqrt(diff2);
        (
            [diff[0] * inv, diff[1] * inv, diff[2] * inv],
            false,
            fallback_axis,
            fallback_pos,
        )
    } else {
        let mut n = [0.0; 3];
        n[fallback_axis] = if fallback_pos { 1.0 } else { -1.0 };
        (n, true, fallback_axis, fallback_pos)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn build_rounded_box_hit(
    t_hit: f64,
    gap: f64,
    status: ShapeCastStatus,
    p_hit: [f64; 3],
    n_local: [f64; 3],
    deep_face: Option<(usize, f64)>,
    h: [f64; 3],
    he: [f64; 3],
    capsule_axis: Option<(usize, f64, bool)>,
    d: Vec3,
    target_position: DVec3,
    target_q: Quat,
    identity_q: bool,
    flat: bool,
    face_axis: usize,
    face_pos: bool,
) -> Option<ShapeCastHit3d> {
    let mut w_target = [
        clamp_f64(p_hit[0], -he[0], he[0]),
        clamp_f64(p_hit[1], -he[1], he[1]),
        clamp_f64(p_hit[2], -he[2], he[2]),
    ];
    if let Some((axis, sign)) = deep_face {
        w_target[axis] = sign * h[axis];
    }
    let feature = if let Some((k, hh, b_is_pos)) = capsule_axis {
        if let Some((axis, sign)) = deep_face
            && axis == k
        {
            w_target[k] = sign * h[k];
        } else {
            let lo = clamp_f64(p_hit[k] - hh, -h[k], h[k]);
            let hi = clamp_f64(p_hit[k] + hh, -h[k], h[k]);
            w_target[k] = 0.5 * (lo + hi);
        }
        let cap = u8::from((p_hit[k] < 0.0) == b_is_pos);
        if flat {
            FeatureId3d::new(4, 2 * face_axis as u8 + u8::from(face_pos), cap, true)
        } else {
            let code = |v: f64, e: f64| {
                if v <= -e {
                    1u8
                } else if v >= e {
                    2u8
                } else {
                    0u8
                }
            };
            let f =
                code(w_target[0], h[0]) + 3 * code(w_target[1], h[1]) + 9 * code(w_target[2], h[2]);
            FeatureId3d::new(5, f, cap, true)
        }
    } else {
        let code = |v: f64, e: f64| {
            if v <= -e {
                1u8
            } else if v >= e {
                2u8
            } else {
                0u8
            }
        };
        let f = code(w_target[0], h[0]) + 3 * code(w_target[1], h[1]) + 9 * code(w_target[2], h[2]);
        FeatureId3d::new(6, f, 0, true)
    };

    let w_target_local = DVec3::new(w_target[0], w_target[1], w_target[2]);
    let n_local_vec = DVec3::new(n_local[0], n_local[1], n_local[2]);
    let w_query_local = if gap == 0.0 {
        w_target_local
    } else {
        w_target_local.add(n_local_vec.scale(gap))
    };

    let (n_world, precise_target, precise_query) = if identity_q {
        (
            n_local_vec.narrow(),
            target_position.add(w_target_local),
            if gap == 0.0 {
                target_position.add(w_target_local)
            } else {
                target_position.add(w_query_local)
            },
        )
    } else {
        let wt = target_position.add(rotate(target_q, w_target_local));
        let wq = if gap == 0.0 {
            wt
        } else {
            target_position.add(rotate(target_q, w_query_local))
        };
        (rotate(target_q, n_local_vec).unit(), wt, wq)
    };

    let witness_query = precise_query.narrow();
    let witness_target = precise_target.narrow();
    let sep = flush_subnormal_f32(gap as f32);
    if !witness_query.is_finite()
        || !witness_target.is_finite()
        || !sep.is_finite()
        || !n_world.is_finite()
        || n_world == Vec3::ZERO
    {
        return None;
    }
    let time = if t_hit > 0.0 {
        max_f64(t_hit.next_down(), 0.0)
    } else {
        0.0
    };
    Some(ShapeCastHit3d {
        fraction: flush_subnormal_f32(narrow_down_f32(time)),
        precise_fraction: time,
        precise_witnesses: [precise_query, precise_target],
        witness_query,
        witness_target,
        contact_normal: n_world,
        surface_normal: n_world,
        separation: sep,
        translation: Some(d),
        target_id: 0,
        subshape: 0,
        feature,
        status,
        back_face: false,
    })
}
