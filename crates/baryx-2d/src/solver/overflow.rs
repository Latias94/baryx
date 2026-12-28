//! Scalar overflow-color (color 31) contact kernels matching the wide-SIMD path bit-for-bit.

use super::contact::solve_block_lcp_2x2_scalar;
use super::restitution::RestitutionPass;
use super::*;
use crate::body::response;

pub(super) fn warm_start_overflow_2d(
    oc: &mut OverflowContact2d,
    awake: &mut [BodyState2d],
    readonly: &[BodyState2d],
) {
    let mut sa = read_scalar_state(oc.encoded_a, awake, readonly);
    let mut sb = read_scalar_state(oc.encoded_b, awake, readonly);
    let n = oc.normal;
    for j in 0..(oc.point_count as usize) {
        let p = n * oc.normal_impulse[j] + Vec2::new(n.y, -n.x) * oc.tangent_impulse[j];
        oc.total_normal_impulse[j] += oc.normal_impulse[j];
        sa.lin_vel -= response(p, oc.inv_mass_a);
        sa.ang_vel -= oc.inv_i_a * oc.r_a[j].perp_dot(p);
        sb.lin_vel += response(p, oc.inv_mass_b);
        sb.ang_vel += oc.inv_i_b * oc.r_b[j].perp_dot(p);
    }
    sa.ang_vel -= oc.inv_i_a * oc.rolling_impulse;
    sb.ang_vel += oc.inv_i_b * oc.rolling_impulse;
    write_scalar_state(oc.encoded_a, sa, awake);
    write_scalar_state(oc.encoded_b, sb, awake);
}

pub(super) fn push_overflow_2d(
    oc: &mut OverflowContact2d,
    awake: &mut [BodyState2d],
    readonly: &[BodyState2d],
    inv_h: f32,
    max_push_speed: f32,
) {
    let mut sa = read_scalar_state(oc.encoded_a, awake, readonly);
    let mut sb = read_scalar_state(oc.encoded_b, awake, readonly);
    let dp = sb.delta_pos - sa.delta_pos;
    let n = oc.normal;
    if oc.point_count == 2 && oc.normal_mass[0] > 0.0 && oc.normal_mass[1] > 0.0 {
        let r_a0 = oc.r_a[0];
        let r_b0 = oc.r_b[0];
        let r_a1 = oc.r_a[1];
        let r_b1 = oc.r_b[1];
        let rn_a0 = r_a0.perp_dot(n);
        let rn_b0 = r_b0.perp_dot(n);
        let rn_a1 = r_a1.perp_dot(n);
        let rn_b1 = r_b1.perp_dot(n);
        let NormalBlock {
            k00,
            k01,
            k11,
            inv_det,
        } = oc.block;
        if inv_det > 0. {
            let sep0 = oc.base_sep[0]
                + (dp + (sb.delta_rot.rotate(oc.sep_r_b[0]) - sa.delta_rot.rotate(oc.sep_r_a[0])))
                    .dot(n);
            let sep1 = oc.base_sep[1]
                + (dp + (sb.delta_rot.rotate(oc.sep_r_b[1]) - sa.delta_rot.rotate(oc.sep_r_a[1])))
                    .dot(n);
            let (vb0, ms0) = if sep0 > 0.0 {
                (sep0 * inv_h, 1.0)
            } else {
                (
                    max_f32(
                        oc.softness.mass_scale * oc.softness.bias_rate * min_f32(sep0, 0.0),
                        -max_push_speed,
                    ),
                    oc.softness.mass_scale,
                )
            };
            let (vb1, ms1) = if sep1 > 0.0 {
                (sep1 * inv_h, 1.0)
            } else {
                (
                    max_f32(
                        oc.softness.mass_scale * oc.softness.bias_rate * min_f32(sep1, 0.0),
                        -max_push_speed,
                    ),
                    oc.softness.mass_scale,
                )
            };
            let vnc = (sb.lin_vel - sa.lin_vel).dot(n);
            let vn0 = vnc + (sb.ang_vel * rn_b0) - (sa.ang_vel * rn_a0);
            let vn1 = vnc + (sb.ang_vel * rn_b1) - (sa.ang_vel * rn_a1);
            let old0 = oc.normal_impulse[0];
            let old1 = oc.normal_impulse[1];
            let ka0 = (k00 * old0) + (k01 * old1);
            let ka1 = (k01 * old0) + (k11 * old1);
            let b0 = (ms0 * (ka0 - vn0)) - vb0;
            let b1 = (ms1 * (ka1 - vn1)) - vb1;
            let (x0, x1) = solve_block_lcp_2x2_scalar(
                k00,
                k01,
                k11,
                oc.normal_mass[0],
                oc.normal_mass[1],
                inv_det,
                b0,
                b1,
            );
            let imp0 = x0 - old0;
            let imp1 = x1 - old1;
            oc.normal_impulse[0] = x0;
            oc.normal_impulse[1] = x1;
            oc.total_normal_impulse[0] += imp0;
            oc.total_normal_impulse[1] += imp1;
            let p = n * (imp0 + imp1);
            sa.lin_vel -= response(p, oc.inv_mass_a);
            sa.ang_vel -= oc.inv_i_a * ((imp0 * rn_a0) + (imp1 * rn_a1));
            sb.lin_vel += response(p, oc.inv_mass_b);
            sb.ang_vel += oc.inv_i_b * ((imp0 * rn_b0) + (imp1 * rn_b1));
            write_scalar_state(oc.encoded_a, sa, awake);
            write_scalar_state(oc.encoded_b, sb, awake);
            return;
        }
    }
    for j in 0..(oc.point_count as usize) {
        let r_a = oc.r_a[j];
        let r_b = oc.r_b[j];
        let ds = dp + (sb.delta_rot.rotate(oc.sep_r_b[j]) - sa.delta_rot.rotate(oc.sep_r_a[j]));
        let sep = oc.base_sep[j] + ds.dot(n);
        let (bias, ms, is) = if sep > 0.0 {
            (sep * inv_h, 1.0, 0.0)
        } else {
            (
                max_f32(
                    oc.softness.mass_scale * oc.softness.bias_rate * min_f32(sep, 0.0),
                    -max_push_speed,
                ),
                oc.softness.mass_scale,
                oc.softness.impulse_scale,
            )
        };
        let rn_a = r_a.perp_dot(n);
        let rn_b = r_b.perp_dot(n);
        let vn = (sb.lin_vel - sa.lin_vel).dot(n) + (sb.ang_vel * rn_b) - (sa.ang_vel * rn_a);
        let imp = max_f32(
            (-oc.normal_mass[j] * ((ms * vn) + bias)) - (is * oc.normal_impulse[j]),
            -oc.normal_impulse[j],
        );
        oc.normal_impulse[j] += imp;
        oc.total_normal_impulse[j] += imp;
        let p = n * imp;
        sa.lin_vel -= response(p, oc.inv_mass_a);
        sa.ang_vel -= oc.inv_i_a * (imp * rn_a);
        sb.lin_vel += response(p, oc.inv_mass_b);
        sb.ang_vel += oc.inv_i_b * (imp * rn_b);
    }
    write_scalar_state(oc.encoded_a, sa, awake);
    write_scalar_state(oc.encoded_b, sb, awake);
}

pub(super) fn solve_overflow_2d(
    oc: &mut OverflowContact2d,
    awake: &mut [BodyState2d],
    readonly: &[BodyState2d],
    inv_h: f32,
) {
    let mut sa = read_scalar_state(oc.encoded_a, awake, readonly);
    let mut sb = read_scalar_state(oc.encoded_b, awake, readonly);
    let dp = sb.delta_pos - sa.delta_pos;
    let n = oc.normal;
    let t = Vec2::new(n.y, -n.x);
    let mut total_n_imp = 0.0f32;
    let mut used_block = false;

    if oc.point_count == 2 && oc.normal_mass[0] > 0.0 && oc.normal_mass[1] > 0.0 {
        let r_a0 = oc.r_a[0];
        let r_b0 = oc.r_b[0];
        let r_a1 = oc.r_a[1];
        let r_b1 = oc.r_b[1];
        let rn_a0 = r_a0.perp_dot(n);
        let rn_b0 = r_b0.perp_dot(n);
        let rn_a1 = r_a1.perp_dot(n);
        let rn_b1 = r_b1.perp_dot(n);
        let NormalBlock {
            k00,
            k01,
            k11,
            inv_det,
        } = oc.block;
        if inv_det > 0. {
            let sep0 = oc.base_sep[0]
                + (dp + (sb.delta_rot.rotate(oc.sep_r_b[0]) - sa.delta_rot.rotate(oc.sep_r_a[0])))
                    .dot(n);
            let sep1 = oc.base_sep[1]
                + (dp + (sb.delta_rot.rotate(oc.sep_r_b[1]) - sa.delta_rot.rotate(oc.sep_r_a[1])))
                    .dot(n);
            oc.separation[0] = sep0;
            oc.separation[1] = sep1;
            let sb0 = if sep0 > 0.0 { sep0 * inv_h } else { 0.0 };
            let sb1 = if sep1 > 0.0 { sep1 * inv_h } else { 0.0 };
            let vnc = (sb.lin_vel - sa.lin_vel).dot(n);
            let vn0 = vnc + (sb.ang_vel * rn_b0) - (sa.ang_vel * rn_a0);
            let vn1 = vnc + (sb.ang_vel * rn_b1) - (sa.ang_vel * rn_a1);
            let old0 = oc.normal_impulse[0];
            let old1 = oc.normal_impulse[1];
            let b0 = ((k00 * old0) + (k01 * old1)) - vn0 - sb0;
            let b1 = ((k01 * old0) + (k11 * old1)) - vn1 - sb1;
            let (x0, x1) = solve_block_lcp_2x2_scalar(
                k00,
                k01,
                k11,
                oc.normal_mass[0],
                oc.normal_mass[1],
                inv_det,
                b0,
                b1,
            );
            let imp0 = x0 - old0;
            let imp1 = x1 - old1;
            oc.normal_impulse[0] = x0;
            oc.normal_impulse[1] = x1;
            oc.total_normal_impulse[0] += imp0;
            oc.total_normal_impulse[1] += imp1;
            total_n_imp = x0 + x1;
            let p = n * (imp0 + imp1);
            sa.lin_vel -= response(p, oc.inv_mass_a);
            sa.ang_vel -= oc.inv_i_a * ((imp0 * rn_a0) + (imp1 * rn_a1));
            sb.lin_vel += response(p, oc.inv_mass_b);
            sb.ang_vel += oc.inv_i_b * ((imp0 * rn_b0) + (imp1 * rn_b1));
            used_block = true;
        }
    }

    if !used_block {
        for j in 0..(oc.point_count as usize) {
            let r_a = oc.r_a[j];
            let r_b = oc.r_b[j];
            let ds = dp + (sb.delta_rot.rotate(oc.sep_r_b[j]) - sa.delta_rot.rotate(oc.sep_r_a[j]));
            let sep = oc.base_sep[j] + ds.dot(n);
            oc.separation[j] = sep;
            let bias = if sep > 0.0 { sep * inv_h } else { 0.0 };
            let rn_a = r_a.perp_dot(n);
            let rn_b = r_b.perp_dot(n);
            let vn = (sb.lin_vel - sa.lin_vel).dot(n) + (sb.ang_vel * rn_b) - (sa.ang_vel * rn_a);
            let imp = max_f32(-oc.normal_mass[j] * (vn + bias), -oc.normal_impulse[j]);
            oc.normal_impulse[j] += imp;
            oc.total_normal_impulse[j] += imp;
            total_n_imp += oc.normal_impulse[j];
            let p = n * imp;
            sa.lin_vel -= response(p, oc.inv_mass_a);
            sa.ang_vel -= oc.inv_i_a * (imp * rn_a);
            sb.lin_vel += response(p, oc.inv_mass_b);
            sb.ang_vel += oc.inv_i_b * (imp * rn_b);
        }
    }

    let max_roll = oc.rolling_resistance * total_n_imp;
    let next_roll = clamp_f32(
        oc.rolling_impulse - (oc.rolling_mass * (sb.ang_vel - sa.ang_vel)),
        -max_roll,
        max_roll,
    );
    let d_roll = next_roll - oc.rolling_impulse;
    oc.rolling_impulse = next_roll;
    sa.ang_vel -= oc.inv_i_a * d_roll;
    sb.ang_vel += oc.inv_i_b * d_roll;

    for j in 0..(oc.point_count as usize) {
        let rt_a = oc.r_a[j].perp_dot(t);
        let rt_b = oc.r_b[j].perp_dot(t);
        let vt = ((sb.lin_vel - sa.lin_vel).dot(t) - oc.tangent_speed) + (sb.ang_vel * rt_b)
            - (sa.ang_vel * rt_a);
        let max_f = oc.friction * oc.normal_impulse[j];
        let next_t = clamp_f32(
            oc.tangent_impulse[j] - (oc.tangent_mass[j] * vt),
            -max_f,
            max_f,
        );
        let d_t = next_t - oc.tangent_impulse[j];
        oc.tangent_impulse[j] = next_t;
        let p = t * d_t;
        sa.lin_vel -= response(p, oc.inv_mass_a);
        sa.ang_vel -= oc.inv_i_a * (d_t * rt_a);
        sb.lin_vel += response(p, oc.inv_mass_b);
        sb.ang_vel += oc.inv_i_b * (d_t * rt_b);
    }

    write_scalar_state(oc.encoded_a, sa, awake);
    write_scalar_state(oc.encoded_b, sb, awake);
}

pub(super) fn restitution_overflow_2d(
    oc: &mut OverflowContact2d,
    awake: &mut [BodyState2d],
    readonly: &[BodyState2d],
    pass: RestitutionPass,
) {
    let RestitutionPass {
        threshold,
        propagate,
        ..
    } = pass;
    if !propagate && oc.restitution <= 0.0 {
        return;
    }
    let mut sa = read_scalar_state(oc.encoded_a, awake, readonly);
    let mut sb = read_scalar_state(oc.encoded_b, awake, readonly);
    let n = oc.normal;
    if !propagate
        && oc.block.inv_det > 0.
        && (0..2).all(|j| oc.rel_vel[j] < -threshold && oc.total_normal_impulse[j] > 0.)
    {
        let ra = oc.r_a.map(|r| r.perp_dot(n));
        let rb = oc.r_b.map(|r| r.perp_dot(n));
        let speed = (sb.lin_vel - sa.lin_vel).dot(n);
        let vn: [f32; 2] =
            core::array::from_fn(|j| speed + sb.ang_vel * rb[j] - sa.ang_vel * ra[j]);
        let [x, y] = oc
            .block
            .bounce(vn, oc.rel_vel, oc.total_normal_impulse, oc.restitution);
        oc.total_normal_impulse[0] += x;
        oc.total_normal_impulse[1] += y;
        let p = n * (x + y);
        sa.lin_vel -= response(p, oc.inv_mass_a);
        sb.lin_vel += response(p, oc.inv_mass_b);
        sa.ang_vel -= oc.inv_i_a * (x * ra[0] + y * ra[1]);
        sb.ang_vel += oc.inv_i_b * (x * rb[0] + y * rb[1]);
    } else {
        for j in 0..(oc.point_count as usize) {
            if propagate || (oc.rel_vel[j] < -threshold && oc.total_normal_impulse[j] > 0.0) {
                let rn_a = oc.r_a[j].perp_dot(n);
                let rn_b = oc.r_b[j].perp_dot(n);
                let vn =
                    (sb.lin_vel - sa.lin_vel).dot(n) + (sb.ang_vel * rn_b) - (sa.ang_vel * rn_a);
                let s = baryx_foundation::simd::Scalar4Token;
                let splat = |v| s.splat_f32(v);
                let (imp, next, compressed) = pass.impulse(
                    s,
                    splat(vn),
                    splat(oc.rel_vel[j]),
                    splat(oc.normal_mass[j]),
                    splat(oc.restitution),
                    splat(oc.total_normal_impulse[j]),
                    splat(oc.restitution_impulse[j]),
                    splat(oc.separation[j]),
                    splat(oc.compression[j]),
                    s.cmp_gt(splat(if oc.replay { 1. } else { 0. }), splat(0.)),
                );
                oc.restitution_impulse[j] = next.0[0];
                oc.compression[j] = compressed.0[0];
                let imp = imp.0[0];
                if abs_f32(imp) > 0.0 {
                    oc.total_normal_impulse[j] += imp;
                    let p = n * imp;
                    sa.lin_vel -= response(p, oc.inv_mass_a);
                    sa.ang_vel -= oc.inv_i_a * (imp * rn_a);
                    sb.lin_vel += response(p, oc.inv_mass_b);
                    sb.ang_vel += oc.inv_i_b * (imp * rn_b);
                }
            }
        }
    }
    write_scalar_state(oc.encoded_a, sa, awake);
    write_scalar_state(oc.encoded_b, sb, awake);
}
