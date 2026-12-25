//! Quantitative physical envelope comparison and automatic delta-debugging shrinker.

use super::engines::{BodyState2d, BodyState3d, RunOutcome2d, RunOutcome3d};
use super::scene::{
    BodySpec2d, BodySpec3d, Category, QuerySpec2d, QuerySpec3d, Scene2d, Scene3d, scene2d_to_json,
    scene2d_to_rust_snippet, scene3d_to_json, scene3d_to_rust_snippet,
};
use verim::math::{max_f32, min_f32, sin_cos};

/// Quantitative comparison summary for a single `(seed, category, ref_engine)` pair.
#[derive(Clone, Debug)]
pub struct ComparisonSummary {
    pub passed: bool,
    pub reasons: Vec<String>,
    pub baryx_max_pen_m: f32,
    pub ref_max_pen_m: f32,
    pub com_delta_m: f32,
    pub baryx_final_ke: f32,
    pub ref_final_ke: f32,
    pub baryx_awake: usize,
    pub ref_awake: usize,
    pub query_mismatches: usize,
    pub query_max_t_err_m: f32,
}

/// Minimal reproducible failure emitted by the delta-debugging shrinker.
#[derive(Clone, Debug)]
pub struct ShrunkRepro {
    pub dim: &'static str,
    pub seed: u64,
    pub category: &'static str,
    pub ref_engine: String,
    pub original_bodies: usize,
    pub shrunk_bodies: usize,
    pub original_queries: usize,
    pub shrunk_queries: usize,
    pub original_ticks: u32,
    pub shrunk_ticks: u32,
    pub reason: String,
    pub json: String,
    pub rust_snippet: String,
}

fn quat_inv_rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    // Conjugate of [x, y, z, w] is [-x, -y, -z, w].
    let [qx, qy, qz, qw] = [-q[0], -q[1], -q[2], q[3]];
    let [vx, vy, vz] = v;
    let tx = 2.0 * (qy * vz - qz * vy);
    let ty = 2.0 * (qz * vx - qx * vz);
    let tz = 2.0 * (qx * vy - qy * vx);
    [
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    ]
}

fn rot2_inv_rotate(r: [f32; 2], v: [f32; 2]) -> [f32; 2] {
    let [c, s] = r;
    [c * v[0] + s * v[1], -s * v[0] + c * v[1]]
}

fn plane_penetration_3d(spec: &BodySpec3d, st: &BodyState3d, p0: [f32; 3], n: [f32; 3]) -> f32 {
    let local_neg_n = quat_inv_rotate(st.rot, [-n[0], -n[1], -n[2]]);
    let extent = spec.shape.support_extent(local_neg_n);
    let signed =
        (st.pos[0] - p0[0]) * n[0] + (st.pos[1] - p0[1]) * n[1] + (st.pos[2] - p0[2]) * n[2]
            - extent;
    max_f32(-signed, 0.0)
}

fn plane_penetration_2d(spec: &BodySpec2d, st: &BodyState2d, p0: [f32; 2], n: [f32; 2]) -> f32 {
    let local_neg_n = rot2_inv_rotate(st.rot, [-n[0], -n[1]]);
    let extent = spec.shape.support_extent(local_neg_n);
    let signed = (st.pos[0] - p0[0]) * n[0] + (st.pos[1] - p0[1]) * n[1] - extent;
    max_f32(-signed, 0.0)
}

fn body_ke_3d(spec: &BodySpec3d, linvel: [f32; 3], angvel: [f32; 3]) -> f32 {
    let v2 = linvel[0] * linvel[0] + linvel[1] * linvel[1] + linvel[2] * linvel[2];
    let w2 = angvel[0] * angvel[0] + angvel[1] * angvel[1] + angvel[2] * angvel[2];
    let r = spec.shape.bounding_radius();
    0.5 * spec.mass * v2 + 0.5 * (0.4 * spec.mass * r * r) * w2
}

fn body_ke_2d(spec: &BodySpec2d, linvel: [f32; 2], angvel: f32) -> f32 {
    let v2 = linvel[0] * linvel[0] + linvel[1] * linvel[1];
    let r = spec.shape.bounding_radius();
    0.5 * spec.mass * v2 + 0.5 * (0.5 * spec.mass * r * r) * angvel * angvel
}

fn check_finite_and_bounds_3d(
    scene: &Scene3d,
    out: &RunOutcome3d,
    label: &str,
    reasons: &mut Vec<String>,
) -> (f32, [f32; 3], f32, usize, f32) {
    let mut max_pen = 0.0f32;
    let mut com = [0.0f32; 3];
    let mut total_mass = 0.0f32;
    let mut final_ke = 0.0f32;
    let mut awake_dyn = 0usize;
    let mut max_speed = 0.0f32;

    for (spec, st) in scene.bodies.iter().zip(&out.bodies) {
        let finite = st.pos.iter().all(|v| v.is_finite())
            && st.rot.iter().all(|v| v.is_finite())
            && st.linvel.iter().all(|v| v.is_finite())
            && st.angvel.iter().all(|v| v.is_finite());
        if !finite {
            reasons.push(format!("{label} body {} non-finite state", spec.id));
            continue;
        }
        let qnorm = (st.rot[0] * st.rot[0]
            + st.rot[1] * st.rot[1]
            + st.rot[2] * st.rot[2]
            + st.rot[3] * st.rot[3])
            .sqrt();
        if (qnorm - 1.0).abs() > 0.05 {
            reasons.push(format!("{label} body {} quat norm {qnorm:.4}", spec.id));
        }
        if spec.is_static {
            continue;
        }
        let min_y = if scene.category == Category::RampFriction {
            -45.0
        } else {
            -0.5
        };
        if st.pos[1] < min_y
            || st.pos[0].abs() > 120.0
            || st.pos[2].abs() > 120.0
            || st.pos[1] > 120.0
        {
            reasons.push(format!(
                "{label} body {} escaped bounds: pos={:?}",
                spec.id, st.pos
            ));
        }
        if let Some((p0, n)) = scene.support_plane {
            max_pen = max_f32(max_pen, plane_penetration_3d(spec, st, p0, n));
        }
        com[0] += st.pos[0] * spec.mass;
        com[1] += st.pos[1] * spec.mass;
        com[2] += st.pos[2] * spec.mass;
        total_mass += spec.mass;
        final_ke += body_ke_3d(spec, st.linvel, st.angvel);
        let speed = (st.linvel[0] * st.linvel[0]
            + st.linvel[1] * st.linvel[1]
            + st.linvel[2] * st.linvel[2])
            .sqrt();
        max_speed = max_f32(max_speed, speed);
        if st.awake {
            awake_dyn += 1;
        }
    }
    if total_mass > 0.0 {
        com[0] /= total_mass;
        com[1] /= total_mass;
        com[2] /= total_mass;
    }
    (max_pen, com, final_ke, awake_dyn, max_speed)
}

fn check_finite_and_bounds_2d(
    scene: &Scene2d,
    out: &RunOutcome2d,
    label: &str,
    reasons: &mut Vec<String>,
) -> (f32, [f32; 2], f32, usize, f32) {
    let mut max_pen = 0.0f32;
    let mut com = [0.0f32; 2];
    let mut total_mass = 0.0f32;
    let mut final_ke = 0.0f32;
    let mut awake_dyn = 0usize;
    let mut max_speed = 0.0f32;

    for (spec, st) in scene.bodies.iter().zip(&out.bodies) {
        let finite = st.pos.iter().all(|v| v.is_finite())
            && st.rot.iter().all(|v| v.is_finite())
            && st.linvel.iter().all(|v| v.is_finite())
            && st.angvel.is_finite();
        if !finite {
            reasons.push(format!("{label} body {} non-finite state", spec.id));
            continue;
        }
        let rnorm = (st.rot[0] * st.rot[0] + st.rot[1] * st.rot[1]).sqrt();
        if (rnorm - 1.0).abs() > 0.05 {
            reasons.push(format!("{label} body {} rot2 norm {rnorm:.4}", spec.id));
        }
        if spec.is_static {
            continue;
        }
        let min_y = if scene.category == Category::RampFriction {
            -45.0
        } else {
            -0.5
        };
        if st.pos[1] < min_y || st.pos[0].abs() > 120.0 || st.pos[1] > 120.0 {
            reasons.push(format!(
                "{label} body {} escaped bounds: pos={:?}",
                spec.id, st.pos
            ));
        }
        if let Some((p0, n)) = scene.support_plane {
            max_pen = max_f32(max_pen, plane_penetration_2d(spec, st, p0, n));
        }
        com[0] += st.pos[0] * spec.mass;
        com[1] += st.pos[1] * spec.mass;
        total_mass += spec.mass;
        final_ke += body_ke_2d(spec, st.linvel, st.angvel);
        let speed = (st.linvel[0] * st.linvel[0] + st.linvel[1] * st.linvel[1]).sqrt();
        max_speed = max_f32(max_speed, speed);
        if st.awake {
            awake_dyn += 1;
        }
    }
    if total_mass > 0.0 {
        com[0] /= total_mass;
        com[1] /= total_mass;
    }
    (max_pen, com, final_ke, awake_dyn, max_speed)
}

/// Compare Baryx 3D vs reference 3D engine output against physical envelopes.
pub fn compare_3d(
    scene: &Scene3d,
    baryx: &RunOutcome3d,
    reference: &RunOutcome3d,
) -> ComparisonSummary {
    let mut reasons = Vec::new();
    let (b_pen, b_com, b_ke, b_awake, b_max_speed) =
        check_finite_and_bounds_3d(scene, baryx, &baryx.engine, &mut reasons);
    let (r_pen, r_com, r_ke, r_awake, _r_max_speed) =
        check_finite_and_bounds_3d(scene, reference, &reference.engine, &mut reasons);

    let com_delta_m = ((b_com[0] - r_com[0]).powi(2)
        + (b_com[1] - r_com[1]).powi(2)
        + (b_com[2] - r_com[2]).powi(2))
    .sqrt();

    let mut query_mismatches = 0usize;
    let mut query_max_t_err_m = 0.0f32;

    match scene.category {
        Category::SpatialQueries => {
            for (i, ((q, bh), rh)) in scene
                .queries
                .iter()
                .zip(&baryx.query_hits)
                .zip(&reference.query_hits)
                .enumerate()
            {
                let tol = match q {
                    QuerySpec3d::Raycast { .. } => 2.5e-3,
                    QuerySpec3d::CapsuleSweep { .. } => 2.0e-2,
                };
                match (*bh, *rh) {
                    (None, None) => {}
                    (Some(tb), Some(tr)) => {
                        let err = (tb - tr).abs();
                        query_max_t_err_m = max_f32(query_max_t_err_m, err);
                        if !err.is_finite() || err > tol {
                            query_mismatches += 1;
                            if reasons.len() < 4 {
                                reasons.push(format!(
                                    "query[{i}] t divergence: baryx={tb:.5} ref={tr:.5} err={err:.5} > tol={tol:.5}"
                                ));
                            }
                        }
                    }
                    (bh, rh) => {
                        query_mismatches += 1;
                        if reasons.len() < 4 {
                            reasons.push(format!(
                                "query[{i}] hit/miss mismatch: baryx={bh:?} ref={rh:?}"
                            ));
                        }
                    }
                }
            }
        }
        Category::DropBounce => {
            let pen_limit = min_f32(max_f32(r_pen + 0.05, 0.06), 0.15);
            if b_pen > pen_limit {
                reasons.push(format!(
                    "3d drop_bounce penetration {b_pen:.4}m > limit {pen_limit:.4}m (ref={r_pen:.4}m)"
                ));
            }
            // Total initial mechanical energy relative to floor y = 0.
            let g = scene.gravity[1].abs();
            let mut init_e = 0.0f32;
            let mut max_rest = 0.0f32;
            for spec in &scene.bodies {
                if !spec.is_static {
                    init_e += body_ke_3d(spec, spec.linvel, spec.angvel)
                        + spec.mass * g * max_f32(spec.pos[1], 0.0);
                    max_rest = max_f32(max_rest, spec.restitution);
                }
            }
            let ke_ceiling = max_f32(init_e * 1.20, reference.max_ke * 1.30) + 15.0;
            if b_ke > ke_ceiling || baryx.max_ke > ke_ceiling * 1.25 {
                reasons.push(format!(
                    "3d drop_bounce energy passivity exceeded: final_ke={b_ke:.2} peak_ke={:.2} ceiling={ke_ceiling:.2} (init_e={init_e:.2}, ref_ke={r_ke:.2})",
                    baryx.max_ke
                ));
            }
            let com_y_err = (b_com[1] - r_com[1]).abs();
            let com_y_limit = 0.9 + 1.5 * max_rest;
            if com_y_err > com_y_limit {
                reasons.push(format!(
                    "3d drop_bounce final COM Y divergence: baryx={:.3} ref={:.3} diff={com_y_err:.3} > {com_y_limit:.3}",
                    b_com[1], r_com[1]
                ));
            }
        }
        Category::RampFriction => {
            let pen_limit = max_f32(r_pen + 0.025, 0.03);
            if b_pen > pen_limit {
                reasons.push(format!(
                    "3d ramp penetration {b_pen:.4}m > limit {pen_limit:.4}m (ref={r_pen:.4}m)"
                ));
            }
            if let (Some(angle), Some(mu)) = (scene.ramp_angle_rad, scene.ramp_friction) {
                let (sa, ca) = sin_cos(angle);
                let tx = ca;
                let ty = -sa;
                // Compare slider (first dynamic body) down-slope travel.
                if let Some((idx, spec)) =
                    scene.bodies.iter().enumerate().find(|(_, b)| !b.is_static)
                {
                    let sb = (baryx.bodies[idx].pos[0] - spec.pos[0]) * tx
                        + (baryx.bodies[idx].pos[1] - spec.pos[1]) * ty;
                    let sr = (reference.bodies[idx].pos[0] - spec.pos[0]) * tx
                        + (reference.bodies[idx].pos[1] - spec.pos[1]) * ty;
                    let tan_theta = sa / ca;
                    if tan_theta < mu - 0.08 {
                        if sb.abs() > 0.35 || (sb - sr).abs() > 0.35 {
                            reasons.push(format!(
                                "3d ramp static stick diverged (theta={:.1}deg, mu={mu:.2}): baryx_s={sb:.3}m ref_s={sr:.3}m",
                                angle.to_degrees()
                            ));
                        }
                    } else if tan_theta > mu + 0.08 {
                        let allowed = 0.35 * max_f32(sr.abs(), 1.0) + 0.5;
                        if sb < 0.05 || (sb - sr).abs() > allowed {
                            reasons.push(format!(
                                "3d ramp sliding diverged (theta={:.1}deg, mu={mu:.2}): baryx_s={sb:.3}m ref_s={sr:.3}m (tol={allowed:.3}m)",
                                angle.to_degrees()
                            ));
                        }
                    } else if (sb - sr).abs() > 2.0 {
                        reasons.push(format!(
                            "3d ramp boundary diverged (theta={:.1}deg, mu={mu:.2}): baryx_s={sb:.3}m ref_s={sr:.3}m",
                            angle.to_degrees()
                        ));
                    }
                }
            }
        }
        Category::StackSleep => {
            let pen_limit = max_f32(r_pen + 0.025, 0.03);
            if b_pen > pen_limit {
                reasons.push(format!(
                    "3d stack penetration {b_pen:.4}m > limit {pen_limit:.4}m (ref={r_pen:.4}m)"
                ));
            }
            if com_delta_m > 0.30 || (b_com[1] - r_com[1]).abs() > 0.12 {
                reasons.push(format!(
                    "3d stack COM divergence: baryx={b_com:?} ref={r_com:?} delta={com_delta_m:.4}m"
                ));
            }
            if b_max_speed > 0.12 || b_awake > 0 {
                reasons.push(format!(
                    "3d stack failed sleep convergence: baryx_awake={b_awake} max_speed={b_max_speed:.4} (ref_awake={r_awake})"
                ));
            }
        }
    }

    ComparisonSummary {
        passed: reasons.is_empty(),
        reasons,
        baryx_max_pen_m: b_pen,
        ref_max_pen_m: r_pen,
        com_delta_m,
        baryx_final_ke: b_ke,
        ref_final_ke: r_ke,
        baryx_awake: b_awake,
        ref_awake: r_awake,
        query_mismatches,
        query_max_t_err_m,
    }
}

/// Compare Baryx 2D vs reference 2D engine output against physical envelopes.
pub fn compare_2d(
    scene: &Scene2d,
    baryx: &RunOutcome2d,
    reference: &RunOutcome2d,
) -> ComparisonSummary {
    let mut reasons = Vec::new();
    let (b_pen, b_com, b_ke, b_awake, b_max_speed) =
        check_finite_and_bounds_2d(scene, baryx, &baryx.engine, &mut reasons);
    let (r_pen, r_com, r_ke, r_awake, _r_max_speed) =
        check_finite_and_bounds_2d(scene, reference, &reference.engine, &mut reasons);

    let com_delta_m = ((b_com[0] - r_com[0]).powi(2) + (b_com[1] - r_com[1]).powi(2)).sqrt();

    let mut query_mismatches = 0usize;
    let mut query_max_t_err_m = 0.0f32;

    match scene.category {
        Category::SpatialQueries => {
            for (i, ((q, bh), rh)) in scene
                .queries
                .iter()
                .zip(&baryx.query_hits)
                .zip(&reference.query_hits)
                .enumerate()
            {
                let tol = match q {
                    QuerySpec2d::Raycast { .. } => 2.5e-3,
                    QuerySpec2d::CircleSweep { .. } => 1.5e-2,
                };
                match (*bh, *rh) {
                    (None, None) => {}
                    (Some(tb), Some(tr)) => {
                        let err = (tb - tr).abs();
                        query_max_t_err_m = max_f32(query_max_t_err_m, err);
                        if !err.is_finite() || err > tol {
                            query_mismatches += 1;
                            if reasons.len() < 4 {
                                reasons.push(format!(
                                    "query[{i}] t divergence: baryx={tb:.5} ref={tr:.5} err={err:.5} > tol={tol:.5}"
                                ));
                            }
                        }
                    }
                    (bh, rh) => {
                        query_mismatches += 1;
                        if reasons.len() < 4 {
                            reasons.push(format!(
                                "query[{i}] hit/miss mismatch: baryx={bh:?} ref={rh:?}"
                            ));
                        }
                    }
                }
            }
        }
        Category::DropBounce => {
            let pen_limit = min_f32(max_f32(r_pen + 0.05, 0.06), 0.15);
            if b_pen > pen_limit {
                reasons.push(format!(
                    "2d drop_bounce penetration {b_pen:.4}m > limit {pen_limit:.4}m (ref={r_pen:.4}m)"
                ));
            }
            let g = scene.gravity[1].abs();
            let mut init_e = 0.0f32;
            let mut max_rest = 0.0f32;
            for spec in &scene.bodies {
                if !spec.is_static {
                    init_e += body_ke_2d(spec, spec.linvel, spec.angvel)
                        + spec.mass * g * max_f32(spec.pos[1], 0.0);
                    max_rest = max_f32(max_rest, spec.restitution);
                }
            }
            let ke_ceiling = max_f32(init_e * 1.20, reference.max_ke * 1.30) + 15.0;
            if b_ke > ke_ceiling || baryx.max_ke > ke_ceiling * 1.25 {
                reasons.push(format!(
                    "2d drop_bounce energy passivity exceeded: final_ke={b_ke:.2} peak_ke={:.2} ceiling={ke_ceiling:.2}",
                    baryx.max_ke
                ));
            }
            let com_y_err = (b_com[1] - r_com[1]).abs();
            let com_y_limit = 0.9 + 1.5 * max_rest;
            if com_y_err > com_y_limit {
                reasons.push(format!(
                    "2d drop_bounce final COM Y divergence: baryx={:.3} ref={:.3} diff={com_y_err:.3} > {com_y_limit:.3}",
                    b_com[1], r_com[1]
                ));
            }
        }
        Category::RampFriction => {
            let pen_limit = max_f32(r_pen + 0.025, 0.03);
            if b_pen > pen_limit {
                reasons.push(format!(
                    "2d ramp penetration {b_pen:.4}m > limit {pen_limit:.4}m (ref={r_pen:.4}m)"
                ));
            }
            if let (Some(angle), Some(mu)) = (scene.ramp_angle_rad, scene.ramp_friction) {
                let (sa, ca) = sin_cos(angle);
                let tx = ca;
                let ty = -sa;
                let tan_theta = sa / ca;
                for (idx, spec) in scene.bodies.iter().enumerate() {
                    if spec.is_static {
                        continue;
                    }
                    let sb = (baryx.bodies[idx].pos[0] - spec.pos[0]) * tx
                        + (baryx.bodies[idx].pos[1] - spec.pos[1]) * ty;
                    let sr = (reference.bodies[idx].pos[0] - spec.pos[0]) * tx
                        + (reference.bodies[idx].pos[1] - spec.pos[1]) * ty;
                    if matches!(spec.shape, super::scene::ShapeSpec2d::Circle { .. }) {
                        // Rolling circle always descends down-slope.
                        let allowed = 0.35 * max_f32(sr.abs(), 1.0) + 0.5;
                        if sb < 0.05 || (sb - sr).abs() > allowed {
                            reasons.push(format!(
                                "2d ramp rolling circle diverged (theta={:.1}deg, mu={mu:.2}): baryx_s={sb:.3}m ref_s={sr:.3}m",
                                angle.to_degrees()
                            ));
                        }
                    } else if tan_theta < mu - 0.08 {
                        if sb.abs() > 0.35 || (sb - sr).abs() > 0.35 {
                            reasons.push(format!(
                                "2d ramp static stick diverged (theta={:.1}deg, mu={mu:.2}): baryx_s={sb:.3}m ref_s={sr:.3}m",
                                angle.to_degrees()
                            ));
                        }
                    } else if tan_theta > mu + 0.08 {
                        let allowed = 0.35 * max_f32(sr.abs(), 1.0) + 0.5;
                        if sb < 0.05 || (sb - sr).abs() > allowed {
                            reasons.push(format!(
                                "2d ramp sliding box diverged (theta={:.1}deg, mu={mu:.2}): baryx_s={sb:.3}m ref_s={sr:.3}m",
                                angle.to_degrees()
                            ));
                        }
                    } else if (sb - sr).abs() > 2.0 {
                        reasons.push(format!(
                            "2d ramp boundary diverged (theta={:.1}deg, mu={mu:.2}): baryx_s={sb:.3}m ref_s={sr:.3}m",
                            angle.to_degrees()
                        ));
                    }
                }
            }
        }
        Category::StackSleep => {
            let pen_limit = max_f32(r_pen + 0.025, 0.03);
            if b_pen > pen_limit {
                reasons.push(format!(
                    "2d stack penetration {b_pen:.4}m > limit {pen_limit:.4}m (ref={r_pen:.4}m)"
                ));
            }
            if com_delta_m > 0.30 || (b_com[1] - r_com[1]).abs() > 0.12 {
                reasons.push(format!(
                    "2d stack COM divergence: baryx={b_com:?} ref={r_com:?} delta={com_delta_m:.4}m"
                ));
            }
            if b_max_speed > 0.12 || b_awake > 0 {
                reasons.push(format!(
                    "2d stack failed sleep convergence: baryx_awake={b_awake} max_speed={b_max_speed:.4} (ref_awake={r_awake})"
                ));
            }
        }
    }

    ComparisonSummary {
        passed: reasons.is_empty(),
        reasons,
        baryx_max_pen_m: b_pen,
        ref_max_pen_m: r_pen,
        com_delta_m,
        baryx_final_ke: b_ke,
        ref_final_ke: r_ke,
        baryx_awake: b_awake,
        ref_awake: r_awake,
        query_mismatches,
        query_max_t_err_m,
    }
}

/// Generic Zeller `ddmin` delta-debugger over an index slice.
///
/// Returns the minimal subset of `items` for which `test(&subset)` returns `Some(reason)`.
fn ddmin<T: Clone>(
    items: Vec<T>,
    min_len: usize,
    mut test: impl FnMut(&[T]) -> Option<String>,
) -> (Vec<T>, Option<String>) {
    let mut current = items;
    let mut last_reason = test(&current);
    if last_reason.is_none() || current.len() <= min_len {
        return (current, last_reason);
    }

    let mut granularity = 2usize;
    while current.len() > min_len {
        let len = current.len();
        let chunk_size = len.div_ceil(granularity).max(1);
        let mut reduced = false;

        // 1. Try reducing to a single chunk.
        let mut start = 0;
        while start < len {
            let end = (start + chunk_size).min(len);
            if end - start >= min_len && end - start < len {
                let candidate = current[start..end].to_vec();
                if let Some(r) = test(&candidate) {
                    current = candidate;
                    last_reason = Some(r);
                    granularity = 2;
                    reduced = true;
                    break;
                }
            }
            start = end;
        }
        if reduced {
            continue;
        }

        // 2. Try removing one chunk (complement).
        let mut start = 0;
        while start < len {
            let end = (start + chunk_size).min(len);
            if len - (end - start) >= min_len && end > start {
                let mut candidate = Vec::with_capacity(len - (end - start));
                candidate.extend_from_slice(&current[..start]);
                candidate.extend_from_slice(&current[end..]);
                if let Some(r) = test(&candidate) {
                    current = candidate;
                    last_reason = Some(r);
                    granularity = (granularity - 1).max(2);
                    reduced = true;
                    break;
                }
            }
            start = end;
        }
        if !reduced {
            if granularity >= len {
                break;
            }
            granularity = (granularity * 2).min(len);
        }
    }

    (current, last_reason)
}

/// Automatically delta-shrink a failing 3D scene to the minimal body/query/tick repro.
pub fn shrink_scene_3d(
    original: &Scene3d,
    ref_engine: &str,
    mut fails: impl FnMut(&Scene3d) -> Option<String>,
) -> ShrunkRepro {
    let mut best = original.clone();
    let mut reason = fails(&best).unwrap_or_else(|| "divergence".into());

    if !best.queries.is_empty() {
        // 1. Shrink query list down to 1 failing query.
        let (min_queries, r) = ddmin(best.queries.clone(), 1, |subset| {
            let mut probe = best.clone();
            probe.queries = subset.to_vec();
            fails(&probe)
        });
        best.queries = min_queries;
        if let Some(r) = r {
            reason = r;
        }
        // 2. Shrink static body list down to minimal offending shape(s).
        let (min_bodies, r) = ddmin(best.bodies.clone(), 1, |subset| {
            let mut probe = best.clone();
            probe.bodies = subset.to_vec();
            fails(&probe)
        });
        best.bodies = min_bodies;
        if let Some(r) = r {
            reason = r;
        }
    } else {
        // 1. Binary search minimal tick horizon in 1..=best.ticks.
        if best.ticks > 1 {
            let mut lo = 1u32;
            let mut hi = best.ticks;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let mut probe = best.clone();
                probe.ticks = mid;
                if let Some(r) = fails(&probe) {
                    hi = mid;
                    reason = r;
                } else {
                    lo = mid + 1;
                }
            }
            best.ticks = hi;
        }
        // 2. Shrink dynamic bodies while preserving static environment.
        let statics: Vec<BodySpec3d> = best
            .bodies
            .iter()
            .filter(|b| b.is_static)
            .cloned()
            .collect();
        let dynamics: Vec<BodySpec3d> = best
            .bodies
            .iter()
            .filter(|b| !b.is_static)
            .cloned()
            .collect();
        let (min_dyn, r) = ddmin(dynamics, 1, |subset| {
            let mut probe = best.clone();
            probe.bodies = statics
                .iter()
                .cloned()
                .chain(subset.iter().cloned())
                .collect();
            fails(&probe)
        });
        best.bodies = statics.into_iter().chain(min_dyn).collect();
        if let Some(r) = r {
            reason = r;
        }
        // 3. Also try pruning redundant static bodies if > 1 static exists.
        if best.bodies.iter().filter(|b| b.is_static).count() > 1 {
            let (min_all, r) = ddmin(best.bodies.clone(), 1, |subset| {
                if !subset.iter().any(|b| !b.is_static) {
                    return None;
                }
                let mut probe = best.clone();
                probe.bodies = subset.to_vec();
                fails(&probe)
            });
            best.bodies = min_all;
            if let Some(r) = r {
                reason = r;
            }
        }
    }

    ShrunkRepro {
        dim: "3d",
        seed: original.seed,
        category: original.category.as_str(),
        ref_engine: ref_engine.to_string(),
        original_bodies: original.bodies.len(),
        shrunk_bodies: best.bodies.len(),
        original_queries: original.queries.len(),
        shrunk_queries: best.queries.len(),
        original_ticks: original.ticks,
        shrunk_ticks: best.ticks,
        reason,
        json: scene3d_to_json(&best),
        rust_snippet: scene3d_to_rust_snippet(&best),
    }
}

/// Automatically delta-shrink a failing 2D scene to the minimal body/query/tick repro.
pub fn shrink_scene_2d(
    original: &Scene2d,
    ref_engine: &str,
    mut fails: impl FnMut(&Scene2d) -> Option<String>,
) -> ShrunkRepro {
    let mut best = original.clone();
    let mut reason = fails(&best).unwrap_or_else(|| "divergence".into());

    if !best.queries.is_empty() {
        let (min_queries, r) = ddmin(best.queries.clone(), 1, |subset| {
            let mut probe = best.clone();
            probe.queries = subset.to_vec();
            fails(&probe)
        });
        best.queries = min_queries;
        if let Some(r) = r {
            reason = r;
        }
        let (min_bodies, r) = ddmin(best.bodies.clone(), 1, |subset| {
            let mut probe = best.clone();
            probe.bodies = subset.to_vec();
            fails(&probe)
        });
        best.bodies = min_bodies;
        if let Some(r) = r {
            reason = r;
        }
    } else {
        if best.ticks > 1 {
            let mut lo = 1u32;
            let mut hi = best.ticks;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let mut probe = best.clone();
                probe.ticks = mid;
                if let Some(r) = fails(&probe) {
                    hi = mid;
                    reason = r;
                } else {
                    lo = mid + 1;
                }
            }
            best.ticks = hi;
        }
        let statics: Vec<BodySpec2d> = best
            .bodies
            .iter()
            .filter(|b| b.is_static)
            .cloned()
            .collect();
        let dynamics: Vec<BodySpec2d> = best
            .bodies
            .iter()
            .filter(|b| !b.is_static)
            .cloned()
            .collect();
        let (min_dyn, r) = ddmin(dynamics, 1, |subset| {
            let mut probe = best.clone();
            probe.bodies = statics
                .iter()
                .cloned()
                .chain(subset.iter().cloned())
                .collect();
            fails(&probe)
        });
        best.bodies = statics.into_iter().chain(min_dyn).collect();
        if let Some(r) = r {
            reason = r;
        }
    }

    ShrunkRepro {
        dim: "2d",
        seed: original.seed,
        category: original.category.as_str(),
        ref_engine: ref_engine.to_string(),
        original_bodies: original.bodies.len(),
        shrunk_bodies: best.bodies.len(),
        original_queries: original.queries.len(),
        shrunk_queries: best.queries.len(),
        original_ticks: original.ticks,
        shrunk_ticks: best.ticks,
        reason,
        json: scene2d_to_json(&best),
        rust_snippet: scene2d_to_rust_snippet(&best),
    }
}
