//! Per-step 2D contact/joint batch preparation and warm-start staging.

use super::*;

// Parked islands may have missed arbitrarily many changes to the global step size.
pub(super) fn impulse_scale(h: f32, last_h: f32, fallback: f32) -> f32 {
    if fallback == 0.0 || last_h <= 0.0 {
        fallback
    } else {
        min_f32(h / last_h, 4.0)
    }
}

/// Prepared scalar state shared across substeps of one 2D solver tick (used by both
/// `step` and pull-model `begin_step`/`continue_step` for 0-bit parity).
#[derive(Copy, Clone, Debug)]
pub(crate) struct PreparedStep2d {
    pub step_index: u64,
    pub h: f32,
    pub inv_h: f32,
    pub gravity: Vec2,
    pub max_ang_speed_normal: f32,
    pub max_ang_speed_bullet: f32,
    pub simd_level: SimdLevel,
    pub substeps: u32,
    pub warm_scale: f32,
    pub bounce: [bool; GRAPH_COLOR_COUNT - 1],
    pub post_warm_digest: [u8; 32],
}

impl Default for PreparedStep2d {
    fn default() -> Self {
        Self {
            step_index: 0,
            h: 0.0,
            inv_h: 0.0,
            gravity: Vec2::ZERO,
            max_ang_speed_normal: 0.0,
            max_ang_speed_bullet: 0.0,
            simd_level: SimdLevel::Scalar4,
            substeps: 0,
            warm_scale: 1.0,
            bounce: [false; GRAPH_COLOR_COUNT - 1],
            post_warm_digest: [0u8; 32],
        }
    }
}

/// Prepares SIMD contact batches, overflow contacts, joints, and custom constraints
/// once at the start of a tick.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_2d_step(
    step_index: u64,
    dt: f32,
    prev_substep_h: f32,
    gravity: Vec2,
    config: &SolverConfig,
    bodies: &mut [BodyData2d],
    shapes: &[ShapeRecord2d],
    contacts: &[ContactRecord2d],
    joints: &[JointRecord2d],
    graph: &ConstraintGraph,
    scratch: &mut ScratchSolver2d,
    pairs_by_color: &mut ColorPairs,
    scheduler: &dyn TaskScheduler,
) -> Result<PreparedStep2d, PhysicsError> {
    let substeps = config.substeps + config.extra_substeps;
    let h = dt / (substeps as f32);
    let inv_h = 1.0 / h;
    let inv_dt = 1.0 / dt;
    let max_ang_speed_normal = MAX_ANGULAR_ROTATION_PER_STEP_2D * inv_dt;
    let max_ang_speed_bullet = MAX_BULLET_ROTATION_PER_STEP_2D * inv_dt;
    let simd_level = SimdLevel::resolve(config.simd_mode);

    let dyn_softness = Softness::from_hertz_zeta_with_cap(
        config.contact_hertz,
        config.contact_damping_ratio,
        h,
        0.125,
    );
    let static_softness = Softness::from_hertz_zeta_with_cap(
        config.contact_hertz * config.static_hertz_multiplier,
        config.contact_damping_ratio,
        h,
        0.25,
    );
    let warm_scale = if !config.enable_warm_starting {
        0.0
    } else if prev_substep_h > 0.0 {
        min_f32(h / prev_substep_h, 4.0)
    } else {
        1.0
    };

    let mut bounce = [false; GRAPH_COLOR_COUNT - 1];
    // 1. Prepare SIMD contact batches for colors `0..31` and scalar overflow color `31`.
    for c in 0..(GRAPH_COLOR_COUNT - 1) {
        pairs_by_color.contacts[c].clear();
        let c_indices = &graph.color(c).contacts;
        let batches = &mut scratch.batches_by_color[c];
        batches.resize_with(c_indices.len().div_ceil(WIDE), SimdContactBatch2d::default);
        for (b, batch) in batches.iter_mut().enumerate() {
            let mut pair = ([STATIC_DUMMY_ENCODED; WIDE], [STATIC_DUMMY_ENCODED; WIDE]);
            let start = b * WIDE;
            let count = (c_indices.len() - start).min(WIDE);
            // Only shrinking tails expose previously live lanes as padding.
            if count < batch.lane_count as usize {
                *batch = SimdContactBatch2d::default();
            }
            batch.needs_rolling = false;
            batch.lane_count = count as u8;
            for lane in 0..count {
                let ci = c_indices[start + lane];
                let contact = &contacts[ci as usize];
                let warm_scale = impulse_scale(h, contact.last_h, warm_scale);
                let ba_idx = contact.body_a.index as usize;
                let bb_idx = contact.body_b.index as usize;
                let enc_a = scratch.body_to_encoded[ba_idx];
                let enc_b = scratch.body_to_encoded[bb_idx];
                pair.0[lane] = enc_a;
                pair.1[lane] = enc_b;
                batch.contact_indices[lane] = ci;

                let ba = &bodies[ba_idx];
                let bb = &bodies[bb_idx];
                let mut soft = if !is_dynamic_state(enc_a) || !is_dynamic_state(enc_b) {
                    static_softness
                } else {
                    dyn_softness
                };

                let n = contact.manifold.normal;
                let t = Vec2::new(n.y, -n.x);
                batch.normal_x[lane] = n.x;
                batch.normal_y[lane] = n.y;
                batch.inv_mass_ax[lane] = ba.mobility().x;
                batch.inv_mass_ay[lane] = ba.mobility().y;
                batch.inv_i_a[lane] = ba.inv_inertia;
                batch.inv_mass_bx[lane] = bb.mobility().x;
                batch.inv_mass_by[lane] = bb.mobility().y;
                batch.inv_i_b[lane] = bb.inv_inertia;
                batch.friction[lane] = contact.friction;
                batch.restitution[lane] = contact.restitution;
                bounce[c] |= contact.restitution > 0.;
                batch.rolling_resistance[lane] = contact.rolling_resistance;
                let old_roll = warm_scale * contact.manifold.rolling_impulse;
                batch.rolling_impulse[lane] = old_roll;
                let rolling = contact.rolling_resistance != 0.0 || old_roll != 0.0;
                batch.needs_rolling |= rolling;
                let k_roll = ba.inv_inertia + bb.inv_inertia;
                batch.rolling_mass[lane] = if rolling && k_roll > 0.0 {
                    1.0 / k_roll
                } else {
                    0.0
                };
                batch.tangent_speed[lane] = contact.tangent_speed;
                batch.bias_rate[lane] = soft.bias_rate;
                let mut an = [0.; 2];
                let mut bn = [0.; 2];

                let sa = read_scalar_state(enc_a, &scratch.awake_states, &scratch.readonly_states);
                let sb = read_scalar_state(enc_b, &scratch.awake_states, &scratch.readonly_states);

                let mass_sum = ba.inverse_mass_along(n) + bb.inverse_mass_along(n);
                let tangent_sum = ba.inverse_mass_along(t) + bb.inverse_mass_along(t);
                let rad_a = shape_skin_radius(&shapes[contact.shape_a.index as usize].shape);
                let rad_b = shape_skin_radius(&shapes[contact.shape_b.index as usize].shape);
                for p_idx in 0..(contact.manifold.point_count as usize).min(2) {
                    let mp = &contact.manifold.points[p_idx];
                    let r_a = ba.transform.q.rotate(mp.local_anchor_a - ba.local_center);
                    let r_b = bb.transform.q.rotate(mp.local_anchor_b - bb.local_center);
                    let sep_r_a = r_a - n * rad_a;
                    let sep_r_b = r_b + n * rad_b;
                    let pt = &mut batch.points[p_idx];
                    pt.r_ax[lane] = r_a.x;
                    pt.r_ay[lane] = r_a.y;
                    pt.r_bx[lane] = r_b.x;
                    pt.r_by[lane] = r_b.y;
                    pt.sep_r_ax[lane] = sep_r_a.x;
                    pt.sep_r_ay[lane] = sep_r_a.y;
                    pt.sep_r_bx[lane] = sep_r_b.x;
                    pt.sep_r_by[lane] = sep_r_b.y;
                    pt.base_sep[lane] = mp.separation - (sep_r_b - sep_r_a).dot(n);
                    pt.compression[lane] = 0.;
                    pt.separation[lane] =
                        pt.base_sep[lane] + (Vec2::ZERO + (sep_r_b - sep_r_a)).dot(n);
                    let rn_a = r_a.perp_dot(n);
                    let rn_b = r_b.perp_dot(n);
                    an[p_idx] = rn_a;
                    bn[p_idx] = rn_b;
                    let kn =
                        mass_sum + (ba.inv_inertia * rn_a * rn_a) + (bb.inv_inertia * rn_b * rn_b);
                    pt.normal_mass[lane] = if kn > 0.0 { 1.0 / kn } else { 0.0 };

                    let rt_a = r_a.perp_dot(t);
                    let rt_b = r_b.perp_dot(t);
                    let kt = tangent_sum
                        + (ba.inv_inertia * rt_a * rt_a)
                        + (bb.inv_inertia * rt_b * rt_b);
                    pt.tangent_mass[lane] = if kt > 0.0 { 1.0 / kt } else { 0.0 };
                    pt.normal_impulse[lane] = warm_scale * mp.normal_impulse;
                    pt.tangent_impulse[lane] = warm_scale * mp.tangent_impulse;
                    pt.total_normal_impulse[lane] = 0.0;
                    pt.restitution_impulse[lane] = 0.0;

                    let vra = sa.lin_vel + Vec2::new(-sa.ang_vel * r_a.y, sa.ang_vel * r_a.x);
                    let vrb = sb.lin_vel + Vec2::new(-sb.ang_vel * r_b.y, sb.ang_vel * r_b.x);
                    pt.rel_vel[lane] = n.dot(vrb - vra);
                }
                if contact.manifold.point_count == 2 {
                    let block = NormalBlock::prepare(
                        [ba.inverse_mass_along(n), bb.inverse_mass_along(n)],
                        ba.inv_inertia,
                        bb.inv_inertia,
                        an,
                        bn,
                        &mut soft,
                    );
                    batch.k00[lane] = block.k00;
                    batch.k01[lane] = block.k01;
                    batch.k11[lane] = block.k11;
                    batch.inv_det[lane] = block.inv_det;
                } else {
                    batch.k00[lane] = 0.;
                    batch.k01[lane] = 0.;
                    batch.k11[lane] = 0.;
                    batch.inv_det[lane] = 0.;
                    let pt = &mut batch.points[1];
                    pt.r_ax[lane] = 0.;
                    pt.r_ay[lane] = 0.;
                    pt.r_bx[lane] = 0.;
                    pt.r_by[lane] = 0.;
                    pt.sep_r_ax[lane] = 0.;
                    pt.sep_r_ay[lane] = 0.;
                    pt.sep_r_bx[lane] = 0.;
                    pt.sep_r_by[lane] = 0.;
                    pt.base_sep[lane] = 0.;
                    pt.normal_mass[lane] = 0.;
                    pt.tangent_mass[lane] = 0.;
                    pt.normal_impulse[lane] = 0.;
                    pt.tangent_impulse[lane] = 0.;
                    pt.total_normal_impulse[lane] = 0.;
                    pt.restitution_impulse[lane] = 0.;
                    pt.separation[lane] = 0.;
                    pt.compression[lane] = 0.;
                    pt.rel_vel[lane] = 0.;
                }
                batch.mass_scale[lane] = soft.mass_scale;
                batch.impulse_scale[lane] = soft.impulse_scale;
            }
            pairs_by_color.contacts[c].push(pair);
        }
    }

    // Overflow color 31 contacts.
    scratch.overflow_contacts.clear();
    for &ci in &graph.color(OVERFLOW_COLOR_INDEX).contacts {
        let contact = &contacts[ci as usize];
        let warm_scale = impulse_scale(h, contact.last_h, warm_scale);
        let ba_idx = contact.body_a.index as usize;
        let bb_idx = contact.body_b.index as usize;
        let enc_a = scratch.body_to_encoded[ba_idx];
        let enc_b = scratch.body_to_encoded[bb_idx];
        let ba = &bodies[ba_idx];
        let bb = &bodies[bb_idx];
        let soft = if !is_dynamic_state(enc_a) || !is_dynamic_state(enc_b) {
            static_softness
        } else {
            dyn_softness
        };
        let n = contact.manifold.normal;
        let t = Vec2::new(n.y, -n.x);
        let k_roll = ba.inv_inertia + bb.inv_inertia;
        let sa = read_scalar_state(enc_a, &scratch.awake_states, &scratch.readonly_states);
        let sb = read_scalar_state(enc_b, &scratch.awake_states, &scratch.readonly_states);

        let mut oc = OverflowContact2d {
            block: NormalBlock::default(),
            contact_index: ci,
            encoded_a: enc_a,
            encoded_b: enc_b,
            normal: n,
            inv_mass_a: ba.mobility(),
            inv_i_a: ba.inv_inertia,
            inv_mass_b: bb.mobility(),
            inv_i_b: bb.inv_inertia,
            friction: contact.friction,
            restitution: contact.restitution,
            replay: false,
            rolling_resistance: contact.rolling_resistance,
            rolling_mass: if k_roll > 0.0 { 1.0 / k_roll } else { 0.0 },
            rolling_impulse: warm_scale * contact.manifold.rolling_impulse,
            tangent_speed: contact.tangent_speed,
            softness: soft,
            point_count: contact.manifold.point_count.min(2),
            r_a: [Vec2::ZERO; 2],
            r_b: [Vec2::ZERO; 2],
            sep_r_a: [Vec2::ZERO; 2],
            sep_r_b: [Vec2::ZERO; 2],
            base_sep: [0.0; 2],
            separation: [0.; 2],
            compression: [0.; 2],
            normal_mass: [0.0; 2],
            tangent_mass: [0.0; 2],
            normal_impulse: [0.0; 2],
            tangent_impulse: [0.0; 2],
            total_normal_impulse: [0.0; 2],
            restitution_impulse: [0.0; 2],
            rel_vel: [0.0; 2],
        };
        let rad_a = shape_skin_radius(&shapes[contact.shape_a.index as usize].shape);
        let rad_b = shape_skin_radius(&shapes[contact.shape_b.index as usize].shape);
        for p_idx in 0..(oc.point_count as usize) {
            let mp = &contact.manifold.points[p_idx];
            let r_a = ba.transform.q.rotate(mp.local_anchor_a - ba.local_center);
            let r_b = bb.transform.q.rotate(mp.local_anchor_b - bb.local_center);
            let sep_r_a = r_a - n * rad_a;
            let sep_r_b = r_b + n * rad_b;
            oc.r_a[p_idx] = r_a;
            oc.r_b[p_idx] = r_b;
            oc.sep_r_a[p_idx] = sep_r_a;
            oc.sep_r_b[p_idx] = sep_r_b;
            oc.separation[p_idx] = mp.separation;
            oc.base_sep[p_idx] = mp.separation - (sep_r_b - sep_r_a).dot(n);
            let rn_a = r_a.perp_dot(n);
            let rn_b = r_b.perp_dot(n);
            let kn = (ba.inverse_mass_along(n) + bb.inverse_mass_along(n))
                + (ba.inv_inertia * rn_a * rn_a)
                + (bb.inv_inertia * rn_b * rn_b);
            oc.normal_mass[p_idx] = if kn > 0.0 { 1.0 / kn } else { 0.0 };
            let rt_a = r_a.perp_dot(t);
            let rt_b = r_b.perp_dot(t);
            let kt = (ba.inverse_mass_along(t) + bb.inverse_mass_along(t))
                + (ba.inv_inertia * rt_a * rt_a)
                + (bb.inv_inertia * rt_b * rt_b);
            oc.tangent_mass[p_idx] = if kt > 0.0 { 1.0 / kt } else { 0.0 };
            oc.normal_impulse[p_idx] = warm_scale * mp.normal_impulse;
            oc.tangent_impulse[p_idx] = warm_scale * mp.tangent_impulse;
            let vra = sa.lin_vel + Vec2::new(-sa.ang_vel * r_a.y, sa.ang_vel * r_a.x);
            let vrb = sb.lin_vel + Vec2::new(-sb.ang_vel * r_b.y, sb.ang_vel * r_b.x);
            oc.rel_vel[p_idx] = n.dot(vrb - vra);
        }
        if oc.point_count == 2 {
            oc.block = NormalBlock::prepare(
                [ba.inverse_mass_along(n), bb.inverse_mass_along(n)],
                oc.inv_i_a,
                oc.inv_i_b,
                oc.r_a.map(|r| r.perp_dot(n)),
                oc.r_b.map(|r| r.perp_dot(n)),
                &mut oc.softness,
            );
        }
        scratch.overflow_contacts.push(oc);
    }

    let stage = JointStage {
        scheduler,
        cutoff: config.min_parallel_color_constraints,
        simd: simd_level,
        h,
        warm_scale,
    };
    stage.prepare_data(
        graph,
        &mut pairs_by_color.pin_pairs,
        &mut pairs_by_color.joints,
        scratch,
        bodies,
        joints,
    )?;

    scratch.awake_travel.clear();
    scratch.awake_travel.resize(scratch.awake_states.len(), 0.);
    scratch.readonly_travel.clear();
    scratch
        .readonly_travel
        .resize(scratch.readonly_states.len(), 0.);

    Ok(PreparedStep2d {
        step_index,
        h,
        inv_h,
        gravity,
        max_ang_speed_normal,
        max_ang_speed_bullet,
        simd_level,
        substeps,
        warm_scale,
        bounce,
        post_warm_digest: [0u8; 32],
    })
}
