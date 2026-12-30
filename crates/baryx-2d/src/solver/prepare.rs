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
    pub bounce: bool,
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
            bounce: false,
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
    bodies: &mut crate::world::BodyStore<impl crate::WorldPos2>,
    shapes: &[ShapeRecord2d],
    contacts: &[ContactRecord2d],
    joints: &[JointRecord2d],
    graph: &ConstraintGraph,
    scratch: &mut ScratchSolver2d,
    pairs_by_color: &mut ColorPairs,
    scheduler: &dyn TaskScheduler,
    session: Option<&mut SolverGang<'_>>,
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

    // Packing and disjoint verification depend only on the ordered endpoints.
    // Mass, anchors, material and warm starts are refreshed every tick.
    let plan = &mut scratch.plan;
    if !scratch.reuse_joint_graph
        || !pairs_by_color
            .contacts
            .is_valid_for(scratch.awake_states.len(), scratch.readonly_states.len())
    {
        plan.reverse.clear();
        plan.reverse.resize(contacts.len(), usize::MAX);
        let ranges = &mut pairs_by_color.ranges;
        ranges.clear();
        let batches = &mut scratch.batches;
        pairs_by_color.contacts.rebuild(|pairs| {
            pairs.clear();
            for (c, (stage, bucket)) in graph.ordered_color_stages().enumerate() {
                let spill = matches!(
                    stage,
                    ColorStage::DynamicOverflow | ColorStage::StaticOverflow
                );
                let width = if spill { 1 } else { WIDE };
                let first = pairs.len();
                plan.proof_start[c] = ranges.len();
                plan.static_a[c] = true;
                plan.static_b[c] = true;
                for group in bucket.contacts.chunks(width) {
                    let index = pairs.len();
                    if index == batches.len() {
                        batches.push(SimdContactBatch2d::default());
                    }
                    let batch = &mut batches[index];
                    if group.len() < batch.lane_count as usize {
                        *batch = SimdContactBatch2d::default();
                    }
                    batch.lane_count = group.len() as u8;
                    let mut pair = ([STATIC_DUMMY_ENCODED; WIDE], [STATIC_DUMMY_ENCODED; WIDE]);
                    for (lane, &ci) in group.iter().enumerate() {
                        let contact = &contacts[ci as usize];
                        pair.0[lane] = scratch.body_to_encoded[contact.body_a.index as usize];
                        pair.1[lane] = scratch.body_to_encoded[contact.body_b.index as usize];
                        plan.static_a[c] &= pair.0[lane] == STATIC_DUMMY_ENCODED;
                        plan.static_b[c] &= pair.1[lane] == STATIC_DUMMY_ENCODED;
                        batch.contact_indices[lane] = ci;
                        plan.reverse[ci as usize] = index * WIDE + lane;
                    }
                    pairs.push(pair);
                    if spill {
                        ranges.push((index, index + 1, true));
                    }
                }
                plan.spans[c] = first..pairs.len();
                if !spill && first < pairs.len() {
                    ranges.push((first, pairs.len(), true));
                }
            }
            batches.truncate(pairs.len());
            Ok(())
        })?;
        pairs_by_color.contacts.verify_stages(
            scratch.awake_states.len(),
            scratch.readonly_states.len(),
            ranges,
            &mut scratch.verifier,
        )?;
    }
    use core::sync::atomic::{AtomicBool, Ordering};
    let bounce = AtomicBool::new(false);
    let indices = pairs_by_color.contacts.indices();
    let grain = if contacts.len() < config.min_parallel_color_constraints.max(256) {
        scratch.batches.len().max(1)
    } else {
        8
    };
    scratch.invariants.clear();
    if !scratch.batches.is_empty() {
        scratch.invariants.extend(
            scratch
                .dynamic_awake_bodies
                .iter()
                .map(|&i| BodyInfo::new(&bodies[i as usize])),
        );
    }
    let info = |enc, index: usize| {
        if is_dynamic_state(enc) {
            scratch.invariants[decode_state_index(enc)]
        } else {
            BodyInfo::new(&bodies[index])
        }
    };
    let stage_contacts = |base: usize, batches: &mut [SimdContactBatch2d]| {
        let mut local_bounce = false;
        for (batch, pair) in batches.iter_mut().zip(&indices[base..]) {
            batch.needs_rolling = false;
            let wide = batch.lane_count as usize == WIDE
                && batch
                    .contact_indices
                    .iter()
                    .all(|&i| contacts[i as usize].manifold.point_count == 2);
            for lane in 0..batch.lane_count as usize {
                let contact = &contacts[batch.contact_indices[lane] as usize];
                let warm_scale = impulse_scale(h, contact.last_h, warm_scale);
                let ba_idx = contact.body_a.index as usize;
                let bb_idx = contact.body_b.index as usize;
                let enc_a = pair.0[lane];
                let enc_b = pair.1[lane];
                let ba = info(enc_a, ba_idx);
                let bb = info(enc_b, bb_idx);
                let mut soft = if !is_dynamic_state(enc_a) || !is_dynamic_state(enc_b) {
                    static_softness
                } else {
                    dyn_softness
                };

                let n = contact.manifold.normal;
                let t = Vec2::new(n.y, -n.x);
                batch.normal_x[lane] = n.x;
                batch.normal_y[lane] = n.y;
                batch.inv_mass_ax[lane] = ba.mobility.x;
                batch.inv_mass_ay[lane] = ba.mobility.y;
                batch.inv_i_a[lane] = ba.inv_inertia;
                batch.inv_mass_bx[lane] = bb.mobility.x;
                batch.inv_mass_by[lane] = bb.mobility.y;
                batch.inv_i_b[lane] = bb.inv_inertia;
                batch.friction[lane] = contact.friction;
                batch.restitution[lane] = contact.restitution;
                local_bounce |= contact.restitution > 0.;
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
                    let r_a = ba.q.rotate(mp.local_anchor_a - ba.local_center);
                    let r_b = bb.q.rotate(mp.local_anchor_b - bb.local_center);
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
                    // Keep the measured gap independent of the magnitude of either arm.
                    pt.base_sep[lane] = mp.separation;
                    pt.compression[lane] = 0.;
                    pt.separation[lane] = mp.separation;
                    if !wide {
                        let rn_a = r_a.perp_dot(n);
                        let rn_b = r_b.perp_dot(n);
                        an[p_idx] = rn_a;
                        bn[p_idx] = rn_b;
                        let kn = mass_sum
                            + (ba.inv_inertia * rn_a * rn_a)
                            + (bb.inv_inertia * rn_b * rn_b);
                        pt.normal_mass[lane] = if kn > 0.0 { 1.0 / kn } else { 0.0 };

                        let rt_a = r_a.perp_dot(t);
                        let rt_b = r_b.perp_dot(t);
                        let kt = tangent_sum
                            + (ba.inv_inertia * rt_a * rt_a)
                            + (bb.inv_inertia * rt_b * rt_b);
                        pt.tangent_mass[lane] = if kt > 0.0 { 1.0 / kt } else { 0.0 };
                    }
                    pt.normal_impulse[lane] = warm_scale * mp.normal_impulse;
                    pt.tangent_impulse[lane] = warm_scale * mp.tangent_impulse;
                    pt.total_normal_impulse[lane] = 0.0;
                    pt.restitution_impulse[lane] = 0.0;

                    let vra = sa.lin_vel + Vec2::new(-sa.ang_vel * r_a.y, sa.ang_vel * r_a.x);
                    let vrb = sb.lin_vel + Vec2::new(-sb.ang_vel * r_b.y, sb.ang_vel * r_b.x);
                    pt.rel_vel[lane] = n.dot(vrb - vra);
                }
                if wide {
                    batch.mass_scale[lane] = soft.mass_scale;
                    batch.impulse_scale[lane] = soft.impulse_scale;
                    continue;
                }
                if contact.manifold.point_count == 2 {
                    let block = NormalBlock::prepare(
                        [ba.inverse_mass_along(n), bb.inverse_mass_along(n)],
                        ba.inv_inertia,
                        bb.inv_inertia,
                        an,
                        bn,
                        h,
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
            if wide {
                dispatch_simd(simd_level, MassKernel(batch, h));
            }
            // Prove the common path once for all passes. The determinant
            // guard remains mandatory even on a full two-point manifold.
            batch.simple_block = wide
                && !batch.needs_rolling
                && batch.restitution.iter().all(|&r| r == 0.)
                && batch.inv_det.iter().all(|&d| d > 0.);
        }
        if local_bounce {
            bounce.store(true, Ordering::Relaxed);
        }
    };
    if let Some(gang) = session {
        gang.for_each_dense(&mut scratch.batches, grain, stage_contacts)?;
    } else {
        baryx_core::disjoint::for_each_dense_chunk(
            &mut scratch.batches,
            grain,
            baryx_core::scheduler::TaskKind::SolverGang,
            scheduler,
            stage_contacts,
        )?;
    }
    let bounce = bounce.into_inner();
    let stage = JointStage {
        scheduler,
        cutoff: config.min_parallel_color_constraints,
        simd: simd_level,
        h,
        warm_scale,
    };
    stage.prepare_data(graph, &mut pairs_by_color.joints, scratch, bodies, joints)?;

    scratch.awake_travel.clear();
    scratch.awake_travel.resize(scratch.awake_states.len(), 0.);
    scratch.readonly_travel.clear();
    scratch
        .readonly_travel
        .resize(scratch.readonly_states.len(), 0.);

    scratch.plan_ready = true;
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

#[derive(Clone, Copy, Debug)]
pub(super) struct BodyInfo {
    q: Rot2,
    local_center: Vec2,
    mobility: Vec2,
    inv_inertia: f32,
    pub(super) limits: (f32, f32),
}
impl BodyInfo {
    fn new(b: &BodyData2d) -> Self {
        Self {
            q: b.transform.q,
            local_center: b.local_center,
            mobility: b.mobility(),
            inv_inertia: b.inv_inertia,
            limits: b.velocity_limits,
        }
    }
    fn inverse_mass_along(self, n: Vec2) -> f32 {
        crate::body::projected_mass(self.mobility, n)
    }
}
pub(super) struct MassKernel<'a>(pub(super) &'a mut SimdContactBatch2d, pub(super) f32);
impl SimdDispatch for MassKernel<'_> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        let batch = self.0;
        let c_h = s.splat_f32(Softness::PASSIVE_MIN_INV_HW2 * self.1);
        let zero = s.splat_f32(0.);
        let one = s.splat_f32(1.);
        let eps = s.splat_f32(1.0e-20);
        for off in (0..WIDE).step_by(S::LANES) {
            let load = |a: &[f32; WIDE]| s.load_f32s(&a[off..]);
            let nx = load(&batch.normal_x);
            let ny = load(&batch.normal_y);
            let tx = ny;
            let ty = s.neg(nx);
            let projected = |x, y, dx, dy| {
                s.select(
                    s.cmp_eq(x, y),
                    x,
                    s.add(s.mul(s.mul(x, dx), dx), s.mul(s.mul(y, dy), dy)),
                )
            };
            let ax = load(&batch.inv_mass_ax);
            let ay = load(&batch.inv_mass_ay);
            let bx = load(&batch.inv_mass_bx);
            let by = load(&batch.inv_mass_by);
            let ma = projected(ax, ay, nx, ny);
            let mb = projected(bx, by, nx, ny);
            let mn = s.add(ma, mb);
            let mt = s.add(projected(ax, ay, tx, ty), projected(bx, by, tx, ty));
            let ia = load(&batch.inv_i_a);
            let ib = load(&batch.inv_i_b);
            let mut an = [zero; 2];
            let mut bn = an;
            for (i, p) in batch.points.iter_mut().enumerate() {
                let cross = |x, y, dx, dy| s.sub(s.mul(x, dy), s.mul(y, dx));
                let x = load(&p.r_ax);
                let y = load(&p.r_ay);
                let u = load(&p.r_bx);
                let v = load(&p.r_by);
                an[i] = cross(x, y, nx, ny);
                bn[i] = cross(u, v, nx, ny);
                // Scalar point masses multiply left to right. The block below
                // multiplies the two arms first, as in NormalBlock::prepare.
                let mass = |m, a, b| {
                    let k = s.add(s.add(m, s.mul(s.mul(ia, a), a)), s.mul(s.mul(ib, b), b));
                    s.select(s.cmp_gt(k, zero), s.div(one, k), zero)
                };
                s.store_f32s(mass(mn, an[i], bn[i]), &mut p.normal_mass[off..]);
                s.store_f32s(
                    mass(mt, cross(x, y, tx, ty), cross(u, v, tx, ty)),
                    &mut p.tangent_mass[off..],
                );
            }
            let k = |i: usize, j: usize| {
                s.add(
                    s.add(mn, s.mul(ia, s.mul(an[i], an[j]))),
                    s.mul(ib, s.mul(bn[i], bn[j])),
                )
            };
            let (k00, k01, k11) = (k(0, 0), k(0, 1), k(1, 1));
            let product = s.mul(k00, k11);
            let det = s.sub(product, s.mul(k01, k01));
            let valid = s.mask_and(
                s.cmp_gt(det, s.mul(s.splat_f32(1e-3), product)),
                s.mask_and(s.cmp_gt(k00, zero), s.cmp_gt(k11, zero)),
            );
            let half = s.splat_f32(0.5);
            let eighth = s.splat_f32(0.125);
            let unequal = s.mask_and(
                s.mask_not(s.cmp_eq(ma, mb)),
                s.mask_and(s.cmp_gt(ma, zero), s.cmp_gt(mb, zero)),
            );
            let ratio = s.mul(s.mul(s.splat_f32(2.), s.div(ma, mn)), s.div(mb, mn));
            let target = s.select(unequal, s.min(half, s.max(eighth, ratio)), half);
            let br = load(&batch.bias_rate);
            let ms = load(&batch.mass_scale);
            let is = load(&batch.impulse_scale);
            let has_soft = s.mask_and(
                s.cmp_gt(ms, zero),
                s.mask_and(s.cmp_gt(is, zero), s.cmp_gt(br, zero)),
            );
            let safe_is = s.select(has_soft, is, one);
            let floor = s.div(s.mul(c_h, s.mul(br, ms)), safe_is);
            let compliance = s.max(target, floor);
            let denom = s.add(ms, s.mul(compliance, is));
            let cand_apply = s.mask_and(
                valid,
                s.mask_and(
                    has_soft,
                    s.mask_and(
                        s.cmp_lt(floor, one),
                        s.mask_and(s.cmp_lt(compliance, one), s.cmp_gt(denom, eps)),
                    ),
                ),
            );
            let safe_denom = s.select(cand_apply, denom, one);
            let scale = s.div(one, safe_denom);
            let new_ms = s.flush_subnormal(s.mul(ms, scale));
            let new_is = s.flush_subnormal(s.mul(is, s.mul(compliance, scale)));
            let apply = s.mask_and(cand_apply, s.cmp_gt(new_is, zero));
            s.store_f32s(s.select(apply, new_ms, ms), &mut batch.mass_scale[off..]);
            s.store_f32s(s.select(apply, new_is, is), &mut batch.impulse_scale[off..]);
            s.store_f32s(k00, &mut batch.k00[off..]);
            s.store_f32s(k01, &mut batch.k01[off..]);
            s.store_f32s(k11, &mut batch.k11[off..]);
            s.store_f32s(
                s.select(valid, s.div(one, det), zero),
                &mut batch.inv_det[off..],
            );
        }
    }
}
