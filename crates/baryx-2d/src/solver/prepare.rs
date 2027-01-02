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

// Only real colors have disjoint writable endpoints. Keep the serial spill in
// graph order and keep each point class stable, including its short tail.
fn pack_color(
    indices: &[u32],
    contacts: &[ContactRecord2d],
    spill: bool,
    mut emit: impl FnMut(&[u32]),
) {
    if spill {
        for id in indices {
            emit(core::slice::from_ref(id));
        }
        return;
    }
    let mut lanes = [[0; WIDE]; 2];
    let mut used = [0; 2];
    for &id in indices {
        let class = usize::from(contacts[id as usize].manifold.point_count == 1);
        lanes[class][used[class]] = id;
        used[class] += 1;
        if used[class] == WIDE {
            emit(&lanes[class]);
            used[class] = 0;
        }
    }
    for (group, n) in lanes.iter().zip(used) {
        if n != 0 {
            emit(&group[..n]);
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
    has_custom: bool,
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

    // Reuse the verified color table whenever every existing batch remains homogeneous
    // (all 1-pt or all 2-pt), flipping `batch.single` in place without re-verifying.
    let plan = &mut scratch.plan;
    let can_reuse_batches = scratch.reuse_joint_graph
        && pairs_by_color
            .contacts
            .is_valid_for(scratch.awake_states.len(), scratch.readonly_states.len())
        && scratch
            .batches
            .iter()
            .zip(&scratch.cold)
            .all(|(batch, cold)| {
                let n = batch.lane_count as usize;
                if n <= 1 {
                    return true;
                }
                let first = contacts[cold.indices[0] as usize].manifold.point_count == 1;
                cold.indices[1..n]
                    .iter()
                    .all(|&i| (contacts[i as usize].manifold.point_count == 1) == first)
            });
    if !can_reuse_batches {
        plan.stages.clear();
        plan.has_joints = false;
        plan.reverse.clear();
        plan.reverse.resize(contacts.len(), usize::MAX);
        let ranges = &mut pairs_by_color.ranges;
        ranges.clear();
        let batches = &mut scratch.batches;
        pairs_by_color.contacts.rebuild(|pairs| {
            pairs.clear();
            for (stage, bucket) in graph.ordered_color_stages() {
                let spill = matches!(
                    stage,
                    ColorStage::DynamicOverflow | ColorStage::StaticOverflow
                );
                if bucket.contacts.is_empty() && bucket.joints.is_empty() && !(spill && has_custom)
                {
                    continue;
                }
                plan.has_joints |= !bucket.joints.is_empty();
                let first = pairs.len();
                let proof_start = ranges.len();
                let mut static_a = true;
                let mut static_b = true;
                pack_color(&bucket.contacts, contacts, spill, |group| {
                    let index = pairs.len();
                    if index == batches.len() {
                        batches.push(SimdContactBatch2d::default());
                        scratch.cold.push(ColdContactBatch2d::default());
                        scratch.impacts.push(ImpactBatch::default());
                    }
                    let batch = &mut batches[index];
                    if group.len() < batch.lane_count as usize {
                        *batch = SimdContactBatch2d::default();
                        scratch.cold[index] = ColdContactBatch2d::default();
                        scratch.impacts[index] = ImpactBatch::default();
                    }
                    batch.index = index;
                    batch.single = contacts[group[0] as usize].manifold.point_count == 1;
                    scratch.impacts[index].index = index;
                    batch.lane_count = group.len() as u8;
                    batch.dynamic = group.len() == WIDE;
                    let mut pair = ([STATIC_DUMMY_ENCODED; WIDE], [STATIC_DUMMY_ENCODED; WIDE]);
                    for (lane, &ci) in group.iter().enumerate() {
                        let contact = &contacts[ci as usize];
                        pair.0[lane] = scratch.body_to_encoded[contact.body_a.index as usize];
                        pair.1[lane] = scratch.body_to_encoded[contact.body_b.index as usize];
                        static_a &= pair.0[lane] == STATIC_DUMMY_ENCODED;
                        static_b &= pair.1[lane] == STATIC_DUMMY_ENCODED;
                        batch.dynamic &=
                            is_dynamic_state(pair.0[lane]) && is_dynamic_state(pair.1[lane]);
                        scratch.cold[index].indices[lane] = ci;
                        plan.reverse[ci as usize] = index * WIDE + lane;
                    }
                    pairs.push(pair);
                    if spill {
                        ranges.push((index, index + 1, true));
                    }
                });
                plan.stages.push(ActiveStage {
                    color: stage,
                    contacts: bucket.contacts.len(),
                    joints: bucket.joints.len(),
                    start: first,
                    end: pairs.len(),
                    proof_start,
                    static_a,
                    static_b,
                });
                if !spill && first < pairs.len() {
                    ranges.push((first, pairs.len(), true));
                }
            }
            batches.truncate(pairs.len());
            scratch.cold.truncate(pairs.len());
            scratch.impacts.truncate(pairs.len());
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
    scratch.velocity.clear();
    scratch.velocity.reserve(scratch.dynamic_awake_bodies.len());
    if !scratch.batches.is_empty() {
        scratch
            .invariants
            .reserve(scratch.dynamic_awake_bodies.len());
    }
    let mut fast_static = false;
    let mut single_fixture_sources = scratch.need_sweep;
    for &id in &scratch.dynamic_awake_bodies {
        let b = &bodies[id as usize];
        if scratch.need_sweep {
            single_fixture_sources = single_fixture_sources
                && shapes
                    .get(b.first_shape as usize)
                    .is_none_or(|s| s.next_body_shape == u32::MAX);
        } else {
            fast_static = fast_static || (b.lin_vel * dt).length() > b.sweep_threshold;
        }
        scratch
            .velocity
            .push(integrate::VelocityStep::new(b, gravity, h));
        if !scratch.batches.is_empty() {
            scratch.invariants.push(BodyInfo::new(b));
        }
    }
    scratch.fast_static = Some(fast_static);
    scratch.single_fixture_sources = single_fixture_sources;
    let info = |enc, index: usize| {
        if is_dynamic_state(enc) {
            scratch.invariants[decode_state_index(enc)]
        } else {
            BodyInfo::new(&bodies[index])
        }
    };
    let stage_contacts = |base: usize,
                          batches: &mut [SimdContactBatch2d],
                          cold: &mut [ColdContactBatch2d],
                          impacts: &mut [ImpactBatch]| {
        let mut local_bounce = false;
        for (((batch, pair), cold), impact) in batches
            .iter_mut()
            .zip(&indices[base..])
            .zip(cold)
            .zip(impacts)
        {
            batch.shared_arms = false;
            batch.isotropic = true;
            batch.needs_rolling = false;
            let lane_count = batch.lane_count as usize;
            batch.single =
                lane_count > 0 && contacts[cold.indices[0] as usize].manifold.point_count == 1;
            let wide = lane_count == WIDE;
            let count = batch.point_count();
            // Full dynamic batches have no dummy or read-only gathers. Keep
            // their fixed-trip loop separate from scalar point and spill work.
            let mut inputs = [AnchorInputs::default(); 2];
            let mut stage_lane = |lane: usize,
                                  ba: BodyInfo,
                                  bb: BodyInfo,
                                  sa: BodyState2d,
                                  sb: BodyState2d,
                                  mut soft: Softness| {
                let contact = &contacts[cold.indices[lane] as usize];
                // Full batches, short lanes and graph spills all enter here.
                let scale = contact.mass_scale;
                let ba = ba.scaled(scale.inv_mass[0], scale.inv_inertia[0]);
                let bb = bb.scaled(scale.inv_mass[1], scale.inv_inertia[1]);
                // Hook scales are transient. Only identity-to-identity impulses are reusable.
                let warm_scale = if scale.permits_cached_impulses(contact.last_h) {
                    impulse_scale(h, contact.last_h, warm_scale)
                } else {
                    0.0
                };
                let n = contact.manifold.normal;
                batch.normal_x[lane] = n.x;
                batch.normal_y[lane] = n.y;
                batch.isotropic &= ba.mobility.x.to_bits() == ba.mobility.y.to_bits()
                    && bb.mobility.x.to_bits() == bb.mobility.y.to_bits();
                batch.inv_mass_ax[lane] = ba.mobility.x;
                batch.inv_mass_ay[lane] = ba.mobility.y;
                batch.inv_i_a[lane] = ba.inv_inertia;
                batch.inv_mass_bx[lane] = bb.mobility.x;
                batch.inv_mass_by[lane] = bb.mobility.y;
                batch.inv_i_b[lane] = bb.inv_inertia;
                batch.friction[lane] = contact.friction;
                impact.restitution[lane] = contact.restitution;
                local_bounce |= contact.restitution > 0.;
                let old_roll = warm_scale * contact.manifold.rolling_impulse;
                batch.rolling_impulse[lane] = old_roll;
                batch.needs_rolling |= contact.rolling_resistance != 0.0 || old_roll != 0.0;
                batch.tangent_speed[lane] = contact.tangent_speed;
                cold.bias_rate[lane] = soft.bias_rate;

                let rad_a = shape_skin_radius(&shapes[contact.shape_a.index as usize].shape);
                let rad_b = shape_skin_radius(&shapes[contact.shape_b.index as usize].shape);
                if wide {
                    inputs[0].set(lane, ba, sa, rad_a);
                    inputs[1].set(lane, bb, sb, rad_b);
                    for (pt, mp) in batch.points[..count]
                        .iter_mut()
                        .zip(&contact.manifold.points)
                    {
                        // Stage center-relative arms in place for the wide rotation.
                        let a = mp.local_anchor_a - ba.local_center;
                        let b = mp.local_anchor_b - bb.local_center;
                        pt.r_ax[lane] = a.x;
                        pt.r_ay[lane] = a.y;
                        pt.r_bx[lane] = b.x;
                        pt.r_by[lane] = b.y;
                        pt.base_sep[lane] = mp.separation;
                        pt.normal_impulse[lane] = warm_scale * mp.normal_impulse;
                        pt.tangent_impulse[lane] = warm_scale * mp.tangent_impulse;
                    }
                    cold.mass_scale[lane] = soft.mass_scale;
                    cold.impulse_scale[lane] = soft.impulse_scale;
                    return;
                }
                let t = Vec2::new(n.y, -n.x);
                let mut an = [0.; 2];
                let mut bn = [0.; 2];
                let mass_sum = ba.inverse_mass_along(n) + bb.inverse_mass_along(n);
                let tangent_sum = ba.inverse_mass_along(t) + bb.inverse_mass_along(t);
                for p_idx in 0..(contact.manifold.point_count as usize).min(2) {
                    let mp = &contact.manifold.points[p_idx];
                    let r_a = ba.q.rotate(mp.local_anchor_a - ba.local_center);
                    let r_b = bb.q.rotate(mp.local_anchor_b - bb.local_center);
                    let sep_r_a = r_a - n * rad_a;
                    let sep_r_b = r_b + n * rad_b;
                    let pt = &mut batch.points[p_idx];
                    let arms = &mut cold.arms[p_idx];
                    let hit = &mut impact.points[p_idx];
                    pt.r_ax[lane] = r_a.x;
                    pt.r_ay[lane] = r_a.y;
                    pt.r_bx[lane] = r_b.x;
                    pt.r_by[lane] = r_b.y;
                    arms.r_ax[lane] = sep_r_a.x;
                    arms.r_ay[lane] = sep_r_a.y;
                    arms.r_bx[lane] = sep_r_b.x;
                    arms.r_by[lane] = sep_r_b.y;
                    // Keep the measured gap independent of the magnitude of either arm.
                    pt.base_sep[lane] = mp.separation;
                    pt.separation[lane] = mp.separation;
                    {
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
                    // A disabled row cannot release its cached impulse during the solve.
                    pt.normal_impulse[lane] = if pt.normal_mass[lane] == 0. {
                        0.
                    } else {
                        warm_scale * mp.normal_impulse
                    };
                    pt.tangent_impulse[lane] = if pt.tangent_mass[lane] == 0. {
                        0.
                    } else {
                        warm_scale * mp.tangent_impulse
                    };
                    pt.total_normal_impulse[lane] = 0.0;

                    let vra = sa.lin_vel + Vec2::new(-sa.ang_vel * r_a.y, sa.ang_vel * r_a.x);
                    let vrb = sb.lin_vel + Vec2::new(-sb.ang_vel * r_b.y, sb.ang_vel * r_b.x);
                    hit.rel_vel[lane] = n.dot(vrb - vra);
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
                }
                // Single-point batches never read the second row or block matrix.
                cold.mass_scale[lane] = soft.mass_scale;
                cold.impulse_scale[lane] = soft.impulse_scale;
            };
            if wide && batch.dynamic {
                for lane in 0..WIDE {
                    let a = decode_state_index(pair.0[lane]);
                    let b = decode_state_index(pair.1[lane]);
                    stage_lane(
                        lane,
                        scratch.invariants[a],
                        scratch.invariants[b],
                        scratch.awake_states[a],
                        scratch.awake_states[b],
                        dyn_softness,
                    );
                }
            } else {
                for lane in 0..batch.lane_count as usize {
                    let contact = &contacts[cold.indices[lane] as usize];
                    let a = pair.0[lane];
                    let b = pair.1[lane];
                    let soft = if is_dynamic_state(a) && is_dynamic_state(b) {
                        dyn_softness
                    } else {
                        static_softness
                    };
                    stage_lane(
                        lane,
                        info(a, contact.body_a.index as usize),
                        info(b, contact.body_b.index as usize),
                        read_scalar_state(a, &scratch.awake_states, &scratch.readonly_states),
                        read_scalar_state(b, &scratch.awake_states, &scratch.readonly_states),
                        soft,
                    );
                }
            }
            if batch.needs_rolling {
                for lane in 0..batch.lane_count as usize {
                    let resistance = contacts[cold.indices[lane] as usize].rolling_resistance;
                    let rolling = resistance != 0.0 || batch.rolling_impulse[lane] != 0.0;
                    let k = batch.inv_i_a[lane] + batch.inv_i_b[lane];
                    cold.rolling_resistance[lane] = resistance;
                    cold.rolling_mass[lane] = if rolling && k > 0. { 1. / k } else { 0. };
                    if cold.rolling_mass[lane] == 0. {
                        batch.rolling_impulse[lane] = 0.;
                    }
                }
            }
            if wide {
                dispatch_simd(
                    simd_level,
                    AnchorKernel {
                        batch,
                        cold,
                        impact,
                        inputs: &inputs,
                        h,
                    },
                );
            }
            // Prove the common path once for all passes. The determinant
            // guard remains mandatory even on a full two-point manifold.
            batch.simple_block = !batch.single && wide && batch.inv_det.iter().all(|&d| d > 0.);
            let (br0, ms0, is0) = (cold.bias_rate[0], cold.mass_scale[0], cold.impulse_scale[0]);
            let mut uniform = lane_count > 0;
            for lane in 1..lane_count {
                if cold.bias_rate[lane].to_bits() != br0.to_bits()
                    || cold.mass_scale[lane].to_bits() != ms0.to_bits()
                    || cold.impulse_scale[lane].to_bits() != is0.to_bits()
                {
                    uniform = false;
                    break;
                }
            }
            batch.uniform_softness = uniform;
            batch.uniform_bias_rate = br0;
            batch.uniform_mass_scale = ms0;
            batch.uniform_impulse_scale = is0;
        }
        if local_bounce {
            bounce.store(true, Ordering::Relaxed);
        }
    };
    let mut prepare = |gang: &mut SolverGang<'_>| {
        gang.for_each_dense_triple(
            &mut scratch.batches,
            &mut scratch.cold,
            &mut scratch.impacts,
            grain,
            stage_contacts,
        )
    };
    if let Some(gang) = session {
        prepare(gang)?;
    } else if !indices.is_empty() {
        run_solver_gang(
            if grain >= indices.len() {
                &crate::InlineScheduler
            } else {
                scheduler
            },
            prepare,
        )?;
    }
    let bounce = bounce.into_inner();
    if bounce {
        for (impact, batch) in scratch.impacts.iter_mut().zip(&scratch.batches) {
            for hit in &mut impact.points[..batch.point_count()] {
                hit.compression = [0.; WIDE];
                hit.restitution_impulse = [0.; WIDE];
            }
        }
    }
    let stage = JointStage {
        scheduler,
        cutoff: config.min_parallel_color_constraints,
        simd: simd_level,
        h,
        warm_scale,
    };
    if scratch.plan.has_joints {
        stage.prepare_data(graph, &mut pairs_by_color.joints, scratch, bodies, joints)?;
    }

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
}
impl BodyInfo {
    fn new(b: &BodyData2d) -> Self {
        Self {
            q: b.transform.q,
            local_center: b.local_center,
            mobility: b.mobility(),
            inv_inertia: b.inv_inertia,
        }
    }
    fn scaled(mut self, mass: f32, inertia: f32) -> Self {
        self.mobility = self.mobility * mass;
        self.inv_inertia *= inertia;
        self
    }
    fn inverse_mass_along(self, n: Vec2) -> f32 {
        crate::body::projected_mass(self.mobility, n)
    }
}
#[derive(Default, Clone, Copy)]
struct AnchorInputs {
    cos: [f32; WIDE],
    sin: [f32; WIDE],
    vx: [f32; WIDE],
    vy: [f32; WIDE],
    w: [f32; WIDE],
    radius: [f32; WIDE],
}
impl AnchorInputs {
    #[inline(always)]
    fn set(&mut self, i: usize, body: BodyInfo, state: BodyState2d, radius: f32) {
        self.cos[i] = body.q.cos;
        self.sin[i] = body.q.sin;
        self.vx[i] = state.lin_vel.x;
        self.vy[i] = state.lin_vel.y;
        self.w[i] = state.ang_vel;
        self.radius[i] = radius;
    }
}
struct AnchorKernel<'a> {
    batch: &'a mut SimdContactBatch2d,
    cold: &'a mut ColdContactBatch2d,
    impact: &'a mut ImpactBatch,
    inputs: &'a [AnchorInputs; 2],
    h: f32,
}
#[inline(always)]
fn load_column<S: Simd>(s: S, off: usize, v: &[f32; WIDE]) -> S::F32s {
    s.load_f32s(&v[off..])
}

#[inline(always)]
fn anchor_endpoint<S: Simd>(
    s: S,
    off: usize,
    body: &AnchorInputs,
    x: &mut [f32; WIDE],
    y: &mut [f32; WIDE],
    zero: S::F32s,
) -> (S::F32s, S::F32s, S::Mask) {
    let (c, sn) = (
        load_column(s, off, &body.cos),
        load_column(s, off, &body.sin),
    );
    let (u, v) = (load_column(s, off, x), load_column(s, off, y));
    let rx = s.sub(s.mul(c, u), s.mul(sn, v));
    let ry = s.add(s.mul(sn, u), s.mul(c, v));
    s.store_f32s(rx, &mut x[off..]);
    s.store_f32s(ry, &mut y[off..]);
    // Keep the negation before multiplication and the two point
    // velocities before subtraction, as in the scalar hit metric.
    let w = load_column(s, off, &body.w);
    let vx = s.add(load_column(s, off, &body.vx), s.mul(s.neg(w), ry));
    let vy = s.add(load_column(s, off, &body.vy), s.mul(w, rx));
    // Adding a signed zero can change the sign of a zero arm.
    let needs_core = s.mask_or(
        s.mask_not(s.cmp_eq(load_column(s, off, &body.radius), zero)),
        s.mask_or(s.cmp_eq(rx, zero), s.cmp_eq(ry, zero)),
    );
    (vx, vy, needs_core)
}

impl SimdDispatch for AnchorKernel<'_> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        let batch = self.batch;
        let [a, b] = self.inputs;
        let zero = s.splat_f32(0.);
        let mut separate = false;
        let count = batch.point_count();
        for (pt, hit) in batch.points[..count]
            .iter_mut()
            .zip(&mut self.impact.points)
        {
            pt.total_normal_impulse = [0.; WIDE];
            pt.separation = pt.base_sep;

            for off in (0..WIDE).step_by(S::LANES) {
                let (ax, ay, ma) = anchor_endpoint(s, off, a, &mut pt.r_ax, &mut pt.r_ay, zero);
                let (bx, by, mb) = anchor_endpoint(s, off, b, &mut pt.r_bx, &mut pt.r_by, zero);
                separate |= s.any_true(s.mask_or(ma, mb));
                let v = s.add(
                    s.mul(load_column(s, off, &batch.normal_x), s.sub(bx, ax)),
                    s.mul(load_column(s, off, &batch.normal_y), s.sub(by, ay)),
                );
                s.store_f32s(v, &mut hit.rel_vel[off..]);
            }
        }
        batch.shared_arms = !separate;
        if separate {
            for (pt, arms) in batch.points[..count].iter().zip(&mut self.cold.arms) {
                for i in 0..WIDE {
                    arms.r_ax[i] = pt.r_ax[i] - batch.normal_x[i] * a.radius[i];
                    arms.r_ay[i] = pt.r_ay[i] - batch.normal_y[i] * a.radius[i];
                    arms.r_bx[i] = pt.r_bx[i] + batch.normal_x[i] * b.radius[i];
                    arms.r_by[i] = pt.r_by[i] + batch.normal_y[i] * b.radius[i];
                }
            }
        }
        MassKernel(batch, self.cold, self.h).call(s);
    }
}

#[inline(always)]
fn projected_inv_mass<S: Simd>(s: S, x: S::F32s, y: S::F32s, dx: S::F32s, dy: S::F32s) -> S::F32s {
    s.select(
        s.cmp_eq(x, y),
        x,
        s.add(s.mul(s.mul(x, dx), dx), s.mul(s.mul(y, dy), dy)),
    )
}

#[inline(always)]
fn cross2<S: Simd>(s: S, x: S::F32s, y: S::F32s, dx: S::F32s, dy: S::F32s) -> S::F32s {
    s.sub(s.mul(x, dy), s.mul(y, dx))
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn point_effective_mass<S: Simd>(
    s: S,
    m: S::F32s,
    ia: S::F32s,
    ib: S::F32s,
    a: S::F32s,
    b: S::F32s,
    zero: S::F32s,
    one: S::F32s,
) -> S::F32s {
    let k = s.add(s.add(m, s.mul(s.mul(ia, a), a)), s.mul(s.mul(ib, b), b));
    s.select(s.cmp_gt(k, zero), s.div(one, k), zero)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn block_entry<S: Simd>(
    s: S,
    mn: S::F32s,
    ia: S::F32s,
    ib: S::F32s,
    ai: S::F32s,
    aj: S::F32s,
    bi: S::F32s,
    bj: S::F32s,
) -> S::F32s {
    s.add(
        s.add(mn, s.mul(ia, s.mul(ai, aj))),
        s.mul(ib, s.mul(bi, bj)),
    )
}

pub(super) struct MassKernel<'a>(
    pub(super) &'a mut SimdContactBatch2d,
    pub(super) &'a mut ColdContactBatch2d,
    pub(super) f32,
);
impl SimdDispatch for MassKernel<'_> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        let batch = self.0;
        let cold = self.1;
        let c_h = s.splat_f32(Softness::PASSIVE_MIN_INV_HW2 * self.2);
        let zero = s.splat_f32(0.);
        let one = s.splat_f32(1.);
        let eps = s.splat_f32(1.0e-20);
        for off in (0..WIDE).step_by(S::LANES) {
            let nx = s.load_f32s(&batch.normal_x[off..]);
            let ny = s.load_f32s(&batch.normal_y[off..]);
            let tx = ny;
            let ty = s.neg(nx);
            let ax = s.load_f32s(&batch.inv_mass_ax[off..]);
            let ay = s.load_f32s(&batch.inv_mass_ay[off..]);
            let bx = s.load_f32s(&batch.inv_mass_bx[off..]);
            let by = s.load_f32s(&batch.inv_mass_by[off..]);
            let (ma, mb, mt) = if batch.isotropic {
                (ax, bx, s.add(ax, bx))
            } else {
                (
                    projected_inv_mass(s, ax, ay, nx, ny),
                    projected_inv_mass(s, bx, by, nx, ny),
                    s.add(
                        projected_inv_mass(s, ax, ay, tx, ty),
                        projected_inv_mass(s, bx, by, tx, ty),
                    ),
                )
            };
            let mn = s.add(ma, mb);
            let ia = s.load_f32s(&batch.inv_i_a[off..]);
            let ib = s.load_f32s(&batch.inv_i_b[off..]);
            let mut an = [zero; 2];
            let mut bn = an;
            let count = batch.point_count();
            for (i, p) in batch.points[..count].iter_mut().enumerate() {
                let x = s.load_f32s(&p.r_ax[off..]);
                let y = s.load_f32s(&p.r_ay[off..]);
                let u = s.load_f32s(&p.r_bx[off..]);
                let v = s.load_f32s(&p.r_by[off..]);
                an[i] = cross2(s, x, y, nx, ny);
                bn[i] = cross2(s, u, v, nx, ny);
                // Scalar point masses multiply left to right. The block below
                // multiplies the two arms first, as in NormalBlock::prepare.
                let normal = point_effective_mass(s, mn, ia, ib, an[i], bn[i], zero, one);
                let tangent = point_effective_mass(
                    s,
                    mt,
                    ia,
                    ib,
                    cross2(s, x, y, tx, ty),
                    cross2(s, u, v, tx, ty),
                    zero,
                    one,
                );
                s.store_f32s(normal, &mut p.normal_mass[off..]);
                s.store_f32s(tangent, &mut p.tangent_mass[off..]);
                let pn = s.load_f32s(&p.normal_impulse[off..]);
                let pt = s.load_f32s(&p.tangent_impulse[off..]);
                s.store_f32s(
                    s.select(s.cmp_eq(normal, zero), zero, pn),
                    &mut p.normal_impulse[off..],
                );
                s.store_f32s(
                    s.select(s.cmp_eq(tangent, zero), zero, pt),
                    &mut p.tangent_impulse[off..],
                );
            }
            if batch.single {
                continue;
            }
            let k00 = block_entry(s, mn, ia, ib, an[0], an[0], bn[0], bn[0]);
            let k01 = block_entry(s, mn, ia, ib, an[0], an[1], bn[0], bn[1]);
            let k11 = block_entry(s, mn, ia, ib, an[1], an[1], bn[1], bn[1]);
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
            let br = s.load_f32s(&cold.bias_rate[off..]);
            let ms = s.load_f32s(&cold.mass_scale[off..]);
            let is = s.load_f32s(&cold.impulse_scale[off..]);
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
            s.store_f32s(s.select(apply, new_ms, ms), &mut cold.mass_scale[off..]);
            s.store_f32s(s.select(apply, new_is, is), &mut cold.impulse_scale[off..]);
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

#[test]
fn wide_arms_and_approach_speed_preserve_scalar_evaluation_order() {
    use baryx_foundation::simd::SimdMode;
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        for rounded in [false, true] {
            let mut batch = SimdContactBatch2d::default();
            let mut cold = ColdContactBatch2d::default();
            let mut impact = ImpactBatch::default();
            let mut inputs = [AnchorInputs::default(); 2];
            let mut expected = [[0.; WIDE]; 2];
            for i in 0..WIDE {
                let n = Rot2::from_radians(i as f32 * 0.21).rotate(Vec2::Y);
                batch.normal_x[i] = n.x;
                batch.normal_y[i] = n.y;
                let q = Rot2::from_radians(i as f32 * -0.19);
                let v = Vec2::new(0.31 * i as f32, -0.4);
                let w = 0.123 * i as f32;
                for (j, body) in inputs.iter_mut().enumerate() {
                    body.cos[i] = q.cos;
                    body.sin[i] = q.sin;
                    body.vx[i] = v.x;
                    body.vy[i] = v.y;
                    body.w[i] = if j == 0 { w } else { -w };
                    body.radius[i] = if rounded && i == 2 { 0.125 } else { 0. };
                }
                for (j, pt) in batch.points.iter_mut().enumerate() {
                    let x = if rounded && i == 0 { -0. } else { 0.48 };
                    let y = if j == 0 { 0.29 } else { -0.6 };
                    pt.r_ax[i] = x;
                    pt.r_ay[i] = y;
                    pt.r_bx[i] = -x;
                    pt.r_by[i] = y;
                    let a = q.rotate(Vec2::new(x, y));
                    let b = q.rotate(Vec2::new(-x, y));
                    let va = v + Vec2::new(-w * a.y, w * a.x);
                    let vb = v + Vec2::new(w * b.y, -w * b.x);
                    expected[j][i] = n.dot(vb - va);
                }
            }
            dispatch_simd(
                SimdLevel::resolve(mode),
                AnchorKernel {
                    batch: &mut batch,
                    cold: &mut cold,
                    impact: &mut impact,
                    inputs: &inputs,
                    h: 1. / 240.,
                },
            );
            assert_eq!(batch.shared_arms, !rounded);
            for (point, expected) in impact.points.iter().zip(expected) {
                assert_eq!(point.rel_vel.map(f32::to_bits), expected.map(f32::to_bits));
            }
            if rounded {
                for (pt, arms) in batch.points.iter().zip(&cold.arms) {
                    for i in 0..WIDE {
                        assert_eq!(
                            arms.r_ax[i].to_bits(),
                            (pt.r_ax[i] - batch.normal_x[i] * inputs[0].radius[i]).to_bits()
                        );
                        assert_eq!(
                            arms.r_by[i].to_bits(),
                            (pt.r_by[i] + batch.normal_y[i] * inputs[1].radius[i]).to_bits()
                        );
                    }
                }
            }
        }

        // Zero-radius signed-zero arm guard: even with all radii == 0, a single lane
        // having a rotated arm equal to -0.0 must disable `shared_arms` so separate
        // subtraction matches scalar bits identically across all SIMD backends.
        let mut batch = SimdContactBatch2d::default();
        let mut cold = ColdContactBatch2d::default();
        let mut impact = ImpactBatch::default();
        let mut inputs = [AnchorInputs::default(); 2];
        let mut expected = [[0.0_f32; WIDE]; 2];
        for i in 0..WIDE {
            let n = Vec2::new(1.0, 0.0);
            batch.normal_x[i] = n.x;
            batch.normal_y[i] = n.y;
            for (j, body) in inputs.iter_mut().enumerate() {
                body.cos[i] = 1.0;
                body.sin[i] = 0.0;
                body.vx[i] = 0.25 * (i as f32);
                body.vy[i] = -0.5;
                body.w[i] = if j == 0 { 0.1 } else { -0.1 };
                body.radius[i] = 0.0;
            }
            for (j, pt) in batch.points.iter_mut().enumerate() {
                let x = if i == 3 && j == 0 { -0.0 } else { 0.4 };
                let y = if j == 0 { 0.3 } else { -0.3 };
                pt.r_ax[i] = x;
                pt.r_ay[i] = y;
                pt.r_bx[i] = -x;
                pt.r_by[i] = y;
                let va = Vec2::new(
                    inputs[0].vx[i] - inputs[0].w[i] * y,
                    inputs[0].vy[i] + inputs[0].w[i] * x,
                );
                let vb = Vec2::new(
                    inputs[1].vx[i] - inputs[1].w[i] * y,
                    inputs[1].vy[i] + inputs[1].w[i] * (-x),
                );
                expected[j][i] = n.dot(vb - va);
            }
        }
        dispatch_simd(
            SimdLevel::resolve(mode),
            AnchorKernel {
                batch: &mut batch,
                cold: &mut cold,
                impact: &mut impact,
                inputs: &inputs,
                h: 1.0 / 240.0,
            },
        );
        assert!(
            !batch.shared_arms,
            "zero-radius batch with -0.0 rotated arm must disable shared_arms"
        );
        for (point, expected) in impact.points.iter().zip(expected) {
            assert_eq!(point.rel_vel.map(f32::to_bits), expected.map(f32::to_bits));
        }
        for (pt, arms) in batch.points.iter().zip(&cold.arms) {
            for i in 0..WIDE {
                assert_eq!(
                    arms.r_ax[i].to_bits(),
                    (pt.r_ax[i] - batch.normal_x[i] * 0.0).to_bits()
                );
                assert_eq!(
                    arms.r_ay[i].to_bits(),
                    (pt.r_ay[i] - batch.normal_y[i] * 0.0).to_bits()
                );
                assert_eq!(
                    arms.r_bx[i].to_bits(),
                    (pt.r_bx[i] + batch.normal_x[i] * 0.0).to_bits()
                );
                assert_eq!(
                    arms.r_by[i].to_bits(),
                    (pt.r_by[i] + batch.normal_y[i] * 0.0).to_bits()
                );
            }
        }
    }
}
