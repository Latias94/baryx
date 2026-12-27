//! Substep execution loop and post-substep finalization for the 2D TGS Soft solver.

use super::contact::{PushContacts2dKernel, SolveContacts2dKernel, WarmStart2dKernel};
use super::integrate::{integrate_dynamic_position_2d, integrate_sweep_2d};
use super::overflow::{
    push_overflow_2d, restitution_overflow_2d, solve_overflow_2d, warm_start_overflow_2d,
};
use super::restitution::{CONTACT_EPS, Restitution2dKernel, RestitutionPass, prepare_impact_wave};
use super::*;

/// Executes a contiguous substep range `range` (e.g. `0..substeps` or pull-step chunks) with
/// bit-identical results regardless of how the range is partitioned.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_2d_substep_range(
    prep: &mut PreparedStep2d,
    range: core::ops::Range<u32>,
    config: &SolverConfig,
    bodies: &mut [BodyData2d],
    graph: &ConstraintGraph,
    scratch: &mut ScratchSolver2d,
    pairs_by_color: &ColorPairs,
    extensions: &mut crate::world::extension::Extensions,
    custom: &mut crate::world::custom::Custom2d,
    scheduler: &dyn TaskScheduler,
) -> Result<(), PhysicsError> {
    if range.is_empty() {
        return Ok(());
    }
    let stage = JointStage {
        scheduler,
        cutoff: config.min_parallel_color_constraints,
        simd: prep.simd_level,
        h: prep.h,
        warm_scale: prep.warm_scale,
        substeps: prep.substeps,
    };
    let joint_proofs = JointStage::verify_proofs(
        graph,
        &pairs_by_color.pin_pairs,
        &pairs_by_color.joints,
        scratch,
    )?;
    let mut proofs: [Option<baryx_core::disjoint::VerifiedColorPairs<'_, WIDE>>;
        GRAPH_COLOR_COUNT - 1] = core::array::from_fn(|_| None);
    for (proof, pairs) in proofs.iter_mut().zip(pairs_by_color.contacts.iter()) {
        if !pairs.is_empty() {
            *proof = Some(scratch.verifier.verify_into_batch_view(
                scratch.awake_states.len(),
                scratch.readonly_states.len(),
                pairs,
            )?);
        }
    }
    let min_par_constraints = config.min_parallel_color_constraints;
    let h = prep.h;
    let inv_h = prep.inv_h;
    let gravity = prep.gravity;
    let simd_level = prep.simd_level;
    let step_index = prep.step_index;
    let substeps = prep.substeps;

    use crate::world::custom::CustomStage;
    use crate::world::extension::Stage;
    use baryx_core::{
        disjoint::{for_each_dense_chunk, for_each_dense_pair},
        scheduler::TaskKind,
    };

    for substep in range {
        if !config.enable_warm_starting {
            for color_batches in &mut scratch.batches_by_color {
                for batch in color_batches {
                    batch.rolling_impulse = [0.0; WIDE];
                    for pt in &mut batch.points {
                        pt.normal_impulse = [0.0; WIDE];
                        pt.tangent_impulse = [0.0; WIDE];
                    }
                }
            }
            for oc in &mut scratch.overflow_contacts {
                oc.rolling_impulse = 0.0;
                oc.normal_impulse = [0.0; 2];
                oc.tangent_impulse = [0.0; 2];
            }
            scratch.pins.clear_impulses();
            for color in &mut scratch.joint_colors {
                color.clear_impulses();
            }
            for pj in &mut scratch.overflow_joints {
                pj.clear_substep_impulses();
            }
        }

        // 2a. Integrate velocities (gravity + forces + Padé damping + 1e-20 subnormal flush).
        let count = scratch.awake_states.len();
        let grain = if count < 2048 { count.max(1) } else { 256 };
        for_each_dense_chunk(
            &mut scratch.awake_states,
            grain,
            TaskKind::SolverGang,
            scheduler,
            |base, states| {
                for (st, &id) in states.iter_mut().zip(&scratch.dynamic_awake_bodies[base..]) {
                    integrate_velocity_2d(st, &bodies[id as usize], gravity, h);
                }
            },
        )?;

        if !config.enable_warm_starting {
            extensions.clear_impulses();
        }
        extensions.run(Stage::Substep, step_index, substep, h, scratch, bodies)?;

        let has_custom = !custom.is_empty();

        // 2b. Warm start all contact components, joints, extensions, and custom constraints.
        if !has_custom {
            if config.enable_warm_starting {
                for c in 0..(GRAPH_COLOR_COUNT - 1) {
                    let total_c = graph.color(c).contacts.len();
                    if total_c > 0 {
                        run_verified_color_stage(
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            proofs[c].as_ref().ok_or(PhysicsError::InvalidHandle)?,
                            &mut scratch.batches_by_color[c],
                            total_c,
                            &ColorScheduler(scheduler, total_c),
                            min_par_constraints,
                            |slice| {
                                dispatch_simd(simd_level, WarmStart2dKernel { slice });
                            },
                        )?;
                    }
                }
                for oc in &mut scratch.overflow_contacts {
                    warm_start_overflow_2d(oc, &mut scratch.awake_states, &scratch.readonly_states);
                }
                for (c, proof) in joint_proofs.iter().enumerate() {
                    if let Some(proof) = proof {
                        stage.run(scratch, c, proof, Pass::Warm)?;
                    }
                }
                stage.overflow(scratch, Pass::Warm);
                extensions.run(Stage::Warm, step_index, substep, h, scratch, bodies)?;
            }
        } else {
            if config.enable_warm_starting {
                for c in 0..DYNAMIC_COLOR_COUNT {
                    let total_c = graph.color(c).contacts.len();
                    if total_c > 0 {
                        run_verified_color_stage(
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            proofs[c].as_ref().ok_or(PhysicsError::InvalidHandle)?,
                            &mut scratch.batches_by_color[c],
                            total_c,
                            &ColorScheduler(scheduler, total_c),
                            min_par_constraints,
                            |slice| {
                                dispatch_simd(simd_level, WarmStart2dKernel { slice });
                            },
                        )?;
                    }
                }
                for oc in &mut scratch.overflow_contacts {
                    if is_dynamic_state(oc.encoded_a) && is_dynamic_state(oc.encoded_b) {
                        warm_start_overflow_2d(
                            oc,
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                        );
                    }
                }
                for (c, proof) in joint_proofs.iter().enumerate().take(DYNAMIC_COLOR_COUNT) {
                    if let Some(proof) = proof {
                        stage.run(scratch, c, proof, Pass::Warm)?;
                    }
                }
                stage.overflow_filtered(scratch, Pass::Warm, false);
            }
            custom.run(
                &mut scratch.awake_states,
                &scratch.readonly_states,
                step_index,
                substep,
                CustomStage::Warm,
                config.enable_warm_starting,
                false,
            )?;
            if config.enable_warm_starting {
                for c in DYNAMIC_COLOR_COUNT..(GRAPH_COLOR_COUNT - 1) {
                    let total_c = graph.color(c).contacts.len();
                    if total_c > 0 {
                        run_verified_color_stage(
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            proofs[c].as_ref().ok_or(PhysicsError::InvalidHandle)?,
                            &mut scratch.batches_by_color[c],
                            total_c,
                            &ColorScheduler(scheduler, total_c),
                            min_par_constraints,
                            |slice| {
                                dispatch_simd(simd_level, WarmStart2dKernel { slice });
                            },
                        )?;
                    }
                }
                for oc in &mut scratch.overflow_contacts {
                    if !is_dynamic_state(oc.encoded_a) || !is_dynamic_state(oc.encoded_b) {
                        warm_start_overflow_2d(
                            oc,
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                        );
                    }
                }
                for (c, proof) in joint_proofs.iter().enumerate().skip(DYNAMIC_COLOR_COUNT) {
                    if let Some(proof) = proof {
                        stage.run(scratch, c, proof, Pass::Warm)?;
                    }
                }
                stage.overflow_filtered(scratch, Pass::Warm, true);
                extensions.run(Stage::Warm, step_index, substep, h, scratch, bodies)?;
            }
            custom.run(
                &mut scratch.awake_states,
                &scratch.readonly_states,
                step_index,
                substep,
                CustomStage::Warm,
                config.enable_warm_starting,
                true,
            )?;
        }
        if config.enable_determinism_log && substep == 0 {
            let mut h_warm = CanonicalHasher::new("baryx.stage2d.v1");
            h_warm.push_u64(step_index);
            for st in &scratch.awake_states {
                let _ = h_warm.push_vec2(st.lin_vel);
                let _ = h_warm.push_f32(st.ang_vel);
            }
            prep.post_warm_digest = h_warm.finalize();
        }

        // 2c. SolveJoints(use_bias = true) BEFORE PushContacts (bias pass, no friction).
        // When custom constraints are active, enforce strict ground-last order:
        // dynamic built-in -> dynamic custom -> ground built-in -> extensions -> ground custom.
        for _ in 0..=config.extra_solver_iterations {
            if !has_custom {
                for (c, proof) in joint_proofs.iter().enumerate() {
                    if let Some(proof) = proof {
                        stage.run(scratch, c, proof, Pass::Push)?;
                    }
                }
                stage.overflow(scratch, Pass::Push);
                for c in 0..(GRAPH_COLOR_COUNT - 1) {
                    let total_c = graph.color(c).contacts.len();
                    if total_c > 0 {
                        run_verified_color_stage(
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            proofs[c].as_ref().ok_or(PhysicsError::InvalidHandle)?,
                            &mut scratch.batches_by_color[c],
                            total_c,
                            &ColorScheduler(scheduler, total_c),
                            min_par_constraints,
                            |slice| {
                                dispatch_simd(
                                    simd_level,
                                    PushContacts2dKernel {
                                        slice,
                                        inv_h,
                                        max_push_speed: config.max_contact_push_speed,
                                    },
                                );
                            },
                        )?;
                    }
                }
                for oc in &mut scratch.overflow_contacts {
                    push_overflow_2d(
                        oc,
                        &mut scratch.awake_states,
                        &scratch.readonly_states,
                        inv_h,
                        config.max_contact_push_speed,
                    );
                }
                extensions.run(Stage::Push, step_index, substep, h, scratch, bodies)?;
            } else {
                for (c, proof) in joint_proofs.iter().enumerate().take(DYNAMIC_COLOR_COUNT) {
                    if let Some(proof) = proof {
                        stage.run(scratch, c, proof, Pass::Push)?;
                    }
                }
                stage.overflow_filtered(scratch, Pass::Push, false);
                for c in 0..DYNAMIC_COLOR_COUNT {
                    let total_c = graph.color(c).contacts.len();
                    if total_c > 0 {
                        run_verified_color_stage(
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            proofs[c].as_ref().ok_or(PhysicsError::InvalidHandle)?,
                            &mut scratch.batches_by_color[c],
                            total_c,
                            &ColorScheduler(scheduler, total_c),
                            min_par_constraints,
                            |slice| {
                                dispatch_simd(
                                    simd_level,
                                    PushContacts2dKernel {
                                        slice,
                                        inv_h,
                                        max_push_speed: config.max_contact_push_speed,
                                    },
                                );
                            },
                        )?;
                    }
                }
                for oc in &mut scratch.overflow_contacts {
                    if is_dynamic_state(oc.encoded_a) && is_dynamic_state(oc.encoded_b) {
                        push_overflow_2d(
                            oc,
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            inv_h,
                            config.max_contact_push_speed,
                        );
                    }
                }
                custom.run(
                    &mut scratch.awake_states,
                    &scratch.readonly_states,
                    step_index,
                    substep,
                    CustomStage::Push,
                    config.enable_warm_starting,
                    false,
                )?;
                for (c, proof) in joint_proofs.iter().enumerate().skip(DYNAMIC_COLOR_COUNT) {
                    if let Some(proof) = proof {
                        stage.run(scratch, c, proof, Pass::Push)?;
                    }
                }
                stage.overflow_filtered(scratch, Pass::Push, true);
                for c in DYNAMIC_COLOR_COUNT..(GRAPH_COLOR_COUNT - 1) {
                    let total_c = graph.color(c).contacts.len();
                    if total_c > 0 {
                        run_verified_color_stage(
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            proofs[c].as_ref().ok_or(PhysicsError::InvalidHandle)?,
                            &mut scratch.batches_by_color[c],
                            total_c,
                            &ColorScheduler(scheduler, total_c),
                            min_par_constraints,
                            |slice| {
                                dispatch_simd(
                                    simd_level,
                                    PushContacts2dKernel {
                                        slice,
                                        inv_h,
                                        max_push_speed: config.max_contact_push_speed,
                                    },
                                );
                            },
                        )?;
                    }
                }
                for oc in &mut scratch.overflow_contacts {
                    if !is_dynamic_state(oc.encoded_a) || !is_dynamic_state(oc.encoded_b) {
                        push_overflow_2d(
                            oc,
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            inv_h,
                            config.max_contact_push_speed,
                        );
                    }
                }
                extensions.run(Stage::Push, step_index, substep, h, scratch, bodies)?;
                custom.run(
                    &mut scratch.awake_states,
                    &scratch.readonly_states,
                    step_index,
                    substep,
                    CustomStage::Push,
                    config.enable_warm_starting,
                    true,
                )?;
            }
        }

        // 2d. Integrate positions.
        let fast_rot = &scratch.awake_allow_fast_rot;
        let max_ang_bullet = prep.max_ang_speed_bullet;
        let max_ang_normal = prep.max_ang_speed_normal;
        for_each_dense_pair(
            &mut scratch.awake_states,
            &mut scratch.awake_travel,
            grain,
            TaskKind::SolverGang,
            scheduler,
            |base, states, travel| {
                for ((st, path), &allow_fast) in
                    states.iter_mut().zip(travel).zip(&fast_rot[base..])
                {
                    let max_ang = if allow_fast {
                        max_ang_bullet
                    } else {
                        max_ang_normal
                    };
                    integrate_dynamic_position_2d(st, path, h, max_ang);
                }
            },
        )?;
        let mut start = 1;
        for &(index, angle) in &scratch.target_angles {
            for i in start..index {
                integrate_sweep_2d(
                    &mut scratch.readonly_states[i],
                    &mut scratch.readonly_travel[i],
                    h,
                );
            }
            let st = &mut scratch.readonly_states[index];
            st.delta_pos += st.lin_vel * h;
            st.signed_angle = angle * ((substep + 1) as f32 / substeps as f32);
            scratch.readonly_travel[index] = abs_f32(st.signed_angle);
            st.delta_rot = Rot2::from_radians(st.signed_angle);
            start = index + 1;
        }
        for i in start..scratch.readonly_states.len() {
            integrate_sweep_2d(
                &mut scratch.readonly_states[i],
                &mut scratch.readonly_travel[i],
                h,
            );
        }

        // 2e. SolveJoints(use_bias = false) BEFORE SolveContacts (unbiased relax + friction).
        for _ in 0..=config.extra_solver_iterations {
            if !has_custom {
                for (c, proof) in joint_proofs.iter().enumerate() {
                    if let Some(proof) = proof {
                        stage.run(scratch, c, proof, Pass::Relax)?;
                    }
                }
                stage.overflow(scratch, Pass::Relax);
                for c in 0..(GRAPH_COLOR_COUNT - 1) {
                    let total_c = graph.color(c).contacts.len();
                    if total_c > 0 {
                        run_verified_color_stage(
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            proofs[c].as_ref().ok_or(PhysicsError::InvalidHandle)?,
                            &mut scratch.batches_by_color[c],
                            total_c,
                            &ColorScheduler(scheduler, total_c),
                            min_par_constraints,
                            |slice| {
                                dispatch_simd(simd_level, SolveContacts2dKernel { slice, inv_h });
                            },
                        )?;
                    }
                }
                for oc in &mut scratch.overflow_contacts {
                    solve_overflow_2d(
                        oc,
                        &mut scratch.awake_states,
                        &scratch.readonly_states,
                        inv_h,
                    );
                }
                extensions.run(Stage::Relax, step_index, substep, h, scratch, bodies)?;
            } else {
                for (c, proof) in joint_proofs.iter().enumerate().take(DYNAMIC_COLOR_COUNT) {
                    if let Some(proof) = proof {
                        stage.run(scratch, c, proof, Pass::Relax)?;
                    }
                }
                stage.overflow_filtered(scratch, Pass::Relax, false);
                for c in 0..DYNAMIC_COLOR_COUNT {
                    let total_c = graph.color(c).contacts.len();
                    if total_c > 0 {
                        run_verified_color_stage(
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            proofs[c].as_ref().ok_or(PhysicsError::InvalidHandle)?,
                            &mut scratch.batches_by_color[c],
                            total_c,
                            &ColorScheduler(scheduler, total_c),
                            min_par_constraints,
                            |slice| {
                                dispatch_simd(simd_level, SolveContacts2dKernel { slice, inv_h });
                            },
                        )?;
                    }
                }
                for oc in &mut scratch.overflow_contacts {
                    if is_dynamic_state(oc.encoded_a) && is_dynamic_state(oc.encoded_b) {
                        solve_overflow_2d(
                            oc,
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            inv_h,
                        );
                    }
                }
                custom.run(
                    &mut scratch.awake_states,
                    &scratch.readonly_states,
                    step_index,
                    substep,
                    CustomStage::Relax,
                    config.enable_warm_starting,
                    false,
                )?;
                for (c, proof) in joint_proofs.iter().enumerate().skip(DYNAMIC_COLOR_COUNT) {
                    if let Some(proof) = proof {
                        stage.run(scratch, c, proof, Pass::Relax)?;
                    }
                }
                stage.overflow_filtered(scratch, Pass::Relax, true);
                for c in DYNAMIC_COLOR_COUNT..(GRAPH_COLOR_COUNT - 1) {
                    let total_c = graph.color(c).contacts.len();
                    if total_c > 0 {
                        run_verified_color_stage(
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            proofs[c].as_ref().ok_or(PhysicsError::InvalidHandle)?,
                            &mut scratch.batches_by_color[c],
                            total_c,
                            &ColorScheduler(scheduler, total_c),
                            min_par_constraints,
                            |slice| {
                                dispatch_simd(simd_level, SolveContacts2dKernel { slice, inv_h });
                            },
                        )?;
                    }
                }
                for oc in &mut scratch.overflow_contacts {
                    if !is_dynamic_state(oc.encoded_a) || !is_dynamic_state(oc.encoded_b) {
                        solve_overflow_2d(
                            oc,
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            inv_h,
                        );
                    }
                }
                extensions.run(Stage::Relax, step_index, substep, h, scratch, bodies)?;
                custom.run(
                    &mut scratch.awake_states,
                    &scratch.readonly_states,
                    step_index,
                    substep,
                    CustomStage::Relax,
                    config.enable_warm_starting,
                    true,
                )?;
            }
        }
        if config.enable_restitution_propagation {
            // Sample the converged impulse once per substep. Warm starts and
            // intermediate iterations must not count as separate compressions.
            for batch in scratch.batches_by_color.iter_mut().flatten() {
                for p in &mut batch.points {
                    for i in 0..batch.lane_count as usize {
                        if p.separation[i] <= CONTACT_EPS {
                            p.compression[i] += p.normal_impulse[i];
                        }
                    }
                }
            }
            for c in &mut scratch.overflow_contacts {
                for i in 0..c.point_count as usize {
                    if c.separation[i] <= CONTACT_EPS {
                        c.compression[i] += c.normal_impulse[i];
                    }
                }
            }
        }
    }
    Ok(())
}

/// Finalizes post-substep restitution, extension/custom impulse storage,
/// and warm-start writeback to contacts and joints.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_2d_step(
    prep: &PreparedStep2d,
    config: &SolverConfig,
    bodies: &mut [BodyData2d],
    contacts: &mut [ContactRecord2d],
    joints: &mut [JointRecord2d],
    graph: &ConstraintGraph,
    scratch: &mut ScratchSolver2d,
    pairs_by_color: &ColorPairs,
    extensions: &mut crate::world::extension::Extensions,
    custom: &mut crate::world::custom::Custom2d,
    scheduler: &dyn TaskScheduler,
) -> Result<[u8; 32], PhysicsError> {
    use crate::world::custom::CustomStage;
    use crate::world::extension::Stage;

    extensions.run(
        Stage::Store,
        prep.step_index,
        prep.substeps - 1,
        prep.h,
        scratch,
        bodies,
    )?;
    custom.run(
        &mut scratch.awake_states,
        &scratch.readonly_states,
        prep.step_index,
        prep.substeps - 1,
        CustomStage::Store,
        config.enable_warm_starting,
        false,
    )?;
    custom.run(
        &mut scratch.awake_states,
        &scratch.readonly_states,
        prep.step_index,
        prep.substeps - 1,
        CustomStage::Store,
        config.enable_warm_starting,
        true,
    )?;
    if !config.enable_warm_starting {
        extensions.clear_impulses();
        custom.clear_impulses();
    }

    // 2f. Revisit inelastic neighbors as well as the original impacts.
    let propagate = config.enable_restitution_propagation;
    if prep.bounce.iter().any(|&b| b)
        || scratch.overflow_contacts.iter().any(|c| c.restitution > 0.)
    {
        let wave = propagate
            && prepare_impact_wave(
                scratch,
                bodies,
                contacts,
                joints,
                config.restitution_threshold,
            );
        let mut proofs: [Option<baryx_core::disjoint::VerifiedColorPairs<'_, WIDE>>;
            GRAPH_COLOR_COUNT - 1] = core::array::from_fn(|_| None);
        for (proof, pairs) in proofs.iter_mut().zip(pairs_by_color.contacts.iter()) {
            if !pairs.is_empty() {
                *proof = Some(scratch.verifier.verify_into_batch_view(
                    scratch.awake_states.len(),
                    scratch.readonly_states.len(),
                    pairs,
                )?);
            }
        }
        let min_par_constraints = config.min_parallel_color_constraints;
        let passes = if propagate {
            config.restitution_iterations.max(1)
        } else {
            1
        };
        for pass in 0..(passes + u32::from(wave)) {
            let pass = RestitutionPass {
                threshold: config.restitution_threshold,
                propagate,
                unwind: wave && pass == 0,
                inv_h: prep.inv_h,
            };
            for c in 0..(GRAPH_COLOR_COUNT - 1) {
                let total_c = graph.color(c).contacts.len();
                if total_c > 0 && (propagate || prep.bounce[c]) {
                    run_verified_color_stage(
                        &mut scratch.awake_states,
                        &scratch.readonly_states,
                        proofs[c].as_ref().ok_or(PhysicsError::InvalidHandle)?,
                        &mut scratch.batches_by_color[c],
                        total_c,
                        &ColorScheduler(scheduler, total_c),
                        min_par_constraints,
                        |slice| {
                            dispatch_simd(prep.simd_level, Restitution2dKernel { slice, pass });
                        },
                    )?;
                }
            }
            for oc in &mut scratch.overflow_contacts {
                restitution_overflow_2d(
                    oc,
                    &mut scratch.awake_states,
                    &scratch.readonly_states,
                    pass,
                );
            }
        }
    }

    // 3. Store converged warm-start impulses back with software subnormal flush & `+0.0` canon.
    for color_batches in &scratch.batches_by_color {
        for batch in color_batches {
            for lane in 0..(batch.lane_count as usize) {
                let ci = batch.contact_indices[lane] as usize;
                let contact = &mut contacts[ci];
                contact.last_h = prep.h;
                contact.manifold.rolling_impulse = flush_subnormal_f32(batch.rolling_impulse[lane]);
                let mut total_n = 0.0f32;
                let mut max_app = 0.0f32;
                for p_idx in 0..(contact.manifold.point_count as usize).min(2) {
                    let pt = &batch.points[p_idx];
                    let mp = &mut contact.manifold.points[p_idx];
                    mp.normal_impulse = flush_subnormal_f32(pt.normal_impulse[lane]);
                    mp.tangent_impulse = flush_subnormal_f32(pt.tangent_impulse[lane]);
                    total_n += pt.total_normal_impulse[lane];
                    max_app = max_f32(max_app, -pt.rel_vel[lane]);
                }
                contact.total_normal_impulse = flush_subnormal_f32(total_n);
                contact.max_approach_speed = flush_subnormal_f32(max_app);
            }
        }
    }
    for oc in &scratch.overflow_contacts {
        let contact = &mut contacts[oc.contact_index as usize];
        contact.last_h = prep.h;
        contact.manifold.rolling_impulse = flush_subnormal_f32(oc.rolling_impulse);
        let mut total_n = 0.0f32;
        let mut max_app = 0.0f32;
        for p_idx in 0..(oc.point_count as usize) {
            let mp = &mut contact.manifold.points[p_idx];
            mp.normal_impulse = flush_subnormal_f32(oc.normal_impulse[p_idx]);
            mp.tangent_impulse = flush_subnormal_f32(oc.tangent_impulse[p_idx]);
            total_n += oc.total_normal_impulse[p_idx];
            max_app = max_f32(max_app, -oc.rel_vel[p_idx]);
        }
        contact.total_normal_impulse = flush_subnormal_f32(total_n);
        contact.max_approach_speed = flush_subnormal_f32(max_app);
    }
    for color in 0..GRAPH_COLOR_COUNT {
        for &ji in &graph.color(color).joints {
            joints[ji as usize].last_h = prep.h;
        }
    }
    scratch.pins.store(joints, scheduler)?;
    for color in &scratch.joint_colors {
        color.store(joints);
    }
    for pj in &scratch.overflow_joints {
        pj.store_into(&mut joints[pj.joint_index as usize]);
    }
    Ok(prep.post_warm_digest)
}
