//! Substep execution loop and post-substep finalization for the 2D TGS Soft solver.

use super::contact::{PushContacts2dKernel, SolveContacts2dKernel, WarmStart2dKernel};
use super::integrate::{PositionKernel, integrate_sweep_2d};
use super::restitution::{CONTACT_EPS, Restitution2dKernel, RestitutionPass, prepare_impact_wave};
use super::*;

#[derive(Clone, Copy)]
enum ContactPass {
    Solve(Pass),
    Restitution(RestitutionPass),
}

struct ContactStages<'a> {
    config: &'a SolverConfig,
    pairs: &'a ColorPairs,
}
impl ContactStages<'_> {
    fn run(
        &self,
        gang: &mut SolverGang<'_>,
        prep: &PreparedStep2d,
        scratch: &mut ScratchSolver2d,
        stage: ActiveStage,
        pass: ContactPass,
    ) -> Result<(), PhysicsError> {
        let ActiveStage {
            start,
            end,
            static_a,
            static_b,
            contacts,
            ..
        } = stage;
        if contacts == 0 {
            return Ok(());
        }
        let serial = matches!(
            stage.color,
            ColorStage::DynamicOverflow | ColorStage::StaticOverflow
        );
        if end <= start {
            return Err(PhysicsError::InvalidHandle);
        }
        let chunk = if serial { 1 } else { end - start };
        let total = if serial { 1 } else { contacts };
        let inline_floor = if scratch.batches.len() * WIDE >= 128 {
            COLOR_TAIL_INLINE
        } else {
            COLOR_INLINE
        };
        let cutoff = self.config.min_parallel_color_constraints.max(inline_floor);
        // The block solves carry more arithmetic than a warm start. Express
        // both grains in logical rows, independent of pool width and ISA.
        let grain = match pass {
            ContactPass::Solve(Pass::Warm) => CONTACT_GRAIN,
            _ => 24,
        };
        for (offset, first) in (start..end).step_by(chunk).enumerate() {
            let span = first..first + chunk;
            let proof = self
                .pairs
                .contacts
                .stage_proof(stage.proof_start + offset)
                .ok_or(PhysicsError::InvalidHandle)?;
            match pass {
                ContactPass::Restitution(pass) => {
                    gang.for_each_color(
                        &mut scratch.awake_states,
                        &scratch.readonly_states,
                        &proof,
                        &mut scratch.impacts[span],
                        total,
                        cutoff,
                        grain,
                        |slice| {
                            dispatch_simd(
                                prep.simd_level,
                                Restitution2dKernel {
                                    slice,
                                    pass,
                                    batches: &scratch.batches,
                                },
                            )
                        },
                    )?;
                }
                ContactPass::Solve(pass) => gang.for_each_color(
                    &mut scratch.awake_states,
                    &scratch.readonly_states,
                    &proof,
                    &mut scratch.batches[span],
                    total,
                    cutoff,
                    grain,
                    |slice| match pass {
                        Pass::Warm => dispatch_simd(
                            prep.simd_level,
                            WarmStart2dKernel {
                                slice,
                                static_a,
                                static_b,
                            },
                        ),
                        Pass::Push => dispatch_simd(
                            prep.simd_level,
                            PushContacts2dKernel {
                                cold: &scratch.cold,
                                slice,
                                static_a,
                                static_b,
                                inv_h: prep.inv_h,
                                max_push_speed: self.config.max_contact_push_speed,
                            },
                        ),
                        Pass::Relax => dispatch_simd(
                            prep.simd_level,
                            SolveContacts2dKernel {
                                cold: &scratch.cold,
                                slice,
                                static_a,
                                static_b,
                                inv_h: prep.inv_h,
                            },
                        ),
                    },
                )?,
            }
        }
        Ok(())
    }
}

/// Executes a contiguous substep range `range` (e.g. `0..substeps` or pull-step chunks) with
/// bit-identical results regardless of how the range is partitioned.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_2d_substep_range(
    prep: &mut PreparedStep2d,
    range: core::ops::Range<u32>,
    config: &SolverConfig,
    _bodies: &mut crate::world::BodyStore<impl crate::WorldPos2>,
    _graph: &ConstraintGraph,
    scratch: &mut ScratchSolver2d,
    pairs_by_color: &ColorPairs,
    custom: &mut crate::world::custom::Custom2d,
    scheduler: &dyn TaskScheduler,
) -> Result<(), PhysicsError> {
    solve_2d_substep_range_in(
        prep,
        range,
        config,
        scratch,
        pairs_by_color,
        custom,
        scheduler,
        None,
    )
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_2d_substep_range_in(
    prep: &mut PreparedStep2d,
    range: core::ops::Range<u32>,
    config: &SolverConfig,
    scratch: &mut ScratchSolver2d,
    pairs_by_color: &ColorPairs,
    custom: &mut crate::world::custom::Custom2d,
    scheduler: &dyn TaskScheduler,
    session: Option<&mut SolverGang<'_>>,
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
    };
    let contacts = ContactStages {
        config,
        pairs: pairs_by_color,
    };
    let h = prep.h;
    let contacts_only = !scratch.plan.has_joints && custom.is_empty();
    let step_index = prep.step_index;
    let substeps = prep.substeps;

    use crate::world::custom::CustomStage;
    // A color cannot have more live constraints than dynamic endpoints.
    // Do not start a resident session if every possible stage is inline.
    let scheduler: &dyn TaskScheduler =
        if scratch.awake_states.len() < config.min_parallel_color_constraints.max(COLOR_INLINE) {
            &crate::InlineScheduler
        } else {
            scheduler
        };
    let run = |gang: &mut SolverGang<'_>| {
        if !scratch.batches.is_empty() {
            gang.use_contiguous_ranges();
        }
        for substep in range {
            if !config.enable_warm_starting {
                for batch in &mut scratch.batches {
                    batch.rolling_impulse = [0.0; WIDE];
                    let count = batch.point_count();
                    for pt in &mut batch.points[..count] {
                        pt.normal_impulse = [0.0; WIDE];
                        pt.tangent_impulse = [0.0; WIDE];
                    }
                }
                if scratch.plan.has_joints {
                    scratch.pins.clear_impulses();
                    for color in &mut scratch.joint_colors {
                        color.clear_impulses();
                    }
                    for pj in &mut scratch.overflow_joints {
                        pj.clear_substep_impulses();
                    }
                }
            }

            // 2a. Integrate velocities (gravity + forces + Padé damping + 1e-20 subnormal flush).
            let count = scratch.awake_states.len();
            let grain = if count < config.min_parallel_color_constraints.max(384) {
                count.max(1)
            } else if count >= 2048 {
                256
            } else {
                64
            };
            // Velocity updates are cheaper than normalization and angular travel.
            let velocity_grain = if count < 768 { count.max(1) } else { grain };
            gang.for_each_dense(&mut scratch.awake_states, velocity_grain, |base, states| {
                for (st, step) in states.iter_mut().zip(&scratch.velocity[base..]) {
                    step.apply(st);
                }
            })?;

            // Custom rows close each partition, even on a cold start (prepare only).
            let mut run_pass = |gang: &mut SolverGang<'_>,
                                scratch: &mut ScratchSolver2d,
                                prep: &PreparedStep2d,
                                pass: Pass|
             -> Result<(), PhysicsError> {
                let solve = config.enable_warm_starting || !matches!(pass, Pass::Warm);
                if contacts_only {
                    if solve {
                        for index in 0..scratch.plan.stages.len() {
                            contacts.run(
                                gang,
                                prep,
                                scratch,
                                scratch.plan.stages[index],
                                ContactPass::Solve(pass),
                            )?;
                        }
                    }
                    return Ok(());
                }
                for index in 0..scratch.plan.stages.len() {
                    let bucket = scratch.plan.stages[index];
                    let color = bucket.color;
                    let ground = color == ColorStage::StaticOverflow;
                    let spill = ground || color == ColorStage::DynamicOverflow;
                    if solve {
                        if bucket.joints != 0 {
                            match color {
                                ColorStage::Dynamic(c) | ColorStage::Static(c) => {
                                    stage.run(gang, scratch, c, &pairs_by_color.joints, pass)?
                                }
                                _ => stage.overflow(scratch, pass, ground, bucket.joints),
                            }
                        }
                        contacts.run(gang, prep, scratch, bucket, ContactPass::Solve(pass))?;
                    }
                    if spill && !custom.is_empty() {
                        let phase = match pass {
                            Pass::Warm => CustomStage::Warm,
                            Pass::Push => CustomStage::Push,
                            Pass::Relax => CustomStage::Relax,
                        };
                        custom.run(
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            step_index,
                            substep,
                            phase,
                            config.enable_warm_starting,
                            ground,
                        )?;
                    }
                }
                Ok(())
            };
            run_pass(gang, scratch, prep, Pass::Warm)?;
            if config.enable_determinism_log && substep == 0 {
                let mut h_warm = CanonicalHasher::new("baryx.stage2d.v1");
                h_warm.push_u64(step_index);
                for st in &scratch.awake_states {
                    let _ = h_warm.push_vec2(st.lin_vel);
                    let _ = h_warm.push_f32(st.ang_vel);
                }
                prep.post_warm_digest = h_warm.finalize();
            }

            for _ in 0..=config.extra_solver_iterations {
                run_pass(gang, scratch, prep, Pass::Push)?;
            }

            // 2d. Integrate positions. Reduce the exact static sweep predicate
            // while displacement, angular travel and body inputs are still hot.
            use core::sync::atomic::{AtomicBool, Ordering};
            let check_motion = substep + 1 == substeps
                && !scratch.need_sweep
                && scratch.fast_static == Some(false);
            let fast = AtomicBool::new(false);

            let max_ang_bullet = prep.max_ang_speed_bullet;
            let max_ang_normal = prep.max_ang_speed_normal;
            gang.for_each_dense_triple(
                &mut scratch.awake_states,
                &mut scratch.awake_travel,
                &mut scratch.awake_allow_fast_rot,
                grain,
                |base, states, travel, fast_rot| {
                    for (st, step) in states.iter_mut().zip(&scratch.velocity[base..]) {
                        integrate::limit_velocity(st, step.limits);
                    }
                    let chunk_fast = dispatch_simd(
                        prep.simd_level,
                        PositionKernel {
                            sweep: check_motion.then(|| &scratch.velocity[base..]),
                            states,
                            travel,
                            fast: fast_rot,
                            h,
                            normal: max_ang_normal,
                            bullet: max_ang_bullet,
                        },
                    );
                    if chunk_fast {
                        fast.store(true, Ordering::Relaxed);
                    }
                },
            )?;
            if fast.into_inner() {
                scratch.fast_static = Some(true);
            }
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

            for _ in 0..=config.extra_solver_iterations {
                run_pass(gang, scratch, prep, Pass::Relax)?;
            }
            if prep.bounce && config.enable_restitution_propagation {
                // Sample the converged impulse once per substep. Warm starts and
                // intermediate iterations must not count as separate compressions.
                for (batch, impact) in scratch.batches.iter().zip(&mut scratch.impacts) {
                    for (p, hit) in batch.points[..batch.point_count()]
                        .iter()
                        .zip(&mut impact.points)
                    {
                        for i in 0..batch.lane_count as usize {
                            if p.separation[i] <= CONTACT_EPS {
                                hit.compression[i] += p.normal_impulse[i];
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    };
    match session {
        Some(gang) => run(gang),
        None => run_solver_gang(scheduler, run),
    }
}

/// Finalizes post-substep restitution, custom impulse storage,
/// and warm-start writeback to contacts and joints.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_2d_step(
    prep: &PreparedStep2d,
    config: &SolverConfig,
    bodies: &mut crate::world::BodyStore<impl crate::WorldPos2>,
    contacts: &mut [ContactRecord2d],
    joints: &mut [JointRecord2d],
    _graph: &ConstraintGraph,
    scratch: &mut ScratchSolver2d,
    pairs_by_color: &ColorPairs,
    custom: &mut crate::world::custom::Custom2d,
    scheduler: &dyn TaskScheduler,
) -> Result<[u8; 32], PhysicsError> {
    finish_2d_step_in(
        prep,
        config,
        bodies,
        contacts,
        joints,
        scratch,
        pairs_by_color,
        custom,
        scheduler,
        None,
    )
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_2d_step_in(
    prep: &PreparedStep2d,
    config: &SolverConfig,
    bodies: &mut crate::world::BodyStore<impl crate::WorldPos2>,
    contacts: &mut [ContactRecord2d],
    joints: &mut [JointRecord2d],
    scratch: &mut ScratchSolver2d,
    pairs_by_color: &ColorPairs,
    custom: &mut crate::world::custom::Custom2d,
    scheduler: &dyn TaskScheduler,
    mut session: Option<&mut SolverGang<'_>>,
) -> Result<[u8; 32], PhysicsError> {
    use crate::world::custom::CustomStage;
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
        custom.clear_impulses();
    }

    // 2f. Revisit inelastic neighbors as well as the original impacts.
    let propagate = config.enable_restitution_propagation;
    if prep.bounce {
        for (impact, batch) in scratch.impacts.iter_mut().zip(&scratch.batches) {
            for (hit, point) in impact
                .points
                .iter_mut()
                .zip(&batch.points[..batch.point_count()])
            {
                hit.total_normal_impulse = point.total_normal_impulse;
            }
        }
        let wave = propagate
            && prepare_impact_wave(
                scratch,
                bodies,
                contacts,
                joints,
                config.restitution_threshold,
            );
        let stages = ContactStages {
            config,
            pairs: pairs_by_color,
        };
        let passes = if propagate {
            config.restitution_iterations.max(1)
        } else {
            1
        };
        let scheduler: &dyn TaskScheduler =
            if contacts.len() < config.min_parallel_color_constraints.max(COLOR_INLINE) {
                &crate::InlineScheduler
            } else {
                scheduler
            };
        let mut rebound = |gang: &mut SolverGang<'_>| {
            for pass in 0..(passes + u32::from(wave)) {
                let pass = RestitutionPass {
                    threshold: config.restitution_threshold,
                    propagate,
                    unwind: wave && pass == 0,
                    inv_h: prep.inv_h,
                };
                for index in 0..scratch.plan.stages.len() {
                    stages.run(
                        gang,
                        prep,
                        scratch,
                        scratch.plan.stages[index],
                        ContactPass::Restitution(pass),
                    )?;
                }
            }
            Ok(())
        };
        match session.as_deref_mut() {
            Some(gang) => rebound(gang)?,
            None => run_solver_gang(scheduler, rebound)?,
        }
    }

    // 3. Store converged warm-start impulses back with software subnormal flush & `+0.0` canon.
    let grain = if contacts.len() < config.min_parallel_color_constraints.max(384) {
        contacts.len().max(1)
    } else {
        128
    };
    let store = |base: usize, records: &mut [ContactRecord2d]| {
        for (contact, &address) in records.iter_mut().zip(&scratch.plan.reverse[base..]) {
            if address == usize::MAX {
                continue;
            }
            let batch = &scratch.batches[address / WIDE];
            let impact = &scratch.impacts[address / WIDE];
            let lane = address % WIDE;
            contact.last_h = contact.mass_scale.cache_step(prep.h);
            contact.mass_scale = Default::default();
            contact.manifold.rolling_impulse = flush_subnormal_f32(batch.rolling_impulse[lane]);
            let mut total_n = 0.0f32;
            let mut max_app = 0.0f32;
            for p_idx in 0..(contact.manifold.point_count as usize).min(2) {
                let pt = &batch.points[p_idx];
                let mp = &mut contact.manifold.points[p_idx];
                mp.normal_impulse = flush_subnormal_f32(pt.normal_impulse[lane]);
                mp.tangent_impulse = flush_subnormal_f32(pt.tangent_impulse[lane]);
                let hit = &impact.points[p_idx];
                total_n += if prep.bounce {
                    hit.total_normal_impulse[lane]
                } else {
                    pt.total_normal_impulse[lane]
                };
                max_app = max_f32(max_app, -hit.rel_vel[lane]);
            }
            contact.total_normal_impulse = flush_subnormal_f32(total_n);
            contact.max_approach_speed = flush_subnormal_f32(max_app);
        }
    };
    if let Some(gang) = session {
        gang.for_each_dense(contacts, grain, store)?;
    } else {
        baryx_core::disjoint::for_each_dense_chunk(
            contacts,
            grain,
            baryx_core::scheduler::TaskKind::SolverGang,
            scheduler,
            store,
        )?;
    }
    if scratch.plan.has_joints {
        scratch.pins.store(
            joints,
            scheduler,
            config.min_parallel_color_constraints,
            prep.h,
        )?;
        for color in &scratch.joint_colors {
            color.store(joints, prep.h);
        }
        for pj in &scratch.overflow_joints {
            joints[pj.joint_index as usize].last_h = prep.h;
            pj.store_into(&mut joints[pj.joint_index as usize]);
        }
    }
    Ok(prep.post_warm_digest)
}
