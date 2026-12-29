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
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        gang: &mut SolverGang<'_>,
        prep: &PreparedStep2d,
        scratch: &mut ScratchSolver2d,
        index: usize,
        stage: ColorStage,
        count: usize,
        pass: ContactPass,
    ) -> Result<(), PhysicsError> {
        if count == 0 {
            return Ok(());
        }
        let batches = &mut scratch.batches[scratch.plan.spans[index].clone()];
        let static_a = scratch.plan.static_a[index];
        let static_b = scratch.plan.static_b[index];
        let serial = matches!(
            stage,
            ColorStage::DynamicOverflow | ColorStage::StaticOverflow
        );
        if batches.is_empty() {
            return Err(PhysicsError::InvalidHandle);
        }
        let chunk = if serial { 1 } else { batches.len() };
        let total = if serial { 1 } else { count };
        for (offset, rows) in batches.chunks_mut(chunk).enumerate() {
            let proof = self
                .pairs
                .contacts
                .stage_proof(scratch.plan.proof_start[index] + offset)
                .ok_or(PhysicsError::InvalidHandle)?;
            gang.for_each_color(
                &mut scratch.awake_states,
                &scratch.readonly_states,
                &proof,
                rows,
                total,
                self.config.min_parallel_color_constraints.max(COLOR_INLINE),
                CONTACT_GRAIN,
                |slice| match pass {
                    ContactPass::Solve(Pass::Warm) => dispatch_simd(
                        prep.simd_level,
                        WarmStart2dKernel {
                            slice,
                            static_a,
                            static_b,
                        },
                    ),
                    ContactPass::Solve(Pass::Push) => dispatch_simd(
                        prep.simd_level,
                        PushContacts2dKernel {
                            slice,
                            static_a,
                            static_b,
                            inv_h: prep.inv_h,
                            max_push_speed: self.config.max_contact_push_speed,
                        },
                    ),
                    ContactPass::Solve(Pass::Relax) => dispatch_simd(
                        prep.simd_level,
                        SolveContacts2dKernel {
                            slice,
                            static_a,
                            static_b,
                            inv_h: prep.inv_h,
                        },
                    ),
                    ContactPass::Restitution(pass) => {
                        dispatch_simd(prep.simd_level, Restitution2dKernel { slice, pass })
                    }
                },
            )?;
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
    bodies: &mut crate::world::BodyStore<impl crate::WorldPos2>,
    graph: &ConstraintGraph,
    scratch: &mut ScratchSolver2d,
    pairs_by_color: &ColorPairs,
    custom: &mut crate::world::custom::Custom2d,
    scheduler: &dyn TaskScheduler,
) -> Result<(), PhysicsError> {
    solve_2d_substep_range_in(
        prep,
        range,
        config,
        bodies,
        graph,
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
    bodies: &mut crate::world::BodyStore<impl crate::WorldPos2>,
    graph: &ConstraintGraph,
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
    let gravity = prep.gravity;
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
                    for pt in &mut batch.points {
                        pt.normal_impulse = [0.0; WIDE];
                        pt.tangent_impulse = [0.0; WIDE];
                    }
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
            let grain = if count < config.min_parallel_color_constraints.max(384) {
                count.max(1)
            } else if count >= 2048 {
                256
            } else {
                64
            };
            gang.for_each_dense(&mut scratch.awake_states, grain, |base, states| {
                for (st, &id) in states.iter_mut().zip(&scratch.dynamic_awake_bodies[base..]) {
                    integrate_velocity_2d(st, &bodies[id as usize], gravity, h);
                }
            })?;

            // Custom rows close each partition, even on a cold start (prepare only).
            let mut run_pass = |gang: &mut SolverGang<'_>,
                                scratch: &mut ScratchSolver2d,
                                prep: &PreparedStep2d,
                                pass: Pass|
             -> Result<(), PhysicsError> {
                for (i, (color, bucket)) in graph.ordered_color_stages().enumerate() {
                    let ground = color == ColorStage::StaticOverflow;
                    let spill = ground || color == ColorStage::DynamicOverflow;
                    if config.enable_warm_starting || !matches!(pass, Pass::Warm) {
                        if !bucket.joints.is_empty() {
                            match color {
                                ColorStage::Dynamic(c) | ColorStage::Static(c) => {
                                    stage.run(gang, scratch, c, &pairs_by_color.joints, pass)?
                                }
                                _ => stage.overflow(scratch, pass, ground, bucket.joints.len()),
                            }
                        }
                        contacts.run(
                            gang,
                            prep,
                            scratch,
                            i,
                            color,
                            bucket.contacts.len(),
                            ContactPass::Solve(pass),
                        )?;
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

            // 2d. Integrate positions.

            let max_ang_bullet = prep.max_ang_speed_bullet;
            let max_ang_normal = prep.max_ang_speed_normal;
            gang.for_each_dense_triple(
                &mut scratch.awake_states,
                &mut scratch.awake_travel,
                &mut scratch.awake_allow_fast_rot,
                grain,
                |base, states, travel, fast_rot| {
                    if scratch.invariants.is_empty() {
                        for (st, &id) in
                            states.iter_mut().zip(&scratch.dynamic_awake_bodies[base..])
                        {
                            apply_limits(st, &bodies[id as usize]);
                        }
                    } else {
                        for (st, info) in states.iter_mut().zip(&scratch.invariants[base..]) {
                            integrate::limit_velocity(st, info.limits);
                        }
                    }
                    dispatch_simd(
                        prep.simd_level,
                        PositionKernel {
                            states,
                            travel,
                            fast: fast_rot,
                            h,
                            normal: max_ang_normal,
                            bullet: max_ang_bullet,
                        },
                    );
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

            for _ in 0..=config.extra_solver_iterations {
                run_pass(gang, scratch, prep, Pass::Relax)?;
            }
            if config.enable_restitution_propagation {
                // Sample the converged impulse once per substep. Warm starts and
                // intermediate iterations must not count as separate compressions.
                for batch in &mut scratch.batches {
                    for p in &mut batch.points {
                        for i in 0..batch.lane_count as usize {
                            if p.separation[i] <= CONTACT_EPS {
                                p.compression[i] += p.normal_impulse[i];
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
    graph: &ConstraintGraph,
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
        graph,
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
    graph: &ConstraintGraph,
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
                for (i, (color, bucket)) in graph.ordered_color_stages().enumerate() {
                    stages.run(
                        gang,
                        prep,
                        scratch,
                        i,
                        color,
                        bucket.contacts.len(),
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
            let lane = address % WIDE;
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
    Ok(prep.post_warm_digest)
}
