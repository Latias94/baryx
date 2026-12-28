//! Substep execution loop and post-substep finalization for the 2D TGS Soft solver.

use super::contact::{PushContacts2dKernel, SolveContacts2dKernel, WarmStart2dKernel};
use super::integrate::{integrate_dynamic_position_2d, integrate_sweep_2d};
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
    scheduler: &'a dyn TaskScheduler,
}
impl ContactStages<'_> {
    fn run(
        &self,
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
        let batches = &mut scratch.batches_by_color[index];
        let serial = matches!(
            stage,
            ColorStage::DynamicOverflow | ColorStage::StaticOverflow
        );
        let chunk = if serial { 1 } else { batches.len() };
        let total = if serial { 1 } else { count };
        for (offset, rows) in batches.chunks_mut(chunk).enumerate() {
            let proof = self
                .pairs
                .contacts
                .stage_proof(prep.proof_start[index] + offset)
                .ok_or(PhysicsError::InvalidHandle)?;
            run_verified_color_stage(
                &mut scratch.awake_states,
                &scratch.readonly_states,
                &proof,
                rows,
                total,
                &ColorScheduler(self.scheduler, total),
                self.config.min_parallel_color_constraints,
                |slice| match pass {
                    ContactPass::Solve(Pass::Warm) => {
                        dispatch_simd(prep.simd_level, WarmStart2dKernel { slice })
                    }
                    ContactPass::Solve(Pass::Push) => dispatch_simd(
                        prep.simd_level,
                        PushContacts2dKernel {
                            slice,
                            inv_h: prep.inv_h,
                            max_push_speed: self.config.max_contact_push_speed,
                        },
                    ),
                    ContactPass::Solve(Pass::Relax) => dispatch_simd(
                        prep.simd_level,
                        SolveContacts2dKernel {
                            slice,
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
        scheduler,
    };
    let h = prep.h;
    let gravity = prep.gravity;
    let step_index = prep.step_index;
    let substeps = prep.substeps;

    use crate::world::custom::CustomStage;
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
        let grain = if count < config.min_parallel_color_constraints.max(2048) {
            count.max(1)
        } else {
            256
        };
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

        // Custom rows close each partition, even on a cold start (prepare only).
        let mut run_pass = |scratch: &mut ScratchSolver2d,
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
                                stage.run(scratch, c, &pairs_by_color.joints, pass)?
                            }
                            _ => stage.overflow(scratch, pass, ground, bucket.joints.len()),
                        }
                    }
                    contacts.run(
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
        run_pass(scratch, prep, Pass::Warm)?;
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
            run_pass(scratch, prep, Pass::Push)?;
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
                for (offset, ((st, path), &allow_fast)) in states
                    .iter_mut()
                    .zip(travel)
                    .zip(&fast_rot[base..])
                    .enumerate()
                {
                    let max_ang = if allow_fast {
                        max_ang_bullet
                    } else {
                        max_ang_normal
                    };
                    let b = &bodies[scratch.dynamic_awake_bodies[base + offset] as usize];
                    apply_limits(st, b);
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

        for _ in 0..=config.extra_solver_iterations {
            run_pass(scratch, prep, Pass::Relax)?;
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
        }
    }
    Ok(())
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
            scheduler,
        };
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
            for (i, (color, bucket)) in graph.ordered_color_stages().enumerate() {
                stages.run(
                    prep,
                    scratch,
                    i,
                    color,
                    bucket.contacts.len(),
                    ContactPass::Restitution(pass),
                )?;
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
    for (_, bucket) in graph.ordered_color_stages() {
        for &ji in &bucket.joints {
            joints[ji as usize].last_h = prep.h;
        }
    }
    scratch
        .pins
        .store(joints, scheduler, config.min_parallel_color_constraints)?;
    for color in &scratch.joint_colors {
        color.store(joints);
    }
    for pj in &scratch.overflow_joints {
        pj.store_into(&mut joints[pj.joint_index as usize]);
    }
    Ok(prep.post_warm_digest)
}
