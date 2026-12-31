//! Execute ordered user rows against private rigid candidates and live tree supports.
use super::*;

impl Rigid {
    pub(in crate::world) fn stage_wrench(&mut self, linear: Vec3, torque: Vec3) -> Res {
        self.state.lin_vel += product(self.inv_mass, linear);
        self.state.ang_vel += self.inv_i.mul_vec3(torque);
        finite(self.state.lin_vel.is_finite() && self.state.ang_vel.is_finite())
    }
}
impl Custom {
    #[allow(clippy::too_many_arguments)]
    pub fn run<P: WorldPos3>(
        &mut self,
        #[cfg(feature = "articulation")] trees: &mut Trees<P>,
        states: &mut [BodyState3d],
        sims: &[BodySim3d<P>],
        tick: u64,
        step: u32,
        iter: u32,
        phase: Stage,
        warm: bool,
        ground: bool,
    ) -> Res {
        for &(static_pass, _, _, index) in &self.order {
            let b = &mut self.blocks[index];
            if static_pass != ground || step >= b.steps || iter >= b.iters {
                continue;
            }
            if b.invalid(states) {
                b.clear();
                continue;
            }
            for e in &mut b.ends {
                if e.slot.set_index == SET_AWAKE {
                    let i = e.slot.local_index as usize;
                    let mut sim = sims[i];
                    sim.rotation = states[i].delta_rot * sim.rotation;
                    e.rigid = sim.rigid(e.slot.locked_axes().0);
                    e.rigid.state = states[i];
                }
            }
            let count = b.count;
            b.candidate.resize(count, ConstraintRow::default());
            b.candidate[..count].copy_from_slice(&b.rows[..count]);
            #[cfg(feature = "articulation")]
            if !b.links.resolved.is_empty() {
                if b.links
                    .resolved
                    .iter()
                    .any(|&(tree, _)| !trees.support_awake(tree) || trees.support_blocked(tree))
                {
                    b.clear();
                    continue;
                }
                if matches!(phase, Stage::Warm) {
                    for e in &b.ends {
                        if e.slot.body_type() == BodyType::Dynamic {
                            trees.checkpoint_support_body(e.slot.local_index as usize, states);
                        }
                    }
                }
                if !matches!(phase, Stage::Store) {
                    trees.checkpoint_supports(&b.links.resolved);
                }
            }
            let result = (|| {
                let apply_bias = matches!(phase, Stage::Push);
                match phase {
                    Stage::Warm => {
                        b.object.prepare_substep(
                            &mut ConstraintStageContext::new(
                                tick,
                                step,
                                b.steps,
                                b.h,
                                b.ordinal,
                                apply_bias,
                                &mut b.candidate[..count],
                            )
                            .with_live_supports(&b.live)
                            .with_sleeping_supports(&b.sleeping_passive),
                        );
                        validate(&b.candidate[..count])?;
                        #[cfg(feature = "articulation")]
                        b.report_support_velocities(trees)?;
                        if !warm {
                            b.rows[..count].copy_from_slice(&b.candidate[..count]);
                            b.clear();
                            return Ok(false);
                        }
                        b.object.warm_start(
                            &mut ConstraintStageContext::new(
                                tick,
                                step,
                                b.steps,
                                b.h,
                                b.ordinal,
                                apply_bias,
                                &mut b.candidate[..count],
                            )
                            .with_live_supports(&b.live)
                            .with_sleeping_supports(&b.sleeping_passive),
                        );
                        validate(&b.candidate[..count])?;
                        for i in 0..count {
                            let imp = b.candidate[i].impulse;
                            b.scatter(
                                i,
                                imp,
                                #[cfg(feature = "articulation")]
                                trees,
                            )?;
                        }
                    }
                    Stage::Push | Stage::Relax if b.object.sequential_rows() => {
                        b.before.resize(count, 0.);
                        for i in 0..count {
                            let velocity = b.velocity(
                                i,
                                #[cfg(feature = "articulation")]
                                trees,
                            )?;
                            for j in 0..count {
                                b.before[j] = b.candidate[j].impulse;
                            }
                            b.object.solve_row(
                                i,
                                velocity,
                                &mut ConstraintStageContext::new(
                                    tick,
                                    step,
                                    b.steps,
                                    b.h,
                                    b.ordinal,
                                    apply_bias,
                                    &mut b.candidate[..count],
                                )
                                .with_live_supports(&b.live)
                                .with_sleeping_supports(&b.sleeping_passive),
                            );
                            validate(&b.candidate[..count])?;
                            check(
                                (0..count).all(|j| j == i || b.candidate[j].impulse == b.before[j]),
                            )?;
                            let delta = b.candidate[i].impulse - b.before[i];
                            b.scatter(
                                i,
                                delta,
                                #[cfg(feature = "articulation")]
                                trees,
                            )?;
                        }
                    }
                    Stage::Push | Stage::Relax => {
                        for i in 0..count {
                            let v = b.velocity(
                                i,
                                #[cfg(feature = "articulation")]
                                trees,
                            )?;
                            b.object.row_velocity(i, v);
                        }
                        b.object.solve_rows(
                            &mut ConstraintStageContext::new(
                                tick,
                                step,
                                b.steps,
                                b.h,
                                b.ordinal,
                                apply_bias,
                                &mut b.candidate[..count],
                            )
                            .with_live_supports(&b.live)
                            .with_sleeping_supports(&b.sleeping_passive),
                        );
                        validate(&b.candidate[..count])?;
                        for i in 0..count {
                            let delta = b.candidate[i].impulse - b.rows[i].impulse;
                            b.scatter(
                                i,
                                delta,
                                #[cfg(feature = "articulation")]
                                trees,
                            )?;
                        }
                    }
                    Stage::Store => {
                        #[cfg(feature = "articulation")]
                        b.report_support_velocities(trees)?;
                        b.object.store_impulses(
                            &ConstraintStageContext::new(
                                tick,
                                step,
                                b.steps,
                                b.h,
                                b.ordinal,
                                apply_bias,
                                &mut b.candidate[..count],
                            )
                            .with_live_supports(&b.live)
                            .with_sleeping_supports(&b.sleeping_passive),
                        );
                        validate(&b.candidate[..count])?;
                        return Ok(false);
                    }
                }
                Ok(true)
            })();
            match result {
                Ok(true) => (),
                Ok(false) => continue,
                Err(error) => {
                    #[cfg(feature = "articulation")]
                    if !b.links.resolved.is_empty() && !matches!(phase, Stage::Store) {
                        trees.restore_supports();
                    }
                    b.handle_solver_error(error, states)?;
                    continue;
                }
            }
            b.rows[..count].copy_from_slice(&b.candidate[..count]);
            for e in &b.ends {
                if e.slot.body_type() == BodyType::Dynamic {
                    states[e.slot.local_index as usize] = e.rigid.state;
                }
            }
        }
        Ok(())
    }
}
impl Block {
    #[cfg(feature = "articulation")]
    fn report_support_velocities(&mut self, trees: &Trees<impl WorldPos3>) -> Res {
        if !self.links.resolved.is_empty() {
            for i in 0..self.count {
                let v = self.velocity(i, trees)?;
                self.object.row_velocity(i, v);
            }
        }
        Ok(())
    }
    fn velocity(
        &self,
        i: usize,
        #[cfg(feature = "articulation")] trees: &Trees<impl WorldPos3>,
    ) -> Res<f32> {
        let mut v = 0.;
        for e in &self.ends {
            if e.slot.set_index == SET_AWAKE {
                let (j, k) = self.object.jacobian(i, e.body);
                v += j.dot(e.rigid.state.lin_vel) + k.dot(e.rigid.state.ang_vel);
            }
        }
        #[cfg(feature = "articulation")]
        trees.gather_supports(&self.links.resolved, &mut v, |link| {
            self.object.link_jacobian(i, link)
        })?;
        finite(v.is_finite())?;
        Ok(v)
    }
    fn scatter(
        &mut self,
        i: usize,
        impulse: f32,
        #[cfg(feature = "articulation")] trees: &mut Trees<impl WorldPos3>,
    ) -> Res {
        finite(impulse.is_finite())?;
        for e in &mut self.ends {
            if e.slot.body_type() != BodyType::Dynamic {
                continue;
            }
            let (j, k) = self.object.jacobian(i, e.body);
            e.rigid.stage_wrench(j * impulse, k * impulse)?;
        }
        #[cfg(feature = "articulation")]
        if !self.links.resolved.is_empty() {
            trees.scatter_supports(&self.links.resolved, |link| {
                let (j, k) = self.object.link_jacobian(i, link);
                (j * impulse, k * impulse)
            })?;
        }
        Ok(())
    }
}
