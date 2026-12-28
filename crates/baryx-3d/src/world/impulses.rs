//! Two-phase point impulses across rigid and reduced coordinates.
use super::*;

/// Endpoint of a point velocity, mobility or impulse operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImpulseTarget3d {
    /// Rigid body. Static and kinematic bodies provide prescribed velocities.
    Rigid(BodyId),
    /// Link in a reduced-coordinate tree.
    #[cfg(feature = "articulation")]
    Link(ArticulationLinkId),
}
impl<P: WorldPos3> World3dCore<P> {
    fn enabled_rigid(&self, id: BodyId) -> Res<BodySlot> {
        let slot = self.s.slot(id)?;
        check(slot.set_index != SET_DISABLED)?;
        Ok(slot)
    }
}

/// World-point operations for mixed rigid and reduced-coordinate systems.
/// Import this trait to use the operations on a World3d or World3dF64.
pub trait PointImpulse3d<P: WorldPos3> {
    /// World velocity at a material point of a live, enabled endpoint.
    fn point_velocity_target(&self, target: ImpulseTarget3d, world_point: P) -> Res<Vec3>;
    /// Directional inverse effective mass in kg⁻¹. Normalizes the direction and
    /// reuses the tree's ABA workspace without changing physical state.
    fn point_impulse_response_target(
        &mut self,
        target: ImpulseTarget3d,
        world_point: P,
        direction: Vec3,
    ) -> Res<f32>;
    /// Read-only mobility for published queries. Reuse scratch across calls.
    #[cfg(feature = "articulation")]
    fn point_impulse_response_target_with_scratch(
        &self,
        target: ImpulseTarget3d,
        world_point: P,
        direction: Vec3,
        scratch: &mut crate::articulation::ArticulationResponseScratch,
    ) -> Res<f32>;
    /// Atomically apply two (target, world point, linear impulse, angular impulse)
    /// loads. Both impulses are signed by the caller. Prescribed rigid supports
    /// absorb reactions. Loads sharing a tree enter a single coupled ABA solve.
    fn apply_paired_impulse(
        &mut self,
        a: (ImpulseTarget3d, P, Vec3, Vec3),
        b: (ImpulseTarget3d, P, Vec3, Vec3),
    ) -> Res;
}
impl<P: WorldPos3> PointImpulse3d<P> for World3dCore<P> {
    fn point_velocity_target(&self, target: ImpulseTarget3d, world_point: P) -> Res<Vec3> {
        finite(valid_pos(world_point))?;
        match target {
            ImpulseTarget3d::Rigid(id) => {
                self.enabled_rigid(id)?;
                self.try_velocity_at_point(id, world_point)
            }
            #[cfg(feature = "articulation")]
            ImpulseTarget3d::Link(id) => self.s.trees.point_velocity(id, world_point),
        }
    }
    fn point_impulse_response_target(
        &mut self,
        target: ImpulseTarget3d,
        world_point: P,
        direction: Vec3,
    ) -> Res<f32> {
        match target {
            ImpulseTarget3d::Rigid(id) => {
                self.enabled_rigid(id)?;
                self.try_inverse_mass_at_point(id, world_point, direction)
            }
            #[cfg(feature = "articulation")]
            ImpulseTarget3d::Link(id) => {
                self.s.trees.live_link(id)?;
                finite(direction.is_finite())?;
                self.articulation_link_impulse_response(
                    id,
                    world_point,
                    direction.normalize_or_zero(),
                )
            }
        }
    }
    #[cfg(feature = "articulation")]
    fn point_impulse_response_target_with_scratch(
        &self,
        target: ImpulseTarget3d,
        world_point: P,
        direction: Vec3,
        scratch: &mut crate::articulation::ArticulationResponseScratch,
    ) -> Res<f32> {
        match target {
            ImpulseTarget3d::Rigid(id) => {
                self.enabled_rigid(id)?;
                self.try_inverse_mass_at_point(id, world_point, direction)
            }
            ImpulseTarget3d::Link(id) => {
                self.s.trees.live_link(id)?;
                finite(direction.is_finite())?;
                self.articulation_link_impulse_response_with_scratch(
                    id,
                    world_point,
                    direction.normalize_or_zero(),
                    scratch,
                )
            }
        }
    }
    fn apply_paired_impulse(
        &mut self,
        a: (ImpulseTarget3d, P, Vec3, Vec3),
        b: (ImpulseTarget3d, P, Vec3, Vec3),
    ) -> Res {
        let mut rigid = [None; 2];
        #[cfg(feature = "articulation")]
        let mut links = [None; 2];
        let mut sleeping = false;
        for (i, (target, p, j, k)) in [a, b].into_iter().enumerate() {
            finite(valid_pos(p) && j.is_finite() && k.is_finite())?;
            match target {
                ImpulseTarget3d::Rigid(id) => {
                    let slot = self.enabled_rigid(id)?;
                    if slot.body_type() != BodyType::Dynamic {
                        continue;
                    }
                    sleeping |= slot.set_index >= FIRST_SLEEPING_SET;
                    let sim = self.s.sim(slot);
                    let r = sim.rigid(slot.locked_axes().0);
                    let mut state = self.s.state(slot);
                    if i == 1
                        && a.0 == target
                        && let Some((_, prev)) = rigid[0].take()
                    {
                        state = prev;
                    }
                    state.lin_vel += product(j, r.inv_mass);
                    state.ang_vel += r.inv_i.mul_vec3(p.sub_to_f32(sim.com()).cross(j) + k);
                    finite(state.lin_vel.is_finite() && state.ang_vel.is_finite())?;
                    state.lin_vel = state.lin_vel.flush_subnormal();
                    state.ang_vel = state.ang_vel.flush_subnormal();
                    rigid[i] = Some((id, state));
                }
                #[cfg(feature = "articulation")]
                ImpulseTarget3d::Link(id) => {
                    links[i] = Some((self.s.trees.live_link(id)?, (id.1, p, j, k)))
                }
            }
        }
        #[cfg(feature = "articulation")]
        {
            if let [Some((i, x)), Some((j, y))] = links
                && i == j
            {
                self.s.trees.stage_impulses(i, x, Some(y))?;
                links[1] = None;
            } else {
                for (tree, load) in links.into_iter().flatten() {
                    self.s.trees.stage_impulses(tree, load, None)?;
                }
            }
        }
        self.broad.wakes.clear();
        self.broad
            .wakes
            .bodies
            .extend(rigid.iter().flatten().map(|x| x.0));
        self.preflight_wakes()?;
        if sleeping {
            // Waking a slab edits proxies and contact ownership. Protect those
            // topology edits without copying the world on the awake hot path.
            self.transaction(Self::commit_wakes)?;
        } else {
            self.commit_wakes()?;
        }
        for (id, state) in rigid.into_iter().flatten() {
            let slot = self.s.slot(id)?;
            self.s.sets.awake_set.states[slot.local_index as usize] = state;
        }
        #[cfg(feature = "articulation")]
        for (tree, _) in links.into_iter().flatten() {
            self.s.trees.commit_impulses(tree);
        }
        Ok(())
    }
}
