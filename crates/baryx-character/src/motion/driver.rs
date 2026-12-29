//! One borrowed query epoch. Each operation shares the controller's scratch and
//! publishes contacts only when its candidate can be committed.
use super::{Rotation, Scene, Scratch};
use crate::state::*;

pub(crate) trait CharacterSpace<'a, V: Vector, P: Position<V>>: Scene<V, P> {
    type Effects;
    fn finish(&mut self, position: P, dt: f32) -> Result<Self::Effects>;
    type Shape: 'a;
    fn select(&mut self, shape: &'a Self::Shape);
    fn bottom(&self, shape: &Self::Shape, up: V) -> f32;
    fn center(shape: &Self::Shape) -> V;
}

/// A successful step still needs proxy validation before publication.
pub(crate) struct Solved<V, P, R, E = ()> {
    pub state: Runtime<V, P>,
    pub rotation: R,
    effects: E,
}

impl<V: Vector, P, R, E> Solved<V, P, R, E> {
    pub fn publish(
        self,
        state: &mut Runtime<V, P>,
        rotation: &mut R,
        scratch: &mut Scratch<V, P>,
        active: &mut ActiveContacts<V, P>,
    ) -> E {
        scratch.commit_contacts(active);
        *state = self.state;
        *rotation = self.rotation;
        self.effects
    }
}

pub(crate) struct Motion<'a, V: Vector, P: Position<V>, S: CharacterSpace<'a, V, P>> {
    pub cfg: Tuning<V>,
    pub state: &'a mut Runtime<V, P>,
    pub scene: S,
    pub profiles: &'a [Profile<S::Shape>],
    pub active: &'a mut ActiveContacts<V, P>,
    pub scratch: &'a mut Scratch<V, P>,
}

impl<'a, V: Vector, P: Position<V>, S: CharacterSpace<'a, V, P>> Motion<'a, V, P, S> {
    // A refresh preserves the current support. A shape or rotation trial must
    // first pass clearance, then rebuild support at the new pose.
    fn stage_pose(
        &mut self,
        mut next: Runtime<V, P>,
        clearance: Option<f32>,
        dt: Option<f32>,
        listener: &mut impl CharacterContactListener<V, P>,
    ) -> Result<Option<Runtime<V, P>>> {
        if let Some(depth) = clearance {
            finite(depth.is_finite())?;
            check(depth >= 0.)?;
        }
        let cfg = self.cfg;
        let scene = &mut self.scene;
        self.scratch.stage_contacts(|pending, scratch| {
            scratch.ignored_contacts.clear();
            pending.clear();
            next.max_hits_exceeded = super::contacts::gather_contacts(
                cfg,
                next.position,
                0.,
                None,
                None,
                dt,
                scene,
                listener,
                scratch,
                pending,
            )?;
            if clearance.is_some_and(|depth| super::probes::too_deep(&scratch.reduced, depth)) {
                return Ok(None);
            }
            let old = next.grounded_support();
            let velocity = next.velocity + next.carry();
            let (world, grounded) = if clearance.is_some() {
                next.detach();
                (velocity, old.is_some())
            } else {
                (velocity.clean(), next.ground == GroundState::OnGround)
            };
            let jumping = next.velocity.dot(cfg.up) > super::DEPART_DEADBAND;
            super::ground::classify_ground(
                cfg, &mut next, world, grounded, jumping, scene, scratch, None, pending,
            );
            if clearance.is_some()
                && !old
                    .zip(next.grounded_support())
                    .is_some_and(|(a, b)| a.body == b.body)
            {
                next.velocity = (world - next.carry()).clean();
            }
            finite(next.velocity.finite() && (next.velocity + next.carry()).finite())?;
            pending.canonicalize();
            Ok(Some(next))
        })
    }

    fn commit(&mut self, state: Runtime<V, P>) {
        self.scratch.commit_contacts(self.active);
        *self.state = state;
    }

    pub fn refresh(mut self, listener: &mut impl CharacterContactListener<V, P>) -> Result {
        if let Some(next) = self.stage_pose(*self.state, None, None, listener)? {
            self.commit(next);
        }
        Ok(())
    }

    pub fn stairs(
        mut self,
        displacement: V,
        listener: &mut impl CharacterContactListener<V, P>,
    ) -> Result<bool> {
        finite(displacement.length_squared().is_finite())?;
        if !super::stair_preconditions(self.cfg, *self.state, displacement) {
            return Ok(false);
        }
        let position = self.state.position;
        let Some((position, hit)) = super::stairs(
            self.cfg,
            position,
            displacement,
            &mut self.scene,
            listener,
            self.scratch,
        )?
        else {
            return Ok(false);
        };
        let mut next = Runtime {
            position,
            ..*self.state
        };
        super::install_ground(self.cfg, &mut next, self.active, hit, &self.scene, listener)?;
        *self.state = next;
        Ok(true)
    }

    pub fn snap(mut self, listener: &mut impl CharacterContactListener<V, P>) -> Result<bool> {
        super::stick_to_floor(self.cfg, self.state, self.active, &mut self.scene, listener)
    }

    pub fn ledge(
        mut self,
        forward: V,
        settings: LedgeProbeSettings,
    ) -> Result<Option<LedgeHit<V, P>>> {
        super::probe_ledge(
            self.cfg,
            *self.state,
            forward,
            settings,
            &mut self.scene,
            self.scratch,
        )
    }

    pub fn solve(
        mut self,
        state: Runtime<V, P>,
        dt: f32,
        gravity: V,
        settings: UpdateSettings,
        listener: &mut impl CharacterContactListener<V, P>,
    ) -> Result<Solved<V, P, S::Rotation, S::Effects>> {
        let cfg = self.cfg;
        let scene = &mut self.scene;
        let state = self.scratch.stage_contacts(|pending, scratch| {
            super::step(
                cfg, state, pending, dt, gravity, settings, scene, listener, scratch,
            )
        })?;
        Ok(Solved {
            state,
            rotation: scene.rotation(),
            effects: scene.finish(state.position, dt)?,
        })
    }

    fn foot_delta(&self, current: &S::Shape, target: &S::Shape) -> V {
        let up = self.cfg.up;
        if up == V::ZERO {
            V::ZERO
        } else {
            up * (self.scene.bottom(current, up) - self.scene.bottom(target, up))
        }
    }

    pub fn stage_shape(
        mut self,
        id: CharacterShapeId,
        depth: f32,
        dt: Option<f32>,
        listener: &mut impl CharacterContactListener<V, P>,
    ) -> Result<Option<Runtime<V, P>>> {
        let target = id.resolve(self.profiles)?;
        let mut candidate = *self.state;
        if self.cfg.up != V::ZERO {
            let shift = self.foot_delta(candidate.profile.resolve(self.profiles)?, target);
            candidate.position = candidate.position.shifted(shift);
        }
        candidate.proxy_shape_dirty |= candidate.profile != id;
        candidate.profile = id;
        self.scene.select(target);
        self.stage_pose(candidate, Some(depth), dt, listener)
    }

    pub fn check_rotation(mut self, depth: f32) -> Result<bool> {
        let Some(state) =
            self.stage_pose(*self.state, Some(depth), None, &mut DefaultContactListener)?
        else {
            return Ok(false);
        };
        self.commit(state);
        Ok(true)
    }

    pub fn switch(
        mut self,
        id: CharacterShapeId,
        max_offset: f32,
        depth: f32,
    ) -> Result<Option<V>> {
        let target = id.resolve(self.profiles)?;
        let current = self.state.profile.resolve(self.profiles)?;
        let rotation = self.scene.rotation();
        let foot = self.foot_delta(current, target).clean();
        let center = rotation
            .apply(S::center(target) - S::center(current))
            .clean();
        let origin = self.state.position;
        let base = origin.shifted(foot);
        let candidate = Runtime {
            position: base,
            profile: id,
            proxy_shape_dirty: self.state.proxy_shape_dirty || self.state.profile != id,
            ..*self.state
        };
        // Always test the centered fit, even if unreachable. Its blocking contacts
        // seed the deterministic clearance search. Other unreachable fits are skipped.
        let attempt = |trial: &mut Self, offset: Option<V>| -> Result<Option<Runtime<V, P>>> {
            let (position, delta) = match offset {
                None => (base, foot + center),
                Some(offset) => (base.shifted(offset), foot + offset + center),
            };
            let reachable = super::can_reach_shape_switch(
                trial.cfg,
                origin,
                position,
                delta.clean(),
                |use_target, start, delta| {
                    trial
                        .scene
                        .select(if use_target { target } else { current });
                    super::can_reach_offset(trial.cfg, start, delta, &mut trial.scene)
                },
            )?;
            if !reachable && offset.is_some() {
                return Ok(None);
            }
            trial.scene.select(target);
            let fit = trial.stage_pose(
                Runtime {
                    position,
                    ..candidate
                },
                Some(depth),
                None,
                &mut DefaultContactListener,
            )?;
            Ok(fit.filter(|_| reachable))
        };
        if let Some(state) = attempt(&mut self, None)? {
            self.commit(state);
            return Ok(Some(V::ZERO));
        }
        if max_offset <= self.cfg.tolerance * 0.5 {
            return Ok(None);
        }
        let mut offsets = [V::ZERO; 64];
        let count = super::generate_clearance_offsets(
            self.cfg,
            rotation,
            max_offset,
            &self.scratch.reduced,
            &mut offsets,
        );
        for &offset in &offsets[..count] {
            if let Some(state) = attempt(&mut self, Some(offset))? {
                self.commit(state);
                return Ok(Some(offset));
            }
        }
        Ok(None)
    }
}
