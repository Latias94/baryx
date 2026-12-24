//! Scalar rows use the rigid pack's color occupancy and substep clock.
use super::*;
use rollback::reserve;

struct Velocities<'a, P> {
    entries: &'a mut [Entry<P>],
    targets: &'a mut [[f64; 6]],
    awake: &'a mut [BodyState3d],
    late: &'a mut [(BodyId, BodyState3d)],
}
impl<P: WorldPos3> Velocities<'_, P> {
    fn state(&mut self, i: usize) -> &mut BodyState3d {
        if i < self.awake.len() {
            &mut self.awake[i]
        } else {
            &mut self.late[i - self.awake.len()].1
        }
    }
    fn velocity(&mut self, end: End, angular: bool) -> Res<Vec3> {
        match end {
            End::Link { tree, link, point } => {
                let t = &self.entries[tree].tree;
                if angular {
                    Ok(t.link_velocity(link)?.angular)
                } else {
                    t.link_velocity_at_point(link, point)
                }
            }
            End::Body { index, arm, .. } => {
                let Some(i) = index else {
                    return Ok(Vec3::ZERO);
                };
                let v = self.state(i);
                Ok(if angular {
                    v.ang_vel
                } else {
                    v.lin_vel + v.ang_vel.cross(arm)
                })
            }
        }
    }
    fn inverse(&mut self, end: End, n: Vec3, angular: bool) -> Res<f32> {
        match end {
            End::Link { tree, link, point } => {
                let t = &mut self.entries[tree].tree;
                if angular {
                    t.angular_response(link, n)
                } else {
                    t.link_impulse_response(link, point, n)
                }
            }
            End::Body {
                arm, mass, inertia, ..
            } => {
                let torque = if angular { n } else { arm.cross(n) };
                Ok(torque.dot(inertia.mul_vec3(torque))
                    + if angular { 0. } else { n.dot(product(mass, n)) })
            }
        }
    }
    fn apply(&mut self, end: End, p: Vec3, t: Vec3) -> Res {
        if p == Vec3::ZERO && t == Vec3::ZERO {
            return Ok(());
        }
        match end {
            End::Link { tree, link, point } => {
                let model = &mut self.entries[tree].tree;
                model.apply_external_impulse(link, point, p, t)?;
                let m = t + (point - model.link_world_pose(0)?.p).cross(p);
                for (x, v) in self.targets[tree]
                    .iter_mut()
                    .zip([m.x, m.y, m.z, p.x, p.y, p.z])
                {
                    *x += v as f64;
                }
            }
            End::Body {
                index: Some(i),
                arm,
                mass,
                inertia,
                ..
            } => {
                let v = self.state(i);
                v.lin_vel += product(mass, p);
                v.ang_vel += inertia.mul_vec3(arm.cross(p) + t);
                finite(v.lin_vel.is_finite() && v.ang_vel.is_finite())?;
            }
            _ => {}
        }
        Ok(())
    }
}
fn capped(v: Vec3, limit: f32) -> Vec3 {
    if v.length_squared() > limit * limit {
        v.normalize_or_zero() * limit
    } else {
        v
    }
}
impl Row {
    fn relative<P: WorldPos3>(&self, v: &mut Velocities<'_, P>, angular: bool) -> Res<Vec3> {
        Ok(v.velocity(self.ends[0], angular)? - v.velocity(self.ends[1], angular)?)
    }
    fn inverse<P: WorldPos3>(&self, v: &mut Velocities<'_, P>, n: Vec3, angular: bool) -> Res<f32> {
        Ok(v.inverse(self.ends[0], n, angular)? + v.inverse(self.ends[1], -n, angular)?)
    }
    fn apply<P: WorldPos3>(&self, v: &mut Velocities<'_, P>, p: Vec3, t: Vec3) -> Res {
        v.apply(self.ends[0], p, t)?;
        v.apply(self.ends[1], -p, -t)
    }
    fn warm<P: WorldPos3>(&mut self, v: &mut Velocities<'_, P>, cfg: SolverConfig, h: f32) -> Res {
        let n = self.cache.n;
        let speed = self.relative(v, false)?.dot(n);
        self.target = if self.gap > 0. {
            -self.gap / h
        } else {
            min_f32(
                cfg.max_contact_push_speed,
                max_zero_f32(-self.gap - cfg.linear_slop) * 0.2 / h,
            )
        };
        if self.gap <= cfg.linear_slop && speed < -cfg.restitution_threshold {
            self.target = max_f32(self.target, -speed * self.bounce);
            if let Some((_, approach)) = &mut self.hit {
                *approach = -speed;
            }
        }
        self.apply(
            v,
            n * self.cache.lambda + self.cache.tangent,
            self.cache.angular,
        )
    }
    fn solve<P: WorldPos3>(&mut self, v: &mut Velocities<'_, P>) -> Res {
        let n = self.cache.n;
        let k = self.inverse(v, n, false)?;
        if k <= 0. {
            return Ok(());
        }
        let old = self.cache.lambda;
        let new = max_zero_f32(old + (self.target - self.relative(v, false)?.dot(n)) / k);
        self.apply(v, n * (new - old), Vec3::ZERO)?;
        self.cache.lambda = new;
        let slip = self.relative(v, false)? + self.conveyor;
        let t = slip - n * n.dot(slip);
        let dir = (-t).normalize_or_zero();
        let mut next = self.cache.tangent;
        if dir != Vec3::ZERO
            && let k = self.inverse(v, dir, false)?
            && k > 0.
        {
            next -= t * (1. / k);
        }
        next = capped(next, new * self.friction);
        self.apply(v, next - self.cache.tangent, Vec3::ZERO)?;
        self.cache.tangent = next;
        if self.roll > 0. || self.spin > 0. || self.cache.angular != Vec3::ZERO {
            let w = self.relative(v, true)?;
            let twist = w.dot(n);
            let roll = w - n * twist;
            let mut spin = self.cache.angular.dot(n);
            let mut drag = self.cache.angular - n * spin;
            let dir = (-roll).normalize_or_zero();
            if self.roll > 0.
                && dir != Vec3::ZERO
                && let k = self.inverse(v, dir, true)?
                && k > 0.
            {
                drag -= roll * (1. / k);
            }
            if self.spin > 0.
                && let k = self.inverse(v, if twist > 0. { -n } else { n }, true)?
                && k > 0.
            {
                spin -= twist / k;
            }
            let next = capped(drag, new * self.roll)
                + n * clamp_f32(spin, -new * self.spin, new * self.spin);
            self.apply(v, Vec3::ZERO, next - self.cache.angular)?;
            self.cache.angular = next;
        }
        Ok(())
    }
}
impl<P: WorldPos3> World3dCore<P> {
    pub(in crate::world) fn tree_substeps(&self, dt: f32) -> Res<u32> {
        let s = &self.s;
        let extra = s
            .sets
            .awake_set
            .sims
            .iter()
            .map(|b| b.steps)
            .chain(s.links.iter().map(|l| l.desc.extra_substeps))
            .fold(s.config.extra_substeps, u32::max);
        let base = s.config.substeps + extra;
        let mut split = 1;
        for e in &s.trees.entries {
            split = split.max(e.tree.subdivisions(dt / base as f32, s.gravity)? as u32);
        }
        Ok(base * split)
    }

    pub(in crate::world) fn preflight_trees(&mut self, dt: f32) -> Res {
        self.s.trees.late.clear();
        let steps = self.tree_substeps(dt)?;
        let t = &mut self.s.trees;
        t.steps = steps;
        t.h = dt / t.steps as f32;
        reserve(&mut t.targets, t.entries.len())?;
        Ok(())
    }
    pub(in crate::world) fn wake_tree_contacts(&mut self) -> Res {
        for i in 0..self.s.trees.rows.len() {
            for end in self.s.trees.rows[i].ends {
                if let End::Body { id, .. } = end
                    && self.s.slot(id)?.set_index >= FIRST_SLEEPING_SET
                {
                    self.wake_body(id)?;
                }
            }
        }
        Ok(())
    }
    // Late arrivals use scratch velocities until the verified rigid pack releases
    // its dense indices. Migrate their islands before CCD and sleep evaluation.
    pub(in crate::world) fn commit_tree_wakes(&mut self) -> Res {
        for i in 0..self.s.trees.late.len() {
            let (id, v) = self.s.trees.late[i];
            self.wake_body(id)?;
            let j = self.s.slot(id)?.local_index as usize;
            self.s.sets.awake_set.states[j] = v;
        }
        self.s.trees.late.clear();
        Ok(())
    }
}
impl<P: WorldPos3> State<P> {
    pub(in crate::world) fn prepare_trees(&mut self, graph: &ConstraintGraph) -> Res {
        let t = &mut self.trees;
        t.order.clear();
        t.targets.clear();
        reserve(&mut t.order, t.rows.len())?;
        reserve(&mut t.cache, t.rows.len())?;
        if !t.rows.is_empty() {
            graph.copy_into(&mut t.graph);
        }
        t.late
            .try_reserve(t.rows.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        let count = self.sets.awake_set.states.len();
        for (i, r) in t.rows.iter_mut().enumerate() {
            let mut owners = [SolverOwner::Rigid(0); 2];
            let mut len = 0;
            for end in &mut r.ends {
                owners[len] = match end {
                    End::Link { tree, .. } => t.entries[*tree].id.solver_owner(),
                    End::Body { id, index, .. } => {
                        let slot = *self.slots.get(id.index as usize).ok_or(BAD)?;
                        if slot.set_index == SET_AWAKE {
                            *index = Some(slot.local_index as usize);
                            if slot.body_type() != BodyType::Dynamic {
                                continue;
                            }
                            SolverOwner::Rigid(slot.local_index)
                        } else if slot.set_index >= FIRST_SLEEPING_SET {
                            let j = if let Some(j) = t.late.iter().position(|v| v.0 == *id) {
                                j
                            } else {
                                t.late.push((*id, BodyState3d::default()));
                                t.late.len() - 1
                            };
                            *index = Some(count + j);
                            SolverOwner::Rigid((count + j) as u32)
                        } else {
                            continue;
                        }
                    }
                };
                len += 1;
            }
            let color = t.graph.try_reserve_color_owners(&owners[..len])?;
            let stage = match color {
                OVERFLOW_COLOR_INDEX if len == 2 => DYNAMIC_COLOR_COUNT,
                c if c >= DYNAMIC_COLOR_COUNT => c + 1,
                c => c,
            };
            t.order.push((stage, i));
            if self.config.enable_warm_starting
                && let Ok(k) = t.cache.binary_search_by_key(&r.cache.key, |c| c.key)
                && t.cache[k].n.dot(r.cache.n) > 0.99
            {
                let old = t.cache[k];
                r.cache.lambda = old.lambda;
                r.cache.tangent = capped(
                    old.tangent - r.cache.n * old.tangent.dot(r.cache.n),
                    r.friction * old.lambda,
                );
                r.cache.angular = old.angular;
            }
        }
        t.order.sort_unstable();
        for e in &mut t.entries {
            t.targets.push(e.tree.begin_contacts(t.h, self.gravity)?);
        }
        Ok(())
    }
}
impl<P: WorldPos3> Trees<P> {
    pub(in crate::world) fn run_until(
        &mut self,
        cursor: &mut usize,
        stage: usize,
        states: &mut [BodyState3d],
        cfg: SolverConfig,
        warm: bool,
    ) -> Res {
        let mut v = Velocities {
            entries: &mut self.entries,
            targets: &mut self.targets,
            awake: states,
            late: &mut self.late,
        };
        while let Some(&(s, i)) = self.order.get(*cursor)
            && s < stage
        {
            if warm {
                self.rows[i].warm(&mut v, cfg, self.h)?;
            } else {
                self.rows[i].solve(&mut v)?;
            }
            *cursor += 1;
        }
        Ok(())
    }
    pub(in crate::world) fn finish(&mut self, events: &mut StepEvents) -> Res {
        for (e, &target) in self.entries.iter_mut().zip(&self.targets) {
            e.tree.end_contacts(self.h, target)?;
        }
        for (_, v) in &mut self.late {
            v.delta_pos += v.lin_vel * self.h;
            let speed = v.ang_vel.length();
            if speed > 0. {
                v.delta_rot = (Quat::from_axis_angle(v.ang_vel * (1. / speed), speed * self.h)
                    * v.delta_rot)
                    .normalize();
            }
        }
        self.cache.clear();
        for r in &self.rows {
            self.cache.push(r.cache);
            if let Some(([body_a, body_b], approach_speed)) = r.hit
                && approach_speed > 0.
                && r.cache.lambda > 0.
            {
                let [shape_a, shape_b] = r.cache.key.0;
                events.contacts.push(ContactEvent {
                    body_a,
                    body_b,
                    shape_a,
                    shape_b,
                    kind: ContactEventKind::Hit {
                        normal_impulse: r.cache.lambda,
                        approach_speed,
                    },
                });
            }
        }
        Ok(())
    }
}
