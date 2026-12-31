use super::*;
type Endpoint = ArticulationLoopEndpoint3d;
impl Endpoint {
    fn same_owner(self, other: Self) -> bool {
        match (self, other) {
            (Link(a), Link(b)) => a.0 == b.0,
            _ => self == other,
        }
    }
}
impl Loops {
    fn contains(&self, end: Endpoint) -> bool {
        self.joints
            .iter()
            .any(|j| j.desc.is_active() && j.desc.endpoints.iter().any(|e| e.same_owner(end)))
    }
    pub(in crate::world::trees) fn contains_active_tree(&self, id: ArticulationId) -> bool {
        self.contains(Link(ArticulationLinkId(id, 0)))
    }
    pub(in crate::world::trees) fn retire(&mut self, end: Endpoint) {
        self.joints
            .retain(|j| !j.desc.endpoints.iter().any(|e| e.same_owner(end)));
    }
    pub(in crate::world::trees) fn clear_warm_for(&mut self, end: Endpoint) {
        for j in &mut self.joints {
            if j.desc.endpoints.iter().any(|e| e.same_owner(end)) {
                j.warm = Warm::default();
            }
        }
    }
}
impl<P: WorldPos3> Trees<P> {
    pub(in crate::world) fn retire_loop_body(&mut self, id: BodyId) {
        self.loops.retire(Body(id));
    }
    pub(in crate::world) fn clear_loop_warm_body(&mut self, id: BodyId) {
        self.loops.clear_warm_for(Body(id));
    }
}
impl<P: WorldPos3> World3dCore<P> {
    fn add_loop_wake(&mut self, end: Endpoint) -> Res<bool> {
        match end {
            Link(id) => {
                let tree = self.s.trees.index(id.0)?;
                if !self.broad.wakes.trees.contains(&tree) {
                    self.broad.wakes.trees.push(tree);
                    return Ok(true);
                }
            }
            Body(id) => {
                if !self.broad.wakes.bodies.contains(&id) {
                    self.broad.wakes.bodies.push(id);
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }
    pub(in crate::world::trees) fn wake_attachment(&mut self, desc: ArticulationLoopDesc3d) -> Res {
        self.broad.wakes.clear();
        for end in desc.endpoints {
            self.add_loop_wake(end)?;
            self.collect_loop_component(end)?;
        }
        self.preflight_wakes()?;
        self.commit_wakes()
    }
    pub(in crate::world) fn wake_loop_component(&mut self, end: Endpoint) -> Res {
        if !self.s.trees.loops.contains(end) {
            return Ok(());
        }
        self.broad.wakes.clear();
        self.collect_loop_component(end)?;
        self.preflight_wakes()?;
        self.commit_wakes()
    }
    pub(in crate::world) fn collect_loop_component(&mut self, end: Endpoint) -> Res {
        if !self.s.trees.loops.contains(end) {
            return Ok(());
        }
        self.add_loop_wake(end)?;
        loop {
            let mut changed = false;
            for i in 0..self.articulation_loop_count() {
                let desc = self.s.trees.loops.joints[i].desc;
                if !desc.is_active() {
                    continue;
                }
                let ends = desc.endpoints;
                if ends.iter().any(|&e| match e {
                    Link(l) => self
                        .s
                        .trees
                        .index(l.0)
                        .is_ok_and(|k| self.broad.wakes.trees.contains(&k)),
                    Body(b) => {
                        self.broad.wakes.bodies.contains(&b)
                            && (end == Body(b)
                                || self
                                    .s
                                    .slot(b)
                                    .is_ok_and(|s| s.body_type() == BodyType::Dynamic))
                    }
                }) {
                    for e in ends {
                        changed |= self.add_loop_wake(e)?;
                    }
                }
            }
            if !changed {
                return Ok(());
            }
        }
    }
    fn moving_driver(&self, slot: BodySlot) -> bool {
        let v = self.s.state(slot);
        self.s.sim(slot).target.is_some() || v.lin_vel != Vec3::ZERO || v.ang_vel != Vec3::ZERO
    }
    // Pure persistent loop wake closure before custom support resolution.
    pub(in crate::world) fn close_loop_wakes(&mut self) -> Res {
        if self.articulation_loop_count() == 0 {
            return Ok(());
        }
        loop {
            self.broad.wakes.clear();
            self.collect_active_loops()?;
            if self.broad.wakes.bodies.is_empty() && self.broad.wakes.trees.is_empty() {
                break;
            }
            self.preflight_wakes()?;
            self.commit_wakes()?;
            self.broad.relink = true;
        }
        Ok(())
    }
    // The custom support wake pass repeats until neither graph adds an owner.
    pub(in crate::world) fn collect_active_loops(&mut self) -> Res {
        for i in 0..self.articulation_loop_count() {
            let desc = self.s.trees.loops.joints[i].desc;
            if !desc.is_active() {
                continue;
            }
            let ends = desc.endpoints;
            let mut awake = false;
            let mut sleeper = None;
            for end in ends {
                match end {
                    Link(l) => {
                        let e = self.s.trees.get(l.0)?;
                        if e.sleeping {
                            sleeper = Some(end);
                        } else {
                            awake |= !e.quarantined;
                        }
                    }
                    Body(b) => {
                        let s = self.s.slot(b)?;
                        if s.set_index >= FIRST_SLEEPING_SET {
                            sleeper = Some(end);
                        } else if s.set_index == SET_AWAKE {
                            awake |= s.body_type() == BodyType::Dynamic || self.moving_driver(s);
                        }
                    }
                }
            }
            if awake && let Some(end) = sleeper {
                self.add_loop_wake(end)?;
            }
        }
        Ok(())
    }
    // Wait for the last member's sleep window. Defer zeroing tree velocities
    // until rigid contacts, joints and custom blocks have all voted.
    pub(in crate::world) fn finish_loop_sleep(&mut self, c: SolverConfig) -> Res {
        if self.articulation_loop_count() == 0 || !c.enable_sleeping {
            return Ok(());
        }
        let ready = |t| baryx_core::sleep::sleep_ready(t, c.sleep_time_threshold);
        self.broad.wakes.trees.clear();
        loop {
            let mut changed = false;
            for j in &self.s.trees.loops.joints {
                if !j.desc.is_active() {
                    continue;
                }
                let mut wait = false;
                for end in j.desc.endpoints {
                    match end {
                        Link(l) => {
                            let i = self.s.trees.index(l.0)?;
                            let e = &self.s.trees.entries[i];
                            wait |= e.quarantined
                                || !ready(e.sleep_time)
                                || self.broad.wakes.trees.contains(&i);
                        }
                        Body(b) => {
                            let s = self.s.slot(b)?;
                            if s.set_index == SET_AWAKE {
                                wait |= if s.body_type() == BodyType::Dynamic {
                                    !Self::sleep_eligible(s)
                                        || !self
                                            .islands
                                            .island_of(b.index)
                                            .and_then(|id| self.islands.state(id))
                                            .is_some_and(|(_, t, _, _)| ready(t))
                                } else {
                                    self.moving_driver(s)
                                };
                            }
                        }
                    }
                }
                if wait {
                    for end in j.desc.endpoints {
                        match end {
                            Link(l) => {
                                let i = self.s.trees.index(l.0)?;
                                if !self.broad.wakes.trees.contains(&i) {
                                    self.broad.wakes.trees.push(i);
                                    changed = true;
                                }
                            }
                            Body(b) => {
                                if let Some(id) = self.islands.island_of(b.index)
                                    && let Some((_, t, x, y)) = self.islands.state(id)
                                    && ready(t)
                                {
                                    self.islands.set_state(id, true, 0., x, y);
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let t = &mut self.s.trees;
        for (i, e) in t.entries.iter_mut().enumerate() {
            if !e.sleeping
                && ready(e.sleep_time)
                && !self.broad.wakes.trees.contains(&i)
                && t.loops.contains_active_tree(e.id)
            {
                e.sleeping = true;
                e.tree.zero_velocities();
            }
        }
        self.broad.wakes.trees.clear();
        Ok(())
    }
}
