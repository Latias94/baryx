use super::*;

impl<P: WorldPos3> World3dCore<P> {
    /// Current pose of a live body.
    pub fn body_transform(&self, id: BodyId) -> Option<BodyPose3d<P>> {
        let b = self.s.sim(self.s.slot(id).ok()?);
        Some(BodyPose3d {
            p: b.position,
            q: b.rotation,
        })
    }
    /// Linear and angular velocity.
    pub fn body_velocity(&self, id: BodyId) -> Option<(Vec3, Vec3)> {
        let v = self.s.state(self.s.slot(id).ok()?);
        Some((v.lin_vel, v.ang_vel))
    }
    /// Whether a body belongs to a host-managed static chunk.
    pub fn is_body_mounted(&self, id: BodyId) -> Option<bool> {
        Some(self.s.slot(id).ok()?.flags() & MOUNTED != 0)
    }
    /// Host metadata.
    pub fn body_user_data(&self, id: BodyId) -> Option<u64> {
        self.s.slot(id).ok()?;
        self.s.users.get(id.index as usize).copied()
    }
    /// Membership of the awake set.
    pub fn is_body_awake(&self, id: BodyId) -> Option<bool> {
        Some(self.s.slot(id).ok()?.set_index == SET_AWAKE)
    }

    pub(super) fn slot_mut(&mut self, i: u32) -> Res<&mut BodySlot> {
        self.prepare_query_write();
        pooled(
            &mut self.s.slots,
            i as usize,
            &mut self.pools.cow.body,
            self.limits.is_some(),
        )
    }

    // Split every required shared page before editing topology. A failed split
    // can leave an identical private page, but never a partially edited record.
    pub(super) fn preflight_body(&mut self, id: BodyId) -> Res {
        let s = self.s.slot(id)?;
        if s.body_type() != BodyType::Static && s.set_index != SET_DISABLED && s.shape_count > 1 {
            self.layers
                .aggregates
                .reserve_for(id.index, self.s.finite_children(self.s.sim(s))?)?;
        }
        if self.limits.is_none() {
            return Ok(());
        }
        let mut cursor = self.s.sim(s).head;
        self.slot_mut(id.index)?;
        while let Some(sh) = cursor {
            cursor = self.shape_mut(sh)?.next;
        }
        Ok(())
    }
    pub(super) fn preflight_swap(&mut self, s: BodySlot) -> Res {
        if self.limits.is_none() {
            return Ok(());
        }
        let last = match s.set_index {
            SET_STATIC => self.s.cold.static_set.sims.last(),
            SET_DISABLED => self.s.cold.disabled_set.sims.last(),
            SET_AWAKE => self.s.sets.awake_set.sims.last(),
            _ => None,
        };
        if let Some(b) = last {
            self.slot_mut(b.id.index)?;
        }
        Ok(())
    }
    pub(super) fn preflight_creates(&mut self, count: usize) -> Res {
        self.prepare_query_write();
        if self.limits.is_none() || count == 0 {
            return Ok(());
        }
        for i in next_indices(&self.s.ids.body).take(count) {
            pooled(&mut self.s.slots, i, &mut self.pools.cow.body, true)?;
            pooled(&mut self.s.users, i, &mut self.pools.cow.user, true)?;
        }
        Ok(())
    }
    pub(super) fn preflight_attach(&mut self, id: BodyId, finite: bool) -> Res {
        let slot = self.s.slot(id)?;
        if finite
            && slot.body_type() != BodyType::Static
            && slot.set_index != SET_DISABLED
            && slot.shape_count > 0
        {
            let count = self.s.finite_children(self.s.sim(slot))? + 1;
            self.layers.aggregates.reserve_for(id.index, count)?;
        }
        if self.limits.is_none() {
            return Ok(());
        }
        self.slot_mut(id.index)?;
        let i = next_indices(&self.s.ids.shape).next().ok_or(BAD)?;
        pooled(&mut self.s.shapes, i, &mut self.pools.cow.shape, true)?;
        if slot.set_index >= FIRST_SLEEPING_SET && self.s.sim(slot).sleep > 0. {
            self.preflight_wake(id)?;
        }
        Ok(())
    }
    pub(super) fn put(&mut self, mut s: BodySlot, b: BodySim3d<P>, state: BodyState3d) -> Res {
        let i = b.id.index;
        s.local_index = match s.set_index {
            SET_STATIC => Arc::make_mut(&mut self.s.cold.static_set).push(i, b),
            SET_DISABLED => self.pools.disabled_set_mut(&mut self.s.cold).push(i, b),
            _ => {
                // Moving kinematic endpoints share the component time grid,
                // but remain read-only during impulse scatter.
                self.broad.relink = true;
                if s.body_type() == BodyType::Dynamic {
                    self.islands.try_add_body(i, true)?;
                }
                if s.body_type() == BodyType::Kinematic || s.flags() & body_flags::IS_BULLET != 0 {
                    let index = self.s.continuous.partition_point(|&id| id < b.id);
                    self.s.continuous.insert(index, b.id);
                }
                if Self::sleep_eligible(s)
                    && let Some(count) = &mut self.awake_sleep_eligible_count
                {
                    *count += 1;
                }
                self.awake_multi_shape_count += usize::from(s.shape_count > 1);
                self.s.sets.awake_set.push(i, b, state)
            }
        };
        *self.slot_mut(i)? = s;
        Ok(())
    }
    pub(super) fn take(&mut self, s: BodySlot) -> Res {
        match s.set_index {
            SET_STATIC => {
                Arc::make_mut(&mut self.s.cold.static_set);
            }
            SET_DISABLED => {
                self.pools.disabled_set_mut(&mut self.s.cold);
            }
            _ => {}
        }
        self.take_unique(s)
    }
    fn take_unique(&mut self, s: BodySlot) -> Res {
        let i = s.local_index;
        let swap = match s.set_index {
            SET_STATIC => Arc::get_mut(&mut self.s.cold.static_set)
                .ok_or(BAD)?
                .swap_remove(i),
            SET_DISABLED => Arc::get_mut(&mut self.s.cold.disabled_set)
                .ok_or(BAD)?
                .swap_remove(i),
            _ => {
                let id = self.s.sim(s).id;
                self.islands.remove_body(id.index);
                if let Ok(k) = self.s.continuous.binary_search(&id) {
                    self.s.continuous.remove(k);
                }
                if Self::sleep_eligible(s)
                    && let Some(count) = &mut self.awake_sleep_eligible_count
                {
                    *count -= 1;
                }
                self.awake_multi_shape_count -= usize::from(s.shape_count > 1);
                self.s.sets.awake_set.swap_remove(i)
            }
        };
        if let Some((id, k)) = swap {
            self.slot_mut(id)?.local_index = k;
        }
        Ok(())
    }
    /// Allocate a generational body handle.
    pub fn create_body(&mut self, d: BodyDesc3d<P>) -> Res<BodyId> {
        let rotation = validate_body(&d)?;
        baryx_core::capacity::check_dense_growth(
            self.body_count(),
            1,
            self.limits.map(|v| v.0),
            self.s.ids.body.next_slot(),
        )?;
        self.preflight_creates(1)?;
        let (i, g) = Arc::make_mut(&mut self.s.ids).body.try_alloc()?;
        let id = BodyId::from_raw(i, g);
        let k = i as usize;
        if k >= self.s.slots.len() {
            self.s.slots.push(Default::default());
            self.s.users.push(0);
        }
        *pooled(
            &mut self.s.users,
            k,
            &mut self.pools.cow.user,
            self.limits.is_some(),
        )? = d.user_data;
        let (slot, sim, state) = Self::body_parts(id, d, rotation);
        self.put(slot, sim, state)?;
        if d.start_asleep {
            self.freeze_single(id)?;
        }
        Ok(id)
    }

    pub(super) fn body_parts(
        id: BodyId,
        d: BodyDesc3d<P>,
        rotation: Quat,
    ) -> (BodySlot, BodySim3d<P>, BodyState3d) {
        let mut slot = BodySlot::default();
        slot.set_body_type(d.body_type);
        slot.set_alive(true);
        slot.set_flags(
            (u32::from(d.enable_sleep) * body_flags::ENABLE_SLEEP)
                | (u32::from(d.is_bullet) * body_flags::IS_BULLET),
        );
        let bits = d.locked_axes.0 | if d.fixed_rotation { 56 } else { 0 };
        slot.set_locked_axes(LockedAxes3d(bits));
        slot.set_index = if d.body_type == BodyType::Static {
            SET_STATIC
        } else {
            SET_AWAKE
        };
        (
            slot,
            BodySim3d {
                id,
                position: d.position,
                rotation,
                gravity_scale: flush_subnormal_f32(d.gravity_scale),
                motion: MotionLimits {
                    gyro: d.apply_gyroscopic_force,
                    enhanced_edges: d.enhanced_internal_edge_removal,
                    linear: flush_subnormal_f32(d.max_linear_velocity),
                    angular: flush_subnormal_f32(d.max_angular_velocity),
                },
                linear_damping: flush_subnormal_f32(d.linear_damping),
                angular_damping: flush_subnormal_f32(d.angular_damping),
                steps: d.extra_substeps,
                iters: d.extra_solver_iterations,
                ..Default::default()
            },
            BodyState3d {
                lin_vel: mask(d.linear_velocity, bits),
                ang_vel: mask(d.angular_velocity, bits >> 3),
                ..Default::default()
            },
        )
    }
    // Evaluate the proposed list in its final traversal order, without publishing
    // handles or changing the old mass, cached contacts or proxy tree.
    pub(super) fn proposed_mass(
        &self,
        s: BodySlot,
        ty: BodyType,
        replace: Option<ShapeId>,
        new: Option<&ShapeDesc3d>,
    ) -> Res<(Vec3, f32, SymMat3)> {
        #[cfg(test)]
        MASS_PASSES.set(MASS_PASSES.get() + 1);
        if ty != BodyType::Dynamic {
            return Ok((Vec3::ZERO, 0., SymMat3::ZERO));
        }
        let mut m = 0.;
        let mut center = Vec3::ZERO;
        let mut inertia = SymMat3::ZERO;
        let mut include = |d: &ShapeDesc3d| -> Res {
            if d.shape.is_concave() {
                return Err(PhysicsError::ConcaveDynamicBody);
            }
            if d.is_sensor && d.density == 0. {
                return Ok(());
            }
            let props = d.shape.compute_mass_properties(d.density);
            finite(
                props.mass.is_finite() && finite_tensor(props.inertia) && props.center.is_finite(),
            )?;
            check(props.mass > 0. && props.inv_mass.is_finite())?;

            if d.is_sensor {
                return Ok(());
            }
            let q = d.local_transform.q;
            let c = d.local_transform.p + q.rotate(props.center);
            let total = m + props.mass;
            finite(total.is_finite())?;
            let delta = c - center;
            let ratio = props.mass / total;
            inertia = inertia + SymMat3::rotate_sym(Mat3::from_quat(q), props.inertia);
            if m > 0. {
                inertia = inertia + parallel(delta, m * ratio);
            }
            center += delta * ratio;
            m = total;
            Ok(())
        };
        if replace.is_none()
            && let Some(d) = new
        {
            include(d)?;
        }
        let mut cursor = self.s.sim(s).head;
        while let Some(id) = cursor {
            let sh = self.s.shape(id)?;
            cursor = sh.next;
            if replace == Some(id) {
                if let Some(d) = new {
                    include(d)?;
                }
            } else {
                include(sh.data())?;
            }
        }
        if m == 0. {
            return Ok((center, 0., inertia));
        }
        finite(self.shifted_velocity(s, center).is_finite())?;
        let inv = 1. / m;
        finite(center.is_finite() && finite_tensor(inertia) && inv.is_finite())?;
        let sim = self.s.sim(s);
        finite(valid_pos(sim.position.add_f32(sim.rotation.rotate(center))))?;
        let inverse = inertia.inverse_or_zero();
        finite(finite_tensor(inverse))?;
        check(
            inv > 0.
                && [inertia, inverse]
                    .into_iter()
                    .all(|i| i.xx > 0. && i.yy > 0. && i.zz > 0.),
        )?;
        Ok((center, inv, inertia))
    }
    pub(super) fn reset_links(&mut self, id: BodyId) {
        for l in &mut self.s.links {
            if l.desc.body_a == id || l.desc.body_b == id {
                // Editing mass or fixtures only invalidates warm impulses.
                l.cache = Cache {
                    phase: l.cache.phase,
                    ..Default::default()
                };
            }
        }
    }
    pub(super) fn shifted_velocity(&self, s: BodySlot, center: Vec3) -> Vec3 {
        let b = self.s.sim(s);
        let v = self.s.state(s);
        mask(
            v.lin_vel + v.ang_vel.cross(b.rotation.rotate(center - b.center)),
            s.locked_axes().0,
        )
    }
    pub(super) fn clear_mass_override(&mut self, id: BodyId) {
        if let Ok(i) = self.s.ids.overrides.binary_search_by_key(&id, |x| x.0) {
            Arc::make_mut(&mut self.s.ids).overrides.remove(i);
        }
    }
    pub(super) fn commit_mass(&mut self, s: BodySlot, mass: (Vec3, f32, SymMat3)) {
        let old = self.s.sim(s);
        let changed =
            s.body_type() == BodyType::Dynamic && (old.center, old.inv_mass, old.inertia) != mass;
        let empty = changed && mass.1 == 0.;
        if changed && s.set_index == SET_AWAKE {
            if empty {
                let state = &mut self.s.sets.awake_set.states[s.local_index as usize];
                state.lin_vel = Vec3::ZERO;
                state.ang_vel = Vec3::ZERO;
            } else if old.center != mass.0 {
                self.s.sets.awake_set.states[s.local_index as usize].lin_vel =
                    self.shifted_velocity(s, mass.0);
            }
        }
        let b = self.sim_mut(s);
        if empty {
            b.force = Vec3::ZERO;
            b.torque = Vec3::ZERO;
        }
        (b.center, b.inv_mass, b.inertia) = mass;
        let id = b.id;
        if changed {
            self.s.contacts.reset_body_impulses(id);
        }
        self.reset_links(id);
    }
    pub(super) fn validate_bounds(&self, b: &BodySim3d<P>, d: &ShapeDesc3d) -> Res<Aabb3> {
        if matches!(d.shape.baked(), Shape3d::HalfSpace(_)) || d.shape.is_empty() {
            return Ok(Aabb3::EMPTY);
        }
        let bounds = proxy_bounds(b, d, self.s.config.speculative_distance);
        finite(bounds.min.is_finite() && bounds.max.is_finite())?;
        if !bounds.intersects(bounds) {
            return Err(PhysicsError::DegenerateShape);
        }
        Ok(bounds)
    }
    pub(super) fn validate_pose(&self, b: &BodySim3d<P>, p: P, q: Quat) -> Res {
        let next = BodySim3d {
            position: p,
            rotation: q,
            ..*b
        };
        finite(valid_pos(next.com()))?;
        let mut cursor = b.head;
        while let Some(i) = cursor {
            let sh = self.s.shape(i)?;
            self.validate_bounds(&next, sh.data())?;
            cursor = sh.next;
        }
        Ok(())
    }

    /// Wake bodies overlapping the footprint and contact or joint neighbors of a body.
    pub fn wake_touching(&mut self, id: BodyId) -> Res {
        let slot = self.s.slot(id)?;
        self.collect_static_body(*self.s.sim(slot))?;
        if let Some(supports) = self.broad.supports.get(id.index as usize) {
            self.broad.wakes.bodies.extend_from_slice(supports);
        }
        let neighbors = ::core::iter::once((&self.s.contacts, self.s.links.iter())).chain(
            self.s
                .sets
                .sleeping_directory()
                .iter()
                .flatten()
                .map(|slab| (&slab.contacts, LinkIter::sorted(&slab.joints))),
        );
        for (contacts, joints) in neighbors {
            let pairs = contacts
                .live_pairs()
                .filter(|pair| pair.touching)
                .map(|pair| pair.bodies);
            let links = joints.map(|joint| [joint.desc.body_a, joint.desc.body_b]);
            for [first, second] in pairs.chain(links) {
                if first == id {
                    self.broad.wakes.bodies.push(second);
                } else if second == id {
                    self.broad.wakes.bodies.push(first);
                }
            }
        }
        self.preflight_wakes()?;
        self.commit_wakes()
    }

    /// Retire a body, its joints, and every attached instance.
    pub fn destroy_body(&mut self, id: BodyId) -> Res {
        let slot = self.s.unmounted(id)?;
        self.teardown_with_slot(id, slot)
    }
    // Also used by chunk unmount. Gather the complete write set before
    // changing ownership, waking supports or retiring a single handle.
    pub(super) fn teardown(&mut self, id: BodyId) -> Res {
        self.teardown_with_slot(id, self.s.slot(id)?)
    }
    pub(super) fn teardown_with_slot(&mut self, id: BodyId, slot: BodySlot) -> Res {
        self.solver.invalidate_plan();
        if slot.set_index == SET_STATIC {
            self.collect_static_body(*self.s.sim(slot))?;
        } else {
            self.broad.wakes.clear();
        }
        if let Some(keys) = self.broad.supports.get(id.index as usize) {
            self.broad.wakes.bodies.extend_from_slice(keys);
        }
        #[cfg(feature = "articulation")]
        self.collect_loop_component(ArticulationLoopEndpoint3d::Body(id))?;
        self.broad.wakes.bodies.sort_unstable();
        self.broad.wakes.bodies.dedup();
        if self.limits.is_some() {
            let mut plan = ::core::mem::take(&mut self.pools.plan);
            plan.clear();
            plan.body(&self.s, self.s.sim(slot))?;
            plan.wake(&self.s, slot)?;
            for &key in &self.broad.wakes.bodies {
                plan.wake(&self.s, self.s.slot(key)?)?;
            }
            let tail = match slot.set_index {
                SET_STATIC => self.s.cold.static_set.sims.last(),
                SET_DISABLED => self.s.cold.disabled_set.sims.last(),
                SET_AWAKE => self.s.sets.awake_set.sims.last(),
                // Waking appends the entire island, including the swap tail.
                _ => None,
            };
            if let Some(b) = tail {
                plan.slot(b.id);
            }
            let result = plan.check(self);
            self.pools.plan = plan;
            result?;
        }
        if slot.flags() & MOUNTED != 0 {
            self.slot_mut(id.index)?.set_flags(slot.flags() & !MOUNTED);
        }
        self.commit_wakes()?;
        let slot = if slot.set_index >= FIRST_SLEEPING_SET {
            self.wake_body(id)?;
            self.s.slot(id)?
        } else {
            slot
        };
        self.prepare_shape_edit_ids();
        match slot.set_index {
            SET_STATIC => {
                Arc::make_mut(&mut self.s.cold.static_set);
            }
            SET_DISABLED => {
                self.pools.disabled_set_mut(&mut self.s.cold);
            }
            _ => {}
        }
        self.retire_body_unchecked(id, slot)
    }
    pub(super) fn retire_body_unchecked(&mut self, id: BodyId, slot: BodySlot) -> Res {
        self.retire_contacts(id, None);
        if slot.set_index == SET_STATIC {
            self.static_query.invalidate();
        }
        self.layers.aggregates.clear(id.index);
        // No intermediate compound mass needs to be invertible during teardown.
        let mut cursor = self.s.sim(slot).head;
        while let Some(sh) = cursor {
            cursor = self.s.shape(sh)?.next;
            if let Some(proxy) = self.proxies_by_shape[sh.index as usize].take() {
                let tree = self
                    .layers
                    .edit(ProxyOwner::from_set(slot.set_index), &mut self.broad);
                if tree.proxy(proxy).is_some() {
                    tree.remove_proxy(proxy);
                }
            }
            self.dirty = true;
            let ids = Arc::get_mut(&mut self.s.ids).ok_or(BAD)?;
            if let Ok(i) = ids.planes.binary_search(&sh) {
                ids.planes.remove(i);
                self.broad.planes_changed = true;
            }
            ids.shape.free(sh.index, sh.generation);
            self.s.sensors.register(sh, false);
            self.s.passage.detach(sh, id);
            self.retire_shape_slot(sh)?;
        }
        let mut i = 0;
        while i < self.s.links.len() {
            let j = self.s.links[i];
            if j.desc.body_a == id || j.desc.body_b == id {
                self.unlink(j.desc.body_a, j.desc.body_b);
                Arc::get_mut(&mut self.s.ids)
                    .ok_or(BAD)?
                    .joint
                    .free(j.id.index, j.id.generation);
                self.s.links.remove(i);
                self.broad.link_order = Default::default();
            } else {
                i += 1;
            }
        }
        self.s.links.materialize();
        self.s.remove_move(id);
        self.s.ignored.retire(id);
        let ids = Arc::get_mut(&mut self.s.ids).ok_or(BAD)?;
        ids.overrides.retain(|x| x.0 != id);
        ids.compounds.retire(id);
        #[cfg(feature = "articulation")]
        self.s.trees.retire_loop_body(id);
        self.s.custom.remove_body(id, &mut self.islands);
        self.s.passage.remove_body(id);
        self.take_unique(slot)?;
        *self.slot_mut(id.index)? = Default::default();
        Arc::get_mut(&mut self.s.ids)
            .ok_or(BAD)?
            .body
            .free(id.index, id.generation);
        Ok(())
    }
    pub(super) fn migrate(&mut self, id: BodyId, ty: BodyType, enabled: bool) -> Res {
        self.migrate_inner(id, ty, enabled, false)
    }
    pub(super) fn migrate_inner(
        &mut self,
        id: BodyId,
        ty: BodyType,
        enabled: bool,
        to_events: bool,
    ) -> Res {
        let s = self.s.editable(id)?;
        let b = self.s.sim(s);
        self.validate_pose(b, b.position, b.rotation)?;
        if ty != BodyType::Static && s.body_type() == BodyType::Static {
            let mut cursor = b.head;
            while let Some(id) = cursor {
                let sh = self.s.shape(id)?;
                check(!matches!(sh.data().shape.baked(), Shape3d::HalfSpace(_)))?;
                cursor = sh.next;
            }
        }
        let mass = if ty == s.body_type() {
            None
        } else {
            let calculated = self.proposed_mass(s, ty, None, None)?;
            Some(if ty == BodyType::Dynamic {
                self.s
                    .ids
                    .overrides
                    .iter()
                    .find(|x| x.0 == id)
                    .map_or(calculated, |x| x.1)
            } else {
                calculated
            })
        };
        if enabled
            && ty != BodyType::Static
            && (s.body_type() == BodyType::Static || s.set_index == SET_DISABLED)
        {
            self.layers
                .aggregates
                .reserve_for(id.index, self.s.finite_children(b)?)?;
        }
        let static_change = s.set_index == SET_STATIC || (enabled && ty == BodyType::Static);
        if static_change {
            self.plan_static_body(*b)?;
        }
        self.preflight_body(id)?;
        self.preflight_swap(s)?;
        if static_change {
            self.commit_wakes()?;
        }
        self.invalidate_inner(id, None, to_events)?;
        self.solver.invalidate_plan();
        let mut s = self.s.slot(id)?;
        let mut b = *self.s.sim(s);
        b.target = None;
        if !enabled || ty != BodyType::Dynamic {
            b.clear_forces();
        }
        let st = self.s.state(s);
        self.proxies(s, false)?;
        self.broad.relink |= self.s.custom.participant_changed(id, &mut self.islands);
        self.take(s)?;
        s.set_index = if !enabled {
            SET_DISABLED
        } else if ty == BodyType::Static {
            SET_STATIC
        } else {
            SET_AWAKE
        };
        s.set_body_type(ty);
        self.put(s, b, st)?;
        let s = self.s.slot(id)?;
        #[cfg(feature = "articulation")]
        if !enabled {
            self.s.trees.clear_loop_warm_body(id);
        }
        if let Some(mass) = mass {
            self.commit_mass(s, mass);
        }
        self.proxies(s, true)
    }
    /// Change mobility, preserving the enabled flag.
    pub fn set_body_type(&mut self, id: BodyId, ty: BodyType) -> Res {
        let s = self.s.editable(id)?;
        if s.body_type() == ty {
            return Ok(());
        }
        check(ty != BodyType::Dynamic || !self.s.passage.surfaces.iter().any(|x| x.1 == id))?;
        self.migrate(id, ty, s.set_index != SET_DISABLED)
    }
    /// Park or reactivate a body.
    pub fn set_body_enabled(&mut self, id: BodyId, v: bool) -> Res {
        let s = self.s.editable(id)?;
        if v == (s.set_index != SET_DISABLED) {
            return Ok(());
        }
        self.migrate(id, s.body_type(), v)
    }
    /// Set the six world-space velocity locks.
    pub fn set_body_locked_axes(&mut self, id: BodyId, locks: LockedAxes3d) -> Res {
        check(locks.0 < 64)?;
        if self.s.editable(id)?.locked_axes() == locks {
            return Ok(());
        }
        if self.limits.is_some() {
            self.slot_mut(id.index)?;
        }
        self.wake_body(id)?;
        self.wake_dependents(id)?;
        self.reset_links(id);
        self.solver.invalidate_plan();
        self.slot_mut(id.index)?.set_locked_axes(locks);
        let s = self.s.slot(id)?;
        if s.set_index == SET_AWAKE {
            self.sim_mut(s).target = None;
            let v = &mut self.s.sets.awake_set.states[s.local_index as usize];
            v.lin_vel = mask(v.lin_vel, locks.0);
            v.ang_vel = mask(v.ang_vel, locks.0 >> 3);
        }
        Ok(())
    }
    /// Teleport an origin and clear its previous contact cache.
    pub fn set_body_transform(&mut self, id: BodyId, p: P, q: Quat) -> Res {
        self.sync_body_transform(id, p, q, true)
    }
    /// Apply an authoritative pose. Ordinary motion retains contact history and
    /// records a move without generating a teleport notification.
    pub fn sync_body_transform(&mut self, id: BodyId, p: P, q: Quat, teleported: bool) -> Res {
        finite(valid_pos(p))?;
        let old = self.s.editable(id)?;
        let sim = *self.s.sim(old);
        // A position-only update or teleport notification must leave rotation bits intact.
        let q = if q == sim.rotation {
            sim.rotation
        } else {
            rotation(q)?
        };
        self.validate_pose(&sim, p, q)?;
        #[cfg(feature = "articulation")]
        self.wake_loop_component(ArticulationLoopEndpoint3d::Body(id))?;
        if old.set_index == SET_STATIC {
            self.collect_static_body(sim)?;
            self.append_static_body(BodySim3d {
                position: p,
                rotation: q,
                ..sim
            })?;
            self.preflight_wakes()?;
            self.preflight_body(id)?;
            if !teleported {
                self.collect_body_and_dependents(id);
            }
            self.preflight_wakes()?;
            self.commit_wakes()?;
        }
        if teleported {
            self.invalidate(id, None)?;
        } else if old.set_index != SET_STATIC {
            self.wake_dependents(id)?;
        }
        let s = self.s.slot(id)?;
        let b = self.sim_mut(s);
        b.position = p;
        b.rotation = q;
        b.target = None;
        let com_after = b.com();
        if !self.solver.has_no_phase_joints(&self.s) {
            let travel = com_after.sub_to_f32(sim.com());
            adjust_phases(&mut self.s.links, id, sim.rotation, q, travel);
        }
        // Static platforms have no velocity state, but passage tests still need
        // their pre-sync pose. finish_moves omits them from public move events.
        if s.set_index == SET_AWAKE
            || (s.set_index == SET_STATIC
                && self
                    .s
                    .passage
                    .surfaces
                    .iter()
                    .any(|surface| surface.1 == id))
        {
            self.note_move(&sim, false, false, teleported);
        }
        self.proxies(s, true)
    }
    fn movable_slot(&self, id: BodyId) -> Res<BodySlot> {
        let s = self.s.editable(id)?;
        check(s.set_index == SET_AWAKE || s.set_index >= FIRST_SLEEPING_SET)?;
        Ok(s)
    }
    pub(super) fn movable(&mut self, id: BodyId) -> Res<BodySlot> {
        self.movable_slot(id)?;
        self.wake_body(id)?;
        self.s.slot(id)
    }
    /// Set velocity at the centre of mass.
    pub fn set_body_linear_velocity(&mut self, id: BodyId, v: Vec3) -> Res {
        finite(v.is_finite())?;
        let value = mask(v, self.movable_slot(id)?.locked_axes().0);
        self.wake_body(id)?;
        let s = self.s.slot(id)?;
        self.s.sets.awake_set.states[s.local_index as usize].lin_vel = value;
        Ok(())
    }
    /// Set world angular velocity.
    pub fn set_body_angular_velocity(&mut self, id: BodyId, v: Vec3) -> Res {
        finite(v.is_finite())?;
        let value = mask(v, self.movable_slot(id)?.locked_axes().0 >> 3);
        self.wake_body(id)?;
        let s = self.s.slot(id)?;
        self.s.sets.awake_set.states[s.local_index as usize].ang_vel = value;
        Ok(())
    }
    /// Drive a kinematic body toward a pose using persistent velocity over dt seconds.
    pub fn set_body_target_transform(&mut self, id: BodyId, target: BodyPose3d<P>, dt: f32) -> Res {
        finite(dt.is_finite())?;
        check(dt > 0. && (1. / dt).is_finite())?;
        let s = self.s.editable(id)?;
        check(s.body_type() == BodyType::Kinematic && s.set_index == SET_AWAKE)?;
        let b = self.s.sim(s);
        let (p, q) = self.locked_target(b, s.locked_axes().0, target.p, target.q)?;
        let (v, w) = solver::target_velocity(b, p, q, dt);
        self.set_body_velocity(id, v, w)?;
        self.sim_mut(s).target = None;
        Ok(())
    }
    /// Set the end pose of the next kinematic step.
    pub fn set_kinematic_target(&mut self, id: BodyId, p: P, q: Quat) -> Res {
        let s = self.s.slot(id)?;
        check(s.body_type() == BodyType::Kinematic && s.set_index == SET_AWAKE)?;
        let target = self.locked_target(self.s.sim(s), s.locked_axes().0, p, q)?;
        self.sim_mut(s).target = Some(target);
        Ok(())
    }
    pub(super) fn locked_target(
        &self,
        b: &BodySim3d<P>,
        bits: u8,
        p: P,
        q: Quat,
    ) -> Res<(P, Quat)> {
        finite(valid_pos(p))?;
        let q = rotation(q)?;
        let p = b.position.locked_translation(p, bits);
        let q = if bits & 56 == 0 {
            q
        } else {
            let a = mask(
                b.rotation
                    .rotate(crate::joint::angular_error(b.rotation, q)),
                bits >> 3,
            );
            if a.length_squared() > 1e-20 {
                rotation(Quat::from_axis_angle(a.normalize_or_zero(), a.length()) * b.rotation)?
            } else {
                b.rotation
            }
        };
        finite(valid_pos(p) && p.sub_to_f32(b.position).is_finite())?;
        self.validate_pose(b, p, q)?;
        Ok((p, q))
    }
    /// Discard pending force and torque without waking a sleeping body.
    pub fn clear_body_forces(&mut self, id: BodyId) -> Res {
        let slot = self.s.editable(id)?;
        if slot.set_index == SET_AWAKE {
            self.sim_mut(slot).clear_forces();
        }
        Ok(())
    }
    pub(super) fn load(
        &mut self,
        id: BodyId,
        v: Vec3,
        t: Vec3,
        point: Option<P>,
        instant: bool,
    ) -> Res {
        finite(v.is_finite() && t.is_finite() && point.is_none_or(valid_pos))?;
        let s = self.movable_slot(id)?;
        check(s.body_type() == BodyType::Dynamic)?;
        let b = self.s.sim(s);
        let torque = point.map_or(t, |p| p.sub_to_f32(b.com()).cross(v));
        finite(torque.is_finite())?;
        // Sleeping rows have zero velocity. Validate against that same state
        // before touching the island directory, persistent pages or move log.
        let bits = s.locked_axes().0;
        let (linear, angular) = if instant {
            let r = b.rigid(bits);
            let dl = product(v, r.inv_mass);
            let da = r.inv_i.mul_vec3(torque);
            if dl == Vec3::ZERO && da == Vec3::ZERO {
                return Ok(());
            }
            let st = self.s.state(s);
            (st.lin_vel + dl, st.ang_vel + da)
        } else {
            let force = mask(v, bits);
            let torque = mask(torque, bits >> 3);
            if force == Vec3::ZERO && torque == Vec3::ZERO {
                return Ok(());
            }
            (b.force + force, b.torque + torque)
        };
        finite(linear.is_finite() && angular.is_finite())?;
        self.wake_body(id)?;
        let s = self.s.slot(id)?;
        if instant {
            let st = &mut self.s.sets.awake_set.states[s.local_index as usize];
            st.lin_vel = linear.flush_subnormal();
            st.ang_vel = angular.flush_subnormal();
        } else {
            let b = self.sim_mut(s);
            b.force = linear.flush_subnormal();
            b.torque = angular.flush_subnormal();
        }
        Ok(())
    }
    /// Apply force in world coordinates.
    pub fn apply_force(&mut self, id: BodyId, v: Vec3) -> Res {
        self.load(id, v, Vec3::ZERO, None, false)
    }
    /// Apply force at point in world coordinates.
    pub fn apply_force_at_point(&mut self, id: BodyId, v: Vec3, p: P) -> Res {
        self.load(id, v, Vec3::ZERO, Some(p), false)
    }
    /// Apply torque in world coordinates.
    pub fn apply_torque(&mut self, id: BodyId, v: Vec3) -> Res {
        self.load(id, Vec3::ZERO, v, None, false)
    }
    /// Apply impulse in world coordinates.
    pub fn apply_impulse(&mut self, id: BodyId, v: Vec3) -> Res {
        self.load(id, v, Vec3::ZERO, None, true)
    }
    /// Apply impulse at point in world coordinates.
    pub fn apply_impulse_at_point(&mut self, id: BodyId, v: Vec3, p: P) -> Res {
        self.load(id, v, Vec3::ZERO, Some(p), true)
    }
    /// Apply angular impulse in world coordinates.
    pub fn apply_angular_impulse(&mut self, id: BodyId, v: Vec3) -> Res {
        self.load(id, Vec3::ZERO, v, None, true)
    }
    /// World velocity at a point.
    pub fn velocity_at_point(&self, id: BodyId, p: P) -> Option<Vec3> {
        self.try_velocity_at_point(id, p).ok()
    }
    /// Checked variant distinguishing bad handles and invalid points.
    pub fn try_velocity_at_point(&self, id: BodyId, p: P) -> Res<Vec3> {
        finite(valid_pos(p))?;
        let s = self.s.slot(id)?;
        check(s.set_index != SET_DISABLED && s.flags() & body_flags::QUARANTINED == 0)?;
        let st = self.s.state(s);
        let v = st.lin_vel + st.ang_vel.cross(p.sub_to_f32(self.s.sim(s).com()));
        finite(v.is_finite())?;
        Ok(v)
    }
    /// Effective inverse mass (`kg⁻¹`) along direction `n` at world point `p` (`m`), returning
    /// `None` on invalid handles, zero direction, or non-finite inputs.
    ///
    /// See [`Self::try_inverse_mass_at_point`] for the checked error-reporting variant.
    pub fn inverse_mass_at_point(&self, id: BodyId, p: P, n: Vec3) -> Option<f32> {
        self.try_inverse_mass_at_point(id, p, n).ok()
    }
    /// O(1) world-space center of mass, axis-locked inverse mass vector, and world-space inverse
    /// inertia tensor for a live body (exact match with [`Self::try_inverse_mass_at_point`]).
    ///
    /// Returns `Some((world_com, inv_mass, world_inv_inertia))`, or `None` if `id` is not a
    /// live body handle. Static and kinematic bodies report `Vec3::ZERO` and `SymMat3::ZERO`;
    /// partial or full translation axis locks are already zeroed per component in `inv_mass`,
    /// and `world_inv_inertia` reflects current orientation and rotational axis locks.
    pub fn body_mobility_world(&self, id: BodyId) -> Option<(P, Vec3, SymMat3)> {
        let s = self.s.slot(id).ok()?;
        let b = self.s.sim(s);
        if s.set_index == SET_DISABLED || s.flags() & body_flags::QUARANTINED != 0 {
            return Some((b.com(), Vec3::ZERO, SymMat3::ZERO));
        }
        let r = b.rigid(s.locked_axes().0);
        Some((b.com(), r.inv_mass, r.inv_i))
    }
    /// Checked directional inverse effective mass (`kg⁻¹`) at world point `p` (`m`) along
    /// direction `n` (automatically normalized).
    ///
    /// Computes `nᵀ M⁻¹ n + (r × n)ᵀ I⁻¹ (r × n)` in world coordinates respecting translational
    /// and rotational axis locks. Static and kinematic bodies return `0.0`.
    ///
    /// # Errors
    /// - [`PhysicsError::NonFinite`] if `p`, `n`, or the computed inverse mass is `NaN` or
    ///   infinite.
    /// - [`PhysicsError::InvalidParameter`] if `n` normalizes to zero.
    /// - [`PhysicsError::InvalidHandle`] if `id` is not a live body handle.
    pub fn try_inverse_mass_at_point(&self, id: BodyId, p: P, n: Vec3) -> Res<f32> {
        finite(valid_pos(p) && n.is_finite())?;
        let n = n.normalize_or_zero();
        check(n != Vec3::ZERO)?;
        let s = self.s.slot(id)?;
        let b = self.s.sim(s);
        if s.set_index == SET_DISABLED || s.flags() & body_flags::QUARANTINED != 0 {
            return Ok(0.);
        }
        let r = b.rigid(s.locked_axes().0);
        let t = p.sub_to_f32(b.com()).cross(n);
        let x = n.dot(product(n, r.inv_mass)) + t.dot(r.inv_i.mul_vec3(t));
        finite(x.is_finite())?;
        Ok(x)
    }
}

pub(super) fn valid_pos<P: WorldPos3>(p: P) -> bool {
    p.to_dvec3().sub_to_f32(DVec3::ZERO).is_finite()
}
fn parallel(v: Vec3, m: f32) -> SymMat3 {
    let Vec3 { x, y, z } = v;
    SymMat3 {
        xx: m * (y * y + z * z),
        yy: m * (x * x + z * z),
        zz: m * (x * x + y * y),
        xy: -m * x * y,
        xz: -m * x * z,
        yz: -m * y * z,
    }
}

pub(super) fn validate_body<P: WorldPos3>(d: &BodyDesc3d<P>) -> Res<Quat> {
    finite(
        valid_pos(d.position)
            && d.linear_velocity.is_finite()
            && d.angular_velocity.is_finite()
            && d.linear_damping.is_finite()
            && d.angular_damping.is_finite()
            && d.gravity_scale.is_finite()
            && d.max_linear_velocity.is_finite()
            && d.max_angular_velocity.is_finite(),
    )?;
    check(
        d.max_linear_velocity >= 0.
            && d.max_angular_velocity >= 0.
            && d.linear_damping >= 0.0
            && d.angular_damping >= 0.0
            && d.locked_axes.0 < 64
            && d.extra_substeps <= 64
            && d.extra_solver_iterations <= 64,
    )?;
    check(!d.start_asleep || (d.enable_sleep && d.body_type == BodyType::Dynamic))?;
    rotation(d.rotation)
}

pub(super) fn valid_inertia(i: SymMat3) -> bool {
    let inv = i.inverse_or_zero();
    i.is_positive_definite_f64() && inv.xx > 0. && inv.yy > 0. && inv.zz > 0. && finite_tensor(inv)
}
pub(super) fn finite_tensor(i: SymMat3) -> bool {
    [i.xx, i.xy, i.xz, i.yy, i.yz, i.zz]
        .iter()
        .all(|v| v.is_finite())
}

pub(super) fn next_indices(ids: &IdPool) -> impl Iterator<Item = usize> + '_ {
    let start = if ids.live_count() == ids.high_water_mark() {
        ids.high_water_mark()
    } else {
        0
    };
    ids.generations()
        .iter()
        .enumerate()
        .skip(start)
        .filter_map(|(i, &g)| (g != 0 && g & 1 == 0).then_some(i))
        .chain(ids.high_water_mark()..)
}
pub(super) fn pooled<'a, T: Clone + Default, const N: usize>(
    v: &'a mut PagedCowVec<T, N>,
    i: usize,
    pool: &mut CowPagePool<T, N>,
    hard: bool,
) -> Res<&'a mut T> {
    if hard {
        v.try_get_mut_pooled(i, pool)?
            .ok_or(PhysicsError::CapacityExceeded)
    } else {
        v.get_mut_pooled(i, pool).ok_or(BAD)
    }
}

#[cfg(test)]
extern crate std;
#[cfg(test)]
std::thread_local! {static MASS_PASSES: ::core::cell::Cell<usize>=const{::core::cell::Cell::new(0)};}
#[test]
fn compound_and_cell_single_mass_pass() {
    let mut w = World3d::new();
    let d = BodyDesc3d::dynamic_at(Vec3::ZERO);
    let id = w.create_body(d).unwrap();
    let mut compound = MutableCompoundShape3d::new();
    let mut shapes = Vec::new();
    for i in 0..16 {
        let s = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
        let tf = Transform3 {
            p: Vec3::X * i as f32,
            q: Quat::IDENTITY,
        };
        compound.add_child(s.clone(), tf, 1.).unwrap();
        let mut desc = ShapeDesc3d::new(s);
        desc.local_transform = tf;
        shapes.push(desc);
    }
    MASS_PASSES.set(0);
    w.attach_mutable_compound(id, &compound).unwrap();
    let a = MASS_PASSES.replace(0);
    w.commit_prepared_cell(&PreparedPhysicsCell3d {
        key: CellKey3d(0),
        bodies: alloc::vec![PreparedBody3d { body: d, shapes }],
        joints: Vec::new(),
    })
    .unwrap();
    assert_eq!((a, MASS_PASSES.get()), (1, 1));
}
