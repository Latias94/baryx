use super::*;

impl<P: WorldPos3> World3dCore<P> {
    pub(in crate::world) fn count_awake_multi_shape(&self) -> usize {
        self.s
            .sets
            .awake_set
            .body_indices
            .iter()
            .filter(|&&i| {
                self.s
                    .slots
                    .get(i as usize)
                    .is_some_and(|slot| slot.shape_count > 1)
            })
            .count()
    }

    // Ordinary edits share cold storage with the checkpoint until a write.
    pub(super) fn shape_transaction<T>(&mut self, run: impl FnOnce(&mut Self) -> Res<T>) -> Res<T> {
        let bodies = self.body_count();
        let mut checkpoint = self.journal.take().unwrap_or_default();
        let result = self.try_core_transaction(&mut checkpoint, run);
        self.journal = Some(checkpoint);
        // Batch ingestion writes complete chains directly into the awake set,
        // bypassing both put() and attach_shape(). Reconcile at publication.
        if result.is_ok() && self.body_count() > bodies {
            self.awake_multi_shape_count = self.count_awake_multi_shape();
        }
        result
    }

    pub(super) fn prepare_shape_edit_ids(&mut self) {
        if Arc::get_mut(&mut self.s.ids).is_some() {
            return;
        }
        let mut next = self.spare_ids[0]
            .take()
            .or_else(|| self.spare_ids[1].take())
            .unwrap_or_default();
        let ids = Arc::make_mut(&mut next);
        ids.planes.clone_from(&self.s.ids.planes);
        ids.overrides.clone_from(&self.s.ids.overrides);
        self.s.ids.compounds.copy_into(&mut ids.compounds);
        self.s.ids.body.copy_into(&mut ids.body);
        self.s.ids.shape.copy_into(&mut ids.shape);
        self.s.ids.joint.copy_into(&mut ids.joint);
        self.s.ids = next;
    }
    /// Read an instance without exposing proxy internals.
    pub fn shape(&self, id: ShapeId) -> Option<&ShapeDesc3d> {
        self.s.shape(id).ok()?.desc.as_ref()
    }

    pub(super) fn shape_mut(&mut self, id: ShapeId) -> Res<&mut ShapeSlot3d> {
        self.prepare_query_write();
        pooled(
            &mut self.s.shapes,
            id.index as usize,
            &mut self.pools.cow.shape,
            self.limits.is_some(),
        )
    }
    pub(super) fn retire_shape_slot(&mut self, id: ShapeId) -> Res {
        let slot = self.shape_mut(id)?;
        let hooked = slot.data().enable_contact_hooks;
        *slot = Default::default();
        self.s.hooked_shape_count -= u32::from(hooked);
        Ok(())
    }

    pub(super) fn proxy(&mut self, id: ShapeId, insert: bool) -> Res {
        self.set_proxy(id, insert, None)
    }
    fn set_proxy(&mut self, id: ShapeId, insert: bool, precomputed: Option<Aabb3>) -> Res {
        let sh = self.s.shape(id)?;
        let slot = self.s.slot(sh.owner)?;
        if slot.shape_count > 1 && slot.body_type() != BodyType::Static {
            return self.moving_proxies(slot, insert);
        }
        let filter = sh.data().filter;
        let p = self.proxies_by_shape[id.index as usize];
        let old_owner = sh.proxy_owner;
        let plane = matches!(sh.data().shape.baked(), Shape3d::HalfSpace(_));
        let empty = sh.data().shape.is_empty();
        let bounds = insert.then(|| precomputed.unwrap_or_else(|| self.s.bounds(sh)));
        let register = plane && bounds.is_some() && slot.set_index == SET_STATIC;
        let bounds = bounds.filter(|_| !plane && !empty);
        let disabled = slot.set_index == SET_DISABLED;
        // Private pages record inactive proxy edits for rollback, even if ownership stays fixed.
        let owner = if bounds.is_none() || disabled {
            ProxyOwner::Disabled
        } else {
            ProxyOwner::from_set(slot.set_index)
        };
        if old_owner == ProxyOwner::Static || owner == ProxyOwner::Static {
            self.static_query.invalidate();
        }
        if owner != old_owner || owner.cold() {
            self.shape_mut(id)?;
        }
        self.broad.planes_changed |= plane
            || (!self.s.ids.planes.is_empty() && self.s.ids.planes.binary_search(&id).is_ok());
        let tree = self
            .layers
            .edit(if p.is_some() { old_owner } else { owner }, &mut self.broad);
        // An escaped proxy is already queued for rediscovery. A contained
        // edit must requeue it too because invalidation retired its pair edges.
        let keep = if let Some(p) = p {
            if let Some(bounds) = bounds
                && owner == old_owner
                && tree.proxy(p).is_some_and(|old| old.filter == filter)
            {
                if !tree.try_update_proxy(p, bounds, Vec3::ZERO)? {
                    tree.mark_proxy_moved(p)?;
                }
                true
            } else {
                tree.remove_proxy(p);
                false
            }
        } else {
            false
        };
        let new = if keep {
            p
        } else if let Some(bounds) = bounds
            && !disabled
        {
            Some(self.layers.edit(owner, &mut self.broad).insert_proxy(
                bounds,
                Vec3::ZERO,
                filter,
                id.index,
                id.raw(),
            )?)
        } else {
            None
        };
        self.proxies_by_shape[id.index as usize] = new;
        self.s.register_plane(id, register);
        if owner != old_owner || owner.cold() {
            self.shape_mut(id)?.proxy_owner = owner;
        }
        self.dirty = true;
        Ok(())
    }
    fn moving_proxies(&mut self, slot: BodySlot, insert: bool) -> Res {
        let sim = *self.s.sim(slot);
        if insert {
            self.rebuild_moving(&sim, ProxyOwner::from_set(slot.set_index))
        } else {
            self.remove_moving(&sim)
        }
    }
    pub(super) fn proxies(&mut self, slot: BodySlot, insert: bool) -> Res {
        if slot.shape_count > 1 && slot.body_type() != BodyType::Static {
            return self.moving_proxies(slot, insert);
        }
        let mut next = self.s.sim(slot).head;
        while let Some(id) = next {
            next = self.s.shape(id)?.next;
            self.proxy(id, insert)?;
        }
        Ok(())
    }
    pub(super) fn refresh_all(&mut self) -> Res {
        // Binary v1 carries only forward bindings. Snapshots already share the index.
        compound::Bindings::restore_index(&mut self.s.ids)?;
        self.layers
            .awake
            .set_margin(self.s.config.awake_bvh_margin());
        if self.limits.is_some() {
            for i in 0..self.s.shapes.len() {
                let sh = self.s.by_index(i as u32);
                if !sh.id.is_null() && sh.proxy_owner.cold() {
                    self.shape_mut(sh.id)?;
                }
            }
        }
        self.cold_scans += 1;
        for i in 0..self.s.shapes.len() {
            let id = self.s.by_index(i as u32).id;
            if !id.is_null() {
                let slot = self.s.slot(self.s.by_index(i as u32).owner)?;
                if slot.flags() & MOUNTED == 0
                    && (slot.body_type() == BodyType::Static || self.s.sim(slot).head == Some(id))
                {
                    self.proxy(id, true)?;
                }
            }
        }
        Ok(())
    }

    /// Attach an independently filtered shape.
    pub fn attach_shape(&mut self, owner: BodyId, d: ShapeDesc3d) -> Res<ShapeId> {
        self.attach_instance(owner, d, true)
    }
    pub(super) fn attach_instance(
        &mut self,
        owner: BodyId,
        d: ShapeDesc3d,
        standalone: bool,
    ) -> Res<ShapeId> {
        self.attach_fixture(owner, d, standalone, false)
    }
    pub(super) fn attach_fixture(
        &mut self,
        owner: BodyId,
        mut d: ShapeDesc3d,
        standalone: bool,
        batch_compound: bool,
    ) -> Res<ShapeId> {
        let s = self.s.editable(owner)?;
        validate_shape(&mut d, s.body_type())?;
        baryx_core::capacity::check_dense_growth(
            self.s.ids.shape.live_count(),
            1,
            self.limits.map(|v| v.1),
            self.s.ids.shape.next_slot(),
        )?;
        let bounds = self.validate_bounds(self.s.sim(s), &d)?;
        let mass = (!batch_compound && !d.is_sensor)
            .then(|| self.proposed_mass(s, s.body_type(), None, Some(&d)))
            .transpose()?;
        if standalone && s.set_index == SET_STATIC {
            self.plan_static_shape(*self.s.sim(s), &d)?;
            // Building an initial scene must preserve explicitly parked bodies
            // regardless of whether the floor or the stack was inserted first.
            if self.s.tick == 0
                && !matches!(d.shape.baked(), Shape3d::HalfSpace(_))
                && !d.shape.is_empty()
            {
                self.broad
                    .wakes
                    .bodies
                    .retain(|id| self.s.slot(*id).is_ok_and(|s| self.s.sim(s).sleep > 0.));
            }
        }
        self.preflight_attach(owner, !d.shape.is_empty())?;
        if standalone && s.set_index == SET_STATIC {
            self.commit_wakes()?;
        }
        let parked = s.set_index >= FIRST_SLEEPING_SET && self.s.sim(s).sleep == 0.;
        if !parked {
            self.wake_body(owner)?;
        }
        if standalone && !parked && s.set_index != SET_STATIC {
            self.wake_dependents(owner)?;
        }
        let s = self.s.slot(owner)?;
        let (i, g) = Arc::make_mut(&mut self.s.ids).shape.try_alloc()?;
        let id = ShapeId::from_raw(i, g);
        if i as usize >= self.s.shapes.len() {
            self.s.shapes.push(Default::default());
        }
        if self.proxies_by_shape.len() <= i as usize {
            self.proxies_by_shape.resize(i as usize + 1, None);
        }
        if mass.is_some() {
            self.clear_mass_override(owner);
        }
        self.s.sensors.attach(id, self.s.ids.shape.epoch());
        self.s.sensors.register(id, d.is_sensor);
        let next = self.s.sim(s).head;
        let hooked = d.enable_contact_hooks;
        *self.shape_mut(id)? = ShapeSlot3d {
            sqrt_friction: sqrt_f32(d.friction),
            desc: Some(d),
            id,
            owner,
            next,
            proxy_owner: ProxyOwner::Disabled,
        };
        self.s.hooked_shape_count += u32::from(hooked);
        if parked {
            let slab = self.s.sets.sleeping_set_mut(s.set_index).ok_or(BAD)?;
            let body = &mut slab.bodies[s.local_index as usize];
            body.head = Some(id);
            if let Some(mass) = mass
                && (body.center, body.inv_mass, body.inertia) != mass
            {
                (body.center, body.inv_mass, body.inertia) = mass;
                slab.contacts.reset_body_impulses(owner);
                self.reset_links(owner);
            }
        } else {
            self.sim_mut(s).head = Some(id);
        }
        self.slot_mut(owner.index)?.shape_count += 1;
        self.awake_multi_shape_count += usize::from(s.set_index == SET_AWAKE && s.shape_count == 1);
        if standalone {
            if !parked && let Some(mass) = mass {
                self.commit_mass(s, mass);
            }
            // Compound attachment publishes one moving root after the chain
            // and its mass properties are complete. Statics stay independent.
            if !batch_compound || s.body_type() == BodyType::Static {
                self.set_proxy(id, true, Some(bounds))?;
            }
        }
        Ok(id)
    }
    /// Remove a shape and enqueue its final lifecycle transitions.
    pub fn detach_shape(&mut self, id: ShapeId) -> Res {
        let owner = self.s.shape(id)?.owner;
        let s = self.s.editable(owner)?;
        let mass = (!self.s.shape(id)?.data().is_sensor)
            .then(|| self.proposed_mass(s, s.body_type(), Some(id), None))
            .transpose()?;
        if s.set_index == SET_STATIC {
            self.broad.wakes.clear();
        }
        // Only the retired shape and its predecessor change on an in-layer unlink.
        self.slot_mut(owner.index)?;
        self.shape_mut(id)?;
        let mut prev = None;
        let mut cursor = self.s.sim(s).head;
        while cursor != Some(id) {
            let current = cursor.ok_or(BAD)?;
            prev = Some(current);
            cursor = self.s.shape(current)?.next;
        }
        if let Some(prev) = prev {
            self.shape_mut(prev)?;
        }
        self.invalidate_shape(owner, id, mass.is_some())?;
        self.prepare_shape_edit_ids();
        let s = self.s.slot(owner)?;
        let regroup = s.shape_count > 1 && s.body_type() != BodyType::Static;
        if regroup {
            let sim = *self.s.sim(s);
            self.forget(owner.index, None);
            self.unlink_moving(&sim)?;
        } else {
            self.proxy(id, false)?;
        }
        let next = self.s.shape(id)?.next;
        if let Some(prev) = prev {
            self.shape_mut(prev)?.next = next;
        } else {
            self.sim_mut(s).head = next;
        }
        self.s.passage.detach(id, owner);
        Arc::make_mut(&mut self.s.ids).compounds.detach(owner, id);
        self.s.sensors.register(id, false);
        self.retire_shape_slot(id)?;
        Arc::make_mut(&mut self.s.ids)
            .shape
            .free(id.index, id.generation);
        self.slot_mut(owner.index)?.shape_count -= 1;
        self.awake_multi_shape_count -= usize::from(s.set_index == SET_AWAKE && s.shape_count == 2);
        if regroup {
            self.proxies(self.s.slot(owner)?, true)?;
        }
        if let Some(mass) = mass {
            self.clear_mass_override(owner);
            self.commit_mass(s, mass);
        }
        Ok(())
    }
    fn invalidate_shape(&mut self, owner: BodyId, id: ShapeId, mass_edit: bool) -> Res {
        if mass_edit {
            return self.invalidate(owner, Some(id));
        }
        if self.s.slot(owner)?.set_index == SET_STATIC {
            self.collect_shape_wakes(owner, id)?;
            self.preflight_wakes()?;
            self.commit_wakes()?;
        } else {
            self.wake_body(owner)?;
            self.wake_dependents(owner)?;
        }
        self.retire_contacts(owner, Some(id));
        Ok(())
    }
    pub(super) fn edit(&mut self, id: ShapeId, f: impl FnOnce(&mut ShapeDesc3d)) -> Res {
        self.edit_shape(id, true, f)
    }
    fn edit_shape(
        &mut self,
        id: ShapeId,
        mass_edit: bool,
        f: impl FnOnce(&mut ShapeDesc3d),
    ) -> Res {
        let sh = self.s.shape(id)?;
        let owner = sh.owner;
        let mut d = sh.data().clone();
        f(&mut d);
        let s = self.s.editable(owner)?;
        validate_shape(&mut d, s.body_type())?;
        self.validate_bounds(self.s.sim(s), &d)?;
        let mass = (mass_edit && !(sh.data().is_sensor && d.is_sensor))
            .then(|| self.proposed_mass(s, s.body_type(), Some(id), Some(&d)))
            .transpose()?;
        if s.set_index == SET_STATIC {
            self.plan_static_shape(*self.s.sim(s), &d)?;
        } else if s.set_index != SET_DISABLED && sh.data().shape.is_empty() && !d.shape.is_empty() {
            let n = self.s.finite_children(self.s.sim(s))? + 1;
            self.layers.aggregates.reserve_for(owner.index, n)?;
        }
        self.shape_mut(id)?;
        self.invalidate_shape(owner, id, mass.is_some())?;
        self.s.sensors.register(id, d.is_sensor);
        let slot = self.shape_mut(id)?;
        slot.sqrt_friction = sqrt_f32(d.friction);
        slot.desc = Some(d);
        if let Some(mass) = mass {
            self.clear_mass_override(owner);
            self.commit_mass(self.s.slot(owner)?, mass);
        }
        self.proxy(id, true)
    }
    /// Replace geometry while preserving the handle.
    pub fn replace_shape(&mut self, id: ShapeId, shape: Shape3d) -> Res {
        check(
            !matches!(shape.baked(), Shape3d::HalfSpace(_) | Shape3d::Empty(_))
                || self.s.ids.compounds.child(id).is_none(),
        )?;
        let owner = self.s.shape(id)?.owner;
        let automatic = self
            .s
            .ids
            .overrides
            .binary_search_by_key(&owner, |x| x.0)
            .is_err();
        self.edit_shape(id, automatic, |d| d.shape = shape)?;
        self.s.passage.detach(id, self.s.shape(id)?.owner);
        Ok(())
    }
    /// Update local pose.
    pub fn set_shape_local_transform(&mut self, id: ShapeId, t: Transform3) -> Res {
        self.edit(id, |d| d.local_transform = t)
    }
    /// Update layer masks.
    pub fn set_shape_filter(&mut self, id: ShapeId, f: CollisionFilter) -> Res {
        self.edit_shape(id, false, |d| d.filter = f)
    }
    /// Toggle sensor response.
    pub fn set_shape_sensor(&mut self, id: ShapeId, v: bool) -> Res {
        check(!v || !self.s.passage.surfaces.iter().any(|s| s.0 == id))?;
        self.edit(id, |d| d.is_sensor = v)
    }
    /// Change whether this shape opts into ordered hooks and wake affected islands.
    pub fn set_shape_contact_hooks(&mut self, id: ShapeId, enabled: bool) -> Res {
        let shape = self.s.shape(id)?;
        let owner = shape.owner;
        self.s.editable(owner)?;
        if shape.data().enable_contact_hooks == enabled {
            return Ok(());
        }
        let mut desc = shape.data().clone();
        desc.enable_contact_hooks = enabled;
        self.wake_shape_response(owner, &desc)?;
        self.shape_mut(id)?.desc = Some(desc);
        if enabled {
            self.s.hooked_shape_count += 1;
        } else {
            self.s.hooked_shape_count -= 1;
        }
        self.solver.invalidate_plan();
        Ok(())
    }
    fn wake_shape_response(&mut self, owner: BodyId, desc: &ShapeDesc3d) -> Res {
        let slot = self.s.editable(owner)?;
        self.preflight_body(owner)?;
        self.plan_dependents(owner)?;
        if slot.set_index == SET_STATIC {
            self.plan_static_shape(*self.s.sim(slot), desc)?;
            self.commit_wakes()?;
        }
        self.wake_body(owner)?;
        self.wake_dependents(owner)
    }
    /// Update friction, restitution and resistance lengths.
    pub fn set_shape_material(
        &mut self,
        id: ShapeId,
        friction: f32,
        restitution: f32,

        rolling_resistance: f32,
    ) -> Res {
        let shape = self.s.shape(id)?;
        let owner = shape.owner;
        let mut d = shape.data().clone();
        d.friction = friction;
        d.restitution = restitution;
        d.rolling_resistance = rolling_resistance;
        self.update_material(id, owner, d)
    }
    /// Set resistance to spin around a contact normal.
    pub fn set_shape_twist_resistance(&mut self, id: ShapeId, twist_resistance: f32) -> Res {
        let shape = self.s.shape(id)?;
        let mut d = shape.data().clone();
        d.twist_resistance = twist_resistance;
        self.update_material(id, shape.owner, d)
    }
    fn update_material(&mut self, id: ShapeId, owner: BodyId, mut d: ShapeDesc3d) -> Res {
        validate_shape(&mut d, self.s.editable(owner)?.body_type())?;
        self.wake_shape_response(owner, &d)?;
        let sh = self.shape_mut(id)?;
        sh.sqrt_friction = sqrt_f32(d.friction);
        sh.desc = Some(d);
        self.solver.invalidate_plan();
        Ok(())
    }
    /// Update a shape's conveyor tangent speed (`m/s`) in place without detaching or resetting
    /// warm-start caches, and wake dependent bodies.
    ///
    /// # Errors
    /// - [`PhysicsError::InvalidHandle`] if `id` is not a live shape handle.
    /// - [`PhysicsError::NonFinite`] if `tangent_speed` is `NaN` or infinite, or the owning body
    ///   is quarantined.
    /// - [`PhysicsError::CapacityExceeded`] if waking dependent sleeping islands exceeds reserved
    ///   rollback capacity.
    pub fn set_shape_tangent_speed(&mut self, id: ShapeId, tangent_speed: f32) -> Res {
        let shape = self.s.shape(id)?;
        let owner = shape.owner;
        let mut d = shape.data().clone();
        d.tangent_speed = tangent_speed;
        validate_shape(&mut d, self.s.editable(owner)?.body_type())?;
        self.wake_shape_response(owner, &d)?;
        self.shape_mut(id)?.desc = Some(d);
        self.solver.invalidate_plan();
        Ok(())
    }
    /// Set volumetric density and recompute inertia.
    pub fn set_shape_density(&mut self, id: ShapeId, v: f32) -> Res {
        self.edit(id, |d| d.density = v)
    }
    /// Update a shape's friction and restitution combine rules and wake dependent bodies.
    pub fn set_shape_combine_rules(
        &mut self,
        id: ShapeId,
        friction: CoefficientCombineRule,
        restitution: CoefficientCombineRule,
    ) -> Res {
        let shape = self.s.shape(id)?;
        let owner = shape.owner;
        self.s.editable(owner)?;
        let mut d = shape.data().clone();
        d.friction_combine_rule = friction;
        d.restitution_combine_rule = restitution;
        self.wake_shape_response(owner, &d)?;
        self.shape_mut(id)?.desc = Some(d);
        self.solver.invalidate_plan();
        Ok(())
    }
    /// Returns a shape's `(friction_combine_rule, restitution_combine_rule)`.
    pub fn shape_combine_rules(
        &self,
        id: ShapeId,
    ) -> Option<(CoefficientCombineRule, CoefficientCombineRule)> {
        let d = self.shape(id)?;
        Some((d.friction_combine_rule, d.restitution_combine_rule))
    }
    pub(super) fn wake_for_material_change(&mut self) -> Res {
        self.wake_all()?;
        for body in &mut self.s.sets.awake_set.sims {
            body.reset_sleep();
        }
        self.solver.invalidate_plan();
        Ok(())
    }
    /// Install or clear a world-level custom friction combiner callback.
    ///
    /// Takes precedence over per-shape [`CoefficientCombineRule`] and runs before
    /// [`PhysicsHooks3d::modify_solver_contacts`]. Wakes sleeping islands and articulation trees,
    /// leaving the existing rule untouched if waking fails.
    pub fn set_friction_combiner(&mut self, combiner: Option<MaterialCombiner3d>) -> Res {
        self.wake_for_material_change()?;
        self.combiners.friction = combiner;
        Ok(())
    }
    /// Returns the active world-level custom friction combiner, if any.
    pub fn friction_combiner(&self) -> Option<MaterialCombiner3d> {
        self.combiners.friction
    }
    /// Install or clear a world-level custom restitution combiner callback.
    ///
    /// Takes precedence over per-shape [`CoefficientCombineRule`] and runs before
    /// [`PhysicsHooks3d::modify_solver_contacts`]. Wakes sleeping islands and articulation trees,
    /// leaving the existing rule untouched if waking fails.
    pub fn set_restitution_combiner(&mut self, combiner: Option<MaterialCombiner3d>) -> Res {
        self.wake_for_material_change()?;
        self.combiners.restitution = combiner;
        Ok(())
    }
    /// Returns the active world-level custom restitution combiner, if any.
    pub fn restitution_combiner(&self) -> Option<MaterialCombiner3d> {
        self.combiners.restitution
    }

    /// Locally modifies a rectangular window of [`HeightField3d`] (or `Scaled(HeightField3d)`)
    /// sample heights (`m` in local unscaled height units) in place (copy-on-write for rollback
    /// snapshots), refits affected BVH4 bounds, refreshes broadphase proxies, and wakes sleeping
    /// dynamic bodies overlapping the modified region.
    ///
    /// # Errors
    /// - [`PhysicsError::InvalidHandle`] if `shape_id` is not a live shape handle or its owner
    ///   body is not editable.
    /// - [`PhysicsError::InvalidParameter`] if `shape_id` does not reference a heightfield (or
    ///   scaled heightfield), if `(start_row, start_col, rows, cols)` is out of bounds, or if
    ///   `heights.len() != (rows * cols) as usize`.
    /// - [`PhysicsError::NonFinite`] if any sample height is `NaN` or infinite, if transformed
    ///   bounds overflow, or if the owning body is quarantined.
    /// - [`PhysicsError::CapacityExceeded`] if waking overlapping sleeping islands or updating
    ///   broadphase proxies exceeds reserved rollback capacity.
    pub fn modify_heightfield_samples(
        &mut self,
        shape_id: ShapeId,
        start_row: u32,
        start_col: u32,
        rows: u32,
        cols: u32,
        heights: &[f32],
    ) -> Res {
        let sh = self.s.shape(shape_id)?;
        let owner = sh.owner;
        let slot = self.s.editable(owner)?;
        let sim = *self.s.sim(slot);
        let filter = sh.data().filter;
        let local_tf = sh.data().local_transform;
        let hf = match &sh.data().shape {
            Shape3d::HeightField(hf) => hf,
            Shape3d::Scaled(sc) => match sc.shape() {
                Shape3d::HeightField(hf) => hf,
                _ => return Err(PhysicsError::InvalidParameter),
            },
            _ => return Err(PhysicsError::InvalidParameter),
        };
        let Some((local_dirty, new_local_bounds)) =
            hf.preflight_modify_samples(start_row, start_col, rows, cols, heights)?
        else {
            return Ok(());
        };
        self.commit_terrain_hot_update(
            shape_id,
            owner,
            slot,
            sim,
            filter,
            local_tf,
            &[local_dirty],
            new_local_bounds,
            |desc| match &mut desc.shape {
                Shape3d::HeightField(hf_arc) => {
                    Arc::make_mut(hf_arc)
                        .try_modify_samples(start_row, start_col, rows, cols, heights)?;
                    Ok(())
                }
                Shape3d::Scaled(sc_arc) => {
                    Arc::make_mut(sc_arc).try_modify_heightfield_samples(
                        start_row, start_col, rows, cols, heights,
                    )?;
                    Ok(())
                }
                _ => Err(PhysicsError::InvalidParameter),
            },
        )
    }
    /// Locally modifies solid/empty occupancy of [`VoxelGrid3d`] (or `Scaled(VoxelGrid3d)`) cells
    /// in place (copy-on-write for rollback snapshots), refits affected BVH4 blocks, refreshes
    /// broadphase proxies, and wakes sleeping dynamic bodies overlapping each modified cluster.
    ///
    /// Mining the final solid cell legally transitions the shape to an empty surface
    /// (`local_aabb() == Aabb3::EMPTY`, broadphase proxy removed) while keeping `shape_id` live
    /// so later refills and rollback restores happen in place with zero handle churn.
    ///
    /// # Errors
    /// - [`PhysicsError::InvalidHandle`] if `shape_id` is not a live shape handle or its owner
    ///   body is not editable.
    /// - [`PhysicsError::InvalidParameter`] if `shape_id` does not reference a voxel grid (or
    ///   scaled voxel grid), or if any `[x, y, z]` coordinate in `edits` is out of bounds.
    /// - [`PhysicsError::NonFinite`] if transformed bounds overflow or the owning body is
    ///   quarantined.
    /// - [`PhysicsError::CapacityExceeded`] if waking overlapping sleeping islands or updating
    ///   broadphase proxies exceeds reserved rollback capacity.
    pub fn modify_voxel_cells(&mut self, shape_id: ShapeId, edits: &[([u32; 3], bool)]) -> Res {
        let sh = self.s.shape(shape_id)?;
        let owner = sh.owner;
        let slot = self.s.editable(owner)?;
        let sim = *self.s.sim(slot);
        let filter = sh.data().filter;
        let local_tf = sh.data().local_transform;
        let vg = match &sh.data().shape {
            Shape3d::Voxels(vg) => vg,
            Shape3d::Scaled(sc) => match sc.shape() {
                Shape3d::Voxels(vg) => vg,
                _ => return Err(PhysicsError::InvalidParameter),
            },
            _ => return Err(PhysicsError::InvalidParameter),
        };
        let Some((dirty_regions, new_local_bounds)) = vg.preflight_modify_cells(edits)? else {
            return Ok(());
        };
        self.commit_terrain_hot_update(
            shape_id,
            owner,
            slot,
            sim,
            filter,
            local_tf,
            &dirty_regions,
            new_local_bounds,
            |desc| match &mut desc.shape {
                Shape3d::Voxels(vg_arc) => {
                    Arc::make_mut(vg_arc).try_modify_cells(edits)?;
                    Ok(())
                }
                Shape3d::Scaled(sc_arc) => {
                    Arc::make_mut(sc_arc).try_modify_voxel_cells(edits)?;
                    Ok(())
                }
                _ => Err(PhysicsError::InvalidParameter),
            },
        )
    }

    /// Atomically modifies voxel occupancy and replaces the read-only 1-cell
    /// [`VoxelBoundaryHalo3d`] on a [`VoxelGrid3d`] (or `Scaled(VoxelGrid3d)`) in place,
    /// copy-on-write for rollback snapshots.
    pub fn modify_voxel_cells_with_halo(
        &mut self,
        shape_id: ShapeId,
        edits: &[([u32; 3], bool)],
        halo: Option<VoxelBoundaryHalo3d>,
    ) -> Res {
        let sh = self.s.shape(shape_id)?;
        let owner = sh.owner;
        let slot = self.s.editable(owner)?;
        let sim = *self.s.sim(slot);
        let filter = sh.data().filter;
        let local_tf = sh.data().local_transform;
        let vg = match &sh.data().shape {
            Shape3d::Voxels(vg) => vg,
            Shape3d::Scaled(sc) => match sc.shape() {
                Shape3d::Voxels(vg) => vg,
                _ => return Err(PhysicsError::InvalidParameter),
            },
            _ => return Err(PhysicsError::InvalidParameter),
        };
        let Some((dirty_regions, new_local_bounds)) =
            vg.preflight_modify_cells_with_halo(edits, halo.as_ref())?
        else {
            return Ok(());
        };
        self.commit_terrain_hot_update(
            shape_id,
            owner,
            slot,
            sim,
            filter,
            local_tf,
            &dirty_regions,
            new_local_bounds,
            |desc| match &mut desc.shape {
                Shape3d::Voxels(vg_arc) => {
                    Arc::make_mut(vg_arc).try_modify_cells_with_halo(edits, halo)?;
                    Ok(())
                }
                Shape3d::Scaled(sc_arc) => {
                    Arc::make_mut(sc_arc).try_modify_voxel_cells_with_halo(edits, halo)?;
                    Ok(())
                }
                _ => Err(PhysicsError::InvalidParameter),
            },
        )
    }

    /// Replaces the read-only 1-cell [`VoxelBoundaryHalo3d`] on a [`VoxelGrid3d`] (or
    /// `Scaled(VoxelGrid3d)`) in place without altering internal cell occupancy.
    pub fn set_voxel_boundary_halo(
        &mut self,
        shape_id: ShapeId,
        halo: Option<VoxelBoundaryHalo3d>,
    ) -> Res {
        self.modify_voxel_cells_with_halo(shape_id, &[], halo)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn commit_terrain_hot_update(
        &mut self,
        shape_id: ShapeId,
        owner: BodyId,
        slot: BodySlot,
        sim: BodySim3d<P>,
        filter: CollisionFilter,
        local_tf: Transform3,
        dirty_regions: &[Aabb3],
        new_local_bounds: Aabb3,
        mutate: impl FnOnce(&mut ShapeDesc3d) -> Res,
    ) -> Res {
        let tf = Transform3 {
            p: sim.rotation.rotate(local_tf.p),
            q: sim.rotation * local_tf.q,
        };
        let transform_aabb = |local: Aabb3| -> Aabb3 {
            let mut out = Aabb3::EMPTY;
            for x in [local.min.x, local.max.x] {
                for y in [local.min.y, local.max.y] {
                    for z in [local.min.z, local.max.z] {
                        let pt = tf.transform_point(Vec3::new(x, y, z));
                        out = out.union(Aabb3::new(pt, pt));
                    }
                }
            }
            out
        };
        // Validate proposed world bounds BEFORE mutating any terrain state.
        // Legal empty/halo-sealed voxel chunks report canonical Aabb3::EMPTY and remove their
        // broadphase proxy without destroying `shape_id`.
        if new_local_bounds.min != Aabb3::EMPTY.min || new_local_bounds.max != Aabb3::EMPTY.max {
            let proposed_rel = transform_aabb(new_local_bounds);
            let pad_proxy = Vec3::splat(self.s.config.speculative_distance * 0.5);
            let proposed_world = sim.position.conservative_world_aabb(Aabb3::new(
                proposed_rel.min - pad_proxy,
                proposed_rel.max + pad_proxy,
            ));
            finite(proposed_world.min.is_finite() && proposed_world.max.is_finite())?;
            if !proposed_world.intersects(proposed_world) {
                return Err(PhysicsError::DegenerateShape);
            }
        }

        self.broad.wakes.clear();
        if slot.set_index != SET_DISABLED {
            let pad = Vec3::splat(max_f32(self.s.config.speculative_distance, 0.05));
            let has_sleeping = self.layers.sleeping.active_proxy(0).is_some();
            if has_sleeping && self.broad.sleeping_changed {
                self.layers.sleeping.flush_sparse_bounds();
            }
            for &local_dirty in dirty_regions {
                if !local_dirty.intersects(local_dirty) {
                    continue;
                }
                let rel = transform_aabb(local_dirty);
                let rel_padded = Aabb3::new(rel.min - pad, rel.max + pad);
                let world_box = sim.position.conservative_world_aabb(rel_padded);
                finite(world_box.min.is_finite() && world_box.max.is_finite())?;
                #[cfg(feature = "articulation")]
                self.s.trees.collect_wakes(
                    &mut self.broad.wakes.trees,
                    filter,
                    self.s.config.speculative_distance,
                    |bounds| bounds.intersects(world_box),
                );
                if has_sleeping {
                    self.layers.sleeping.snapshot().query_shapes(
                        &self.s.shapes,
                        world_box,
                        filter,
                        self.s.config.simd_mode,
                        |i| {
                            let other = self.s.by_index(i);
                            if let Ok(other_slot) = self.s.slot(other.owner)
                                && other_slot.set_index >= FIRST_SLEEPING_SET
                                && filter.matches(other.data().filter)
                                && self.s.bounds(other).intersects(world_box)
                            {
                                // Re-verify exact overlap in shared local origin (`sim.position`)
                                // for `World3dF64` far-origin wake parity.
                                let other_sim = self.s.sim(other_slot);
                                let other_rel = other.data().shape.compute_aabb(pose(
                                    other_sim,
                                    sim.position.to_dvec3(),
                                    other.data(),
                                ));
                                if other_rel.intersects(rel_padded) {
                                    self.broad.wakes.bodies.push(other.owner);
                                }
                            }
                        },
                    );
                }
            }
            self.preflight_wakes()?;
        }
        self.preflight_body(owner)?;
        if slot.set_index != SET_STATIC && slot.set_index != SET_DISABLED {
            self.preflight_wake(owner)?;
        }
        // Mutate terrain directly in place (true CoW; avoids cloning ShapeDesc3d beforehand).
        mutate(self.shape_mut(shape_id)?.desc.as_mut().ok_or(BAD)?)?;
        if let Some(i) = self.s.passage.surfaces.iter().position(|x| x.0 == shape_id) {
            self.s.passage.surfaces[i].3 = support_height(
                &self.s.shape(shape_id)?.data().shape,
                self.s.passage.surfaces[i].2,
            );
        }
        if slot.set_index != SET_DISABLED {
            if slot.set_index != SET_STATIC {
                self.wake_body(owner)?;
            }
            self.commit_wakes()?;
            self.retire_contacts(owner, Some(shape_id));
            self.solver.invalidate_plan();
            self.proxy(shape_id, true)?;
            self.publish()?;
            self.epoch = self.epoch.wrapping_add(1);
            self.epoch_kind = QueryEpoch3d::Synced;
        }
        Ok(())
    }
}

pub(super) fn validate_shape(d: &mut ShapeDesc3d, ty: BodyType) -> Res {
    d.shape.validate()?;
    check(ty == BodyType::Static || !matches!(d.shape.baked(), Shape3d::HalfSpace(_)))?;
    if ty == BodyType::Dynamic && d.shape.is_concave() {
        return Err(PhysicsError::ConcaveDynamicBody);
    }
    d.local_transform.q = rotation(d.local_transform.q)?;
    finite(
        d.local_transform.p.is_finite()
            && [
                d.density,
                d.restitution,
                d.friction,
                d.rolling_resistance,
                d.twist_resistance,
                d.tangent_speed,
            ]
            .iter()
            .all(|x| x.is_finite()),
    )?;
    check(
        (d.density > 0.0 || (d.is_sensor && d.density == 0.))
            && (0.0..=1.0).contains(&d.restitution)
            && d.friction >= 0.0
            && d.rolling_resistance >= 0.0
            && d.twist_resistance >= 0.0,
    )?;
    if ty == BodyType::Dynamic && !d.is_sensor {
        let m = d.shape.compute_mass_properties(d.density);
        finite(finite_tensor(m.inertia) && m.mass.is_finite() && m.center.is_finite())?;
        check(m.mass > 0.0 && (1.0 / m.mass).is_finite())?;
    }
    Ok(())
}
