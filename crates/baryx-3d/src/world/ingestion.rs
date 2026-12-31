//! Transactional body ingestion in caller order.
use super::*;

/// One body with its fixtures in attachment order. Disabled bodies go directly
/// into cold storage and acquire no broadphase proxies until enabled.
#[derive(Clone, Copy)]
pub struct BodyBatchItem3d<'a, P = Vec3> {
    /// Pose, mobility and initial velocities.
    pub body: BodyDesc3d<P>,
    /// Descriptors copied into independently addressable instances.
    pub shapes: &'a [ShapeDesc3d],
    /// Whether this instance participates in simulation.
    pub enabled: bool,
}
impl<P: WorldPos3> World3dCore<P> {
    /// Append handles in input order. A rejected batch leaves both world and output intact.
    pub fn create_bodies_batch(
        &mut self,
        items: &[BodyBatchItem3d<'_, P>],
        out: &mut Vec<BodyId>,
    ) -> Res {
        if items.is_empty() {
            return Ok(());
        }
        let capacity = PhysicsError::CapacityExceeded;
        let count = items
            .iter()
            .try_fold(0usize, |n, x| n.checked_add(x.shapes.len()).ok_or(capacity))?;
        use baryx_core::capacity::check_dense_growth;
        check_dense_growth(
            self.body_count(),
            items.len(),
            self.limits.map(|v| v.0),
            self.s.ids.body.next_slot(),
        )?;
        check_dense_growth(
            self.s.ids.shape.live_count(),
            count,
            self.limits.map(|v| v.1),
            self.s.ids.shape.next_slot(),
        )?;
        if next_indices(&self.s.ids.body)
            .nth(items.len() - 1)
            .is_none_or(|i| i >= baryx_core::MAX_DENSE_SLOTS)
            || (count > 0
                && next_indices(&self.s.ids.shape)
                    .nth(count - 1)
                    .is_none_or(|i| i >= baryx_core::MAX_DENSE_SLOTS))
        {
            return Err(capacity);
        }
        out.try_reserve(items.len()).map_err(|_| capacity)?;
        let start = out.len();
        let mut fixtures = Vec::new();
        fixtures.try_reserve_exact(count).map_err(|_| capacity)?;
        let mut rotations = Vec::new();
        rotations
            .try_reserve_exact(items.len())
            .map_err(|_| capacity)?;
        for x in items {
            let q = validate_body(&x.body)?;
            rotations.push(q);
            let (_, sim, _) = Self::body_parts(BodyId::NULL, x.body, q);
            for mut d in x.shapes.iter().cloned() {
                validate_shape(&mut d, x.body.body_type)?;
                self.validate_bounds(&sim, &d)?;
                fixtures.push(d);
            }
        }
        let result = self.shape_transaction(|w| {
            w.preflight_creates(items.len())?;
            if w.limits.is_some() {
                for i in next_indices(&w.s.ids.shape).take(count) {
                    pooled(&mut w.s.shapes, i, &mut w.pools.cow.shape, true)?;
                }
            }
            w.prepare_shape_edit_ids();
            w.broad.wakes.clear();
            let (slots, users, shapes) = (&mut w.s.slots, &mut w.s.users, &mut w.s.shapes);
            let ids = Arc::make_mut(&mut w.s.ids);
            let cold = &mut w.s.cold;
            let mut fixtures = fixtures.into_iter();
            for (item, q) in items.iter().zip(rotations) {
                let (i, g) = ids.body.try_alloc()?;
                let id = BodyId::from_raw(i, g);
                let (mut slot, mut sim, state) = Self::body_parts(id, item.body, q);
                if !item.enabled {
                    slot.set_index = SET_DISABLED;
                }
                let k = i as usize;
                if k >= slots.len() {
                    slots.push(Default::default());
                    users.push(0);
                }
                *pooled(users, k, &mut w.pools.cow.user, w.limits.is_some())? = item.body.user_data;
                for d in fixtures.by_ref().take(item.shapes.len()) {
                    let (j, g) = ids.shape.try_alloc()?;
                    let shape = ShapeId::from_raw(j, g);
                    let j = j as usize;
                    if j >= shapes.len() {
                        shapes.push(Default::default());
                    }
                    w.s.sensors.attach(shape, ids.shape.epoch());
                    w.s.sensors.register(shape, d.is_sensor);
                    w.s.hooked_shape_count += u32::from(d.enable_contact_hooks);
                    *pooled(shapes, j, &mut w.pools.cow.shape, w.limits.is_some())? = ShapeSlot3d {
                        sqrt_friction: sqrt_f32(d.friction),
                        desc: Some(d),
                        id: shape,
                        owner: id,
                        next: sim.head,
                        proxy_owner: ProxyOwner::Disabled,
                    };
                    sim.head = Some(shape);
                    slot.shape_count += 1;
                }
                slot.local_index = match slot.set_index {
                    SET_STATIC => Arc::make_mut(&mut cold.static_set).push(i, sim),
                    SET_DISABLED => w.pools.disabled_set_mut(cold).push(i, sim),
                    _ if item.body.start_asleep => {
                        let mut slab = w.pools.sleep.pop().unwrap_or_default();
                        let dst = Arc::get_mut(&mut slab).ok_or(BAD)?;
                        dst.bodies.clear();
                        dst.contacts.clear();
                        dst.joints.clear();
                        dst.bodies.push(sim);
                        w.s.sets.prepare_sleeping_write(&mut w.pools.roots);
                        slot.set_index = w.s.sets.alloc_sleeping_set(slab);
                        0
                    }
                    _ => {
                        w.broad.relink = true;
                        if slot.body_type() == BodyType::Dynamic {
                            w.islands.try_add_body(i, true)?;
                        }
                        if slot.body_type() == BodyType::Kinematic
                            || slot.flags() & body_flags::IS_BULLET != 0
                        {
                            let pos = w.s.continuous.partition_point(|&x| x < id);
                            w.s.continuous.insert(pos, id);
                        }
                        w.s.sets.awake_set.push(i, sim, state)
                    }
                };
                *pooled(slots, k, &mut w.pools.cow.body, w.limits.is_some())? = slot;
                out.push(id);
            }
            w.proxies_by_shape.resize(shapes.len(), None);
            w.awake_sleep_eligible_count = None;
            for &id in &out[start..] {
                w.spawn_body_batch_unchecked(id)?;
            }
            // All sibling handles are known. Only wake pre-existing islands.
            let mut siblings = out[start..].to_vec();
            siblings.sort_unstable();
            for &id in &out[start..] {
                let slot = w.s.slot(id)?;
                if slot.set_index == SET_STATIC {
                    w.append_static_body(*w.s.sim(slot))?;
                }
            }
            w.broad.wakes.bodies.retain(|id| {
                siblings.binary_search(id).is_err()
                    && (w.s.tick != 0 || w.s.slot(*id).is_ok_and(|s| w.s.sim(s).sleep > 0.))
            });
            w.preflight_wakes()?;
            w.solver.invalidate_plan();
            w.commit_batch_wakes()?;
            Ok(())
        });
        if result.is_err() {
            out.truncate(start);
        }
        result
    }
    // All handles and fixture lists are complete. Accumulate mass exactly once
    // in final linked-list order, including the parallel-axis correction.
    fn spawn_body_batch_unchecked(&mut self, id: BodyId) -> Res {
        let slot = self.s.slot(id)?;
        if slot.body_type() == BodyType::Dynamic {
            let mass = self.proposed_mass(slot, BodyType::Dynamic, None, None)?;
            // New bodies have no old contacts, mass overrides or joint impulses.
            let i = slot.local_index as usize;
            let b = match slot.set_index {
                SET_DISABLED => {
                    &mut Arc::get_mut(&mut self.s.cold.disabled_set).ok_or(BAD)?.sims[i]
                }
                SET_AWAKE => {
                    if mass.0 != Vec3::ZERO {
                        self.s.sets.awake_set.states[i].lin_vel =
                            self.shifted_velocity(slot, mass.0);
                    }
                    &mut self.s.sets.awake_set.sims[i]
                }
                set => &mut self.s.sets.sleeping_set_mut(set).ok_or(BAD)?.bodies[i],
            };
            (b.center, b.inv_mass, b.inertia) = mass;
        }
        if slot.set_index != SET_DISABLED {
            self.proxies(slot, true)?;
        }
        Ok(())
    }
    /// Retire distinct unmounted bodies, including quarantined ones, in caller order.
    pub fn destroy_bodies_batch(&mut self, items: &[BodyId]) -> Res {
        if items.is_empty() {
            return Ok(());
        }
        let mut sorted = items.to_vec();
        sorted.sort_unstable();
        check(!sorted.windows(2).any(|v| v[0] == v[1]))?;
        self.broad.wakes.clear();
        for &id in items {
            let slot = self.s.unmounted(id)?;
            if slot.set_index == SET_STATIC {
                self.append_static_body(*self.s.sim(slot))?;
            }
            self.collect_body_and_dependents(id);
        }
        self.shape_transaction(|w| {
            w.broad.wakes.bodies.sort_unstable();
            w.broad.wakes.bodies.dedup();
            if w.limits.is_some() {
                let mut plan = ::core::mem::take(&mut w.pools.plan);
                plan.clear();
                let mut tails = [0usize; 3];
                for &id in items {
                    let slot = w.s.slot(id)?;
                    plan.body(&w.s, w.s.sim(slot))?;
                    let set = if slot.set_index >= FIRST_SLEEPING_SET {
                        SET_AWAKE
                    } else {
                        slot.set_index
                    };
                    tails[set as usize] += 1;
                }
                for &id in &w.broad.wakes.bodies {
                    plan.wake(&w.s, w.s.slot(id)?)?;
                }
                for (set, sims) in [
                    (SET_STATIC, &w.s.cold.static_set.sims),
                    (SET_AWAKE, &w.s.sets.awake_set.sims),
                    (SET_DISABLED, &w.s.cold.disabled_set.sims),
                ] {
                    for sim in sims.iter().rev().take(tails[set as usize]) {
                        plan.slot(sim.id);
                    }
                }
                let result = plan.check(w);
                w.pools.plan = plan;
                result?;
            }
            w.prepare_shape_edit_ids();
            if items
                .iter()
                .any(|&id| w.s.slot(id).is_ok_and(|s| s.set_index == SET_STATIC))
            {
                Arc::make_mut(&mut w.s.cold.static_set);
            }
            if items
                .iter()
                .any(|&id| w.s.slot(id).is_ok_and(|s| s.set_index == SET_DISABLED))
            {
                w.pools.disabled_set_mut(&mut w.s.cold);
            }
            w.solver.invalidate_plan();
            w.commit_batch_wakes()?;
            for &id in items {
                let slot = w.s.slot(id)?;
                w.retire_body_unchecked(id, slot)?;
            }
            Ok(())
        })
    }
}

#[test]
fn batch_retirement_accepts_quarantine_and_rejects_invalid_sets_atomically() {
    let mut w = World3d::new();
    let fault = w.create_body(BodyDesc3d::dynamic_at(Vec3::Y)).unwrap();
    let shape = w
        .attach_shape(
            fault,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
    w.set_gravity(-Vec3::Y * 1e20).unwrap();
    w.set_body_gravity_scale(fault, 1e20).unwrap();
    w.step(1. / 60.).unwrap();
    assert_eq!(w.is_body_quarantined(fault), Some(true));
    assert_eq!(
        w.set_one_way_surface(shape, None),
        Err(PhysicsError::InvalidParameter)
    );
    let other = w.create_body(BodyDesc3d::dynamic_at(Vec3::X)).unwrap();
    let stale = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    w.destroy_body(stale).unwrap();
    let chunk = w
        .mount_static_chunk(StaticChunkBvh4_3d::prepare(
            DVec3::ZERO,
            alloc::vec![Bvh4Leaf3d {
                bounds: Aabb3::new(Vec3::splat(-0.5), Vec3::splat(0.5)),
                leaf_id: 7,
                tie_key: 0,
                filter: CollisionFilter::ALL,
            }],
        ))
        .unwrap();
    let mounted = w.s.chunks.entries[0].body;
    let leaf = w.s.chunks.entries[0].leaves[0].1;
    assert_eq!(
        w.set_one_way_surface(leaf, None),
        Err(PhysicsError::InvalidHandle)
    );
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    for (bad, error) in [
        (fault, PhysicsError::InvalidParameter),
        (stale, PhysicsError::InvalidHandle),
        (mounted, PhysicsError::InvalidHandle),
    ] {
        assert_eq!(w.destroy_bodies_batch(&[other, fault, bad]), Err(error));
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
    }
    w.destroy_bodies_batch(&[other, fault]).unwrap();
    assert_eq!(w.is_body_quarantined(fault), None);
    assert_eq!(w.body_transform(other), None);
    assert_eq!(w.shape_owner(shape), None);
    w.unmount_static_chunk(chunk).unwrap();
    w.validate_invariants().unwrap();
}
