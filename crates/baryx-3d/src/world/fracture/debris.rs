use super::*;

/// Debris lifecycle in decreasing order of simulation priority.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DebrisLod3d {
    /// Full gameplay collision.
    FullRigid,
    /// Reduced collision mask.
    DebrisOnly,
    /// Disabled and parked at its final pose.
    Sleeping,
    /// Disabled and available for reuse.
    Recycled,
}

/// Generational reference to one activation of a debris slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DebrisHandle3d {
    slot: usize,
    generation: u64,
}

/// Notification emitted when a debris activation ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DebrisEvent3d {
    /// Retired activation.
    pub handle: DebrisHandle3d,
    /// Host-provided chunk ID.
    pub chunk: u32,
}

#[derive(Clone, Copy, Debug)]
struct Slot {
    body: BodyId,
    shape: ShapeId,
    generation: u64,
    chunk: u32,
    age: u64,
    activated: u64,
    lod: DebrisLod3d,
}

impl Slot {
    fn body_live<P: WorldPos3>(&self, world: &World3dCore<P>) -> bool {
        world
            .s
            .ids
            .body
            .is_valid(self.body.index, self.body.generation)
    }
    fn intact<P: WorldPos3>(&self, world: &World3dCore<P>) -> bool {
        self.body_live(world)
            && world
                .s
                .shape(self.shape)
                .is_ok_and(|shape| shape.owner == self.body)
    }
}

/// Debris activation order, generations and ages for a matching world snapshot.
#[derive(Clone, Debug, Default)]
pub struct DebrisPoolState3d {
    identity: [u8; 32],
    slots: Vec<Slot>,
    free: Vec<usize>,
    sequence: u64,
    filter: Option<CollisionFilter>,
}

/// Fixed-capacity pool of precreated one-fixture rigid bodies.
pub struct DebrisPool3d {
    identity: [u8; 32],
    slots: Vec<Slot>,
    free: Vec<usize>,
    sequence: u64,
    debris_filter: CollisionFilter,
    staged: Vec<Slot>,
}

impl DebrisPool3d {
    /// Creates and disables all pool bodies at setup time.
    pub fn prewarm<P: WorldPos3>(
        world: &mut World3dCore<P>,
        capacity: usize,
        origin: P,
        fixture: &ShapeDesc3d,
        debris_filter: CollisionFilter,
    ) -> Res<Self> {
        check(capacity > 0 && capacity <= baryx_core::MAX_DENSE_SLOTS)?;
        check(!fixture.is_sensor && !fixture.shape.is_empty())?;
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(capacity)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        let item = BodyBatchItem3d {
            body: BodyDesc3d::dynamic_at(origin),
            shapes: ::core::slice::from_ref(fixture),
            enabled: false,
        };
        let mut handles = Vec::new();
        world.create_bodies_batch(&alloc::vec![item;capacity], &mut handles)?;
        // A retired body can be recreated. Keep the original ordered generations
        // as the pool identity even when a live slot changes its handle.
        let mut identity = CanonicalHasher::new("baryx.debris-pool3d.v1");
        for body in handles {
            identity.push_u64(body.raw());
            let shape = world.s.sim(world.s.slot(body)?).head.ok_or(BAD)?;
            slots.push(Slot {
                body,
                shape,
                generation: 0,
                activated: 0,
                chunk: 0,
                age: 0,
                lod: DebrisLod3d::Recycled,
            });
        }
        Ok(Self {
            identity: identity.finalize(),
            slots,
            sequence: 0,
            staged: Vec::with_capacity(capacity),
            free: (0..capacity).rev().collect(),
            debris_filter,
        })
    }

    /// Capture alongside the world at the same tick. Reuse the output across ticks.
    pub fn capture_snapshot(&self, out: &mut DebrisPoolState3d) {
        out.identity = self.identity;
        out.slots.clone_from(&self.slots);
        out.free.clone_from(&self.free);
        out.sequence = self.sequence;
        out.filter = Some(self.debris_filter);
    }

    /// Restore after restoring the corresponding world snapshot.
    pub fn restore_snapshot(&mut self, state: &DebrisPoolState3d) -> Res {
        check(state.slots.len() == self.slots.len() && state.filter == Some(self.debris_filter))?;
        if state.identity != self.identity {
            return Err(PhysicsError::InvalidHandle);
        }
        self.slots.clone_from(&state.slots);
        self.free.clone_from(&state.free);
        self.sequence = state.sequence;
        Ok(())
    }

    /// Number of precreated slots.
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Current simulation priority of a live activation.
    pub fn lod(&self, handle: DebrisHandle3d) -> Option<DebrisLod3d> {
        self.body(handle).map(|_| self.slots[handle.slot].lod)
    }

    /// Resolves an activation while it is live.
    pub fn body(&self, handle: DebrisHandle3d) -> Option<BodyId> {
        let slot = self.slots.get(handle.slot)?;
        (slot.generation == handle.generation && slot.lod != DebrisLod3d::Recycled)
            .then_some(slot.body)
    }

    /// Activates a slot. A full pool evicts by lowest simulation priority then least recent activation.
    pub fn spawn<P: WorldPos3>(
        &mut self,
        world: &mut World3dCore<P>,
        chunk: u32,
        desc: BodyDesc3d<P>,
        fixture: ShapeDesc3d,
    ) -> Res<(DebrisHandle3d, Option<DebrisEvent3d>)> {
        let mut free = self.free.len();
        let mut sequence = self.sequence;
        let result = world.debris_transaction(|w| {
            let result = Self::activate(
                &mut self.slots,
                &self.free[..free],
                &mut sequence,
                w,
                (chunk, desc, fixture),
            )?;
            if result.1.is_none() {
                free -= 1;
            }
            w.solver.invalidate_plan();
            Ok(result)
        })?;
        self.free.truncate(free);
        self.sequence = sequence;
        Ok(result)
    }

    /// Activate a fracture burst in input order. Append all handles and eviction
    /// events only on success, rolling back the pool and world together on error.
    pub fn spawn_batch<P: WorldPos3>(
        &mut self,
        world: &mut World3dCore<P>,
        items: &[(u32, BodyDesc3d<P>, ShapeDesc3d)],
        out_handles: &mut Vec<DebrisHandle3d>,
        out_events: &mut Vec<DebrisEvent3d>,
    ) -> Res {
        if items.is_empty() {
            return Ok(());
        }
        out_handles
            .try_reserve(items.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        out_events
            .try_reserve(items.len().saturating_sub(self.free.len()))
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        let (h, e) = (out_handles.len(), out_events.len());
        self.staged.clone_from(&self.slots);
        let mut free = self.free.len();
        let mut sequence = self.sequence;
        let result = world.debris_transaction(|w| {
            for item in items.iter().cloned() {
                let (handle, event) =
                    Self::activate(&mut self.staged, &self.free[..free], &mut sequence, w, item)?;
                if let Some(ev) = event {
                    out_events.push(ev);
                } else {
                    free -= 1;
                }
                out_handles.push(handle);
            }
            w.solver.invalidate_plan();
            Ok(())
        });
        if result.is_ok() {
            ::core::mem::swap(&mut self.slots, &mut self.staged);
            self.free.truncate(free);
            self.sequence = sequence;
        } else {
            out_handles.truncate(h);
            out_events.truncate(e);
        }
        result
    }
    fn activate<P: WorldPos3>(
        slots: &mut [Slot],
        free: &[usize],
        sequence: &mut u64,
        w: &mut World3dCore<P>,
        (chunk, desc, mut fixture): (u32, BodyDesc3d<P>, ShapeDesc3d),
    ) -> Res<(DebrisHandle3d, Option<DebrisEvent3d>)> {
        let index = free
            .last()
            .copied()
            .or_else(|| {
                slots
                    .iter()
                    .enumerate()
                    .max_by_key(|(i, s)| {
                        (
                            s.lod,
                            ::core::cmp::Reverse(s.activated),
                            ::core::cmp::Reverse(*i),
                        )
                    })
                    .map(|(i, _)| i)
            })
            .ok_or(BAD)?;
        let mut slot = slots[index];
        let generation = slot
            .generation
            .checked_add(1)
            .ok_or(PhysicsError::CapacityExceeded)?;
        let activated = sequence
            .checked_add(1)
            .ok_or(PhysicsError::CapacityExceeded)?;
        check(
            desc.body_type == BodyType::Dynamic
                && !desc.start_asleep
                && !fixture.is_sensor
                && !fixture.shape.is_empty(),
        )?;
        let rotation = validate_body(&desc)?;
        validate_shape(&mut fixture, BodyType::Dynamic)?;
        if !slot.intact(w) {
            w.prepare_shape_edit_ids();
            if !slot.body_live(w) {
                slot.body = w.create_body(BodyDesc3d::dynamic_at(desc.position))?;
            }
            slot.shape = w.attach_shape(slot.body, fixture.clone())?;
        }
        w.reconfigure_debris_slot(slot, desc, rotation, fixture)?;
        if activated.is_multiple_of(slots.len() as u64) {
            w.layers.awake.flush_sparse_bounds();
        }
        let event = (slot.lod != DebrisLod3d::Recycled).then_some(DebrisEvent3d {
            handle: DebrisHandle3d {
                slot: index,
                generation: slot.generation,
            },
            chunk: slot.chunk,
        });
        *sequence = activated;
        slots[index] = Slot {
            generation,
            activated,
            chunk,
            age: 0,
            lod: DebrisLod3d::FullRigid,
            ..slot
        };
        Ok((
            DebrisHandle3d {
                slot: index,
                generation,
            },
            event,
        ))
    }

    /// Advances slot ages and transitions in ascending slot order.
    /// Reserve space for at most one recycle event per slot before calling.
    pub fn advance<P: WorldPos3>(
        &mut self,
        world: &mut World3dCore<P>,
        thresholds: [u64; 3],
        events: &mut Vec<DebrisEvent3d>,
    ) -> Res {
        check(thresholds[0] <= thresholds[1] && thresholds[1] <= thresholds[2])?;
        self.staged.clone_from(&self.slots);
        let mut retiring = 0;
        let mut parking = false;
        let mut changed = false;
        for slot in &mut self.staged {
            if slot.lod == DebrisLod3d::Recycled {
                continue;
            }
            slot.age = slot.age.saturating_add(1);
            let lod = if slot.age >= thresholds[2] || !slot.intact(world) {
                retiring += 1;
                DebrisLod3d::Recycled
            } else if slot.age >= thresholds[1] {
                DebrisLod3d::Sleeping
            } else if slot.age >= thresholds[0] {
                DebrisLod3d::DebrisOnly
            } else {
                DebrisLod3d::FullRigid
            };
            changed |= lod > slot.lod;
            parking |= slot.lod < DebrisLod3d::Sleeping && lod >= DebrisLod3d::Sleeping;
            slot.lod = slot.lod.max(lod);
        }
        if retiring > events.capacity() - events.len() {
            return Err(PhysicsError::CapacityExceeded);
        }
        let apply = |world: &mut World3dCore<P>| {
            for (old, slot) in self.slots.iter().zip(&self.staged) {
                if old.lod == slot.lod {
                    continue;
                }
                match slot.lod {
                    DebrisLod3d::FullRigid => {}
                    DebrisLod3d::DebrisOnly => {
                        world.set_shape_filter(slot.shape, self.debris_filter)?
                    }
                    DebrisLod3d::Sleeping | DebrisLod3d::Recycled => {
                        if slot.body_live(world) {
                            world.set_body_enabled(slot.body, false)?;
                        }
                    }
                }
            }
            Ok(())
        };
        // Parking mutates the disabled set. Use its pooled transaction checkpoint
        // to avoid cloning the cold directory on each pool turnover.
        if parking {
            world.debris_transaction(apply)?;
        } else if changed {
            world.transaction(apply)?;
        }
        // Publish only once every world edit succeeded. Both buffers are preallocated.
        for (index, (old, slot)) in self.slots.iter().zip(&self.staged).enumerate() {
            if old.lod != slot.lod && slot.lod == DebrisLod3d::Recycled {
                self.free.push(index);
                events.push(DebrisEvent3d {
                    handle: DebrisHandle3d {
                        slot: index,
                        generation: slot.generation,
                    },
                    chunk: slot.chunk,
                });
            }
        }
        ::core::mem::swap(&mut self.slots, &mut self.staged);
        Ok(())
    }
}

impl<P: WorldPos3> World3dCore<P> {
    fn reconfigure_debris_slot(
        &mut self,
        slot: Slot,
        d: BodyDesc3d<P>,
        rotation: Quat,
        fixture: ShapeDesc3d,
    ) -> Res {
        let id = slot.body;
        let old = self.s.editable(id)?;
        check(old.shape_count == 1 && old.body_type() == BodyType::Dynamic)?;
        let (mut next, mut sim, state) = Self::body_parts(id, d, rotation);
        self.validate_bounds(&sim, &fixture)?;
        self.invalidate(id, None)?;
        let old = self.s.slot(id)?;
        let previous = *self.s.sim(old);
        if old.set_index == SET_AWAKE {
            self.note_move(&previous, false, false, true);
        }
        sim.head = Some(slot.shape);
        next.shape_count = 1;
        if old.set_index == SET_DISABLED {
            self.broad.relink |= self.s.custom.participant_changed(id, &mut self.islands);
            self.take(old)?;
            self.put(next, sim, state)?;
        } else {
            next.local_index = old.local_index;
            if old.flags() & body_flags::IS_BULLET != next.flags() & body_flags::IS_BULLET {
                match self.s.continuous.binary_search(&id) {
                    Ok(i) => {
                        self.s.continuous.remove(i);
                    }
                    Err(i) => self.s.continuous.insert(i, id),
                }
            }
            self.awake_sleep_eligible_count = None;
            *self.slot_mut(id.index)? = next;
            *self.sim_mut(next) = sim;
            self.s.sets.awake_set.states[next.local_index as usize] = state;
        }
        let sh = self.shape_mut(slot.shape)?;
        let old_hook = sh.data().enable_contact_hooks;
        let new_hook = fixture.enable_contact_hooks;
        sh.sqrt_friction = sqrt_f32(fixture.friction);
        sh.desc = Some(fixture);
        self.s.hooked_shape_count =
            self.s.hooked_shape_count - u32::from(old_hook) + u32::from(new_hook);
        self.s.sensors.register(slot.shape, false);
        self.clear_mass_override(id);
        let body = self.s.slot(id)?;
        let mass = self.proposed_mass(body, BodyType::Dynamic, None, None)?;
        self.s.sets.awake_set.states[body.local_index as usize].lin_vel =
            self.shifted_velocity(body, mass.0);
        let b = self.sim_mut(body);
        (b.center, b.inv_mass, b.inertia) = mass;
        *pooled(
            &mut self.s.users,
            id.index as usize,
            &mut self.pools.cow.user,
            self.limits.is_some(),
        )? = d.user_data;
        self.proxy(slot.shape, true)
    }
}

#[test]
fn snapshot_rejects_another_pool_with_the_same_capacity_and_filter() {
    let mut w = World3d::new();
    let fixture = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
    let mut pool =
        || DebrisPool3d::prewarm(&mut w, 2, Vec3::ZERO, &fixture, CollisionFilter::ALL).unwrap();
    let a = pool();
    let mut b = pool();
    let original = b.slots[0].body;
    let mut state = DebrisPoolState3d::default();
    a.capture_snapshot(&mut state);
    assert_eq!(b.restore_snapshot(&state), Err(PhysicsError::InvalidHandle));
    assert_eq!(b.slots[0].body, original);
}
