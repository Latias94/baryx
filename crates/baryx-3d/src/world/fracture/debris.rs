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
    slots: Vec<Slot>,
    free: Vec<usize>,
    sequence: u64,
    filter: Option<CollisionFilter>,
}

/// Fixed-capacity pool of precreated one-fixture rigid bodies.
pub struct DebrisPool3d {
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
        world.transaction(|world| {
            world.prepare_shape_edit_ids();
            for _ in 0..capacity {
                let body = world.create_body(BodyDesc3d::dynamic_at(origin))?;
                world.set_body_enabled(body, false)?;
                let shape = world.attach_shape(body, fixture.clone())?;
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
            Ok(())
        })?;
        Ok(Self {
            slots,
            sequence: 0,
            staged: Vec::with_capacity(capacity),
            free: (0..capacity).rev().collect(),
            debris_filter,
        })
    }

    /// Capture alongside the world at the same tick. Reuse the output across ticks.
    pub fn capture_snapshot(&self, out: &mut DebrisPoolState3d) {
        out.slots.clone_from(&self.slots);
        out.free.clone_from(&self.free);
        out.sequence = self.sequence;
        out.filter = Some(self.debris_filter);
    }

    /// Restore after restoring the corresponding world snapshot.
    pub fn restore_snapshot(&mut self, state: &DebrisPoolState3d) -> Res {
        check(state.slots.len() == self.slots.len() && state.filter == Some(self.debris_filter))?;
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
        let index = self
            .free
            .last()
            .copied()
            .or_else(|| {
                self.slots
                    .iter()
                    .enumerate()
                    .max_by_key(|(index, slot)| {
                        (
                            slot.lod,
                            ::core::cmp::Reverse(slot.activated),
                            ::core::cmp::Reverse(*index),
                        )
                    })
                    .map(|(index, _)| index)
            })
            .ok_or(BAD)?;
        let mut slot = self.slots[index];
        let generation = slot
            .generation
            .checked_add(1)
            .ok_or(PhysicsError::CapacityExceeded)?;
        let activated = self
            .sequence
            .checked_add(1)
            .ok_or(PhysicsError::CapacityExceeded)?;
        check(
            desc.body_type == BodyType::Dynamic
                && !desc.start_asleep
                && !fixture.is_sensor
                && !fixture.shape.is_empty(),
        )?;
        validate_body(&desc)?;
        world.shape_transaction(|world| {
            let intact = slot.intact(world);
            if !intact {
                world.prepare_shape_edit_ids();
                if !slot.body_live(world) {
                    slot.body = world.create_body(BodyDesc3d::dynamic_at(desc.position))?;
                }
            }
            // Reuse the live proxy on eviction. Parking and reinserting it would
            // append duplicate discovery work for every activation in a storm.
            world.set_body_transform(slot.body, desc.position, desc.rotation)?;
            if intact {
                world.edit(slot.shape, |stored| *stored = fixture)?;
            } else {
                slot.shape = world.attach_shape(slot.body, fixture)?;
            }
            world.set_body_enabled(slot.body, true)?;
            world.set_body_can_sleep(slot.body, desc.enable_sleep)?;
            world.set_body_bullet(slot.body, desc.is_bullet)?;
            world.set_body_locked_axes(
                slot.body,
                LockedAxes3d(desc.locked_axes.0 | if desc.fixed_rotation { 56 } else { 0 }),
            )?;
            world.set_body_damping(slot.body, desc.linear_damping, desc.angular_damping)?;
            world.set_body_gravity_scale(slot.body, desc.gravity_scale)?;
            let body = world.s.slot(slot.body)?;
            let sim = world.s.sim_mut(body);
            sim.steps = desc.extra_substeps;
            sim.iters = desc.extra_solver_iterations;
            sim.reset_sleep();
            sim.clear_forces();
            *pooled(
                &mut world.s.users,
                slot.body.index as usize,
                &mut world.pools.cow.user,
                world.limits.is_some(),
            )? = desc.user_data;
            world.set_body_velocity(slot.body, desc.linear_velocity, desc.angular_velocity)
        })?;
        // Filter changes and reactivations can still reinsert proxies. Coalesce
        // those pending IDs once per pool turnover, retaining pair discovery.
        if activated.is_multiple_of(self.slots.len() as u64) {
            world.awake.flush_sparse_bounds();
        }
        self.sequence = activated;
        let event = if slot.lod == DebrisLod3d::Recycled {
            self.free.pop();
            None
        } else {
            Some(DebrisEvent3d {
                handle: DebrisHandle3d {
                    slot: index,
                    generation: slot.generation,
                },
                chunk: slot.chunk,
            })
        };
        self.slots[index] = Slot {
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
            world.shape_transaction(apply)?;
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
