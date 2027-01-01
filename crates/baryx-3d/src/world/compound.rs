//! Body bindings for mutable compounds. Child handles remain independent of spatial grouping.
use super::*;

/// Identifies one compound on a generational body. Valid across snapshot restore.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct CompoundHandle3d {
    /// Owning rigid body.
    pub body: BodyId,
    pub(super) ordinal: u32,
}
#[derive(Clone)]
pub(super) struct Binding {
    pub(super) handle: CompoundHandle3d,
    pub(super) ids: IdPool,
    pub(super) shapes: Vec<Option<ShapeId>>,
}
#[derive(Clone, Default)]
pub(super) struct Bindings(pub(super) Vec<Binding>, Vec<(u32, u32)>);
impl Bindings {
    // Live generations are odd. Zero marks an unbound slot. This index shares
    // the directory's snapshot Arc but is excluded from the digest and wire.
    pub(super) fn child(&self, id: ShapeId) -> Option<u32> {
        let &(generation, child) = self.1.get(id.index as usize)?;
        (generation != 0 && generation == id.generation).then_some(child)
    }

    fn bind(&mut self, id: ShapeId, child: u32) -> Res {
        let slot = id.index as usize;
        if slot >= self.1.len() {
            rollback::reserve(&mut self.1, slot + 1)?;
            self.1.resize(slot + 1, (0, 0));
        }
        self.1[slot] = (id.generation, child);
        Ok(())
    }

    pub(super) fn restore_index(ids: &mut Arc<Ids>) -> Res {
        let bindings = &ids.compounds;
        if !bindings.1.is_empty() || !bindings.0.iter().any(|b| b.ids.live_count() != 0) {
            return Ok(());
        }
        let bindings = &mut Arc::make_mut(ids).compounds;
        for i in 0..bindings.0.len() {
            for child in 0..bindings.0[i].shapes.len() {
                if let Some(id) = bindings.0[i].shapes[child] {
                    bindings.bind(id, child as u32)?;
                }
            }
        }
        Ok(())
    }

    // Joint retirement does not change child bindings. Reuse both the
    // directory and each binding's nested allocation on replay.
    pub(super) fn copy_into(&self, dst: &mut Self) {
        dst.1.clone_from(&self.1);
        dst.0.truncate(self.0.len());
        for (i, src) in self.0.iter().enumerate() {
            if let Some(out) = dst.0.get_mut(i) {
                out.handle = src.handle;
                src.ids.copy_into(&mut out.ids);
                out.shapes.clone_from(&src.shapes);
            } else {
                dst.0.push(src.clone());
            }
        }
    }
    pub(super) fn hash(&self, h: &mut CanonicalHasher) {
        h.push_u64(self.0.len() as u64);
        for binding in &self.0 {
            h.push_u64(binding.handle.body.raw());
            h.push_u32(binding.handle.ordinal);
            h.push_u64(binding.ids.epoch());
            h.push_u64(binding.ids.high_water_mark() as u64);
            for &generation in binding.ids.generations() {
                h.push_u32(generation);
            }
            h.push_u64(binding.shapes.len() as u64);
            for shape in &binding.shapes {
                h.push_u64(shape.map_or(0, |id| id.raw()));
            }
        }
    }

    fn index(&self, h: CompoundHandle3d) -> Res<usize> {
        self.0
            .binary_search_by_key(&h, |b| b.handle)
            .map_err(|_| BAD)
    }
    pub(super) fn retire(&mut self, body: BodyId) {
        self.0.retain(|b| {
            if b.handle.body != body {
                return true;
            }
            for id in b.shapes.iter().flatten() {
                self.1[id.index as usize] = (0, 0);
            }
            false
        })
    }
    // Also handles a direct detach_shape through the ordinary rigid API.
    pub(super) fn detach(&mut self, body: BodyId, id: ShapeId) {
        let Some(child) = self.child(id) else { return };
        let i = child as usize;
        for b in self.0.iter_mut().filter(|b| b.handle.body == body) {
            if b.shapes.get(i) == Some(&Some(id))
                && let Some(g) = b.ids.generation_of(i as u32)
            {
                b.ids.free(i as u32, g);
                b.shapes[i] = None;
                self.1[id.index as usize] = (0, 0);
                break;
            }
        }
    }
}
impl From<CompoundChild3d> for ShapeDesc3d {
    fn from(child: CompoundChild3d) -> Self {
        let mut d = Self::new(child.shape);
        d.density = child.density;
        d.local_transform = child.local_transform;
        d.friction = child.friction;
        d.restitution = child.restitution;
        d.filter = child.filter;
        d
    }
}
impl<P: WorldPos3> World3dCore<P> {
    /// Atomically attach each live child, preserving local IDs and unused generations.
    /// Subsequent descriptor edits are independent of this binding.
    pub fn attach_mutable_compound(
        &mut self,
        body: BodyId,
        desc: &MutableCompoundShape3d,
    ) -> Res<CompoundHandle3d> {
        self.s.editable(body)?;
        let bindings = &self.s.ids.compounds.0;
        let i = bindings.partition_point(|b| b.handle.body <= body);
        let ordinal = if i > 0 && bindings[i - 1].handle.body == body {
            bindings[i - 1]
                .handle
                .ordinal
                .checked_add(1)
                .ok_or(PhysicsError::CapacityExceeded)?
        } else {
            0
        };
        let handle = CompoundHandle3d { body, ordinal };
        let ids = desc.child_ids();
        let mut shapes = alloc::vec![None;ids.high_water_mark()];
        self.transaction(|w| {
            for (id, c) in desc.children() {
                let shape = w.attach_fixture(body, c.clone().into(), true, true)?;
                Arc::make_mut(&mut w.s.ids)
                    .compounds
                    .bind(shape, id.index)?;
                shapes[id.index as usize] = Some(shape);
            }
            let slot = w.s.slot(body)?;
            let added = shapes.iter().any(Option::is_some);
            if slot.body_type() == BodyType::Dynamic && added {
                let mass = w.proposed_mass(slot, BodyType::Dynamic, None, None)?;
                w.clear_mass_override(body);
                if slot.set_index >= FIRST_SLEEPING_SET {
                    let slab = w.s.sets.sleeping_set_mut(slot.set_index).ok_or(BAD)?;
                    let sim = &mut slab.bodies[slot.local_index as usize];
                    (sim.center, sim.inv_mass, sim.inertia) = mass;
                    slab.contacts.reset_body_impulses(body);
                    w.reset_links(body);
                } else {
                    w.commit_mass(slot, mass);
                }
            }
            if added && slot.body_type() != BodyType::Static {
                w.proxies(slot, true)?;
            }
            Arc::make_mut(&mut w.s.ids).compounds.0.insert(
                i,
                Binding {
                    handle,
                    ids,
                    shapes,
                },
            );
            Ok(())
        })?;
        Ok(handle)
    }
    /// Resolve a live child to its ordinary per-instance contact and query handle.
    pub fn compound_child_shape_id(
        &self,
        h: CompoundHandle3d,
        child: CompoundChildId,
    ) -> Res<ShapeId> {
        let bindings = &self.s.ids.compounds;
        let b = &bindings.0[bindings.index(h)?];
        if !b.ids.is_valid(child.index, child.generation) {
            return Err(BAD);
        }
        let id = b.shapes[child.index as usize].ok_or(BAD)?;
        self.s.shape(id)?;
        Ok(id)
    }
    /// Add one physical or sensor instance with its own material and filter.
    pub fn add_compound_child(
        &mut self,
        h: CompoundHandle3d,
        child: impl Into<ShapeDesc3d>,
    ) -> Res<CompoundChildId> {
        let i = self.s.ids.compounds.index(h)?;
        let d = child.into();
        check(!matches!(
            d.shape.baked(),
            Shape3d::HalfSpace(_) | Shape3d::Empty(_)
        ))?;
        let mut result = None;
        self.transaction(|w| {
            let id = w.attach_shape(h.body, d)?;
            let bindings = &mut Arc::make_mut(&mut w.s.ids).compounds;
            let b = &mut bindings.0[i];
            let (index, generation) = b.ids.try_alloc()?;
            if index as usize == b.shapes.len() {
                b.shapes.push(None)
            }
            b.shapes[index as usize] = Some(id);
            bindings.bind(id, index)?;
            result = Some(CompoundChildId { index, generation });
            Ok(())
        })?;
        result.ok_or(BAD)
    }
    /// Retire only the selected child, recomputing mass and waking its neighbors.
    pub fn remove_compound_child(&mut self, h: CompoundHandle3d, child: CompoundChildId) -> Res {
        let id = self.compound_child_shape_id(h, child)?;
        self.shape_transaction(|w| w.detach_shape(id))
    }

    /// Retires the specified children atomically and appends their fixtures in
    /// request order. Reserve output capacity ahead of time for allocation-free reuse.
    pub fn detach_compound_children_into(
        &mut self,
        compound: CompoundHandle3d,
        children: &[CompoundChildId],
        out: &mut Vec<ShapeDesc3d>,
    ) -> Res {
        if children.is_empty() {
            return Ok(());
        }
        if out.capacity() - out.len() < children.len() {
            return Err(PhysicsError::CapacityExceeded);
        }
        let start = out.len();
        let result = self.shape_transaction(|world| {
            for &child in children {
                let id = world.compound_child_shape_id(compound, child)?;
                out.push(world.s.shape(id)?.data().clone());
                world.detach_shape(id)?;
            }
            Ok(())
        });
        if result.is_err() {
            out.truncate(start);
        }
        result
    }

    /// Splits one child onto a new dynamic body with the parent's rigid velocity field.
    pub fn detach_compound_child_to_body(
        &mut self,
        compound: CompoundHandle3d,
        child: CompoundChildId,
    ) -> Res<BodyId> {
        self.detach_compound_children_with_momentum(compound, &[child])
    }

    /// Atomically moves physical children onto one new dynamic body.
    /// The source must be enabled and use shape-derived mass if it is dynamic.
    pub fn detach_compound_children_with_momentum(
        &mut self,
        compound: CompoundHandle3d,
        children: &[CompoundChildId],
    ) -> Res<BodyId> {
        self.split_compound_with_spares(compound, children)
    }

    /// Moves the selected children to a single dynamic body, reusing the world's
    /// spare ID directories and checkpoint on repeated splits and rollback.
    /// Dynamic parents must have shape-derived mass and unlocked axes so the
    /// remaining center of mass can inherit the full rigid velocity field.
    pub fn split_compound_with_spares(
        &mut self,
        compound: CompoundHandle3d,
        children: &[CompoundChildId],
    ) -> Res<BodyId> {
        check(!children.is_empty())?;
        for (index, &child) in children.iter().enumerate() {
            let shape = self.compound_child_shape_id(compound, child)?;
            check(!children[..index].contains(&child) && !self.s.shape(shape)?.data().is_sensor)?;
        }
        self.shape_transaction(|world| {
            world.split_physical_shapes(compound.body, children.len(), |world, index| {
                world.compound_child_shape_id(compound, children[index])
            })
        })
    }

    pub(super) fn split_physical_shapes(
        &mut self,
        owner: BodyId,
        count: usize,
        mut shape_at: impl FnMut(&Self, usize) -> Res<ShapeId>,
    ) -> Res<BodyId> {
        let source = self.s.editable(owner)?;
        check(source.set_index != SET_DISABLED && source.body_type() != BodyType::Kinematic)?;
        check(
            self.s
                .ids
                .overrides
                .binary_search_by_key(&owner, |entry| entry.0)
                .is_err(),
        )?;
        check(source.body_type() != BodyType::Dynamic || source.locked_axes().0 == 0)?;
        let parent = *self.s.sim(source);
        let velocity = self.s.state(source);
        let mut desc = BodyDesc3d::dynamic_at(parent.position);
        desc.rotation = parent.rotation;
        desc.linear_damping = parent.linear_damping;
        desc.angular_damping = parent.angular_damping;
        desc.gravity_scale = parent.gravity_scale;
        self.prepare_shape_edit_ids();
        let detached = self.create_body(desc)?;
        for index in 0..count {
            let shape = shape_at(self, index)?;
            let slot = self.s.shape(shape)?;
            check(slot.owner == owner && !slot.data().is_sensor)?;
            let desc = slot.data().clone();
            self.detach_shape(shape)?;
            self.attach_shape(detached, desc)?;
        }
        let child = self.s.sim(self.s.slot(detached)?);
        if child.inv_mass > 0. {
            let center = child.center;
            let arm = parent.rotation.rotate(center - parent.center);
            self.set_body_velocity(
                detached,
                velocity.lin_vel + velocity.ang_vel.cross(arm),
                velocity.ang_vel,
            )?;
        }
        if source.body_type() == BodyType::Dynamic {
            let remaining = self.s.sim(self.s.slot(owner)?);
            if remaining.inv_mass > 0.0 {
                let arm = parent.rotation.rotate(remaining.center - parent.center);
                self.set_body_velocity(
                    owner,
                    velocity.lin_vel + velocity.ang_vel.cross(arm),
                    velocity.ang_vel,
                )?;
            }
        }
        Ok(detached)
    }
    /// Move a child without changing either handle.
    pub fn update_compound_child_transform(
        &mut self,
        h: CompoundHandle3d,
        child: CompoundChildId,
        tf: Transform3,
    ) -> Res {
        let id = self.compound_child_shape_id(h, child)?;
        self.transaction(|w| w.set_shape_local_transform(id, tf))
    }
}

#[cfg(test)]
#[test]
fn empty_split_has_no_velocity_field() {
    // Public physical fixtures require positive mass. Exercise the empty
    // intermediate body directly at the split boundary.
    let mut world = World3d::new();
    let parent = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))
        .unwrap();
    let shape = Shape3d::Sphere(Sphere3d::try_new(1.).unwrap());
    world.attach_shape(parent, ShapeDesc3d::new(shape)).unwrap();
    world.set_body_velocity(parent, Vec3::X, Vec3::Z).unwrap();
    let child = world
        .split_physical_shapes(parent, 0, |_, _| Err(BAD))
        .unwrap();
    assert_eq!(world.body_velocity(child), Some((Vec3::ZERO, Vec3::ZERO)));
    assert_eq!(world.body_velocity(parent), Some((Vec3::X, Vec3::Z)));
}

#[test]
fn reverse_index_follows_generations_snapshot_and_v1_decode() {
    let mut w = World3d::new();
    let body = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let shape = Shape3d::Box(Box3d::try_new(Vec3::splat(0.25)).unwrap());
    let mut desc = MutableCompoundShape3d::new();
    let first = desc
        .add_child(shape.clone(), Transform3::IDENTITY, 1.)
        .unwrap();
    let second = desc
        .add_child(
            shape.clone(),
            Transform3 {
                p: Vec3::X,
                ..Transform3::IDENTITY
            },
            1.,
        )
        .unwrap();
    let h = w.attach_mutable_compound(body, &desc).unwrap();
    let other = w.attach_mutable_compound(body, &desc).unwrap();
    let old = w.compound_child_shape_id(h, second).unwrap();
    let sibling = w.compound_child_shape_id(other, second).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    w.remove_compound_child(h, second).unwrap();
    assert_eq!(w.s.ids.compounds.child(old), None);
    assert_eq!(w.s.ids.compounds.child(sibling), Some(second.index));
    let new = w
        .add_compound_child(h, ShapeDesc3d::new(shape.clone()))
        .unwrap();
    let id = w.compound_child_shape_id(h, new).unwrap();
    assert_eq!(old.index, id.index);
    assert_ne!(old.generation, id.generation);
    assert_eq!(w.s.ids.compounds.child(old), None);
    assert_eq!(w.s.ids.compounds.child(id), Some(new.index));
    w.detach_shape(id).unwrap();
    let plain = w.attach_shape(body, ShapeDesc3d::new(shape)).unwrap();
    assert_eq!(w.s.ids.compounds.child(plain), None);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(w.s.ids.compounds.child(old), Some(second.index));
    assert_eq!(w.s.ids.compounds.child(id), None);
    w.remove_compound_child(other, first).unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut restored = World3d::new();
    restored.decode_binary_state(&bytes).unwrap();
    restored.validate_invariants().unwrap();
    assert_eq!(restored.s.ids.compounds.child(old), Some(second.index));
    assert_eq!(restored.s.ids.compounds.child(sibling), Some(second.index));
    let mut again = Vec::new();
    restored.encode_binary_state(&mut again).unwrap();
    assert_eq!(bytes, again);
    restored.destroy_body(body).unwrap();
    assert_eq!(restored.s.ids.compounds.child(old), None);
    assert_eq!(restored.s.ids.compounds.child(sibling), None);
}
