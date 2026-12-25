//! Body bindings for mutable compounds. No aggregate proxy or alternate contact key.
use super::*;
use baryx_foundation::id::IdPool;
use baryx_geom2d::{CompoundChild2d, CompoundChildId, MutableCompoundShape2d};
type Res<T = ()> = Result<T, PhysicsError>;
const BAD: PhysicsError = PhysicsError::InvalidHandle;

/// Identifies one compound on a generational body. Valid across snapshot restore.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct CompoundHandle2d {
    /// Owning rigid body.
    pub body: BodyId,
    /// Zero-based creation order on this body.
    pub ordinal: u32,
}
#[derive(Clone, Debug)]
pub(super) struct Binding {
    pub(super) handle: CompoundHandle2d,
    pub(super) ids: IdPool,
    pub(super) shapes: Vec<Option<ShapeId>>,
}
#[derive(Clone, Debug, Default)]
pub(super) struct Bindings(pub(super) Vec<Binding>);
impl Bindings {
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

    fn index(&self, h: CompoundHandle2d) -> Res<usize> {
        self.0
            .binary_search_by_key(&h, |b| b.handle)
            .map_err(|_| BAD)
    }
    pub(super) fn retire(&mut self, body: BodyId) {
        self.0.retain(|b| b.handle.body != body)
    }
    // Also handles a direct detach_shape through the ordinary rigid API.
    pub(super) fn detach(&mut self, body: BodyId, id: ShapeId) {
        for b in self.0.iter_mut().filter(|b| b.handle.body == body) {
            if let Some(i) = b.shapes.iter().position(|&s| s == Some(id))
                && let Some(g) = b.ids.generation_of(i as u32)
            {
                b.ids.free(i as u32, g);
                b.shapes[i] = None;
                break;
            }
        }
    }
}
impl From<CompoundChild2d> for ShapeDesc2d {
    fn from(child: CompoundChild2d) -> Self {
        let mut d = Self::new(child.shape);
        d.density = child.density;
        d.local_transform = child.local_transform;
        d.friction = child.friction;
        d.restitution = child.restitution;
        d.filter = child.filter;
        d
    }
}
impl World2d {
    /// Atomically attach each live child, preserving local IDs and unused generations.
    /// Subsequent descriptor edits are independent of this binding.
    pub fn attach_mutable_compound(
        &mut self,
        body: BodyId,
        desc: &MutableCompoundShape2d,
    ) -> Res<CompoundHandle2d> {
        self.reject_if_stepping()?;
        let kind = self.body_type(body).ok_or(BAD)?;
        let bindings = &self.compounds.0;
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
        let handle = CompoundHandle2d { body, ordinal };
        let ids = desc.child_ids();
        let mut shapes = alloc::vec![None;ids.high_water_mark()];
        if desc.child_count() > 0 {
            // Stage at the tail so mass validation can walk the ordinary intrusive
            // list once. Until it succeeds no live slot or allocator is changed.
            let base = self.shapes.len();
            let mut slots = self.shape_ids.clone();
            let mut next = self.bodies[body.index as usize];
            let count = desc.child_count();
            if base
                .checked_add(count)
                .is_none_or(|n| n > u32::MAX as usize)
            {
                return Err(PhysicsError::CapacityExceeded);
            }
            self.shapes
                .try_reserve(count)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            let stage = (|| {
                for (id, c) in desc.children() {
                    let mut sh = self.prepare_shape(body, c.clone().into())?.0;
                    if slots.next_slot() >= baryx_core::MAX_DENSE_SLOTS {
                        return Err(PhysicsError::CapacityExceeded);
                    }
                    let (index, generation) = slots.try_alloc()?;
                    shapes[id.index as usize] = Some(ShapeId::from_raw(index, generation));
                    sh.next_body_shape = next.first_shape;
                    next.first_shape = self.shapes.len() as u32;
                    self.shapes.push(sh);
                }
                if kind == BodyType::Dynamic {
                    self.recompute_body_mass(&mut next, &self.shapes[base + count - 1], false)?;
                }
                Ok(())
            })();
            if let Err(e) = stage {
                self.shapes.truncate(base);
                return Err(e);
            }
            // Reused slots precede the staged tail. Fresh slots never move right.
            next.first_shape = self.bodies[body.index as usize].first_shape;
            for (i, id) in shapes.iter().flatten().enumerate() {
                let mut sh = core::mem::take(&mut self.shapes[base + i]);
                sh.next_body_shape = next.first_shape;
                self.shapes[id.index as usize] = sh;
                next.first_shape = id.index;
            }
            self.shapes.truncate(slots.high_water_mark());
            self.shape_ids = slots;
            self.bodies[body.index as usize] = next;
            Arc::make_mut(&mut self.shape_revision);
            self.finish_attach(body, kind, false, count as u32);
        }
        Arc::make_mut(&mut self.compounds).0.insert(
            i,
            Binding {
                handle,
                ids,
                shapes,
            },
        );
        Ok(handle)
    }
    /// Resolve a live child to its ordinary per-instance contact and query handle.
    pub fn compound_child_shape_id(
        &self,
        h: CompoundHandle2d,
        child: CompoundChildId,
    ) -> Res<ShapeId> {
        let bindings = &self.compounds;
        let b = &bindings.0[bindings.index(h)?];
        if !b.ids.is_valid(child.index, child.generation) {
            return Err(BAD);
        }
        let id = b.shapes[child.index as usize].ok_or(BAD)?;
        if !self.shape_ids.is_valid(id.index, id.generation) {
            return Err(BAD);
        }
        Ok(id)
    }
    /// Add one physical or sensor instance with its own material and filter.
    pub fn add_compound_child(
        &mut self,
        h: CompoundHandle2d,
        child: impl Into<ShapeDesc2d>,
    ) -> Res<CompoundChildId> {
        self.reject_if_stepping()?;
        let i = self.compounds.index(h)?;
        let mut ids = self.compounds.0[i].ids.clone();
        let (index, generation) = ids.try_alloc()?;
        let id = self.attach_shape(h.body, child.into())?;
        let b = &mut Arc::make_mut(&mut self.compounds).0[i];
        b.ids = ids;
        if index as usize == b.shapes.len() {
            b.shapes.push(None);
        }
        b.shapes[index as usize] = Some(id);
        Ok(CompoundChildId { index, generation })
    }
    /// Retire only the selected child, recomputing mass and waking its neighbors.
    pub fn remove_compound_child(&mut self, h: CompoundHandle2d, child: CompoundChildId) -> Res {
        self.reject_if_stepping()?;
        let id = self.compound_child_shape_id(h, child)?;
        self.detach_shape(id)
    }
    /// Move a child without changing its handles, material or one-way surface policy.
    pub fn update_compound_child_transform(
        &mut self,
        h: CompoundHandle2d,
        child: CompoundChildId,
        mut tf: Transform2,
    ) -> Res {
        self.reject_if_stepping()?;
        let id = self.compound_child_shape_id(h, child)?;
        if !tf.p.is_finite() || !tf.q.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if abs_f32(tf.q.cos * tf.q.cos + tf.q.sin * tf.q.sin - 1.) > 1e-5 {
            return Err(PhysicsError::InvalidParameter);
        }
        let i = id.index as usize;
        let shape = &mut self.shapes[i];
        if tf == shape.local_transform {
            return Ok(());
        }
        tf.q = tf.q.normalize();
        let world_tf = compose_transform_2d(self.bodies[h.body.index as usize].transform, tf);
        let aabb = shape.shape.compute_aabb(world_tf);
        if !aabb.min.is_finite() || !aabb.max.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let sensor = shape.is_sensor;
        let old_tf = core::mem::replace(&mut shape.local_transform, tf);
        let old_aabb = core::mem::replace(&mut shape.aabb, aabb);
        if let Err(e) = self.finish_fixture_change(id, old_aabb, sensor) {
            self.shapes[i].local_transform = old_tf;
            self.shapes[i].aabb = old_aabb;
            return Err(e);
        }
        Ok(())
    }
}

#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Attach a compound with local child poses.
    pub fn attach_mutable_compound(
        &mut self,
        body: BodyId,
        desc: &MutableCompoundShape2d,
    ) -> Res<CompoundHandle2d> {
        self.inner.attach_mutable_compound(body, desc)
    }
    /// Resolve a child to its fixture.
    pub fn compound_child_shape_id(&self, h: CompoundHandle2d, c: CompoundChildId) -> Res<ShapeId> {
        self.inner.compound_child_shape_id(h, c)
    }
    /// Add a child fixture.
    pub fn add_compound_child(
        &mut self,
        h: CompoundHandle2d,
        c: impl Into<ShapeDesc2d>,
    ) -> Res<CompoundChildId> {
        self.inner.add_compound_child(h, c)
    }
    /// Retire a child and its fixture.
    pub fn remove_compound_child(&mut self, h: CompoundHandle2d, c: CompoundChildId) -> Res {
        self.inner.remove_compound_child(h, c)
    }
    /// Move a child in body-local coordinates.
    pub fn update_compound_child_transform(
        &mut self,
        h: CompoundHandle2d,
        c: CompoundChildId,
        tf: Transform2,
    ) -> Res {
        self.inner.update_compound_child_transform(h, c, tf)
    }
}
