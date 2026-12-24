//! Fixture replacement and removal share mass validation and cache retirement.
use super::*;
impl World2d {
    /// Detach a fixture and retire its generational handle.
    pub fn detach_shape(&mut self, id: ShapeId) -> Result<(), PhysicsError> {
        self.change_fixture(id, None)
    }
    /// Replace a fixture in place, retaining the handle and clearing its passage policy.
    pub fn replace_shape(&mut self, id: ShapeId, desc: ShapeDesc2d) -> Result<(), PhysicsError> {
        self.change_fixture(id, Some(desc))
    }
    fn change_fixture(
        &mut self,
        id: ShapeId,
        desc: Option<ShapeDesc2d>,
    ) -> Result<(), PhysicsError> {
        if !self.shape_ids.is_valid(id.index, id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        let i = id.index as usize;
        let owner = self.shapes[i].body_id;
        let bi = owner.index as usize;
        let mut body = self.bodies[bi];
        let next = self.shapes[i].next_body_shape;
        let kind = self
            .body_slots
            .get(bi)
            .ok_or(PhysicsError::InvalidHandle)?
            .body_type();
        let mut replacement = if let Some(desc) = desc {
            self.prepare_shape(owner, desc)?.0
        } else {
            ShapeRecord2d {
                body_id: owner,
                ..Default::default()
            }
        };
        replacement.next_body_shape = next;
        // Keep the old link in place for both mass passes, skipping an inactive slot.
        let old = core::mem::replace(&mut self.shapes[i], replacement);
        if kind == BodyType::Dynamic
            && let Err(e) = self.recompute_body_mass(
                &mut body,
                &self.shapes[self.bodies[bi].first_shape as usize],
                true,
            )
        {
            self.shapes[i] = old;
            return Err(e);
        }
        if !self.shapes[i].alive {
            if body.first_shape == id.index {
                body.first_shape = next
            } else {
                let mut cursor = body.first_shape;
                while let Some(s) = self.shapes.get_mut(cursor as usize) {
                    if s.next_body_shape == id.index {
                        s.next_body_shape = next;
                        break;
                    }
                    cursor = s.next_body_shape;
                }
            }
            self.shape_ids.free(id.index, id.generation);
            if let Some(slot) = self.body_slots.get_mut(bi) {
                slot.shape_count -= 1;
            }
        }
        Arc::make_mut(&mut self.shape_revision);
        self.bodies[bi] = body;
        self.one_way_count -= usize::from(old.one_way.is_some());
        self.passages.retain(|p| {
            p.surface != id && p.trigger != Some(id) && !(p.trigger.is_none() && p.body == owner)
        });
        self.latches.retain(|l| l.a != id && l.b != id);
        self.prune_passages(true);
        self.wake_sleepers(false);
        self.resume_contacts();
        self.contacts.retain(|c| {
            if c.shape_a != id && c.shape_b != id {
                return true;
            }
            if c.touching {
                emit_transition(&mut self.pending_lifecycle_events, c, false)
            }
            false
        });
        self.pending_lifecycle_events.sort_canonical();
        if kind == BodyType::Static {
            self.static_bvh_dirty = true
        } else {
            self.awake_bvh_dirty = true
        }
        Ok(())
    }
}
#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Retire a fixture and its passage policy.
    pub fn detach_shape(&mut self, id: ShapeId) -> Result<(), PhysicsError> {
        self.inner.detach_shape(id)
    }
    /// Replace a fixture, keeping the shape handle.
    pub fn replace_shape(&mut self, id: ShapeId, d: ShapeDesc2d) -> Result<(), PhysicsError> {
        self.inner.replace_shape(id, d)
    }
    /// Create a hybrid world at zero origin.
    pub fn with_config(g: Vec2, c: SolverConfig) -> Self {
        Self::with_origin(DVec2::ZERO, g, c)
    }
    /// Validate configuration before creating a hybrid world.
    pub fn try_with_config(g: Vec2, c: SolverConfig) -> Result<Self, PhysicsError> {
        Ok(Self {
            origin: DVec2::ZERO,
            world_positions: Vec::new(),
            inner: World2d::try_with_config(g, c)?,
        })
    }
    /// Create a body with a position relative to the current origin.
    pub fn create_body(&mut self, d: BodyDesc2d) -> Result<BodyId, PhysicsError> {
        self.create_body_f64(self.origin.offset(d.position), d)
    }
    /// Teleport to an authoritative position.
    pub fn set_body_transform(
        &mut self,
        id: BodyId,
        t: WorldTransform2F64,
    ) -> Result<(), PhysicsError> {
        self.set_body_transform_f64(id, t)
    }
    /// Authoritative position and orientation.
    pub fn body_transform(&self, id: BodyId) -> Option<WorldTransform2F64> {
        self.body_transform_f64(id)
    }
    /// Assign velocity in world axes.
    pub fn set_body_velocity(&mut self, id: BodyId, v: Vec2, a: f32) -> Result<(), PhysicsError> {
        self.inner.set_body_velocity(id, v, a)
    }
    /// Apply a force at the center of mass.
    pub fn apply_force(&mut self, id: BodyId, v: Vec2) -> Result<(), PhysicsError> {
        self.inner.apply_force(id, v)
    }
    /// Apply a linear impulse.
    pub fn apply_impulse(&mut self, id: BodyId, v: Vec2) -> Result<(), PhysicsError> {
        self.inner.apply_impulse(id, v)
    }
    /// Set acceleration due to gravity.
    pub fn set_gravity(&mut self, g: Vec2) -> Result<(), PhysicsError> {
        self.inner.set_gravity(g)
    }
}
// Preserve read-only local-space APIs alongside the authoritative f64 queries.
#[cfg(feature = "f64-world")]
impl core::ops::Deref for World2dF64 {
    type Target = World2d;
    fn deref(&self) -> &World2d {
        &self.inner
    }
}
