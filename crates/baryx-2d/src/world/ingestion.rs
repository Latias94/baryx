//! Ordered, transactional host body edits.
use super::*;

impl<Pos: WorldPos2> storage::World2d<Pos> {
    /// Append handles in caller order. A failure leaves the world and output unchanged.
    pub(super) fn local_create_bodies_batch(
        &mut self,
        items: &[BodyBatchItem2d<'_>],
        out: &mut Vec<BodyId>,
        absolute: impl Fn(usize) -> Option<DVec2>,
    ) -> Result<(), PhysicsError> {
        if items.is_empty() {
            return Ok(());
        }
        let capacity = PhysicsError::CapacityExceeded;
        let fixtures = items.iter().try_fold(self.shape_ids.live_count(), |n, x| {
            n.checked_add(x.shapes.len()).ok_or(capacity)
        })?;
        if items.len() > baryx_core::MAX_DENSE_SLOTS.saturating_sub(self.body_count())
            || fixtures > baryx_core::MAX_DENSE_SLOTS
        {
            return Err(capacity);
        }
        let count = fixtures - self.shape_ids.live_count();
        let base = self.shapes.len();
        if base
            .checked_add(count)
            .is_none_or(|n| n > u32::MAX as usize)
        {
            return Err(capacity);
        }
        // Only the two ID pools need speculative allocation. Stage fixture
        // links at the unused tail so the normal mass calculation sees every
        // prefix, including zero-density first fixtures and COM overflow.
        let mut bodies = self.body_ids.clone();
        let mut shapes = self.shape_ids.clone();
        let mut prepared = Vec::new();
        let mut slots = Vec::new();
        prepared.try_reserve(items.len()).map_err(|_| capacity)?;
        slots.try_reserve(count).map_err(|_| capacity)?;
        out.try_reserve(items.len()).map_err(|_| capacity)?;
        self.shapes.try_reserve(count).map_err(|_| capacity)?;
        let stage = (|| {
            for (ordinal, item) in items.iter().enumerate() {
                let desc = item.body;
                let (mut body, flags) = Self::prepare_body(desc, Self::validate_body_desc(&desc)?);
                let (index, generation) = bodies.try_alloc()?;
                let id = BodyId::from_raw(index, generation);
                if index as usize >= baryx_core::MAX_DENSE_SLOTS {
                    return Err(capacity);
                }
                for fixture in item.shapes {
                    let mut shape = Self::fixture_record(
                        id,
                        fixture.clone(),
                        desc.body_type,
                        &body,
                        precision::FixtureFrame {
                            body: body.transform,
                            precise: absolute(ordinal).map(|p| (p.into(), self.local_origin())),
                        },
                    )?;
                    if desc.body_type == BodyType::Dynamic && !shape.is_sensor {
                        self.compute_mass(
                            &mut body,
                            &shape,
                            false,
                            flags & body_flags::FIXED_ROTATION != 0,
                        )?;
                    }
                    let (slot, _) = shapes.try_alloc()?;
                    if slot as usize >= baryx_core::MAX_DENSE_SLOTS {
                        return Err(capacity);
                    }
                    slots.push(slot);
                    shape.attached_at = shapes.epoch();
                    body.first_shape = self.shapes.len() as u32;
                    self.shapes.push(shape);
                }
                body.first_shape = u32::MAX;
                if !item.enabled {
                    body.disabled = true;
                    body.awake = false;
                }
                prepared.push((id, body, flags));
            }
            let len = bodies.high_water_mark();
            self.bodies
                .try_reserve(len.saturating_sub(self.bodies.len()))
                .map_err(|_| capacity)?;
            // Grow both CoW directories before publishing either one.
            let mut directory = self.body_slots.clone();
            directory.try_resize_default(len)?;
            self.body_user_data.try_resize_default(len)?;
            self.body_slots = directory;
            Ok(())
        })();
        if let Err(e) = stage {
            self.shapes.truncate(base);
            return Err(e);
        }
        // Reused slots precede the tail, fresh slots never move to the right.
        self.body_ids = bodies;
        self.shape_ids = shapes;
        if count > 0 {
            Arc::make_mut(&mut self.shape_revision);
        }
        let mut slots = slots.into_iter().enumerate();
        for (ordinal, (item, (id, mut body, flags))) in items.iter().zip(prepared).enumerate() {
            for (i, slot) in slots.by_ref().take(item.shapes.len()) {
                let mut s = core::mem::take(&mut self.shapes[base + i]);
                s.next_body_shape = body.first_shape;
                body.first_shape = slot;
                self.shapes[slot as usize] = s;
            }
            self.insert_prepared_body(id, item.body, body, flags);
            if let Some(p) = absolute(ordinal) {
                self.bodies.init_position(id.index as usize, p);
            }
            if !item.shapes.is_empty() {
                self.finish_attach(id, item.body.body_type, item.shapes.len() as u32);
            }
            out.push(id);
        }
        self.shapes.truncate(self.shape_ids.high_water_mark());
        if count > 0 {
            self.update_shape_order(true);
        }
        Ok(())
    }

    /// Retire distinct live handles in caller order after validating the entire batch.
    pub fn destroy_bodies_batch(&mut self, items: &[BodyId]) -> Result<(), PhysicsError> {
        let mut sorted = Vec::new();
        sorted
            .try_reserve(items.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        sorted.extend_from_slice(items);
        sorted.sort_unstable();
        if sorted.windows(2).any(|p| p[0] == p[1]) {
            return Err(PhysicsError::InvalidParameter);
        }
        if items
            .iter()
            .any(|id| !self.body_ids.is_valid(id.index, id.generation))
        {
            return Err(PhysicsError::InvalidHandle);
        }
        // Destruction cannot invalidate another distinct body handle.
        for &id in items {
            self.destroy_body(id)?;
        }
        Ok(())
    }
}
impl World2d {
    /// Append handles in caller order. A failure leaves the world and output unchanged.
    pub fn create_bodies_batch(
        &mut self,
        items: &[BodyBatchItem2d<'_>],
        out: &mut Vec<BodyId>,
    ) -> Result<(), PhysicsError> {
        self.local_create_bodies_batch(items, out, |_| None)
    }
}

#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Append handles in input order, preserving absolute double-precision positions.
    pub fn create_bodies_batch(
        &mut self,
        items: &[BodyBatchItem2d<'_, DVec2>],
        out: &mut Vec<BodyId>,
    ) -> Result<(), PhysicsError> {
        if items.is_empty() {
            return Ok(());
        }
        let capacity = PhysicsError::CapacityExceeded;
        let mut local = Vec::new();
        local.try_reserve(items.len()).map_err(|_| capacity)?;
        for item in items {
            if !item.body.position.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            let position =
                precision::canonical_position(item.body.position).sub_to_f32(self.origin);
            let body = BodyDesc2d {
                position,
                body_type: item.body.body_type,
                rotation: item.body.rotation,
                linear_velocity: item.body.linear_velocity,
                angular_velocity: item.body.angular_velocity,
                linear_damping: item.body.linear_damping,
                angular_damping: item.body.angular_damping,
                gravity_scale: item.body.gravity_scale,
                enable_sleep: item.body.enable_sleep,
                start_asleep: item.body.start_asleep,
                fixed_rotation: item.body.fixed_rotation,
                locked_axes: item.body.locked_axes,
                is_bullet: item.body.is_bullet,
                user_data: item.body.user_data,
            };
            local.push(BodyBatchItem2d {
                body,
                shapes: item.shapes,
                enabled: item.enabled,
            });
        }
        self.local_create_bodies_batch(&local, out, |i| {
            Some(precision::canonical_position(items[i].body.position))
        })
    }
}
