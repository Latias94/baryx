//! Ordered, transactional host body edits.
use super::*;

impl World2d {
    /// Append handles in caller order. A failure leaves the world and output unchanged.
    pub fn create_bodies_batch(
        &mut self,
        items: &[BodyBatchItem2d<'_>],
        out: &mut Vec<BodyId>,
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
        for item in items {
            let q = Self::validate_body_desc(&item.body)?;
            let pose = Transform2 {
                p: item.body.position,
                q,
            };
            for shape in item.shapes {
                Self::validate_fixture(shape, item.body.body_type, pose)?;
            }
        }
        out.try_reserve(items.len()).map_err(|_| capacity)?;
        let start = out.len();
        // Compound mass and allocator failures are still possible after descriptor validation.
        let result = self.try_core_transaction(&mut Default::default(), |world| {
            for item in items {
                let id = world.create_body(item.body)?;
                for shape in item.shapes {
                    world.attach_shape(id, shape.clone())?;
                }
                if !item.enabled {
                    world.set_body_enabled(id, false)?;
                }
                out.push(id);
            }
            Ok(())
        });
        if result.is_err() {
            out.truncate(start);
        }
        result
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
                f64_world::canonical_position(item.body.position).sub_to_f32(self.origin);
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
        self.world_positions
            .try_reserve(items.len())
            .map_err(|_| capacity)?;
        self.previous
            .try_reserve(
                self.world_positions
                    .len()
                    .saturating_sub(self.previous.len())
                    + items.len(),
            )
            .map_err(|_| capacity)?;
        let start = out.len();
        self.inner.create_bodies_batch(&local, out)?;
        for (item, &id) in items.iter().zip(&out[start..]) {
            self.init_position(id, item.body.position);
        }
        Ok(())
    }
    /// Retire distinct live handles and their absolute positions atomically.
    pub fn destroy_bodies_batch(&mut self, items: &[BodyId]) -> Result<(), PhysicsError> {
        self.inner.destroy_bodies_batch(items)?;
        for id in items {
            self.world_positions[id.index as usize] = DVec2::ZERO;
        }
        Ok(())
    }
}
