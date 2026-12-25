//! High-level 2D ghost-vertex chain builder and per-segment material editing.

use super::*;
use baryx_core::CoefficientCombineRule;
use baryx_geom2d::build_chain_segments_2d;

/// Surface material properties for one or all segments in a [`ChainDesc2d`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ChainMaterial2d {
    /// Stable host material identifier for surface selection and custom combiners.
    pub material: u16,
    /// Coulomb friction coefficient (`>= 0.0`, default `0.6`).
    pub friction: f32,
    /// Restitution in `[0.0, 1.0]` (default `0.0`).
    pub restitution: f32,
    /// Rolling resistance coefficient (`>= 0.0`, default `0.0`).
    pub rolling_resistance: f32,
    /// Conveyor surface tangent speed (m/s, default `0.0`).
    pub tangent_speed: f32,
    /// Per-shape friction combine rule (default `GeometricMean`).
    pub friction_combine_rule: CoefficientCombineRule,
    /// Per-shape restitution combine rule (default `Max`).
    pub restitution_combine_rule: CoefficientCombineRule,
    /// Opaque caller metadata attached to each segment shape.
    pub user_data: u64,
}

impl Default for ChainMaterial2d {
    fn default() -> Self {
        Self {
            material: 0,
            friction: 0.6,
            restitution: 0.0,
            rolling_resistance: 0.0,
            tangent_speed: 0.0,
            friction_combine_rule: CoefficientCombineRule::DEFAULT_FRICTION,
            restitution_combine_rule: CoefficientCombineRule::DEFAULT_RESTITUTION,
            user_data: 0,
        }
    }
}

impl ChainMaterial2d {
    pub(crate) fn validate(&self) -> Result<(), PhysicsError> {
        if !self.friction.is_finite()
            || !self.restitution.is_finite()
            || !self.rolling_resistance.is_finite()
            || !self.tangent_speed.is_finite()
        {
            return Err(PhysicsError::NonFinite);
        }
        if self.friction < 0.0
            || !(0.0..=1.0).contains(&self.restitution)
            || self.rolling_resistance < 0.0
        {
            return Err(PhysicsError::InvalidParameter);
        }
        Ok(())
    }
}

/// High-level descriptor for attaching a connected chain of ghost-vertex
/// [`baryx_geom2d::ChainSegment2d`] fixtures to a static or kinematic 2D body in a single atomic
/// call.
#[derive(Clone, Debug, PartialEq)]
pub struct ChainDesc2d {
    /// Ordered local-space vertices (`>= 2` for open chain, `>= 3` for closed loop).
    pub points: Vec<Vec2>,
    /// Whether the chain closes from `points[last]` back to `points[0]`.
    pub is_loop: bool,
    /// Optional explicit preceding ghost vertex for open chains (`None` = convex end cap).
    pub ghost_prev: Option<Vec2>,
    /// Optional explicit succeeding ghost vertex for open chains (`None` = convex end cap).
    pub ghost_next: Option<Vec2>,
    /// Local transform applied to every generated segment on the owning body.
    pub local_transform: Transform2,
    /// Either 1 uniform material applied to all segments, or `segment_count` per-segment materials.
    pub materials: Vec<ChainMaterial2d>,
    /// Bilateral 32-bit collision filter applied to every segment.
    pub filter: CollisionFilter,
    /// If `true`, segments act as sensors.
    pub is_sensor: bool,
    /// If `true`, segments emit `ContactEventKind::Hit` on impacts.
    pub enable_hit_events: bool,
}

impl ChainDesc2d {
    /// Creates an open chain descriptor with a single default [`ChainMaterial2d`].
    pub fn open(points: impl Into<Vec<Vec2>>) -> Self {
        Self {
            points: points.into(),
            is_loop: false,
            ghost_prev: None,
            ghost_next: None,
            local_transform: Transform2::default(),
            materials: alloc::vec![ChainMaterial2d::default()],
            filter: CollisionFilter::ALL,
            is_sensor: false,
            enable_hit_events: false,
        }
    }

    /// Creates a closed loop chain descriptor with a single default [`ChainMaterial2d`].
    pub fn closed_loop(points: impl Into<Vec<Vec2>>) -> Self {
        Self {
            is_loop: true,
            ..Self::open(points)
        }
    }

    /// Sets one uniform material across every segment of the chain.
    pub fn with_material(mut self, material: ChainMaterial2d) -> Self {
        self.materials.clear();
        self.materials.push(material);
        self
    }

    /// Sets explicit per-segment materials (must match segment count or have length 1).
    pub fn with_materials(mut self, materials: impl Into<Vec<ChainMaterial2d>>) -> Self {
        self.materials = materials.into();
        self
    }

    /// Sets explicit outer ghost vertices for an open chain.
    pub fn with_ghosts(mut self, ghost_prev: Vec2, ghost_next: Vec2) -> Self {
        self.ghost_prev = Some(ghost_prev);
        self.ghost_next = Some(ghost_next);
        self
    }

    /// Sets the body-local transform of the chain.
    pub fn with_local_transform(mut self, local_transform: Transform2) -> Self {
        self.local_transform = local_transform;
        self
    }

    /// Sets the bilateral collision filter for all segments.
    pub fn with_filter(mut self, filter: CollisionFilter) -> Self {
        self.filter = filter;
        self
    }

    /// Enables or disables hit events on all segments.
    pub fn with_hit_events(mut self, enable_hit_events: bool) -> Self {
        self.enable_hit_events = enable_hit_events;
        self
    }
}

/// Handle to a connected strip or loop of [`baryx_geom2d::ChainSegment2d`] fixtures attached to
/// one body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainHandle2d {
    body: BodyId,
    shapes: Vec<ShapeId>,
}

impl ChainHandle2d {
    /// Owning static or kinematic rigid body.
    #[inline]
    pub const fn body(&self) -> BodyId {
        self.body
    }

    /// Attached segment [`ShapeId`]s in chain order.
    #[inline]
    pub fn shapes(&self) -> &[ShapeId] {
        &self.shapes
    }

    /// Number of segments in this chain.
    #[inline]
    pub fn segment_count(&self) -> usize {
        self.shapes.len()
    }

    /// Returns `true` if the chain contains no segments.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.shapes.is_empty()
    }

    /// Returns the [`ShapeId`] for `segment_index`, if in range.
    #[inline]
    pub fn shape_at(&self, segment_index: usize) -> Option<ShapeId> {
        self.shapes.get(segment_index).copied()
    }
}

impl World2d {
    /// Atomically constructs and attaches a ghost-vertex chain to a static or kinematic body.
    ///
    /// Every segment's `ghost1` / `ghost2` neighbors are computed automatically so rolling and
    /// sliding bodies cross internal vertices with zero ghost-bump normal spikes.
    pub fn attach_chain(
        &mut self,
        body_id: BodyId,
        desc: &ChainDesc2d,
    ) -> Result<ChainHandle2d, PhysicsError> {
        self.reject_if_stepping()?;
        let body_type = self.body_type(body_id).ok_or(PhysicsError::InvalidHandle)?;
        if self.bodies[body_id.index as usize].quarantined {
            return Err(PhysicsError::NonFinite);
        }
        if body_type == BodyType::Dynamic {
            return Err(PhysicsError::DegenerateShape);
        }
        if !desc.local_transform.p.is_finite() || !desc.local_transform.q.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let segments =
            build_chain_segments_2d(&desc.points, desc.is_loop, desc.ghost_prev, desc.ghost_next)?;
        let seg_count = segments.len();
        if desc.materials.len() != 1 && desc.materials.len() != seg_count {
            return Err(PhysicsError::InvalidParameter);
        }
        for mat in &desc.materials {
            mat.validate()?;
        }

        // Pre-validate every prepared fixture and capacity before mutating the world.
        let mut prepared = Vec::with_capacity(seg_count);
        for (i, seg) in segments.into_iter().enumerate() {
            let mat = if desc.materials.len() == 1 {
                desc.materials[0]
            } else {
                desc.materials[i]
            };
            let sdesc = ShapeDesc2d {
                shape: Shape2d::ChainSegment(seg),
                material: mat.material,
                local_transform: desc.local_transform,
                density: 0.0,
                friction: mat.friction,
                restitution: mat.restitution,
                rolling_resistance: mat.rolling_resistance,
                tangent_speed: mat.tangent_speed,
                filter: desc.filter,
                is_sensor: desc.is_sensor,
                enable_hit_events: desc.enable_hit_events,
                user_data: mat.user_data,
            };
            let (mut rec, _) = self.prepare_shape(body_id, sdesc)?;
            rec.friction_combine_rule = mat.friction_combine_rule;
            rec.restitution_combine_rule = mat.restitution_combine_rule;
            prepared.push(rec);
        }

        let mut slots = self.shape_ids.clone();
        let mut ids = Vec::with_capacity(seg_count);
        for _ in 0..seg_count {
            if slots.next_slot() >= baryx_core::MAX_DENSE_SLOTS {
                return Err(PhysicsError::CapacityExceeded);
            }
            let (idx, gen_val) = slots.try_alloc()?;
            ids.push(ShapeId::from_raw(idx, gen_val));
        }
        let needed_len = slots.high_water_mark();
        if needed_len > self.shapes.len() {
            self.shapes
                .try_reserve(needed_len - self.shapes.len())
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            self.shapes.resize(needed_len, ShapeRecord2d::default());
        }

        let b_idx = body_id.index as usize;
        let mut head = self.bodies[b_idx].first_shape;
        for (id, mut rec) in ids.iter().copied().zip(prepared) {
            rec.next_body_shape = head;
            head = id.index;
            self.shapes[id.index as usize] = rec;
        }
        self.bodies[b_idx].first_shape = head;
        self.shape_ids = slots;
        Arc::make_mut(&mut self.shape_revision);
        self.finish_attach(body_id, body_type, desc.is_sensor, seg_count as u32);
        Ok(ChainHandle2d {
            body: body_id,
            shapes: ids,
        })
    }

    fn validate_chain_segment_handle(&self, body: BodyId, id: ShapeId) -> Result<(), PhysicsError> {
        if !self.shape_ids.is_valid(id.index, id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        let s = self
            .shapes
            .get(id.index as usize)
            .filter(|s| s.alive)
            .ok_or(PhysicsError::InvalidHandle)?;
        if s.body_id != body || !matches!(s.shape, Shape2d::ChainSegment(_)) {
            return Err(PhysicsError::InvalidHandle);
        }
        Ok(())
    }

    fn validate_chain_owner(&self, body: BodyId) -> Result<(), PhysicsError> {
        if !self.body_ids.is_valid(body.index, body.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        if self.bodies[body.index as usize].quarantined {
            return Err(PhysicsError::NonFinite);
        }
        Ok(())
    }

    /// Updates material properties and combine rules on a single chain segment in place.
    pub fn set_chain_segment_material(
        &mut self,
        chain: &ChainHandle2d,
        segment_index: usize,
        material: ChainMaterial2d,
    ) -> Result<(), PhysicsError> {
        self.reject_if_stepping()?;
        material.validate()?;
        self.validate_chain_owner(chain.body)?;
        let id = chain
            .shape_at(segment_index)
            .ok_or(PhysicsError::InvalidParameter)?;
        self.validate_chain_segment_handle(chain.body, id)?;
        let i = id.index as usize;
        self.shapes[i].material = material.material;
        self.shapes[i].user_data = material.user_data;
        self.shapes[i].friction_combine_rule = material.friction_combine_rule;
        self.shapes[i].restitution_combine_rule = material.restitution_combine_rule;
        Arc::make_mut(&mut self.shape_revision);
        self.set_shape_material(
            id,
            material.friction,
            material.restitution,
            material.rolling_resistance,
            material.tangent_speed,
        )
    }

    /// Updates material properties and combine rules uniformly across every segment of `chain`.
    pub fn set_chain_all_materials(
        &mut self,
        chain: &ChainHandle2d,
        material: ChainMaterial2d,
    ) -> Result<(), PhysicsError> {
        self.reject_if_stepping()?;
        material.validate()?;
        self.validate_chain_owner(chain.body)?;
        for &id in &chain.shapes {
            self.validate_chain_segment_handle(chain.body, id)?;
        }
        for i in 0..chain.shapes.len() {
            self.set_chain_segment_material(chain, i, material)?;
        }
        Ok(())
    }

    /// Detaches all segments belonging to `chain` from its owning body.
    pub fn detach_chain(&mut self, chain: &ChainHandle2d) -> Result<(), PhysicsError> {
        self.reject_if_stepping()?;
        self.validate_chain_owner(chain.body)?;
        for &id in &chain.shapes {
            self.validate_chain_segment_handle(chain.body, id)?;
        }
        for &id in &chain.shapes {
            self.detach_shape(id)?;
        }
        Ok(())
    }
}

#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Atomically constructs and attaches a ghost-vertex chain to a static or kinematic body.
    #[inline]
    pub fn attach_chain(
        &mut self,
        body_id: BodyId,
        desc: &ChainDesc2d,
    ) -> Result<ChainHandle2d, PhysicsError> {
        self.inner.attach_chain(body_id, desc)
    }

    /// Updates material properties and combine rules on a single chain segment in place.
    #[inline]
    pub fn set_chain_segment_material(
        &mut self,
        chain: &ChainHandle2d,
        segment_index: usize,
        material: ChainMaterial2d,
    ) -> Result<(), PhysicsError> {
        self.inner
            .set_chain_segment_material(chain, segment_index, material)
    }

    /// Updates material properties and combine rules uniformly across every segment of `chain`.
    #[inline]
    pub fn set_chain_all_materials(
        &mut self,
        chain: &ChainHandle2d,
        material: ChainMaterial2d,
    ) -> Result<(), PhysicsError> {
        self.inner.set_chain_all_materials(chain, material)
    }

    /// Detaches all segments belonging to `chain` from its owning body.
    #[inline]
    pub fn detach_chain(&mut self, chain: &ChainHandle2d) -> Result<(), PhysicsError> {
        self.inner.detach_chain(chain)
    }
}
