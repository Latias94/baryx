//! Editable local geometry. World instances retain an independent shape per child.
use crate::{
    ConvexHull3d, FluidPlane3d, MassProperties3d, Shape3d, SubmergedVolume3d,
    precision::{Vector64, wide},
    submerged::submerged_relative_f64,
    valid_tf,
};
use alloc::{sync::Arc, vec::Vec};
use baryx_foundation::{
    bvh::CollisionFilter,
    error::PhysicsError,
    id::IdPool,
    math::{Aabb3, DVec3, Mat3, Quat, SymMat3, Transform3, Vec3, clamp_f64},
};

/// Stable within a compound. Reusing a vacant slot advances its generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct CompoundChildId {
    /// Local slot index.
    pub index: u32,
    /// Odd live generation.
    pub generation: u32,
}
/// Physical child descriptor, expressed in the compound frame.
#[derive(Clone, Debug)]
pub struct CompoundChild3d {
    /// Finite geometry.
    pub shape: Shape3d,
    /// Pose relative to the compound origin.
    pub local_transform: Transform3,
    /// Density multiplier.
    pub density: f32,
    /// Coulomb friction.
    pub friction: f32,
    /// Coefficient of restitution.
    pub restitution: f32,
    /// Bilateral collision masks.
    pub filter: CollisionFilter,
}
impl CompoundChild3d {
    /// Creates a physical child with default surface material and collision masks.
    pub fn new(shape: Shape3d, local_transform: Transform3, density: f32) -> Self {
        Self {
            shape,
            local_transform,
            density,
            friction: 0.6,
            restitution: 0.,
            filter: CollisionFilter::ALL,
        }
    }
}
/// Editable finite compound with a complete binary AABB hierarchy keyed by slot.
/// Leaf edits refit only the ancestor path, except when doubling capacity.
#[derive(Clone, Debug, Default)]
pub struct MutableCompoundShape3d {
    ids: IdPool,
    children: Vec<Option<CompoundChild3d>>,
    bounds: Vec<Aabb3>,
    allow_surfaces: bool,
}
impl MutableCompoundShape3d {
    /// Empty dynamic-compatible descriptor.
    pub fn new() -> Self {
        Self::default()
    }
    /// Allows finite triangle surfaces for static instances.
    pub fn new_static() -> Self {
        Self {
            allow_surfaces: true,
            ..Self::default()
        }
    }
    /// Builds a dynamic-compatible compound from convex hulls in the compound's local frame
    /// using unit density (`1.0`) and default surface material.
    ///
    /// Returns [`PhysicsError::InvalidParameter`] if `hulls` is empty.
    pub fn from_hulls(hulls: &[ConvexHull3d]) -> Result<Self, PhysicsError> {
        Self::from_hulls_with_density(hulls, 1.0)
    }
    /// Builds a dynamic-compatible compound from convex hulls in the compound's local frame
    /// with a uniform `density` multiplier and default surface material.
    ///
    /// Returns [`PhysicsError::InvalidParameter`] if `hulls` is empty or `density` is invalid.
    pub fn from_hulls_with_density(
        hulls: &[ConvexHull3d],
        density: f32,
    ) -> Result<Self, PhysicsError> {
        if hulls.is_empty() {
            return Err(PhysicsError::InvalidParameter);
        }
        let mut compound = Self::new();
        for hull in hulls {
            compound.add_child(
                Shape3d::ConvexHull(Arc::new(hull.clone())),
                Transform3::IDENTITY,
                density,
            )?;
        }
        Ok(compound)
    }
    /// Copies the slot allocator, including retired generations, for body binding.
    pub fn child_ids(&self) -> IdPool {
        self.ids.clone()
    }
    /// Number of live children.
    pub fn child_count(&self) -> usize {
        self.ids.live_count()
    }
    /// Live children in ascending slot order.
    pub fn children(&self) -> impl Iterator<Item = (CompoundChildId, &CompoundChild3d)> {
        self.children.iter().enumerate().filter_map(|(index, c)| {
            Some((
                CompoundChildId {
                    index: index as u32,
                    generation: self.ids.generation_of(index as u32)?,
                },
                c.as_ref()?,
            ))
        })
    }
    fn refit(&mut self, i: usize, a: Aabb3) {
        let mut k = self.bounds.len() / 2 + i;
        self.bounds[k] = a;
        while k > 1 {
            k /= 2;
            self.bounds[k] = self.bounds[2 * k].union(self.bounds[2 * k + 1]);
        }
    }
    fn bounds_for(shape: &Shape3d, t: Transform3) -> Result<Aabb3, PhysicsError> {
        if !valid_tf(t) {
            return Err(PhysicsError::InvalidParameter);
        }
        let a = shape.compute_aabb(t);
        if !a.min.is_finite() || !a.max.is_finite() || !a.intersects(a) {
            return Err(PhysicsError::NonFinite);
        }
        Ok(a)
    }
    /// Adds a child with the default material and filter.
    pub fn add_child(
        &mut self,
        shape: Shape3d,
        tf: Transform3,
        density: f32,
    ) -> Result<CompoundChildId, PhysicsError> {
        self.add_child_desc(CompoundChild3d::new(shape, tf, density))
    }
    /// Adds a fully configured child. Infinite children have no finite local bounds.
    pub fn add_child_desc(&mut self, c: CompoundChild3d) -> Result<CompoundChildId, PhysicsError> {
        c.shape.validate()?;
        if matches!(c.shape.baked(), Shape3d::HalfSpace(_) | Shape3d::Empty(_))
            || !(c.density > 0.
                && c.density.is_finite()
                && c.friction >= 0.
                && c.friction.is_finite()
                && (0.0..=1.).contains(&c.restitution))
        {
            return Err(PhysicsError::InvalidParameter);
        }
        if !self.allow_surfaces && c.shape.is_concave() {
            return Err(PhysicsError::ConcaveDynamicBody);
        }
        if !self.allow_surfaces {
            c.shape.try_mass_properties(c.density)?;
        }
        let a = Self::bounds_for(&c.shape, c.local_transform)?;
        let i = self.ids.next_slot();
        let old = self.bounds.len() / 2;
        if i >= old {
            let size = old
                .max(1)
                .checked_mul(if old == 0 { 2 } else { 4 })
                .ok_or(PhysicsError::CapacityExceeded)?;
            self.bounds
                .try_reserve(size - self.bounds.len())
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            self.bounds.resize(size, Aabb3::EMPTY);
            self.bounds.copy_within(old..old * 2, size / 2);
            for k in (1..size / 2).rev() {
                self.bounds[k] = self.bounds[2 * k].union(self.bounds[2 * k + 1]);
            }
        }
        self.children
            .try_reserve(1)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        let (index, generation) = self.ids.try_alloc()?;
        if i == self.children.len() {
            self.children.push(None)
        }
        self.children[i] = Some(c);
        self.refit(i, a);
        Ok(CompoundChildId { index, generation })
    }
    /// Removes a live child and returns its descriptor.
    pub fn remove_child(&mut self, id: CompoundChildId) -> Result<CompoundChild3d, PhysicsError> {
        if !self.ids.free(id.index, id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        self.refit(id.index as usize, Aabb3::EMPTY);
        self.children[id.index as usize]
            .take()
            .ok_or(PhysicsError::InvalidHandle)
    }
    /// Refit a single leaf without changing the child handle.
    pub fn replace_child_transform(
        &mut self,
        id: CompoundChildId,
        tf: Transform3,
    ) -> Result<(), PhysicsError> {
        if !self.ids.is_valid(id.index, id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        let c = self.children[id.index as usize]
            .as_mut()
            .ok_or(PhysicsError::InvalidHandle)?;
        let a = Self::bounds_for(&c.shape, tf)?;
        c.local_transform = tf;
        self.refit(id.index as usize, a);
        Ok(())
    }
    /// Union of world bounds. Translation-only instances use the cached root.
    pub fn compute_aabb(&self, tf: Transform3) -> Aabb3 {
        if !valid_tf(tf) || self.child_count() == 0 {
            return Aabb3::EMPTY;
        }
        if tf.q == baryx_foundation::math::Quat::IDENTITY {
            return Aabb3::from_f64_offset(self.bounds[1], tf.p.into());
        }
        self.children().fold(Aabb3::EMPTY, |a, (_, c)| {
            a.union(c.shape.compute_aabb(Transform3 {
                p: tf.transform_point(c.local_transform.p),
                q: tf.q * c.local_transform.q,
            }))
        })
    }
    /// Aggregate central tensor in child ID order. Surface children have zero mass.
    pub fn compute_mass_properties(&self, density: f32) -> MassProperties3d {
        let mut center = Vec3::ZERO;
        let mut mass = 0.;
        let mut inertia = SymMat3::ZERO;
        for (_, c) in self.children() {
            if c.shape.is_concave() {
                continue;
            }
            let p = c.shape.compute_mass_properties(density * c.density);
            if p.mass <= 0. {
                return MassProperties3d::default();
            }
            let tf = c.local_transform;
            let child = tf.transform_point(p.center);
            let tensor = SymMat3::rotate_sym(Mat3::from_quat(tf.q), p.inertia);
            if mass == 0. {
                center = child;
                mass = p.mass;
                inertia = tensor;
                continue;
            }
            let delta = DVec3::new(child.x as f64, child.y as f64, child.z as f64)
                - DVec3::new(center.x as f64, center.y as f64, center.z as f64);
            let ratio = p.mass as f64 / (mass as f64 + p.mass as f64);
            let m = mass as f64 * ratio;
            let (x, y, z) = (delta.x, delta.y, delta.z);
            inertia = inertia
                + tensor
                + SymMat3 {
                    xx: (m * (y * y + z * z)) as f32,
                    yy: (m * (x * x + z * z)) as f32,
                    zz: (m * (x * x + y * y)) as f32,
                    xy: (-m * x * y) as f32,
                    xz: (-m * x * z) as f32,
                    yz: (-m * y * z) as f32,
                };
            let c = DVec3::new(center.x as f64, center.y as f64, center.z as f64) + delta * ratio;
            center = c.sub_to_f32(DVec3::ZERO);
            mass += p.mass;
        }
        MassProperties3d::new(mass, center, inertia)
    }

    /// Aggregates displaced volume and world center of buoyancy over all convex solid children
    /// in `f64`, skipping concave surfaces.
    ///
    /// Empty or surface-only compounds return zero volume with `center_of_buoyancy == tf.p`.
    pub fn submerged_volume(
        &self,
        tf: Transform3,
        plane_point: Vec3,
        plane_normal: Vec3,
    ) -> Result<SubmergedVolume3d, PhysicsError> {
        if !tf.p.is_finite() || !tf.q.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if !valid_tf(tf) {
            return Err(PhysicsError::InvalidParameter);
        }
        let rel =
            self.submerged_volume_relative(wide(tf.p), tf.q, wide(plane_point), plane_normal)?;
        let cob = (wide(tf.p) + wide(rel.center_of_buoyancy)).narrow();
        if !cob.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok(SubmergedVolume3d {
            center_of_buoyancy: cob,
            ..rel
        })
    }

    /// Aggregates displaced volume over all convex solid children at world pose
    /// `(origin, rotation)` against an `f64` fluid plane, returning `center_of_buoyancy`
    /// **relative to `origin`** in world orientation (`world_cob - origin`).
    ///
    /// Preserves sub-millimeter moment-arm precision at extreme world coordinates (e.g.
    /// `x = 1_000_000 m`) and uses `f64` bounding-sphere early-out for distant dry/immersed
    /// planes (e.g. `±1e39 m`).
    pub fn submerged_volume_relative(
        &self,
        origin: DVec3,
        rotation: Quat,
        plane_point: DVec3,
        plane_normal: Vec3,
    ) -> Result<SubmergedVolume3d, PhysicsError> {
        let plane = FluidPlane3d::try_new(plane_point, plane_normal)?;
        let root_tf = Transform3 {
            p: Vec3::ZERO,
            q: rotation,
        };
        if !origin.is_finite() || !rotation.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if !valid_tf(root_tf) {
            return Err(PhysicsError::InvalidParameter);
        }
        let mut total_volume = 0.0_f64;
        let mut submerged_volume = 0.0_f64;
        let mut wet_moment = DVec3::ZERO;
        let mut dry_moment = DVec3::ZERO;
        let mut exact = true;
        for (_, c) in self.children() {
            if c.shape.is_concave()
                || matches!(c.shape.baked(), Shape3d::HalfSpace(_) | Shape3d::Empty(_))
            {
                continue;
            }
            let rel_tf = Transform3 {
                p: rotation.rotate(c.local_transform.p),
                q: (rotation * c.local_transform.q).normalize(),
            };
            let (part_total, part_wet, part_wet_c, part_full_c, part_exact) =
                submerged_relative_f64(&c.shape, origin, rel_tf, plane.point, plane.normal)?;
            total_volume += part_total;
            submerged_volume += part_wet;
            wet_moment += part_wet_c * part_wet;
            dry_moment += part_full_c * part_total;
            exact &= part_exact;
        }
        if total_volume <= 0.0 {
            return Ok(SubmergedVolume3d {
                total_volume: 0.0,
                submerged_volume: 0.0,
                submerged_fraction: 0.0,
                center_of_buoyancy: Vec3::ZERO,
                exact: true,
            });
        }
        let clamped_wet = clamp_f64(submerged_volume, 0.0, total_volume);
        let rel_cob = if clamped_wet > 0.0 {
            wet_moment / clamped_wet
        } else {
            dry_moment / total_volume
        };
        let center_of_buoyancy = rel_cob.narrow();
        if !center_of_buoyancy.is_finite() || !total_volume.is_finite() || !clamped_wet.is_finite()
        {
            return Err(PhysicsError::NonFinite);
        }
        Ok(SubmergedVolume3d {
            total_volume,
            submerged_volume: clamped_wet,
            submerged_fraction: (clamped_wet / total_volume) as f32,
            center_of_buoyancy,
            exact,
        })
    }
}

/// Compound geometry backed by the editable descriptor's refittable binary BVH.
pub type CompoundShape3d = MutableCompoundShape3d;
impl MutableCompoundShape3d {
    pub(crate) fn visit_bounds<T>(
        &self,
        k: usize,
        state: &mut T,
        accept: &impl Fn(&T, Aabb3) -> bool,
        visit: &mut impl FnMut(&mut T, u32, &CompoundChild3d),
    ) {
        let Some(&b) = self.bounds.get(k) else { return };
        if !b.intersects(b) || !accept(state, b) {
            return;
        }
        let base = self.bounds.len() / 2;
        if k < base {
            self.visit_bounds(2 * k, state, accept, visit);
            self.visit_bounds(2 * k + 1, state, accept, visit)
        } else if let Some(Some(child)) = self.children.get(k - base) {
            visit(state, (k - base) as u32, child)
        }
    }
}
/// Projects onto the nearest child boundary. Equal distances prefer the lowest live slot.
pub fn project_point_compound_3d(
    c: &CompoundShape3d,
    tf: Transform3,
    p: Vec3,
    mode: baryx_foundation::simd::SimdMode,
) -> Option<crate::PointProjection3d> {
    if !valid_tf(tf) || !p.is_finite() {
        return None;
    }
    let p = crate::local(tf, p);
    let mut best: Option<(crate::PointProjection3d, f64)> = None;
    c.visit_bounds(
        1,
        &mut best,
        &|best, b| {
            best.is_none_or(|(_, d2)| (wide(p.min(b.max).max(b.min)) - wide(p)).norm2() <= d2)
        },
        &mut |best, id, child| {
            if let Some((mut h, d2)) = crate::sweep::project_precise(
                &child.shape,
                child.local_transform,
                p,
                best.map_or(f64::INFINITY, |(_, d2)| d2),
                mode,
            ) && best.is_none_or(|(old, distance)| (d2, id) < (distance, old.subshape_id))
            {
                h.subshape_id = id;
                h.subshape = id;
                *best = Some((h, d2));
            }
        },
    );
    let (mut h, _) = best?;
    h.point = tf.transform_point(h.point);
    h.normal = tf.q.rotate(h.normal);
    Some(h)
}
