//! Editable local geometry. World instances retain an independent shape per child.
use crate::{
    ConvexHull3d, FluidPlane3d, MassProperties3d, Shape3d, SubmergedVolume3d,
    precision::{narrow, wide},
    submerged::submerged_relative_f64,
    valid_tf,
};
use alloc::{sync::Arc, vec::Vec};
use baryx_foundation::{
    bvh::{CollisionFilter, Ray3d},
    error::PhysicsError,
    id::IdPool,
    math::{Aabb3, DVec3, Mat3, Quat, SymMat3, Transform3, Vec3, clamp_f64},
    simd::{Simd4, Simd4Dispatch, SimdMode, dispatch_simd4},
};

pub use baryx_foundation::id::CompoundChildId;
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
#[derive(Clone, Debug)]
#[repr(align(32))]
struct Slab {
    lo: [[f32; 4]; 3],
    hi: [[f32; 4]; 3],
}
impl Slab {
    const EMPTY: Self = Self {
        lo: [[f32::INFINITY; 4]; 3],
        hi: [[f32::NEG_INFINITY; 4]; 3],
    };
    fn lane(&self, i: usize) -> Aabb3 {
        let point = |v: &[[f32; 4]; 3]| Vec3::new(v[0][i], v[1][i], v[2][i]);
        Aabb3::new(point(&self.lo), point(&self.hi))
    }
    fn mask<S: Simd4>(&self, s: S, b: Aabb3) -> u32 {
        let mut mask = 15;
        for (k, (lo, hi)) in [(b.min.x, b.max.x), (b.min.y, b.max.y), (b.min.z, b.max.z)]
            .into_iter()
            .enumerate()
        {
            mask &= s.bitmask(s.mask_and(
                s.cmp_le(s.load_f32s(&self.lo[k]), s.splat_f32(hi)),
                s.cmp_ge(s.load_f32s(&self.hi[k]), s.splat_f32(lo)),
            ));
        }
        mask
    }
}
/// Editable finite compound. Four adjacent child slots share a SIMD bounds slab.
/// Empty lanes retain inverted bounds and never change other child IDs.
#[derive(Clone, Debug, Default)]
pub struct MutableCompoundShape3d {
    ids: IdPool,
    children: Vec<Option<CompoundChild3d>>,
    bounds: Vec<Slab>,
    root: Aabb3,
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
        let lane = i % 4;
        let slab = &mut self.bounds[i / 4];
        let old = slab.lane(lane);
        for (k, (lo, hi)) in [(a.min.x, a.max.x), (a.min.y, a.max.y), (a.min.z, a.max.z)]
            .into_iter()
            .enumerate()
        {
            slab.lo[k][lane] = lo;
            slab.hi[k][lane] = hi;
        }
        let b = self.root;
        if self.child_count() == 1 && a.intersects(a) {
            self.root = a;
        } else if old.intersects(old)
            && (old.min.x == b.min.x
                || old.min.y == b.min.y
                || old.min.z == b.min.z
                || old.max.x == b.max.x
                || old.max.y == b.max.y
                || old.max.z == b.max.z)
        {
            self.root = self.bounds.iter().fold(Aabb3::EMPTY, |b, s| {
                (0..4).fold(b, |b, l| b.union(s.lane(l)))
            });
        } else {
            self.root = b.union(a);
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
        if i / 4 == self.bounds.len() {
            self.bounds
                .try_reserve(1)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
        }
        self.children
            .try_reserve(1)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        let (index, generation) = self.ids.try_alloc()?;
        if i == self.children.len() {
            self.children.push(None)
        }
        if i / 4 == self.bounds.len() {
            self.bounds.push(Slab::EMPTY);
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
            return Aabb3::from_f64_offset(self.root, tf.p.into());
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
        let cob = narrow(wide(tf.p) + wide(rel.center_of_buoyancy));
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
        let center_of_buoyancy = narrow(rel_cob);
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
struct Scan<'a, T, W, F> {
    compound: &'a CompoundShape3d,
    state: &'a mut T,
    window: W,
    visit: F,
}
impl<T, W: Fn(&T) -> Aabb3, F: FnMut(&mut T, u32, Aabb3, &CompoundChild3d)> Simd4Dispatch
    for Scan<'_, T, W, F>
{
    type Output = ();
    fn call<S: Simd4>(mut self, s: S) {
        for (block, slab) in self.compound.bounds.iter().enumerate() {
            let mut mask = slab.mask(s, (self.window)(self.state));
            while mask != 0 {
                let l = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let i = block * 4 + l;
                if let Some(Some(c)) = self.compound.children.get(i) {
                    (self.visit)(self.state, i as u32, slab.lane(l), c);
                }
            }
        }
    }
}
impl MutableCompoundShape3d {
    fn scan<T>(
        &self,
        mode: SimdMode,
        state: &mut T,
        window: impl Fn(&T) -> Aabb3,
        visit: impl FnMut(&mut T, u32, Aabb3, &CompoundChild3d),
    ) {
        dispatch_simd4(
            mode,
            Scan {
                compound: self,
                state,
                window,
                visit,
            },
        );
    }
    /// Visits live children overlapping a local box, in ascending slot order.
    pub fn query_aabb(
        &self,
        area: Aabb3,
        mode: SimdMode,
        mut visit: impl FnMut(CompoundChildId, &CompoundChild3d),
    ) {
        if !area.intersects(area) {
            return;
        }
        self.scan(
            mode,
            &mut (),
            |_| area,
            |_, index, _, c| {
                if let Some(generation) = self.ids.generation_of(index) {
                    visit(CompoundChildId { index, generation }, c);
                }
            },
        );
    }
    /// Closest child hit. Equal precise times prefer the lowest live slot.
    /// The child handle is separate from the hit's own surface subshape ID.
    pub fn raycast(
        &self,
        tf: Transform3,
        ray: Ray3d,
        mode: SimdMode,
    ) -> Option<(CompoundChildId, crate::ShapeRayHit3d)> {
        if !valid_tf(tf)
            || !ray.origin.is_finite()
            || !ray.dir.is_finite()
            || !ray.max_t.is_finite()
            || ray.max_t < 0.
        {
            return None;
        }
        let inv = tf.q.conjugate();
        let o = crate::precision::rotate(inv, wide(ray.origin) - wide(tf.p));
        let d = crate::precision::rotate(inv, wide(ray.dir));
        let mut best: Option<(f64, u32, crate::ShapeRayHit3d)> = None;
        self.scan(
            mode,
            &mut best,
            |best| {
                let limit = best.map_or(ray.max_t as f64, |b| b.0);
                let end = o + d * limit;
                let axis = |a: f64, b: f64| {
                    let pad = (a.abs() + b.abs()) * 16. * f64::EPSILON;
                    (
                        ((baryx_foundation::math::min_f64(a, b) - pad) as f32).next_down(),
                        ((baryx_foundation::math::max_f64(a, b) + pad) as f32).next_up(),
                    )
                };
                let (x, u) = axis(o.x, end.x);
                let (y, v) = axis(o.y, end.y);
                let (z, w) = axis(o.z, end.z);
                Aabb3::new(Vec3::new(x, y, z), Vec3::new(u, v, w))
            },
            |best, i, b, c| {
                let limit = best.map_or(ray.max_t as f64, |b| b.0);
                if crate::picking::entry(o, d, b, limit).is_none() {
                    return;
                }
                if let Some((hit, t)) = crate::query::raycast_shape_3d_precise(
                    &c.shape,
                    tf * c.local_transform,
                    ray,
                    crate::RayCastOptions3d::default(),
                    mode,
                ) && best.is_none_or(|old| (t, i) < (old.0, old.1))
                {
                    *best = Some((t, i, hit));
                }
            },
        );
        let (_, index, h) = best?;
        Some((
            CompoundChildId {
                index,
                generation: self.ids.generation_of(index)?,
            },
            h,
        ))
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
    c.scan(
        mode,
        &mut best,
        |best| {
            let r = best.map_or(f32::INFINITY, |(_, d)| {
                (baryx_foundation::math::sqrt_f64(d) as f32).next_up()
            });
            let r = Vec3::splat(r);
            Aabb3::new(p - r, p + r)
        },
        |best, id, b, child| {
            if best.is_some_and(|(_, d)| {
                (wide(p.min(b.max).max(b.min)) - wide(p)).length_squared() > d
            }) {
                return;
            }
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
