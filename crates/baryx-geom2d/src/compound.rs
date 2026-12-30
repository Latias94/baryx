//! Editable local geometry. World instances retain an independent shape per child.
use crate::{
    FluidLine2d, MassProperties2d, Shape2d, SubmergedArea2d,
    precision::{narrow, wide},
    submerged::{Areas, measure},
    valid_tf,
};
use alloc::vec::Vec;
use baryx_foundation::{
    bvh::{CollisionFilter, Ray2d},
    error::PhysicsError,
    id::IdPool,
    math::{Aabb2, DVec2, Rot2, Transform2, Vec2},
    simd::{Simd4, Simd4Dispatch, SimdMode, dispatch_simd4},
};

pub use baryx_foundation::id::CompoundChildId;
/// Physical child descriptor, expressed in the compound frame.
#[derive(Clone, Debug)]
pub struct CompoundChild2d {
    /// Finite geometry.
    pub shape: Shape2d,
    /// Pose relative to the compound origin.
    pub local_transform: Transform2,
    /// Density multiplier.
    pub density: f32,
    /// Coulomb friction.
    pub friction: f32,
    /// Coefficient of restitution.
    pub restitution: f32,
    /// Bilateral collision masks.
    pub filter: CollisionFilter,
}
impl CompoundChild2d {
    pub(crate) fn placed(&self, t: Transform2) -> Transform2 {
        Transform2 {
            p: t.transform_point(self.local_transform.p),
            q: t.q * self.local_transform.q,
        }
    }
    /// Creates a physical child with default surface material and collision masks.
    pub fn new(shape: Shape2d, local_transform: Transform2, density: f32) -> Self {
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
#[derive(Clone, Copy, Debug, Default)]
struct Node {
    bounds: Aabb2,
    // An off-center core can cancel its child's translation in the local
    // bounds. Keep its magnitude for rounding errors in pose composition.
    max_offset: f64,
}
impl Node {
    fn union(self, other: Self) -> Self {
        Self {
            bounds: self.bounds.union(other.bounds),
            max_offset: baryx_foundation::math::max_f64(self.max_offset, other.max_offset),
        }
    }
}
// Complete 4-ary heap. Each lane is either a child block or a stable slot.
// No child pointers or separate permutation need copying during rollback.
#[derive(Clone, Copy, Debug)]
struct Bounds4 {
    min_x: [f32; 4],
    min_y: [f32; 4],
    max_x: [f32; 4],
    max_y: [f32; 4],
    offsets: [f64; 4],
}
impl Default for Bounds4 {
    fn default() -> Self {
        Self {
            min_x: [f32::INFINITY; 4],
            min_y: [f32::INFINITY; 4],
            max_x: [f32::NEG_INFINITY; 4],
            max_y: [f32::NEG_INFINITY; 4],
            offsets: [0.; 4],
        }
    }
}
impl Bounds4 {
    fn set(&mut self, i: usize, node: Node) {
        self.min_x[i] = node.bounds.min.x;
        self.min_y[i] = node.bounds.min.y;
        self.max_x[i] = node.bounds.max.x;
        self.max_y[i] = node.bounds.max.y;
        self.offsets[i] = node.max_offset;
    }
    fn bounds(&self, i: usize) -> Aabb2 {
        Aabb2::new(
            Vec2::new(self.min_x[i], self.min_y[i]),
            Vec2::new(self.max_x[i], self.max_y[i]),
        )
    }
    fn merged(&self) -> Node {
        (0..4).fold(Node::default(), |a, i| {
            a.union(Node {
                bounds: self.bounds(i),
                max_offset: self.offsets[i],
            })
        })
    }
    fn mask<S: Simd4>(&self, s: S, r: Aabb2) -> u32 {
        let axis = |lo: &[f32; 4], hi: &[f32; 4], x, y| {
            s.mask_and(
                s.cmp_le(s.load_f32s(lo), s.splat_f32(y)),
                s.cmp_ge(s.load_f32s(hi), s.splat_f32(x)),
            )
        };
        s.bitmask(s.mask_and(
            axis(&self.min_x, &self.max_x, r.min.x, r.max.x),
            axis(&self.min_y, &self.max_y, r.min.y, r.max.y),
        ))
    }
}

struct Candidates<'a, F> {
    shape: &'a MutableCompoundShape2d,
    region: Aabb2,
    near: Option<Vec2>,
    visit: F,
}
impl<F: FnMut(u32, &CompoundChild2d, &mut Aabb2) -> bool> Simd4Dispatch for Candidates<'_, F> {
    type Output = bool;
    fn call<S: Simd4>(mut self, s: S) -> bool {
        self.node(s, 0)
    }
}
impl<F: FnMut(u32, &CompoundChild2d, &mut Aabb2) -> bool> Candidates<'_, F> {
    // Depth is bounded by the 32-bit slot index (at most 16 blocks).
    fn node<S: Simd4>(&mut self, s: S, index: usize) -> bool {
        let block = &self.shape.nodes[index];
        let mut bits = block.mask(s, self.region);
        let mut order = [0usize; 4];
        let mut len = 0;
        while bits != 0 {
            order[len] = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            len += 1;
        }
        if let Some(p) = self.near {
            let distance = |i| {
                let b = block.bounds(i);
                (p.max(b.min).min(b.max) - p).length_squared()
            };
            order[..len]
                .sort_unstable_by(|&a, &b| distance(a).total_cmp(&distance(b)).then(a.cmp(&b)));
        }
        for &lane in &order[..len] {
            // A nearer hit in the previous sibling may have tightened the box.
            if self.near.is_some() && !block.bounds(lane).intersects(self.region) {
                continue;
            }
            let child = 4 * index + 1 + lane;
            if child < self.shape.nodes.len() {
                if self.node(s, child) {
                    return true;
                }
            } else {
                let slot = child - self.shape.nodes.len();
                if let Some(Some(c)) = self.shape.children.get(slot)
                    && (self.visit)(slot as u32, c, &mut self.region)
                {
                    return true;
                }
            }
        }
        false
    }
}
/// Editable finite compound with four-wide bounds keyed by child slot.
/// Leaf edits refit only the ancestor path, except when growing the heap.
#[derive(Clone, Debug, Default)]
pub struct MutableCompoundShape2d {
    ids: IdPool,
    children: Vec<Option<CompoundChild2d>>,
    nodes: Vec<Bounds4>,
    root: Node,
    allow_surfaces: bool,
}
/// Compound geometry with editable children.
pub type CompoundShape2d = MutableCompoundShape2d;
impl MutableCompoundShape2d {
    /// Build from convex polygons in the compound frame at unit density.
    pub fn from_polygons(polygons: &[crate::ConvexPolygon2d]) -> Result<Self, PhysicsError> {
        Self::from_polygons_with_density(polygons, 1.)
    }
    /// Build from a nonempty slice with a common positive density multiplier.
    pub fn from_polygons_with_density(
        polygons: &[crate::ConvexPolygon2d],
        density: f32,
    ) -> Result<Self, PhysicsError> {
        if polygons.is_empty() {
            return Err(PhysicsError::InvalidParameter);
        }
        let mut compound = Self::new();
        for &polygon in polygons {
            compound.add_child(Shape2d::Polygon(polygon), Transform2::IDENTITY, density)?;
        }
        Ok(compound)
    }

    /// Empty dynamic-compatible descriptor.
    pub fn new() -> Self {
        Self::default()
    }
    /// Allows open segments for static instances.
    pub fn new_static() -> Self {
        Self {
            allow_surfaces: true,
            ..Self::default()
        }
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
    pub fn children(&self) -> impl Iterator<Item = (CompoundChildId, &CompoundChild2d)> {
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
    pub(crate) fn root_bounds(&self) -> Aabb2 {
        self.root.bounds
    }
    pub(crate) fn pose_padding(&self, t: Transform2) -> f64 {
        if t == Transform2::IDENTITY || self.child_count() == 0 {
            return 0.;
        }
        let root = self.root_bounds();
        let extent = root.min.abs().max(root.max.abs());
        let size = f64::from(extent.x) + f64::from(extent.y);
        let translation = f64::from(t.p.x.abs()) + f64::from(t.p.y.abs());
        let scale_error = (wide(Vec2::new(t.q.cos, t.q.sin)).length_squared() - 1.).abs();
        // The composed origin and rotation each round in f32. A non-unit
        // rotation also scales core coordinates but not the disk radius.
        8. * f64::from(f32::EPSILON) * (self.root.max_offset + size + translation)
            + scale_error * size
    }
    pub(crate) fn visit_bounds(
        &self,
        region: Aabb2,
        near: Option<Vec2>,
        mode: SimdMode,
        visit: impl FnMut(u32, &CompoundChild2d, &mut Aabb2) -> bool,
    ) -> bool {
        self.child_count() != 0
            && self.root.bounds.intersects(region)
            && dispatch_simd4(
                mode,
                Candidates {
                    shape: self,
                    region,
                    near,
                    visit,
                },
            )
    }
    /// Visits live children overlapping a local box in ascending slot order.
    pub fn query_aabb(
        &self,
        area: Aabb2,
        mode: SimdMode,
        mut visit: impl FnMut(CompoundChildId, &CompoundChild2d),
    ) {
        if !area.intersects(area) {
            return;
        }
        self.visit_bounds(area, None, mode, |index, child, _| {
            if let Some(generation) = self.ids.generation_of(index) {
                visit(CompoundChildId { index, generation }, child);
            }
            false
        });
    }
    /// Closest world-space hit. Equal precise times prefer the lowest live slot.
    pub fn raycast(
        &self,
        tf: Transform2,
        ray: Ray2d,
        mode: SimdMode,
    ) -> Option<(CompoundChildId, crate::ShapeRayHit2d)> {
        if !valid_tf(tf)
            || !ray.origin.is_finite()
            || !ray.dir.is_finite()
            || !ray.max_t.is_finite()
            || ray.max_t < 0.
        {
            return None;
        }
        let start = Aabb2::new(ray.origin, ray.origin);
        let region = start.union(Aabb2::from_f64_offset(
            start,
            wide(ray.dir) * f64::from(ray.max_t),
        ));
        let local = self.local_region(tf, region, self.pose_padding(tf));
        let direction = crate::query::RayDirection2d::new(ray.dir);
        let mut best: Option<(CompoundChildId, crate::query::RayCandidate2d)> = None;
        self.query_aabb(local, mode, |id, child| {
            if let Some(h) =
                direction.candidate(&child.shape, child.placed(tf), ray.origin, ray.max_t)
                && best.is_none_or(|(_, old)| h.exact < old.exact)
            {
                best = Some((id, h));
            }
        });
        let (id, hit) = best?;
        Some((id, hit.finish()?))
    }
    fn refit(&mut self, i: usize, mut node: Node) {
        let mut child = self.nodes.len() + i;
        while child != 0 {
            let parent = (child - 1) / 4;
            self.nodes[parent].set((child - 1) % 4, node);
            node = self.nodes[parent].merged();
            child = parent;
        }
        self.root = node;
    }
    fn reserve_slot(&mut self, slot: usize) -> Result<(), PhysicsError> {
        let old = self.nodes.len();
        if old != 0 && slot < 3 * old + 1 {
            return Ok(());
        }
        let size = old
            .checked_mul(4)
            .and_then(|n| n.checked_add(1))
            .ok_or(PhysicsError::CapacityExceeded)?;
        self.nodes
            .try_reserve_exact(size - old)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        self.nodes.resize(size, Bounds4::default());
        // Move the old leaf blocks down one level and rebuild internal lanes.
        self.nodes.copy_within(old / 4..old, old);
        for k in (0..old).rev() {
            for lane in 0..4 {
                let node = self.nodes[4 * k + 1 + lane].merged();
                self.nodes[k].set(lane, node);
            }
        }
        Ok(())
    }
    fn bounds_for(shape: &Shape2d, t: Transform2) -> Result<Node, PhysicsError> {
        if !valid_tf(t) {
            return Err(PhysicsError::InvalidParameter);
        }
        let a = crate::distance::query_bounds(shape, t);
        if !a.min.is_finite() || !a.max.is_finite() || !a.intersects(a) {
            return Err(PhysicsError::NonFinite);
        }
        Ok(Node {
            bounds: a,
            max_offset: f64::from(t.p.x.abs()) + f64::from(t.p.y.abs()),
        })
    }
    /// Adds a child with the default material and filter.
    pub fn add_child(
        &mut self,
        shape: Shape2d,
        tf: Transform2,
        density: f32,
    ) -> Result<CompoundChildId, PhysicsError> {
        self.add_child_desc(CompoundChild2d::new(shape, tf, density))
    }
    /// Adds a fully configured child.
    pub fn add_child_desc(&mut self, c: CompoundChild2d) -> Result<CompoundChildId, PhysicsError> {
        c.shape.validate()?;
        if !(c.density > 0.
            && c.density.is_finite()
            && c.friction >= 0.
            && c.friction.is_finite()
            && (0.0..=1.).contains(&c.restitution))
        {
            return Err(PhysicsError::InvalidParameter);
        }
        if !self.allow_surfaces && c.shape.is_surface() {
            return Err(PhysicsError::ConcaveDynamicBody);
        }
        if !self.allow_surfaces {
            c.shape.try_mass_properties(c.density)?;
        }
        let a = Self::bounds_for(&c.shape, c.local_transform)?;
        let i = self.ids.next_slot();
        self.reserve_slot(i)?;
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
    pub fn remove_child(&mut self, id: CompoundChildId) -> Result<CompoundChild2d, PhysicsError> {
        if !self.ids.free(id.index, id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        self.refit(id.index as usize, Node::default());
        self.children[id.index as usize]
            .take()
            .ok_or(PhysicsError::InvalidHandle)
    }
    /// Refit a single leaf without changing the child handle.
    pub fn replace_child_transform(
        &mut self,
        id: CompoundChildId,
        tf: Transform2,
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
    pub fn compute_aabb(&self, tf: Transform2) -> Aabb2 {
        if !valid_tf(tf) || self.child_count() == 0 {
            return Aabb2::EMPTY;
        }
        if tf.q == baryx_foundation::math::Rot2::IDENTITY {
            return Aabb2::from_f64_offset(self.root_bounds(), tf.p.into());
        }
        self.children().fold(Aabb2::EMPTY, |a, (_, c)| {
            a.union(c.shape.compute_aabb(Transform2 {
                p: tf.transform_point(c.local_transform.p),
                q: tf.q * c.local_transform.q,
            }))
        })
    }
    /// Combines central inertias about the returned local center.
    pub fn compute_mass_properties(&self, density: f32) -> MassProperties2d {
        // Attachment prepends each child to the body's fixture list. Match both
        // that traversal order and the f32 center used for the second pass.
        let parts = self
            .children
            .iter()
            .rev()
            .flatten()
            .filter(|c| !c.shape.is_surface())
            .map(|c| {
                let p = c.shape.compute_mass_properties(density * c.density);
                let tf = c.local_transform;
                (p, wide(tf.p + tf.q.normalize().rotate(p.center)))
            });
        let mut mass = 0.0;
        let mut moment = DVec2::ZERO;
        for (p, c) in parts.clone() {
            if p.mass <= 0. {
                return MassProperties2d::default();
            }
            mass += f64::from(p.mass);
            moment += c * f64::from(p.mass);
        }
        if mass == 0. {
            return MassProperties2d::default();
        }
        let center = Vec2::new((moment.x / mass) as f32, (moment.y / mass) as f32);
        let mut inertia = 0.0;
        for (p, c) in parts {
            inertia +=
                f64::from(p.inertia) + f64::from(p.mass) * (c - wide(center)).length_squared();
        }
        let (mass, inertia) = (mass as f32, inertia as f32);
        if mass <= 0.
            || inertia <= 0.
            || !mass.is_finite()
            || !inertia.is_finite()
            || !(1. / mass).is_finite()
            || !(1. / inertia).is_finite()
            || !center.is_finite()
        {
            return MassProperties2d::default();
        }
        MassProperties2d {
            mass,
            inertia,
            center,
            inv_mass: 1. / mass,
            inv_inertia: 1. / inertia,
        }
    }
    /// Sums solid children, counting overlaps independently.
    pub fn submerged_area(
        &self,
        tf: Transform2,
        line_point: Vec2,
        line_normal: Vec2,
    ) -> Result<SubmergedArea2d, PhysicsError> {
        let mut a =
            self.submerged_area_relative(wide(tf.p), tf.q, wide(line_point), line_normal)?;
        a.center_of_buoyancy = narrow(wide(tf.p) + wide(a.center_of_buoyancy));
        if !a.center_of_buoyancy.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok(a)
    }
    /// Returns the center relative to the double-precision origin, in world axes.
    pub fn submerged_area_relative(
        &self,
        origin: DVec2,
        rotation: Rot2,
        line_point: DVec2,
        line_normal: Vec2,
    ) -> Result<SubmergedArea2d, PhysicsError> {
        let line = FluidLine2d::try_new(line_point, line_normal)?;
        if !origin.is_finite() || !rotation.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if !valid_tf(Transform2 {
            p: Vec2::ZERO,
            q: rotation,
        }) {
            return Err(PhysicsError::InvalidParameter);
        }
        let mut sum = Areas::default();
        for (_, c) in self.children() {
            if c.shape.is_surface() {
                continue;
            }
            let tf = Transform2 {
                p: rotation.rotate(c.local_transform.p),
                q: (rotation * c.local_transform.q).normalize(),
            };
            sum.merge(measure(&c.shape, origin, tf, line)?);
        }
        sum.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Box2d, Segment2d};
    #[test]
    fn compound_queries_preserve_live_handles_and_break_ties_by_slot() {
        let mut c = MutableCompoundShape2d::new();
        let shape = Shape2d::Box(Box2d::try_new(Vec2::ONE).unwrap());
        let t = Transform2::IDENTITY;
        assert_eq!(
            c.add_child(shape.clone(), t, f32::MAX),
            Err(PhysicsError::NonFinite)
        );
        assert_eq!(c.child_count(), 0);
        let old = c.add_child(shape.clone(), t, 1.).unwrap();
        let other = c.add_child(shape.clone(), t, 1.).unwrap();
        for i in 1..6 {
            c.add_child(
                shape.clone(),
                Transform2 {
                    p: Vec2::Y * (i as f32 * 4.),
                    ..t
                },
                1.,
            )
            .unwrap();
        }
        c.remove_child(old).unwrap();
        let first = c.add_child(shape, t, 1.).unwrap();
        assert_ne!(old, first);
        let pose = Transform2 {
            p: Vec2::X * 3.,
            q: Rot2 { cos: 0., sin: 1. },
        };
        let ray = Ray2d {
            origin: pose.p - Vec2::Y * 3.,
            dir: Vec2::Y * 2.,
            max_t: 1.,
        };
        for mode in [SimdMode::Scalar4, SimdMode::Auto] {
            let mut ids = Vec::new();
            c.query_aabb(Aabb2::new(-Vec2::ONE, Vec2::ONE), mode, |id, _| {
                ids.push(id)
            });
            assert_eq!(ids, [first, other]);
            let (id, hit) = c.raycast(pose, ray, mode).unwrap();
            assert_eq!(id, first);
            assert_eq!(hit.t, 1.);
            assert_eq!(hit.normal, -Vec2::Y);
            assert!(c.raycast(pose, Ray2d { max_t: 0.9, ..ray }, mode).is_none());
        }
    }

    #[test]
    fn refit_mass_and_generations_follow_edits() {
        let mut c = MutableCompoundShape2d::new();
        let shape = Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap());
        let at = |x| Transform2 {
            p: Vec2::X * x,
            q: Rot2::IDENTITY,
        };
        let a = c.add_child(shape.clone(), at(-1.), 1.).unwrap();
        c.add_child(shape.clone(), at(1.), 3.).unwrap();
        let props = c.compute_mass_properties(1.);
        assert_eq!(props.mass, 4.);
        assert_eq!(props.center, Vec2::X * 0.5);
        assert!((props.inertia - 11. / 3.).abs() < 1e-6);
        c.replace_child_transform(a, at(-4.)).unwrap();
        assert_eq!(c.compute_aabb(at(0.)).min.x, -4.5);
        c.remove_child(a).unwrap();
        assert_eq!(c.compute_aabb(at(0.)).min.x, 0.5);
        let b = c.add_child(shape, at(2.), 1.).unwrap();
        assert_eq!(b.index, a.index);
        assert_ne!(b, a);
        assert!(c.replace_child_transform(a, at(0.)).is_err());
    }
    #[test]
    fn static_segments_have_bounds_but_no_displacement() {
        let edge = Shape2d::Segment(Segment2d::try_new(-Vec2::X, Vec2::X).unwrap());
        let tf = Transform2::IDENTITY;
        assert_eq!(
            MutableCompoundShape2d::new().add_child(edge.clone(), tf, 1.),
            Err(PhysicsError::ConcaveDynamicBody)
        );
        let mut c = MutableCompoundShape2d::new_static();
        c.add_child(edge, tf, 1.).unwrap();
        assert_eq!(c.compute_mass_properties(1.).mass, 0.);
        assert!(c.compute_aabb(tf).max.x >= 1.);
        assert_eq!(
            c.submerged_area(tf, Vec2::Y, Vec2::Y).unwrap().total_area,
            0.
        );
    }
}
