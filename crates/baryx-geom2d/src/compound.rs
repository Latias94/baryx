//! Editable local geometry. World instances retain an independent shape per child.
use crate::{
    FluidLine2d, MassProperties2d, Shape2d, SubmergedArea2d,
    precision::{narrow, wide},
    submerged::{Areas, measure, valid_tf},
};
use alloc::vec::Vec;
use baryx_foundation::{
    bvh::CollisionFilter,
    error::PhysicsError,
    id::IdPool,
    math::{Aabb2, DVec2, Rot2, Transform2, Vec2},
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
/// Editable finite compound with a complete binary AABB hierarchy keyed by slot.
/// Leaf edits refit only the ancestor path, except when doubling capacity.
#[derive(Clone, Debug, Default)]
pub struct MutableCompoundShape2d {
    ids: IdPool,
    children: Vec<Option<CompoundChild2d>>,
    nodes: Vec<Node>,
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
        self.nodes.get(1).map_or(Aabb2::EMPTY, |node| node.bounds)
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
        8. * f64::from(f32::EPSILON) * (self.nodes[1].max_offset + size + translation)
            + scale_error * size
    }
    pub(crate) fn visit_bounds(
        &self,
        region: Aabb2,
        mut visit: impl FnMut(u32, &CompoundChild2d) -> bool,
    ) -> bool {
        // Walk the complete binary tree in ascending slot order. On a miss,
        // climb past completed right branches rather than scanning their leaves.
        let base = self.nodes.len() / 2;
        let mut k = 1;
        while k < self.nodes.len() {
            if self.nodes[k].bounds.intersects(region) {
                if k < base {
                    k *= 2;
                    continue;
                }
                if let Some(Some(c)) = self.children.get(k - base)
                    && visit((k - base) as u32, c)
                {
                    return true;
                }
            }
            while k > 1 && k % 2 == 1 {
                k /= 2
            }
            if k == 1 {
                break;
            }
            k += 1;
        }
        false
    }
    fn refit(&mut self, i: usize, a: Node) {
        let mut k = self.nodes.len() / 2 + i;
        self.nodes[k] = a;
        while k > 1 {
            k /= 2;
            self.nodes[k] = self.nodes[2 * k].union(self.nodes[2 * k + 1]);
        }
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
            let p = c.shape.compute_mass_properties(c.density);
            if !(p.mass > 0.
                && p.inertia > 0.
                && p.mass.is_finite()
                && p.inertia.is_finite()
                && p.inv_mass.is_finite()
                && p.inv_inertia.is_finite())
            {
                return Err(PhysicsError::DegenerateShape);
            }
        }
        let a = Self::bounds_for(&c.shape, c.local_transform)?;
        let i = self.ids.next_slot();
        let old = self.nodes.len() / 2;
        if i >= old {
            let size = old
                .max(1)
                .checked_mul(if old == 0 { 2 } else { 4 })
                .ok_or(PhysicsError::CapacityExceeded)?;
            self.nodes
                .try_reserve(size - self.nodes.len())
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            self.nodes.resize(size, Node::default());
            self.nodes.copy_within(old..old * 2, size / 2);
            for k in (1..size / 2).rev() {
                self.nodes[k] = self.nodes[2 * k].union(self.nodes[2 * k + 1]);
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
