//! Epoch-coherent queries. Narrowphase coordinates are relative to the query origin.
use super::*;
use crate::SensorMode;
use baryx_geom2d::{
    FeatureId, InternalEdgeRemovingCollector2d, ShapeCastHit2d, ShapeCastStatus2d,
    cast_relative_2d, cmp_cast_hit_2d, collide_shape_2d, overlap_shape_2d, project_point_2d,
    target_surface_2d,
};
type Res<T> = Result<T, PhysicsError>;

/// Back-face handling policy for 2D shape casts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BackFaceMode2d {
    /// Collide with both front and back faces (default).
    #[default]
    CollideWithBackFaces,
    /// Ignore hits on the back face of one-sided surfaces.
    IgnoreBackFaces,
}

/// Optional parameters for 2D shape casts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapeCastOptions2d {
    /// Extra isotropic convex radius added to the swept query shape (`>= 0.0`, meters).
    pub extra_convex_radius: f32,
    /// Back-face filtering policy.
    pub back_face_mode: BackFaceMode2d,
    /// Weld internal seams across adjacent coplanar fixtures (`true` by default).
    pub weld_internal_edges: bool,
}

impl Default for ShapeCastOptions2d {
    fn default() -> Self {
        Self {
            extra_convex_radius: 0.0,
            back_face_mode: BackFaceMode2d::CollideWithBackFaces,
            weld_internal_edges: true,
        }
    }
}

/// Bilateral collision masks and additional instance selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryFilter2d {
    /// Bilateral category masks.
    pub collision: CollisionFilter,

    /// Ignore every fixture of this body.
    pub exclude_body: Option<BodyId>,
    /// Additional whole-body exclusions.
    pub excluded_bodies: [Option<BodyId>; 4],
    /// Exclude only this shape generation.
    pub exclude_shape: Option<ShapeId>,
    /// Trigger selection.
    pub sensor_mode: SensorMode,
    /// Static = 1, kinematic = 2, dynamic = 4.
    pub body_types: u8,
}
impl QueryFilter2d {
    /// Replace the four inline exclusions, retaining the independent single exclusion.
    pub fn exclude_bodies(mut self, ids: &[BodyId]) -> Result<Self, PhysicsError> {
        if ids.len() > self.excluded_bodies.len() {
            return Err(PhysicsError::CapacityExceeded);
        }
        self.excluded_bodies = [None; 4];
        for (slot, id) in self.excluded_bodies.iter_mut().zip(ids) {
            *slot = Some(*id);
        }
        Ok(self)
    }
    pub(super) fn accepts(&self, w: &World2d, index: u32, s: &ShapeRecord2d) -> bool {
        self.body_types & !7 == 0
            && !w.bodies[s.body_id.index as usize].disabled
            && self.exclude_body != Some(s.body_id)
            && !self.excluded_bodies.contains(&Some(s.body_id))
            && self.exclude_shape.is_none_or(|id| {
                id.index != index || w.shape_ids.generation_of(index) != Some(id.generation)
            })
            && self.sensor_mode.accepts(s.is_sensor)
            && s.filter.matches(self.collision)
            && w.body_slots
                .get(s.body_id.index as usize)
                .is_some_and(|b| self.body_types & (1 << b.body_type() as u8) != 0)
    }
    /// Include all body types and sensors.
    pub const ALL: Self = Self {
        collision: CollisionFilter::ALL,
        exclude_body: None,
        excluded_bodies: [None; 4],
        exclude_shape: None,
        sensor_mode: SensorMode::Include,
        body_types: 7,
    };
}
impl Default for QueryFilter2d {
    fn default() -> Self {
        Self::ALL
    }
}
impl From<CollisionFilter> for QueryFilter2d {
    fn from(collision: CollisionFilter) -> Self {
        Self {
            collision,
            ..Self::ALL
        }
    }
}

/// Publication point for a coherent read guard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryEpoch2d {
    /// Completed step or restored snapshot.
    Committed,
    /// Explicit spatial synchronization outside a step.
    Synced,
}
/// A read guard over a published spatial index. Mutation requires releasing the guard.
pub struct QueryView2d<'a, W = World2d> {
    world: &'a W,
    /// Monotonic publication number.
    pub epoch: u64,
    /// How the current epoch was published.
    pub kind: QueryEpoch2d,
}
impl QueryView2d<'_> {
    /// Resolve a live fixture generation in constant time.
    pub fn shape_owner(&self, id: ShapeId) -> Option<BodyId> {
        if !self.world.shape_ids.is_valid(id.index, id.generation) {
            return None;
        }
        Some(self.world.shapes.get(id.index as usize)?.body_id)
    }
}
#[cfg(feature = "f64-world")]
impl QueryView2d<'_, World2dF64> {
    /// Resolve a live fixture generation in constant time.
    pub fn shape_owner(&self, id: ShapeId) -> Option<BodyId> {
        if !self.world.inner.shape_ids.is_valid(id.index, id.generation) {
            return None;
        }
        Some(self.world.inner.shapes.get(id.index as usize)?.body_id)
    }
}
impl<W> core::ops::Deref for QueryView2d<'_, W> {
    type Target = W;
    fn deref(&self) -> &W {
        self.world
    }
}

/// A sweep sample or a single point of a predictive manifold. Normals face the query.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct WorldShapeCastHit2d<P = Vec2> {
    /// Owning body.
    pub body: BodyId,
    /// Target fixture.
    pub shape: ShapeId,
    /// Primitive index within the target.
    pub subshape: u32,
    /// Persistent feature pair.
    pub feature: FeatureId,
    /// Host material identifier.
    pub material: u16,

    /// Fraction of the displacement.
    pub fraction: f32,
    /// Query surface point.
    pub witness_query: P,
    /// Target surface point.
    pub witness_target: P,
    /// Normal pointing toward the query.
    pub contact_normal: Vec2,
    /// Oriented target surface normal.
    pub surface_normal: Vec2,

    /// Signed gap, negative for penetration.
    pub separation: f32,
    /// Cast termination reason.
    pub status: ShapeCastStatus2d,
    /// Reverse-side hit.
    pub back_face: bool,
}
/// Closest point on a boundary, including for interior queries.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct WorldPointProjection2d<P = Vec2> {
    /// Owning body.
    pub body: BodyId,
    /// Target fixture.
    pub shape: ShapeId,
    /// Primitive index within the target.
    pub subshape: u32,
    /// Host material identifier.
    pub material: u16,
    /// Closest boundary point.
    pub point: P,
    /// Outward normal.
    pub normal: Vec2,
    /// Solid containment.
    pub inside: bool,
    /// Unsigned distance to the boundary.
    pub distance: f32,
}

struct Frame<'a> {
    world: &'a World2d,
    anchor: DVec2,
    local: Vec2,
    positions: Option<&'a [DVec2]>,
}
impl World2d {
    fn frame(&self, p: Vec2) -> Frame<'_> {
        Frame {
            world: self,
            anchor: DVec2::ZERO.offset(p),
            local: p,
            positions: None,
        }
    }
}
#[cfg(feature = "f64-world")]
impl World2dF64 {
    fn frame(&self, p: DVec2) -> Frame<'_> {
        Frame {
            world: &self.inner,
            anchor: p,
            local: p.sub_to_f32(self.origin),
            positions: Some(&self.world_positions),
        }
    }
}
trait Offset: Copy {
    fn shifted(self, d: Vec2) -> Self;
}
impl Offset for Vec2 {
    fn shifted(self, d: Vec2) -> Self {
        self + d
    }
}
#[cfg(feature = "f64-world")]
impl Offset for DVec2 {
    fn shifted(self, d: Vec2) -> Self {
        self.offset(d)
    }
}
impl Frame<'_> {
    fn dirty(&self) -> bool {
        self.world.sleeping_bvh_dirty || self.world.awake_bvh_dirty || self.world.static_bvh_dirty
    }
    fn live_indices(&self) -> impl Iterator<Item = u32> + '_ {
        let w = self.world;
        w.shapes.iter().enumerate().filter_map(|(index, s)| {
            (s.alive && !w.bodies[s.body_id.index as usize].quarantined).then_some(index as u32)
        })
    }
    fn validate_origin(&self) -> Res<()> {
        if !self.local.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok(())
    }
    fn offset(&self, s: &ShapeRecord2d) -> DVec2 {
        let i = s.body_id.index as usize;
        let tf = self.world.bodies[i].transform;
        let p = self
            .positions
            .map_or_else(|| DVec2::ZERO.offset(tf.p), |positions| positions[i]);
        DVec2::new(p.x - self.anchor.x, p.y - self.anchor.y)
            .offset(tf.q.rotate(s.local_transform.p))
    }
    fn position(&self, i: usize) -> Vec2 {
        self.positions.map_or_else(
            || self.world.bodies[i].transform.p - self.local,
            |p| p[i].sub_to_f32(self.anchor),
        )
    }
    fn arm(&self, id: BodyId) -> Option<(&BodyData2d, Vec2)> {
        let w = self.world;
        if !w.body_ids.is_valid(id.index, id.generation) {
            return None;
        }
        let i = id.index as usize;
        let b = &w.bodies[i];
        let r = -self.position(i) - b.transform.q.rotate(b.local_center);
        (r.is_finite() && !b.disabled && !b.quarantined).then_some((b, r))
    }
    fn visit(
        &self,
        bounds: Option<Aabb2>,
        filter: QueryFilter2d,
        mut f: impl FnMut(ShapeId, &ShapeRecord2d, Transform2),
    ) -> Res<()> {
        self.validate_origin()?;
        if filter.body_types & !7 != 0 {
            return Err(PhysicsError::InvalidParameter);
        }
        let w = self.world;
        let area = if let Some(a) = bounds {
            // Cover rounding of both the stored local position and the query's origin.
            let pad = (self.local.abs() + a.min.abs() + a.max.abs() + Vec2::splat(1.))
                * (4. * f32::EPSILON);
            let b = Aabb2::new(self.local + a.min - pad, self.local + a.max + pad);
            if !b.min.is_finite() || !b.max.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            b
        } else {
            Aabb2::new(Vec2::splat(-f32::MAX), Vec2::splat(f32::MAX))
        };
        // Published leaves already exclude disabled bodies and test both
        // collision masks. Avoid chasing body metadata for unrestricted queries.
        let unrestricted = !self.dirty()
            && filter.body_types == 7
            && filter.sensor_mode == SensorMode::Include
            && filter.exclude_body.is_none()
            && filter.exclude_shape.is_none()
            && filter.excluded_bodies == [None; 4];
        let mut test = |index: u32| {
            let s = &w.shapes[index as usize];
            let i = s.body_id.index as usize;
            if !unrestricted && !filter.accepts(w, index, s) {
                return;
            }
            if let Some(generation) = w.shape_ids.generation_of(index) {
                let tf = Transform2 {
                    p: self.position(i),
                    q: w.bodies[i].transform.q,
                };
                f(
                    ShapeId::from_raw(index, generation),
                    s,
                    compose_transform_2d(tf, s.local_transform),
                );
            }
        };
        if self.dirty() {
            self.live_indices().for_each(test);
            return Ok(());
        }
        for tree in [&w.static_bvh, &w.sleeping_bvh, &w.awake_bvh] {
            tree.query_aabb_with(area, filter.collision, w.config.simd_mode, &mut test)
        }
        Ok(())
    }
}
fn start(shape: &Shape2d, q: Rot2) -> Res<Transform2> {
    shape.validate()?;
    if !q.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    if abs_f32(q.cos * q.cos + q.sin * q.sin - 1.) >= 0.001 {
        return Err(PhysicsError::InvalidParameter);
    }
    Ok(Transform2 { p: Vec2::ZERO, q })
}
fn lift<P: Offset>(
    origin: P,
    id: ShapeId,
    s: &ShapeRecord2d,
    h: ShapeCastHit2d,
) -> WorldShapeCastHit2d<P> {
    WorldShapeCastHit2d {
        body: s.body_id,
        shape: id,
        material: s.material,
        subshape: h.subshape,
        feature: h.feature,
        fraction: h.fraction,
        witness_query: origin.shifted(h.witness_query),
        witness_target: origin.shifted(h.witness_target),
        contact_normal: h.contact_normal,
        surface_normal: h.surface_normal,
        separation: h.separation,
        status: h.status,
        back_face: h.back_face,
    }
}
// A translating capsule whose leading endpoint projects inside a box face
// reaches that support plane in one step. Keep the general cast for corners,
// initial contact, grazing hits and ambiguous manifold features.
fn capsule_face_hit(
    a: &Shape2d,
    ta: Transform2,
    d: Vec2,
    b: &Shape2d,
    offset: DVec2,
) -> Option<ShapeCastHit2d> {
    use baryx_foundation::math::narrow_down_f32;
    let (Shape2d::Capsule(cap), Shape2d::Box(rect)) = (a.primitive(), b.primitive()) else {
        return None;
    };
    let half = rect.half_extents;
    let (axis, speed, center, extent, lateral, width) = if d.x == 0. && d.y != 0. {
        (Vec2::Y, d.y, offset.y, half.y, offset.x, half.x)
    } else if d.y == 0. && d.x != 0. {
        (Vec2::X, d.x, offset.x, half.x, offset.y, half.y)
    } else {
        return None;
    };
    if !offset.is_finite() {
        return None;
    }
    let sign = if speed < 0. { 1. } else { -1. };
    let n = axis * sign;
    let (u, v) = (ta.q.rotate(cap.a), ta.q.rotate(cap.b));
    let lead = if u.dot(n) < v.dot(n) { u } else { v };
    let side = if d.x == 0. { lead.x } else { lead.y };
    if (side as f64 - lateral).abs() >= width as f64 {
        return None;
    }
    // Same double-precision support bound and downward rounding as cast_relative_2d.
    const EPS: f32 = 4.0e-6;
    let gap = lead.dot(n) as f64 - extent as f64 - center * sign as f64 - cap.radius as f64;
    if gap <= EPS as f64 + center.abs() * f32::EPSILON as f64 || gap > speed.abs() as f64 {
        return None;
    }
    let t = (gap / speed.abs() as f64).next_down();
    let shift = DVec2::new(d.x as f64 * t, d.y as f64 * t);
    let tb = Transform2 {
        p: offset.sub_to_f32(shift).flush_subnormal(),
        q: Rot2::IDENTITY,
    };
    let m = collide_shapes_2d(a, ta, b, tb, 2. * EPS);
    if m.point_count != 1 || -m.normal != n || abs_f32(m.points[0].separation) > EPS {
        return None;
    }
    let mut hit = ShapeCastHit2d::from_manifold(&m, 0, ta, tb, 0)?;
    let translate = |p| shift.offset(p).sub_to_f32(DVec2::ZERO).flush_subnormal();
    hit.witness_query = translate(hit.witness_query);
    hit.witness_target = translate(hit.witness_target);
    if !hit.witness_query.is_finite() || !hit.witness_target.is_finite() {
        return None;
    }
    hit.fraction = flush_subnormal_f32(narrow_down_f32(t));
    hit.status = ShapeCastStatus2d::Hit;
    Some(hit)
}

// Membership needs no clipping or warm-start features. Near a rounding
// boundary, defer to the manifold path so touching keeps its exact semantics.
fn aligned_overlap(a: &Shape2d, ta: Transform2, b: &Shape2d, tb: Transform2) -> Option<bool> {
    let Shape2d::Box(rect) = a.primitive() else {
        return None;
    };
    if ta.q != Rot2::IDENTITY || tb.q != Rot2::IDENTITY || !tb.p.is_finite() {
        return None;
    }
    let h = rect.half_extents;
    match b.primitive() {
        Shape2d::Box(other) => {
            let gap = tb.p.abs() - other.half_extents - h;
            let pad = (tb.p.abs() + h + other.half_extents) * (4. * f32::EPSILON);
            if gap.x.abs() <= pad.x || gap.y.abs() <= pad.y {
                return None;
            }
            Some(gap.x < 0. && gap.y < 0.)
        }
        Shape2d::Circle(c) => {
            let gap = (tb.p + c.center).abs() - h;
            if gap.x <= 0. || gap.y <= 0. {
                return None;
            }
            // In a corner region the closest point is exactly the box vertex.
            Some(
                gap.x <= c.radius
                    && gap.y <= c.radius
                    && gap.length_squared() <= c.radius * c.radius,
            )
        }
        _ => None,
    }
}

fn face(shape: &Shape2d, tf: Transform2, n: Vec2) -> bool {
    let n = tf.q.inv_rotate(n);
    // Match Jolt's cos(1 deg) = 0.99985 / sin(1 deg) = 0.0175 tolerance (`M4-P2-2`).
    let parallel = |v: Vec2| abs_f32(v.dot(n)) >= 0.99985;
    let flat = |a: Vec2, b: Vec2| abs_f32((b - a).normalize_or_zero().dot(n)) < 0.0175;
    match shape.primitive() {
        Shape2d::Box(_) => parallel(Vec2::X) || parallel(Vec2::Y),
        Shape2d::Polygon(p) => p.normals().iter().copied().any(parallel),
        Shape2d::ChainSegment(c) => flat(c.a, c.b),
        Shape2d::Segment(s) => flat(s.a, s.b),
        Shape2d::Capsule(c) => flat(c.a, c.b),
        _ => false,
    }
}

fn inflate_shape_2d(shape: &Shape2d, extra: f32) -> Res<Shape2d> {
    if !extra.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    if extra < 0.0 {
        return Err(PhysicsError::InvalidParameter);
    }
    if extra == 0.0 {
        return Ok(shape.clone());
    }
    let inflated = match shape.primitive() {
        Shape2d::Circle(c) => Shape2d::Circle(baryx_geom2d::Circle2d {
            center: c.center,
            radius: c.radius + extra,
        }),
        Shape2d::Capsule(c) => Shape2d::Capsule(baryx_geom2d::Capsule2d {
            a: c.a,
            b: c.b,
            radius: c.radius + extra,
        }),
        Shape2d::Box(b) => {
            let mut p = b.to_polygon();
            p.radius = extra;
            Shape2d::Polygon(p)
        }
        Shape2d::Polygon(p) => {
            let mut p = *p;
            p.radius += extra;
            Shape2d::Polygon(p)
        }
        _ => return Err(PhysicsError::InvalidParameter),
    };
    inflated.validate()?;
    Ok(inflated)
}

#[derive(Clone, Copy)]
struct SweepSample2d {
    hit: ShapeCastHit2d,
    shape_idx: u32,
    material: u16,
    layer: u32,
    is_face: bool,
    target_aabb: Aabb2,
}

const SWEEP_INLINE_CAP: usize = 16;

struct InlineSamples {
    inline: [Option<SweepSample2d>; SWEEP_INLINE_CAP],
    len: usize,
    spill: Vec<SweepSample2d>,
}

impl InlineSamples {
    fn new() -> Self {
        Self {
            inline: [None; SWEEP_INLINE_CAP],
            len: 0,
            spill: Vec::new(),
        }
    }

    fn push(&mut self, item: SweepSample2d) {
        if self.len < SWEEP_INLINE_CAP {
            self.inline[self.len] = Some(item);
            self.len += 1;
        } else {
            self.spill.push(item);
        }
    }

    fn iter(&self) -> impl Iterator<Item = &SweepSample2d> {
        self.inline[..self.len]
            .iter()
            .flatten()
            .chain(self.spill.iter())
    }

    /// Sorts all collected samples in canonical `(fraction, cmp_cast_hit_2d)` order without
    /// heap allocation whenever `len <= SWEEP_INLINE_CAP`.
    fn sort_by_fraction(&mut self) {
        if self.spill.is_empty() {
            self.inline[..self.len]
                .sort_unstable_by(|a, b| cmp_cast_hit_2d(&a.unwrap().hit, &b.unwrap().hit));
        } else {
            // Spill already allocated; pull inline items into spill for one contiguous sort.
            let mut all = Vec::with_capacity(self.len + self.spill.len());
            for item in self.inline[..self.len].iter().flatten() {
                all.push(*item);
            }
            all.extend_from_slice(&self.spill);
            all.sort_unstable_by(|a, b| cmp_cast_hit_2d(&a.hit, &b.hit));
            self.len = 0;
            self.spill = all;
        }
    }
}

#[derive(Clone, Copy)]
struct CoplanarPatch2d {
    normal: Vec2,
    plane_d: f32,
    witness: Vec2,
    fraction: f32,
    shape_idx: u32,
    material: u16,
    layer: u32,
    aabb: Aabb2,
}

struct InlinePatches {
    inline: [Option<CoplanarPatch2d>; SWEEP_INLINE_CAP],
    len: usize,
    spill: Vec<CoplanarPatch2d>,
}

impl InlinePatches {
    fn new() -> Self {
        Self {
            inline: [None; SWEEP_INLINE_CAP],
            len: 0,
            spill: Vec::new(),
        }
    }

    fn is_empty(&self) -> bool {
        self.len == 0 && self.spill.is_empty()
    }

    fn push(&mut self, patch: CoplanarPatch2d) {
        if self.len < SWEEP_INLINE_CAP {
            self.inline[self.len] = Some(patch);
            self.len += 1;
        } else {
            self.spill.push(patch);
        }
    }

    fn check_and_extend(&mut self, e: &SweepSample2d, d: Vec2) -> bool {
        let mut hidden = false;
        let check = |p: &mut CoplanarPatch2d| -> bool {
            if is_hidden_by_patch(e, p, d) {
                // Extend the contiguous coplanar patch footprint across this welded tile
                // if the tile does not protrude above the supporting plane (`M5-P1-4`).
                if aabb_support_dot(e.target_aabb, p.normal) <= p.plane_d + 2.0e-4 {
                    p.aabb = p.aabb.union(e.target_aabb);
                }
                true
            } else {
                false
            }
        };
        for slot in self.inline[..self.len].iter_mut().flatten() {
            if check(slot) {
                hidden = true;
            }
        }
        for slot in &mut self.spill {
            if check(slot) {
                hidden = true;
            }
        }
        hidden
    }
}

#[inline]
fn aabb_support_dot(aabb: Aabb2, n: Vec2) -> f32 {
    let x = if n.x >= 0.0 { aabb.max.x } else { aabb.min.x };
    let y = if n.y >= 0.0 { aabb.max.y } else { aabb.min.y };
    x * n.x + y * n.y
}

fn is_hidden_by_patch(e: &SweepSample2d, f: &CoplanarPatch2d, d: Vec2) -> bool {
    if e.shape_idx == f.shape_idx
        || e.material != f.material
        || e.layer != f.layer
        || e.hit.fraction < f.fraction
        || e.hit.status == ShapeCastStatus2d::IterationCap
    {
        return false;
    }
    let n = f.normal;
    // Must lie on the supporting face's plane and touch its (possibly chain-extended) footprint.
    if abs_f32(e.hit.witness_target.dot(n) - f.plane_d) > 2.0e-4 {
        return false;
    }
    let seam_pad = Vec2::splat(2.0e-3);
    let fp_min = f.aabb.min - seam_pad;
    let fp_max = f.aabb.max + seam_pad;
    let w = e.hit.witness_target;
    if w.x < fp_min.x || w.x > fp_max.x || w.y < fp_min.y || w.y > fp_max.y {
        return false;
    }
    let cos = n.dot(e.hit.contact_normal);
    let delta = e.hit.witness_target - f.witness;
    let tangent = e.hit.contact_normal - n * cos;
    // Case 1: oblique corner/edge hit leaning back into the coplanar supporting patch.
    if !e.is_face
        && cos > 1.0e-5
        && tangent.length_squared() > 1.0e-12
        && tangent.dot(delta) <= 1.0e-6
    {
        return true;
    }
    // Case 2: flush box-vs-box vertical seam hit where target does not protrude above face plane.
    if abs_f32(cos) <= 1.0e-3
        && e.hit.contact_normal.dot(d) < 0.0
        && d.dot(n) <= 1.0e-4
        && aabb_support_dot(e.target_aabb, n) <= f.plane_d + 2.0e-4
    {
        return true;
    }
    false
}
macro_rules! queries {
    ($world:ty,$point:ty,$transform:ty) => {
        impl $world {
            /// Obtain a guard after step, restore or sync_queries. Dirty trees are rejected.
            pub fn query_view(&self) -> Res<QueryView2d<'_, Self>> {
                let frame = self.frame(<$point>::ZERO);
                if frame.dirty() {
                    return Err(PhysicsError::InvalidParameter);
                }
                Ok(QueryView2d {
                    world: self,
                    epoch: frame.world.epoch,
                    kind: frame.world.epoch_kind,
                })
            }
            /// Predicted point velocity including rotation around the current center of mass.
            pub fn try_predicted_velocity_at_point(
                &self,
                id: BodyId,
                world_point: $point,
                dt: f32,
            ) -> Res<Vec2> {
                if !world_point.is_finite() {
                    return Err(PhysicsError::NonFinite);
                }
                let (v, w) = self.try_predicted_step_velocity(id, dt)?;
                if w == 0. {
                    return Ok(v);
                }
                let frame = self.frame(world_point);
                let (_, r) = frame.arm(id).ok_or(PhysicsError::NonFinite)?;
                let velocity = v + Vec2::new(-r.y, r.x) * w;
                if !velocity.is_finite() {
                    return Err(PhysicsError::NonFinite);
                }
                Ok(velocity.flush_subnormal())
            }
            /// Linear velocity at a world point, including rotation around the center of mass.
            pub fn velocity_at_point(&self, id: BodyId, point: $point) -> Option<Vec2> {
                let frame = self.frame(point);
                let (b, r) = frame.arm(id)?;
                if frame.world.body_slots.get(id.index as usize)?.body_type() == BodyType::Static {
                    return Some(Vec2::ZERO);
                }
                let v = b.lin_vel + Vec2::new(-r.y, r.x) * b.ang_vel;
                v.is_finite().then_some(v)
            }
            /// Effective inverse mass along a unit direction. Fixed rotation has zero inverse inertia.
            pub fn inverse_mass_at_point(
                &self,
                id: BodyId,
                point: $point,
                dir: Vec2,
            ) -> Option<f32> {
                if !dir.is_finite() || abs_f32(dir.length_squared() - 1.) > 0.001 {
                    return None;
                }
                let frame = self.frame(point);
                let (b, r) = frame.arm(id)?;
                if b.inv_inertia == 0. {
                    return Some(b.inv_mass);
                }
                let cross = r.x * dir.y - r.y * dir.x;
                let m = b.inv_mass + b.inv_inertia * cross * cross;
                m.is_finite().then_some(m)
            }
            /// Cast through the full displacement.
            pub fn cast_shape(
                &self,
                a: &Shape2d,
                tf: $transform,
                d: Vec2,
                filter: QueryFilter2d,
            ) -> Res<Option<WorldShapeCastHit2d<$point>>> {
                self.cast_shape_with_collector(a, tf, d, filter, |_| true)
            }
            /// Cast with explicit radius inflation, back-face mode, and seam welding options.
            pub fn cast_shape_with_options(
                &self,
                a: &Shape2d,
                tf: $transform,
                d: Vec2,
                filter: QueryFilter2d,
                options: ShapeCastOptions2d,
                accept: impl FnMut(&WorldShapeCastHit2d<$point>) -> bool,
            ) -> Res<Option<WorldShapeCastHit2d<$point>>> {
                self.sweep(a, tf, d, 0., filter, options, accept)
            }
            /// Reject unwanted candidates during the same BVH walk. Predicate order is unspecified.
            pub fn cast_shape_with_collector(
                &self,
                a: &Shape2d,
                tf: $transform,
                d: Vec2,
                filter: QueryFilter2d,
                accept: impl FnMut(&WorldShapeCastHit2d<$point>) -> bool,
            ) -> Res<Option<WorldShapeCastHit2d<$point>>> {
                self.sweep(a, tf, d, 0., filter, ShapeCastOptions2d::default(), accept)
            }
            /// Signed counterclockwise rotation about the query origin, bounded to 64 samples.
            pub fn cast_shape_nonlinear(
                &self,
                a: &Shape2d,
                tf: $transform,
                d: Vec2,
                angle: f32,
                filter: QueryFilter2d,
            ) -> Res<Option<WorldShapeCastHit2d<$point>>> {
                self.sweep(
                    a,
                    tf,
                    d,
                    angle,
                    filter,
                    ShapeCastOptions2d::default(),
                    |_| true,
                )
            }
            /// Sweep with rotation, radius inflation and an acceptance predicate.
            #[allow(clippy::too_many_arguments)]
            pub fn cast_shape_nonlinear_with_options(
                &self,
                a: &Shape2d,
                tf: $transform,
                d: Vec2,
                angle: f32,
                filter: QueryFilter2d,
                options: ShapeCastOptions2d,
                accept: impl FnMut(&WorldShapeCastHit2d<$point>) -> bool,
            ) -> Res<Option<WorldShapeCastHit2d<$point>>> {
                self.sweep(a, tf, d, angle, filter, options, accept)
            }
            /// Reject candidates during a sweep with signed counterclockwise rotation.
            pub fn cast_shape_nonlinear_with_collector(
                &self,
                a: &Shape2d,
                tf: $transform,
                d: Vec2,
                angle: f32,
                filter: QueryFilter2d,
                accept: impl FnMut(&WorldShapeCastHit2d<$point>) -> bool,
            ) -> Res<Option<WorldShapeCastHit2d<$point>>> {
                self.sweep(
                    a,
                    tf,
                    d,
                    angle,
                    filter,
                    ShapeCastOptions2d::default(),
                    accept,
                )
            }
            #[allow(clippy::too_many_arguments)]
            fn sweep(
                &self,
                a: &Shape2d,
                tf: $transform,
                d: Vec2,
                angle: f32,
                filter: QueryFilter2d,
                options: ShapeCastOptions2d,
                mut accept: impl FnMut(&WorldShapeCastHit2d<$point>) -> bool,
            ) -> Res<Option<WorldShapeCastHit2d<$point>>> {
                let frame = self.frame(tf.p);
                let ta = start(a, tf.q)?;
                if !angle.is_finite() || !d.is_finite() {
                    return Err(PhysicsError::NonFinite);
                }
                if matches!(
                    a.primitive(),
                    Shape2d::Segment(_) | Shape2d::ChainSegment(_)
                ) {
                    return Err(PhysicsError::InvalidParameter);
                }
                let inflated_storage;
                let query_shape = if options.extra_convex_radius != 0.0 {
                    inflated_storage = inflate_shape_2d(a, options.extra_convex_radius)?;
                    &inflated_storage
                } else {
                    a
                };
                let mut bounds = query_shape.compute_aabb(ta);
                if angle != 0. {
                    let r = Vec2::splat((bounds.min.abs() + bounds.max.abs()).length());
                    bounds = Aabb2::new(-r, r)
                }
                let bounds = bounds.union(Aabb2::new(bounds.min + d, bounds.max + d));
                let weld = options.weld_internal_edges && angle == 0.0;
                let d_tol = 1.0e-4 * max_f32(1.0, d.length());
                let mut best: Option<ShapeCastHit2d> = None;
                let mut result: Option<WorldShapeCastHit2d<$point>> = None;
                let mut accepted = InlineSamples::new();
                let mut grazing_faces = InlineSamples::new();
                frame.visit(Some(bounds), filter, |id, s, tb| {
                    let offset = frame.offset(s);
                    let face_hit = if angle == 0. && tb.q == Rot2::IDENTITY {
                        capsule_face_hit(query_shape, ta, d, &s.shape, offset)
                    } else {
                        None
                    };
                    if let Some(mut h) = face_hit.or_else(|| {
                        cast_relative_2d(
                            query_shape,
                            ta,
                            Vec2::ZERO,
                            d,
                            angle,
                            &s.shape,
                            offset,
                            tb.q,
                            Vec2::ZERO,
                            0.,
                            1.,
                            64,
                        )
                    }) {
                        if options.back_face_mode == BackFaceMode2d::IgnoreBackFaces && h.back_face
                        {
                            return;
                        }
                        h.target_id = id.raw();
                        let candidate = lift(tf.p, id, s, h);
                        let is_face = face(&s.shape, tb, h.contact_normal);
                        if accept(&candidate) {
                            if weld {
                                accepted.push(SweepSample2d {
                                    hit: h,
                                    shape_idx: id.index,
                                    material: s.material,
                                    layer: s.filter.memberships,
                                    is_face,
                                    target_aabb: s.shape.compute_aabb(tb),
                                });
                            } else if best
                                .as_ref()
                                .is_none_or(|old| cmp_cast_hit_2d(&h, old).is_lt())
                            {
                                best = Some(h);
                                result = Some(candidate);
                            }
                        } else if weld
                            && is_face
                            && s.one_way.is_none()
                            && !matches!(
                                h.status,
                                ShapeCastStatus2d::IterationCap | ShapeCastStatus2d::Separating
                            )
                            && abs_f32(h.contact_normal.dot(d)) <= d_tol
                        {
                            grazing_faces.push(SweepSample2d {
                                hit: h,
                                shape_idx: id.index,
                                material: s.material,
                                layer: s.filter.memberships,
                                is_face: true,
                                target_aabb: s.shape.compute_aabb(tb),
                            });
                        }
                    }
                })?;
                if weld {
                    accepted.sort_by_fraction();
                    let mut patches = InlinePatches::new();
                    for f in grazing_faces.iter() {
                        patches.push(CoplanarPatch2d {
                            normal: f.hit.surface_normal,
                            plane_d: f.hit.witness_target.dot(f.hit.surface_normal),
                            witness: f.hit.witness_target,
                            fraction: f.hit.fraction,
                            shape_idx: f.shape_idx,
                            material: f.material,
                            layer: f.layer,
                            aabb: f.target_aabb,
                        });
                    }
                    for f in accepted.iter() {
                        if f.is_face
                            && !matches!(
                                f.hit.status,
                                ShapeCastStatus2d::IterationCap | ShapeCastStatus2d::Separating
                            )
                        {
                            patches.push(CoplanarPatch2d {
                                normal: f.hit.surface_normal,
                                plane_d: f.hit.witness_target.dot(f.hit.surface_normal),
                                witness: f.hit.witness_target,
                                fraction: f.hit.fraction,
                                shape_idx: f.shape_idx,
                                material: f.material,
                                layer: f.layer,
                                aabb: f.target_aabb,
                            });
                        }
                    }
                    for sample in accepted.iter() {
                        if !patches.is_empty() && patches.check_and_extend(sample, d) {
                            continue;
                        }
                        if best
                            .as_ref()
                            .is_none_or(|old| cmp_cast_hit_2d(&sample.hit, old).is_lt())
                        {
                            let id = ShapeId::from_raw(
                                (sample.hit.target_id >> 32) as u32,
                                sample.hit.target_id as u32,
                            );
                            let s = &frame.world.shapes[sample.shape_idx as usize];
                            best = Some(sample.hit);
                            result = Some(lift(tf.p, id, s, sample.hit));
                        }
                    }
                }
                Ok(result)
            }
            /// Collect every manifold point, sorted by signed separation then stable identity.
            pub fn collide_shape(
                &self,
                a: &Shape2d,
                tf: $transform,
                margin: f32,
                filter: QueryFilter2d,
                out: &mut Vec<WorldShapeCastHit2d<$point>>,
            ) -> Res<()> {
                self.contacts_for(
                    a,
                    tf,
                    margin,
                    filter,
                    None,
                    BackFaceMode2d::CollideWithBackFaces,
                    out,
                )
            }
            /// Collect contacts with optional inflation, seam welding and back-face rejection.
            pub fn collide_shape_with_options(
                &self,
                a: &Shape2d,
                tf: $transform,
                margin: f32,
                filter: QueryFilter2d,
                options: ShapeCastOptions2d,
                out: &mut Vec<WorldShapeCastHit2d<$point>>,
            ) -> Res<()> {
                let inflated;
                let query = if options.extra_convex_radius != 0.0 {
                    inflated = inflate_shape_2d(a, options.extra_convex_radius)?;
                    &inflated
                } else {
                    a
                };
                let mut collector = InternalEdgeRemovingCollector2d::new();
                let weld = options
                    .weld_internal_edges
                    .then_some((&mut collector, options.extra_convex_radius + margin));
                self.contacts_for(query, tf, margin, filter, weld, options.back_face_mode, out)
            }
            /// Weld across all targets of this query. Radius bounds the supporting patch.
            #[allow(clippy::too_many_arguments)]
            pub fn collide_shape_with_collector(
                &self,
                a: &Shape2d,
                tf: $transform,
                margin: f32,
                filter: QueryFilter2d,
                collector: &mut InternalEdgeRemovingCollector2d,
                radius: f32,
                out: &mut Vec<WorldShapeCastHit2d<$point>>,
            ) -> Res<()> {
                if !radius.is_finite() || radius < 0. {
                    return Err(PhysicsError::InvalidParameter);
                }
                collector.clear();
                self.contacts_for(
                    a,
                    tf,
                    margin,
                    filter,
                    Some((collector, radius)),
                    BackFaceMode2d::CollideWithBackFaces,
                    out,
                )
            }
            #[allow(clippy::too_many_arguments)]
            fn contacts_for(
                &self,
                a: &Shape2d,
                tf: $transform,
                margin: f32,
                filter: QueryFilter2d,
                mut collector: Option<(&mut InternalEdgeRemovingCollector2d, f32)>,
                back_faces: BackFaceMode2d,
                out: &mut Vec<WorldShapeCastHit2d<$point>>,
            ) -> Res<()> {
                let frame = self.frame(tf.p);
                let ta = start(a, tf.q)?;
                if !margin.is_finite() || margin < 0. {
                    return Err(PhysicsError::InvalidParameter);
                }
                let b = a.compute_aabb(ta);
                let pad = Vec2::splat(margin);
                out.clear();
                frame.visit(
                    Some(Aabb2::new(b.min - pad, b.max + pad)),
                    filter,
                    |id, s, tb| {
                        let m = collide_shape_2d(
                            a,
                            ta,
                            &s.shape,
                            tb,
                            margin,
                            frame.world.config.simd_mode,
                        );
                        for i in 0..m.points().len() {
                            if let Some(mut h) = ShapeCastHit2d::from_manifold(&m, i, ta, tb, 0) {
                                (h.surface_normal, h.back_face) =
                                    target_surface_2d(&s.shape, tb, h.contact_normal);
                                if back_faces == BackFaceMode2d::IgnoreBackFaces && h.back_face {
                                    continue;
                                }
                                h.target_id = id.raw();
                                if let Some((c, _)) = &mut collector {
                                    if face(&s.shape, tb, h.contact_normal) {
                                        c.add_face(h, s.material, s.filter.memberships)
                                    } else {
                                        c.add_edge(h, s.material, s.filter.memberships)
                                    }
                                } else {
                                    out.push(lift(tf.p, id, s, h))
                                }
                            }
                        }
                    },
                )?;
                if let Some((c, r)) = collector {
                    c.drain_with(r, |h| {
                        let id = ShapeId::from_raw((h.target_id >> 32) as u32, h.target_id as u32);
                        out.push(lift(tf.p, id, &frame.world.shapes[id.index as usize], h))
                    })
                }
                out.sort_unstable_by(|a, b| {
                    a.separation
                        .total_cmp(&b.separation)
                        .then(a.shape.raw().cmp(&b.shape.raw()))
                        .then(a.subshape.cmp(&b.subshape))
                        .then(a.feature.cmp(&b.feature))
                });
                Ok(())
            }
            /// Collect touching or penetrating handles in canonical order.
            pub fn overlap_shape(
                &self,
                a: &Shape2d,
                tf: $transform,
                filter: QueryFilter2d,
                out: &mut Vec<ShapeId>,
            ) -> Res<()> {
                let frame = self.frame(tf.p);
                let ta = start(a, tf.q)?;
                out.clear();
                frame.visit(Some(a.compute_aabb(ta)), filter, |id, s, tb| {
                    if aligned_overlap(a, ta, &s.shape, tb).unwrap_or_else(|| {
                        overlap_shape_2d(a, ta, &s.shape, tb, frame.world.config.simd_mode)
                    }) {
                        out.push(id)
                    }
                })?;
                out.sort_unstable_by_key(|id| id.raw());
                Ok(())
            }
            /// Nearest boundary across all matching shapes using bounded best-first BVH pruning.
            pub fn project_point(
                &self,
                p: $point,
                filter: QueryFilter2d,
            ) -> Res<Option<WorldPointProjection2d<$point>>> {
                self.project_point_within(p, f32::INFINITY, filter)
            }
            /// Nearest boundary within `max_distance` (`>= 0.0`, or `f32::INFINITY` for unbounded).
            pub fn project_point_within(
                &self,
                p: $point,
                max_distance: f32,
                filter: QueryFilter2d,
            ) -> Res<Option<WorldPointProjection2d<$point>>> {
                let frame = self.frame(p);
                frame.validate_origin()?;
                if filter.body_types & !7 != 0 || max_distance.is_nan() || max_distance < 0.0 {
                    return Err(PhysicsError::InvalidParameter);
                }
                let w = frame.world;
                let unrestricted = !frame.dirty()
                    && filter.body_types == 7
                    && filter.sensor_mode == SensorMode::Include
                    && filter.exclude_body.is_none()
                    && filter.exclude_shape.is_none()
                    && filter.excluded_bodies == [None; 4];
                let rel_pad = if frame.positions.is_some() {
                    8.0 * f64::from(f32::EPSILON)
                } else {
                    0.0
                };
                let query_local = DVec2::new(f64::from(frame.local.x), f64::from(frame.local.y));
                let mut best: Option<WorldPointProjection2d<$point>> = None;
                let mut best_d2 = if max_distance.is_finite() {
                    let md = f64::from(max_distance);
                    md * md
                } else {
                    f64::INFINITY
                };
                let mut project = |index: u32| {
                    let s = &w.shapes[index as usize];
                    if !unrestricted && !filter.accepts(w, index, s) {
                        return None;
                    }
                    let generation = w.shape_ids.generation_of(index)?;
                    let id = ShapeId::from_raw(index, generation);
                    let bi = s.body_id.index as usize;
                    let tf = compose_transform_2d(
                        Transform2 {
                            p: frame.position(bi),
                            q: w.bodies[bi].transform.q,
                        },
                        s.local_transform,
                    );
                    let h = project_point_2d(&s.shape, tf, Vec2::ZERO, w.config.simd_mode);
                    if h.distance.is_finite()
                        && h.distance <= max_distance
                        && best.is_none_or(|old| {
                            h.distance
                                .total_cmp(&old.distance)
                                .then(id.raw().cmp(&old.shape.raw()))
                                .is_lt()
                        })
                    {
                        best = Some(WorldPointProjection2d {
                            body: s.body_id,
                            shape: id,
                            subshape: h.subshape,
                            material: s.material,
                            point: p.shifted(h.point),
                            normal: h.normal,
                            inside: h.inside,
                            distance: h.distance,
                        });
                        let d = f64::from(h.distance);
                        return Some(d * d);
                    }
                    None
                };
                if frame.dirty() {
                    for index in frame.live_indices() {
                        project(index);
                    }
                } else {
                    for tree in [&w.static_bvh, &w.sleeping_bvh, &w.awake_bvh] {
                        best_d2 = tree.project_point_best_first(
                            query_local,
                            rel_pad,
                            best_d2,
                            filter.collision,
                            |leaf, _| project(leaf.leaf_id),
                        );
                    }
                }
                Ok(best)
            }
        }
    };
}
queries!(World2d, Vec2, Transform2);
#[cfg(feature = "f64-world")]
queries!(World2dF64, DVec2, WorldTransform2F64);
