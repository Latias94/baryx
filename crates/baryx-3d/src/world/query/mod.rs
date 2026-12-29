use super::*;
pub(super) mod streaming;
pub use streaming::*;
mod shape_queries;
pub use shape_queries::*;
mod chunks;
pub use chunks::*;
mod raycast;
pub(super) use raycast::*;
mod snapshot;
pub use snapshot::*;
mod api;
mod targets;
pub use targets::ResolvedQueryTarget3d;
/// Selects which shapes a ray, sweep or overlap can hit.
///
/// Start with [Self::ALL] and narrow it by layer, body type, handle or [SensorMode].
/// All conditions must match. For example, a probe can ignore its owner and
/// see only solid shapes. The filter is `Copy` and borrows its exclusion slice.
///
/// ```rust
/// use baryx_3d::{BodyDesc3d, PhysicsError, QueryFilter3d, Ray3d, SensorMode,
///                Shape3d, ShapeDesc3d, Sphere3d, Vec3, World3d};
/// # fn main() -> Result<(), PhysicsError> {
/// let mut world = World3d::new();
/// let owner = world.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))?;
/// let ball = Shape3d::Sphere(Sphere3d::try_new(0.5)?);
/// world.attach_shape(owner, ShapeDesc3d::new(ball))?;
/// world.sync_queries()?;
/// let ray = Ray3d { origin: Vec3::ZERO, dir: Vec3::X, max_t: 5.0 };
/// assert!(world.cast_ray(ray, QueryFilter3d::ALL)?.unwrap().started_inside);
///
/// let filter = QueryFilter3d {
///     exclude_body: Some(owner),
///     sensor_mode: SensorMode::Exclude,
///     ..QueryFilter3d::ALL
/// };
/// assert!(world.cast_ray(ray, filter)?.is_none());
/// # Ok(()) }
/// ```
///
/// # Errors
///
/// Queries reject unknown `body_types` bits with
/// [PhysicsError::InvalidParameter]. Each valid bit is `1 << (body_type as u8)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryFilter3d<'a> {
    /// Bilateral layer masks.
    pub collision: CollisionFilter,
    /// Ignore an entire compound.
    pub exclude_body: Option<BodyId>,
    /// Additional whole-body exclusions.
    pub excluded_bodies: &'a [BodyId],
    /// Exclude only this shape generation.
    pub exclude_shape: Option<ShapeId>,
    /// Trigger selection.
    pub sensor_mode: SensorMode,
    /// Static, kinematic and dynamic bits, respectively.
    pub body_types: u8,
    /// Back-face policy for oriented surface raycasts and shape queries.
    pub back_face_mode: BackFaceMode,
    /// When true, rays starting inside a convex solid hit at `t = 0`.
    /// When false, rays pass through the interior and hit the exit surface.
    pub treat_convex_as_solid: bool,
}
impl<'a> QueryFilter3d<'a> {
    /// Borrow any number of body handles without copying them. Keep the separate single exclusion.
    pub const fn exclude_bodies(mut self, ids: &'a [BodyId]) -> Self {
        self.excluded_bodies = ids;
        self
    }
    /// Accept all objects.
    pub const ALL: QueryFilter3d<'static> = QueryFilter3d {
        collision: CollisionFilter::ALL,
        exclude_body: None,
        excluded_bodies: &[],
        exclude_shape: None,
        sensor_mode: SensorMode::Include,
        body_types: 7,
        back_face_mode: BackFaceMode::CollideWithBackFaces,
        treat_convex_as_solid: true,
    };
    pub(super) fn validated(self) -> Res<Self> {
        check(self.body_types & !Self::ALL.body_types == 0)?;
        Ok(self)
    }
    fn unrestricted(self) -> bool {
        self.exclude_body.is_none()
            && self.excluded_bodies.is_empty()
            && self.exclude_shape.is_none()
            && self.sensor_mode == SensorMode::Include
            && self.body_types == Self::ALL.body_types
            && self.collision == CollisionFilter::ALL
    }
    fn accepts_candidate(self, sh: &ShapeSlot3d, s: BodySlot, published_all: bool) -> bool {
        if published_all {
            s.set_index != SET_DISABLED
        } else {
            self.accepts(sh, s)
        }
    }
    fn accepts(self, sh: &ShapeSlot3d, s: BodySlot) -> bool {
        s.set_index != SET_DISABLED
            && self.exclude_body != Some(sh.owner)
            && self.body_types & (1 << s.body_type() as u8) != 0
            && !self.excluded_bodies.contains(&sh.owner)
            && self.exclude_shape != Some(sh.id)
            && self.sensor_mode.accepts(sh.data().is_sensor)
            && self.collision.matches(sh.data().filter)
    }
}
impl Default for QueryFilter3d<'static> {
    fn default() -> Self {
        Self::ALL
    }
}
impl From<CollisionFilter> for QueryFilter3d<'static> {
    fn from(collision: CollisionFilter) -> Self {
        Self {
            collision,
            ..Self::ALL
        }
    }
}
/// Refined nearest intersection.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct WorldRayHit3d<P = Vec3> {
    /// Global ray parameter, including the chunk entry offset.
    pub t: f64,
    /// World-space witness.
    pub point: P,
    /// True for an origin contained in the solid, including its boundary.
    pub started_inside: bool,
    /// True when the ray struck the reverse side of an oriented surface or exited a convex solid.
    pub back_face: bool,
    /// Surface normal. An inside hit has no unique surface normal and may use a fallback direction.
    pub normal: Vec3,
    /// Owner handle.
    pub body_id: BodyId,
    /// Instance handle.
    pub shape_id: ShapeId,
    /// Triangle or original chunk leaf identifier.
    pub subshape_id: u32,
    /// Effective material at the hit.
    pub material: u16,
    /// Instance metadata.
    pub user_data: u64,
}
/// Early-out control returned by raycast callbacks during BVH traversal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CastControl3d {
    /// Keep the current search limit and continue visiting candidates.
    Continue,
    /// Tighten the ray search limit to `t` (monotonically clamped to `[0.0, current_limit]`).
    Clip(f64),
    /// Stop traversal immediately.
    Stop,
}
/// Query publication point.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum QueryEpoch3d {
    /// Completed tick.
    Committed,
    /// Explicitly published mutation batch.
    Synced,
}
/// A read guard. The world cannot change topology while it is borrowed.
pub struct QueryView3d<'a, P: WorldPos3 = Vec3> {
    world: &'a World3dCore<P>,
    /// Monotonic publication number.
    pub epoch: u64,
    /// Publication point.
    pub kind: QueryEpoch3d,
}
impl<P: WorldPos3> ::core::ops::Deref for QueryView3d<'_, P> {
    type Target = World3dCore<P>;
    fn deref(&self) -> &Self::Target {
        self.world
    }
}
impl<P: WorldPos3> World3dCore<P> {
    /// Explicit same-tick spatial publication.
    pub fn sync_queries(&mut self) -> Res<QueryView3d<'_, P>> {
        self.publish()?;
        self.publish_static_query(self.epoch);
        #[cfg(feature = "articulation")]
        self.s.trees.prepare_ab_caches()?;
        if self.broad.keys.len() > self.broad.table.len() {
            self.broad.compact_keys();
        }
        self.epoch_kind = QueryEpoch3d::Synced;
        self.query_view()
    }
    /// Borrow a coherent publication. Pending writes require sync_queries first.
    pub fn query_view(&self) -> Res<QueryView3d<'_, P>> {
        if self.dirty {
            return Err(BAD);
        }
        Ok(QueryView3d {
            world: self,
            epoch: self.epoch,
            kind: self.epoch_kind,
        })
    }
}
impl<P: WorldPos3> QueryContext3d<'_, P> {
    pub(super) fn visit(
        &self,
        a: Aabb3,
        f: QueryFilter3d<'_>,
        chunks: bool,
        mut cb: impl FnMut(&ShapeSlot3d, &BodySim3d<P>),
    ) {
        let mode = self.s.config.simd_mode;
        let published_all = !self.dirty && f.unrestricted();
        let mut refine = |sh: &ShapeSlot3d, s: BodySlot, published: bool| {
            if f.accepts_candidate(sh, s, published && published_all) {
                cb(sh, self.s.sim(s));
            }
        };
        if self.dirty {
            for i in self.pending_ids() {
                let sh = self.s.by_index(i);
                if sh.proxy_owner != ProxyOwner::Disabled
                    && self.s.bounds(sh).intersects(a)
                    && let Ok(slot) = self.s.slot(sh.owner)
                {
                    refine(sh, slot, false);
                }
            }
        }
        {
            for tree in self.trees(f) {
                tree.query_aabb_with(a, f.collision, mode, |i| {
                    let Some(sh) = self.committed_shape(i) else {
                        return;
                    };
                    // Committed rigid proxies belong to live shape and body slots.
                    if let Some(&slot) = self.s.slots.get(sh.owner.index as usize) {
                        refine(sh, slot, true);
                    }
                });
            }
        }
        for &id in self.planes(f) {
            let sh = self.s.by_index(id.index);
            if let Ok(slot) = self.s.slot(sh.owner) {
                refine(sh, slot, false)
            }
        }
        if chunks && f.body_types & 1 != 0 {
            self.s.chunks.visit(a, f.collision, mode, |i| {
                let sh = self.s.by_index(i);
                if let Ok(slot) = self.s.slot(sh.owner) {
                    refine(sh, slot, false);
                }
            });
        }
    }
    /// Replace the output with exact shape AABB overlaps in handle order.
    pub fn query_aabb<'a>(
        &self,
        a: Aabb3,
        f: impl Into<QueryFilter3d<'a>>,
        out: &mut Vec<ShapeId>,
    ) -> Res {
        self.collect_query_aabb(a, f, out, |_, id| id)?;
        out.sort_unstable();
        Ok(())
    }
    pub(in crate::world) fn collect_query_aabb<'a, T>(
        &self,
        a: Aabb3,
        f: impl Into<QueryFilter3d<'a>>,
        out: &mut Vec<T>,
        map: impl Fn(BodyId, ShapeId) -> T,
    ) -> Res {
        finite(a.min.is_finite() && a.max.is_finite())?;
        check(a.intersects(a))?;
        let f = f.into().validated()?;

        out.clear();
        self.visit(a, f, true, |sh, b| {
            let d = sh.data();
            let overlaps = match d.shape.baked() {
                Shape3d::HalfSpace(_) => planes::intersects(b, d, a, 0.),
                _ => b
                    .position
                    .conservative_world_aabb(d.shape.compute_aabb(pose(
                        b,
                        b.position.to_dvec3(),
                        d,
                    )))
                    .intersects(a),
            };
            if overlaps {
                out.push(map(b.id, sh.id));
            }
        });

        Ok(())
    }
    /// Replace output with instances containing a point.
    pub fn overlap_point<'a>(
        &self,
        p: P,
        f: impl Into<QueryFilter3d<'a>>,
        out: &mut Vec<ShapeId>,
    ) -> Res {
        self.collect_overlap_point(p, f, out, |_, id| id)?;
        out.sort_unstable();
        Ok(())
    }
    pub(in crate::world) fn collect_overlap_point<'a, T>(
        &self,
        p: P,
        f: impl Into<QueryFilter3d<'a>>,
        out: &mut Vec<T>,
        map: impl Fn(BodyId, ShapeId) -> T,
    ) -> Res {
        finite(valid_pos(p))?;
        let f = f.into().validated()?;

        out.clear();
        self.visit(
            p.conservative_world_aabb(Aabb3::new(Vec3::ZERO, Vec3::ZERO)),
            f,
            true,
            |sh, b| {
                let d = sh.data();
                let plane = planes::relative(b, d, p.to_dvec3());
                let (shape, tf) = relative_shape(b, p, d, plane.as_ref());
                if geom::point_in_shape_3d(shape, tf, Vec3::ZERO) {
                    out.push(map(b.id, sh.id));
                }
            },
        );

        Ok(())
    }
}
