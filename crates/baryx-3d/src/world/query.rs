use super::*;
pub(super) mod streaming;
pub use streaming::*;
mod shape_queries;
pub use shape_queries::*;
/// Generational handle to a mounted static BLAS.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Ord, PartialOrd)]
pub struct StaticChunkId(pub(super) u32, pub(super) u32);
#[derive(Clone)]
pub(super) struct Chunk {
    pub stream: Option<(u64, u64, Arc<StaticChunkBlob3d>)>,
    pub id: StaticChunkId,
    pub body: BodyId,
    pub blas: StaticChunkBvh4_3d,
    pub leaves: Vec<(u32, ShapeId)>,
}
impl Chunk {
    fn shape(&self, i: u32) -> Option<ShapeId> {
        self.leaves
            .binary_search_by_key(&i, |x| x.0)
            .ok()
            .map(|k| self.leaves[k].1)
    }
}
#[derive(Clone, Default)]
pub(super) struct Chunks {
    pub revision: u64,
    pub ids: IdPool,
    pub entries: Vec<Chunk>,
    pub(super) tree: Bvh4Tree3d,
}
// The stored BLAS has no speculative padding. Account for the other
// half of the margin before either level of traversal can reject a leaf.
pub(super) fn chunk_search(area: Aabb3, distance: f32) -> Aabb3 {
    let pad = Vec3::splat(distance * 0.5);
    let lo = area.min - pad;
    let hi = area.max + pad;
    Aabb3::new(
        Vec3::new(lo.x.next_down(), lo.y.next_down(), lo.z.next_down()),
        Vec3::new(hi.x.next_up(), hi.y.next_up(), hi.z.next_up()),
    )
}
impl Chunks {
    pub(in crate::world) fn capacity_bytes(&self) -> usize {
        self.entries.capacity() * ::core::mem::size_of::<Chunk>()
            + self
                .entries
                .iter()
                .map(|c| c.leaves.capacity() * ::core::mem::size_of::<(u32, ShapeId)>())
                .sum::<usize>()
            + ::core::mem::size_of_val(self.tree.nodes())
            + ::core::mem::size_of_val(self.tree.leaves())
    }
    pub(super) fn rebuild(&mut self) {
        self.revision = self.revision.wrapping_add(1);
        self.rebuild_index();
    }
    pub(super) fn rebuild_index(&mut self) {
        self.tree = Bvh4Tree3d::build_sah(
            self.entries
                .iter()
                .enumerate()
                .map(|(i, c)| Bvh4Leaf3d {
                    bounds: c.blas.world_bounds_f32(),
                    leaf_id: i as u32,
                    tie_key: c.id.0 as u64,
                    filter: CollisionFilter::ALL,
                })
                .collect(),
        );
    }
    pub fn visit(
        &self,
        area: Aabb3,
        f: CollisionFilter,
        mode: SimdMode,
        mut visit: impl FnMut(u32),
    ) {
        self.tree.query_aabb_with(area, f, mode, |i| {
            let c = &self.entries[i as usize];
            let o = c.blas.origin;
            let local = Aabb3::from_f64_offset(area, DVec3::new(-o.x, -o.y, -o.z));
            c.blas.tree.query_aabb_with(local, f, mode, |k| {
                if let Some(id) = c.shape(k) {
                    visit(id.index)
                }
            });
        });
    }
}
/// Selects which shapes a ray, sweep or overlap can hit.
///
/// Start with [Self::ALL] and narrow it by layer, body type, handle or [SensorMode].
/// All conditions must match. For example, a probe can ignore its owner and
/// see only solid shapes. The filter is `Copy` and stores all exclusions inline.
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
/// [Self::exclude_bodies] returns [PhysicsError::CapacityExceeded] for more
/// than four additional bodies. Queries reject unknown `body_types` bits with
/// [PhysicsError::InvalidParameter]. Each valid bit is `1 << (body_type as u8)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryFilter3d {
    /// Bilateral layer masks.
    pub collision: CollisionFilter,
    /// Ignore an entire compound.
    pub exclude_body: Option<BodyId>,
    /// Additional whole-body exclusions.
    pub excluded_bodies: [Option<BodyId>; 4],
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
impl QueryFilter3d {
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
    /// Accept all objects.
    pub const ALL: Self = Self {
        collision: CollisionFilter::ALL,
        exclude_body: None,
        excluded_bodies: [None; 4],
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
    fn accepts(self, sh: &ShapeSlot3d, s: BodySlot) -> bool {
        s.set_index != SET_DISABLED
            && self.exclude_body != Some(sh.owner)
            && self.body_types & (1 << s.body_type() as u8) != 0
            && !self.excluded_bodies.contains(&Some(sh.owner))
            && self.exclude_shape != Some(sh.id)
            && self.sensor_mode.accepts(sh.data().is_sensor)
            && self.collision.matches(sh.data().filter)
    }
}
impl Default for QueryFilter3d {
    fn default() -> Self {
        Self::ALL
    }
}
impl From<CollisionFilter> for QueryFilter3d {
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
impl<P: WorldPos3> QueryView3d<'_, P> {
    /// Constant-time lookup of the rigid owner or articulation callback body.
    pub fn shape_owner(&self, id: ShapeId) -> Option<BodyId> {
        #[cfg(feature = "articulation")]
        if id.generation & 1 == 0 {
            return self.world.s.trees.collider_body(id);
        }
        Some(self.world.s.shape(id).ok()?.owner)
    }
}
impl<P: WorldPos3> ::core::ops::Deref for QueryView3d<'_, P> {
    type Target = World3dCore<P>;
    fn deref(&self) -> &Self::Target {
        self.world
    }
}
fn end(o: DVec3, d: Vec3, t: f64) -> DVec3 {
    DVec3::new(
        o.x + d.x as f64 * t,
        o.y + d.y as f64 * t,
        o.z + d.z as f64 * t,
    )
}
impl<P: WorldPos3> World3dCore<P> {
    /// Static scene revision of the current branch.
    pub fn static_revision(&self) -> u64 {
        self.s.chunks.revision
    }
    fn normalize_chunk(blas: &mut StaticChunkBvh4_3d) -> Res<P> {
        let position = P::from_dvec3(blas.origin);
        finite(valid_pos(position))?;
        blas.origin = position.to_dvec3();
        Ok(position)
    }
    /// Mount solid axis-aligned slab leaves. Leaf IDs must be unique within the chunk.
    pub fn mount_static_chunk(&mut self, mut blas: StaticChunkBvh4_3d) -> Res<StaticChunkId> {
        let position = Self::normalize_chunk(&mut blas)?;
        check(blas.is_static_blas() && blas.tree.leaf_count() > 0)?;
        self.broad.wakes.clear();
        let mut leaves = Vec::new();
        for l in blas.tree.leaves() {
            Box3d::try_new((l.bounds.max - l.bounds.min) * 0.5)?;
            finite(l.bounds.center().is_finite())?;
            let area = Aabb3::from_f64_offset(l.bounds, blas.origin);
            finite(area.min.is_finite() && area.max.is_finite())?;
            self.collect_aabb(area, l.filter);
            leaves.push((l.leaf_id, ShapeId::NULL));
        }
        self.preflight_wakes()?;
        leaves.sort_unstable();
        if leaves.windows(2).any(|a| a[0].0 == a[1].0) {
            return Err(PhysicsError::DuplicateOrderKey);
        }
        if self
            .limits
            .is_some_and(|v| self.s.ids.shape.live_count() + leaves.len() > v.1)
        {
            return Err(PhysicsError::CapacityExceeded);
        }
        if self.limits.is_some() {
            for i in next_indices(&self.s.ids.shape).take(leaves.len()) {
                pooled(&mut self.s.shapes, i, &mut self.pools.cow.shape, true)?;
            }
        }
        let body = self.create_body(BodyDesc3d::static_at(position))?;
        for l in blas.tree.leaves() {
            let mut d = ShapeDesc3d::new(Shape3d::Box(Box3d {
                half_extents: (l.bounds.max - l.bounds.min) * 0.5,
            }));
            d.local_transform.p = l.bounds.center();
            d.filter = l.filter;
            d.user_data = l.tie_key;
            let id = self.attach_instance(body, d, false)?;
            let k = leaves
                .binary_search_by_key(&l.leaf_id, |v| v.0)
                .map_err(|_| BAD)?;
            leaves[k].1 = id;
        }
        self.commit_wakes()?;
        let slot = self.slot_mut(body.index)?;
        slot.set_flags(slot.flags() | MOUNTED);
        let c = Arc::make_mut(&mut self.s.chunks);
        let (i, g) = c.ids.try_alloc()?;
        let id = StaticChunkId(i, g);
        self.broad.chunk_dirty_bounds.push(blas.world_bounds_f32());
        c.entries.push(Chunk {
            stream: None,
            id,
            body,
            blas,
            leaves,
        });
        c.rebuild();
        self.dirty = true;
        Ok(id)
    }
    /// Remove a complete chunk at the next publication boundary.
    pub fn unmount_static_chunk(&mut self, id: StaticChunkId) -> Res {
        if self
            .s
            .chunks
            .entries
            .iter()
            .any(|c| c.id == id && c.stream.is_some())
        {
            self.shape_transaction(|w| {
                w.remove_chunk(id)?;
                Arc::make_mut(&mut w.s.chunks).rebuild();
                w.refresh_halos()
            })
        } else {
            self.remove_chunk(id)?;
            Arc::make_mut(&mut self.s.chunks).rebuild();
            Ok(())
        }
    }
    fn remove_chunk(&mut self, id: StaticChunkId) -> Res {
        let k = self
            .s
            .chunks
            .entries
            .iter()
            .position(|v| v.id == id)
            .ok_or(BAD)?;
        let bounds = self.s.chunks.entries[k].blas.world_bounds_f32();
        let body = self.s.chunks.entries[k].body;
        self.teardown(body)?;
        self.broad.chunk_dirty_bounds.push(bounds);
        let c = Arc::make_mut(&mut self.s.chunks);
        c.entries.remove(k);
        c.ids.free(id.0, id.1);
        self.dirty = true;
        Ok(())
    }
    /// Explicit same-tick spatial publication.
    pub fn sync_queries(&mut self) -> Res<QueryView3d<'_, P>> {
        self.publish()?;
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
    pub(super) fn visit(
        &self,
        a: Aabb3,
        f: QueryFilter3d,
        chunks: bool,
        mut cb: impl FnMut(&ShapeSlot3d, &BodySim3d<P>),
    ) {
        let mode = self.s.config.simd_mode;
        let mut refine = |sh: &ShapeSlot3d, s| {
            if f.accepts(sh, s) {
                cb(sh, self.s.sim(s));
            }
        };
        if self.dirty {
            for i in 0..self.s.ids.shape.high_water_mark() {
                let sh = self.s.by_index(i as u32);
                if self.proxies_by_shape[i].is_some()
                    && self.s.bounds(sh).intersects(a)
                    && let Ok(slot) = self.s.slot(sh.owner)
                {
                    refine(sh, slot);
                }
            }
        } else {
            for tree in [self.awake.committed(), self.inactive.committed()] {
                tree.query_aabb_with(a, f.collision, mode, |i| {
                    let sh = self.s.by_index(i);
                    // Committed rigid proxies belong to live shape and body slots.
                    if let Some(&slot) = self.s.slots.get(sh.owner.index as usize) {
                        refine(sh, slot);
                    }
                });
            }
        }
        for &id in &self.s.ids.planes {
            let sh = self.s.by_index(id.index);
            if let Ok(slot) = self.s.slot(sh.owner) {
                refine(sh, slot)
            }
        }
        if chunks {
            self.s.chunks.visit(a, f.collision, mode, |i| {
                let sh = self.s.by_index(i);
                if let Ok(slot) = self.s.slot(sh.owner) {
                    refine(sh, slot);
                }
            });
        }
    }
    /// Replace the output with exact shape AABB overlaps in handle order.
    pub fn query_aabb(&self, a: Aabb3, f: impl Into<QueryFilter3d>, out: &mut Vec<ShapeId>) -> Res {
        self.collect_query_aabb(a, f, out, |_, id| id)?;
        out.sort_unstable();
        Ok(())
    }
    pub(in crate::world) fn collect_query_aabb<T>(
        &self,
        a: Aabb3,
        f: impl Into<QueryFilter3d>,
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
                    .conservative_world_aabb(d.shape.compute_aabb(pose(b, b.position, d)))
                    .intersects(a),
            };
            if overlaps {
                out.push(map(b.id, sh.id));
            }
        });

        Ok(())
    }
    /// Replace output with instances containing a point.
    pub fn overlap_point(&self, p: P, f: impl Into<QueryFilter3d>, out: &mut Vec<ShapeId>) -> Res {
        self.collect_overlap_point(p, f, out, |_, id| id)?;
        out.sort_unstable();
        Ok(())
    }
    pub(in crate::world) fn collect_overlap_point<T>(
        &self,
        p: P,
        f: impl Into<QueryFilter3d>,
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
    /// Cast a single-precision world ray.
    pub fn cast_ray(
        &self,
        ray: Ray3d,
        f: impl Into<QueryFilter3d>,
    ) -> Res<Option<WorldRayHit3d<P>>> {
        self.cast_ray_f64(ray.origin.to_dvec3(), ray.dir, ray.max_t as f64, f)
    }
    /// Cast a global ray, clipping at each chunk in double precision.
    pub fn cast_ray_f64(
        &self,
        o: DVec3,
        dir: Vec3,
        max_t: f64,
        f: impl Into<QueryFilter3d>,
    ) -> Res<Option<WorldRayHit3d<P>>> {
        let mut best: Option<WorldRayHit3d<P>> = None;
        self.cast_ray_impl::<true>(o, dir, max_t, f.into(), |hit| {
            if best.as_ref().is_none_or(|b| {
                (hit.t, hit.shape_id, hit.subshape_id) < (b.t, b.shape_id, b.subshape_id)
            }) {
                best = Some(*hit);
            }
            CastControl3d::Clip(hit.t)
        })?;
        Ok(best)
    }
    /// Reject individual ray hits, including primitives of the same instance.
    pub fn cast_ray_with_collector(
        &self,
        ray: Ray3d,
        f: impl Into<QueryFilter3d>,
        accept: impl FnMut(&WorldRayHit3d<P>) -> bool,
    ) -> Res<Option<WorldRayHit3d<P>>> {
        self.cast_ray_f64_with_collector(
            ray.origin.to_dvec3(),
            ray.dir,
            ray.max_t as f64,
            f,
            accept,
        )
    }
    /// Visit global ray intersections before selecting the nearest accepted hit.
    pub fn cast_ray_f64_with_collector(
        &self,
        o: DVec3,
        dir: Vec3,
        max_t: f64,
        f: impl Into<QueryFilter3d>,
        mut accept: impl FnMut(&WorldRayHit3d<P>) -> bool,
    ) -> Res<Option<WorldRayHit3d<P>>> {
        let mut best: Option<WorldRayHit3d<P>> = None;
        self.cast_ray_impl::<false>(o, dir, max_t, f.into(), |hit| {
            if accept(hit)
                && best.as_ref().is_none_or(|b| {
                    (hit.t, hit.shape_id, hit.subshape_id) < (b.t, b.shape_id, b.subshape_id)
                })
            {
                best = Some(*hit);
            }
            CastControl3d::Continue
        })?;
        Ok(best)
    }
    /// Cast a single-precision ray with explicit BVH pruning and early-out control.
    pub fn cast_ray_with_control(
        &self,
        ray: Ray3d,
        f: impl Into<QueryFilter3d>,
        on_hit: impl FnMut(&WorldRayHit3d<P>) -> CastControl3d,
    ) -> Res {
        self.cast_ray_f64_with_control(ray.origin.to_dvec3(), ray.dir, ray.max_t as f64, f, on_hit)
    }
    /// Cast a global `f64` ray with explicit BVH pruning (`Clip`) and AnyHit (`Stop`) control.
    pub fn cast_ray_f64_with_control(
        &self,
        o: DVec3,
        dir: Vec3,
        max_t: f64,
        f: impl Into<QueryFilter3d>,
        on_hit: impl FnMut(&WorldRayHit3d<P>) -> CastControl3d,
    ) -> Res {
        self.cast_ray_impl::<false>(o, dir, max_t, f.into(), on_hit)
    }
    fn cast_ray_impl<const CLOSEST: bool>(
        &self,
        o: DVec3,
        dir: Vec3,
        max_t: f64,
        f: QueryFilter3d,
        mut on_hit: impl FnMut(&WorldRayHit3d<P>) -> CastControl3d,
    ) -> Res {
        finite(o.is_finite() && dir.is_finite() && max_t.is_finite())?;
        check(dir != Vec3::ZERO && max_t >= 0.0 && max_t <= f32::MAX as f64)?;
        let end_p = end(o, dir, max_t);
        finite(
            end_p.is_finite() && valid_pos(P::from_dvec3(o)) && valid_pos(P::from_dvec3(end_p)),
        )?;
        let f = f.validated()?;
        let mode = self.s.config.simd_mode;
        let ray_opts = RayCastOptions3d {
            back_face_mode: f.back_face_mode,
            treat_convex_as_solid: f.treat_convex_as_solid,
        };
        let fallback_normal = -dir_unit(dir);
        let mut limit_f64 = max_t;
        let mut stopped = false;

        let emit = |on_hit: &mut dyn FnMut(&WorldRayHit3d<P>) -> CastControl3d,
                    sh: &ShapeSlot3d,
                    t: f64,
                    normal: Vec3,
                    subshape_id: u32,
                    back_face: bool,
                    started_inside: bool,
                    limit: &mut f64,
                    stop: &mut bool| {
            if *stop || t > *limit {
                return;
            }
            let hit = WorldRayHit3d {
                t,
                point: P::from_dvec3(end(o, dir, t)),
                started_inside,
                back_face,
                normal,
                shape_id: sh.id,
                body_id: sh.owner,
                subshape_id,
                material: subshape_material(sh.data(), subshape_id),
                user_data: sh.data().user_data,
            };
            match on_hit(&hit) {
                CastControl3d::Continue => {}
                CastControl3d::Clip(next) => {
                    if next.is_finite() && next < *limit {
                        *limit = max_f64(0.0, next);
                    }
                }
                CastControl3d::Stop => {
                    *stop = true;
                }
            }
        };

        let refine = |on_hit: &mut dyn FnMut(&WorldRayHit3d<P>) -> CastControl3d,
                      sh: &ShapeSlot3d,
                      b: &BodySim3d<P>,
                      proxy: bool,
                      limit: &mut f64,
                      stop: &mut bool| {
            if *stop {
                return;
            }
            let d = sh.data();
            if let Shape3d::HalfSpace(h) = *d.shape.baked() {
                let n = (b.rotation * d.local_transform.q)
                    .rotate(h.normal)
                    .normalize_or_zero();
                let gap = (o - instance(b, d)).dot(n.to_dvec3()) - h.offset as f64;
                let speed = dir.to_dvec3().dot(n.to_dvec3());
                if gap <= 0.0 {
                    if f.treat_convex_as_solid {
                        emit(
                            on_hit,
                            sh,
                            0.0,
                            fallback_normal,
                            0,
                            false,
                            true,
                            limit,
                            stop,
                        );
                    } else if speed > 0.0 {
                        let t = -gap / speed;
                        if t <= *limit {
                            emit(on_hit, sh, t, n, 0, true, false, limit, stop);
                        }
                    }
                } else if speed < 0.0 {
                    let t = -gap / speed;
                    if t <= *limit {
                        emit(on_hit, sh, t, n, 0, false, false, limit, stop);
                    }
                }
                return;
            }
            if !proxy
                && self.proxies_by_shape[sh.id.index as usize].is_none()
                && !d.shape.is_concave()
            {
                return;
            }
            let origin = instance(b, d);
            let tf = Transform3 {
                p: Vec3::ZERO,
                q: b.rotation * d.local_transform.q,
            };
            if d.shape.is_concave() {
                let local = DVec3::new(o.x - origin.x, o.y - origin.y, o.z - origin.z);
                if CLOSEST && let Shape3d::TriMesh(mesh) = d.shape.baked() {
                    if let Some((t, n, i, back)) = mesh.closest_ray_f64_with_mode(
                        tf,
                        local,
                        dir,
                        *limit,
                        f.back_face_mode,
                        mode,
                    ) {
                        emit(on_hit, sh, t, n, i, back, false, limit, stop);
                    }
                    return;
                }
                geom::visit_surface_ray_3d_with_mode(
                    &d.shape,
                    tf,
                    local,
                    dir,
                    *limit,
                    f.back_face_mode,
                    |t, n, i, back| {
                        emit(on_hit, sh, t, n, i, back, false, limit, stop);
                    },
                );
                return;
            }
            if matches!(d.shape.baked(), Shape3d::Sphere(_) | Shape3d::Capsule(_)) {
                if let Some((t, n, inside)) = round_ray(
                    d.shape.baked(),
                    tf.q,
                    o - origin,
                    dir,
                    f.treat_convex_as_solid,
                ) {
                    emit(
                        on_hit,
                        sh,
                        t,
                        n,
                        0,
                        inside && !f.treat_convex_as_solid,
                        inside && f.treat_convex_as_solid,
                        limit,
                        stop,
                    );
                }
                return;
            }
            if let Shape3d::Box(cube) = d.shape.baked()
                && tf.q == Quat::IDENTITY
            {
                if let Some((enter, enter_n, exit, exit_n, inside)) = slab_interval(
                    o,
                    dir,
                    *limit,
                    origin,
                    Aabb3::new(-cube.half_extents, cube.half_extents),
                ) {
                    if inside {
                        if f.treat_convex_as_solid {
                            let n = if enter_n == Vec3::ZERO {
                                fallback_normal
                            } else {
                                enter_n
                            };
                            emit(on_hit, sh, 0.0, n, 0, false, true, limit, stop);
                        } else if exit <= *limit {
                            emit(on_hit, sh, exit, exit_n, 0, true, false, limit, stop);
                        }
                    } else {
                        let n = if enter_n == Vec3::ZERO {
                            fallback_normal
                        } else {
                            enter_n
                        };
                        emit(on_hit, sh, enter, n, 0, false, false, limit, stop);
                    }
                }
                return;
            }
            let bounds = d.shape.compute_aabb(tf);
            let Some((entry, _, _, _, inside)) = slab_interval(o, dir, *limit, origin, bounds)
            else {
                return;
            };
            // Back off by a few local ulps to keep the ray outside convex solids.
            let span = (bounds.max - bounds.min).abs();
            let radius = max_f32(span.x, max_f32(span.y, span.z));
            let speed = max_f32(abs_f32(dir.x), max_f32(abs_f32(dir.y), abs_f32(dir.z)));
            let offset = if inside {
                0.0
            } else {
                max_f64(
                    0.0,
                    entry - f64::from(radius * (16.0 * f32::EPSILON)) / f64::from(speed),
                )
            };
            let cur_limit = *limit;
            let ray = Ray3d {
                origin: end(o, dir, offset).sub_to_f32(origin),
                dir,
                max_t: min_f32(((cur_limit - offset) as f32).next_up(), f32::MAX),
            };
            if let Some(hit) =
                geom::raycast_shape_3d_with_options(&d.shape, tf, ray, ray_opts, mode)
            {
                let t = offset + f64::from(hit.t);
                if t <= *limit {
                    let started_inside = inside
                        && f.treat_convex_as_solid
                        && t == 0.0
                        && geom::point_in_shape_3d(&d.shape, tf, ray.origin);
                    emit(
                        on_hit,
                        sh,
                        t,
                        hit.normal,
                        hit.subshape_id,
                        hit.back_face,
                        started_inside,
                        limit,
                        stop,
                    );
                }
            }
        };

        for &id in &self.s.ids.planes {
            if stopped {
                return Ok(());
            }
            let sh = self.s.by_index(id.index);
            if let Ok(slot) = self.s.slot(sh.owner)
                && f.accepts(sh, slot)
            {
                refine(
                    &mut on_hit,
                    sh,
                    self.s.sim(slot),
                    false,
                    &mut limit_f64,
                    &mut stopped,
                );
            }
        }

        if self.dirty {
            for i in 0..self.s.ids.shape.high_water_mark() {
                if stopped {
                    return Ok(());
                }
                let sh = self.s.by_index(i as u32);
                if self.proxies_by_shape[i].is_some()
                    && slab_interval(o, dir, limit_f64, DVec3::ZERO, self.s.bounds(sh)).is_some()
                    && let Ok(slot) = self.s.slot(sh.owner)
                    && f.accepts(sh, slot)
                {
                    refine(
                        &mut on_hit,
                        sh,
                        self.s.sim(slot),
                        true,
                        &mut limit_f64,
                        &mut stopped,
                    );
                }
            }
        } else {
            for tree in [self.awake.committed(), self.inactive.committed()] {
                if stopped {
                    return Ok(());
                }
                visit_bvh4_ray_f64(
                    tree,
                    o,
                    dir,
                    f.collision,
                    mode,
                    &mut limit_f64,
                    &mut stopped,
                    |leaf, _entry_t, limit, stop| {
                        let sh = self.s.by_index(leaf.leaf_id);
                        let Some(&slot) = self.s.slots.get(sh.owner.index as usize) else {
                            return;
                        };
                        if f.accepts(sh, slot) {
                            refine(&mut on_hit, sh, self.s.sim(slot), true, limit, stop);
                        }
                    },
                );
            }
        }

        if !stopped && !self.s.chunks.entries.is_empty() {
            visit_bvh4_ray_f64(
                &self.s.chunks.tree,
                o,
                dir,
                f.collision,
                mode,
                &mut limit_f64,
                &mut stopped,
                |chunk_leaf, _chunk_t, limit, stop| {
                    let c = &self.s.chunks.entries[chunk_leaf.leaf_id as usize];
                    let local_o = DVec3::new(
                        o.x - c.blas.origin.x,
                        o.y - c.blas.origin.y,
                        o.z - c.blas.origin.z,
                    );
                    if c.stream.is_none() {
                        if f.body_types & 1 == 0 || f.exclude_body == Some(c.body) {
                            return;
                        }
                        visit_bvh4_ray_f64(
                            &c.blas.tree,
                            local_o,
                            dir,
                            f.collision,
                            mode,
                            limit,
                            stop,
                            |leaf, _entry_t, limit, stop| {
                                let Some((enter, enter_n, exit, exit_n, inside)) =
                                    slab_interval(local_o, dir, *limit, DVec3::ZERO, leaf.bounds)
                                else {
                                    return;
                                };
                                let Some(id) = c.shape(leaf.leaf_id) else {
                                    return;
                                };
                                let Ok(sh) = self.s.shape(id) else {
                                    return;
                                };
                                let Ok(slot) = self.s.slot(sh.owner) else {
                                    return;
                                };
                                if !f.accepts(sh, slot) {
                                    return;
                                }
                                if inside {
                                    if f.treat_convex_as_solid {
                                        let n = if enter_n == Vec3::ZERO {
                                            fallback_normal
                                        } else {
                                            enter_n
                                        };
                                        emit(
                                            &mut on_hit,
                                            sh,
                                            0.0,
                                            n,
                                            leaf.leaf_id,
                                            false,
                                            true,
                                            limit,
                                            stop,
                                        );
                                    } else if exit <= *limit {
                                        emit(
                                            &mut on_hit,
                                            sh,
                                            exit,
                                            exit_n,
                                            leaf.leaf_id,
                                            true,
                                            false,
                                            limit,
                                            stop,
                                        );
                                    }
                                } else {
                                    let n = if enter_n == Vec3::ZERO {
                                        fallback_normal
                                    } else {
                                        enter_n
                                    };
                                    emit(
                                        &mut on_hit,
                                        sh,
                                        enter,
                                        n,
                                        leaf.leaf_id,
                                        false,
                                        false,
                                        limit,
                                        stop,
                                    );
                                }
                            },
                        );
                    } else {
                        visit_bvh4_ray_f64(
                            &c.blas.tree,
                            local_o,
                            dir,
                            f.collision,
                            mode,
                            limit,
                            stop,
                            |leaf, _entry_t, limit, stop| {
                                let Some(id) = c.shape(leaf.leaf_id) else {
                                    return;
                                };
                                let sh = self.s.by_index(id.index);
                                let Ok(slot) = self.s.slot(sh.owner) else {
                                    return;
                                };
                                if f.accepts(sh, slot) {
                                    refine(&mut on_hit, sh, self.s.sim(slot), false, limit, stop);
                                }
                            },
                        );
                    }
                },
            );
        }
        Ok(())
    }
}
pub(super) fn dir_unit(dir: Vec3) -> Vec3 {
    let a = dir.abs();
    let m = max_f32(a.x, max_f32(a.y, a.z));
    if m == 0.0 {
        Vec3::ZERO
    } else {
        Vec3::new(dir.x / m, dir.y / m, dir.z / m).normalize_or_zero()
    }
}
const BVH_RAY_STACK_CAP: usize = 128;
const BVH_RAY_SLAB_PAD: f32 = 8.0 * f32::EPSILON;

#[allow(clippy::too_many_arguments)]
pub(super) fn visit_bvh4_ray_f64<F>(
    tree: &Bvh4Tree3d,
    origin: DVec3,
    dir: Vec3,
    filter: CollisionFilter,
    mode: SimdMode,
    limit_f64: &mut f64,
    stopped: &mut bool,
    mut visit_leaf: F,
) where
    F: FnMut(&Bvh4Leaf3d, f64, &mut f64, &mut bool),
{
    if *stopped || tree.nodes().is_empty() || !tree.root_filter().matches(filter) {
        return;
    }
    let orig_lo = [
        narrow_down_f32(origin.x),
        narrow_down_f32(origin.y),
        narrow_down_f32(origin.z),
    ];
    let orig_hi = [
        narrow_up_f32(origin.x),
        narrow_up_f32(origin.y),
        narrow_up_f32(origin.z),
    ];
    let rb = tree.root_bounds();
    let rb_min = [rb.min.x, rb.min.y, rb.min.z];
    let rb_max = [rb.max.x, rb.max.y, rb.max.z];
    let d_arr = [dir.x, dir.y, dir.z];

    let can_use_simd = *limit_f64 <= 1.0e30
        && orig_lo.iter().all(|v| v.is_finite())
        && orig_hi.iter().all(|v| v.is_finite())
        && (0..3).all(|k| {
            let dk = d_arr[k];
            if dk == 0.0 {
                true
            } else {
                let ad = abs_f32(dk);
                if ad <= 1.0e-16 || ad > 1.0 / f32::MIN_POSITIVE {
                    return false;
                }
                let inv = 1.0 / dk;
                let span = max_f32(
                    abs_f32(rb_min[k] - orig_hi[k]),
                    abs_f32(rb_max[k] - orig_lo[k]),
                );
                inv.is_finite() && span.is_finite() && span * abs_f32(inv) < 1.0e34
            }
        });

    if can_use_simd {
        dispatch_simd4(
            mode,
            RaySlabF64Simd {
                tree,
                orig_lo,
                orig_hi,
                dir: d_arr,
                filter,
                limit_f64,
                stopped,
                visit_leaf: &mut visit_leaf,
            },
        );
    } else {
        visit_bvh4_ray_f64_exact(
            tree,
            origin,
            dir,
            filter,
            limit_f64,
            stopped,
            &mut visit_leaf,
        );
    }
}

struct RaySlabF64Simd<'a, F> {
    tree: &'a Bvh4Tree3d,
    orig_lo: [f32; 3],
    orig_hi: [f32; 3],
    dir: [f32; 3],
    filter: CollisionFilter,
    limit_f64: &'a mut f64,
    stopped: &'a mut bool,
    visit_leaf: &'a mut F,
}

#[derive(Clone, Copy)]
struct SimdIntervalAxis<S: Simd4> {
    parallel: bool,
    positive: bool,
    o_lo: S::F32s,
    o_hi: S::F32s,
    inv: S::F32s,
}

impl<S: Simd4> SimdIntervalAxis<S> {
    #[inline(always)]
    fn new(s: S, lo: f32, hi: f32, d: f32) -> Self {
        let parallel = d == 0.0;
        let inv = if parallel { 0.0 } else { 1.0 / d };
        Self {
            parallel,
            positive: d > 0.0,
            o_lo: s.splat_f32(lo),
            o_hi: s.splat_f32(hi),
            inv: s.splat_f32(inv),
        }
    }

    #[inline(always)]
    fn slab(
        self,
        s: S,
        bmin: S::F32s,
        bmax: S::F32s,
        t_enter: S::F32s,
        t_exit: S::F32s,
        pad: S::F32s,
    ) -> (S::F32s, S::F32s, S::Mask) {
        if self.parallel {
            let inside = s.mask_and(s.cmp_le(bmin, self.o_hi), s.cmp_le(self.o_lo, bmax));
            return (t_enter, t_exit, inside);
        }
        let valid = s.cmp_le(bmin, bmax);
        let (t0, t1) = if self.positive {
            (
                s.mul(s.sub(bmin, self.o_hi), self.inv),
                s.mul(s.sub(bmax, self.o_lo), self.inv),
            )
        } else {
            (
                s.mul(s.sub(bmax, self.o_lo), self.inv),
                s.mul(s.sub(bmin, self.o_hi), self.inv),
            )
        };
        let tmin = s.sub(t0, s.mul(s.abs(t0), pad));
        let tmax = s.add(t1, s.mul(s.abs(t1), pad));
        (s.max(t_enter, tmin), s.min(t_exit, tmax), valid)
    }
}

#[inline(always)]
fn limit_to_f32_padded(limit: f64) -> f32 {
    let f = narrow_up_f32(limit);
    f + f * BVH_RAY_SLAB_PAD
}

impl<F> Simd4Dispatch for RaySlabF64Simd<'_, F>
where
    F: FnMut(&Bvh4Leaf3d, f64, &mut f64, &mut bool),
{
    type Output = ();

    #[inline(always)]
    fn call<S: Simd4>(self, s: S) {
        let nodes = self.tree.nodes();
        let leaves = self.tree.leaves();
        let ax = SimdIntervalAxis::new(s, self.orig_lo[0], self.orig_hi[0], self.dir[0]);
        let ay = SimdIntervalAxis::new(s, self.orig_lo[1], self.orig_hi[1], self.dir[1]);
        let az = SimdIntervalAxis::new(s, self.orig_lo[2], self.orig_hi[2], self.dir[2]);
        let zero_f = s.splat_f32(0.0);
        let pad = s.splat_f32(BVH_RAY_SLAB_PAD);
        let zero_u = s.splat_u32(0);
        let q_filters = s.splat_u32(self.filter.filters);

        let mut stack = [(0usize, 0.0_f32); BVH_RAY_STACK_CAP];
        let mut sp = 1usize;
        stack[0] = (0, 0.0);

        while sp > 0 && !*self.stopped {
            sp -= 1;
            let (node_idx, node_t) = stack[sp];
            let mut cur_limit_f32 = limit_to_f32_padded(*self.limit_f64);
            if node_t > cur_limit_f32 {
                continue;
            }
            let node = &nodes[node_idx];
            let v_limit = s.splat_f32(cur_limit_f32);
            let (t_enter, t_exit, vx) = ax.slab(
                s,
                s.load_f32s(&node.min_x),
                s.load_f32s(&node.max_x),
                zero_f,
                v_limit,
                pad,
            );
            let (t_enter, t_exit, vy) = ay.slab(
                s,
                s.load_f32s(&node.min_y),
                s.load_f32s(&node.max_y),
                t_enter,
                t_exit,
                pad,
            );
            let (t_enter, t_exit, vz) = az.slab(
                s,
                s.load_f32s(&node.min_z),
                s.load_f32s(&node.max_z),
                t_enter,
                t_exit,
                pad,
            );

            let mem = s.load_u32s(&node.memberships);
            let mem_ok = s.mask_not(s.cmp_eq_u32(s.bit_and_u32(mem, q_filters), zero_u));
            let hit = s.mask_and(
                s.mask_and(s.mask_and(vx, vy), vz),
                s.mask_and(s.cmp_le(t_enter, t_exit), mem_ok),
            );
            let mut mask = s.bitmask(hit);
            if mask == 0 {
                continue;
            }
            let mut entries = [0.0_f32; 4];
            s.store_f32s(t_enter, &mut entries);

            let mut hits = [(0u32, 0.0_f32); 4];
            let mut count = 0usize;
            while mask != 0 {
                let slot = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let cid = node.child_id[slot];
                if cid == EMPTY_SLOT {
                    continue;
                }
                let t = entries[slot];
                if t <= cur_limit_f32 {
                    hits[count] = (cid, t);
                    count += 1;
                }
            }
            // Insertion sort nearest-first so closer leaves tighten the limit before deeper subtrees.
            for i in 1..count {
                let item = hits[i];
                let mut j = i;
                while j > 0 && hits[j - 1].1 > item.1 {
                    hits[j] = hits[j - 1];
                    j -= 1;
                }
                hits[j] = item;
            }
            // Evaluate leaves first (nearest-first) to tighten limit immediately.
            for &(cid, t) in &hits[..count] {
                if (cid & IS_LEAF_BIT) != 0 {
                    if *self.stopped {
                        return;
                    }
                    if t > cur_limit_f32 {
                        continue;
                    }
                    let leaf = &leaves[(cid & CHILD_INDEX_MASK) as usize];
                    if leaf.filter.matches(self.filter) {
                        (self.visit_leaf)(leaf, f64::from(t), self.limit_f64, self.stopped);
                        cur_limit_f32 = limit_to_f32_padded(*self.limit_f64);
                    }
                }
            }
            // Push surviving internal children farthest-first so nearest pops next.
            for &(cid, t) in hits[..count].iter().rev() {
                if (cid & IS_LEAF_BIT) == 0 && t <= cur_limit_f32 && sp < stack.len() {
                    stack[sp] = ((cid & CHILD_INDEX_MASK) as usize, t);
                    sp += 1;
                }
            }
        }
    }
}

fn visit_bvh4_ray_f64_exact<F>(
    tree: &Bvh4Tree3d,
    origin: DVec3,
    dir: Vec3,
    filter: CollisionFilter,
    limit_f64: &mut f64,
    stopped: &mut bool,
    visit_leaf: &mut F,
) where
    F: FnMut(&Bvh4Leaf3d, f64, &mut f64, &mut bool),
{
    let nodes = tree.nodes();
    let leaves = tree.leaves();
    let mut stack = [(0usize, 0.0_f64); BVH_RAY_STACK_CAP];
    let mut sp = 1usize;
    stack[0] = (0, 0.0);

    while sp > 0 && !*stopped {
        sp -= 1;
        let (node_idx, node_t) = stack[sp];
        if node_t > *limit_f64 {
            continue;
        }
        let node = &nodes[node_idx];
        let mut hits = [(0u32, 0.0_f64); 4];
        let mut count = 0usize;
        for slot in 0..4 {
            let cid = node.child_id[slot];
            if cid == EMPTY_SLOT || (node.memberships[slot] & filter.filters) == 0 {
                continue;
            }
            let aabb = Aabb3::new(
                Vec3::new(node.min_x[slot], node.min_y[slot], node.min_z[slot]),
                Vec3::new(node.max_x[slot], node.max_y[slot], node.max_z[slot]),
            );
            if let Some((enter, _, _, _, _)) =
                slab_interval(origin, dir, *limit_f64, DVec3::ZERO, aabb)
            {
                hits[count] = (cid, enter);
                count += 1;
            }
        }
        for i in 1..count {
            let item = hits[i];
            let mut j = i;
            while j > 0 && hits[j - 1].1 > item.1 {
                hits[j] = hits[j - 1];
                j -= 1;
            }
            hits[j] = item;
        }
        for &(cid, t) in &hits[..count] {
            if (cid & IS_LEAF_BIT) != 0 {
                if *stopped {
                    return;
                }
                if t > *limit_f64 {
                    continue;
                }
                let leaf = &leaves[(cid & CHILD_INDEX_MASK) as usize];
                if leaf.filter.matches(filter) {
                    visit_leaf(leaf, t, limit_f64, stopped);
                }
            }
        }
        for &(cid, t) in hits[..count].iter().rev() {
            if (cid & IS_LEAF_BIT) == 0 && t <= *limit_f64 && sp < stack.len() {
                stack[sp] = ((cid & CHILD_INDEX_MASK) as usize, t);
                sp += 1;
            }
        }
    }
}
pub(super) fn instance<P: WorldPos3>(b: &BodySim3d<P>, d: &ShapeDesc3d) -> DVec3 {
    b.position
        .to_dvec3()
        .offset(b.rotation.rotate(d.local_transform.p))
}
pub(super) fn relative_instance<P: WorldPos3>(
    b: &BodySim3d<P>,
    d: &ShapeDesc3d,
    origin: DVec3,
) -> Transform3 {
    Transform3 {
        p: instance(b, d).sub_to_f32(origin),
        q: b.rotation * d.local_transform.q,
    }
}
fn relative_shape<'a, P: WorldPos3>(
    body: &BodySim3d<P>,
    origin: P,
    desc: &'a ShapeDesc3d,
    plane: Option<&'a Shape3d>,
) -> (&'a Shape3d, Transform3) {
    match plane {
        Some(h) => (h, Transform3::IDENTITY),
        None => (&desc.shape, pose(body, origin, desc)),
    }
}
// Solve both hemispheres and the finite cylindrical band in the instance
// frame, keeping the origin and root parameters in double precision.
fn round_ray(
    shape: &Shape3d,
    q: Quat,
    o: DVec3,
    dir: Vec3,
    solid: bool,
) -> Option<(f64, Vec3, bool)> {
    let (a, b, r) = match shape {
        Shape3d::Sphere(s) => (s.center, s.center, s.radius),
        Shape3d::Capsule(c) => (c.a, c.b, c.radius),
        _ => return None,
    };
    let p = o - q.rotate(a).to_dvec3();
    let axis = q.rotate(b - a).to_dvec3();
    let d = dir.to_dvec3();
    let len = axis.length();
    let u = if len > 0. { axis / len } else { DVec3::ZERO };
    let radius = f64::from(r);
    let inside = (p - u * clamp_f64(p.dot(u), 0., len)).length_squared() <= radius * radius;
    if inside && solid {
        return Some((0., -dir_unit(dir), true));
    }
    let mut best = f64::INFINITY;
    let mut normal = Vec3::ZERO;
    for region in 0..if len == 0. { 1 } else { 3 } {
        let (v, w) = match region {
            0 => (p, d),
            1 => (p - axis, d),
            _ => (p - u * p.dot(u), d - u * d.dot(u)),
        };
        let dd = w.dot(w);
        if dd == 0. {
            continue;
        }
        let mid = -v.dot(w) / dd;
        let rem = radius * radius - (v + w * mid).length_squared();
        if rem < 0. {
            continue;
        }
        let half = sqrt_f64(rem / dd);
        let t = if inside { mid + half } else { mid - half };
        if !(0.0..best).contains(&t) {
            continue;
        }
        let h = (p + d * t).dot(u);
        if match region {
            0 => h <= 0.,
            1 => h >= len,
            _ => (0.0..=len).contains(&h),
        } {
            best = t;
            normal = (v + w * t).sub_to_f32(DVec3::ZERO).normalize_or_zero();
        }
    }
    best.is_finite().then_some((best, normal, inside))
}

pub(super) fn slab_interval(
    o: DVec3,
    d: Vec3,
    limit: f64,
    origin: DVec3,
    a: Aabb3,
) -> Option<(f64, Vec3, f64, Vec3, bool)> {
    let mut enter = 0.0_f64;
    let mut exit = f64::INFINITY;
    let mut enter_n = Vec3::ZERO;
    let mut exit_n = Vec3::ZERO;
    let mut inside = true;
    for (offset, speed, lo, hi, axis) in [
        (o.x - origin.x, d.x, a.min.x, a.max.x, Vec3::X),
        (o.y - origin.y, d.y, a.min.y, a.max.y, Vec3::Y),
        (o.z - origin.z, d.z, a.min.z, a.max.z, Vec3::Z),
    ] {
        let lo = lo as f64;
        let hi = hi as f64;
        if offset < lo || offset > hi {
            inside = false;
        }
        if speed == 0.0 {
            if offset < lo || offset > hi {
                return None;
            }
            continue;
        }
        let inv_d = speed as f64;
        let l = (lo - offset) / inv_d;
        let h = (hi - offset) / inv_d;
        let (t0, n0, t1, n1) = if speed > 0.0 {
            (l, -axis, h, axis)
        } else {
            (h, axis, l, -axis)
        };
        if t0 >= enter {
            enter = t0;
            enter_n = n0;
        }
        if t1 <= exit {
            exit = t1;
            exit_n = n1;
        }
        if enter > min_f64(exit, limit) {
            return None;
        }
    }
    if enter > limit || exit < 0.0 {
        return None;
    }
    Some((enter, enter_n, exit, exit_n, inside))
}

#[cfg(all(test, feature = "f64-world"))]
mod ray_bvh_tests {
    use super::*;

    #[test]
    fn m4_p0_5_bvh_leaf_visit_count_is_logarithmic_at_100km() {
        let base = 100_000.123_456_7_f64;
        let mut w = World3dF64::new();
        let unit = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
        for iz in 0..100 {
            for ix in 0..100 {
                let p = DVec3::new(base + (ix as f64) * 2.0, 0.0, base + (iz as f64) * 2.0);
                let b = w.create_body(BodyDesc3d::static_at(p)).unwrap();
                w.attach_shape(b, unit.clone()).unwrap();
            }
        }
        w.sync_queries().unwrap();

        let o = DVec3::new(base - 5.0, 0.0, base - 5.0);
        let dir = Vec3::new(1.0, 0.0, 1.0);
        let mut limit = 300.0_f64;
        let mut stopped = false;
        let mut leaves_visited = 0usize;
        visit_bvh4_ray_f64(
            w.inactive.committed(),
            o,
            dir,
            CollisionFilter::ALL,
            SimdMode::Scalar4,
            &mut limit,
            &mut stopped,
            |leaf, _entry, lim, _stop| {
                leaves_visited += 1;
                if let Some((enter, _, _, _, _)) =
                    slab_interval(o, dir, *lim, DVec3::ZERO, leaf.bounds)
                {
                    *lim = min_f64(*lim, enter);
                }
            },
        );
        assert!(
            leaves_visited > 0 && leaves_visited < 64,
            "expected O(log N) BVH leaf visits on 10k grid at 100km, got {leaves_visited}"
        );
    }
}
