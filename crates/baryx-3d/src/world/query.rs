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
    pub(super) fn rebuild(&mut self) {
        self.revision = self.revision.wrapping_add(1);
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
/// Query selection. Body type bits use the discriminants of BodyType.
#[derive(Clone, Copy, Debug)]
pub struct QueryFilter3d {
    /// Bilateral layer masks.
    pub collision: CollisionFilter,
    /// Ignore triggers.
    pub exclude_sensors: bool,
    /// Ignore an entire compound.
    pub exclude_body: Option<BodyId>,
    /// Additional whole-body exclusions.
    pub excluded_bodies: [Option<BodyId>; 4],
    /// Exclude only this shape generation.
    pub exclude_shape: Option<ShapeId>,
    /// Trigger selection. The legacy exclusion flag takes precedence.
    pub sensor_mode: SensorMode,
    /// Static, kinematic and dynamic bits, respectively.
    pub body_types: u8,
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
        exclude_sensors: false,
        exclude_body: None,
        excluded_bodies: [None; 4],
        exclude_shape: None,
        sensor_mode: SensorMode::Include,
        body_types: 7,
    };
    fn validated(self) -> Res<Self> {
        check(self.body_types & !Self::ALL.body_types == 0)?;
        Ok(self)
    }
    fn accepts(self, sh: &ShapeSlot3d, s: BodySlot) -> bool {
        s.set_index != SET_DISABLED
            && self.exclude_body != Some(sh.owner)
            && self.body_types & (1 << s.body_type() as u8) != 0
            && !self.excluded_bodies.contains(&Some(sh.owner))
            && self.exclude_shape != Some(sh.id)
            && self
                .sensor_mode
                .accepts(sh.data().is_sensor, self.exclude_sensors)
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
    /// Surface normal. An inside hit has no unique surface normal and may use a fallback direction.
    pub normal: Vec3,
    /// Owner handle.
    pub body_id: BodyId,
    /// Instance handle.
    pub shape_id: ShapeId,
    /// Triangle or original chunk leaf identifier.
    pub subshape_id: u32,
    /// Instance metadata.
    pub user_data: u64,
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
fn end(o: DVec3, d: Vec3, t: f64) -> DVec3 {
    DVec3::new(
        o.x + d.x as f64 * t,
        o.y + d.y as f64 * t,
        o.z + d.z as f64 * t,
    )
}
fn segment(o: DVec3, d: Vec3, t: f64) -> Aabb3 {
    let a = Aabb3::new(Vec3::ZERO, Vec3::ZERO);
    Aabb3::from_f64_offset(a, o).union(Aabb3::from_f64_offset(a, end(o, d, t)))
}
impl<P: WorldPos3> World3dCore<P> {
    /// Static scene revision of the current branch.
    pub fn static_revision(&self) -> u64 {
        self.s.chunks.revision
    }
    /// Mount solid axis-aligned slab leaves. Leaf IDs must be unique within the chunk.
    pub fn mount_static_chunk(&mut self, blas: StaticChunkBvh4_3d) -> Res<StaticChunkId> {
        finite(valid_pos(P::from_dvec3(blas.origin)))?;
        check(blas.is_static_blas() && blas.tree.leaf_count() > 0)?;
        self.broad.static_wakes.clear();
        let mut leaves = Vec::new();
        for l in blas.tree.leaves() {
            Box3d::try_new((l.bounds.max - l.bounds.min) * 0.5)?;
            finite(l.bounds.center().is_finite())?;
            let area = Aabb3::from_f64_offset(l.bounds, blas.origin);
            finite(area.min.is_finite() && area.max.is_finite())?;
            self.collect_overlaps(area, l.filter);
            leaves.push((l.leaf_id, ShapeId::NULL));
        }
        self.plan_wakes()?;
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
        let body = self.create_body(BodyDesc3d::static_at(P::from_dvec3(blas.origin)))?;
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
        c.entries.push(Chunk {
            stream: None,
            id,
            body,
            blas,
            leaves,
        });
        c.rebuild();
        self.broad.chunks_changed = true;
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
            self.transaction(|w| {
                w.remove_chunk(id)?;
                w.refresh_halos()
            })
        } else {
            self.remove_chunk(id)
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
        let body = self.s.chunks.entries[k].body;
        self.teardown(body)?;
        let c = Arc::make_mut(&mut self.s.chunks);
        c.entries.remove(k);
        c.ids.free(id.0, id.1);
        self.dirty = true;
        self.broad.chunks_changed = true;
        c.rebuild();
        Ok(())
    }
    /// Explicit same-tick spatial publication.
    pub fn sync_queries(&mut self) -> Res<QueryView3d<'_, P>> {
        self.publish()?;
        Ok(QueryView3d {
            world: self,
            epoch: self.epoch,
            kind: QueryEpoch3d::Synced,
        })
    }
    /// Borrow a coherent publication. Pending writes require sync_queries first.
    pub fn query_view(&self) -> Res<QueryView3d<'_, P>> {
        if self.dirty {
            return Err(BAD);
        }
        Ok(QueryView3d {
            world: self,
            epoch: self.epoch,
            kind: QueryEpoch3d::Committed,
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
        let mut visit = |i| {
            let sh = self.s.by_index(i);
            if let Ok(s) = self.s.slot(sh.owner)
                && f.accepts(sh, s)
            {
                cb(sh, self.s.sim(s));
            }
        };
        if self.dirty {
            for i in 0..self.s.ids.shape.high_water_mark() {
                let sh = self.s.by_index(i as u32);
                if self.proxies_by_shape[i].is_some() && self.s.bounds(sh).intersects(a) {
                    visit(i as u32);
                }
            }
        } else {
            for tree in [self.awake.committed(), self.inactive.committed()] {
                tree.query_aabb_with(a, f.collision, mode, &mut visit);
            }
        }
        if chunks {
            self.s.chunks.visit(a, f.collision, mode, visit);
        }
    }
    /// Replace the output with exact shape AABB overlaps in handle order.
    pub fn query_aabb(&self, a: Aabb3, f: impl Into<QueryFilter3d>, out: &mut Vec<ShapeId>) -> Res {
        finite(a.min.is_finite() && a.max.is_finite())?;
        check(a.intersects(a))?;
        let f = f.into().validated()?;
        out.clear();
        self.visit(a, f, true, |sh, b| {
            let d = sh.data();
            if b.position
                .conservative_world_aabb(d.shape.compute_aabb(pose(b, b.position, d)))
                .intersects(a)
            {
                out.push(sh.id);
            }
        });
        out.sort_unstable();
        Ok(())
    }
    /// Replace output with instances containing a point.
    pub fn overlap_point(&self, p: P, f: impl Into<QueryFilter3d>, out: &mut Vec<ShapeId>) -> Res {
        finite(valid_pos(p))?;
        let f = f.into().validated()?;
        out.clear();
        self.visit(
            p.conservative_world_aabb(Aabb3::new(Vec3::ZERO, Vec3::ZERO)),
            f,
            true,
            |sh, b| {
                let d = sh.data();
                if geom::point_in_shape_3d(&d.shape, pose(b, p, d), Vec3::ZERO) {
                    out.push(sh.id);
                }
            },
        );
        out.sort_unstable();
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
        self.cast_ray_impl::<true>(o, dir, max_t, f.into(), |_| true)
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
        accept: impl FnMut(&WorldRayHit3d<P>) -> bool,
    ) -> Res<Option<WorldRayHit3d<P>>> {
        self.cast_ray_impl::<false>(o, dir, max_t, f.into(), accept)
    }
    fn cast_ray_impl<const CLOSEST: bool>(
        &self,
        o: DVec3,
        dir: Vec3,
        max_t: f64,
        f: QueryFilter3d,
        mut accept: impl FnMut(&WorldRayHit3d<P>) -> bool,
    ) -> Res<Option<WorldRayHit3d<P>>> {
        finite(o.is_finite() && dir.is_finite() && max_t.is_finite())?;
        check(dir.length_squared() > 0.0 && max_t >= 0.0 && max_t <= f32::MAX as f64)?;
        let area = segment(o, dir, max_t);
        finite(area.min.is_finite() && area.max.is_finite())?;
        let f = f.validated()?;
        let mode = self.s.config.simd_mode;
        let limit = ::core::cell::Cell::new(baryx_foundation::math::narrow_up_f32(max_t));
        let mut best = None;
        let mut record = |sh: &ShapeSlot3d, t: f64, normal: Vec3, subshape_id: u32| {
            let hit = WorldRayHit3d {
                started_inside: t == 0.
                    && self.s.slot(sh.owner).is_ok_and(|slot| {
                        let d = sh.data();
                        let b = self.s.sim(slot);
                        geom::point_in_shape_3d(&d.shape, relative_instance(b, d, o), Vec3::ZERO)
                    }),
                t,
                point: P::from_dvec3(end(o, dir, t)),
                normal,
                shape_id: sh.id,
                body_id: sh.owner,
                subshape_id,
                user_data: sh.data().user_data,
            };
            let accepted = accept(&hit);
            if accepted
                && best.as_ref().is_none_or(|b: &WorldRayHit3d<P>| {
                    (t, sh.id, subshape_id) < (b.t, b.shape_id, b.subshape_id)
                })
            {
                if CLOSEST {
                    limit.set(baryx_foundation::math::narrow_up_f32(t));
                }
                best = Some(hit);
            }
            accepted
        };
        let mut refine = |sh: &ShapeSlot3d, b: &BodySim3d<P>, proxy: bool| {
            let d = sh.data();
            if !proxy
                && self.proxies_by_shape[sh.id.index as usize].is_none()
                && !d.shape.is_concave()
            {
                return;
            }
            let origin = instance(b, d);
            let tf = if CLOSEST {
                // The local frame is anchored at the instance itself.
                Transform3 {
                    p: Vec3::ZERO,
                    q: b.rotation * d.local_transform.q,
                }
            } else {
                relative_instance(b, d, origin)
            };
            if d.shape.is_concave() {
                let local = DVec3::new(o.x - origin.x, o.y - origin.y, o.z - origin.z);
                geom::visit_surface_ray_3d(&d.shape, tf, local, dir, max_t, |t, n, i| {
                    record(sh, t, n, i);
                });
                return;
            }
            if let Shape3d::Box(b) = d.shape.baked()
                && tf.q == Quat::IDENTITY
            {
                if let Some((t, n)) = slab_entry(
                    o,
                    dir,
                    max_t,
                    origin,
                    Aabb3::new(-b.half_extents, b.half_extents),
                ) {
                    record(
                        sh,
                        t,
                        if n == Vec3::ZERO {
                            -dir.normalize_or_zero()
                        } else {
                            n
                        },
                        0,
                    );
                }
                return;
            }
            let bounds = d.shape.compute_aabb(tf);
            let Some((entry, _)) = slab_entry(o, dir, max_t, origin, bounds) else {
                return;
            };
            // Back off by a few local ulps to keep the ray outside convex solids.
            let span = (bounds.max - bounds.min).abs();
            let radius = max_f32(span.x, max_f32(span.y, span.z));
            let speed = max_f32(abs_f32(dir.x), max_f32(abs_f32(dir.y), abs_f32(dir.z)));
            let offset = max_f64(
                0.,
                entry - f64::from(radius * (16. * f32::EPSILON)) / f64::from(speed),
            );
            let ray = Ray3d {
                origin: end(o, dir, offset).sub_to_f32(origin),
                dir,
                max_t: min_f32(((max_t - offset) as f32).next_up(), f32::MAX),
            };
            if let Some(hit) = geom::raycast_shape_3d(&d.shape, tf, ray, mode)
                && offset + f64::from(hit.t) <= max_t
            {
                record(sh, offset + f64::from(hit.t), hit.normal, hit.subshape_id);
            }
        };
        // A rounded origin can move a grazing ray across a face. Likewise the
        // SIMD slab treats tiny components as parallel. Keep the conservative
        // segment query in these cases and for all ordered collectors.
        let origin = o.sub_to_f32(DVec3::ZERO);
        if CLOSEST
            && !self.dirty
            && origin.to_dvec3() == o
            && [dir.x, dir.y, dir.z].iter().all(|&v| {
                v == 0. || (abs_f32(v) > 1.0e-20 && abs_f32(v) <= 1.0 / f32::MIN_POSITIVE)
            })
        {
            for tree in [&self.awake, &self.inactive] {
                tree.visit_ray_closest(
                    Ray3d {
                        origin,
                        dir,
                        max_t: limit.get(),
                    },
                    f.collision,
                    mode,
                    |i| {
                        let sh = self.s.by_index(i);
                        // A committed proxy owns a live shape, just as in
                        // State::bounds. Avoid probing the ID pool per leaf.
                        let slot = *self.s.slots.get(sh.owner.index as usize)?;
                        if !f.accepts(sh, slot) {
                            return None;
                        }
                        refine(sh, self.s.sim(slot), true);
                        Some(limit.get())
                    },
                );
            }
            self.s.chunks.visit(area, f.collision, mode, |i| {
                let sh = self.s.by_index(i);
                if let Ok(slot) = self.s.slot(sh.owner)
                    && f.accepts(sh, slot)
                {
                    refine(sh, self.s.sim(slot), false);
                }
            });
        } else {
            self.visit(area, f, true, |sh, b| refine(sh, b, false));
        }
        self.s
            .chunks
            .tree
            .query_aabb_with(area, f.collision, mode, |i| {
                let c = &self.s.chunks.entries[i as usize];
                if c.stream.is_some() || f.body_types & 1 == 0 || f.exclude_body == Some(c.body) {
                    return;
                }
                // The rebased BLAS supplies candidates. Refine the slab entry
                // against the original leaf bounds before the global tie break.
                let _ = c.blas.cast_ray_f64_rebased(
                    o,
                    dir,
                    max_t,
                    f.collision,
                    mode,
                    |leaf, _, t, _| {
                        let (distance, n) = slab_entry(o, dir, max_t, c.blas.origin, leaf.bounds)?;
                        let id = c.shape(leaf.leaf_id)?;
                        let sh = self.s.shape(id).ok()?;
                        if !f.accepts(sh, self.s.slot(sh.owner).ok()?) {
                            return None;
                        }
                        record(sh, distance, n, leaf.leaf_id).then_some(t)
                    },
                );
            });
        Ok(best)
    }
}
fn instance<P: WorldPos3>(b: &BodySim3d<P>, d: &ShapeDesc3d) -> DVec3 {
    b.position
        .to_dvec3()
        .offset(b.rotation.rotate(d.local_transform.p))
}
fn relative_instance<P: WorldPos3>(b: &BodySim3d<P>, d: &ShapeDesc3d, origin: DVec3) -> Transform3 {
    Transform3 {
        p: instance(b, d).sub_to_f32(origin),
        q: b.rotation * d.local_transform.q,
    }
}
impl<P: WorldPos3> World3dCore<P> {
    pub(super) fn sweep(
        &mut self,
        b: &BodySim3d<P>,
        v: &mut BodyState3d,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        let d = v.delta_pos;
        let slot = self.s.slot(b.id)?;
        let bullet = slot.flags() & body_flags::IS_BULLET != 0;
        let path = self.solver.path(slot.local_index as usize);
        let moving_platform = self.solver.tracks.kinematic;
        if d == Vec3::ZERO && !bullet && !moving_platform {
            return Ok(());
        }
        let mut truncated = (d, v.delta_rot);
        let mut target_speed = Vec3::ZERO;
        let mut lever = Vec3::ZERO;
        let mut next = b.head;
        let mut fraction = 1.;
        self.broad.passed.clear();
        let mut impact = None;
        let mut bounce = 0.;
        let mut error = None;
        let mut normal = Vec3::ZERO;
        while let Some(id) = next {
            let a = self.s.shape(id)?;
            next = a.next;
            let da = a.data();
            if da.is_sensor || da.shape.is_concave() {
                continue;
            }
            let origin = instance(b, da);
            let ta = relative_instance(b, da, origin);
            let bounds = da.shape.compute_aabb(ta);
            let size = bounds.max - bounds.min;
            let width = min_f32(size.x, min_f32(size.y, size.z));
            if !bullet && !moving_platform && d.length_squared() < width * width * 0.0625 {
                continue;
            }
            let arm = b.rotation.rotate(da.local_transform.p - b.center);
            let bounds = if bullet {
                let e = Vec3::splat(bounds.min.abs().max(bounds.max.abs()).length() + arm.length());
                Aabb3::new(-arm - e, -arm + e)
            } else {
                bounds
            };
            let mut swept = bounds.union(Aabb3::new(bounds.min + d, bounds.max + d));
            for &(p, _) in path {
                swept = swept.union(Aabb3::new(bounds.min + p, bounds.max + p));
            }
            let area = Aabb3::from_f64_offset(swept, origin);
            let mode = self.s.config.simd_mode;
            let mut test = |i| {
                let sh = self.s.by_index(i);
                let Ok(s) = self.s.slot(sh.owner) else { return };
                let dc = sh.data();
                if sh.owner == b.id
                    || (s.body_type() == BodyType::Dynamic && !bullet)
                    || (!bullet
                        && s.set_index == SET_STATIC
                        && d.length_squared() < width * width * 0.0625)
                    || dc.is_sensor
                    || self.s.ignored.contains(b.id, sh.owner)
                    || !da.filter.matches(dc.filter)
                    || self
                        .broad
                        .suppressed
                        .binary_search(&sorted(b.id, sh.owner))
                        .is_ok()
                {
                    return;
                }
                let (a, c) = if a.id < sh.id { (a, sh) } else { (sh, a) };
                if !filter.should_collide(
                    a.id,
                    a.owner,
                    a.data().user_data,
                    c.id,
                    c.owner,
                    c.data().user_data,
                ) {
                    return;
                }
                let tb = relative_instance(self.s.sim(s), dc, origin);
                if self.s.passage.ignores(sh.id, b.id) {
                    return;
                }
                if self
                    .s
                    .passage
                    .behind(sh.id, tb, hooks::center(&da.shape, ta))
                {
                    self.broad.passed.push((sh.id, id));
                    return;
                }
                let target = self.s.state(s);
                if target.flags != 0 {
                    return;
                }
                let target_path = if s.set_index == SET_AWAKE {
                    self.solver.path(s.local_index as usize)
                } else {
                    &[]
                };
                let target_arm = self
                    .s
                    .sim(s)
                    .rotation
                    .rotate(dc.local_transform.p - self.s.sim(s).center);
                // Merge both substep grids without folding full-turn rotations.
                let mut t0 = 0.;
                let mut prev = (Vec3::ZERO, Quat::IDENTITY);
                let mut other_prev = prev;
                let mut i = 1;
                let mut j = 1;
                while t0 < 1. && t0 <= fraction {
                    let a_end = i as f32 / path.len().max(1) as f32;
                    let b_end = j as f32 / target_path.len().max(1) as f32;
                    let t1 = min_f32(a_end, b_end);
                    let (p, q) = prev;
                    let (tp, tq) = other_prev;
                    prev = sample_path(path, i, t1, d);
                    other_prev = sample_path(target_path, j, t1, target.delta_pos);
                    if t1 == a_end {
                        i += 1;
                    }
                    if t1 == b_end {
                        j += 1;
                    }
                    let (end, rot) = prev;
                    let (te, tr) = other_prev;
                    let target_spin =
                        crate::joint::angular_error(Quat::IDENTITY, tr * tq.conjugate());
                    let angular = crate::joint::angular_error(Quat::IDENTITY, rot * q.conjugate());
                    let arm0 = q.rotate(arm);
                    let start = Transform3 {
                        p: p + arm0 - arm,
                        q: q * ta.q,
                    };
                    let relative = end - p - (te - tp);
                    let target_arm0 = tq.rotate(target_arm);
                    let other = Transform3 {
                        p: tb.p + tp + (target_arm0 - target_arm),
                        q: tq * tb.q,
                    };
                    let bound = min_f32(1., ((fraction - t0) / (t1 - t0)).next_up());
                    geom::visit_pivot_hits_3d(
                        &da.shape,
                        start,
                        relative,
                        angular,
                        arm0,
                        &dc.shape,
                        other,
                        target_spin,
                        target_arm0,
                        bound,
                        mode,
                        |hit| {
                            if hit.status != ShapeCastStatus::Hit {
                                return;
                            }
                            let r = arm + hit.witness_query - p - relative * hit.fraction;
                            let target_lever = hit.witness_target - other.p + target_arm0;
                            if hit
                                .contact_normal
                                .dot(relative + angular.cross(r) - target_spin.cross(target_lever))
                                >= 0.
                            {
                                return;
                            }
                            if hit.separation > 8. * f32::EPSILON && hit.fraction == 0. {
                                return;
                            }
                            let time = t0 + (t1 - t0) * hit.fraction;
                            let restitution = if let Some(h) = hooks {
                                let contact = SolverContact3d::new(
                                    a,
                                    c,
                                    if a.id == id {
                                        -hit.contact_normal
                                    } else {
                                        hit.contact_normal
                                    },
                                    hit.separation,
                                );
                                let contact = match self.broad.hook_cache.apply(
                                    h,
                                    contact,
                                    // An aggregate discrete mesh patch and triangle zero
                                    // need distinct decisions when only one is disabled.
                                    if dc.shape.is_concave() {
                                        8 + hit.subshape as usize
                                    } else {
                                        0
                                    },
                                    self.s.passage.get(contact.shapes),
                                ) {
                                    Ok(edit) => edit,
                                    Err(e) => {
                                        error = Some(e);
                                        return;
                                    }
                                };
                                if !contact.enabled {
                                    return;
                                }
                                contact.restitution
                            } else {
                                max_f32(da.restitution, dc.restitution)
                            };
                            let key = (id, sh.id, hit.subshape);
                            if time < fraction
                                || (time == fraction && impact.is_none_or(|old| key < old))
                            {
                                lever = r;
                                bounce = restitution;
                                fraction = time;
                                let dq = if angular.length_squared() > 1e-16 {
                                    Quat::from_axis_angle(
                                        angular.normalize_or_zero(),
                                        angular.length() * hit.fraction,
                                    )
                                } else {
                                    Quat::IDENTITY
                                };
                                let remaining = if s.body_type() == BodyType::Kinematic {
                                    target.delta_pos - tp - (te - tp) * hit.fraction
                                } else {
                                    Vec3::ZERO
                                };
                                let carry = hit.contact_normal
                                    * max_f32(0., hit.contact_normal.dot(remaining));
                                truncated = (
                                    p + (end - p) * hit.fraction + carry,
                                    if bullet {
                                        (dq * q).normalize()
                                    } else {
                                        v.delta_rot
                                    },
                                );
                                target_speed = target.lin_vel + target.ang_vel.cross(target_lever);
                                normal = -hit.contact_normal;
                                impact = Some(key);
                            }
                        },
                    );
                    t0 = t1;
                }
            };
            self.inactive
                .snapshot()
                .query_aabb_with(area, da.filter, mode, &mut test);
            for &(i, target) in &self.broad.moving {
                if target.intersects(area) {
                    test(i);
                }
            }
            self.s.chunks.visit(area, da.filter, mode, test);
        }
        if let Some(e) = error {
            return Err(e);
        }
        for &(platform, child) in &self.broad.passed {
            let instance = self.s.shape(child)?.data();
            let surface = self.s.shape(platform)?;
            let slot = self.s.slot(surface.owner)?;
            let target = self.s.sim(slot);
            let motion = self.s.state(slot);
            let transform = |sim: &BodySim3d<P>, desc: &ShapeDesc3d, p: Vec3, q: Quat| {
                let rotation = q * sim.rotation;
                Transform3 {
                    p: sim.com().sub_to_f32(b.com())
                        + p
                        + rotation.rotate(desc.local_transform.p - sim.center),
                    q: rotation * desc.local_transform.q,
                }
            };
            if geom::overlap_shape_3d(
                &instance.shape,
                transform(b, instance, truncated.0, truncated.1),
                &surface.data().shape,
                transform(target, surface.data(), motion.delta_pos, motion.delta_rot),
                self.s.config.simd_mode,
            ) {
                self.s.passage.latch(platform, b.id, child);
            }
        }
        if let Some((moving, target, _)) = impact {
            let displacement = truncated.0;
            let a = self.s.shape(moving)?;
            let bsh = self.s.shape(target)?;
            let da = a.data();
            let db = bsh.data();
            let n = normal;
            let speed = n.dot(v.lin_vel + v.ang_vel.cross(lever) - target_speed);
            let rigid = BodySim3d {
                rotation: truncated.1 * b.rotation,
                ..*b
            }
            .rigid(slot.locked_axes().0);
            let response = product(rigid.inv_mass, n);
            let torque = lever.cross(n);
            let angular_response = rigid.inv_i.mul_vec3(torque);
            let mass = n.dot(response) + torque.dot(angular_response);
            if !speed.is_finite() || !mass.is_finite() {
                v.flags = 1;
                return Ok(());
            }
            if speed > 0.0 && mass > 0.0 {
                let e = if speed > self.s.config.restitution_threshold {
                    bounce
                } else {
                    0.0
                };
                let impulse = (1.0 + e) * speed / mass;
                let velocity = v.lin_vel - response * impulse;
                if !impulse.is_finite() || !velocity.is_finite() {
                    v.flags = 1;
                    return Ok(());
                }
                v.delta_rot = truncated.1;
                v.ang_vel -= angular_response * impulse;
                v.delta_pos = displacement;
                v.lin_vel = velocity;
                let hit = (da.enable_hit_events || db.enable_hit_events)
                    && speed > self.s.config.restitution_threshold;
                let ids = if moving < target {
                    [moving, target]
                } else {
                    [target, moving]
                };
                let bodies = if moving < target {
                    [b.id, bsh.owner]
                } else {
                    [bsh.owner, b.id]
                };
                self.s.contacts.impact(
                    ids,
                    bodies,
                    &mut self.events,
                    hit.then_some((speed, impulse)),
                );
            }
        }
        Ok(())
    }
}

// Interpolate only within a single bounded solver increment.
fn sample_path(path: &[(Vec3, Quat)], index: usize, t: f32, d: Vec3) -> (Vec3, Quat) {
    if path.is_empty() {
        return (d * t, Quat::IDENTITY);
    }
    if t == index as f32 / path.len() as f32 {
        return path[index - 1];
    }
    let (p, q) = if index == 1 {
        (Vec3::ZERO, Quat::IDENTITY)
    } else {
        path[index - 2]
    };
    let (end, rot) = path[index - 1];
    let alpha = t * path.len() as f32 - (index - 1) as f32;
    let spin = crate::joint::angular_error(Quat::IDENTITY, rot * q.conjugate());
    let rotation = if spin.length_squared() > 1e-16 {
        (Quat::from_axis_angle(spin.normalize_or_zero(), spin.length() * alpha) * q).normalize()
    } else {
        q
    };
    (p + (end - p) * alpha, rotation)
}
fn slab_entry(o: DVec3, d: Vec3, limit: f64, origin: DVec3, a: Aabb3) -> Option<(f64, Vec3)> {
    let mut enter = 0.0;
    let mut exit = limit;
    let mut normal = Vec3::ZERO;
    for (offset, speed, lo, hi, axis) in [
        (o.x - origin.x, d.x, a.min.x, a.max.x, Vec3::X),
        (o.y - origin.y, d.y, a.min.y, a.max.y, Vec3::Y),
        (o.z - origin.z, d.z, a.min.z, a.max.z, Vec3::Z),
    ] {
        if speed == 0.0 {
            if offset < lo as f64 || offset > hi as f64 {
                return None;
            }
            continue;
        }
        let l = (lo as f64 - offset) / speed as f64;
        let h = (hi as f64 - offset) / speed as f64;
        let t = min_f64(l, h);
        if t >= enter {
            enter = t;
            normal = if speed > 0. { -axis } else { axis };
        }
        exit = min_f64(exit, max_f64(l, h));
        if enter > exit {
            return None;
        }
    }
    Some((enter, normal))
}
