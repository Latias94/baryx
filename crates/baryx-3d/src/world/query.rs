use super::*;
/// Generational handle to a mounted static BLAS.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Ord, PartialOrd)]
pub struct StaticChunkId(pub(super) u32, pub(super) u32);
#[derive(Clone)]
pub(super) struct Chunk {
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
    tree: Bvh4Tree3d,
}
impl Chunks {
    fn rebuild(&mut self) {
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
            let local = Aabb3::new(
                area.min.to_dvec3().sub_to_f32(o),
                area.max.to_dvec3().sub_to_f32(o),
            );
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
#[non_exhaustive]
pub struct QueryFilter3d {
    /// Bilateral layer masks.
    pub collision: CollisionFilter,
    /// Ignore triggers.
    pub exclude_sensors: bool,
    /// Ignore an entire compound.
    pub exclude_body: Option<BodyId>,
    /// Static, kinematic and dynamic bits, respectively.
    pub body_types: u8,
}
impl QueryFilter3d {
    /// Accept all objects.
    pub const ALL: Self = Self {
        collision: CollisionFilter::ALL,
        exclude_sensors: false,
        exclude_body: None,
        body_types: 7,
    };
    fn accepts(self, sh: &ShapeSlot3d, s: BodySlot) -> bool {
        s.set_index != SET_DISABLED
            && self.exclude_body != Some(sh.owner)
            && self.body_types & (1 << s.body_type() as u8) != 0
            && !(self.exclude_sensors && sh.data().is_sensor)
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
    /// Outward unit normal.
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
        check(blas.tree.leaf_count() > 0)?;
        let mut leaves = Vec::new();
        for l in blas.tree.leaves() {
            Box3d::try_new((l.bounds.max - l.bounds.min) * 0.5)?;
            finite(l.bounds.center().is_finite())?;
            leaves.push((l.leaf_id, ShapeId::NULL));
        }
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
        let slot = self.slot_mut(body.index)?;
        slot.set_flags(slot.flags() | MOUNTED);
        let c = Arc::make_mut(&mut self.s.chunks);
        let (i, g) = c.ids.try_alloc()?;
        let id = StaticChunkId(i, g);
        c.entries.push(Chunk {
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
        let c = Arc::make_mut(&mut self.s.chunks);
        let k = c.entries.iter().position(|v| v.id == id).ok_or(BAD)?;
        let body = c.entries.remove(k).body;
        c.ids.free(id.0, id.1);
        c.rebuild();
        let slot = self.slot_mut(body.index)?;
        slot.set_flags(slot.flags() & !MOUNTED);
        self.destroy_body(body)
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
    fn visit(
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
            for i in 0..self.s.shapes.len() {
                let sh = self.s.by_index(i as u32);
                if sh.proxy.is_some() && self.s.bounds(sh).intersects(a) {
                    visit(i as u32);
                }
            }
        } else {
            for tree in [self.awake.snapshot(), self.inactive.snapshot()] {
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
        out.clear();
        self.visit(a, f.into(), true, |sh, b| {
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
        out.clear();
        self.visit(
            p.conservative_world_aabb(Aabb3::new(Vec3::ZERO, Vec3::ZERO)),
            f.into(),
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
        finite(o.is_finite() && dir.is_finite() && max_t.is_finite())?;
        check(dir.length_squared() > 0.0 && max_t >= 0.0 && max_t <= f32::MAX as f64)?;
        let area = segment(o, dir, max_t);
        finite(area.min.is_finite() && area.max.is_finite())?;
        let f = f.into();
        let mode = self.s.config.simd_mode;
        let mut best = None;
        let mut record = |sh: &ShapeSlot3d, t: f64, normal: Vec3, subshape_id: u32| {
            if best.as_ref().is_none_or(|b: &WorldRayHit3d<P>| {
                (t, sh.id, subshape_id) < (b.t, b.shape_id, b.subshape_id)
            }) {
                best = Some(WorldRayHit3d {
                    t,
                    point: P::from_dvec3(end(o, dir, t)),
                    normal,
                    shape_id: sh.id,
                    body_id: sh.owner,
                    subshape_id,
                    user_data: sh.data().user_data,
                });
            }
        };
        self.visit(area, f, false, |sh, b| {
            if sh.proxy.is_none() {
                return;
            }
            let d = sh.data();
            let ray = Ray3d {
                origin: o.sub_to_f32(b.position.to_dvec3()),
                dir,
                max_t: max_t as f32,
            };
            if let Some(hit) = geom::raycast_shape_3d(&d.shape, pose(b, b.position, d), ray, mode) {
                record(
                    sh,
                    hit.t as f64,
                    hit.normal,
                    hit.triangle_index.unwrap_or(0),
                );
            }
        });
        self.s
            .chunks
            .tree
            .query_aabb_with(area, f.collision, mode, |i| {
                let c = &self.s.chunks.entries[i as usize];
                if f.body_types & 1 == 0 || f.exclude_body == Some(c.body) {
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
                        record(sh, distance, n, leaf.leaf_id);
                        Some(t)
                    },
                );
            });
        Ok(best)
    }
}
fn convex(s: &Shape3d) -> Option<&dyn geom::ConvexSupport3d> {
    Some(match s {
        Shape3d::Box(v) => v,
        Shape3d::Sphere(v) => v,
        Shape3d::Cylinder(v) => v,
        Shape3d::Capsule(v) => v,
        Shape3d::ConvexHull(v) => v.as_ref(),
        _ => return None,
    })
}
// Conservative advancement along the current separating plane. A positive
// projected speed is required to cross it, including at shallow incidence.
fn toi(
    a: &dyn geom::ConvexSupport3d,
    mut ta: Transform3,
    b: &dyn geom::ConvexSupport3d,
    tb: Transform3,
    d: Vec3,
    limit: f32,
) -> f32 {
    let start = ta.p;
    let mut t = 0.;
    for _ in 0..32 {
        let Some((x, y)) = geom::closest_points(a, ta, b, tb) else {
            return limit;
        };
        let gap = y - x;
        let dist = gap.length();
        if dist < 1e-5 {
            return if t == 0. { limit } else { t };
        }
        let closing = d.dot(gap);
        if closing <= 0. {
            return limit;
        }
        let next = t + dist * dist / closing;
        if next >= limit {
            return limit;
        }
        if next <= t {
            return t;
        }
        t = next;
        ta.p = start + d * t;
    }
    t
}
impl<P: WorldPos3> World3dCore<P> {
    pub(super) fn sweep(
        &mut self,
        b: &BodySim3d<P>,
        v: &mut BodyState3d,
        filter: &dyn PureParallelContactFilter,
    ) -> Res {
        let d = v.delta_pos;
        if d == Vec3::ZERO {
            return Ok(());
        }
        let bullet = self.s.slot(b.id)?.flags() & body_flags::IS_BULLET != 0;
        let mut next = b.head;
        let mut fraction = 1.;
        let mut impact = None;
        while let Some(id) = next {
            let a = self.s.shape(id)?;
            next = a.next;
            let da = a.data();
            if da.is_sensor {
                continue;
            }
            let Some(support) = convex(&da.shape) else {
                continue;
            };
            let ta = pose(b, b.position, da);
            let bounds = da.shape.compute_aabb(ta);
            let size = bounds.max - bounds.min;
            let width = min_f32(size.x, min_f32(size.y, size.z));
            if !bullet && d.length_squared() < width * width * 0.0625 {
                continue;
            }
            let area = b
                .position
                .conservative_world_aabb(bounds.union(Aabb3::new(bounds.min + d, bounds.max + d)));
            let mode = self.s.config.simd_mode;
            let mut test = |i| {
                let sh = self.s.by_index(i);
                let Ok(s) = self.s.slot(sh.owner) else { return };
                let dc = sh.data();
                if s.set_index != SET_STATIC
                    || dc.is_sensor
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
                let tb = pose(self.s.sim(s), b.position, dc);
                let previous = fraction;
                if let Some(target) = convex(&dc.shape) {
                    fraction = toi(support, ta, target, tb, d, fraction);
                } else if let Shape3d::TriMesh(mesh) = &dc.shape {
                    let t = Transform3 {
                        p: tb.q.inv_rotate(ta.p - tb.p),
                        q: tb.q.conjugate() * ta.q,
                    };
                    let r = da.shape.compute_aabb(t);
                    let delta = tb.q.inv_rotate(d);
                    mesh.bvh().query_aabb_with(
                        r.union(Aabb3::new(r.min + delta, r.max + delta)),
                        CollisionFilter::ALL,
                        mode,
                        |k| {
                            let tri =
                                mesh.indices()[k as usize].map(|i| mesh.vertices()[i as usize]);
                            fraction = toi(support, ta, &tri, tb, d, fraction);
                        },
                    );
                }
                if fraction < previous {
                    impact = Some((id, sh.id));
                }
            };
            self.inactive
                .snapshot()
                .query_aabb_with(area, da.filter, mode, &mut test);
            self.s.chunks.visit(area, da.filter, mode, test);
        }
        if let Some((moving, target)) = impact {
            v.delta_pos = d * fraction;
            let a = self.s.shape(moving)?;
            let bsh = self.s.shape(target)?;
            let da = a.data();
            let db = bsh.data();
            let mut ta = pose(b, b.position, da);
            ta.p += v.delta_pos;
            let tb = pose(self.s.sim(self.s.slot(bsh.owner)?), b.position, db);
            let manifold = geom::collide_shapes_3d(
                &da.shape,
                ta,
                &db.shape,
                tb,
                0.0001,
                self.s.config.simd_mode,
            );
            if manifold.point_count > 0 {
                let n = manifold.normal;
                let speed = n.dot(v.lin_vel);
                let inv = mask(Vec3::splat(b.inv_mass), self.s.slot(b.id)?.locked_axes().0);
                let response = product(inv, n);
                let mass = n.dot(response);
                if speed > 0.0 && mass > 0.0 {
                    let e = if speed > self.s.config.restitution_threshold {
                        max_f32(da.restitution, db.restitution)
                    } else {
                        0.0
                    };
                    let impulse = (1.0 + e) * speed / mass;
                    v.lin_vel -= response * impulse;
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
        }
        Ok(())
    }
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
