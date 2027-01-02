use super::*;

// Box SAT starts with the relative face tests. Meshes use their local QBVH
// and infinite planes have no finite bounds to compare against a hull.
pub(super) fn uses_local_hull_aabb(a: &Shape3d, b: &Shape3d) -> bool {
    !matches!((a, b), (Shape3d::Box(_), Shape3d::Box(_)))
        && !matches!(a, Shape3d::HalfSpace(_) | Shape3d::TriMesh(_))
        && !matches!(b, Shape3d::HalfSpace(_) | Shape3d::TriMesh(_))
}

// Each block owns a contiguous run of canonical keys, independent of SIMD
// width and worker count. Persistent warm starts can refresh independently.
// Only the ordered merge touches the island graph or publishes events.
pub(super) const BLOCK: usize = 32;
pub(super) const BLOCK_STRIDE: usize = BLOCK * 8;
#[derive(Default)]
pub(in crate::world) struct NarrowBlock {
    pub(super) persistent: bool,
    pub(super) recycled_boxes: usize,
    pub(super) boxes: Vec<Option<BoxMemo>>,
    pub(super) axes: Vec<Option<AxisEntry>>,
    pub(super) patches: Vec<Manifold3d>,
    pub(super) has_mesh: bool,
    pub(super) has_sensor: bool,
    pub(super) has_sleep: bool,
    pub(super) has_multi_manifold: bool,
    pub(super) seam_target: Option<ShapeId>,
    pub(super) multi_seam_targets: bool,
    pub(super) seams: Vec<(PairKey, ShapeId, ShapeId, bool)>,
    pub(in crate::world) manifolds: Vec<Manifold3d>,
    pub(super) mesh: Vec<Manifold3d>,
    pub(super) predictions: Vec<[Vec3; 2]>,
    pub(super) mesh_scratch: geom::manifold::MeshContactScratch3d,
    // Slots follow the canonical block keys, regardless of worker assignment.
    pub(super) triangle_cache: Vec<Option<([ShapeId; 2], geom::trimesh::MeshCandidateCache3d)>>,
    pub(in crate::world) hits: Vec<(PairKey, usize)>,
    // Canonical (hit, first patch) within this block. Both fit in a byte.
    pub(in crate::world) hooked_hits: Vec<(u8, u8)>,
    pub(super) tight: usize,
    pub(super) box_nanos: u64,
    pub(super) box_pairs: usize,
    pub(super) penetration: f32,
    pub(super) error: Option<PhysicsError>,
}

#[inline(always)]
fn sort4_points(pts: &mut [geom::ManifoldPoint3d; 4]) {
    #[inline(always)]
    fn cmp_swap(pts: &mut [geom::ManifoldPoint3d; 4], i: usize, j: usize) {
        if pts[i].feature_id > pts[j].feature_id {
            pts.swap(i, j);
        }
    }
    cmp_swap(pts, 0, 2);
    cmp_swap(pts, 1, 3);
    cmp_swap(pts, 0, 1);
    cmp_swap(pts, 2, 3);
    cmp_swap(pts, 1, 2);
}
pub(super) fn is_touching(m: &Manifold3d, persisted: bool) -> bool {
    let limit = if persisted { 1e-5 } else { 0. };
    m.points().iter().any(|p| p.separation <= limit)
}
impl NarrowBlock {
    #[inline(always)]
    fn store_axis(&mut self, slot: usize, axis: AxisEntry) {
        if self.axes.len() < BLOCK {
            self.axes.resize(BLOCK, None);
        }
        self.axes[slot] = Some(axis);
    }

    pub(super) fn axis(&self, slot: usize, shapes: [ShapeId; 2]) -> AxisEntry {
        self.axes
            .get(slot)
            .copied()
            .flatten()
            .filter(|e| e.shapes == shapes)
            .unwrap_or(AxisEntry {
                shapes,
                hint: AxisHint::None,
                feature: HullFeature::None,
                pose_tag: None,
            })
    }

    // Validate *all* slots before mutating any warm state. For a slab the
    // canonical transfer greedily consumes the best aligned unused normal,
    // preferring the LAST tied slot. Prove that this permutation is identity.
    pub(super) fn persistent_pairs(
        &self,
        previous: &[Pair],
        contacts: &Contacts,
        anchor_tol_sq: f32,
    ) -> bool {
        if self.hits.len() != previous.len() || self.has_sensor || self.has_sleep {
            return false;
        }
        let mut start = 0;
        for (&(key, n), p) in self.hits.iter().zip(previous) {
            if key != p.key || n != p.count as usize || n == 0 {
                return false;
            }
            if n > 1 {
                let old = contacts.warm(p);
                for (i, m) in self.manifolds[start..start + n].iter().enumerate() {
                    let w = &old[i];
                    let dot = w.normal.dot(m.normal);
                    if dot <= 0.9
                        || old[i + 1..]
                            .iter()
                            .any(|other| other.normal.dot(m.normal) >= dot)
                        || w.count != m.point_count as usize
                        || m.points().iter().enumerate().any(|(j, p)| {
                            w.ids[j] != p.feature_id.0
                                || w.subshape_a[j] != p.subshape_a
                                || w.subshape_b[j] != p.subshape_b
                                || (w.anchors[j][0] - p.local_anchor_a).length_squared()
                                    > anchor_tol_sq
                                || (w.anchors[j][1] - p.local_anchor_b).length_squared()
                                    > anchor_tol_sq
                        })
                    {
                        return false;
                    }
                }
            }
            start += n;
        }
        true
    }
    pub(super) fn refresh(
        &self,
        start: usize,
        pairs: &mut [Pair],
        transitions: &mut [bool],
        transfers: &mut usize,
        anchor_tol_sq: f32,
    ) -> bool {
        let mut any_changed = false;
        let mut cursor = 0;
        for (i, p) in pairs.iter_mut().enumerate() {
            let ordinal = cursor;
            p.start = start + cursor;
            cursor += p.count as usize;
            let ms = &self.manifolds[ordinal..cursor];
            let touching = ms
                .iter()
                .any(|m| is_touching(m, p.touching && p.sensor.is_none()));
            let changed = touching != p.touching;
            transitions[i] = changed;
            any_changed |= changed;
            p.touching = touching;
            if let Storage::Inline1(w) = &mut p.storage {
                let old = *w;
                *transfers += migrate_warm(
                    ::core::slice::from_ref(&old),
                    ms,
                    ::core::slice::from_mut(w),
                    anchor_tol_sq,
                    |_| self.prediction(ordinal),
                );
            }
        }
        any_changed
    }
    // Compute after welding and hook compaction, so slab and inline paths use identical ordinals.
    pub(super) fn predict_anchors<P: WorldPos3>(&mut self, s: &State<P>, dt: f32) -> Res {
        self.predictions.clear();
        if !self.has_mesh {
            return Ok(());
        }
        for &(key, count) in &self.hits {
            let (x, y) = key.shapes();
            let (a, b) = (s.by_index(x), s.by_index(y));
            let mut shift = [Vec3::ZERO; 2];
            for (side, surface, mover) in [(0, a, b), (1, b, a)] {
                if matches!(
                    surface.data().shape.baked(),
                    Shape3d::TriMesh(_) | Shape3d::HeightField(_) | Shape3d::Voxels(_)
                ) {
                    let slot = s.slot(surface.owner)?;
                    let relative = s.state(s.slot(mover.owner)?).lin_vel - s.state(slot).lin_vel;
                    let q = s.sim(slot).rotation * surface.data().local_transform.q;
                    shift[side] = q.inv_rotate(relative * dt);
                }
            }
            self.predictions
                .resize(self.predictions.len() + count, shift);
        }
        Ok(())
    }
    pub(super) fn prediction(&self, i: usize) -> [Vec3; 2] {
        self.predictions.get(i).copied().unwrap_or_default()
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn collide<P: WorldPos3>(
        &mut self,
        s: &State<P>,
        keys: &[PairKey],
        hull_bounds: Option<&HullBounds>,
        cached: bool,
        awake_rots: &[Mat3],
        static_tree: &Bvh4Tree3d,
        suppressed: &[(BodyId, BodyId)],
        prefiltered: bool,
        filter: &dyn PureParallelContactFilter,
        clock: Option<fn() -> u64>,
        dt: f32,
    ) -> Res {
        self.hits.clear();
        self.hooked_hits.clear();
        self.has_mesh = false;
        self.seams.clear();
        self.has_sensor = false;
        self.has_sleep = false;
        self.has_multi_manifold = false;
        self.seam_target = None;
        self.multi_seam_targets = false;
        self.tight = 0;
        self.box_nanos = 0;
        self.box_pairs = 0;
        self.recycled_boxes = 0;
        self.penetration = 0.;
        self.manifolds.clear();
        let mode = s.config.simd_mode;
        let mut previous = None;
        let mut first_pose = None;
        let mut rotation = geom::manifold::BoxRotation::default();
        for (slot, &key) in keys.iter().enumerate() {
            let (x, y) = key.shapes();
            let (a, c) = (s.by_index(x), s.by_index(y));
            let (da, dc) = (a.data(), c.data());
            let owners = (a.owner, c.owner);
            let (sa, sc, ba, bc, excluded) = match previous {
                Some((saved, pair)) if saved == owners => pair,
                _ => {
                    let (sa, sc) = (s.slot(a.owner)?, s.slot(c.owner)?);
                    let excluded = !prefiltered && s.excludes_pair(a.owner, c.owner, suppressed);
                    let pair = (sa, sc, s.sim(sa), s.sim(sc), excluded);
                    previous = Some((owners, pair));
                    pair
                }
            };
            let sensor = da.is_sensor.then_some(0).or(dc.is_sensor.then_some(1));
            if (sensor.is_none()
                && sa.body_type() != BodyType::Dynamic
                && sc.body_type() != BodyType::Dynamic)
                || excluded
                || (!prefiltered && !da.filter.matches(dc.filter))
                || !filter.should_collide(a.id, a.owner, da.user_data, c.id, c.owner, dc.user_data)
            {
                continue;
            }
            let (anchor, ta) = match first_pose {
                Some((id, frame)) if id == x => frame,
                _ => {
                    let anchor = contact_origin(ba, da, bc, dc);
                    let frame = (anchor, pose(ba, anchor, da));
                    if !matches!(da.shape.baked(), Shape3d::HalfSpace(_)) {
                        first_pose = Some((x, frame));
                    }
                    frame
                }
            };
            let tc = pose(bc, anchor, dc);
            let limit = if sensor.is_some() {
                0.0
            } else {
                s.config.speculative_distance
            };
            let (left, right) = (da.shape.baked(), dc.shape.baked());
            if left.is_empty() || right.is_empty() {
                continue;
            }
            let skip_hull_aabb = !P::DOUBLE
                && (matches!(left, Shape3d::ConvexHull(_))
                    || matches!(right, Shape3d::ConvexHull(_)));
            if !skip_hull_aabb && uses_local_hull_aabb(left, right) {
                // Work in the same rebased coordinates as geometry (including f64 worlds).
                let bounds = |shape: &Shape3d, tf, id: u32| {
                    if let (Some(cache), Shape3d::ConvexHull(h)) = (hull_bounds, shape) {
                        let (epoch, slot) = cache.slots[id as usize];
                        let (owner, bounds) = cache.active[slot as usize];
                        debug_assert_eq!((epoch, owner), (cache.epoch, id));
                        h.finish_aabb(tf, bounds)
                    } else {
                        shape.compute_aabb(tf)
                    }
                };
                let aabb = bounds(left, ta, x);
                let pad = Vec3::splat(limit);
                if !Aabb3::new(aabb.min - pad, aabb.max + pad).intersects(bounds(right, tc, y)) {
                    continue;
                }
            }
            self.tight += 1;
            let start = self.manifolds.len();
            let options = |flip: bool| {
                let (mover, target, body) = if flip { (sc, sa, bc) } else { (sa, sc, ba) };
                ShapeQueryOptions3d {
                    active_edge_movement_direction: (body.motion.enhanced_edges
                        && mover.body_type() == BodyType::Dynamic)
                        .then(|| (s.state(mover).lin_vel - s.state(target).lin_vel) * dt),
                    ..Default::default()
                }
            };
            // The single-pair preflight block has no pass scratch and must
            // neither consume nor publish SAT hints or raw box patches.
            let ids = [a.id, c.id];
            match (left, right) {
                (Shape3d::HalfSpace(_), _) | (_, Shape3d::HalfSpace(_)) => {
                    let flip = matches!(left, Shape3d::HalfSpace(_));
                    let (body, desc, ground, plane) = if flip {
                        (bc, dc, ba, da)
                    } else {
                        (ba, da, bc, dc)
                    };
                    let origin = query::instance(body, desc);
                    let local_plane = planes::relative(ground, plane, origin).ok_or(BAD)?;
                    let tf = query::relative_instance(body, desc, origin);
                    let mut m = geom::collide_shape_3d(
                        &desc.shape,
                        tf,
                        &local_plane,
                        Transform3::IDENTITY,
                        limit,
                        mode,
                    );
                    if m.point_count != 0 {
                        let surface = query::relative_instance(ground, plane, origin);
                        for p in &mut m.points[..m.point_count as usize] {
                            p.local_anchor_b = surface.q.inv_rotate(p.local_anchor_b - surface.p);
                            p.point += origin.sub_to_f32(anchor);
                        }
                        self.manifolds.push(if flip { m.flip() } else { m });
                    }
                }
                (Shape3d::TriMesh(mesh), other) | (other, Shape3d::TriMesh(mesh)) => {
                    self.has_mesh = true;
                    let flip = matches!(left, Shape3d::TriMesh(_));
                    let (query, surface) = if flip { (tc, ta) } else { (ta, tc) };
                    let opts = options(flip);
                    if opts.active_edge_movement_direction.is_some() {
                        geom::manifold::collide_surface_3d_with_options_and_scratch(
                            other,
                            query,
                            if flip { left } else { right },
                            surface,
                            limit,
                            opts,
                            mode,
                            &mut self.mesh_scratch,
                            &mut self.mesh,
                        );
                        self.manifolds.extend(
                            self.mesh
                                .iter()
                                .copied()
                                .map(|m| if flip { m.flip() } else { m }),
                        );
                    } else {
                        if self.triangle_cache.len() <= slot {
                            self.triangle_cache.resize_with(BLOCK, || None);
                        }
                        let ids = [a.id, c.id];
                        let (saved, cache) = self.triangle_cache[slot]
                            .get_or_insert_with(|| (ids, Default::default()));
                        if *saved != ids {
                            *saved = ids;
                            *cache = Default::default();
                        }
                        cache.bind_patch_slot(slot as u8);
                        geom::manifold::visit_cached_trimesh_3d_with_scratch(
                            other,
                            query,
                            mesh,
                            surface,
                            limit,
                            mode,
                            cache,
                            &mut self.mesh_scratch,
                            |m| self.manifolds.push(if flip { m.flip() } else { m }),
                        );
                    }
                }
                (m @ (Shape3d::HeightField(_) | Shape3d::Voxels(_)), other) => {
                    self.has_mesh = true;
                    if let Some(patch) = flat_grid(
                        da,
                        ta,
                        other,
                        tc,
                        limit,
                        true,
                        mode,
                        &mut self.mesh_scratch,
                        &mut self.mesh,
                    ) {
                        self.manifolds.push(patch);
                    } else {
                        geom::manifold::collide_surface_3d_with_options_and_scratch(
                            other,
                            tc,
                            m,
                            ta,
                            limit,
                            options(true),
                            mode,
                            &mut self.mesh_scratch,
                            &mut self.mesh,
                        );
                        self.manifolds
                            .extend(self.mesh.iter().copied().map(Manifold3d::flip));
                    }
                }
                (other, m @ (Shape3d::HeightField(_) | Shape3d::Voxels(_))) => {
                    self.has_mesh = true;
                    if let Some(patch) = flat_grid(
                        dc,
                        tc,
                        other,
                        ta,
                        limit,
                        false,
                        mode,
                        &mut self.mesh_scratch,
                        &mut self.mesh,
                    ) {
                        self.manifolds.push(patch);
                    } else {
                        geom::manifold::collide_surface_3d_with_options_and_scratch(
                            other,
                            ta,
                            m,
                            tc,
                            limit,
                            options(false),
                            mode,
                            &mut self.mesh_scratch,
                            &mut self.mesh,
                        );
                        self.manifolds.extend_from_slice(&self.mesh);
                    }
                }
                (Shape3d::Box(a), Shape3d::Box(b)) => {
                    let mut axis = self.axis(slot, ids);
                    let has_memo =
                        cached && self.boxes.get(slot).and_then(Option::as_ref).is_some();
                    let both_stationary = cached && stationary(s, sa) && stationary(s, sc);
                    let (tag, repeated, key) = if has_memo || both_stationary {
                        let tag = pose_tag(ta, tc);
                        let repeated = axis.pose_tag == Some(tag);
                        let admit = repeated || (axis.pose_tag.is_none() && both_stationary);
                        let key = admit.then(|| BoxKey {
                            shapes: [box_bits(a.half_extents, ta), box_bits(b.half_extents, tc)],
                            limit: limit.to_bits(),
                            mode,
                        });
                        (Some(tag), repeated, key)
                    } else {
                        (None, false, None)
                    };
                    let m = if repeated
                        && let Some(key) = key
                        && let Some(saved) = self.boxes.get(slot).and_then(Option::as_ref)
                        && saved.key == key
                    {
                        self.recycled_boxes += 1;
                        if saved.has_patch {
                            self.patches[slot]
                        } else {
                            Manifold3d::default()
                        }
                    } else {
                        let m = if ta.q.x == 0.
                            && ta.q.y == 0.
                            && tc.q.x == 0.
                            && tc.q.y == 0.
                            && let Some(patch) = aligned_faces(left, ta, right, tc, limit)
                        {
                            axis.hint = AxisHint::None;
                            patch
                        } else {
                            rotation.set_matrices(
                                cached_mat3(sa, da, ta.q, awake_rots),
                                cached_mat3(sc, dc, tc.q, awake_rots),
                            );
                            let begin = clock.map_or(0, |now| now());
                            let mut m = general_contact(
                                left,
                                ta,
                                right,
                                tc,
                                limit,
                                mode,
                                &mut axis.hint,
                                &mut rotation,
                            );
                            if let Some(now) = clock {
                                self.box_nanos += now().saturating_sub(begin);
                                self.box_pairs += 1;
                            }
                            if m.point_count == 4 {
                                sort4_points(&mut m.points);
                            }
                            m
                        };
                        if cached {
                            axis.pose_tag = tag;
                            self.store_axis(slot, axis);
                            if let Some(key) = key {
                                if self.boxes.len() < BLOCK {
                                    self.boxes.resize(BLOCK, None);
                                }
                                let has_patch = m.point_count != 0;
                                self.boxes[slot] = Some(BoxMemo { key, has_patch });
                                if has_patch {
                                    self.save_patch(slot, m);
                                }
                            } else if has_memo && let Some(old) = self.boxes.get_mut(slot) {
                                *old = None;
                            }
                        }
                        m
                    };
                    if m.point_count != 0 {
                        self.manifolds.push(m);
                    }
                }
                (Shape3d::ConvexHull(_), Shape3d::ConvexHull(_) | Shape3d::Box(_))
                | (Shape3d::Box(_), Shape3d::ConvexHull(_)) => {
                    let mut axis = self.axis(slot, ids);
                    let m =
                        if let (Shape3d::ConvexHull(ha), Shape3d::ConvexHull(hb)) = (left, right) {
                            geom::manifold::collide_hulls_direct(
                                ha,
                                ta,
                                hb,
                                tc,
                                limit,
                                mode,
                                &mut axis.hint,
                                &mut axis.feature,
                            )
                        } else {
                            geom::manifold::collide_hulls_cached(
                                left,
                                ta,
                                right,
                                tc,
                                limit,
                                mode,
                                &mut axis.hint,
                                &mut axis.feature,
                            )
                        };
                    if cached {
                        self.store_axis(slot, axis);
                    }
                    if m.point_count != 0 {
                        self.manifolds.push(m);
                    }
                }
                _ => {
                    let mut m = geom::collide_shapes_3d(left, ta, right, tc, limit, mode);
                    if m.point_count == 4
                        && (matches!(left, Shape3d::Cylinder(_) | Shape3d::TaperedCylinder(_))
                            || matches!(right, Shape3d::Cylinder(_) | Shape3d::TaperedCylinder(_)))
                    {
                        // Cap clips are cyclic. Pair opposite rim witnesses to balance
                        // the torque of a normal load without changing feature IDs.
                        m.points.swap(1, 2);
                    }
                    if m.point_count != 0 {
                        self.manifolds.push(m);
                    }
                }
            }

            // A speculative witness segment cannot transmit load across a wall.
            if sensor.is_none()
                && sa.body_type() == BodyType::Dynamic
                && sc.body_type() == BodyType::Dynamic
                && (static_tree.leaf_count() != 0 || !s.chunks.entries.is_empty())
            {
                let (has_static, static_root) =
                    (static_tree.leaf_count() != 0, static_tree.root_bounds());
                let (has_chunks, chunks_root) =
                    (!s.chunks.entries.is_empty(), s.chunks.tree.root_bounds());
                for m in &mut self.manifolds[start..] {
                    let count = m.point_count as usize;
                    let mut segs = [None; 4];
                    let mut any_spec = false;
                    let mut combined = Aabb3::EMPTY;
                    for (i, slot) in segs.iter_mut().enumerate().take(count) {
                        let p = m.points[i];
                        if p.separation > 0. {
                            let x = ta.transform_point(p.local_anchor_a);
                            let y = tc.transform_point(p.local_anchor_b);
                            *slot = Some((x, y));
                            combined = combined.union(Aabb3::new(x.min(y), x.max(y)));
                            any_spec = true;
                        }
                    }
                    if !any_spec {
                        continue;
                    }
                    let area = Aabb3::from_f64_offset(combined, anchor);
                    let query_static = has_static && area.intersects(static_root);
                    let query_chunks = has_chunks && area.intersects(chunks_root);
                    if !query_static && !query_chunks {
                        continue;
                    }
                    let mut blocked = [false; 4];
                    let mut remaining = segs.iter().filter(|s| s.is_some()).count();
                    let mut test_wall = |j: u32| {
                        if remaining == 0 {
                            return;
                        }
                        let sh = s.by_index(j);
                        let d = sh.data();
                        if d.is_sensor || !d.filter.matches(dc.filter) {
                            return;
                        }
                        let Ok(slot) = s.slot(sh.owner) else {
                            return;
                        };
                        if slot.body_type() != BodyType::Static {
                            return;
                        }
                        let wall_pose = pose(s.sim(slot), anchor, d);
                        if let Shape3d::TriMesh(mesh) = d.shape.baked() {
                            let inv_q = wall_pose.q.conjugate();
                            let mut local_box = Aabb3::EMPTY;
                            for (i, seg) in segs.iter().enumerate().take(count) {
                                if !blocked[i]
                                    && let Some((x, y)) = *seg
                                {
                                    let lx = inv_q.rotate(x - wall_pose.p);
                                    let ly = inv_q.rotate(y - wall_pose.p);
                                    local_box = local_box.union(Aabb3::new(lx.min(ly), lx.max(ly)));
                                }
                            }
                            let scale = local_box.min.abs().max(local_box.max.abs()).length();
                            let pad = Vec3::splat(16. * f32::EPSILON * (1. + scale));
                            if !mesh.overlaps_local_aabb(
                                Aabb3::new(local_box.min - pad, local_box.max + pad),
                                mode,
                            ) {
                                return;
                            }
                        }
                        for (i, seg) in segs.iter().enumerate().take(count) {
                            if !blocked[i]
                                && let Some((x, y)) = *seg
                                && geom::raycast_shape_3d(
                                    &d.shape,
                                    wall_pose,
                                    Ray3d {
                                        origin: x,
                                        dir: y - x,
                                        max_t: 1.,
                                    },
                                    mode,
                                )
                                .is_some_and(|h| h.t > 0. && h.t < 1.)
                            {
                                blocked[i] = true;
                                remaining -= 1;
                            }
                        }
                    };
                    if query_static {
                        static_tree.query_aabb_with(area, da.filter, mode, &mut test_wall);
                    }
                    if query_chunks {
                        s.chunks.visit(area, da.filter, mode, &mut test_wall);
                    }
                    let mut n = 0;
                    for i in 0..count {
                        if !blocked[i] {
                            m.points[n] = m.points[i];
                            n += 1;
                        }
                    }
                    m.point_count = n as u8;
                }
                let mut write = start;
                for read in start..self.manifolds.len() {
                    if self.manifolds[read].point_count != 0 {
                        if read != write {
                            self.manifolds[write] = self.manifolds[read];
                        }
                        write += 1;
                    }
                }
                self.manifolds.truncate(write);
            }
            let count = self.manifolds.len() - start;
            if count > 8 {
                return Err(PhysicsError::CapacityExceeded);
            }
            if count > 0 {
                if !s.ids.compounds.0.is_empty() {
                    for (side, sh) in [a, c].into_iter().enumerate() {
                        if sh.data().shape.is_concave() {
                            continue;
                        }
                        if let Some(child) = s.ids.compounds.child(sh.id) {
                            for m in &mut self.manifolds[start..] {
                                for p in m.points_mut() {
                                    if side == 0 {
                                        p.subshape_a = child;
                                    } else {
                                        p.subshape_b = child;
                                    }
                                }
                            }
                        }
                    }
                }
                for m in &mut self.manifolds[start..] {
                    let p = m.points[0];
                    m.subshape_materials = [
                        contact_material(da, p.subshape_a),
                        contact_material(dc, p.subshape_b),
                    ];
                    for p in m.points() {
                        self.penetration = max_f32(self.penetration, -p.separation);
                    }
                }
                if sensor.is_some() {
                    self.has_sensor = true;
                } else {
                    if da.enable_contact_hooks || dc.enable_contact_hooks {
                        const { assert!(BLOCK_STRIDE <= 256) };
                        self.hooked_hits.push((self.hits.len() as u8, start as u8));
                    }
                    if sa.set_index >= FIRST_SLEEPING_SET || sc.set_index >= FIRST_SLEEPING_SET {
                        self.has_sleep = true;
                    }
                    if count != 1 {
                        self.has_multi_manifold = true;
                    }
                    for (target, query, slot, flip) in [(a, c, sa, true), (c, a, sc, false)] {
                        if slot.body_type() != BodyType::Dynamic
                            && matches!(
                                target.data().shape.baked(),
                                Shape3d::HeightField(_)
                                    | Shape3d::Voxels(_)
                                    | Shape3d::HalfSpace(_)
                                    | Shape3d::TriMesh(_)
                                    | Shape3d::ConvexHull(_)
                                    | Shape3d::Box(_)
                            )
                        {
                            self.multi_seam_targets |= count > 1
                                && matches!(target.data().shape.baked(), Shape3d::TriMesh(_));
                            match self.seam_target {
                                None => self.seam_target = Some(target.id),
                                Some(first) if first != target.id => {
                                    self.multi_seam_targets = true;
                                }
                                _ => {}
                            }
                            self.seams.push((key, query.id, target.id, flip));
                        }
                    }
                }
                self.hits.push((key, count));
            }
        }
        Ok(())
    }
}

fn cached_mat3(slot: BodySlot, desc: &ShapeDesc3d, q: Quat, awake_rots: &[Mat3]) -> Mat3 {
    if q == Quat::IDENTITY {
        Mat3::IDENTITY
    } else if desc.local_transform.q == Quat::IDENTITY && slot.set_index == SET_AWAKE {
        awake_rots
            .get(slot.local_index as usize)
            .copied()
            .unwrap_or_else(|| Mat3::from_quat(q))
    } else {
        Mat3::from_quat(q)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn general_contact(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    hint: &mut AxisHint,
    rotation: &mut geom::manifold::BoxRotation,
) -> Manifold3d {
    if let (Shape3d::Box(x), Shape3d::Box(y)) = (a, b) {
        let m = geom::manifold::collide_boxes_cached(*x, ta, *y, tb, limit, hint, rotation);
        // For coplanar co-rotated boxes, clipping can round a boundary witness
        // away in one reference frame. Check the opposite face before rejecting it.
        if m.point_count == 0 && ta.q == tb.q && ta.q != Quat::IDENTITY {
            return geom::manifold::collide_boxes_3d_direct(*y, tb, *x, ta, limit).flip();
        }
        return m;
    }
    geom::collide_shapes_3d(a, ta, b, tb, limit, mode)
}

// Boxes extruded along a common Z axis reduce to planar SAT and a Z interval.
// For opposing local Y faces, clip the incident edge once and duplicate its
// endpoints along the extrusion. Compute both Z intervals in their own frames
// so a large support cannot round away the symmetry of the smaller box.
pub(super) fn extruded_faces(
    a: Vec3,
    ta: Transform3,
    b: Vec3,
    tb: Transform3,
    limit: f32,
) -> Option<Manifold3d> {
    if ta.q.x != 0. || ta.q.y != 0. || tb.q.x != 0. || tb.q.y != 0. {
        return None;
    }
    let d = tb.p - ta.p;
    let t = ta.q.inv_rotate(d);
    let r = ta.q.inv_rotate(tb.q.rotate(Vec3::X));
    if r.x <= r.y.abs() {
        return None;
    }
    // Use the same columns and dot-product order as box SAT on both faces.
    let ry = ta.q.inv_rotate(tb.q.rotate(Vec3::Y));
    let u = Vec3::new(-t.dot(r), -t.dot(ry), -t.z);
    let za = t.z.abs() - a.z - b.z;
    let gx = t.x.abs() - a.x - (r.x.abs() * b.x + ry.x.abs() * b.y);
    let gy = t.y.abs() - a.y - (r.y.abs() * b.x + ry.y.abs() * b.y);
    let hx = u.x.abs() - b.x - (r.x.abs() * a.x + r.y.abs() * a.y);
    let hy = u.y.abs() - b.y - (ry.x.abs() * a.x + ry.y.abs() * a.y);
    let best = max_f32(max_f32(gx, gy), max_f32(hx, hy));
    let band = 16. * f32::EPSILON * (a.x + a.y + a.z + b.x + b.y + b.z + limit);
    if [za, gx, gy, hx, hy]
        .iter()
        .any(|gap| (*gap - limit).abs() <= band)
    {
        return None;
    }
    if za > limit {
        return Some(Default::default());
    }
    if best > limit {
        return Some(Default::default());
    }
    if za >= best || za >= 0. || gx >= best || hx >= best {
        return None;
    }
    let swap = hy > gy + 1e-6;
    let (h, k, tr, c, s) = if swap {
        (b, a, tb, u, -r.y)
    } else {
        (a, b, ta, t, r.y)
    };
    let sign = if c.y > 0. { 1. } else { -1. };
    let x = c.x + s * sign * k.y;
    let lo = max_f32(-k.x, (-h.x - x) / r.x);
    let hi = min_f32(k.x, (h.x - x) / r.x);
    if lo >= hi {
        return None;
    }
    let n = tr.q.rotate(Vec3::Y * sign);
    let mut m = Manifold3d {
        normal: if swap { -n } else { n },
        point_count: 4,
        ..Default::default()
    };
    // Canonical local face codes for +Y/-Y and -Y/+Y in input order.
    let face = if (sign > 0.) != swap {
        8 * 3 + 2
    } else {
        8 * 2 + 3
    };
    let rx_ky_hy = r.x * k.y + h.y;
    let gap_lo = (c.y + s * lo) * sign - rx_ky_hy;
    let gap_hi = (c.y + s * hi) * sign - rx_ky_hy;
    if gap_lo > limit || gap_hi > limit {
        return None;
    }
    let z0 = [max_f32(-a.z, d.z - b.z), max_f32(-b.z, -d.z - a.z)];
    let z1 = [min_f32(a.z, d.z + b.z), min_f32(b.z, -d.z + a.z)];
    let z_first = [z0[usize::from(swap)], z1[usize::from(swap)]];
    let z_second = [z0[usize::from(!swap)], z1[usize::from(!swap)]];
    let from_a = geom::manifold::box_corner_from_a([a.x, a.y, a.z], 2, [b.x, b.y, b.z], 2);
    let sign_hy = sign * h.y;
    let neg_sign_ky = -sign * k.y;
    // Since `tr.q` is a pure Z rotation (`x == 0, y == 0`), rotating a point
    // leaves Z unchanged and depends only on (x, y). Compute once per edge end.
    let rot_lo = tr.q.rotate(Vec3::new(x + r.x * lo, sign_hy, 0.));
    let rot_hi = tr.q.rotate(Vec3::new(x + r.x * hi, sign_hy, 0.));
    let base_lo = tr.p + rot_lo + n * (gap_lo * 0.5);
    let base_hi = tr.p + rot_hi + n * (gap_hi * 0.5);
    for (i, p) in m.points.iter_mut().enumerate() {
        let zi = i & 1;
        let (q, gap, base_pt) = if i < 2 {
            (lo, gap_lo, base_lo)
        } else {
            (hi, gap_hi, base_hi)
        };
        let first = Vec3::new(x + r.x * q, sign_hy, z_first[zi]);
        let second = Vec3::new(q, neg_sign_ky, z_second[zi]);
        (p.local_anchor_a, p.local_anchor_b) = if swap {
            (second, first)
        } else {
            (first, second)
        };
        p.separation = gap;
        p.point = Vec3::new(base_pt.x, base_pt.y, base_pt.z + z_first[zi]);
        p.feature_id = geom::FeatureId3d::box_corner(face, from_a, i as u8);
    }
    Some(m)
}

// A flat unperforated surface can support a box or cylinder cap with four
// stable witnesses. Interior diagonals must not perturb the paired normal rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn flat_grid(
    desc: &ShapeDesc3d,
    tf: Transform3,
    other: &Shape3d,
    t: Transform3,
    limit: f32,
    first: bool,
    mode: SimdMode,
    mesh_scratch: &mut geom::manifold::MeshContactScratch3d,
    scratch: &mut Vec<Manifold3d>,
) -> Option<Manifold3d> {
    if tf.q != Quat::IDENTITY || t.q != Quat::IDENTITY {
        return None;
    }
    let surface = desc.shape.baked();
    let center = t.p - tf.p;
    let (bounds, h, cap) = match (surface, other) {
        (Shape3d::HeightField(grid), Shape3d::Box(b)) if grid.is_planar_rectangle() => {
            (grid.local_aabb(), b.half_extents, false)
        }
        (Shape3d::Voxels(grid), _)
            if grid.is_filled()
                && grid.has_exposed_surface()
                && grid.boundary_halo().is_none_or(|h| {
                    h.faces()[2].iter().all(|&b| b == 0) && h.faces()[3].iter().all(|&b| b == 0)
                }) =>
        {
            let (h, cap) = match other {
                Shape3d::Box(b) => (b.half_extents, false),
                Shape3d::Cylinder(c) => (Vec3::new(c.radius, c.half_height, c.radius), true),
                _ => return None,
            };
            // Only replace triangles when the footprint is strictly inside one
            // horizontal face. Keep walls, rims and deep overlaps on the BVH path.
            let mut bounds = grid.local_aabb();
            let lo = center - h;
            let hi = center + h;
            if lo.x <= bounds.min.x
                || hi.x >= bounds.max.x
                || lo.z <= bounds.min.z
                || hi.z >= bounds.max.z
            {
                return None;
            }
            if center.y > bounds.max.y && lo.y > bounds.min.y + limit {
                bounds.min.y = bounds.max.y;
            } else if center.y < bounds.min.y && hi.y < bounds.max.y - limit {
                bounds.max.y = bounds.min.y;
            } else {
                return None;
            }
            (bounds, h, cap)
        }
        _ => return None,
    };
    let lo = (-h).max(bounds.min - center);
    let hi = h.min(bounds.max - center);
    let delta = center.y - bounds.min.y;
    let front = match surface {
        Shape3d::HeightField(grid)
            if grid.back_face_mode() == geom::BackFaceMode::IgnoreBackFaces =>
        {
            grid.scale().y.signum()
        }
        _ if delta < 0. => -1.,
        _ => 1.,
    };
    if delta * front < -h.y {
        return None;
    }
    let gap = delta * front - h.y;
    let near = (center - h) - bounds.min;
    let far = bounds.max - (center + h);
    if [near.x, near.z, far.x, far.z]
        .into_iter()
        .any(|side| side < 0.)
        || gap
            < -min_f32(
                min_f32(near.x, far.x) + 2. * h.x,
                min_f32(near.z, far.z) + 2. * h.z,
            )
        || gap > limit
    {
        return None;
    }
    let n = Vec3::Y * front;
    if [near.x, near.z, far.x, far.z].contains(&0.) {
        // A flush rim requires the full surface SAT. Preserve the four stable
        // support corners only after the general path confirms the plane.
        geom::manifold::collide_surface_3d_with_options_and_scratch(
            other,
            t,
            surface,
            tf,
            limit,
            geom::ShapeQueryOptions3d::default(),
            mode,
            mesh_scratch,
            scratch,
        );
        if scratch.is_empty()
            || scratch
                .iter()
                .any(|m| m.normal.dot(-n) < weld::FACE_ALIGN_COS)
        {
            return None;
        }
    }
    let mut m = Manifold3d {
        normal: if first { n } else { -n },
        point_count: 4,
        ..Default::default()
    };
    for (i, p) in m.points.iter_mut().enumerate() {
        let corner = if cap {
            [-Vec3::X, -Vec3::Z, Vec3::Z, Vec3::X][i] * h.x
        } else {
            Vec3::new(
                if i & 2 == 0 { lo.x } else { hi.x },
                0.,
                if i & 1 == 0 { lo.z } else { hi.z },
            )
        };
        let a = Vec3::new(center.x + corner.x, bounds.min.y, center.z + corner.z);
        let index = match surface {
            Shape3d::HeightField(grid) => {
                let x = ((a.x / grid.scale().x) as u32).min(grid.cols() - 2);
                let z = ((a.z / grid.scale().z) as u32).min(grid.rows() - 2);
                z * (grid.cols() - 1) + x
            }
            Shape3d::Voxels(grid) => {
                let [nx, ny, nz] = grid.dims();
                let size = grid.voxel_size();
                let x = ((a.x / size.x) as u32).min(nx - 1);
                let y = ((a.y / size.y) as u32).min(ny - 1);
                let z = ((a.z / size.z) as u32).min(nz - 1);
                (z * ny + y) * nx + x
            }
            _ => return None,
        };
        if first {
            p.subshape_a = index;
        } else {
            p.subshape_b = index;
        }
        let material = contact_material(desc, index);
        let id = &mut m.subshape_materials[usize::from(!first)];
        if i != 0 && *id != material {
            return None;
        }
        *id = material;
        let b = corner - n * h.y;
        (p.local_anchor_a, p.local_anchor_b) = if first { (a, b) } else { (b, a) };
        p.point = t.p + b - n * (0.5 * gap);
        p.separation = gap;
        p.feature_id = FeatureId3d::new(1, 0x7f, 0xf0 | i as u8, false);
    }
    Some(m)
}
// For parallel world-axis faces SAT reduces to three interval gaps. Keep
// edge/corner degeneracies on the general geometry path.
pub(super) fn aligned_faces(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
) -> Option<Manifold3d> {
    let (Shape3d::Box(a), Shape3d::Box(b)) = (a, b) else {
        return None;
    };
    if ta.q != Quat::IDENTITY || tb.q != Quat::IDENTITY {
        return extruded_faces(a.half_extents, ta, b.half_extents, tb, limit);
    }
    let (a, b) = (a.half_extents, b.half_extents);
    let d = tb.p - ta.p;
    let gaps = d.abs() - (a + b);
    let (axis, u, v, face) = if gaps.x >= gaps.y && gaps.x >= gaps.z {
        (Vec3::X, Vec3::Y, Vec3::Z, 0)
    } else if gaps.y >= gaps.z {
        (Vec3::Y, Vec3::Z, Vec3::X, 1)
    } else {
        (Vec3::Z, Vec3::X, Vec3::Y, 2)
    };
    let gap = axis.dot(gaps);
    if gap > limit {
        return Some(Default::default());
    }
    let lo = (-a).max(d - b);
    let hi = a.min(d + b);
    let span = hi - lo;
    if span.dot(u) <= 0.0 || span.dot(v) <= 0.0 {
        return None;
    }
    let n = if axis.dot(d) < 0. { -axis } else { axis };
    let mut m = Manifold3d {
        normal: n,
        point_count: 4,
        ..Default::default()
    };
    let lo_b = (-b).max(-d - a);
    let hi_b = b.min(-d + a);
    let na = product(n, a);
    let nb = product(n, b);
    let half_gap_n = n * (gap * 0.5);
    let from_a = geom::manifold::box_corner_from_a(
        [a.x, a.y, a.z],
        usize::from(face) * 2,
        [b.x, b.y, b.z],
        usize::from(face) * 2,
    );
    let face_code = 8 * (2 * face + u8::from(n == axis)) + (2 * face + u8::from(n != axis));
    for (i, p) in m.points.iter_mut().enumerate() {
        let tangent = u * u.dot(if i & 1 == 0 { lo } else { hi })
            + v * v.dot(if i & 2 == 0 { lo } else { hi });
        p.local_anchor_a = tangent + na;
        p.local_anchor_b = u * u.dot(if i & 1 == 0 { lo_b } else { hi_b })
            + v * v.dot(if i & 2 == 0 { lo_b } else { hi_b })
            - nb;
        p.point = ta.p + p.local_anchor_a + half_gap_n;
        p.separation = gap;
        p.feature_id = geom::FeatureId3d::box_corner(face_code, from_a, i as u8);
    }
    Some(m)
}

// Greedily take the last best-aligned unused patch. The single-patch fast path
// preserves transient reports only when all four witnesses stay in order.
pub(super) fn migrate_warm(
    old: &[Warm],
    manifolds: &[Manifold3d],
    out: &mut [Warm],
    anchor_tol_sq: f32,
    prediction: impl Fn(usize) -> [Vec3; 2],
) -> usize {
    if let ([previous], [m], [next]) = (old, manifolds, &mut *out)
        && previous.normal.dot(m.normal) > 0.9
        && same_quad(previous, m)
    {
        *next = *previous;
        next.set_geometry(m);
        return 0;
    }
    let mut used = 0u8;
    let mut transfers = 0;
    for (ordinal, (m, next)) in manifolds.iter().zip(out).enumerate() {
        *next = Warm::default();
        if let Some((index, previous)) = old
            .iter()
            .enumerate()
            .filter(|(i, w)| used & (1 << i) == 0 && w.normal.dot(m.normal) > 0.9)
            .max_by(|(_, a), (_, b)| a.normal.dot(m.normal).total_cmp(&b.normal.dot(m.normal)))
        {
            used |= 1 << index;
            next.slide = previous.slide;
            next.roll = previous.roll;
            next.spin = previous.spin;
            next.last_h = previous.last_h;
            transfer_loads(previous, m, next, prediction(ordinal), anchor_tol_sq);
            if transferred_seam(previous, m, next)
                || old.len() != manifolds.len() && next.lambda.iter().any(|&l| l > 0.)
            {
                transfers += 1;
            }
        }
        next.set_geometry(m);
    }
    transfers
}
fn same_quad(old: &Warm, m: &Manifold3d) -> bool {
    old.count == 4 && m.point_count == 4 && old.ids == m.points.map(|p| p.feature_id.0)
}

// Match persistent topological feature IDs first (Box2D v3 / Box3D contract so sliding and
// rolling contacts keep warm-start loads past 5 mm/tick), then fall back to local witness
// proximity only for unmatched points under an unchanged normal.
pub(super) fn transferred_seam(old: &Warm, m: &Manifold3d, new: &Warm) -> bool {
    m.points().iter().enumerate().any(|(i, p)| {
        new.lambda[i] > 0.
            && !(0..old.count)
                .any(|j| [old.subshape_a[j], old.subshape_b[j]] == [p.subshape_a, p.subshape_b])
    })
}
pub(super) fn transfer_loads(
    old: &Warm,
    m: &Manifold3d,
    new: &mut Warm,
    shift: [Vec3; 2],
    anchor_tol_sq: f32,
) {
    if same_quad(old, m) {
        new.lambda = old.lambda;
        return;
    }
    let mut used = 0u8;
    let mut matched = 0u8;
    for (i, p) in m.points().iter().enumerate() {
        if let Some(j) =
            (0..old.count).find(|&j| used & (1 << j) == 0 && old.ids[j] == p.feature_id.0)
        {
            used |= 1 << j;
            matched |= 1 << i;
            new.lambda[i] = old.lambda[j];
        }
    }
    if old.normal.dot(m.normal) < 0.999 || used.count_ones() as usize == old.count {
        return;
    }
    for (i, p) in m.points().iter().enumerate() {
        if matched & (1 << i) != 0 {
            continue;
        }
        let mut best = anchor_tol_sq;
        let mut index = None;
        for (j, [x, y]) in old.anchors[..old.count].iter().enumerate() {
            let dist = max_f32(
                (*x - p.local_anchor_a).length_squared(),
                (*y - p.local_anchor_b).length_squared(),
            );
            let dist = if old.subshape_a[j] != p.subshape_a || old.subshape_b[j] != p.subshape_b {
                min_f32(
                    dist,
                    max_f32(
                        (*x + shift[0] - p.local_anchor_a).length_squared(),
                        (*y + shift[1] - p.local_anchor_b).length_squared(),
                    ),
                )
            } else {
                dist
            };
            if used & (1 << j) == 0 && dist < best {
                best = dist;
                index = Some(j)
            }
        }
        if let Some(j) = index {
            used |= 1 << j;
            new.lambda[i] = old.lambda[j];
        }
    }
}

pub(super) type SeamEntry = (ShapeId, ShapeId, u32, u32, bool);

pub(super) struct Seam {
    pub(super) target: ShapeId,
    pub(super) block: usize,
    pub(super) index: usize,
    pub(super) point: usize,
    pub(super) hit: ShapeCastHit3d,
    pub(super) material: u16,
    pub(super) layer: CollisionFilter,
    pub(super) tf: Transform3,
}
// Gather in the moving body's frame across all parallel blocks. A rim may
// be suppressed by a compatible neighboring surface, including a different
// triangle of the same mesh at a non-indexed T-junction.
pub(super) fn weld<P: WorldPos3>(
    s: &State<P>,
    blocks: &mut [NarrowBlock],
    mut overrides: Option<(&mut [Vec<u32>], &mut [SolverContact3d])>,
    entries: &mut Vec<SeamEntry>,
    items: &mut Vec<Seam>,
    dt: f32,
) -> Res<bool> {
    entries.clear();
    for (block, b) in blocks.iter().enumerate() {
        // Match by canonical pair after policy filtering. A rejected patch can
        // neither hide its neighbor nor shift another pair's seam indices.
        let mut seams = b.seams.iter().peekable();
        let mut start = 0;
        for &(key, count) in &b.hits {
            while seams.next_if(|s| s.0 < key).is_some() {}
            if let Some(&(_, mover, target, flip)) = seams.next_if(|s| s.0 == key) {
                for index in start..start + count {
                    entries.push((mover, target, block as u32, index as u32, flip));
                }
            }
            start += count;
        }
    }
    entries.sort_unstable_by_key(|&(mover, _, block, index, _)| (mover, block, index));
    let mut changed = false;
    for group in entries.chunk_by(|a, b| a.0 == b.0) {
        if group.len() < 2 {
            continue;
        }
        let mover = group[0].0;
        let query = s.shape(mover)?;
        let a = query.data();
        let mover_slot = s.slot(query.owner)?;
        let body = s.sim(mover_slot);
        let anchor = fixture_origin(body, a);
        let ta = pose(body, anchor, a);
        let radius = match a.shape.baked() {
            Shape3d::Sphere(ball) => ball.radius,
            _ => {
                let bounds = a.shape.compute_aabb(ta);
                (bounds.max - bounds.min).length() * 0.5
            }
        };
        let welder = ContactWelder {
            radius,
            movement: body
                .motion
                .enhanced_edges
                .then(|| s.state(mover_slot).lin_vel * dt),
        };
        items.clear();
        for &(_, target, block_u32, index_u32, flip) in group {
            let block = block_u32 as usize;
            let index = index_u32 as usize;
            let sh = s.shape(target)?;
            let d = sh.data();
            let tb = pose(s.sim(s.slot(sh.owner)?), anchor, d);
            let m = blocks[block].manifolds[index];
            let m = if flip { m.flip() } else { m };
            for point in (0..m.point_count as usize).rev() {
                if overrides
                    .as_ref()
                    .and_then(|(indices, pool)| pool.get(*indices[block].get(index)? as usize))
                    .is_some_and(|edit| edit.disabled_points & (1 << point) != 0)
                {
                    continue;
                }
                let Some(mut hit) = ShapeCastHit3d::from_manifold(&m, point, ta, tb, 0) else {
                    continue;
                };
                let p = m.points[point];
                hit.target_id = target.raw();
                hit.subshape = match d.shape.baked() {
                    Shape3d::HeightField(g) => {
                        // Keep the generating cell at a grid boundary, even when its neighbor is a hole.
                        let cell = p.subshape_b;
                        let x = cell % (g.cols() - 1);
                        let z = cell / (g.cols() - 1);
                        let side = u8::from(
                            p.local_anchor_b.x / g.scale().x - x as f32
                                > p.local_anchor_b.z / g.scale().z - z as f32,
                        );
                        let Some(id) = g.subshape_id(x, z, side) else {
                            continue;
                        };
                        id
                    }
                    Shape3d::Voxels(_) => p.subshape_b.saturating_mul(12),
                    _ => p.subshape_b,
                };
                if !ContactWelder::recover(&mut hit, &d.shape, tb) {
                    continue;
                }
                let material = subshape_material(d, hit.subshape);
                items.push(Seam {
                    target,
                    block,
                    index,
                    hit,
                    material,
                    layer: d.filter,
                    tf: tb,
                    point,
                });
            }
        }
        // `group` is sorted by `(block, index)` and points were pushed in reverse
        // index order, so `items` is already ordered by `(block, index, Reverse(point))`.
        for e in items.iter() {
            if items.iter().any(|f| {
                f.material == e.material
                    && f.layer == e.layer
                    && welder.hides(
                        f.hit,
                        e.hit,
                        (&s.by_index(f.target.index).data().shape, f.tf),
                        (&s.by_index(e.target.index).data().shape, e.tf),
                    )
            }) {
                let m = &mut blocks[e.block].manifolds[e.index];
                // Hook point masks refer to original slots. Preserve those slots
                // when only part of a patch disappears at the seam.
                if let Some((indices, pool)) = &mut overrides
                    && let Some(&slot) = indices[e.block].get(e.index)
                    && let Some(edit) = pool.get_mut(slot as usize)
                    && edit.disabled_points != 0
                {
                    edit.disabled_points |= 1 << e.point;
                    if !edit.solves() {
                        m.point_count = 0;
                    }
                } else {
                    m.points
                        .copy_within(e.point + 1..m.point_count as usize, e.point);
                    m.point_count -= 1;
                }
                changed = true;
            }
        }
    }
    if changed {
        for (i, block) in blocks.iter_mut().enumerate() {
            if let Some((edits, _)) = &mut overrides {
                let mut patches = block.manifolds.iter();
                edits[i].retain(|_| patches.next().is_some_and(|m| m.point_count != 0));
            }
            let mut read = 0;
            block.hits.retain_mut(|(_, count)| {
                let n = *count;
                *count = block.manifolds[read..read + n]
                    .iter()
                    .filter(|m| m.point_count != 0)
                    .count();
                read += n;
                *count > 0
            });
            block.manifolds.retain(|m| m.point_count != 0);
        }
    }
    Ok(changed)
}

#[derive(Clone, Copy, PartialEq)]
struct BoxKey {
    shapes: [[u32; 10]; 2],
    limit: u32,
    mode: SimdMode,
}
#[derive(Clone, Copy)]
pub(super) struct BoxMemo {
    key: BoxKey,
    pub(super) has_patch: bool,
}

fn stationary<P: WorldPos3>(s: &State<P>, slot: BodySlot) -> bool {
    if slot.set_index != SET_AWAKE {
        return true;
    }
    let v = &s.sets.awake_set.states[slot.local_index as usize];
    v.lin_vel == Vec3::ZERO && v.ang_vel == Vec3::ZERO
}

fn pose_tag(a: Transform3, b: Transform3) -> u32 {
    let tag = |t: Transform3| {
        t.p.x.to_bits()
            ^ t.p.y.to_bits().rotate_left(7)
            ^ t.p.z.to_bits().rotate_left(14)
            ^ t.q.x.to_bits().rotate_left(3)
            ^ t.q.y.to_bits().rotate_left(11)
            ^ t.q.z.to_bits().rotate_left(17)
            ^ t.q.w.to_bits().rotate_left(23)
    };
    tag(a) ^ tag(b).rotate_left(13)
}

impl NarrowBlock {
    pub(super) fn save_patch(&mut self, slot: usize, patch: Manifold3d) {
        if self.patches.len() <= slot {
            self.patches.resize(BLOCK, Manifold3d::default());
        }
        self.patches[slot] = patch;
    }
}

fn box_bits(h: Vec3, t: Transform3) -> [u32; 10] {
    [
        h.x, h.y, h.z, t.p.x, t.p.y, t.p.z, t.q.x, t.q.y, t.q.z, t.q.w,
    ]
    .map(f32::to_bits)
}
