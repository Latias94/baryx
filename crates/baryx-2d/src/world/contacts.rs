//! Incremental proxy publication, persistent overlaps and narrowphase contact updates.
use super::*;

pub(super) const LAYER_STATIC: u8 = 1;
pub(super) const LAYER_SLEEPING: u8 = 2;
pub(super) const LAYER_AWAKE: u8 = 4;
pub(super) const LAYER_ALL: u8 = LAYER_STATIC | LAYER_SLEEPING | LAYER_AWAKE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Movement {
    Still,
    Moved,
    Rebound,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layer {
    Static,
    Sleeping,
    Awake,
}
#[derive(Clone, Copy, Debug)]
pub(super) struct ShapeProxy {
    layer: Layer,
    handle: DynamicProxyId,
    owner: BodyId,
    sensor: bool,
    sensor_index: usize,
}

// Fat leaves are conservative candidates only. Wakes must use the current padding.
pub(super) fn padded_bounds(a: Aabb2, config: &SolverConfig) -> Aabb2 {
    let pad = Vec2::splat(max_f32(config.speculative_distance, config.linear_slop));
    Aabb2::new(
        (a.min - pad).max(Vec2::splat(-f32::MAX)),
        (a.max + pad).min(Vec2::splat(f32::MAX)),
    )
}

impl<Pos: WorldPos2> storage::World2d<Pos> {
    fn manager(&mut self, layer: Layer) -> &mut DynamicBvh4_2d {
        match layer {
            Layer::Static => &mut self.static_bvh,
            Layer::Sleeping => &mut self.sleeping_bvh,
            Layer::Awake => &mut self.awake_bvh,
        }
    }

    fn manager_ref(&self, layer: Layer) -> &DynamicBvh4_2d {
        match layer {
            Layer::Static => &self.static_bvh,
            Layer::Sleeping => &self.sleeping_bvh,
            Layer::Awake => &self.awake_bvh,
        }
    }

    pub(super) fn validate_proxies(&self) -> Result<(), PhysicsError> {
        use PhysicsError::{BinaryMalformed, InvalidHandle};
        self.static_bvh.validate_invariants()?;
        self.awake_bvh.validate_invariants()?;
        self.sleeping_bvh.validate_invariants()?;

        let mut static_count = 0usize;
        let mut sleeping_count = 0usize;
        let mut awake_count = 0usize;
        let mut inactive_sensors = 0usize;
        let mut sensor_count = 0usize;
        let mut hooked_shape_count = 0u32;
        let mut one_way_count = 0usize;

        let span = self.shapes.len().max(self.shape_proxies.len());
        for i in 0..span {
            let proxy = self.shape_proxies.get(i).copied().flatten();
            let expected = if let Some(s) = self.shapes.get(i).filter(|s| s.alive) {
                sensor_count += usize::from(s.is_sensor);
                hooked_shape_count += u32::from(s.enable_contact_hooks);
                one_way_count += usize::from(s.one_way.is_some());
                let bi = s.body_id.index as usize;
                let b = &self.bodies[bi];
                if b.disabled || b.quarantined || !s.filter.matches(CollisionFilter::ALL) {
                    None
                } else {
                    let a = baryx_geom2d::compute_validated_aabb_2d(
                        &s.shape,
                        self.fixture_transform(s),
                    );
                    if !a.min.is_finite() || !a.max.is_finite() {
                        None
                    } else if b.awake {
                        Some((Layer::Awake, s, a))
                    } else if self
                        .body_slots
                        .get(bi)
                        .is_some_and(|slot| slot.body_type() == BodyType::Static)
                    {
                        Some((Layer::Static, s, a))
                    } else {
                        Some((Layer::Sleeping, s, a))
                    }
                }
            } else {
                None
            };
            match (proxy, expected) {
                (None, None) => {}
                (Some(p), Some((layer, s, a))) => {
                    if p.layer != layer || p.owner != s.body_id || p.sensor != s.is_sensor {
                        return Err(InvalidHandle);
                    }
                    let tree = self.manager_ref(layer);
                    let entry = tree.proxy(p.handle).ok_or(InvalidHandle)?;
                    let expected_tight = padded_bounds(a, &self.config);
                    if entry.leaf_id != i as u32
                        || entry.filter != s.filter
                        || s.aabb != a
                        || entry.tight_aabb != expected_tight
                    {
                        return Err(BinaryMalformed);
                    }
                    match layer {
                        Layer::Static => static_count += 1,
                        Layer::Sleeping => sleeping_count += 1,
                        Layer::Awake => awake_count += 1,
                    }
                    if p.sensor && layer != Layer::Awake {
                        if self.inactive_sensors.get(p.sensor_index) != Some(&(i as u32)) {
                            return Err(InvalidHandle);
                        }
                        inactive_sensors += 1;
                    }
                }
                _ => return Err(InvalidHandle),
            }
        }
        if self.islands.complete_pairs {
            let raw = &self.islands.stream.raw;
            if raw.len() != self.pair_table.len()
                || raw.windows(2).any(|p| p[0] >= p[1])
                || raw.iter().any(|&(a, b)| {
                    self.pair_table
                        .find(baryx_core::pair_table::PairKey::new(a, b))
                        .is_none()
                })
            {
                return Err(BinaryMalformed);
            }
        }
        if static_count != self.static_bvh.active_count()
            || sleeping_count != self.sleeping_bvh.active_count()
            || awake_count != self.awake_bvh.active_count()
            || inactive_sensors != self.inactive_sensors.len()
            || sensor_count != self.sensor_count
            || hooked_shape_count != self.hooked_shape_count
            || one_way_count != self.one_way_count
        {
            return Err(BinaryMalformed);
        }
        Ok(())
    }

    fn leaf(&mut self, id: u32) -> Option<(Layer, Bvh4Leaf2d, bool)> {
        let s = self.shapes.get(id as usize)?;
        if !s.alive {
            return None;
        }
        let i = s.body_id.index as usize;
        let b = &self.bodies[i];
        if b.disabled || b.quarantined || !s.filter.matches(CollisionFilter::ALL) {
            return None;
        }
        let layer = if b.awake {
            Layer::Awake
        } else if self.body_slots.get(i)?.body_type() == BodyType::Static {
            Layer::Static
        } else {
            Layer::Sleeping
        };
        let a = baryx_geom2d::compute_validated_aabb_2d(&s.shape, self.fixture_transform(s));
        let s = &mut self.shapes[id as usize];
        s.aabb = a;
        if !a.min.is_finite() || !a.max.is_finite() {
            self.has_unplaced_awake_proxies |= layer == Layer::Awake;
            return None;
        }
        let bounds = padded_bounds(a, &self.config);
        Some((
            layer,
            Bvh4Leaf2d {
                bounds,
                leaf_id: id,
                tie_key: id.into(),
                filter: s.filter,
            },
            s.is_sensor,
        ))
    }

    // Dense leaf indices change on removal. Only the manager-local proxy survives.
    pub(super) fn stage_shape(&mut self, id: u32) {
        let i = id as usize;
        if self.shape_proxies.len() <= i {
            self.shape_proxies.resize(i + 1, None);
            self.moved_mask.resize(i + 1, Movement::Still);
        }
        let next = self.leaf(id);
        let old = self.shape_proxies[i];
        // Rebind even when the new geometry fits an unchanged fat proxy.
        if !Pos::DOUBLE && next.is_some_and(|(layer, _, _)| layer == Layer::Static) {
            if self.static_leaves.len() <= i {
                self.static_leaves.resize(i + 1, None);
            }
            self.static_leaves[i] = self.static_query_leaf(id);
        } else if old.is_some_and(|p| p.layer == Layer::Static)
            && let Some(slot) = self.static_leaves.get_mut(i)
        {
            *slot = None;
        }
        if old.is_none() && next.is_none() {
            return;
        }
        if let (Some(p), Some((layer, leaf, sensor))) = (old, next)
            && p.layer == layer
            // Rebind incident PairTable edges even if the new owner's bounds match.
            && p.owner == self.shapes[i].body_id
            && p.sensor == sensor
            && self
                .manager(layer)
                .proxy(p.handle)
                .is_some_and(|v| v.filter == leaf.filter)
        {
            if self.manager(layer).update_leaf(p.handle, leaf.bounds) == Ok(false) {
                return;
            }
        } else {
            if let Some(p) = old {
                self.manager(p.layer).remove_leaf(p.handle);
                if p.sensor && p.layer != Layer::Awake {
                    self.inactive_sensors.swap_remove(p.sensor_index);
                    if let Some(&other) = self.inactive_sensors.get(p.sensor_index)
                        && let Some(moved) = &mut self.shape_proxies[other as usize]
                    {
                        moved.sensor_index = p.sensor_index;
                    }
                }
            }
            self.shape_proxies[i] = None;
            if let Some((layer, leaf, sensor)) = next {
                // Validated finite bounds and the world's stricter dense-slot limit
                // satisfy the foundation insertion preconditions.
                if let Ok(handle) = self.manager(layer).insert_leaf(leaf) {
                    self.shape_proxies[i] = Some(ShapeProxy {
                        layer,
                        handle,
                        owner: self.shapes[i].body_id,
                        sensor,
                        sensor_index: self.inactive_sensors.len(),
                    });
                    if sensor && layer != Layer::Awake {
                        self.inactive_sensors.push(id);
                    }
                }
            }
        }
        self.mark_shape_moved(i);
        // A removal followed by slot reuse before publication must still unlink
        // both old body edges, even when the replacement has identical bounds.
        if old.is_some_and(|p| self.shape_proxies[i].is_none_or(|q| p.owner != q.owner)) {
            self.moved_mask[i] = Movement::Rebound;
        }
    }

    fn mark_shape_moved(&mut self, i: usize) {
        if self.moved_mask[i] == Movement::Still {
            self.moved_mask[i] = Movement::Moved;
            self.changed_shapes.push(i as u32);
        }
    }

    pub(super) fn stage_body(&mut self, i: usize) {
        let mut cursor = self.bodies[i].first_shape;
        while let Some(s) = self.shapes.get(cursor as usize) {
            let id = cursor;
            cursor = s.next_body_shape;
            self.stage_shape(id);
        }
    }
    pub(super) fn publish_edits(&mut self) {
        if self.static_bvh.has_pending() {
            self.static_bvh.commit_updates(0.25);
        }
        if self.sleeping_bvh.has_pending() {
            self.sleeping_bvh.commit_sparse_updates();
        }
        if self.awake_bvh.has_pending() {
            self.awake_bvh.commit_updates(1.0);
        }
    }
    pub(super) fn refresh_all_proxies(&mut self) {
        let margin = self.config.awake_bvh_margin();
        let margin_changed = self.awake_bvh.margin() != margin;
        self.awake_bvh.set_margin(margin);
        self.has_unplaced_awake_proxies = false;
        for i in 0..self.shape_proxies.len().max(self.shapes.len()) {
            self.stage_shape(i as u32);
            // set_margin refattens existing leaves before stage_shape, so a
            // contained tight update can still have new or lost fat overlaps.
            if margin_changed && self.shape_proxies[i].is_some_and(|p| p.layer == Layer::Awake) {
                self.mark_shape_moved(i);
            }
        }
        self.publish_edits();
    }
    pub(super) fn update_awake_bounds(&mut self, tick: u64) {
        self.stage_awake_bounds();
        self.awake_bvh
            .commit_updates_with_optimization(1.0, Some(tick));
    }
    fn stage_awake_bounds(&mut self) {
        if self.has_unplaced_awake_proxies {
            // Retry all awake fixtures, including unchanged poses. Only a full
            // scan can establish that every finite proxy has been placed.
            self.has_unplaced_awake_proxies = false;
            for i in 0..self.active.len() {
                self.stage_body(self.active[i]);
            }
            return;
        }
        if self.awake_bvh.active_count() == 0 && !self.awake_bvh.has_pending() {
            return;
        }
        use crate::solver::MotionBounds;
        let bounds = &self.solver_scratch.motion_bounds;
        // Dense order may change on a wake, quarantine, or swap removal.
        let staged = bounds.len() == self.active.len()
            && self
                .bodies
                .awake()
                .iter()
                .map(|&i| i as usize)
                .eq(self.active.iter().copied());
        for i in 0..self.active.len() {
            if staged {
                match self.solver_scratch.motion_bounds[i] {
                    MotionBounds::Unchanged => continue,
                    MotionBounds::TightOnly(id, a) => {
                        let tight = padded_bounds(a, &self.config);
                        if let Some(p) = self.shape_proxies[id as usize]
                            && self
                                .awake_bvh
                                .try_update_proxy_tight_contained(p.handle, tight)
                        {
                            self.shapes[id as usize].aabb = a;
                            continue;
                        }
                    }
                    MotionBounds::Restage => {}
                }
            }
            self.stage_body(self.active[i]);
        }
    }
    pub(super) fn commit_query_epoch(&mut self) {
        self.prepare_shape_order();
        self.publish_edits();
        self.epoch = self.epoch.wrapping_add(1);
        self.epoch_kind = QueryEpoch2d::Committed;
        if self.awake_bvh_dirty {
            self.removals.invalidate();
            self.active.sort_unstable();
        }
        self.static_bvh_dirty = false;
        self.islands.ownership_changed |= self.sleeping_bvh_dirty;
        self.sleeping_bvh_dirty = false;
        self.awake_bvh_dirty = false;
    }

    #[inline]
    fn tree_for(&self, layer: Layer) -> &DynamicBvh4_2d {
        match layer {
            Layer::Static => &self.static_bvh,
            Layer::Sleeping => &self.sleeping_bvh,
            Layer::Awake => &self.awake_bvh,
        }
    }

    #[inline]
    fn committed_leaf_live(&self, layer: Layer, id: u32) -> bool {
        let Some(p) = self.shape_proxies.get(id as usize).copied().flatten() else {
            return false;
        };
        p.layer == layer
            && self
                .tree_for(layer)
                .proxy(p.handle)
                .is_some_and(|pr| !pr.moved)
    }

    pub(super) fn visit_aabb_layers(
        &self,
        mask: u8,
        area: Aabb2,
        filter: CollisionFilter,
        mut visit: impl FnMut(u32),
    ) {
        for (bit, layer, tree) in [
            (LAYER_STATIC, Layer::Static, &self.static_bvh),
            (LAYER_SLEEPING, Layer::Sleeping, &self.sleeping_bvh),
            (LAYER_AWAKE, Layer::Awake, &self.awake_bvh),
        ] {
            if mask & bit == 0 {
                continue;
            }
            if !tree.has_pending() {
                tree.committed()
                    .query_aabb_with(area, filter, self.config.simd_mode, &mut visit);
            } else {
                tree.committed()
                    .query_aabb_with(area, filter, self.config.simd_mode, |id| {
                        if self.committed_leaf_live(layer, id) {
                            visit(id);
                        }
                    });
                for p in tree.pending_proxies() {
                    if p.filter.matches(filter) && p.fat_aabb.intersects(area) {
                        visit(p.leaf_id);
                    }
                }
            }
        }
    }

    pub(super) fn visit_ray_layers(
        &self,
        ray: Ray2d,
        filter: CollisionFilter,
        closest: bool,
        clip: impl Fn(f32) -> f32,
        mut visit: impl FnMut(u32, f32) -> Option<f32>,
    ) {
        let mut limit = ray.max_t;
        for (layer, tree) in [
            (Layer::Static, &self.static_bvh),
            (Layer::Sleeping, &self.sleeping_bvh),
            (Layer::Awake, &self.awake_bvh),
        ] {
            let mut max_t = if closest { limit } else { ray.max_t };
            if !tree.has_pending() {
                tree.committed().visit_ray_candidates(
                    Ray2d { max_t, ..ray },
                    filter,
                    self.config.simd_mode,
                    |leaf, _, bound| match visit(leaf.leaf_id, bound) {
                        Some(t) => {
                            let next = clip(t);
                            if closest && next < limit {
                                limit = next;
                            }
                            VisitControl::Clip(next)
                        }
                        None => VisitControl::Continue,
                    },
                );
            } else {
                tree.committed().visit_ray_candidates(
                    Ray2d { max_t, ..ray },
                    filter,
                    self.config.simd_mode,
                    |leaf, _, bound| {
                        if !self.committed_leaf_live(layer, leaf.leaf_id) {
                            return VisitControl::Continue;
                        }
                        match visit(leaf.leaf_id, bound) {
                            Some(t) => {
                                let next = clip(t);
                                if closest && next < limit {
                                    limit = next;
                                }
                                VisitControl::Clip(next)
                            }
                            None => VisitControl::Continue,
                        }
                    },
                );
                max_t = if closest { limit } else { ray.max_t };
                for p in tree.pending_proxies() {
                    if p.filter.matches(filter)
                        && let Some(t) = visit(p.leaf_id, max_t)
                    {
                        let next = clip(t);
                        if next < max_t {
                            max_t = next;
                        }
                        if closest && next < limit {
                            limit = next;
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn visit_hybrid_ray_layers(
        &self,
        local_origin: DVec2,
        dir: Vec2,
        mut limit: f64,
        filter: CollisionFilter,
        closest: bool,
        clip: impl Fn(f64) -> f64,
        mut visit: impl FnMut(u32, f64) -> Option<f64>,
    ) {
        for (layer, tree) in [
            (Layer::Static, &self.static_bvh),
            (Layer::Sleeping, &self.sleeping_bvh),
            (Layer::Awake, &self.awake_bvh),
        ] {
            let mut tree_limit = limit;
            if !tree.has_pending() {
                bvh::visit_hybrid_ray(
                    tree.committed(),
                    local_origin,
                    dir,
                    limit,
                    filter,
                    self.config.simd_mode,
                    |id, cur_limit| {
                        let t = clip(visit(id, cur_limit)?);
                        if t < tree_limit {
                            tree_limit = t;
                        }
                        Some(t)
                    },
                );
            } else {
                bvh::visit_hybrid_ray(
                    tree.committed(),
                    local_origin,
                    dir,
                    limit,
                    filter,
                    self.config.simd_mode,
                    |id, cur_limit| {
                        if !self.committed_leaf_live(layer, id) {
                            return None;
                        }
                        let t = clip(visit(id, cur_limit)?);
                        if t < tree_limit {
                            tree_limit = t;
                        }
                        Some(t)
                    },
                );
                for p in tree.pending_proxies() {
                    if p.filter.matches(filter)
                        && let Some(raw) = visit(p.leaf_id, tree_limit)
                    {
                        let t = clip(raw);
                        if t < tree_limit {
                            tree_limit = t;
                        }
                    }
                }
            }
            if closest && tree_limit < limit {
                limit = tree_limit;
            }
        }
    }

    pub(super) fn visit_closest_point_layers(
        &self,
        local: Vec2,
        limit: &mut f32,
        double: bool,
        filter: CollisionFilter,
        mut visit: impl FnMut(u32) -> Option<f32>,
    ) {
        for (layer, tree) in [
            (Layer::Static, &self.static_bvh),
            (Layer::Sleeping, &self.sleeping_bvh),
            (Layer::Awake, &self.awake_bvh),
        ] {
            let committed = tree.committed();
            let bound = |distance| bvh::projection_limit(committed, local, distance, double);
            if !tree.has_pending() {
                if committed.leaf_count() == 0 {
                    continue;
                }
                committed.visit_closest_point(local, bound(*limit), filter, |leaf, _, _| {
                    if let Some(distance) = visit(leaf.leaf_id) {
                        *limit = distance;
                        VisitControl::Clip(bound(distance))
                    } else {
                        VisitControl::Continue
                    }
                });
            } else {
                if committed.leaf_count() != 0 {
                    committed.visit_closest_point(local, bound(*limit), filter, |leaf, _, _| {
                        if !self.committed_leaf_live(layer, leaf.leaf_id) {
                            return VisitControl::Continue;
                        }
                        if let Some(distance) = visit(leaf.leaf_id) {
                            *limit = distance;
                            VisitControl::Clip(bound(distance))
                        } else {
                            VisitControl::Continue
                        }
                    });
                }
                for p in tree.pending_proxies() {
                    if p.filter.matches(filter)
                        && let Some(distance) = visit(p.leaf_id)
                    {
                        *limit = distance;
                    }
                }
            }
        }
    }

    // Keep incident edges only while the same owners and layer policy still
    // qualify. Tight padding and contact policies are evaluated every tick.
    pub(super) fn refresh_pairs(&mut self) -> Result<(), PhysicsError> {
        if self.changed_shapes.is_empty() {
            return Ok(());
        }
        // Invalidate before any fallible table edit, including same-length rebinds.
        let mut incremental = core::mem::take(&mut self.islands.complete_pairs);
        let stream = &mut self.islands.stream;
        stream.removed.clear();
        stream.inserted.clear();
        let mask = &self.moved_mask;
        let live = |i: u32| {
            if mask[i as usize] == Movement::Rebound {
                return None;
            }
            let p = self.shape_proxies[i as usize]?;
            let tree = match p.layer {
                Layer::Awake => &self.awake_bvh,
                Layer::Static => &self.static_bvh,
                Layer::Sleeping => &self.sleeping_bvh,
            };
            Some((p, tree.proxy(p.handle)?))
        };
        self.pair_table
            .prune_separated_for_moved(&self.changed_shapes, |a, b| {
                let keep = live(a).zip(live(b)).is_some_and(|((p, x), (q, y))| {
                    p.owner != q.owner
                        && !(p.layer == Layer::Static && q.layer == Layer::Static)
                        && (p.layer == Layer::Awake
                            || q.layer == Layer::Awake
                            || p.sensor
                            || q.sensor)
                        && x.filter.matches(y.filter)
                        && x.fat_aabb.intersects(y.fat_aabb)
                });
                if incremental && !keep {
                    if stream.removed.try_reserve(1).is_ok() {
                        stream.removed.push((a, b));
                    } else {
                        incremental = false;
                    }
                }
                keep
            });
        let mut result = Ok(());
        let pair_limit = self.limits.map(|l| l.2);
        let mut tight_overlaps = 0usize;
        let pad = Vec2::splat(max_f32(
            self.config.speculative_distance,
            self.config.linear_slop,
        ));
        for &id in &self.changed_shapes {
            if result.is_err() {
                break;
            }
            let Some(p) = self.shape_proxies[id as usize] else {
                continue;
            };
            let tree = match p.layer {
                Layer::Awake => &self.awake_bvh,
                Layer::Static => &self.static_bvh,
                Layer::Sleeping => &self.sleeping_bvh,
            };
            let Some(proxy) = tree.proxy(p.handle) else {
                continue;
            };
            let a_tight = self.shapes[id as usize].aabb;
            let a_padded = Aabb2::new(a_tight.min - pad, a_tight.max + pad);
            for (other_tree, layer) in [
                (&self.awake_bvh, Layer::Awake),
                (&self.static_bvh, Layer::Static),
                (&self.sleeping_bvh, Layer::Sleeping),
            ] {
                if result.is_err() {
                    break;
                }
                let inactive = layer != Layer::Awake && p.layer != Layer::Awake;
                if layer == Layer::Static && p.layer == Layer::Static {
                    continue;
                }
                if inactive && self.inactive_sensors.is_empty() {
                    continue;
                }
                other_tree.committed().query_aabb_with(
                    proxy.fat_aabb,
                    proxy.filter,
                    self.config.simd_mode,
                    |other| {
                        if result.is_err()
                            || (mask[other as usize] != Movement::Still && other <= id)
                            || (inactive && !p.sensor && !self.shapes[other as usize].is_sensor)
                        {
                            return;
                        }
                        let key = baryx_core::pair_table::PairKey::new(id, other);
                        let (a, b) = key.shapes();
                        let a = self.shapes[a as usize].body_id.index;
                        let b = self.shapes[b as usize].body_id.index;
                        if a != b && self.pair_table.find(key).is_none() {
                            if let Some(limit) = pair_limit {
                                let o_tight = self.shapes[other as usize].aabb;
                                let o_padded = Aabb2::new(o_tight.min - pad, o_tight.max + pad);
                                if a_padded.intersects(o_padded) {
                                    tight_overlaps += 1;
                                    if tight_overlaps > limit {
                                        result = Err(PhysicsError::CapacityExceeded);
                                        return;
                                    }
                                }
                            }
                            result = self.pair_table.insert_or_touch(key, a, b).map(|_| ());
                            if incremental && result.is_ok() {
                                if self.pair_table.len() > pair_limit.unwrap_or(usize::MAX)
                                    || stream.inserted.try_reserve(1).is_err()
                                {
                                    incremental = false;
                                } else {
                                    stream.inserted.push(key.shapes());
                                }
                            }
                        }
                    },
                );
            }
        }
        result?;
        for id in self.changed_shapes.drain(..) {
            self.moved_mask[id as usize] = Movement::Still;
        }
        // A scratch allocation failure leaves the table authoritative. gather_pairs
        // can rebuild the sorted stream in the existing raw buffer.
        self.islands.complete_pairs = incremental && stream.try_merge(self.pair_table.len());
        Ok(())
    }

    // A pair emits one event. The older fixture owns a sensor/sensor
    // transition, including when the newer fixture reused a lower slot.
    pub(super) fn sensor_is_b(&self, key: ContactKey2d) -> bool {
        let a = &self.shapes[key.shape_a as usize];
        let b = &self.shapes[key.shape_b as usize];
        b.is_sensor && (!a.is_sensor || b.attached_at < a.attached_at)
    }

    // Narrowphase and CCD must see the same handles, order, masks, and joint policy.
    pub(super) fn allowed_pair(
        &self,
        key: ContactKey2d,
        filter: &dyn PureParallelContactFilter,
    ) -> Option<(ShapeId, ShapeId)> {
        let sa = &self.shapes[key.shape_a as usize];
        let sb = &self.shapes[key.shape_b as usize];
        let a = sa.body_id;
        let b = sb.body_id;
        let ba = &self.bodies[a.index as usize];
        let bb = &self.bodies[b.index as usize];
        if !sa.alive
            || !sb.alive
            || a == b
            || (!sa.is_sensor
                && !sb.is_sensor
                && self.body_slots.get(a.index as usize)?.body_type() != BodyType::Dynamic
                && self.body_slots.get(b.index as usize)?.body_type() != BodyType::Dynamic)
            || ba.disabled
            || bb.disabled
            || ba.quarantined
            || bb.quarantined
            || self.ignored.contains(a, b)
            || !sa.filter.matches(sb.filter)
        {
            return None;
        }
        if ba.non_colliding_joint_count > 0
            && bb.non_colliding_joint_count > 0
            && self
                .excluded_joints
                .binary_search(&(a.index.min(b.index), a.index.max(b.index)))
                .is_ok()
        {
            return None;
        }
        let sid_a = ShapeId::from_raw(key.shape_a, self.shape_ids.generation_of(key.shape_a)?);
        let sid_b = ShapeId::from_raw(key.shape_b, self.shape_ids.generation_of(key.shape_b)?);
        filter
            .should_collide(sid_a, a, sa.user_data, sid_b, b, sb.user_data)
            .then_some((sid_a, sid_b))
    }

    #[inline]
    pub(super) fn mix_contact_material(
        &self,
        a: &ShapeRecord2d,
        b: &ShapeRecord2d,
    ) -> SolverContact2d {
        self.mix_prepared_material(a, b, None)
    }
    #[inline]
    fn mix_prepared_material(
        &self,
        a: &ShapeRecord2d,
        b: &ShapeRecord2d,
        roots: Option<(f32, f32)>,
    ) -> SolverContact2d {
        use baryx_core::CoefficientCombineRule;
        let friction = if let Some(cb) = &self.friction_combiner {
            flush_subnormal_f32(cb(a.friction, a.user_data, b.friction, b.user_data))
        } else if a.friction_combine_rule == CoefficientCombineRule::DEFAULT_FRICTION
            && b.friction_combine_rule == CoefficientCombineRule::DEFAULT_FRICTION
        {
            let raw = roots.map_or_else(
                || ContactRecord2d::mix_friction(a.friction, b.friction),
                |(x, y)| x * y,
            );
            if raw.is_finite() {
                raw
            } else if raw.is_sign_positive() {
                f32::MAX
            } else {
                0.0
            }
        } else {
            let raw = CoefficientCombineRule::resolve_friction(
                a.friction_combine_rule,
                b.friction_combine_rule,
            )
            .combine(a.friction, b.friction);
            if raw.is_finite() {
                raw
            } else if raw.is_sign_positive() {
                f32::MAX
            } else {
                0.0
            }
        };
        let restitution = if let Some(cb) = &self.restitution_combiner {
            flush_subnormal_f32(cb(a.restitution, a.user_data, b.restitution, b.user_data))
        } else if a.restitution_combine_rule == CoefficientCombineRule::DEFAULT_RESTITUTION
            && b.restitution_combine_rule == CoefficientCombineRule::DEFAULT_RESTITUTION
        {
            ContactRecord2d::mix_restitution(a.restitution, b.restitution)
        } else {
            CoefficientCombineRule::resolve_restitution(
                a.restitution_combine_rule,
                b.restitution_combine_rule,
            )
            .combine(a.restitution, b.restitution)
        };
        SolverContact2d {
            friction,
            restitution,
            tangent_velocity: baryx_foundation::math::clamp_f32(
                a.tangent_speed + b.tangent_speed,
                -f32::MAX,
                f32::MAX,
            ),
            ..Default::default()
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn contact_for_pair(
        &self,
        key: ContactKey2d,
        prev_rec: Option<&ContactRecord2d>,
        fixtures: &[Option<boxes::Fixture>],
        patch: Option<baryx_geom2d::Manifold2d>,
        level: baryx_foundation::simd::SimdLevel,
        hint: &mut u8,
        filter: &dyn PureParallelContactFilter,
        passage: &mut Option<(BodyId, ShapeId, ShapeId)>,
    ) -> Option<ContactRecord2d> {
        let sa = &self.shapes[key.shape_a as usize];
        let sb = &self.shapes[key.shape_b as usize];
        let ba_idx = sa.body_id.index as usize;
        let bb_idx = sb.body_id.index as usize;
        let prepared = fixtures[key.shape_a as usize]
            .as_ref()
            .zip(fixtures[key.shape_b as usize].as_ref());
        let (sid_a, sid_b, tf_a, tf_b, teleported) = if let Some((a, b)) = prepared {
            if !(a.simple_filter && b.simple_filter) {
                self.allowed_pair(key, filter)?;
            } else if a.owner == b.owner
                || !(a.dynamic || b.dynamic)
                || !a.filter.matches(b.filter)
                || self.ignored.contains(a.owner, b.owner)
                || !filter.should_collide(a.id, a.owner, sa.user_data, b.id, b.owner, sb.user_data)
            {
                return None;
            }
            (a.id, b.id, a.tf, b.tf, a.teleported || b.teleported)
        } else {
            let (a, b) = self.allowed_pair(key, filter)?;
            (
                a,
                b,
                self.fixture_transform(sa),
                self.fixture_transform(sb),
                self.bodies[ba_idx].teleported || self.bodies[bb_idx].teleported,
            )
        };
        let is_sensor = sa.is_sensor || sb.is_sensor;
        let sensor_is_b = is_sensor && self.sensor_is_b(key);
        let spec = if is_sensor {
            0.0
        } else {
            max_f32(self.config.speculative_distance, self.config.linear_slop)
        };
        if !is_sensor && (sa.one_way.is_some() || sb.one_way.is_some()) {
            let (surface, id, ts, moving, tm) = if sa.one_way.is_some() {
                (sa, sid_a, tf_a, sb, tf_b)
            } else {
                (sb, sid_b, tf_b, sa, tf_a)
            };
            if hooks::passing(&self.passages, moving.body_id, id) {
                return None;
            }
            let (ts, tm) = if Pos::DOUBLE {
                self.bodies
                    .pair_fixture_transforms(surface, moving, self.local_origin(), false)
            } else {
                (ts, tm)
            };
            if let Some(policy) = surface.one_way
                && hooks::behind(
                    surface,
                    ts,
                    moving,
                    tm,
                    policy,
                    &self.bodies,
                    self.local_origin(),
                )
            {
                let body = moving.body_id;
                if collide_validated_shapes_2d(
                    &moving.shape,
                    tm,
                    &hooks::two_sided(&surface.shape),
                    ts,
                    0.,
                )
                .point_count
                    != 0
                {
                    *passage = Some((body, id, if id == sid_a { sid_b } else { sid_a }));
                }
                return None;
            }
        }
        let mut collide = |ta: Transform2, tb: Transform2| {
            let rotations = &self.islands.box_cache.rotations;
            if let Some((a, b)) = prepared
                && let (Some(ra), Some(rb)) = (rotations.get(a.rotation), rotations.get(b.rotation))
                && !matches!(
                    (sa.shape.shape(), sb.shape.shape()),
                    (Shape2d::Box(_), Shape2d::Box(_))
                )
            {
                return baryx_geom2d::collide_prepared_cached_2d(
                    ra, ta.p, rb, tb.p, spec, level, hint,
                );
            }
            boxes::collide(&sa.shape, ta, &sb.shape, tb, spec)
        };
        let (mut manifold, _point_error) = if Pos::DOUBLE {
            self.bodies
                .wide_contact(sa, sb, self.local_origin(), collide)
        } else {
            (
                patch.unwrap_or_else(|| collide(tf_a, tf_b)),
                [DVec2::ZERO; 2],
            )
        };
        if manifold.point_count == 0 {
            return None;
        }
        // Lift contact anchors from shape-local into body-local coordinates so 1:N compound
        // and offset shapes compute exact solver lever arms (`r = q * (anchor_body - local_center)`).
        // Most box fixtures are centered and unrotated. Adding the zero
        // translation still canonicalizes signed zeros as in the full lift.
        let mut min_sep = f32::INFINITY;
        let identity = |tf: Transform2| {
            tf.q == Rot2::IDENTITY && tf.p.x.to_bits() == 0 && tf.p.y.to_bits() == 0
        };
        if identity(sa.local_transform) && identity(sb.local_transform) {
            for pt in manifold.points_mut() {
                min_sep = min_f32(min_sep, pt.separation);
                pt.local_anchor_a = Vec2::ZERO + pt.local_anchor_a;
                pt.local_anchor_b = Vec2::ZERO + pt.local_anchor_b;
            }
        } else {
            for pt in manifold.points_mut() {
                min_sep = min_f32(min_sep, pt.separation);
                pt.local_anchor_a =
                    sa.local_transform.p + sa.local_transform.q.rotate(pt.local_anchor_a);
                pt.local_anchor_b =
                    sb.local_transform.p + sb.local_transform.q.rotate(pt.local_anchor_b);
            }
        }
        if let Some(prev) = prev_rec
            && !prev.is_sensor
            && prev.last_h > 0.
            && !teleported
        {
            manifold
                .match_warm_start_with_anchor_tol(&prev.manifold, 4.0 * self.config.linear_slop);
        }

        let touching = min_sep
            <= if is_sensor {
                0.0
            } else {
                self.config.linear_slop
            };
        let was_touching = prev_rec.is_some_and(|p| p.touching && p.is_sensor == is_sensor);

        if !is_sensor || touching {
            let mixed = self.mix_prepared_material(
                sa,
                sb,
                prepared.map(|(a, b)| (a.friction_root, b.friction_root)),
            );
            return Some(ContactRecord2d {
                mass_scale: Default::default(),
                last_h: prev_rec.map_or(0.0, |c| c.last_h),
                retired: false,
                key,
                shape_a: sid_a,
                shape_b: sid_b,
                body_a: sa.body_id,
                body_b: sb.body_id,
                manifold,
                #[cfg(feature = "f64-world")]
                point_error: _point_error,
                friction: mixed.friction,
                restitution: mixed.restitution,
                rolling_resistance: ContactRecord2d::mix_rolling(
                    sa.rolling_resistance,
                    sb.rolling_resistance,
                ),
                tangent_speed: mixed.tangent_velocity,
                has_manifold: true,
                touching,
                was_touching,
                is_sensor,
                sensor_is_b,
                enable_hit_events: sa.enable_hit_events || sb.enable_hit_events,
                max_approach_speed: 0.0,
                total_normal_impulse: 0.0,
            });
        }
        None
    }

    pub(super) fn update_contacts_narrowphase(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        scheduler: &dyn TaskScheduler,
    ) -> Result<(), PhysicsError> {
        // Only one-way latches require serial evaluation in key order.
        let mut fixtures = core::mem::take(&mut self.islands.fixtures);
        let mut cache = core::mem::take(&mut self.islands.box_cache.patches);
        let (box_fixtures, repeated) = self.prepare_fixtures(&mut fixtures);
        let mut axes = core::mem::take(&mut self.islands.box_cache.axes);
        if self.islands.box_cache.rotations.is_empty() {
            axes.clear();
        } else {
            axes.align(&self.candidate_pairs);
        }
        // Only allocate optional box-patch cache storage when eligible boxes exist,
        // using fallible reservation so huge non-box or constrained-address-space
        // scenes never panic or waste memory.
        let mut use_cache = !Pos::DOUBLE && repeated >= 2;
        if !Pos::DOUBLE && box_fixtures >= 2 {
            let needed = self.candidate_pairs.len();
            if cache.capacity() < needed {
                let extra = needed.saturating_sub(cache.len());
                if cache.try_reserve(extra).is_err() {
                    use_cache = false;
                }
            }
            if use_cache && cache.len() < needed {
                cache.resize_with(needed, Default::default);
            }
        } else {
            use_cache = false;
        }
        let limit = max_f32(self.config.speculative_distance, self.config.linear_slop);
        let level = baryx_foundation::simd::SimdLevel::resolve(self.config.simd_mode);
        let distribute = scheduler.worker_count() > 1
            && self.candidate_pairs.len() >= self.config.min_parallel_color_constraints.max(512);
        let one_way = |shapes: &[ShapeRecord2d], a: u32, b: u32| {
            shapes[a as usize].one_way.is_some() || shapes[b as usize].one_way.is_some()
        };
        let previous = |old: &mut usize, key: ContactKey2d, contacts: &[ContactRecord2d]| {
            while *old < contacts.len() && contacts[*old].key < key {
                *old += 1;
            }
            if *old < contacts.len() && contacts[*old].key == key {
                *old
            } else {
                usize::MAX
            }
        };
        let mut all_matched = true;
        if !distribute {
            self.next_contacts.clear();
            let mut old = 0;
            let mut patches = [None; 8];
            for i in 0..self.candidate_pairs.len() {
                if !Pos::DOUBLE && i % 8 == 0 {
                    boxes::batch(
                        &self.shapes,
                        &fixtures,
                        &self.candidate_pairs[i..],
                        if use_cache { &mut cache[i..] } else { &mut [] },
                        limit,
                        level,
                        &mut patches,
                    );
                }
                let (a, b) = self.candidate_pairs[i];
                let key = ContactKey2d::new(a, b);
                let index = previous(&mut old, key, &self.contacts);
                let mut passage = None;
                if let Some(c) = self.contact_for_pair(
                    key,
                    self.contacts.get(index),
                    &fixtures,
                    patches[i % 8].take(),
                    level,
                    axes.faces.get_mut(i).unwrap_or(&mut 0),
                    filter,
                    &mut passage,
                ) {
                    all_matched &= index != usize::MAX && self.contacts[index].has_manifold;
                    self.next_contacts.push(c);
                }
                if let Some((body, surface, trigger)) = passage {
                    self.latch(body, surface, Some(trigger));
                }
            }
        } else {
            let pairs = &self.candidate_pairs;
            let mut results = core::mem::take(&mut self.next_contacts);
            results.resize_with(pairs.len(), ContactRecord2d::default);
            use core::sync::atomic::{AtomicBool, Ordering};
            let rejected = AtomicBool::new(false);
            let inserted = AtomicBool::new(false);
            let collide = |base: usize,
                           entries: &mut [boxes::CachedPatch],
                           hints: &mut [u8],
                           out: &mut [ContactRecord2d]| {
                let mut missing = false;
                let mut new = false;
                let (a, b) = pairs[base];
                let first = ContactKey2d::new(a, b);
                let mut old = self.contacts.partition_point(|c| c.key < first);
                let out_len = out.len();
                let mut patches = [None; 8];
                for (i, slot) in out.iter_mut().enumerate() {
                    if !Pos::DOUBLE && i % 8 == 0 {
                        boxes::batch(
                            &self.shapes,
                            &fixtures,
                            &pairs[base + i..base + out_len],
                            if use_cache {
                                &mut entries[i..]
                            } else {
                                &mut []
                            },
                            limit,
                            level,
                            &mut patches,
                        );
                    }
                    let (a, b) = pairs[base + i];
                    let key = ContactKey2d::new(a, b);
                    let index = previous(&mut old, key, &self.contacts);
                    if self.one_way_count != 0 && one_way(&self.shapes, a, b) {
                        continue;
                    }
                    if let Some(c) = self.contact_for_pair(
                        key,
                        self.contacts.get(index),
                        &fixtures,
                        patches[i % 8].take(),
                        level,
                        hints.get_mut(i).unwrap_or(&mut 0),
                        filter,
                        &mut None,
                    ) {
                        new |= index == usize::MAX || !self.contacts[index].has_manifold;
                        *slot = c;
                    } else {
                        missing = true;
                        slot.has_manifold = false;
                    }
                }
                if missing {
                    rejected.store(true, Ordering::Relaxed);
                }
                if new {
                    inserted.store(true, Ordering::Relaxed);
                }
            };
            let kind = baryx_core::scheduler::TaskKind::NarrowPhaseCollide;
            // Keep complete eight-lane groups together. Smaller polygon chunks balance
            // early SAT exits against the more expensive clipped pairs.
            let grain = if self.islands.box_cache.rotations.is_empty() {
                128
            } else {
                64
            };
            let status = if use_cache && !axes.faces.is_empty() {
                baryx_core::disjoint::for_each_dense_indexed(
                    &mut cache[..pairs.len()],
                    &mut axes.faces,
                    &mut results,
                    kind,
                    scheduler,
                    collide,
                )
            } else if !axes.faces.is_empty() {
                baryx_core::disjoint::for_each_dense_pair(
                    &mut axes.faces,
                    &mut results,
                    grain,
                    kind,
                    scheduler,
                    |base, hints, out| collide(base, &mut [], hints, out),
                )
            } else if use_cache {
                baryx_core::disjoint::for_each_dense_pair(
                    &mut cache[..pairs.len()],
                    &mut results,
                    grain,
                    kind,
                    scheduler,
                    |base, entries, out| collide(base, entries, &mut [], out),
                )
            } else {
                baryx_core::disjoint::for_each_dense_chunk(
                    &mut results,
                    grain,
                    kind,
                    scheduler,
                    |base, out| collide(base, &mut [], &mut [], out),
                )
            };
            self.next_contacts = results;
            if let Err(e) = status {
                self.islands.fixtures = fixtures;
                self.islands.box_cache.patches = cache;
                self.islands.box_cache.axes = axes;
                return Err(e);
            }
            all_matched = !inserted.into_inner();
            let mut rejected = rejected.into_inner();
            // Only latch-dependent pairs need a serial replay in canonical key order.
            if self.one_way_count != 0 {
                let mut old = 0;
                for i in 0..self.candidate_pairs.len() {
                    let (a, b) = self.candidate_pairs[i];
                    if !one_way(&self.shapes, a, b) {
                        continue;
                    }
                    let index = previous(&mut old, ContactKey2d::new(a, b), &self.contacts);
                    let mut passage = None;
                    if let Some(c) = self.contact_for_pair(
                        ContactKey2d::new(a, b),
                        self.contacts.get(index),
                        &fixtures,
                        None,
                        level,
                        axes.faces.get_mut(i).unwrap_or(&mut 0),
                        filter,
                        &mut passage,
                    ) {
                        all_matched &= index != usize::MAX && self.contacts[index].has_manifold;
                        self.next_contacts[i] = c;
                    } else {
                        rejected = true;
                        self.next_contacts[i].has_manifold = false;
                    }
                    if let Some((body, surface, trigger)) = passage {
                        self.latch(body, surface, Some(trigger));
                    }
                }
            }
            if rejected {
                self.next_contacts.retain(|c| c.has_manifold);
            }
        }

        self.islands.fixtures = fixtures;
        self.islands.box_cache.patches = cache;
        self.islands.box_cache.axes = axes;
        if self.friction_combiner.is_some() || self.restitution_combiner.is_some() {
            for c in &self.next_contacts {
                if !c.friction.is_finite() || !c.restitution.is_finite() {
                    return Err(PhysicsError::NonFinite);
                }
                if c.friction < 0. || !(0.0..=1.).contains(&c.restitution) {
                    return Err(PhysicsError::InvalidParameter);
                }
            }
        }
        // A later fixture in the same compound can establish a passage. Apply
        // that decision to earlier pairs as well, independent of shape order.
        if !self.passages.is_empty() {
            let passages = &self.passages;
            self.next_contacts.retain(|c| {
                c.is_sensor
                    || !(hooks::passing(passages, c.body_a, c.shape_b)
                        || hooks::passing(passages, c.body_b, c.shape_a))
            });
        }
        // Both streams have unique sorted keys. Equal lengths and membership
        // prove equality even when candidates were filtered or compacted.
        self.islands.all_matched = all_matched && self.next_contacts.len() == self.contacts.len();
        core::mem::swap(&mut self.contacts, &mut self.next_contacts);
        Ok(())
    }
}

impl<Pos: WorldPos2> BodyStore<Pos> {
    pub(super) fn relative_fixture_pair_at(
        &self,
        sa: &ShapeRecord2d,
        sb: &ShapeRecord2d,
        origin: DVec2,
        previous: bool,
    ) -> (precision::WidePosition2d, Transform2, Transform2) {
        let a = self.fixture_frame(sa.body_id.index as usize, origin, previous);
        let b = self.fixture_frame(sb.body_id.index as usize, origin, previous);
        a.relative_pair(sa, b, sb)
    }

    pub(super) fn relative_fixture_pair(
        &self,
        sa: &ShapeRecord2d,
        sb: &ShapeRecord2d,
        origin: DVec2,
    ) -> (precision::WidePosition2d, Transform2, Transform2) {
        self.relative_fixture_pair_at(sa, sb, origin, false)
    }

    pub(super) fn pair_fixture_transforms(
        &self,
        sa: &ShapeRecord2d,
        sb: &ShapeRecord2d,
        origin: DVec2,
        previous: bool,
    ) -> (Transform2, Transform2) {
        if Pos::DOUBLE {
            let (_, ta, tb) = self.relative_fixture_pair_at(sa, sb, origin, previous);
            (ta, tb)
        } else {
            (
                self.fixture_frame(sa.body_id.index as usize, origin, previous)
                    .compose(sa.local_transform),
                self.fixture_frame(sb.body_id.index as usize, origin, previous)
                    .compose(sb.local_transform),
            )
        }
    }

    pub(super) fn contact_manifold(
        &self,
        sa: &ShapeRecord2d,
        sb: &ShapeRecord2d,
        origin: DVec2,
        spec: f32,
    ) -> (baryx_geom2d::Manifold2d, [DVec2; 2]) {
        let errors = [DVec2::ZERO; 2];
        let frame = |s: &ShapeRecord2d| self.fixture_frame(s.body_id.index as usize, origin, false);
        if !Pos::DOUBLE {
            let (a, b) = (frame(sa), frame(sb));
            let patch = boxes::collide(
                &sa.shape,
                a.compose(sa.local_transform),
                &sb.shape,
                b.compose(sb.local_transform),
                spec,
            );
            return (patch, errors);
        }
        self.wide_contact(sa, sb, origin, |ta, tb| {
            boxes::collide(&sa.shape, ta, &sb.shape, tb, spec)
        })
    }
    fn wide_contact(
        &self,
        sa: &ShapeRecord2d,
        sb: &ShapeRecord2d,
        origin: DVec2,
        collide: impl FnOnce(Transform2, Transform2) -> baryx_geom2d::Manifold2d,
    ) -> (baryx_geom2d::Manifold2d, [DVec2; 2]) {
        let mut errors = [DVec2::ZERO; 2];
        // Subtract the wide fixture positions before narrowing. Keep the projection
        // remainder of each published point for subsequent origin changes.
        let (anchor, ta, tb) = self.relative_fixture_pair(sa, sb, origin);
        let mut patch = collide(ta, tb);
        let local = anchor.shifted(origin);
        for (pt, error) in patch.points_mut().iter_mut().zip(&mut errors) {
            let wide = local.shifted(-DVec2::from(pt.point));
            pt.point = wide.local(DVec2::ZERO);
            *error = wide.relative(DVec2::from(pt.point).into());
        }
        (patch, errors)
    }
}

// Classify against the exact published bounds, never a motion tolerance.
pub(super) fn classify_motion(
    b: &BodyData2d,
    shapes: &[ShapeRecord2d],
    proxies: &[Option<ShapeProxy>],
) -> crate::solver::MotionBounds {
    use crate::solver::MotionBounds::*;
    let id = b.first_shape;
    let Some(s) = shapes.get(id as usize) else {
        return Unchanged;
    };
    if (s.next_body_shape as usize) < shapes.len() {
        return Restage;
    }
    let Some(p) = proxies.get(id as usize).copied().flatten() else {
        return Restage;
    };
    if p.layer != Layer::Awake || p.owner != s.body_id {
        return Restage;
    }
    let a = baryx_geom2d::compute_validated_aabb_2d(
        &s.shape,
        compose_transform_2d(b.transform, s.local_transform),
    );
    if a == s.aabb {
        Unchanged
    } else if a.min.is_finite() && a.max.is_finite() {
        // Check containment once, at publication, against the live proxy.
        TightOnly(id, a)
    } else {
        Restage
    }
}
