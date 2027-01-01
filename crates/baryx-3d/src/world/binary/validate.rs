//! Check both directions of every dense directory before using fast indexed accessors.
use super::*;
use alloc::collections::BTreeSet;
fn bodies<P: WorldPos3>(world: &World3dCore<P>) -> Res {
    let s = &world.s;
    check(
        s.slots.len() == s.users.len()
            && s.slots.len() >= s.ids.body.high_water_mark()
            && s.shapes.len() >= s.ids.shape.high_water_mark(),
    )?;
    let mut live = 0;
    let mut shapes = 0;
    let mut planes = Vec::new();
    for i in 0..s.slots.len() {
        let slot = *s.slots.get(i).ok_or(BAD)?;
        let generation = s.ids.body.generation_of(i as u32).unwrap_or(0);
        check(
            slot.is_alive() == (generation & 1 == 1)
                && slot.type_and_flags & 3 != 3
                && slot.flags() & !(63 | MOUNTED) == 0
                && (slot.flags() & body_flags::QUARANTINED == 0
                    || (slot.is_alive()
                        && slot.set_index == SET_DISABLED
                        && slot.flags() & MOUNTED == 0)),
        )?;
        if !slot.is_alive() {
            continue;
        }
        live += 1;
        let k = slot.local_index as usize;
        let b = match slot.set_index {
            SET_AWAKE => {
                check(
                    slot.body_type() != BodyType::Static
                        && s.sets.awake_set.body_indices.get(k) == Some(&(i as u32)),
                )?;
                s.sets.awake_set.sims.get(k)
            }
            SET_STATIC | SET_DISABLED => {
                let set = if slot.set_index == SET_STATIC {
                    check(slot.body_type() == BodyType::Static)?;
                    &s.cold.static_set
                } else {
                    &s.cold.disabled_set
                };
                check(set.body_indices.get(k) == Some(&(i as u32)))?;
                set.sims.get(k)
            }
            set => {
                check(slot.body_type() == BodyType::Dynamic)?;
                s.sets
                    .sleeping_directory()
                    .get((set - FIRST_SLEEPING_SET) as usize)
                    .and_then(Option::as_ref)
                    .and_then(|slab| slab.bodies.get(k))
            }
        }
        .ok_or(BAD)?;
        check(
            b.id == BodyId::from_raw(i as u32, generation)
                && b.inv_mass >= 0.
                && b.linear_damping.is_finite()
                && b.linear_damping >= 0.
                && b.angular_damping.is_finite()
                && b.angular_damping >= 0.
                && b.steps <= 64
                && b.iters <= 64
                && b.sleep.is_finite()
                && b.sleep >= 0.,
        )?;
        if slot.body_type() != BodyType::Dynamic {
            check(b.inv_mass == 0. && b.inertia == SymMat3::ZERO)?;
        } else if b.inv_mass > 0. {
            check(valid_inertia(b.inertia))?;
        } else {
            check(b.inertia == SymMat3::ZERO)?;
        }
        rotation(b.rotation)?;
        if let Some((_, q)) = b.target {
            rotation(q)?;
            check(slot.body_type() == BodyType::Kinematic)?;
        }
        finite(valid_pos(b.com()))?;
        let mut next = b.head;
        let mut n = 0;
        while let Some(id) = next {
            n += 1;
            shapes += 1;
            check(n <= slot.shape_count && shapes <= s.ids.shape.live_count())?;
            let sh = s.shape(id)?;
            check(sh.owner == b.id && s.ids.shape.is_valid(id.index, id.generation))?;
            let d = sh.desc.as_ref().ok_or(BAD)?;
            validate_shape(&mut d.clone(), slot.body_type())?;
            world.validate_bounds(b, d)?;
            let plane = matches!(d.shape.baked(), Shape3d::HalfSpace(_));
            let empty = d.shape.is_empty();
            if plane && slot.set_index == SET_STATIC {
                planes.push(id);
            }
            let owner = if plane
                || empty
                || slot.set_index == SET_DISABLED
                || slot.flags() & MOUNTED != 0
            {
                ProxyOwner::Disabled
            } else if slot.set_index == SET_AWAKE {
                ProxyOwner::Awake
            } else {
                ProxyOwner::from_set(slot.set_index)
            };
            check(sh.proxy_owner == owner)?;
            next = sh.next;
        }
        check(n == slot.shape_count)?;
    }
    let mut total =
        s.sets.awake_set.sims.len() + s.cold.static_set.sims.len() + s.cold.disabled_set.sims.len();
    for slab in s.sets.sleeping_directory().iter().flatten() {
        check(!slab.bodies.is_empty() && slab.bodies.windows(2).all(|p| p[0].id < p[1].id))?;
        total += slab.bodies.len();
    }
    planes.sort_unstable();
    check(total == live && shapes == s.ids.shape.live_count() && planes == s.ids.planes)?;
    let mut sensors = s.sensors.ids.iter();
    for i in 0..s.shapes.len() {
        let sh = s.shapes.get(i).ok_or(BAD)?;
        if sh.id.is_null() {
            check(
                sh.id == ShapeId::NULL
                    && sh.desc.is_none()
                    && sh.owner == BodyId::NULL
                    && sh.next.is_none()
                    && sh.proxy_owner == ProxyOwner::Disabled,
            )?;
        } else {
            check(sh.id.index as usize == i && s.ids.shape.is_valid(i as u32, sh.id.generation))?;
            if sh.data().is_sensor {
                check(sensors.next() == Some(&sh.id))?;
            }
        }
    }
    check(sensors.next().is_none())?;
    check(
        s.continuous.windows(2).all(|x| x[0] < x[1])
            && s.ordered_moves().map(|m| m.body_id).is_sorted(),
    )?;
    for &id in &s.continuous {
        check(s.slot(id)?.set_index == SET_AWAKE)?;
    }
    for (i, m) in s.pending_moves.iter().enumerate() {
        check(s.pending_row(m.body_id) == Some(i))?;
        s.slot(m.body_id)?;
        rotation(m.prev_pose.q)?;
        rotation(m.pose.q)?;
    }
    Ok(())
}
fn constraints<P: WorldPos3>(s: &State<P>) -> Res {
    let mut ids = BTreeSet::new();
    let mut pairs = BTreeSet::new();
    check(s.links.valid())?;
    let stream_iter = ::core::iter::once((None::<u32>, s.links.iter(), &s.contacts)).chain(
        s.sets
            .sleeping_directory()
            .iter()
            .enumerate()
            .filter_map(|(d, opt)| {
                opt.as_ref().map(|x| {
                    (
                        Some(FIRST_SLEEPING_SET + d as u32),
                        LinkIter::sorted(&x.joints),
                        &x.contacts,
                    )
                })
            }),
    );
    for (slab_set, links, contacts) in stream_iter {
        let check_partition = |body_a: BodyId, body_b: BodyId| -> Res {
            let sa = s.slot(body_a)?;
            let sb = s.slot(body_b)?;
            if let Some(set) = slab_set {
                let in_set = sa.set_index == set || sb.set_index == set;
                let outside_dyn = (sa.body_type() == BodyType::Dynamic
                    && sa.set_index != SET_DISABLED
                    && sa.set_index != set)
                    || (sb.body_type() == BodyType::Dynamic
                        && sb.set_index != SET_DISABLED
                        && sb.set_index != set);
                check(in_set && !outside_dyn)
            } else {
                check(sa.set_index < FIRST_SLEEPING_SET && sb.set_index < FIRST_SLEEPING_SET)
            }
        };
        let mut previous = None;
        for (row, j) in links.enumerate() {
            check(previous.is_none_or(|id| id < j.id))?;
            previous = Some(j.id);
            if let Some(set) = slab_set {
                check(s.links.sleeping(j.id) == Some(((set - FIRST_SLEEPING_SET) as usize, row)))?;
            }
            check(ids.insert(j.id) && s.ids.joint.is_valid(j.id.index, j.id.generation))?;
            let mut d = j.desc;
            d.validate()?;
            if let JointKind3d::Path(pc) = &mut d.kind {
                let path = s.paths.get(pc.path_id).ok_or(BAD)?;
                pc.validate_against_path(path)?;
            }
            check_partition(d.body_a, d.body_b)?;
        }
        let mut prev_key = None;
        for p in contacts.live_pairs() {
            check(
                p.shapes[0] != p.shapes[1]
                    && p.shapes[0].index < p.shapes[1].index
                    && prev_key.is_none_or(|k| k < p.key)
                    && pairs.insert(p.key)
                    && p.bodies[0] != p.bodies[1],
            )?;
            prev_key = Some(p.key);
            check_partition(p.bodies[0], p.bodies[1])?;
            let sh0 = s.shape(p.shapes[0])?;
            let sh1 = s.shape(p.shapes[1])?;
            check(sh0.owner == p.bodies[0] && sh1.owner == p.bodies[1])?;
            let expected_sensor = match (sh0.data().is_sensor, sh1.data().is_sensor) {
                (true, _) => Some(0),
                (false, true) => Some(1),
                (false, false) => None,
            };
            check(p.sensor == expected_sensor)?;
        }
    }
    check(ids.len() == s.ids.joint.live_count())?;
    #[cfg(feature = "articulation")]
    for list in [&s.passage.links, &s.passage.requested_links] {
        for &(platform, _) in list {
            check(
                s.passage
                    .surfaces
                    .binary_search_by_key(&platform, |y| y.0)
                    .is_ok(),
            )?;
        }
    }
    // Pending exits may refer to a retired generation, even after its slot has been reused.
    let history = |pool: &IdPool, i, g: u32| {
        g & 1 == 1
            && pool
                .generation_of(i)
                .is_some_and(|now| now == 0 || g <= now)
    };
    let history_body = |id: BodyId| {
        #[cfg(feature = "articulation")]
        if id.generation & 1 == 0 {
            return history(s.trees.event_pools().0, id.index, !id.generation);
        }
        history(&s.ids.body, id.index, id.generation)
    };
    let history_shape = |id: ShapeId| {
        #[cfg(feature = "articulation")]
        if id.generation & 1 == 0 {
            return history(s.trees.event_pools().1, id.index, !id.generation);
        }
        history(&s.ids.shape, id.index, id.generation)
    };
    for (a, b, x, y) in s
        .pending
        .contacts()
        .map(|e| (e.shape_a, e.shape_b, e.body_a, e.body_b))
        .chain(s.pending.sensors().map(|e| {
            (
                e.sensor_shape,
                e.visitor_shape,
                e.sensor_body,
                e.visitor_body,
            )
        }))
    {
        check(
            a != b
                && (x != y || x.generation & 1 == 0)
                && history_shape(a)
                && history_shape(b)
                && history_body(x)
                && history_body(y),
        )?;
    }
    Ok(())
}
fn chunks<P: WorldPos3>(s: &State<P>) -> Res {
    let mut last = s.watermark;
    for op in &s.queue {
        let key = op.binary_parts().0;
        check(last.is_none_or(|x| x < key) && key.0 >= s.tick)?;
        last = Some(key);
    }
    let mut ids = BTreeSet::new();
    let mut mounted = BTreeSet::new();
    let mut keys = BTreeSet::new();
    for c in &s.chunks.entries {
        let slot = s.slot(c.body)?;
        check(
            s.chunks.ids.is_valid(c.id.0, c.id.1)
                && ids.insert(c.id)
                && mounted.insert(c.body)
                && slot.flags() & MOUNTED != 0
                && slot.set_index == SET_STATIC
                && slot.shape_count as usize == c.leaves.len()
                && c.blas.origin == s.sim(slot).position.to_dvec3(),
        )?;
        let empty_stream = c
            .stream
            .as_ref()
            .is_some_and(|(_, _, blob)| blob.binary_parts().1.is_empty());
        check(
            ((empty_stream && c.blas.tree.leaves().is_empty() && c.leaves.len() == 1)
                || (!empty_stream
                    && !c.blas.tree.leaves().is_empty()
                    && c.blas.tree.leaves().len() == c.leaves.len()))
                && c.leaves.windows(2).all(|x| x[0].0 < x[1].0),
        )?;
        if empty_stream {
            let id = c.leaves[0].1;
            let sh = s.shape(id)?;
            check(sh.owner == c.body && sh.data().shape.is_empty())?;
        }
        let mut seen = BTreeSet::new();
        for leaf in c.blas.tree.leaves() {
            let i = c
                .leaves
                .binary_search_by_key(&leaf.leaf_id, |x| x.0)
                .map_err(|_| BAD)?;
            let id = c.leaves[i].1;
            check(
                seen.insert(id)
                    && s.shape(id)?.owner == c.body
                    && leaf.bounds.intersects(leaf.bounds),
            )?;
        }
        if let Some((key, _, blob)) = &c.stream {
            check(blob.binary_parts().0 == c.blas.origin)?;
            check(keys.insert(*key) && c.leaves.len() == 1 && c.leaves[0].0 == 0)?;
        }
    }
    for b in &s.cold.static_set.sims {
        check((s.slot(b.id)?.flags() & MOUNTED != 0) == mounted.contains(&b.id))?;
    }
    check(ids.len() == s.chunks.ids.live_count())
}
pub(super) fn restore<P: WorldPos3>(
    w: &mut World3dCore<P>,
    budget: Option<Budget>,
    limits: BinaryLimits,
) -> Res {
    for m in &w.s.pending_moves {
        w.s.slot(m.body_id)?;
    }
    w.s.rebuild_moves();
    for (i, slab) in w.s.sets.sleeping_directory().iter().enumerate() {
        if let Some(slab) = slab {
            check(
                slab.joints
                    .iter()
                    .all(|j| w.s.ids.joint.is_valid(j.id.index, j.id.generation)),
            )?;
            w.s.links.park(FIRST_SLEEPING_SET + i as u32, &slab.joints);
        }
    }
    bodies(w)?;
    w.awake_multi_shape_count = w.count_awake_multi_shape();
    constraints(&w.s)?;
    chunks(&w.s)?;
    Arc::make_mut(&mut w.s.chunks).rebuild_index();
    w.proxies_by_shape.resize(w.s.shapes.len(), None);
    for &i in &w.s.sets.awake_set.body_indices {
        if w.s.slots.get(i as usize).ok_or(BAD)?.body_type() == BodyType::Dynamic {
            w.islands.try_add_body(i, true)?;
        }
    }
    w.resolve_custom_supports();
    let sleeping = w.s.sets.sleeping_directory().clone();
    for slab in sleeping.iter().flatten() {
        w.index_slab(slab);
    }
    w.broad.relink = true;
    w.refresh_islands()?;
    w.broad.chunks_changed = true;
    w.dirty = true;
    w.refresh_all()?;
    if let Some((b, s, p, pages)) = budget {
        // Bound worst-case rollback & narrow-block preallocation against limits.max_total_bytes
        // so a small frame cannot request multi-GB pools.
        baryx_core::binary::validate_rollback_binary_limits(
            b,
            s,
            p,
            pages,
            4096,
            Some(8192),
            limits,
        )?;
        check(b <= w.s.slots.len() && s <= w.s.shapes.len())?;
        w.reserve_rollback_capacity(b, s, p, pages)?;
    }
    w.publish()
}

pub(super) fn validate_overrides(
    body_ids: &IdPool,
    overrides: &[(BodyId, (Vec3, f32, SymMat3))],
) -> Res {
    let mut prev: Option<BodyId> = None;
    for &(id, (center, inv, inertia)) in overrides {
        finite(center.is_finite() && inv.is_finite())?;
        check(
            body_ids.is_valid(id.index, id.generation)
                && inv > 0.
                && valid_inertia(inertia)
                && prev.is_none_or(|p| p < id),
        )?;
        prev = Some(id);
    }
    Ok(())
}

pub(super) fn validate_sensors_prev<P: WorldPos3>(s: &State<P>) -> Res {
    let endpoint = |id: ShapeId| -> Res<(BodyId, bool)> {
        #[cfg(feature = "articulation")]
        if id.generation & 1 == 0 {
            return Ok((s.trees.collider_body(id).ok_or(BAD)?, false));
        }
        let shape = s.shape(id)?;
        Ok((shape.owner, shape.data().is_sensor))
    };
    let mut prev: Option<(ShapeId, ShapeId)> = None;
    for e in &s.sensors.prev {
        let key = (e.sensor_shape, e.visitor_shape);
        let (a, sensor) = endpoint(e.sensor_shape)?;
        let (b, visitor) = endpoint(e.visitor_shape)?;
        check(
            e.entered
                && e.sensor_shape != e.visitor_shape
                && a == e.sensor_body
                && b == e.visitor_body
                && (sensor || (!visitor && e.sensor_shape < e.visitor_shape))
                && (a != b || a.generation & 1 == 0)
                && prev.is_none_or(|p| p < key),
        )?;
        prev = Some(key);
    }
    Ok(())
}

fn live_bindings_and_proxies<P: WorldPos3>(w: &World3dCore<P>) -> Res {
    let s = &w.s;
    finite(s.gravity.is_finite())?;
    for state in &s.sets.awake_set.states {
        finite(state.lin_vel.is_finite() && state.ang_vel.is_finite())?;
    }
    check(s.sets.awake_set.sims.len() == s.sets.awake_set.states.len())?;
    check(s.sets.awake_set.sims.len() == s.sets.awake_set.body_indices.len())?;

    // Validate all three dynamic broadphase layers plus mounted static chunk TLAS/BLAS trees.
    w.layers.awake.validate_invariants()?;
    w.layers.sleeping.validate_invariants()?;
    w.layers.static_tree.validate_invariants()?;
    s.chunks.tree.validate_invariants()?;
    let mut non_empty_chunks = 0usize;
    for c in &s.chunks.entries {
        c.blas.tree.validate_invariants()?;
        if c.blas.tree.leaf_count() > 0 {
            non_empty_chunks += 1;
        }
    }
    check(s.chunks.tree.leaf_count() == non_empty_chunks)?;

    // Derive expected roots independently of runtime handles. Each unique
    // root key must cover exactly its finite children, including slab order.
    let mut counts = [0usize; 3];
    let mut aggregates = 0;
    let mut covered = 0;
    let mut finite_count = 0;
    for i in 0..s.shapes.len().max(w.proxies_by_shape.len()) {
        let proxy = w.proxies_by_shape.get(i).copied().flatten();
        let Some(sh) = s
            .shapes
            .get(i)
            .filter(|sh| sh.proxy_owner != ProxyOwner::Disabled)
        else {
            check(proxy.is_none())?;
            continue;
        };
        finite_count += 1;
        let owner = sh.proxy_owner;
        let p = w.layers.tree(owner).proxy(proxy.ok_or(BAD)?).ok_or(BAD)?;
        if p.leaf_id != i as u32 {
            continue;
        }
        counts[match owner {
            ProxyOwner::Awake => 0,
            ProxyOwner::Sleeping => 1,
            ProxyOwner::Static => 2,
            _ => return Err(BAD),
        }] += 1;
        let mut bounds = Aabb3::EMPTY;
        let mut filter = CollisionFilter::NONE;
        let mut count = 0;
        let mut cursor = if owner == ProxyOwner::Static {
            Some(sh.id)
        } else {
            s.sim(s.slot(sh.owner)?).head
        };
        while let Some(id) = cursor {
            let child = s.shape(id)?;
            cursor = if owner == ProxyOwner::Static {
                None
            } else {
                child.next
            };
            if child.proxy_owner == ProxyOwner::Disabled {
                continue;
            }
            check(
                (count != 0 || child.id == sh.id)
                    && child.proxy_owner == owner
                    && w.proxies_by_shape.get(id.index as usize) == Some(&proxy),
            )?;
            let a = s.bounds(child);
            bounds = bounds.union(a);
            filter.memberships |= child.data().filter.memberships;
            filter.filters |= child.data().filter.filters;
            if w.layers.aggregates.has(sh.owner.index) {
                check(w.layers.aggregates.lane(sh.owner.index, count) == Some((id.index, a)))?;
            }
            count += 1;
        }
        let expected = if count > 1 {
            aggregates += 1;
            SpatialLeaf::Body(sh.owner.index)
        } else {
            SpatialLeaf::Shape(i as u32)
        };
        check(
            count != 0
                && w.layers.aggregates.valid_layout(sh.owner.index, count)
                && SpatialLeaf::resolve(&s.shapes, p.leaf_id) == expected
                && p.filter == filter
                && p.tight_aabb == bounds,
        )?;
        covered += count;
    }
    check(
        covered == finite_count
            && w.layers.aggregates.valid_directory(aggregates)
            && counts
                == [
                    w.layers.awake.active_count(),
                    w.layers.sleeping.active_count(),
                    w.layers.static_tree.active_count(),
                ],
    )?;

    // Validate ignored body pairs, mass overrides, compounds, passage tables, and sensor cache.
    let mut prev_ignored = None;
    for (&(a, b), &mask) in s.ignored.entries().iter().zip(s.ignored.masks()) {
        s.slot(a)?;
        s.slot(b)?;
        check(a < b && mask != 0 && prev_ignored.is_none_or(|p| p < (a, b)))?;
        prev_ignored = Some((a, b));
    }
    validate_overrides(&s.ids.body, &s.ids.overrides)?;
    let mut bound = BTreeSet::new();
    let mut prev_handle: Option<CompoundHandle3d> = None;
    for b in &s.ids.compounds.0 {
        let slot = s.slot(b.handle.body)?;
        check(
            slot.flags() & MOUNTED == 0
                && prev_handle.is_none_or(|p| p < b.handle)
                && b.shapes.len() == b.ids.generations().len(),
        )?;
        for (&g, &sid) in b.ids.generations().iter().zip(&b.shapes) {
            check((g & 1 == 0) == sid.is_none())?;
            if let Some(id) = sid {
                check(s.shape(id)?.owner == b.handle.body && bound.insert(id))?;
            }
        }
        prev_handle = Some(b.handle);
    }
    let p = &s.passage;
    for (idx, &(sid, bid, n, _)) in p.surfaces.iter().enumerate() {
        let sh = s.shape(sid)?;
        let owner_slot = s.slot(bid)?;
        let norm_sq = n.length_squared();
        check(
            sh.owner == bid
                && !sh.data().is_sensor
                && owner_slot.body_type() != BodyType::Dynamic
                && norm_sq.is_finite()
                && (0.98..=1.02).contains(&norm_sq)
                && (idx == 0 || p.surfaces[idx - 1].0 < sid),
        )?;
    }
    for list in [&p.active, &p.requests] {
        for (idx, &x) in list.iter().enumerate() {
            check(
                p.surfaces.binary_search_by_key(&x.0, |y| y.0).is_ok()
                    && s.shape(x.2)?.owner == x.1
                    && (idx == 0 || list[idx - 1] < x),
            )?;
        }
    }
    for (idx, &(pair, v)) in p.latches.iter().enumerate() {
        check(v != 0 && pair[0] != pair[1] && (idx == 0 || p.latches[idx - 1].0 < pair))?;
        for id in pair {
            if id.generation & 1 != 0 {
                s.shape(id)?;
            } else {
                #[cfg(feature = "articulation")]
                check(s.trees.has_collider(id))?;
                #[cfg(not(feature = "articulation"))]
                return Err(BAD);
            }
        }
    }
    validate_sensors_prev(s)?;
    #[cfg(feature = "articulation")]
    s.trees.validate_invariants(s)?;
    if !w.broad.relink {
        for &i in &s.sets.awake_set.body_indices {
            if s.slots.get(i as usize).ok_or(BAD)?.body_type() == BodyType::Dynamic {
                check(w.islands.island_of(i).is_some())?;
            }
        }
    }
    Ok(())
}

impl<P: WorldPos3> World3dCore<P> {
    /// Verifies internal topology, solver-set storage, broadphase BVH4 layers, proxy ownership,
    /// streaming chunks, constraints, articulations, and handle-generation invariants without
    /// mutating the world.
    pub fn validate_invariants(&self) -> Res {
        bodies(self)?;
        check(self.awake_multi_shape_count == self.count_awake_multi_shape())?;
        check(self.s.hooked_shape_count == self.s.count_hooked_shapes())?;
        constraints(&self.s)?;
        chunks(&self.s)?;
        live_bindings_and_proxies(self)
    }
}

#[cfg(test)]
mod invariant_tests {
    use super::*;
    use geom::{Box3d, Sphere3d};

    #[test]
    fn awake_multi_shape_count_tracks_edits_migrations_and_restore() {
        let mut w = World3d::new();
        let check_count = |world: &World3d, count| {
            assert_eq!(world.awake_multi_shape_count, count);
            world.validate_invariants().unwrap();
        };
        let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        let shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.2).unwrap()));
        w.attach_shape(id, shape.clone()).unwrap();
        check_count(&w, 0);
        let second = w.attach_shape(id, shape.clone()).unwrap();
        check_count(&w, 1);
        let third = w.attach_shape(id, shape.clone()).unwrap();
        check_count(&w, 1);
        w.detach_shape(third).unwrap();
        w.set_body_sleeping(id, true).unwrap();
        check_count(&w, 0);
        w.set_body_sleeping(id, false).unwrap();
        check_count(&w, 1);
        w.set_body_enabled(id, false).unwrap();
        check_count(&w, 0);
        w.set_body_enabled(id, true).unwrap();
        check_count(&w, 1);
        let mut snap = World3dSnapshot::default();
        w.capture_snapshot(&mut snap);
        w.detach_shape(second).unwrap();
        check_count(&w, 0);
        w.step(1. / 60.).unwrap();
        check_count(&w, 0);
        w.restore_snapshot(&snap).unwrap();
        check_count(&w, 1);
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes).unwrap();
        let mut decoded = World3d::new();
        decoded.decode_binary_state(&bytes).unwrap();
        check_count(&decoded, 1);
        decoded.destroy_body(id).unwrap();
        check_count(&decoded, 0);
        let mut ids = Vec::new();
        decoded
            .create_bodies_batch(
                &[BodyBatchItem3d {
                    body: BodyDesc3d::dynamic_at(Vec3::ZERO),
                    shapes: &[shape.clone(), shape],
                    enabled: true,
                }],
                &mut ids,
            )
            .unwrap();
        check_count(&decoded, 1);
        decoded.awake_multi_shape_count = 0;
        assert!(decoded.validate_invariants().is_err());
    }

    #[test]
    fn infinite_damping_or_sleep_time_invalidates_body() {
        let mut w = World3d::new();
        w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        let saved = w.s.sets.awake_set.sims[0];
        for field in 0..3 {
            let b = &mut w.s.sets.awake_set.sims[0];
            match field {
                0 => b.linear_damping = f32::INFINITY,
                1 => b.angular_damping = f32::INFINITY,
                _ => b.sleep = f32::INFINITY,
            }
            assert!(w.validate_invariants().is_err());
            w.s.sets.awake_set.sims[0] = saved;
            w.validate_invariants().unwrap();
        }
    }

    #[test]
    fn live_validate_invariants_accepts_healthy_and_rejects_corrupted_state() {
        let mut w = World3d::new();
        let floor = w
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        w.attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(10.0, 0.5, 10.0)).unwrap(),
            )),
        )
        .unwrap();
        let dyn_body = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0)))
            .unwrap();
        w.attach_shape(
            dyn_body,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
        w.validate_invariants().unwrap();
        w.step(1.0 / 60.0).unwrap();
        w.validate_invariants().unwrap();

        // Corrupt proxy bijection -> must fail.
        let saved = w.proxies_by_shape[0].take();
        assert!(w.validate_invariants().is_err());
        w.proxies_by_shape[0] = saved;
        w.validate_invariants().unwrap();

        // Corrupt awake velocity with NaN -> must fail.
        let prev_v = w.s.sets.awake_set.states[0].lin_vel;
        w.s.sets.awake_set.states[0].lin_vel = Vec3::new(f32::NAN, 0.0, 0.0);
        assert!(w.validate_invariants().is_err());
        w.s.sets.awake_set.states[0].lin_vel = prev_v;
        w.validate_invariants().unwrap();

        // Stale proxy bounds after moving a body without updating proxy -> must fail.
        let prev_p = w.s.sets.awake_set.sims[0].position;
        w.s.sets.awake_set.sims[0].position = prev_p + Vec3::new(5.0, 0.0, 0.0);
        assert!(w.validate_invariants().is_err());
        w.s.sets.awake_set.sims[0].position = prev_p;
        w.validate_invariants().unwrap();
    }

    #[test]
    fn live_validate_accepts_stashed_mass_override_and_quarantined_compound() {
        let mut w = World3d::new();
        let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::Y)).unwrap();
        w.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
        w.set_body_mass_properties(b, 2.0, Vec3::ZERO, SymMat3::from_diagonal(Vec3::ONE))
            .unwrap();
        w.validate_invariants().unwrap();
        for ty in [BodyType::Kinematic, BodyType::Static, BodyType::Dynamic] {
            w.set_body_type(b, ty).unwrap();
            w.validate_invariants().unwrap();
            let mut wire = Vec::new();
            w.encode_binary_state(&mut wire).unwrap();
            let mut restored = World3d::new();
            restored.decode_binary_state(&wire).unwrap();
            restored.validate_invariants().unwrap();
        }

        // MutableCompoundShape3d body that gets quarantined must remain valid.
        let cbody = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(3.0, 5.0, 0.0)))
            .unwrap();
        let mut comp = MutableCompoundShape3d::new();
        comp.add_child(
            Shape3d::Sphere(Sphere3d::try_new(0.3).unwrap()),
            Transform3::IDENTITY,
            1.0,
        )
        .unwrap();
        w.attach_mutable_compound(cbody, &comp).unwrap();
        w.set_gravity(Vec3::new(0.0, -1.0e20, 0.0)).unwrap();
        w.set_body_gravity_scale(cbody, 1.0e20).unwrap();
        w.step(1.0 / 60.0).unwrap();
        assert!(w.events().quarantined.iter().any(|q| q.body_id == cbody));
        w.validate_invariants().unwrap();
        let mut wire = Vec::new();
        w.encode_binary_state(&mut wire).unwrap();
        let mut restored = World3d::new();
        restored.decode_binary_state(&wire).unwrap();
        restored.validate_invariants().unwrap();
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            restored.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }

    #[test]
    fn sensor_directory_must_match_live_shapes() {
        let mut w = World3d::new();
        let body = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let mut shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
        let solid = w.attach_shape(body, shape.clone()).unwrap();
        shape.is_sensor = true;
        let sensor = w.attach_shape(body, shape).unwrap();
        w.validate_invariants().unwrap();
        w.s.sensors.ids.clear();
        assert!(w.validate_invariants().is_err());
        w.s.sensors.ids.extend([solid, sensor]);
        assert!(w.validate_invariants().is_err());
    }

    #[test]
    fn sleeping_slab_requires_sorted_handles_even_with_consistent_slots() {
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        for p in [Vec3::ZERO, Vec3::Y] {
            let id = w.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
            w.attach_shape(
                id,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
            )
            .unwrap();
        }
        for _ in 0..60 {
            w.step(1. / 60.).unwrap();
        }
        w.validate_invariants().unwrap();
        let dir = Arc::make_mut(w.s.sets.sleeping_directory_mut());
        let slab = Arc::make_mut(dir.iter_mut().flatten().next().unwrap());
        assert_eq!(slab.bodies.len(), 2);
        slab.bodies.swap(0, 1);
        let (a, b) = (slab.bodies[0].id, slab.bodies[1].id);
        w.slot_mut(a.index).unwrap().local_index = 0;
        w.slot_mut(b.index).unwrap().local_index = 1;
        assert!(w.validate_invariants().is_err());
    }

    #[cfg(feature = "articulation")]
    #[test]
    fn live_validate_accepts_articulation_self_sensor_and_retired_pending_exit() {
        struct ForceSensorHooks;
        impl PhysicsHooks3d for ForceSensorHooks {
            fn hook_scope(&self) -> ContactHookScope {
                ContactHookScope::All
            }
            fn modify_solver_contacts(&self, contact: &mut SolverContact3d) {
                contact.mode = ContactResponseMode::Sensor;
            }
        }

        let mut w = World3d::new();
        let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
        let l1 = tree
            .add_link(
                0,
                Transform3::IDENTITY,
                LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::splat(0.2)),
                ArticulationJoint::Revolute {
                    axis: Vec3::Z,
                    limits: None,
                    drive: None,
                },
                JointState::default(),
            )
            .unwrap();
        let l2 = tree
            .add_link(
                l1,
                Transform3::IDENTITY,
                LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::splat(0.2)),
                ArticulationJoint::Revolute {
                    axis: Vec3::Z,
                    limits: None,
                    drive: None,
                },
                JointState::default(),
            )
            .unwrap();
        tree.set_self_collision(true);
        let aid = w.create_articulation(tree).unwrap();
        let ball = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
        w.attach_articulation_shape(w.articulation_link(aid, 0).unwrap(), ball.clone())
            .unwrap();
        w.attach_articulation_shape(w.articulation_link(aid, l2).unwrap(), ball)
            .unwrap();

        w.step_with_hooks(1.0 / 60.0, &InlineScheduler, &ForceSensorHooks)
            .unwrap();
        assert!(!w.s.sensors.prev.is_empty());
        w.validate_invariants().unwrap();

        // Destroying the articulation enqueues even-gen pending sensor Exit -> must validate & roundtrip.
        w.destroy_articulation(aid).unwrap();
        assert!(w.s.pending.sensors().len() > 0);
        w.validate_invariants().unwrap();
        let mut wire = Vec::new();
        w.encode_binary_state(&mut wire).unwrap();
        let mut restored = World3d::new();
        restored.decode_binary_state(&wire).unwrap();
        restored.validate_invariants().unwrap();
        restored.step(1.0 / 60.0).unwrap();
        assert!(restored.events().sensors.iter().any(|e| !e.entered));
    }
}
