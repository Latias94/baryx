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
                && b.linear_damping >= 0.
                && b.angular_damping >= 0.
                && b.steps <= 64
                && b.iters <= 64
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
        check(!slab.bodies.is_empty())?;
        total += slab.bodies.len();
    }
    planes.sort_unstable();
    check(total == live && shapes == s.ids.shape.live_count() && planes == s.ids.planes)?;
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
        }
    }
    check(
        s.continuous.windows(2).all(|x| x[0] < x[1])
            && s.pending_moves
                .windows(2)
                .all(|x| x[0].body_id < x[1].body_id),
    )?;
    for &id in &s.continuous {
        check(s.slot(id)?.set_index == SET_AWAKE)?;
    }
    for m in &s.pending_moves {
        s.slot(m.body_id)?;
        rotation(m.prev_pose.q)?;
        rotation(m.pose.q)?;
    }
    Ok(())
}
fn constraints<P: WorldPos3>(s: &State<P>) -> Res {
    let mut ids = BTreeSet::new();
    let mut pairs = BTreeSet::new();
    let stream_iter = ::core::iter::once((None::<u32>, &s.links, &s.contacts)).chain(
        s.sets
            .sleeping_directory()
            .iter()
            .enumerate()
            .filter_map(|(d, opt)| {
                opt.as_ref()
                    .map(|x| (Some(FIRST_SLEEPING_SET + d as u32), &x.joints, &x.contacts))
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
        for j in links {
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
                && x != y
                && [a, b]
                    .iter()
                    .all(|id| history(&s.ids.shape, id.index, id.generation))
                && [x, y]
                    .iter()
                    .all(|id| history(&s.ids.body, id.index, id.generation)),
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
    bodies(w)?;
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
        w.index_slab(slab, true);
    }
    w.broad.relink = true;
    w.refresh_islands()?;
    w.broad.chunks_changed = true;
    w.dirty = true;
    w.refresh_all()?;
    if let Some((b, s, p, pages)) = budget {
        // Bound worst-case rollback & narrow-block preallocation against limits.max_total_bytes
        // so a small frame cannot request multi-GB pools.
        let max_pairs =
            (limits.max_total_bytes / 4096).min(limits.max_shapes.max(64).saturating_mul(64));
        let max_pages = 8192usize;
        let est_bytes = b
            .saturating_mul(1024)
            .saturating_add(s.saturating_mul(512))
            .saturating_add(p.saturating_mul(4096))
            .saturating_add(
                pages.saturating_mul(
                    b.max(1)
                        .saturating_mul(128)
                        .saturating_add(s.max(1).saturating_mul(128)),
                ),
            );
        check_limit(BinaryLimitKind::Bodies, b, limits.max_bodies)?;
        check_limit(BinaryLimitKind::Shapes, s, limits.max_shapes)?;
        check_limit(
            BinaryLimitKind::TotalBytes,
            est_bytes,
            limits.max_total_bytes,
        )?;
        check(
            b <= w.s.slots.len() && s <= w.s.shapes.len() && p <= max_pairs && pages <= max_pages,
        )?;
        w.reserve_rollback_capacity(b, s, p, pages)?;
    }
    w.publish()
}
