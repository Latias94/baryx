use super::*;

// Only a real rear overlap initiates passage. A sibling already passing
// through the same surface must not change which children initiate it.
pub(in crate::world) fn latch_passages<P: WorldPos3>(
    s: &mut State<P>,
    hits: &[(PairKey, usize)],
) -> Res {
    for &(key, _) in hits {
        let (x, y) = key.shapes();
        for (x, y) in [(x, y), (y, x)] {
            let (surface, other) = (s.by_index(x), s.by_index(y));
            if !other.data().is_sensor
                && s.passage
                    .surfaces
                    .binary_search_by_key(&surface.id, |x| x.0)
                    .is_ok()
                && s.passage.starts_passage(s, surface, other)?
                && s.overlaps(surface.id, other.id)?
            {
                s.passage.latch(surface.id, other.owner, other.id);
            }
        }
    }
    Ok(())
}

// Passage policy can suppress a whole pair. Rebuild the selection only for
// that dense policy or an explicit request to edit every solid pair.
fn select_hits<P: WorldPos3>(
    s: &State<P>,
    block: &mut contacts::NarrowBlock,
    hooks: Option<&dyn PhysicsHooks3d>,
) -> Res {
    let hits = &mut block.hits;
    let patches = &mut block.manifolds;
    block.hooked_hits.clear();
    let mut read = 0;
    let mut write = 0;
    let mut pairs = 0;
    for i in 0..hits.len() {
        let (key, count) = hits[i];
        let (x, y) = key.shapes();
        let (a, b) = (s.by_index(x), s.by_index(y));
        let sensor = a.data().is_sensor || b.data().is_sensor;
        let mut suppressed = false;
        if !sensor && !s.passage.surfaces.is_empty() {
            for (surface, other) in [(a, b), (b, a)] {
                if s.passage
                    .surfaces
                    .binary_search_by_key(&surface.id, |x| x.0)
                    .is_ok()
                    && s.passage.suppresses(s, surface, other)?
                {
                    suppressed = true;
                    break;
                }
            }
        }
        if suppressed {
            read += count;
            continue;
        }
        if !sensor && hooks.is_some_and(|h| accepts(h, a.data(), b.data())) {
            block.hooked_hits.push((pairs as u8, write as u8));
        }
        if write != read {
            patches.copy_within(read..read + count, write);
            hits[pairs] = (key, count);
        }
        pairs += 1;
        write += count;
        read += count;
    }
    patches.truncate(write);
    hits.truncate(pairs);
    Ok(())
}

pub(in crate::world) fn modify<P: WorldPos3>(
    s: &mut State<P>,
    cache: &mut HookCache,
    block: &mut contacts::NarrowBlock,
    (indices, pool): (&mut Vec<u32>, &mut Vec<SolverContact3d>),
    hooks: Option<&dyn PhysicsHooks3d>,
    combiners: MaterialCombiners,
) -> Res {
    indices.clear();
    if !s.passage.surfaces.is_empty()
        || hooks.is_some_and(|h| h.hook_scope() == ContactHookScope::All)
    {
        select_hits(s, block, hooks)?;
    }
    let Some(h) = hooks else { return Ok(()) };
    for &(hit, start) in &block.hooked_hits {
        let (key, count) = block.hits[hit as usize];
        let read = start as usize;
        let (x, y) = key.shapes();
        let (a, b) = (s.by_index(x), s.by_index(y));
        let mut update = None;
        let ba = s.sim(s.slot(a.owner)?);
        let bb = s.sim(s.slot(b.owner)?);
        let anchor = contact_origin(ba, a.data(), bb, b.data());
        indices.resize(read, u32::MAX);
        for (ordinal, patch) in block.manifolds[read..read + count].iter().enumerate() {
            let gap = patch
                .points()
                .iter()
                .fold(f32::INFINITY, |x, p| min_f32(x, p.separation));
            let mut edit = SolverContact3d::from_slots(
                a,
                b,
                patch.normal,
                gap,
                patch.subshape_materials,
                &s.materials,
                combiners,
            )?;
            edit.geometry(patch, anchor);
            let latch = update.unwrap_or_else(|| s.passage.get(edit.shapes));
            if cache.edits.get((edit.shapes, ordinal)).is_some() {
                edit = cache.apply(h, edit, ordinal, latch)?;
            } else {
                edit.latch_state = latch;
                edit.run_tier(|c| h.modify_solver_contacts(c))?;
            }
            update = Some(edit.latch_state);
            if pool.len() >= u32::MAX as usize {
                return Err(PhysicsError::CapacityExceeded);
            }
            indices.push(pool.len() as u32);
            pool.push(edit);
        }
    }
    Ok(())
}

// Tier 3 starts only after every block has completed Tier 2.
pub(in crate::world) fn order_and_pack<P: WorldPos3>(
    s: &mut State<P>,
    cache: &mut HookCache,
    block: &mut contacts::NarrowBlock,
    indices: &mut Vec<u32>,
    pool: &mut [SolverContact3d],
    h: &dyn PhysicsHooks3d,
) -> Res {
    if indices.is_empty() {
        return Ok(());
    }
    let mut any_vetoed = false;
    for &(hit, start) in &block.hooked_hits {
        let (key, count) = block.hits[hit as usize];
        let read = start as usize;
        let mut overlap = None;
        for (ordinal, &index) in indices[read..read + count].iter().enumerate() {
            let edit = &mut pool[index as usize];
            let patch_key = (edit.shapes, ordinal);
            if cache.edits.get(patch_key).is_none() {
                cache.order(h, patch_key, edit)?;
            }
            if edit.geometry_edited() {
                let patch = &mut block.manifolds[read + ordinal];
                let (x, y) = key.shapes();
                let (a, b) = (s.by_index(x), s.by_index(y));
                let ba = s.sim(s.slot(a.owner)?);
                let bb = s.sim(s.slot(b.owner)?);
                let anchor = contact_origin(ba, a.data(), bb, b.data());
                let ta = pose(ba, anchor, a.data());
                let tb = pose(bb, anchor, b.data());
                patch.normal = edit.normal;
                // A plane's local origin can be arbitrarily far from the finite COM.
                // Bake the edited gap into the finite anchor so the solver can
                // keep its ordinary COM-relative plane path.
                let plane = match (a.data().shape.baked(), b.data().shape.baked()) {
                    (Shape3d::HalfSpace(_), _) => Some((true, ba, a.data(), bb, b.data())),
                    (_, Shape3d::HalfSpace(_)) => Some((false, bb, b.data(), ba, a.data())),
                    _ => None,
                };
                if let Some((first, ground, surface, body, desc)) = plane {
                    let origin = body.com().to_dvec3();
                    let Some(Shape3d::HalfSpace(h)) = planes::relative(ground, surface, origin)
                    else {
                        return Err(BAD);
                    };
                    let tf = query::relative_instance(body, desc, origin);
                    let outward = if first { edit.normal } else { -edit.normal };
                    for (i, p) in patch.points_mut().iter_mut().enumerate() {
                        let anchor = if first {
                            &mut p.local_anchor_b
                        } else {
                            &mut p.local_anchor_a
                        };
                        let arm = tf.p + tf.q.rotate(*anchor);
                        p.separation = edit.separations[i];
                        *anchor +=
                            tf.q.inv_rotate(outward * (p.separation + h.offset - arm.dot(outward)));
                        finite(anchor.is_finite())?;
                    }
                    edit.normal_edited = false;
                    edit.gap_edits = 0;
                } else {
                    // Solver kernels derive gaps from local witnesses. Rebuild them symmetrically.
                    for (i, p) in patch.points_mut().iter_mut().enumerate() {
                        if edit.normal_edited || edit.gap_edits & (1 << i) != 0 {
                            p.separation = edit.separations[i];
                            let half = edit.normal * (p.separation * 0.5);
                            p.local_anchor_a = ta.q.inv_rotate(p.point - ta.p - half);
                            p.local_anchor_b = tb.q.inv_rotate(p.point - tb.p + half);
                            finite(p.local_anchor_a.is_finite() && p.local_anchor_b.is_finite())?;
                        }
                    }
                }
            }
            if !edit.solves() {
                any_vetoed = true;
                if edit.separation <= 0.
                    && let Some(event) = edit.sensor_event()
                {
                    overlap = Some(event);
                }
            }
        }
        if let Some(event) = overlap {
            s.sensors.next.push(event);
        }
    }
    if any_vetoed {
        compact(block, indices, pool);
    }
    Ok(())
}

fn compact(block: &mut contacts::NarrowBlock, indices: &mut Vec<u32>, pool: &[SolverContact3d]) {
    let (mut read, mut write) = (0, 0);
    block.hits.retain_mut(|(_, count)| {
        let first = write;
        for m in read..read + *count {
            let index = indices.get(m).copied().unwrap_or(u32::MAX);
            if pool.get(index as usize).is_some_and(|e| !e.solves()) {
                continue;
            }
            if write != m {
                block.manifolds[write] = block.manifolds[m];
                if let Some(slot) = indices.get_mut(write) {
                    *slot = index;
                }
            }
            write += 1;
        }
        read += *count;
        *count = write - first;
        *count != 0
    });
    block.manifolds.truncate(write);
    indices.truncate(write);
    while indices.last() == Some(&u32::MAX) {
        indices.pop();
    }
}
