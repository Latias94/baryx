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

pub(in crate::world) fn modify<P: WorldPos3>(
    s: &mut State<P>,
    cache: &mut HookCache,
    hits: &mut Vec<(PairKey, usize)>,
    patches: &mut Vec<Manifold3d>,
    (indices, pool): (&mut Vec<u32>, &mut Vec<SolverContact3d>),
    hooks: Option<&dyn PhysicsHooks3d>,
    combiners: MaterialCombiners,
) -> Res<bool> {
    indices.clear();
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
        let Some(h) = hooks.filter(|&h| !sensor && accepts(h, a.data(), b.data())) else {
            if write != read {
                patches.copy_within(read..read + count, write);
            }
            hits[pairs] = (key, count);
            pairs += 1;
            write += count;
            read += count;
            continue;
        };
        let mut update = None;
        let ba = s.sim(s.slot(a.owner)?);
        let bb = s.sim(s.slot(b.owner)?);
        let anchor = contact_origin(ba, a.data(), bb, b.data());
        for m in read..read + count {
            let patch = patches[m];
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
            edit.geometry(&patch, anchor);
            let latch = update.unwrap_or_else(|| s.passage.get(edit.shapes));
            if cache.edits.get((edit.shapes, m - read)).is_some() {
                edit = cache.apply(h, edit, m - read, latch)?;
            } else {
                edit.latch_state = latch;
                edit.run_tier(|c| h.modify_solver_contacts(c))?;
            }
            update = Some(edit.latch_state);
            if pool.len() >= u32::MAX as usize {
                return Err(PhysicsError::CapacityExceeded);
            }
            indices.resize(write, u32::MAX);
            indices.push(pool.len() as u32);
            pool.push(edit);
            patches[write] = patch;
            write += 1;
        }
        hits[pairs] = (key, count);
        pairs += 1;
        read += count;
    }
    patches.truncate(write);
    hits.truncate(pairs);
    Ok(write != read || !indices.is_empty())
}

// Only start Tier 3 once every narrowphase block has finished Tier 2. The sparse
// override indices double as staging storage until disabled patches are removed.
pub(in crate::world) fn order_and_pack<P: WorldPos3>(
    s: &mut State<P>,
    cache: &mut HookCache,
    hits: &mut Vec<(PairKey, usize)>,
    patches: &mut Vec<Manifold3d>,
    indices: &mut Vec<u32>,
    pool: &mut [SolverContact3d],
    h: &dyn PhysicsHooks3d,
) -> Res {
    if indices.is_empty() {
        return Ok(());
    }
    let (mut read, mut write, mut pairs) = (0, 0, 0);
    for i in 0..hits.len() {
        let (key, count) = hits[i];
        let (x, y) = key.shapes();
        let (a, b) = (s.by_index(x), s.by_index(y));
        let mut overlap = None;
        let first = write;
        for m in read..read + count {
            let mut patch = patches[m];
            let index = indices.get(m).copied().unwrap_or(u32::MAX);
            let Some(edit) = pool.get_mut(index as usize) else {
                patches[write] = patch;
                if let Some(slot) = indices.get_mut(write) {
                    *slot = u32::MAX;
                }
                write += 1;
                continue;
            };
            let key = (edit.shapes, m - read);
            if cache.edits.get(key).is_none() {
                cache.order(h, key, edit)?;
            }
            if edit.geometry_edited() {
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
            if edit.solves() {
                patches[write] = patch;
                indices[write] = index;
                write += 1;
            } else if edit.separation <= 0.
                && let Some(event) = edit.sensor_event()
            {
                overlap = Some(event);
            }
        }
        if let Some(event) = overlap {
            s.sensors.next.push(event);
        }
        if write > first {
            hits[pairs] = (key, write - first);
            pairs += 1;
        }
        read += count;
    }
    patches.truncate(write);
    hits.truncate(pairs);
    indices.truncate(write);
    Ok(())
}
