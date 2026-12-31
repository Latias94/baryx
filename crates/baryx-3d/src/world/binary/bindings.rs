//! Generational shape bindings and host contact policy.
use super::*;

pub(super) fn encode<P: WorldPos3>(w: &mut BinaryWriter<'_>, s: &State<P>) -> Res {
    s.ignored.encode_binary(w)?;
    w.u64(s.ids.planes.len() as u64)?;
    for id in &s.ids.planes {
        w.u64(id.raw())?;
    }
    w.u64(s.ids.compounds.0.len() as u64)?;
    for x in &s.ids.compounds.0 {
        w.u64(x.handle.body.raw())?;
        w.u32(x.handle.ordinal)?;
        pool(w, &x.ids)?;
        for id in &x.shapes {
            w.u64(id.unwrap_or_default().raw())?;
        }
    }
    let p = &s.passage;
    w.u64(p.surfaces.len() as u64)?;
    for (id, b, n, _) in &p.surfaces {
        w.u64(id.raw())?;
        w.u64(b.raw())?;
        v3w(w, *n)?;
    }
    for list in [&p.active, &p.requests] {
        w.u64(list.len() as u64)?;
        for (a, b, c) in list {
            w.u64(a.raw())?;
            w.u64(b.raw())?;
            w.u64(c.raw())?;
        }
    }
    w.u64(p.latches.len() as u64)?;
    for ([a, b], v) in &p.latches {
        w.u64(a.raw())?;
        w.u64(b.raw())?;
        w.u64(*v)?;
    }
    Ok(())
}
pub(super) fn decode<P: WorldPos3>(
    r: &mut BinaryReader<'_>,
    budget: &mut BinaryBudget,
    s: &mut State<P>,
) -> Res {
    let l = budget.limits();
    let mut last = None;
    for _ in 0..records(r, l.max_bodies.saturating_mul(l.max_bodies), 16)? {
        let (a, b, mask) = baryx_core::IgnoredPairs::decode_pair(body(r)?, body(r)?, r)?;
        let pair = (a, b);
        s.slot(pair.0)?;
        s.slot(pair.1)?;
        check(pair.0 < pair.1 && last.is_none_or(|x| x < pair))?;
        last = Some(pair);
        s.ignored.set_mask(a, b, mask);
    }
    let plane_count = r.limited_records(BinaryLimitKind::Shapes, l.max_shapes, 8)?;
    let mut planes = vec_reserve(plane_count)?;
    for _ in 0..plane_count {
        planes.push(shape_id(r)?);
    }
    let mut bindings = compound::Bindings::default();
    let mut bound = alloc::collections::BTreeSet::new();
    let mut compound_slots = 0usize;
    for _ in 0..r.limited_records(BinaryLimitKind::Shapes, l.max_shapes, 28)? {
        let handle = CompoundHandle3d {
            body: body(r)?,
            ordinal: r.u32()?,
        };
        check(s.slot(handle.body)?.flags() & MOUNTED == 0)?;
        let ordinal = bindings
            .0
            .last()
            .filter(|x| x.handle.body == handle.body)
            .map_or(0, |x| x.handle.ordinal.saturating_add(1));
        check(handle.ordinal == ordinal && bindings.0.last().is_none_or(|x| x.handle < handle))?;
        let ids = pool_read_cumulative(
            r,
            &mut compound_slots,
            l.max_shapes,
            BinaryLimitKind::Shapes,
        )?;
        let mut shapes = vec_reserve(ids.high_water_mark())?;
        for &g in ids.generations() {
            let id = shape_id(r)?;
            check(if g & 1 == 0 {
                id == ShapeId::NULL
            } else {
                !id.is_null()
            })?;
            if !id.is_null() {
                check(s.shape(id)?.owner == handle.body && bound.insert(id))?;
            }
            shapes.push((!id.is_null()).then_some(id));
        }
        bindings.0.push(compound::Binding {
            handle,
            ids,
            shapes,
        });
    }
    let ids = Arc::make_mut(&mut s.ids);
    ids.planes = planes;
    ids.compounds = bindings;
    let mut p = ::core::mem::take(&mut s.passage);
    for _ in 0..r.limited_records(BinaryLimitKind::Shapes, l.max_shapes, 28)? {
        let (a, b, n) = (shape_id(r)?, body(r)?, v3r(r)?);
        let sh = s.shape(a)?;
        let owner_slot = s.slot(b)?;
        let norm_sq = n.length_squared();
        check(
            sh.owner == b
                && !sh.data().is_sensor
                && owner_slot.body_type() != BodyType::Dynamic
                && norm_sq.is_finite()
                && (0.98..=1.02).contains(&norm_sq)
                && p.surfaces.last().is_none_or(|x| x.0 < a),
        )?;
        p.surfaces
            .push((a, b, n, support_height(&sh.data().shape, n)));
    }
    let pairs = l.max_shapes.saturating_mul(l.max_shapes);
    for list in [&mut p.active, &mut p.requests] {
        for _ in 0..records(r, pairs, 24)? {
            let x = (shape_id(r)?, body(r)?, shape_id(r)?);
            check(
                p.surfaces.binary_search_by_key(&x.0, |y| y.0).is_ok()
                    && s.shape(x.2)?.owner == x.1
                    && list.last().is_none_or(|y| *y < x),
            )?;
            list.push(x);
        }
    }
    for _ in 0..records(r, pairs, 24)? {
        let pair = [shape_id(r)?, shape_id(r)?];
        let v = r.u64()?;
        check(v != 0 && pair[0] != pair[1] && p.latches.last().is_none_or(|x| x.0 < pair))?;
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
        p.latches.push((pair, v));
    }
    s.passage = p;
    Ok(())
}
