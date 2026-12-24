//! Generational shape bindings and host contact policy.
use super::*;

// IgnoredPairs only exposes membership. Skip the pair scan for the common empty directory.
fn exclusions<P: WorldPos3>(s: &State<P>) -> Vec<(BodyId, BodyId)> {
    let mut h = CanonicalHasher::new("baryx.ignored");
    let empty = h.finalize();
    s.ignored.encode_canonical(&mut h);
    let mut pairs = Vec::new();
    if h.finalize() != empty {
        let bodies: Vec<_> = s
            .ids
            .body
            .generations()
            .iter()
            .enumerate()
            .filter(|&(_, g)| g & 1 == 1)
            .map(|(i, &g)| BodyId::from_raw(i as u32, g))
            .collect();
        for (i, &a) in bodies.iter().enumerate() {
            for &b in &bodies[i + 1..] {
                if s.ignored.contains(a, b) {
                    pairs.push((a, b));
                }
            }
        }
    }
    pairs
}
pub(super) fn encode<P: WorldPos3>(w: &mut BinaryWriter<'_>, s: &State<P>) -> Res {
    let pairs = exclusions(s);
    w.u64(pairs.len() as u64)?;
    for (a, b) in pairs {
        w.u64(a.raw())?;
        w.u64(b.raw())?;
    }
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
    for (id, b, n) in &p.surfaces {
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
    l: BinaryLimits,
    s: &mut State<P>,
) -> Res {
    let mut last = None;
    for _ in 0..count(r, l.max_bodies.saturating_mul(l.max_bodies))? {
        let pair = (body(r)?, body(r)?);
        s.slot(pair.0)?;
        s.slot(pair.1)?;
        check(pair.0 < pair.1 && last.is_none_or(|x| x < pair))?;
        last = Some(pair);
        s.ignored.set(pair.0, pair.1, true);
    }
    let mut planes = Vec::new();
    for _ in 0..count(r, l.max_shapes)? {
        planes.push(shape_id(r)?);
    }
    let mut bindings = compound::Bindings::default();
    let mut bound = alloc::collections::BTreeSet::new();
    for _ in 0..count(r, l.max_shapes)? {
        let handle = CompoundHandle3d {
            body: body(r)?,
            ordinal: r.u32()?,
        };
        s.editable(handle.body)?;
        let ordinal = bindings
            .0
            .last()
            .filter(|x| x.handle.body == handle.body)
            .map_or(0, |x| x.handle.ordinal.saturating_add(1));
        check(handle.ordinal == ordinal && bindings.0.last().is_none_or(|x| x.handle < handle))?;
        let ids = pool_read(r, l.max_shapes)?;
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
    for _ in 0..count(r, l.max_shapes)? {
        let (a, b, n) = (shape_id(r)?, body(r)?, v3r(r)?);
        check(
            s.shape(a)?.owner == b && n != Vec3::ZERO && p.surfaces.last().is_none_or(|x| x.0 < a),
        )?;
        p.surfaces.push((a, b, n));
    }
    let pairs = l.max_shapes.saturating_mul(l.max_shapes);
    for list in [&mut p.active, &mut p.requests] {
        for _ in 0..count(r, pairs)? {
            let x = (shape_id(r)?, body(r)?, shape_id(r)?);
            check(
                p.surfaces.binary_search_by_key(&x.0, |y| y.0).is_ok()
                    && s.shape(x.2)?.owner == x.1
                    && list.last().is_none_or(|y| *y < x),
            )?;
            list.push(x);
        }
    }
    for _ in 0..count(r, pairs)? {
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
