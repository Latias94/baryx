use super::*;
pub(super) fn encode_stream<P: WorldPos3>(
    w: &mut BinaryWriter<'_>,
    s: &State<P>,
    table: &mut ShapeTable,
) -> Res {
    w.u64(s.queue.len() as u64)?;
    for op in &s.queue {
        let (order, blob) = op.binary_parts();
        for x in [order.0, order.1, order.2] {
            w.u64(x)?;
        }
        w.u8(blob.is_some() as u8)?;
        if let Some(b) = blob {
            let (o, sh) = b.binary_parts();
            d3w(w, o)?;
            table.write(w, sh)?;
        }
    }
    w.u8(s.watermark.is_some() as u8)?;
    if let Some((a, b, c)) = s.watermark {
        w.u64(a)?;
        w.u64(b)?;
        w.u64(c)?;
    }
    w.u64(s.chunks.revision)?;
    w.u64(s.chunks.entries.len() as u64)?;
    for c in &s.chunks.entries {
        w.u32(c.id.0)?;
        w.u32(c.id.1)?;
        idw(w, c.body.raw())?;
        d3w(w, c.blas.origin)?;
        w.u64(c.blas.tree.leaves().len() as u64)?;
        for l in c.blas.tree.leaves() {
            w.u32(l.leaf_id)?;
            w.u64(l.tie_key)?;
            v3w(w, l.bounds.min)?;
            v3w(w, l.bounds.max)?;
            w.u32(l.filter.memberships)?;
            w.u32(l.filter.filters)?;
        }
        w.u64(c.leaves.len() as u64)?;
        for &(k, id) in &c.leaves {
            w.u32(k)?;
            idw(w, id.raw())?;
        }
        w.u8(c.stream.is_some() as u8)?;
        if let Some((k, rev, b)) = &c.stream {
            w.u64(*k)?;
            w.u64(*rev)?;
            let (o, sh) = b.binary_parts();
            d3w(w, o)?;
            table.write(w, sh)?;
        }
    }
    Ok(())
}
pub(super) fn decode_stream<P: WorldPos3>(
    r: &mut BinaryReader<'_>,
    budget: &mut BinaryBudget,
    s: &mut State<P>,
    table: &[Shape3d],
) -> Res {
    let l = budget.limits();
    let qn = r.budget_records(budget, BinaryLimitKind::Shapes, 25)?;
    let mut queue = vec_reserve(qn)?;
    for _ in 0..qn {
        let order = (r.u64()?, r.u64()?, r.u64()?);
        let blob = if flag(r)? {
            let o = d3r(r)?;
            let shape = read_ref(r, budget, table)?;
            Some(StaticChunkBlob3d::binary_new(o, shape)?)
        } else {
            None
        };
        queue.push(query::streaming::Operation::binary_new(order, blob));
    }
    let watermark = if flag(r)? {
        Some((r.u64()?, r.u64()?, r.u64()?))
    } else {
        None
    };
    let revision = r.u64()?;
    let cn = r.limited_records(BinaryLimitKind::Bodies, l.max_bodies, 57)?;
    let mut entries = vec_reserve(cn)?;
    let mut chunk_leaves = 0usize;
    for _ in 0..cn {
        let id = StaticChunkId(r.u32()?, r.u32()?);
        let b = body(r)?;
        let o = d3r(r)?;
        check(P::from_dvec3(o).to_dvec3() == o)?;
        let ln = cumulative_records(
            r,
            &mut chunk_leaves,
            l.max_shapes,
            BinaryLimitKind::Shapes,
            44,
        )?;
        let mut leaves = vec_reserve(ln)?;
        for _ in 0..ln {
            leaves.push(Bvh4Leaf3d {
                leaf_id: r.u32()?,
                tie_key: r.u64()?,
                bounds: Aabb3::new(v3r(r)?, v3r(r)?),
                filter: CollisionFilter {
                    memberships: r.u32()?,
                    filters: r.u32()?,
                },
            });
        }
        for leaf in &leaves {
            let area = Aabb3::from_f64_offset(leaf.bounds, o);
            check(
                leaf.bounds.intersects(leaf.bounds)
                    && (leaf.bounds.max - leaf.bounds.min).is_finite()
                    && leaf.bounds.center().is_finite()
                    && area.min.is_finite()
                    && area.max.is_finite(),
            )?;
        }
        let leaf_n = r.limited_records(BinaryLimitKind::Shapes, l.max_shapes, 12)?;
        let mut mapped = vec_reserve(leaf_n)?;
        for _ in 0..leaf_n {
            mapped.push((r.u32()?, shape_id(r)?));
        }
        let stream = if flag(r)? {
            let k = r.u64()?;
            let rev = r.u64()?;
            let so = d3r(r)?;
            let sh = read_ref(r, budget, table)?;
            Some((k, rev, StaticChunkBlob3d::binary_new(so, sh)?))
        } else {
            None
        };
        let empty_stream = stream
            .as_ref()
            .is_some_and(|(_, _, blob)| blob.binary_parts().1.is_empty());
        if empty_stream {
            check(ln == 0 && leaf_n == 1)?;
        } else {
            check(ln > 0 && ln == leaf_n)?;
        }
        entries.push(Chunk {
            id,
            body: b,
            blas: StaticChunkBvh4_3d::prepare(o, leaves),
            leaves: mapped,
            stream,
        });
    }
    s.queue = queue;
    s.watermark = watermark;
    let chunks = Arc::make_mut(&mut s.chunks);
    chunks.entries = entries;
    chunks.revision = revision;
    Ok(())
}
