//! NODE starts with the exact root box, then 64-byte nodes.
//! LEAF stores original count, packet count, padded compact IDs, canonical
//! vertices, CSR offsets, adjacency, ghost normals and the CSR corner stream.
use super::{decode, decode_vectors, point, push, read_vec, reserved, word};
use crate::{
    TriMesh3d,
    trimesh::{
        WeldGeometry, accumulate_weld_radii,
        qbvh::{Accel, EMPTY, Geometry, LEAF, MAX_DEPTH, Node, Packet, PacketMeta, VertexFans},
        triangle_normal,
    },
};
use alloc::vec::Vec;
use baryx_foundation::{
    error::PhysicsError::{self, *},
    math::{Aabb3, Vec3},
};

pub(super) fn write_nodes(b: &mut Vec<u8>, tree: &Accel) {
    point(b, tree.bounds.min);
    point(b, tree.bounds.max);
    for n in &tree.nodes {
        for id in n.child {
            push(b, id);
        }
        for x in n.planes.into_iter().flatten().flatten() {
            b.extend(x.to_le_bytes());
        }
    }
}
pub(super) fn write_leaves(b: &mut Vec<u8>, m: &TriMesh3d) {
    push(b, m.original_count as u32);
    push(b, m.accel.packets.len() as u32);
    for p in &m.accel.packets {
        for (l, id) in p.ids.into_iter().enumerate() {
            push(b, if p.valid & (1 << l) != 0 { id } else { EMPTY });
        }
    }
    let f = &m.accel.fans;
    for &x in f
        .canon
        .iter()
        .chain(&f.offsets)
        .chain(f.adjacent.iter().flatten())
    {
        push(b, x);
    }
    for &n in &f.ghost_normals {
        point(b, n);
    }
    for &x in &f.corners {
        push(b, x);
    }
}
fn take<'a>(b: &mut &'a [u8], count: usize) -> Result<&'a [u8], PhysicsError> {
    let (data, tail) = b
        .split_at_checked(count.checked_mul(4).ok_or(CapacityExceeded)?)
        .ok_or(BinaryMalformed)?;
    *b = tail;
    Ok(data)
}
fn validate_normal(v: [Vec3; 3], n: Vec3) -> Result<(), PhysicsError> {
    if !n.is_finite() {
        return Err(NonFinite);
    }
    let expected = triangle_normal(v);
    if expected == Vec3::ZERO {
        return Err(DegenerateShape);
    }
    if n != expected {
        return Err(BinaryMalformed);
    }
    Ok(())
}
fn fans(mut b: &[u8], g: &Geometry<'_>, ghosts: &[[Vec3; 3]]) -> Result<VertexFans, PhysicsError> {
    let n = g.indices.len();
    let v = g.vertices.len();
    let ids = take(&mut b, v)?;
    let header = take(&mut b, v + 1 + 3 * n)?;
    let mut radii = reserved(v)?;
    radii.resize(v, f64::INFINITY);
    for &ids in g.indices {
        accumulate_weld_radii(&mut radii, ids, ids.map(|i| g.vertices[i as usize]));
    }
    let weld = WeldGeometry {
        vertices: g.vertices,
        radii: &radii,
        indices: g.indices,
        ghosts,
    };
    let ghost_normals = decode_vectors(
        take(&mut b, 3 * ghosts.len())?
            .as_chunks::<12>()
            .0
            .iter()
            .map(|b| read_vec(b)),
    )?;
    for (&face, &normal) in ghosts.iter().zip(&ghost_normals) {
        validate_normal(face, normal)?;
    }
    for (&ids, &normal) in g.indices.iter().zip(g.normals) {
        validate_normal(ids.map(|id| g.vertices[id as usize]), normal)?;
    }
    // Reconstruct only the fan topology. Compare every serialized neighbor,
    // including EMPTY, independently of its angle code. Preserve BLAS order.
    let canon = decode(ids.as_chunks::<4>().0.iter().map(|w| word(w)))?;
    let (fans, angles) = weld.restore_topology(canon, g.normals, ghost_normals)?;
    let expected = fans.offsets.iter().chain(fans.adjacent.iter().flatten());
    let stored = header.as_chunks::<4>().0.iter().chain(b.as_chunks::<4>().0);
    if angles != g.angles
        || !stored
            .map(|w| word(w))
            .eq(expected.chain(&fans.corners).copied())
    {
        return Err(BinaryMalformed);
    }
    Ok(fans)
}

pub(super) fn restore(
    nodes: &[u8],
    mut leaves: &[u8],
    g: &Geometry<'_>,
    ghosts: &[[Vec3; 3]],
) -> Result<Accel, PhysicsError> {
    let count = word(take(&mut leaves, 1)?) as usize;
    let n = g.indices.len();
    // The triangle charge covers at most one packet and one internal node
    // per real face. Never reserve from unverified directory counts.
    if count < n.div_ceil(4) || count > n || (nodes.len() - 24) / 64 > count {
        return Err(BinaryMalformed);
    }
    let ids = take(&mut leaves, 4 * count)?;
    let fans = fans(leaves, g, ghosts)?;
    let bounds = Aabb3::new(read_vec(nodes)?, read_vec(&nodes[12..])?);
    if !bounds.min.is_finite() || !bounds.max.is_finite() || !bounds.intersects(bounds) {
        return Err(BinaryMalformed);
    }
    let mut tree = Accel::new(bounds, fans);
    let mut seen = reserved(n)?;
    seen.resize(n, false);
    let mut packets = reserved(count)?;
    tree.packets
        .try_reserve_exact(count)
        .map_err(|_| CapacityExceeded)?;
    tree.packet_meta
        .try_reserve_exact(count)
        .map_err(|_| CapacityExceeded)?;
    for chunk in ids.as_chunks::<16>().0 {
        let mut packet = Packet::default();
        let mut meta = PacketMeta::default();
        let mut b = Aabb3::EMPTY;
        for (lane, id) in chunk.as_chunks::<4>().0.iter().map(|b| word(b)).enumerate() {
            if id == EMPTY {
                continue;
            }
            if packet.valid != (1 << lane) - 1
                || core::mem::replace(seen.get_mut(id as usize).ok_or(BinaryMalformed)?, true)
            {
                return Err(BinaryMalformed);
            }
            b = b.union(packet.insert(&mut meta, lane, id, g));
            if b.union(bounds) != bounds {
                return Err(BinaryMalformed);
            }
        }
        if packet.valid == 0 {
            return Err(BinaryMalformed);
        }
        tree.packets.push(packet);
        tree.packet_meta.push(meta);
        packets.push(Some((b, 0usize)));
    }
    if seen.contains(&false) {
        return Err(BinaryMalformed);
    }
    // Only earlier nodes are addressable. Consuming each child exactly once
    // excludes cycles, shared subtrees and orphans without recursion.
    let node_count = (nodes.len() - 24) / 64;
    let mut pending: Vec<Option<(Aabb3, usize)>> = reserved(node_count)?;
    tree.nodes = reserved(node_count)?;
    for bytes in nodes[24..].as_chunks::<64>().0 {
        let mut node = Node::EMPTY_NODE;
        for (dst, data) in node
            .planes
            .iter_mut()
            .flatten()
            .flatten()
            .zip(bytes[16..].as_chunks::<2>().0)
        {
            *dst = u16::from_le_bytes(*data);
        }
        let mut expected = Node::EMPTY_NODE;
        let mut b = Aabb3::EMPTY;
        let mut depth = 0;
        for (lane, id) in bytes[..16]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| word(b))
            .enumerate()
        {
            if id == EMPTY {
                continue;
            }
            if lane > 0 && node.child[lane - 1] == EMPTY {
                return Err(BinaryMalformed);
            }
            let pool = if id & LEAF != 0 {
                &mut packets
            } else {
                &mut pending
            };
            let (child, d) = pool
                .get_mut((id & !LEAF) as usize)
                .and_then(Option::take)
                .ok_or(BinaryMalformed)?;
            b = b.union(child);
            depth = depth.max(d + 1);
            node.child[lane] = id;
            tree.set_lane(&mut expected, lane, id, child);
        }
        if depth == 0 || depth > MAX_DEPTH || (count > 1 && node.child[1] == EMPTY) {
            return Err(BinaryMalformed);
        }
        if node != expected {
            return Err(BinaryMalformed);
        }
        pending.push(Some((b, depth)));
        tree.nodes.push(node);
    }
    if pending.pop().flatten().map(|p| p.0) != Some(bounds)
        || pending.iter().chain(&packets).any(Option::is_some)
    {
        return Err(BinaryMalformed);
    }
    Ok(tree)
}
