//! NODE starts with the exact root box, then 64-byte nodes.
//! LEAF stores original count, packet count, padded compact IDs, canonical
//! vertices, CSR offsets, adjacency, ghost normals and the CSR corner stream.
use super::{decode, decode_vectors, point, push, read_vec, reserved, word};
use crate::{
    TriMesh3d,
    trimesh::{
        WeldGeometry, accumulate_weld_radii, coincident, dihedral,
        qbvh::{Accel, EMPTY, Geometry, LEAF, MAX_DEPTH, Node, Packet, VertexFans},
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
        for x in n.lo.into_iter().chain(n.hi).flatten() {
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
fn words(b: &mut &[u8], count: usize) -> Result<Vec<u32>, PhysicsError> {
    decode(take(b, count)?.as_chunks::<4>().0.iter().map(|b| word(b)))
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
    let canon = words(&mut b, v)?;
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
    let mut order = Vec::new();
    if !ghosts.is_empty() {
        order = reserved(v)?;
        weld.vertex_order(&mut order);
    }
    let offsets = words(&mut b, v + 1)?;
    let adjacent = decode(
        take(&mut b, 3 * n)?
            .as_chunks::<12>()
            .0
            .iter()
            .map(|p| [word(p), word(&p[4..]), word(&p[8..])]),
    )?;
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
    let count = b.len() / 4;
    if offsets[0] != 0
        || offsets[v] as usize != count
        || count < 3 * n
        || count > 3 * (n + ghosts.len())
    {
        return Err(BinaryMalformed);
    }
    let corners = words(&mut b, count)?;
    // Check CSR partition and unique incidence in a single pass. Ghost corners
    // need not have a matching real vertex, so only real incidence is mandatory.
    let mut owner = reserved(3 * (n + ghosts.len()))?;
    owner.resize(3 * (n + ghosts.len()), EMPTY);
    for (i, &cv) in canon.iter().enumerate() {
        let c = cv as usize;
        if (cv != EMPTY) != radii[i].is_finite()
            || (cv != EMPTY
                && (canon.get(c) != Some(&cv)
                    || !radii[c].is_finite()
                    || !coincident((g.vertices[i], radii[i]), (g.vertices[c], radii[c]))))
        {
            return Err(BinaryMalformed);
        }
        let range = offsets[i] as usize..offsets[i + 1] as usize;
        let fan = corners.get(range).ok_or(BinaryMalformed)?;
        if (!fan.is_empty() && cv as usize != i) || fan.windows(2).any(|p| p[0] >= p[1]) {
            return Err(BinaryMalformed);
        }
        for &corner in fan {
            let slot = owner.get_mut(corner as usize).ok_or(BinaryMalformed)?;
            if *slot != EMPTY {
                return Err(BinaryMalformed);
            }
            *slot = cv;
        }
    }
    for (k, &stored) in owner[3 * n..].iter().enumerate() {
        let corner = weld.corner(n + k / 3, k % 3);
        if stored != weld.ghost_owner(&order, &canon, corner).unwrap_or(EMPTY) {
            return Err(BinaryMalformed);
        }
    }
    for (i, ids) in g.indices.iter().enumerate() {
        let face = ids.map(|id| g.vertices[id as usize]);
        validate_normal(face, g.normals[i])?;
        for e in 0..3 {
            let a = owner[3 * i + e];
            let b = owner[3 * i + (e + 1) % 3];
            if a == EMPTY || a != canon[ids[e] as usize] {
                return Err(BinaryMalformed);
            }
            let j = adjacent[i][e];
            let code = if j == EMPTY {
                0
            } else {
                let j = j as usize;
                if j >= n + ghosts.len()
                    || j == i
                    || !(0..3).any(|k| {
                        owner[3 * j + k] == b
                            && owner[3 * j + (k + 1) % 3] == a
                            && weld.reversed(i, e, j, k)
                    })
                {
                    return Err(BinaryMalformed);
                }
                let other = if j < n {
                    g.normals[j]
                } else {
                    ghost_normals[j - n]
                };
                dihedral(g.normals[i], other, face[(e + 1) % 3] - face[e])
            };
            if code != g.angles[i][e] {
                return Err(BinaryMalformed);
            }
        }
    }
    Ok(VertexFans {
        canon,
        offsets,
        corners,
        adjacent,
        ghost_normals,
    })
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
    for chunk in ids.as_chunks::<16>().0 {
        let mut packet = Packet::default();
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
            b = b.union(packet.insert(lane, id, g));
            if b.union(bounds) != bounds {
                return Err(BinaryMalformed);
            }
        }
        if packet.valid == 0 {
            return Err(BinaryMalformed);
        }
        tree.packets.push(packet);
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
            .lo
            .iter_mut()
            .chain(&mut node.hi)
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
