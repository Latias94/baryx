use super::*;

pub(super) fn diff_articulations_3d<P: WorldPos3>(
    a: &World3dCore<P>,
    b: &World3dCore<P>,
) -> Option<WorldStateDiff3d<P>> {
    let ca = a.s.trees.len();
    let cb = b.s.trees.len();
    if ca != cb {
        return Some(WorldStateDiff3d::ArticulationCount { a: ca, b: cb });
    }
    for i in 0..ca {
        let (ida, orig_a, tree_a, sleep_a, st_a, _, sc_a) = a.s.trees.entry_parts(i);
        let (idb, orig_b, tree_b, sleep_b, st_b, _, sc_b) = b.s.trees.entry_parts(i);
        if ida != idb {
            return Some(WorldStateDiff3d::ArticulationHandle {
                index: i,
                a: ida,
                b: idb,
            });
        }
        let oa = pos_axis_bits(orig_a);
        let ob = pos_axis_bits(orig_b);
        if let Some(d) = check_art(ida, usize::MAX, "origin.x", oa[0], ob[0])
            .or_else(|| check_art(ida, usize::MAX, "origin.y", oa[1], ob[1]))
            .or_else(|| check_art(ida, usize::MAX, "origin.z", oa[2], ob[2]))
            .or_else(|| {
                check_art(
                    ida,
                    usize::MAX,
                    "sleeping",
                    u64::from(sleep_a),
                    u64::from(sleep_b),
                )
            })
            .or_else(|| {
                check_art(
                    ida,
                    usize::MAX,
                    "sleep_time",
                    f32_bits(st_a),
                    f32_bits(st_b),
                )
            })
            .or_else(|| {
                check_art(
                    ida,
                    usize::MAX,
                    "link_count",
                    tree_a.states.len() as u64,
                    tree_b.states.len() as u64,
                )
            })
            .or_else(|| check_art(ida, usize::MAX, "shape_count", sc_a as u64, sc_b as u64))
        {
            return Some(d);
        }
        for li in 0..tree_a.states.len() {
            let sa = &tree_a.states[li];
            let sb = &tree_b.states[li];
            if let Some(d) = check_art(
                ida,
                li,
                "world.p.x",
                f32_bits(sa.world.p.x),
                f32_bits(sb.world.p.x),
            )
            .or_else(|| {
                check_art(
                    ida,
                    li,
                    "world.p.y",
                    f32_bits(sa.world.p.y),
                    f32_bits(sb.world.p.y),
                )
            })
            .or_else(|| {
                check_art(
                    ida,
                    li,
                    "world.p.z",
                    f32_bits(sa.world.p.z),
                    f32_bits(sb.world.p.z),
                )
            })
            .or_else(|| {
                check_art(
                    ida,
                    li,
                    "world.q.x",
                    f32_bits(sa.world.q.x),
                    f32_bits(sb.world.q.x),
                )
            })
            .or_else(|| {
                check_art(
                    ida,
                    li,
                    "world.q.y",
                    f32_bits(sa.world.q.y),
                    f32_bits(sb.world.q.y),
                )
            })
            .or_else(|| {
                check_art(
                    ida,
                    li,
                    "world.q.z",
                    f32_bits(sa.world.q.z),
                    f32_bits(sb.world.q.z),
                )
            })
            .or_else(|| {
                check_art(
                    ida,
                    li,
                    "world.q.w",
                    f32_bits(sa.world.q.w),
                    f32_bits(sb.world.q.w),
                )
            })
            .or_else(|| {
                check_art(
                    ida,
                    li,
                    "joint.position",
                    f32_bits(sa.joint.position),
                    f32_bits(sb.joint.position),
                )
            })
            .or_else(|| {
                check_art(
                    ida,
                    li,
                    "joint.orientation.x",
                    f32_bits(sa.joint.orientation.x),
                    f32_bits(sb.joint.orientation.x),
                )
            })
            .or_else(|| {
                check_art(
                    ida,
                    li,
                    "joint.orientation.y",
                    f32_bits(sa.joint.orientation.y),
                    f32_bits(sb.joint.orientation.y),
                )
            })
            .or_else(|| {
                check_art(
                    ida,
                    li,
                    "joint.orientation.z",
                    f32_bits(sa.joint.orientation.z),
                    f32_bits(sb.joint.orientation.z),
                )
            })
            .or_else(|| {
                check_art(
                    ida,
                    li,
                    "joint.orientation.w",
                    f32_bits(sa.joint.orientation.w),
                    f32_bits(sb.joint.orientation.w),
                )
            })
            .or_else(|| {
                check_art(
                    ida,
                    li,
                    "joint.velocity.x",
                    f32_bits(sa.joint.velocity.x),
                    f32_bits(sb.joint.velocity.x),
                )
            })
            .or_else(|| {
                check_art(
                    ida,
                    li,
                    "joint.velocity.y",
                    f32_bits(sa.joint.velocity.y),
                    f32_bits(sb.joint.velocity.y),
                )
            })
            .or_else(|| {
                check_art(
                    ida,
                    li,
                    "joint.velocity.z",
                    f32_bits(sa.joint.velocity.z),
                    f32_bits(sb.joint.velocity.z),
                )
            })
            .or_else(|| {
                check_art(
                    ida,
                    li,
                    "v.linear.x",
                    f32_bits(sa.v.linear.x),
                    f32_bits(sb.v.linear.x),
                )
            })
            .or_else(|| {
                check_art(
                    ida,
                    li,
                    "v.linear.y",
                    f32_bits(sa.v.linear.y),
                    f32_bits(sb.v.linear.y),
                )
            })
            .or_else(|| {
                check_art(
                    ida,
                    li,
                    "v.linear.z",
                    f32_bits(sa.v.linear.z),
                    f32_bits(sb.v.linear.z),
                )
            })
            .or_else(|| {
                check_art(
                    ida,
                    li,
                    "v.angular.x",
                    f32_bits(sa.v.angular.x),
                    f32_bits(sb.v.angular.x),
                )
            })
            .or_else(|| {
                check_art(
                    ida,
                    li,
                    "v.angular.y",
                    f32_bits(sa.v.angular.y),
                    f32_bits(sb.v.angular.y),
                )
            })
            .or_else(|| {
                check_art(
                    ida,
                    li,
                    "v.angular.z",
                    f32_bits(sa.v.angular.z),
                    f32_bits(sb.v.angular.z),
                )
            }) {
                return Some(d);
            }
        }
        for si in 0..sc_a {
            let (sid_a, link_a, _) = a.s.trees.entry_shape(i, si);
            let (sid_b, link_b, _) = b.s.trees.entry_shape(i, si);
            if let Some(d) = check_art(ida, link_a, "collider.id", sid_a.raw(), sid_b.raw())
                .or_else(|| check_art(ida, link_a, "collider.link", link_a as u64, link_b as u64))
            {
                return Some(d);
            }
        }
    }
    None
}
