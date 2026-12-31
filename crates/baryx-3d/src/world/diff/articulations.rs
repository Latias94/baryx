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
        for (field, l, r) in [
            (
                "quarantined",
                a.s.trees.quarantined(i).into(),
                b.s.trees.quarantined(i).into(),
            ),
            (
                "self_collision",
                tree_a.self_collision.into(),
                tree_b.self_collision.into(),
            ),
            (
                "gravity_compensation",
                f32_bits(tree_a.gravity_compensation),
                f32_bits(tree_b.gravity_compensation),
            ),
            (
                "disabled_pairs.len",
                tree_a.disabled_pairs.len() as u64,
                tree_b.disabled_pairs.len() as u64,
            ),
        ] {
            if let Some(d) = check_art(ida, usize::MAX, field, l, r) {
                return Some(d);
            }
        }
        for (&(la, lb), &(ra, rb)) in tree_a.disabled_pairs.iter().zip(&tree_b.disabled_pairs) {
            if let Some(d) = check_art(ida, usize::MAX, "disabled_pairs.a", la as u64, ra as u64)
                .or_else(|| check_art(ida, usize::MAX, "disabled_pairs.b", lb as u64, rb as u64))
            {
                return Some(d);
            }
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
            let (l, r) = (&tree_a.links[li], &tree_b.links[li]);
            for (field, x, y) in [
                ("parent", l.parent as u64, r.parent as u64),
                ("dofs", l.n as u64, r.n as u64),
                ("armature", f32_bits(l.armature), f32_bits(r.armature)),
                ("damping", f32_bits(l.damping), f32_bits(r.damping)),
                ("friction", f32_bits(l.friction), f32_bits(r.friction)),
                (
                    "soft_limit.stiffness",
                    f32_bits(tree_a.soft_limits[li].stiffness),
                    f32_bits(tree_b.soft_limits[li].stiffness),
                ),
                (
                    "soft_limit.damping",
                    f32_bits(tree_a.soft_limits[li].damping),
                    f32_bits(tree_b.soft_limits[li].damping),
                ),
            ] {
                if let Some(d) = check_art(ida, li, field, x, y) {
                    return Some(d);
                }
            }
            for (field, x, y) in [
                ("com", l.com, r.com),
                ("rest.p", l.rest.p, r.rest.p),
                (
                    "wrench.linear",
                    tree_a.wrenches[li].linear,
                    tree_b.wrenches[li].linear,
                ),
                (
                    "wrench.angular",
                    tree_a.wrenches[li].angular,
                    tree_b.wrenches[li].angular,
                ),
                (
                    "feedforward_tau",
                    tree_a.feedforward_tau[li],
                    tree_b.feedforward_tau[li],
                ),
            ] {
                for (x, y) in [(x.x, y.x), (x.y, y.y), (x.z, y.z)] {
                    if let Some(d) = check_art(ida, li, field, f32_bits(x), f32_bits(y)) {
                        return Some(d);
                    }
                }
            }
            for (&x, &y) in l
                .inertia
                .0
                .iter()
                .flatten()
                .zip(r.inertia.0.iter().flatten())
            {
                if let Some(d) = check_art(ida, li, "inertia", f64_bits(x), f64_bits(y)) {
                    return Some(d);
                }
            }
            if let Some(d) = diff_joint_config(
                ida,
                li,
                l.joint,
                tree_a.drives[li],
                r.joint,
                tree_b.drives[li],
            ) {
                return Some(d);
            }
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
            let (sid_a, link_a, desc_a) = a.s.trees.entry_shape(i, si);
            let (sid_b, link_b, desc_b) = b.s.trees.entry_shape(i, si);
            if let Some(d) = check_art(ida, link_a, "collider.id", sid_a.raw(), sid_b.raw())
                .or_else(|| check_art(ida, link_a, "collider.link", link_a as u64, link_b as u64))
                .or_else(|| {
                    check_art(
                        ida,
                        link_a,
                        "collider.enable_contact_hooks",
                        u64::from(desc_a.enable_contact_hooks),
                        u64::from(desc_b.enable_contact_hooks),
                    )
                })
            {
                return Some(d);
            }
        }
    }
    None
}

fn diff_joint_config<P: WorldPos3>(
    id: ArticulationId,
    link: usize,
    a: crate::ArticulationJoint,
    drive_a: Option<crate::Drive>,
    b: crate::ArticulationJoint,
    drive_b: Option<crate::Drive>,
) -> Option<WorldStateDiff3d<P>> {
    use crate::ArticulationJoint::*;
    if a == b && drive_a == drive_b {
        return None;
    }
    let params = |joint| match joint {
        Fixed => (0u64, Vec3::ZERO, None, None),
        Revolute { axis, limits, .. } => (1, axis, limits, None),
        Prismatic { axis, limits, .. } => (2, axis, limits, None),
        Spherical {
            swing_limit,
            twist_limit,
            ..
        } => (3, Vec3::ZERO, twist_limit, swing_limit),
    };
    let (ka, xa, la, sa) = params(a);
    let (kb, xb, lb, sb) = params(b);
    let optional = |v: Option<f32>| v.map_or(u64::MAX, f32_bits);
    for (field, l, r) in [
        ("joint.kind", ka, kb),
        ("joint.axis.x", f32_bits(xa.x), f32_bits(xb.x)),
        ("joint.axis.y", f32_bits(xa.y), f32_bits(xb.y)),
        ("joint.axis.z", f32_bits(xa.z), f32_bits(xb.z)),
        (
            "joint.limit.min",
            optional(la.map(|v| v.0)),
            optional(lb.map(|v| v.0)),
        ),
        (
            "joint.limit.max",
            optional(la.map(|v| v.1)),
            optional(lb.map(|v| v.1)),
        ),
        ("joint.swing_limit", optional(sa), optional(sb)),
        ("drive", drive_a.is_some().into(), drive_b.is_some().into()),
    ] {
        if let Some(d) = check_art(id, link, field, l, r) {
            return Some(d);
        }
    }
    let (a, b) = (drive_a?, drive_b?);
    for (field, l, r) in [
        ("drive.stiffness", a.stiffness, b.stiffness),
        ("drive.damping", a.damping, b.damping),
        ("drive.max_force", a.max_force, b.max_force),
        ("drive.target_pos.x", a.target_pos.x, b.target_pos.x),
        ("drive.target_pos.y", a.target_pos.y, b.target_pos.y),
        ("drive.target_pos.z", a.target_pos.z, b.target_pos.z),
        ("drive.target_vel.x", a.target_vel.x, b.target_vel.x),
        ("drive.target_vel.y", a.target_vel.y, b.target_vel.y),
        ("drive.target_vel.z", a.target_vel.z, b.target_vel.z),
    ] {
        if let Some(d) = check_art(id, link, field, f32_bits(l), f32_bits(r)) {
            return Some(d);
        }
    }
    let (a, b) = (a.target_orientation, b.target_orientation);
    for (field, l, r) in [
        ("drive.target_orientation.x", a.map(|q| q.x), b.map(|q| q.x)),
        ("drive.target_orientation.y", a.map(|q| q.y), b.map(|q| q.y)),
        ("drive.target_orientation.z", a.map(|q| q.z), b.map(|q| q.z)),
        ("drive.target_orientation.w", a.map(|q| q.w), b.map(|q| q.w)),
    ] {
        if let Some(d) = check_art(id, link, field, optional(l), optional(r)) {
            return Some(d);
        }
    }
    None
}
