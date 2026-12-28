//! Offline read-only bit-level state comparison for deterministic 2D desync diagnosis.

use super::*;
use baryx_foundation::math::canonicalize_zero_f64;

fn f64_bits(v: f64) -> u64 {
    canonicalize_zero_f64(v).to_bits()
}

/// First exact bit-level divergence detected between two 2D worlds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorldStateDiff2d {
    /// Simulation step indices differ.
    StepIndex {
        /// Step index in world A.
        a: u64,
        /// Step index in world B.
        b: u64,
    },
    /// World-level scalar or floating-origin field differs.
    GlobalField {
        /// Field identifier (e.g. `"gravity.x"`, `"origin.x"`).
        field: &'static str,
        /// Exact bit representation in world A.
        a_bits: u64,
        /// Exact bit representation in world B.
        b_bits: u64,
    },
    /// Live rigid body counts differ.
    BodyCount {
        /// Live body count in world A.
        a: usize,
        /// Live body count in world B.
        b: usize,
    },
    /// Live body handles at the same slot differ.
    BodyHandle {
        /// Body slot index.
        slot: u32,
        /// Body handle in world A (`BodyId::NULL` if vacant).
        a: BodyId,
        /// Body handle in world B (`BodyId::NULL` if vacant).
        b: BodyId,
    },
    /// A body's pose, velocity, sleep state, mass, or flags differ bit-for-bit.
    BodyField {
        /// Divergent body handle.
        id: BodyId,
        /// Field identifier (e.g. `"position.x"`, `"linear_velocity.y"`, `"awake"`).
        field: &'static str,
        /// Exact bit value in world A (`f32::to_bits`, `f64::to_bits`, or integer/flag bits).
        a_bits: u64,
        /// Exact bit value in world B.
        b_bits: u64,
    },
    /// Live shape counts differ.
    ShapeCount {
        /// Live shape count in world A.
        a: usize,
        /// Live shape count in world B.
        b: usize,
    },
    /// Live shape handles at the same slot differ.
    ShapeHandle {
        /// Shape slot index.
        slot: u32,
        /// Shape handle in world A (`ShapeId::NULL` if vacant).
        a: ShapeId,
        /// Shape handle in world B (`ShapeId::NULL` if vacant).
        b: ShapeId,
    },
    /// A shape's owner, transform, material, filter, or geometry differs.
    ShapeField {
        /// Divergent shape handle.
        id: ShapeId,
        /// Field identifier.
        field: &'static str,
        /// Exact bit value in world A.
        a_bits: u64,
        /// Exact bit value in world B.
        b_bits: u64,
    },
    /// Live joint counts differ.
    JointCount {
        /// Live joint count in world A.
        a: usize,
        /// Live joint count in world B.
        b: usize,
    },
    /// Live joint handles at the same slot differ.
    JointHandle {
        /// Joint slot index.
        slot: u32,
        /// Joint handle in world A (`JointId::NULL` if vacant).
        a: JointId,
        /// Joint handle in world B (`JointId::NULL` if vacant).
        b: JointId,
    },
    /// A joint's endpoints, parameters, limits, or warm-start impulses differ.
    JointField {
        /// Divergent joint handle.
        id: JointId,
        /// Field identifier.
        field: &'static str,
        /// Exact bit value in world A.
        a_bits: u64,
        /// Exact bit value in world B.
        b_bits: u64,
    },
    /// Live contact pair counts differ.
    ContactCount {
        /// Live contact pair count in world A.
        a: usize,
        /// Live contact pair count in world B.
        b: usize,
    },
    /// Contact pair handles at canonical index differ.
    ContactPair {
        /// Canonical contact pair index.
        index: usize,
        /// Shape pair in world A.
        a: [ShapeId; 2],
        /// Shape pair in world B.
        b: [ShapeId; 2],
    },
    /// A contact manifold's normal, point geometry, separation, or impulses differ.
    ContactField {
        /// Shape pair of the divergent contact.
        shapes: [ShapeId; 2],
        /// Field identifier.
        field: &'static str,
        /// Exact bit value in world A.
        a_bits: u64,
        /// Exact bit value in world B.
        b_bits: u64,
    },
    /// Ignored body-pair exclusion lists differ.
    IgnoredPair {
        /// Exclusion entry index.
        index: usize,
        /// Pair in world A (`None` if list A ended early).
        a: Option<(BodyId, BodyId)>,
        /// Pair in world B (`None` if list B ended early).
        b: Option<(BodyId, BodyId)>,
    },
}

#[inline]
fn f32_bits(v: f32) -> u64 {
    u64::from(baryx_foundation::math::canonicalize_zero_f32(v).to_bits())
}

#[inline]
fn check_bits_global(field: &'static str, a: u64, b: u64) -> Option<WorldStateDiff2d> {
    (a != b).then_some(WorldStateDiff2d::GlobalField {
        field,
        a_bits: a,
        b_bits: b,
    })
}

#[inline]
fn check_bits_body(id: BodyId, field: &'static str, a: u64, b: u64) -> Option<WorldStateDiff2d> {
    (a != b).then_some(WorldStateDiff2d::BodyField {
        id,
        field,
        a_bits: a,
        b_bits: b,
    })
}

#[inline]
fn check_bits_shape(id: ShapeId, field: &'static str, a: u64, b: u64) -> Option<WorldStateDiff2d> {
    (a != b).then_some(WorldStateDiff2d::ShapeField {
        id,
        field,
        a_bits: a,
        b_bits: b,
    })
}

#[inline]
fn check_bits_joint(id: JointId, field: &'static str, a: u64, b: u64) -> Option<WorldStateDiff2d> {
    (a != b).then_some(WorldStateDiff2d::JointField {
        id,
        field,
        a_bits: a,
        b_bits: b,
    })
}

#[inline]
fn check_bits_contact(
    shapes: [ShapeId; 2],
    field: &'static str,
    a: u64,
    b: u64,
) -> Option<WorldStateDiff2d> {
    (a != b).then_some(WorldStateDiff2d::ContactField {
        shapes,
        field,
        a_bits: a,
        b_bits: b,
    })
}

/// Compare two [`World2d`] instances read-only without heap allocation and return the first
/// exact bit-level divergence, or `None` if all compared simulation state matches bit-for-bit.
pub fn diff_world_state_2d(a: &World2d, b: &World2d) -> Option<WorldStateDiff2d> {
    diff_world_2d_core(a, b, None).or_else(|| {
        diff_hash(
            "ExactInternal",
            a.canonical_digest(DigestMode::ExactInternal),
            b.canonical_digest(DigestMode::ExactInternal),
        )
    })
}

/// Compare two [`World2dF64`] instances read-only without heap allocation, including their
/// floating origins and double-precision authoritative body positions.
#[cfg(feature = "f64-world")]
pub fn diff_world_state_2d_f64(a: &World2dF64, b: &World2dF64) -> Option<WorldStateDiff2d> {
    if a.inner.step_index != b.inner.step_index {
        return Some(WorldStateDiff2d::StepIndex {
            a: a.inner.step_index,
            b: b.inner.step_index,
        });
    }
    if let Some(d) = check_bits_global("origin.x", f64_bits(a.origin.x), f64_bits(b.origin.x))
        .or_else(|| check_bits_global("origin.y", f64_bits(a.origin.y), f64_bits(b.origin.y)))
    {
        return Some(d);
    }
    diff_world_2d_core(
        &a.inner,
        &b.inner,
        Some((&a.world_positions, &b.world_positions)),
    )
    .or_else(|| {
        diff_hash(
            "ExactInternal",
            a.canonical_digest(DigestMode::ExactInternal),
            b.canonical_digest(DigestMode::ExactInternal),
        )
    })
}

// Report the first divergent digest byte, even if the common prefix is long.
fn diff_hash(
    field: &'static str,
    a: Result<[u8; 32], PhysicsError>,
    b: Result<[u8; 32], PhysicsError>,
) -> Option<WorldStateDiff2d> {
    match (a, b) {
        (Ok(a), Ok(b)) => a
            .into_iter()
            .zip(b)
            .find_map(|(a, b)| check_bits_global(field, a.into(), b.into())),
        (a, b) => check_bits_global(field, a.is_ok().into(), b.is_ok().into()),
    }
}

fn diff_config(a: &SolverConfig, b: &SolverConfig) -> Option<WorldStateDiff2d> {
    // Match hash_config's exclusion of SIMD selection and diagnostics.
    macro_rules! compare {
        ($bits:expr, $($name:ident),+) => {$(
            if let Some(d) = check_bits_global(
                concat!("config.", stringify!($name)), ($bits)(a.$name), ($bits)(b.$name),
            ) {
                return Some(d);
            }
        )+};
    }
    compare!(
        u64::from,
        substeps,
        extra_substeps,
        extra_solver_iterations,
        enable_warm_starting,
        enable_sleeping,
        enable_restitution_propagation,
        restitution_iterations,
        enable_dynamic_ccd
    );
    compare!(
        f32_bits,
        contact_hertz,
        contact_damping_ratio,
        static_hertz_multiplier,
        max_contact_push_speed,
        restitution_threshold,
        speculative_distance,
        linear_slop,
        sleep_linear_threshold,
        sleep_angular_threshold,
        sleep_time_threshold,
        hit_event_speed_threshold
    );
    check_bits_global(
        "config.min_parallel_color_constraints",
        a.min_parallel_color_constraints as u64,
        b.min_parallel_color_constraints as u64,
    )
}

fn diff_world_2d_core(
    a: &World2d,
    b: &World2d,
    f64_pos: Option<(&[DVec2], &[DVec2])>,
) -> Option<WorldStateDiff2d> {
    if a.step_index != b.step_index {
        return Some(WorldStateDiff2d::StepIndex {
            a: a.step_index,
            b: b.step_index,
        });
    }
    if let Some(d) = check_bits_global("gravity.x", f32_bits(a.gravity.x), f32_bits(b.gravity.x))
        .or_else(|| check_bits_global("gravity.y", f32_bits(a.gravity.y), f32_bits(b.gravity.y)))
    {
        return Some(d);
    }

    if let Some(d) = diff_config(&a.config, &b.config)
        .or_else(|| {
            check_bits_global(
                "prev_substep_h",
                f32_bits(a.prev_substep_h),
                f32_bits(b.prev_substep_h),
            )
        })
        .or_else(|| {
            check_bits_global(
                "targets.len",
                a.targets.len() as u64,
                b.targets.len() as u64,
            )
        })
    {
        return Some(d);
    }
    for (x, y) in a.targets.iter().zip(&b.targets) {
        for (field, l, r) in [
            ("target.id", x.id.raw(), y.id.raw()),
            ("target.world.x", f64_bits(x.world.x), f64_bits(y.world.x)),
            ("target.world.y", f64_bits(x.world.y), f64_bits(y.world.y)),
        ] {
            if let Some(d) = check_bits_body(x.id, field, l, r) {
                return Some(d);
            }
        }
        for (field, l, r) in [
            ("target.local.x", x.local.p.x, y.local.p.x),
            ("target.local.y", x.local.p.y, y.local.p.y),
            ("target.local.cos", x.local.q.cos, y.local.q.cos),
            ("target.local.sin", x.local.q.sin, y.local.q.sin),
            ("target.displacement.x", x.displacement.x, y.displacement.x),
            ("target.displacement.y", x.displacement.y, y.displacement.y),
        ] {
            if let Some(d) = check_bits_body(x.id, field, f32_bits(l), f32_bits(r)) {
                return Some(d);
            }
        }
    }
    // Bodies
    if a.body_count() != b.body_count() {
        return Some(WorldStateDiff2d::BodyCount {
            a: a.body_count(),
            b: b.body_count(),
        });
    }
    let body_slots = a.bodies.len().max(b.bodies.len());
    for i in 0..body_slots {
        let sa = a.body_slots.get(i).copied().filter(|s| s.is_alive());
        let sb = b.body_slots.get(i).copied().filter(|s| s.is_alive());
        let ida = sa
            .and_then(|_| a.body_ids.generation_of(i as u32))
            .map_or(BodyId::NULL, |g| BodyId::from_raw(i as u32, g));
        let idb = sb
            .and_then(|_| b.body_ids.generation_of(i as u32))
            .map_or(BodyId::NULL, |g| BodyId::from_raw(i as u32, g));
        if ida != idb {
            return Some(WorldStateDiff2d::BodyHandle {
                slot: i as u32,
                a: ida,
                b: idb,
            });
        }
        let (Some(sa), Some(sb)) = (sa, sb) else {
            continue;
        };
        let ba = &a.bodies[i];
        let bb = &b.bodies[i];
        let id = ida;
        if let Some(d) = check_bits_body(
            id,
            "body_type",
            sa.body_type() as u64,
            sb.body_type() as u64,
        )
        .or_else(|| check_bits_body(id, "flags", u64::from(sa.flags()), u64::from(sb.flags())))
        .or_else(|| {
            check_bits_body(
                id,
                "locked_axes",
                u64::from(sa.locked_axes().0),
                u64::from(sb.locked_axes().0),
            )
        })
        .or_else(|| {
            check_bits_body(
                id,
                "pending_wake",
                u64::from(ba.persistent_wake()),
                u64::from(bb.persistent_wake()),
            )
        })
        .or_else(|| check_bits_body(id, "awake", u64::from(ba.awake), u64::from(bb.awake)))
        .or_else(|| {
            check_bits_body(
                id,
                "disabled",
                u64::from(ba.disabled),
                u64::from(bb.disabled),
            )
        })
        .or_else(|| {
            check_bits_body(
                id,
                "quarantined",
                u64::from(ba.quarantined),
                u64::from(bb.quarantined),
            )
        }) {
            return Some(d);
        }
        if let Some((pa_all, pb_all)) = f64_pos {
            let pa = pa_all.get(i).copied().unwrap_or(DVec2::ZERO);
            let pb = pb_all.get(i).copied().unwrap_or(DVec2::ZERO);
            if let Some(d) = check_bits_body(id, "world_position.x", f64_bits(pa.x), f64_bits(pb.x))
                .or_else(|| check_bits_body(id, "world_position.y", f64_bits(pa.y), f64_bits(pb.y)))
            {
                return Some(d);
            }
        }
        if let Some(d) = check_bits_body(
            id,
            "position.x",
            f32_bits(ba.transform.p.x),
            f32_bits(bb.transform.p.x),
        )
        .or_else(|| {
            check_bits_body(
                id,
                "position.y",
                f32_bits(ba.transform.p.y),
                f32_bits(bb.transform.p.y),
            )
        })
        .or_else(|| {
            check_bits_body(
                id,
                "rotation.cos",
                f32_bits(ba.transform.q.cos),
                f32_bits(bb.transform.q.cos),
            )
        })
        .or_else(|| {
            check_bits_body(
                id,
                "rotation.sin",
                f32_bits(ba.transform.q.sin),
                f32_bits(bb.transform.q.sin),
            )
        })
        .or_else(|| {
            check_bits_body(
                id,
                "linear_velocity.x",
                f32_bits(ba.lin_vel.x),
                f32_bits(bb.lin_vel.x),
            )
        })
        .or_else(|| {
            check_bits_body(
                id,
                "linear_velocity.y",
                f32_bits(ba.lin_vel.y),
                f32_bits(bb.lin_vel.y),
            )
        })
        .or_else(|| {
            check_bits_body(
                id,
                "angular_velocity",
                f32_bits(ba.ang_vel),
                f32_bits(bb.ang_vel),
            )
        })
        .or_else(|| {
            check_bits_body(
                id,
                "sleep_time",
                f32_bits(ba.sleep_time),
                f32_bits(bb.sleep_time),
            )
        })
        .or_else(|| {
            ["sleep_drift.com", "sleep_drift.axis"]
                .into_iter()
                .enumerate()
                .find_map(|(i, name)| {
                    let bits = |v: Vec2| f32_bits(v.x) | (f32_bits(v.y) << 32);
                    check_bits_body(id, name, bits(ba.sleep_drift[i]), bits(bb.sleep_drift[i]))
                })
        })
        .or_else(|| {
            check_bits_body(
                id,
                "island_root",
                u64::from(ba.island_root),
                u64::from(bb.island_root),
            )
        })
        .or_else(|| {
            check_bits_body(
                id,
                "linear_velocity_limit",
                f32_bits(ba.velocity_limits.0),
                f32_bits(bb.velocity_limits.0),
            )
        })
        .or_else(|| {
            check_bits_body(
                id,
                "angular_velocity_limit",
                f32_bits(ba.velocity_limits.1),
                f32_bits(bb.velocity_limits.1),
            )
        })
        .or_else(|| check_bits_body(id, "mass", f32_bits(ba.mass), f32_bits(bb.mass)))
        .or_else(|| check_bits_body(id, "inv_mass", f32_bits(ba.inv_mass), f32_bits(bb.inv_mass)))
        .or_else(|| check_bits_body(id, "inertia", f32_bits(ba.inertia), f32_bits(bb.inertia)))
        .or_else(|| {
            check_bits_body(
                id,
                "inv_inertia",
                f32_bits(ba.inv_inertia),
                f32_bits(bb.inv_inertia),
            )
        })
        .or_else(|| {
            check_bits_body(
                id,
                "local_center.x",
                f32_bits(ba.local_center.x),
                f32_bits(bb.local_center.x),
            )
        })
        .or_else(|| {
            check_bits_body(
                id,
                "local_center.y",
                f32_bits(ba.local_center.y),
                f32_bits(bb.local_center.y),
            )
        })
        .or_else(|| {
            check_bits_body(
                id,
                "linear_damping",
                f32_bits(ba.linear_damping),
                f32_bits(bb.linear_damping),
            )
        })
        .or_else(|| {
            check_bits_body(
                id,
                "angular_damping",
                f32_bits(ba.angular_damping),
                f32_bits(bb.angular_damping),
            )
        })
        .or_else(|| {
            check_bits_body(
                id,
                "gravity_scale",
                f32_bits(ba.gravity_scale),
                f32_bits(bb.gravity_scale),
            )
        })
        .or_else(|| {
            check_bits_body(
                id,
                "user_data",
                a.body_user_data.get(i).copied().unwrap_or_default(),
                b.body_user_data.get(i).copied().unwrap_or_default(),
            )
        }) {
            return Some(d);
        }
        for (field, x, y) in [
            ("force.x", ba.force.x, bb.force.x),
            ("force.y", ba.force.y, bb.force.y),
            ("torque", ba.torque, bb.torque),
            (
                "prev_transform.x",
                ba.prev_transform.p.x,
                bb.prev_transform.p.x,
            ),
            (
                "prev_transform.y",
                ba.prev_transform.p.y,
                bb.prev_transform.p.y,
            ),
            (
                "prev_transform.cos",
                ba.prev_transform.q.cos,
                bb.prev_transform.q.cos,
            ),
            (
                "prev_transform.sin",
                ba.prev_transform.q.sin,
                bb.prev_transform.q.sin,
            ),
            ("world_center.x", ba.world_center.x, bb.world_center.x),
            ("world_center.y", ba.world_center.y, bb.world_center.y),
        ] {
            if let Some(d) = check_bits_body(id, field, f32_bits(x), f32_bits(y)) {
                return Some(d);
            }
        }
        for (field, x, y) in [
            ("shape_count", sa.shape_count, sb.shape_count),
            ("set_index", sa.set_index, sb.set_index),
            ("local_index", sa.local_index, sb.local_index),
            ("sleep_next", ba.sleep_next, bb.sleep_next),
            (
                "teleported",
                u32::from(ba.teleported),
                u32::from(bb.teleported),
            ),
            ("first_shape", ba.first_shape, bb.first_shape),
            (
                "non_colliding_joint_count",
                ba.non_colliding_joint_count,
                bb.non_colliding_joint_count,
            ),
        ] {
            if let Some(d) = check_bits_body(id, field, x.into(), y.into()) {
                return Some(d);
            }
        }
    }

    // Shapes
    let shape_count_a = a.shapes.iter().filter(|s| s.alive).count();
    let shape_count_b = b.shapes.iter().filter(|s| s.alive).count();
    if shape_count_a != shape_count_b {
        return Some(WorldStateDiff2d::ShapeCount {
            a: shape_count_a,
            b: shape_count_b,
        });
    }
    let ranks_a = a.shape_order_ranks();
    let ranks_b = b.shape_order_ranks();
    let shape_slots = a.shapes.len().max(b.shapes.len());
    let mut live_ordinal = 0u32;
    for i in 0..shape_slots {
        let sa = a.shapes.get(i).filter(|s| s.alive);
        let sb = b.shapes.get(i).filter(|s| s.alive);
        let ida = sa
            .and_then(|_| a.shape_ids.generation_of(i as u32))
            .map_or(ShapeId::NULL, |g| ShapeId::from_raw(i as u32, g));
        let idb = sb
            .and_then(|_| b.shape_ids.generation_of(i as u32))
            .map_or(ShapeId::NULL, |g| ShapeId::from_raw(i as u32, g));
        if ida != idb {
            return Some(WorldStateDiff2d::ShapeHandle {
                slot: i as u32,
                a: ida,
                b: idb,
            });
        }
        let (Some(sa), Some(sb)) = (sa, sb) else {
            continue;
        };
        let rank_a = ranks_a
            .get(live_ordinal as usize)
            .copied()
            .unwrap_or(live_ordinal + 1);
        let rank_b = ranks_b
            .get(live_ordinal as usize)
            .copied()
            .unwrap_or(live_ordinal + 1);
        live_ordinal += 1;
        if let Some(d) = diff_shape_record_2d(ida, sa, sb, rank_a, rank_b) {
            return Some(d);
        }
    }

    if let Some(d) = check_bits_global(
        "compounds.len",
        a.compounds.0.len() as u64,
        b.compounds.0.len() as u64,
    ) {
        return Some(d);
    }
    for (x, y) in a.compounds.0.iter().zip(&b.compounds.0) {
        for (field, l, r) in [
            ("compound.body", x.handle.body.raw(), y.handle.body.raw()),
            (
                "compound.ordinal",
                x.handle.ordinal as u64,
                y.handle.ordinal as u64,
            ),
            ("compound.epoch", x.ids.epoch(), y.ids.epoch()),
            (
                "compound.slots",
                x.shapes.len() as u64,
                y.shapes.len() as u64,
            ),
        ] {
            if let Some(d) = check_bits_global(field, l, r) {
                return Some(d);
            }
        }
        for (i, (l, r)) in x.shapes.iter().zip(&y.shapes).enumerate() {
            if let Some(d) = check_bits_global(
                "compound.generation",
                x.ids.generations()[i] as u64,
                y.ids.generations()[i] as u64,
            )
            .or_else(|| {
                check_bits_global(
                    "compound.shape",
                    l.map_or(0, |s| s.raw()),
                    r.map_or(0, |s| s.raw()),
                )
            }) {
                return Some(d);
            }
        }
    }
    // Joints
    let joint_count_a = a.joints.iter().filter(|j| j.alive).count();
    let joint_count_b = b.joints.iter().filter(|j| j.alive).count();
    if joint_count_a != joint_count_b {
        return Some(WorldStateDiff2d::JointCount {
            a: joint_count_a,
            b: joint_count_b,
        });
    }
    let joint_slots = a.joints.len().max(b.joints.len());
    for i in 0..joint_slots {
        let ja = a.joints.get(i).filter(|j| j.alive);
        let jb = b.joints.get(i).filter(|j| j.alive);
        let ida = ja
            .and_then(|_| a.joint_ids.generation_of(i as u32))
            .map_or(JointId::NULL, |g| JointId::from_raw(i as u32, g));
        let idb = jb
            .and_then(|_| b.joint_ids.generation_of(i as u32))
            .map_or(JointId::NULL, |g| JointId::from_raw(i as u32, g));
        if ida != idb {
            return Some(WorldStateDiff2d::JointHandle {
                slot: i as u32,
                a: ida,
                b: idb,
            });
        }
        let (Some(ja), Some(jb)) = (ja, jb) else {
            continue;
        };
        if let Some(d) = diff_joint_record_2d(ida, ja, jb, a.prev_substep_h) {
            return Some(d);
        }
    }

    // Contacts (active + sleeping in canonical ContactKey2d order)
    let count_contacts = |w: &World2d| {
        w.contacts
            .iter()
            .chain(&w.sleeping_contacts)
            .filter(|c| !c.retired)
            .count()
    };
    let cc_a = count_contacts(a);
    let cc_b = count_contacts(b);
    if cc_a != cc_b {
        return Some(WorldStateDiff2d::ContactCount { a: cc_a, b: cc_b });
    }
    let mut prev_a: Option<(ContactKey2d, u64, u64)> = None;
    let mut prev_b: Option<(ContactKey2d, u64, u64)> = None;
    for index in 0..cc_a {
        let ca = next_contact_2d(a, prev_a);
        let cb = next_contact_2d(b, prev_b);
        let (Some(ca), Some(cb)) = (ca, cb) else {
            break;
        };
        prev_a = Some((ca.key, ca.shape_a.raw(), ca.shape_b.raw()));
        prev_b = Some((cb.key, cb.shape_a.raw(), cb.shape_b.raw()));
        let pair_a = [ca.shape_a, ca.shape_b];
        let pair_b = [cb.shape_a, cb.shape_b];
        if pair_a != pair_b {
            return Some(WorldStateDiff2d::ContactPair {
                index,
                a: pair_a,
                b: pair_b,
            });
        }
        if let Some(d) = diff_contact_record_2d(pair_a, ca, cb, a.prev_substep_h) {
            return Some(d);
        }
    }

    // Ignored pairs
    let ia = a.ignored.entries();
    let ib = b.ignored.entries();
    let max_ign = ia.len().max(ib.len());
    for index in 0..max_ign {
        let pa = ia.get(index).copied();
        let pb = ib.get(index).copied();
        if pa != pb || a.ignored.masks().get(index) != b.ignored.masks().get(index) {
            return Some(WorldStateDiff2d::IgnoredPair {
                index,
                a: pa,
                b: pb,
            });
        }
    }

    if a.custom.has_state() || b.custom.has_state() {
        let custom = |world: &World2d| {
            let mut h = CanonicalHasher::new("baryx.diff.custom");
            world.custom.hash(&mut h)?;
            Ok(h.finalize())
        };
        if let Some(d) = diff_hash("UserConstraint2d", custom(a), custom(b)) {
            return Some(d);
        }
    }
    // Reuse the exact canonical ordering for variable-length state. Neither
    // temporary collections nor pool heap layout enter the comparison.
    let group = |world: &World2d, encode: fn(&World2d, &mut CanonicalHasher)| {
        let mut h = CanonicalHasher::new("baryx.diff.group");
        encode(world, &mut h);
        Ok(h.finalize())
    };
    for (field, encode) in [
        (
            "id_pools",
            World2d::hash_pool_state as fn(&World2d, &mut CanonicalHasher),
        ),
        ("queued_edits", World2d::hash_queued_edits),
        ("latches_and_passages", World2d::hash_policies),
        ("compounds", |w, h| w.compounds.hash(h)),
        ("islands", World2d::hash_island_state),
        ("pending_ends", World2d::hash_pending_ends),
    ] {
        if let Some(d) = diff_hash(field, group(a, encode), group(b, encode)) {
            return Some(d);
        }
    }
    None
}

fn next_contact_2d(
    w: &World2d,
    after: Option<(ContactKey2d, u64, u64)>,
) -> Option<&ContactRecord2d> {
    let key_of = |c: &ContactRecord2d| (c.key, c.shape_a.raw(), c.shape_b.raw());
    w.contacts
        .iter()
        .chain(&w.sleeping_contacts)
        .filter(|c| !c.retired && after.is_none_or(|prev| key_of(c) > prev))
        .min_by_key(|c| key_of(c))
}

fn diff_shape_record_2d(
    id: ShapeId,
    a: &ShapeRecord2d,
    b: &ShapeRecord2d,
    rank_a: u32,
    rank_b: u32,
) -> Option<WorldStateDiff2d> {
    if let Some(d) = check_bits_shape(
        id,
        "one_way",
        a.one_way.is_some().into(),
        b.one_way.is_some().into(),
    )
    .or_else(|| check_bits_shape(id, "attached_at", rank_a.into(), rank_b.into()))
    .or_else(|| {
        check_bits_shape(
            id,
            "next_body_shape",
            a.next_body_shape.into(),
            b.next_body_shape.into(),
        )
    }) {
        return Some(d);
    }
    if let (Some(x), Some(y)) = (a.one_way, b.one_way) {
        for (field, x, y) in [
            ("one_way.normal.x", x.normal.x, y.normal.x),
            ("one_way.normal.y", x.normal.y, y.normal.y),
            ("one_way.tolerance", x.tolerance, y.tolerance),
        ] {
            if let Some(d) = check_bits_shape(id, field, f32_bits(x), f32_bits(y)) {
                return Some(d);
            }
        }
    }
    check_bits_shape(id, "body_id", a.body_id.raw(), b.body_id.raw())
        .or_else(|| {
            check_bits_shape(
                id,
                "local_transform.p.x",
                f32_bits(a.local_transform.p.x),
                f32_bits(b.local_transform.p.x),
            )
        })
        .or_else(|| {
            check_bits_shape(
                id,
                "local_transform.p.y",
                f32_bits(a.local_transform.p.y),
                f32_bits(b.local_transform.p.y),
            )
        })
        .or_else(|| {
            check_bits_shape(
                id,
                "local_transform.q.cos",
                f32_bits(a.local_transform.q.cos),
                f32_bits(b.local_transform.q.cos),
            )
        })
        .or_else(|| {
            check_bits_shape(
                id,
                "local_transform.q.sin",
                f32_bits(a.local_transform.q.sin),
                f32_bits(b.local_transform.q.sin),
            )
        })
        .or_else(|| check_bits_shape(id, "density", f32_bits(a.density), f32_bits(b.density)))
        .or_else(|| check_bits_shape(id, "friction", f32_bits(a.friction), f32_bits(b.friction)))
        .or_else(|| {
            check_bits_shape(
                id,
                "restitution",
                f32_bits(a.restitution),
                f32_bits(b.restitution),
            )
        })
        .or_else(|| {
            check_bits_shape(
                id,
                "rolling_resistance",
                f32_bits(a.rolling_resistance),
                f32_bits(b.rolling_resistance),
            )
        })
        .or_else(|| {
            check_bits_shape(
                id,
                "tangent_speed",
                f32_bits(a.tangent_speed),
                f32_bits(b.tangent_speed),
            )
        })
        .or_else(|| {
            check_bits_shape(
                id,
                "filter.memberships",
                u64::from(a.filter.memberships),
                u64::from(b.filter.memberships),
            )
        })
        .or_else(|| {
            check_bits_shape(
                id,
                "filter.filters",
                u64::from(a.filter.filters),
                u64::from(b.filter.filters),
            )
        })
        .or_else(|| {
            check_bits_shape(
                id,
                "is_sensor",
                u64::from(a.is_sensor),
                u64::from(b.is_sensor),
            )
        })
        .or_else(|| {
            check_bits_shape(
                id,
                "enable_hit_events",
                u64::from(a.enable_hit_events),
                u64::from(b.enable_hit_events),
            )
        })
        .or_else(|| check_bits_shape(id, "material", u64::from(a.material), u64::from(b.material)))
        .or_else(|| {
            check_bits_shape(
                id,
                "friction_combine_rule",
                a.friction_combine_rule as u64,
                b.friction_combine_rule as u64,
            )
        })
        .or_else(|| {
            check_bits_shape(
                id,
                "restitution_combine_rule",
                a.restitution_combine_rule as u64,
                b.restitution_combine_rule as u64,
            )
        })
        .or_else(|| check_bits_shape(id, "user_data", a.user_data, b.user_data))
        .or_else(|| diff_shape_geometry_2d(id, &a.shape, &b.shape))
}

fn shape_tag_2d(s: &Shape2d) -> u64 {
    match s {
        Shape2d::Circle(_) => 0,
        Shape2d::Box(_) => 1,
        Shape2d::Capsule(_) => 2,
        Shape2d::Segment(_) => 3,
        Shape2d::ChainSegment(_) => 4,
        Shape2d::Polygon(_) => 5,
        Shape2d::Scaled(_) => 6,
    }
}

fn diff_shape_geometry_2d(id: ShapeId, a: &Shape2d, b: &Shape2d) -> Option<WorldStateDiff2d> {
    if let Some(d) = check_bits_shape(id, "shape.kind", shape_tag_2d(a), shape_tag_2d(b)) {
        return Some(d);
    }
    match (a, b) {
        (Shape2d::Circle(x), Shape2d::Circle(y)) => check_bits_shape(
            id,
            "circle.center.x",
            f32_bits(x.center.x),
            f32_bits(y.center.x),
        )
        .or_else(|| {
            check_bits_shape(
                id,
                "circle.center.y",
                f32_bits(x.center.y),
                f32_bits(y.center.y),
            )
        })
        .or_else(|| check_bits_shape(id, "circle.radius", f32_bits(x.radius), f32_bits(y.radius))),
        (Shape2d::Box(x), Shape2d::Box(y)) => check_bits_shape(
            id,
            "box.half_extents.x",
            f32_bits(x.half_extents.x),
            f32_bits(y.half_extents.x),
        )
        .or_else(|| {
            check_bits_shape(
                id,
                "box.half_extents.y",
                f32_bits(x.half_extents.y),
                f32_bits(y.half_extents.y),
            )
        }),
        (Shape2d::Capsule(x), Shape2d::Capsule(y)) => {
            check_bits_shape(id, "capsule.a.x", f32_bits(x.a.x), f32_bits(y.a.x))
                .or_else(|| check_bits_shape(id, "capsule.a.y", f32_bits(x.a.y), f32_bits(y.a.y)))
                .or_else(|| check_bits_shape(id, "capsule.b.x", f32_bits(x.b.x), f32_bits(y.b.x)))
                .or_else(|| check_bits_shape(id, "capsule.b.y", f32_bits(x.b.y), f32_bits(y.b.y)))
                .or_else(|| {
                    check_bits_shape(id, "capsule.radius", f32_bits(x.radius), f32_bits(y.radius))
                })
        }
        (Shape2d::Segment(x), Shape2d::Segment(y)) => {
            check_bits_shape(id, "segment.a.x", f32_bits(x.a.x), f32_bits(y.a.x))
                .or_else(|| check_bits_shape(id, "segment.a.y", f32_bits(x.a.y), f32_bits(y.a.y)))
                .or_else(|| check_bits_shape(id, "segment.b.x", f32_bits(x.b.x), f32_bits(y.b.x)))
                .or_else(|| check_bits_shape(id, "segment.b.y", f32_bits(x.b.y), f32_bits(y.b.y)))
        }
        (Shape2d::ChainSegment(x), Shape2d::ChainSegment(y)) => {
            check_bits_shape(id, "chain.a.x", f32_bits(x.a.x), f32_bits(y.a.x))
                .or_else(|| check_bits_shape(id, "chain.a.y", f32_bits(x.a.y), f32_bits(y.a.y)))
                .or_else(|| check_bits_shape(id, "chain.b.x", f32_bits(x.b.x), f32_bits(y.b.x)))
                .or_else(|| check_bits_shape(id, "chain.b.y", f32_bits(x.b.y), f32_bits(y.b.y)))
                .or_else(|| {
                    check_bits_shape(
                        id,
                        "chain.ghost1.x",
                        f32_bits(x.ghost1.x),
                        f32_bits(y.ghost1.x),
                    )
                })
                .or_else(|| {
                    check_bits_shape(
                        id,
                        "chain.ghost1.y",
                        f32_bits(x.ghost1.y),
                        f32_bits(y.ghost1.y),
                    )
                })
                .or_else(|| {
                    check_bits_shape(
                        id,
                        "chain.ghost2.x",
                        f32_bits(x.ghost2.x),
                        f32_bits(y.ghost2.x),
                    )
                })
                .or_else(|| {
                    check_bits_shape(
                        id,
                        "chain.ghost2.y",
                        f32_bits(x.ghost2.y),
                        f32_bits(y.ghost2.y),
                    )
                })
        }
        (Shape2d::Polygon(x), Shape2d::Polygon(y)) => {
            if let Some(d) =
                check_bits_shape(id, "polygon.count", u64::from(x.count), u64::from(y.count))
                    .or_else(|| {
                        check_bits_shape(
                            id,
                            "polygon.radius",
                            f32_bits(x.radius),
                            f32_bits(y.radius),
                        )
                    })
            {
                return Some(d);
            }
            for (vx, vy) in x.vertices().iter().zip(y.vertices()) {
                if let Some(d) =
                    check_bits_shape(id, "polygon.vertex.x", f32_bits(vx.x), f32_bits(vy.x))
                        .or_else(|| {
                            check_bits_shape(id, "polygon.vertex.y", f32_bits(vx.y), f32_bits(vy.y))
                        })
                {
                    return Some(d);
                }
            }
            None
        }
        (Shape2d::Scaled(x), Shape2d::Scaled(y)) => check_bits_shape(
            id,
            "scaled.scale.x",
            f32_bits(x.scale().x),
            f32_bits(y.scale().x),
        )
        .or_else(|| {
            check_bits_shape(
                id,
                "scaled.scale.y",
                f32_bits(x.scale().y),
                f32_bits(y.scale().y),
            )
        })
        .or_else(|| diff_shape_geometry_2d(id, x.shape(), y.shape())),
        _ => None,
    }
}

fn joint_kind_tag_2d(k: JointKind2d) -> u64 {
    match k {
        JointKind2d::Revolute { .. } => 0,
        JointKind2d::Distance { .. } => 1,
        JointKind2d::Weld { .. } => 2,
        JointKind2d::Prismatic { .. } => 3,
        JointKind2d::Motor { .. } => 4,
        JointKind2d::Wheel { .. } => 5,
        JointKind2d::Filter => 6,
        JointKind2d::Mover { .. } => 7,
        JointKind2d::Pogo { .. } => 8,
    }
}

// A missing row duration inherits the previous substep on binary restore.
fn effective_h(h: f32, default_h: f32) -> f32 {
    if h > 0. { h } else { default_h }
}

fn diff_joint_record_2d(
    id: JointId,
    a: &JointRecord2d,
    b: &JointRecord2d,
    default_h: f32,
) -> Option<WorldStateDiff2d> {
    if let Some(d) = check_bits_joint(
        id,
        "last_h",
        f32_bits(effective_h(a.last_h, default_h)),
        f32_bits(effective_h(b.last_h, default_h)),
    ) {
        return Some(d);
    }
    let (da, db) = (&a.desc, &b.desc);
    if let Some(d) = check_bits_joint(id, "body_a", da.body_a.raw(), db.body_a.raw())
        .or_else(|| check_bits_joint(id, "body_b", da.body_b.raw(), db.body_b.raw()))
        .or_else(|| {
            check_bits_joint(
                id,
                "kind",
                joint_kind_tag_2d(da.kind),
                joint_kind_tag_2d(db.kind),
            )
        })
        .or_else(|| {
            check_bits_joint(
                id,
                "break_force",
                f32_bits(da.break_force.unwrap_or(0.)),
                f32_bits(db.break_force.unwrap_or(0.)),
            )
        })
        .or_else(|| {
            check_bits_joint(
                id,
                "break_torque",
                f32_bits(da.break_torque.unwrap_or(0.)),
                f32_bits(db.break_torque.unwrap_or(0.)),
            )
        })
        .or_else(|| {
            check_bits_joint(
                id,
                "break_impulse",
                f32_bits(da.break_impulse.unwrap_or(0.)),
                f32_bits(db.break_impulse.unwrap_or(0.)),
            )
        })
        .or_else(|| {
            check_bits_joint(
                id,
                "limit_hertz",
                f32_bits(da.limit_spring.map_or(0., |s| s.hertz)),
                f32_bits(db.limit_spring.map_or(0., |s| s.hertz)),
            )
        })
        .or_else(|| {
            check_bits_joint(
                id,
                "limit_damping_ratio",
                f32_bits(da.limit_spring.map_or(0., |s| s.damping_ratio)),
                f32_bits(db.limit_spring.map_or(0., |s| s.damping_ratio)),
            )
        })
        .or_else(|| check_bits_joint(id, "hertz", f32_bits(da.hertz), f32_bits(db.hertz)))
        .or_else(|| {
            check_bits_joint(
                id,
                "damping_ratio",
                f32_bits(da.damping_ratio),
                f32_bits(db.damping_ratio),
            )
        })
        .or_else(|| {
            check_bits_joint(
                id,
                "collide_connected",
                u64::from(da.collide_connected),
                u64::from(db.collide_connected),
            )
        })
        .or_else(|| check_bits_joint(id, "user_data", da.user_data, db.user_data))
    {
        return Some(d);
    }

    match (da.kind, db.kind) {
        (
            JointKind2d::Revolute {
                local_anchor_a: la1,
                local_anchor_b: lb1,
                reference_angle: ra1,
                enable_limit: el1,
                lower_angle: lo1,
                upper_angle: hi1,
                enable_motor: em1,
                motor_speed: ms1,
                max_motor_torque: mt1,
            },
            JointKind2d::Revolute {
                local_anchor_a: la2,
                local_anchor_b: lb2,
                reference_angle: ra2,
                enable_limit: el2,
                lower_angle: lo2,
                upper_angle: hi2,
                enable_motor: em2,
                motor_speed: ms2,
                max_motor_torque: mt2,
            },
        ) => {
            if let Some(d) =
                check_bits_joint(id, "local_anchor_a.x", f32_bits(la1.x), f32_bits(la2.x))
                    .or_else(|| {
                        check_bits_joint(id, "local_anchor_a.y", f32_bits(la1.y), f32_bits(la2.y))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "local_anchor_b.x", f32_bits(lb1.x), f32_bits(lb2.x))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "local_anchor_b.y", f32_bits(lb1.y), f32_bits(lb2.y))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "reference_angle", f32_bits(ra1), f32_bits(ra2))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "enable_limit", u64::from(el1), u64::from(el2))
                    })
                    .or_else(|| check_bits_joint(id, "lower_angle", f32_bits(lo1), f32_bits(lo2)))
                    .or_else(|| check_bits_joint(id, "upper_angle", f32_bits(hi1), f32_bits(hi2)))
                    .or_else(|| {
                        check_bits_joint(id, "enable_motor", u64::from(em1), u64::from(em2))
                    })
                    .or_else(|| check_bits_joint(id, "motor_speed", f32_bits(ms1), f32_bits(ms2)))
                    .or_else(|| {
                        check_bits_joint(id, "max_motor_torque", f32_bits(mt1), f32_bits(mt2))
                    })
            {
                return Some(d);
            }
        }
        (
            JointKind2d::Distance {
                local_anchor_a: la1,
                local_anchor_b: lb1,
                length: l1,
                min_length: mn1,
                max_length: mx1,
            },
            JointKind2d::Distance {
                local_anchor_a: la2,
                local_anchor_b: lb2,
                length: l2,
                min_length: mn2,
                max_length: mx2,
            },
        ) => {
            if let Some(d) =
                check_bits_joint(id, "local_anchor_a.x", f32_bits(la1.x), f32_bits(la2.x))
                    .or_else(|| {
                        check_bits_joint(id, "local_anchor_a.y", f32_bits(la1.y), f32_bits(la2.y))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "local_anchor_b.x", f32_bits(lb1.x), f32_bits(lb2.x))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "local_anchor_b.y", f32_bits(lb1.y), f32_bits(lb2.y))
                    })
                    .or_else(|| check_bits_joint(id, "length", f32_bits(l1), f32_bits(l2)))
                    .or_else(|| check_bits_joint(id, "min_length", f32_bits(mn1), f32_bits(mn2)))
                    .or_else(|| check_bits_joint(id, "max_length", f32_bits(mx1), f32_bits(mx2)))
            {
                return Some(d);
            }
        }
        (
            JointKind2d::Weld {
                local_anchor_a: la1,
                local_anchor_b: lb1,
                reference_angle: ra1,
            },
            JointKind2d::Weld {
                local_anchor_a: la2,
                local_anchor_b: lb2,
                reference_angle: ra2,
            },
        ) => {
            if let Some(d) =
                check_bits_joint(id, "local_anchor_a.x", f32_bits(la1.x), f32_bits(la2.x))
                    .or_else(|| {
                        check_bits_joint(id, "local_anchor_a.y", f32_bits(la1.y), f32_bits(la2.y))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "local_anchor_b.x", f32_bits(lb1.x), f32_bits(lb2.x))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "local_anchor_b.y", f32_bits(lb1.y), f32_bits(lb2.y))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "reference_angle", f32_bits(ra1), f32_bits(ra2))
                    })
            {
                return Some(d);
            }
        }
        (
            JointKind2d::Prismatic {
                local_anchor_a: la1,
                local_anchor_b: lb1,
                local_axis_a: ax1,
                reference_angle: ra1,
                enable_limit: el1,
                lower_translation: lo1,
                upper_translation: hi1,
                enable_motor: em1,
                motor_speed: ms1,
                max_motor_force: mf1,
            },
            JointKind2d::Prismatic {
                local_anchor_a: la2,
                local_anchor_b: lb2,
                local_axis_a: ax2,
                reference_angle: ra2,
                enable_limit: el2,
                lower_translation: lo2,
                upper_translation: hi2,
                enable_motor: em2,
                motor_speed: ms2,
                max_motor_force: mf2,
            },
        ) => {
            if let Some(d) =
                check_bits_joint(id, "local_anchor_a.x", f32_bits(la1.x), f32_bits(la2.x))
                    .or_else(|| {
                        check_bits_joint(id, "local_anchor_a.y", f32_bits(la1.y), f32_bits(la2.y))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "local_anchor_b.x", f32_bits(lb1.x), f32_bits(lb2.x))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "local_anchor_b.y", f32_bits(lb1.y), f32_bits(lb2.y))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "local_axis_a.x", f32_bits(ax1.x), f32_bits(ax2.x))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "local_axis_a.y", f32_bits(ax1.y), f32_bits(ax2.y))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "reference_angle", f32_bits(ra1), f32_bits(ra2))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "enable_limit", u64::from(el1), u64::from(el2))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "lower_translation", f32_bits(lo1), f32_bits(lo2))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "upper_translation", f32_bits(hi1), f32_bits(hi2))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "enable_motor", u64::from(em1), u64::from(em2))
                    })
                    .or_else(|| check_bits_joint(id, "motor_speed", f32_bits(ms1), f32_bits(ms2)))
                    .or_else(|| {
                        check_bits_joint(id, "max_motor_force", f32_bits(mf1), f32_bits(mf2))
                    })
            {
                return Some(d);
            }
        }
        (
            JointKind2d::Motor {
                linear_offset: lo1,
                angular_offset: ao1,
                max_force: mf1,
                max_torque: mt1,
                correction_factor: cf1,
            },
            JointKind2d::Motor {
                linear_offset: lo2,
                angular_offset: ao2,
                max_force: mf2,
                max_torque: mt2,
                correction_factor: cf2,
            },
        ) => {
            if let Some(d) =
                check_bits_joint(id, "linear_offset.x", f32_bits(lo1.x), f32_bits(lo2.x))
                    .or_else(|| {
                        check_bits_joint(id, "linear_offset.y", f32_bits(lo1.y), f32_bits(lo2.y))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "angular_offset", f32_bits(ao1), f32_bits(ao2))
                    })
                    .or_else(|| check_bits_joint(id, "max_force", f32_bits(mf1), f32_bits(mf2)))
                    .or_else(|| check_bits_joint(id, "max_torque", f32_bits(mt1), f32_bits(mt2)))
                    .or_else(|| {
                        check_bits_joint(id, "correction_factor", f32_bits(cf1), f32_bits(cf2))
                    })
            {
                return Some(d);
            }
        }
        (
            JointKind2d::Wheel {
                local_anchor_a: la1,
                local_anchor_b: lb1,
                local_axis_a: ax1,
                enable_limit: el1,
                lower_translation: lo1,
                upper_translation: hi1,
                enable_motor: em1,
                motor_speed: ms1,
                max_motor_torque: mt1,
                spring_hertz: sh1,
                spring_damping_ratio: sd1,
            },
            JointKind2d::Wheel {
                local_anchor_a: la2,
                local_anchor_b: lb2,
                local_axis_a: ax2,
                enable_limit: el2,
                lower_translation: lo2,
                upper_translation: hi2,
                enable_motor: em2,
                motor_speed: ms2,
                max_motor_torque: mt2,
                spring_hertz: sh2,
                spring_damping_ratio: sd2,
            },
        ) => {
            if let Some(d) =
                check_bits_joint(id, "local_anchor_a.x", f32_bits(la1.x), f32_bits(la2.x))
                    .or_else(|| {
                        check_bits_joint(id, "local_anchor_a.y", f32_bits(la1.y), f32_bits(la2.y))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "local_anchor_b.x", f32_bits(lb1.x), f32_bits(lb2.x))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "local_anchor_b.y", f32_bits(lb1.y), f32_bits(lb2.y))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "local_axis_a.x", f32_bits(ax1.x), f32_bits(ax2.x))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "local_axis_a.y", f32_bits(ax1.y), f32_bits(ax2.y))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "enable_limit", u64::from(el1), u64::from(el2))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "lower_translation", f32_bits(lo1), f32_bits(lo2))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "upper_translation", f32_bits(hi1), f32_bits(hi2))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "enable_motor", u64::from(em1), u64::from(em2))
                    })
                    .or_else(|| check_bits_joint(id, "motor_speed", f32_bits(ms1), f32_bits(ms2)))
                    .or_else(|| {
                        check_bits_joint(id, "max_motor_torque", f32_bits(mt1), f32_bits(mt2))
                    })
                    .or_else(|| check_bits_joint(id, "spring_hertz", f32_bits(sh1), f32_bits(sh2)))
                    .or_else(|| {
                        check_bits_joint(id, "spring_damping_ratio", f32_bits(sd1), f32_bits(sd2))
                    })
            {
                return Some(d);
            }
        }
        (
            JointKind2d::Mover {
                target_linear_velocity: tv1,
                max_force: mf1,
            },
            JointKind2d::Mover {
                target_linear_velocity: tv2,
                max_force: mf2,
            },
        ) => {
            if let Some(d) = check_bits_joint(
                id,
                "target_linear_velocity.x",
                f32_bits(tv1.x),
                f32_bits(tv2.x),
            )
            .or_else(|| {
                check_bits_joint(
                    id,
                    "target_linear_velocity.y",
                    f32_bits(tv1.y),
                    f32_bits(tv2.y),
                )
            })
            .or_else(|| check_bits_joint(id, "max_force.x", f32_bits(mf1.x), f32_bits(mf2.x)))
            .or_else(|| check_bits_joint(id, "max_force.y", f32_bits(mf1.y), f32_bits(mf2.y)))
            {
                return Some(d);
            }
        }
        (
            JointKind2d::Pogo {
                local_anchor_a: la1,
                local_anchor_b: lb1,
                local_axis_a: ax1,
                rest_length: rl1,
                spring_hertz: sh1,
                spring_damping_ratio: sd1,
            },
            JointKind2d::Pogo {
                local_anchor_a: la2,
                local_anchor_b: lb2,
                local_axis_a: ax2,
                rest_length: rl2,
                spring_hertz: sh2,
                spring_damping_ratio: sd2,
            },
        ) => {
            if let Some(d) =
                check_bits_joint(id, "local_anchor_a.x", f32_bits(la1.x), f32_bits(la2.x))
                    .or_else(|| {
                        check_bits_joint(id, "local_anchor_a.y", f32_bits(la1.y), f32_bits(la2.y))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "local_anchor_b.x", f32_bits(lb1.x), f32_bits(lb2.x))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "local_anchor_b.y", f32_bits(lb1.y), f32_bits(lb2.y))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "local_axis_a.x", f32_bits(ax1.x), f32_bits(ax2.x))
                    })
                    .or_else(|| {
                        check_bits_joint(id, "local_axis_a.y", f32_bits(ax1.y), f32_bits(ax2.y))
                    })
                    .or_else(|| check_bits_joint(id, "rest_length", f32_bits(rl1), f32_bits(rl2)))
                    .or_else(|| check_bits_joint(id, "spring_hertz", f32_bits(sh1), f32_bits(sh2)))
                    .or_else(|| {
                        check_bits_joint(id, "spring_damping_ratio", f32_bits(sd1), f32_bits(sd2))
                    })
            {
                return Some(d);
            }
        }
        _ => {}
    }

    if let Some(d) = check_bits_joint(
        id,
        "spring.present",
        u64::from(a.spring.is_some()),
        u64::from(b.spring.is_some()),
    ) {
        return Some(d);
    }
    if let (Some(sa), Some(sb)) = (a.spring, b.spring)
        && let Some(d) =
            check_bits_joint(id, "spring.hertz", f32_bits(sa.hertz), f32_bits(sb.hertz))
                .or_else(|| {
                    check_bits_joint(
                        id,
                        "spring.damping_ratio",
                        f32_bits(sa.damping_ratio),
                        f32_bits(sb.damping_ratio),
                    )
                })
                .or_else(|| {
                    check_bits_joint(
                        id,
                        "spring.target",
                        f32_bits(sa.target),
                        f32_bits(sb.target),
                    )
                })
                .or_else(|| {
                    check_bits_joint(
                        id,
                        "spring.max_effort_present",
                        u64::from(sa.max_effort.is_some()),
                        u64::from(sb.max_effort.is_some()),
                    )
                })
                .or_else(|| {
                    check_bits_joint(
                        id,
                        "spring.max_effort",
                        f32_bits(sa.max_effort.unwrap_or(0.0)),
                        f32_bits(sb.max_effort.unwrap_or(0.0)),
                    )
                })
    {
        return Some(d);
    }

    check_bits_joint(
        id,
        "linear_impulse.x",
        f32_bits(a.linear_impulse.x),
        f32_bits(b.linear_impulse.x),
    )
    .or_else(|| {
        check_bits_joint(
            id,
            "linear_impulse.y",
            f32_bits(a.linear_impulse.y),
            f32_bits(b.linear_impulse.y),
        )
    })
    .or_else(|| {
        check_bits_joint(
            id,
            "angular_impulse",
            f32_bits(a.angular_impulse),
            f32_bits(b.angular_impulse),
        )
    })
    .or_else(|| {
        check_bits_joint(
            id,
            "motor_impulse",
            f32_bits(a.motor_impulse),
            f32_bits(b.motor_impulse),
        )
    })
    .or_else(|| {
        check_bits_joint(
            id,
            "limit_impulse",
            f32_bits(a.limit_impulse),
            f32_bits(b.limit_impulse),
        )
    })
    .or_else(|| {
        check_bits_joint(
            id,
            "spring_impulse",
            f32_bits(a.spring_impulse),
            f32_bits(b.spring_impulse),
        )
    })
}

fn diff_contact_record_2d(
    shapes: [ShapeId; 2],
    a: &ContactRecord2d,
    b: &ContactRecord2d,
    default_h: f32,
) -> Option<WorldStateDiff2d> {
    for (field, x, y) in [
        ("body_a", a.body_a.raw(), b.body_a.raw()),
        ("body_b", a.body_b.raw(), b.body_b.raw()),
        ("was_touching", a.was_touching.into(), b.was_touching.into()),
        ("has_manifold", a.has_manifold.into(), b.has_manifold.into()),
        ("sensor_is_b", a.sensor_is_b.into(), b.sensor_is_b.into()),
        (
            "enable_hit_events",
            a.enable_hit_events.into(),
            b.enable_hit_events.into(),
        ),
    ] {
        if let Some(d) = check_bits_contact(shapes, field, x, y) {
            return Some(d);
        }
    }
    for (field, x, y) in [
        (
            "last_h",
            effective_h(a.last_h, default_h),
            effective_h(b.last_h, default_h),
        ),
        ("friction", a.friction, b.friction),
        ("restitution", a.restitution, b.restitution),
        (
            "rolling_resistance",
            a.rolling_resistance,
            b.rolling_resistance,
        ),
        ("tangent_speed", a.tangent_speed, b.tangent_speed),
        (
            "max_approach_speed",
            a.max_approach_speed,
            b.max_approach_speed,
        ),
        (
            "total_normal_impulse",
            a.total_normal_impulse,
            b.total_normal_impulse,
        ),
    ] {
        if let Some(d) = check_bits_contact(shapes, field, f32_bits(x), f32_bits(y)) {
            return Some(d);
        }
    }
    if let Some(d) = check_bits_contact(
        shapes,
        "touching",
        u64::from(a.touching),
        u64::from(b.touching),
    )
    .or_else(|| {
        check_bits_contact(
            shapes,
            "is_sensor",
            u64::from(a.is_sensor),
            u64::from(b.is_sensor),
        )
    })
    .or_else(|| {
        check_bits_contact(
            shapes,
            "point_count",
            u64::from(a.manifold.point_count),
            u64::from(b.manifold.point_count),
        )
    })
    .or_else(|| {
        check_bits_contact(
            shapes,
            "normal.x",
            f32_bits(a.manifold.normal.x),
            f32_bits(b.manifold.normal.x),
        )
    })
    .or_else(|| {
        check_bits_contact(
            shapes,
            "normal.y",
            f32_bits(a.manifold.normal.y),
            f32_bits(b.manifold.normal.y),
        )
    })
    .or_else(|| {
        check_bits_contact(
            shapes,
            "rolling_impulse",
            f32_bits(a.manifold.rolling_impulse),
            f32_bits(b.manifold.rolling_impulse),
        )
    }) {
        return Some(d);
    }
    for (pa, pb) in a.manifold.points().iter().zip(b.manifold.points()) {
        if let Some(d) = check_bits_contact(
            shapes,
            "point.x",
            f32_bits(pa.point.x),
            f32_bits(pb.point.x),
        )
        .or_else(|| {
            check_bits_contact(
                shapes,
                "point.y",
                f32_bits(pa.point.y),
                f32_bits(pb.point.y),
            )
        })
        .or_else(|| {
            check_bits_contact(
                shapes,
                "point.feature_id",
                u64::from(pa.feature_id.0),
                u64::from(pb.feature_id.0),
            )
        })
        .or_else(|| {
            check_bits_contact(
                shapes,
                "point.local_anchor_a.x",
                f32_bits(pa.local_anchor_a.x),
                f32_bits(pb.local_anchor_a.x),
            )
        })
        .or_else(|| {
            check_bits_contact(
                shapes,
                "point.local_anchor_a.y",
                f32_bits(pa.local_anchor_a.y),
                f32_bits(pb.local_anchor_a.y),
            )
        })
        .or_else(|| {
            check_bits_contact(
                shapes,
                "point.local_anchor_b.x",
                f32_bits(pa.local_anchor_b.x),
                f32_bits(pb.local_anchor_b.x),
            )
        })
        .or_else(|| {
            check_bits_contact(
                shapes,
                "point.local_anchor_b.y",
                f32_bits(pa.local_anchor_b.y),
                f32_bits(pb.local_anchor_b.y),
            )
        })
        .or_else(|| {
            check_bits_contact(
                shapes,
                "point.separation",
                f32_bits(pa.separation),
                f32_bits(pb.separation),
            )
        })
        .or_else(|| {
            check_bits_contact(
                shapes,
                "point.normal_impulse",
                f32_bits(pa.normal_impulse),
                f32_bits(pb.normal_impulse),
            )
        })
        .or_else(|| {
            check_bits_contact(
                shapes,
                "point.tangent_impulse",
                f32_bits(pa.tangent_impulse),
                f32_bits(pb.tangent_impulse),
            )
        }) {
            return Some(d);
        }
    }
    None
}
