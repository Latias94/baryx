//! Offline read-only bit-level state comparison for deterministic 2D desync diagnosis.

use super::*;
use baryx_foundation::math::canonicalize_zero_f64;

fn f64_bits(v: f64) -> u64 {
    canonicalize_zero_f64(v).to_bits()
}

/// First exact bit-level divergence detected between two 2D worlds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorldStateDiff2d<Pos = Vec2> {
    /// Neither world could provide a deterministic digest, so equality is unknown.
    DigestUnavailable,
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
    /// A body's world position differs bit-for-bit on the named axis.
    BodyPosition {
        /// Divergent body handle.
        id: BodyId,
        /// Divergent axis (`"position.x"`, `"position.y"`).
        field: &'static str,
        /// Full world position in world A.
        a: Pos,
        /// Full world position in world B.
        b: Pos,
        /// Exact component bit value in world A (`f32::to_bits` or `f64::to_bits`).
        a_bits: u64,
        /// Exact component bit value in world B.
        b_bits: u64,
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

impl<Pos: WorldPos2> WorldStateDiff2d<Pos> {
    /// Typed bit values for scalar fields. Structural differences have no field value.
    pub fn value(&self) -> Option<baryx_core::DiffValue> {
        use baryx_core::DiffValue::*;
        let (field, a, b) = match *self {
            Self::GlobalField {
                field,
                a_bits,
                b_bits,
            }
            | Self::BodyPosition {
                field,
                a_bits,
                b_bits,
                ..
            }
            | Self::BodyField {
                field,
                a_bits,
                b_bits,
                ..
            }
            | Self::ShapeField {
                field,
                a_bits,
                b_bits,
                ..
            }
            | Self::JointField {
                field,
                a_bits,
                b_bits,
                ..
            }
            | Self::ContactField {
                field,
                a_bits,
                b_bits,
                ..
            } => (field, a_bits, b_bits),
            Self::StepIndex { a, b } => return Some(U64 { a, b }),
            Self::BodyCount { a, b }
            | Self::JointCount { a, b }
            | Self::ShapeCount { a, b }
            | Self::ContactCount { a, b } => {
                return Some(Int {
                    a: a as u64,
                    b: b as u64,
                });
            }
            Self::BodyHandle { a, b, .. } => {
                return Some(U64 {
                    a: a.raw(),
                    b: b.raw(),
                });
            }
            Self::ShapeHandle { a, b, .. } => {
                return Some(U64 {
                    a: a.raw(),
                    b: b.raw(),
                });
            }
            Self::JointHandle { a, b, .. } => {
                return Some(U64 {
                    a: a.raw(),
                    b: b.raw(),
                });
            }
            Self::DigestUnavailable | Self::ContactPair { .. } | Self::IgnoredPair { .. } => {
                return None;
            }
        };
        Some(match field {
            "position.x" | "position.y" if Pos::DOUBLE => F64 { a, b },
            "position_error.x"
            | "position_error.y"
            | "prev_position_error.x"
            | "prev_position_error.y"
            | "origin.x"
            | "origin.y"
            | "world_position.x"
            | "world_position.y"
            | "prev_world_position.x"
            | "prev_world_position.y"
            | "target.world.x"
            | "target.world.y" => F64 { a, b },
            "config.enable_warm_starting"
            | "config.enable_sleeping"
            | "config.enable_restitution_propagation"
            | "config.enable_dynamic_ccd"
            | "config.enable_kinematic_containment"
            | "pending_wake"
            | "awake"
            | "disabled"
            | "quarantined"
            | "teleported"
            | "one_way"
            | "is_sensor"
            | "enable_hit_events"
            | "enable_contact_hooks"
            | "collide_connected"
            | "enable_motor"
            | "enable_limit"
            | "spring.present"
            | "spring.max_effort_present"
            | "was_touching"
            | "has_manifold"
            | "sensor_is_b"
            | "touching" => Bool {
                a: a != 0,
                b: b != 0,
            },
            "target.id"
            | "compound.body"
            | "compound.shape"
            | "compound.epoch"
            | "body_id"
            | "body_a"
            | "body_b"
            | "user_data"
            | "sleep_drift.com"
            | "sleep_drift.axis"
            | "ExactInternal"
            | "UserConstraint2d"
            | "id_pools"
            | "queued_edits"
            | "latches_and_passages"
            | "compounds"
            | "islands"
            | "pending_ends" => U64 { a, b },
            "config.substeps"
            | "extra_substeps"
            | "extra_solver_iterations"
            | "config.extra_substeps"
            | "config.extra_solver_iterations"
            | "config.restitution_iterations"
            | "config.min_parallel_color_constraints"
            | "targets.len"
            | "compounds.len"
            | "compound.ordinal"
            | "compound.slots"
            | "compound.generation"
            | "body_type"
            | "flags"
            | "locked_axes"
            | "island_root"
            | "shape_count"
            | "set_index"
            | "local_index"
            | "sleep_next"
            | "first_shape"
            | "non_colliding_joint_count"
            | "attached_at"
            | "next_body_shape"
            | "filter.memberships"
            | "filter.filters"
            | "material"
            | "friction_combine_rule"
            | "restitution_combine_rule"
            | "shape.kind"
            | "polygon.count"
            | "kind"
            | "point_count"
            | "point.feature_id" => Int { a, b },
            _ => F32 {
                a: a as u32,
                b: b as u32,
            },
        })
    }
}

#[inline]
fn f32_bits(v: f32) -> u64 {
    u64::from(baryx_foundation::math::canonicalize_zero_f32(v).to_bits())
}

#[inline]
fn check_bits_global<Pos>(field: &'static str, a: u64, b: u64) -> Option<WorldStateDiff2d<Pos>> {
    (a != b).then_some(WorldStateDiff2d::GlobalField {
        field,
        a_bits: a,
        b_bits: b,
    })
}

#[inline]
fn check_bits_body<Pos>(
    id: BodyId,
    field: &'static str,
    a: u64,
    b: u64,
) -> Option<WorldStateDiff2d<Pos>> {
    (a != b).then_some(WorldStateDiff2d::BodyField {
        id,
        field,
        a_bits: a,
        b_bits: b,
    })
}

#[inline]
fn check_bits_shape<Pos>(
    id: ShapeId,
    field: &'static str,
    a: u64,
    b: u64,
) -> Option<WorldStateDiff2d<Pos>> {
    (a != b).then_some(WorldStateDiff2d::ShapeField {
        id,
        field,
        a_bits: a,
        b_bits: b,
    })
}

#[inline]
fn check_bits_joint<Pos>(
    id: JointId,
    field: &'static str,
    a: u64,
    b: u64,
) -> Option<WorldStateDiff2d<Pos>> {
    (a != b).then_some(WorldStateDiff2d::JointField {
        id,
        field,
        a_bits: a,
        b_bits: b,
    })
}

#[inline]
fn check_bits_contact<Pos>(
    shapes: [ShapeId; 2],
    field: &'static str,
    a: u64,
    b: u64,
) -> Option<WorldStateDiff2d<Pos>> {
    (a != b).then_some(WorldStateDiff2d::ContactField {
        shapes,
        field,
        a_bits: a,
        b_bits: b,
    })
}

/// Compare two [`World2dCore`] instances (`World2d` or `World2dF64`) read-only without heap
/// allocation and return the first exact bit-level divergence, or `None` if all compared
/// simulation state matches bit-for-bit.
pub fn diff_world_state_2d<Pos: WorldPos2>(
    a: &World2dCore<Pos>,
    b: &World2dCore<Pos>,
) -> Option<WorldStateDiff2d<Pos>> {
    if Pos::DOUBLE {
        if a.step_index != b.step_index {
            return Some(WorldStateDiff2d::StepIndex {
                a: a.step_index,
                b: b.step_index,
            });
        }
        let oa = a.local_origin();
        let ob = b.local_origin();
        if let Some(d) = check_bits_global("origin.x", f64_bits(oa.x), f64_bits(ob.x))
            .or_else(|| check_bits_global("origin.y", f64_bits(oa.y), f64_bits(ob.y)))
        {
            return Some(d);
        }
    }
    diff_world_2d_core(a, b).or_else(|| {
        diff_hash(
            "ExactInternal",
            a.state_digest(DigestMode::ExactInternal),
            b.state_digest(DigestMode::ExactInternal),
        )
    })
}

/// Compare two [`World2dF64`] instances read-only without heap allocation, including their
/// floating origins and double-precision authoritative body positions.
#[cfg(feature = "f64-world")]
pub fn diff_world_state_2d_f64(a: &World2dF64, b: &World2dF64) -> Option<WorldStateDiff2d<DVec2>> {
    diff_world_state_2d(a, b)
}

// Report the first divergent digest byte, even if the common prefix is long.
fn diff_hash<Pos>(
    field: &'static str,
    a: Result<[u8; 32], PhysicsError>,
    b: Result<[u8; 32], PhysicsError>,
) -> Option<WorldStateDiff2d<Pos>> {
    match (a, b) {
        (Ok(a), Ok(b)) => a
            .into_iter()
            .zip(b)
            .find_map(|(a, b)| check_bits_global(field, a.into(), b.into())),
        (Err(_), Err(_)) => Some(WorldStateDiff2d::DigestUnavailable),
        (a, b) => check_bits_global(field, a.is_ok().into(), b.is_ok().into()),
    }
}

fn diff_config<Pos>(a: &SolverConfig, b: &SolverConfig) -> Option<WorldStateDiff2d<Pos>> {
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
        enable_dynamic_ccd,
        enable_kinematic_containment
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

// Compare in declaration order and stop before evaluating later fields.
macro_rules! first_diff {
    ($check:ident, $id:expr; $($name:literal => $left:expr, $right:expr),+ $(,)?) => {{
        'fields: {
            $(if let Some(diff) = $check($id, $name, $left, $right) {
                break 'fields Some(diff);
            })+
            None
        }
    }};
}

fn diff_world_2d_core<Pos: WorldPos2>(
    a: &World2dCore<Pos>,
    b: &World2dCore<Pos>,
) -> Option<WorldStateDiff2d<Pos>> {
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
        if let Some(d) = first_diff!(check_bits_body, id;
            "body_type" => sa.body_type() as u64, sb.body_type() as u64,
            "flags" => u64::from(sa.flags()), u64::from(sb.flags()),
            "locked_axes" => u64::from(sa.locked_axes().0), u64::from(sb.locked_axes().0),
            "pending_wake" => u64::from(ba.motion_flags_v1() >> 1), u64::from(bb.motion_flags_v1() >> 1),
            "extra_substeps" => u64::from(ba.extra_substeps), u64::from(bb.extra_substeps),
            "extra_solver_iterations" => u64::from(ba.extra_solver_iterations), u64::from(bb.extra_solver_iterations),
            "awake" => u64::from(ba.awake), u64::from(bb.awake),
            "disabled" => u64::from(ba.disabled), u64::from(bb.disabled),
            "quarantined" => u64::from(ba.quarantined), u64::from(bb.quarantined),
        ) {
            return Some(d);
        }
        let pa = Pos::center(ba.transform.p, || a.bodies.position(i));
        let pb = Pos::center(bb.transform.p, || b.bodies.position(i));
        let bits = |v: f64| {
            if Pos::DOUBLE {
                f64_bits(v)
            } else {
                f32_bits(v as f32)
            }
        };
        let (x, y) = (pa.to_dvec2(), pb.to_dvec2());
        for (field, a_bits, b_bits) in [
            ("position.x", bits(x.x), bits(y.x)),
            ("position.y", bits(x.y), bits(y.y)),
        ] {
            if a_bits != b_bits {
                return Some(WorldStateDiff2d::BodyPosition {
                    id,
                    field,
                    a: pa,
                    b: pb,
                    a_bits,
                    b_bits,
                });
            }
        }
        if Pos::DOUBLE {
            let prev_a = a.bodies.previous(i);
            let prev_b = b.bodies.previous(i);
            let [ea, pa_err] = a.bodies.history(i).errors();
            let [eb, pb_err] = b.bodies.history(i).errors();
            if let Some(d) = first_diff!(check_bits_body, id;
                "prev_world_position.x" => f64_bits(prev_a.x), f64_bits(prev_b.x),
                "prev_world_position.y" => f64_bits(prev_a.y), f64_bits(prev_b.y),
                "position_error.x" => f64_bits(ea.x),f64_bits(eb.x),
                "position_error.y" => f64_bits(ea.y),f64_bits(eb.y),
                "prev_position_error.x" => f64_bits(pa_err.x),f64_bits(pb_err.x),
                "prev_position_error.y" => f64_bits(pa_err.y),f64_bits(pb_err.y),
            ) {
                return Some(d);
            }
        }
        if let Some(d) = first_diff!(check_bits_body, id;
            "local_position.x" => f32_bits(ba.transform.p.x), f32_bits(bb.transform.p.x),
            "local_position.y" => f32_bits(ba.transform.p.y), f32_bits(bb.transform.p.y),
            "rotation.cos" => f32_bits(ba.transform.q.cos), f32_bits(bb.transform.q.cos),
            "rotation.sin" => f32_bits(ba.transform.q.sin), f32_bits(bb.transform.q.sin),
            "linear_velocity.x" => f32_bits(ba.lin_vel.x), f32_bits(bb.lin_vel.x),
            "linear_velocity.y" => f32_bits(ba.lin_vel.y), f32_bits(bb.lin_vel.y),
            "angular_velocity" => f32_bits(ba.ang_vel), f32_bits(bb.ang_vel),
            "sleep_time" => f32_bits(ba.sleep_time), f32_bits(bb.sleep_time),
        )
        .or_else(|| {
            ["sleep_drift.com", "sleep_drift.axis"]
                .into_iter()
                .enumerate()
                .find_map(|(i, name)| {
                    let bits = |v: Vec2| f32_bits(v.x) | (f32_bits(v.y) << 32);
                    check_bits_body(id, name, bits(ba.sleep_drift[i]), bits(bb.sleep_drift[i]))
                })
        })
        .or_else(|| first_diff!(check_bits_body, id;
            "island_root" => u64::from(ba.island_root), u64::from(bb.island_root),
            "linear_velocity_limit" => f32_bits(ba.velocity_limits.0), f32_bits(bb.velocity_limits.0),
            "angular_velocity_limit" => f32_bits(ba.velocity_limits.1), f32_bits(bb.velocity_limits.1),
            "mass" => f32_bits(ba.mass), f32_bits(bb.mass),
            "inv_mass" => f32_bits(ba.inv_mass), f32_bits(bb.inv_mass),
            "inertia" => f32_bits(ba.inertia), f32_bits(bb.inertia),
            "inv_inertia" => f32_bits(ba.inv_inertia), f32_bits(bb.inv_inertia),
            "local_center.x" => f32_bits(ba.local_center.x), f32_bits(bb.local_center.x),
            "local_center.y" => f32_bits(ba.local_center.y), f32_bits(bb.local_center.y),
            "linear_damping" => f32_bits(ba.linear_damping), f32_bits(bb.linear_damping),
            "angular_damping" => f32_bits(ba.angular_damping), f32_bits(bb.angular_damping),
            "gravity_scale" => f32_bits(ba.gravity_scale), f32_bits(bb.gravity_scale),
            "user_data" => a.body_user_data.get(i).copied().unwrap_or_default(), b.body_user_data.get(i).copied().unwrap_or_default(),
        )) {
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
    let mut live_ordinal = 0usize;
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
            .get(live_ordinal)
            .copied()
            .unwrap_or(live_ordinal as u32 + 1);
        let rank_b = ranks_b
            .get(live_ordinal)
            .copied()
            .unwrap_or(live_ordinal as u32 + 1);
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
        if let Some(d) = diff_joint_record_2d(ida, ja, jb) {
            return Some(d);
        }
    }

    // Contacts (active + sleeping in canonical ContactKey2d order)
    let count_contacts = |w: &World2dCore<Pos>| {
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
    for (index, (ca, cb)) in canonical_contacts(a).zip(canonical_contacts(b)).enumerate() {
        let pair_a = [ca.shape_a, ca.shape_b];
        let pair_b = [cb.shape_a, cb.shape_b];
        if pair_a != pair_b {
            return Some(WorldStateDiff2d::ContactPair {
                index,
                a: pair_a,
                b: pair_b,
            });
        }
        if let Some(d) = diff_contact_record_2d(pair_a, ca, cb) {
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
        let custom = |world: &World2dCore<Pos>| {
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
    let group = |world: &World2dCore<Pos>, encode: fn(&World2dCore<Pos>, &mut CanonicalHasher)| {
        let mut h = CanonicalHasher::new("baryx.diff.group");
        encode(world, &mut h);
        Ok(h.finalize())
    };
    for (field, encode) in [
        (
            "id_pools",
            World2dCore::<Pos>::hash_pool_state as fn(&World2dCore<Pos>, &mut CanonicalHasher),
        ),
        ("queued_edits", World2dCore::<Pos>::hash_queued_edits),
        ("latches_and_passages", World2dCore::<Pos>::hash_policies),
        ("compounds", |w, h| w.compounds.hash(h)),
        ("islands", World2dCore::<Pos>::hash_island_state),
        ("pending_ends", World2dCore::<Pos>::hash_pending_ends),
    ] {
        if let Some(d) = diff_hash(field, group(a, encode), group(b, encode)) {
            return Some(d);
        }
    }
    None
}

// Both streams are sorted by contact key at migration boundaries.
fn canonical_contacts<P: WorldPos2>(w: &World2dCore<P>) -> impl Iterator<Item = &ContactRecord2d> {
    let mut active = w.contacts.iter().filter(|c| !c.retired).peekable();
    let mut sleeping = w.sleeping_contacts.iter().filter(|c| !c.retired).peekable();
    core::iter::from_fn(move || match (active.peek(), sleeping.peek()) {
        (Some(a), Some(b)) if b.key < a.key => sleeping.next(),
        (Some(_), _) => active.next(),
        _ => sleeping.next(),
    })
}

fn diff_shape_record_2d<Pos>(
    id: ShapeId,
    a: &ShapeRecord2d,
    b: &ShapeRecord2d,
    rank_a: u32,
    rank_b: u32,
) -> Option<WorldStateDiff2d<Pos>> {
    if let Some(d) = first_diff!(check_bits_shape, id;
        "one_way" => a.one_way.is_some().into(), b.one_way.is_some().into(),
        "attached_at" => rank_a.into(), rank_b.into(),
        "next_body_shape" => a.next_body_shape.into(), b.next_body_shape.into(),
    ) {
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
    first_diff!(check_bits_shape, id;
        "body_id" => a.body_id.raw(), b.body_id.raw(),
        "local_transform.p.x" => f32_bits(a.local_transform.p.x), f32_bits(b.local_transform.p.x),
        "local_transform.p.y" => f32_bits(a.local_transform.p.y), f32_bits(b.local_transform.p.y),
        "local_transform.q.cos" => f32_bits(a.local_transform.q.cos), f32_bits(b.local_transform.q.cos),
        "local_transform.q.sin" => f32_bits(a.local_transform.q.sin), f32_bits(b.local_transform.q.sin),
        "density" => f32_bits(a.density), f32_bits(b.density),
        "friction" => f32_bits(a.friction), f32_bits(b.friction),
        "restitution" => f32_bits(a.restitution), f32_bits(b.restitution),
        "rolling_resistance" => f32_bits(a.rolling_resistance), f32_bits(b.rolling_resistance),
        "tangent_speed" => f32_bits(a.tangent_speed), f32_bits(b.tangent_speed),
        "filter.memberships" => u64::from(a.filter.memberships), u64::from(b.filter.memberships),
        "filter.filters" => u64::from(a.filter.filters), u64::from(b.filter.filters),
        "is_sensor" => u64::from(a.is_sensor), u64::from(b.is_sensor),
        "enable_hit_events" => u64::from(a.enable_hit_events), u64::from(b.enable_hit_events),
        "enable_contact_hooks" => u64::from(a.enable_contact_hooks), u64::from(b.enable_contact_hooks),
        "material" => u64::from(a.material), u64::from(b.material),
        "friction_combine_rule" => a.friction_combine_rule as u64, b.friction_combine_rule as u64,
        "restitution_combine_rule" => a.restitution_combine_rule as u64, b.restitution_combine_rule as u64,
        "user_data" => a.user_data, b.user_data,
    )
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

fn diff_shape_geometry_2d<Pos>(
    id: ShapeId,
    a: &Shape2d,
    b: &Shape2d,
) -> Option<WorldStateDiff2d<Pos>> {
    if let Some(d) = check_bits_shape(id, "shape.kind", shape_tag_2d(a), shape_tag_2d(b)) {
        return Some(d);
    }
    match (a, b) {
        (Shape2d::Circle(x), Shape2d::Circle(y)) => first_diff!(check_bits_shape, id;
            "circle.center.x" => f32_bits(x.center.x), f32_bits(y.center.x),
            "circle.center.y" => f32_bits(x.center.y), f32_bits(y.center.y),
            "circle.radius" => f32_bits(x.radius), f32_bits(y.radius),
        ),
        (Shape2d::Box(x), Shape2d::Box(y)) => first_diff!(check_bits_shape, id;
            "box.half_extents.x" => f32_bits(x.half_extents.x), f32_bits(y.half_extents.x),
            "box.half_extents.y" => f32_bits(x.half_extents.y), f32_bits(y.half_extents.y),
        ),
        (Shape2d::Capsule(x), Shape2d::Capsule(y)) => {
            first_diff!(check_bits_shape, id;
                "capsule.a.x" => f32_bits(x.a.x), f32_bits(y.a.x),
                "capsule.a.y" => f32_bits(x.a.y), f32_bits(y.a.y),
                "capsule.b.x" => f32_bits(x.b.x), f32_bits(y.b.x),
                "capsule.b.y" => f32_bits(x.b.y), f32_bits(y.b.y),
                "capsule.radius" => f32_bits(x.radius), f32_bits(y.radius),
            )
        }
        (Shape2d::Segment(x), Shape2d::Segment(y)) => {
            first_diff!(check_bits_shape, id;
                "segment.a.x" => f32_bits(x.a.x), f32_bits(y.a.x),
                "segment.a.y" => f32_bits(x.a.y), f32_bits(y.a.y),
                "segment.b.x" => f32_bits(x.b.x), f32_bits(y.b.x),
                "segment.b.y" => f32_bits(x.b.y), f32_bits(y.b.y),
            )
        }
        (Shape2d::ChainSegment(x), Shape2d::ChainSegment(y)) => {
            first_diff!(check_bits_shape, id;
                "chain.a.x" => f32_bits(x.a.x), f32_bits(y.a.x),
                "chain.a.y" => f32_bits(x.a.y), f32_bits(y.a.y),
                "chain.b.x" => f32_bits(x.b.x), f32_bits(y.b.x),
                "chain.b.y" => f32_bits(x.b.y), f32_bits(y.b.y),
                "chain.ghost1.x" => f32_bits(x.ghost1.x), f32_bits(y.ghost1.x),
                "chain.ghost1.y" => f32_bits(x.ghost1.y), f32_bits(y.ghost1.y),
                "chain.ghost2.x" => f32_bits(x.ghost2.x), f32_bits(y.ghost2.x),
                "chain.ghost2.y" => f32_bits(x.ghost2.y), f32_bits(y.ghost2.y),
            )
        }
        (Shape2d::Polygon(x), Shape2d::Polygon(y)) => {
            if let Some(d) = first_diff!(check_bits_shape, id;
                "polygon.count" => u64::from(x.count), u64::from(y.count),
                "polygon.radius" => f32_bits(x.radius), f32_bits(y.radius),
            ) {
                return Some(d);
            }
            for (vx, vy) in x.vertices().iter().zip(y.vertices()) {
                if let Some(d) = first_diff!(check_bits_shape, id;
                    "polygon.vertex.x" => f32_bits(vx.x), f32_bits(vy.x),
                    "polygon.vertex.y" => f32_bits(vx.y), f32_bits(vy.y),
                ) {
                    return Some(d);
                }
            }
            None
        }
        (Shape2d::Scaled(x), Shape2d::Scaled(y)) => first_diff!(check_bits_shape, id;
            "scaled.scale.x" => f32_bits(x.scale().x), f32_bits(y.scale().x),
            "scaled.scale.y" => f32_bits(x.scale().y), f32_bits(y.scale().y),
        )
        .or_else(|| diff_shape_geometry_2d(id, x.shape(), y.shape())),
        _ => None,
    }
}

mod joints;
use joints::diff_joint_record_2d;
fn diff_contact_record_2d<Pos>(
    shapes: [ShapeId; 2],
    a: &ContactRecord2d,
    b: &ContactRecord2d,
) -> Option<WorldStateDiff2d<Pos>> {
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
        ("last_h", a.last_h, b.last_h),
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
    if let Some(d) = first_diff!(check_bits_contact, shapes;
        "touching" => u64::from(a.touching), u64::from(b.touching),
        "is_sensor" => u64::from(a.is_sensor), u64::from(b.is_sensor),
        "point_count" => u64::from(a.manifold.point_count), u64::from(b.manifold.point_count),
        "normal.x" => f32_bits(a.manifold.normal.x), f32_bits(b.manifold.normal.x),
        "normal.y" => f32_bits(a.manifold.normal.y), f32_bits(b.manifold.normal.y),
        "rolling_impulse" => f32_bits(a.manifold.rolling_impulse), f32_bits(b.manifold.rolling_impulse),
    ) {
        return Some(d);
    }
    for (pa, pb) in a.manifold.points().iter().zip(b.manifold.points()) {
        if let Some(d) = first_diff!(check_bits_contact, shapes;
            "point.x" => f32_bits(pa.point.x), f32_bits(pb.point.x),
            "point.y" => f32_bits(pa.point.y), f32_bits(pb.point.y),
            "point.feature_id" => u64::from(pa.feature_id.0), u64::from(pb.feature_id.0),
            "point.local_anchor_a.x" => f32_bits(pa.local_anchor_a.x), f32_bits(pb.local_anchor_a.x),
            "point.local_anchor_a.y" => f32_bits(pa.local_anchor_a.y), f32_bits(pb.local_anchor_a.y),
            "point.local_anchor_b.x" => f32_bits(pa.local_anchor_b.x), f32_bits(pb.local_anchor_b.x),
            "point.local_anchor_b.y" => f32_bits(pa.local_anchor_b.y), f32_bits(pb.local_anchor_b.y),
            "point.separation" => f32_bits(pa.separation), f32_bits(pb.separation),
            "point.normal_impulse" => f32_bits(pa.normal_impulse), f32_bits(pb.normal_impulse),
            "point.tangent_impulse" => f32_bits(pa.tangent_impulse), f32_bits(pb.tangent_impulse),
        ) {
            return Some(d);
        }
    }
    None
}

#[cfg(test)]
#[path = "diff_tests.rs"]
mod tests;
