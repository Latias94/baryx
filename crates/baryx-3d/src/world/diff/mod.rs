//! Offline read-only bit-level state comparison for deterministic 3D desync diagnosis.

use super::*;

#[cfg(feature = "articulation")]
mod articulations;
mod contacts;
mod joints;
mod shapes;

#[cfg(feature = "articulation")]
use articulations::diff_articulations_3d;
use contacts::diff_contact_pair_3d;
use joints::diff_link_3d;
use shapes::diff_shape_slot_3d;
/// First exact bit-level divergence detected between two 3D worlds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WorldStateDiff3d<P: WorldPos3 = Vec3> {
    /// Both exact digests failed, so equality could not be established.
    DigestUnavailable,
    /// One-way surfaces, pending requests or persistent latches differ.
    Passage,
    /// Simulation step indices differ.
    StepIndex {
        /// Step index in world A.
        a: u64,
        /// Step index in world B.
        b: u64,
    },
    /// World-level scalar or gravity field differs.
    GlobalField {
        /// Field identifier (e.g. `"gravity.y"`).
        field: &'static str,
        /// Exact bit representation in world A.
        a_bits: u64,
        /// Exact bit representation in world B.
        b_bits: u64,
    },
    /// First differing registered sub-shape material in key order.
    Material {
        /// Material key.
        id: MaterialId,
        /// Registered value in world A, if present.
        a: Option<PhysicsMaterial3d>,
        /// Registered value in world B, if present.
        b: Option<PhysicsMaterial3d>,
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
        /// Divergent axis (`"position.x"`, `"position.y"`, or `"position.z"`).
        field: &'static str,
        /// Full world position in world A.
        a: P,
        /// Full world position in world B.
        b: P,
        /// Exact component bit value in world A (`f32::to_bits` or `f64::to_bits`).
        a_bits: u64,
        /// Exact component bit value in world B.
        b_bits: u64,
    },
    /// A body's orientation, velocity, sleep state, mass, inertia, or flags differ bit-for-bit.
    BodyField {
        /// Divergent body handle.
        id: BodyId,
        /// Field identifier (e.g. `"rotation.w"`, `"linear_velocity.x"`, `"set_index"`).
        field: &'static str,
        /// Exact bit value in world A.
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
    /// A shape's owner, local transform, material, filter, or geometry differs.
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
    /// A joint's endpoints, frame, kind, parameters, or warm-start cache differ.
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
    /// Live articulation tree counts differ.
    #[cfg(feature = "articulation")]
    ArticulationCount {
        /// Articulation tree count in world A.
        a: usize,
        /// Articulation tree count in world B.
        b: usize,
    },
    /// Articulation tree handle at canonical index differs.
    #[cfg(feature = "articulation")]
    ArticulationHandle {
        /// Canonical tree index.
        index: usize,
        /// Tree handle in world A.
        a: ArticulationId,
        /// Tree handle in world B.
        b: ArticulationId,
    },
    /// An articulation tree's origin, sleep state, link pose, velocity, joint state, or collider differs.
    #[cfg(feature = "articulation")]
    ArticulationField {
        /// Divergent articulation tree handle.
        id: ArticulationId,
        /// Link index (or `usize::MAX` for tree-level fields).
        link: usize,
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
    /// A contact manifold's normal, anchors, impulses, or flags differ bit-for-bit.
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
    /// Ignored body-pair exclusion lists differ. Equal pairs indicate different layer masks.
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
    u64::from(canonicalize_zero_f32(v).to_bits())
}

#[inline]
fn f64_bits(v: f64) -> u64 {
    (if v == 0.0 { 0.0 } else { v }).to_bits()
}

#[inline]
fn pos_axis_bits<P: WorldPos3>(p: P) -> [u64; 3] {
    let d = p.to_dvec3();
    if ::core::mem::size_of::<P>() == ::core::mem::size_of::<Vec3>() {
        [
            f32_bits(d.x as f32),
            f32_bits(d.y as f32),
            f32_bits(d.z as f32),
        ]
    } else {
        [f64_bits(d.x), f64_bits(d.y), f64_bits(d.z)]
    }
}

#[inline]
fn check_global<P: WorldPos3>(field: &'static str, a: u64, b: u64) -> Option<WorldStateDiff3d<P>> {
    (a != b).then_some(WorldStateDiff3d::GlobalField {
        field,
        a_bits: a,
        b_bits: b,
    })
}

#[inline]
fn check_body<P: WorldPos3>(
    id: BodyId,
    field: &'static str,
    a: u64,
    b: u64,
) -> Option<WorldStateDiff3d<P>> {
    (a != b).then_some(WorldStateDiff3d::BodyField {
        id,
        field,
        a_bits: a,
        b_bits: b,
    })
}

#[inline]
fn check_shape<P: WorldPos3>(
    id: ShapeId,
    field: &'static str,
    a: u64,
    b: u64,
) -> Option<WorldStateDiff3d<P>> {
    (a != b).then_some(WorldStateDiff3d::ShapeField {
        id,
        field,
        a_bits: a,
        b_bits: b,
    })
}

#[inline]
fn check_joint<P: WorldPos3>(
    id: JointId,
    field: &'static str,
    a: u64,
    b: u64,
) -> Option<WorldStateDiff3d<P>> {
    (a != b).then_some(WorldStateDiff3d::JointField {
        id,
        field,
        a_bits: a,
        b_bits: b,
    })
}

#[inline]
fn check_contact<P: WorldPos3>(
    shapes: [ShapeId; 2],
    field: &'static str,
    a: u64,
    b: u64,
) -> Option<WorldStateDiff3d<P>> {
    (a != b).then_some(WorldStateDiff3d::ContactField {
        shapes,
        field,
        a_bits: a,
        b_bits: b,
    })
}

#[cfg(feature = "articulation")]
#[inline]
fn check_art<P: WorldPos3>(
    id: ArticulationId,
    link: usize,
    field: &'static str,
    a: u64,
    b: u64,
) -> Option<WorldStateDiff3d<P>> {
    (a != b).then_some(WorldStateDiff3d::ArticulationField {
        id,
        link,
        field,
        a_bits: a,
        b_bits: b,
    })
}

/// Compare two [`World3dCore`] instances read-only without heap allocation and return the first
/// exact bit-level divergence. A failed digest yields a diagnostic even if both
/// worlds reject hashing. Only a confirmed match returns None.
pub fn diff_world_state_3d<P: WorldPos3>(
    a: &World3dCore<P>,
    b: &World3dCore<P>,
) -> Option<WorldStateDiff3d<P>> {
    if a.s.tick != b.s.tick {
        return Some(WorldStateDiff3d::StepIndex {
            a: a.s.tick,
            b: b.s.tick,
        });
    }
    // Compare simulation options only. Execution backend and tracing are observational.
    macro_rules! compare_config {
        ($bits:expr, $($name:ident),+) => {
            $(
                if let Some(d) = check_global(
                    concat!("config.", stringify!($name)),
                    ($bits)(a.s.config.$name),
                    ($bits)(b.s.config.$name),
                ) {
                    return Some(d);
                }
            )+
        };
    }
    compare_config!(
        u64::from,
        substeps,
        extra_substeps,
        extra_solver_iterations,
        enable_warm_starting,
        enable_sleeping,
        enable_dynamic_ccd,
        enable_restitution_propagation,
        restitution_iterations
    );
    compare_config!(|v: usize| v as u64, min_parallel_color_constraints);
    compare_config!(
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
    for index in 0..a.s.materials.len().max(b.s.materials.len()) {
        let left = a.s.materials.get(index);
        let right = b.s.materials.get(index);
        if left != right {
            let id = left.into_iter().chain(right).map(|entry| entry.0).min()?;
            return Some(WorldStateDiff3d::Material {
                id: MaterialId(id),
                a: a.material(id),
                b: b.material(id),
            });
        }
    }
    if let Some(d) = check_global(
        "gravity.x",
        f32_bits(a.s.gravity.x),
        f32_bits(b.s.gravity.x),
    )
    .or_else(|| {
        check_global(
            "gravity.y",
            f32_bits(a.s.gravity.y),
            f32_bits(b.s.gravity.y),
        )
    })
    .or_else(|| {
        check_global(
            "gravity.z",
            f32_bits(a.s.gravity.z),
            f32_bits(b.s.gravity.z),
        )
    }) {
        return Some(d);
    }

    // Bodies
    if a.body_count() != b.body_count() {
        return Some(WorldStateDiff3d::BodyCount {
            a: a.body_count(),
            b: b.body_count(),
        });
    }
    let body_hwm =
        a.s.ids
            .body
            .high_water_mark()
            .max(b.s.ids.body.high_water_mark());
    for i in 0..body_hwm {
        let sa = a.s.slots.get(i).copied().filter(|s| s.is_alive());
        let sb = b.s.slots.get(i).copied().filter(|s| s.is_alive());
        let ida = sa.map_or(BodyId::NULL, |s| a.s.sim(s).id);
        let idb = sb.map_or(BodyId::NULL, |s| b.s.sim(s).id);
        if ida != idb {
            return Some(WorldStateDiff3d::BodyHandle {
                slot: i as u32,
                a: ida,
                b: idb,
            });
        }
        let (Some(sa), Some(sb)) = (sa, sb) else {
            continue;
        };
        let ba = a.s.sim(sa);
        let bb = b.s.sim(sb);
        let va = a.s.state(sa);
        let vb = b.s.state(sb);
        let id = ida;
        for (field, x, y) in [
            ("steps", u64::from(ba.steps), u64::from(bb.steps)),
            ("iters", u64::from(ba.iters), u64::from(bb.iters)),
        ] {
            if let Some(d) = check_body(id, field, x, y) {
                return Some(d);
            }
        }
        for (field, x, y) in [
            ("force.x", f32_bits(ba.force.x), f32_bits(bb.force.x)),
            ("force.y", f32_bits(ba.force.y), f32_bits(bb.force.y)),
            ("force.z", f32_bits(ba.force.z), f32_bits(bb.force.z)),
            ("torque.x", f32_bits(ba.torque.x), f32_bits(bb.torque.x)),
            ("torque.y", f32_bits(ba.torque.y), f32_bits(bb.torque.y)),
            ("torque.z", f32_bits(ba.torque.z), f32_bits(bb.torque.z)),
        ] {
            if let Some(d) = check_body(id, field, x, y) {
                return Some(d);
            }
        }
        if let Some(d) = check_body(
            id,
            "target",
            ba.target.is_some().into(),
            bb.target.is_some().into(),
        ) {
            return Some(d);
        }
        if let (Some((p, q)), Some((t, r))) = (ba.target, bb.target) {
            let (p, t) = (p.to_dvec3(), t.to_dvec3());
            for (field, x, y) in [
                ("target.p.x", f64_bits(p.x), f64_bits(t.x)),
                ("target.p.y", f64_bits(p.y), f64_bits(t.y)),
                ("target.p.z", f64_bits(p.z), f64_bits(t.z)),
                ("target.q.x", f32_bits(q.x), f32_bits(r.x)),
                ("target.q.y", f32_bits(q.y), f32_bits(r.y)),
                ("target.q.z", f32_bits(q.z), f32_bits(r.z)),
                ("target.q.w", f32_bits(q.w), f32_bits(r.w)),
            ] {
                if let Some(d) = check_body(id, field, x, y) {
                    return Some(d);
                }
            }
        }
        if let Some(d) = check_body(
            id,
            "body_type",
            sa.body_type() as u64,
            sb.body_type() as u64,
        )
        .or_else(|| {
            check_body(
                id,
                "set_index",
                u64::from(sa.set_index.min(FIRST_SLEEPING_SET)),
                u64::from(sb.set_index.min(FIRST_SLEEPING_SET)),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "flags",
                u64::from(sa.type_and_flags),
                u64::from(sb.type_and_flags),
            )
        }) {
            return Some(d);
        }
        let pa_bits = pos_axis_bits(ba.position);
        let pb_bits = pos_axis_bits(bb.position);
        for (axis, name) in [(0, "position.x"), (1, "position.y"), (2, "position.z")] {
            if pa_bits[axis] != pb_bits[axis] {
                return Some(WorldStateDiff3d::BodyPosition {
                    id,
                    field: name,
                    a: ba.position,
                    b: bb.position,
                    a_bits: pa_bits[axis],
                    b_bits: pb_bits[axis],
                });
            }
        }
        if let Some(d) = check_body(
            id,
            "rotation.x",
            f32_bits(ba.rotation.x),
            f32_bits(bb.rotation.x),
        )
        .or_else(|| {
            check_body(
                id,
                "rotation.y",
                f32_bits(ba.rotation.y),
                f32_bits(bb.rotation.y),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "rotation.z",
                f32_bits(ba.rotation.z),
                f32_bits(bb.rotation.z),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "rotation.w",
                f32_bits(ba.rotation.w),
                f32_bits(bb.rotation.w),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "linear_velocity.x",
                f32_bits(va.lin_vel.x),
                f32_bits(vb.lin_vel.x),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "linear_velocity.y",
                f32_bits(va.lin_vel.y),
                f32_bits(vb.lin_vel.y),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "linear_velocity.z",
                f32_bits(va.lin_vel.z),
                f32_bits(vb.lin_vel.z),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "angular_velocity.x",
                f32_bits(va.ang_vel.x),
                f32_bits(vb.ang_vel.x),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "angular_velocity.y",
                f32_bits(va.ang_vel.y),
                f32_bits(vb.ang_vel.y),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "angular_velocity.z",
                f32_bits(va.ang_vel.z),
                f32_bits(vb.ang_vel.z),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "max_linear_velocity",
                f32_bits(ba.motion.linear),
                f32_bits(bb.motion.linear),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "max_angular_velocity",
                f32_bits(ba.motion.angular),
                f32_bits(bb.motion.angular),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "apply_gyroscopic_force",
                ba.motion.gyro.into(),
                bb.motion.gyro.into(),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "enhanced_internal_edge_removal",
                ba.motion.enhanced_edges.into(),
                bb.motion.enhanced_edges.into(),
            )
        })
        .or_else(|| check_body(id, "sleep_time", f32_bits(ba.sleep), f32_bits(bb.sleep)))
        .or_else(|| {
            for (point, name) in ["sleep_drift.com", "sleep_drift.x", "sleep_drift.y"]
                .into_iter()
                .enumerate()
            {
                let a = ba.sleep_drift[point];
                let b = bb.sleep_drift[point];
                for (x, y) in [(a.x, b.x), (a.y, b.y), (a.z, b.z)] {
                    if let Some(diff) = check_body(id, name, f32_bits(x), f32_bits(y)) {
                        return Some(diff);
                    }
                }
            }
            None
        })
        .or_else(|| check_body(id, "inv_mass", f32_bits(ba.inv_mass), f32_bits(bb.inv_mass)))
        .or_else(|| check_body(id, "center.x", f32_bits(ba.center.x), f32_bits(bb.center.x)))
        .or_else(|| check_body(id, "center.y", f32_bits(ba.center.y), f32_bits(bb.center.y)))
        .or_else(|| check_body(id, "center.z", f32_bits(ba.center.z), f32_bits(bb.center.z)))
        .or_else(|| {
            check_body(
                id,
                "inertia.xx",
                f32_bits(ba.inertia.xx),
                f32_bits(bb.inertia.xx),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "inertia.yy",
                f32_bits(ba.inertia.yy),
                f32_bits(bb.inertia.yy),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "inertia.zz",
                f32_bits(ba.inertia.zz),
                f32_bits(bb.inertia.zz),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "inertia.xy",
                f32_bits(ba.inertia.xy),
                f32_bits(bb.inertia.xy),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "inertia.xz",
                f32_bits(ba.inertia.xz),
                f32_bits(bb.inertia.xz),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "inertia.yz",
                f32_bits(ba.inertia.yz),
                f32_bits(bb.inertia.yz),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "linear_damping",
                f32_bits(ba.linear_damping),
                f32_bits(bb.linear_damping),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "angular_damping",
                f32_bits(ba.angular_damping),
                f32_bits(bb.angular_damping),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "gravity_scale",
                f32_bits(ba.gravity_scale),
                f32_bits(bb.gravity_scale),
            )
        })
        .or_else(|| {
            check_body(
                id,
                "user_data",
                a.s.users.get(i).copied().unwrap_or_default(),
                b.s.users.get(i).copied().unwrap_or_default(),
            )
        }) {
            return Some(d);
        }
    }

    // Shapes
    let shape_count_a = a.s.ids.shape.live_count();
    let shape_count_b = b.s.ids.shape.live_count();
    if shape_count_a != shape_count_b {
        return Some(WorldStateDiff3d::ShapeCount {
            a: shape_count_a,
            b: shape_count_b,
        });
    }
    let shape_hwm =
        a.s.ids
            .shape
            .high_water_mark()
            .max(b.s.ids.shape.high_water_mark());
    let ranks_a = a.s.shape_rank_reader();
    let ranks_b = b.s.shape_rank_reader();
    let mut live = 0;
    for i in 0..shape_hwm {
        let sa = a.s.shapes.get(i).filter(|s| !s.id.is_null());
        let sb = b.s.shapes.get(i).filter(|s| !s.id.is_null());
        let ida = sa.map_or(ShapeId::NULL, |s| s.id);
        let idb = sb.map_or(ShapeId::NULL, |s| s.id);
        if ida != idb {
            return Some(WorldStateDiff3d::ShapeHandle {
                slot: i as u32,
                a: ida,
                b: idb,
            });
        }
        let (Some(sa), Some(sb)) = (sa, sb) else {
            continue;
        };
        if let Some(d) = check_shape(
            ida,
            "attached_at",
            ranks_a(i, live).into(),
            ranks_b(i, live).into(),
        ) {
            return Some(d);
        }
        live += 1;
        if let Some(d) = diff_shape_slot_3d(ida, sa, sb) {
            return Some(d);
        }
    }

    if let Some(d) = check_global(
        "compounds.len",
        a.s.ids.compounds.0.len() as u64,
        b.s.ids.compounds.0.len() as u64,
    ) {
        return Some(d);
    }
    for (x, y) in a.s.ids.compounds.0.iter().zip(&b.s.ids.compounds.0) {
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
            if let Some(d) = check_global(field, l, r) {
                return Some(d);
            }
        }
        for (i, (l, r)) in x.shapes.iter().zip(&y.shapes).enumerate() {
            if let Some(d) = check_global(
                "compound.generation",
                x.ids.generations()[i] as u64,
                y.ids.generations()[i] as u64,
            )
            .or_else(|| {
                check_global(
                    "compound.shape",
                    l.map_or(0, |s| s.raw()),
                    r.map_or(0, |s| s.raw()),
                )
            }) {
                return Some(d);
            }
        }
    }

    // Joints (awake + sleeping, indexed canonically by slot)
    let joint_count = |w: &World3dCore<P>| {
        w.s.links.len()
            + w.s
                .sets
                .sleeping_directory()
                .iter()
                .flatten()
                .map(|s| s.joints.len())
                .sum::<usize>()
    };
    let jc_a = joint_count(a);
    let jc_b = joint_count(b);
    if jc_a != jc_b {
        return Some(WorldStateDiff3d::JointCount { a: jc_a, b: jc_b });
    }
    let joint_hwm =
        a.s.ids
            .joint
            .high_water_mark()
            .max(b.s.ids.joint.high_water_mark());
    for slot in 0..joint_hwm {
        let ja = find_joint_slot(a, slot as u32);
        let jb = find_joint_slot(b, slot as u32);
        let ida = ja.map_or(JointId::NULL, |j| j.id);
        let idb = jb.map_or(JointId::NULL, |j| j.id);
        if ida != idb {
            return Some(WorldStateDiff3d::JointHandle {
                slot: slot as u32,
                a: ida,
                b: idb,
            });
        }
        let (Some(ja), Some(jb)) = (ja, jb) else {
            continue;
        };
        if let Some(d) = diff_link_3d(ida, ja, jb) {
            return Some(d);
        }
    }

    // Articulations
    #[cfg(feature = "articulation")]
    if let Some(d) = diff_articulations_3d(a, b) {
        return Some(d);
    }

    // Contacts (awake + sleeping in canonical PairKey order)
    let contact_count = |w: &World3dCore<P>| {
        w.s.contacts.len()
            + w.s
                .sets
                .sleeping_directory()
                .iter()
                .flatten()
                .map(|s| s.contacts.len())
                .sum::<usize>()
    };
    let cc_a = contact_count(a);
    let cc_b = contact_count(b);
    if cc_a != cc_b {
        return Some(WorldStateDiff3d::ContactCount { a: cc_a, b: cc_b });
    }
    let mut prev_a: Option<(PairKey, u64, u64)> = None;
    let mut prev_b: Option<(PairKey, u64, u64)> = None;
    for index in 0..cc_a {
        let ca = next_contact_3d(a, prev_a);
        let cb = next_contact_3d(b, prev_b);
        let (Some((ca_store, pa)), Some((cb_store, pb))) = (ca, cb) else {
            break;
        };
        prev_a = Some((pa.key, pa.shapes[0].raw(), pa.shapes[1].raw()));
        prev_b = Some((pb.key, pb.shapes[0].raw(), pb.shapes[1].raw()));
        if pa.shapes != pb.shapes {
            return Some(WorldStateDiff3d::ContactPair {
                index,
                a: pa.shapes,
                b: pb.shapes,
            });
        }
        if let Some(d) = diff_contact_pair_3d(
            pa.shapes,
            ca_store,
            pa,
            cb_store,
            pb,
            [a, b].map(|w| w.s.sensors.decoded_output_tick == Some(w.s.tick)),
        ) {
            return Some(d);
        }
    }

    // Ignored pairs
    let ia = a.s.ignored.entries();
    let ib = b.s.ignored.entries();
    let max_ign = ia.len().max(ib.len());
    for index in 0..max_ign {
        let pa = ia.get(index).copied();
        let pb = ib.get(index).copied();
        if pa != pb || a.s.ignored.masks().get(index) != b.s.ignored.masks().get(index) {
            return Some(WorldStateDiff3d::IgnoredPair {
                index,
                a: pa,
                b: pb,
            });
        }
    }

    let (sa, sb) = (&a.s.sensors.prev, &b.s.sensors.prev);
    if let Some(d) = check_global("sensors.prev.len", sa.len() as u64, sb.len() as u64) {
        return Some(d);
    }
    for (x, y) in sa.iter().zip(sb) {
        for (field, l, r) in [
            (
                "sensors.prev.sensor_shape",
                x.sensor_shape.raw(),
                y.sensor_shape.raw(),
            ),
            (
                "sensors.prev.visitor_shape",
                x.visitor_shape.raw(),
                y.visitor_shape.raw(),
            ),
            (
                "sensors.prev.sensor_body",
                x.sensor_body.raw(),
                y.sensor_body.raw(),
            ),
            (
                "sensors.prev.visitor_body",
                x.visitor_body.raw(),
                y.visitor_body.raw(),
            ),
            ("sensors.prev.entered", x.entered.into(), y.entered.into()),
        ] {
            if let Some(d) = check_global(field, l, r) {
                return Some(d);
            }
        }
    }
    if a.s.passage != b.s.passage {
        return Some(WorldStateDiff3d::Passage);
    }
    // Opaque constraints and remaining internal queues have no field-level
    // inspector. Report the first differing digest word if both hashes exist.
    let digest = |world: &World3dCore<P>| {
        world.state_digest_at(
            DigestMode::ExactInternal,
            world.s.tick,
            &world.s.pending_moves,
            &[], // Canonical ranks were compared field by field above.
        )
    };
    let left = digest(a);
    let right = digest(b);
    if left.is_err() && right.is_err() {
        return Some(WorldStateDiff3d::DigestUnavailable);
    }
    let (Ok(left), Ok(right)) = (&left, &right) else {
        return check_global("ExactInternal", left.is_ok().into(), right.is_ok().into());
    };
    let fields = [
        "exact_internal[0]",
        "exact_internal[1]",
        "exact_internal[2]",
        "exact_internal[3]",
    ];
    for ((x, y), field) in left
        .as_chunks::<8>()
        .0
        .iter()
        .zip(right.as_chunks::<8>().0)
        .zip(fields)
    {
        if x != y {
            return check_global(field, u64::from_le_bytes(*x), u64::from_le_bytes(*y));
        }
    }
    None
}

fn find_joint_slot<P: WorldPos3>(w: &World3dCore<P>, slot: u32) -> Option<&Link> {
    w.s.links
        .iter()
        .chain(
            w.s.sets
                .sleeping_directory()
                .iter()
                .flatten()
                .flat_map(|s| &s.joints),
        )
        .find(|j| j.id.index == slot)
}

fn next_contact_3d<P: WorldPos3>(
    w: &World3dCore<P>,
    after: Option<(PairKey, u64, u64)>,
) -> Option<(&Contacts, &Pair)> {
    let key_of = |p: &Pair| (p.key, p.shapes[0].raw(), p.shapes[1].raw());
    ::core::iter::once(&w.s.contacts)
        .chain(
            w.s.sets
                .sleeping_directory()
                .iter()
                .flatten()
                .map(|s| &s.contacts),
        )
        .flat_map(|c| c.live_pairs().map(move |p| (c, p)))
        .filter(|(_, p)| after.is_none_or(|prev| key_of(p) > prev))
        .min_by_key(|(_, p)| key_of(p))
}

#[cfg(test)]
mod regression {
    use super::*;
    fn scene() -> World3d {
        let mut w = World3d::new();
        for p in [Vec3::ZERO, Vec3::Y] {
            let b = w.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
            w.attach_shape(
                b,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.6).unwrap())),
            )
            .unwrap();
        }
        w.step(1. / 60.).unwrap();
        w
    }
    #[test]
    fn equal_report_and_lambda_ignore_transient_bounce_flag() {
        let mut a = scene();
        let mut b = scene();
        for w in [&mut a, &mut b] {
            let patch = &mut w.s.contacts.warm_mut(0)[0];
            patch.reported = patch.lambda;
        }
        b.s.contacts.warm_mut(0)[0].bounced = !a.s.contacts.warm_mut(0)[0].bounced;
        assert_eq!(diff_world_state_3d(&a, &b), None);
        b.s.config.contact_hertz += 1.;
        assert!(matches!(
            diff_world_state_3d(&a, &b),
            Some(WorldStateDiff3d::GlobalField {
                field: "config.contact_hertz",
                ..
            })
        ));
    }
    #[test]
    fn diff_names_warm_fields() {
        let a = scene();
        for i in 0..7 {
            let mut b = scene();
            let p = &mut b.s.contacts.warm_mut(0)[0];
            match i {
                0 => p.material_a += 1,
                1 => p.material_b += 1,
                2 => p.subshape_a[0] += 1,
                3 => p.subshape_b[0] += 1,
                4 => p.reported[0] += 1.,
                5 => {
                    p.bounced = true;
                    p.reported[0] = p.lambda[0] + 1.;
                }
                _ => p.last_h += 1.,
            }
            assert!(
                matches!(
                    diff_world_state_3d(&a, &b),
                    Some(WorldStateDiff3d::ContactField { .. })
                ),
                "{i}"
            );
        }
    }
    #[test]
    fn diff_names_body_shape_sensor_fields() {
        let a = scene();
        for i in 0..7 {
            let mut b = scene();
            let sim = &mut b.s.sets.awake_set.sims[0];
            match i {
                0 => sim.steps += 1,
                1 => sim.iters += 1,
                2 => sim.force = Vec3::X,
                3 => sim.torque = Vec3::Y,
                4 => sim.target = Some((Vec3::Z, Quat::IDENTITY)),
                5 => {
                    b.s.shapes
                        .get_mut(0)
                        .unwrap()
                        .desc
                        .as_mut()
                        .unwrap()
                        .material_id = 3
                }
                _ => {
                    let [x, y] = [b.s.by_index(0), b.s.by_index(1)];
                    b.s.sensors.prev.push(SensorEvent {
                        sensor_body: x.owner,
                        visitor_body: y.owner,
                        sensor_shape: x.id,
                        visitor_shape: y.id,
                        entered: true,
                    });
                }
            }
            let diff = diff_world_state_3d(&a, &b);
            assert!(
                match diff {
                    Some(WorldStateDiff3d::GlobalField { field, .. }) =>
                        field.starts_with("sensors"),
                    Some(
                        WorldStateDiff3d::BodyField { .. } | WorldStateDiff3d::ShapeField { .. },
                    ) => true,
                    _ => false,
                },
                "{i}: {diff:?}"
            );
        }
    }
    #[test]
    fn diff_names_joint_options() {
        let mut a = scene();
        let [x, y] = [a.s.by_index(0).owner, a.s.by_index(1).owner];
        a.create_joint(JointDesc3d::spherical(x, y, JointFrame3d::default()))
            .unwrap();
        for i in 0..4 {
            let mut b = scene();
            let mut d = a.s.links[0].desc;
            match i {
                0 => d.break_impulse = Some(2.),
                1 => d.limit_spring = Some(LimitSpring3d::new(1., 0.5)),
                2 => d.extra_substeps = 1,
                _ => d.extra_solver_iterations = 1,
            }
            b.create_joint(d).unwrap();
            assert!(matches!(
                diff_world_state_3d(&a, &b),
                Some(WorldStateDiff3d::JointField { .. })
            ));
        }
    }
}
