//! Offline read-only bit-level state comparison for deterministic 3D desync diagnosis.

use super::*;

/// First exact bit-level divergence detected between two 3D worlds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WorldStateDiff3d<P: WorldPos3 = Vec3> {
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
/// exact bit-level divergence, or `None` if all compared simulation state matches bit-for-bit.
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
        .or_else(|| check_body(id, "sleep_time", f32_bits(ba.sleep), f32_bits(bb.sleep)))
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
        if let Some(d) = diff_shape_slot_3d(ida, sa, sb) {
            return Some(d);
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
        if let Some(d) = diff_contact_pair_3d(pa.shapes, ca_store, pa, cb_store, pb) {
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
        if pa != pb {
            return Some(WorldStateDiff3d::IgnoredPair {
                index,
                a: pa,
                b: pb,
            });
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

fn shape_tag_3d(s: &Shape3d) -> u64 {
    match s {
        Shape3d::HalfSpace(_) => 0,
        Shape3d::TaperedCapsule(_) => 1,
        Shape3d::Sphere(_) => 2,
        Shape3d::Box(_) => 3,
        Shape3d::Capsule(_) => 4,
        Shape3d::Cylinder(_) => 5,
        Shape3d::ConvexHull(_) => 6,
        Shape3d::TriMesh(_) => 7,
        Shape3d::HeightField(_) => 8,
        Shape3d::Voxels(_) => 9,
        Shape3d::Scaled(_) => 10,
        Shape3d::TaperedCylinder(_) => 11,
        Shape3d::OffsetCenterOfMass(_) => 12,
        Shape3d::Empty(_) => 13,
    }
}

fn shape_digest_lo(s: &Shape3d) -> u64 {
    let mut h = CanonicalHasher::new("baryx.diff.shape3d.v1");
    let _ = rollback::hash_shape(&mut h, s);
    let bytes = h.finalize();
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

fn diff_shape_slot_3d<P: WorldPos3>(
    id: ShapeId,
    a: &ShapeSlot3d,
    b: &ShapeSlot3d,
) -> Option<WorldStateDiff3d<P>> {
    let (da, db) = (a.data(), b.data());
    check_shape(id, "owner", a.owner.raw(), b.owner.raw())
        .or_else(|| {
            check_shape(
                id,
                "local_transform.p.x",
                f32_bits(da.local_transform.p.x),
                f32_bits(db.local_transform.p.x),
            )
        })
        .or_else(|| {
            check_shape(
                id,
                "local_transform.p.y",
                f32_bits(da.local_transform.p.y),
                f32_bits(db.local_transform.p.y),
            )
        })
        .or_else(|| {
            check_shape(
                id,
                "local_transform.p.z",
                f32_bits(da.local_transform.p.z),
                f32_bits(db.local_transform.p.z),
            )
        })
        .or_else(|| {
            check_shape(
                id,
                "local_transform.q.x",
                f32_bits(da.local_transform.q.x),
                f32_bits(db.local_transform.q.x),
            )
        })
        .or_else(|| {
            check_shape(
                id,
                "local_transform.q.y",
                f32_bits(da.local_transform.q.y),
                f32_bits(db.local_transform.q.y),
            )
        })
        .or_else(|| {
            check_shape(
                id,
                "local_transform.q.z",
                f32_bits(da.local_transform.q.z),
                f32_bits(db.local_transform.q.z),
            )
        })
        .or_else(|| {
            check_shape(
                id,
                "local_transform.q.w",
                f32_bits(da.local_transform.q.w),
                f32_bits(db.local_transform.q.w),
            )
        })
        .or_else(|| check_shape(id, "density", f32_bits(da.density), f32_bits(db.density)))
        .or_else(|| check_shape(id, "friction", f32_bits(da.friction), f32_bits(db.friction)))
        .or_else(|| {
            check_shape(
                id,
                "restitution",
                f32_bits(da.restitution),
                f32_bits(db.restitution),
            )
        })
        .or_else(|| {
            check_shape(
                id,
                "friction_combine_rule",
                da.friction_combine_rule as u64,
                db.friction_combine_rule as u64,
            )
        })
        .or_else(|| {
            check_shape(
                id,
                "restitution_combine_rule",
                da.restitution_combine_rule as u64,
                db.restitution_combine_rule as u64,
            )
        })
        .or_else(|| {
            check_shape(
                id,
                "rolling_resistance",
                f32_bits(da.rolling_resistance),
                f32_bits(db.rolling_resistance),
            )
        })
        .or_else(|| {
            check_shape(
                id,
                "twist_resistance",
                f32_bits(da.twist_resistance),
                f32_bits(db.twist_resistance),
            )
        })
        .or_else(|| {
            check_shape(
                id,
                "tangent_speed",
                f32_bits(da.tangent_speed),
                f32_bits(db.tangent_speed),
            )
        })
        .or_else(|| {
            check_shape(
                id,
                "filter.memberships",
                u64::from(da.filter.memberships),
                u64::from(db.filter.memberships),
            )
        })
        .or_else(|| {
            check_shape(
                id,
                "filter.filters",
                u64::from(da.filter.filters),
                u64::from(db.filter.filters),
            )
        })
        .or_else(|| {
            check_shape(
                id,
                "is_sensor",
                u64::from(da.is_sensor),
                u64::from(db.is_sensor),
            )
        })
        .or_else(|| {
            check_shape(
                id,
                "enable_hit_events",
                u64::from(da.enable_hit_events),
                u64::from(db.enable_hit_events),
            )
        })
        .or_else(|| check_shape(id, "user_data", da.user_data, db.user_data))
        .or_else(|| {
            check_shape(
                id,
                "shape.kind",
                shape_tag_3d(&da.shape),
                shape_tag_3d(&db.shape),
            )
        })
        .or_else(|| {
            check_shape(
                id,
                "shape.geometry",
                shape_digest_lo(&da.shape),
                shape_digest_lo(&db.shape),
            )
        })
}

fn joint_kind_tag_3d(k: JointKind3d) -> u64 {
    match k {
        JointKind3d::Spherical => 0,
        JointKind3d::Distance(..) => 1,
        JointKind3d::Revolute(..) => 2,
        JointKind3d::Prismatic(..) => 3,
        JointKind3d::Fixed => 4,
        JointKind3d::Motor(..) => 5,
        JointKind3d::Generic6Dof(_) => 6,
        JointKind3d::Gear(_) => 7,
        JointKind3d::RackAndPinion(_) => 8,
        JointKind3d::Pulley(_) => 9,
        JointKind3d::SwingTwist(_) => 10,
        JointKind3d::Path(_) => 11,
    }
}

fn opt_f32_bits(v: Option<f32>) -> u64 {
    match v {
        None => u64::MAX,
        Some(x) => f32_bits(x),
    }
}

fn diff_link_3d<P: WorldPos3>(id: JointId, a: &Link, b: &Link) -> Option<WorldStateDiff3d<P>> {
    let (da, db) = (&a.desc, &b.desc);
    if let Some(d) = check_joint(id, "body_a", da.body_a.raw(), db.body_a.raw())
        .or_else(|| check_joint(id, "body_b", da.body_b.raw(), db.body_b.raw()))
        .or_else(|| {
            check_joint(
                id,
                "kind",
                joint_kind_tag_3d(da.kind),
                joint_kind_tag_3d(db.kind),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_anchor_a.x",
                f32_bits(da.frame.local_anchor_a.x),
                f32_bits(db.frame.local_anchor_a.x),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_anchor_a.y",
                f32_bits(da.frame.local_anchor_a.y),
                f32_bits(db.frame.local_anchor_a.y),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_anchor_a.z",
                f32_bits(da.frame.local_anchor_a.z),
                f32_bits(db.frame.local_anchor_a.z),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_anchor_b.x",
                f32_bits(da.frame.local_anchor_b.x),
                f32_bits(db.frame.local_anchor_b.x),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_anchor_b.y",
                f32_bits(da.frame.local_anchor_b.y),
                f32_bits(db.frame.local_anchor_b.y),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_anchor_b.z",
                f32_bits(da.frame.local_anchor_b.z),
                f32_bits(db.frame.local_anchor_b.z),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_rot_a.x",
                f32_bits(da.frame.local_rot_a.x),
                f32_bits(db.frame.local_rot_a.x),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_rot_a.y",
                f32_bits(da.frame.local_rot_a.y),
                f32_bits(db.frame.local_rot_a.y),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_rot_a.z",
                f32_bits(da.frame.local_rot_a.z),
                f32_bits(db.frame.local_rot_a.z),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_rot_a.w",
                f32_bits(da.frame.local_rot_a.w),
                f32_bits(db.frame.local_rot_a.w),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_rot_b.x",
                f32_bits(da.frame.local_rot_b.x),
                f32_bits(db.frame.local_rot_b.x),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_rot_b.y",
                f32_bits(da.frame.local_rot_b.y),
                f32_bits(db.frame.local_rot_b.y),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_rot_b.z",
                f32_bits(da.frame.local_rot_b.z),
                f32_bits(db.frame.local_rot_b.z),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_rot_b.w",
                f32_bits(da.frame.local_rot_b.w),
                f32_bits(db.frame.local_rot_b.w),
            )
        })
        .or_else(|| check_joint(id, "hertz", f32_bits(da.hertz), f32_bits(db.hertz)))
        .or_else(|| check_joint(id, "zeta", f32_bits(da.zeta), f32_bits(db.zeta)))
        .or_else(|| {
            check_joint(
                id,
                "collide_connected",
                u64::from(da.collide_connected),
                u64::from(db.collide_connected),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "break_force",
                opt_f32_bits(da.break_force),
                opt_f32_bits(db.break_force),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "break_torque",
                opt_f32_bits(da.break_torque),
                opt_f32_bits(db.break_torque),
            )
        })
        .or_else(|| check_joint(id, "user_data", da.user_data, db.user_data))
    {
        return Some(d);
    }

    if let Some(d) = diff_joint_kind_3d(id, da.kind, db.kind) {
        return Some(d);
    }

    check_joint(
        id,
        "cache.linear.x",
        f32_bits(a.cache.linear.x),
        f32_bits(b.cache.linear.x),
    )
    .or_else(|| {
        check_joint(
            id,
            "cache.linear.y",
            f32_bits(a.cache.linear.y),
            f32_bits(b.cache.linear.y),
        )
    })
    .or_else(|| {
        check_joint(
            id,
            "cache.linear.z",
            f32_bits(a.cache.linear.z),
            f32_bits(b.cache.linear.z),
        )
    })
    .or_else(|| {
        check_joint(
            id,
            "cache.angular.x",
            f32_bits(a.cache.angular.x),
            f32_bits(b.cache.angular.x),
        )
    })
    .or_else(|| {
        check_joint(
            id,
            "cache.angular.y",
            f32_bits(a.cache.angular.y),
            f32_bits(b.cache.angular.y),
        )
    })
    .or_else(|| {
        check_joint(
            id,
            "cache.angular.z",
            f32_bits(a.cache.angular.z),
            f32_bits(b.cache.angular.z),
        )
    })
    .or_else(|| {
        check_joint(
            id,
            "cache.phase",
            f32_bits(a.cache.phase),
            f32_bits(b.cache.phase),
        )
    })
    .or_else(|| {
        for i in 0..7 {
            if let Some(d) = check_joint(
                id,
                "cache.rows",
                f32_bits(a.cache.rows[i]),
                f32_bits(b.cache.rows[i]),
            ) {
                return Some(d);
            }
        }
        None
    })
}

fn diff_joint_kind_3d<P: WorldPos3>(
    id: JointId,
    a: JointKind3d,
    b: JointKind3d,
) -> Option<WorldStateDiff3d<P>> {
    match (a, b) {
        (JointKind3d::Distance(lo1, hi1), JointKind3d::Distance(lo2, hi2)) => {
            check_joint(id, "distance.min", f32_bits(lo1), f32_bits(lo2))
                .or_else(|| check_joint(id, "distance.max", f32_bits(hi1), f32_bits(hi2)))
        }
        (JointKind3d::Revolute(l1, d1), JointKind3d::Revolute(l2, d2))
        | (JointKind3d::Prismatic(l1, d1), JointKind3d::Prismatic(l2, d2)) => {
            let (lo1, hi1) = l1.map_or((None, None), |(x, y)| (Some(x), Some(y)));
            let (lo2, hi2) = l2.map_or((None, None), |(x, y)| (Some(x), Some(y)));
            let (sp1, ef1) = d1.map_or((None, None), |d| (Some(d.speed), Some(d.max_effort)));
            let (sp2, ef2) = d2.map_or((None, None), |d| (Some(d.speed), Some(d.max_effort)));
            check_joint(id, "limit.lo", opt_f32_bits(lo1), opt_f32_bits(lo2))
                .or_else(|| check_joint(id, "limit.hi", opt_f32_bits(hi1), opt_f32_bits(hi2)))
                .or_else(|| check_joint(id, "drive.speed", opt_f32_bits(sp1), opt_f32_bits(sp2)))
                .or_else(|| {
                    check_joint(id, "drive.max_effort", opt_f32_bits(ef1), opt_f32_bits(ef2))
                })
        }
        (JointKind3d::Motor(v1, w1, f1, t1), JointKind3d::Motor(v2, w2, f2, t2)) => {
            check_joint(id, "motor.lin.x", f32_bits(v1.x), f32_bits(v2.x))
                .or_else(|| check_joint(id, "motor.lin.y", f32_bits(v1.y), f32_bits(v2.y)))
                .or_else(|| check_joint(id, "motor.lin.z", f32_bits(v1.z), f32_bits(v2.z)))
                .or_else(|| check_joint(id, "motor.ang.x", f32_bits(w1.x), f32_bits(w2.x)))
                .or_else(|| check_joint(id, "motor.ang.y", f32_bits(w1.y), f32_bits(w2.y)))
                .or_else(|| check_joint(id, "motor.ang.z", f32_bits(w1.z), f32_bits(w2.z)))
                .or_else(|| check_joint(id, "motor.max_force", f32_bits(f1), f32_bits(f2)))
                .or_else(|| check_joint(id, "motor.max_torque", f32_bits(t1), f32_bits(t2)))
        }
        (JointKind3d::SwingTwist(s1), JointKind3d::SwingTwist(s2)) => check_joint(
            id,
            "swing_twist.normal_half_cone_angle",
            f32_bits(s1.normal_half_cone_angle),
            f32_bits(s2.normal_half_cone_angle),
        )
        .or_else(|| {
            check_joint(
                id,
                "swing_twist.plane_half_cone_angle",
                f32_bits(s1.plane_half_cone_angle),
                f32_bits(s2.plane_half_cone_angle),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "swing_twist.twist_min",
                f32_bits(s1.twist_min),
                f32_bits(s2.twist_min),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "swing_twist.twist_max",
                f32_bits(s1.twist_max),
                f32_bits(s2.twist_max),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "swing_twist.has_motor",
                u64::from(s1.motor.is_some()),
                u64::from(s2.motor.is_some()),
            )
        })
        .or_else(|| {
            let (Some(m1), Some(m2)) = (s1.motor, s2.motor) else {
                return None;
            };
            check_joint(
                id,
                "swing_twist.motor.target.x",
                f32_bits(m1.target_orientation.x),
                f32_bits(m2.target_orientation.x),
            )
            .or_else(|| {
                check_joint(
                    id,
                    "swing_twist.motor.target.y",
                    f32_bits(m1.target_orientation.y),
                    f32_bits(m2.target_orientation.y),
                )
            })
            .or_else(|| {
                check_joint(
                    id,
                    "swing_twist.motor.target.z",
                    f32_bits(m1.target_orientation.z),
                    f32_bits(m2.target_orientation.z),
                )
            })
            .or_else(|| {
                check_joint(
                    id,
                    "swing_twist.motor.target.w",
                    f32_bits(m1.target_orientation.w),
                    f32_bits(m2.target_orientation.w),
                )
            })
            .or_else(|| {
                check_joint(
                    id,
                    "swing_twist.motor.swing.frequency",
                    f32_bits(m1.swing.frequency),
                    f32_bits(m2.swing.frequency),
                )
            })
            .or_else(|| {
                check_joint(
                    id,
                    "swing_twist.motor.swing.max_torque",
                    f32_bits(m1.swing.max_torque),
                    f32_bits(m2.swing.max_torque),
                )
            })
            .or_else(|| {
                check_joint(
                    id,
                    "swing_twist.motor.twist.frequency",
                    f32_bits(m1.twist.frequency),
                    f32_bits(m2.twist.frequency),
                )
            })
            .or_else(|| {
                check_joint(
                    id,
                    "swing_twist.motor.twist.max_torque",
                    f32_bits(m1.twist.max_torque),
                    f32_bits(m2.twist.max_torque),
                )
            })
        }),
        (JointKind3d::Generic6Dof(a6), JointKind3d::Generic6Dof(b6)) => {
            for (x, y) in a6.iter().zip(b6.iter()) {
                let tag = |ax: JointAxis3d| match ax {
                    JointAxis3d::Free => 0u64,
                    JointAxis3d::Locked => 1,
                    JointAxis3d::Limited(..) => 2,
                    JointAxis3d::Motorized(_) => 3,
                };
                if let Some(d) = check_joint(id, "generic6dof.axis", tag(*x), tag(*y)) {
                    return Some(d);
                }
                match (*x, *y) {
                    (JointAxis3d::Limited(lo1, hi1), JointAxis3d::Limited(lo2, hi2)) => {
                        if let Some(d) =
                            check_joint(id, "generic6dof.limit.lo", f32_bits(lo1), f32_bits(lo2))
                                .or_else(|| {
                                    check_joint(
                                        id,
                                        "generic6dof.limit.hi",
                                        f32_bits(hi1),
                                        f32_bits(hi2),
                                    )
                                })
                        {
                            return Some(d);
                        }
                    }
                    (JointAxis3d::Motorized(d1), JointAxis3d::Motorized(d2)) => {
                        if let Some(d) = check_joint(
                            id,
                            "generic6dof.drive.speed",
                            f32_bits(d1.speed),
                            f32_bits(d2.speed),
                        )
                        .or_else(|| {
                            check_joint(
                                id,
                                "generic6dof.drive.max_effort",
                                f32_bits(d1.max_effort),
                                f32_bits(d2.max_effort),
                            )
                        }) {
                            return Some(d);
                        }
                    }
                    _ => {}
                }
            }
            None
        }
        (JointKind3d::Gear(g1), JointKind3d::Gear(g2)) => {
            check_joint(id, "gear.ratio", f32_bits(g1.ratio), f32_bits(g2.ratio))
                .or_else(|| {
                    check_joint(
                        id,
                        "gear.axis_a.x",
                        f32_bits(g1.axis_a.x),
                        f32_bits(g2.axis_a.x),
                    )
                })
                .or_else(|| {
                    check_joint(
                        id,
                        "gear.axis_a.y",
                        f32_bits(g1.axis_a.y),
                        f32_bits(g2.axis_a.y),
                    )
                })
                .or_else(|| {
                    check_joint(
                        id,
                        "gear.axis_a.z",
                        f32_bits(g1.axis_a.z),
                        f32_bits(g2.axis_a.z),
                    )
                })
                .or_else(|| {
                    check_joint(
                        id,
                        "gear.axis_b.x",
                        f32_bits(g1.axis_b.x),
                        f32_bits(g2.axis_b.x),
                    )
                })
                .or_else(|| {
                    check_joint(
                        id,
                        "gear.axis_b.y",
                        f32_bits(g1.axis_b.y),
                        f32_bits(g2.axis_b.y),
                    )
                })
                .or_else(|| {
                    check_joint(
                        id,
                        "gear.axis_b.z",
                        f32_bits(g1.axis_b.z),
                        f32_bits(g2.axis_b.z),
                    )
                })
        }
        (JointKind3d::RackAndPinion(r1), JointKind3d::RackAndPinion(r2)) => check_joint(
            id,
            "rack.pitch_radius",
            f32_bits(r1.pitch_radius),
            f32_bits(r2.pitch_radius),
        ),
        (JointKind3d::Pulley(p1), JointKind3d::Pulley(p2)) => check_joint(
            id,
            "pulley.max_length",
            f32_bits(p1.max_length),
            f32_bits(p2.max_length),
        )
        .or_else(|| check_joint(id, "pulley.ratio", f32_bits(p1.ratio), f32_bits(p2.ratio)))
        .or_else(|| {
            check_joint(
                id,
                "pulley.allow_slack",
                u64::from(p1.allow_slack),
                u64::from(p2.allow_slack),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "pulley.ground_anchor_a.x",
                p1.ground_anchor_a.x.to_bits(),
                p2.ground_anchor_a.x.to_bits(),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "pulley.ground_anchor_a.y",
                p1.ground_anchor_a.y.to_bits(),
                p2.ground_anchor_a.y.to_bits(),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "pulley.ground_anchor_a.z",
                p1.ground_anchor_a.z.to_bits(),
                p2.ground_anchor_a.z.to_bits(),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "pulley.ground_anchor_b.x",
                p1.ground_anchor_b.x.to_bits(),
                p2.ground_anchor_b.x.to_bits(),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "pulley.ground_anchor_b.y",
                p1.ground_anchor_b.y.to_bits(),
                p2.ground_anchor_b.y.to_bits(),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "pulley.ground_anchor_b.z",
                p1.ground_anchor_b.z.to_bits(),
                p2.ground_anchor_b.z.to_bits(),
            )
        }),
        (JointKind3d::Path(p1), JointKind3d::Path(p2)) => {
            check_joint(id, "path.path_id", p1.path_id.raw(), p2.path_id.raw())
                .or_else(|| {
                    check_joint(
                        id,
                        "path.rotation_mode",
                        p1.rotation_mode as u64,
                        p2.rotation_mode as u64,
                    )
                })
                .or_else(|| {
                    check_joint(
                        id,
                        "path.max_friction_force",
                        f32_bits(p1.max_friction_force),
                        f32_bits(p2.max_friction_force),
                    )
                })
                .or_else(|| {
                    let (lo1, hi1) = p1.limits.map_or((None, None), |(x, y)| (Some(x), Some(y)));
                    let (lo2, hi2) = p2.limits.map_or((None, None), |(x, y)| (Some(x), Some(y)));
                    check_joint(id, "path.limit.lo", opt_f32_bits(lo1), opt_f32_bits(lo2)).or_else(
                        || check_joint(id, "path.limit.hi", opt_f32_bits(hi1), opt_f32_bits(hi2)),
                    )
                })
                .or_else(|| {
                    let tag = |m: Option<PathMotor3d>| match m {
                        None => 0u64,
                        Some(PathMotor3d::Velocity { .. }) => 1,
                        Some(PathMotor3d::Position { .. }) => 2,
                    };
                    check_joint(id, "path.motor.kind", tag(p1.motor), tag(p2.motor)).or_else(|| {
                        match (p1.motor, p2.motor) {
                            (
                                Some(PathMotor3d::Velocity {
                                    target_speed: s1,
                                    max_force: f1,
                                }),
                                Some(PathMotor3d::Velocity {
                                    target_speed: s2,
                                    max_force: f2,
                                }),
                            ) => check_joint(
                                id,
                                "path.motor.target_speed",
                                f32_bits(s1),
                                f32_bits(s2),
                            )
                            .or_else(|| {
                                check_joint(id, "path.motor.max_force", f32_bits(f1), f32_bits(f2))
                            }),
                            (
                                Some(PathMotor3d::Position {
                                    target_fraction: t1,
                                    frequency: hz1,
                                    damping_ratio: z1,
                                    max_force: f1,
                                }),
                                Some(PathMotor3d::Position {
                                    target_fraction: t2,
                                    frequency: hz2,
                                    damping_ratio: z2,
                                    max_force: f2,
                                }),
                            ) => check_joint(
                                id,
                                "path.motor.target_fraction",
                                f32_bits(t1),
                                f32_bits(t2),
                            )
                            .or_else(|| {
                                check_joint(
                                    id,
                                    "path.motor.frequency",
                                    f32_bits(hz1),
                                    f32_bits(hz2),
                                )
                            })
                            .or_else(|| {
                                check_joint(
                                    id,
                                    "path.motor.damping_ratio",
                                    f32_bits(z1),
                                    f32_bits(z2),
                                )
                            })
                            .or_else(|| {
                                check_joint(id, "path.motor.max_force", f32_bits(f1), f32_bits(f2))
                            }),
                            _ => None,
                        }
                    })
                })
        }
        _ => None,
    }
}

#[cfg(feature = "articulation")]
fn diff_articulations_3d<P: WorldPos3>(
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

fn diff_contact_pair_3d<P: WorldPos3>(
    shapes: [ShapeId; 2],
    store_a: &Contacts,
    pa: &Pair,
    store_b: &Contacts,
    pb: &Pair,
) -> Option<WorldStateDiff3d<P>> {
    if let Some(d) = check_contact(
        shapes,
        "touching",
        u64::from(pa.touching),
        u64::from(pb.touching),
    )
    .or_else(|| {
        check_contact(
            shapes,
            "manifold_count",
            u64::from(pa.count),
            u64::from(pb.count),
        )
    }) {
        return Some(d);
    }
    for (wa, wb) in store_a.warm(pa).iter().zip(store_b.warm(pb)) {
        if let Some(d) = check_contact(shapes, "point_count", wa.count as u64, wb.count as u64)
            .or_else(|| {
                check_contact(
                    shapes,
                    "normal.x",
                    f32_bits(wa.normal.x),
                    f32_bits(wb.normal.x),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "normal.y",
                    f32_bits(wa.normal.y),
                    f32_bits(wb.normal.y),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "normal.z",
                    f32_bits(wa.normal.z),
                    f32_bits(wb.normal.z),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "slide.x",
                    f32_bits(wa.slide.x),
                    f32_bits(wb.slide.x),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "slide.y",
                    f32_bits(wa.slide.y),
                    f32_bits(wb.slide.y),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "slide.z",
                    f32_bits(wa.slide.z),
                    f32_bits(wb.slide.z),
                )
            })
            .or_else(|| check_contact(shapes, "roll.x", f32_bits(wa.roll.x), f32_bits(wb.roll.x)))
            .or_else(|| check_contact(shapes, "roll.y", f32_bits(wa.roll.y), f32_bits(wb.roll.y)))
            .or_else(|| check_contact(shapes, "roll.z", f32_bits(wa.roll.z), f32_bits(wb.roll.z)))
            .or_else(|| check_contact(shapes, "spin", f32_bits(wa.spin), f32_bits(wb.spin)))
        {
            return Some(d);
        }
        for i in 0..wa.count.min(4) {
            if let Some(d) = check_contact(
                shapes,
                "point.feature_id",
                u64::from(wa.ids[i]),
                u64::from(wb.ids[i]),
            )
            .or_else(|| {
                check_contact(
                    shapes,
                    "point.lambda",
                    f32_bits(wa.lambda[i]),
                    f32_bits(wb.lambda[i]),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "point.anchor_a.x",
                    f32_bits(wa.anchors[i][0].x),
                    f32_bits(wb.anchors[i][0].x),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "point.anchor_a.y",
                    f32_bits(wa.anchors[i][0].y),
                    f32_bits(wb.anchors[i][0].y),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "point.anchor_a.z",
                    f32_bits(wa.anchors[i][0].z),
                    f32_bits(wb.anchors[i][0].z),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "point.anchor_b.x",
                    f32_bits(wa.anchors[i][1].x),
                    f32_bits(wb.anchors[i][1].x),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "point.anchor_b.y",
                    f32_bits(wa.anchors[i][1].y),
                    f32_bits(wb.anchors[i][1].y),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "point.anchor_b.z",
                    f32_bits(wa.anchors[i][1].z),
                    f32_bits(wb.anchors[i][1].z),
                )
            }) {
                return Some(d);
            }
        }
    }
    None
}
