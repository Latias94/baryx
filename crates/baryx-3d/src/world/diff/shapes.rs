use super::*;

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

pub(super) fn diff_shape_slot_3d<P: WorldPos3>(
    id: ShapeId,
    a: &ShapeSlot3d,
    b: &ShapeSlot3d,
) -> Option<WorldStateDiff3d<P>> {
    let (da, db) = (a.data(), b.data());
    check_shape(id, "owner", a.owner.raw(), b.owner.raw())
        .or_else(|| {
            check_shape(
                id,
                "material_id",
                da.material_id.into(),
                db.material_id.into(),
            )
        })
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
        .or_else(|| {
            check_shape(
                id,
                "enable_contact_hooks",
                u64::from(da.enable_contact_hooks),
                u64::from(db.enable_contact_hooks),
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
