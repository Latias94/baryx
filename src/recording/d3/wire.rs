use super::super::wire::{
    read_body_motion, read_filter, read_flags, read_joint_bodies, read_vec, write_body_motion,
    write_filter, write_flags, write_joint_bodies, write_vec,
};
use super::super::{
    body_type_from_u8, body_type_to_u8, combine_rule_from_u8, combine_rule_to_u8, read_bool,
    read_opt_f32, write_bool, write_opt_f32,
};
use alloc::{sync::Arc, vec::Vec};
use baryx_3d::{
    AngularMotor3d, AngularMotorSpring3d, BodyDesc3d, Box3d, Capsule3d, ConvexHull3d, Cylinder3d,
    DVec3, EmptyShape3d, GearJoint3d, HalfSpace3d, JointAxis3d, JointDesc3d, JointDrive3d,
    JointFrame3d, JointKind3d, LockedAxes3d, OffsetCenterOfMassShape3d, PathConstraint3d, PathId,
    PathMotor3d, PathRotationMode3d, PulleyJoint3d, Quat, RackAndPinionJoint3d, RevoluteJoint3d,
    ScaledShape3d, Shape3d, ShapeDesc3d, Sphere3d, SwingTwistJoint3d, TaperedCapsule3d,
    TaperedCylinder3d, Transform3, Vec3, WorldPos3,
};
use baryx_foundation::binary::{BinaryReader, BinaryWriter};
use baryx_foundation::error::PhysicsError;

const MAX_HULL_POINTS: usize = 2048;

#[inline]
pub(super) const fn is_f64_pos3<P: WorldPos3>() -> bool {
    P::IS_F64
}

pub(super) fn write_vec3(w: &mut BinaryWriter<'_>, v: Vec3) -> Result<(), PhysicsError> {
    write_vec(w, [v.x, v.y, v.z])
}

pub(super) fn read_vec3(r: &mut BinaryReader<'_>) -> Result<Vec3, PhysicsError> {
    let [x, y, z] = read_vec(r)?;
    Ok(Vec3::new(x, y, z))
}

fn write_dvec3(w: &mut BinaryWriter<'_>, v: DVec3) -> Result<(), PhysicsError> {
    w.finite_f64(v.x)?;
    w.finite_f64(v.y)?;
    w.finite_f64(v.z)
}

fn read_dvec3(r: &mut BinaryReader<'_>) -> Result<DVec3, PhysicsError> {
    Ok(DVec3::new(
        r.finite_f64()?,
        r.finite_f64()?,
        r.finite_f64()?,
    ))
}

pub(super) fn write_pos3<P: WorldPos3>(w: &mut BinaryWriter<'_>, p: P) -> Result<(), PhysicsError> {
    if is_f64_pos3::<P>() {
        write_dvec3(w, p.to_dvec3())
    } else {
        write_vec3(w, p.sub_to_f32(P::default()))
    }
}

pub(super) fn read_pos3<P: WorldPos3>(r: &mut BinaryReader<'_>) -> Result<P, PhysicsError> {
    if is_f64_pos3::<P>() {
        Ok(P::from_dvec3(read_dvec3(r)?))
    } else {
        Ok(P::from_dvec3(read_vec3(r)?.to_dvec3()))
    }
}

pub(super) fn write_quat(w: &mut BinaryWriter<'_>, q: Quat) -> Result<(), PhysicsError> {
    w.finite_f32(q.x)?;
    w.finite_f32(q.y)?;
    w.finite_f32(q.z)?;
    w.finite_f32(q.w)
}

pub(super) fn read_quat(r: &mut BinaryReader<'_>) -> Result<Quat, PhysicsError> {
    Ok(Quat::from_xyzw(
        r.finite_f32()?,
        r.finite_f32()?,
        r.finite_f32()?,
        r.finite_f32()?,
    ))
}

fn write_tf3(w: &mut BinaryWriter<'_>, tf: Transform3) -> Result<(), PhysicsError> {
    write_vec3(w, tf.p)?;
    write_quat(w, tf.q)
}

fn read_tf3(r: &mut BinaryReader<'_>) -> Result<Transform3, PhysicsError> {
    Ok(Transform3 {
        p: read_vec3(r)?,
        q: read_quat(r)?,
    })
}

// Bit 0 retains the v1 boolean. Bit 7 signals descriptor-specific fields
// immediately after it. Default descriptors retain their original byte layout.
const DESCRIPTOR_EXTENSION_BIT: u8 = 1 << 7;
pub(super) fn write_body_desc_3d<P: WorldPos3>(
    w: &mut BinaryWriter<'_>,
    d: &BodyDesc3d<P>,
) -> Result<(), PhysicsError> {
    if d.locked_axes.0 >= 64 {
        return Err(PhysicsError::InvalidParameter);
    }
    w.u8(d.locked_axes.0)?;
    w.u32(d.extra_substeps)?;
    w.u32(d.extra_solver_iterations)?;
    w.u8(body_type_to_u8(d.body_type))?;
    write_pos3(w, d.position)?;
    write_quat(w, d.rotation)?;
    write_vec3(w, d.linear_velocity)?;
    write_vec3(w, d.angular_velocity)?;
    write_body_motion(
        w,
        [d.linear_damping, d.angular_damping, d.gravity_scale],
        [d.enable_sleep, d.start_asleep],
    )?;
    write_bool(w, d.fixed_rotation)?;
    let extended = d.max_linear_velocity != f32::MAX
        || d.max_angular_velocity != f32::MAX
        || !d.apply_gyroscopic_force
        || d.enhanced_internal_edge_removal;
    write_flags(w, d.is_bullet, extended, DESCRIPTOR_EXTENSION_BIT)?;
    if extended {
        w.finite_f32(d.max_linear_velocity)?;
        w.finite_f32(d.max_angular_velocity)?;
        write_bool(w, d.apply_gyroscopic_force)?;
        write_bool(w, d.enhanced_internal_edge_removal)?;
    }
    w.u64(d.user_data)
}

pub(super) fn read_body_desc_3d<P: WorldPos3>(
    r: &mut BinaryReader<'_>,
) -> Result<BodyDesc3d<P>, PhysicsError> {
    let mut d = BodyDesc3d::<P>::default();
    let locked_bits = r.u8()?;
    if locked_bits >= 64 {
        return Err(PhysicsError::BinaryMalformed);
    }
    d.locked_axes = LockedAxes3d(locked_bits);
    d.extra_substeps = r.u32()?;
    d.extra_solver_iterations = r.u32()?;
    d.body_type = body_type_from_u8(r.u8()?)?;
    d.position = read_pos3(r)?;
    d.rotation = read_quat(r)?;
    d.linear_velocity = read_vec3(r)?;
    d.angular_velocity = read_vec3(r)?;
    (
        [d.linear_damping, d.angular_damping, d.gravity_scale],
        [d.enable_sleep, d.start_asleep],
    ) = read_body_motion(r)?;
    d.fixed_rotation = read_bool(r)?;
    let (bullet, extended) = read_flags(r, DESCRIPTOR_EXTENSION_BIT)?;
    d.is_bullet = bullet;
    if extended {
        d.max_linear_velocity = r.finite_f32()?;
        d.max_angular_velocity = r.finite_f32()?;
        d.apply_gyroscopic_force = read_bool(r)?;
        d.enhanced_internal_edge_removal = read_bool(r)?;
        if d.max_linear_velocity == f32::MAX
            && d.max_angular_velocity == f32::MAX
            && d.apply_gyroscopic_force
            && !d.enhanced_internal_edge_removal
        {
            return Err(PhysicsError::BinaryMalformed);
        }
    }
    d.user_data = r.u64()?;
    Ok(d)
}

fn write_shape_3d(w: &mut BinaryWriter<'_>, s: &Shape3d) -> Result<(), PhysicsError> {
    match s {
        Shape3d::Sphere(sp) => {
            w.u8(0)?;
            write_vec3(w, sp.center)?;
            w.finite_f32(sp.radius)
        }
        Shape3d::Box(b) => {
            w.u8(1)?;
            write_vec3(w, b.half_extents)
        }
        Shape3d::Capsule(c) => {
            w.u8(2)?;
            write_vec3(w, c.a)?;
            write_vec3(w, c.b)?;
            w.finite_f32(c.radius)
        }
        Shape3d::Cylinder(c) => {
            w.u8(3)?;
            w.finite_f32(c.half_height)?;
            w.finite_f32(c.radius)
        }
        Shape3d::TaperedCapsule(c) => {
            w.u8(4)?;
            write_vec3(w, c.a)?;
            write_vec3(w, c.b)?;
            w.finite_f32(c.radius_a)?;
            w.finite_f32(c.radius_b)
        }
        Shape3d::TaperedCylinder(c) => {
            w.u8(5)?;
            w.finite_f32(c.half_height)?;
            w.finite_f32(c.top_radius)?;
            w.finite_f32(c.bottom_radius)?;
            w.finite_f32(c.convex_radius)
        }
        Shape3d::HalfSpace(h) => {
            w.u8(6)?;
            write_vec3(w, h.normal)?;
            w.finite_f32(h.offset)
        }
        Shape3d::Empty(e) => {
            w.u8(7)?;
            write_vec3(w, e.center_of_mass)
        }
        Shape3d::ConvexHull(hull) => {
            let verts = hull.vertices();
            let (face_indices, face_counts) = hull.face_loops_flat();
            if verts.len() > MAX_HULL_POINTS
                || face_indices.len() > MAX_HULL_POINTS * 6
                || face_counts.len() > MAX_HULL_POINTS * 6
            {
                return Err(PhysicsError::CapacityExceeded);
            }
            w.u8(8)?;
            w.finite_f32(hull.radius())?;
            w.u16(verts.len() as u16)?;
            for &v in verts {
                write_vec3(w, v)?;
            }
            w.u16(face_indices.len() as u16)?;
            for idx in face_indices {
                w.u16(idx)?;
            }
            w.u16(face_counts.len() as u16)?;
            for cnt in face_counts {
                w.u16(cnt)?;
            }
            Ok(())
        }
        Shape3d::Scaled(sc) => {
            w.u8(9)?;
            write_vec3(w, sc.scale())?;
            write_shape_3d(w, sc.shape())
        }
        Shape3d::OffsetCenterOfMass(oc) => {
            w.u8(10)?;
            write_vec3(w, oc.offset())?;
            write_shape_3d(w, oc.inner())
        }
        // Concave terrain assets (TriMesh/HeightField/Voxels) are encoded in keyframes or
        // spawned via Custom commands referencing host asset IDs.
        _ => Err(PhysicsError::InvalidParameter),
    }
}

fn read_shape_3d(r: &mut BinaryReader<'_>) -> Result<Shape3d, PhysicsError> {
    read_shape_3d_inner(r, true, true)
}

fn read_shape_3d_inner(
    r: &mut BinaryReader<'_>,
    allow_scaled: bool,
    allow_offset_com: bool,
) -> Result<Shape3d, PhysicsError> {
    let shape = match r.u8()? {
        0 => {
            let center = read_vec3(r)?;
            let radius = r.finite_f32()?;
            Shape3d::Sphere(Sphere3d::try_new_at(center, radius)?)
        }
        1 => Shape3d::Box(Box3d::try_new(read_vec3(r)?)?),
        2 => {
            let a = read_vec3(r)?;
            let b = read_vec3(r)?;
            let radius = r.finite_f32()?;
            Shape3d::Capsule(Capsule3d::try_from_segment(a, b, radius)?)
        }
        3 => {
            let hh = r.finite_f32()?;
            let rad = r.finite_f32()?;
            Shape3d::Cylinder(Cylinder3d::try_new(hh, rad)?)
        }
        4 => {
            let a = read_vec3(r)?;
            let b = read_vec3(r)?;
            let ra = r.finite_f32()?;
            let rb = r.finite_f32()?;
            Shape3d::TaperedCapsule(TaperedCapsule3d::try_new(a, b, ra, rb)?)
        }
        5 => {
            let hh = r.finite_f32()?;
            let top = r.finite_f32()?;
            let bot = r.finite_f32()?;
            let cr = r.finite_f32()?;
            Shape3d::TaperedCylinder(TaperedCylinder3d::try_new(hh, top, bot, cr)?)
        }
        6 => {
            let n = read_vec3(r)?;
            let off = r.finite_f32()?;
            let plane = HalfSpace3d {
                normal: n,
                offset: off,
            };
            plane.validate()?;
            Shape3d::HalfSpace(plane)
        }
        7 => Shape3d::Empty(EmptyShape3d::try_new(read_vec3(r)?)?),
        8 => {
            let radius = r.finite_f32()?;
            let n = r.u16()? as usize;
            if !(4..=MAX_HULL_POINTS).contains(&n) {
                return Err(PhysicsError::BinaryMalformed);
            }
            if n.saturating_mul(12) > r.remaining() {
                return Err(PhysicsError::BinaryMalformed);
            }
            let mut pts = Vec::new();
            pts.try_reserve(n)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            for _ in 0..n {
                pts.push(read_vec3(r)?);
            }
            let max_topology = n.saturating_mul(6);
            let ni = r.u16()? as usize;
            if ni > max_topology || ni.saturating_mul(2) > r.remaining() {
                return Err(PhysicsError::BinaryMalformed);
            }
            let mut indices = Vec::new();
            indices
                .try_reserve(ni)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            for _ in 0..ni {
                indices.push(r.u16()?);
            }
            let nc = r.u16()? as usize;
            if nc > max_topology || nc.saturating_mul(2) > r.remaining() {
                return Err(PhysicsError::BinaryMalformed);
            }
            let mut counts = Vec::new();
            counts
                .try_reserve(nc)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            for _ in 0..nc {
                counts.push(r.u16()?);
            }
            Shape3d::ConvexHull(Arc::new(ConvexHull3d::from_verified_topology(
                &pts, &indices, &counts, radius,
            )?))
        }
        9 if allow_scaled => {
            let scale = read_vec3(r)?;
            let baked = read_shape_3d_inner(r, false, allow_offset_com)?;
            Shape3d::Scaled(Arc::new(ScaledShape3d::from_baked(baked, scale)?))
        }
        10 if allow_offset_com => {
            let offset = read_vec3(r)?;
            let inner = read_shape_3d_inner(r, allow_scaled, false)?;
            Shape3d::OffsetCenterOfMass(Arc::new(OffsetCenterOfMassShape3d::try_new(
                Arc::new(inner),
                offset,
            )?))
        }
        _ => return Err(PhysicsError::BinaryMalformed),
    };
    shape.validate()?;
    Ok(shape)
}

pub(super) fn write_shape_desc_3d(
    w: &mut BinaryWriter<'_>,
    d: &ShapeDesc3d,
) -> Result<(), PhysicsError> {
    write_shape_3d(w, &d.shape)?;
    write_tf3(w, d.local_transform)?;
    w.finite_f32(d.twist_resistance)?;
    w.finite_f32(d.density)?;
    w.finite_f32(d.friction)?;
    w.finite_f32(d.restitution)?;
    w.u8(combine_rule_to_u8(d.friction_combine_rule))?;
    w.u8(combine_rule_to_u8(d.restitution_combine_rule))?;
    w.finite_f32(d.rolling_resistance)?;
    w.finite_f32(d.tangent_speed)?;
    write_filter(w, d.filter)?;
    write_bool(w, d.is_sensor)?;
    w.u8(u8::from(d.enable_hit_events)
        | (u8::from(d.enable_contact_hooks) << 1)
        | if d.material_id != 0 {
            DESCRIPTOR_EXTENSION_BIT
        } else {
            0
        })?;
    if d.material_id != 0 {
        w.u16(d.material_id)?;
    }
    w.u64(d.user_data)
}

pub(super) fn read_shape_desc_3d(r: &mut BinaryReader<'_>) -> Result<ShapeDesc3d, PhysicsError> {
    let shape = read_shape_3d(r)?;
    let mut d = ShapeDesc3d::new(shape);
    d.local_transform = read_tf3(r)?;
    d.twist_resistance = r.finite_f32()?;
    d.density = r.finite_f32()?;
    d.friction = r.finite_f32()?;
    d.restitution = r.finite_f32()?;
    d.friction_combine_rule = combine_rule_from_u8(r.u8()?)?;
    d.restitution_combine_rule = combine_rule_from_u8(r.u8()?)?;
    d.rolling_resistance = r.finite_f32()?;
    d.tangent_speed = r.finite_f32()?;
    d.filter = read_filter(r)?;
    d.is_sensor = read_bool(r)?;
    let flags = r.u8()?;
    if flags & !(0x03 | DESCRIPTOR_EXTENSION_BIT) != 0 {
        return Err(PhysicsError::BinaryMalformed);
    }
    d.enable_hit_events = flags & 1 != 0;
    d.enable_contact_hooks = flags & 2 != 0;
    if flags & DESCRIPTOR_EXTENSION_BIT != 0 {
        d.material_id = r.u16()?;
        if d.material_id == 0 {
            return Err(PhysicsError::BinaryMalformed);
        }
    }
    d.user_data = r.u64()?;
    Ok(d)
}

fn write_opt_pair(w: &mut BinaryWriter<'_>, pair: Option<(f32, f32)>) -> Result<(), PhysicsError> {
    match pair {
        None => w.u8(0),
        Some((a, b)) => {
            w.u8(1)?;
            w.finite_f32(a)?;
            w.finite_f32(b)
        }
    }
}

fn read_opt_pair(r: &mut BinaryReader<'_>) -> Result<Option<(f32, f32)>, PhysicsError> {
    match r.u8()? {
        0 => Ok(None),
        1 => Ok(Some((r.finite_f32()?, r.finite_f32()?))),
        _ => Err(PhysicsError::BinaryMalformed),
    }
}

fn write_opt_drive(
    w: &mut BinaryWriter<'_>,
    drive: Option<JointDrive3d>,
) -> Result<(), PhysicsError> {
    match drive {
        None => w.u8(0),
        Some(d) => {
            w.u8(1)?;
            w.finite_f32(d.speed)?;
            w.finite_f32(d.max_effort)
        }
    }
}

fn read_opt_drive(r: &mut BinaryReader<'_>) -> Result<Option<JointDrive3d>, PhysicsError> {
    match r.u8()? {
        0 => Ok(None),
        1 => Ok(Some(JointDrive3d {
            speed: r.finite_f32()?,
            max_effort: r.finite_f32()?,
        })),
        _ => Err(PhysicsError::BinaryMalformed),
    }
}

fn write_spring(w: &mut BinaryWriter<'_>, s: AngularMotorSpring3d) -> Result<(), PhysicsError> {
    w.finite_f32(s.frequency)?;
    w.finite_f32(s.damping_ratio)?;
    w.finite_f32(s.max_torque)
}

fn read_spring(r: &mut BinaryReader<'_>) -> Result<AngularMotorSpring3d, PhysicsError> {
    Ok(AngularMotorSpring3d {
        frequency: r.finite_f32()?,
        damping_ratio: r.finite_f32()?,
        max_torque: r.finite_f32()?,
    })
}

const REVOLUTE_FRICTION_TAG: u8 = 2 | 0x80;
const SWING_TWIST_FRICTION_TAG: u8 = 10 | 0x80;

pub(super) fn write_joint_desc_3d(
    w: &mut BinaryWriter<'_>,
    d: &JointDesc3d,
) -> Result<(), PhysicsError> {
    write_joint_bodies(w, d.body_a, d.body_b)?;
    write_vec3(w, d.frame.local_anchor_a)?;
    write_vec3(w, d.frame.local_anchor_b)?;
    write_quat(w, d.frame.local_rot_a)?;
    write_quat(w, d.frame.local_rot_b)?;
    match d.kind {
        JointKind3d::Spherical => w.u8(0)?,
        JointKind3d::Distance(lo, hi) => {
            w.u8(1)?;
            w.finite_f32(lo)?;
            w.finite_f32(hi)?;
        }
        JointKind3d::Revolute(rev) => {
            if !rev.max_friction_torque.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            let has_friction = rev.max_friction_torque != 0.0;
            w.u8(if has_friction {
                REVOLUTE_FRICTION_TAG
            } else {
                2
            })?;
            write_opt_pair(w, rev.limits)?;
            write_opt_drive(w, rev.drive)?;
            if has_friction {
                w.finite_f32(rev.max_friction_torque)?;
            }
        }
        JointKind3d::Prismatic(lim, drv) => {
            w.u8(3)?;
            write_opt_pair(w, lim)?;
            write_opt_drive(w, drv)?;
        }
        JointKind3d::Fixed => w.u8(4)?,
        JointKind3d::Motor(lv, av, mf, mt) => {
            w.u8(5)?;
            write_vec3(w, lv)?;
            write_vec3(w, av)?;
            w.finite_f32(mf)?;
            w.finite_f32(mt)?;
        }
        JointKind3d::Generic6Dof(axes) => {
            w.u8(6)?;
            for ax in axes {
                match ax {
                    JointAxis3d::Free => w.u8(0)?,
                    JointAxis3d::Locked => w.u8(1)?,
                    JointAxis3d::Limited(lo, hi) => {
                        w.u8(2)?;
                        w.finite_f32(lo)?;
                        w.finite_f32(hi)?;
                    }
                    JointAxis3d::Motorized(drv) => {
                        w.u8(3)?;
                        w.finite_f32(drv.speed)?;
                        w.finite_f32(drv.max_effort)?;
                    }
                }
            }
        }
        JointKind3d::Gear(g) => {
            w.u8(7)?;
            write_vec3(w, g.axis_a)?;
            write_vec3(w, g.axis_b)?;
            w.finite_f32(g.ratio)?;
        }
        JointKind3d::RackAndPinion(rp) => {
            w.u8(8)?;
            write_vec3(w, rp.slide_axis_a)?;
            write_vec3(w, rp.hinge_axis_b)?;
            w.finite_f32(rp.pitch_radius)?;
        }
        JointKind3d::Pulley(p) => {
            w.u8(9)?;
            write_dvec3(w, p.ground_anchor_a)?;
            write_dvec3(w, p.ground_anchor_b)?;
            w.finite_f32(p.ratio)?;
            w.finite_f32(p.max_length)?;
            write_bool(w, p.allow_slack)?;
        }
        JointKind3d::SwingTwist(st) => {
            if !st.max_friction_torque.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            let has_friction = st.max_friction_torque != 0.0;
            w.u8(if has_friction {
                SWING_TWIST_FRICTION_TAG
            } else {
                10
            })?;
            w.finite_f32(st.normal_half_cone_angle)?;
            w.finite_f32(st.plane_half_cone_angle)?;
            w.finite_f32(st.twist_min)?;
            w.finite_f32(st.twist_max)?;
            match st.motor {
                None => w.u8(0)?,
                Some(m) => {
                    w.u8(1)?;
                    write_quat(w, m.target_orientation)?;
                    write_vec3(w, m.target_angular_velocity)?;
                    write_spring(w, m.swing)?;
                    write_spring(w, m.twist)?;
                }
            }
            if has_friction {
                w.finite_f32(st.max_friction_torque)?;
            }
        }
        JointKind3d::Path(pc) => {
            w.u8(11)?;
            w.u32(pc.path_id.index)?;
            w.u32(pc.path_id.generation)?;
            w.u8(pc.rotation_mode as u8)?;
            write_opt_pair(w, pc.limits)?;
            match pc.motor {
                None => w.u8(0)?,
                Some(PathMotor3d::Velocity {
                    target_speed,
                    max_force,
                }) => {
                    w.u8(1)?;
                    w.finite_f32(target_speed)?;
                    w.finite_f32(max_force)?;
                }
                Some(PathMotor3d::Position {
                    target_fraction,
                    frequency,
                    damping_ratio,
                    max_force,
                }) => {
                    w.u8(2)?;
                    w.finite_f32(target_fraction)?;
                    w.finite_f32(frequency)?;
                    w.finite_f32(damping_ratio)?;
                    w.finite_f32(max_force)?;
                }
            }
            w.finite_f32(pc.max_friction_force)?;
        }
    }
    let extended = d.break_impulse.is_some() || d.limit_spring.is_some();
    write_flags(w, d.collide_connected, extended, DESCRIPTOR_EXTENSION_BIT)?;
    if extended {
        write_opt_f32(w, d.break_impulse)?;
        write_opt_pair(w, d.limit_spring.map(|s| (s.hertz, s.damping_ratio)))?;
    }
    write_opt_f32(w, d.break_force)?;
    write_opt_f32(w, d.break_torque)?;
    w.finite_f32(d.hertz)?;
    w.finite_f32(d.zeta)?;
    w.u32(d.extra_substeps)?;
    w.u32(d.extra_solver_iterations)?;
    w.u64(d.user_data)
}

pub(super) fn read_joint_desc_3d(r: &mut BinaryReader<'_>) -> Result<JointDesc3d, PhysicsError> {
    let (body_a, body_b) = read_joint_bodies(r)?;
    let frame = JointFrame3d {
        local_anchor_a: read_vec3(r)?,
        local_anchor_b: read_vec3(r)?,
        local_rot_a: read_quat(r)?,
        local_rot_b: read_quat(r)?,
    };
    let kind = match r.u8()? {
        0 => JointKind3d::Spherical,
        1 => JointKind3d::Distance(r.finite_f32()?, r.finite_f32()?),
        tag @ (2 | REVOLUTE_FRICTION_TAG) => {
            let limits = read_opt_pair(r)?;
            let drive = read_opt_drive(r)?;
            let max_friction_torque = if tag == REVOLUTE_FRICTION_TAG {
                let friction = r.finite_f32()?;
                if friction == 0.0 {
                    return Err(PhysicsError::BinaryMalformed);
                }
                friction
            } else {
                0.0
            };
            JointKind3d::Revolute(RevoluteJoint3d {
                limits,
                drive,
                max_friction_torque,
            })
        }
        3 => JointKind3d::Prismatic(read_opt_pair(r)?, read_opt_drive(r)?),
        4 => JointKind3d::Fixed,
        5 => JointKind3d::Motor(
            read_vec3(r)?,
            read_vec3(r)?,
            r.finite_f32()?,
            r.finite_f32()?,
        ),
        6 => {
            let mut axes = [JointAxis3d::Free; 6];
            for ax in &mut axes {
                *ax = match r.u8()? {
                    0 => JointAxis3d::Free,
                    1 => JointAxis3d::Locked,
                    2 => JointAxis3d::Limited(r.finite_f32()?, r.finite_f32()?),
                    3 => JointAxis3d::Motorized(JointDrive3d {
                        speed: r.finite_f32()?,
                        max_effort: r.finite_f32()?,
                    }),
                    _ => return Err(PhysicsError::BinaryMalformed),
                };
            }
            JointKind3d::Generic6Dof(axes)
        }
        7 => JointKind3d::Gear(GearJoint3d {
            axis_a: read_vec3(r)?,
            axis_b: read_vec3(r)?,
            ratio: r.finite_f32()?,
        }),
        8 => JointKind3d::RackAndPinion(RackAndPinionJoint3d {
            slide_axis_a: read_vec3(r)?,
            hinge_axis_b: read_vec3(r)?,
            pitch_radius: r.finite_f32()?,
        }),
        9 => JointKind3d::Pulley(PulleyJoint3d {
            ground_anchor_a: read_dvec3(r)?,
            ground_anchor_b: read_dvec3(r)?,
            ratio: r.finite_f32()?,
            max_length: r.finite_f32()?,
            allow_slack: read_bool(r)?,
        }),
        tag @ (10 | SWING_TWIST_FRICTION_TAG) => {
            let normal_half_cone_angle = r.finite_f32()?;
            let plane_half_cone_angle = r.finite_f32()?;
            let twist_min = r.finite_f32()?;
            let twist_max = r.finite_f32()?;
            let motor = match r.u8()? {
                0 => None,
                1 => Some(AngularMotor3d {
                    target_orientation: read_quat(r)?,
                    target_angular_velocity: read_vec3(r)?,
                    swing: read_spring(r)?,
                    twist: read_spring(r)?,
                }),
                _ => return Err(PhysicsError::BinaryMalformed),
            };
            let max_friction_torque = if tag == SWING_TWIST_FRICTION_TAG {
                let friction = r.finite_f32()?;
                if friction == 0.0 {
                    return Err(PhysicsError::BinaryMalformed);
                }
                friction
            } else {
                0.0
            };
            JointKind3d::SwingTwist(SwingTwistJoint3d {
                normal_half_cone_angle,
                plane_half_cone_angle,
                twist_min,
                twist_max,
                motor,
                max_friction_torque,
            })
        }
        11 => {
            let path_id = PathId::from_raw(r.u32()?, r.u32()?);
            let rotation_mode =
                PathRotationMode3d::from_u8(r.u8()?).ok_or(PhysicsError::BinaryMalformed)?;
            let limits = read_opt_pair(r)?;
            let motor = match r.u8()? {
                0 => None,
                1 => Some(PathMotor3d::Velocity {
                    target_speed: r.finite_f32()?,
                    max_force: r.finite_f32()?,
                }),
                2 => Some(PathMotor3d::Position {
                    target_fraction: r.finite_f32()?,
                    frequency: r.finite_f32()?,
                    damping_ratio: r.finite_f32()?,
                    max_force: r.finite_f32()?,
                }),
                _ => return Err(PhysicsError::BinaryMalformed),
            };
            let max_friction_force = r.finite_f32()?;
            JointKind3d::Path(PathConstraint3d {
                path_id,
                rotation_mode,
                limits,
                motor,
                max_friction_force,
            })
        }
        _ => return Err(PhysicsError::BinaryMalformed),
    };
    let (collide_connected, extended) = read_flags(r, DESCRIPTOR_EXTENSION_BIT)?;
    let mut d = JointDesc3d::new(body_a, body_b, frame, kind);
    if extended {
        d.break_impulse = read_opt_f32(r)?;
        d.limit_spring =
            read_opt_pair(r)?.map(|(hz, ratio)| baryx_3d::LimitSpring3d::new(hz, ratio));
        if d.break_impulse.is_none() && d.limit_spring.is_none() {
            return Err(PhysicsError::BinaryMalformed);
        }
    }
    let break_force = read_opt_f32(r)?;
    let break_torque = read_opt_f32(r)?;
    let hertz = r.finite_f32()?;
    let zeta = r.finite_f32()?;
    let extra_substeps = r.u32()?;
    let extra_solver_iterations = r.u32()?;
    let user_data = r.u64()?;
    d.collide_connected = collide_connected;
    d.break_force = break_force;
    d.break_torque = break_torque;
    d.hertz = hertz;
    d.zeta = zeta;
    d.extra_substeps = extra_substeps;
    d.extra_solver_iterations = extra_solver_iterations;
    d.user_data = user_data;
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_body_desc_3d_rejects_invalid_locked_axes_bits() {
        let mut valid = BodyDesc3d::<Vec3>::default();
        valid.locked_axes = LockedAxes3d(63);
        let mut bytes = Vec::new();
        write_body_desc_3d(&mut BinaryWriter::new(&mut bytes), &valid).unwrap();
        assert_eq!(
            read_body_desc_3d::<Vec3>(&mut BinaryReader::new(&bytes))
                .unwrap()
                .locked_axes,
            LockedAxes3d(63)
        );
        for bad in [64u8, 128, 255] {
            let mut corrupt = bytes.clone();
            corrupt[0] = bad;
            assert_eq!(
                read_body_desc_3d::<Vec3>(&mut BinaryReader::new(&corrupt)),
                Err(PhysicsError::BinaryMalformed)
            );
            let mut out = Vec::new();
            let mut invalid = valid;
            invalid.locked_axes = LockedAxes3d(bad);
            assert_eq!(
                write_body_desc_3d(&mut BinaryWriter::new(&mut out), &invalid),
                Err(PhysicsError::InvalidParameter)
            );
        }
    }
}
