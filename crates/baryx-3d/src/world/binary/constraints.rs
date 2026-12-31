use super::*;

const HAS_FRICTION_3D: u32 = 0x8000_0000;

pub(in crate::world) fn friction_tag(kind: u32, torque: f32) -> u32 {
    if torque > 0. {
        kind | HAS_FRICTION_3D
    } else {
        kind
    }
}

fn decode_friction(r: &mut BinaryReader<'_>, tag: u32) -> Res<f32> {
    if tag & HAS_FRICTION_3D == 0 {
        return Ok(0.);
    }
    let value = f32r(r)?;
    if value < 1e-20 {
        return Err(PhysicsError::BinaryMalformed);
    }
    Ok(value)
}

fn encode_joint_kind(w: &mut BinaryWriter<'_>, k: JointKind3d) -> Result<(), PhysicsError> {
    use JointKind3d::*;
    match k {
        Spherical => w.u32(0)?,
        Fixed => w.u32(1)?,
        Distance(a, b) => {
            w.u32(2)?;
            f32w(w, a)?;
            f32w(w, b)?
        }
        Revolute(j) => {
            w.u32(friction_tag(3, j.max_friction_torque))?;
            encode_limit(w, j.limits)?;
            encode_drive(w, j.drive)?;
            if j.max_friction_torque > 0. {
                f32w(w, j.max_friction_torque)?;
            }
        }
        Prismatic(l, m) => {
            w.u32(4)?;
            encode_limit(w, l)?;
            encode_drive(w, m)?
        }
        Motor(v, a, f, t) => {
            w.u32(5)?;
            v3w(w, v)?;
            v3w(w, a)?;
            f32w(w, f)?;
            f32w(w, t)?
        }
        Generic6Dof(a) => {
            w.u32(6)?;
            for x in a {
                match x {
                    JointAxis3d::Free => w.u32(0)?,
                    JointAxis3d::Locked => w.u32(1)?,
                    JointAxis3d::Limited(a, b) => {
                        w.u32(2)?;
                        f32w(w, a)?;
                        f32w(w, b)?
                    }
                    JointAxis3d::Motorized(d) => {
                        w.u32(3)?;
                        f32w(w, d.speed)?;
                        f32w(w, d.max_effort)?
                    }
                }
            }
        }
        Gear(g) => {
            w.u32(7)?;
            v3w(w, g.axis_a)?;
            v3w(w, g.axis_b)?;
            f32w(w, g.ratio)?
        }
        RackAndPinion(x) => {
            w.u32(8)?;
            v3w(w, x.slide_axis_a)?;
            v3w(w, x.hinge_axis_b)?;
            f32w(w, x.pitch_radius)?
        }
        Pulley(x) => {
            w.u32(9)?;
            d3w(w, x.ground_anchor_a)?;
            d3w(w, x.ground_anchor_b)?;
            f32w(w, x.ratio)?;
            f32w(w, x.max_length)?;
            w.u8(x.allow_slack as u8)?
        }
        SwingTwist(st) => {
            w.u32(friction_tag(10, st.max_friction_torque))?;
            f32w(w, st.normal_half_cone_angle)?;
            f32w(w, st.plane_half_cone_angle)?;
            f32w(w, st.twist_min)?;
            f32w(w, st.twist_max)?;
            w.u8(st.motor.is_some() as u8)?;
            if let Some(m) = st.motor {
                qw(w, m.target_orientation)?;
                v3w(w, m.target_angular_velocity)?;
                for sp in [m.swing, m.twist] {
                    f32w(w, sp.frequency)?;
                    f32w(w, sp.damping_ratio)?;
                    f32w(w, sp.max_torque)?;
                }
            }
            if st.max_friction_torque > 0. {
                f32w(w, st.max_friction_torque)?;
            }
        }
        Path(pc) => {
            w.u32(11)?;
            idw(w, pc.path_id.raw())?;
            w.u8(pc.rotation_mode as u8)?;
            f32w(w, pc.max_friction_force)?;
            encode_limit(w, pc.limits)?;
            match pc.motor {
                None => w.u8(0)?,
                Some(PathMotor3d::Velocity {
                    target_speed,
                    max_force,
                }) => {
                    w.u8(1)?;
                    f32w(w, target_speed)?;
                    f32w(w, max_force)?;
                }
                Some(PathMotor3d::Position {
                    target_fraction,
                    frequency,
                    damping_ratio,
                    max_force,
                }) => {
                    w.u8(2)?;
                    f32w(w, target_fraction)?;
                    f32w(w, frequency)?;
                    f32w(w, damping_ratio)?;
                    f32w(w, max_force)?;
                }
            }
        }
    }
    Ok(())
}
pub(in crate::world) fn encode_limit(
    w: &mut BinaryWriter<'_>,
    x: Option<(f32, f32)>,
) -> Result<(), PhysicsError> {
    w.u8(x.is_some() as u8)?;
    if let Some((a, b)) = x {
        f32w(w, a)?;
        f32w(w, b)?;
    }
    Ok(())
}
fn encode_drive(w: &mut BinaryWriter<'_>, x: Option<JointDrive3d>) -> Result<(), PhysicsError> {
    w.u8(x.is_some() as u8)?;
    if let Some(d) = x {
        f32w(w, d.speed)?;
        f32w(w, d.max_effort)?;
    }
    Ok(())
}
pub(in crate::world) fn decode_limit(
    r: &mut BinaryReader<'_>,
) -> Result<Option<(f32, f32)>, PhysicsError> {
    if !flag(r)? {
        Ok(None)
    } else {
        Ok(Some((f32r(r)?, f32r(r)?)))
    }
}
fn decode_drive(r: &mut BinaryReader<'_>) -> Result<Option<JointDrive3d>, PhysicsError> {
    if !flag(r)? {
        Ok(None)
    } else {
        Ok(Some(JointDrive3d {
            speed: f32r(r)?,
            max_effort: f32r(r)?,
        }))
    }
}
fn decode_joint_kind(r: &mut BinaryReader<'_>) -> Result<JointKind3d, PhysicsError> {
    use JointKind3d::*;
    let tag = r.u32()?;
    Ok(match tag {
        0 => Spherical,
        1 => Fixed,
        2 => Distance(f32r(r)?, f32r(r)?),
        3 | 0x8000_0003 => Revolute(crate::RevoluteJoint3d {
            limits: decode_limit(r)?,
            drive: decode_drive(r)?,
            max_friction_torque: decode_friction(r, tag)?,
        }),
        4 => Prismatic(decode_limit(r)?, decode_drive(r)?),
        5 => Motor(v3r(r)?, v3r(r)?, f32r(r)?, f32r(r)?),
        6 => {
            let mut a = [JointAxis3d::Free; 6];
            for x in &mut a {
                *x = match r.u32()? {
                    0 => JointAxis3d::Free,
                    1 => JointAxis3d::Locked,
                    2 => JointAxis3d::Limited(f32r(r)?, f32r(r)?),
                    3 => JointAxis3d::Motorized(JointDrive3d {
                        speed: f32r(r)?,
                        max_effort: f32r(r)?,
                    }),
                    _ => return Err(PhysicsError::BinaryMalformed),
                };
            }
            Generic6Dof(a)
        }
        7 => Gear(GearJoint3d {
            axis_a: v3r(r)?,
            axis_b: v3r(r)?,
            ratio: f32r(r)?,
        }),
        8 => RackAndPinion(RackAndPinionJoint3d {
            slide_axis_a: v3r(r)?,
            hinge_axis_b: v3r(r)?,
            pitch_radius: f32r(r)?,
        }),
        9 => Pulley(PulleyJoint3d {
            ground_anchor_a: d3r(r)?,
            ground_anchor_b: d3r(r)?,
            ratio: f32r(r)?,
            max_length: f32r(r)?,
            allow_slack: flag(r)?,
        }),
        10 | 0x8000_000a => {
            let normal_half_cone_angle = f32r(r)?;
            let plane_half_cone_angle = f32r(r)?;
            let twist_min = f32r(r)?;
            let twist_max = f32r(r)?;
            let motor = if flag(r)? {
                let target_orientation = qr(r)?;
                let target_angular_velocity = v3r(r)?;
                let swing = AngularMotorSpring3d {
                    frequency: f32r(r)?,
                    damping_ratio: f32r(r)?,
                    max_torque: f32r(r)?,
                };
                let twist = AngularMotorSpring3d {
                    frequency: f32r(r)?,
                    damping_ratio: f32r(r)?,
                    max_torque: f32r(r)?,
                };
                Some(AngularMotor3d {
                    target_orientation,
                    target_angular_velocity,
                    swing,
                    twist,
                })
            } else {
                None
            };
            SwingTwist(SwingTwistJoint3d {
                normal_half_cone_angle,
                plane_half_cone_angle,
                twist_min,
                twist_max,
                motor,
                max_friction_torque: decode_friction(r, tag)?,
            })
        }
        11 => {
            let raw_path = idr(r)?;
            let path_id = PathId::from_raw((raw_path >> 32) as u32, raw_path as u32);
            let rotation_mode =
                PathRotationMode3d::from_u8(r.u8()?).ok_or(PhysicsError::BinaryMalformed)?;
            let max_friction_force = f32r(r)?;
            let limits = decode_limit(r)?;
            let motor = match r.u8()? {
                0 => None,
                1 => Some(PathMotor3d::Velocity {
                    target_speed: f32r(r)?,
                    max_force: f32r(r)?,
                }),
                2 => Some(PathMotor3d::Position {
                    target_fraction: f32r(r)?,
                    frequency: f32r(r)?,
                    damping_ratio: f32r(r)?,
                    max_force: f32r(r)?,
                }),
                _ => return Err(PhysicsError::BinaryMalformed),
            };
            Path(PathConstraint3d {
                path_id,
                rotation_mode,
                limits,
                motor,
                max_friction_force,
            })
        }
        _ => return Err(PhysicsError::BinaryMalformed),
    })
}
pub(super) fn encode_link(w: &mut BinaryWriter<'_>, l: &Link) -> Result<(), PhysicsError> {
    idw(w, l.id.raw())?;
    let d = l.desc;
    idw(w, d.body_a.raw())?;
    idw(w, d.body_b.raw())?;
    tfw(
        w,
        Transform3 {
            p: d.frame.local_anchor_a,
            q: d.frame.local_rot_a,
        },
    )?;
    v3w(w, d.frame.local_anchor_b)?;
    qw(w, d.frame.local_rot_b)?;
    w.u8(d.collide_connected as u8)?;
    w.u8(d.break_force.is_some() as u8)?;
    if let Some(x) = d.break_force {
        f32w(w, x)?;
    }
    w.u8(d.break_torque.is_some() as u8)?;
    if let Some(x) = d.break_torque {
        f32w(w, x)?;
    }
    f32w(w, d.hertz)?;
    f32w(w, d.zeta)?;
    w.u32(d.extra_substeps)?;
    w.u32(d.extra_solver_iterations)?;
    w.u64(d.user_data)?;
    encode_joint_kind(w, d.kind)?;
    v3w(w, l.cache.linear)?;
    v3w(w, l.cache.angular)?;
    for x in l.cache.rows {
        f32w(w, x)?;
    }
    f32w(w, l.cache.phase)?;
    f32w(w, l.cache.last_h)
}
pub(super) fn decode_link(r: &mut BinaryReader<'_>) -> Result<Link, PhysicsError> {
    let id = joint_id(r)?;
    let a = body(r)?;
    let b = body(r)?;
    let ta = tfr(r)?;
    let lb = v3r(r)?;
    let qb = qr(r)?;
    let frame = JointFrame3d {
        local_anchor_a: ta.p,
        local_anchor_b: lb,
        local_rot_a: ta.q,
        local_rot_b: qb,
    };
    let collide_connected = flag(r)?;
    let break_force = (flag(r)?).then(|| f32r(r)).transpose()?;
    let break_torque = (flag(r)?).then(|| f32r(r)).transpose()?;
    let hertz = f32r(r)?;
    let zeta = f32r(r)?;
    let extra_substeps = r.u32()?;
    let extra_solver_iterations = r.u32()?;
    let user_data = r.u64()?;
    let desc = JointDesc3d {
        body_a: a,
        body_b: b,
        frame,
        collide_connected,
        break_force,
        break_torque,
        break_impulse: None,
        limit_spring: None,
        hertz,
        zeta,
        extra_substeps,
        extra_solver_iterations,
        user_data,
        kind: decode_joint_kind(r)?,
    };
    let linear = v3r(r)?;
    let angular = v3r(r)?;
    let mut rows = [0.; 7];
    for x in &mut rows {
        *x = f32r(r)?;
    }
    let phase = f32r(r)?;
    let last_h = f32r(r)?;
    check(last_h >= 0.0)?;
    Ok(Link {
        id,
        desc,
        cache: Cache {
            linear,
            angular,
            rows,
            phase,
            last_h,
        },
    })
}
fn encode_warm(w: &mut BinaryWriter<'_>, x: &Warm) -> Result<(), PhysicsError> {
    v3w(w, x.normal)?;
    v3w(w, x.slide)?;
    v3w(w, x.roll)?;
    f32w(w, x.spin)?;
    w.u32(x.count as u32)?;
    for a in x.anchors {
        for p in a {
            v3w(w, p)?;
        }
    }
    for n in x.ids {
        w.u32(n)?;
    }
    for n in x.lambda {
        f32w(w, n)?;
    }
    f32w(w, x.last_h)
}
fn decode_warm(r: &mut BinaryReader<'_>) -> Result<Warm, PhysicsError> {
    let normal = v3r(r)?;
    let slide = v3r(r)?;
    let roll = v3r(r)?;
    let spin = f32r(r)?;
    let count = r.u32()? as usize;
    if count > 4 {
        return Err(PhysicsError::BinaryMalformed);
    }
    let mut anchors = [[Vec3::ZERO; 2]; 4];
    for a in &mut anchors {
        for p in a {
            *p = v3r(r)?;
        }
    }
    let mut ids = [0; 4];
    for x in &mut ids {
        *x = r.u32()?;
    }
    let mut lambda = [0.; 4];
    for x in &mut lambda {
        *x = f32r(r)?;
    }
    let last_h = f32r(r)?;
    check(last_h >= 0.0)?;
    Ok(Warm {
        normal,
        ids,
        anchors,
        count,
        lambda,
        reported: lambda,
        bounced: false,
        slide,
        roll,
        spin,
        last_h,
        ..Warm::default()
    })
}
pub(super) fn encode_contacts(w: &mut BinaryWriter<'_>, c: &Contacts) -> Result<(), PhysicsError> {
    w.u64(c.len() as u64)?;
    for p in c.live_pairs() {
        w.u64(p.shapes[0].raw())?;
        w.u64(p.shapes[1].raw())?;
        w.u64(p.bodies[0].raw())?;
        w.u64(p.bodies[1].raw())?;
        w.u8(p.sensor.map_or(255, |x| x as u8))?;
        w.u8(p.touching as u8)?;
        w.u64(p.count as u64)?;
        for x in c.warm(p) {
            encode_warm(w, x)?;
        }
    }
    Ok(())
}
pub(super) fn decode_contacts(
    r: &mut BinaryReader<'_>,
    budget: &mut BinaryBudget,
    decoded_contacts: &mut usize,
) -> Result<Contacts, PhysicsError> {
    let l = budget.limits();
    let max_pairs = l.max_shapes.saturating_mul(l.max_shapes);
    let n = records(r, max_pairs.saturating_sub(*decoded_contacts), 42)?;
    *decoded_contacts = decoded_contacts.saturating_add(n);
    let mut out = Contacts::default();
    for _ in 0..n {
        let shapes = [shape_id(r)?, shape_id(r)?];
        let bodies = [body(r)?, body(r)?];
        let sensor = match r.u8()? {
            255 => None,
            x @ 0..=1 => Some(x as usize),
            _ => return Err(PhysicsError::BinaryMalformed),
        };
        let touching = flag(r)?;
        let nw = records(r, 8, 172)?;
        let mut warm = [Warm::default(); 8];
        for x in &mut warm[..nw] {
            *x = decode_warm(r)?;
        }
        out.push_binary(shapes, bodies, sensor, touching, &warm[..nw])?;
    }
    Ok(out)
}
pub(super) fn encode_pending(
    w: &mut BinaryWriter<'_>,
    p: &PendingEvents,
) -> Result<(), PhysicsError> {
    let (c, s) = (p.contacts(), p.sensors());
    w.u64(c.len() as u64)?;
    for e in c {
        w.u64(e.shape_a.raw())?;
        w.u64(e.shape_b.raw())?;
        w.u64(e.body_a.raw())?;
        w.u64(e.body_b.raw())?;
    }
    w.u64(s.len() as u64)?;
    for e in s {
        w.u64(e.sensor_shape.raw())?;
        w.u64(e.visitor_shape.raw())?;
        w.u64(e.sensor_body.raw())?;
        w.u64(e.visitor_body.raw())?;
    }
    Ok(())
}
pub(super) fn decode_pending(
    r: &mut BinaryReader<'_>,
    l: BinaryLimits,
) -> Result<PendingEvents, PhysicsError> {
    let n = records(r, l.max_total_bytes / 32, 32)?;
    let mut c = vec_reserve(n)?;
    for _ in 0..n {
        c.push(ContactEvent {
            shape_a: shape_id(r)?,
            shape_b: shape_id(r)?,
            body_a: body(r)?,
            body_b: body(r)?,
            kind: ContactEventKind::End,
        });
    }
    let n = records(r, l.max_total_bytes / 32, 32)?;
    let mut s = vec_reserve(n)?;
    for _ in 0..n {
        s.push(SensorEvent {
            sensor_shape: shape_id(r)?,
            visitor_shape: shape_id(r)?,
            sensor_body: body(r)?,
            visitor_body: body(r)?,
            entered: false,
        });
    }
    check(
        c.windows(2)
            .all(|e| (e[0].shape_a, e[0].shape_b) < (e[1].shape_a, e[1].shape_b))
            && s.windows(2).all(|e| {
                (e[0].sensor_shape, e[0].visitor_shape) < (e[1].sensor_shape, e[1].visitor_shape)
            }),
    )?;
    Ok(PendingEvents::from_binary(c, s))
}
pub(super) fn encode_links(w: &mut BinaryWriter<'_>, a: &[Link]) -> Result<(), PhysicsError> {
    w.u64(a.len() as u64)?;
    for x in a {
        encode_link(w, x)?;
    }
    Ok(())
}
pub(super) fn decode_links(
    r: &mut BinaryReader<'_>,
    budget: &mut BinaryBudget,
    decoded_joints: &mut usize,
) -> Result<Vec<Link>, PhysicsError> {
    let n = cumulative_records(
        r,
        decoded_joints,
        budget.limits().max_joints,
        BinaryLimitKind::Joints,
        155,
    )?;
    let mut a = vec_reserve(n)?;
    for _ in 0..n {
        a.push(decode_link(r)?);
    }
    Ok(a)
}

#[cfg(test)]
#[test]
fn passive_friction_tags_are_canonical_and_strict() {
    for (tag, kind) in [
        (3u32, JointKind3d::Revolute(Default::default())),
        (10, JointKind3d::SwingTwist(Default::default())),
    ] {
        let mut old = Vec::new();
        encode_joint_kind(&mut BinaryWriter::new(&mut old), kind).unwrap();
        assert_eq!(old.len(), if tag == 3 { 6 } else { 21 });
        assert_eq!(old[..4], tag.to_le_bytes());
        let mut bytes = old.clone();
        bytes[..4].copy_from_slice(&(tag | HAS_FRICTION_3D).to_le_bytes());
        for bad in [
            0.,
            -0.,
            -1.,
            1e-25,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            bytes.truncate(old.len());
            bytes.extend(bad.to_le_bytes());
            assert!(decode_joint_kind(&mut BinaryReader::new(&bytes)).is_err());
        }
        bytes.truncate(old.len());
        bytes.extend(2.5f32.to_le_bytes());
        for end in old.len()..bytes.len() {
            assert!(decode_joint_kind(&mut BinaryReader::new(&bytes[..end])).is_err());
        }
        let decoded = decode_joint_kind(&mut BinaryReader::new(&bytes)).unwrap();
        let mut roundtrip = Vec::new();
        encode_joint_kind(&mut BinaryWriter::new(&mut roundtrip), decoded).unwrap();
        assert_eq!(bytes, roundtrip);
    }
    for tag in [0, 1, 2, 4, 5, 6, 7, 8, 9, 11, 12, 0x4000_0003] {
        let mut bytes = [0; 128];
        bytes[..4].copy_from_slice(&(tag | HAS_FRICTION_3D).to_le_bytes());
        assert!(decode_joint_kind(&mut BinaryReader::new(&bytes)).is_err());
    }
}
