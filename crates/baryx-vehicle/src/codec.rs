//! One stateless codec per position precision, shared by every vehicle in a world.
use crate::{
    constraint::{Binding, Kind, VehicleConstraint},
    state::{Controls, FrameCodec},
    *,
};
use alloc::{sync::Arc, vec::Vec};
use baryx_3d::{
    BackFaceMode, BodyId, CollisionFilter, DecodedConstraint3d, Quat, UserConstraintCodec3d, Vec3,
    WorldPos3,
};
use baryx_foundation::{
    binary::{BinaryReader as Reader, BinaryWriter as Writer},
    fp_guard::DeterministicFpGuard,
};
use core::{any::Any, marker::PhantomData};

/// Register once before encoding or decoding a world, including an empty receiver.
/// If the world was saved between vehicle preparation and stepping on articulated
/// support, reconnect the decoded world's support handles with
/// [`VehicleController3d::restore_prepared_supports`] before stepping.
#[derive(Default)]
pub struct VehicleCodec3d<P = Vec3>(PhantomData<P>);

impl<P: WorldPos3 + 'static> VehicleCodec3d<P> {
    const PRECISION: u8 = if P::IS_F64 { 0x80 } else { 0x00 };

    fn decode(bytes: &[u8]) -> Result<VehicleConstraint<P>> {
        let _fp = DeterministicFpGuard::enter();
        let mut r = Reader::new(bytes);
        let block_order = r.u32()?;
        let chassis = BodyId::from_raw(r.u32()?, r.u32()?);
        require(!chassis.is_null())?;
        // Original VEH3 blocks used only the kind (bits 6..7 == 0). Keep f32
        // wire-identical to v1 (`0x00`), tag f64 payloads with `0x80`, and
        // check the tag independently of the enclosing world header.
        let tag = r.u8()?;
        let precision = tag & 0xc0;
        require(precision == Self::PRECISION)?;
        let (kind, desc, controls) = match tag & 0x3f {
            0 => (Kind::Car, VehicleDesc3d::read(&mut r)?, Controls::Car),
            1 => {
                let d = MotorcycleDesc3d::read(&mut r)?;
                (
                    Kind::Motorcycle(Arc::new(d)),
                    d.vehicle()?,
                    Controls::Motorcycle(Default::default(), Default::default()),
                )
            }
            2 => {
                let d = TrackedVehicleDesc3d::read(&mut r)?;
                (
                    Kind::Tracked(Arc::new(d)),
                    d.vehicle()?,
                    Controls::Tracked(Default::default()),
                )
            }
            _ => return Err(PhysicsError::InvalidParameter),
        };
        let (binding, drive) = Binding::new(block_order, chassis, kind, desc)?;
        let (frame, pairs) = FrameCodec::<P>::new(binding.config, &binding.desc, controls)
            .decode(r.bytes(r.remaining())?)?;
        let mut block = binding.block(frame, drive);
        block.pairs.extend(pairs);
        Ok(block)
    }
}
impl<P: WorldPos3 + 'static> UserConstraintCodec3d for VehicleCodec3d<P> {
    fn codec_id(&self) -> u32 {
        u32::from_le_bytes(*b"VEH3")
    }
    fn schema_version(&self) -> u32 {
        1
    }
    fn validate_payload(&self, bytes: &[u8]) -> Result {
        Self::decode(bytes).map(drop)
    }
    fn encode_payload(&self, object: &dyn Any, out: &mut Vec<u8>) -> Result<bool> {
        let Some(c) = object.downcast_ref::<VehicleConstraint<P>>() else {
            return Ok(false);
        };
        let b = &c.binding;
        let mut w = Writer::new(out);
        w.u32(b.block_order)?;
        w.u32(b.chassis.index)?;
        w.u32(b.chassis.generation)?;
        let precision = Self::PRECISION;
        match &b.kind {
            Kind::Car => {
                w.u8(precision)?;
                b.desc.write(&mut w)?;
            }
            Kind::Motorcycle(d) => {
                w.u8(precision | 1)?;
                d.write(&mut w)?;
            }
            Kind::Tracked(d) => {
                w.u8(precision | 2)?;
                d.write(&mut w)?;
            }
        }
        FrameCodec::new(b.config, &b.desc, c.frame.controls).visit(&c.frame, &c.pairs, |x| {
            out.extend_from_slice(&x.to_le_bytes())
        });
        Ok(true)
    }
    fn decode_payload(&self, bodies: &[BodyId], bytes: &[u8]) -> Result<DecodedConstraint3d> {
        let c = Self::decode(bytes)?;
        require(bodies == [c.binding.chassis])?;
        Ok(DecodedConstraint3d::new(c))
    }
    fn decode_world_payload(
        &self,
        bodies: &[BodyId],
        bytes: &[u8],
        is_f64: bool,
    ) -> Result<DecodedConstraint3d> {
        require(P::IS_F64 == is_f64)?;
        let c = Self::decode(bytes)?;
        require(bodies == [c.binding.chassis])?;
        Ok(DecodedConstraint3d::new(c))
    }
}

trait Wire: Sized {
    fn write(&self, w: &mut Writer<'_>) -> Result;
    fn read(r: &mut Reader<'_>) -> Result<Self>;
}
macro_rules! scalar {
    ($ty:ty, $method:ident) => {
        impl Wire for $ty {
            fn write(&self, w: &mut Writer<'_>) -> Result {
                w.$method(*self)
            }
            fn read(r: &mut Reader<'_>) -> Result<Self> {
                r.$method()
            }
        }
    };
}
scalar!(u8, u8);
scalar!(u32, u32);
scalar!(f32, finite_f32);
impl Wire for usize {
    fn write(&self, w: &mut Writer<'_>) -> Result {
        w.u32(u32::try_from(*self).map_err(|_| PhysicsError::CapacityExceeded)?)
    }
    fn read(r: &mut Reader<'_>) -> Result<Self> {
        Ok(r.u32()? as usize)
    }
}
impl Wire for bool {
    fn write(&self, w: &mut Writer<'_>) -> Result {
        w.u8(u8::from(*self))
    }
    fn read(r: &mut Reader<'_>) -> Result<Self> {
        let x = r.u8()?;
        require(x <= 1)?;
        Ok(x != 0)
    }
}
impl<T: Wire> Wire for Option<T> {
    fn write(&self, w: &mut Writer<'_>) -> Result {
        self.is_some().write(w)?;
        if let Some(x) = self {
            x.write(w)?;
        }
        Ok(())
    }
    fn read(r: &mut Reader<'_>) -> Result<Self> {
        bool::read(r)?.then(|| T::read(r)).transpose()
    }
}
// Restrict collection lengths before allocating. Unbounded curves and surface
// tables are still bounded by the bytes remaining in the payload.
trait ListItem: Wire {
    const MAX_COUNT: usize;
}
impl ListItem for WheelDesc3d {
    const MAX_COUNT: usize = desc::MAX_WHEELS;
}
impl ListItem for AntiRollBarDesc {
    const MAX_COUNT: usize = desc::MAX_WHEELS / 2;
}
impl ListItem for DifferentialDesc {
    const MAX_COUNT: usize = desc::MAX_WHEELS;
}
impl ListItem for f32 {
    const MAX_COUNT: usize = u8::MAX as usize;
}
impl ListItem for TorquePoint {
    const MAX_COUNT: usize = usize::MAX;
}
impl ListItem for VehicleSurface3d {
    const MAX_COUNT: usize = usize::MAX;
}
impl<T: ListItem> Wire for Vec<T> {
    fn write(&self, w: &mut Writer<'_>) -> Result {
        self.len().write(w)?;
        for x in self {
            x.write(w)?;
        }
        Ok(())
    }
    fn read(r: &mut Reader<'_>) -> Result<Self> {
        // Every list element has at least one 32-bit field. Grow only as records decode.
        let n = usize::read(r)?;
        require(n <= T::MAX_COUNT && n <= r.remaining() / 4)?;
        let mut items = Vec::new();
        for _ in 0..n {
            items.push(T::read(r)?);
        }
        Ok(items)
    }
}
impl Wire for Arc<VehicleSurfaceTable3d> {
    fn write(&self, w: &mut Writer<'_>) -> Result {
        self.entries.write(w)?;
        self.fallback.write(w)
    }
    fn read(r: &mut Reader<'_>) -> Result<Self> {
        Ok(Arc::new(VehicleSurfaceTable3d::from_sorted(
            Vec::read(r)?,
            VehicleSurface3d::read(r)?,
        )?))
    }
}
impl Wire for [Option<WheelDesc3d>; desc::MAX_WHEELS] {
    fn write(&self, w: &mut Writer<'_>) -> Result {
        for wheel in self {
            wheel.write(w)?;
        }
        Ok(())
    }
    fn read(r: &mut Reader<'_>) -> Result<Self> {
        let mut wheels = [None; desc::MAX_WHEELS];
        for wheel in &mut wheels {
            *wheel = Option::read(r)?;
        }
        Ok(wheels)
    }
}
// The field list defines the wire order in both directions. Missing fields fail to compile.
macro_rules! record {
    ($ty:ident { $($field:ident),+ $(,)? }) => {
        impl Wire for $ty {
            fn write(&self, w: &mut Writer<'_>) -> Result {
                $(self.$field.write(w)?;)+
                Ok(())
            }
            fn read(r: &mut Reader<'_>) -> Result<Self> {
                Ok(Self { $($field: Wire::read(r)?,)+ })
            }
        }
    };
}
record!(Vec3 { x, y, z });
record!(Quat { x, y, z, w });
record!(CollisionFilter {
    memberships,
    filters
});

macro_rules! tagged {
    ($ty:ident { $($tag:literal => $variant:ident $( { $($field:ident),+ } )?),+ $(,)? }) => {
        impl Wire for $ty {
            fn write(&self, w: &mut Writer<'_>) -> Result {
                match self {
                    $(Self::$variant $( { $($field),+ } )? => {
                        w.u8($tag)?;
                        $( $($field.write(w)?;)+ )?
                    }),+
                }
                Ok(())
            }
            fn read(r: &mut Reader<'_>) -> Result<Self> {
                Ok(match r.u8()? {
                    $($tag => Self::$variant $( { $($field: Wire::read(r)?),+ } )?,)+
                    _ => return Err(PhysicsError::InvalidParameter),
                })
            }
        }
    };
}
tagged!(WheelProbeMode { 0 => Raycast, 1 => SphereCast, 2 => CylinderCast });
tagged!(BackFaceMode { 0 => IgnoreBackFaces, 1 => CollideWithBackFaces });
tagged!(TransmissionMode { 0 => Automatic, 1 => Manual });
tagged!(SpringSettings {
    0 => Rates { stiffness, bump_damping, rebound_damping },
    1 => EffectiveFrequency { frequency_hz, damping_ratio },
    2 => Frequency { frequency_hz, damping_ratio, sprung_mass },
});
tagged!(DifferentialKind { 0 => Open, 1 => LimitedSlip { max_bias_ratio }, 2 => Locked });
tagged!(SteeringSettings { 0 => Direct { max_angle }, 1 => Ackermann { max_angle, wheelbase } });
record!(SuspensionSettings {
    spring,
    rest_length,
    min_length,
    max_length,
    preload,
    bump_stop_compliance,
});
record!(SlipCurve {
    peak,
    peak_slip,
    slide_slip,
    sliding,
});
record!(TireSettings {
    longitudinal,
    lateral,
    friction,
    longitudinal_stiffness,
    lateral_stiffness,
    static_speed,
    load_sensitivity,
    reference_load,
    pneumatic_trail,
});
record!(AeroSettings {
    drag_coefficient,
    downforce_coefficient,
    frontal_area,
    air_density,
    pressure_center_local,
});
record!(SelfRightingSettings {
    enabled,
    trigger_angle,
    max_speed,
    torque,
    damping,
});
record!(WheelDesc3d {
    suspension_direction,
    steering_axis,
    orientation,
    force_point,
    shoulder_radius,
    probe_radius,
    probe_clearance,
    angular_damping,
    mount,
    radius,
    width,
    inertia,
    probe,
    suspension,
    tire,
    steer,
    brake_torque,
    handbrake_torque,
});
record!(AntiRollBarDesc {
    left,
    right,
    stiffness,
});
record!(DifferentialDesc {
    left,
    right,
    kind,
    torque_share,
});
record!(TorquePoint { rpm, torque });
record!(EngineSettings {
    inertia,
    angular_damping,
    clutch_strength,
    idle_rpm,
    redline_rpm,
    torque_curve,
});
record!(TransmissionSettings {
    auto_reverse,
    mode,
    forward_ratios,
    reverse_ratio,
    final_drive,
    upshift_rpm,
    downshift_rpm,
    shift_interval,
});
record!(VehicleDesc3d {
    surface_table,
    air_control,
    center_bias_ratio,
    min_support_dot,
    max_pitch_roll_angle,
    gravity_override,
    probe_skip_ticks,
    wheels,
    anti_roll_bars,
    differentials,
    engine,
    transmission,
    steering,
    probe_filter,
    probe_back_face_mode,
    aero,
    self_righting,
    rubble_mass_ratio_threshold,
    min_solver_substeps,
    max_wheel_impulse,
});
record!(MotorcycleDesc3d {
    front,
    rear,
    probe_filter,
    gravity_override,
    probe_skip_ticks,
    drive_torque,
    max_angular_velocity,
    max_steer_angle,
    max_lean_angle,
    crash_angle,
    lean_stiffness,
    lean_damping,
    max_lean_torque,
    lean_response_time,
    counter_steer,
});
record!(TrackedVehicleDesc3d {
    wheels,
    reduction,
    longitudinal_grip,
    synchronize,
    roadwheels_per_side,
    track_width,
    track_length,
    roadwheel,
    drive_torque,
    max_angular_velocity,
    lateral_grip,
    probe_filter,
    gravity_override,
    probe_skip_ticks,
});
record!(AirControl3d {
    pitch_torque,
    roll_torque,
    yaw_torque,
    max_angular_speed,
    enabled,
});
record!(VehicleSurface3d {
    material_id,
    longitudinal_grip,
    lateral_grip,
    rolling_resistance,
    viscous_drag,
    sinkage,
    effect_id,
});

#[cfg(all(test, feature = "f64-world"))]
#[test]
fn precision_tags_and_legacy_world_context_are_checked_independently() {
    fn check<P: WorldPos3 + 'static, Q: WorldPos3 + 'static>() {
        let body = BodyId::from_raw(0, 1);
        let desc = VehicleDesc3d::new(alloc::vec![WheelDesc3d::new(Vec3::ZERO)]);
        let (binding, drive) = Binding::new(1, body, Kind::Car, desc).unwrap();
        let frame = crate::state::Frame::<P>::new(binding.desc.engine.idle_rpm);
        let block = binding.block(frame, drive);
        let codec = VehicleCodec3d::<P>::default();
        let other = VehicleCodec3d::<Q>::default();
        let mut bytes = Vec::new();
        assert!(codec.encode_payload(&block, &mut bytes).unwrap());
        codec.validate_payload(&bytes).unwrap();
        assert!(other.validate_payload(&bytes).is_err());
        assert!(
            other
                .decode_world_payload(&[body], &bytes, Q::IS_F64)
                .is_err()
        );
        assert_eq!(bytes[12], if P::IS_F64 { 0x80 } else { 0x00 });
        assert!(
            codec
                .decode_world_payload(&[body], &bytes, Q::IS_F64)
                .is_err()
        );
        codec
            .decode_world_payload(&[body], &bytes, P::IS_F64)
            .unwrap();
        assert!(
            other
                .decode_world_payload(&[body], &bytes, P::IS_F64)
                .is_err()
        );
        for tag in [0x40, 0xc0] {
            bytes[12] = tag;
            assert!(codec.validate_payload(&bytes).is_err());
            assert!(
                codec
                    .decode_world_payload(&[body], &bytes, P::IS_F64)
                    .is_err()
            );
        }
    }
    check::<Vec3, baryx_3d::DVec3>();
    check::<baryx_3d::DVec3, Vec3>();
}

#[test]
fn surface_wire_order_is_canonical() {
    let entry = |material_id| VehicleSurface3d {
        material_id,
        ..Default::default()
    };
    let table =
        Arc::new(VehicleSurfaceTable3d::new(alloc::vec![entry(7), entry(2)], entry(0)).unwrap());
    let mut bytes = Vec::new();
    table.write(&mut Writer::new(&mut bytes)).unwrap();
    let decoded = Arc::<VehicleSurfaceTable3d>::read(&mut Reader::new(&bytes)).unwrap();
    assert_eq!(decoded.entries, [entry(2), entry(7)]);
    let mut encoded = Vec::new();
    decoded.write(&mut Writer::new(&mut encoded)).unwrap();
    assert_eq!(encoded, bytes);
    bytes.clear();
    let mut writer = Writer::new(&mut bytes);
    alloc::vec![entry(7), entry(2)].write(&mut writer).unwrap();
    entry(0).write(&mut writer).unwrap();
    assert!(Arc::<VehicleSurfaceTable3d>::read(&mut Reader::new(&bytes)).is_err());
}

#[test]
fn veh3_rejects_nonphysical_and_noncanonical_frame_words() {
    let body = BodyId::from_raw(0, 1);
    let desc = VehicleDesc3d::new(alloc::vec![WheelDesc3d::new(Vec3::ZERO)]);
    let (binding, drive) = Binding::new(1, body, Kind::Car, desc).unwrap();
    let mut frame = crate::state::Frame::<Vec3>::new(binding.desc.engine.idle_rpm);
    frame.wheels[0].grounded = true;
    frame.wheels[0].contact_body = Some(BodyId::from_raw(1, 1));
    frame.wheels[0].shape_id = Some(baryx_3d::ShapeId::from_raw(0, 1));
    frame.wheels[0].contact_normal = Vec3::Y;
    frame.corners[0].alignment = 1.;
    frame.corners[0].reference_speed = 1.;
    frame.corners[0].forward = Vec3::Z;
    frame.corners[0].right = Vec3::X;
    let mut block = binding.block(frame, drive);
    let codec = VehicleCodec3d::<Vec3>::default();
    let encode = |c: &VehicleConstraint<Vec3>| {
        let mut out = Vec::new();
        assert!(codec.encode_payload(c, &mut out).unwrap());
        out
    };
    let valid = encode(&block);
    let decoded = VehicleCodec3d::<Vec3>::decode(&valid).unwrap();
    assert_eq!(encode(&decoded), valid);
    let original = block.frame.clone();
    for i in 0..10 {
        block.frame.clone_from(&original);
        let f = &mut block.frame;
        match i {
            0 => f.setup.chassis.linear.x = -1.,
            1 => f.setup.chassis.angular.xx = -1.,
            2 => f.corners[0].ground.angular.xy = 1.,
            3 => f.wheels[0].contact_normal = Vec3::Y * 2.,
            4 => f.wheels[0].world_wheel_transform.q.w = 0.,
            5 => f.drivetrain.engine_rpm = 1e9,
            6 => f.setup.previous_rpm = 1e9,
            7 => f.setup.roll_axis = Vec3::X * 2.,
            8 => f.corners[0].right = Vec3::X * 2.,
            _ => {
                f.setup.chassis.angular = baryx_3d::SymMat3 {
                    xx: 1.,
                    yy: 1.,
                    zz: 1.,
                    xy: -0.9,
                    xz: -0.9,
                    yz: -0.9,
                }
            }
        }
        assert_eq!(
            codec.validate_payload(&encode(&block)),
            Err(PhysicsError::InvalidParameter),
            "case {i}"
        );
    }
    for raw in [1u32, (-0.0f32).to_bits()] {
        let mut bad = valid.clone();
        // Skip the extension words and mutate the mesh quaternion's x component.
        let offset = bad.len() - 4 * (7 + 4);
        bad[offset..offset + 4].copy_from_slice(&raw.to_le_bytes());
        assert_eq!(
            codec.validate_payload(&bad),
            Err(PhysicsError::InvalidParameter)
        );
    }
}

#[cfg(test)]
fn coupled_supports(n: usize, correlation: f32) -> VehicleConstraint<Vec3> {
    use crate::mobility::{LinkPair, LinkSupport};
    let desc = VehicleDesc3d::new(alloc::vec![WheelDesc3d::new(Vec3::ZERO);n]);
    let (binding, drive) = Binding::new(1, BodyId::from_raw(0, 1), Kind::Car, desc).unwrap();
    let mut frame = crate::state::Frame::<Vec3>::new(binding.desc.engine.idle_rpm);
    let identity = core::array::from_fn(|i| core::array::from_fn(|j| if i == j { 1. } else { 0. }));
    for i in 0..n {
        frame.wheels[i].grounded = true;
        frame.wheels[i].contact_body = Some(BodyId::from_raw(1, 2));
        frame.wheels[i].shape_id = Some(baryx_3d::ShapeId::from_raw(i as u32, 1));
        frame.wheels[i].contact_normal = Vec3::Y;
        frame.corners[i].alignment = 1.;
        frame.corners[i].reference_speed = 1.;
        frame.corners[i].forward = Vec3::Z;
        frame.corners[i].right = Vec3::X;
        frame.links[i] = Some(LinkSupport {
            id: None,
            inverse: identity,
        });
    }
    let mut block = binding.block(frame, drive);
    for i in 0..n {
        for j in 0..i {
            block.pairs.push(LinkPair {
                wheels: [i, j],
                cross: identity.map(|row| row.map(|x| x * correlation)),
            });
        }
    }
    block
}

#[cfg(test)]
fn validate_encoded(block: &VehicleConstraint<Vec3>) -> Result {
    let codec = VehicleCodec3d::<Vec3>::default();
    let mut bytes = Vec::new();
    codec.encode_payload(block, &mut bytes).unwrap();
    codec.validate_payload(&bytes)
}

#[test]
fn veh3_rejects_indefinite_and_asymmetric_link_responses() {
    let mut block = coupled_supports(2, 0.);
    validate_encoded(&block).unwrap();
    let identity = block.frame.links[0].unwrap().inverse;
    for entries in [&[(7usize, -1f32)][..], &[(1, 0.1)], &[(1, 2.), (6, 2.)]] {
        let mut m = identity;
        for &(index, x) in entries {
            m[index / 6][index % 6] = x;
        }
        block.frame.links[0].as_mut().unwrap().inverse = m;
        assert!(validate_encoded(&block).is_err());
    }
    for symmetric in [false, true] {
        let mut m = [[0.; 6]; 6];
        m[0][0] = 1_048_576.;
        m[1][2] = 1.;
        if symmetric {
            m[2][1] = 1.;
        }
        block.frame.links[0].as_mut().unwrap().inverse = m;
        assert!(validate_encoded(&block).is_err());
        // Exercise normalization also when neither of the small axes is locked.
        m[1][1] = 0.25;
        m[2][2] = 0.25;
        block.frame.links[0].as_mut().unwrap().inverse = m;
        assert!(validate_encoded(&block).is_err());
    }
}

#[test]
fn veh3_requires_passivity_of_the_entire_link_system() {
    assert!(validate_encoded(&coupled_supports(2, -2.)).is_err());
    // Every pair is passive, but the collective eigenvalue 1 + 2*r is negative.
    validate_encoded(&coupled_supports(2, -0.75)).unwrap();
    assert!(validate_encoded(&coupled_supports(3, -0.75)).is_err());
    validate_encoded(&coupled_supports(3, -0.5)).unwrap();
    let mut block = coupled_supports(2, 0.);
    block.pairs[0].cross[1][5] = -1.;
    validate_encoded(&block).unwrap();
    block.pairs[0].cross[1][5] = -1.01;
    assert!(validate_encoded(&block).is_err());
}
