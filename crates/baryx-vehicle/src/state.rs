use crate::mobility::{LinkPair, LinkSupport, Mobility, validate_coupled, validate_response};
use alloc::vec::Vec;
use baryx_3d::{ShapeId, SymMat3};
use core::marker::PhantomData;

use baryx_3d::{BodyId, BodyPose3d, DVec3, PhysicsError, Quat, Vec3, WorldPos3};
use baryx_foundation::math::{flush_subnormal_f32, flush_subnormal_f64_eps};

use crate::{
    Gear, MotorcycleInput3d, Result, TrackedVehicleInput3d, VehicleInput, desc::MAX_WHEELS, finite,
    motorcycle::Lean, require,
};

/// Contact, suspension and mesh pose sampled for one virtual wheel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelState3d<P = Vec3> {
    /// Whether the probe found a supporting surface.
    pub grounded: bool,
    /// Witness on the surface, in world position precision. Zero while airborne.
    pub contact_point: P,
    /// Unit normal pointing away from the surface. Zero while airborne.
    pub contact_normal: Vec3,
    /// Rigid owner or articulation callback handle. Resolve a link via the world's
    /// resolve_query_target lookup on shape_id, since the callback handle identifies the tree.
    pub contact_body: Option<BodyId>,
    /// Fixture and subshape used for this contact.
    pub shape_id: Option<ShapeId>,
    /// Child, triangle or terrain cell identifier.
    pub subshape_id: u32,
    /// Surface key, retained on the lift-off tick.
    pub material_id: u32,
    /// Effect selector, retained on the lift-off tick.
    pub effect_id: u32,
    /// Prior tick contact for rollback-safe feedback.
    pub was_grounded: bool,
    /// Prior tick bump stop state.
    pub was_bottomed: bool,
    /// Prior tick slip threshold state.
    pub was_slipping: bool,
    /// Combined tire and road friction before directional multipliers.
    pub friction: f32,
    /// Peak longitudinal and lateral grip per unit load.
    pub grip: [f32; 2],
    /// Clamped hardpoint-to-center length in metres.
    pub suspension_length: f32,
    /// Metres shorter than the rest length. Includes travel into the bump stop.
    pub compression: f32,
    /// Accumulated inelastic stop impulse in N s.
    pub bump_impulse: f32,
    /// Normal load in newtons, including damping, bump stop and anti-roll transfer.
    pub suspension_force: f32,
    /// Signed longitudinal slip ratio. Positive means the tire is driving forward.
    pub longitudinal_slip: f32,
    /// Lateral slip angle in radians. Positive means a slide toward the wheel's right.
    pub lateral_slip: f32,
    /// Spin speed in rad/s. Positive corresponds to forward rolling.
    pub angular_velocity: f32,
    /// Steer angle in radians.
    pub steer_angle: f32,
    /// Spin angle in radians, wrapped to within one turn of zero.
    pub spin_angle: f32,
    /// Longitudinal component of the tire force in newtons.
    pub longitudinal_force: f32,
    /// Lateral component of the tire force in newtons.
    pub lateral_force: f32,
    /// Self-aligning torque about the steering axis in N·m (from pneumatic trail or custom tire
    /// force callback). Zero by default.
    pub aligning_torque: f32,
    /// Mesh pose for a wheel with its axle on mesh-local +Y, like [baryx_3d::Cylinder3d].
    pub world_wheel_transform: BodyPose3d<P>,
}

impl<P: WorldPos3> Default for WheelState3d<P> {
    fn default() -> Self {
        Self {
            grounded: false,
            contact_point: P::default(),
            contact_normal: Vec3::ZERO,
            contact_body: None,
            shape_id: None,
            subshape_id: 0,
            material_id: 0,
            effect_id: 0,
            was_grounded: false,
            was_bottomed: false,
            was_slipping: false,
            friction: 0.,
            grip: [0.; 2],
            suspension_length: 0.0,
            compression: 0.0,
            bump_impulse: 0.,
            suspension_force: 0.0,
            longitudinal_slip: 0.0,
            lateral_slip: 0.0,
            angular_velocity: 0.0,
            steer_angle: 0.0,
            spin_angle: 0.0,
            longitudinal_force: 0.0,
            lateral_force: 0.0,
            aligning_torque: 0.0,
            world_wheel_transform: BodyPose3d::new(P::default(), Quat::IDENTITY),
        }
    }
}

/// Transmission selection and engine speed after the last vehicle tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrivetrainState {
    /// Current gear, including the selected forward ratio in automatic mode.
    pub gear: Gear,
    /// Engine speed in revolutions per minute.
    pub engine_rpm: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Controls {
    Car,
    Motorcycle(MotorcycleInput3d, Lean),
    Tracked(TrackedVehicleInput3d),
}

// Shared bound for probe overtravel, reconciliation and detached state.
pub(crate) const MAX_COMPRESSION: f32 = 1.0e6;
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Setup {
    pub dt: f32,
    pub push_limit: f32,
    pub drive_active: f32,
    pub shaft_left: f32,
    pub shaft_right: f32,
    pub cone_error: f32,
    pub lean_spring: f32,
    pub lean_damping: f32,
    pub lean_limit: f32,
    pub clutch: f32,
    pub previous_rpm: f32,
    pub belt_left: f32,
    pub belt_right: f32,
    pub roll_axis: Vec3,
    pub cone_axis: Vec3,
    pub gravity_delta: Vec3,
    pub chassis: Mobility,
}
impl Setup {
    fn words(self) -> [u32; 31] {
        [
            self.dt,
            self.push_limit,
            self.drive_active,
            self.shaft_left,
            self.shaft_right,
            self.cone_error,
            self.lean_spring,
            self.lean_damping,
            self.lean_limit,
            self.clutch,
            self.previous_rpm,
            self.belt_left,
            self.belt_right,
            self.roll_axis.x,
            self.roll_axis.y,
            self.roll_axis.z,
            self.cone_axis.x,
            self.cone_axis.y,
            self.cone_axis.z,
            self.gravity_delta.x,
            self.gravity_delta.y,
            self.gravity_delta.z,
            self.chassis.linear.x,
            self.chassis.linear.y,
            self.chassis.linear.z,
            self.chassis.angular.xx,
            self.chassis.angular.yy,
            self.chassis.angular.zz,
            self.chassis.angular.xy,
            self.chassis.angular.xz,
            self.chassis.angular.yz,
        ]
        .map(bits)
    }
    fn read<I: Iterator<Item = u32>>(reader: &mut Reader<I>) -> Result<Self> {
        Ok(Self {
            dt: reader.scalar()?,
            push_limit: reader.scalar()?,
            drive_active: reader.scalar()?,
            shaft_left: reader.scalar()?,
            shaft_right: reader.scalar()?,
            cone_error: reader.scalar()?,
            lean_spring: reader.scalar()?,
            lean_damping: reader.scalar()?,
            lean_limit: reader.scalar()?,
            clutch: reader.scalar()?,
            previous_rpm: reader.scalar()?,
            belt_left: reader.scalar()?,
            belt_right: reader.scalar()?,
            roll_axis: reader.vector()?,
            cone_axis: reader.vector()?,
            gravity_delta: reader.vector()?,
            chassis: reader.mobility()?,
        })
    }
}
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Corner {
    // A wake request, independent of the stored mobility of a passive deck.
    pub dynamic: f32,
    pub alignment: f32,
    pub compression: f32,
    pub load: f32,
    pub stiffness: f32,
    pub bump: f32,
    pub rebound: f32,
    pub stop: f32,
    pub brake: f32,
    pub brake_used: f32,
    pub reference_speed: f32,
    pub blend: f32,
    pub warm: f32,
    pub arm: Vec3,
    pub ground_arm: Vec3,
    pub prescribed: Vec3,
    pub forward: Vec3,
    pub right: Vec3,
    pub ground: Mobility,
}
impl Corner {
    fn words(self) -> [u32; 37] {
        [
            self.dynamic,
            self.alignment,
            self.compression,
            self.load,
            self.stiffness,
            self.bump,
            self.rebound,
            self.stop,
            self.brake,
            self.brake_used,
            self.reference_speed,
            self.blend,
            self.warm,
            self.arm.x,
            self.arm.y,
            self.arm.z,
            self.ground_arm.x,
            self.ground_arm.y,
            self.ground_arm.z,
            self.prescribed.x,
            self.prescribed.y,
            self.prescribed.z,
            self.forward.x,
            self.forward.y,
            self.forward.z,
            self.right.x,
            self.right.y,
            self.right.z,
            self.ground.linear.x,
            self.ground.linear.y,
            self.ground.linear.z,
            self.ground.angular.xx,
            self.ground.angular.yy,
            self.ground.angular.zz,
            self.ground.angular.xy,
            self.ground.angular.xz,
            self.ground.angular.yz,
        ]
        .map(bits)
    }
    fn read<I: Iterator<Item = u32>>(reader: &mut Reader<I>) -> Result<Self> {
        Ok(Self {
            dynamic: reader.scalar()?,
            alignment: reader.scalar()?,
            compression: reader.scalar()?,
            load: reader.scalar()?,
            stiffness: reader.scalar()?,
            bump: reader.scalar()?,
            rebound: reader.scalar()?,
            stop: reader.scalar()?,
            brake: reader.scalar()?,
            brake_used: reader.scalar()?,
            reference_speed: reader.scalar()?,
            blend: reader.scalar()?,
            warm: reader.scalar()?,
            arm: reader.vector()?,
            ground_arm: reader.vector()?,
            prescribed: reader.vector()?,
            forward: reader.vector()?,
            right: reader.vector()?,
            ground: reader.mobility()?,
        })
    }
}
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct CornerExt {
    pub rubble_attenuation: f32,
    pub custom_tire_active: f32,
    pub custom_long_impulse: f32,
    pub custom_lat_impulse: f32,
    pub custom_ref_suspension_impulse: f32,
    pub custom_aligning_torque: f32,
}

impl CornerExt {
    fn words(self, aligning_torque: f32) -> [u32; EXT_WHEEL_WORDS] {
        [
            self.rubble_attenuation,
            self.custom_tire_active,
            self.custom_long_impulse,
            self.custom_lat_impulse,
            self.custom_ref_suspension_impulse,
            self.custom_aligning_torque,
            aligning_torque,
        ]
        .map(bits)
    }

    fn read<I: Iterator<Item = u32>>(reader: &mut Reader<I>) -> Result<(Self, f32)> {
        let mut canonical = || -> Result<(u32, f32)> {
            let raw = reader.word()?;
            let val = f32::from_bits(raw);
            finite(val.is_finite())?;
            require(raw == bits(val))?;
            Ok((raw, val))
        };
        let (_, rubble_attenuation) = canonical()?;
        let (_, custom_tire_active) = canonical()?;
        let (long_bits, custom_long_impulse) = canonical()?;
        let (lat_bits, custom_lat_impulse) = canonical()?;
        let (ref_bits, custom_ref_suspension_impulse) = canonical()?;
        let (custom_mz_bits, custom_aligning_torque) = canonical()?;
        let (_, aligning_torque) = canonical()?;
        let ext = Self {
            rubble_attenuation,
            custom_tire_active,
            custom_long_impulse,
            custom_lat_impulse,
            custom_ref_suspension_impulse,
            custom_aligning_torque,
        };
        require(
            (0.0..=1.0).contains(&ext.rubble_attenuation)
                && (ext.custom_tire_active == 0.0 || ext.custom_tire_active == 1.0)
                && ext.custom_long_impulse >= 0.0
                && ext.custom_lat_impulse >= 0.0
                && ext.custom_ref_suspension_impulse >= 0.0
                && (ext.custom_tire_active == 1.0
                    || (long_bits == 0 && lat_bits == 0 && ref_bits == 0 && custom_mz_bits == 0)),
        )?;
        Ok((ext, aligning_torque))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Frame<P> {
    pub setup: Setup,
    pub corners: [Corner; MAX_WHEELS],
    pub ext_corners: [CornerExt; MAX_WHEELS],
    pub links: [Option<LinkSupport>; MAX_WHEELS],
    pub excluded: [Option<BodyId>; 4],
    pub controls: Controls,
    pub wheels: [WheelState3d<P>; MAX_WHEELS],
    pub drivetrain: DrivetrainState,
    pub shift_time: f32,
    pub prepared_tick: Option<u64>,
}

impl<P: WorldPos3> Frame<P> {
    pub fn new(idle_rpm: f32) -> Self {
        Self {
            setup: Default::default(),
            corners: [Corner::default(); MAX_WHEELS],
            ext_corners: [CornerExt::default(); MAX_WHEELS],
            links: [None; MAX_WHEELS],
            excluded: [None; 4],
            controls: Controls::Car,
            wheels: [WheelState3d::default(); MAX_WHEELS],
            drivetrain: DrivetrainState {
                gear: Gear::Forward(1),
                engine_rpm: idle_rpm,
            },
            shift_time: 0.0,
            prepared_tick: None,
        }
    }
}

const EXT_WHEEL_WORDS: usize = 7;

/// Versioned vehicle state codec used by the custom-constraint BARYXWLD payload.
pub(crate) struct FrameCodec<P> {
    pub config: [u8; 32],
    controls: Controls,
    gear_count: usize,
    wheel_count: usize,
    idle_rpm: f32,
    redline_rpm: f32,
    marker: PhantomData<P>,
}

impl<P: WorldPos3> FrameCodec<P> {
    pub(crate) fn new(config: [u8; 32], desc: &crate::VehicleDesc3d, controls: Controls) -> Self {
        Self {
            config,
            controls,
            gear_count: desc.transmission.forward_ratios.len(),
            wheel_count: desc.wheels.len(),
            idle_rpm: desc.engine.idle_rpm,
            redline_rpm: desc.engine.redline_rpm,
            marker: PhantomData,
        }
    }
    // Hash and write the exact same word stream without a temporary byte buffer.
    pub(crate) fn visit(&self, frame: &Frame<P>, pairs: &[LinkPair], mut emit: impl FnMut(u32)) {
        for word in self.config.as_chunks::<4>().0 {
            emit(u32::from_le_bytes(*word));
        }
        let gear = match frame.drivetrain.gear {
            Gear::Neutral => 0,
            Gear::Forward(n) => u32::from(n),
            Gear::Reverse => u32::MAX,
        };
        let [lo, hi] = split(frame.prepared_tick.unwrap_or_default());
        push_words(
            &mut emit,
            [
                gear,
                bits(frame.drivetrain.engine_rpm),
                bits(frame.shift_time),
                u32::from(frame.prepared_tick.is_some()),
                lo,
                hi,
            ],
        );
        match frame.controls {
            Controls::Car => {}
            Controls::Tracked(i) => push_words(
                &mut emit,
                [
                    bits(i.left_drive),
                    bits(i.right_drive),
                    bits(i.left_brake),
                    bits(i.right_brake),
                ],
            ),
            Controls::Motorcycle(i, lean) => push_words(
                &mut emit,
                [
                    bits(i.throttle),
                    bits(i.brake),
                    bits(i.steer),
                    bits(lean.angle),
                    bits(lean.target),
                    bits(lean.filtered),
                    bits(lean.torque),
                    u32::from(lean.active),
                ],
            ),
        }
        push_words(&mut emit, frame.setup.words());
        for id in frame.excluded {
            let id = id.unwrap_or(BodyId::NULL);
            push_words(&mut emit, [id.index, id.generation]);
        }
        for c in frame.corners.iter().take(self.wheel_count) {
            push_words(&mut emit, c.words());
        }
        for wheel in frame.wheels.iter().take(self.wheel_count) {
            let shape = wheel.shape_id.unwrap_or(ShapeId::NULL);
            let body = wheel.contact_body.unwrap_or(BodyId::NULL);
            let [px, py, pz, pw, pu, pv] = position(wheel.contact_point);
            let [wx, wy, wz, ww, wu, wv] = position(wheel.world_wheel_transform.p);
            let n = wheel.contact_normal;
            let q = wheel.world_wheel_transform.q;
            push_words(
                &mut emit,
                [
                    body.index,
                    body.generation,
                    shape.index,
                    shape.generation,
                    wheel.subshape_id,
                    wheel.material_id,
                    wheel.effect_id,
                    wheel.was_grounded as u32
                        | (wheel.was_bottomed as u32) << 1
                        | (wheel.was_slipping as u32) << 2,
                    bits(wheel.friction),
                    bits(wheel.grip[0]),
                    bits(wheel.grip[1]),
                    px,
                    py,
                    pz,
                    pw,
                    pu,
                    pv,
                    bits(n.x),
                    bits(n.y),
                    bits(n.z),
                    bits(wheel.suspension_length),
                    bits(wheel.compression),
                    bits(wheel.bump_impulse),
                    bits(wheel.suspension_force),
                    bits(wheel.longitudinal_slip),
                    bits(wheel.lateral_slip),
                    bits(wheel.angular_velocity),
                    bits(wheel.steer_angle),
                    bits(wheel.spin_angle),
                    bits(wheel.longitudinal_force),
                    bits(wheel.lateral_force),
                    wx,
                    wy,
                    wz,
                    ww,
                    wu,
                    wv,
                    bits(q.x),
                    bits(q.y),
                    bits(q.z),
                    bits(q.w),
                ],
            );
        }
        for (ext, wheel) in frame
            .ext_corners
            .iter()
            .take(self.wheel_count)
            .zip(&frame.wheels)
        {
            push_words(&mut emit, ext.words(wheel.aligning_torque));
        }
        let links = &frame.links[..self.wheel_count];
        if links.iter().any(Option::is_some) {
            let mask = links
                .iter()
                .enumerate()
                .fold(0, |mask, (i, link)| mask | (u32::from(link.is_some()) << i));
            emit(mask);
            for link in links.iter().flatten() {
                for row in link.inverse {
                    push_words(&mut emit, row.map(bits));
                }
            }
            for pair in pairs {
                let [i, j] = pair.wheels;
                emit((i * MAX_WHEELS + j) as u32);
                for row in pair.cross {
                    push_words(&mut emit, row.map(bits));
                }
            }
        }
    }

    pub(crate) fn decode(&self, bytes: &[u8]) -> Result<(Frame<P>, Vec<LinkPair>)> {
        require(
            bytes.len() >= 32 && bytes[..32] == self.config && (bytes.len() - 32).is_multiple_of(4),
        )?;
        let mut words = bytes[32..]
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes);
        let mut reader = Reader(&mut words);
        let (drivetrain, shift_time, prepared_tick) = reader.header(self.gear_count)?;
        let mut frame = Frame::new(self.idle_rpm);
        require((self.idle_rpm..=self.redline_rpm).contains(&drivetrain.engine_rpm))?;
        frame.drivetrain = drivetrain;
        frame.shift_time = shift_time;
        frame.controls = match self.controls {
            Controls::Car => Controls::Car,
            Controls::Tracked(_) => {
                let i = TrackedVehicleInput3d {
                    left_drive: reader.scalar()?,
                    right_drive: reader.scalar()?,
                    left_brake: reader.scalar()?,
                    right_brake: reader.scalar()?,
                }
                .canonical();
                i.validate()?;
                Controls::Tracked(i)
            }
            Controls::Motorcycle(_, _) => {
                let i = MotorcycleInput3d {
                    throttle: reader.scalar()?,
                    brake: reader.scalar()?,
                    steer: reader.scalar()?,
                }
                .canonical();
                i.validate()?;
                let lean = Lean {
                    angle: reader.scalar()?,
                    target: reader.scalar()?,
                    filtered: reader.scalar()?,
                    torque: reader.scalar()?,
                    active: match reader.word()? {
                        0 => false,
                        1 => true,
                        _ => return Err(PhysicsError::InvalidParameter),
                    },
                };
                Controls::Motorcycle(i, lean)
            }
        };
        frame.prepared_tick = prepared_tick;
        frame.setup = Setup::read(&mut reader)?;
        let setup = frame.setup;
        let unit = |axis: Vec3| (axis.length_squared() - 1.).abs() <= 1e-5;
        require(
            (setup.previous_rpm == 0.
                || (self.idle_rpm..=self.redline_rpm).contains(&setup.previous_rpm))
                && (setup.roll_axis == Vec3::ZERO || unit(setup.roll_axis))
                && (setup.cone_axis == Vec3::ZERO || unit(setup.cone_axis)),
        )?;
        require(
            (if prepared_tick.is_some() {
                (1e-8..=1e3).contains(&setup.dt)
            } else {
                setup.dt == 0.
            }) && (0.0..=1.).contains(&setup.clutch)
                && setup.push_limit >= 0.
                && (setup.drive_active == 0. || setup.drive_active == 1.)
                && setup.lean_limit >= 0.
                && setup.lean_damping >= 0.
                && setup.cone_error >= 0.
                && (-1.0..=1.).contains(&setup.shaft_left)
                && (-1.0..=1.).contains(&setup.shaft_right),
        )?;
        for item in &mut frame.excluded {
            let id = BodyId::from_raw(reader.word()?, reader.word()?);
            require(!id.is_null() || id.index == 0)?;
            *item = (!id.is_null()).then_some(id);
        }
        for c in &mut frame.corners[..self.wheel_count] {
            *c = Corner::read(&mut reader)?;
            require(
                c.brake >= 0.
                    && c.brake_used.abs() <= c.brake
                    && c.alignment >= 0.
                    && c.stiffness >= 0.
                    && c.bump >= 0.
                    && c.rebound >= 0.
                    && (0.0..=1.).contains(&c.blend)
                    && (c.warm == 0. || c.warm == 1.)
                    && (c.dynamic == 0. || c.dynamic == 1.),
            )?;
        }
        for (wheel, c) in frame.wheels[..self.wheel_count]
            .iter_mut()
            .zip(&frame.corners)
        {
            *wheel = reader.wheel()?;
            require(
                !wheel.grounded
                    || (c.alignment >= 0.5
                        && c.reference_speed > 0.
                        && unit(c.forward)
                        && unit(c.right)),
            )?;
        }
        for (ext, wheel) in frame.ext_corners[..self.wheel_count]
            .iter_mut()
            .zip(&mut frame.wheels[..self.wheel_count])
        {
            let (e, torque) = CornerExt::read(&mut reader)?;
            *ext = e;
            wheel.aligning_torque = torque;
        }
        let mut pairs = Vec::new();
        if let Some(mask) = reader.0.next() {
            require(mask != 0 && u64::from(mask) < (1u64 << self.wheel_count))?;
            for i in 0..self.wheel_count {
                if mask & (1 << i) == 0 {
                    continue;
                }
                require(frame.wheels[i].grounded && frame.corners[i].dynamic == 0.)?;
                let inverse = reader.response()?;
                validate_response(&inverse)?;
                frame.links[i] = Some(LinkSupport { id: None, inverse });
            }
            let mut previous = 0;
            while let Some(key) = reader.0.next() {
                let i = key as usize / MAX_WHEELS;
                let j = key as usize % MAX_WHEELS;
                require(
                    key > previous
                        && i < self.wheel_count
                        && j < i
                        && frame.links[i].is_some()
                        && frame.links[j].is_some()
                        && frame.wheels[i].contact_body == frame.wheels[j].contact_body,
                )?;
                pairs.push(LinkPair {
                    wheels: [i, j],
                    cross: reader.response()?,
                });
                previous = key;
            }
        }
        validate_coupled(&frame.links, &pairs)?;
        Ok((frame, pairs))
    }
}

fn push_words<const N: usize>(emit: &mut impl FnMut(u32), words: [u32; N]) {
    for word in words {
        emit(word);
    }
}
fn split(value: u64) -> [u32; 2] {
    [value as u32, (value >> 32) as u32]
}

fn bits(value: f32) -> u32 {
    flush_subnormal_f32(value).to_bits()
}

fn position<P: WorldPos3>(point: P) -> [u32; 6] {
    let p = point.to_dvec3();
    let [xl, xh] = split(flush_subnormal_f64_eps(p.x, 1e-20).to_bits());
    let [yl, yh] = split(flush_subnormal_f64_eps(p.y, 1e-20).to_bits());
    let [zl, zh] = split(flush_subnormal_f64_eps(p.z, 1e-20).to_bits());
    [xl, xh, yl, yh, zl, zh]
}

// Check all principal minors in f64. Allow relative reconstruction error in
// singular world-space tensors (e.g. locked axes), without a fixed mass floor.
fn positive_semidefinite(m: SymMat3) -> bool {
    let [x, y, z, a, b, c] = [m.xx, m.yy, m.zz, m.xy, m.xz, m.yz].map(f64::from);
    let tol = 16. * f64::from(f32::EPSILON);
    let product = x * y * z;
    x >= 0.
        && y >= 0.
        && z >= 0.
        && a * a <= x * y * (1. + tol)
        && b * b <= x * z * (1. + tol)
        && c * c <= y * z * (1. + tol)
        && product + 2. * a * b * c - x * c * c - y * b * b - z * a * a >= -tol * product
}

struct Reader<I>(I);

impl<I: Iterator<Item = u32>> Reader<I> {
    fn word(&mut self) -> Result<u32> {
        self.0.next().ok_or(PhysicsError::InvalidParameter)
    }

    fn vector(&mut self) -> Result<Vec3> {
        Ok(Vec3::new(self.scalar()?, self.scalar()?, self.scalar()?))
    }
    fn mobility(&mut self) -> Result<Mobility> {
        let mobility = Mobility {
            linear: self.vector()?,
            angular: SymMat3 {
                xx: self.scalar()?,
                yy: self.scalar()?,
                zz: self.scalar()?,
                xy: self.scalar()?,
                xz: self.scalar()?,
                yz: self.scalar()?,
            },
        };
        let v = mobility.linear;
        require(v.x >= 0. && v.y >= 0. && v.z >= 0. && positive_semidefinite(mobility.angular))?;
        Ok(mobility)
    }
    fn response(&mut self) -> Result<crate::mobility::Response> {
        let mut matrix = [[0.; 6]; 6];
        for row in &mut matrix {
            for x in row {
                *x = self.scalar()?;
            }
        }
        Ok(matrix)
    }
    fn double_word(&mut self) -> Result<u64> {
        Ok(u64::from(self.word()?) | (u64::from(self.word()?) << 32))
    }

    fn scalar(&mut self) -> Result<f32> {
        let raw = self.word()?;
        let x = f32::from_bits(raw);
        finite(x.is_finite())?;
        require(bits(x) == raw)?;
        Ok(x)
    }

    fn position<P: WorldPos3>(&mut self) -> Result<P> {
        let p = DVec3::new(
            f64::from_bits(self.double_word()?),
            f64::from_bits(self.double_word()?),
            f64::from_bits(self.double_word()?),
        );
        let point = P::from_dvec3(p);
        finite(p.is_finite() && point.to_dvec3().is_finite())?;
        require(
            point.to_dvec3() == p
                && [p.x, p.y, p.z]
                    .into_iter()
                    .all(|x| x.to_bits() == 0 || x.abs() >= 1e-20),
        )?;
        Ok(point)
    }

    fn header(&mut self, gear_count: usize) -> Result<(DrivetrainState, f32, Option<u64>)> {
        let gear = match self.word()? {
            0 => Gear::Neutral,
            u32::MAX => Gear::Reverse,
            number if number as usize <= gear_count => Gear::Forward(number as u8),
            _ => return Err(PhysicsError::InvalidParameter),
        };
        let engine_rpm = self.scalar()?;
        let shift_time = self.scalar()?;
        let prepared = self.word()?;
        let tick = self.double_word()?;
        require(
            engine_rpm > 0.0 && shift_time >= 0.0 && prepared <= 1 && (prepared == 1 || tick == 0),
        )?;
        Ok((
            DrivetrainState { gear, engine_rpm },
            shift_time,
            (prepared == 1).then_some(tick),
        ))
    }

    fn wheel<P: WorldPos3>(&mut self) -> Result<WheelState3d<P>> {
        let body = BodyId::from_raw(self.word()?, self.word()?);
        require(!body.is_null() || body.index == 0)?;
        let contact_body = (!body.is_null()).then_some(body);
        let shape = ShapeId::from_raw(self.word()?, self.word()?);
        require(!shape.is_null() || shape.index == 0)?;
        let subshape_id = self.word()?;
        let material_id = self.word()?;
        let effect_id = self.word()?;
        let flags = self.word()?;
        require(flags <= 7)?;
        let wheel = WheelState3d {
            shape_id: (!shape.is_null()).then_some(shape),
            subshape_id,
            material_id,
            effect_id,
            was_grounded: flags & 1 != 0,
            was_bottomed: flags & 2 != 0,
            was_slipping: flags & 4 != 0,
            friction: self.scalar()?,
            grip: [self.scalar()?, self.scalar()?],
            grounded: contact_body.is_some(),
            contact_body,
            contact_point: self.position()?,
            contact_normal: Vec3::new(self.scalar()?, self.scalar()?, self.scalar()?),
            suspension_length: self.scalar()?,
            compression: self.scalar()?,
            bump_impulse: self.scalar()?,
            suspension_force: self.scalar()?,
            longitudinal_slip: self.scalar()?,
            lateral_slip: self.scalar()?,
            angular_velocity: self.scalar()?,
            steer_angle: self.scalar()?,
            spin_angle: self.scalar()?,
            longitudinal_force: self.scalar()?,
            lateral_force: self.scalar()?,
            aligning_torque: 0.0,
            world_wheel_transform: BodyPose3d::new(
                self.position()?,
                Quat::from_xyzw(
                    self.scalar()?,
                    self.scalar()?,
                    self.scalar()?,
                    self.scalar()?,
                ),
            ),
        };
        let q = wheel.world_wheel_transform.q;
        require((q.dot(q) - 1.).abs() <= 1e-5 && q == q.canonical_hemisphere())?;
        require(if wheel.grounded {
            (wheel.contact_normal.length_squared() - 1.).abs() <= 1e-5
        } else {
            wheel.contact_normal == Vec3::ZERO
        })?;
        require(
            wheel.suspension_length >= 0.0
                && (0.0..=MAX_COMPRESSION).contains(&wheel.compression)
                && wheel.grounded == wheel.shape_id.is_some()
                && wheel.bump_impulse >= 0.
                && wheel.friction >= 0.
                && wheel.grip.iter().all(|v| *v >= 0.)
                && wheel.suspension_force >= 0.0,
        )?;
        Ok(wheel)
    }
}

impl VehicleInput {
    pub(crate) fn canonical(mut self) -> Self {
        self.air_pitch = flush_subnormal_f32(self.air_pitch);
        self.air_roll = flush_subnormal_f32(self.air_roll);
        self.air_yaw = flush_subnormal_f32(self.air_yaw);
        self.throttle = flush_subnormal_f32(self.throttle);
        self.brake = flush_subnormal_f32(self.brake);
        self.handbrake = flush_subnormal_f32(self.handbrake);
        self.steer = flush_subnormal_f32(self.steer);
        self
    }
}

impl MotorcycleInput3d {
    pub(crate) fn canonical(mut self) -> Self {
        self.throttle = flush_subnormal_f32(self.throttle);
        self.brake = flush_subnormal_f32(self.brake);
        self.steer = flush_subnormal_f32(self.steer);
        self
    }
}

impl TrackedVehicleInput3d {
    pub(crate) fn canonical(mut self) -> Self {
        self.left_drive = flush_subnormal_f32(self.left_drive);
        self.right_drive = flush_subnormal_f32(self.right_drive);
        self.left_brake = flush_subnormal_f32(self.left_brake);
        self.right_brake = flush_subnormal_f32(self.right_brake);
        self
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_wheel_positions_flush_and_noncanonical_nulls_fail() {
        let desc = crate::VehicleDesc3d::new(alloc::vec![crate::WheelDesc3d::new(Vec3::ZERO)]);
        let codec = FrameCodec::<Vec3>::new([0; 32], &desc, Controls::Car);
        let mut frame = Frame::new(850.);
        frame.wheels[0].world_wheel_transform.p = Vec3::new(1e-21, -1e-21, -0.);
        frame.wheels[0].contact_point = Vec3::splat(-1e-21);
        let mut bytes = Vec::new();
        codec.visit(&frame, &[], |x| bytes.extend_from_slice(&x.to_le_bytes()));
        let (decoded, pairs) = codec.decode(&bytes).unwrap();
        assert_eq!(decoded.wheels[0].contact_point, Vec3::ZERO);
        assert_eq!(decoded.wheels[0].world_wheel_transform.p, Vec3::ZERO);
        let mut canonical = Vec::new();
        codec.visit(&decoded, &pairs, |x| {
            canonical.extend_from_slice(&x.to_le_bytes())
        });
        assert_eq!(canonical, bytes);
        let excluded = 8 + 6 + frame.setup.words().len();
        let wheel = excluded + 8 + frame.corners[0].words().len();
        for index in [excluded, wheel, wheel + 2] {
            let mut bad = bytes.clone();
            bad[4 * index..4 * index + 4].copy_from_slice(&7u32.to_le_bytes());
            assert!(codec.decode(&bad).is_err());
        }
    }

    #[test]
    fn frame_round_trip_and_invalid_field_rejection() {
        let desc = crate::VehicleDesc3d::new(alloc::vec![crate::WheelDesc3d::new(Vec3::ZERO); 2]);
        let ext = FrameCodec::<Vec3>::new([0xA5; 32], &desc, Controls::Car);
        let mut base = Vec::new();
        ext.visit(&Frame::new(850.), &[], |x| {
            base.extend_from_slice(&x.to_le_bytes())
        });
        let ext_len = EXT_WHEEL_WORDS * 2 * 4;
        let ext_start = base.len() - ext_len;

        // 1. Canonical flat v2 payload with default all-zero ext_wheels round-trips identically.
        let (frame, pairs) = ext.decode(&base).unwrap();
        let mut reencoded = Vec::new();
        ext.visit(&frame, &pairs, |x| {
            reencoded.extend_from_slice(&x.to_le_bytes())
        });
        assert_eq!(reencoded, base);

        // 2. Truncated payload (omitting ext_wheels) and trailing bytes must be rejected.
        assert_eq!(
            ext.decode(&base[..ext_start]),
            Err(PhysicsError::InvalidParameter)
        );
        let mut overlong = base.clone();
        overlong.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(ext.decode(&overlong), Err(PhysicsError::InvalidParameter));

        // 3. Non-canonical -0.0 or subnormal in aligning_torque word must be rejected.
        for bad_word in [(-0.0f32).to_bits(), (1.0e-30f32).to_bits()] {
            let mut payload = base.clone();
            let off = ext_start + (EXT_WHEEL_WORDS - 1) * 4;
            payload[off..off + 4].copy_from_slice(&bad_word.to_le_bytes());
            assert_eq!(ext.decode(&payload), Err(PhysicsError::InvalidParameter));
        }

        // 4. When custom_tire_active == 0.0, any non-zero, -0.0, or subnormal custom_* field
        //    must be rejected even when aligning_torque is valid and non-zero.
        for field_word in 2..=5usize {
            for bad_word in [
                1.0f32.to_bits(),
                (-0.0f32).to_bits(),
                (1.0e-30f32).to_bits(),
            ] {
                let mut payload = base.clone();
                let off = ext_start + field_word * 4;
                payload[off..off + 4].copy_from_slice(&bad_word.to_le_bytes());
                let mz_off = ext_start + (EXT_WHEEL_WORDS - 1) * 4;
                payload[mz_off..mz_off + 4].copy_from_slice(&12.5f32.to_bits().to_le_bytes());
                assert_eq!(
                    ext.decode(&payload),
                    Err(PhysicsError::InvalidParameter),
                    "field {field_word} with bits {bad_word:#x} should be rejected"
                );
            }
        }

        // 5. Out-of-range rubble_attenuation and non-boolean custom_tire_active must be rejected.
        for (field_word, bad_val) in [(0usize, 1.5f32), (0, -0.1), (1, 2.0)] {
            let mut payload = base.clone();
            let off = ext_start + field_word * 4;
            payload[off..off + 4].copy_from_slice(&bad_val.to_bits().to_le_bytes());
            assert_eq!(ext.decode(&payload), Err(PhysicsError::InvalidParameter));
        }

        // 6. Canonical non-zero aligning_torque with all custom_* == +0.0 round-trips identically.
        let mut valid = base;
        let mz_off = ext_start + (EXT_WHEEL_WORDS - 1) * 4;
        valid[mz_off..mz_off + 4].copy_from_slice(&12.5f32.to_bits().to_le_bytes());
        let (frame, pairs) = ext.decode(&valid).unwrap();
        reencoded.clear();
        ext.visit(&frame, &pairs, |x| {
            reencoded.extend_from_slice(&x.to_le_bytes())
        });
        assert_eq!(reencoded, valid);
    }
}
