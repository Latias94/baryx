use crate::mobility::Mobility;
use alloc::{sync::Arc, vec::Vec};
use baryx_3d::{ShapeId, SymMat3};
use core::{
    array,
    marker::PhantomData,
    sync::atomic::{AtomicBool, AtomicU32, Ordering},
};

use baryx_3d::{BodyId, BodyPose3d, DVec3, PhysicsError, Quat, Vec3, WorldExtension, WorldPos3};
use baryx_foundation::{
    hash::CanonicalHasher,
    math::{abs_f32, canonicalize_zero_f64, flush_subnormal_f32},
};

use crate::{
    Gear, MotorcycleInput3d, Result, TrackedVehicleInput3d, desc::MAX_WHEELS, finite,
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
    /// Generational handle of the surface's owner, if grounded.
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

// The controller kind determines the control words between header and setup.
enum ControlRecord {
    Car,
    Motorcycle([AtomicU32; 8]),
    Tracked([AtomicU32; 4]),
}

impl ControlRecord {
    fn words(&self) -> &[AtomicU32] {
        match self {
            Self::Car => &[],
            Self::Motorcycle(words) => words,
            Self::Tracked(words) => words,
        }
    }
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

const HEADER_WORDS: usize = 6;
const WHEEL_WORDS: usize = 41;
const EXT_WHEEL_WORDS: usize = 7;

// The world owns its extension and exposes no mutable downcast. Both sides
// share this fixed-size wire record. A short guard serializes access even when
// telemetry is read on another thread during a restore. No world calls or user
// callbacks run under the guard.
pub(crate) struct SharedState<P> {
    pub id: u32,
    pub config: [u8; 32],
    controls: ControlRecord,
    gear_count: usize,
    idle_rpm: f32,
    // Derived lock-free summaries updated atomically on every `store_locked`
    // (including `restore_tier1` and `shift_origin`) so `prevents_sleep()` and
    // `dynamic_support_bodies()` avoid decoding the full wire record.
    prevents_sleep_cache: AtomicBool,
    support_epoch: AtomicU32,
    support_count: AtomicU32,
    support_bodies: [[AtomicU32; 2]; MAX_WHEELS],
    // Transient predicted suspension travel, exchanged by ordered solver blocks.
    // Each owner resets its slots on prepare_step, including after rollback.
    pub bar_travel: [AtomicU32; MAX_WHEELS],
    locked: AtomicBool,
    setup: [AtomicU32; 31],
    excluded: [AtomicU32; 8],
    corners: Vec<[AtomicU32; 37]>,
    header: [AtomicU32; HEADER_WORDS],
    wheels: Vec<[AtomicU32; WHEEL_WORDS]>,
    ext_wheels: Vec<[AtomicU32; EXT_WHEEL_WORDS]>,
    position: PhantomData<P>,
}

struct Guard<'a>(&'a AtomicBool);

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl<P: WorldPos3> SharedState<P> {
    pub fn new(
        id: u32,
        config: [u8; 32],
        gear_count: usize,
        wheel_count: usize,
        idle_rpm: f32,
        initial: Controls,
    ) -> Self {
        Self {
            id,
            config,
            gear_count,
            idle_rpm,
            prevents_sleep_cache: AtomicBool::new(true),
            support_epoch: AtomicU32::new(0),
            support_count: AtomicU32::new(0),
            support_bodies: array::from_fn(|_| [AtomicU32::new(0), AtomicU32::new(0)]),
            controls: match initial {
                Controls::Car => ControlRecord::Car,
                Controls::Motorcycle(..) => ControlRecord::Motorcycle(Default::default()),
                Controls::Tracked(_) => ControlRecord::Tracked(Default::default()),
            },
            bar_travel: array::from_fn(|_| AtomicU32::new(0)),
            locked: AtomicBool::new(false),
            setup: array::from_fn(|_| AtomicU32::new(0)),
            excluded: Default::default(),
            corners: (0..wheel_count)
                .map(|_| array::from_fn(|_| AtomicU32::new(0)))
                .collect(),
            header: array::from_fn(|_| AtomicU32::new(0)),
            wheels: (0..wheel_count)
                .map(|_| array::from_fn(|_| AtomicU32::new(0)))
                .collect(),
            ext_wheels: (0..wheel_count)
                .map(|_| array::from_fn(|_| AtomicU32::new(0)))
                .collect(),
            position: PhantomData,
        }
    }

    pub fn prevents_sleep(&self) -> bool {
        self.prevents_sleep_cache.load(Ordering::Acquire)
    }

    pub fn dynamic_support_bodies(&self, out: &mut Vec<BodyId>) {
        loop {
            let before = self.support_epoch.load(Ordering::SeqCst);
            let count = self.support_count.load(Ordering::SeqCst) as usize;
            if count == 0 {
                if before.is_multiple_of(2) && before == self.support_epoch.load(Ordering::SeqCst) {
                    return;
                }
                core::hint::spin_loop();
                continue;
            }
            let mut buf = [BodyId::NULL; MAX_WHEELS];
            let n = count.min(MAX_WHEELS);
            for (dst, pair) in buf[..n].iter_mut().zip(&self.support_bodies[..n]) {
                *dst = BodyId::from_raw(
                    pair[0].load(Ordering::SeqCst),
                    pair[1].load(Ordering::SeqCst),
                );
            }
            if before.is_multiple_of(2) && before == self.support_epoch.load(Ordering::SeqCst) {
                for &id in &buf[..n] {
                    if !out.contains(&id) {
                        out.push(id);
                    }
                }
                return;
            }
            core::hint::spin_loop();
        }
    }

    fn lock(&self) -> Guard<'_> {
        while self
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        Guard(&self.locked)
    }

    fn words(&self) -> impl Iterator<Item = u32> + '_ {
        self.header
            .iter()
            .chain(self.controls.words())
            .chain(&self.setup)
            .chain(&self.excluded)
            .chain(self.corners.iter().flatten())
            .chain(self.wheels.iter().flatten())
            .chain(self.ext_wheels.iter().flatten())
            .map(|word| word.load(Ordering::Relaxed))
    }

    fn byte_len(&self) -> usize {
        (HEADER_WORDS
            + self.controls.words().len()
            + self.setup.len()
            + 8
            + (WHEEL_WORDS + 37 + EXT_WHEEL_WORDS) * self.wheels.len())
            * 4
    }

    fn decode(&self, words: impl Iterator<Item = u32>) -> Result<Frame<P>> {
        let mut reader = Reader(words);
        let (drivetrain, shift_time, prepared_tick) = reader.header(self.gear_count)?;
        let mut frame = Frame::new(drivetrain.engine_rpm);
        frame.drivetrain = drivetrain;
        frame.shift_time = shift_time;
        frame.controls = match self.controls {
            ControlRecord::Car => Controls::Car,
            ControlRecord::Tracked(_) => {
                let input = TrackedVehicleInput3d {
                    left_drive: reader.scalar()?,
                    right_drive: reader.scalar()?,
                    left_brake: reader.scalar()?,
                    right_brake: reader.scalar()?,
                };
                input.validate()?;
                Controls::Tracked(input)
            }
            ControlRecord::Motorcycle(_) => {
                let input = MotorcycleInput3d {
                    throttle: reader.scalar()?,
                    brake: reader.scalar()?,
                    steer: reader.scalar()?,
                };
                input.validate()?;
                Controls::Motorcycle(
                    input,
                    Lean {
                        angle: reader.scalar()?,
                        target: reader.scalar()?,
                        filtered: reader.scalar()?,
                        torque: reader.scalar()?,
                        active: match reader.word()? {
                            0 => false,
                            1 => true,
                            _ => return Err(PhysicsError::InvalidParameter),
                        },
                    },
                )
            }
        };
        frame.prepared_tick = prepared_tick;
        frame.setup = Setup::read(&mut reader)?;
        let setup = frame.setup;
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
            *item = (!id.is_null()).then_some(id);
        }
        for c in &mut frame.corners[..self.wheels.len()] {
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
        for (wheel, c) in frame.wheels[..self.wheels.len()]
            .iter_mut()
            .zip(&frame.corners)
        {
            *wheel = reader.wheel()?;
            require(!wheel.grounded || (c.alignment >= 0.5 && c.reference_speed > 0.))?;
        }
        for (ext, wheel) in frame.ext_corners[..self.wheels.len()]
            .iter_mut()
            .zip(&mut frame.wheels[..self.wheels.len()])
        {
            let (e, aligning_torque) = CornerExt::read(&mut reader)?;
            *ext = e;
            wheel.aligning_torque = aligning_torque;
        }
        Ok(frame)
    }

    pub fn load(&self) -> Result<Frame<P>> {
        let _guard = self.lock();
        self.decode(self.words())
    }

    pub fn wheel(&self, index: usize) -> Result<WheelState3d<P>> {
        let words = self
            .wheels
            .get(index)
            .ok_or(PhysicsError::InvalidParameter)?;
        let ext = &self.ext_wheels[index];
        let _guard = self.lock();
        let mut wheel = Reader(words.iter().map(|word| word.load(Ordering::Relaxed))).wheel()?;
        let torque = f32::from_bits(ext[EXT_WHEEL_WORDS - 1].load(Ordering::Relaxed));
        finite(torque.is_finite())?;
        wheel.aligning_torque = torque;
        Ok(wheel)
    }

    pub fn drivetrain(&self) -> Result<DrivetrainState> {
        let _guard = self.lock();
        Ok(Reader(self.words()).header(self.gear_count)?.0)
    }

    pub fn store(&self, frame: &Frame<P>) {
        let _guard = self.lock();
        self.store_locked(frame);
    }

    fn store_locked(&self, frame: &Frame<P>) {
        let gear = match frame.drivetrain.gear {
            Gear::Neutral => 0,
            Gear::Forward(number) => u32::from(number),
            Gear::Reverse => u32::MAX,
        };
        let [tick_low, tick_high] = split(frame.prepared_tick.unwrap_or_default());
        write(
            &self.header,
            [
                gear,
                bits(frame.drivetrain.engine_rpm),
                bits(frame.shift_time),
                u32::from(frame.prepared_tick.is_some()),
                tick_low,
                tick_high,
            ],
        );
        match frame.controls {
            Controls::Car => {}
            Controls::Tracked(i) => write(
                self.controls.words(),
                [i.left_drive, i.right_drive, i.left_brake, i.right_brake].map(bits),
            ),
            Controls::Motorcycle(i, lean) => write(
                self.controls.words(),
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
        write(&self.setup, frame.setup.words());
        write::<8>(
            &self.excluded,
            array::from_fn(|i| {
                let id = frame.excluded[i / 2].unwrap_or(BodyId::NULL);
                if i % 2 == 0 { id.index } else { id.generation }
            }),
        );
        for (words, c) in self.corners.iter().zip(frame.corners) {
            write(words, c.words());
        }
        for (words, wheel) in self.wheels.iter().zip(&frame.wheels) {
            let shape = wheel.shape_id.unwrap_or(ShapeId::NULL);
            let body = wheel.contact_body.unwrap_or(BodyId::NULL);
            let [px, py, pz, pw, pu, pv] = position(wheel.contact_point);
            let [wx, wy, wz, ww, wu, wv] = position(wheel.world_wheel_transform.p);
            let n = wheel.contact_normal;
            let q = wheel.world_wheel_transform.q;
            write(
                words,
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
        for (words, (ext, wheel)) in self
            .ext_wheels
            .iter()
            .zip(frame.ext_corners.iter().zip(&frame.wheels))
        {
            write(words, ext.words(wheel.aligning_torque));
        }
        let wheel_count = self.wheels.len();
        let prevents = frame.setup.drive_active > 0.
            || frame.shift_time > 0.
            || frame.drivetrain.engine_rpm > self.idle_rpm + 1.
            || !frame.drivetrain.engine_rpm.is_finite()
            || frame.wheels[..wheel_count]
                .iter()
                .any(|w| abs_f32(w.angular_velocity) > 0.17);
        self.prevents_sleep_cache.store(prevents, Ordering::Release);
        let mut supports = [BodyId::NULL; MAX_WHEELS];
        let mut count = 0usize;
        for (c, w) in frame.corners.iter().zip(&frame.wheels).take(wheel_count) {
            if c.dynamic > 0.
                && let Some(id) = w.contact_body
                && !supports[..count].contains(&id)
            {
                supports[count] = id;
                count += 1;
            }
        }
        let prev_count = self.support_count.load(Ordering::Relaxed) as usize;
        if count != 0 || prev_count != 0 {
            self.support_epoch.fetch_add(1, Ordering::SeqCst);
            self.support_count.store(count as u32, Ordering::SeqCst);
            for (pair, id) in self.support_bodies[..count].iter().zip(&supports[..count]) {
                pair[0].store(id.index, Ordering::SeqCst);
                pair[1].store(id.generation, Ordering::SeqCst);
            }
            self.support_epoch.fetch_add(1, Ordering::SeqCst);
        }
    }

    pub fn shift_origin(&self, delta: DVec3) -> Result {
        let shift = |p: P| {
            let p = p.to_dvec3();
            P::from_dvec3(DVec3::new(p.x - delta.x, p.y - delta.y, p.z - delta.z))
        };
        finite(delta.is_finite())?;
        let _guard = self.lock();
        let mut frame = self.decode(self.words())?;
        for wheel in &mut frame.wheels[..self.wheels.len()] {
            if wheel.grounded {
                wheel.contact_point = shift(wheel.contact_point);
                finite(wheel.contact_point.to_dvec3().is_finite())?;
            }
            let pose = &mut wheel.world_wheel_transform;
            pose.p = shift(pose.p);
            finite(pose.p.to_dvec3().is_finite())?;
        }
        self.store_locked(&frame);
        Ok(())
    }
}

pub(crate) struct VehicleExtension<P>(pub Arc<SharedState<P>>);

impl<P: WorldPos3> WorldExtension for VehicleExtension<P> {
    fn schema_version(&self) -> u32 {
        2
    }
    fn extension_id(&self) -> u32 {
        self.0.id
    }

    fn on_shift_origin_3d(&mut self, delta: DVec3) -> Result {
        self.0.shift_origin(delta)
    }

    fn capture_tier1(&self, out: &mut Vec<u8>) {
        let state = &self.0;
        let _guard = state.lock();
        out.reserve(state.config.len() + state.byte_len());
        out.extend_from_slice(&state.config);
        for word in state.words() {
            out.extend_from_slice(&word.to_le_bytes());
        }
    }

    fn restore_tier1(&mut self, bytes: &[u8]) -> Result {
        let state = &self.0;
        let (config, bytes) = bytes
            .split_at_checked(state.config.len())
            .ok_or(PhysicsError::InvalidParameter)?;
        require(bytes.len() == state.byte_len() && config == state.config)?;
        let words = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes);
        let frame = state.decode(words)?;
        state.store(&frame);
        Ok(())
    }

    fn encode_deterministic(&self, hasher: &mut CanonicalHasher) {
        let state = &self.0;
        for word in state.config.as_chunks::<4>().0 {
            hasher.push_u32(u32::from_le_bytes(*word));
        }
        let _guard = state.lock();
        for word in state.words() {
            hasher.push_u32(word);
        }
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
    let [xl, xh] = split(canonicalize_zero_f64(p.x).to_bits());
    let [yl, yh] = split(canonicalize_zero_f64(p.y).to_bits());
    let [zl, zh] = split(canonicalize_zero_f64(p.z).to_bits());
    [xl, xh, yl, yh, zl, zh]
}

fn write<const N: usize>(words: &[AtomicU32], data: [u32; N]) {
    for (word, data) in words.iter().zip(data) {
        word.store(data, Ordering::Relaxed);
    }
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
        Ok(Mobility {
            linear: self.vector()?,
            angular: SymMat3 {
                xx: self.scalar()?,
                yy: self.scalar()?,
                zz: self.scalar()?,
                xy: self.scalar()?,
                xz: self.scalar()?,
                yz: self.scalar()?,
            },
        })
    }
    fn double_word(&mut self) -> Result<u64> {
        Ok(u64::from(self.word()?) | (u64::from(self.word()?) << 32))
    }

    fn scalar(&mut self) -> Result<f32> {
        let x = f32::from_bits(self.word()?);
        finite(x.is_finite())?;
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
        require(engine_rpm > 0.0 && shift_time >= 0.0 && prepared <= 1)?;
        Ok((
            DrivetrainState { gear, engine_rpm },
            shift_time,
            (prepared == 1).then_some(tick),
        ))
    }

    fn wheel<P: WorldPos3>(&mut self) -> Result<WheelState3d<P>> {
        let body = BodyId::from_raw(self.word()?, self.word()?);
        require(body.is_null() || body.generation % 2 == 1)?;
        let contact_body = (!body.is_null()).then_some(body);
        let shape = ShapeId::from_raw(self.word()?, self.word()?);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn test_extension() -> VehicleExtension<Vec3> {
        let shared = Arc::new(SharedState::new(7, [0xA5; 32], 5, 2, 850.0, Controls::Car));
        let frame = Frame::<Vec3>::new(850.0);
        shared.store(&frame);
        VehicleExtension(shared)
    }

    #[test]
    fn restore_tier1_flat_v2_layout_and_invalid_field_rejection() {
        let mut ext = test_extension();
        let mut base = Vec::new();
        ext.capture_tier1(&mut base);
        let ext_len = EXT_WHEEL_WORDS * ext.0.wheels.len() * 4;
        assert_eq!(base.len(), ext.0.config.len() + ext.0.byte_len());
        let ext_start = base.len() - ext_len;

        // 1. Canonical flat v2 payload with default all-zero ext_wheels round-trips identically.
        ext.restore_tier1(&base).unwrap();
        let mut reencoded = Vec::new();
        ext.capture_tier1(&mut reencoded);
        assert_eq!(reencoded, base);

        // 2. Truncated payload (omitting ext_wheels) and trailing bytes must be rejected.
        assert_eq!(
            ext.restore_tier1(&base[..ext_start]),
            Err(PhysicsError::InvalidParameter)
        );
        let mut overlong = base.clone();
        overlong.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            ext.restore_tier1(&overlong),
            Err(PhysicsError::InvalidParameter)
        );

        // 3. Non-canonical -0.0 or subnormal in aligning_torque word must be rejected.
        for bad_word in [(-0.0f32).to_bits(), (1.0e-30f32).to_bits()] {
            let mut payload = base.clone();
            let off = ext_start + (EXT_WHEEL_WORDS - 1) * 4;
            payload[off..off + 4].copy_from_slice(&bad_word.to_le_bytes());
            assert_eq!(
                ext.restore_tier1(&payload),
                Err(PhysicsError::InvalidParameter)
            );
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
                    ext.restore_tier1(&payload),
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
            assert_eq!(
                ext.restore_tier1(&payload),
                Err(PhysicsError::InvalidParameter)
            );
        }

        // 6. Canonical non-zero aligning_torque with all custom_* == +0.0 round-trips identically.
        let mut valid = base;
        let mz_off = ext_start + (EXT_WHEEL_WORDS - 1) * 4;
        valid[mz_off..mz_off + 4].copy_from_slice(&12.5f32.to_bits().to_le_bytes());
        ext.restore_tier1(&valid).unwrap();
        reencoded.clear();
        ext.capture_tier1(&mut reencoded);
        assert_eq!(reencoded, valid);
    }

    #[test]
    fn cached_sleep_and_dynamic_support_summaries_track_store_and_restore() {
        let mut ext = test_extension();
        assert!(!ext.0.prevents_sleep());
        let mut out = Vec::new();
        ext.0.dynamic_support_bodies(&mut out);
        assert!(out.is_empty());

        let mut idle_snapshot = Vec::new();
        ext.capture_tier1(&mut idle_snapshot);

        let mut frame = ext.0.load().unwrap();
        let support_a = BodyId::from_raw(3, 1);
        let support_b = BodyId::from_raw(7, 3);
        frame.setup.drive_active = 1.0;
        frame.corners[0].dynamic = 1.0;
        frame.corners[0].alignment = 1.0;
        frame.corners[0].reference_speed = 1.0;
        frame.wheels[0].grounded = true;
        frame.wheels[0].contact_body = Some(support_a);
        frame.wheels[0].shape_id = Some(ShapeId::from_raw(1, 1));
        frame.corners[1].dynamic = 1.0;
        frame.corners[1].alignment = 1.0;
        frame.corners[1].reference_speed = 1.0;
        frame.wheels[1].grounded = true;
        frame.wheels[1].contact_body = Some(support_b);
        frame.wheels[1].shape_id = Some(ShapeId::from_raw(2, 1));
        ext.0.store(&frame);

        assert!(ext.0.prevents_sleep());
        out.clear();
        ext.0.dynamic_support_bodies(&mut out);
        assert_eq!(out, [support_a, support_b]);

        // Restoring the idle tier-1 snapshot must reset both derived atomic caches.
        ext.restore_tier1(&idle_snapshot).unwrap();
        assert!(!ext.0.prevents_sleep());
        out.clear();
        ext.0.dynamic_support_bodies(&mut out);
        assert!(out.is_empty());
    }
}
