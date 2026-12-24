use alloc::{sync::Arc, vec::Vec};
use core::{
    array,
    marker::PhantomData,
    sync::atomic::{AtomicBool, AtomicU32, Ordering},
};

use baryx_3d::{BodyId, BodyPose3d, DVec3, PhysicsError, Quat, Vec3, WorldExtension, WorldPos3};
use baryx_foundation::{
    hash::CanonicalHasher,
    math::{canonicalize_zero_f64, flush_subnormal_f32},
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
    /// Clamped hardpoint-to-center length in metres.
    pub suspension_length: f32,
    /// Metres shorter than the rest length. Includes travel into the bump stop.
    pub compression: f32,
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
            suspension_length: 0.0,
            compression: 0.0,
            suspension_force: 0.0,
            longitudinal_slip: 0.0,
            lateral_slip: 0.0,
            angular_velocity: 0.0,
            steer_angle: 0.0,
            spin_angle: 0.0,
            longitudinal_force: 0.0,
            lateral_force: 0.0,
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

// The descriptor fingerprint selects the wire schema. Ordinary cars keep
// their original header followed immediately by the wheel records.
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

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Frame<P> {
    pub controls: Controls,
    pub wheels: [WheelState3d<P>; MAX_WHEELS],
    pub drivetrain: DrivetrainState,
    pub shift_time: f32,
    pub prepared_tick: Option<u64>,
}

impl<P: WorldPos3> Frame<P> {
    pub fn new(idle_rpm: f32) -> Self {
        Self {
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
const WHEEL_WORDS: usize = 31;

// The world owns its extension and exposes no mutable downcast. Both sides
// share this fixed-size wire record. A short guard serializes access even when
// telemetry is read on another thread during a restore. No world calls or user
// callbacks run under the guard.
pub(crate) struct SharedState<P> {
    id: u32,
    pub config: [u8; 32],
    controls: ControlRecord,
    gear_count: usize,
    locked: AtomicBool,
    header: [AtomicU32; HEADER_WORDS],
    wheels: Vec<[AtomicU32; WHEEL_WORDS]>,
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
        initial: Controls,
    ) -> Self {
        Self {
            id,
            config,
            gear_count,
            controls: match initial {
                Controls::Car => ControlRecord::Car,
                Controls::Motorcycle(..) => ControlRecord::Motorcycle(Default::default()),
                Controls::Tracked(_) => ControlRecord::Tracked(Default::default()),
            },
            locked: AtomicBool::new(false),
            header: array::from_fn(|_| AtomicU32::new(0)),
            wheels: (0..wheel_count)
                .map(|_| array::from_fn(|_| AtomicU32::new(0)))
                .collect(),
            position: PhantomData,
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
            .chain(self.wheels.iter().flatten())
            .map(|word| word.load(Ordering::Relaxed))
    }

    fn byte_len(&self) -> usize {
        (HEADER_WORDS + self.controls.words().len() + WHEEL_WORDS * self.wheels.len()) * 4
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
        for wheel in &mut frame.wheels[..self.wheels.len()] {
            *wheel = reader.wheel()?;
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
        let _guard = self.lock();
        Reader(words.iter().map(|word| word.load(Ordering::Relaxed))).wheel()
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
        for (words, wheel) in self.wheels.iter().zip(&frame.wheels) {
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
    fn extension_id(&self) -> u32 {
        self.0.id
    }

    fn on_shift_origin_3d(&mut self, delta: DVec3) -> Result {
        self.0.shift_origin(delta)
    }

    fn capture_tier1(&self, out: &mut Vec<u8>) {
        let state = &self.0;
        out.reserve(state.config.len() + state.byte_len());
        out.extend_from_slice(&state.config);
        let _guard = state.lock();
        for word in state.words() {
            out.extend_from_slice(&word.to_le_bytes());
        }
    }

    fn restore_tier1(&mut self, bytes: &[u8]) -> Result {
        let state = &self.0;
        let (config, bytes) = bytes
            .split_at_checked(state.config.len())
            .ok_or(PhysicsError::InvalidParameter)?;
        require(config == state.config && bytes.len() == state.byte_len())?;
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
        let wheel = WheelState3d {
            grounded: contact_body.is_some(),
            contact_body,
            contact_point: self.position()?,
            contact_normal: Vec3::new(self.scalar()?, self.scalar()?, self.scalar()?),
            suspension_length: self.scalar()?,
            compression: self.scalar()?,
            suspension_force: self.scalar()?,
            longitudinal_slip: self.scalar()?,
            lateral_slip: self.scalar()?,
            angular_velocity: self.scalar()?,
            steer_angle: self.scalar()?,
            spin_angle: self.scalar()?,
            longitudinal_force: self.scalar()?,
            lateral_force: self.scalar()?,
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
                && wheel.compression >= 0.0
                && wheel.suspension_force >= 0.0,
        )?;
        Ok(wheel)
    }
}
