use crate::mobility::{LinkSupport, Mobility};
use alloc::{boxed::Box, sync::Arc, vec::Vec};
use baryx_3d::ShapeId;
use core::marker::PhantomData;

use baryx_3d::{BodyId, BodyPose3d, DVec3, PhysicsError, Quat, Vec3, WorldPos3};
use baryx_foundation::math::{Vec2, flush_subnormal_f32, flush_subnormal_f64_eps};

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
pub enum Controls {
    Car,
    Motorcycle(MotorcycleInput3d, Lean),
    Tracked(TrackedVehicleInput3d),
}

// Shared bound for probe overtravel, reconciliation and detached state.
pub(crate) const MAX_COMPRESSION: f32 = 1.0e6;
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct DriveState {
    pub dt: f32,
    pub drive_active: f32,
    pub shaft_left: f32,
    pub shaft_right: f32,
    pub clutch: f32,
    pub previous_rpm: f32,
    pub belt_left: f32,
    pub belt_right: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct WheelHistory {
    pub brake: f32,
    pub brake_used: f32,
    pub warm: bool,
    // Unclamped probe travel includes overrun into the stop.
    pub travel: f32,
    pub initial_spin: f32,
    // Longitudinal and lateral speeds sampled before external host impulses.
    pub patch_velocity: Vec2,
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Setup {
    pub ready: bool,
    pub push_limit: f32,
    pub cone_error: f32,
    pub lean_spring: f32,
    pub lean_damping: f32,
    pub lean_limit: f32,
    pub roll_axis: Vec3,
    pub cone_axis: Vec3,
    pub gravity_delta: Vec3,
    pub chassis: Mobility,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) enum SupportKind {
    #[default]
    StaticOrKinematic,
    DynamicDeck {
        wake: bool,
    },
    ArticulationLink,
}
impl SupportKind {
    pub fn requests_wake(self) -> bool {
        matches!(self, Self::DynamicDeck { wake: true })
    }
}
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Corner {
    pub support: SupportKind,
    pub alignment: f32,
    pub compression: f32,
    pub load: f32,
    pub stiffness: f32,
    pub bump: f32,
    pub rebound: f32,
    pub stop: f32,

    pub reference_speed: f32,
    pub blend: f32,

    pub arm: Vec3,
    pub ground_arm: Vec3,
    pub prescribed: Vec3,
    pub forward: Vec3,
    pub right: Vec3,
    pub ground: Mobility,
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

/// Only persistent data crosses controller and binary checkpoint boundaries.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Checkpoint<P> {
    pub drive: DriveState,
    pub history: [WheelHistory; MAX_WHEELS],
    pub excluded: Arc<Vec<BodyId>>,
    pub controls: Controls,
    pub wheels: [WheelState3d<P>; MAX_WHEELS],
    pub drivetrain: DrivetrainState,
    pub shift_time: f32,
    pub prepared_tick: Option<u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Frame<P> {
    pub setup: Setup,
    pub drive: DriveState,
    pub history: [WheelHistory; MAX_WHEELS],
    pub corners: [Corner; MAX_WHEELS],
    pub ext_corners: [CornerExt; MAX_WHEELS],
    pub links: [Option<LinkSupport>; MAX_WHEELS],
    pub excluded: Arc<Vec<BodyId>>,
    pub controls: Controls,
    pub wheels: [WheelState3d<P>; MAX_WHEELS],
    pub drivetrain: DrivetrainState,
    pub shift_time: f32,
    pub prepared_tick: Option<u64>,
}

impl<P: WorldPos3> Frame<P> {
    pub fn checkpoint(&self) -> Checkpoint<P> {
        Checkpoint {
            drive: self.drive,
            history: self.history,
            excluded: self.excluded.clone(),
            controls: self.controls,
            wheels: self.wheels,
            drivetrain: self.drivetrain,
            shift_time: self.shift_time,
            prepared_tick: self.prepared_tick,
        }
    }
    pub fn copy_from_checkpoint(&mut self, c: &Checkpoint<P>) {
        self.drive = c.drive;
        self.history = c.history;
        self.excluded.clone_from(&c.excluded);
        self.controls = c.controls;
        self.wheels = c.wheels;
        self.drivetrain = c.drivetrain;
        self.shift_time = c.shift_time;
        self.prepared_tick = c.prepared_tick;
        self.setup = Default::default();
        self.corners.fill(Corner::default());
        self.ext_corners.fill(CornerExt::default());
        self.links.fill(None);
    }
    #[inline(never)]
    pub fn clone_boxed(&self) -> Box<Self> {
        Box::new(self.clone())
    }
    #[inline(never)]
    pub fn new_boxed(idle_rpm: f32) -> Box<Self> {
        Box::new(Self {
            setup: Default::default(),
            drive: Default::default(),
            history: [WheelHistory::default(); MAX_WHEELS],
            corners: [Corner::default(); MAX_WHEELS],
            ext_corners: [CornerExt::default(); MAX_WHEELS],
            links: [None; MAX_WHEELS],
            excluded: Arc::default(),
            controls: Controls::Car,
            wheels: [WheelState3d::default(); MAX_WHEELS],
            drivetrain: DrivetrainState {
                gear: Gear::Forward(1),
                engine_rpm: idle_rpm,
            },
            shift_time: 0.0,
            prepared_tick: None,
        })
    }
    #[cfg(test)]
    pub fn from_checkpoint(c: &Checkpoint<P>) -> Self {
        Self {
            drive: c.drive,
            history: c.history,
            excluded: c.excluded.clone(),
            controls: c.controls,
            wheels: c.wheels,
            drivetrain: c.drivetrain,
            shift_time: c.shift_time,
            prepared_tick: c.prepared_tick,
            setup: Default::default(),
            corners: [Corner::default(); MAX_WHEELS],
            ext_corners: [CornerExt::default(); MAX_WHEELS],
            links: [None; MAX_WHEELS],
        }
    }
    pub fn new(idle_rpm: f32) -> Self {
        Self {
            setup: Default::default(),
            drive: Default::default(),
            history: [WheelHistory::default(); MAX_WHEELS],
            corners: [Corner::default(); MAX_WHEELS],
            ext_corners: [CornerExt::default(); MAX_WHEELS],
            links: [None; MAX_WHEELS],
            excluded: Arc::default(),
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
    pub(crate) fn visit(&self, frame: &Frame<P>, mut emit: impl FnMut(u32)) {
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
                    bits(lean.command),
                    bits(lean.resultant.x),
                    bits(lean.resultant.y),
                    bits(lean.resultant.z),
                    u32::from(lean.active),
                ],
            ),
        }
        let d = frame.drive;
        push_words(
            &mut emit,
            [
                d.dt,
                d.drive_active,
                d.shaft_left,
                d.shaft_right,
                d.clutch,
                d.previous_rpm,
                d.belt_left,
                d.belt_right,
            ]
            .map(bits),
        );
        // Sorted unique handles, shared by live frames and rollback checkpoints.
        emit(frame.excluded.len() as u32);
        for id in frame.excluded.iter() {
            push_words(&mut emit, [id.index, id.generation]);
        }
        for h in &frame.history[..self.wheel_count] {
            push_words(
                &mut emit,
                [
                    bits(h.brake),
                    bits(h.brake_used),
                    u32::from(h.warm),
                    bits(h.travel),
                    bits(h.initial_spin),
                    bits(h.patch_velocity.x),
                    bits(h.patch_velocity.y),
                ],
            );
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
                    bits(wheel.aligning_torque),
                ],
            );
        }
    }

    pub(crate) fn decode(&self, bytes: &[u8]) -> Result<Frame<P>> {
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
                    command: reader.scalar()?,
                    resultant: Vec3::new(reader.scalar()?, reader.scalar()?, reader.scalar()?),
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
        frame.drive = DriveState {
            dt: reader.scalar()?,
            drive_active: reader.scalar()?,
            shaft_left: reader.scalar()?,
            shaft_right: reader.scalar()?,
            clutch: reader.scalar()?,
            previous_rpm: reader.scalar()?,
            belt_left: reader.scalar()?,
            belt_right: reader.scalar()?,
        };
        let d = frame.drive;
        require(
            (d.previous_rpm == 0. || (self.idle_rpm..=self.redline_rpm).contains(&d.previous_rpm))
                && (if prepared_tick.is_some() {
                    (1e-8..=1e3).contains(&d.dt)
                } else {
                    d.dt == 0.
                })
                && (0.0..=1.).contains(&d.clutch)
                && (d.drive_active == 0. || d.drive_active == 1.)
                && (-1.0..=1.).contains(&d.shaft_left)
                && (-1.0..=1.).contains(&d.shaft_right),
        )?;
        // Check the entire variable-length region before reserving, even on wasm32.
        const HISTORY_WORDS: usize = 7;
        const WHEEL_WORDS: usize = 42;
        let count = reader.word()? as usize;
        let tail = self.wheel_count * (HISTORY_WORDS + WHEEL_WORDS);
        let handles = reader
            .0
            .len()
            .checked_sub(tail)
            .ok_or(PhysicsError::InvalidParameter)?;
        require(count.checked_mul(2) == Some(handles))?;
        if count != 0 {
            let mut ids = Vec::new();
            ids.try_reserve_exact(count)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            for _ in 0..count {
                let id = BodyId::from_raw(reader.word()?, reader.word()?);
                require(!id.is_null() && ids.last().is_none_or(|&last| last < id))?;
                ids.push(id);
            }
            frame.excluded = Arc::new(ids);
        }
        for h in &mut frame.history[..self.wheel_count] {
            h.brake = reader.scalar()?;
            h.brake_used = reader.scalar()?;
            h.warm = match reader.word()? {
                0 => false,
                1 => true,
                _ => return Err(PhysicsError::InvalidParameter),
            };
            h.travel = reader.scalar()?;
            h.initial_spin = reader.scalar()?;
            h.patch_velocity = Vec2::new(reader.scalar()?, reader.scalar()?);
            require(h.brake >= 0. && h.brake_used.abs() <= h.brake)?;
        }
        for (wheel, h) in frame.wheels[..self.wheel_count]
            .iter_mut()
            .zip(&frame.history)
        {
            *wheel = reader.wheel()?;
            wheel.aligning_torque = reader.scalar()?;
            require(
                wheel.grounded || (!h.warm && h.travel == 0. && h.patch_velocity == Vec2::ZERO),
            )?;
        }
        require(reader.0.next().is_none())?;
        Ok(frame)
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

struct Reader<I>(I);

impl<I: Iterator<Item = u32>> Reader<I> {
    fn word(&mut self) -> Result<u32> {
        self.0.next().ok_or(PhysicsError::InvalidParameter)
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
    fn exclusions_reject_invalid_counts_nulls_duplicates_and_unsorted_handles() {
        let desc = crate::VehicleDesc3d::new(alloc::vec![crate::WheelDesc3d::new(Vec3::ZERO)]);
        let codec = FrameCodec::<Vec3>::new([0; 32], &desc, Controls::Car);
        let mut frame = Frame::new(850.);
        frame.excluded = Arc::new(alloc::vec![BodyId::from_raw(3, 1), BodyId::from_raw(7, 1)]);
        let mut bytes = Vec::new();
        codec.visit(&frame, |word| bytes.extend_from_slice(&word.to_le_bytes()));
        assert_eq!(codec.decode(&bytes).unwrap(), frame);
        for (word, value) in [(0, u32::MAX), (0, 1), (0, 3), (2, 0), (3, 3), (3, 2)] {
            let offset = (8 + 6 + 8 + word) * 4;
            let mut bad = bytes.clone();
            bad[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            assert_eq!(codec.decode(&bad), Err(PhysicsError::InvalidParameter));
        }
    }

    #[test]
    fn tiny_wheel_positions_flush_and_noncanonical_nulls_fail() {
        let desc = crate::VehicleDesc3d::new(alloc::vec![crate::WheelDesc3d::new(Vec3::ZERO)]);
        let codec = FrameCodec::<Vec3>::new([0; 32], &desc, Controls::Car);
        let mut frame = Frame::new(850.);
        frame.wheels[0].world_wheel_transform.p = Vec3::new(1e-21, -1e-21, -0.);
        frame.wheels[0].contact_point = Vec3::splat(-1e-21);
        let mut bytes = Vec::new();
        codec.visit(&frame, |x| bytes.extend_from_slice(&x.to_le_bytes()));
        let decoded = codec.decode(&bytes).unwrap();
        assert_eq!(decoded.wheels[0].contact_point, Vec3::ZERO);
        assert_eq!(decoded.wheels[0].world_wheel_transform.p, Vec3::ZERO);
        let mut canonical = Vec::new();
        codec.visit(&decoded, |x| canonical.extend_from_slice(&x.to_le_bytes()));
        assert_eq!(canonical, bytes);
        let excluded = 8 + 6 + 8;
        let wheel = excluded + 1 + 7;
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
        ext.visit(&Frame::new(850.), |x| {
            base.extend_from_slice(&x.to_le_bytes())
        });
        let mut frame = ext.decode(&base).unwrap();
        frame.wheels[1].aligning_torque = 12.5;
        base.clear();
        ext.visit(&frame, |x| base.extend_from_slice(&x.to_le_bytes()));
        assert_eq!(ext.decode(&base).unwrap(), frame);
        let last = base.len() - 4;
        assert!(ext.decode(&base[..last]).is_err());
        for word in [(-0.0f32).to_bits(), 1, f32::NAN.to_bits()] {
            base[last..].copy_from_slice(&word.to_le_bytes());
            assert!(ext.decode(&base).is_err());
        }
        base[last..].copy_from_slice(&0u32.to_le_bytes());
        base.extend_from_slice(&0u32.to_le_bytes());
        assert!(ext.decode(&base).is_err());
    }
}
