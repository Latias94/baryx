use alloc::{vec, vec::Vec};

use baryx_3d::{BodyId, CollisionFilter, Cylinder3d, Shape3d, Sphere3d, Vec3};
use baryx_foundation::{
    fp_guard::DeterministicFpGuard,
    hash::CanonicalHasher,
    math::{abs_f32, sin_cos},
};

use crate::{Result, finite, require};

pub(crate) const MAX_WHEELS: usize = 32;

/// Geometry swept down the suspension axis of a wheel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WheelProbeMode {
    /// A centerline ray, with the wheel radius subtracted from the hit distance.
    #[default]
    Raycast = 0,
    /// A sphere of the wheel's radius, suitable for rounded curb contact.
    SphereCast = 1,
    /// A cylinder aligned to the steered axle, with caps at half the tire width.
    CylinderCast = 2,
    /// Five steered rays sharing one suspension and tire budget. The first support
    /// sets travel. Compatible samples on that body share the force and grip.
    MultiRayPatch = 3,
}

/// Spring rates expressed directly or as a natural frequency of the sprung corner.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpringSettings {
    /// Explicit spring and separate compression/rebound damper rates.
    Rates {
        /// Spring stiffness in N/m.
        stiffness: f32,
        /// Compression damping in N·s/m.
        bump_damping: f32,
        /// Extension damping in N·s/m.
        rebound_damping: f32,
    },
    /// Use live corner effective mass.
    EffectiveFrequency {
        /// Natural frequency in Hz.
        frequency_hz: f32,
        /// Fraction of critical damping.
        damping_ratio: f32,
    },
    /// Frequency and damping ratio using a prescribed corner mass.
    Frequency {
        /// Undamped natural frequency in Hz.
        frequency_hz: f32,
        /// Ratio to critical damping.
        damping_ratio: f32,
        /// Sprung corner mass in kg.
        sprung_mass: f32,
    },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SpringRates {
    pub stiffness: f32,
    pub bump: f32,
    pub rebound: f32,
}

impl SpringSettings {
    pub(crate) fn rates(self) -> Result<SpringRates> {
        self.at_mass(1.)
    }
    pub(crate) fn at_mass(self, mass: f32) -> Result<SpringRates> {
        let rates = match self {
            Self::EffectiveFrequency {
                frequency_hz,
                damping_ratio,
            } => {
                return Self::Frequency {
                    frequency_hz,
                    damping_ratio,
                    sprung_mass: mass,
                }
                .rates();
            }
            Self::Rates {
                stiffness,
                bump_damping,
                rebound_damping,
            } => SpringRates {
                stiffness,
                bump: bump_damping,
                rebound: rebound_damping,
            },
            Self::Frequency {
                frequency_hz,
                damping_ratio,
                sprung_mass,
            } => {
                positive(&[frequency_hz, damping_ratio, sprung_mass])?;
                let omega = core::f64::consts::TAU * f64::from(frequency_hz);
                let m = f64::from(sprung_mass);
                let damper = (2.0 * f64::from(damping_ratio) * omega * m) as f32;
                SpringRates {
                    stiffness: (m * omega * omega) as f32,
                    bump: damper,
                    rebound: damper,
                }
            }
        };
        positive(&[rates.stiffness, rates.bump, rates.rebound])?;
        Ok(rates)
    }
}

/// Spring, damper and travel measured from the wheel hardpoint to the wheel center.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SuspensionSettings {
    /// Spring and damper rates.
    pub spring: SpringSettings,
    /// Length in metres at which the spring contributes only preload.
    pub rest_length: f32,
    /// Length in metres where the progressive load from the bump stop begins.
    pub min_length: f32,
    /// Full droop length in metres and the end of the probe.
    pub max_length: f32,
    /// Spring load in newtons at rest length.
    pub preload: f32,
    /// Extra spring compliance in m/N below minimum length. Must be positive.
    pub bump_stop_compliance: f32,
}

impl Default for SuspensionSettings {
    fn default() -> Self {
        Self {
            spring: SpringSettings::Rates {
                stiffness: 32_000.0,
                bump_damping: 3_400.0,
                rebound_damping: 4_200.0,
            },
            rest_length: 0.4,
            min_length: 0.12,
            max_length: 0.55,
            preload: 0.0,
            bump_stop_compliance: 1.0 / 140_000.0,
        }
    }
}

/// Longitudinal slip ratio or lateral angle (radians) at breakaway.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlipCurve {
    /// Peak multiplier on the surface coefficient.
    pub peak: f32,
    /// Slip at maximum grip.
    pub peak_slip: f32,
    /// End of the descending branch.
    pub slide_slip: f32,
    /// Fraction of peak grip retained while sliding.
    pub sliding: f32,
}
impl Default for SlipCurve {
    fn default() -> Self {
        Self {
            peak: 1.,
            peak_slip: 0.12,
            slide_slip: 0.45,
            sliding: 0.83,
        }
    }
}
/// Anisotropic brush curves sharing a Coulomb ellipse.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TireSettings {
    /// Drive response.
    pub longitudinal: SlipCurve,
    /// Cornering response.
    pub lateral: SlipCurve,
    /// Total tire/surface coefficient of friction. Zero gives a frictionless tire.
    pub friction: f32,
    /// Initial normalized force gradient per unit longitudinal slip ratio.
    pub longitudinal_stiffness: f32,
    /// Initial normalized force gradient per radian of lateral slip angle.
    pub lateral_stiffness: f32,
    /// Speed in m/s below which the solver uses static grip. The transition to
    /// the rolling brush model ends at twice this speed.
    pub static_speed: f32,
    /// Sublinear load sensitivity coefficient `k_ls >= 0.0`. Zero (default) gives linear Coulomb grip.
    pub load_sensitivity: f32,
    /// Reference normal load `F_z0` in newtons for load-sensitivity scaling (default `3_000.0`).
    /// Must be positive when `load_sensitivity > 0.0`.
    pub reference_load: f32,
    /// Pneumatic trail `t_p` in metres (`>= 0.0`, default `0.0`) for self-aligning torque
    /// `M_z = -t_p * F_lat` reported in [`crate::WheelState3d::aligning_torque`].
    pub pneumatic_trail: f32,
}

pub(crate) const DEFAULT_TIRE_REFERENCE_LOAD: f32 = 3_000.0;

impl TireSettings {
    /// Evaluates the sublinear load-sensitivity friction multiplier for `normal_force` (N).
    ///
    /// Returns `1.0` when `load_sensitivity == 0.0`, and
    /// `max(0.2, 1.0 - load_sensitivity * (F_z - F_z0) / F_z0)` otherwise.
    #[inline]
    pub fn load_sensitivity_scale(self, normal_force: f32) -> f32 {
        if self.load_sensitivity == 0.0 {
            return 1.0;
        }
        baryx_foundation::math::max_f32(
            0.2,
            1.0 - self.load_sensitivity * (normal_force - self.reference_load)
                / self.reference_load,
        )
    }
}

impl Default for TireSettings {
    fn default() -> Self {
        Self {
            longitudinal: Default::default(),
            lateral: Default::default(),
            friction: 1.0,
            longitudinal_stiffness: 12.0,
            lateral_stiffness: 9.0,
            static_speed: 0.5,
            load_sensitivity: 0.0,
            reference_load: DEFAULT_TIRE_REFERENCE_LOAD,
            pneumatic_trail: 0.0,
        }
    }
}

/// Aerodynamic drag and downforce settings applied to a vehicle chassis.
///
/// Drag acts through the chassis center of mass with implicit stability clamping so velocity
/// asymptotically decays toward zero without overshooting or reversing. Downforce acts at
/// [`Self::pressure_center_local`] in chassis-local transform coordinates (relative to the body
/// origin, so an offset-COM chassis receives the physical pitching/rolling moment even when
/// `pressure_center_local == Vec3::ZERO`).
///
/// Disabled by default (`drag_coefficient = 0.0`, `downforce_coefficient = 0.0`) so existing
/// simulations and golden hashes remain bit-identical.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AeroSettings {
    /// Dimensionless drag coefficient `C_D >= 0.0` (applied at chassis COM). Zero disables drag.
    pub drag_coefficient: f32,
    /// Dimensionless downforce coefficient `C_L >= 0.0` (applied at `pressure_center_local`).
    /// Zero disables aerodynamic downforce.
    pub downforce_coefficient: f32,
    /// Reference frontal area `A` in m² (`>= 0.0`, default `2.2`).
    pub frontal_area: f32,
    /// Air density `rho` in kg/m³ (`>= 0.0`, default `1.225`).
    pub air_density: f32,
    /// Aerodynamic downforce center of pressure in chassis-local body-origin metres
    /// (default `Vec3::ZERO`).
    pub pressure_center_local: Vec3,
}

impl Default for AeroSettings {
    fn default() -> Self {
        Self {
            drag_coefficient: 0.0,
            downforce_coefficient: 0.0,
            frontal_area: 2.2,
            air_density: 1.225,
            pressure_center_local: Vec3::ZERO,
        }
    }
}

impl AeroSettings {
    /// Returns whether either drag or downforce is active with positive area and density.
    #[inline]
    pub fn is_enabled(self) -> bool {
        (self.drag_coefficient > 0.0 || self.downforce_coefficient > 0.0)
            && self.frontal_area > 0.0
            && self.air_density > 0.0
    }

    pub(crate) fn validate(self) -> Result {
        nonnegative(&[
            self.drag_coefficient,
            self.downforce_coefficient,
            self.frontal_area,
            self.air_density,
        ])?;
        finite(self.pressure_center_local.length_squared().is_finite())
    }
}

/// Optional anti-rollover self-righting torque assist for flipped or tipped vehicles at low speed.
///
/// Disabled by default (`enabled = false`, `torque = 0.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelfRightingSettings {
    /// Enables the uprighting torque assist.
    pub enabled: bool,
    /// Chassis tilt angle from gravity up in radians above which uprighting engages
    /// (default `1.05` rad, approximately 60°).
    pub trigger_angle: f32,
    /// Maximum linear speed in m/s below which uprighting engages (default `3.0`).
    pub max_speed: f32,
    /// Maximum uprighting torque magnitude in N·m (default `0.0`).
    pub torque: f32,
    /// Angular damping torque gain in N·m·s/rad applied along the righting axis (default `800.0`).
    pub damping: f32,
}

impl Default for SelfRightingSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            trigger_angle: 1.05,
            max_speed: 3.0,
            torque: 0.0,
            damping: 800.0,
        }
    }
}

impl SelfRightingSettings {
    /// Creates an enabled self-righting configuration with the given uprighting torque in N·m.
    pub fn with_torque(torque: f32) -> Self {
        Self {
            enabled: true,
            torque,
            ..Self::default()
        }
    }

    /// Returns whether uprighting torque is enabled and positive.
    #[inline]
    pub fn is_enabled(self) -> bool {
        self.enabled && self.torque > 0.0
    }

    pub(crate) fn validate(self) -> Result {
        nonnegative(&[
            self.trigger_angle,
            self.max_speed,
            self.torque,
            self.damping,
        ])?;
        require(self.trigger_angle <= core::f32::consts::PI)
    }
}

/// Geometry and controls for one virtual wheel in chassis space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelDesc3d {
    /// Local unit direction of extension.
    pub suspension_direction: Vec3,
    /// Local unit steering axis including caster.
    pub steering_axis: Vec3,
    /// Unsteered toe and camber.
    pub orientation: baryx_3d::Quat,
    /// Optional local roll center for chassis forces.
    pub force_point: Option<Vec3>,
    /// Inward rim rounding in metres for the swept cylinder. Zero preserves sharp rims.
    pub shoulder_radius: f32,
    /// Optional independent sphere radius.
    pub probe_radius: Option<f32>,
    /// Ray origin lift for thin decks in metres.
    pub probe_clearance: f32,
    /// Spin decay per second.
    pub angular_damping: f32,
    /// Mounting hardpoint in chassis-local metres.
    pub mount: Vec3,
    /// Wheel radius in metres.
    pub radius: f32,
    /// Full wheel width in metres. Nonpositive widths collapse multi-ray shoulders.
    pub width: f32,
    /// Spin inertia in kg·m².
    pub inertia: f32,
    /// Contact probe geometry.
    pub probe: WheelProbeMode,
    /// Suspension and damper settings.
    pub suspension: SuspensionSettings,
    /// Tire grip settings.
    pub tire: TireSettings,
    /// Whether this wheel receives steering input.
    pub steer: bool,
    /// Maximum service brake torque in N·m.
    pub brake_torque: f32,
    /// Maximum handbrake torque in N·m. Zero disables this brake on the wheel.
    pub handbrake_torque: f32,
}

impl WheelDesc3d {
    /// Creates a default unsteered wheel descriptor at a hardpoint.
    pub fn new(mount: Vec3) -> Self {
        Self {
            suspension_direction: -Vec3::Y,
            steering_axis: Vec3::Y,
            orientation: baryx_3d::Quat::IDENTITY,
            force_point: None,
            shoulder_radius: 0.,
            probe_radius: None,
            probe_clearance: 0.05,
            angular_damping: 0.1,
            mount,
            radius: 0.35,
            width: 0.22,
            inertia: 1.2,
            probe: WheelProbeMode::Raycast,
            suspension: SuspensionSettings::default(),
            tire: TireSettings::default(),
            steer: false,
            brake_torque: 1_800.0,
            handbrake_torque: 0.0,
        }
    }

    pub(crate) fn shape(self) -> Result<Option<Shape3d>> {
        match self.probe {
            WheelProbeMode::Raycast | WheelProbeMode::MultiRayPatch => Ok(None),
            WheelProbeMode::SphereCast => Ok(Some(Shape3d::Sphere(Sphere3d::try_new(
                self.probe_radius.unwrap_or(self.radius),
            )?))),
            WheelProbeMode::CylinderCast => Ok(Some(Shape3d::from(
                Cylinder3d::try_new(self.width * 0.5, self.radius)?
                    .rounded_support(self.shoulder_radius)?,
            ))),
        }
    }

    fn validate(self) -> Result {
        let s = self.suspension;
        let t = self.tire;
        finite(
            self.mount.length_squared().is_finite()
                && self
                    .force_point
                    .is_none_or(|v| v.length_squared().is_finite()),
        )?;
        for axis in [self.suspension_direction, self.steering_axis] {
            require(abs_f32(axis.length_squared() - 1.) < 1e-5)?;
        }
        require(
            self.orientation.is_finite()
                && abs_f32(self.orientation.dot(self.orientation) - 1.) < 1e-5,
        )?;
        nonnegative(&[self.angular_damping, self.probe_clearance])?;
        if self.probe == WheelProbeMode::MultiRayPatch && self.width <= 0. {
            finite(self.width.is_finite())?;
            require(self.shoulder_radius == 0.)?;
        } else {
            positive(&[self.width])?;
            require(
                self.shoulder_radius >= 0.
                    && self.shoulder_radius < self.width * 0.5
                    && self.shoulder_radius < self.radius,
            )?;
        }
        if let Some(r) = self.probe_radius {
            positive(&[r])?;
            require(r <= self.radius)?;
        }
        for c in [t.longitudinal, t.lateral] {
            positive(&[c.peak_slip, c.slide_slip])?;
            nonnegative(&[c.peak, c.sliding])?;
            require(c.peak_slip < c.slide_slip && c.sliding <= 1.)?;
        }

        positive(&[
            self.radius,
            self.inertia,
            s.rest_length,
            s.max_length,
            s.bump_stop_compliance,
            t.longitudinal_stiffness,
            t.lateral_stiffness,
            t.static_speed,
        ])?;
        nonnegative(&[
            s.min_length,
            s.preload,
            t.friction,
            t.load_sensitivity,
            t.reference_load,
            t.pneumatic_trail,
            self.brake_torque,
            self.handbrake_torque,
        ])?;
        if t.load_sensitivity > 0.0 {
            positive(&[t.reference_load])?;
        }
        require(
            s.min_length < s.max_length && (s.min_length..=s.max_length).contains(&s.rest_length),
        )?;
        let rates = s.spring.rates()?;
        finite(
            (self.radius + s.max_length).is_finite()
                && (self.radius * self.radius / self.inertia).is_finite()
                && (rates.stiffness + 1.0 / s.bump_stop_compliance).is_finite()
                && (2.0 * t.static_speed).is_finite()
                && (self.brake_torque + self.handbrake_torque).is_finite(),
        )?;
        self.shape()?;
        Ok(())
    }
}

/// An anti-roll spring between two wheels on the same axle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AntiRollBarDesc {
    /// Index of the left wheel in the vehicle descriptor.
    pub left: usize,
    /// Index of the right wheel in the vehicle descriptor.
    pub right: usize,
    /// Load transferred per metre of compression difference, in N/m.
    pub stiffness: f32,
}

/// Torque coupling between the two wheels on a differential.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum DifferentialKind {
    /// Split drive torque equally and allow independent wheel speeds.
    #[default]
    Open,
    /// Bias drive torque toward the slower wheel as their speeds diverge.
    LimitedSlip {
        /// Maximum ratio of torque sent to the slower wheel versus the faster wheel.
        max_bias_ratio: f32,
    },
    /// Couple the wheel angular velocities with an internal angular impulse.
    Locked,
}

/// Driven axle and its share of the incoming transmission torque.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DifferentialDesc {
    /// Index of the left driven wheel.
    pub left: usize,
    /// Index of the right driven wheel.
    pub right: usize,
    /// Torque coupling mode.
    pub kind: DifferentialKind,
    /// Positive torque weight relative to the other differentials.
    pub torque_share: f32,
}

impl DifferentialDesc {
    /// Connect one wheel directly to the carrier.
    pub fn single(index: usize, torque_share: f32) -> Self {
        Self {
            left: index,
            right: index,
            kind: DifferentialKind::Open,
            torque_share,
        }
    }
}
/// A point on the linearly interpolated engine torque curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TorquePoint {
    /// Engine speed in revolutions per minute.
    pub rpm: f32,
    /// Full-throttle engine torque in N·m.
    pub torque: f32,
}

/// Virtual engine coupled to the input shaft through the transmission.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineSettings {
    /// Flywheel inertia in kg m².
    pub inertia: f32,
    /// Viscous angular decay per second.
    pub angular_damping: f32,
    /// Clutch torque per rad/s of shaft slip.
    pub clutch_strength: f32,
    /// Idle speed in RPM.
    pub idle_rpm: f32,
    /// Speed at which the engine stops providing torque, in RPM.
    pub redline_rpm: f32,
    /// Strictly ascending torque samples from idle through redline, inclusive.
    pub torque_curve: Vec<TorquePoint>,
}

impl Default for EngineSettings {
    fn default() -> Self {
        Self {
            inertia: 0.28,
            angular_damping: 0.18,
            clutch_strength: 12.,
            idle_rpm: 850.0,
            redline_rpm: 6500.0,
            torque_curve: vec![
                TorquePoint {
                    rpm: 850.0,
                    torque: 195.0,
                },
                TorquePoint {
                    rpm: 3200.0,
                    torque: 330.0,
                },
                TorquePoint {
                    rpm: 5300.0,
                    torque: 270.0,
                },
                TorquePoint {
                    rpm: 6500.0,
                    torque: 0.0,
                },
            ],
        }
    }
}

/// Signed transmission selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gear {
    /// Reverse drive.
    Reverse,
    /// Disconnect the engine from the driven wheels.
    Neutral,
    /// Forward gear number starting at one.
    Forward(u8),
}

/// How a forward gear is selected.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TransmissionMode {
    /// Shift forward gears using RPM thresholds and a shift interval.
    #[default]
    Automatic,
    /// Hold the selected gear until explicitly changed by the driver.
    Manual,
}

/// Forward and reverse drive ratios and automatic shifting thresholds.
#[derive(Clone, Debug, PartialEq)]
pub struct TransmissionSettings {
    /// With automatic gears and no explicit selection, negative throttle
    /// requests reverse and positive throttle requests drive.
    pub auto_reverse: bool,
    /// Automatic or driver-controlled forward gears.
    pub mode: TransmissionMode,
    /// Finite positive ratios in descending order, starting in first gear.
    pub forward_ratios: Vec<f32>,
    /// Magnitude of the reverse ratio.
    pub reverse_ratio: f32,
    /// Multiplier applied to every engaged gear ratio.
    pub final_drive: f32,
    /// Upshift threshold in RPM. Automatic shifts require a threshold below redline.
    pub upshift_rpm: f32,
    /// Downshift threshold in RPM.
    pub downshift_rpm: f32,
    /// Minimum interval between automatic shifts, in seconds.
    pub shift_interval: f32,
}

impl Default for TransmissionSettings {
    fn default() -> Self {
        Self {
            auto_reverse: false,
            mode: TransmissionMode::Automatic,
            forward_ratios: vec![3.2, 2.05, 1.4, 1.05, 0.8],
            reverse_ratio: 3.0,
            final_drive: 3.4,
            upshift_rpm: 5600.0,
            downshift_rpm: 2200.0,
            shift_interval: 0.25,
        }
    }
}

/// Angles applied to wheels with their steering flag set.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SteeringSettings {
    /// All steerable wheels receive the same angle.
    Direct {
        /// Maximum absolute steering angle in radians.
        max_angle: f32,
    },
    /// Correct individual angles using each wheel's lateral hardpoint offset.
    Ackermann {
        /// Maximum centerline steering angle in radians.
        max_angle: f32,
        /// Distance between the steerable and fixed axles in metres.
        wheelbase: f32,
    },
}

impl Default for SteeringSettings {
    fn default() -> Self {
        Self::Direct { max_angle: 0.55 }
    }
}

/// Inputs for one fixed vehicle tick.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VehicleInput {
    /// Airborne local X command, saturated to `[-1, 1]`.
    pub air_pitch: f32,
    /// Airborne local Z command, saturated to `[-1, 1]`.
    pub air_roll: f32,
    /// Airborne local Y command, saturated to `[-1, 1]`.
    pub air_yaw: f32,
    /// Throttle in [0, 1], or [-1, 1] with automatic reverse and no gear selection.
    pub throttle: f32,
    /// Service brake pedal in [0, 1].
    pub brake: f32,
    /// Parking or handbrake lever in [0, 1].
    pub handbrake: f32,
    /// Steering in [-1, 1]. Positive turns toward chassis +X.
    pub steer: f32,
    /// Optional gear selection. In automatic mode, forward selection accepts
    /// first gear as the drive range and retains the current automatic gear
    /// when that range is already engaged.
    pub gear: Option<Gear>,
}

impl VehicleInput {
    pub(crate) fn validate(self, transmission: &TransmissionSettings) -> Result {
        finite(
            [
                self.throttle,
                self.brake,
                self.handbrake,
                self.steer,
                self.air_pitch,
                self.air_roll,
                self.air_yaw,
            ]
            .into_iter()
            .all(f32::is_finite),
        )?;
        require(
            (self.throttle >= 0. || (transmission.auto_reverse && self.gear.is_none()))
                && [abs_f32(self.throttle), self.brake, self.handbrake]
                    .into_iter()
                    .all(|x| (0.0..=1.0).contains(&x))
                && (-1.0..=1.0).contains(&self.steer),
        )?;
        if let Some(Gear::Forward(number)) = self.gear {
            require(
                (1..=transmission.forward_ratios.len()).contains(&usize::from(number))
                    && (transmission.mode == TransmissionMode::Manual || number == 1),
            )?;
        }
        Ok(())
    }
}

/// Configuration for one chassis. Descriptor order is the contact solve order.
#[derive(Clone, Debug, PartialEq)]
pub struct VehicleDesc3d {
    /// Shared immutable terrain responses. None retains the original tire model.
    pub surface_table: Option<alloc::sync::Arc<crate::VehicleSurfaceTable3d>>,
    /// Optional airborne control, disabled by default.
    pub air_control: crate::AirControl3d,
    /// Maximum torque bias between carriers.
    pub center_bias_ratio: f32,
    /// Minimum cosine against gravity up.
    pub min_support_dot: f32,
    /// Pitch/roll cone about gravity up in radians.
    pub max_pitch_roll_angle: Option<f32>,
    /// World acceleration replacing chassis gravity.
    pub gravity_override: Option<Vec3>,
    /// Reuse a static contact plane between probes for this many ticks.
    /// Multi-ray patches always resample their individual surfaces.
    pub probe_skip_ticks: u8,
    /// Between one and 32 wheels, in stable telemetry and axle index order.
    pub wheels: Vec<WheelDesc3d>,
    /// Anti-roll springs. Each wheel may be on at most one bar.
    pub anti_roll_bars: Vec<AntiRollBarDesc>,
    /// Driven axles. Each driven wheel must appear exactly once.
    pub differentials: Vec<DifferentialDesc>,
    /// Engine curve and RPM limits.
    pub engine: EngineSettings,
    /// Gear ratios and shift settings.
    pub transmission: TransmissionSettings,
    /// Steering geometry.
    pub steering: SteeringSettings,
    /// Collision layers for the wheel probes. Sensors and the chassis are always excluded.
    pub probe_filter: CollisionFilter,
    /// Triangle sidedness for every wheel probe. Defaults to front faces only.
    pub probe_back_face_mode: baryx_3d::BackFaceMode,
    /// Optional aerodynamic drag and downforce model (default disabled).
    pub aero: AeroSettings,
    /// Optional low-speed anti-rollover uprighting assist (default disabled).
    pub self_righting: SelfRightingSettings,
    /// Dynamic-support mass-ratio threshold (`chassis_mass / support_mass`) above which wheel
    /// reaction impulses and effective compliance are attenuated for light rubble stability.
    /// Zero (default) disables attenuation and preserves exact equal-and-opposite coupling.
    pub rubble_mass_ratio_threshold: f32,
    /// Optional minimum effective wheel-solve substep resolution (`0` = default 6 PGS sweeps,
    /// max `64`). Increases in-block wheel PGS sweeps when larger than the host substep count.
    pub min_solver_substeps: u32,
    /// Optional upper bound on per-wheel normal impulse (suspension + bump stop) over one tick
    /// `dt`, in N·s (`None` = unlimited). Helps prevent velocity spikes on sharp rubble corners.
    pub max_wheel_impulse: Option<f32>,
}

impl VehicleDesc3d {
    /// Builds a descriptor with default engine, gears and steering. Registering
    /// a controller validates the descriptor before installing it in a world.
    pub fn new(wheels: Vec<WheelDesc3d>) -> Self {
        Self {
            center_bias_ratio: 1.,
            min_support_dot: 0.15,
            max_pitch_roll_angle: None,
            gravity_override: None,
            probe_skip_ticks: 0,
            wheels,
            anti_roll_bars: Vec::new(),
            differentials: Vec::new(),
            engine: EngineSettings::default(),
            transmission: TransmissionSettings::default(),
            steering: SteeringSettings::default(),
            probe_filter: CollisionFilter::ALL,
            probe_back_face_mode: baryx_3d::BackFaceMode::IgnoreBackFaces,
            aero: AeroSettings::default(),
            self_righting: SelfRightingSettings::default(),
            surface_table: None,
            air_control: Default::default(),
            rubble_mass_ratio_threshold: 0.0,
            min_solver_substeps: 0,
            max_wheel_impulse: None,
        }
    }

    /// Returns whether an existing wheel receives torque through a differential.
    pub fn is_wheel_driven(&self, index: usize) -> bool {
        index < self.wheels.len()
            && self
                .differentials
                .iter()
                .any(|diff| diff.left == index || diff.right == index)
    }

    /// Validates numerical settings and checks wheel ownership and axle indices.
    pub fn validate(&self) -> Result {
        let _fp = DeterministicFpGuard::enter();
        require((1..=MAX_WHEELS).contains(&self.wheels.len()))?;
        for wheel in &self.wheels {
            wheel.validate()?;
        }

        let (angle, wheelbase) = match self.steering {
            SteeringSettings::Direct { max_angle } => (max_angle, None),
            SteeringSettings::Ackermann {
                max_angle,
                wheelbase,
            } => (max_angle, Some(wheelbase)),
        };
        positive(&[angle])?;
        require(angle < core::f32::consts::FRAC_PI_2)?;
        if let Some(wheelbase) = wheelbase {
            positive(&[wheelbase])?;
            let (sin, cos) = sin_cos(angle);
            for wheel in self.wheels.iter().filter(|wheel| wheel.steer) {
                require(wheelbase * cos > abs_f32(wheel.mount.x) * sin)?;
            }
        }

        let mut used = 0;
        for bar in &self.anti_roll_bars {
            axle(&mut used, bar.left, bar.right, self.wheels.len())?;
            positive(&[bar.stiffness])?;
        }
        let mut used = 0;
        let mut total_share = 0.0;
        for diff in &self.differentials {
            if diff.left == diff.right {
                require(
                    diff.kind == DifferentialKind::Open
                        && diff.left < self.wheels.len()
                        && used & (1 << diff.left) == 0,
                )?;
                used |= 1 << diff.left;
            } else {
                axle(&mut used, diff.left, diff.right, self.wheels.len())?;
            }
            positive(&[diff.torque_share])?;
            total_share += diff.torque_share;
            match diff.kind {
                DifferentialKind::LimitedSlip { max_bias_ratio } => {
                    finite(max_bias_ratio.is_finite())?;
                    require(max_bias_ratio >= 1.0)?;
                }
                DifferentialKind::Locked => {
                    let left = self.wheels[diff.left];
                    let right = self.wheels[diff.right];
                    finite(
                        (left.inertia + right.inertia).is_finite()
                            && ((left.brake_torque + left.handbrake_torque)
                                + (right.brake_torque + right.handbrake_torque))
                                .is_finite(),
                    )?;
                }
                DifferentialKind::Open => {}
            }
        }
        finite(total_share.is_finite())?;
        self.aero.validate()?;
        self.self_righting.validate()?;
        self.air_control.validate()?;
        nonnegative(&[self.rubble_mass_ratio_threshold])?;
        require(self.min_solver_substeps <= 64)?;
        if let Some(limit) = self.max_wheel_impulse {
            positive(&[limit])?;
        }
        self.validate_drivetrain()
    }

    fn validate_drivetrain(&self) -> Result {
        let e = &self.engine;
        let t = &self.transmission;
        positive(&[e.idle_rpm, e.redline_rpm, e.inertia])?;
        nonnegative(&[e.angular_damping, e.clutch_strength])?;
        require(
            self.center_bias_ratio.is_finite()
                && self.center_bias_ratio >= 1.
                && (0.0..=1.).contains(&self.min_support_dot),
        )?;
        if let Some(a) = self.max_pitch_roll_angle {
            require((0.0..=core::f32::consts::PI).contains(&a))?;
        }
        finite(
            self.gravity_override
                .is_none_or(|v| v.length_squared().is_finite()),
        )?;
        require(e.idle_rpm < e.redline_rpm && e.torque_curve.len() >= 2)?;
        for point in &e.torque_curve {
            positive(&[point.rpm])?;
            nonnegative(&[point.torque])?;
        }
        require(
            e.torque_curve.first().is_some_and(|p| p.rpm == e.idle_rpm)
                && e.torque_curve
                    .last()
                    .is_some_and(|p| p.rpm == e.redline_rpm)
                && e.torque_curve.windows(2).all(|p| p[0].rpm < p[1].rpm),
        )?;
        positive(&[
            t.final_drive,
            t.reverse_ratio,
            t.upshift_rpm,
            t.downshift_rpm,
        ])?;
        require(!t.auto_reverse || t.mode == TransmissionMode::Automatic)?;
        nonnegative(&[t.shift_interval])?;
        positive(&t.forward_ratios)?;
        require(
            (1..=usize::from(u8::MAX)).contains(&t.forward_ratios.len())
                && t.forward_ratios.windows(2).all(|pair| pair[0] > pair[1])
                && e.idle_rpm <= t.downshift_rpm
                && t.downshift_rpm < t.upshift_rpm
                && t.upshift_rpm <= e.redline_rpm
                && (t.mode != TransmissionMode::Automatic || t.upshift_rpm < e.redline_rpm),
        )?;
        for ratio in t.forward_ratios.iter().copied().chain([t.reverse_ratio]) {
            positive(&[ratio * t.final_drive])?;
            finite(
                e.torque_curve
                    .iter()
                    .all(|point| (point.torque * (ratio * t.final_drive)).is_finite()),
            )?;
        }
        Ok(())
    }

    pub(crate) fn model_fingerprint(
        &self,
        chassis: BodyId,
        domain: &str,
        settings: &[f32],
    ) -> Result<[u8; 32]> {
        let mut hash = CanonicalHasher::new(domain);
        for word in self.fingerprint(chassis)?.as_chunks::<4>().0 {
            hash.push_u32(u32::from_le_bytes(*word));
        }
        for &value in settings {
            hash.push_f32(value)?;
        }
        Ok(hash.finalize())
    }

    pub(crate) fn fingerprint(&self, chassis: BodyId) -> Result<[u8; 32]> {
        let mut h = CanonicalHasher::new("baryx.vehicle.config.v1");
        h.push_u64(chassis.raw());
        h.push_u32(self.air_control.enabled.into());
        for x in self.air_control.values() {
            h.push_f32(x)?;
        }
        h.push_u32(self.surface_table.is_some().into());
        if let Some(table) = &self.surface_table {
            table.fingerprint(&mut h)?;
        }
        h.push_u32(self.probe_skip_ticks.into());
        h.push_u32(self.gravity_override.is_some().into());
        h.push_vec3(self.gravity_override.unwrap_or_default())?;
        for x in [
            self.center_bias_ratio,
            self.min_support_dot,
            self.max_pitch_roll_angle.unwrap_or(-1.),
            self.engine.inertia,
            self.engine.angular_damping,
            self.engine.clutch_strength,
        ] {
            h.push_f32(x)?;
        }
        h.push_u32(self.probe_filter.memberships);
        h.push_u32(self.probe_filter.filters);
        h.push_u32(u32::from(
            self.probe_back_face_mode == baryx_3d::BackFaceMode::CollideWithBackFaces,
        ));
        h.push_u32(self.wheels.len() as u32);
        for w in &self.wheels {
            let s = w.suspension;
            let r = s.spring.rates()?;
            let t = w.tire;
            h.push_vec3(w.mount)?;
            h.push_vec3(w.suspension_direction)?;
            h.push_vec3(w.steering_axis)?;
            h.push_u32(w.force_point.is_some().into());
            h.push_vec3(w.force_point.unwrap_or_default())?;
            h.push_u32(matches!(s.spring, SpringSettings::EffectiveFrequency { .. }).into());
            for x in [
                w.orientation.x,
                w.orientation.y,
                w.orientation.z,
                w.orientation.w,
                w.angular_damping,
                w.probe_clearance,
                w.shoulder_radius,
                w.probe_radius.unwrap_or(0.),
            ] {
                h.push_f32(x)?;
            }
            for c in [t.longitudinal, t.lateral] {
                for x in [c.peak, c.peak_slip, c.slide_slip, c.sliding] {
                    h.push_f32(x)?;
                }
            }
            h.push_u32(w.probe as u32);
            h.push_u32(u32::from(w.steer));
            for value in [
                w.radius,
                w.width,
                w.inertia,
                w.brake_torque,
                w.handbrake_torque,
                s.rest_length,
                s.min_length,
                s.max_length,
                s.preload,
                s.bump_stop_compliance,
                r.stiffness,
                r.bump,
                r.rebound,
                t.friction,
                t.longitudinal_stiffness,
                t.lateral_stiffness,
                t.static_speed,
            ] {
                h.push_f32(value)?;
            }
        }
        h.push_u32(self.anti_roll_bars.len() as u32);
        for bar in &self.anti_roll_bars {
            h.push_u32(bar.left as u32);
            h.push_u32(bar.right as u32);
            h.push_f32(bar.stiffness)?;
        }
        h.push_u32(self.differentials.len() as u32);
        for diff in &self.differentials {
            h.push_u32(diff.left as u32);
            h.push_u32(diff.right as u32);
            h.push_f32(diff.torque_share)?;
            match diff.kind {
                DifferentialKind::Open => h.push_u32(0),
                DifferentialKind::LimitedSlip { max_bias_ratio } => {
                    h.push_u32(1);
                    h.push_f32(max_bias_ratio)?;
                }
                DifferentialKind::Locked => h.push_u32(2),
            }
        }
        match self.steering {
            SteeringSettings::Direct { max_angle } => {
                h.push_u32(0);
                h.push_f32(max_angle)?;
            }
            SteeringSettings::Ackermann {
                max_angle,
                wheelbase,
            } => {
                h.push_u32(1);
                h.push_f32(max_angle)?;
                h.push_f32(wheelbase)?;
            }
        }
        h.push_f32(self.engine.idle_rpm)?;
        h.push_f32(self.engine.redline_rpm)?;
        h.push_u64(self.engine.torque_curve.len() as u64);
        for point in &self.engine.torque_curve {
            h.push_f32(point.rpm)?;
            h.push_f32(point.torque)?;
        }
        let t = &self.transmission;
        h.push_u32(t.mode as u32);
        h.push_u32(t.auto_reverse.into());
        h.push_u32(t.forward_ratios.len() as u32);
        for ratio in t.forward_ratios.iter().copied().chain([
            t.reverse_ratio,
            t.final_drive,
            t.upshift_rpm,
            t.downshift_rpm,
            t.shift_interval,
        ]) {
            h.push_f32(ratio)?;
        }
        for x in [
            self.aero.drag_coefficient,
            self.aero.downforce_coefficient,
            self.aero.frontal_area,
            self.aero.air_density,
        ] {
            h.push_f32(x)?;
        }
        h.push_vec3(self.aero.pressure_center_local)?;
        h.push_u32(u32::from(self.self_righting.enabled));
        for x in [
            self.self_righting.trigger_angle,
            self.self_righting.max_speed,
            self.self_righting.torque,
            self.self_righting.damping,
            self.rubble_mass_ratio_threshold,
        ] {
            h.push_f32(x)?;
        }
        h.push_u32(self.min_solver_substeps);
        h.push_u32(u32::from(self.max_wheel_impulse.is_some()));
        h.push_f32(self.max_wheel_impulse.unwrap_or(0.0))?;
        for w in &self.wheels {
            h.push_f32(w.tire.load_sensitivity)?;
            h.push_f32(w.tire.reference_load)?;
            h.push_f32(w.tire.pneumatic_trail)?;
        }
        Ok(h.finalize())
    }
}

pub(crate) fn positive(values: &[f32]) -> Result {
    finite(values.iter().copied().all(f32::is_finite))?;
    require(
        values
            .iter()
            .all(|&v| v >= baryx_foundation::math::SUBNORMAL_FLUSH_THRESHOLD),
    )
}

pub(crate) fn nonnegative(values: &[f32]) -> Result {
    finite(values.iter().copied().all(f32::is_finite))?;
    require(values.iter().all(|&v| v >= 0.0))
}

fn axle(mask: &mut u32, left: usize, right: usize, count: usize) -> Result {
    require(left < count && right < count && left != right)?;
    let pair = (1 << left) | (1 << right);
    require(*mask & pair == 0)?;
    *mask |= pair;
    Ok(())
}

#[test]
fn finite_frequency_damping_survives_large_intermediate_products() {
    let rates = SpringSettings::Frequency {
        frequency_hz: 10.,
        damping_ratio: 1e37,
        sprung_mass: 0.01,
    }
    .rates()
    .unwrap();
    assert!(rates.bump > 1e37 && rates.bump < 1.3e37);
    assert_eq!(rates.bump, rates.rebound);
}
