//! Deterministic per-wheel friction combiners, custom tire force callbacks (including Pacejka
//! Magic Formula), three-stage vehicle step hooks, and built-in ABS / TCS / ESC assist.

use baryx_3d::{BodyId, BodyPose3d, ShapeId, Vec3, WorldPos3};
use baryx_foundation::math::{abs_f32, atan, clamp_f32, flush_subnormal_f32, max_f32, sin, tan};

use crate::{
    DrivetrainState, Result, VehicleDesc3d, VehicleInput, WheelState3d,
    desc::{nonnegative, positive},
    finite, require,
};

/// Contact metadata supplied to a [`FrictionCombiner`] for a single grounded wheel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelSurfaceContact {
    /// Wheel index in descriptor order.
    pub wheel_index: usize,
    /// Tire base longitudinal friction (`tire.friction * tire.longitudinal.peak`).
    pub tire_longitudinal_friction: f32,
    /// Tire base lateral friction (`tire.friction * tire.lateral.peak`).
    pub tire_lateral_friction: f32,
    /// Contacted shape's surface friction coefficient.
    pub ground_friction: f32,
    /// Handle of the supporting ground body.
    pub ground_body: BodyId,
    /// Handle of the supporting ground shape.
    pub ground_shape: ShapeId,
    /// Terrain cell material identifier (`0` for untagged shapes).
    pub ground_material_id: u16,
    /// Supporting child, triangle, or terrain cell subshape identifier.
    pub subshape_id: u32,
}

/// Per-wheel surface friction combiner callback (analogous to Jolt `SetCombineFriction`).
///
/// Implementations return `(combined_longitudinal_friction, combined_lateral_friction)`.
/// Both values must be finite and nonnegative; returning negative or non-finite values fails
/// the step transactionally without mutating world or vehicle state.
pub trait FrictionCombiner: Send + Sync {
    /// Computes combined longitudinal and lateral friction coefficients for one wheel contact.
    fn combine(&self, contact: &WheelSurfaceContact) -> (f32, f32);
}

impl<F> FrictionCombiner for F
where
    F: Fn(&WheelSurfaceContact) -> (f32, f32) + Send + Sync,
{
    fn combine(&self, contact: &WheelSurfaceContact) -> (f32, f32) {
        self(contact)
    }
}

/// Live wheel state passed to a [`TireForceCallback`] (analogous to Jolt `SetTireMaxImpulseCallback`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TireForceInput {
    /// Wheel index in descriptor order.
    pub wheel_index: usize,
    /// Estimated suspension normal impulse over the step in N·s (`suspension_force * dt`).
    pub suspension_impulse: f32,
    /// Effective longitudinal friction coefficient (after combiner, hooks, and load sensitivity).
    pub longitudinal_friction: f32,
    /// Effective lateral friction coefficient (after combiner, hooks, and load sensitivity).
    pub lateral_friction: f32,
    /// Signed longitudinal slip ratio `(omega * r - v_long) / ref_speed`.
    pub longitudinal_slip: f32,
    /// Signed lateral slip angle in radians `atan2(v_lat, ref_speed)`.
    pub lateral_slip: f32,
    /// Fixed simulation step duration in seconds.
    pub dt: f32,
}

/// Maximum tire impulses and self-aligning torque produced by a [`TireForceCallback`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TireForceOutput {
    /// Maximum longitudinal impulse magnitude over `dt` in N·s (must be finite and `>= 0.0`).
    pub max_longitudinal_impulse: f32,
    /// Maximum lateral impulse magnitude over `dt` in N·s (must be finite and `>= 0.0`).
    pub max_lateral_impulse: f32,
    /// Self-aligning torque about the steering axis in N·m (must be finite).
    pub aligning_torque: f32,
}

/// Custom per-wheel tire force model callback (Pacejka Magic Formula, drift curves, or arcade models).
///
/// When registered on a vehicle controller via `set_tire_force_callback`, the returned
/// impulse bounds constrain the axes independently before projection onto the surface
/// friction ellipse (bypassing the built-in cubic brush curve), and `aligning_torque`
/// is published to [`WheelState3d::aligning_torque`].
pub trait TireForceCallback: Send + Sync {
    /// Evaluates tire impulse bounds and aligning torque for one grounded wheel.
    fn evaluate(&self, input: &TireForceInput) -> TireForceOutput;

    /// Evaluates with the largest tread or patch speed and the static threshold in m/s.
    /// Existing callbacks can ignore speed and use only the normalized slips.
    fn evaluate_with_speed(
        &self,
        input: &TireForceInput,
        _speed: f32,
        _static_speed: f32,
    ) -> TireForceOutput {
        self.evaluate(input)
    }
}

impl<F> TireForceCallback for F
where
    F: Fn(&TireForceInput) -> TireForceOutput + Send + Sync,
{
    fn evaluate(&self, input: &TireForceInput) -> TireForceOutput {
        self(input)
    }
}

/// Evaluates the deterministic Pacejka Magic Formula:
///
/// `D * sin(C * atan(B * slip - E * (B * slip - atan(B * slip))))`
///
/// Uses `verim::math::sin` and `verim::math::atan` (re-exported through `baryx_foundation::math`)
/// with subnormal flushing for cross-platform bit-exact determinism.
#[inline]
pub fn evaluate_pacejka_magic_formula(b: f32, c: f32, d: f32, e: f32, slip: f32) -> f32 {
    let bx = b * slip;
    let inner = bx - e * (bx - atan(bx));
    flush_subnormal_f32(d * sin(c * atan(inner)))
}

/// Pacejka Magic Formula `(B, C, D, E)` shape coefficients for a single tire axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PacejkaCurve {
    /// Stiffness factor `B` controlling the initial slope (`B * C * D`).
    pub stiffness: f32,
    /// Shape factor `C` controlling peak width and post-peak drop-off (typically `1.3..=1.9`).
    pub shape: f32,
    /// Peak multiplier `D` applied to the combined friction coefficient (typically `1.0`).
    pub peak: f32,
    /// Curvature factor `E` controlling peak location and decay (`<= 1.0`).
    pub curvature: f32,
}

impl PacejkaCurve {
    /// Creates a Pacejka curve with explicit `(B, C, D, E)` coefficients.
    pub const fn new(stiffness: f32, shape: f32, peak: f32, curvature: f32) -> Self {
        Self {
            stiffness,
            shape,
            peak,
            curvature,
        }
    }

    /// Evaluates the signed normalized Pacejka Magic Formula at `slip`.
    #[inline]
    pub fn evaluate(self, slip: f32) -> f32 {
        evaluate_pacejka_magic_formula(self.stiffness, self.shape, self.peak, self.curvature, slip)
    }

    /// Validates that coefficients are finite and physically well-formed.
    pub fn validate(self) -> Result {
        positive(&[self.stiffness, self.shape])?;
        nonnegative(&[self.peak])?;
        finite(self.curvature.is_finite())?;
        require(self.curvature <= 1.0)
    }
}

/// In the controller, grip transitions from static to rolling between one and two
/// times the tire static speed. Direct evaluation without speed uses the rolling curve.
/// Built-in deterministic Pacejka Magic Formula tire model implementing [`TireForceCallback`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PacejkaTireParams {
    /// Longitudinal slip-ratio curve (`B, C, D, E`).
    pub longitudinal: PacejkaCurve,
    /// Lateral slip-angle curve (`B, C, D, E`).
    pub lateral: PacejkaCurve,
    /// Pneumatic trail in metres used to compute self-aligning torque (`M_z = -trail * F_lat`).
    pub pneumatic_trail: f32,
    /// Optional minimum normalized grip floor at zero slip for parked static holds (`0.0` = pure
    /// analytical Pacejka curve).
    pub static_floor: f32,
}

impl Default for PacejkaTireParams {
    fn default() -> Self {
        Self {
            longitudinal: PacejkaCurve::new(10.0, 1.65, 1.0, 0.5),
            lateral: PacejkaCurve::new(8.5, 1.6, 1.0, 0.4),
            pneumatic_trail: 0.035,
            static_floor: 0.0,
        }
    }
}

impl PacejkaTireParams {
    /// Returns a copy with an explicit static zero-slip floor multiplier.
    pub const fn with_static_floor(mut self, static_floor: f32) -> Self {
        self.static_floor = static_floor;
        self
    }

    /// Returns a copy with an explicit pneumatic trail in metres.
    pub const fn with_pneumatic_trail(mut self, pneumatic_trail: f32) -> Self {
        self.pneumatic_trail = pneumatic_trail;
        self
    }

    /// Evaluates the signed longitudinal Magic Formula factor at `slip_ratio`.
    #[inline]
    pub fn evaluate_longitudinal(&self, slip_ratio: f32) -> f32 {
        self.longitudinal.evaluate(slip_ratio)
    }

    /// Evaluates the signed lateral Magic Formula factor at `slip_angle_rad`.
    #[inline]
    pub fn evaluate_lateral(&self, slip_angle_rad: f32) -> f32 {
        self.lateral.evaluate(slip_angle_rad)
    }

    /// Validates both Magic Formula curves, pneumatic trail, and static floor.
    pub fn validate(&self) -> Result {
        self.longitudinal.validate()?;
        self.lateral.validate()?;
        nonnegative(&[self.pneumatic_trail, self.static_floor])
    }
}

impl TireForceCallback for PacejkaTireParams {
    fn evaluate(&self, input: &TireForceInput) -> TireForceOutput {
        self.evaluate_blended(input, 1.)
    }

    fn evaluate_with_speed(
        &self,
        input: &TireForceInput,
        speed: f32,
        static_speed: f32,
    ) -> TireForceOutput {
        self.evaluate_blended(input, crate::patch::rolling_blend(speed, static_speed))
    }
}

impl PacejkaTireParams {
    fn evaluate_blended(&self, input: &TireForceInput, blend: f32) -> TireForceOutput {
        let long_coeff = max_f32(
            self.static_floor,
            abs_f32(self.longitudinal.evaluate(input.longitudinal_slip)),
        );
        let lat_signed = self.lateral.evaluate(input.lateral_slip);
        let lat_coeff = max_f32(self.static_floor, abs_f32(lat_signed));
        let long_coeff = (1. - blend) + blend * long_coeff;
        let lat_coeff = (1. - blend) + blend * lat_coeff;
        let max_long = flush_subnormal_f32(
            input.suspension_impulse * input.longitudinal_friction * long_coeff,
        );
        let max_lat =
            flush_subnormal_f32(input.suspension_impulse * input.lateral_friction * lat_coeff);
        // Positive lateral slip (sliding toward +right) produces negative lateral tire force,
        // so `M_z = -t_p * F_lat = +t_p * F_z * mu_lat * lat_signed` opposes the steer angle.
        let aligning_torque = if self.pneumatic_trail > 0.0 && input.dt > 0.0 {
            let signed_lat_force =
                (input.suspension_impulse / input.dt) * input.lateral_friction * lat_signed;
            flush_subnormal_f32(self.pneumatic_trail * signed_lat_force)
        } else {
            0.0
        };
        TireForceOutput {
            max_longitudinal_impulse: max_long,
            max_lateral_impulse: max_lat,
            aligning_torque,
        }
    }
}

/// Mutable execution context passed to [`VehicleStepHooks`] during `pre_step`, `post_collide`,
/// and `post_step`.
///
/// All backing buffers are stack-owned by the controller so hooks execute with zero heap
/// allocations in steady state.
pub struct VehicleHookContext<'a, P: WorldPos3 = Vec3> {
    /// Fixed tick duration in seconds.
    pub dt: f32,
    /// Chassis rigid-body handle.
    pub chassis: BodyId,
    /// Current chassis world pose.
    pub chassis_pose: BodyPose3d<P>,
    /// Current chassis world linear velocity in m/s.
    pub chassis_linear_velocity: Vec3,
    /// Current chassis world angular velocity in rad/s.
    pub chassis_angular_velocity: Vec3,
    /// Immutable validated vehicle descriptor.
    pub descriptor: &'a VehicleDesc3d,
    /// Current drivetrain gear and engine RPM.
    pub drivetrain: DrivetrainState,
    /// Driver command for this tick. Editable in `pre_step` before validation and probes.
    pub input: VehicleInput,
    /// Wheel samples (`previous` in `pre_step`, live post-probe with pre-solve slip in
    /// `post_collide`, and post-solve in `post_step`).
    pub wheels: &'a [WheelState3d<P>],
    /// Wheel angular velocities entering this tick before drivetrain/brake application.
    pub pre_drive_angular_velocities: &'a [f32],
    /// Per-wheel `[longitudinal, lateral]` grip multipliers applied in `post_collide`
    /// (initialized to `[1.0, 1.0]`, must be finite and `>= 0.0`).
    pub grip_scales: &'a mut [[f32; 2]],
    /// Per-wheel service-brake torque multipliers applied in `post_collide` (initialized to `1.0`,
    /// must be finite and `>= 0.0`). Used by ABS to release pressure on locking wheels.
    pub brake_torque_scales: &'a mut [f32],
    /// Per-wheel additive brake torque in N·m applied in `post_collide` (initialized to `0.0`,
    /// must be finite and `>= 0.0`). Used by ESC for differential single-wheel braking.
    pub extra_brake_torques: &'a mut [f32],
    /// Per-wheel drive impulse multipliers applied in `post_collide` (initialized to `1.0`,
    /// must be finite and in `[0.0, 1.0]`). Used by TCS to limit wheelspin.
    pub drive_torque_scales: &'a mut [f32],
    pub(crate) extra_force: Vec3,
    pub(crate) extra_torque: Vec3,
    pub(crate) extra_impulse: Vec3,
    pub(crate) extra_angular_impulse: Vec3,
}

impl<P: WorldPos3> VehicleHookContext<'_, P> {
    /// Chassis velocity component along local forward (`+Z`), in m/s.
    #[inline]
    pub fn forward_speed(&self) -> f32 {
        self.chassis_linear_velocity
            .dot(self.chassis_pose.q.rotate(Vec3::Z))
    }

    /// Chassis velocity component along local right (`+X`), in m/s.
    #[inline]
    pub fn lateral_speed(&self) -> f32 {
        self.chassis_linear_velocity
            .dot(self.chassis_pose.q.rotate(Vec3::X))
    }

    /// Chassis angular velocity component about local up (`+Y`), in rad/s.
    /// Positive turns chassis `+Z` toward `+X` (right turn).
    #[inline]
    pub fn yaw_rate(&self) -> f32 {
        self.chassis_angular_velocity
            .dot(self.chassis_pose.q.rotate(Vec3::Y))
    }

    /// Queues a world-space force (newtons) on the chassis body.
    #[inline]
    pub fn add_chassis_force(&mut self, force: Vec3) {
        self.extra_force += force;
    }

    /// Queues a world-space torque (N·m) on the chassis body.
    #[inline]
    pub fn add_chassis_torque(&mut self, torque: Vec3) {
        self.extra_torque += torque;
    }

    /// Queues an immediate world-space linear impulse (N·s) on the chassis body.
    #[inline]
    pub fn add_chassis_impulse(&mut self, impulse: Vec3) {
        self.extra_impulse += impulse;
    }

    /// Queues an immediate world-space angular impulse (N·m·s) on the chassis body.
    /// Ideal for mid-air pitch/roll/yaw attitude control in `post_step`.
    #[inline]
    pub fn add_chassis_angular_impulse(&mut self, angular_impulse: Vec3) {
        self.extra_angular_impulse += angular_impulse;
    }
}

/// Three-stage deterministic vehicle step hooks (matching Jolt `VehicleConstraint` step callbacks).
///
/// Every method defaults to a no-op so callers only override the stages they need.
pub trait VehicleStepHooks<P: WorldPos3 = Vec3> {
    /// Runs before input validation, drivetrain advance, and wheel ground probes.
    ///
    /// Adjust [`VehicleHookContext::input`] here (e.g., speed-sensitive steering or throttle
    /// pre-limiting).
    fn pre_step(&mut self, _ctx: &mut VehicleHookContext<'_, P>) {}

    /// Runs right after wheel ground probes and before the constraint solve.
    ///
    /// Inspect live wheel contacts, slip ratios, and angular speeds to apply ABS
    /// (`brake_torque_scales`), TCS (`drive_torque_scales`), ESC (`extra_brake_torques`), or
    /// surface/grip adjustments (`grip_scales`).
    fn post_collide(&mut self, _ctx: &mut VehicleHookContext<'_, P>) {}

    /// Runs after the world step succeeds (in `step_with_stage_hooks`) or at the end of
    /// preparation (in `prepare_step_with_hooks`).
    ///
    /// Inspect solved wheel telemetry and queue mid-air pitch/roll control torques or boost
    /// impulses via [`VehicleHookContext::add_chassis_angular_impulse`] /
    /// [`VehicleHookContext::add_chassis_impulse`].
    fn post_step(&mut self, _ctx: &mut VehicleHookContext<'_, P>) {}
}

/// Built-in deterministic, zero-allocation ABS / TCS / ESC electronic driver assist
/// implementing [`VehicleStepHooks`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AbsTcsEscAssist {
    /// Enable anti-lock braking modulation in `post_collide`.
    pub abs_enabled: bool,
    /// Target peak braking slip magnitude (e.g. `0.14`) above which ABS modulates brake torque.
    pub abs_slip_threshold: f32,
    /// Minimum chassis speed in m/s for ABS activation so the car can still come to a full stop.
    pub abs_min_speed: f32,
    /// Minimum brake torque scale retained during full ABS pressure release (in `[0.0, 1.0]`).
    pub abs_min_brake_scale: f32,
    /// Enable traction control (wheelspin limiting) in `post_collide`.
    pub tcs_enabled: bool,
    /// Positive longitudinal slip ratio threshold above which TCS reduces drive torque.
    pub tcs_slip_threshold: f32,
    /// Minimum drive torque scale retained during TCS intervention (in `[0.0, 1.0]`).
    pub tcs_min_drive_scale: f32,
    /// Enable electronic stability control (yaw-rate differential braking) in `post_collide`.
    pub esc_enabled: bool,
    /// Wheelbase in metres used by the bicycle-model desired yaw rate.
    pub wheelbase: f32,
    /// Yaw-rate error deadband in rad/s before ESC intervenes.
    pub esc_yaw_deadband: f32,
    /// Proportional gain converting yaw-rate error (rad/s) into corrective brake torque (N·m).
    pub esc_gain: f32,
    /// Maximum differential brake torque ESC can command on one wheel (N·m).
    pub esc_max_brake_torque: f32,
    /// Minimum forward speed in m/s for ESC activation.
    pub esc_min_speed: f32,
    /// Optional speed-sensitive steering attenuation (`steer /= 1 + k * v_fwd^2`). Zero disables.
    pub speed_steer_factor: f32,
    /// Telemetry: whether ABS intervened on the last `post_collide` call.
    pub abs_active: bool,
    /// Telemetry: whether TCS intervened on the last `post_collide` call.
    pub tcs_active: bool,
    /// Telemetry: whether ESC intervened on the last `post_collide` call.
    pub esc_active: bool,
    /// Telemetry: last measured minus desired yaw rate (rad/s).
    pub last_yaw_error: f32,
}

impl Default for AbsTcsEscAssist {
    fn default() -> Self {
        Self {
            abs_enabled: true,
            abs_slip_threshold: 0.14,
            abs_min_speed: 1.5,
            abs_min_brake_scale: 0.0,
            tcs_enabled: true,
            tcs_slip_threshold: 0.18,
            tcs_min_drive_scale: 0.1,
            esc_enabled: true,
            wheelbase: 2.5,
            esc_yaw_deadband: 0.12,
            esc_gain: 2_200.0,
            esc_max_brake_torque: 1_400.0,
            esc_min_speed: 4.0,
            speed_steer_factor: 0.0,
            abs_active: false,
            tcs_active: false,
            esc_active: false,
            last_yaw_error: 0.0,
        }
    }
}

impl<P: WorldPos3> VehicleStepHooks<P> for AbsTcsEscAssist {
    fn pre_step(&mut self, ctx: &mut VehicleHookContext<'_, P>) {
        if self.speed_steer_factor.is_finite()
            && self.speed_steer_factor > 0.0
            && ctx.input.steer.is_finite()
            && (-1.0..=1.0).contains(&ctx.input.steer)
        {
            let v = ctx.forward_speed();
            let scale = 1.0 / (1.0 + self.speed_steer_factor * v * v);
            ctx.input.steer = clamp_f32(ctx.input.steer * scale, -1.0, 1.0);
        }
    }

    fn post_collide(&mut self, ctx: &mut VehicleHookContext<'_, P>) {
        self.abs_active = false;
        self.tcs_active = false;
        self.esc_active = false;
        self.last_yaw_error = 0.0;

        let v_fwd = ctx.forward_speed();
        let abs_v_fwd = abs_f32(v_fwd);
        let dir = if v_fwd >= 0.0 { 1.0 } else { -1.0 };
        let wheels = &ctx.descriptor.wheels;

        // 1. ABS: modulate service brake torque per wheel before lockup so tires keep peak
        //    braking efficiency and lateral steering authority on low-grip surfaces.
        if self.abs_enabled && ctx.input.brake > 0.0 && abs_v_fwd > self.abs_min_speed {
            let target_slip = clamp_f32(self.abs_slip_threshold, 0.02, 0.5);
            for (i, (&w_desc, &w_state)) in wheels.iter().zip(ctx.wheels.iter()).enumerate() {
                if !w_state.grounded || w_desc.brake_torque <= 0.0 {
                    continue;
                }
                let commanded_torque = w_desc.brake_torque * ctx.input.brake;
                if commanded_torque <= 0.0 {
                    continue;
                }
                let omega_before = ctx.pre_drive_angular_velocities[i] * dir;
                let omega_after = w_state.angular_velocity * dir;
                let omega_target = abs_v_fwd * (1.0 - target_slip) / w_desc.radius;
                let braking_slip = -(w_state.longitudinal_slip * dir);
                if omega_before <= omega_target {
                    ctx.brake_torque_scales[i] = self.abs_min_brake_scale;
                    self.abs_active = true;
                } else if omega_after < omega_target || braking_slip > target_slip {
                    let road_torque =
                        0.85 * w_state.grip[0] * w_state.suspension_force * w_desc.radius;
                    let decel_torque = (omega_before - omega_target) * w_desc.inertia / ctx.dt;
                    let allowed = road_torque + decel_torque;
                    let scale =
                        clamp_f32(allowed / commanded_torque, self.abs_min_brake_scale, 1.0);
                    if scale < 1.0 {
                        ctx.brake_torque_scales[i] = scale;
                        self.abs_active = true;
                    }
                }
            }
        }

        // 2. TCS: suppress excessive positive longitudinal wheelspin on driven wheels
        //    in the engaged gear direction (including reverse & auto_reverse from rest).
        let effective_throttle =
            if ctx.descriptor.transmission.auto_reverse && ctx.input.gear.is_none() {
                abs_f32(ctx.input.throttle)
            } else {
                ctx.input.throttle
            };
        let drive_dir = match ctx.drivetrain.gear {
            crate::Gear::Forward(_) => 1.0,
            crate::Gear::Reverse => -1.0,
            crate::Gear::Neutral => 0.0,
        };
        if self.tcs_enabled && effective_throttle > 0.0 && drive_dir != 0.0 {
            let thresh = max_f32(0.02, self.tcs_slip_threshold);
            for (i, &w_state) in ctx.wheels.iter().enumerate() {
                if !w_state.grounded || !ctx.descriptor.is_wheel_driven(i) {
                    continue;
                }
                let drive_slip = w_state.longitudinal_slip * drive_dir;
                if drive_slip > thresh {
                    let excess = clamp_f32((drive_slip - thresh) / thresh, 0.0, 1.0);
                    ctx.drive_torque_scales[i] = self.tcs_min_drive_scale
                        + (1.0 - self.tcs_min_drive_scale) * (1.0 - excess);
                    self.tcs_active = true;
                }
            }
        }

        // 3. ESC: compare live yaw rate against bicycle-model target and apply differential
        //    braking on the corrective side to damp oversteer/understeer.
        if self.esc_enabled && v_fwd > self.esc_min_speed && self.wheelbase > 0.0 {
            let mut steer_sum = 0.0;
            let mut steer_count = 0usize;
            let mut grip_sum = 0.0;
            let mut grounded_count = 0usize;
            for (&w_desc, &w_state) in wheels.iter().zip(ctx.wheels.iter()) {
                if w_desc.steer {
                    steer_sum += w_state.steer_angle;
                    steer_count += 1;
                }
                if w_state.grounded {
                    grip_sum += w_state.grip[1];
                    grounded_count += 1;
                }
            }
            if steer_count > 0 && grounded_count >= 2 {
                let mean_steer = steer_sum / steer_count as f32;
                let mu_avg = grip_sum / grounded_count as f32;
                let max_yaw = max_f32(0.25, mu_avg * 9.81 / v_fwd);
                let desired_yaw =
                    clamp_f32(v_fwd * tan(mean_steer) / self.wheelbase, -max_yaw, max_yaw);
                let yaw_error = ctx.yaw_rate() - desired_yaw;
                self.last_yaw_error = yaw_error;
                if abs_f32(yaw_error) > self.esc_yaw_deadband {
                    let torque = clamp_f32(
                        (abs_f32(yaw_error) - self.esc_yaw_deadband) * self.esc_gain,
                        0.0,
                        self.esc_max_brake_torque,
                    );
                    if torque > 0.0 {
                        // Positive yaw_error (too much rightward yaw) -> brake left side (x < 0)
                        // to generate negative (-Y) corrective yaw moment; vice versa for < 0.
                        let brake_left = yaw_error > 0.0;
                        for (i, (&w_desc, &w_state)) in
                            wheels.iter().zip(ctx.wheels.iter()).enumerate()
                        {
                            if !w_state.grounded {
                                continue;
                            }
                            let side_match = if brake_left {
                                w_desc.mount.x < -1.0e-3
                            } else {
                                w_desc.mount.x > 1.0e-3
                            };
                            if side_match {
                                ctx.extra_brake_torques[i] += torque;
                                self.esc_active = true;
                            }
                        }
                    }
                }
            }
        }
    }
}
