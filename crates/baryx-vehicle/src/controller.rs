use alloc::{boxed::Box, sync::Arc, vec::Vec};

use baryx_3d::{
    ArticulationLinkId, BodyId, BodyPose3d, BodyType, CoreCheckpoint3d, InlineScheduler,
    PhysicsError, QueryFilter3d, ResolvedQueryTarget3d, ShapeCastScratch3d, TaskScheduler,
    UserConstraint3d, Vec3, World3dCore, WorldPos3,
};
use baryx_foundation::{
    fp_guard::DeterministicFpGuard,
    math::{Vec2, abs_f32, atan2, clamp_f32, flush_subnormal_f32, max_f32, max_zero_f32},
};

use crate::{
    DrivetrainState, FrictionCombiner, MotorcycleDesc3d, MotorcycleInput3d, Result,
    TireForceCallback, TireForceInput, TrackedVehicleDesc3d, TrackedVehicleInput3d, VehicleDesc3d,
    VehicleHookContext, VehicleInput, VehicleStepHooks, WheelState3d,
    constraint::{Binding, Kind, VehicleConstraint},
    desc::MAX_WHEELS,
    drivetrain::{self, DriveFrame, DriveWheel, Drivetrain, DrivetrainModulation},
    finite,
    mobility::{LinkPair, LinkSupport, Mobility, visit_pairs},
    patch::{self, Probe, ProbeContext},
    require,
    state::{Controls, Frame},
};

/// Authoritative wheel coordinates in descriptor order. The solver computes
/// damping from relative point velocity, so compression is a single sample.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WheelCorrection3d {
    /// Wrapped spin angle in radians.
    pub spin_angle: f32,
    /// Spin rate in radians per second.
    pub angular_velocity: f32,
    /// Nonnegative compression from rest in metres, including bump travel.
    pub compression: f32,
}

/// Per-wheel deadband tolerances for [`Controller::reconcile_state_with_sleep`].
///
/// When the chassis reconciliation returns [`baryx_3d::ReconcileOutcome::Skipped`] and every wheel
/// delta stays within these bounds, the wheel state is left untouched and reconciliation returns
/// `Skipped`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelReconcileTolerance {
    /// Maximum ignored wrapped spin angle delta in radians (`>= 0`; `0` requires exact match).
    pub spin_angle: f32,
    /// Maximum ignored angular velocity delta in rad/s (`>= 0`; `0` requires exact match).
    pub angular_velocity: f32,
    /// Maximum ignored suspension compression delta in metres (`>= 0`; `0` requires exact match).
    pub compression: f32,
}

impl WheelReconcileTolerance {
    /// Zero deadband: requires exact bit-for-bit wheel equality to skip reconciliation.
    pub const ZERO: Self = Self {
        spin_angle: 0.0,
        angular_velocity: 0.0,
        compression: 0.0,
    };

    /// Conservative soft-reconciliation deadband (`0.01 rad`, `0.05 rad/s`, `0.002 m`).
    pub const DEFAULT_SOFT: Self = Self {
        spin_angle: 0.01,
        angular_velocity: 0.05,
        compression: 0.002,
    };

    /// Validates that all tolerance bounds are finite and non-negative.
    pub fn validate(self) -> Result {
        finite(
            self.spin_angle.is_finite()
                && self.angular_velocity.is_finite()
                && self.compression.is_finite(),
        )?;
        require(self.spin_angle >= 0.0 && self.angular_velocity >= 0.0 && self.compression >= 0.0)
    }
}

impl Default for WheelReconcileTolerance {
    fn default() -> Self {
        Self::ZERO
    }
}

fn wrapped_angle_distance(a: f32, b: f32) -> f32 {
    use core::f32::consts::{PI, TAU};
    let mut d = abs_f32((a - b) % TAU);
    if d > PI {
        d = TAU - d;
    }
    d
}

/// Host callbacks supplied locally when joining a world. They are never serialized.
#[derive(Default)]
pub struct VehicleCallbacks3d<P: WorldPos3 = Vec3> {
    /// Override surface friction mixing.
    pub friction_combiner: Option<Arc<dyn FrictionCombiner>>,
    /// Override tire force limits.
    pub tire_force_callback: Option<Arc<dyn TireForceCallback>>,
    /// Hooks for the wheeled controller's staged step.
    pub step_hooks: Option<Box<dyn VehicleStepHooks<P> + Send + Sync>>,
}

mod model;
mod step;
#[cfg(test)]
mod tests;
pub(crate) use model::DriveTrainModel;
use model::StoredCommand;
use step::{
    ClosureHooks, check_mobility, load_constraint_frame, retire_failed_supports,
    store_constraint_frame,
};

/// In-solver vehicle constraint and rollback state for one dynamic chassis.
///
/// Use with the world passed to [Self::register]. The position type is inferred
/// from that world, including double-precision positions under `f64-world`.
/// Contact and tire rows are solved in descriptor order. Reaction loads act at
/// the same world-space point on the chassis and on its dynamic support.
///
/// Keep a controller alongside its world throughout rollback. Registration
/// adds a world constraint, so take ring snapshots after setup.
///
/// Steady ticks reuse the probe buffers, tire solver and rollback checkpoint.
///
/// ```
/// # use baryx_3d::{World3d, BodyDesc3d, Shape3d, ShapeDesc3d, Box3d, PhysicsError, Vec3};
/// # use baryx_vehicle::{VehicleController3d, VehicleDesc3d, WheelDesc3d};
/// # fn main() -> Result<(), PhysicsError> {
/// let mut world = World3d::new();
/// let body = world.create_body(BodyDesc3d::dynamic_at(Vec3::Y))?;
/// let hull = Shape3d::Box(Box3d::try_new(Vec3::new(0.8, 0.2, 1.5))?);
/// world.attach_shape(body, ShapeDesc3d::new(hull))?;
/// let axle = [-0.8, 0.8].map(|x| WheelDesc3d::new(Vec3::X * x));
/// let mut car = VehicleController3d::register(&mut world, 1, body, VehicleDesc3d::new(axle.into()))?;
/// car.step(&mut world, 1.0 / 60.0, Default::default())?;
/// assert!(!car.wheel_state(&world, 0)?.grounded);
/// # Ok(()) }
/// ```
///
/// # Errors
///
/// Registration requires a movable dynamic chassis, valid axles and a solver order.
/// A duplicate preparation fails. A failed [Self::step] restores both loads and telemetry.
pub type VehicleController3d<P = Vec3> = Controller<P, VehicleDesc3d>;
/// Durable checkpoint for a wheeled vehicle.
pub type VehicleState3d<P = Vec3> = ControllerState<P, VehicleDesc3d>;

/// Shared API for [wheeled](VehicleController3d), [motorcycle](crate::MotorcycleController3d)
/// and [tracked](crate::TrackedVehicleController3d) controllers. Choose the corresponding
/// alias to select the descriptor and driver command types.
pub struct Controller<P: WorldPos3, D> {
    pub(crate) core: VehicleCore<P>,
    model: Arc<D>,
    step_hooks: Option<Box<dyn VehicleStepHooks<P> + Send + Sync>>,
}

/// Captures durable commands and wheel history for one controller model.
#[derive(Clone, Debug, PartialEq)]
pub struct ControllerState<P, D> {
    config: [u8; 32],
    frame: crate::state::Checkpoint<P>,
    model: core::marker::PhantomData<D>,
}

pub(crate) struct VehicleCore<P: WorldPos3> {
    chassis: BodyId,
    pub(crate) desc: Arc<VehicleDesc3d>,
    config: [u8; 32],
    constraint_id: baryx_3d::UserConstraintId,
    contacts: ContactScratch<P>,
    excluded_scratch: Vec<BodyId>,
    checkpoint: CoreCheckpoint3d<P>,
    friction_combiner: Option<Arc<dyn FrictionCombiner>>,
    tire_force_callback: Option<Arc<dyn TireForceCallback>>,
}

struct ContactScratch<P: WorldPos3> {
    probes: Vec<Probe>,
    sweep: ShapeCastScratch3d,
    pairs: Vec<LinkPair>,
    previous_frame: Box<Frame<P>>,
    working_frame: Box<Frame<P>>,
    hook_wheels: Box<[WheelState3d<P>]>,
}
impl<P: WorldPos3> ContactScratch<P> {
    #[inline(never)]
    fn new(desc: &VehicleDesc3d) -> Result<Self> {
        let probes = desc
            .wheels
            .iter()
            .copied()
            .map(Probe::new)
            .collect::<Result<Vec<_>>>()?;
        let mut hook_wheels = Vec::with_capacity(MAX_WHEELS);
        hook_wheels.resize_with(MAX_WHEELS, WheelState3d::default);
        Ok(Self {
            probes,
            sweep: ShapeCastScratch3d::default(),
            pairs: Vec::new(),
            previous_frame: Frame::new_boxed(desc.engine.idle_rpm),
            working_frame: Frame::new_boxed(desc.engine.idle_rpm),
            hook_wheels: hook_wheels.into_boxed_slice(),
        })
    }
}
impl<P: WorldPos3 + 'static> VehicleCore<P> {
    pub(crate) fn binding(
        world: &World3dCore<P>,
        id: baryx_3d::UserConstraintId,
    ) -> Result<&Binding> {
        world
            .user_constraint::<VehicleConstraint<P>>(id)
            .map(|c| &c.binding)
            .ok_or(PhysicsError::InvalidHandle)
    }
    pub(crate) fn frame<'a>(&self, world: &'a World3dCore<P>) -> Result<&'a Frame<P>> {
        load_constraint_frame(world, self.constraint_id)
    }
    // A tree can fail after the last solver callback. World snapshots restore
    // the tree's quarantine bit even when the event list has been cleared.
    pub(crate) fn live_frame(&self, world: &World3dCore<P>) -> Result<Frame<P>> {
        let mut frame = self.frame(world)?.clone();
        frame.retain_supports(&self.desc, |id| patch::live_link_pose(world, id).is_some());
        Ok(frame)
    }

    pub(crate) fn store_frame(&self, world: &mut World3dCore<P>, frame: &Frame<P>) -> Result {
        store_constraint_frame(world, self.constraint_id, frame)
    }
}

impl<P: WorldPos3 + 'static, D: DriveTrainModel> Controller<P, D> {
    /// Attach to a decoded vehicle of this kind using the receiving world's local handle.
    pub fn rebind(
        world: &World3dCore<P>,
        id: baryx_3d::UserConstraintId,
        callbacks: VehicleCallbacks3d<P>,
    ) -> Result<Self> {
        let _fp = DeterministicFpGuard::enter();
        let binding = VehicleCore::binding(world, id)?;
        Ok(Self {
            model: D::from_binding(binding)?,
            step_hooks: callbacks
                .step_hooks
                .filter(|_| matches!(binding.kind, Kind::Car)),
            core: VehicleCore {
                chassis: binding.chassis,
                desc: binding.desc.clone(),
                config: binding.config,
                constraint_id: id,
                contacts: ContactScratch::new(&binding.desc)?,
                excluded_scratch: Vec::new(),
                checkpoint: CoreCheckpoint3d::default(),
                friction_combiner: callbacks.friction_combiner,
                tire_force_callback: callbacks.tire_force_callback,
            },
        })
    }
    /// Validates the descriptor and registers a constraint at the
    /// specified solver order. The chassis must have a movable degree
    /// of freedom. Its collision geometry can be a compound with an offset COM.
    pub fn register(
        world: &mut World3dCore<P>,
        block_order: u32,
        chassis: BodyId,
        desc: D,
    ) -> Result<Self> {
        let _fp = DeterministicFpGuard::enter();
        let pose = world
            .body_transform(chassis)
            .ok_or(PhysicsError::InvalidHandle)?;
        let _ = check_mobility(world, chassis, pose.p)?;
        let (kind, desc, controls) = desc.into_parts()?;
        let (binding, drivetrain) = Binding::new(block_order, chassis, kind, desc)?;
        let model = D::from_binding(&binding)?;
        let desc = binding.desc.clone();
        let mut frame = Frame::new_boxed(desc.engine.idle_rpm);
        frame.controls = controls;
        for (state, &wheel) in frame.wheels.iter_mut().zip(&desc.wheels) {
            state.suspension_length = wheel.suspension.max_length;
            state.world_wheel_transform = patch::mesh_pose(pose, wheel, state)?;
        }
        let contacts = ContactScratch::new(&desc)?;
        let mut checkpoint = CoreCheckpoint3d::default();
        let constraint_id = world.try_core_transaction(&mut checkpoint, |world| {
            world.register_user_constraint(binding.block(frame, drivetrain))
        })?;
        Ok(Self {
            model,
            step_hooks: None,
            core: VehicleCore {
                chassis,
                desc,
                config: binding.config,
                constraint_id,
                contacts,
                excluded_scratch: Vec::new(),
                checkpoint,
                friction_combiner: None,
                tire_force_callback: None,
            },
        })
    }
    /// Local handle. Resolve its raw ordinal again after a binary import.
    pub fn constraint_id(&self) -> baryx_3d::UserConstraintId {
        self.core.constraint_id
    }
    /// Sets or clears a custom per-wheel surface friction combiner callback
    /// (analogous to Jolt `SetCombineFriction`).
    ///
    /// Pass `None` to restore the default geometric-mean combiner `sqrt(tire * road)`.
    pub fn set_friction_combiner(&mut self, combiner: Option<Arc<dyn FrictionCombiner>>) {
        self.core.friction_combiner = combiner;
    }

    /// Sets or clears a custom per-wheel tire force callback (Pacejka Magic Formula, drift
    /// curves, or arcade models, analogous to Jolt `SetTireMaxImpulseCallback`).
    ///
    /// Pass `None` to restore the built-in anisotropic brush tire model.
    pub fn set_tire_force_callback(&mut self, callback: Option<Arc<dyn TireForceCallback>>) {
        self.core.tire_force_callback = callback;
    }

    /// Register the codec once per registry for all vehicles of this precision.
    pub fn register_codec(&self, registry: &mut baryx_3d::CustomConstraintRegistry3d) -> Result {
        registry.register(crate::VehicleCodec3d::<P>::default())
    }
    /// Replace the additional wheel-query exclusions with non-null body handles.
    /// Order and duplicates are immaterial. The chassis is always excluded.
    /// A stale handle cannot match a new body in the same slot.
    pub fn set_excluded_bodies(&mut self, world: &mut World3dCore<P>, ids: &[BodyId]) -> Result {
        if ids.iter().any(|id| id.is_null()) {
            return Err(PhysicsError::InvalidHandle);
        }
        let current = &self.core.frame(world)?.excluded;
        if current.as_slice() == ids {
            return Ok(());
        }
        let chassis = self.chassis();
        let scratch = &mut self.core.excluded_scratch;
        scratch.clear();
        scratch
            .try_reserve(ids.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        scratch.extend(ids.iter().copied().filter(|&id| id != chassis));
        scratch.sort_unstable();
        scratch.dedup();
        if current.as_slice() == scratch.as_slice() {
            return Ok(());
        }
        let mut excluded = Vec::new();
        excluded
            .try_reserve_exact(scratch.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        excluded.extend_from_slice(scratch);
        self.store_excluded_bodies(world, excluded)
    }

    pub(crate) fn store_excluded_bodies(
        &self,
        world: &mut World3dCore<P>,
        ids: Vec<BodyId>,
    ) -> Result {
        u32::try_from(ids.len()).map_err(|_| PhysicsError::CapacityExceeded)?;
        VehicleConstraint::<P>::edit_state(world, self.constraint_id(), true)?
            .frame
            .excluded = Arc::new(ids);
        Ok(())
    }
    /// Body currently controlled by this vehicle.
    pub fn chassis(&self) -> BodyId {
        self.core.chassis
    }

    /// Validated settings, immutable for the lifetime of the controller.
    pub fn descriptor(&self) -> &D {
        &self.model
    }

    /// Last wheel sample, including the pose and contact state restored by rollback.
    pub fn wheel_state(&self, world: &World3dCore<P>, index: usize) -> Result<WheelState3d<P>> {
        let frame = self.core.frame(world)?;
        require(index < self.core.desc.wheels.len())?;
        if let Some(link) = frame.links[index].map(|s| s.id)
            && patch::live_link_pose(world, link).is_none()
        {
            return Ok(self.core.live_frame(world)?.wheels[index]);
        }
        Ok(frame.wheels[index])
    }

    /// Correct the chassis and wheel samples together before preparing a tick.
    /// Retain drivetrain and control history. The next probe uses the corrected
    /// chassis velocity for damping and never differentiates a network jump.
    ///
    /// Delegates to [`Self::reconcile_state_with_sleep`] with `authoritative_sleeping = None`
    /// and [`WheelReconcileTolerance::ZERO`].
    pub fn reconcile_state(
        &mut self,
        world: &mut World3dCore<P>,
        pose: BodyPose3d<P>,
        lin_vel: Vec3,
        ang_vel: Vec3,
        wheels: &[WheelCorrection3d],
        policy: baryx_3d::ReconcilePolicy,
    ) -> Result<baryx_3d::ReconcileOutcome> {
        self.reconcile_state_with_sleep(
            world,
            pose,
            lin_vel,
            ang_vel,
            wheels,
            policy,
            None,
            WheelReconcileTolerance::ZERO,
        )
    }

    /// Correct the chassis, optional authoritative sleep decision, and wheel samples atomically
    /// before preparing a tick.
    ///
    /// - When [`baryx_3d::ReconcilePolicy::on_exceed_threshold`] is
    ///   [`baryx_3d::OverThresholdAction::RejectWithoutMutation`] and the chassis delta exceeds
    ///   soft tolerances, returns [`baryx_3d::ReconcileOutcome::ExceededThreshold`] without
    ///   mutating either `world` or the vehicle constraint frame.
    /// - When the chassis outcome is [`baryx_3d::ReconcileOutcome::Skipped`] and every wheel's
    ///   wrapped spin angle, angular velocity, and compression are within `wheel_tolerance`,
    ///   returns `Skipped` without mutating the vehicle constraint frame.
    #[allow(clippy::too_many_arguments)]
    pub fn reconcile_state_with_sleep(
        &mut self,
        world: &mut World3dCore<P>,
        pose: BodyPose3d<P>,
        lin_vel: Vec3,
        ang_vel: Vec3,
        wheels: &[WheelCorrection3d],
        policy: baryx_3d::ReconcilePolicy,
        authoritative_sleeping: Option<bool>,
        wheel_tolerance: WheelReconcileTolerance,
    ) -> Result<baryx_3d::ReconcileOutcome> {
        use baryx_3d::ReconcileOutcome;
        let _fp = DeterministicFpGuard::enter();
        policy.validate()?;
        wheel_tolerance.validate()?;
        require(wheels.len() == self.core.desc.wheels.len())?;
        let mut frame = self.core.frame(world)?.clone();
        let prev_prevents_sleep =
            VehicleConstraint::<P>::frame_prevents_sleep(&frame, &self.core.desc);
        require(frame.prepared_tick != Some(world.step_index()))?;
        if matches!(frame.controls, Controls::Tracked(_)) {
            let side = wheels.len() / 2;
            for (k, bank) in wheels.chunks_exact(side).enumerate() {
                let speed = bank[0].angular_velocity * self.core.desc.wheels[k * side].radius;
                finite(speed.is_finite())?;
                for (j, sample) in bank.iter().enumerate() {
                    let v = sample.angular_velocity * self.core.desc.wheels[k * side + j].radius;
                    require(abs_f32(v - speed) <= 4. * f32::EPSILON * max_f32(1., abs_f32(speed)))?;
                }
                if k == 0 {
                    frame.drive.belt_left = speed;
                } else {
                    frame.drive.belt_right = speed;
                }
            }
        }
        for d in &self.core.desc.differentials {
            if d.kind == crate::DifferentialKind::Locked {
                require(wheels[d.left].angular_velocity == wheels[d.right].angular_velocity)?;
            }
        }
        let _ = check_mobility(world, self.core.chassis, pose.p)?;
        let old = world
            .body_transform(self.core.chassis)
            .ok_or(PhysicsError::InvalidHandle)?;
        finite(
            pose.q.x.is_finite()
                && pose.q.y.is_finite()
                && pose.q.z.is_finite()
                && pose.q.w.is_finite(),
        )?;
        require(pose.q.dot(pose.q) > 0.0)?;
        let q = if pose.q == old.q {
            old.q
        } else {
            pose.q.normalize().canonical_hemisphere()
        };
        let mut wheels_exceeded_tolerance = false;
        let mut wheels_changed_exact = false;
        for ((state, &desc), sample) in frame
            .wheels
            .iter_mut()
            .zip(&self.core.desc.wheels)
            .zip(wheels)
        {
            finite(
                sample.spin_angle.is_finite()
                    && sample.angular_velocity.is_finite()
                    && sample.compression.is_finite(),
            )?;
            require(
                sample.compression >= 0. && sample.compression <= crate::state::MAX_COMPRESSION,
            )?;
            let before = *state;
            let next_omega = flush_subnormal_f32(sample.angular_velocity);
            let next_spin = flush_subnormal_f32(sample.spin_angle % core::f32::consts::TAU);
            let next_comp = flush_subnormal_f32(sample.compression);
            let spin_exceeds = if wheel_tolerance.spin_angle == 0.0 {
                next_spin != before.spin_angle
            } else {
                wrapped_angle_distance(next_spin, before.spin_angle) > wheel_tolerance.spin_angle
            };
            let omega_exceeds = if wheel_tolerance.angular_velocity == 0.0 {
                next_omega != before.angular_velocity
            } else {
                abs_f32(next_omega - before.angular_velocity) > wheel_tolerance.angular_velocity
            };
            let comp_exceeds = if wheel_tolerance.compression == 0.0 {
                next_comp != before.compression
            } else {
                abs_f32(next_comp - before.compression) > wheel_tolerance.compression
            };
            wheels_exceeded_tolerance |= spin_exceeds || omega_exceeds || comp_exceeds;

            state.angular_velocity = next_omega;
            state.spin_angle = next_spin;
            state.compression = next_comp;
            let s = desc.suspension;
            if state.compression != before.compression {
                state.suspension_length = clamp_f32(
                    s.rest_length - state.compression,
                    s.min_length,
                    s.max_length,
                );
            }
            state.world_wheel_transform =
                patch::mesh_pose(BodyPose3d::new(pose.p, q), desc, state)?;
            wheels_changed_exact |= *state != before;
        }
        let chassis = self.core.chassis;
        let constraint_id = self.core.constraint_id;
        let wheel_descs = &self.core.desc.wheels;
        let next_prevents_sleep =
            VehicleConstraint::<P>::frame_prevents_sleep(&frame, &self.core.desc);
        let mut chassis_policy = policy;
        if authoritative_sleeping == Some(false) {
            chassis_policy.preserve_sleep = false;
        }
        let apply_commit = |world: &mut World3dCore<P>,
                            mut frame: Frame<P>,
                            force_sleep: bool|
         -> Result<ReconcileOutcome> {
            let result =
                world.reconcile_body_state(chassis, pose, lin_vel, ang_vel, chassis_policy)?;
            if result == ReconcileOutcome::ExceededThreshold {
                return Ok(ReconcileOutcome::ExceededThreshold);
            }
            let already_sleeping = world.is_body_awake(chassis) == Some(false);
            if result == ReconcileOutcome::Skipped
                && !wheels_exceeded_tolerance
                && (!force_sleep || (already_sleeping && !prev_prevents_sleep))
            {
                if force_sleep {
                    world.set_body_sleeping(chassis, true)?;
                }
                return Ok(ReconcileOutcome::Skipped);
            }
            if result == ReconcileOutcome::Teleported {
                if let Controls::Motorcycle(_, lean) = &mut frame.controls {
                    lean.resultant = Vec3::ZERO;
                }
                frame.links.fill(None);
                frame.corners.fill(Default::default());
                frame.history.fill(Default::default());
                for (wheel, desc) in frame.wheels.iter_mut().zip(wheel_descs).take(wheels.len()) {
                    wheel.suspension_length = desc.suspension.rest_length;
                    wheel.compression = 0.;
                    wheel.world_wheel_transform =
                        patch::mesh_pose(BodyPose3d::new(pose.p, q), *desc, wheel)?;
                    *wheel = WheelState3d {
                        angular_velocity: wheel.angular_velocity,
                        spin_angle: wheel.spin_angle,
                        compression: 0.,
                        suspension_length: wheel.suspension_length,
                        steer_angle: wheel.steer_angle,
                        world_wheel_transform: wheel.world_wheel_transform,
                        ..Default::default()
                    };
                }
            }
            let wake_for_wheels = !force_sleep && next_prevents_sleep;
            let block = VehicleConstraint::<P>::edit_state(world, constraint_id, wake_for_wheels)?;
            if result == ReconcileOutcome::Teleported {
                block.pairs.clear();
            }
            (*block.frame).clone_from(&frame);
            let mut slept_changed = false;
            if force_sleep {
                slept_changed = world.is_body_awake(chassis) == Some(true);
                world.set_body_sleeping(chassis, true)?;
            }
            Ok(
                if (slept_changed
                    || wheels_exceeded_tolerance
                    || wheels_changed_exact
                    || (force_sleep && prev_prevents_sleep))
                    && result == ReconcileOutcome::Skipped
                {
                    ReconcileOutcome::SoftReconciled
                } else {
                    result
                },
            )
        };
        if authoritative_sleeping == Some(true) {
            if chassis_policy.on_exceed_threshold
                == baryx_3d::OverThresholdAction::RejectWithoutMutation
            {
                let d = pose.p.to_dvec3() - old.p.to_dvec3();
                let angle = if q == old.q {
                    0.0
                } else {
                    let r = old.q.inv_mul(q);
                    2.0 * baryx_3d::foundation::math::atan2(
                        Vec3::new(r.x, r.y, r.z).length(),
                        abs_f32(r.w),
                    )
                };
                if !chassis_policy.allows_soft(d.length_squared(), angle) {
                    return Ok(ReconcileOutcome::ExceededThreshold);
                }
            }
            if VehicleConstraint::<P>::frame_prevents_sleep(&frame, &self.core.desc) {
                return Err(PhysicsError::InvalidParameter);
            }
            // Update both chassis and vehicle wheel frame before `set_body_sleeping(true)` so
            // `VehicleConstraint::prevents_sleep()` observes the authoritative wheel speeds, and
            // roll back both atomically if sleep is still prevented (e.g. spinning wheels).
            world.try_core_transaction(&mut self.core.checkpoint, |world| {
                apply_commit(world, frame, true)
            })
        } else {
            apply_commit(world, frame, false)
        }
    }

    /// Evaluates the wheel mesh pose at the world's latest chassis pose, using
    /// the stored suspension length and spin. Useful after advancing a world
    /// separately from [Self::prepare_step].
    pub fn wheel_transform(&self, world: &World3dCore<P>, index: usize) -> Result<BodyPose3d<P>> {
        let _fp = DeterministicFpGuard::enter();
        let wheel = self.wheel_state(world, index)?;
        let pose = world
            .body_transform(self.core.chassis)
            .ok_or(PhysicsError::InvalidHandle)?;
        patch::mesh_pose(pose, self.core.desc.wheels[index], &wheel)
    }

    /// Rebases cached world witnesses and mesh poses by subtracting the origin
    /// delta. Call once per vehicle after shifting the world origin.
    pub fn shift_origin(&self, world: &mut World3dCore<P>, delta: P) -> Result {
        let mut frame = self.core.frame(world)?.clone();
        let d = delta.to_dvec3();
        finite(d.is_finite())?;
        for wheel in &mut frame.wheels[..self.core.desc.wheels.len()] {
            if wheel.grounded {
                let p = wheel.contact_point.to_dvec3();
                wheel.contact_point =
                    P::from_dvec3(baryx_3d::DVec3::new(p.x - d.x, p.y - d.y, p.z - d.z));
                finite(wheel.contact_point.to_dvec3().is_finite())?;
            }
            let p = wheel.world_wheel_transform.p.to_dvec3();
            wheel.world_wheel_transform.p =
                P::from_dvec3(baryx_3d::DVec3::new(p.x - d.x, p.y - d.y, p.z - d.z));
            finite(wheel.world_wheel_transform.p.to_dvec3().is_finite())?;
        }
        (*VehicleConstraint::<P>::edit_state(world, self.core.constraint_id, false)?.frame)
            .clone_from(&frame);
        Ok(())
    }

    /// Capture wheel samples, control history, exclusions and duplicate-tick protection.
    pub fn capture_state(&self, world: &World3dCore<P>) -> Result<ControllerState<P, D>> {
        Ok(ControllerState {
            config: self.core.config,
            frame: self.core.live_frame(world)?.checkpoint(),
            model: core::marker::PhantomData,
        })
    }

    /// Restore a checkpoint for this chassis and configuration. Restore the matching
    /// world separately to roll back the chassis and pending loads as well.
    pub fn restore_state(
        &mut self,
        world: &mut World3dCore<P>,
        state: &ControllerState<P, D>,
    ) -> Result {
        require(state.config == self.core.config)?;
        let current = self.core.frame(world)?;
        let unchanged = current.checkpoint() == state.frame;
        if unchanged && (current.setup.ready || current.prepared_tick != Some(world.step_index())) {
            return Ok(());
        }
        self.core
            .contacts
            .working_frame
            .copy_from_checkpoint(&state.frame);
        self.core.prepare_working_checkpoint(world, !unchanged)
    }

    fn advance(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        input: D::Input,
        scheduler: Option<&dyn TaskScheduler>,
    ) -> Result {
        let hooks = self
            .step_hooks
            .as_deref_mut()
            .map(|hook| hook as &mut dyn VehicleStepHooks<P>);
        self.core
            .advance_tick(world, dt, self.model.command(input), scheduler, hooks)
    }

    /// Publishes queries, probes the wheels, and queues equal-and-opposite
    /// loads for one fixed world tick. Call once per controller per tick and
    /// use the same duration when advancing the world. Telemetry records the
    /// pre-integration mesh pose. Use [Self::wheel_transform] for the live pose.
    ///
    /// Preparation reports elastic preload. The world publishes solved loads
    /// after coupling the rows with contacts and joints on every substep.
    /// Call [Self::finish_step] after the shared world step to retire failed
    /// supports from the raw constraint cache before serialization.
    ///
    /// After importing an already prepared tick from binary, call this once with
    /// the original duration to rebuild the solver data. The staged command and
    /// loads are retained. The input is ignored and hooks are not repeated.
    pub fn prepare_step(&mut self, world: &mut World3dCore<P>, dt: f32, input: D::Input) -> Result {
        self.advance(world, dt, input, None)
    }

    /// Remove lost link witnesses and their pair blocks after a shared world step.
    /// Wheel telemetry already excludes quarantined links without this call.
    pub fn finish_step(&self, world: &mut World3dCore<P>) -> Result {
        retire_failed_supports(world, self.core.constraint_id)
    }

    /// Prepares this vehicle and advances the world by a fixed tick. The
    /// published mesh poses follow the integrated chassis pose.
    pub fn step(&mut self, world: &mut World3dCore<P>, dt: f32, input: D::Input) -> Result {
        self.step_with_scheduler(world, dt, input, &InlineScheduler)
    }

    /// Like [Self::step], using a caller-provided scheduler for the world step.
    pub fn step_with_scheduler(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        input: D::Input,
        scheduler: &dyn TaskScheduler,
    ) -> Result {
        self.advance(world, dt, input, Some(scheduler))
    }

    /// Run a single world tick with stack-borrowed control callbacks.
    /// Pre-step edits the command before validation. Post-collision receives
    /// the probes and per-wheel longitudinal/lateral grip multipliers initially
    /// set to one. Multipliers must be finite and nonnegative. Post-step reads
    /// solved samples on success. Replay the same callbacks after rollback.
    pub fn step_with_hooks(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        mut input: D::Input,
        pre_step: impl FnOnce(&mut D::Input),
        post_collide: impl FnOnce(&[WheelState3d<P>], &mut [[f32; 2]]),
        post_step: impl FnOnce(&[WheelState3d<P>]),
    ) -> Result {
        let _fp = DeterministicFpGuard::enter();
        pre_step(&mut input);
        let mut hooks = ClosureHooks::new(post_collide, post_step);
        self.core.advance_tick(
            world,
            dt,
            self.model.command(input),
            Some(&InlineScheduler),
            Some(&mut hooks),
        )
    }
}

impl<P: WorldPos3 + 'static> VehicleController3d<P> {
    /// Sets or clears persistent three-stage [`VehicleStepHooks`] invoked automatically by
    /// [`Self::prepare_step`], [`Self::step`], and [`Self::step_with_scheduler`].
    pub fn set_step_hooks(&mut self, hooks: Option<Box<dyn VehicleStepHooks<P> + Send + Sync>>) {
        self.step_hooks = hooks;
    }
    /// Manual clutch pedal, from engaged (zero) to disconnected (one).
    pub fn set_clutch(&mut self, world: &mut World3dCore<P>, pedal: f32) -> Result {
        require((0.0..=1.).contains(&pedal))?;
        let mut frame = self.core.frame(world)?.clone();
        frame.drive.clutch = pedal;
        self.core.store_frame(world, &frame)
    }
    /// Last engine speed and gear, including state restored by rollback.
    pub fn drivetrain_state(&self, world: &World3dCore<P>) -> Result<DrivetrainState> {
        Ok(self.core.frame(world)?.drivetrain)
    }
    /// Prepares one tick while invoking three-stage [`VehicleStepHooks`] (`pre_step`,
    /// `post_collide`, and `post_step`) without heap allocations.
    ///
    /// `post_step` runs at the end of preparation (before the caller invokes `world.step(dt)`),
    /// matching Jolt's `OnStep` callback order so multi-vehicle loops can apply mid-air attitude
    /// torques or boost impulses prior to world integration.
    pub fn prepare_step_with_hooks(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        input: VehicleInput,
        hooks: &mut impl VehicleStepHooks<P>,
    ) -> Result {
        self.core
            .advance_tick(world, dt, self.model.command(input), None, Some(hooks))
    }

    /// Prepares this vehicle and advances the world by one fixed tick while invoking three-stage
    /// [`VehicleStepHooks`] (`pre_step`, `post_collide`, and post-integration `post_step`).
    pub fn step_with_stage_hooks(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        input: VehicleInput,
        hooks: &mut impl VehicleStepHooks<P>,
    ) -> Result {
        self.step_with_stage_hooks_and_scheduler(world, dt, input, hooks, &InlineScheduler)
    }

    /// Like [`Self::step_with_stage_hooks`], using a caller-provided task scheduler.
    pub fn step_with_stage_hooks_and_scheduler(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        input: VehicleInput,
        hooks: &mut impl VehicleStepHooks<P>,
        scheduler: &dyn TaskScheduler,
    ) -> Result {
        self.core.advance_tick(
            world,
            dt,
            self.model.command(input),
            Some(scheduler),
            Some(hooks),
        )
    }
}

impl<P: WorldPos3 + 'static, D: StoredCommand> Controller<P, D> {
    /// Equivalent to [Self::register], including rollback registration.
    pub fn try_new(
        world: &mut World3dCore<P>,
        block_order: u32,
        chassis: BodyId,
        desc: D,
    ) -> Result<Self> {
        Self::register(world, block_order, chassis, desc)
    }
    /// Validate and store a command for [Self::prepare_stored] or [Self::step_stored].
    pub fn set_input(&mut self, world: &mut World3dCore<P>, value: D::Input) -> Result {
        let _fp = DeterministicFpGuard::enter();
        let mut frame = self.core.frame(world)?.clone();
        D::store(&mut frame.controls, value)?;
        self.core.store_frame(world, &frame)
    }
    /// Read the stored command, including changes made by a successful tick or rollback.
    pub fn input(&self, world: &World3dCore<P>) -> Result<D::Input> {
        D::input(self.core.frame(world)?.controls)
    }
    /// Queues loads with the stored command without advancing the world.
    pub fn prepare_stored(&mut self, world: &mut World3dCore<P>, dt: f32) -> Result {
        self.prepare_step(world, dt, self.input(world)?)
    }

    /// Advances one tick using the stored command.
    pub fn step_stored(&mut self, world: &mut World3dCore<P>, dt: f32) -> Result {
        self.step(world, dt, self.input(world)?)
    }
}
