//! 2D rigid-body, shape attachment, solver-state, and ECS move-record types (ADR-0004, ADR-0008).

use baryx_core::CoefficientCombineRule;
use baryx_core::solver_sets::BodyType;
use baryx_foundation::bvh::CollisionFilter;
use baryx_foundation::id::BodyId;
use baryx_foundation::math::{Aabb2, Rot2, Transform2, Vec2};
use baryx_geom2d::Shape2d;

/// World-space degrees of freedom constrained to zero velocity.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LockedAxes2d(pub u8);
impl LockedAxes2d {
    /// Free motion.
    pub const NONE: Self = Self(0);
    /// Prevent translation along X.
    pub const LOCK_LIN_X: Self = Self(1);
    /// Prevent translation along Y.
    pub const LOCK_LIN_Y: Self = Self(2);
    /// Prevent rotation.
    pub const LOCK_ROT: Self = Self(4);
    /// Prevent all translation.
    pub const TRANSLATION_LOCKED: Self = Self(3);
    /// Prevent all rotation.
    pub const ROTATION_LOCKED: Self = Self::LOCK_ROT;
    /// Prevent translation and rotation.
    pub const ALL_LOCKED: Self = Self(7);
    /// Whether all requested axes are locked.
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
    /// Ignore unknown bits.
    pub const fn from_bits_truncate(bits: u8) -> Self {
        Self(bits & Self::ALL_LOCKED.0)
    }
    pub(crate) fn mask(self, mut v: Vec2) -> Vec2 {
        if self.contains(Self::LOCK_LIN_X) {
            v.x = 0.;
        }
        if self.contains(Self::LOCK_LIN_Y) {
            v.y = 0.;
        }
        v
    }
}
impl core::ops::BitOr for LockedAxes2d {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}
impl core::ops::BitAnd for LockedAxes2d {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}
impl core::ops::BitOrAssign for LockedAxes2d {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}
impl core::ops::BitAndAssign for LockedAxes2d {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

/// A batch entry with fixtures in attachment order and a world-space position.
#[derive(Clone, Copy, Debug)]
pub struct BodyBatchItem2d<'a, P = Vec2> {
    /// Initial body properties.
    pub body: BodyDesc2d<P>,
    /// Fixtures copied into independent shape instances.
    pub shapes: &'a [ShapeDesc2d],
    /// Whether the body participates in simulation.
    pub enabled: bool,
}

/// Builder descriptor for creating a 2D rigid body in [`crate::World2d`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BodyDesc2d<P = Vec2> {
    /// Static, Kinematic, or Dynamic mobility class.
    pub body_type: BodyType,
    /// Initial world position.
    pub position: P,
    /// Initial world orientation.
    pub rotation: Rot2,
    /// Initial linear velocity (m/s).
    pub linear_velocity: Vec2,
    /// Initial angular velocity (rad/s).
    pub angular_velocity: f32,
    /// Linear Padé damping rate (`>= 0.0`, 1/s).
    pub linear_damping: f32,
    /// Angular Padé damping rate (`>= 0.0`, 1/s).
    pub angular_damping: f32,
    /// Multiplier applied to world gravity (`1.0` default).
    pub gravity_scale: f32,
    /// Maximum speed in meters per second.
    pub max_linear_velocity: f32,
    /// Maximum speed in radians per second.
    pub max_angular_velocity: f32,
    /// Additional island substeps (at most 64).
    pub extra_substeps: u8,
    /// Additional island iterations (at most 64).
    pub extra_solver_iterations: u8,
    /// Allow island sleeping when resting (`true` default).
    pub enable_sleep: bool,
    /// Create a sleeping dynamic body with zero velocity. Requires sleep permission.
    pub start_asleep: bool,
    /// Lock body rotation (`inv_inertia = 0.0`).
    pub fixed_rotation: bool,
    /// World-space motion locks, combined with the fixed rotation flag.
    pub locked_axes: LockedAxes2d,
    /// Enable bullet CCD flags.
    pub is_bullet: bool,
    /// Opaque 64-bit host entity handle (e.g. ECS entity bits).
    pub user_data: u64,
}

impl<P> BodyDesc2d<P> {
    pub(crate) fn with_position<Q>(self, position: Q) -> BodyDesc2d<Q> {
        BodyDesc2d {
            position,
            body_type: self.body_type,
            rotation: self.rotation,
            linear_velocity: self.linear_velocity,
            angular_velocity: self.angular_velocity,
            linear_damping: self.linear_damping,
            angular_damping: self.angular_damping,
            gravity_scale: self.gravity_scale,
            max_linear_velocity: self.max_linear_velocity,
            max_angular_velocity: self.max_angular_velocity,
            extra_substeps: self.extra_substeps,
            extra_solver_iterations: self.extra_solver_iterations,
            enable_sleep: self.enable_sleep,
            start_asleep: self.start_asleep,
            fixed_rotation: self.fixed_rotation,
            locked_axes: self.locked_axes,
            is_bullet: self.is_bullet,
            user_data: self.user_data,
        }
    }
}

impl<P: Default> Default for BodyDesc2d<P> {
    fn default() -> Self {
        Self {
            body_type: BodyType::Dynamic,
            position: P::default(),
            rotation: Rot2::IDENTITY,
            linear_velocity: Vec2::ZERO,
            angular_velocity: 0.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            gravity_scale: 1.0,
            max_linear_velocity: f32::MAX,
            max_angular_velocity: f32::MAX,
            extra_substeps: 0,
            extra_solver_iterations: 0,
            enable_sleep: true,
            start_asleep: false,
            fixed_rotation: false,
            locked_axes: LockedAxes2d::NONE,
            is_bullet: false,
            user_data: 0,
        }
    }
}

impl<P: Default> BodyDesc2d<P> {
    /// Creates a static body descriptor at `position`.
    #[inline]
    pub fn static_at(position: P) -> Self {
        Self {
            body_type: BodyType::Static,
            position,
            ..Self::default()
        }
    }

    /// Creates a kinematic body descriptor at `position`.
    #[inline]
    pub fn kinematic_at(position: P) -> Self {
        Self {
            body_type: BodyType::Kinematic,
            position,
            ..Self::default()
        }
    }

    /// Creates a dynamic body descriptor at `position`.
    #[inline]
    pub fn dynamic_at(position: P) -> Self {
        Self {
            body_type: BodyType::Dynamic,
            position,
            ..Self::default()
        }
    }
}

/// Builder descriptor for attaching a shape to a 2D rigid body (`1:N` topology).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ShapeDesc2d {
    /// Validated collision shape geometry.
    pub shape: Shape2d,
    /// Stable host material for surface selection and seam welding.
    pub material_id: u16,
    /// Shape offset in body-local coordinates.
    pub local_transform: Transform2,
    /// Area density (`kg / m^2`, default `1.0`).
    pub density: f32,
    /// Coulomb friction coefficient (`>= 0.0`, default `0.6`).
    pub friction: f32,
    /// Restitution (bounciness in `[0.0, 1.0]`, default `0.0`).
    pub restitution: f32,
    /// Friction mixing rule, defaulting to geometric mean.
    pub friction_combine_rule: CoefficientCombineRule,
    /// Restitution mixing rule, defaulting to maximum.
    pub restitution_combine_rule: CoefficientCombineRule,
    /// Rolling resistance coefficient (`>= 0.0`, default `0.0`).
    pub rolling_resistance: f32,
    /// Conveyor surface tangent speed (m/s, default `0.0`).
    pub tangent_speed: f32,
    /// Bilateral 32-bit collision filter.
    pub filter: CollisionFilter,
    /// If `true`, generates sensor events without physical collision response.
    pub is_sensor: bool,
    /// If `true`, emits `ContactEventKind::Hit` on impacts.
    pub enable_hit_events: bool,
    /// Opt this shape into contact edits and ordered pre-solve callbacks.
    pub enable_contact_hooks: bool,
    /// Opaque 64-bit caller metadata.
    pub user_data: u64,
}

impl ShapeDesc2d {
    /// Creates a default physical shape descriptor for `shape`.
    #[inline]
    pub fn new(shape: Shape2d) -> Self {
        Self {
            shape,
            local_transform: Transform2::default(),
            material_id: 0,
            density: 1.0,
            friction: 0.6,
            restitution: 0.0,
            friction_combine_rule: CoefficientCombineRule::DEFAULT_FRICTION,
            restitution_combine_rule: CoefficientCombineRule::DEFAULT_RESTITUTION,
            rolling_resistance: 0.0,
            tangent_speed: 0.0,
            filter: CollisionFilter::ALL,
            is_sensor: false,
            enable_hit_events: false,
            enable_contact_hooks: false,
            user_data: 0,
        }
    }

    /// Sets the area density in `kg / m^2`.
    #[inline]
    pub fn with_density(mut self, density: f32) -> Self {
        self.density = density;
        self
    }

    /// Sets the bilateral collision filter.
    #[inline]
    pub fn with_filter(mut self, filter: CollisionFilter) -> Self {
        self.filter = filter;
        self
    }

    /// Marks this shape as a sensor (reports overlaps without physical impulses).
    #[inline]
    pub fn with_sensor(mut self, is_sensor: bool) -> Self {
        self.is_sensor = is_sensor;
        self
    }

    /// Enables or disables `ContactEventKind::Hit` impact events.
    #[inline]
    pub fn with_hit_events(mut self, enabled: bool) -> Self {
        self.enable_hit_events = enabled;
        self
    }

    /// Opts this shape into or out of `PhysicsHooks2d` contact modification callbacks.
    #[inline]
    pub fn with_contact_hooks(mut self, enabled: bool) -> Self {
        self.enable_contact_hooks = enabled;
        self
    }

    /// Associates opaque 64-bit host metadata (such as a `GroupFilterTag`) with this shape.
    #[inline]
    pub fn with_user_data(mut self, user_data: u64) -> Self {
        self.user_data = user_data;
        self
    }
}

/// Hot solver state stored contiguously for `DisjointBodyStates` SIMD gather/scatter.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct BodyState2d {
    /// Linear velocity of center of mass (m/s).
    pub lin_vel: Vec2,
    /// Angular velocity (rad/s).
    pub ang_vel: f32,
    /// Sum of signed substep angles, used for compound sweeps.
    pub signed_angle: f32,
    /// Accumulated substep center-of-mass translation delta within the current step.
    pub delta_pos: Vec2,
    /// Accumulated substep rotation delta within the current step.
    pub delta_rot: Rot2,
}

impl Default for BodyState2d {
    #[inline(always)]
    fn default() -> Self {
        Self {
            lin_vel: Vec2::ZERO,
            ang_vel: 0.0,
            delta_pos: Vec2::ZERO,
            delta_rot: Rot2::IDENTITY,
            signed_angle: 0.,
        }
    }
}

/// Flat Tier-1 POD per-body simulation state indexed by `BodyId.index`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct BodyData2d {
    /// Current rigid-body world transform (origin position + rotation).
    pub transform: Transform2,
    /// Previous step world transform (for render interpolation and `MovedBodies`).
    pub prev_transform: Transform2,
    /// Center-of-mass linear velocity (m/s).
    pub lin_vel: Vec2,
    /// Angular velocity (rad/s).
    pub ang_vel: f32,
    /// Accumulated external force cleared at end of step.
    pub force: Vec2,
    /// Accumulated external torque cleared at end of step.
    pub torque: f32,
    /// Center of mass in body-local coordinates.
    pub local_center: Vec2,
    /// Center of mass in world coordinates (`transform.p + transform.q.rotate(local_center)`).
    pub world_center: Vec2,
    /// Total mass (`0.0` for static/kinematic).
    pub mass: f32,
    /// Inverse mass (`0.0` for static/kinematic).
    pub inv_mass: f32,
    /// Solver copy of the directory's two translation bits.
    pub linear_locks: LockedAxes2d,
    pub velocity_limits: (f32, f32),
    /// Rotational inertia about center of mass.
    pub inertia: f32,
    /// Inverse rotational inertia (`0.0` for static/kinematic/fixed-rotation).
    pub inv_inertia: f32,
    /// Linear damping rate (1/s).
    pub linear_damping: f32,
    /// Angular damping rate (1/s).
    pub angular_damping: f32,
    /// Gravity multiplier.
    pub gravity_scale: f32,
    /// Additional island substeps (at most 64).
    pub extra_substeps: u8,
    /// Additional island iterations (at most 64).
    pub extra_solver_iterations: u8,
    /// Accumulated continuous rest time (seconds).
    pub sleep_time: f32,
    /// COM drift and change of the rotated unit X axis from the rest window start.
    pub sleep_drift: [Vec2; 2],
    /// Whether this body is currently awake.
    pub awake: bool,
    pub disabled: bool,
    /// Current canonical island root index (`u32::MAX` if static/kinematic).
    pub island_root: u32,
    pub sleep_next: u32,
    /// Whether the body was teleported since the previous step.
    pub teleported: bool,
    /// Woke from sleep since the last published step.
    pub woke_up: bool,
    /// Whether the body is quarantined by the NaN/Inf firewall.
    pub quarantined: bool,
    /// Head index of intrusive per-body attached shape list (`u32::MAX` if empty).
    pub first_shape: u32,
    /// Number of live attached joints with `collide_connected == false` (O(1) narrowphase fast-path).
    pub non_colliding_joint_count: u32,
    /// Derived maximum local radius of attached shapes around `local_center` (meters).
    /// Used for extent-scaled sleep and rotational fast-static CCD checks; recomputed on shape/mass edits.
    pub max_extent: f32,
    /// Derived angular CCD radius excluding rotation-invariant centered disks.
    pub sweep_extent: f32,
    /// Minimum static solid CCD threshold (`0.25 * min_width`, Box2D v3 `0.5 * minExtent`)
    /// across alive non-sensor shapes attached to this body (`f32::INFINITY` if none).
    pub sweep_threshold: f32,
}

impl Default for BodyData2d {
    fn default() -> Self {
        Self {
            transform: Transform2::default(),
            prev_transform: Transform2::default(),
            lin_vel: Vec2::ZERO,
            ang_vel: 0.0,
            force: Vec2::ZERO,
            torque: 0.0,
            local_center: Vec2::ZERO,
            world_center: Vec2::ZERO,
            mass: 0.0,
            inv_mass: 0.0,
            linear_locks: LockedAxes2d::NONE,
            velocity_limits: Self::UNLIMITED,
            inertia: 0.0,
            inv_inertia: 0.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            gravity_scale: 1.0,
            extra_substeps: 0,
            extra_solver_iterations: 0,
            sleep_time: 0.0,
            sleep_drift: [Vec2::ZERO; 2],
            awake: false,
            disabled: false,
            island_root: u32::MAX,
            sleep_next: u32::MAX,
            teleported: false,
            woke_up: false,
            quarantined: false,
            first_shape: u32::MAX,
            non_colliding_joint_count: 0,
            max_extent: 0.0,
            sweep_extent: 0.,
            sweep_threshold: f32::INFINITY,
        }
    }
}

/// Versioned fixture and derived broadphase bounds indexed by `ShapeId.index`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ShapeRecord2d {
    /// Shape pool epoch at attachment, independent of slot reuse.
    pub attached_at: u64,
    pub one_way: Option<crate::OneWaySurface2d>,
    /// Whether this shape slot is currently attached to a live body.
    pub alive: bool,
    /// Owning rigid body handle.
    pub body_id: BodyId,
    /// Validated collision geometry.
    pub shape: baryx_geom2d::ValidatedShape2d,
    /// Stable host material for surface selection and seam welding.
    pub material: u16,
    /// Shape offset in body-local coordinates.
    pub local_transform: Transform2,
    /// Area density (`kg / m^2`).
    pub density: f32,
    /// Surface friction.
    pub friction: f32,
    /// Cached `sqrt(friction)` for default geometric-mean friction mixing.
    pub sqrt_friction: f32,
    /// Surface restitution.
    pub restitution: f32,
    /// Per-shape friction combine rule (default `GeometricMean` = v0.3 parity).
    pub friction_combine_rule: CoefficientCombineRule,
    /// Per-shape restitution combine rule (default `Max` = v0.3 parity).
    pub restitution_combine_rule: CoefficientCombineRule,
    /// Rolling resistance.
    pub rolling_resistance: f32,
    /// Surface tangent conveyor speed.
    pub tangent_speed: f32,
    /// Bilateral 32-bit collision filter.
    pub filter: CollisionFilter,
    /// Sensor flag.
    pub is_sensor: bool,
    /// Emit impact hit events.
    pub enable_hit_events: bool,
    /// Opt this shape into contact edits and ordered pre-solve callbacks.
    pub enable_contact_hooks: bool,
    /// Caller metadata.
    pub user_data: u64,
    /// Cached world-space AABB.
    pub aabb: Aabb2,
    /// Next shape index in owning body's intrusive shape list (`u32::MAX` if tail).
    pub next_body_shape: u32,
}

impl Default for ShapeRecord2d {
    fn default() -> Self {
        Self {
            alive: false,
            attached_at: 0,
            one_way: None,
            body_id: BodyId::NULL,
            shape: baryx_geom2d::ValidatedShape2d::try_new(Shape2d::Circle(
                baryx_geom2d::Circle2d {
                    center: Vec2::ZERO,
                    radius: 0.5,
                },
            ))
            .expect("valid placeholder circle"),
            local_transform: Transform2::default(),
            material: 0,
            density: 1.0,
            friction: 0.6,
            sqrt_friction: baryx_foundation::math::sqrt_f32(0.6),
            restitution: 0.0,
            friction_combine_rule: CoefficientCombineRule::DEFAULT_FRICTION,
            restitution_combine_rule: CoefficientCombineRule::DEFAULT_RESTITUTION,
            rolling_resistance: 0.0,
            tangent_speed: 0.0,
            filter: CollisionFilter::ALL,
            is_sensor: false,
            enable_hit_events: false,
            enable_contact_hooks: false,
            user_data: 0,
            aabb: Aabb2::EMPTY,
            next_body_shape: u32::MAX,
        }
    }
}

/// Contiguous moved-body synchronization record emitted after each step (zero-scan ECS sync, ADR-0008).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BodyMoveRecord2d<T = Transform2> {
    /// Moved rigid body handle.
    pub body_id: BodyId,
    /// Caller entity handle.
    pub user_data: u64,
    /// Transform at start of step.
    pub prev_pose: T,
    /// Transform at end of step.
    pub pose: T,
    /// Post-step linear velocity.
    pub linear_velocity: Vec2,
    /// Post-step angular velocity.
    pub angular_velocity: f32,
    /// `true` if the body transitioned to sleep on this step.
    pub went_to_sleep: bool,
    /// `true` if the body was teleported directly by the user.
    pub teleported: bool,
    /// Woke from sleep since the last published step.
    pub woke_up: bool,
}

impl BodyData2d {
    pub(crate) const UNLIMITED: (f32, f32) = (f32::MAX, f32::MAX);
    /// V1 only persists wake notifications for bodies with extended motion constraints.
    pub(crate) fn motion_flags_v1(&self) -> u8 {
        let extended =
            self.linear_locks != LockedAxes2d::NONE || self.velocity_limits != Self::UNLIMITED;
        u8::from(self.teleported) | (u8::from(self.woke_up && extended) << 1)
    }
    #[inline]
    pub(crate) fn mobility(&self) -> Vec2 {
        self.linear_locks.mask(Vec2::splat(self.inv_mass))
    }
    #[inline]
    pub(crate) fn inverse_mass_along(&self, axis: Vec2) -> f32 {
        projected_mass(self.mobility(), axis)
    }
}

/// Keep the original scalar arithmetic for isotropic bodies and unit axes.
#[inline]
pub(crate) fn projected_mass(m: Vec2, axis: Vec2) -> f32 {
    if m.x == m.y {
        m.x
    } else {
        m.x * axis.x * axis.x + m.y * axis.y * axis.y
    }
}

/// Apply a diagonal translational inverse mass to an impulse.
#[inline]
pub(crate) fn response(p: Vec2, m: Vec2) -> Vec2 {
    Vec2::new(p.x * m.x, p.y * m.y)
}
