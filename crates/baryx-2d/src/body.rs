//! 2D rigid-body, shape attachment, solver-state, and ECS move-record types (ADR-0004, ADR-0008).

use baryx_core::CoefficientCombineRule;
use baryx_core::solver_sets::BodyType;
use baryx_foundation::bvh::CollisionFilter;
use baryx_foundation::id::BodyId;
use baryx_foundation::math::{Aabb2, Rot2, Transform2, Vec2};
use baryx_geom2d::Shape2d;

/// Builder descriptor for creating a 2D rigid body in [`crate::World2d`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BodyDesc2d {
    /// Static, Kinematic, or Dynamic mobility class.
    pub body_type: BodyType,
    /// Initial world position.
    pub position: Vec2,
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
    /// Allow island sleeping when resting (`true` default).
    pub enable_sleep: bool,
    /// Create a sleeping dynamic body with zero velocity. Requires sleep permission.
    pub start_asleep: bool,
    /// Lock body rotation (`inv_inertia = 0.0`).
    pub fixed_rotation: bool,
    /// Enable bullet CCD flags.
    pub is_bullet: bool,
    /// Opaque 64-bit host entity handle (e.g. ECS entity bits).
    pub user_data: u64,
}

impl Default for BodyDesc2d {
    fn default() -> Self {
        Self {
            body_type: BodyType::Dynamic,
            position: Vec2::ZERO,
            rotation: Rot2::IDENTITY,
            linear_velocity: Vec2::ZERO,
            angular_velocity: 0.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            gravity_scale: 1.0,
            enable_sleep: true,
            start_asleep: false,
            fixed_rotation: false,
            is_bullet: false,
            user_data: 0,
        }
    }
}

impl BodyDesc2d {
    /// Creates a static body descriptor at `position`.
    #[inline]
    pub fn static_at(position: Vec2) -> Self {
        Self {
            body_type: BodyType::Static,
            position,
            ..Self::default()
        }
    }

    /// Creates a kinematic body descriptor at `position`.
    #[inline]
    pub fn kinematic_at(position: Vec2) -> Self {
        Self {
            body_type: BodyType::Kinematic,
            position,
            ..Self::default()
        }
    }

    /// Creates a dynamic body descriptor at `position`.
    #[inline]
    pub fn dynamic_at(position: Vec2) -> Self {
        Self {
            body_type: BodyType::Dynamic,
            position,
            ..Self::default()
        }
    }
}

/// Builder descriptor for attaching a shape to a 2D rigid body (`1:N` topology).
#[derive(Clone, Debug, PartialEq)]
pub struct ShapeDesc2d {
    /// Validated collision shape geometry.
    pub shape: Shape2d,
    /// Stable host material for surface selection and seam welding.
    pub material: u16,
    /// Shape offset in body-local coordinates.
    pub local_transform: Transform2,
    /// Area density (`kg / m^2`, default `1.0`).
    pub density: f32,
    /// Coulomb friction coefficient (`>= 0.0`, default `0.6`).
    pub friction: f32,
    /// Restitution (bounciness in `[0.0, 1.0]`, default `0.0`).
    pub restitution: f32,
    /// Optional per-shape friction combine rule (`None` defaults to
    /// [`CoefficientCombineRule::DEFAULT_FRICTION`], i.e. `GeometricMean`).
    pub friction_combine_rule: Option<CoefficientCombineRule>,
    /// Optional per-shape restitution combine rule (`None` defaults to
    /// [`CoefficientCombineRule::DEFAULT_RESTITUTION`], i.e. `Max`).
    pub restitution_combine_rule: Option<CoefficientCombineRule>,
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
            material: 0,
            density: 1.0,
            friction: 0.6,
            restitution: 0.0,
            friction_combine_rule: None,
            restitution_combine_rule: None,
            rolling_resistance: 0.0,
            tangent_speed: 0.0,
            filter: CollisionFilter::ALL,
            is_sensor: false,
            enable_hit_events: false,
            user_data: 0,
        }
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
    /// Woke from sleep since the last published step. Transient in binary v1.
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
            inertia: 0.0,
            inv_inertia: 0.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            gravity_scale: 1.0,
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
        }
    }
}

/// Versioned fixture and derived broadphase bounds indexed by `ShapeId.index`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ShapeRecord2d {
    pub one_way: Option<crate::OneWaySurface2d>,
    /// Whether this shape slot is currently attached to a live body.
    pub alive: bool,
    /// Owning rigid body handle.
    pub body_id: BodyId,
    /// Validated collision geometry.
    pub shape: Shape2d,
    /// Stable host material for surface selection and seam welding.
    pub material: u16,
    /// Shape offset in body-local coordinates.
    pub local_transform: Transform2,
    /// Area density (`kg / m^2`).
    pub density: f32,
    /// Surface friction.
    pub friction: f32,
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
            one_way: None,
            body_id: BodyId::NULL,
            shape: Shape2d::Circle(baryx_geom2d::Circle2d {
                center: Vec2::ZERO,
                radius: 0.5,
            }),
            local_transform: Transform2::default(),
            material: 0,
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
    pub prev_transform: T,
    /// Transform at end of step.
    pub transform: T,
    /// Post-step linear velocity.
    pub linear_velocity: Vec2,
    /// Post-step angular velocity.
    pub angular_velocity: f32,
    /// `true` if the body transitioned to sleep on this step.
    pub fell_asleep: bool,
    /// `true` if the body was teleported directly by the user.
    pub teleported: bool,
    /// Woke from sleep since the last published step. Transient in binary v1.
    pub woke_up: bool,
}
