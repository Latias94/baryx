use crate::*;
use baryx_foundation::hash::CanonicalHasher;
use baryx_foundation::math::*;
/// Builder descriptor for creating a 3D rigid body in [`crate::World3d`].
#[derive(Copy, Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct BodyDesc3d<P = Vec3> {
    /// World-space locks.
    pub locked_axes: LockedAxes3d,
    /// Additional component substeps.
    pub extra_substeps: u32,
    /// Additional sweeps per solver phase.
    pub extra_solver_iterations: u32,
    /// Static, Kinematic, or Dynamic mobility class.
    pub body_type: BodyType,
    /// Initial world position.
    pub position: P,
    /// Initial world orientation.
    pub rotation: Quat,
    /// Initial linear velocity (m/s).
    pub linear_velocity: Vec3,
    /// Initial angular velocity (rad/s).
    pub angular_velocity: Vec3,
    /// Linear Padé damping rate (`>= 0.0`, 1/s).
    pub linear_damping: f32,
    /// Angular Padé damping rate (`>= 0.0`, 1/s).
    pub angular_damping: f32,
    /// Multiplier applied to world gravity (`1.0` default).
    pub gravity_scale: f32,
    /// Include torque-free gyroscopic motion of dynamic bodies (default: true).
    pub apply_gyroscopic_force: bool,
    /// Use predicted travel to remove hidden contact edges on dynamic bodies.
    pub enhanced_internal_edge_removal: bool,
    /// Additional linear speed cap in metres per second.
    pub max_linear_velocity: f32,
    /// Additional angular speed cap in radians per second.
    pub max_angular_velocity: f32,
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

impl<P: Default> Default for BodyDesc3d<P> {
    fn default() -> Self {
        Self {
            body_type: BodyType::Dynamic,
            position: P::default(),
            locked_axes: LockedAxes3d::NONE,
            extra_substeps: 0,
            extra_solver_iterations: 0,
            rotation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            linear_damping: 0.0,
            angular_damping: 0.0,
            gravity_scale: 1.0,
            apply_gyroscopic_force: true,
            enhanced_internal_edge_removal: false,
            max_linear_velocity: f32::MAX,
            max_angular_velocity: f32::MAX,
            enable_sleep: true,
            start_asleep: false,
            fixed_rotation: false,
            is_bullet: false,
            user_data: 0,
        }
    }
}

impl<P: Default> BodyDesc3d<P> {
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

/// Builder descriptor for attaching a shape to a 3D rigid body (`1:N` topology).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ShapeDesc3d {
    /// Validated collision shape geometry.
    pub shape: Shape3d,
    /// Fallback material key when a primitive has no nonzero material.
    pub material_id: u16,
    /// Shape offset in body-local coordinates.
    pub local_transform: Transform3,
    /// Twist resistance in metres.
    pub twist_resistance: f32,
    /// Volume density (`kg / m^3`, default `1.0`).
    pub density: f32,
    /// Coulomb friction coefficient (`>= 0.0`, default `0.6`).
    pub friction: f32,
    /// Restitution (bounciness in `[0.0, 1.0]`, default `0.0`).
    pub restitution: f32,
    /// Rule combining friction coefficients with touching shapes (default `GeometricMean`).
    pub friction_combine_rule: CoefficientCombineRule,
    /// Rule combining restitution coefficients with touching shapes (default `Max`).
    pub restitution_combine_rule: CoefficientCombineRule,
    /// Rolling resistance coefficient (`>= 0.0`, default `0.0`).
    pub rolling_resistance: f32,
    /// Conveyor speed along the first tangent of the normal oriented so its
    /// largest absolute component is positive (ties prefer X, then Y).
    pub tangent_speed: f32,
    /// Bilateral 32-bit collision filter.
    pub filter: CollisionFilter,
    /// If `true`, generates sensor events without physical collision response.
    pub is_sensor: bool,
    /// If `true`, emits `ContactEventKind::Hit` on impacts.
    pub enable_hit_events: bool,
    /// Enable ordered contact hooks on solid pairs involving this shape (off by default).
    pub enable_contact_hooks: bool,
    /// Opaque 64-bit caller metadata.
    pub user_data: u64,
}

impl ShapeDesc3d {
    /// Creates a default physical shape descriptor for `shape`.
    #[inline]
    pub fn new(shape: Shape3d) -> Self {
        Self {
            shape,
            material_id: 0,
            local_transform: Transform3::default(),
            twist_resistance: 0.0,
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

    /// Sets the volume density in `kg / m^3`.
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

    /// Opts this shape into or out of `PhysicsHooks3d` contact modification callbacks.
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

/// One cache line of mutable solver state. Deltas are in the world frame.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(64))]
pub(crate) struct BodyState3d {
    /// Centre-of-mass velocity in m/s.
    pub lin_vel: Vec3,
    /// Reserved solver flags.
    pub flags: u32,
    /// World angular velocity in rad/s.
    pub ang_vel: Vec3,
    /// Reserved padding.
    pub pad0: u32,
    /// Translation since preparation.
    pub delta_pos: Vec3,
    /// Reserved padding.
    pub pad1: u32,
    /// Left-multiplying rotation since preparation.
    pub delta_rot: Quat,
}
const _: () = assert!(size_of::<BodyState3d>() == 64 && align_of::<BodyState3d>() == 64);

impl BodyState3d {
    #[inline]
    pub fn finish_velocities(&mut self, bits: u8) {
        self.ang_vel = mask(self.ang_vel.flush_subnormal(), bits >> 3);
        self.lin_vel = mask(self.lin_vel.flush_subnormal(), bits);
    }
}

/// Position component of a world pose. Implementations are sealed inside the engine.
pub trait WorldPos3:
    private::Sealed + Copy + Default + ::core::fmt::Debug + PartialEq + Send + Sync
{
    /// True for double-precision world coordinates.
    const IS_F64: bool = Self::DOUBLE;
    /// Select each translation component without converting its precision.
    fn locked_translation(self, target: Self, bits: u8) -> Self;
    /// Integrate a local displacement.
    fn add_f32(self, d: Vec3) -> Self;
    /// Subtract before narrowing.
    fn sub_to_f32(self, o: Self) -> Vec3;
    /// Promote for chunk traversal.
    fn to_dvec3(self) -> DVec3;
    /// Convert a query result.
    fn from_dvec3(v: DVec3) -> Self;
    /// Outward-rounded bounds.
    fn conservative_world_aabb(self, a: Aabb3) -> Aabb3;
    /// Write active precision.
    fn encode_canonical(self, h: &mut CanonicalHasher) -> Result<(), PhysicsError>;
}
mod private {
    pub trait Sealed {
        const DOUBLE: bool;
    }
    impl Sealed for crate::Vec3 {
        const DOUBLE: bool = false;
    }
    #[cfg(feature = "f64-world")]
    impl Sealed for crate::DVec3 {
        const DOUBLE: bool = true;
    }
}
impl WorldPos3 for Vec3 {
    fn locked_translation(self, target: Self, bits: u8) -> Self {
        Self::new(
            if bits & 1 != 0 { self.x } else { target.x },
            if bits & 2 != 0 { self.y } else { target.y },
            if bits & 4 != 0 { self.z } else { target.z },
        )
    }
    fn add_f32(self, d: Vec3) -> Self {
        (self + d).flush_subnormal()
    }
    fn sub_to_f32(self, o: Self) -> Vec3 {
        self - o
    }
    fn to_dvec3(self) -> DVec3 {
        DVec3::ZERO.offset(self)
    }
    fn from_dvec3(v: DVec3) -> Self {
        v.sub_to_f32(DVec3::ZERO)
    }
    fn conservative_world_aabb(self, a: Aabb3) -> Aabb3 {
        Aabb3::new(a.min + self, a.max + self)
    }
    fn encode_canonical(self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_vec3(self)
    }
}
#[cfg(feature = "f64-world")]
impl WorldPos3 for DVec3 {
    fn locked_translation(self, target: Self, bits: u8) -> Self {
        Self::new(
            if bits & 1 != 0 { self.x } else { target.x },
            if bits & 2 != 0 { self.y } else { target.y },
            if bits & 4 != 0 { self.z } else { target.z },
        )
    }
    fn add_f32(self, d: Vec3) -> Self {
        self.offset(d)
    }
    fn sub_to_f32(self, o: Self) -> Vec3 {
        self.sub_to_f32(o)
    }
    fn to_dvec3(self) -> DVec3 {
        self
    }
    fn from_dvec3(v: DVec3) -> Self {
        v
    }
    fn conservative_world_aabb(self, a: Aabb3) -> Aabb3 {
        Aabb3::from_f64_offset(a, self)
    }
    fn encode_canonical(self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_dvec3(self)
    }
}

pub(crate) fn check(x: bool) -> Result<(), PhysicsError> {
    if x {
        Ok(())
    } else {
        Err(PhysicsError::InvalidParameter)
    }
}
pub(crate) fn finite(x: bool) -> Result<(), PhysicsError> {
    if x {
        Ok(())
    } else {
        Err(PhysicsError::NonFinite)
    }
}
pub(crate) fn rotation(q: Quat) -> Result<Quat, PhysicsError> {
    finite(q.is_finite() && q.dot(q).is_finite())?;
    check(q.dot(q) > 1e-12)?;
    Ok(q.normalize().canonical_hemisphere())
}
pub(crate) fn mask(v: Vec3, bits: u8) -> Vec3 {
    Vec3::new(
        if bits & 1 == 0 { v.x } else { 0.0 },
        if bits & 2 == 0 { v.y } else { 0.0 },
        if bits & 4 == 0 { v.z } else { 0.0 },
    )
    .flush_subnormal()
}
pub(crate) fn product(x: Vec3, y: Vec3) -> Vec3 {
    Vec3::new(x.x * y.x, x.y * y.y, x.z * y.z)
}
pub(crate) fn locked(i: SymMat3, bits: u8) -> SymMat3 {
    let m = mask(Vec3::splat(1.0), bits);
    SymMat3 {
        xx: i.xx * m.x,
        yy: i.yy * m.y,
        zz: i.zz * m.z,
        xy: i.xy * m.x * m.y,
        xz: i.xz * m.x * m.z,
        yz: i.yz * m.y * m.z,
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BodySim3d<P> {
    pub id: BodyId,
    pub position: P,
    pub rotation: Quat,
    pub center: Vec3,
    pub inv_mass: f32,
    pub inertia: SymMat3,
    pub head: Option<ShapeId>,
    pub force: Vec3,
    pub torque: Vec3,
    pub target: Option<(P, Quat)>,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub gravity_scale: f32,
    pub sleep: f32,
    pub sleep_drift: [Vec3; 3],
    pub steps: u32,
    pub iters: u32,
    pub motion: MotionLimits,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MotionLimits {
    pub gyro: bool,
    pub enhanced_edges: bool,
    pub linear: f32,
    pub angular: f32,
}
impl Default for MotionLimits {
    fn default() -> Self {
        Self {
            gyro: true,
            enhanced_edges: false,
            linear: f32::MAX,
            angular: f32::MAX,
        }
    }
}
impl MotionLimits {
    pub(crate) fn clamp(self, state: &mut BodyState3d) {
        state.lin_vel = clamp_vec3_speed(state.lin_vel, self.linear);
        state.ang_vel = clamp_vec3_speed(state.ang_vel, self.angular);
    }
}
impl<P: WorldPos3> BodySim3d<P> {
    pub(crate) fn reset_sleep(&mut self) {
        self.sleep = 0.;
        self.sleep_drift = [Vec3::ZERO; 3];
    }

    pub(crate) fn clear_forces(&mut self) {
        self.force = Vec3::ZERO;
        self.torque = Vec3::ZERO;
    }

    pub(crate) fn com_relative_to(&self, origin: DVec3) -> Vec3 {
        self.position.to_dvec3().sub_to_f32(origin) + self.rotation.rotate(self.center)
    }
    pub(crate) fn com_delta(&self, other: &Self) -> Vec3 {
        self.position.sub_to_f32(other.position)
            + (self.rotation.rotate(self.center) - other.rotation.rotate(other.center))
    }
    pub fn com(&self) -> P {
        self.position.add_f32(self.rotation.rotate(self.center))
    }
    #[inline]
    pub fn integrated_pose(&self, state: BodyState3d) -> (P, Quat) {
        let q = (state.delta_rot * self.rotation)
            .normalize()
            .canonical_hemisphere();
        let p = self
            .position
            .add_f32(state.delta_pos - (q.rotate(self.center) - self.rotation.rotate(self.center)));
        (p, q)
    }

    pub(crate) fn prepared(&self, bits: u8, encoded_state: u32) -> PreparedBody {
        PreparedBody {
            rigid: self.rigid(bits),
            encoded_state,
        }
    }

    pub(crate) fn rotating_inertia(&self, bits: u8) -> bool {
        self.inv_mass != 0. && bits & 56 != 56 && !isotropic(self.inertia)
    }
    pub(crate) fn world_inv_i(&self, bits: u8, rotation: Quat) -> SymMat3 {
        compute_world_inv_i(self.inv_mass, self.inertia, bits, rotation)
    }
    pub fn rigid(&self, bits: u8) -> Rigid {
        Rigid {
            rotation: self.rotation,
            inv_mass: mask(Vec3::splat(self.inv_mass), bits),
            inv_i: self.world_inv_i(bits, self.rotation),
            ..Rigid::default()
        }
    }
}
pub(crate) fn compute_world_inv_i(inv_mass: f32, i: SymMat3, bits: u8, rotation: Quat) -> SymMat3 {
    let inv_i = if inv_mass == 0.0 {
        SymMat3::ZERO
    } else if isotropic(i) && i.xx > 0.0 {
        SymMat3::from_diagonal(Vec3::splat(1.0 / i.xx))
    } else if bits & 56 != 0 {
        // Restrict kinetic energy to the free world axes before inversion.
        let locks = bits >> 3;
        let mut free = locked(SymMat3::rotate_sym(Mat3::from_quat(rotation), i), locks);
        // Pad at the same scale to keep the determinant test relative.
        let pad = max_f32(free.xx, max_f32(free.yy, free.zz));
        if locks & 1 != 0 {
            free.xx = pad;
        }
        if locks & 2 != 0 {
            free.yy = pad;
        }
        if locks & 4 != 0 {
            free.zz = pad;
        }
        free.inverse_or_zero()
    } else {
        SymMat3::rotate_sym(Mat3::from_quat(rotation), i.inverse_or_zero())
    };
    locked(inv_i, bits >> 3)
}
pub(crate) fn isotropic(i: SymMat3) -> bool {
    i.xy == 0. && i.xz == 0. && i.yz == 0. && i.xx == i.yy && i.yy == i.zz
}
/// Tick-start geometry and current world inertia. Mutable velocities stay in the dense state array.
#[derive(Clone, Copy)]
pub(crate) struct PreparedBody {
    pub rigid: Rigid,
    pub encoded_state: u32,
}
#[derive(Clone, Copy, Default)]
pub(crate) struct Rigid {
    pub rotation: Quat,
    pub state: BodyState3d,
    pub inv_mass: Vec3,
    pub inv_i: SymMat3,
}
impl Rigid {
    pub fn orientation(&self) -> Quat {
        self.state.delta_rot * self.rotation
    }
    pub(crate) fn velocity_at(&self, r: Vec3) -> Vec3 {
        self.state.lin_vel + self.state.ang_vel.cross(r)
    }
    pub(crate) fn impulse(&mut self, r: Vec3, p: Vec3) {
        self.state.lin_vel += product(p, self.inv_mass);
        self.state.ang_vel += self.inv_i.mul_vec3(r.cross(p));
    }
}

/// Velocity response to an impulse at a pair of frozen lever arms.
pub(crate) fn response(a: &Rigid, b: &Rigid, ra: Vec3, rb: Vec3, p: Vec3) -> Vec3 {
    product(p, a.inv_mass + b.inv_mass)
        + a.inv_i.mul_vec3(ra.cross(p)).cross(ra)
        + b.inv_i.mul_vec3(rb.cross(p)).cross(rb)
}

pub(crate) fn anchor_mass(a: &Rigid, b: &Rigid, ra: Vec3, rb: Vec3) -> SymMat3 {
    if let Some(m) =
        crate::mass::anchor_inverse(a.inv_mass + b.inv_mass, [ra, rb], [a.inv_i, b.inv_i])
    {
        return m;
    }
    let x = response(a, b, ra, rb, Vec3::X);
    let y = response(a, b, ra, rb, Vec3::Y);
    let z = response(a, b, ra, rb, Vec3::Z);
    let k = SymMat3 {
        xx: x.x,
        xy: x.y,
        xz: x.z,
        yy: y.y,
        yz: y.z,
        zz: z.z,
    };
    crate::mass::solve_spd3(k)
}

pub(crate) const MAX_LINEAR_SPEED_3D: f32 = 400.0;
pub(crate) const MAX_BULLET_LINEAR_SPEED_3D: f32 = 5000.0;
pub(crate) const QUARANTINE_VELOCITY_LIMIT: f32 = 1e15;

// A rigid velocity bounded by 2^63 per component has representable squared
// length (3 * 2^126 < f32::MAX). Larger values must reach quarantine. The
// lower articulation and gyroscopic limit protects their higher-order math.
const RIGID_VELOCITY_LIMIT: f32 = (1u64 << 63) as f32;

#[inline]
pub(crate) fn extreme_linear_velocity(v: Vec3) -> bool {
    max_f32(abs_f32(v.x), max_f32(abs_f32(v.y), abs_f32(v.z))) > QUARANTINE_VELOCITY_LIMIT
}

#[inline]
pub(crate) fn exceeds_velocity_limit(v: Vec3) -> bool {
    !v.is_finite()
        || max_f32(abs_f32(v.x), max_f32(abs_f32(v.y), abs_f32(v.z))) > RIGID_VELOCITY_LIMIT
}

#[inline(always)]
pub(crate) fn clamp_vec3_speed(v: Vec3, max_speed: f32) -> Vec3 {
    if !v.is_finite() {
        return v;
    }
    let m = max_f32(abs_f32(v.x), max_f32(abs_f32(v.y), abs_f32(v.z)));
    if m <= max_speed * 0.577_350_26 || m > RIGID_VELOCITY_LIMIT {
        return v;
    }
    let inv_m = 1.0 / m;
    let sx = v.x * inv_m;
    let sy = v.y * inv_m;
    let sz = v.z * inv_m;
    let norm = sqrt_f32(sx * sx + sy * sy + sz * sz);
    if m * norm > max_speed {
        let scale = max_speed / norm;
        Vec3::new(sx * scale, sy * scale, sz * scale).flush_subnormal()
    } else {
        v
    }
}

pub(crate) fn gyro(i: SymMat3, w0: Vec3, h: f32) -> Vec3 {
    let t = 0.5;
    let trace = i.xx + i.yy + i.zz;
    if !trace.is_finite() || trace <= 0.0 {
        return w0.flush_subnormal();
    }
    let r = 1.0 / trace;
    let inertia = SymMat3 {
        xx: i.xx * r,
        xy: i.xy * r,
        xz: i.xz * r,
        yy: i.yy * r,
        yz: i.yz * r,
        zz: i.zz * r,
    };
    let l0 = inertia.mul_vec3(w0);
    let e0 = w0.dot(l0);
    if !e0.is_finite() || e0 <= 0.0 {
        return w0.flush_subnormal();
    }
    let mut w = w0;
    let tolerance = 1e-12 * l0.length_squared();
    for _ in 0..6 {
        let u = (w0 + w) * 0.5;
        let l = inertia.mul_vec3(u);
        let residual = inertia.mul_vec3(w - w0) + u.cross(l) * h;
        if !residual.is_finite() {
            return w0.flush_subnormal();
        }
        if residual.length_squared() < tolerance {
            break;
        }
        // D(u x Iu)[v] = t (v x Iu + u x Iv).
        let column = |v: Vec3| {
            let iv = inertia.mul_vec3(v);
            iv + (v.cross(l) + u.cross(iv)) * (t * h)
        };
        let jac = Mat3 {
            x_axis: column(Vec3::X),
            y_axis: column(Vec3::Y),
            z_axis: column(Vec3::Z),
        };
        w -= jac.solve_or_zero(residual);
        if !w.is_finite() {
            return w0.flush_subnormal();
        }
    }
    // Guard against Newton divergence on extreme aspect-ratio needles at high spin:
    // symplectic midpoint conserves rotational kinetic energy T = 1/2 w^T I w.
    let e1 = w.dot(inertia.mul_vec3(w));
    if !e1.is_finite() || e1 <= 0.0 {
        return w0.flush_subnormal();
    }
    if e1 > e0 * (1.0 + 1e-3) {
        let scale = sqrt_f32(e0 / e1);
        if scale.is_finite() {
            w = w * scale;
        } else {
            return w0.flush_subnormal();
        }
    }
    w.flush_subnormal()
}

// Solve the midpoint equation in the two free world directions. The locked
// direction contributes a reaction torque but has no angular displacement.
pub(crate) fn gyro_locked(i: SymMat3, locks: u8, w0: Vec3, h: f32) -> Vec3 {
    let [a, b] = match locks {
        1 => [Vec3::Y, Vec3::Z],
        2 => [Vec3::X, Vec3::Z],
        4 => [Vec3::X, Vec3::Y],
        _ => return w0,
    };
    let ia = i.mul_vec3(a);
    let ib = i.mul_vec3(b);
    let trace = a.dot(ia) + b.dot(ib);
    if !trace.is_finite() || trace <= 0. {
        return w0;
    }
    let ia = ia * (1. / trace);
    let ib = ib * (1. / trace);
    let momentum = |w: Vec3| ia * a.dot(w) + ib * b.dot(w);
    let l0 = momentum(w0);
    let e0 = w0.dot(l0);
    if !e0.is_finite() || e0 <= 0. {
        return w0;
    }
    let mut w = w0;
    for _ in 0..6 {
        let u = (w0 + w) * 0.5;
        let l = momentum(u);
        let r = momentum(w - w0) + u.cross(l) * h;
        let (rx, ry) = (a.dot(r), b.dot(r));
        if rx * rx + ry * ry <= 1e-12 * l0.length_squared() {
            break;
        }
        let ja = ia + (a.cross(l) + u.cross(ia)) * (0.5 * h);
        let jb = ib + (b.cross(l) + u.cross(ib)) * (0.5 * h);
        let (xx, xy, yx, yy) = (a.dot(ja), a.dot(jb), b.dot(ja), b.dot(jb));
        let det = xx * yy - xy * yx;
        if !det.is_finite() || det == 0. {
            return w0;
        }
        w -= a * ((yy * rx - xy * ry) / det) + b * ((xx * ry - yx * rx) / det);
    }
    let e1 = w.dot(momentum(w));
    if !e1.is_finite() || e1 <= 0. {
        return w0;
    }
    if abs_f32(e1 - e0) > 4. * f32::EPSILON * e0 {
        w = w * sqrt_f32(e0 / e1);
    }
    if w.is_finite() {
        w.flush_subnormal()
    } else {
        w0
    }
}
