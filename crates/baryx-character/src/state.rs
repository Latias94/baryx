use alloc::vec::Vec;
use baryx_foundation::{
    error::PhysicsError,
    hash::CanonicalHasher,
    id::{BodyId, ShapeId},
    math::{flush_subnormal_f32, max_f32, sin_cos},
};
use core::{
    cmp::Ordering as CmpOrdering,
    ops::{Add, Mul, Neg, Sub},
};

pub(crate) type Result<T = ()> = core::result::Result<T, PhysicsError>;
pub(crate) const STATE_VERSION: u32 = 2;
/// Hard cap on decision-affecting active contacts retained in rollback state.
pub const MAX_ACTIVE_CONTACTS: usize = 32;

pub(crate) const CONTACT_FLAG_SENSOR: u32 = 1 << 0;
pub(crate) const CONTACT_FLAG_CAN_PUSH: u32 = 1 << 1;
pub(crate) const CONTACT_FLAG_CAN_RECEIVE: u32 = 1 << 2;
pub(crate) const CONTACT_FLAG_HAD_COLLISION: u32 = 1 << 3;
pub(crate) const CONTACT_FLAG_ALL: u32 = CONTACT_FLAG_SENSOR
    | CONTACT_FLAG_CAN_PUSH
    | CONTACT_FLAG_CAN_RECEIVE
    | CONTACT_FLAG_HAD_COLLISION;

pub(crate) const RUNTIME_FLAG_MAX_HITS_EXCEEDED: u32 = 1 << 0;
pub(crate) const RUNTIME_FLAG_PROXY_SHAPE_DIRTY: u32 = 1 << 1;
pub(crate) const RUNTIME_FLAG_ENHANCED_INTERNAL_EDGE_REMOVAL: u32 = 1 << 2;
pub(crate) const RUNTIME_FLAG_CUSTOM_KNOCKBACK: u32 = 1 << 3;
pub(crate) const RUNTIME_FLAG_CRUSHED: u32 = 1 << 4;
pub(crate) const RUNTIME_FLAG_PEER_ID: u32 = 1 << 5;
pub(crate) const RUNTIME_FLAG_ALL: u32 = RUNTIME_FLAG_PEER_ID
    | RUNTIME_FLAG_MAX_HITS_EXCEEDED
    | RUNTIME_FLAG_PROXY_SHAPE_DIRTY
    | RUNTIME_FLAG_ENHANCED_INTERNAL_EDGE_REMOVAL
    | RUNTIME_FLAG_CUSTOM_KNOCKBACK
    | RUNTIME_FLAG_CRUSHED;

// Resolve all fallible fixture lookups before motion or a profile swap can
// publish contacts. Emission then needs only the final pose and this plan.
pub(crate) struct ProxySync<T, S> {
    pub body: BodyId,
    pub current: T,
    pub replacement: Option<(ShapeId, S)>,
}

pub(crate) fn check(valid: bool) -> Result {
    valid.then_some(()).ok_or(PhysicsError::InvalidParameter)
}

pub(crate) fn finite(valid: bool) -> Result {
    valid.then_some(()).ok_or(PhysicsError::NonFinite)
}

// Structural checks for rigid handles in settings and rollback payloads. Live
// query targets are resolved by the world, where the owner table is available.
pub(crate) fn live_body(id: BodyId) -> bool {
    !id.is_null() && id.generation & 1 == 1
}

pub(crate) fn live_shape(id: ShapeId) -> bool {
    !id.is_null() && id.generation & 1 == 1
}

/// Optional assists for an extended update. Both are on by default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UpdateSettings {
    /// Try an up/forward/down sweep when lateral motion is blocked.
    pub walk_stairs: bool,
    /// Snap to walkable ground just below the feet after losing support.
    pub stick_to_floor: bool,
}

impl UpdateSettings {
    pub(crate) const UNASSISTED: Self = Self {
        walk_stairs: false,
        stick_to_floor: false,
    };
}

impl Default for UpdateSettings {
    fn default() -> Self {
        Self {
            walk_stairs: true,
            stick_to_floor: true,
        }
    }
}

/// Local-space half-space bounding the foot region eligible for ground support.
///
/// A contact witness transformed into character-local coordinates `local_p` is accepted
/// as potential ground support when `normal.dot(local_p) <= offset`.
///
/// For example, on a default vertical capsule (`a = -0.5 Y`, `b = +0.5 Y`, `radius = 0.3`),
/// `SupportingPlane::try_new(Vec3::Y, -0.5)` accepts only the lower foot hemisphere and
/// rejects upper-hemisphere or chin contacts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SupportingPlane<V> {
    /// Unit normal pointing away from the supporting foot region (typically local `+Y`).
    pub normal: V,
    /// Signed offset along `normal`: local points with `normal.dot(p) <= offset` qualify.
    pub offset: f32,
}

impl<V> SupportingPlane<V> {
    /// Creates a supporting plane from an outward normal and signed offset.
    /// Validation runs when constructing settings or calling `set_supporting_volume`.
    pub const fn new(normal: V, offset: f32) -> Self {
        Self { normal, offset }
    }

    pub(crate) fn validate(self) -> Result<Self>
    where
        V: Vector,
    {
        finite(self.normal.finite() && self.offset.is_finite())?;
        check((self.normal.dot(self.normal) - 1.).abs() <= 1e-4)?;
        Ok(Self {
            normal: self.normal.unit(),
            offset: self.offset,
        })
    }

    pub(crate) fn accepts(self, local_point: V, tolerance: f32) -> bool
    where
        V: Vector,
    {
        self.normal.dot(local_point) <= self.offset + tolerance
    }

    pub(crate) fn write(self, out: &mut impl Write)
    where
        V: Vector,
    {
        self.normal.write(out);
        out.float(self.offset);
    }

    pub(crate) fn read(input: &mut Read<'_>) -> Result<Self>
    where
        V: Vector,
    {
        let normal = V::read(input)?;
        let offset = input.float()?;
        Self { normal, offset }.validate()
    }
}

/// Per-contact interaction permissions returned by [`CharacterContactListener::contact_settings`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CharacterContactSettings {
    /// Whether this contact may block or push the character during locomotion.
    pub can_push_character: bool,
    /// Whether the character may apply lateral or weight impulses to this target body.
    pub can_receive_impulses: bool,
}

impl Default for CharacterContactSettings {
    fn default() -> Self {
        Self {
            can_push_character: true,
            can_receive_impulses: true,
        }
    }
}

/// Configuration for bidirectional dynamic-body knockback against heavy or fast rigid bodies.
///
/// Disabled by default (`enable_dynamic_knockback: false`) so existing kinematic character
/// behavior and serialized snapshots remain byte-identical unless opted in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KnockbackSettings {
    /// Enable recoil velocity and bounded separation when struck by approaching dynamic bodies.
    pub enable_dynamic_knockback: bool,
    /// Dimensionless multiplier on the elastic mass-ratio transfer `2 * m_body / (m_body + m_char)`.
    pub mass_ratio_scale: f32,
    /// Hard upper bound on added knockback speed in meters per second.
    pub max_knockback_speed: f32,
    /// Minimum relative approach speed (m/s) required before knockback triggers.
    pub min_impact_speed: f32,
}

impl Default for KnockbackSettings {
    fn default() -> Self {
        Self {
            enable_dynamic_knockback: false,
            mass_ratio_scale: 1.0,
            max_knockback_speed: 25.0,
            min_impact_speed: 0.5,
        }
    }
}

impl KnockbackSettings {
    pub(crate) fn validate(self) -> Result<Self> {
        finite(
            self.mass_ratio_scale.is_finite()
                && self.max_knockback_speed.is_finite()
                && self.min_impact_speed.is_finite(),
        )?;
        check(
            self.mass_ratio_scale >= 0.0
                && self.max_knockback_speed >= 0.0
                && self.min_impact_speed >= 0.0,
        )?;
        Ok(Self {
            enable_dynamic_knockback: self.enable_dynamic_knockback,
            mass_ratio_scale: flush_subnormal_f32(self.mass_ratio_scale),
            max_knockback_speed: flush_subnormal_f32(self.max_knockback_speed),
            min_impact_speed: flush_subnormal_f32(self.min_impact_speed),
        })
    }

    pub(crate) fn is_default(self) -> bool {
        self == Self::default()
    }

    pub(crate) fn write(self, out: &mut impl Write) {
        out.word(u32::from(self.enable_dynamic_knockback));
        out.float(flush_subnormal_f32(self.mass_ratio_scale));
        out.float(flush_subnormal_f32(self.max_knockback_speed));
        out.float(flush_subnormal_f32(self.min_impact_speed));
    }

    pub(crate) fn read(input: &mut Read<'_>) -> Result<Self> {
        let enabled = input.word()?;
        check(enabled <= 1)?;
        let mass_ratio_scale = read_canonical_nonneg_f32(input)?;
        let max_knockback_speed = read_canonical_nonneg_f32(input)?;
        let min_impact_speed = read_canonical_nonneg_f32(input)?;
        Self {
            enable_dynamic_knockback: enabled != 0,
            mass_ratio_scale,
            max_knockback_speed,
            min_impact_speed,
        }
        .validate()
    }
}

fn read_canonical_nonneg_f32(input: &mut Read<'_>) -> Result<f32> {
    let bits = input.word()?;
    let value = f32::from_bits(bits);
    finite(value.is_finite())?;
    check(value >= 0.0 && bits == flush_subnormal_f32(value).to_bits())?;
    Ok(value)
}

/// Configuration for deterministic ledge / mantle probing (`probe_ledge`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LedgeProbeSettings {
    /// Horizontal reach ahead of the character to detect a climbable wall face in meters.
    pub forward_reach: f32,
    /// Minimum ledge surface height above the character's current feet in meters.
    pub min_ledge_height: f32,
    /// Maximum ledge surface height above the character's current feet in meters.
    pub max_ledge_height: f32,
    /// Horizontal inset past the wall lip where the downward top-surface probe lands in meters.
    pub top_inset: f32,
    /// Maximum walkable slope angle for the ledge top surface in radians (`None` uses the character's `max_slope_angle`).
    pub max_ledge_slope_angle: Option<f32>,
    /// Maximum tolerable overlap depth when validating standing clearance on top of the ledge in meters.
    pub max_penetration_depth: f32,
    /// When `true` (default), `probe_ledge` returns `None` if overhead or standing clearance fails.
    /// Set to `false` to still receive the detected ledge geometry with `clearance_ok == false`.
    pub require_clearance: bool,
}

impl Default for LedgeProbeSettings {
    fn default() -> Self {
        Self {
            forward_reach: 0.6,
            min_ledge_height: 0.35,
            max_ledge_height: 1.8,
            top_inset: 0.25,
            max_ledge_slope_angle: None,
            max_penetration_depth: 0.005,
            require_clearance: true,
        }
    }
}

impl LedgeProbeSettings {
    pub(crate) fn validate(self) -> Result<Self> {
        finite(
            self.forward_reach.is_finite()
                && self.min_ledge_height.is_finite()
                && self.max_ledge_height.is_finite()
                && self.top_inset.is_finite()
                && self.max_penetration_depth.is_finite(),
        )?;
        check(
            self.forward_reach > 0.0
                && self.min_ledge_height >= 0.0
                && self.max_ledge_height > self.min_ledge_height
                && self.top_inset >= 0.0
                && self.max_penetration_depth >= 0.0,
        )?;
        if let Some(angle) = self.max_ledge_slope_angle {
            finite(angle.is_finite())?;
            check((0.0..core::f32::consts::FRAC_PI_2).contains(&angle))?;
        }
        Ok(self)
    }
}

/// Deterministic climbable ledge geometry returned by `probe_ledge`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LedgeHit<V, P = V> {
    /// Rigid body owning the ledge top surface.
    pub body: BodyId,
    /// Shape owning the ledge top surface.
    pub shape: ShapeId,
    /// World-space witness point on the top surface of the ledge.
    pub ledge_point: P,
    /// Outward unit surface normal of the ledge top surface.
    pub ledge_normal: V,
    /// Outward unit normal of the front wall face pointing back toward the character.
    pub wall_normal: V,
    /// Candidate character origin pose standing cleanly on top of the ledge.
    pub stand_position: P,
    /// Whether overhead ceiling sweep, lip clearance, and full standing shape fit succeeded.
    pub clearance_ok: bool,
}

/// Configuration for character swimming and Archimedes buoyancy integration (`apply_buoyancy`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwimmingSettings {
    /// Submerged volume (3D) or area (2D) fraction threshold at or above which `is_swimming` is `true`.
    pub swim_submersion_threshold: f32,
    /// Normalized height along the character's active shape `[0, 1]` used to test `head_submerged`.
    pub head_height_fraction: f32,
    /// Extra linear water drag rate (`1/s`) combined with the fluid surface's `linear_drag`.
    pub linear_drag: f32,
    /// Extra quadratic water drag coefficient (`1/m`).
    pub quadratic_drag: f32,
    /// Dimensionless multiplier on Archimedes upthrust acceleration (`1.0` = exact Archimedes law).
    pub buoyancy_scale: f32,
    /// Optional effective character density (`kg/m³` in 3D, `kg/m²` in 2D).
    /// When `None`, derived from `character.mass() / active_shape_volume` (or area in 2D).
    pub body_density: Option<f32>,
}

impl Default for SwimmingSettings {
    fn default() -> Self {
        Self {
            swim_submersion_threshold: 0.45,
            head_height_fraction: 0.85,
            linear_drag: 1.5,
            quadratic_drag: 0.5,
            buoyancy_scale: 1.0,
            body_density: None,
        }
    }
}

impl SwimmingSettings {
    pub(crate) fn validate(self) -> Result<Self> {
        finite(
            self.swim_submersion_threshold.is_finite()
                && self.head_height_fraction.is_finite()
                && self.linear_drag.is_finite()
                && self.quadratic_drag.is_finite()
                && self.buoyancy_scale.is_finite(),
        )?;
        check(
            (0.0..=1.0).contains(&self.swim_submersion_threshold)
                && (0.0..=1.0).contains(&self.head_height_fraction)
                && self.linear_drag >= 0.0
                && self.quadratic_drag >= 0.0
                && self.buoyancy_scale >= 0.0,
        )?;
        if let Some(density) = self.body_density {
            finite(density.is_finite())?;
            check(density > 0.0 && (1.0 / density).is_finite())?;
        }
        Ok(self)
    }
}

/// Snapshot of a character's submersion and fluid state returned by `apply_buoyancy`
/// and `sample_swimming_state`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SwimmingState<V> {
    /// Fraction of the character's active shape volume (3D) or area (2D) submerged in `[0, 1]`.
    pub submerged_fraction: f32,
    /// Whether `submerged_fraction >= settings.swim_submersion_threshold`.
    pub is_swimming: bool,
    /// Whether the character's head probe point lies beneath the fluid surface.
    pub head_submerged: bool,
    /// Effective world-space fluid current velocity (m/s), or zero when completely dry.
    pub fluid_velocity: V,
}

/// Dimension-matched angular velocity type used by [`CharacterContactListener::on_adjust_body_velocity`].
///
/// Represents scalar angular velocity (`f32`, rad/s around `+Z`) in 2D and axis-angle
/// angular velocity (`Vec3`, rad/s) in 3D.
pub trait CharacterAngular: Copy + PartialEq + Add<Output = Self> + Sub<Output = Self> {
    /// Angular velocity type for this dimension.
    type Angular: Copy + Default;
}

/// Optional per-contact policy hooks mirroring Jolt's `CharacterContactListener`.
///
/// All methods default to no-ops; use [`DefaultContactListener`] (or the plain `update` /
/// `extended_update` methods) for zero-overhead default behavior.
pub trait CharacterContactListener<V, P = V> {
    /// Return `false` to ignore a contact completely (for example, team doors or 3D one-way floors).
    fn validate(&mut self, _contact: &CharacterContact<V, P>) -> bool {
        true
    }

    /// Optionally adjust the target surface velocity seen by the character
    /// (for example, directional 3D conveyors or moving treadmills).
    fn adjust_body_velocity(
        &mut self,
        _contact: &CharacterContact<V, P>,
        _linear_velocity: &mut V,
    ) {
    }

    /// Jolt-parity hook (`CharacterContactListener::OnAdjustBodyVelocity`) invoked when reading
    /// a target body's center-of-mass linear and angular velocity at a contact without mutating
    /// the rigid body.
    ///
    /// Hosts may inject conveyor belt linear velocities, spinning turntable angular velocities
    /// (`f32` rad/s in 2D, `Vec3` rad/s in 3D), or ice/sticky surface drift. Defaults to
    /// preserving legacy [`Self::adjust_body_velocity`] contact-point semantics for full
    /// compatibility.
    fn on_adjust_body_velocity(
        &mut self,
        contact: &CharacterContact<V, P>,
        linear_velocity: &mut V,
        angular_velocity: &mut V::Angular,
    ) where
        V: CharacterAngular,
    {
        let _ = angular_velocity;
        let mut point_vel = contact.velocity;
        self.adjust_body_velocity(contact, &mut point_vel);
        if point_vel != contact.velocity {
            *linear_velocity = *linear_velocity + (point_vel - contact.velocity);
        }
    }

    /// Return whether this contact blocks the character and/or receives push impulses.
    fn contact_settings(&mut self, _contact: &CharacterContact<V, P>) -> CharacterContactSettings {
        CharacterContactSettings::default()
    }

    /// Called once per committed tick with an unresolved pinch.
    fn on_crushed(&mut self) {}

    /// Called when solving a blocking contact; may inspect or adjust `new_character_velocity`
    /// (for example, clamping uphill steep-slope boosts, sustaining wall-runs, or energy shields).
    fn on_contact_solve(
        &mut self,
        _contact: &CharacterContact<V, P>,
        _character_velocity: V,
        _new_character_velocity: &mut V,
    ) {
    }
}

/// Zero-cost contact listener accepting all solid contacts with standard push permissions.
#[derive(Clone, Copy, Debug, Default)]
pub struct DefaultContactListener;

impl<V, P> CharacterContactListener<V, P> for DefaultContactListener {}

/// The character's relationship to the last published query epoch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum GroundState {
    /// Supported by a walkable surface.
    OnGround,
    /// Supported by a surface above the slope limit. The character can slide down it.
    OnSteepGround,
    /// Touching geometry but with no upward support (for example, a wall).
    NotSupported,
    /// No contact within the resting band, or actively jumping away from the ground.
    #[default]
    InAir,
}

/// A character contact with normals pointing from the target toward the character.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterContact<V, P = V> {
    /// Rigid body, or the collider key for a 3D articulation.
    /// Use the shape to resolve the link. Peers have a null body.
    pub body: BodyId,
    /// Target fixture or instance (`ShapeId::NULL` when `peer` is `Some`).
    pub shape: ShapeId,
    /// Target peer character identifier for character-vs-character contacts.
    pub peer: Option<u64>,
    /// Target primitive within the shape.
    pub subshape: u32,
    /// Surface material, or zero for untagged geometry.
    pub material: u32,
    /// Target witness in world position precision.
    pub position: P,
    /// Contact normal used for collision response.
    pub normal: V,
    /// Oriented geometric surface normal used for slope decisions.
    pub surface_normal: V,
    /// Effective surface velocity at the witness, including carrier, conveyor, and listener adjustments.
    pub velocity: V,
    /// Signed distance in meters, negative for penetration.
    pub separation: f32,
    /// Whether the target shape is a non-solid sensor trigger.
    pub is_sensor: bool,
    /// Whether this contact may block or push the character.
    pub can_push_character: bool,
    /// Whether the character may apply reaction or weight impulses to this target.
    pub can_receive_impulses: bool,
    /// Whether this contact actively constrained motion during the latest update.
    pub had_collision: bool,
}

impl<V, P> CharacterContact<V, P> {
    pub(crate) fn surface(&self) -> Surface {
        Surface {
            shape: self.shape,
            body: self.body,
        }
    }

    pub(crate) fn target_kind(&self) -> u8 {
        if self.peer.is_some() {
            2
        } else {
            u8::from(!live_body(self.body))
        }
    }

    pub(crate) fn flags_bits(&self) -> u32 {
        (u32::from(self.is_sensor) * CONTACT_FLAG_SENSOR)
            | (u32::from(self.can_push_character) * CONTACT_FLAG_CAN_PUSH)
            | (u32::from(self.can_receive_impulses) * CONTACT_FLAG_CAN_RECEIVE)
            | (u32::from(self.had_collision) * CONTACT_FLAG_HAD_COLLISION)
    }

    pub(crate) fn identity_key(&self) -> (u8, u64, u64, u64, u32, bool) {
        (
            self.target_kind(),
            self.body.raw(),
            self.shape.raw(),
            self.peer.unwrap_or(0),
            self.subshape,
            self.is_sensor,
        )
    }

    pub(crate) fn write(&self, out: &mut impl Write)
    where
        V: Vector,
        P: Position<V>,
    {
        out.wide(self.body.raw());
        out.wide(self.shape.raw());
        out.word(u32::from(self.peer.is_some()));
        out.wide(self.peer.unwrap_or(0));
        out.word(self.subshape);
        out.word(self.material);
        self.position.write(out);
        self.normal.write(out);
        self.surface_normal.write(out);
        self.velocity.write(out);
        out.float(self.separation);
        out.word(self.flags_bits());
    }

    pub(crate) fn read(input: &mut Read<'_>, self_peer_id: Option<u64>) -> Result<Self>
    where
        V: Vector,
        P: Position<V>,
    {
        let body = read_body(input.wide()?);
        let shape = read_shape(input.wide()?);
        let has_peer = input.word()?;
        check(has_peer <= 1)?;
        let peer_raw = input.wide()?;
        let peer = if has_peer != 0 {
            check(
                body == BodyId::NULL && shape == ShapeId::NULL && Some(peer_raw) != self_peer_id,
            )?;
            Some(peer_raw)
        } else {
            check(peer_raw == 0)?;
            if !valid_surface::<V>(body, shape) {
                return Err(PhysicsError::InvalidHandle);
            }
            None
        };
        let subshape = input.word()?;
        let material = input.word()?;
        let position = P::read(input)?;
        let normal = V::read(input)?;
        let surface_normal = V::read(input)?;
        let velocity = V::read(input)?;
        let separation = input.float()?;
        let flags = input.word()?;
        check(flags & !CONTACT_FLAG_ALL == 0)?;
        let is_sensor = flags & CONTACT_FLAG_SENSOR != 0;
        let can_push_character = flags & CONTACT_FLAG_CAN_PUSH != 0;
        let can_receive_impulses = flags & CONTACT_FLAG_CAN_RECEIVE != 0;
        let had_collision = flags & CONTACT_FLAG_HAD_COLLISION != 0;
        if is_sensor {
            check(!can_push_character && !can_receive_impulses)?;
        }
        check(
            (normal.dot(normal) - 1.).abs() <= 1e-4
                && (surface_normal.dot(surface_normal) - 1.).abs() <= 1e-4,
        )?;
        Ok(Self {
            body,
            shape,
            peer,
            subshape,
            material,
            position,
            normal,
            surface_normal,
            velocity,
            separation,
            is_sensor,
            can_push_character,
            can_receive_impulses,
            had_collision,
        })
    }
}

/// Bounded, deterministically sorted decision-affecting contact cache included in rollback snapshots.
#[derive(Debug)]
pub(crate) struct ActiveContacts<V, P> {
    pub(crate) entries: Vec<CharacterContact<V, P>>,
}

impl<V: Clone, P: Clone> Clone for ActiveContacts<V, P> {
    fn clone(&self) -> Self {
        let mut active = Self::new();
        active.entries.clone_from(&self.entries);
        active
    }
}

impl<V, P> Default for ActiveContacts<V, P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V, P> ActiveContacts<V, P> {
    pub(crate) fn new() -> Self {
        let mut entries = Vec::new();
        let _ = entries.try_reserve_exact(MAX_ACTIVE_CONTACTS);
        Self { entries }
    }

    pub(crate) const fn empty() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    pub(crate) fn as_slice(&self) -> &[CharacterContact<V, P>] {
        &self.entries
    }
}

impl<V: Vector, P: Position<V>> ActiveContacts<V, P> {
    pub(crate) fn record(&mut self, contact: CharacterContact<V, P>) {
        let key = contact.identity_key();
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|old| old.identity_key() == key)
        {
            let had = existing.had_collision || contact.had_collision;
            if contact.separation < existing.separation {
                *existing = contact;
            }
            existing.had_collision = had;
            return;
        }
        if self.entries.len() < MAX_ACTIVE_CONTACTS {
            self.entries.push(contact);
            return;
        }
        // Deterministic overflow rule: keep solid contacts before sensors, and deeper/closer
        // contacts before farther ones, breaking ties by canonical identity key.
        let worst = self
            .entries
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| cmp_active_priority(a, b))
            .map(|(index, _)| index);
        if let Some(index) = worst
            && cmp_active_priority(&contact, &self.entries[index]).is_lt()
        {
            self.entries[index] = contact;
        }
    }

    pub(crate) fn canonicalize(&mut self) {
        self.entries
            .sort_unstable_by_key(CharacterContact::identity_key);
    }

    pub(crate) fn rebase(&mut self, shift: impl Fn(P) -> P) -> Result {
        for contact in &self.entries {
            finite(shift(contact.position).finite())?;
        }
        for contact in &mut self.entries {
            contact.position = shift(contact.position);
        }
        Ok(())
    }
}

pub(crate) fn cmp_active_priority<V, P>(
    a: &CharacterContact<V, P>,
    b: &CharacterContact<V, P>,
) -> CmpOrdering {
    a.is_sensor
        .cmp(&b.is_sensor)
        .then_with(|| a.separation.total_cmp(&b.separation))
        .then_with(|| a.identity_key().cmp(&b.identity_key()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Surface {
    pub(crate) shape: ShapeId,
    pub(crate) body: BodyId,
}

fn valid_surface<V: Vector>(body: BodyId, shape: ShapeId) -> bool {
    (live_body(body) && live_shape(shape))
        || (V::LINKS && !shape.is_null() && !live_shape(shape) && body.raw() == shape.raw())
}

impl Surface {
    pub(crate) fn write(self, out: &mut impl Write) {
        out.wide(self.body.raw());
        out.wide(self.shape.raw());
    }

    pub(crate) fn write_optional(surface: Option<Self>, out: &mut impl Write) {
        if let Some(surface) = surface {
            surface.write(out);
        } else {
            out.wide(BodyId::NULL.raw());
            out.wide(ShapeId::NULL.raw());
        }
    }

    pub(crate) fn read_optional<V: Vector>(input: &mut Read<'_>) -> Result<Option<Self>> {
        let body = read_body(input.wide()?);
        let shape = read_shape(input.wide()?);
        if body.raw() == 0 && shape.raw() == 0 {
            return Ok(None);
        }
        if !valid_surface::<V>(body, shape) {
            return Err(PhysicsError::InvalidHandle);
        }
        Ok(Some(Self { body, shape }))
    }
}

/// Index into a character's immutable shape palette.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CharacterShapeId(pub(crate) u32);

#[derive(Clone)]
pub(crate) struct Profile<S> {
    pub(crate) shape: S,
    pub(crate) digest: [u8; 32],
}

impl CharacterShapeId {
    pub(crate) fn resolve<S>(self, profiles: &[Profile<S>]) -> Result<&S> {
        profiles
            .get(self.0 as usize)
            .map(|profile| &profile.shape)
            .ok_or(PhysicsError::InvalidHandle)
    }
}

mod coordinates;
pub(crate) use coordinates::{Position, Read, Vector, Write};

mod tuning;
pub(crate) use tuning::{DynamicTuning, StaticConfig, Tuning};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GroundSupport<V, P> {
    pub(crate) contact: CharacterContact<V, P>,
    pub(crate) raw_surface_normal: V,
}

impl<V: Vector, P: Position<V>> GroundSupport<V, P> {
    pub(crate) fn raw(self) -> CharacterContact<V, P> {
        CharacterContact {
            surface_normal: self.raw_surface_normal,
            ..self.contact
        }
    }
    pub(crate) fn read(input: &mut Read<'_>, peer_id: Option<u64>, cfg: Tuning<V>) -> Result<Self> {
        let contact = CharacterContact::<V, P>::read(input, peer_id)?;
        let raw_surface_normal = V::read(input)?;
        check(
            !contact.is_sensor
                && contact.can_push_character
                && contact.normal.dot(cfg.up) > 1e-3
                && contact.surface_normal.dot(cfg.up) > 1e-3
                && cfg.in_support_band(contact.separation)
                && raw_surface_normal.dot(cfg.up) > 1e-3
                && (raw_surface_normal.dot(raw_surface_normal) - 1.).abs() <= 1e-4,
        )?;
        Ok(Self {
            contact,
            raw_surface_normal,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Runtime<V, P> {
    pub(crate) peer_id: Option<u64>,
    pub(crate) position: P,
    pub(crate) velocity: V,
    pub(crate) ground: GroundState,
    pub(crate) support: Option<GroundSupport<V, P>>,
    pub(crate) profile: CharacterShapeId,
    pub(crate) departed: Option<Surface>,
    pub(crate) params: DynamicTuning<V>,
    pub(crate) max_hits_exceeded: bool,
    pub(crate) proxy_shape_dirty: bool,
    pub(crate) crushed: bool,
}

impl<V: Vector, P: Position<V>> Runtime<V, P> {
    pub(crate) fn new(position: P, params: DynamicTuning<V>) -> Self {
        Self {
            peer_id: None,
            position,
            velocity: V::ZERO,
            ground: GroundState::InAir,
            support: None,
            profile: CharacterShapeId(0),
            departed: None,
            params,
            max_hits_exceeded: false,
            proxy_shape_dirty: false,
            crushed: false,
        }
    }

    pub(crate) fn tuning(&self, static_cfg: StaticConfig) -> Tuning<V> {
        Tuning::from_parts(static_cfg, self.params)
    }

    pub(crate) fn flags_bits(&self) -> u32 {
        (u32::from(self.max_hits_exceeded) * RUNTIME_FLAG_MAX_HITS_EXCEEDED)
            | (u32::from(self.proxy_shape_dirty) * RUNTIME_FLAG_PROXY_SHAPE_DIRTY)
            | (u32::from(self.params.enhanced_internal_edge_removal)
                * RUNTIME_FLAG_ENHANCED_INTERNAL_EDGE_REMOVAL)
            | (u32::from(!self.params.knockback.is_default()) * RUNTIME_FLAG_CUSTOM_KNOCKBACK)
            | (u32::from(self.crushed) * RUNTIME_FLAG_CRUSHED)
            | (u32::from(self.peer_id.is_some()) * RUNTIME_FLAG_PEER_ID)
    }

    pub(crate) fn reset_support(&mut self) {
        self.detach();
        self.departed = None;
        self.crushed = false;
        self.max_hits_exceeded = false;
    }

    pub(crate) fn detach(&mut self) {
        self.ground = GroundState::InAir;
        self.support = None;
    }

    pub(crate) fn support_contact(&self) -> Option<CharacterContact<V, P>> {
        self.support.map(|s| s.contact)
    }
    pub(crate) fn grounded_support(&self) -> Option<CharacterContact<V, P>> {
        self.support_contact()
            .filter(|_| self.ground == GroundState::OnGround)
    }

    pub(crate) fn grounded_surface(&self) -> Option<CharacterContact<V, P>> {
        self.support
            .filter(|_| self.ground == GroundState::OnGround)
            .map(GroundSupport::raw)
    }

    pub(crate) fn carry(&self) -> V {
        self.grounded_support()
            .map_or(V::ZERO, |contact| contact.velocity)
    }

    pub(crate) fn rebase(&mut self, shift: impl Fn(P) -> P) -> Result {
        let position = shift(self.position);
        let support = self.support.map(|mut contact| {
            contact.contact.position = shift(contact.contact.position);
            contact
        });
        finite(position.finite() && support.is_none_or(|s| s.contact.position.finite()))?;
        self.position = position;
        self.support = support;
        Ok(())
    }

    pub(crate) fn write_with(
        &self,
        out: &mut impl Write,
        active: &[CharacterContact<V, P>],
        digest_of: impl Fn(CharacterShapeId) -> [u8; 32],
    ) {
        self.params.write(out);
        out.word(self.flags_bits());
        if let Some(id) = self.peer_id {
            out.wide(id);
        }
        if !self.params.knockback.is_default() {
            self.params.knockback.write(out);
        }
        self.position.write(out);
        self.velocity.write(out);
        out.word(self.ground as u32);
        out.word(self.profile.0);
        out.signature(digest_of(self.profile));
        if let Some(s) = self.support {
            s.contact.write(out);
            s.raw_surface_normal.write(out);
        }
        Surface::write_optional(self.departed, out);
        out.word(active.len() as u32);
        for contact in active {
            contact.write(out);
        }
    }
}

pub(crate) fn read_body(raw: u64) -> BodyId {
    BodyId::from_raw((raw >> 32) as u32, raw as u32)
}

pub(crate) fn read_shape(raw: u64) -> ShapeId {
    ShapeId::from_raw((raw >> 32) as u32, raw as u32)
}

mod decode;
pub(crate) use decode::Decoded;
