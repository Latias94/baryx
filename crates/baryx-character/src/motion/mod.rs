mod constraints;
#[cfg(test)]
mod contact_refresh;
mod contacts;
mod driver;
mod dynamics;
mod fluid;
mod ground;
pub(crate) mod impulse;
mod probes;
mod root;
mod slide;
mod stairs;
mod step;
#[cfg(all(test, feature = "2d"))]
mod tests;

use self::constraints::{Constraints, Steep};
#[cfg(all(test, feature = "2d"))]
use self::contacts::filter_enhanced_internal_edges;
use crate::state::{
    ActiveContacts, CharacterContact, CharacterContactListener, Position, Result, Surface, Tuning,
    Vector,
};
#[cfg(all(test, feature = "2d"))]
use crate::state::{Runtime, UpdateSettings};
use alloc::vec::Vec;
use baryx_core::solver_sets::BodyType;
use baryx_foundation::id::BodyId;
#[cfg(all(test, feature = "2d"))]
use baryx_foundation::math::abs_f32;

pub(crate) use self::contacts::{consider_peer, evaluate_sweep_hit};
pub(crate) use self::driver::{CharacterSpace, Motion, Solved};
pub(crate) use self::fluid::Immersion;
pub(crate) use self::ground::{install_ground, stick_to_floor};
pub(crate) use self::probes::{
    can_reach_offset, can_reach_shape_switch, generate_clearance_offsets, probe_ledge,
};
pub(crate) use self::root::RootMotion;
pub(crate) use self::stairs::{can_step, stair_preconditions, stairs};
pub(crate) use self::step::step;

const DEPART_DEADBAND: f32 = 1.0e-4;
const GROUND_AVG_MIN_COS: f32 = 0.087_155_74; // cos(85 deg)
const PRIO_DYNAMIC: u8 = 0;
const PRIO_KINEMATIC: u8 = 1;
const PRIO_STATIC: u8 = 2;
// Tuning fractions are calibrated at 60 Hz, independent of sweep count.
const REFERENCE_HZ: f32 = 60.;
const PENETRATION_PUSH_RATE: f32 = 0.2 * REFERENCE_HZ;

pub(crate) type ContactKey = (u8, u64, u64, u64, u32);

#[derive(Clone, Copy)]
pub(crate) struct Hit<V, P> {
    pub(crate) contact: CharacterContact<V, P>,
    pub(crate) fraction: f32,
    pub(crate) status: CastStatus,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CastStatus {
    Hit,
    InitialOverlap,
    Separating,
    ZeroMotion,
    IterationCap,
}

macro_rules! cast_status {
    ($status:ty) => {
        impl From<$status> for CastStatus {
            fn from(status: $status) -> Self {
                match status {
                    <$status>::Hit => Self::Hit,
                    <$status>::InitialOverlap => Self::InitialOverlap,
                    <$status>::Separating => Self::Separating,
                    <$status>::ZeroMotion => Self::ZeroMotion,
                    <$status>::IterationCap => Self::IterationCap,
                }
            }
        }
    };
}

#[cfg(feature = "2d")]
cast_status!(baryx_2d::ShapeCastStatus2d);
#[cfg(feature = "3d")]
cast_status!(baryx_3d::ShapeCastStatus);

impl<V, P> CharacterContact<V, P> {
    fn response_normal(&self) -> V
    where
        V: Vector,
    {
        if self.normal.dot(self.surface_normal) >= 0.99999 {
            self.surface_normal
        } else {
            self.normal
        }
    }
}

impl<V: Vector, P: Copy> Hit<V, P> {
    pub(crate) fn normal(self) -> V {
        self.contact.response_normal()
    }

    fn confirmed(self) -> bool {
        self.status != CastStatus::IterationCap
    }

    pub(crate) fn key(self) -> ContactKey {
        (
            self.contact.target_kind(),
            self.contact.body.raw(),
            self.contact.shape.raw(),
            self.contact.peer.unwrap_or(0),
            self.contact.subshape,
        )
    }

    fn same_owner(self, other: Self) -> bool {
        match (self.contact.peer, other.contact.peer) {
            (Some(a), Some(b)) => a == b,
            (None, None) => self.contact.body == other.contact.body,
            _ => false,
        }
    }
}

/// Adjacent coplanar fixtures can report a diagonal contact normal at the seam.
/// Only merge stationary neighbors or shapes on the same body.
pub(crate) fn grazes_support<V: Vector, P: Position<V>>(
    contact: CharacterContact<V, P>,
    support: CharacterContact<V, P>,
    displacement: V,
    enhanced: bool,
    stationary: impl FnOnce() -> bool,
    same_surface: impl FnOnce() -> bool,
) -> bool {
    if contact.peer.is_some() || support.peer.is_some() {
        return false;
    }
    let n = support.surface_normal;
    let cos = n.dot(contact.normal);
    let height = contact.position.difference(support.position).dot(n).abs();
    let aligned = n.dot(contact.surface_normal);
    let tangent = displacement.dot(n);
    let length = displacement.length();
    let edge = enhanced
        && aligned >= 0.999
        && cos > 0.7
        && cos < 0.99999
        && height <= 2e-3
        && tangent >= -1e-4 * length;
    let seam = contact.material == support.material
        && aligned >= 0.99999
        && n.dot(support.normal) >= 0.99999
        && (0.999..0.99999).contains(&cos)
        && height <= 1e-4
        && tangent >= -1e-5 * length;
    (edge || seam && same_surface())
        && (contact.body == support.body || support.velocity == V::ZERO && stationary())
}

pub(crate) fn shape_position<V: Vector, P: Position<V>>(
    position: P,
    rotation: impl Rotation<V>,
    offset: V,
) -> P {
    if offset == V::ZERO {
        position
    } else {
        position.shifted(rotation.apply(offset))
    }
}

pub(crate) trait Rotation<V>: Copy + PartialEq {
    const IDENTITY: Self;
    fn compose(self, rhs: Self) -> Self;
    fn inverse(self) -> Self;
    fn apply(self, vector: V) -> V;
    fn interpolate(self, fraction: f32) -> Self;
}

#[derive(Clone, Copy)]
pub(crate) struct StepMotion<V, P, R> {
    origin: P,
    translation: V,
    pub(crate) rotation: R,
}

impl<V: Vector, P: Position<V>, R: Rotation<V>> StepMotion<V, P, R> {
    pub(crate) fn new(start: P, end: P, start_rotation: R, end_rotation: R) -> Self {
        Self {
            origin: start,
            translation: end.difference(start),
            rotation: if start_rotation == end_rotation {
                R::IDENTITY
            } else {
                end_rotation.compose(start_rotation.inverse())
            },
        }
    }

    fn rotation_at(self, fraction: f32) -> R {
        if fraction == 1. {
            self.rotation
        } else if fraction == 0. || self.rotation == R::IDENTITY {
            R::IDENTITY
        } else {
            self.rotation.interpolate(fraction)
        }
    }

    pub(crate) fn displacement(self, point: P, fraction: f32) -> V {
        let arm = point.difference(self.origin);
        let rotated = self.rotation_at(fraction).apply(arm);
        self.translation * fraction + (rotated - arm)
    }

    pub(crate) fn rewind(self, point: P, fraction: f32) -> P {
        let translation = self.translation * fraction;
        let arm = point.difference(self.origin) - translation;
        let rotated = self.rotation_at(fraction).inverse().apply(arm);
        point.shifted((rotated - arm) - translation)
    }

    fn rewind_delta(self, point: P, delta: V, elapsed: f32) -> V {
        let from = self.rotation_at(elapsed).inverse();
        let to = self.rotation.inverse();
        let relative = delta - self.translation * (1. - elapsed);
        if from == to {
            to.apply(relative)
        } else {
            let arm = point.difference(self.origin) - self.translation * elapsed;
            to.apply(relative) + (to.apply(arm) - from.apply(arm))
        }
    }

    fn advance_contact(
        self,
        mut contact: CharacterContact<V, P>,
        fraction: f32,
    ) -> CharacterContact<V, P> {
        let rotation = self.rotation_at(fraction);
        contact.position = contact
            .position
            .shifted(self.displacement(contact.position, fraction));
        contact.normal = rotation.apply(contact.normal);
        contact.surface_normal = rotation.apply(contact.surface_normal);
        contact
    }
}

pub(crate) trait SceneVelocity<V: Vector, P: Position<V>> {
    fn conveyor_velocity(&self, contact: CharacterContact<V, P>) -> V;
    fn body_motion_state(&self, _body: BodyId, _dt: Option<f32>) -> Option<(P, V, V::Angular)> {
        None
    }
    fn adjusted_origin(&self, _body: BodyId, origin: P) -> P {
        origin
    }
    fn point_velocity_from_body(_origin: P, _point: P, linear: V, _angular: V::Angular) -> V {
        linear
    }
    type Rotation: Rotation<V>;
    fn is_link(&self, _body: BodyId) -> bool {
        false
    }
    fn kind(&self, body: BodyId) -> Option<BodyType>;
    fn velocity(&self, body: BodyId, position: P) -> Result<V>;
    fn step_motion(
        &self,
        body: BodyId,
        dt: f32,
    ) -> Result<Option<StepMotion<V, P, Self::Rotation>>>;

    fn peer_velocity(&self, id: u64) -> Option<V>;
    fn kinematic_velocity(&self, body: BodyId, point: P, dt: f32) -> Result<V>;

    fn predicted_contact_velocity(
        &self,
        contact: CharacterContact<V, P>,
        dt: f32,
    ) -> Result<Option<V>> {
        if let Some(id) = contact.peer {
            return Ok(self.peer_velocity(id));
        }
        let body = contact.body;
        if self.is_link(body) {
            return Ok(self.contact_velocity(contact));
        }
        let Some(kind) = self.kind(body) else {
            return Ok(None);
        };
        let belt = self.conveyor_velocity(contact);
        let base = match kind {
            BodyType::Static => return Ok(Some(belt)),
            BodyType::Kinematic => self.kinematic_velocity(body, contact.position, dt)?,
            // Dynamic supports use instantaneous velocity, without free-fall gravity.
            BodyType::Dynamic => self.velocity(body, contact.position)?,
        };
        Ok(Some((base + belt).clean()))
    }

    fn contact_velocity(&self, contact: CharacterContact<V, P>) -> Option<V> {
        if let Some(id) = contact.peer {
            return self.peer_velocity(id);
        }
        let base = if self.is_link(contact.body) {
            let (origin, linear, angular) = self.body_motion_state(contact.body, None)?;
            Self::point_velocity_from_body(origin, contact.position, linear, angular)
        } else {
            self.velocity(contact.body, contact.position).ok()?
        };
        Some((base + self.conveyor_velocity(contact)).clean())
    }

    fn refresh(
        &self,
        state: &mut crate::state::Runtime<V, P>,
        active: &mut ActiveContacts<V, P>,
        dt: Option<f32>,
    ) -> Result {
        let origin = state.position;
        contacts::refresh_velocity(state, active, |contact| {
            let body = contact.body;
            if let Some(dt) = dt
                && let Some(step) = self.step_motion(body, dt)?
            {
                let chord = step.displacement(origin, 1.) * (1. / dt);
                return Ok(Some((chord + self.conveyor_velocity(contact)).clean()));
            }
            if self.is_link(body) {
                return Ok(self.contact_velocity(contact));
            }
            let Some(kind) = self.kind(body) else {
                return Ok(None);
            };
            let base = match (dt, kind) {
                (None, _) => self.velocity(body, contact.position)?,
                (Some(_), BodyType::Dynamic) => self.velocity(body, origin)?,
                (Some(_), BodyType::Static) => {
                    return Ok(Some(self.conveyor_velocity(contact).clean()));
                }
                (Some(_), BodyType::Kinematic) => return Ok(None),
            };
            Ok(Some((base + self.conveyor_velocity(contact)).clean()))
        })
    }
}

pub(crate) trait Scene<V: Vector, P: Position<V>> {
    type Velocity: SceneVelocity<V, P, Rotation = Self::Rotation>;
    fn vel_view(&self) -> Self::Velocity;
    type Rotation: Rotation<V>;

    fn rotation(&self) -> Self::Rotation;
    // Only the slide advances time. Shape changes and probes sample a frozen scene.
    fn set_peer_interval(&mut self, _elapsed: f32, _remaining: f32) {}
    fn peer_duration(&self) -> f32 {
        0.
    }
    fn foot_offset(&self, up: V) -> f32;
    fn shape_mid_up(&self, up: V) -> f32;
    fn shape_radius(&self) -> f32;
    /// World-relative offset of the active collision shape's geometric center from `position`
    /// (including rotated `shape_offset` and any non-zero shape-local center).
    fn shape_center(&self) -> V {
        V::ZERO
    }
    fn contacts_at(
        &mut self,
        position: P,
        rotation: Self::Rotation,
        margin: f32,
        movement_hint: Option<V>,
        out: &mut Vec<Hit<V, P>>,
    ) -> Result;
    fn contacts(
        &mut self,
        position: P,
        margin: f32,
        movement_hint: Option<V>,
        out: &mut Vec<Hit<V, P>>,
    ) -> Result {
        self.contacts_at(position, self.rotation(), margin, movement_hint, out)
    }
    /// Queries dynamic solid candidates within widened `margin` for fast-oncomer knockback sweeps.
    fn dynamic_candidates(
        &mut self,
        _position: P,
        _margin: f32,
        out: &mut Vec<Hit<V, P>>,
    ) -> Result {
        out.clear();
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn cast(
        &mut self,
        position: P,
        rotation: Self::Rotation,
        delta: V,
        extra_radius: f32,
        support: Option<CharacterContact<V, P>>,
        dt: Option<f32>,
        listener: &mut impl CharacterContactListener<V, P>,
        accept: impl FnMut(Hit<V, P>) -> bool,
    ) -> Result<Option<Hit<V, P>>>;
    fn step_motion(
        &self,
        body: BodyId,
        dt: f32,
    ) -> Result<Option<StepMotion<V, P, Self::Rotation>>> {
        self.vel_view().step_motion(body, dt)
    }
    fn follow_rotation(
        &mut self,
        cfg: Tuning<V>,
        position: P,
        body: BodyId,
        rotation: Self::Rotation,
        listener: &mut impl CharacterContactListener<V, P>,
    ) -> Result;
    fn body_type(&self, body: BodyId) -> Option<BodyType>;
    fn is_body_awake(&self, body: BodyId) -> Option<bool>;
    fn inverse_mass(&mut self, body: BodyId, point: P, direction: V) -> Option<f32>;
    fn impact_target_velocity(&self, contact: CharacterContact<V, P>) -> V {
        self.vel_view().contact_velocity(contact).unwrap_or(V::ZERO)
    }
    /// Canonical grouping key for merging multiple collider hits on one push target
    /// (rigid body or multi-shape articulation link) before selecting its strongest reaction.
    fn push_group_key(&self, body: BodyId) -> (u8, u64, u32) {
        (0, body.raw(), 0)
    }
    fn step_motion_from_velocities(
        origin: P,
        linear: V,
        _angular: V::Angular,
        dt: f32,
    ) -> StepMotion<V, P, Self::Rotation> {
        StepMotion::new(
            origin,
            origin.shifted(linear * dt),
            Self::Rotation::IDENTITY,
            Self::Rotation::IDENTITY,
        )
    }
    fn directional_extent(&self, _direction: V) -> f32 {
        self.shape_radius()
    }
    fn shape_horiz_extent(&self, _up: V) -> f32 {
        self.shape_radius()
    }
    /// Sweeps a small `0.01 m` probe sphere/circle from `origin` along `delta` (upward or downward).
    fn probe_sphere(&mut self, _origin: P, _delta: V) -> Result<Option<Hit<V, P>>> {
        Ok(None)
    }
    fn track_passages(&mut self, _position: P, _travel: Option<(P, f32)>) -> Result {
        Ok(())
    }
    fn grazes_support(
        &self,
        _hit: Hit<V, P>,
        _support: CharacterContact<V, P>,
        _displacement: V,
    ) -> bool {
        false
    }
}

#[derive(Clone, Copy)]
struct Impact<V, P> {
    hit: Hit<V, P>,
    velocity: V,
    order: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct Push<V, P> {
    pub(crate) body: BodyId,
    pub(crate) point: P,
    pub(crate) impulse: V,
}

pub(crate) struct Scratch<V: Vector, P> {
    crushed: bool,
    hits: Vec<Hit<V, P>>,
    pub(crate) reduced: Vec<Hit<V, P>>,
    carrier_hits: Vec<Hit<V, P>>,
    dynamic_hits: Vec<Hit<V, P>>,
    edge_overrides: Vec<Option<(V, V)>>,
    knocked_bodies: Vec<BodyId>,
    ignored_contacts: Vec<ContactKey>,
    constraints: Constraints<V>,
    steep_constraints: Vec<Steep<V>>,
    uphill: Constraints<V>,
    vgroove_constraints: Constraints<V>,
    impacts: Vec<Impact<V, P>>,
    push_candidates: Vec<(f32, Push<V, P>)>,
    temp_active: ActiveContacts<V, P>,
    pub(crate) pushes: Vec<Push<V, P>>,
}

impl<V: Vector, P> Scratch<V, P> {
    // Contact refreshes, shape swaps and motion solves share one buffer and never nest.
    // A failed solve or follow-up query leaves the published contacts intact.
    pub(crate) fn stage_contacts<T>(
        &mut self,
        solve: impl FnOnce(&mut ActiveContacts<V, P>, &mut Self) -> Result<T>,
    ) -> Result<T> {
        let mut pending = core::mem::replace(&mut self.temp_active, ActiveContacts::empty());
        let result = solve(&mut pending, self);
        self.temp_active = pending;
        result
    }

    pub(crate) fn commit_contacts(&mut self, active: &mut ActiveContacts<V, P>) {
        core::mem::swap(active, &mut self.temp_active);
    }
}

impl<V: Vector, P> Default for Scratch<V, P> {
    fn default() -> Self {
        Self {
            crushed: false,
            hits: Vec::new(),
            reduced: Vec::new(),
            carrier_hits: Vec::new(),
            dynamic_hits: Vec::new(),
            edge_overrides: Vec::new(),
            knocked_bodies: Vec::new(),
            ignored_contacts: Vec::new(),
            constraints: Constraints::default(),
            steep_constraints: Vec::new(),
            uphill: Constraints::default(),
            vgroove_constraints: Constraints::default(),
            impacts: Vec::new(),
            push_candidates: Vec::new(),
            temp_active: ActiveContacts::new(),
            pushes: Vec::new(),
        }
    }
}

#[derive(Clone, Copy)]
struct Carrier<V, P, R> {
    surface: Surface,
    motion: StepMotion<V, P, R>,
    phys_velocity: V,
    total_velocity: V,
    follow_rotation: R,
}

#[derive(Clone, Copy)]
struct Travel<V, P, R> {
    wish: V,
    carrier: Option<Carrier<V, P, R>>,
    support: Option<CharacterContact<V, P>>,
    dt: f32,
}
