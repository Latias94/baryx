mod constraints;
mod contacts;
mod dynamics;
mod ground;
mod probes;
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

pub(crate) use self::contacts::{evaluate_sweep_hit, refresh_contacts, refresh_velocity};
pub(crate) use self::ground::{install_ground, stick_to_floor};
pub(crate) use self::probes::{
    can_reach_offset, can_reach_shape_switch, generate_clearance_offsets, probe_ledge, swap_shape,
};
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

impl<V: Vector, P: Copy> Hit<V, P> {
    pub(crate) fn normal(self) -> V {
        if self.contact.normal.dot(self.contact.surface_normal) >= 0.99999 {
            self.contact.surface_normal
        } else {
            self.contact.normal
        }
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
    fn predicted_contact_velocity(
        &self,
        contact: CharacterContact<V, P>,
        dt: f32,
    ) -> Result<Option<V>>;
    fn contact_velocity(&self, contact: CharacterContact<V, P>) -> Option<V>;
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
}

pub(crate) trait Scene<V: Vector, P: Position<V>>: SceneVelocity<V, P> {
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
    ) -> Result<Option<StepMotion<V, P, Self::Rotation>>>;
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
    fn inverse_mass(&self, body: BodyId, point: P, direction: V) -> Option<f32>;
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

// Computing the response of an articulated link requires mutable ABA scratch.
// Preserve the listener-approved approach speed until the host releases its view.
#[cfg(feature = "3d")]
#[derive(Clone, Copy)]
pub(crate) struct DeferredPush<V, P> {
    pub(crate) body: BodyId,
    pub(crate) point: P,
    pub(crate) normal: V,
    pub(crate) speed: f32,
    pub(crate) order: usize,
    pub(crate) down: V,
}

pub(crate) struct Scratch<V: Vector, P> {
    #[cfg(feature = "3d")]
    pub(crate) deferred: Vec<DeferredPush<V, P>>,
    #[cfg(feature = "3d")]
    pub(crate) remaining_budget: f32,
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
    // Shape swaps and motion solves share one staging buffer and never nest.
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

    // A single moving link can contribute both a predictive and a blocking
    // impact per pass as its speed changes across frames.
    #[cfg(feature = "3d")]
    pub(crate) fn reserve_impacts(&mut self, sweeps: u32) {
        self.impacts.clear();
        self.impacts.reserve(2 * sweeps as usize);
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
            #[cfg(feature = "3d")]
            deferred: Vec::new(),
            #[cfg(feature = "3d")]
            remaining_budget: 0.,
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
