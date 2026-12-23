//! Deterministic post-step event buffers and pure read-only contact filters (ADR-0008).

use alloc::vec::Vec;

use baryx_foundation::error::PhysicsError;
use baryx_foundation::id::{BodyId, ShapeId};
use baryx_foundation::math::canonicalize_zero_f32;

/// Contact lifecycle or impact threshold event kind.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ContactEventKind {
    /// Two shapes began touching on this step.
    Begin,
    /// Two previously touching shapes separated on this step.
    End,
    /// A contact exceeded the hit-event normal impulse or approach-speed threshold.
    Hit {
        /// Total normal impulse applied during this step.
        normal_impulse: f32,
        /// Relative approach speed along the contact normal (`>= 0.0`).
        approach_speed: f32,
    },
}

impl ContactEventKind {
    #[inline(always)]
    const fn sort_rank(self) -> u8 {
        match self {
            Self::Begin => 0,
            Self::Hit { .. } => 1,
            Self::End => 2,
        }
    }
}

/// Deterministic contact event emitted after stepping.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ContactEvent {
    /// Canonical first shape (`shape_a <= shape_b` by `(index, generation)`).
    pub shape_a: ShapeId,
    /// Canonical second shape.
    pub shape_b: ShapeId,
    /// Owner body of `shape_a`.
    pub body_a: BodyId,
    /// Owner body of `shape_b`.
    pub body_b: BodyId,
    /// Lifecycle or hit kind.
    pub kind: ContactEventKind,
}

/// Deterministic sensor enter/exit event emitted after stepping.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SensorEvent {
    /// Sensor shape handle.
    pub sensor_shape: ShapeId,
    /// Visiting non-sensor shape handle.
    pub visitor_shape: ShapeId,
    /// Owner body of `sensor_shape`.
    pub sensor_body: BodyId,
    /// Owner body of `visitor_shape`.
    pub visitor_body: BodyId,
    /// `true` on sensor entry, `false` on sensor exit.
    pub entered: bool,
}

/// Event emitted when the NaN/Inf firewall isolates an invalid body state.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct QuarantineEvent {
    /// Body moved to quarantined state.
    pub body_id: BodyId,
    /// Failure classification.
    pub reason: PhysicsError,
}

/// Reusable post-step deterministic event buffer (zero steady-state heap allocations).
#[derive(Clone, Debug, Default)]
pub struct StepEvents {
    /// Canonically sorted contact events from the most recent step.
    pub contacts: Vec<ContactEvent>,
    /// Canonically sorted sensor overlap events from the most recent step.
    pub sensors: Vec<SensorEvent>,
    /// Canonically sorted quarantine events from the most recent step.
    pub quarantined: Vec<QuarantineEvent>,
}

impl StepEvents {
    /// Clears all event vectors while preserving allocated capacities.
    #[inline]
    pub fn clear_preserving_capacity(&mut self) {
        self.contacts.clear();
        self.sensors.clear();
        self.quarantined.clear();
    }

    /// Sorts every event stream into a total canonical key order independent of worker count.
    pub fn sort_canonical(&mut self) {
        self.contacts.sort_unstable_by_key(|e| {
            let (imp_bits, spd_bits) = match e.kind {
                ContactEventKind::Hit {
                    normal_impulse,
                    approach_speed,
                } => (
                    canonicalize_zero_f32(normal_impulse).to_bits(),
                    canonicalize_zero_f32(approach_speed).to_bits(),
                ),
                _ => (0u32, 0u32),
            };
            (
                e.shape_a.raw(),
                e.shape_b.raw(),
                e.body_a.raw(),
                e.body_b.raw(),
                e.kind.sort_rank(),
                imp_bits,
                spd_bits,
            )
        });
        self.sensors.sort_unstable_by_key(|e| {
            (
                e.sensor_shape.raw(),
                e.visitor_shape.raw(),
                e.sensor_body.raw(),
                e.visitor_body.raw(),
                u8::from(!e.entered),
            )
        });
        self.quarantined
            .sort_unstable_by_key(|e| (e.body_id.raw(), e.reason as u8));
    }
}

/// Stateless pure read-only contact filter invoked safely from parallel narrowphase workers (ADR-0008).
pub trait PureParallelContactFilter: Send + Sync {
    /// Returns `true` if contact generation between `(shape_a, body_a)` and `(shape_b, body_b)`
    /// should proceed.
    fn should_collide(
        &self,
        shape_a: ShapeId,
        body_a: BodyId,
        user_data_a: u64,
        shape_b: ShapeId,
        body_b: BodyId,
        user_data_b: u64,
    ) -> bool;
}

/// Default zero-overhead filter permitting all bitmask-compatible shape pairs.
#[derive(Copy, Clone, Debug, Default)]
pub struct AllowAllContactFilter;

impl PureParallelContactFilter for AllowAllContactFilter {
    #[inline(always)]
    fn should_collide(
        &self,
        _shape_a: ShapeId,
        _body_a: BodyId,
        _user_data_a: u64,
        _shape_b: ShapeId,
        _body_b: BodyId,
        _user_data_b: u64,
    ) -> bool {
        true
    }
}
