//! Deterministic post-step event buffers and pure read-only contact filters (ADR-0008).

pub use crate::filter::{AllFilters, FilterAnd, GroupFilterTable, GroupFilterTag};
use alloc::vec::Vec;

use baryx_foundation::error::PhysicsError;
use baryx_foundation::id::{BodyId, JointId, ShapeId};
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
#[repr(C)]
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

const _: () = {
    use ::core::mem::{align_of, offset_of, size_of};
    assert!(size_of::<SensorEvent>() == 36);
    assert!(align_of::<SensorEvent>() == 4);
    assert!(offset_of!(SensorEvent, sensor_shape) == 0);
    assert!(offset_of!(SensorEvent, visitor_shape) == 8);
    assert!(offset_of!(SensorEvent, sensor_body) == 16);
    assert!(offset_of!(SensorEvent, visitor_body) == 24);
    assert!(offset_of!(SensorEvent, entered) == 32);
};

/// A joint whose peak reaction exceeded a threshold. Endpoint order follows
/// the descriptor. Force and torque peaks may come from different substeps.
#[derive(Copy, Clone, Debug, PartialEq)]
#[repr(C)]
pub struct JointBrokenEvent {
    /// Handle before retirement.
    pub joint_id: JointId,
    /// First endpoint.
    pub body_a: BodyId,
    /// Second endpoint.
    pub body_b: BodyId,
    /// Largest endpoint reaction force in newtons.
    pub force: f32,
    /// Largest endpoint reaction torque in newton metres, excluding lever arms.
    pub torque: f32,
}

const _: () = {
    use ::core::mem::{align_of, offset_of, size_of};
    assert!(size_of::<JointBrokenEvent>() == 32);
    assert!(align_of::<JointBrokenEvent>() == 4);
    assert!(offset_of!(JointBrokenEvent, joint_id) == 0);
    assert!(offset_of!(JointBrokenEvent, body_a) == 8);
    assert!(offset_of!(JointBrokenEvent, body_b) == 16);
    assert!(offset_of!(JointBrokenEvent, force) == 24);
    assert!(offset_of!(JointBrokenEvent, torque) == 28);
};

/// Event emitted when the NaN/Inf firewall isolates an invalid body state.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct QuarantineEvent {
    /// Body moved to quarantined state.
    pub body_id: BodyId,
    /// Failure classification.
    pub reason: PhysicsError,
}

/// Inter-step closing lifecycle events (`ContactEventKind::End` and `SensorEvent { entered: false }`).
///
/// Private fields guarantee by construction that only closing transitions can be queued. Merging
/// into [`StepEvents`] happens exclusively through [`StepEvents::finalize_with_pending`], which
/// cancels same-generation `End + Begin` (`Exit + Enter`) pairs in-place with zero heap allocations.
#[derive(Clone, Debug, Default)]
pub struct PendingEndEvents {
    contacts: Vec<ContactEvent>,
    sensors: Vec<SensorEvent>,
    sorted_runs: bool,
}

// Merge the equal-sized runs joined by each binary carry. Copy just the
// left run into the vector's spare capacity and merge forward in place.
// Each event moves at most once per level across a batch of appends.
fn merge_tail<T: Copy, K: Ord>(events: &mut Vec<T>, key: impl Fn(&T) -> K) {
    let n = events.len();
    for level in 0..n.trailing_zeros() {
        let half = 1usize << level;
        let mid = n - half;
        if key(&events[mid - 1]) <= key(&events[mid]) {
            continue;
        }
        let start = mid - half;
        // After donating a two-generation buffer, the replacement may only
        // fit one generation. Sort the joined run in place in that case.
        if events.capacity() - n < half {
            events[start..].sort_unstable_by_key(&key);
            continue;
        }
        events.extend_from_within(start..mid);
        let (mut left, mut right) = (n, mid);
        for dst in start..n {
            if left == events.len() {
                break;
            }
            let src = if right == n || key(&events[left]) <= key(&events[right]) {
                left += 1;
                left - 1
            } else {
                right += 1;
                right - 1
            };
            events[dst] = events[src];
        }
        events.truncate(n);
    }
}

impl PendingEndEvents {
    /// Maintain sorted runs for allocation-free canonical reads between appends.
    /// Each set bit of the stream length gives one run length, largest first.
    /// Keys are pairs of raw shape handles. The default queue keeps insertion order.
    pub fn with_sorted_runs() -> Self {
        Self {
            sorted_runs: true,
            ..Self::default()
        }
    }

    /// Queues a contact-end transition for `(shape_a, shape_b)`.
    #[inline]
    pub fn push_contact_end(
        &mut self,
        shape_a: ShapeId,
        shape_b: ShapeId,
        body_a: BodyId,
        body_b: BodyId,
    ) {
        self.contacts.push(ContactEvent {
            shape_a,
            shape_b,
            body_a,
            body_b,
            kind: ContactEventKind::End,
        });
        if self.sorted_runs {
            merge_tail(&mut self.contacts, |e| (e.shape_a.raw(), e.shape_b.raw()));
        }
    }

    /// Queues a sensor-exit transition for `(sensor_shape, visitor_shape)`.
    #[inline]
    pub fn push_sensor_exit(
        &mut self,
        sensor_shape: ShapeId,
        visitor_shape: ShapeId,
        sensor_body: BodyId,
        visitor_body: BodyId,
    ) {
        self.sensors.push(SensorEvent {
            sensor_shape,
            visitor_shape,
            sensor_body,
            visitor_body,
            entered: false,
        });
        if self.sorted_runs {
            merge_tail(&mut self.sensors, |e| {
                (e.sensor_shape.raw(), e.visitor_shape.raw())
            });
        }
    }

    /// Read-only view of pending contact ends (for deterministic hashing and diagnostics).
    #[inline]
    pub fn contacts(&self) -> &[ContactEvent] {
        &self.contacts
    }

    /// Read-only view of pending sensor exits (for deterministic hashing and diagnostics).
    #[inline]
    pub fn sensors(&self) -> &[SensorEvent] {
        &self.sensors
    }

    /// Copies contents from `src` reusing existing allocations.
    #[inline]
    pub fn copy_from(&mut self, src: &Self) {
        self.sorted_runs = src.sorted_runs;
        self.contacts.clone_from(&src.contacts);
        self.sensors.clone_from(&src.sensors);
    }

    /// Clears queued closing events while preserving allocated capacities.
    #[inline]
    pub fn clear_preserving_capacity(&mut self) {
        self.contacts.clear();
        self.sensors.clear();
    }

    /// Pre-allocates capacity for up to `pairs` contact ends and sensor exits.
    #[inline]
    pub fn try_reserve(&mut self, pairs: usize) -> Result<(), PhysicsError> {
        // A world may reserve only one generation in the output vectors.
        // Donate the larger queue buffer on the first mixed step.
        let pairs = pairs.checked_mul(2).ok_or(PhysicsError::CapacityExceeded)?;
        self.contacts
            .try_reserve(pairs.saturating_sub(self.contacts.len()))
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        self.sensors
            .try_reserve(pairs.saturating_sub(self.sensors.len()))
            .map_err(|_| PhysicsError::CapacityExceeded)
    }

    /// Sorts and deduplicates queued closing events canonically.
    pub fn sort_canonical(&mut self) {
        self.contacts.sort_unstable_by_key(|e| {
            (
                e.shape_a.raw(),
                e.shape_b.raw(),
                e.body_a.raw(),
                e.body_b.raw(),
            )
        });
        self.contacts
            .dedup_by_key(|e| (e.shape_a.raw(), e.shape_b.raw()));
        self.sensors.sort_unstable_by_key(|e| {
            (
                e.sensor_shape.raw(),
                e.visitor_shape.raw(),
                e.sensor_body.raw(),
                e.visitor_body.raw(),
            )
        });
        self.sensors
            .dedup_by_key(|e| (e.sensor_shape.raw(), e.visitor_shape.raw()));
    }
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
    /// Broken joints in ascending handle order.
    pub broken_joints: Vec<JointBrokenEvent>,
}

// Canonical sorting follows the merge, so either buffer can hold the result.
fn merge_closing<T: Copy>(current: &mut Vec<T>, pending: &mut Vec<T>, kept: usize) {
    pending.truncate(kept);
    let total = current.len() + kept;
    if total > current.capacity() && total <= pending.capacity() {
        core::mem::swap(current, pending);
    }
    current.append(pending);
}

impl StepEvents {
    /// Reserves simultaneous openings and closings for two generations of up to
    /// `pairs` contact and sensor pairs each.
    pub fn reserve_capacity(&mut self, pairs: usize) -> Result<(), PhysicsError> {
        let peak = pairs.checked_mul(2).ok_or(PhysicsError::CapacityExceeded)?;
        self.contacts
            .try_reserve(peak.saturating_sub(self.contacts.len()))
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        self.sensors
            .try_reserve(peak.saturating_sub(self.sensors.len()))
            .map_err(|_| PhysicsError::CapacityExceeded)
    }

    /// Clears all event vectors while preserving allocated capacities.
    #[inline]
    pub fn clear_preserving_capacity(&mut self) {
        self.contacts.clear();
        self.sensors.clear();
        self.quarantined.clear();
        self.broken_joints.clear();
    }

    /// Merges inter-step [`PendingEndEvents`] into this step's event stream, cancelling
    /// same-generation `End + Begin` (both inter-step pending and intra-step narrowphase/CCD)
    /// and asymmetric sensor `Exit + Enter` pairs in-place with zero allocations, draining
    /// `pending`, and sorting all streams canonically.
    pub fn finalize_with_pending(&mut self, pending: &mut PendingEndEvents) {
        self.sort_canonical();
        let has_pending = !pending.contacts.is_empty() || !pending.sensors.is_empty();
        if has_pending {
            pending.sort_canonical();
        }
        let mut need_resort = false;

        // Cancel same-generation (End, Begin) pairs in-place across pending + intra-step;
        // preserve all Hit events and cross-generation transitions.
        if !pending.contacts.is_empty() || self.contacts.len() > 1 {
            let mut p_read = 0usize;
            let mut p_write = 0usize;
            let mut c_write = 0usize;
            let p_len = pending.contacts.len();
            let c_len = self.contacts.len();
            let mut c_read = 0usize;

            while c_read < c_len {
                let ev_key = (
                    self.contacts[c_read].shape_a.raw(),
                    self.contacts[c_read].shape_b.raw(),
                );
                while p_read < p_len {
                    let pe = pending.contacts[p_read];
                    let p_key = (pe.shape_a.raw(), pe.shape_b.raw());
                    if p_key < ev_key {
                        pending.contacts[p_write] = pe;
                        p_write += 1;
                        p_read += 1;
                    } else {
                        break;
                    }
                }
                let group_start = c_read;
                let mut begins = 0usize;
                let mut ends = 0usize;
                while c_read < c_len
                    && (
                        self.contacts[c_read].shape_a.raw(),
                        self.contacts[c_read].shape_b.raw(),
                    ) == ev_key
                {
                    match self.contacts[c_read].kind {
                        ContactEventKind::Begin => begins += 1,
                        ContactEventKind::End => ends += 1,
                        ContactEventKind::Hit { .. } => {}
                    }
                    c_read += 1;
                }
                let pending_match = if p_read < p_len
                    && (
                        pending.contacts[p_read].shape_a.raw(),
                        pending.contacts[p_read].shape_b.raw(),
                    ) == ev_key
                {
                    let pe = pending.contacts[p_read];
                    p_read += 1;
                    Some(pe)
                } else {
                    None
                };
                let total_ends = ends + usize::from(pending_match.is_some());
                let cancel = begins.min(total_ends);
                let mut keep_begins = begins - cancel;
                let mut keep_ends = total_ends - cancel;
                for idx in group_start..c_read {
                    let ev = self.contacts[idx];
                    let keep = match ev.kind {
                        ContactEventKind::Begin => {
                            if keep_begins > 0 {
                                keep_begins -= 1;
                                true
                            } else {
                                false
                            }
                        }
                        ContactEventKind::Hit { .. } => true,
                        ContactEventKind::End => {
                            if keep_ends > 0 {
                                keep_ends -= 1;
                                true
                            } else {
                                false
                            }
                        }
                    };
                    if keep {
                        self.contacts[c_write] = ev;
                        c_write += 1;
                    }
                }
                if keep_ends > 0
                    && let Some(pe) = pending_match
                {
                    pending.contacts[p_write] = pe;
                    p_write += 1;
                }
            }
            while p_read < p_len {
                pending.contacts[p_write] = pending.contacts[p_read];
                p_write += 1;
                p_read += 1;
            }
            self.contacts.truncate(c_write);
            if p_write > 0 {
                merge_closing(&mut self.contacts, &mut pending.contacts, p_write);
                need_resort = true;
            }
            pending.contacts.clear();
        }

        // Cancel same-generation (pending sensor Exit, step sensor Enter) pairs in-place,
        // preserving legitimate 1:1 swept tunnel-through `[Enter, Exit]` pairs while collapsing
        // asymmetric intra-step overlaps (e.g. `[Exit, Enter, Exit] -> [Exit]`).
        if !pending.sensors.is_empty() || self.sensors.len() > 1 {
            let mut p_read = 0usize;
            let mut p_write = 0usize;
            let mut s_write = 0usize;
            let p_len = pending.sensors.len();
            let s_len = self.sensors.len();
            let mut s_read = 0usize;

            while s_read < s_len {
                let ev_key = (
                    self.sensors[s_read].sensor_shape.raw(),
                    self.sensors[s_read].visitor_shape.raw(),
                );
                while p_read < p_len {
                    let pe = pending.sensors[p_read];
                    let p_key = (pe.sensor_shape.raw(), pe.visitor_shape.raw());
                    if p_key < ev_key {
                        pending.sensors[p_write] = pe;
                        p_write += 1;
                        p_read += 1;
                    } else {
                        break;
                    }
                }
                let group_start = s_read;
                let mut enters = 0usize;
                let mut exits = 0usize;
                while s_read < s_len
                    && (
                        self.sensors[s_read].sensor_shape.raw(),
                        self.sensors[s_read].visitor_shape.raw(),
                    ) == ev_key
                {
                    if self.sensors[s_read].entered {
                        enters += 1;
                    } else {
                        exits += 1;
                    }
                    s_read += 1;
                }
                let pending_match = if p_read < p_len
                    && (
                        pending.sensors[p_read].sensor_shape.raw(),
                        pending.sensors[p_read].visitor_shape.raw(),
                    ) == ev_key
                {
                    let pe = pending.sensors[p_read];
                    p_read += 1;
                    Some(pe)
                } else {
                    None
                };
                let p_cancel = usize::from(pending_match.is_some()).min(enters);
                let mut keep_enters = enters - p_cancel;
                let mut keep_exits = exits;
                let keep_pending_exit = pending_match.is_some() && p_cancel == 0;
                if keep_enters > 0 && keep_exits > 0 && keep_enters != keep_exits {
                    let intra_cancel = keep_enters.min(keep_exits);
                    keep_enters -= intra_cancel;
                    keep_exits -= intra_cancel;
                }
                for idx in group_start..s_read {
                    let ev = self.sensors[idx];
                    let keep = if ev.entered {
                        if keep_enters > 0 {
                            keep_enters -= 1;
                            true
                        } else {
                            false
                        }
                    } else if keep_exits > 0 {
                        keep_exits -= 1;
                        true
                    } else {
                        false
                    };
                    if keep {
                        self.sensors[s_write] = ev;
                        s_write += 1;
                    }
                }
                if keep_pending_exit && let Some(pe) = pending_match {
                    pending.sensors[p_write] = pe;
                    p_write += 1;
                }
            }
            while p_read < p_len {
                pending.sensors[p_write] = pending.sensors[p_read];
                p_write += 1;
                p_read += 1;
            }
            self.sensors.truncate(s_write);
            if p_write > 0 {
                merge_closing(&mut self.sensors, &mut pending.sensors, p_write);
                need_resort = true;
            }
            pending.sensors.clear();
        }

        if need_resort {
            self.sort_canonical();
        }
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
        self.broken_joints.sort_unstable_by_key(|e| e.joint_id);
        self.quarantined
            .sort_unstable_by_key(|e| (e.body_id.raw(), e.reason.category_code()));
    }
}

/// Stateless pure read-only contact filter invoked safely from parallel narrowphase workers (ADR-0008).
pub trait PureParallelContactFilter: Send + Sync {
    /// Returns `true` if contact generation between `(shape_a, body_a)` and `(shape_b, body_b)`
    /// should proceed. Both engines pass each shape's `user_data` in the corresponding
    /// `user_data_a` or `user_data_b` argument. Body handles identify their owners.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_generations_reuse_reserved_event_buffers() {
        const N: usize = 32;
        for (reserve_output, mut pending) in [
            (false, PendingEndEvents::default()),
            (false, PendingEndEvents::with_sorted_runs()),
            (true, PendingEndEvents::with_sorted_runs()),
        ] {
            let mut events = StepEvents::default();
            pending.try_reserve(N).unwrap();
            if reserve_output {
                events.reserve_capacity(N).unwrap();
                assert!(events.contacts.capacity() >= 2 * N);
                assert!(events.sensors.capacity() >= 2 * N);
            } else {
                events.contacts.reserve(N);
                events.sensors.reserve(N);
            }
            let capacities = |e: &StepEvents, p: &PendingEndEvents| {
                (
                    e.contacts.capacity() + p.contacts.capacity(),
                    e.sensors.capacity() + p.sensors.capacity(),
                )
            };
            let before = capacities(&events, &pending);
            for generation in 1..=3 {
                events.clear_preserving_capacity();
                for i in (1..=N as u32).rev() {
                    let a = ShapeId::from_raw(0, 1);
                    let b = ShapeId::from_raw(i, generation);
                    let next = ShapeId::from_raw(i, generation + 1);
                    let body_a = BodyId::from_raw(0, 1);
                    let body_b = BodyId::from_raw(i, 1);
                    pending.push_contact_end(a, b, body_a, body_b);
                    pending.push_sensor_exit(a, b, body_a, body_b);
                    events.contacts.push(ContactEvent {
                        shape_a: a,
                        shape_b: next,
                        body_a,
                        body_b,
                        kind: ContactEventKind::Begin,
                    });
                    events.sensors.push(SensorEvent {
                        sensor_shape: a,
                        visitor_shape: next,
                        sensor_body: body_a,
                        visitor_body: body_b,
                        entered: true,
                    });
                }
                events.finalize_with_pending(&mut pending);
                assert_eq!(events.contacts.len(), 2 * N);
                assert_eq!(events.sensors.len(), 2 * N);
                assert_eq!(capacities(&events, &pending), before);
            }
        }
    }

    #[test]
    fn finalize_with_pending_cancels_same_gen_and_preserves_hits_and_cross_gen() {
        let s0 = ShapeId::from_raw(0, 1);
        let s1_g1 = ShapeId::from_raw(1, 1);
        let s1_g2 = ShapeId::from_raw(1, 2);
        let s2 = ShapeId::from_raw(2, 1);
        let b0 = BodyId::from_raw(0, 1);
        let b1_g1 = BodyId::from_raw(1, 1);
        let b1_g2 = BodyId::from_raw(1, 2);
        let b2 = BodyId::from_raw(2, 1);

        let mut pending = PendingEndEvents::default();
        // Same-generation contact that will re-begin this step (plus duplicate queue).
        pending.push_contact_end(s0, s2, b0, b2);
        pending.push_contact_end(s0, s2, b0, b2);
        // Destroyed old generation that must NOT cancel gen=2 Begin.
        pending.push_contact_end(s0, s1_g1, b0, b1_g1);
        // Same-generation sensor exit that will re-enter this step.
        pending.push_sensor_exit(s0, s2, b0, b2);
        // Sensor exit that stays exited.
        pending.push_sensor_exit(s0, s1_g1, b0, b1_g1);

        let mut events = StepEvents::default();
        events.contacts.push(ContactEvent {
            shape_a: s0,
            shape_b: s2,
            body_a: b0,
            body_b: b2,
            kind: ContactEventKind::Begin,
        });
        events.contacts.push(ContactEvent {
            shape_a: s0,
            shape_b: s2,
            body_a: b0,
            body_b: b2,
            kind: ContactEventKind::Hit {
                normal_impulse: 3.0,
                approach_speed: 2.0,
            },
        });
        events.contacts.push(ContactEvent {
            shape_a: s0,
            shape_b: s1_g2,
            body_a: b0,
            body_b: b1_g2,
            kind: ContactEventKind::Begin,
        });
        events.sensors.push(SensorEvent {
            sensor_shape: s0,
            visitor_shape: s2,
            sensor_body: b0,
            visitor_body: b2,
            entered: true,
        });

        events.finalize_with_pending(&mut pending);

        assert!(pending.contacts().is_empty());
        assert!(pending.sensors().is_empty());

        // (s0, s2) Begin+End cancelled; Hit preserved; (s0, s1_g1) End & (s0, s1_g2) Begin preserved.
        assert_eq!(events.contacts.len(), 3);
        assert!(
            events
                .contacts
                .iter()
                .any(|e| { e.shape_b == s1_g1 && matches!(e.kind, ContactEventKind::End) })
        );
        assert!(
            events
                .contacts
                .iter()
                .any(|e| { e.shape_b == s1_g2 && matches!(e.kind, ContactEventKind::Begin) })
        );
        assert!(
            events
                .contacts
                .iter()
                .any(|e| { e.shape_b == s2 && matches!(e.kind, ContactEventKind::Hit { .. }) })
        );
        assert!(!events.contacts.iter().any(|e| {
            e.shape_b == s2 && matches!(e.kind, ContactEventKind::Begin | ContactEventKind::End)
        }));

        // Sensor (s0, s2) Enter+Exit cancelled; (s0, s1_g1) Exit preserved.
        assert_eq!(events.sensors.len(), 1);
        assert_eq!(events.sensors[0].visitor_shape, s1_g1);
        assert!(!events.sensors[0].entered);
    }

    #[test]
    fn finalize_cancels_intra_step_end_begin_and_preserves_hits_and_sensor_passes() {
        let s0 = ShapeId::from_raw(0, 1);
        let s1 = ShapeId::from_raw(1, 1);
        let s2 = ShapeId::from_raw(2, 1);
        let s3 = ShapeId::from_raw(3, 1);
        let b0 = BodyId::from_raw(0, 1);
        let b1 = BodyId::from_raw(1, 1);
        let b2 = BodyId::from_raw(2, 1);
        let b3 = BodyId::from_raw(3, 1);

        // Case 1: pending is empty, intra-step narrowphase End + CCD Begin (+ Hit) for (s0, s1).
        let mut pending = PendingEndEvents::default();
        let mut events = StepEvents::default();
        events.contacts.push(ContactEvent {
            shape_a: s0,
            shape_b: s1,
            body_a: b0,
            body_b: b1,
            kind: ContactEventKind::End,
        });
        events.contacts.push(ContactEvent {
            shape_a: s0,
            shape_b: s1,
            body_a: b0,
            body_b: b1,
            kind: ContactEventKind::Begin,
        });
        events.contacts.push(ContactEvent {
            shape_a: s0,
            shape_b: s1,
            body_a: b0,
            body_b: b1,
            kind: ContactEventKind::Hit {
                normal_impulse: 4.5,
                approach_speed: 3.0,
            },
        });
        // Sensor pure swept tunnel-through (s0, s2): [Enter, Exit] must stay intact.
        events.sensors.push(SensorEvent {
            sensor_shape: s0,
            visitor_shape: s2,
            sensor_body: b0,
            visitor_body: b2,
            entered: true,
        });
        events.sensors.push(SensorEvent {
            sensor_shape: s0,
            visitor_shape: s2,
            sensor_body: b0,
            visitor_body: b2,
            entered: false,
        });
        // Sensor asymmetric overlap (s0, s3): narrowphase Exit + swept [Enter, Exit] => single Exit.
        events.sensors.push(SensorEvent {
            sensor_shape: s0,
            visitor_shape: s3,
            sensor_body: b0,
            visitor_body: b3,
            entered: false,
        });
        events.sensors.push(SensorEvent {
            sensor_shape: s0,
            visitor_shape: s3,
            sensor_body: b0,
            visitor_body: b3,
            entered: true,
        });
        events.sensors.push(SensorEvent {
            sensor_shape: s0,
            visitor_shape: s3,
            sensor_body: b0,
            visitor_body: b3,
            entered: false,
        });

        events.finalize_with_pending(&mut pending);

        assert_eq!(events.contacts.len(), 1);
        assert!(matches!(
            events.contacts[0].kind,
            ContactEventKind::Hit { .. }
        ));
        // (s0, s2) keeps [Enter, Exit]; (s0, s3) collapses to [Exit].
        assert_eq!(events.sensors.len(), 3);
        assert!(events.sensors[0].visitor_shape == s2 && events.sensors[0].entered);
        assert!(events.sensors[1].visitor_shape == s2 && !events.sensors[1].entered);
        assert!(events.sensors[2].visitor_shape == s3 && !events.sensors[2].entered);

        // Case 2: intra-step [End, Begin] + pending End (quarantine) => net single End.
        events.clear_preserving_capacity();
        pending.push_contact_end(s0, s1, b0, b1);
        events.contacts.push(ContactEvent {
            shape_a: s0,
            shape_b: s1,
            body_a: b0,
            body_b: b1,
            kind: ContactEventKind::End,
        });
        events.contacts.push(ContactEvent {
            shape_a: s0,
            shape_b: s1,
            body_a: b0,
            body_b: b1,
            kind: ContactEventKind::Begin,
        });
        events.finalize_with_pending(&mut pending);
        assert_eq!(events.contacts.len(), 1);
        assert_eq!(events.contacts[0].kind, ContactEventKind::End);
    }
}
