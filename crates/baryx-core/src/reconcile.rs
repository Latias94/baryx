//! Dimension-independent correction policy and snapshot differences.
use baryx_foundation::error::PhysicsError;
use core::ops::{BitOr, BitOrAssign};

/// Changes to a single generational body handle since a checkpoint.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct BodyChangeFlags(u8);
impl BodyChangeFlags {
    /// Translation or orientation changed.
    pub const POSE: Self = Self(1);
    /// Linear or angular velocity changed.
    pub const VELOCITY: Self = Self(2);
    /// Awake membership changed.
    pub const SLEEP: Self = Self(4);
    /// The handle appeared or disappeared.
    pub const TOPOLOGY: Self = Self(8);
    /// Only the current world contains this generation.
    pub const CREATED: Self = Self(16);
    /// Only the snapshot contains this generation.
    pub const DESTROYED: Self = Self(32);
    /// No observed differences.
    pub const fn empty() -> Self {
        Self(0)
    }
    /// Whether no bits are set.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
    /// Whether all requested bits are set.
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
    /// Raw bit mask.
    pub const fn bits(self) -> u8 {
        self.0
    }
    /// Compare two observations in native world precision. A missing observation
    /// represents an absent generation, including a slot reused by another body.
    pub fn between<P: PartialEq, V: PartialEq>(
        before: Option<(P, V, bool)>,
        after: Option<(P, V, bool)>,
    ) -> Self {
        match (before, after) {
            (None, None) => Self::empty(),
            (None, Some(_)) => Self::TOPOLOGY | Self::CREATED,
            (Some(_), None) => Self::TOPOLOGY | Self::DESTROYED,
            (Some((p, v, a)), Some((q, w, b))) => {
                let mut flags = Self::empty();
                if p != q {
                    flags |= Self::POSE;
                }
                if v != w {
                    flags |= Self::VELOCITY;
                }
                if a != b {
                    flags |= Self::SLEEP;
                }
                flags
            }
        }
    }
}
impl BitOr for BodyChangeFlags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}
impl BitOrAssign for BodyChangeFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// Behavior when an authoritative correction exceeds soft reconciliation thresholds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OverThresholdAction {
    /// Teleport to the authoritative pose and reset stale contacts/support (default).
    #[default]
    Teleport,
    /// Return [`ReconcileOutcome::ExceededThreshold`] without mutating any state so a
    /// rollback host can escalate cleanly to a full-world hard rollback.
    RejectWithoutMutation,
}

/// Inclusive tolerances for applying authoritative state at a tick boundary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReconcilePolicy {
    /// Maximum soft correction distance in metres.
    pub position_snap_threshold: f32,
    /// Maximum shortest rotation angle in radians.
    pub rotation_snap_threshold: f32,
    /// Largest linear (m/s) and angular (rad/s) speed change that may stay parked.
    pub wake_velocity_threshold: f32,
    /// Keep contact impulses on small corrections. False forces teleport semantics.
    pub preserve_warm_start: bool,
    /// Keep sleeping bodies parked for small corrections.
    pub preserve_sleep: bool,
    /// Action taken when the authoritative delta exceeds soft tolerances (default: [`OverThresholdAction::Teleport`]).
    pub on_exceed_threshold: OverThresholdAction,
}
impl Default for ReconcilePolicy {
    fn default() -> Self {
        Self {
            position_snap_threshold: Self::DEFAULT_POSITION_SNAP_THRESHOLD,
            rotation_snap_threshold: Self::DEFAULT_ROTATION_SNAP_THRESHOLD,
            wake_velocity_threshold: Self::DEFAULT_WAKE_VELOCITY_THRESHOLD,
            preserve_warm_start: true,
            preserve_sleep: true,
            on_exceed_threshold: OverThresholdAction::Teleport,
        }
    }
}
impl ReconcilePolicy {
    /// Default position snap distance in metres.
    pub const DEFAULT_POSITION_SNAP_THRESHOLD: f32 = 0.1;
    /// Default rotation snap angle in radians.
    pub const DEFAULT_ROTATION_SNAP_THRESHOLD: f32 = 0.1;
    /// Default wake threshold in m/s or rad/s.
    pub const DEFAULT_WAKE_VELOCITY_THRESHOLD: f32 = 0.01;

    /// Reject non-finite or negative tolerances before any state changes.
    pub fn validate(self) -> Result<(), PhysicsError> {
        for t in [
            self.position_snap_threshold,
            self.rotation_snap_threshold,
            self.wake_velocity_threshold,
        ] {
            if !t.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            if t < 0. {
                return Err(PhysicsError::InvalidParameter);
            }
        }
        Ok(())
    }
    /// Decide whether a validated correction can retain contact history.
    pub fn allows_soft(self, distance_squared: f64, angle: f32) -> bool {
        let d = f64::from(self.position_snap_threshold);
        self.preserve_warm_start
            && distance_squared <= d * d
            && angle <= self.rotation_snap_threshold
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn position_limit_uses_inclusive_f64_squared_boundary() {
        let p = ReconcilePolicy::default();
        let d = f64::from(p.position_snap_threshold);
        assert!(p.allows_soft(d.next_down() * d.next_down(), 0.));
        assert!(p.allows_soft(d * d, 0.));
        assert!(!p.allows_soft(d.next_up() * d.next_up(), 0.));
    }
}

/// How an authoritative update was applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReconcileOutcome {
    /// The effective state already matched.
    Skipped,
    /// Corrected without resetting contact history.
    SoftReconciled,
    /// Reset stale contacts and support after a discontinuity.
    Teleported,
    /// Authoritative delta exceeded soft tolerances while
    /// [`OverThresholdAction::RejectWithoutMutation`] was set; no state was mutated.
    ExceededThreshold,
}

/// Outcome error of a fallible world synchronization transaction.
///
/// Separates recoverable operation errors (where the pre-transaction snapshot was cleanly
/// restored) from fatal rescue failures (where callers must treat the world as poisoned
/// and fail closed).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransactionError<E> {
    /// The transaction closure failed and the world was restored to its pre-transaction state.
    Operation(E),
    /// The transaction closure failed and restoring the pre-transaction snapshot also failed.
    RescueFailed {
        /// Original error returned by the transaction closure.
        cause: E,
        /// Error encountered while restoring the pre-transaction snapshot.
        rescue: PhysicsError,
    },
}

impl<E> TransactionError<E> {
    /// Returns `true` if restoring the pre-transaction snapshot failed and the world must be
    /// treated as poisoned.
    #[inline]
    pub const fn is_rescue_failed(&self) -> bool {
        matches!(self, Self::RescueFailed { .. })
    }

    /// Consumes this error and returns the operation error when snapshot rescue succeeded, or
    /// `None` if rescue also failed.
    #[inline]
    pub fn into_operation(self) -> Option<E> {
        match self {
            Self::Operation(err) => Some(err),
            Self::RescueFailed { .. } => None,
        }
    }

    /// Borrows the original operation error regardless of whether snapshot rescue succeeded.
    #[inline]
    pub const fn operation(&self) -> &E {
        match self {
            Self::Operation(err) | Self::RescueFailed { cause: err, .. } => err,
        }
    }

    /// Collapses this transaction error into `E`, surfacing the rescue error if snapshot
    /// restoration failed.
    #[inline]
    pub fn into_error(self) -> E
    where
        E: From<PhysicsError>,
    {
        match self {
            Self::Operation(err) => err,
            Self::RescueFailed { rescue, .. } => rescue.into(),
        }
    }
}

impl<E: core::fmt::Display> core::fmt::Display for TransactionError<E> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Operation(err) => write!(f, "transaction operation failed: {err}"),
            Self::RescueFailed { cause, rescue } => {
                write!(
                    f,
                    "transaction operation failed ({cause}) and snapshot rescue also failed ({rescue:?})"
                )
            }
        }
    }
}

impl<E: core::fmt::Debug + core::fmt::Display> core::error::Error for TransactionError<E> {}
