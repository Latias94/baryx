//! Progress reporting and cooperative cancellation for offline convex decomposition.

use baryx_foundation::math::clamp_f32;

/// Major pipeline stage reported to a [`VhacdObserver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VhacdStage {
    /// Input validation, canonicalization, and preprocessing.
    Sanitize,
    /// Voxel-grid rasterization and interior classification.
    Voxelize,
    /// Connected-component labeling and spatial pre-clustering.
    LabelIslands,
    /// Recursive concave splitting (voxel plane search or MCTS mesh cutting).
    Split,
    /// Greedy post-split hull merging within the output budget.
    Merge,
    /// Conservative outer hull simplification, optional shrink-wrap, and final assembly.
    Cook,
}

/// Cooperative progress and cancellation hook for long offline decomposition jobs.
pub trait VhacdObserver {
    /// Called monotonically with `fraction` in `[0.0, 1.0]` and the current [`VhacdStage`].
    ///
    /// Return `true` to continue cooking or `false` to cancel cleanly at the next safe boundary.
    fn on_progress(&mut self, fraction: f32, stage: VhacdStage) -> bool;
}

pub(crate) struct NoopObserver;

impl VhacdObserver for NoopObserver {
    #[inline]
    fn on_progress(&mut self, _fraction: f32, _stage: VhacdStage) -> bool {
        true
    }
}

/// Enforces monotonic progress in `[0.0, 1.0]` and latches cancellation.
pub(crate) struct ProgressTracker<'a> {
    observer: &'a mut dyn VhacdObserver,
    last: f32,
    cancelled: bool,
}

impl<'a> ProgressTracker<'a> {
    #[inline]
    pub fn new(observer: &'a mut dyn VhacdObserver) -> Self {
        Self {
            observer,
            last: 0.0,
            cancelled: false,
        }
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled
    }

    /// Re-queries the observer at the current monotonic progress fraction so long inner
    /// loops (such as MCTS lookahead) respond promptly to cooperative cancellation.
    ///
    /// Returns `true` if cancelled, `false` to continue.
    #[inline]
    pub fn check_cancel(&mut self, stage: VhacdStage) -> bool {
        !self.report(self.last, stage)
    }

    /// Reports monotonic progress and returns `true` to continue, `false` if cancelled.
    pub fn report(&mut self, fraction: f32, stage: VhacdStage) -> bool {
        if self.cancelled {
            return false;
        }
        let target = if fraction.is_finite() {
            fraction
        } else {
            self.last
        };
        let monotonic = clamp_f32(target, self.last, 1.0);
        self.last = monotonic;
        if !self.observer.on_progress(monotonic, stage) {
            self.cancelled = true;
            return false;
        }
        true
    }

    /// Reports fractional progress mapped linearly onto `[start, end]`.
    #[inline]
    pub fn report_sub(
        &mut self,
        start: f32,
        end: f32,
        done: usize,
        total: usize,
        stage: VhacdStage,
    ) -> bool {
        let t = if total == 0 {
            1.0
        } else {
            clamp_f32(done as f32 / total as f32, 0.0, 1.0)
        };
        self.report(start + (end - start) * t, stage)
    }
}
