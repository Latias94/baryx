//! Facade integration and regression tests.

#![forbid(unsafe_code)]

mod delta_and_live;
#[cfg(all(feature = "2d", feature = "3d", feature = "std"))]
mod flat_format_sync_and_replay;
#[cfg(all(
    feature = "std",
    feature = "2d",
    feature = "3d",
    feature = "character",
    feature = "vehicle",
    feature = "ragdoll",
    feature = "softbody",
    feature = "vhacd",
    feature = "articulation"
))]
mod real_world_issues;
mod recording_diff;
