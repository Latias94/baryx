//! Cross-extension robustness torture and stateful fuzzing suite (single binary).
//!
//! Exercises every interaction seam across Baryx's 13 crates:
//! - `cross_extension_sandbox`: Combined-arms 3D and `f64-world` 50 km scenes with every terrain
//!   type, buoyancy, VHACD mutable compounds, wheeled/motorcycle/tracked vehicles, virtual
//!   characters, impulse and articulated ragdolls, XPBD cloth and tetrahedral soft bodies,
//!   breakable and mechanical joints, rollback rings, origin shifts, SIMD/worker parity,
//!   reconcile, and `BARYXWLD` mid-chaos forking.
//! - `destruction_and_lifecycle`: Rug-pull destruction, disabling, shape replacement, compound
//!   child removal, voxel excavation, rollback resurrection, and 2D/2D-f64 one-way chain drop
//!   and fork replay.
//! - `hostile_chaos`: Atomic rejection of NaN/Inf/out-of-range inputs across every extension,
//!   degenerate VHACD inputs, subnormal sweeps, hypersonic CCD impacts, 1000:1 mass ratios, and
//!   extreme scale disparity.
//! - `stateful_extension_fuzz`: Deterministic SplitMix64 interleaved cross-extension & soft-body
//!   sequence fuzzer with strict Contact/Sensor pairing, rollback replay parity, `BARYXWLD`
//!   checkpoints, and clean teardown.

#![cfg(all(
    feature = "std",
    feature = "3d",
    feature = "character",
    feature = "vehicle",
    feature = "ragdoll",
    feature = "softbody",
    feature = "vhacd"
))]
#![forbid(unsafe_code)]

mod cross_extension_sandbox;
mod destruction_and_lifecycle;
mod helpers;
mod hostile_chaos;
mod stateful_extension_fuzz;

pub(crate) const DT: f32 = 1.0 / 60.0;
pub(crate) const GRAVITY_3D: baryx::math::Vec3 = baryx::math::Vec3::new(0.0, -9.81, 0.0);
#[cfg(feature = "2d")]
pub(crate) const GRAVITY_2D: baryx::math::Vec2 = baryx::math::Vec2::new(0.0, -9.81);
