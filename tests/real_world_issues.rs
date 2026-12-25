//! Studio-reported real-world physics issue regression suite (single linked binary).
//!
//! Translates curated production bugs harvested from Box2D v3, Rapier (2D & 3D), JoltPhysics,
//! Box3D, and Baryx cross-engine audits into permanent quantitative oracles:
//! - `d2_issues`: 16 landed 2D studio regressions (rolling sink, joint-before-contact solve order,
//!   empty/sensor-only gravity, sensor mass preservation, teleport+sleep contact retirement,
//!   degenerate chain ghost caps, aligned-box 2-point stability, `f64` slender polygon inertia,
//!   flat box sweep normals, shallow-angle capsules, slack `Distance` symmetry, ghost-free chains,
//!   sensor Begin/End bookending, kinematic crushers, `CharacterVirtual2d`, disabled-body BVH).
//! - `d3_issues`: 27 landed 3D studio regressions (rolling sphere/capsule zero-sink, tiny `SymMat3`
//!   PD & rotation, 200 m needle triangle vs Cylinder/TaperedCapsule, `ShapeCast` initial overlap &
//!   degenerate tris, capsule inertia formula, joint CoM shift & wide SIMD offset-CoM, `HalfSpace`
//!   CCD, deterministic CCD tie-break, watertight `f64` heightfield raycasts, micro-rotation,
//!   `project_point` radius bound, 128-body kinematic joint fan, native `SwingTwist` cone & `±π`
//!   wrap, `ArticulationTree` 2-slider release + sleeping stack hit + 100 km recenter, `SoftBody`
//!   split-impulse + 50 m inverted tet + LRA/backstop, `CharacterVirtual3d`, `VHACD`, `density == 0`
//!   dynamic sensor attachment, `HalfSpace` sensor on sleeping dynamic body, thin-wall speculative
//!   occlusion, in-place `set_shape_material` zero-flicker conveyor/friction edits, runtime
//!   `set_joint_collide_connected` toggle & replay, 4-substep seabed buoyancy zero-hover sleep,
//!   mirrored `ConvexHull3d` `BARYXWLD` round-trip, fast kinematic concave `TriMesh`/`HeightField`
//!   CCD, dynamic ferry `VehicleController3d` coupling/sleep/removal, and native `SwingTwist`
//!   stabilized `RagdollPool3d` drive/park/replay).
//! - `immune_lockins`: 8 standalone lock-in tests guarding invariants across 2D & 3D.
//!
//! Pending `baryx-2d` API parity follow-up (Wave R2.2 landed these mutators on `World3d` only):
//! - LC-04 (2D): `World2d::set_shape_material` in-place friction/conveyor edit with zero `End`/`Begin` flicker (`Box2D #872`)
//! - LC-06 (2D): `World2d::set_joint_collide_connected` runtime toggle (`Box2D #1046`, `Rapier #866`)

#![cfg(all(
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
#![forbid(unsafe_code)]

#[path = "real_world_issues/d2_issues.rs"]
mod d2_issues;
#[path = "real_world_issues/d3_issues.rs"]
mod d3_issues;
#[path = "real_world_issues/immune_lockins.rs"]
mod immune_lockins;

pub(crate) const DT: f32 = 1.0 / 60.0;
pub(crate) const GRAVITY_2D: baryx::math::Vec2 = baryx::math::Vec2::new(0.0, -9.81);
pub(crate) const GRAVITY_3D: baryx::math::Vec3 = baryx::math::Vec3::new(0.0, -9.81, 0.0);
