# baryx-ragdoll

Deterministic 3D pooled and reduced-coordinate ragdolls with dual-space `PhysicsControl`,
hit-reaction blending, partial limb simulation, limb detachment, and closed-loop
attachments for `baryx-3d`. Both backends support `#![no_std]` with `alloc` and
`#![forbid(unsafe_code)]`.

## Quick start

```rust
use baryx_3d::{BodyPose3d, PhysicsError, Quat, Vec3, World3d};
use baryx_ragdoll::{
    PhysicsControlSettings3d, RagdollAsset3d, RagdollMode, RagdollPool3d, WorldSpaceControl3d,
};

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();
    let asset = RagdollAsset3d::humanoid_preset()?
        .stabilized(Default::default())?
        .calculate_constraint_priorities(1)?
        .disable_parent_child_collisions_with_separation(None, 0.01)?;
    let origin = BodyPose3d::new(Vec3::Y * 2.0, Quat::IDENTITY);
    let mut animation = vec![origin; asset.bones().len()];
    asset.write_bind_poses(origin, &mut animation)?;

    let mut pool = RagdollPool3d::new(&mut world, asset, 2, origin)?;
    let mode = RagdollMode::ActiveDrive {
        stiffness: 120.0,
        damping: 12.0,
        max_torque: 150.0,
    };
    let slot = pool.spawn(&mut world, mode, &animation, &animation, 1.0 / 60.0)?;
    pool.set_physics_control(
        slot,
        PhysicsControlSettings3d {
            enabled: true,
            gravity_compensation: 1.0,
            world_controls: vec![WorldSpaceControl3d::upright_pelvis()],
            bone_controls: Vec::new(),
        },
    )?;
    pool.set_world_control_poses(slot, &animation)?;
    pool.apply_hit_reaction(&mut world, slot, 2, Vec3::new(0.0, 0.0, 4.0), 0.7, 0.25)?;
    pool.step(&mut world, 1.0 / 60.0)?;
    pool.set_subtree_mode(&mut world, slot, 3, RagdollMode::Dynamic)?;
    pool.detach_limb(&mut world, slot, 3)?;
    assert_eq!(pool.is_limb_detached(slot, 3), Some(true));
    pool.park(&mut world, slot)?;
    Ok(())
}
```

## Authoring

- Call `stabilized(Default::default())` to redistribute mass while preserving total mass
  (default child-to-parent ratio `0.8..=1.2`) and raise small principal moments.
- `calculate_constraint_priorities(base_priority)` computes Jolt-style topological
  priorities increasing from leaves toward the root so spine, hip, and shoulder joints
  solve with highest stability.
- `disable_parent_child_collisions_with_separation(poses, min_separation)` (and
  `with_auto_disabled_overlaps(metres)`) disables parent-child pairs plus any bone pairs
  overlapping or closer than `min_separation` in the reference pose. The pool owns ignored-pair
  layer 1. Detaching a limb only removes exclusions from this layer, preserving
  host rules on layer 0. `pool.collision_filter()` borrows a read-only, thread-safe
  view of the pool's current exclusions.
- Use `EllipticalSwingTwist` for asymmetric normal/plane half-angles, `[-π, π]` twist
  intervals for continuous rotation, and `with_additional_joints` for passive
  cross-braces.
- `local_to_world_poses` composes parent-local poses with a spawn frame; `SkeletonMapper`
  gathers and scatters model-space poses using precomputed bind offsets.

## Pooled rigid bodies and dual-space PhysicsControl

Create pools before capturing snapshots and keep their bodies, shapes, and joint topology
intact. `activate` snaps a slot and transfers velocity from two world-space samples;
`drive_kinematic_to` sweeps from the live pose; `park` retains all IDs. Use
`reset_warm_start` after discontinuous pose corrections.

- **Active drives & dual-space control**: Configure `PhysicsControlSettings3d` with
  `WorldSpaceControl3d` balance/tracking controllers, per-bone `BoneControl3d` stiffness,
  damping, torque, and gravity-compensation multipliers, and localized `HitReactionBlend3d`
  subtree relaxation via `apply_hit_reaction`.
- **Partial ragdoll & limb detachment**: Switch individual subtrees between kinematic,
  active-drive, and passive dynamic modes at runtime with `set_subtree_mode`, configure
  automatic break thresholds with `set_limb_break_thresholds`, or sever a subtree
  explicitly with `detach_limb`.
- **Closed loops**: Connect rigid hands or four-bar linkages natively via
  `attach_closed_loop_joint` or ERP/CFM `ClosedLoopJoint3d` (`ClosedLoopEndpoint3d::RigidBody`).
- **Position projection** — Call `pool.project_joint_positions(&mut world, iterations)`
  after a step to reduce anchor separation under extreme impulses. Zero iterations
  leave the world unchanged. Detached constraints are skipped.
- **Shared worlds** — Call `prepare_step` on each pool, advance the world once, then call
  `finish_step` on each pool before taking snapshots. This retires broken joints and
  releases collision exclusions across newly detached limbs.
- **Rollback** — Both ragdoll types implement `baryx_core::RollbackParticipant`.
  Capture each payload in a cleared, reusable buffer alongside the host snapshot.
  Validate all payloads before restoring the world, then restore each participant
  with the same topology. Include each participant when hashing simulation state
  and forward origin shifts in the same stable order.

## Reduced coordinates (`articulation`)

The `articulation` feature adds `ArticulatedRagdoll3d` backed by Featherstone reduced
coordinates with full central inertia tensors, quaternion ball / revolute drives, RNEA
gravity/Coriolis torque computation (`compute_gravity_torques`, `compute_coriolis_torques`),
damped least-squares IK (`solve_ik`), and full `PhysicsControlSettings3d` /
`HitReactionBlend3d` support via `spawn_with_control`, `prepare_control`, and `step_control`.

Native articulation trees **do** support closed loops via `ClosedLoopJoint3d` using
`ClosedLoopEndpoint3d::ArticulationLink` (paired same-tree spatial response) or mixed
`ArticulationLink` / `RigidBody` endpoints (such as two-handed weapon grips and four-bar
linkages). Use the rigid pool when you need elliptical swing-twist cones or per-limb
body-handle detachment.

## Cargo features

| Feature | Effect |
| --- | --- |
| `std` (default) | Enable native runtime SIMD detection and standard library support. |
| `f64-world` | Add `RagdollPool3dF64` and double-precision world pose APIs. |
| `articulation` | Enable `ArticulatedRagdoll3d` and `ClosedLoopEndpoint3d::ArticulationLink`. |
| `glam` | Forward `glam` math conversions through `baryx-3d` and foundation crates. |
| `bytemuck` | Forward `bytemuck` `Pod`/`Zeroable` derives on core math types. |
| `serde` | Forward `#![no_std]` zero-allocation `serde` serialization on `verim` math types. |
