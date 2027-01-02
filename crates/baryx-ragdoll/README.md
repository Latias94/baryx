# baryx-ragdoll

Deterministic 3D pooled and reduced-coordinate ragdolls with dual-space `PhysicsControl`, passive joint friction, hit-reaction blending, partial limb simulation, limb detachment, and closed-loop attachments for `baryx-3d`. Both backends support `#![no_std]` with `alloc` and `#![forbid(unsafe_code)]`.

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

- **Mass stabilization & priorities**: Call `stabilized(Default::default())` to redistribute mass (default child-to-parent ratio `0.8..=1.2`) and raise small principal moments, and `calculate_constraint_priorities(base_priority)` to increase solver priorities from leaves toward the root.
- **Passive joint friction**: Chain `RagdollAsset3d::with_passive_joint_friction(base_torque)` to assign passive friction torque proportionally to each tree joint's drive ceiling (or uniformly to `base_torque` when all drives are disabled), leaving loop constraints with their own caps.
- **Self-collision filtering**: Call `disable_parent_child_collisions_with_separation(poses, min_separation)` (or `with_auto_disabled_overlaps(metres)`) to suppress parent-child and close-proximity pairs on ignored-pair layer 1. Detaching a limb clears only layer 1 exclusions while preserving host layer 0 rules, and `pool.collision_filter()` borrows a read-only filter view.
- **Joint limits & mapping**: Use `EllipticalSwingTwist` for asymmetric normal/plane half-angles, `[-π, π]` twist intervals for continuous rotation, `with_additional_joints` for passive cross-braces, `local_to_world_poses` for frame composition, and `SkeletonMapper` for bind-offset pose gather/scatter.

## Pooled rigid bodies and dual-space PhysicsControl

Create pools before capturing snapshots and keep their bodies, shapes, and joint topology intact. `activate` snaps a slot and transfers velocity from two world-space samples, `drive_kinematic_to` sweeps from the live pose, `park` retains all IDs, and `reset_warm_start` clears cached impulses after discontinuous pose corrections.

- **Active drives & dual-space control**: Configure `PhysicsControlSettings3d` with `WorldSpaceControl3d` balance/tracking controllers, per-bone `BoneControl3d` stiffness, damping, torque, and gravity-compensation multipliers, and localized `HitReactionBlend3d` subtree relaxation via `apply_hit_reaction`.
- **Partial ragdoll & limb detachment**: Switch subtrees between kinematic, active-drive, and passive dynamic modes via `set_subtree_mode`, set automatic break thresholds via `set_limb_break_thresholds`, or sever a subtree explicitly with `detach_limb`.
- **Closed loops**: Connect rigid hands or four-bar linkages via `attach_closed_loop_joint` or ERP/CFM `ClosedLoopJoint3d` (`ClosedLoopEndpoint3d::RigidBody`).
- **Position projection**: Call `pool.project_joint_positions(&mut world, iterations)` after a step to reduce anchor separation under extreme impulses (zero iterations are a no-op and detached constraints are skipped).
- **Shared worlds**: Call `prepare_step` on each pool, advance the world once, then call `finish_step` on each pool before taking snapshots so broken joints retire and detached collision exclusions release cleanly.
- **Rollback**: Both ragdoll types implement `baryx_core::RollbackParticipant`. Capture each payload into a cleared, reusable buffer alongside the world snapshot, validate all payloads before restoring the world, restore participants with matching topology, and include them in composite digests and origin shifts in a fixed order.

## Reduced coordinates (`articulation`)

The `articulation` feature adds `ArticulatedRagdoll3d` backed by Featherstone reduced coordinates with full central inertia tensors, quaternion ball/revolute drives, RNEA torque computation (`compute_gravity_torques`, `compute_coriolis_torques`), damped least-squares IK (`solve_ik`), and `PhysicsControlSettings3d` / `HitReactionBlend3d` via `spawn_with_control`, `prepare_control`, and `step_control`.

- **Native world-owned closed loops**: Register `ClosedLoopJoint3d` natively in every world substep via `ClosedLoopJoint3d::attach_native(&mut world)` for same-tree `ArticulationLink` pairs or mixed `ArticulationLink` / `RigidBody` grips and four-bar linkages. Do not also call `ClosedLoopJoint3d::solve` on the same attachment while it is natively attached.
- **When to choose the rigid pool**: Prefer `RagdollPool3d` when you need elliptical swing-twist cones or per-limb body-handle detachment.

## Cargo features

| Feature | Effect |
| --- | --- |
| `std` (default) | Enable native runtime SIMD detection and standard library support. |
| `f64-world` | Add `RagdollPool3dF64` and double-precision world pose APIs. |
| `articulation` | Enable `ArticulatedRagdoll3d`, `ClosedLoopEndpoint3d::ArticulationLink`, and `ClosedLoopJoint3d::attach_native`. |
| `glam` | Forward `glam` math conversions through `baryx-3d` and foundation crates. |
| `bytemuck` | Forward `bytemuck` `Pod`/`Zeroable` derives on core math types. |
| `serde` | Forward `#![no_std]` zero-allocation `serde` serialization on `verim` math types. |
