# baryx-ragdoll

Build a parent-first skeleton with `RagdollAsset3d::new` or start with the 14-bone
`humanoid_preset`. Both backends support `no_std` with `alloc`.

## Authoring

- Call `stabilized(Default::default())` to redistribute mass while preserving the total.
  By default the child-to-parent ratio stays between 0.8 and 1.2. The reverse pass
  raises small principal moments up to twice the original minimum after mass scaling.
  `mass_properties()` returns the resulting bone-local tensors. This is opt-in.
- `with_auto_disabled_overlaps(metres)` adds bind-pose intersections and nearby pairs to
  the parent-child and author-specified exclusions. The pool calls `ignore_body_pair`
  for each slot. Plain world stepping and binary restores retain these exclusions.
  `RagdollCollisionFilter` remains available for hosts that query pairs separately.
- Use `EllipticalSwingTwist` for different normal and plane half angles. A full
  `[-π, π]` twist interval permits continuous rotation. Append passive cross-braces
  with `with_additional_joints`. Their IDs follow the tree joints in each slot.
- `local_to_world_poses` composes parent-local poses with a spawn frame. For
  `f64-world` readback, subtract a nearby render origin before narrowing positions.
  `SkeletonMapper` gathers and scatters model-space poses using precomputed bind
  offsets, leaving unmapped render bones untouched.

## Pooled rigid bodies

Create pools before taking snapshots. Keep their bodies, shapes and joint topology intact.
`activate` snaps a slot and transfers velocity from two world-space samples. Use
`drive_kinematic_to` for continuous sweeps from the live pose. `park` retains all IDs.
Changing mobility preserves bone-origin velocity and restores stabilized dynamic masses.
`reset_warm_start` clears joint impulses after a discontinuous correction.

Use `set_active_target` for a stationary pose or `set_active_target_with_velocity` for
consecutive parent-local samples. Call `pool.step`, or prepare each active pool once
and then step the world once. Native swing-twist joints solve motors, pivots and stops
on every substep. The motor uses separate swing and twist torque caps and converts PD
gains to frequency and damping ratio using the bone tensors. The root floats freely.
Unchanged motor commands leave sleeping islands alone.

Pool extension schema 3 includes angular velocities alongside target orientations.
Restore into a world with matching registered pools and topology. Earlier pool payloads
are incompatible. Reuse pose, command and snapshot buffers for steady-state operation.

## Reduced coordinates

The `articulation` feature adds `ArticulatedRagdoll3d`. Its floating tree uses full
central inertia tensors and quaternion ball drives. `spawn_with_options` accepts a
self-collision flag and per-child armature, damping and friction. The tree honors
asset exclusions. Use the rigid pool for elliptical cones and closed loops, which the
native tree cannot represent. Native target writes wake the tree, so stop sending
unchanged targets at rest.
