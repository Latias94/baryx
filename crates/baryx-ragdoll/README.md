# baryx-ragdoll

`no_std` + `alloc` ragdolls for Baryx 3D. A validated, parent-first `RagdollAsset3d`
defines the collider, bind transform and joint frames for each bone. Use the 14-bone humanoid
preset as a starting point or build an asset from authored skeleton data.

## Maximal coordinates (default)

- Create the pool before capturing gameplay snapshots. All bodies, colliders and joints are
  created once; parking puts limbs into the world's disabled set without releasing IDs.
  Treat pool handles and their topology as belonging to that world for its lifetime.
- Use `activate` for an atomic animation handoff, with two world-space pose samples in bone
  order. Dynamic limbs inherit the sampled center-of-mass velocity. Kinematic limbs inherit
  the bone origin velocity. Both use shortest-arc angular velocity. Changing mobility with
  `set_mode` preserves the instantaneous velocity at the bone origin. Use
  `drive_kinematic` to sweep to an animation target on the next step or `set_active_target`
  to track parent-local rotations with torque-limited PD. These motors do not balance or pin
  the pelvis; supply a stable target stance or host balance controller if you need locomotion.
- Use `pool.step`, or call each pool's `prepare_step` once and step the world with a combined
  `RagdollCollisionFilter`. Call `include` when assembling the filter, not during the step.
  Native rows enforce pivots, hinges and twist bounds. The circular swing limit in this
  backend is a speculative angular impulse sampled once per tick, so it can deflect during
  impacts. Use smaller timesteps or the articulation backend for tighter constraints.
- World snapshots include pool occupancy, mode and cached motor targets. Suppressed pairs
  are immutable and checked against the snapshot topology. Targets are joint-relative, so
  origin shifts need no ragdoll cache update. Multi-write transitions use a reusable
  `CoreCheckpoint3d`. They leave unrelated extensions untouched, restore events and the
  determinism log on error, and release shared pages, directories and cold roots on return.
  Editing the disabled set inside a transaction can still copy cold storage. A single awake
  limb can park and resume in place with unchanged mobility without that copy. Steady-state
  pose readback and replay reuse buffers.

## Optional backends and precision

- `articulation` adds `ArticulatedRagdoll3d`: a floating pelvis, spherical/revolute links,
  link colliders, native pose motors and world-managed snapshots. The native articulation
  channel omits all same-tree contacts. Its link mass API preserves the collider's mass, COM,
  and diagonal moments in the pivot frame, but cannot represent off-diagonal inertia there.
  The O(N) bound applies to internal tree dynamics, not contact coupling or target updates.
- `f64-world` adds support for `World3dF64` without changing the f32 API. Use
  `read_world_poses_relative_to` to subtract a high-precision render origin before narrowing
  translations to the f32 skinning format.
