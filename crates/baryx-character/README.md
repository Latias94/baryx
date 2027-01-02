# baryx-character

Deterministic 2D and 3D `CharacterVirtual` kinematic controllers running against a published Baryx query view. Enable `2d` for platformer or top-down motion, `3d` for 3D characters, and `f64-world` for double-precision world positions. The crate is `#![no_std]` with `alloc` and `#![forbid(unsafe_code)]`.

## Fixed-tick integration

Follow this deterministic four-step loop using the same fixed time step for both the character and world:

1. **Publish queries**: Call `sync_queries()` (or borrow the view after a completed step) and queue kinematic platform targets before updating the character so it tracks predicted end poses.
2. **Run character motion**: Supply ground-relative velocity with `set_relative_velocity` (a positive up component starts a jump) and run `extended_update` or `extended_update_with` (for peer characters and `CharacterContactListener` hooks). This recovers overlaps, slides along constraints, and performs stair stepping and floor snap; in 2D top-down mode, set up and gravity to zero.
3. **Commit commands & step**: Drop the query view, apply `CommandBuffer2d` or `CommandBuffer3d` via `apply_batch_ordered`, and step the world. Both dimensions emit bounded contact impulses and set kinematic targets for moving inner-body proxies; after a teleport, call `sync_inner_body` to write the pose immediately when the batch applies.
4. **Check crush state**: Read `is_crushed()` after the update or implement `CharacterContactListener::on_crushed`. An unresolved pinch produces one notification per committed tick.

## Locomotion, contact hooks, and environment assists

- **Enclosed multi-plane crush detection**: Detects unresolved multi-plane pinches (such as opposing moving pistons or enclosed multi-wall squeezes) without misclassifying open wedges or corridors that still have a valid escape direction, surfacing the result via `is_crushed()` and `CharacterContactListener::on_crushed`.
- **Contact policy hooks**: Implement `CharacterContactListener` to filter contacts (`validate`), adjust surface velocity and angular spin (`on_adjust_body_velocity`), tune push/block flags (`contact_settings`), and post-process solved character velocities (`on_contact_solve`, such as clamping steep-slope boosts or sustaining wall-runs).
- **Bidirectional dynamic knockback**: Enable `KnockbackSettings` on character settings to apply bounded mass-ratio recoil when struck by fast or heavy dynamic bodies.
- **Enhanced internal-edge removal**: Enable `enhanced_internal_edge_removal` (or `set_enhanced_internal_edge_removal`) to suppress ghost catches across adjacent mesh triangles and edges.
- **Shape switching with offset**: Register standing and crouching shapes once, then swap in place with `set_shape` / `set_shape_with_tolerance`, or search a bounded clearance shift with `try_switch_shape_with_offset` before committing.
- **Ledge probing & swimming**: Detect climbable ledges and standing clearance with `probe_ledge` (`LedgeProbeSettings` -> `LedgeHit`), and evaluate submersion or apply Archimedes buoyancy and fluid drag with `sample_swimming_state` and `apply_buoyancy` (`SwimmingSettings` -> `SwimmingState`).
- **2D one-way platforms**: Mirror the host's one-way fixtures in `OneWaySurfaces2d` via `try_with_one_way_surfaces` and call `request_drop_through` to pass cleanly through the current one-way support.

## Rollback and allocation

Each controller is an independent `baryx_core::RollbackParticipant` that stays allocation-free in steady state once the controller, command buffer, and snapshot buffer are reused across ticks:

- **Deterministic peer setup**: Register the same immutable shape palette and one-way rules on every peer so digests match from tick 0.
- **Local rollback vs wire checkpoints**: Pair `CharacterSnapshot2d` or `CharacterSnapshot3d` with the world snapshot via `capture_snapshot` / `restore_snapshot` for zero-allocation local rollback, and use `encode_binary_state` / `decode_binary_state` for wire checkpoints.
- **Validation, hashing & origin shifts**: Validate every payload before restoring a batch, compare state without allocation via `state_digest()`, and forward the same coordinate delta to `shift_origin` when rebasing absolute positions (changing the 2D hybrid world's local frame leaves double-precision character positions intact).

## Cargo features

| Feature | Effect |
| --- | --- |
| `std` (default) | Enable native runtime SIMD detection and standard library support. |
| `2d` (default) | Enable the 2D engine, platformer, and top-down controller. |
| `3d` (default) | Enable the 3D engine and 3D virtual character. |
| `f64-world` | Add double-precision position types alongside the f32 API. |
| `glam` | Forward `glam` math conversions through enabled engine and foundation crates. |
| `bytemuck` | Forward `bytemuck` `Pod`/`Zeroable` derives on core math types. |
| `serde` | Forward `#![no_std]` zero-allocation `serde` serialization on `verim` math types. |
