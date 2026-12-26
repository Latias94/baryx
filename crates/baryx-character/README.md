# baryx-character

Deterministic 2D and 3D `CharacterVirtual` kinematic controllers running against a
published Baryx query view. Enable `2d` for platformer/top-down motion, `3d` for 3D
characters, and `f64-world` for double-precision world positions. The crate is
`#![no_std]` with `alloc` and `#![forbid(unsafe_code)]`.

## Fixed-tick integration

1. Publish the world queries (or borrow the view after a completed step). Queue kinematic
   platform targets before updating the character so it follows predicted end poses.
2. Supply ground-relative velocity with `set_relative_velocity` (a positive up component
   initiates a jump) and run `extended_update` or `extended_update_with` (for peer
   characters and `CharacterContactListener` hooks). `extended_update` recovers overlaps,
   slides along constraints under gravity while airborne or on steep slopes, and runs
   stair stepping and floor snap as requested. In 2D top-down mode set up and gravity to
   zero.
3. Release the query view, apply the recorded command stream in deterministic producer
   order, and step the world. In 3D use `baryx_3d::CommandBuffer3d` with
   `apply_batch_ordered`; in 2D pass either `baryx_2d::CommandBuffer2d` directly or the
   crate's `CharacterCommandBuffer2d` (`apply` / `drain_into`). Both dimensions emit
   bounded impulses using effective inverse mass at the contact and can synchronize an
   optional kinematic inner-body proxy (`sync_inner_body`).

## v0.4 locomotion, contact hooks, and environment assists

- **Contact policy hooks**: Implement `CharacterContactListener` to filter contacts
  (`validate`), customize surface velocity and angular spin (`on_adjust_body_velocity`),
  tune push/block flags (`contact_settings`), and post-process solved character velocities
  (`on_contact_solve`, e.g., clamping uphill steep-slope boosts or sustaining wall-runs).
- **Bidirectional dynamic knockback**: Enable `KnockbackSettings` on character settings to
  apply bounded mass-ratio recoil when struck by fast or heavy dynamic bodies.
- **Enhanced internal-edge removal**: Enable `enhanced_internal_edge_removal` (or
  `set_enhanced_internal_edge_removal`) to suppress ghost catches across adjacent mesh
  triangles and edges.
- **Shape switching with offset**: Register standing/crouching shapes once, then swap
  in place with `set_shape` / `set_shape_with_tolerance`, or search a bounded clearance
  shift with `try_switch_shape_with_offset` before committing the swap.
- **Ledge probing & swimming**: Detect climbable ledges and standing clearance with
  `probe_ledge` (`LedgeProbeSettings` -> `LedgeHit`), and evaluate submersion or apply
  Archimedes buoyancy and fluid drag with `sample_swimming_state` and `apply_buoyancy`
  (`SwimmingSettings` -> `SwimmingState`).
- **2D one-way platforms**: Mirror the host's one-way fixtures in `OneWaySurfaces2d` via
  `register_with_one_way_surfaces` / `try_with_one_way_surfaces` and call
  `request_drop_through` to pass through the current one-way support cleanly.

## Rollback and allocation

Register the same immutable shape palette and one-way rules on every peer. Capture
externally owned controllers with `capture_state` alongside the world snapshot, or
register the controller as a `WorldExtension` so world snapshots include it automatically.
Notify externally owned controllers through the dimension-specific origin-shift callback
when rebasing the world origin.

Reuse the controller, command buffer, and snapshot buffer across ticks: contact, sweep,
and solver scratch retain their high-water capacities for zero steady-state allocations.

## Cargo features

| Feature | Effect |
| --- | --- |
| `std` (default) | Enable native runtime SIMD detection and standard library support. |
| `2d` (default) | Enable the 2D engine, platformer, and top-down controller. |
| `3d` (default) | Enable the 3D engine and 3D virtual character. |
| `f64-world` | Add double-precision position types alongside the f32 API. |
| `glam` | Forward `glam` math conversions through enabled engine and foundation crates. |
| `bytemuck` | Forward `bytemuck` `Pod`/`Zeroable` derives on core math types. |
| `serde` | Forward `serde` serialization derives on core math and snapshot types. |
