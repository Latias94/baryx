# Baryx CharacterVirtual

Deterministic kinematic controllers for a published Baryx query view. `2d` enables platformer
and top-down motion. `3d` enables the 3D controller. `f64-world` adds native-position variants
for the enabled dimensions. The library is `no_std` + `alloc`.

## Fixed-tick integration

1. Publish the world queries, or borrow the view after a completed world step. The controller
   reads the published view and records updates in the command stream. Queue kinematic targets
   before updating the controller so it can follow the platform's predicted end pose.
2. Set the desired ground-relative velocity with `set_relative_velocity`. A positive up component
   initiates a jump. `extended_update` recovers overlaps, slides along constraints with gravity
   while airborne or on steep ground, then attempts stairs and floor snap as requested. Use
   `update` to call those assists separately. On moving platforms, the controller follows the finite
   step transform but reports instantaneous point velocity. In 2D top-down mode set up and gravity
   to zero.
3. After releasing the view, apply the commands in stable producer order, then step the world.
   In 3D use `CommandBuffer3d` and `apply_batch_ordered`. In 2D use the crate's
   `CharacterCommandBuffer2d::apply`. Both emit center impulses using the effective inverse mass
   at the contact to bound their magnitude.

In 3D an optional existing kinematic proxy receives target poses through the command buffer. In
2D the host moves its proxy. Both controllers exclude the proxy from their queries. Register
the world's 2D one-way fixtures and their rules in `OneWaySurfaces2d` so the controller can
apply the same policy to shape queries. `request_drop_through` ignores the current one-way
support until the shape leaves its contact band. A character passing upward through a one-way
fixture can overlap it until the shapes fully separate.

Register crouching and standing shapes once, then switch between their IDs with `set_shape`. A
successful swap preserves foot height. The position API uses the shape origin. Use `with_up`
to also rotate the configured stair and floor snap vectors when changing up. Support is refreshed
against the new shape before a successful swap is committed.

## Rollback and allocation

Register the same immutable shape palette and one-way rules on every peer. Capture the controller
with `capture_state` alongside the world snapshot, restore both before replay, and regenerate
commands from tick inputs. Use `ExactInternal` when comparing replay digests. The controller
also implements `WorldExtension` for hosts that own its lifecycle. Use standalone capture and
restore for the instance you update outside the world. Notify externally owned controllers
through the dimension-specific origin-shift callback when changing their coordinate frame.
The 2D f64 controller stores absolute positions across calls to `World2dF64::shift_origin`.

Reuse the controller, command stream, and snapshot buffer. Contact, sweep, and solver scratch retain
their high-water capacities. The integration tests measure zero allocations and zero reallocations
after warm-up with real swept collisions and pushes in both dimensions, including dense linear and
rotating sweeps in 3D.
