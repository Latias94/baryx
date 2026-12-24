# baryx-vehicle

Deterministic 3D suspension, steering, drivetrain, and combined tire grip for a
host-owned Baryx world. Ray, sphere, and cylinder wheel probes support
double-sided triangle meshes. The solve uses live gravity, axis locks, and
pending kinematic target motion from the host.

Register a `VehicleController3d` with an enabled dynamic chassis before taking
world snapshots. Call `prepare_step` once per controller per tick and then step
the world, or call `step` to advance one vehicle and the world together. The
controller rolls back failed calls through a core transaction independently of
other world extensions and publishes telemetry on success. Reapply the same
inputs when replaying.

The controller reuses query, contact, and core checkpoint buffers after warm-up,
including convex sweep storage for dense terrain. The checkpoint releases its
rollback pages and cold state roots at the end of each call. The library
supports `no_std` with `alloc`. The optional `f64-world` feature adds
double-precision world positions.
