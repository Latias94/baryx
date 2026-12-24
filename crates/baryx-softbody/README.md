# baryx-softbody

Deterministic XPBD cloth and tetrahedral solids for a Baryx 3D world. The crate uses
`no_std` with `alloc` and forbids unsafe code. The default `std` feature forwards host
support for native schedulers. Use `default-features = false` for a portable build.

## Register and step

~~~rust
use baryx_3d::{BodyPose3d, PhysicsError, Quat, Vec3, World3d, World3dSnapshot};
use baryx_softbody::{SoftBodyAsset3d, SoftBodyController3d};

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();
    let cloth = SoftBodyAsset3d::cloth_grid(13, 9, 0.1, 0.025, 1e-6, 0.002)?;
    let pose = BodyPose3d::new(Vec3::Y, Quat::IDENTITY);
    let mut sheet = SoftBodyController3d::register(&mut world, 7, cloth, pose, Default::default())?;
    sheet.set_wind(Vec3::Z * 2.0)?;
    let mut saved = World3dSnapshot::default();
    world.capture_snapshot(&mut saved);
    sheet.step(&mut world, 1.0 / 60.0)?;
    let digest = sheet.state_digest();
    world.restore_snapshot(&saved)?;
    sheet.step(&mut world, 1.0 / 60.0)?;
    assert_eq!(sheet.state_digest(), digest);
    Ok(())
}
~~~

Keep each controller with the registering world. Choose a unique stable extension ID
and register every extension before capturing the first frame. `step` and
`step_with_scheduler` advance the host once. If the solve or the host step returns an
error, the core transaction and the controller's backup restore both simulations.

For multiple extensions, call `prepare_step(&mut world, dt, &scheduler)` on each in
a stable order, then `world.step_with_scheduler(dt, &scheduler)` once. Each preparation
commits its own reactions. A duplicate preparation for the same tick fails. Capture a
world snapshot before the first preparation if the entire group must roll back together.

## Geometry and units

- `cloth_grid(nx, ny, spacing, mass, stretch, bend)` counts **particles**. Row zero is
  pinned. Columns follow +X and rows follow −Y. The linear index is `y * nx + x`.
  Triangles share a consistent diagonal. Each interior edge has a four-vertex hinge.
- `tetrahedral_box(nx, ny, nz, cell_size, mass, stretch, volume)` counts **cells**.
  There are six positive tetrahedra per cell. X varies fastest, then Y and Z.
- Both builders start at local zero, take metres and kilograms per particle, and use
  a collision radius of 40% of the spacing. Zero compliance makes a hard row.
- `try_new` accepts parallel vectors of local rest positions, inverse masses, radii and
  three indexed row lists. Supply distinct indices within each row, positive rest
  lengths for edges and positive signed volumes for tets. A hinge's first two vertices
  define its edge. Its constraint measures the length of the sum of the two altitude
  vectors weighted by the opposite rest height divided by the sum of the heights.
  Zero is the flat rest value. At least one particle must have positive inverse mass.
- `set_particle_pin` places a vertex at a world position. `attach_particle_to_body`
  takes a body-local anchor. Move the vertex near that anchor before attaching it.
  `clear_particle_pin` releases either kind. Vertices created with zero inverse mass
  use the first mobile particle's mass when released or attached to a body.
- Cache `asset().distance_constraints()` for wireframe indices. Read
  `particle_positions()` and `particle_velocities()` in asset order. These calls refresh
  reusable controller storage, including immediately after a restore. `world_aabb()`
  includes the radii and collision margin.

## Integration and limits

Each tick defaults to four substeps and two iterations. Damping is an inverse-second
rate. Wind adds a persistent acceleration after gravity scaling. Each XPBD row uses
compliance divided by the squared substep duration. Multipliers accumulate across
iterations and reset at the start of each substep. Hinge weights come from rest geometry.
The volume Jacobian uses signed cofactors. Inverted elements receive an orientation
correction and completely collapsed elements use the rest shape to seed recovery.
Conflicting fixed pins can make a constraint unsatisfiable.

Rigid coupling uses one published scene and predicts motion during each soft substep.
Free particles query the nearest surface on up to five distinct nonsensor bodies.
Fixed pins do not collide. Body pins use the attachment constraint in place of a surface
query. Point impulses include the angular response and run in body and particle order.
The host integrates once after these reactions. Rigid joints, contacts and other host
loads can change the final anchor position. Particle contacts are discrete, so keep
motion per substep small relative to collider thickness. The optional self-collision
pass separates every sphere pair in index order, including neighbors, in quadratic time.
There is no inter-sheet particle pass or triangle CCD.

## Reproducibility and storage

The immutable asset owns the greedy color batches. The distance kernel uses the host
SIMD mode, masked tails and worker-local vector registers. Workers stage independent
corrections in preallocated atomic words. Each color commits in stable row order.
Hinge and volume rows run in fixed color order. `InlineScheduler` and a warmed
`ResidentThreadPool` can reuse all simulation storage. Reserve host rollback capacity
and warm each snapshot slot before measuring. Schedulers that spawn threads per call
may allocate on their own.

The extension fingerprints the rest data, solver configuration and world precision.
Its fixed-size payload includes the prepared tick, wind, local current and previous
positions, velocities, pins, multipliers and last contact sample per particle. A shared
translation represents the world origin of all these local coordinates. The host's
`shift_origin` changes this translation once. With `f64-world`, use
`SoftBodyController3dF64` for double-precision translation and local f32 constraint math.

Run `cargo nextest run --locked -p baryx-softbody --all-features` for analytical,
contact, rollback, allocation and scheduler tests. The portable trace has one fixed
BLAKE3 reference for the rigid and soft states across targets. Build the wasm32 test
with `-C target-feature=+simd128` to exercise Wasm128.
