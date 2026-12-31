# baryx-softbody

Deterministic XPBD cloth, Cosserat hair, and volumetric soft bodies for a `baryx-3d`
world. The crate uses `#![no_std]` with `alloc` and `#![forbid(unsafe_code)]`. The
default `std` feature forwards native scheduler support; use `default-features = false`
for portable builds.

## Create, step, and restore

```rust
use baryx_3d::{BodyPose3d, PhysicsError, Quat, Vec3, World3d, World3dSnapshot};
use baryx_core::RollbackParticipant;
use baryx_softbody::{SoftBodyAsset3d, SoftBodyController3d};

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();
    let cloth = SoftBodyAsset3d::cloth_grid(13, 9, 0.1, 0.025, 1e-6, 0.002)?;
    let pose = BodyPose3d::new(Vec3::Y, Quat::IDENTITY);
    let mut sheet = SoftBodyController3d::new(cloth, pose, Default::default())?;
    // Wind is a world-space air velocity (m/s) used by aerodynamic drag and lift.
    sheet.set_wind(Vec3::Z * 2.0)?;
    let mut saved = World3dSnapshot::default();
    let mut payload = Vec::new();
    world.capture_snapshot(&mut saved);
    sheet.capture_state(&mut payload);
    sheet.step(&mut world, 1.0 / 60.0)?;
    let digest = sheet.state_digest();
    sheet.validate_state(&payload)?;
    world.restore_snapshot(&saved)?;
    sheet.restore_state(&payload)?;
    sheet.step(&mut world, 1.0 / 60.0)?;
    assert_eq!(sheet.state_digest(), digest);
    Ok(())
}
```

## Local-space hair, proxy colliders, wind zones, and LOD

```rust
use baryx_3d::{BodyPose3d, PhysicsError, Quat, Vec3, World3d};
use baryx_softbody::{
    HairMaterial3d, HairStrandDesc3d, LocalCollider3d, LocalSpaceConfig3d, SoftBodyAsset3d,
    SoftBodyConfig3d, SoftBodyController3d, WindZone3d,
};

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();
    let mut strand = HairStrandDesc3d::new(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, -0.1, 0.0),
            Vec3::new(0.0, -0.2, 0.0),
            Vec3::new(0.0, -0.3, 0.0),
        ],
        0.01,
    );
    strand.material = HairMaterial3d::cantilever(2.0e-4, 0.1);
    let asset = SoftBodyAsset3d::hair_strands(&[strand])?;
    let cfg = SoftBodyConfig3d {
        local_space: LocalSpaceConfig3d {
            linear_inertia_scale: 0.4,
            angular_inertia_scale: 0.5,
            induced_wind_scale: 0.25,
            ..Default::default()
        },
        ..Default::default()
    };
    let head = BodyPose3d::new(Vec3::new(0.0, 1.6, 0.0), Quat::IDENTITY);
    let mut hair = SoftBodyController3d::new(asset, head, cfg)?;
    hair.set_reference_frame(head, 1.0 / 60.0)?;
    hair.set_local_colliders(&[LocalCollider3d::sphere(Vec3::new(0.0, -0.15, 0.08), 0.1)])?;
    hair.set_wind_zones(&[WindZone3d::Directional {
        velocity: Vec3::new(1.5, 0.0, 0.0),
    }])?;
    hair.set_lod_state(1.0, 1)?;
    hair.step(&mut world, 1.0 / 60.0)?;
    assert_eq!(hair.lod_state().step_interval, 1);
    Ok(())
}
```

The host owns each controller created with `SoftBodyController3d::new`. Pair it with its
world throughout simulation. `step` and `step_with_scheduler` advance the host once.
If either the soft solve or the host step returns an error, the core transaction and
controller backup roll both simulations back.

For multiple extensions, call `prepare_step(&mut world, dt, &scheduler)` on each in a
stable order, then `world.step_with_scheduler(dt, &scheduler)` once. Duplicate
preparation for the same tick fails. For group rollback, capture the world and every
participant before the first preparation. Validate all payloads before restoring the
world, then restore each participant in order. Clear and reuse the payload buffers.

## Geometry, materials, and secondary motion

- **Isotropic & anisotropic cloth**: `cloth_grid` and `cloth_grid_with_options` count
  **particles** (row zero pinned, columns along `+X`, rows along `-Y`, index `y * nx + x`).
  `SoftBodyAsset3d::cloth_anisotropic` assigns independent warp, weft, shear, and
  directional dihedral bending compliances. Chain `.with_default_geodesic_lra()?` on
  either grid to cap anchor distance at 102% of the shortest rest-mesh path.
  Components without asset pins stay free. Attach per-vertex mass/gravity/damping/drag/lift
  and backstop attributes with `VertexWeightMap3d` (`with_vertex_weight_map`), and deform
  high-resolution render meshes from low-resolution proxy cloth with `ClothProxySkinning3d`
  and `evaluate_render_positions`.
- **Cosserat hair & render strands**: Build guide strands with `HairStrandDesc3d`,
  `HairMaterial3d`, `AngleLimit3d` (`with_angle_limits`), and `SoftBodyAsset3d::hair_strands`
  (or `with_cosserat_rods`). Enable the fixed-size deterministic 3D Eulerian clumping grid
  via `HairGridConfig3d`, and skin dense visual strands from guide rods via
  `RenderStrandBinding3d::bind` and `interpolate_render_strands`.
- **Local-space framing & character proxies**: Configure `LocalSpaceConfig3d` and call
  `set_reference_frame` / `on_teleport` to simulate garments and hair in a character's
  moving frame with scaled linear/angular inertia, velocity clamping, and induced wind.
  Bypass world BVH queries with preallocated `LocalCollider3d` proxies (`Sphere`, `Capsule`,
  `TaperedCapsule`, `Plane`, `InsideSphere`, `InsideCapsule`; default capacity
  `DEFAULT_MAX_LOCAL_COLLIDERS`).
- **Wind zones & aerodynamics**: `set_wind` sets a world-space **wind velocity (m/s)**
  for per-face aerodynamic drag/lift, cylinder rod drag, and point-cloud drag. Layer up to
  `max_wind_zones` (default `DEFAULT_MAX_WIND_ZONES`) deterministic `WindZone3d` fields
  (`Directional`, `Radial`, `Vortex`, `Turbulence`) via `set_wind_zones`.
- **Volumetric solids & Neo-Hookean FEM**: `tetrahedral_box(nx, ny, nz, ...)` counts
  **cells** (six positive tetrahedra per cell) for XPBD volume preservation, and
  `NeoHookeanTet3d` (`with_neo_hookean_tets`, `min_neo_hookean_det_f`) adds coupled
  hydrostatic/deviatoric Neo-Hookean FEM elements from Lamé or Young's/Poisson parameters.
- **Tearing, plasticity, and LOD**: Choose `TearMode::Bitset` (fast mask disable) or
  `TearMode::VertexSplit` (`with_max_split_vertices` spare vertex pool for physical seam
  separation) with `tear_edge`, `tear_in_sphere`, or automatic `max_edge_strain` failure.
  Configure permanent edge/bend yield with `PlasticityConfig3d` (`reset_plasticity`) and
  smooth animation blending / tick decimation with `SoftBodyLod3d` (`set_lod_state`).
- **Pins & readback**: `set_particle_pin`, `attach_particle_to_body`, and
  `clear_particle_pin` mutate runtime attachments; `particle_positions`, `read_positions`,
  `read_local_positions`, `read_rod_rotations`, `world_aabb`, and `cast_ray` read live
  state without steady-state heap allocation.

## Bone palettes and render buffers

Resolve the VRM or glTF hierarchy into rigid, asset-space bone poses. Construct
`SkeletonBinding3d` once with the rest positions, inverse bind transforms, four
joint influences per vertex and bone-local proxies. Each tick, call
`update_bone_transforms` and then `controller.apply_skeleton_binding(&binding)`.
Skinning uses pose times inverse bind. Proxies follow the bone pose directly.
`VrmSpringBoneParams3d::to_hair_material` maps reference-step drag to the implicit
damping law and preserves each strand's world-space gravity vector.

When supplying world targets directly, `set_skinned_targets_with_layout` selects
vertex or constraint order for both positions and normals. The legacy methods
prefer constraint order when both lengths match. Frozen LOD uses a baked reverse
index for sparse constraints and resolves split vertices through their parents.

Allocate `RenderReadbackScratch3d::new(&controller)` once per stream. Pass it to
`write_render_vertices` with the camera origin and optional active-vertex UVs.
The method writes the full active prefix and flags changed 64-vertex pages for
partial uploads. Topology changes rebuild incidence in permanent face order.
Both vertex and row-major skin matrix records have a 48-byte stride and 16-byte
alignment. Enable `bytemuck` to cast either slice directly to bytes.

## Integration, contacts, and self-collision

Each tick defaults to four substeps and two constraint iterations. Damping is an
inverse-second rate. `set_wind` supplies an ambient **wind velocity in m/s** relative to
particle motion for aerodynamic drag and lift (not a constant acceleration). XPBD rows
scale compliance by the inverse squared substep duration and reset Lagrange multipliers
each substep.

Rigid coupling queries the scene BVH for each padded soft-body AABB. A second
moving-body query pads by `rigid_sweep_speed * dt` to include incoming colliders.
The default bound is 5,000 m/s. Increase it if scripted travel or rotating tips can
move faster. Candidates are refined by swept bounds and sorted by shape handle.
Face CCD uses oriented convex support points and conservative advancement.
Contact projection updates only the internal sweep cache. Dynamic bodies receive
linear and angular impulses before host integration. Free particles resolve up to
`max_rigid_contacts_per_particle` (1..=5) nonsensor bodies using split impulses.
Body pins use explicit attachment constraints. Point impulses
include angular response and commit in deterministic body and particle order.

Optional self-collision (`enable_self_collision`) uses a deterministic, preallocated
`SpatialHashGrid` for sphere separation while excluding 1-ring topological neighbors
including live split seams. Particle-only solves below 1,024 active vertices project
contacts directly. Larger solves greedily color active pairs in grid order and
scatter each color in a fixed order across all worker counts. If the preallocated
budget of four pairs per reserved vertex or 64 colors is exceeded, the complete
pass runs serially. Multilayer cloth and assets with `enable_surface_self_collision`
use a separate surface pass with vertex-vs-triangle
self-collision separation. Oversized triangles traverse a preallocated BVH4 in
ascending vertex order without a candidate budget. Solid local spheres, capsules
and tapered capsules use swept support planes when relative endpoint travel
exceeds half the combined minimum radius during a substep.

## Reproducibility, section-framed storage, and errors

The immutable asset owns greedy color batches. The distance kernel uses the host SIMD
mode with masked tails and worker-local vector staging, committing each color in stable
row order. `InlineScheduler` and a warmed `ResidentThreadPool` reuse all simulation
storage with zero steady-state heap allocations.

The controller fingerprints the rest geometry, solver configuration, and world
precision. Its Tier-1 binary state is **section-framed** via a canonical section bitmask:
a fixed base record (header, base particles, skinned targets) followed only by active
optional sections (tears, local space, Cosserat rods, local colliders, wind zones, LOD,
plasticity, vertex-split topology, animation targets, and frame metadata). Full worst-case
capacity is reserved upfront so section transitions never reallocate. Call `shift_origin`
on the host and each participant with the same delta. Include each participant's
`encode_deterministic` output when hashing the full scene. With
`f64-world`, use `SoftBodyController3dF64`.

### Errors

Fallible builders, runtime setters, raycasts, and step methods return `PhysicsError`:

- `PhysicsError::NonFinite` on `NaN` or infinite positions, velocities, rotations, wind,
  or material parameters.
- `PhysicsError::InvalidParameter` on out-of-range counts, negative compliance/friction,
  degenerate geometry, duplicate same-tick `prepare_step`, or forged/mismatched snapshot
  payloads.
- `PhysicsError::InvalidHandle` when attaching particles to an invalid or removed rigid
  body.

## Cargo features

| Feature | Effect |
| --- | --- |
| `std` (default) | Enable native runtime SIMD detection and standard library support. |
| `f64-world` | Add `SoftBodyController3dF64` with double-precision world translations. |
| `glam` | Forward `glam` math conversions through `baryx-3d` and foundation crates. |
| `bytemuck` | Forward `bytemuck` `Pod`/`Zeroable` derives on core math types. |
| `serde` | Forward `#![no_std]` zero-allocation `serde` serialization on `verim` math types. |

Run `cargo nextest run --locked -p baryx-softbody --all-features` for analytical,
contact, hair, cloth, tearing, rollback, allocation, and scheduler tests.
