# baryx-softbody

Deterministic XPBD cloth, Cosserat hair, and volumetric soft bodies for a `baryx-3d` world. The crate uses `#![no_std]` with `alloc` and `#![forbid(unsafe_code)]`; disable default `std` for portable builds.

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

Each controller created with `SoftBodyController3d::new` is host-owned and paired with one world throughout simulation:

- **Single-controller stepping**: `step` and `step_with_scheduler` advance both the soft body and host world atomically, rolling both back if either returns an error.
- **Shared-world stepping**: Call `prepare_step(&mut world, dt, &scheduler)` on each extension in a fixed order, then call `world.step_with_scheduler(dt, &scheduler)` once (duplicate preparation for the same tick fails).
- **Group rollback**: Capture the world and every participant into cleared, reusable buffers before the first `prepare_step`, validate all payloads before restoring the world, then restore each participant in order.

## Geometry, materials, and secondary motion

- **Isotropic & anisotropic cloth**: `cloth_grid` and `cloth_grid_with_options` count **particles** (row zero pinned, columns along `+X`, rows along `-Y`, index `y * nx + x`), while `SoftBodyAsset3d::cloth_anisotropic` sets independent warp, weft, shear, and directional dihedral bending compliances. Chain `.with_default_geodesic_lra()?` on either grid to cap pinned anchor distance at 102% of the shortest rest-mesh path while leaving unpinned components free.
- **Per-vertex weights & proxy skinning**: Attach per-vertex mass, gravity, damping, drag, lift, and backstop limits with `VertexWeightMap3d` (`with_vertex_weight_map`), and deform high-resolution render meshes from proxy cloth via `ClothProxySkinning3d` and `evaluate_render_positions`.
- **Cosserat hair & render strands**: Build guide strands with `HairStrandDesc3d`, `HairMaterial3d`, `AngleLimit3d` (`with_angle_limits`), and `SoftBodyAsset3d::hair_strands` (or `with_cosserat_rods`). Enable the fixed-size deterministic 3D Eulerian clumping grid via `HairGridConfig3d`, and skin dense visual strands from guide rods via `RenderStrandBinding3d::bind` and `interpolate_render_strands`.
- **Local-space framing & character proxies**: Configure `LocalSpaceConfig3d` and call `set_reference_frame` / `on_teleport` to simulate garments and hair in a character's moving frame with scaled inertia, velocity clamping, and induced wind. Bypass world BVH queries with preallocated `LocalCollider3d` proxies (`Sphere`, `Capsule`, `TaperedCapsule`, `Plane`, `InsideSphere`, `InsideCapsule`; default capacity `DEFAULT_MAX_LOCAL_COLLIDERS`).
- **Wind zones & aerodynamics**: `set_wind` sets a world-space **wind velocity (m/s)** for per-face aerodynamic drag/lift, cylinder rod drag, and point-cloud drag. Layer up to `max_wind_zones` (default `DEFAULT_MAX_WIND_ZONES`) deterministic `WindZone3d` fields (`Directional`, `Radial`, `Vortex`, `Turbulence`) via `set_wind_zones`.
- **Volumetric solids & Neo-Hookean FEM**: `tetrahedral_box(nx, ny, nz, ...)` counts **cells** (six positive tetrahedra per cell) for XPBD volume preservation, and `NeoHookeanTet3d` (`with_neo_hookean_tets`, `min_neo_hookean_det_f`) adds coupled hydrostatic/deviatoric Neo-Hookean FEM elements from Lamé or Young's/Poisson parameters.
- **Tearing, plasticity, and LOD**: Choose `TearMode::Bitset` (fast mask disable) or `TearMode::VertexSplit` (`with_max_split_vertices` spare vertex pool for physical seam separation) with `tear_edge`, `tear_in_sphere`, or automatic `max_edge_strain` failure. Configure permanent edge/bend yield with `PlasticityConfig3d` (`reset_plasticity`) and smooth animation blending or tick decimation with `SoftBodyLod3d` (`set_lod_state`).
- **Pins & readback**: `set_particle_pin`, `attach_particle_to_body`, and `clear_particle_pin` mutate runtime attachments; `particle_positions`, `read_positions`, `read_local_positions`, `read_rod_rotations`, `world_aabb`, and `cast_ray` read live state without steady-state heap allocation.

## Bone palettes and render buffers

Bind VRM or glTF skeletons and stream GPU-ready vertex buffers without per-frame heap allocations:

- **Skeleton binding**: Construct `SkeletonBinding3d` once from rest positions, inverse bind transforms, four joint influences per vertex, and bone-local proxies, then call `update_bone_transforms` and `controller.apply_skeleton_binding(&binding)` each tick. `VrmSpringBoneParams3d::to_hair_material` maps reference-step drag to implicit damping while preserving each strand's world-space gravity vector.
- **Explicit target layout**: When supplying world targets directly, `set_skinned_targets_with_layout` selects vertex or constraint order for positions and normals (legacy methods prefer constraint order on equal lengths). Frozen LOD uses a baked reverse index for sparse constraints and resolves split vertices through their parents.
- **GPU render readback**: Allocate `RenderReadbackScratch3d::new(&controller)` once per stream and call `write_render_vertices` with camera origin and optional active-vertex UVs to write the active prefix and flag dirty 64-vertex pages for partial uploads. Topology changes rebuild incidence in permanent face order; both vertex and row-major skin matrix records have 48-byte stride, 16-byte alignment, and `bytemuck` byte-casting support.

## Integration, contacts, and self-collision

Each tick defaults to four substeps and two constraint iterations, with inverse-second damping, XPBD compliance scaled by `1 / h^2`, and Lagrange multipliers reset each substep. `set_wind` supplies an ambient **wind velocity in m/s** relative to particle motion for aerodynamic drag and lift rather than a constant acceleration.

- **Rigid-body coupling**: Broadphase queries pad the soft-body AABB and run a second moving-body query padded by `rigid_sweep_speed * dt` (default `5,000 m/s`), sorting candidates by shape handle and refining via swept bounds and oriented convex face CCD. Free particles resolve up to `max_rigid_contacts_per_particle` (`1..=5`) nonsensor bodies with split impulses, body pins use explicit attachment constraints, and dynamic bodies receive linear and angular impulses in deterministic body and particle order before host integration.
- **Particle self-collision**: Optional `enable_self_collision` separates spheres via a preallocated `SpatialHashGrid` while excluding 1-ring topological neighbors (including live split seams). Solves below 1,024 active vertices project directly; larger solves greedily color active pairs in grid order and scatter deterministically across all worker counts (falling back serially if the 4-pairs-per-vertex or 64-color budget is exceeded).
- **Surface & swept local-collider self-collision**: Multilayer cloth and `enable_surface_self_collision` assets run a separate vertex-vs-triangle pass (traversing a preallocated BVH4 in ascending vertex order for oversized triangles). Solid local spheres, capsules, and tapered capsules switch to swept support planes when relative endpoint travel exceeds half the combined minimum radius in a substep.

## Reproducibility, section-framed storage, and errors

Immutable assets own greedy color batches, and the distance kernel uses the host SIMD mode with masked tails and worker-local staging to commit each color in stable row order. `InlineScheduler` and a warmed `ResidentThreadPool` reuse all simulation storage with zero steady-state heap allocations.

- **Section-framed binary snapshots**: Each controller fingerprints its rest geometry, solver configuration, and world precision. Its binary snapshot state uses a canonical section bitmask—a fixed base record (header, base particles, skinned targets) followed only by active optional sections (tears, local space, Cosserat rods, local colliders, wind zones, LOD, plasticity, vertex-split topology, animation targets, and frame metadata)—with worst-case capacity reserved upfront so section transitions never reallocate.
- **Origin shifts, hashing & `f64-world`**: Forward the same delta to `shift_origin` on the host world and every participant, include each participant's `encode_deterministic` output when hashing the scene, and use `SoftBodyController3dF64` when `f64-world` is enabled.

### Errors

Fallible builders, runtime setters, raycasts, and step methods return `PhysicsError`:

- `PhysicsError::NonFinite` on `NaN` or infinite positions, velocities, rotations, wind, or material parameters.
- `PhysicsError::InvalidParameter` on out-of-range counts, negative compliance/friction, degenerate geometry, duplicate same-tick `prepare_step`, or forged/mismatched snapshot payloads.
- `PhysicsError::InvalidHandle` when attaching particles to an invalid or removed rigid body.

## Cargo features

| Feature | Effect |
| --- | --- |
| `std` (default) | Enable native runtime SIMD detection and standard library support. |
| `f64-world` | Add `SoftBodyController3dF64` with double-precision world translations. |
| `glam` | Forward `glam` math conversions through `baryx-3d` and foundation crates. |
| `bytemuck` | Forward `bytemuck` `Pod`/`Zeroable` derives on core math types. |
| `serde` | Forward `#![no_std]` zero-allocation `serde` serialization on `verim` math types. |

Run `cargo nextest run --locked -p baryx-softbody --all-features` for analytical, contact, hair, cloth, tearing, rollback, allocation, and scheduler tests.
