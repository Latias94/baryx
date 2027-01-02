# baryx-geom3d

Stateless, deterministic 3D collision geometry, narrowphase contact generation, spatial queries, and cooked mesh interchange for Baryx. The crate is `#![no_std]` + `alloc`, enforces `#![forbid(unsafe_code)]`, and depends only on `baryx-foundation` (`verim` math + BVH4).

Use `baryx-geom3d` standalone when you need bit-exact raycasts, shape casts, point projections, submerged-volume hydrostatics, or mesh cooking without a rigid-body simulation world.

## Shapes & capabilities

- **Convex solids**: `Sphere3d`, `Box3d`, `Capsule3d`, `TaperedCapsule3d`, `Cylinder3d` (with rounded-rim `Cylinder3d::rounded_support` -> `RoundedCylinder3d`), `TaperedCylinder3d`, and `ConvexHull3d` (auto-dispatched between 8-bit `FastSimdSat` and `LargeGjkEpa` backends), plus `HalfSpace3d`, `EmptyShape3d`, `ScaledShape3d`, `OffsetCenterOfMassShape3d`, and refittable `MutableCompoundShape3d`.
- **Surfaces & mutable terrain**: `TriMesh3d` with ActiveEdges ghost-edge suppression and `triangle_by_subshape` / `surface_by_subshape` triangle lookup, `HeightField3d` with localized `try_modify_samples` BVH4 refits, and `VoxelGrid3d` with localized `try_modify_cells` BVH4 refits.
- **Queries & picking**: `collide_shapes_3d`, `raycast_shape_3d`, `shape_cast_3d`, `try_project_point_3d`, `shape_distance_3d`, `TriangleBvh3d`, `StaticScene3d`, `get_triangles_in_aabb_3d`, and `split_mesh_by_plane_3d`.
- **Hydrostatics**: `FluidPlane3d`, `submerged_volume_3d`, and large-coordinate `submerged_volume_relative_3d` (exact analytical/clipped volume and center of buoyancy).
- **Cooked mesh interchange (`BARYXMSH` v1)**: `CookedMeshBlob` stores little-endian geometry, welded vertex fans, and quantized BVH4 packets with a BLAKE3 checksum, plus optional `HALO` and `MATI` sections. The loader applies default `BinaryLimits` and cumulative budgets via `CookedMeshBlob::load_bytes_with_budget` / `load_embedded_bytes_with_budget`.

## Quickstart

```rust
use baryx_foundation::math::{Transform3, Vec3};
use baryx_geom3d::{Shape3d, Sphere3d, point_in_shape_3d};

let sphere = Shape3d::Sphere(Sphere3d::try_new(1.0).unwrap());
assert!(point_in_shape_3d(&sphere, Transform3::IDENTITY, Vec3::X));
assert!(!point_in_shape_3d(&sphere, Transform3::IDENTITY, Vec3::X * 2.0));
```

## Cargo features

| Feature | Effect |
| --- | --- |
| `std` (default) | Enable native runtime SIMD detection and standard library support. |
| `glam` | Provide component conversions at the math boundary. |
| `bytemuck` | Implement `Pod` and `Zeroable` for supported plain data types. |
| `serde` | Enable `no_std` zero-allocation `Serialize`/`Deserialize` on math types. |
