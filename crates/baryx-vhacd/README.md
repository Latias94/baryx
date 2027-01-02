# baryx-vhacd

Cook triangle meshes into reusable `baryx_geom3d::ConvexHull3d` collision assets using pure Rust (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`). It depends only on `baryx-foundation` and `baryx-geom3d` and is re-exported as `baryx::vhacd` when the `vhacd` feature is enabled. Because cooking allocates, run it in an offline asset pipeline rather than inside the simulation step.

## Cooking a mesh

```rust
use baryx_foundation::{error::PhysicsError, math::Vec3};
use baryx_vhacd::{VhacdOutput, VhacdParams, decompose_mesh};

fn cook(vertices: &[Vec3], faces: &[[u32; 3]]) -> Result<VhacdOutput, PhysicsError> {
    let params = VhacdParams {
        resolution: 48,
        max_voxels: 48 * 48 * 48,
        max_convex_hulls: 12,
        ..Default::default()
    };
    decompose_mesh(vertices, faces, &params)
}
```

For a cooked `TriMesh3d`, call `decompose_trimesh(&mesh, &params)` to read compacted triangles while ignoring adjacency ghosts. Both entry points validate parameters and preserve the mesh's local coordinates so all resulting hulls share one transform (`Shape3d::ConvexHull(hull.into())`).

## Choosing settings

| Parameter | Default | Accepted values and effect |
| --- | --- | --- |
| `mode` | `Voxel` | `Voxel` (classic voxel-guided VHACD) or `MeshCut` (CoACD-style direct 3D mesh cutting with Hausdorff/Rv concavity and deterministic SplitMix64 MCTS lookahead). |
| `resolution` | 40 | 16–128 cells on the longest axis (`Voxel` mode). A cube uses 64,000 cells by default. |
| `max_voxels` | 2,097,152 | 1–2,097,152. Caps the whole grid, including empty space. |
| `max_convex_hulls` | 16 | 1–256. A low limit can bridge gaps between islands. |
| `concavity` | 0.0025 | 0–1. Per-part stopping threshold relative to the original digital convex volume (`Voxel` mode). |
| `max_recursion_depth` | 10 | 0–16. Zero keeps the initial components before merging. |
| `min_edge_length` | 2 | 1–128. Minimum projected span of either child in cells (`Voxel` mode). |
| `max_vertices_per_hull` | 32 | 4–128. Enforced via conservative outer simplification so input geometry stays enclosed. |
| `enforce_fast_sat_tier` | `true` | Enforce `HullDispatchTier::FastSimdSat` (`V, F, E <= 128`) on every cooked hull even when `max_vertices_per_hull > 44`. |
| `fill_mode` | `FloodFill` | `FloodFill` (padded exterior flood), `SurfaceOnly` (26-connected shell), or `RaycastParity` (3-axis odd-even voting tolerant to pinhole cracks). |
| `shrink_wrap` | `false` | Project hull corners onto each part's clipped triangle surface within one cell diagonal, guarded against slab escape and volume blowup/collapse. |
| `convex_radius` | 0 | Finite nonnegative contact margin in input units. Excluded from mass. |
| `mcts_iterations` | 48 | 1–512. Bounded deterministic MCTS lookahead iterations per split step (`MeshCut` mode). |
| `mcts_max_depth` | 3 | 1–6. Maximum MCTS lookahead depth (`MeshCut` mode). |
| `hausdorff_threshold` | 0.05 | 0–1. Normalized two-sided Hausdorff / `Rv` concavity stopping threshold (`MeshCut` mode). |

Additional pipeline APIs:

- `decompose_mesh_with_observer` / `decompose_trimesh_with_observer`: monotonic `[0.0, 1.0]` progress across `VhacdStage` and cooperative cancellation (`Ok(None)` when `VhacdObserver::on_progress` returns `false`).
- `CookedCompoundBlob` / `encode_cooked_hulls` / `decode_cooked_hulls`: versioned `BARYXVHC` v1 little-endian binary cache with trailing 32-byte BLAKE3 integrity checksum, safe-default `BinaryLimits` (`decode_with_limits` / `from_bytes_with_limits` / `decode_bytes_with_limits` / `decode_cooked_hulls_with_budget`, plus `*_unchecked` for trusted assets), and zero-panic bounded fallible decoding.
- `sanitize_mesh`: deterministic `O(N log N)` spatial-grid vertex welding, degenerate/duplicate triangle removal, and boundary/non-manifold/T-junction diagnostics (`MeshDiagnostics`).

## Direct mesh cutting (`DecomposeMode::MeshCut`)

Set `VhacdParams { mode: DecomposeMode::MeshCut, ..Default::default() }` for CoACD-style direct 3D surface decomposition without voxel staircase artifacts:

- **When to choose `MeshCut` vs `Voxel`**: Prefer `MeshCut` for thin architectural shells, sharp hard-surface cutouts, doorways, or meshes where preserving original surface planes matters; prefer `Voxel` (the default) for heavily non-manifold or self-intersecting game art or when `FillMode::RaycastParity` repair of pinholes is needed.
- **Deterministic MCTS lookahead**: Evaluates candidate cutting planes with boundary-preserving two-sided Hausdorff / `Rv` concavity (`hausdorff_threshold`) and bounded deterministic SplitMix64 MCTS lookahead (`mcts_iterations`, `mcts_max_depth`), producing bit-identical hulls across platforms.
- **Output metadata**: `MeshCut` skips grid rasterization (`voxel_count = 0`, `grid_dims = [0, 0, 0]`, `voxel_size = 0.0`) and reports worst-part normalized concavity in `total_concavity`, while still enforcing `max_convex_hulls`, `max_vertices_per_hull`, and `enforce_fast_sat_tier`.

## Safe-default `BinaryLimits` on `CookedCompoundBlob`

All untrusted `CookedCompoundBlob` decode entry points (`decode`, `decode_bytes`, `from_bytes`, `decode_cooked_hulls`) apply `BinaryLimits::default()` via cumulative `BinaryBudget` charging across `TotalBytes`, `Shapes` (hulls), `Vertices`, and triangulated polygon `Triangles` **before** allocating per-hull buffers:

- Use `decode_with_limits` / `from_bytes_with_limits` / `decode_bytes_with_limits` (or `decode_cooked_hulls_with_budget` across multiple archives) to customize ceilings.
- Use `decode_unchecked` / `from_bytes_unchecked` / `decode_bytes_unchecked` only for trusted local assets (wire structure, BLAKE3 checksum, and topology validation remain active).
- Overruns return `PhysicsError::BinaryLimitExceeded { kind, limit, requested }`.

Fast SAT requires at most 128 vertices, 128 faces, and 128 undirected edges. With `enforce_fast_sat_tier: true` (the default), every cooked hull is simplified conservatively from the outside until all three Euler caps satisfy `FastSimdSat`; set `enforce_fast_sat_tier: false` to opt into `HullDispatchTier::LargeGjkEpa` for high-vertex convex shells.

## How the approximation works

1. **Canonicalization & PCA frame**: Validate indices, drop zero-area slivers, and canonically sort surviving triangles for permutation and winding invariance. Adopt a deterministic 3×3 symmetric Jacobi PCA frame whenever it tightens the AABB, and use an anisotropic voxel grid when the aspect ratio exceeds `8:1`.
2. **Grid rasterization**: Rasterize triangles in the local grid frame using `FloodFill` (one-cell exterior sentinel ring flooded uniformly), `SurfaceOnly` (26-connected intersected shell), or `RaycastParity` (3-axis Simulation-of-Simplicity majority vote tolerant to pinhole cracks).
3. **Component labeling**: Label connected components (pre-clustering `> 64` islands deterministically along a 3D Morton curve) and associate each triangle with its component.
4. **Recursive splitting**: Split the highest-error part across `[X, Y, Z, pca1, pca2, pca3]` (plus 45° symmetry bisectors on eigenvalue ties) up to `2 * max_convex_hulls`, clipping exact mesh polygons and recording half-space slabs.
5. **Neighborhood merging**: Greedily merge spatially neighboring parts (`K` closest AABBs plus touching pairs) down to `<= max_convex_hulls`.
6. **Conservative hull cooking**: Cook each part via exact `f64` half-space clipping and outward-pushed vertex hulls (picking the tighter conservative bound), optional `[0.5x, 1.05x]` volume- and slab-guarded `shrink_wrap`, and sliver absorption into the nearest neighbor.

## Limits and errors

Input limits are 1,048,576 vertices and 1,048,576 triangles; disconnected island counts above 64 are pre-clustered spatially rather than failing.

- `NonFinite` covers NaN or infinite coordinates and parameters.
- `InvalidParameter` covers out-of-range settings and invalid indices.
- `CapacityExceeded` covers input vertex/triangle and grid budget overruns.
- `BinaryLimitExceeded` covers `CookedCompoundBlob` resource limit overruns (`max_total_bytes`, `max_shapes`, `max_vertices`, `max_triangles`).
- `BinarySchema` / `BinaryChecksum` / `BinaryMalformed` cover invalid `BARYXVHC` headers, tampered BLAKE3 digests, and truncated or inconsistent binary payloads.
- `DegenerateShape` covers empty input, meshes where zero valid triangles survive, flat solid bounds, and meshes that cannot form any cookable volume.

## Cargo features

| Feature | Effect |
| --- | --- |
| `std` (default) | Enable native runtime SIMD detection and standard library support. |
| `glam` | Provide component conversions at the math boundary. |
| `bytemuck` | Implement `Pod` and `Zeroable` for supported plain data types. |
| `serde` | Enable `no_std` zero-allocation `Serialize`/`Deserialize` on math types. |
