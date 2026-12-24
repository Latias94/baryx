# baryx-vhacd

Cook triangle meshes into reusable `baryx_geom3d::ConvexHull3d` collision assets.
The crate uses pure Rust, `no_std` and `alloc`. It depends only on Baryx foundation
and geometry. Cooking allocates and belongs in an asset pipeline, outside the
simulation step. The Baryx facade re-exports this crate as `baryx::vhacd` with
the `vhacd` feature enabled.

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

For a cooked `TriMesh3d`, call `decompose_trimesh(&mesh, &params)`. It reads the
compacted triangles and ignores adjacency ghosts. Both entry points validate
parameters. Each hull retains the mesh's local coordinates, so all children can
share the same transform. Use `Shape3d::ConvexHull(hull.into())` for queries.

## Choosing settings

| Parameter | Default | Accepted values and effect |
| --- | --- | --- |
| `resolution` | 40 | 16–128 cells on the longest axis. A cube uses 64,000 cells by default. |
| `max_voxels` | 2,097,152 | 1–2,097,152. Caps the whole grid, including empty space. |
| `max_convex_hulls` | 16 | 1–256. A low limit can bridge gaps between islands. |
| `concavity` | 0.0025 | 0–1. Per-part stopping threshold relative to the original digital convex volume. |
| `max_recursion_depth` | 10 | 0–16. Zero keeps the initial components before merging. |
| `min_edge_length` | 2 | 1–128. Minimum projected span of either child in cells. |
| `max_vertices_per_hull` | 32 | 4–128. Lower values reduce detail and can cut off corners. |
| `fill_mode` | `FloodFill` | Fill sealed regions, including enclosed voids. Use `SurfaceOnly` for open meshes. |
| `shrink_wrap` | false | Snap to the nearest referenced vertex within one voxel diagonal. Failed cooks retry with grid corners. |
| `convex_radius` | 0 | Finite nonnegative contact margin in input units. Excluded from mass. |

Fast SAT requires at most 128 vertices, 128 faces and 128 undirected edges.
The default vertex budget guarantees all three. Larger budgets can produce
`HullDispatchTier::LargeGjkEpa`. Check `hull.tier()` when choosing a budget.

## How the approximation works

1. Compute the referenced bounds and center a cubic-cell grid around them.
   Test each triangle against candidate boxes on all 13 SAT axes. Touching
   counts as intersection, so features narrower than a cell may close up.
2. In solid mode, flood exterior empty cells from all six sides. Label occupied
   components with the same fixed neighbor order (−X, +X, −Y, +Y, −Z, +Z).
3. Extract row endpoints, take planar convex boundaries and build the spatial
   envelope with integer predicates. Count lattice centers inside the convex
   hull of occupied centers by clipping integer scanlines. This avoids charging
   a convex sphere for the staircase along its voxel boundary.
4. Split the highest-error part first. Test axis-aligned cuts and a principal
   direction from fixed-count covariance power iteration. Candidate planes
   sample quartiles and sharp changes in cross-section. Ties use score bits,
   axis and plane index. Greedy merges minimize added error with stable pair
   indices until the count fits and no increase below half the threshold remains.
5. Start with a tetrahedron and add farthest exterior corners up to the vertex
   budget. Optionally snap, then cook with `ConvexHull3d::try_from_points`.
   Output order follows the lexicographically first occupied XYZ cell per part.

`voxel_count` counts occupied cells after filling. For a set of occupied cells
`S`, let `H(S)` count lattice centers inside its digital convex envelope.
`total_concavity` is the sum of `H(part) - occupied(part)` divided by `H(all)`.
It measures the partition before vertex reduction and snapping. Zero means no
missing cell centers at this resolution. It does not certify exact mesh coverage.
`total_volume` integrates the final polyhedral cores in `f64` using translated
face triangles. Overlaps contribute to each core separately.

## Limits and errors

The grid budget is checked before rasterization. A grid uses one byte per cell
plus a three-byte-per-cell flood queue. Additional storage covers input vertices,
partitions, boundary geometry and a bounded pair-cost table. Input limits are
1,048,576 vertices, 1,048,576 triangles and 512 connected components.

- `NonFinite` covers NaN or infinite coordinates and parameters.
- `InvalidParameter` covers out-of-range settings and invalid indices.
- `CapacityExceeded` covers input, component and grid budget overruns.
- `DegenerateShape` covers empty input, zero-area triangles, flat solid bounds
  and rejected solids. Geometry requires a minimum thickness of 0.005 input
  units. For a thin open sheet, choose a voxel size that meets this limit.
