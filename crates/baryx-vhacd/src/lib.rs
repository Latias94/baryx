//! Deterministic offline approximate convex decomposition for Baryx 3D.
//!
//! Cook an indexed triangle soup with [decompose_mesh] or reuse a [TriMesh3d]
//! with [decompose_trimesh]. Use [decompose_mesh_with_observer] for monotonic progress
//! tracking and cooperative cancellation, [sanitize_mesh] for deterministic topology
//! welding and diagnostics, and [CookedCompoundBlob] for `BARYXVHC` v1 BLAKE3-authenticated
//! binary caching. All solids share the input coordinate system.
//!
//! ```
//! use baryx_foundation::math::Vec3;
//! use baryx_vhacd::{decompose_mesh, FillMode, VhacdParams};
//! let params = VhacdParams { fill_mode: FillMode::SurfaceOnly, ..Default::default() };
//! let sheet = [Vec3::ZERO, Vec3::X, Vec3::Y];
//! let output = decompose_mesh(&sheet, &[[0, 1, 2]], &params)?;
//! assert_eq!(output.grid_dims[2], 1);
//! # Ok::<(), baryx_foundation::error::PhysicsError>(())
//! ```
//!
//! Direct mesh cutting ([DecomposeMode::MeshCut]), topology sanitization ([sanitize_mesh]),
//! and authenticated binary caching ([CookedCompoundBlob]):
//!
//! ```
//! use baryx_foundation::math::Vec3;
//! use baryx_vhacd::{
//!     CookedCompoundBlob, DecomposeMode, SanitizeParams, VhacdParams, decompose_mesh,
//!     sanitize_mesh,
//! };
//! let v = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z];
//! let t = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 2, 3]];
//! let (sv, st, diag) = sanitize_mesh(&v, &t, &SanitizeParams::default())?;
//! assert_eq!(diag.output_triangles, 4);
//! let out = decompose_mesh(&sv, &st, &VhacdParams { mode: DecomposeMode::MeshCut, ..Default::default() })?;
//! let blob = CookedCompoundBlob::encode(&out)?;
//! let roundtrip = blob.decode()?;
//! assert_eq!(out.hulls.len(), roundtrip.hulls.len());
//! # Ok::<(), baryx_foundation::error::PhysicsError>(())
//! ```
//!
//! ## Cargo features
//!
//! | Feature | Effect |
//! | --- | --- |
//! | `std` (default) | Enable native runtime SIMD detection and standard library support. |
//! | `glam` | Provide component conversions at the math boundary. |
//! | `bytemuck` | Implement `Pod` and `Zeroable` for supported plain data types. |
//! | `serde` | Enable `no_std` zero-allocation `Serialize`/`Deserialize` on math types. |
//!
//! [Guide](https://frankorz.com/baryx/) | [Workspace architecture](https://github.com/Latias94/baryx/blob/main/ARCHITECTURE.md)

#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(html_logo_url = "https://frankorz.com/baryx/mark.svg")]
#![doc(html_favicon_url = "https://frankorz.com/baryx/mark.svg")]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

mod bvh;
mod cache;
mod components;
mod concavity;
mod fracture_cache;
mod hull;
mod input;
mod merge;
mod mesh_cut;
mod neighbors;
mod observer;
mod output;
mod pca;
use baryx_geom3d::quickhull;
mod sanitize;
mod split;
mod voxelize;

use alloc::vec::Vec;
use baryx_foundation::{error::PhysicsError, math::Vec3};
use baryx_geom3d::{ConvexHull3d, TriMesh3d};

pub use baryx_foundation::binary::{BinaryBudget, BinaryLimits};
pub use cache::{
    COOKED_COMPOUND_MAGIC, COOKED_COMPOUND_VERSION, CookedCompoundBlob, decode_cooked_hulls,
    decode_cooked_hulls_unchecked, decode_cooked_hulls_with_budget,
    decode_cooked_hulls_with_limits, encode_cooked_hulls,
};
pub use fracture_cache::{
    COOKED_FRACTURE_MAGIC, COOKED_FRACTURE_VERSION, CookedFractureBlob, CookedFractureBond,
    CookedFractureChunk, build_fracture_blob_from_hulls,
};
pub use observer::{VhacdObserver, VhacdStage};
pub use sanitize::{MeshDiagnostics, SanitizeParams, SanitizedMesh, sanitize_mesh};

/// Decomposition algorithm strategy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DecomposeMode {
    /// Voxel-grid rasterization, connected components, and voxel-guided splitting (classic VHACD).
    #[default]
    Voxel,
    /// Direct 3D mesh-surface cutting with boundary-preserving Hausdorff concavity and bounded
    /// deterministic MCTS lookahead (CoACD-style).
    MeshCut,
}

/// Treatment of cells untouched by triangles in [`DecomposeMode::Voxel`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FillMode {
    /// Fill all regions unreachable from the outside, including sealed cavities.
    #[default]
    FloodFill,
    /// Keep only intersected cells. Axis-aligned sheets acquire one cell of thickness.
    SurfaceOnly,
    /// Classify cell centers by 3-axis odd-even ray parity voting. Tolerates small
    /// pinhole cracks and non-manifold seams without leaking into hollow shells.
    RaycastParity,
}

/// Cooking limits and approximation policy. All entry points call
/// [Self::validate] before allocating scratch or grids.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VhacdParams {
    /// Decomposition pipeline mode. Defaults to [`DecomposeMode::Voxel`].
    pub mode: DecomposeMode,
    /// Cells along the longest axis in voxel mode, 16..=128. Default 40 (64,000 for a cube).
    pub resolution: u32,
    /// Hard limit on the product of grid dimensions, 1..=2,097,152 (default maximum).
    pub max_voxels: usize,
    /// Output solid limit, 1..=256. Default 16.
    pub max_convex_hulls: usize,
    /// Stop at this fraction of the original digital convex volume in voxel mode, 0..=1 (default 0.0025).
    pub concavity: f64,
    /// Maximum binary split depth, 0..=16 (default 10). Zero disables splitting.
    pub max_recursion_depth: u32,
    /// Minimum child span along a split axis in cells, 1..=128 (default 2).
    pub min_edge_length: u32,
    /// Vertex limit per solid, 4..=128. Default 32.
    /// Combined with [Self::enforce_fast_sat_tier], hulls are simplified conservatively
    /// from the outside to stay within the requested budget.
    pub max_vertices_per_hull: usize,
    /// Enforce [baryx_geom3d::HullDispatchTier::FastSimdSat] (`V, F, E <= 128`) on every
    /// cooked hull by iteratively simplifying outer supporting planes when needed.
    /// Defaults to `true`.
    pub enforce_fast_sat_tier: bool,
    /// Interior classification policy for [`DecomposeMode::Voxel`]. Defaults to [FillMode::FloodFill].
    pub fill_mode: FillMode,
    /// Project hull corners onto each part's clipped triangle surface within one cell
    /// diagonal, guarded against cross-gap jumps and volume distortion. Disabled by default.
    pub shrink_wrap: bool,
    /// Finite, nonnegative collision margin (default zero). Excluded from mass and volume.
    pub convex_radius: f32,
    /// Deterministic MCTS evaluation budget per cut step in [`DecomposeMode::MeshCut`], 1..=512 (default 48).
    pub mcts_iterations: u32,
    /// Maximum MCTS lookahead depth per cut step in [`DecomposeMode::MeshCut`], 1..=6 (default 3).
    pub mcts_max_depth: u32,
    /// Normalized Hausdorff/Rv concavity stopping threshold in [`DecomposeMode::MeshCut`], 0..=1 (default 0.05).
    pub hausdorff_threshold: f64,
}

impl Default for VhacdParams {
    fn default() -> Self {
        Self {
            mode: DecomposeMode::Voxel,
            resolution: 40,
            max_voxels: 128 * 128 * 128,
            max_convex_hulls: 16,
            concavity: 0.0025,
            max_recursion_depth: 10,
            min_edge_length: 2,
            max_vertices_per_hull: 32,
            enforce_fast_sat_tier: true,
            fill_mode: FillMode::FloodFill,
            shrink_wrap: false,
            convex_radius: 0.0,
            mcts_iterations: 48,
            mcts_max_depth: 3,
            hausdorff_threshold: 0.05,
        }
    }
}

/// Cooked geometry and statistics in deterministic canonical order.
#[derive(Clone, Debug)]
pub struct VhacdOutput {
    /// Immutable core solids with the requested spherical collision margin.
    pub hulls: Vec<ConvexHull3d>,
    /// Number of occupied cells after filling (`0` in [`DecomposeMode::MeshCut`]).
    pub voxel_count: usize,
    /// Grid dimensions in local XYZ order, without padding (`[0, 0, 0]` in [`DecomposeMode::MeshCut`]).
    pub grid_dims: [u32; 3],
    /// Longest cell edge length in input units (`0.0` in [`DecomposeMode::MeshCut`]).
    pub voxel_size: f32,
    /// Sum of cooked core volumes in cubic input units (overlaps count twice).
    pub total_volume: f64,
    /// Residual concavity metric (normalized digital volume error in [`DecomposeMode::Voxel`],
    /// or normalized worst-part Hausdorff/Rv concavity in [`DecomposeMode::MeshCut`]).
    pub total_concavity: f64,
}

fn decompose_voxel(
    vertices: &[Vec3],
    indices: &[[u32; 3]],
    params: &VhacdParams,
    tracker: &mut observer::ProgressTracker<'_>,
) -> Result<Option<VhacdOutput>, PhysicsError> {
    params.validate()?;
    if !tracker.report(0.0, VhacdStage::Sanitize) {
        return Ok(None);
    }
    let mesh = input::Mesh::new(vertices, indices, params)?;
    if !tracker.report(0.05, VhacdStage::Voxelize) {
        return Ok(None);
    }
    let (grid, gaps) = voxelize::rasterize(&mesh, params)?;
    if !tracker.report(0.25, VhacdStage::LabelIslands) {
        return Ok(None);
    }
    let diagonal = params.fill_mode == FillMode::SurfaceOnly;
    let (mut islands, cell_to_island) = components::label(grid, mesh.dims, diagonal);
    if islands.is_empty() {
        return Err(PhysicsError::DegenerateShape);
    }

    let island_tris = voxelize::assign_triangles(&mesh, &cell_to_island, islands.len());

    if !gaps.is_empty() {
        for cells in &mut islands {
            cells.retain(|&c| gaps.binary_search(&voxelize::index(c, mesh.dims)).is_err());
        }
    }
    let (islands, individual) = components::cluster_excess(
        islands.into_iter().zip(island_tris).collect(),
        params.max_convex_hulls,
        |(cells, _)| cells.len() as f64,
        |small, target| {
            let (cells, tris) = small.into_iter().unzip();
            let (groups, surfaces) = components::precluster_morton(cells, tris, target);
            groups.into_iter().zip(surfaces).collect()
        },
    );
    let mut parts: Vec<_> = islands
        .into_iter()
        .enumerate()
        .map(|(i, (cells, tris))| {
            let depth = if i < individual {
                0
            } else {
                params.max_recursion_depth
            };
            let polys = tris
                .into_iter()
                .map(|t| alloc::vec![t[0], t[1], t[2]])
                .collect();
            concavity::Part::new(cells, depth, polys, Vec::new())
        })
        .collect();
    let total = concavity::total_volume(&parts);
    if total == 0 {
        return Err(PhysicsError::DegenerateShape);
    }

    if !tracker.report(0.35, VhacdStage::Split) {
        return Ok(None);
    }

    if params.max_convex_hulls > 1 && params.max_recursion_depth > 0 {
        let over_split_cap = (2 * params.max_convex_hulls).min(256);
        let has_concave = parts
            .iter()
            .any(|p| p.error() as f64 / total as f64 > params.concavity);
        // When initial islands exceed the over-split budget and concave islands need
        // decomposition, pre-merge excess islands so splitting has headroom.
        if has_concave
            && parts.len() > over_split_cap
            && !merge::reduce_to(&mut parts, params.max_convex_hulls, mesh.scale, tracker)
        {
            return Ok(None);
        }
        if !split::refine(&mut parts, total, &mesh, params, tracker) {
            return Ok(None);
        }
    }

    if !tracker.report(0.75, VhacdStage::Merge) {
        return Ok(None);
    }
    if !merge::reduce(&mut parts, total, params, mesh.scale, tracker) {
        return Ok(None);
    }

    if !tracker.report(0.90, VhacdStage::Cook) {
        return Ok(None);
    }
    let mut result = output::cook(parts, total, &mesh, params, tracker)?;
    if let Some(output) = &mut result {
        output.voxel_count += gaps.len();
    }
    Ok(result)
}

/// Decomposes an indexed triangle soup with monotonic progress reporting and cooperative
/// cancellation. Winding and triangle order are immaterial.
///
/// Returns `Ok(None)` when `observer.on_progress(...)` returns `false`.
///
/// # Errors
/// Returns [PhysicsError::NonFinite] for non-finite data, [PhysicsError::InvalidParameter]
/// for invalid settings or indices, [PhysicsError::CapacityExceeded] for exceeded
/// budgets, and [PhysicsError::DegenerateShape] for empty, zero-area or uncookable geometry.
/// At most 1,048,576 vertices and 1,048,576 triangles are supported.
pub fn decompose_mesh_with_observer(
    vertices: &[Vec3],
    indices: &[[u32; 3]],
    params: &VhacdParams,
    observer: &mut dyn VhacdObserver,
) -> Result<Option<VhacdOutput>, PhysicsError> {
    let mut tracker = observer::ProgressTracker::new(observer);
    match params.mode {
        DecomposeMode::Voxel => decompose_voxel(vertices, indices, params, &mut tracker),
        DecomposeMode::MeshCut => mesh_cut::decompose(vertices, indices, params, &mut tracker),
    }
}

/// Decomposes an indexed triangle soup. Winding and triangle order are immaterial.
///
/// Zero-area sliver triangles are skipped; [PhysicsError::DegenerateShape] is returned
/// only when no valid triangles survive or no cookable volume can be formed.
///
/// # Errors
/// Returns [PhysicsError::NonFinite] for non-finite data, [PhysicsError::InvalidParameter]
/// for invalid settings or indices, [PhysicsError::CapacityExceeded] for exceeded
/// budgets, and [PhysicsError::DegenerateShape] for empty, zero-area or uncookable geometry.
/// At most 1,048,576 vertices and 1,048,576 triangles are supported.
pub fn decompose_mesh(
    vertices: &[Vec3],
    indices: &[[u32; 3]],
    params: &VhacdParams,
) -> Result<VhacdOutput, PhysicsError> {
    let mut noop = observer::NoopObserver;
    decompose_mesh_with_observer(vertices, indices, params, &mut noop)?
        .ok_or(PhysicsError::DegenerateShape)
}

/// Decomposes the compacted triangles of an existing mesh with progress and cancellation support.
/// Ghost faces are ignored.
///
/// # Errors
/// See [decompose_mesh_with_observer] for validation and cooking errors.
pub fn decompose_trimesh_with_observer(
    mesh: &TriMesh3d,
    params: &VhacdParams,
    observer: &mut dyn VhacdObserver,
) -> Result<Option<VhacdOutput>, PhysicsError> {
    decompose_mesh_with_observer(mesh.vertices(), mesh.indices(), params, observer)
}

/// Decomposes the compacted triangles of an existing mesh. Ghost faces are ignored.
///
/// # Errors
/// See [decompose_mesh] for validation and cooking errors.
pub fn decompose_trimesh(
    mesh: &TriMesh3d,
    params: &VhacdParams,
) -> Result<VhacdOutput, PhysicsError> {
    decompose_mesh(mesh.vertices(), mesh.indices(), params)
}
