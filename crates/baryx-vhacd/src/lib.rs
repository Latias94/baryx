//! Deterministic offline approximate convex decomposition for Baryx 3D.
//!
//! Cook an indexed triangle soup with [decompose_mesh] or reuse a [TriMesh3d]
//! with [decompose_trimesh]. All solids share the input coordinate system.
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

#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(html_logo_url = "https://frankorz.com/baryx/mark.svg")]
#![doc(html_favicon_url = "https://frankorz.com/baryx/mark.svg")]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

mod components;
mod concavity;
mod hull;
mod input;
mod merge;
mod output;
mod pca;
mod split;
mod voxelize;

use alloc::vec::Vec;
use baryx_foundation::{error::PhysicsError, math::Vec3};
use baryx_geom3d::{ConvexHull3d, TriMesh3d};

/// Treatment of cells untouched by triangles.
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

/// Cooking limits and approximation policy. Both entry points call
/// [Self::validate] before allocating the grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VhacdParams {
    /// Cells along the longest axis, 16..=128. Default 40 (64,000 for a cube).
    pub resolution: u32,
    /// Hard limit on the product of grid dimensions, 1..=2,097,152 (default maximum).
    pub max_voxels: usize,
    /// Output solid limit, 1..=256. Default 16.
    pub max_convex_hulls: usize,
    /// Stop at this fraction of the original digital convex volume, 0..=1 (default 0.0025).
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
    /// Interior classification policy. Defaults to [FillMode::FloodFill].
    pub fill_mode: FillMode,
    /// Project hull corners onto each part's clipped triangle surface within one cell
    /// diagonal, guarded against cross-gap jumps and volume distortion. Disabled by default.
    pub shrink_wrap: bool,
    /// Finite, nonnegative collision margin (default zero). Excluded from mass and volume.
    pub convex_radius: f32,
}

impl Default for VhacdParams {
    fn default() -> Self {
        Self {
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
        }
    }
}

/// Cooked geometry and statistics in lexicographic order of first occupied cell.
#[derive(Clone, Debug)]
pub struct VhacdOutput {
    /// Immutable core solids with the requested spherical collision margin.
    pub hulls: Vec<ConvexHull3d>,
    /// Number of occupied cells after filling.
    pub voxel_count: usize,
    /// Grid dimensions in local XYZ order, without padding.
    pub grid_dims: [u32; 3],
    /// Longest cell edge length in input units (exact cube side for isotropic grids).
    pub voxel_size: f32,
    /// Sum of cooked core volumes in cubic input units (overlaps count twice).
    pub total_volume: f64,
    /// Missing cell count in final digital convex envelopes divided by the
    /// unsplit digital convex volume, before thinning or snapping.
    pub total_concavity: f64,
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
    let mesh = input::Mesh::new(vertices, indices, params)?;
    let grid = voxelize::rasterize(&mesh, params)?;
    let diagonal = params.fill_mode == FillMode::SurfaceOnly;
    let (islands, cell_to_island) = components::label(grid, mesh.dims, diagonal);
    if islands.is_empty() {
        return Err(PhysicsError::DegenerateShape);
    }

    let island_tris = voxelize::assign_triangles(&mesh, &cell_to_island, islands.len());

    // Pre-cluster massive island counts only when they exceed both the user's hull
    // budget and the work cap so distinct islands within budget stay unmerged and
    // remain eligible for recursive concave splitting.
    let precluster_gate = params.max_convex_hulls.max(64);
    let precluster_target = if params.max_convex_hulls <= 1 {
        1
    } else {
        (2 * params.max_convex_hulls).min(128)
    };
    let was_preclustered = islands.len() > precluster_gate && islands.len() > precluster_target;
    let (islands, island_tris) = if was_preclustered {
        components::precluster_morton(islands, island_tris, precluster_target)
    } else {
        (islands, island_tris)
    };

    let mut parts: Vec<_> = islands
        .into_iter()
        .zip(island_tris)
        .map(|(cells, tris)| {
            let polys = tris
                .into_iter()
                .map(|t| alloc::vec![t[0], t[1], t[2]])
                .collect();
            concavity::Part::new(cells, 0, polys, Vec::new())
        })
        .collect();
    let total = concavity::total_volume(&parts);
    if total == 0 {
        return Err(PhysicsError::DegenerateShape);
    }

    if !was_preclustered && params.max_convex_hulls > 1 && params.max_recursion_depth > 0 {
        let over_split_cap = (2 * params.max_convex_hulls).min(256);
        let has_concave = parts
            .iter()
            .any(|p| p.error() as f64 / total as f64 > params.concavity);
        // When initial islands exceed the over-split budget and concave islands need
        // decomposition, pre-merge excess islands so splitting has headroom.
        if has_concave && parts.len() > over_split_cap {
            merge::reduce_to(&mut parts, params.max_convex_hulls);
        }
        split::refine(&mut parts, total, &mesh, params);
    }
    merge::reduce(&mut parts, total, params);
    output::cook(parts, total, &mesh, params)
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
