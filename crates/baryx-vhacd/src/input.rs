use crate::{FillMode, PhysicsError, Vec3, VhacdParams, pca};
use PhysicsError::{CapacityExceeded, DegenerateShape, InvalidParameter, NonFinite};
use alloc::vec::Vec;
use baryx_foundation::math::{DMat3, DVec3, max_f64, min_f64};
use baryx_geom3d::{MAX_FAST_HULL_VERTICES, MIN_SHAPE_THICKNESS_3D};

impl VhacdParams {
    /// Checks scalar ranges and hard allocation limits independently of any mesh.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        if !self.concavity.is_finite()
            || !self.convex_radius.is_finite()
            || !self.hausdorff_threshold.is_finite()
        {
            return Err(NonFinite);
        }
        if !(16..=128).contains(&self.resolution)
            || !(1..=128 * 128 * 128).contains(&self.max_voxels)
            || !(1..=256).contains(&self.max_convex_hulls)
            || !(0.0..=1.0).contains(&self.concavity)
            || self.max_recursion_depth > 16
            || !(1..=128).contains(&self.min_edge_length)
            || !(4..=MAX_FAST_HULL_VERTICES).contains(&self.max_vertices_per_hull)
            || self.convex_radius < 0.0
            || !(1..=512).contains(&self.mcts_iterations)
            || !(1..=6).contains(&self.mcts_max_depth)
            || !(0.0..=1.0).contains(&self.hausdorff_threshold)
        {
            return Err(InvalidParameter);
        }
        Ok(())
    }
}

pub(crate) struct Mesh {
    pub local_tris: Vec<[DVec3; 3]>,
    pub frame_rot: DMat3,
    pub scale: f64,
    pub anisotropic: bool,
    pub origin: DVec3,
    pub cell_size: DVec3,
    pub dims: [u32; 3],
}

pub(crate) fn compare_vec3(a: &Vec3, b: &Vec3) -> core::cmp::Ordering {
    a.x.total_cmp(&b.x)
        .then(a.y.total_cmp(&b.y))
        .then(a.z.total_cmp(&b.z))
}

fn compare_tri(a: &[Vec3; 3], b: &[Vec3; 3]) -> core::cmp::Ordering {
    compare_vec3(&a[0], &b[0])
        .then_with(|| compare_vec3(&a[1], &b[1]))
        .then_with(|| compare_vec3(&a[2], &b[2]))
}

fn bounds_in_frame(tris: &[[Vec3; 3]], inv_rot: DMat3) -> (DVec3, DVec3) {
    let mut lo = DVec3::splat(f64::MAX);
    let mut hi = DVec3::splat(f64::MIN);
    for tri in tris {
        for &v in tri {
            let p = inv_rot * DVec3::from(v);
            lo = lo.min(p);
            hi = hi.max(p);
        }
    }
    (lo, hi)
}

fn box_measure(span: DVec3) -> (usize, f64) {
    let arr = span.to_array();
    let longest = max_f64(arr[0], max_f64(arr[1], arr[2]));
    let eps = 1.0e-9 * longest;
    let mut dim = 0usize;
    let mut prod = 1.0;
    for s in arr {
        if s > eps {
            dim += 1;
            prod *= s;
        }
    }
    (dim, prod)
}

/// Validates and canonicalizes input for both decomposition pipelines.
pub(crate) fn canonical_triangles(
    vertices: &[Vec3],
    indices: &[[u32; 3]],
) -> Result<Vec<[Vec3; 3]>, PhysicsError> {
    if vertices.is_empty() || indices.is_empty() {
        return Err(DegenerateShape);
    }
    if vertices.len() > 1 << 20 || indices.len() > 1 << 20 {
        return Err(CapacityExceeded);
    }
    if vertices.iter().any(|p| !p.is_finite()) {
        return Err(NonFinite);
    }
    let vertices: Vec<_> = vertices.iter().map(|v| v.flush_subnormal()).collect();

    // Validate every index first; gracefully skip zero-area sliver triangles.
    let mut valid_tris = Vec::with_capacity(indices.len());
    for &ids in indices {
        for i in ids {
            if i as usize >= vertices.len() {
                return Err(InvalidParameter);
            }
        }
        let mut triangle = ids.map(|i| vertices[i as usize]);
        triangle.sort_unstable_by(compare_vec3);
        let [a, b, c] = triangle.map(DVec3::from);
        if (b - a).cross(c - a).length_squared() > 0.0 {
            valid_tris.push(triangle);
        }
    }
    if valid_tris.is_empty() {
        return Err(DegenerateShape);
    }
    // Canonical triangle order + deduplication makes PCA, voxelization, RaycastParity,
    // and clipping strictly invariant to permutation, winding, and duplicate/double-sided exports.
    valid_tris.sort_unstable_by(compare_tri);
    valid_tris.dedup_by(|a, b| compare_tri(a, b).is_eq());
    Ok(valid_tris)
}

impl Mesh {
    pub fn new(
        vertices: &[Vec3],
        indices: &[[u32; 3]],
        params: &VhacdParams,
    ) -> Result<Self, PhysicsError> {
        params.validate()?;
        let valid_tris = canonical_triangles(vertices, indices)?;

        let (world_lo, world_hi) = bounds_in_frame(&valid_tris, DMat3::IDENTITY);
        let world_span = world_hi - world_lo;
        let world_longest = max_f64(world_span.x, max_f64(world_span.y, world_span.z));
        if world_longest <= 0.0 || !world_longest.is_finite() {
            return Err(DegenerateShape);
        }

        // Evaluate PCA/OBB principal frame; adopt it when it tightens the bounding box
        // or reveals lower-dimensional planarity of an obliquely oriented mesh.
        let pca_axes = pca::from_triangles(valid_tris.iter().map(|tri| tri.map(DVec3::from)));
        let pca_rot = pca_axes.rotation();
        let (pca_lo, pca_hi) = bounds_in_frame(&valid_tris, pca_rot.transpose());
        let pca_span = pca_hi - pca_lo;
        let (world_dim, world_meas) = box_measure(world_span);
        let (pca_dim, pca_meas) = box_measure(pca_span);

        let use_pca = pca_dim < world_dim || (pca_dim == world_dim && pca_meas < world_meas * 0.90);
        let (frame_rot, lo, span) = if use_pca {
            (pca_rot, pca_lo, pca_span)
        } else {
            (DMat3::IDENTITY, world_lo, world_span)
        };

        let longest = max_f64(span.x, max_f64(span.y, span.z));
        if longest <= 0.0 || !longest.is_finite() {
            return Err(DegenerateShape);
        }
        let flat_eps = 1.0e-11 * longest;
        let has_flat_axis = span.to_array().iter().any(|&s| s <= flat_eps);
        if params.fill_mode != FillMode::SurfaceOnly && has_flat_axis {
            return Err(DegenerateShape);
        }

        let res = params.resolution;
        let iso_size = longest / res as f64;
        let iso_dims = span.to_array().map(|s| {
            if s <= flat_eps {
                1
            } else {
                let scaled = s * res as f64;
                let whole = (scaled / longest) as u32;
                (whole + u32::from(scaled > whole as f64 * longest)).clamp(1, res)
            }
        });
        if iso_dims.iter().product::<u32>() as usize > params.max_voxels {
            return Err(CapacityExceeded);
        }

        let mut min_nonzero = longest;
        for s in span.to_array() {
            if s > flat_eps {
                min_nonzero = min_f64(min_nonzero, s);
            }
        }
        let aspect_ratio = longest / min_nonzero;
        let anisotropic = aspect_ratio > 8.0;

        let (dims, cell_size) = if !anisotropic {
            (iso_dims, DVec3::splat(iso_size))
        } else {
            // Distribute remaining voxel budget across thin positive axes and fit cell sizes
            // tightly to span[k] / dims[k] so thin beams and walls never bloat isotropically.
            let budget = params.max_voxels.min((res as usize).pow(3));
            let mut dims = iso_dims;
            let thin_cap = (res / 2).clamp(8, 24);
            loop {
                let prod = dims[0] as usize * dims[1] as usize * dims[2] as usize;
                let mut best_axis = None;
                let mut best_dim = u32::MAX;
                for k in 0..3 {
                    let s = span.to_array()[k];
                    if s <= flat_eps || dims[k] >= res {
                        continue;
                    }
                    // Allow thin axes up to thin_cap and medium axes up to res while
                    // keeping cell thickness >= MIN_SHAPE_THICKNESS_3D when possible.
                    let max_for_thickness = ((s / MIN_SHAPE_THICKNESS_3D as f64) as u32).max(1);
                    let cap = if s < longest * 0.125 {
                        thin_cap.min(max_for_thickness).max(iso_dims[k]).min(res)
                    } else {
                        res.min(max_for_thickness).max(iso_dims[k]).min(res)
                    };
                    if dims[k] >= cap {
                        continue;
                    }
                    let next_prod = prod / dims[k] as usize * (dims[k] as usize + 1);
                    if next_prod <= budget && dims[k] < best_dim {
                        best_dim = dims[k];
                        best_axis = Some(k);
                    }
                }
                if let Some(k) = best_axis {
                    dims[k] += 1;
                } else {
                    break;
                }
            }
            let size_arr = core::array::from_fn(|k| {
                let s = span.to_array()[k];
                if s <= flat_eps {
                    max_f64(iso_size, MIN_SHAPE_THICKNESS_3D as f64)
                } else {
                    s / dims[k] as f64
                }
            });
            (dims, DVec3::from_array(size_arr))
        };

        let origin = lo + (span - DVec3::from_array(dims.map(f64::from)) * cell_size) * 0.5;
        let inv_rot = frame_rot.transpose();
        let local_tris: Vec<[DVec3; 3]> = valid_tris
            .iter()
            .map(|tri| tri.map(|p| inv_rot * DVec3::from(p)))
            .collect();

        Ok(Self {
            local_tris,
            frame_rot,
            anisotropic,
            scale: max_f64(longest, 1.0e-15),
            origin,
            cell_size,
            dims,
        })
    }

    pub fn max_cell_size(&self) -> f64 {
        max_f64(
            self.cell_size.x,
            max_f64(self.cell_size.y, self.cell_size.z),
        )
    }

    pub fn to_grid(&self, p_local: DVec3) -> DVec3 {
        (p_local - self.origin) / self.cell_size
    }

    pub fn grid_corner_to_local(&self, corner: [i32; 3]) -> DVec3 {
        self.origin + DVec3::from_array(corner.map(f64::from)) * self.cell_size
    }
}
