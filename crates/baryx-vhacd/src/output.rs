use crate::{
    ConvexHull3d, PhysicsError, Vec3, VhacdOutput, VhacdParams, concavity::Part, hull::Envelope,
    input::Mesh,
};
use alloc::vec::Vec;
use baryx_foundation::math::{DVec3, flush_subnormal_f32};

// Integrate in a translated frame to keep small volumes accurate far from
// the origin. The unit-density mass cached by the runtime is rounded to f32.
fn volume(hull: &ConvexHull3d) -> f64 {
    let origin = DVec3::from(hull.vertices()[0]);
    let mut sum = 0.0;
    for face in hull.faces() {
        let mut edge = face.first_edge;
        let mut next = || {
            let e = hull.half_edges()[edge as usize];
            edge = e.next;
            DVec3::from(hull.vertices()[e.origin as usize]) - origin
        };
        let a = next();
        let mut b = next();
        for _ in 2..face.edge_count {
            let c = next();
            sum += a.dot(b.cross(c));
            b = c;
        }
    }
    sum / 6.0
}

fn snap(p: Vec3, mesh: &Mesh<'_>) -> Vec3 {
    let point = DVec3::from(p);
    let mut limit = 3.0 * mesh.size * mesh.size;
    let mut nearest = p;
    let start = mesh
        .sources
        .partition_point(|v| (v.x as f64) < point.x - 2.0 * mesh.size);
    for &v in &mesh.sources[start..] {
        if v.x as f64 > point.x + 2.0 * mesh.size {
            break;
        }
        let distance = (DVec3::from(v) - point).length_squared();
        if distance < limit {
            nearest = v;
            limit = distance;
        }
    }
    nearest
}

fn solid(
    hull: Envelope,
    mesh: &Mesh<'_>,
    params: &VhacdParams,
) -> Result<ConvexHull3d, PhysicsError> {
    let radius = flush_subnormal_f32(params.convex_radius);
    let points: Vec<_> = hull
        .into_corners(params.max_vertices_per_hull)
        .into_iter()
        .map(|p| {
            (mesh.origin + DVec3::from_array(p.map(f64::from)) * mesh.size)
                .sub_to_f32(DVec3::ZERO)
                .flush_subnormal()
        })
        .collect();
    if params.shrink_wrap {
        let snapped: Vec<_> = points.iter().map(|&p| snap(p, mesh)).collect();
        if let Ok(h) = ConvexHull3d::try_from_points(&snapped, radius) {
            return Ok(h);
        }
    }
    ConvexHull3d::try_from_points(&points, radius)
}

pub(crate) fn cook(
    parts: Vec<Part>,
    total: usize,
    mesh: &Mesh<'_>,
    params: &VhacdParams,
) -> Result<VhacdOutput, PhysicsError> {
    let mut hulls = Vec::with_capacity(parts.len());
    let mut voxel_count = 0;
    let mut error = 0;
    let mut total_volume = 0.0;
    for part in parts {
        voxel_count += part.cells.len();
        error += part.error();
        let hull = solid(part.hull, mesh, params)?;
        total_volume += volume(&hull);
        hulls.push(hull);
    }
    Ok(VhacdOutput {
        hulls,
        voxel_count,
        grid_dims: mesh.dims,
        voxel_size: mesh.size as f32,
        total_volume,
        total_concavity: error as f64 / total as f64,
    })
}
