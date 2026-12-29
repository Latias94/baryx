use super::*;

/// Deterministic spatial-hash self-collision with O(1) cell span lookup, 1-ring topological
/// neighbor exclusion (including dynamic split neighbors and fresh split siblings), and zero
/// steady-state allocations.
pub(super) fn self_contacts_spatial_hash<P>(
    a: &SoftBodyAsset3d,
    f: &mut Frame<P>,
    w: &[f32],
    grid: &mut SpatialHashGrid,
) {
    let n = f.active_particles;
    if n < 2 || a.max_radius <= 0.0 {
        return;
    }
    let torn = f
        .torn_edges
        .iter()
        .chain(&f.torn_faces)
        .any(|&word| word != 0);
    let cell_size = max_f32(2.0 * a.max_radius, 1e-4);
    let inv_cell = 1.0 / cell_size;
    grid.build(&f.x[..n], inv_cell);

    let split_dirty = f.split_dirty;
    let base_n = f.base_particles;
    let active_edges = f.active_edges;
    let base_edges = f.base_edges;
    let radii = if split_dirty {
        f.dyn_radii.as_slice()
    } else {
        a.radii.as_slice()
    };

    for i in 0..n {
        let pi = f.x[i];
        let cx = floor_cell_clamped(pi.x * inv_cell);
        let cy = floor_cell_clamped(pi.y * inv_cell);
        let cz = floor_cell_clamped(pi.z * inv_cell);
        let x_lo = (cx - 1).max(grid.min_cx);
        let x_hi = (cx + 1).min(grid.max_cx);
        let y_lo = (cy - 1).max(grid.min_cy);
        let y_hi = (cy + 1).min(grid.max_cy);
        let z_lo = (cz - 1).max(grid.min_cz);
        let z_hi = (cz + 1).min(grid.max_cz);
        if x_lo > x_hi || y_lo > y_hi || z_lo > z_hi {
            continue;
        }
        grid.visit_box([x_lo, y_lo, z_lo], [x_hi, y_hi, z_hi], |j| {
            if j <= i {
                return;
            }
            let sum = w[i] + w[j];
            if sum <= 0.0 {
                return;
            }
            let r = f.x[j] - f.x[i];
            let d = radii[i] + radii[j];
            if r.length_squared() >= d * d {
                return;
            }
            if are_self_collision_excluded(
                a,
                i,
                j,
                base_n,
                split_dirty,
                &f.split_parent,
                &f.dyn_edges,
                active_edges,
                base_edges,
                &f.torn_edges,
                &f.dyn_extra_torn_edges,
                &f.dyn_faces,
                &f.torn_faces,
                torn,
            ) {
                return;
            }
            let len = r.length();
            let n_dir = if len > 1e-20 {
                r * (1.0 / len)
            } else {
                Vec3::X
            };
            let corr = n_dir * ((d - len) / sum);
            f.x[i] -= corr * w[i];
            f.x[j] += corr * w[j];
        });
    }
}
