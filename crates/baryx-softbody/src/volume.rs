use crate::{
    DistanceConstraint3d, Result, SoftBodyAsset3d, VolumeConstraint3d, asset::grid,
    constraints::volume::signed, require,
};
use alloc::{vec, vec::Vec};
use baryx_3d::{PhysicsError, Vec3};
use baryx_foundation::fp_guard::DeterministicFpGuard;

impl SoftBodyAsset3d {
    /// Builds `nx` by `ny` by `nz` **cells** from zero along positive axes, with mass
    /// in kg per vertex. Six conforming tetrahedra share each cell's body diagonal, and
    /// exterior boundary faces are populated automatically.
    pub fn tetrahedral_box(
        nx: usize,
        ny: usize,
        nz: usize,
        cell_size: f32,
        mass: f32,
        stretch_compliance: f32,
        volume_compliance: f32,
    ) -> Result<Self> {
        let _fp = DeterministicFpGuard::enter();
        let dims = [nx, ny, nz];
        require(dims.iter().all(|&d| d > 0))?;
        if dims.contains(&usize::MAX) {
            return Err(PhysicsError::CapacityExceeded);
        }
        let sx = nx + 1;
        let n = grid(&[sx, ny + 1, nz + 1], cell_size, mass)?;
        let plane = sx * (ny + 1);
        let rest: Vec<_> = (0..n)
            .map(|i| {
                Vec3::new(
                    (i % sx) as f32,
                    ((i % plane) / sx) as f32,
                    (i / plane) as f32,
                ) * cell_size
            })
            .collect();
        let mut tets = Vec::new();
        let mut edges = Vec::new();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let a = x + y * sx + z * plane;
                    let far = a + 1 + sx + plane;
                    let ring = [1, 1 + sx, sx, sx + plane, plane, plane + 1, 1];
                    for pair in ring.windows(2) {
                        let v = [a, a + pair[0], a + pair[1], far];
                        tets.push(VolumeConstraint3d::new(
                            v,
                            signed(v.map(|i| rest[i])),
                            volume_compliance,
                        ));
                    }
                }
            }
        }
        // Every edge in this subdivision increments a nonempty subset of axes.
        for i in 0..n {
            let steps = [
                if i % sx < nx { 1 } else { 0 },
                if i % plane / sx < ny { sx } else { 0 },
                if i / plane < nz { plane } else { 0 },
            ];
            for mask in 1..8 {
                let mut j = i;
                let mut valid = true;
                for (axis, &s) in steps.iter().enumerate() {
                    if mask & (1 << axis) != 0 {
                        valid &= s != 0;
                        j += s;
                    }
                }
                if valid {
                    edges.push(DistanceConstraint3d::new(
                        [i, j],
                        (rest[j] - rest[i]).length(),
                        stretch_compliance,
                    ));
                }
            }
        }
        let inv_mass = 1.0 / mass;
        let mut asset = Self::try_new(
            rest,
            vec![inv_mass; n],
            vec![cell_size * 0.4; n],
            edges,
            Vec::new(),
            tets,
        )?;
        asset.default_inv_mass = inv_mass;
        asset.with_tet_surface_faces()
    }
}
