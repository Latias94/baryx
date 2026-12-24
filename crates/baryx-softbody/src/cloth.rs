use crate::{
    BendingConstraint3d, DistanceConstraint3d, Result, SoftBodyAsset3d, asset::grid, require,
};
use alloc::{vec, vec::Vec};
use baryx_3d::Vec3;
use baryx_foundation::fp_guard::DeterministicFpGuard;

impl SoftBodyAsset3d {
    /// Builds an nx by ny particle sheet in local +X, -Y, starting at zero.
    /// Both counts must be at least two. Mass is per particle in kg. The first row
    /// starts pinned. Each interior edge of the triangulation carries one hinge.
    pub fn cloth_grid(
        nx: usize,
        ny: usize,
        spacing: f32,
        mass: f32,
        stretch_compliance: f32,
        bend_compliance: f32,
    ) -> Result<Self> {
        let _fp = DeterministicFpGuard::enter();
        require(nx >= 2 && ny >= 2)?;
        let n = grid(&[nx, ny], spacing, mass)?;
        let rest: Vec<_> = (0..n)
            .map(|i| Vec3::new((i % nx) as f32, -((i / nx) as f32), 0.) * spacing)
            .collect();
        let mut weights = vec![1. / mass; n];
        weights[..nx].fill(0.);
        let mut edges = Vec::new();
        for y in 0..ny - 1 {
            for x in 0..nx - 1 {
                let a = y * nx + x;
                let d = a + nx + 1;
                for [i, j, k] in [[a, a + 1, d], [a, d, a + nx]] {
                    for [u, v, w] in [[i, j, k], [j, k, i], [k, i, j]] {
                        edges.push((u.min(v), u.max(v), w));
                    }
                }
            }
        }
        edges.sort_unstable();
        let mut distances = Vec::new();
        let mut bends = Vec::new();
        for group in edges.chunk_by(|a, b| a.0 == b.0 && a.1 == b.1) {
            let (i, j, k) = group[0];
            distances.push(DistanceConstraint3d::new(
                [i, j],
                (rest[i] - rest[j]).length(),
                stretch_compliance,
            ));
            if let Some(&(_, _, l)) = group.get(1) {
                bends.push(BendingConstraint3d::new([i, j, k, l], 0., bend_compliance));
            }
        }
        Self::try_new(
            rest,
            weights,
            vec![spacing * 0.4; n],
            distances,
            bends,
            Vec::new(),
        )
    }
}
