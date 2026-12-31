use crate::{
    DihedralBendConstraint3d, DistanceConstraint3d, Result, SoftBodyAsset3d, asset::grid, finite,
    require,
};
use alloc::{vec, vec::Vec};
use baryx_3d::Vec3;
use baryx_foundation::fp_guard::DeterministicFpGuard;

impl SoftBodyAsset3d {
    /// Builds an `nx` by `ny` particle sheet in local `+X, -Y`, starting at zero.
    ///
    /// Both counts must be at least two. Mass is per particle in kg. The first row starts pinned.
    /// Every quad includes structural edges, crossed double-diagonal shear edges, outward CCW
    /// surface triangles (`faces`), and signed dihedral bending hinges across interior edges.
    /// Chain [`Self::with_default_geodesic_lra`] to limit sag at low iteration counts.
    pub fn cloth_grid(
        nx: usize,
        ny: usize,
        spacing: f32,
        mass: f32,
        stretch_compliance: f32,
        bend_compliance: f32,
    ) -> Result<Self> {
        Self::cloth_grid_with_options(
            nx,
            ny,
            spacing,
            mass,
            stretch_compliance,
            stretch_compliance,
            bend_compliance,
            None,
        )
    }

    /// Like [`Self::cloth_grid`], with independent `shear_compliance` on crossed quad diagonals
    /// and optional custom `pinned_vertices` (pass `None` to pin the top row `0..nx`, or `Some(&[])`
    /// for a completely free sheet).
    #[allow(clippy::too_many_arguments)]
    pub fn cloth_grid_with_options(
        nx: usize,
        ny: usize,
        spacing: f32,
        mass: f32,
        stretch_compliance: f32,
        shear_compliance: f32,
        bend_compliance: f32,
        pinned_vertices: Option<&[usize]>,
    ) -> Result<Self> {
        let _fp = DeterministicFpGuard::enter();
        require(nx >= 2 && ny >= 2)?;
        finite(
            stretch_compliance.is_finite()
                && shear_compliance.is_finite()
                && bend_compliance.is_finite(),
        )?;
        require(stretch_compliance >= 0.0 && shear_compliance >= 0.0 && bend_compliance >= 0.0)?;
        let n = grid(&[nx, ny], spacing, mass)?;
        let rest: Vec<_> = (0..n)
            .map(|i| Vec3::new((i % nx) as f32, -((i / nx) as f32), 0.0) * spacing)
            .collect();
        let inv_mass = 1.0 / mass;
        let mut weights = vec![inv_mass; n];
        match pinned_vertices {
            None => weights[..nx].fill(0.0),
            Some(pins) => {
                for &idx in pins {
                    require(idx < n)?;
                    weights[idx] = 0.0;
                }
            }
        }

        let mut faces = Vec::with_capacity((nx - 1) * (ny - 1) * 2);
        let mut tri_edges = Vec::with_capacity((nx - 1) * (ny - 1) * 6);
        let mut distances =
            Vec::with_capacity((nx - 1) * ny + nx * (ny - 1) + (nx - 1) * (ny - 1) * 2);

        // Horizontal and vertical structural edges.
        for y in 0..ny {
            for x in 0..nx {
                let a = y * nx + x;
                if x + 1 < nx {
                    distances.push(DistanceConstraint3d::new(
                        [a, a + 1],
                        spacing,
                        stretch_compliance,
                    ));
                }
                if y + 1 < ny {
                    distances.push(DistanceConstraint3d::new(
                        [a, a + nx],
                        spacing,
                        stretch_compliance,
                    ));
                }
            }
        }

        // Crossed double-diagonal shear edges + consistent CCW (+Z normal) surface faces.
        let diag_len = (rest[nx + 1] - rest[0]).length();
        for y in 0..ny - 1 {
            for x in 0..nx - 1 {
                let a = y * nx + x;
                let b = a + 1;
                let c = a + nx;
                let d = c + 1;
                distances.push(DistanceConstraint3d::new(
                    [a, d],
                    diag_len,
                    shear_compliance,
                ));
                distances.push(DistanceConstraint3d::new(
                    [b, c],
                    diag_len,
                    shear_compliance,
                ));

                let f0 = [a, c, d];
                let f1 = [a, d, b];
                faces.push(f0);
                faces.push(f1);
                for [i, j, k] in [f0, f1] {
                    for [u, v, w] in [[i, j, k], [j, k, i], [k, i, j]] {
                        tri_edges.push((u.min(v), u.max(v), w));
                    }
                }
            }
        }

        tri_edges.sort_unstable();
        let mut bends = Vec::new();
        for group in tri_edges.chunk_by(|a, b| a.0 == b.0 && a.1 == b.1) {
            let (i, j, k) = group[0];
            if let Some(&(_, _, l)) = group.get(1) {
                bends.push(DihedralBendConstraint3d::new(
                    [i, j, k, l],
                    0.0,
                    bend_compliance,
                ));
            }
        }

        let mut asset = Self::try_new(
            rest,
            weights,
            vec![spacing * 0.4; n],
            distances,
            bends,
            Vec::new(),
        )?;
        asset.default_inv_mass = inv_mass;
        asset.with_faces(faces)
    }

    /// Builds an anisotropic warp/weft cloth grid in local `+X` (weft) and `-Y` (warp), with
    /// independent warp (vertical), weft (horizontal), shear (crossed diagonal), and directional
    /// dihedral bending compliances so pleated skirts and jackets resist vertical sagging while
    /// flowing freely horizontally.
    /// Chain [`Self::with_default_geodesic_lra`] to limit sag at low iteration counts.
    #[allow(clippy::too_many_arguments)]
    pub fn cloth_anisotropic(
        nx: usize,
        ny: usize,
        spacing_u: f32,
        spacing_v: f32,
        mass: f32,
        warp_compliance: f32,
        weft_compliance: f32,
        shear_compliance: f32,
        bend_compliance_warp: f32,
        bend_compliance_weft: f32,
        pinned_vertices: Option<&[usize]>,
    ) -> Result<Self> {
        let _fp = DeterministicFpGuard::enter();
        require(nx >= 2 && ny >= 2)?;
        finite(
            spacing_u.is_finite()
                && spacing_v.is_finite()
                && mass.is_finite()
                && warp_compliance.is_finite()
                && weft_compliance.is_finite()
                && shear_compliance.is_finite()
                && bend_compliance_warp.is_finite()
                && bend_compliance_weft.is_finite(),
        )?;
        require(
            spacing_u > 0.0
                && spacing_v > 0.0
                && warp_compliance >= 0.0
                && weft_compliance >= 0.0
                && shear_compliance >= 0.0
                && bend_compliance_warp >= 0.0
                && bend_compliance_weft >= 0.0,
        )?;
        let min_spacing = baryx_foundation::math::min_f32(spacing_u, spacing_v);
        let n = grid(&[nx, ny], min_spacing, mass)?;
        let rest: Vec<_> = (0..n)
            .map(|i| {
                Vec3::new(
                    (i % nx) as f32 * spacing_u,
                    -((i / nx) as f32 * spacing_v),
                    0.0,
                )
            })
            .collect();
        let inv_mass = 1.0 / mass;
        let mut weights = vec![inv_mass; n];
        match pinned_vertices {
            None => weights[..nx].fill(0.0),
            Some(pins) => {
                for &idx in pins {
                    require(idx < n)?;
                    weights[idx] = 0.0;
                }
            }
        }

        let mut faces = Vec::with_capacity((nx - 1) * (ny - 1) * 2);
        let mut tri_edges = Vec::with_capacity((nx - 1) * (ny - 1) * 6);
        let mut distances =
            Vec::with_capacity((nx - 1) * ny + nx * (ny - 1) + (nx - 1) * (ny - 1) * 2);

        for y in 0..ny {
            for x in 0..nx {
                let a = y * nx + x;
                if x + 1 < nx {
                    // Horizontal (weft / u) thread.
                    distances.push(DistanceConstraint3d::new(
                        [a, a + 1],
                        spacing_u,
                        weft_compliance,
                    ));
                }
                if y + 1 < ny {
                    // Vertical (warp / v) thread.
                    distances.push(DistanceConstraint3d::new(
                        [a, a + nx],
                        spacing_v,
                        warp_compliance,
                    ));
                }
            }
        }

        let diag_len = (rest[nx + 1] - rest[0]).length();
        for y in 0..ny - 1 {
            for x in 0..nx - 1 {
                let a = y * nx + x;
                let b = a + 1;
                let c = a + nx;
                let d = c + 1;
                distances.push(DistanceConstraint3d::new(
                    [a, d],
                    diag_len,
                    shear_compliance,
                ));
                distances.push(DistanceConstraint3d::new(
                    [b, c],
                    diag_len,
                    shear_compliance,
                ));

                let f0 = [a, c, d];
                let f1 = [a, d, b];
                faces.push(f0);
                faces.push(f1);
                for [i, j, k] in [f0, f1] {
                    for [u, v, w] in [[i, j, k], [j, k, i], [k, i, j]] {
                        tri_edges.push((u.min(v), u.max(v), w));
                    }
                }
            }
        }

        tri_edges.sort_unstable();
        let mut bends = Vec::new();
        for group in tri_edges.chunk_by(|a, b| a.0 == b.0 && a.1 == b.1) {
            let (i, j, k) = group[0];
            if let Some(&(_, _, l)) = group.get(1) {
                let same_row = (i / nx) == (j / nx);
                let same_col = (i % nx) == (j % nx);
                let comp = if same_row {
                    // Horizontal hinge resists vertical (warp) folding.
                    bend_compliance_warp
                } else if same_col {
                    // Vertical hinge resists horizontal (weft) folding.
                    bend_compliance_weft
                } else {
                    0.5 * (bend_compliance_warp + bend_compliance_weft)
                };
                bends.push(DihedralBendConstraint3d::new([i, j, k, l], 0.0, comp));
            }
        }

        let mut asset = Self::try_new(
            rest,
            weights,
            vec![min_spacing * 0.4; n],
            distances,
            bends,
            Vec::new(),
        )?;
        asset.default_inv_mass = inv_mass;
        asset.with_faces(faces)
    }
}
