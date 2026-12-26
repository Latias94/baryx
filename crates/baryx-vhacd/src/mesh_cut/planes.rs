use super::{
    eval::{F64Hull, TriBvh, compute_part_concavity},
    mesh::{IndexedMesh, aabb_dist_sq_dvec3, merge_two_indexed},
};
use crate::{hull::compare_dvec3, pca};
use alloc::{sync::Arc, vec, vec::Vec};
use baryx_foundation::math::{DVec3, abs_f64, max_f64, min_f64};
use core::f64::consts::FRAC_1_SQRT_2;

// --- MeshPart & Candidate Split Planes ---

#[derive(Clone)]
pub(super) struct MeshPart {
    pub(super) mesh: IndexedMesh,
    pub(super) bvh: Arc<TriBvh>,
    pub(super) aabb: (DVec3, DVec3),
    pub(super) hull_verts: Vec<DVec3>,
    pub(super) hull_volume: f64,
    pub(super) concavity: f64,
    pub(super) depth: u32,
}

impl MeshPart {
    fn from_hull(
        mesh: IndexedMesh,
        aabb: (DVec3, DVec3),
        hull: F64Hull,
        depth: u32,
        global_diag: f64,
        sample_budget: usize,
        compute_rv: bool,
    ) -> Self {
        let bvh = Arc::new(TriBvh::build(&mesh));
        let concavity =
            compute_part_concavity(&mesh, &bvh, &hull, global_diag, sample_budget, compute_rv);
        Self {
            mesh,
            bvh,
            aabb,
            hull_verts: hull.verts,
            hull_volume: hull.volume,
            concavity,
            depth,
        }
    }

    pub(super) fn try_build(
        mesh: IndexedMesh,
        depth: u32,
        global_diag: f64,
        sample_budget: usize,
        hull_vert_cap: usize,
        compute_rv: bool,
    ) -> Result<Self, IndexedMesh> {
        if mesh.tris.is_empty() || mesh.verts.len() < 4 {
            return Err(mesh);
        }
        let aabb = mesh.aabb();
        let Some(hull) = F64Hull::from_unique_sorted(&mesh.verts, hull_vert_cap) else {
            return Err(mesh);
        };
        Ok(Self::from_hull(
            mesh,
            aabb,
            hull,
            depth,
            global_diag,
            sample_budget,
            compute_rv,
        ))
    }

    pub(super) fn build(
        mesh: IndexedMesh,
        depth: u32,
        global_diag: f64,
        sample_budget: usize,
        hull_vert_cap: usize,
        compute_rv: bool,
    ) -> Option<Self> {
        Self::try_build(
            mesh,
            depth,
            global_diag,
            sample_budget,
            hull_vert_cap,
            compute_rv,
        )
        .ok()
    }

    /// Builds a `MeshPart`, falling back to a conservative AABB `F64Hull` when extreme
    /// aspect ratios fail `F64Hull::from_unique_sorted`'s cubic volume ratio check.
    pub(super) fn build_with_aabb_fallback(
        mesh: IndexedMesh,
        depth: u32,
        global_diag: f64,
        sample_budget: usize,
        hull_vert_cap: usize,
        compute_rv: bool,
    ) -> Option<Self> {
        match Self::try_build(
            mesh,
            depth,
            global_diag,
            sample_budget,
            hull_vert_cap,
            compute_rv,
        ) {
            Ok(part) => Some(part),
            Err(mesh) => {
                if mesh.tris.is_empty() || mesh.verts.len() < 4 {
                    return None;
                }
                let aabb = mesh.aabb();
                let hull = F64Hull::from_aabb_fallback(aabb.0, aabb.1)?;
                Some(Self::from_hull(
                    mesh,
                    aabb,
                    hull,
                    depth,
                    global_diag,
                    sample_budget,
                    compute_rv,
                ))
            }
        }
    }

    #[inline]
    pub(super) fn canonical_key(&self) -> DVec3 {
        self.mesh.min_vertex()
    }
}

/// Builds `MeshPart`s from `comps` without ever silently dropping non-empty components.
///
/// Any unbuildable flat/thin component is absorbed into the nearest buildable sibling (or all
/// unbuildable components are combined together if none builds alone). Returns `None` if any
/// geometry still cannot be enclosed in a 3D hull.
pub(super) fn build_parts_retaining_all(
    comps: Vec<IndexedMesh>,
    depth_at: impl Fn(usize) -> u32,
    global_diag: f64,
    sample_budget: usize,
    hull_vert_cap: usize,
    compute_rv: bool,
    allow_aabb_fallback: bool,
) -> Option<Vec<MeshPart>> {
    let mut buildable: Vec<MeshPart> = Vec::with_capacity(comps.len());
    let mut unbuildable: Vec<IndexedMesh> = Vec::new();

    for (i, comp) in comps.into_iter().enumerate() {
        if comp.tris.is_empty() {
            continue;
        }
        match MeshPart::try_build(
            comp,
            depth_at(i),
            global_diag,
            sample_budget,
            hull_vert_cap,
            compute_rv,
        ) {
            Ok(part) => buildable.push(part),
            Err(mesh) => unbuildable.push(mesh),
        }
    }

    let rebuild = |mesh: IndexedMesh, depth: u32| -> Option<MeshPart> {
        if allow_aabb_fallback {
            MeshPart::build_with_aabb_fallback(
                mesh,
                depth,
                global_diag,
                sample_budget,
                hull_vert_cap,
                compute_rv,
            )
        } else {
            MeshPart::build(
                mesh,
                depth,
                global_diag,
                sample_budget,
                hull_vert_cap,
                compute_rv,
            )
        }
    };

    if buildable.is_empty() {
        if unbuildable.is_empty() {
            return None;
        }
        let mut iter = unbuildable.into_iter();
        let mut combined = iter.next()?;
        for extra in iter {
            combined = merge_two_indexed(&combined, &extra);
        }
        return Some(vec![rebuild(combined, depth_at(0))?]);
    }

    for extra in unbuildable {
        let extra_aabb = extra.aabb();
        let mut order: Vec<(u64, usize)> = buildable
            .iter()
            .enumerate()
            .map(|(i, p)| (aabb_dist_sq_dvec3(p.aabb, extra_aabb).to_bits(), i))
            .collect();
        order.sort_unstable();

        let mut absorbed = false;
        for (_, idx) in order {
            let combined = merge_two_indexed(&buildable[idx].mesh, &extra);
            if let Some(rebuilt) = rebuild(combined, buildable[idx].depth) {
                buildable[idx] = rebuilt;
                absorbed = true;
                break;
            }
        }
        if !absorbed {
            return None;
        }
    }

    Some(buildable)
}

#[derive(Clone, Copy)]
pub(super) struct CutPlane {
    pub(super) normal: DVec3,
    pub(super) offset: f64,
    pub(super) priority: u8, // 0 = exact interior face plane, 1 = midplane, 2 = quantile
}

pub(super) fn candidate_planes_for_part(mesh: &IndexedMesh, extent: f64) -> Vec<CutPlane> {
    let mut dirs: Vec<DVec3> = Vec::with_capacity(8);
    dirs.push(DVec3::X);
    dirs.push(DVec3::Y);
    dirs.push(DVec3::Z);

    let dtris: Vec<[DVec3; 3]> = mesh
        .tris
        .iter()
        .map(|&[a, b, c]| {
            [
                mesh.verts[a as usize],
                mesh.verts[b as usize],
                mesh.verts[c as usize],
            ]
        })
        .collect();
    let basis = pca::from_dvec3_triangles(&dtris);
    let mut push_dir = |dir: DVec3| {
        let n = dir.normalize_or_zero();
        if n.length_squared() <= 0.0 {
            return;
        }
        let a = [abs_f64(n.x), abs_f64(n.y), abs_f64(n.z)];
        let lead = if a[0] >= a[1] && a[0] >= a[2] {
            n.x
        } else if a[1] >= a[2] {
            n.y
        } else {
            n.z
        };
        let cn = if lead < 0.0 { -n } else { n };
        if dirs.iter().any(|&d| abs_f64(d.dot(cn)) > 1.0 - 1.0e-10) {
            return;
        }
        dirs.push(cn);
    };

    // Equal principal moments do not define a stable in-plane direction. Project
    // the coordinate axes onto that eigenspace instead of amplifying f32 noise.
    let mut axes = basis.axes;
    for (i, j, k) in [(0, 1, 2), (1, 2, 0)] {
        if abs_f64(basis.values[i] - basis.values[j]) <= 1.0e-6 * basis.values[0] {
            let n = axes[k];
            let seed = if abs_f64(n.x) < 0.9 {
                DVec3::X
            } else {
                DVec3::Y
            };
            axes[i] = (seed - n * seed.dot(n)).normalize_or_zero();
            axes[j] = n.cross(axes[i]);
            break;
        }
    }
    for dir in axes {
        push_dir(dir);
    }
    // Add 45° diagonal bisectors when eigenvalues tie (symmetric torus / bowl / X-cross).
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let va = basis.values[i];
        let vb = basis.values[j];
        let mx = max_f64(abs_f64(va), abs_f64(vb));
        if mx > 0.0 && abs_f64(va - vb) <= 0.15 * mx {
            push_dir((axes[i] + axes[j]) * FRAC_1_SQRT_2);
            push_dir((axes[i] - axes[j]) * FRAC_1_SQRT_2);
        }
    }

    let mut out: Vec<CutPlane> = Vec::with_capacity(28);
    let min_span = 1.0e-4 * extent;

    // Actual flat faces remain available after a rotation, even when the
    // principal axes of a partially cut component no longer follow its walls.
    let area_sum: f64 = dtris
        .iter()
        .map(|&[a, b, c]| (b - a).cross(c - a).length())
        .sum();
    for &[a, b, c] in &dtris {
        let cross = (b - a).cross(c - a);
        if cross.length() > 0.02 * area_sum {
            push_dir(cross);
        }
    }
    for n in dirs {
        let mut lo = f64::MAX;
        let mut hi = f64::MIN;
        for &v in &mesh.verts {
            let d = n.dot(v);
            lo = min_f64(lo, d);
            hi = max_f64(hi, d);
        }
        let span = hi - lo;
        if span <= min_span || !span.is_finite() {
            continue;
        }

        let margin = 0.02 * span;
        let plane_tol = 1.0e-4 * span;
        let mut face_buckets: Vec<(f64, f64)> = Vec::new();
        for &[a, b, c] in &dtris {
            let cross = (b - a).cross(c - a);
            let len = cross.length();
            if len <= 0.0 {
                continue;
            }
            let fn_unit = cross / len;
            if abs_f64(fn_unit.dot(n)) < 0.998 {
                continue;
            }
            let d = n.dot(a);
            if d <= lo + margin || d >= hi - margin {
                continue;
            }
            let area = 0.5 * len;
            if let Some(bkt) = face_buckets
                .iter_mut()
                .find(|(bd, _)| abs_f64(*bd - d) <= plane_tol)
            {
                bkt.1 += area;
            } else {
                face_buckets.push((d, area));
            }
        }
        face_buckets.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.total_cmp(&b.0)));

        let mut offsets: Vec<(f64, u8)> = Vec::with_capacity(6);
        for &(d, _) in face_buckets.iter().take(2) {
            offsets.push((d, 0));
        }
        offsets.push((lo + 0.5 * span, 1));
        if face_buckets.is_empty() {
            offsets.push((lo + 0.33 * span, 2));
            offsets.push((lo + 0.67 * span, 2));
        }

        let dedup_eps = 1.0e-3 * span;
        let mut kept: Vec<(f64, u8)> = Vec::new();
        for (d, prio) in offsets {
            if !kept.iter().any(|&(kd, _)| abs_f64(kd - d) <= dedup_eps) {
                kept.push((d, prio));
            }
        }
        for (d, prio) in kept {
            out.push(CutPlane {
                normal: n,
                offset: d,
                priority: prio,
            });
        }
    }

    out.sort_unstable_by(|a, b| {
        a.priority
            .cmp(&b.priority)
            .then_with(|| compare_dvec3(&a.normal, &b.normal))
            .then_with(|| a.offset.total_cmp(&b.offset))
    });
    // Cap root candidates to 20 high-value planes so bounded MCTS budgets leave deep lookahead headroom.
    out.truncate(20);
    out
}
