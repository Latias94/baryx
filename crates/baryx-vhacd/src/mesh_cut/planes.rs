use super::{
    eval::{ConcavityScratch, F64Hull, compute_part_concavity},
    mesh::{IndexedMesh, aabb_dist_sq_dvec3, merge_two_indexed},
};
use crate::{bvh::TriBvh, hull::compare_dvec3, pca};
use alloc::{
    collections::BTreeMap,
    sync::{Arc, Weak},
    vec,
    vec::Vec,
};
use baryx_foundation::math::{DVec3, abs_f64, max_f64, min_f64};
use core::f64::consts::FRAC_1_SQRT_2;

// --- MeshPart & Candidate Split Planes ---

// Hull budgets change the score and support set, never the source surface.
pub(super) struct Surface {
    pub(super) id: usize,
    pub(super) mesh: IndexedMesh,
    pub(super) bvh: TriBvh,
    pub(super) aabb: (DVec3, DVec3),
}

impl Surface {
    fn new(mesh: IndexedMesh, id: usize) -> Arc<Self> {
        Arc::new(Self {
            id,
            aabb: mesh.aabb(),
            bvh: TriBvh::from_triangles(mesh.triangles().collect()),
            mesh,
        })
    }
}

pub(super) struct PartGeometry {
    pub(super) surface: Arc<Surface>,
    pub(super) hull_verts: Vec<DVec3>,
    pub(super) hull_volume: f64,
    pub(super) concavity: f64,
}

impl core::ops::Deref for PartGeometry {
    type Target = Surface;
    fn deref(&self) -> &Surface {
        &self.surface
    }
}

#[derive(Clone)]
pub(super) struct MeshPart {
    pub(super) geometry: Arc<PartGeometry>,
    pub(super) depth: u32,
}

impl core::ops::Deref for MeshPart {
    type Target = PartGeometry;
    fn deref(&self) -> &PartGeometry {
        &self.geometry
    }
}

// IDs are local to a single root search. Sliver absorption may differ by
// hull budget, so reuse a live union only while it is still referenced by the
// search without pinning transient absorption prefixes in memory.
#[derive(Default)]
pub(super) struct Surfaces {
    next_id: usize,
    // The initial component pass has only one tier and needs no union cache.
    unions: Option<BTreeMap<(usize, usize), Weak<Surface>>>,
}

impl Surfaces {
    pub(super) fn for_root(root: &MeshPart) -> Self {
        Self {
            next_id: root.id + 1,
            unions: Some(BTreeMap::new()),
        }
    }

    pub(super) fn prepare(&mut self, meshes: Vec<IndexedMesh>) -> Vec<Arc<Surface>> {
        meshes
            .into_iter()
            .map(|mesh| {
                let id = self.next_id;
                self.next_id += 1;
                Surface::new(mesh, id)
            })
            .collect()
    }

    fn union(&mut self, a: &Surface, b: &Surface) -> Arc<Surface> {
        let mut build = || {
            let id = self.next_id;
            self.next_id += 1;
            Surface::new(merge_two_indexed(&a.mesh, &b.mesh), id)
        };
        match &mut self.unions {
            Some(cache) => {
                if let Some(live) = cache.get(&(a.id, b.id)).and_then(Weak::upgrade) {
                    return live;
                }
                let surface = build();
                cache.insert((a.id, b.id), Arc::downgrade(&surface));
                surface
            }
            None => build(),
        }
    }

    fn merge_all(&mut self, items: &[&Arc<Surface>]) -> Option<Arc<Surface>> {
        let (&first, rest) = items.split_first()?;
        if rest.is_empty() {
            return Some(first.clone());
        }
        let mut merged = merge_two_indexed(&first.mesh, &rest[0].mesh);
        for extra in &rest[1..] {
            merged = merge_two_indexed(&merged, &extra.mesh);
        }
        let id = self.next_id;
        self.next_id += 1;
        Some(Surface::new(merged, id))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct PartEvaluation {
    pub(super) sample_budget: usize,
    pub(super) hull_vert_cap: usize,
    pub(super) compute_rv: bool,
}
impl PartEvaluation {
    pub(super) const EXACT: Self = Self {
        sample_budget: 96,
        hull_vert_cap: 192,
        compute_rv: true,
    };
}
impl MeshPart {
    pub(super) fn build(
        mesh: IndexedMesh,
        depth: u32,
        global_diag: f64,
        evaluation: PartEvaluation,
        allow_aabb_fallback: bool,
        scratch: &mut ConcavityScratch,
    ) -> Option<Self> {
        Self::evaluate(
            Surface::new(mesh, 0),
            depth,
            global_diag,
            evaluation,
            allow_aabb_fallback,
            scratch,
        )
    }

    fn evaluate(
        surface: Arc<Surface>,
        depth: u32,
        global_diag: f64,
        evaluation: PartEvaluation,
        allow_aabb_fallback: bool,
        scratch: &mut ConcavityScratch,
    ) -> Option<Self> {
        let mesh = &surface.mesh;
        if mesh.tris.is_empty() || mesh.verts.len() < 4 {
            return None;
        }
        let mut hull = F64Hull::from_unique_sorted(&mesh.verts, evaluation.hull_vert_cap);
        if hull.is_none() && allow_aabb_fallback {
            hull = F64Hull::from_aabb_fallback(surface.aabb.0, surface.aabb.1);
        }
        let hull = hull?;
        let concavity = compute_part_concavity(
            mesh,
            &surface.bvh,
            &hull,
            global_diag,
            evaluation.sample_budget,
            evaluation.compute_rv,
            scratch,
        );
        Some(Self {
            geometry: Arc::new(PartGeometry {
                surface,
                hull_verts: hull.verts,
                hull_volume: hull.volume,
                concavity,
            }),
            depth,
        })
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
    comps: &[Arc<Surface>],
    surfaces: &mut Surfaces,
    depth_at: impl Fn(usize) -> u32,
    global_diag: f64,
    evaluation: PartEvaluation,
    scratch: &mut ConcavityScratch,
    allow_aabb_fallback: bool,
) -> Option<Vec<MeshPart>> {
    let mut buildable: Vec<MeshPart> = Vec::with_capacity(comps.len());
    let mut unbuildable: Vec<&Arc<Surface>> = Vec::new();

    for (i, comp) in comps.iter().enumerate() {
        if comp.mesh.tris.is_empty() {
            continue;
        }
        match MeshPart::evaluate(
            comp.clone(),
            depth_at(i),
            global_diag,
            evaluation,
            false,
            scratch,
        ) {
            Some(part) => buildable.push(part),
            None => unbuildable.push(comp),
        }
    }

    let mut rebuild = |surface, depth: u32| {
        MeshPart::evaluate(
            surface,
            depth,
            global_diag,
            evaluation,
            allow_aabb_fallback,
            scratch,
        )
    };

    if buildable.is_empty() {
        let combined = surfaces.merge_all(&unbuildable)?;
        return Some(vec![rebuild(combined, depth_at(0))?]);
    }

    for extra in unbuildable {
        let extra_aabb = extra.aabb;
        let mut order: Vec<(u64, usize)> = buildable
            .iter()
            .enumerate()
            .map(|(i, p)| (aabb_dist_sq_dvec3(p.aabb, extra_aabb).to_bits(), i))
            .collect();
        order.sort_unstable();

        let mut absorbed = false;
        for (_, idx) in order {
            let combined = surfaces.union(&buildable[idx], extra);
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

// Order finite IEEE-754 offsets numerically, with both zeros at one key.
fn offset_key(d: f64) -> u64 {
    let bits = d.to_bits();
    if d < 0. { !bits } else { bits | (1 << 63) }
}

#[derive(Default)]
pub(super) struct FaceBuckets {
    pub(super) buckets: Vec<(f64, f64)>,
    index: BTreeMap<u64, usize>,
}

impl FaceBuckets {
    pub(super) fn add(&mut self, d: f64, area: f64, tol: f64) {
        // Representatives are more than tol apart. Only the immediate
        // neighbors can match. Use the original subtraction at rounded
        // endpoints and choose by creation order, never by distance.
        let key = offset_key(d);
        let left = self.index.range(..key).next_back();
        let right = self.index.range(key..).next();
        let first = left
            .into_iter()
            .chain(right)
            .map(|(_, &i)| i)
            .filter(|&i| abs_f64(self.buckets[i].0 - d) <= tol)
            .min();
        if let Some(i) = first {
            self.buckets[i].1 += area;
        } else {
            self.index.insert(key, self.buckets.len());
            self.buckets.push((d, area));
        }
    }
}

pub(super) fn candidate_planes_for_part(mesh: &IndexedMesh, extent: f64) -> Vec<CutPlane> {
    let mut dirs: Vec<DVec3> = Vec::with_capacity(8);
    dirs.push(DVec3::X);
    dirs.push(DVec3::Y);
    dirs.push(DVec3::Z);

    let basis = pca::from_triangles(mesh.triangles());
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
    let area_sum: f64 = mesh
        .triangles()
        .map(|[a, b, c]| (b - a).cross(c - a).length())
        .sum();
    for [a, b, c] in mesh.triangles() {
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
        let mut faces = FaceBuckets::default();
        for [a, b, c] in mesh.triangles() {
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
            faces.add(d, 0.5 * len, plane_tol);
        }
        let mut face_buckets = faces.buckets;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sliver_absorption_drops_intermediate_union_prefixes() {
        let mut surfaces = Surfaces {
            next_id: 1,
            unions: Some(BTreeMap::new()),
        };
        let make_tri = |x: f64| IndexedMesh {
            verts: vec![
                DVec3::new(x, 0.0, 0.0),
                DVec3::new(x + 0.1, 0.0, 0.0),
                DVec3::new(x, 0.1, 0.0),
            ],
            tris: vec![[0, 1, 2]],
            is_cap: vec![false],
        };
        let items = surfaces.prepare((0..16).map(|i| make_tri(i as f64)).collect());
        let mut acc = items[0].clone();
        for item in &items[1..] {
            acc = surfaces.union(&acc, item);
        }
        let live_cached = surfaces
            .unions
            .as_ref()
            .unwrap()
            .values()
            .filter(|w| w.strong_count() > 0)
            .count();
        assert_eq!(
            live_cached, 1,
            "only the final live union should remain strongly alive, not all N-1 prefixes"
        );
        drop(acc);
        let live_after_drop = surfaces
            .unions
            .as_ref()
            .unwrap()
            .values()
            .filter(|w| w.strong_count() > 0)
            .count();
        assert_eq!(live_after_drop, 0);
    }
}
