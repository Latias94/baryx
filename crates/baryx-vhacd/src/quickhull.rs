//! Deterministic f64 Quickhull shared by conservative cooking and mesh cutting.
use crate::bvh::PointBvh;
use alloc::{collections::BTreeMap, vec, vec::Vec};
use baryx_foundation::math::{DVec3, abs_f64, sqrt_f64};

#[derive(Clone, Copy)]
pub(crate) enum HullPolicy {
    Voxel,
    MeshCut,
}

/// Selects the last point on equal distances in the canonical input order.
pub(crate) fn farthest_simplex(
    points: &[DVec3],
    eps: f64,
    policy: HullPolicy,
) -> Option<[usize; 4]> {
    if points.len() < 4 {
        return None;
    }
    let a = 0;
    let origin = points[a];
    let farthest = |score: &dyn Fn(DVec3) -> f64| {
        (0..points.len()).max_by_key(|&i| score(points[i]).to_bits())
    };
    let b = farthest(&|p| (p - origin).length_squared())?;
    let ab = points[b] - origin;
    let seed_eps = match policy {
        HullPolicy::Voxel => 0.0,
        HullPolicy::MeshCut => eps,
    };
    if ab.length_squared() <= seed_eps * seed_eps {
        return None;
    }
    let c = farthest(&|p| ab.cross(p - origin).length_squared())?;
    let normal = ab.cross(points[c] - origin);
    let normal = match policy {
        HullPolicy::Voxel => {
            if normal.length_squared() <= 0.0 {
                return None;
            }
            normal
        }
        HullPolicy::MeshCut => {
            let len = normal.length();
            if len <= eps * eps {
                return None;
            }
            normal / len
        }
    };
    let height = |p| abs_f64(normal.dot(p - origin));
    let d = farthest(&height)?;
    (height(points[d]) > seed_eps).then_some([a, b, c, d])
}

pub(crate) struct Face {
    pub(crate) tri: [usize; 3],
    pub(crate) normal: DVec3,
    pub(crate) offset: f64,
    outside: Vec<usize>,
    eye: usize,
    score: f64,
}

impl Face {
    fn distance(&self, point: DVec3) -> f64 {
        self.normal.dot(point) - self.offset
    }

    fn edges(&self) -> [(usize, usize); 3] {
        let [a, b, c] = self.tri;
        [(a, b), (b, c), (c, a)]
    }
}

struct Builder<'a> {
    points: &'a [DVec3],
    policy: HullPolicy,
    eps: f64,
    interior: DVec3,
    used: Vec<bool>,
}

impl Builder<'_> {
    fn face(
        &self,
        mut tri: [usize; 3],
        opposite: Option<usize>,
        candidates: impl Iterator<Item = usize>,
    ) -> Option<Face> {
        let cross = |[i, j, k]: [usize; 3]| {
            (self.points[j] - self.points[i]).cross(self.points[k] - self.points[i])
        };
        let mut normal = cross(tri);
        let mesh_cut = matches!(self.policy, HullPolicy::MeshCut);
        if mesh_cut {
            let len2 = normal.length_squared();
            if len2 <= 0.0 || !len2.is_finite() {
                return None;
            }
            if normal.dot(self.interior - self.points[tri[0]]) > 0.0 {
                tri.swap(1, 2);
                normal = -normal;
            }
            normal *= 1.0 / sqrt_f64(len2);
        } else {
            if let Some(opp) = opposite
                && normal.dot(self.points[opp] - self.points[tri[0]]) > 0.0
            {
                tri.swap(0, 1);
                normal = cross(tri);
            }
            normal = normal.normalize_or_zero();
            if normal.length_squared() == 0.0 {
                return None;
            }
        }
        let mut face = Face {
            tri,
            normal,
            offset: normal.dot(self.points[tri[0]]),
            outside: Vec::new(),
            eye: tri[0],
            score: 0.0,
        };
        for idx in candidates {
            if self.used[idx] || tri.contains(&idx) {
                continue;
            }
            let distance = face.distance(self.points[idx]);
            if distance > self.eps {
                face.outside.push(idx);
                if distance > face.score || (mesh_cut && distance == face.score && idx > face.eye) {
                    face.eye = idx;
                    face.score = distance;
                }
            }
        }
        Some(face)
    }
}

pub(crate) struct Hull {
    pub(crate) faces: Vec<Face>,
    pub(crate) interior: DVec3,
}

impl Hull {
    pub(crate) fn vertices(&self, points: &[DVec3]) -> Vec<DVec3> {
        let mut ids: Vec<_> = self.faces.iter().flat_map(|face| face.tri).collect();
        ids.sort_unstable();
        ids.dedup();
        ids.into_iter().map(|i| points[i]).collect()
    }
}

pub(crate) fn build(points: &[DVec3], limit: usize, eps: f64, policy: HullPolicy) -> Option<Hull> {
    if limit < 4 {
        return None;
    }
    let [a, b, c, d] = farthest_simplex(points, eps, policy)?;
    let interior = (points[a] + points[b] + points[c] + points[d]) * 0.25;
    let mut builder = Builder {
        points,
        policy,
        eps,
        interior,
        used: vec![false; points.len()],
    };
    let mut faces = Vec::new();
    for [i, j, k, opp] in [[a, b, c, d], [a, d, b, c], [a, c, d, b], [b, d, c, a]] {
        faces.push(builder.face([i, j, k], Some(opp), 0..points.len())?);
    }
    for i in [a, b, c, d] {
        builder.used[i] = true;
    }

    let mesh_cut = matches!(policy, HullPolicy::MeshCut);
    let mut orphans = Vec::new();
    let mut visible = Vec::new();
    let mut cap = Vec::new();
    let mut point_bvh = None;
    let mut stack = Vec::new();
    for _ in 4..limit.min(points.len()) {
        let Some(best) = faces
            .iter()
            .filter(|f| f.score > eps && !builder.used[f.eye])
            .max_by_key(|f| (f.score.to_bits(), f.eye))
        else {
            break;
        };
        let eye = best.eye;
        builder.used[eye] = true;
        let mut horizon = BTreeMap::new();
        orphans.clear();
        visible.clear();
        for face in &faces {
            let sees_eye = face.distance(points[eye]) > eps;
            visible.push(sees_eye);
            if sees_eye {
                for (u, v) in face.edges() {
                    if horizon.remove(&(v, u)).is_none() {
                        horizon.insert((u, v), ());
                    }
                }
                orphans.extend(face.outside.iter().copied());
            }
        }
        if horizon.len() < 3 {
            continue;
        }
        if mesh_cut {
            orphans.retain(|&id| !builder.used[id]);
        }
        orphans.sort_unstable();
        orphans.dedup();

        cap.clear();
        let valid = horizon.into_keys().all(|(u, v)| {
            if let Some(mut face) = builder.face([u, v, eye], None, orphans.iter().copied()) {
                if !mesh_cut {
                    // A grazing cap can expose points absent from the visible
                    // faces' lists. Use the conflicts as a lower bound for the
                    // exact maximum among unconsumed Voxel points.
                    let prior = (face.score > eps).then_some((face.score, face.eye));
                    let bvh = point_bvh.get_or_insert_with(|| PointBvh::from_points(points));
                    if let Some((score, eye)) = bvh.farthest_above_plane(
                        face.normal,
                        face.offset,
                        eps,
                        prior,
                        &builder.used,
                        &mut stack,
                    ) {
                        if prior != Some((score, eye)) {
                            face.outside.push(eye);
                        }
                        face.score = score;
                        face.eye = eye;
                    }
                }
                cap.push(face);
                true
            } else {
                false
            }
        });
        // A failed cap consumes the eye and keeps the previous closed hull.
        if valid {
            let mut visible = visible.iter();
            faces.retain(|_| visible.next() == Some(&false));
            faces.append(&mut cap);
        }
    }
    Some(Hull { faces, interior })
}
