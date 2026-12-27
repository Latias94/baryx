use super::{FrameView, Pin, is_bit_set};
use crate::{Result, SoftBodyRayHit3d, finite, require};
use baryx_3d::{Aabb3, DVec3, Vec3, WorldPos3};
use baryx_foundation::math::{abs_f64, clamp_f64, flush_subnormal_f32, min_f64, sqrt_f64};

pub(crate) struct DebugReader<'a, P> {
    view: &'a FrameView<'a, P>,
    shift: DVec3,
}
impl<'a, P> core::ops::Deref for DebugReader<'a, P> {
    type Target = FrameView<'a, P>;
    fn deref(&self) -> &Self::Target {
        self.view
    }
}
impl<P: WorldPos3> DebugReader<'_, P> {
    fn relative(&self, local: Vec3) -> Vec3 {
        let oriented = if self.local_frame_active {
            self.ref_rot.rotate(local)
        } else {
            local
        };
        (self.shift + DVec3::from(oriented)).sub_to_f32(DVec3::ZERO)
    }

    pub fn edge_disabled(&self, i: usize) -> bool {
        self.is_edge_torn(i)
    }

    pub fn bend_torn(&self, i: usize) -> bool {
        is_bit_set(&self.torn_bends, i)
    }

    pub fn face_torn(&self, i: usize) -> bool {
        self.is_face_torn(i)
    }

    #[inline]
    pub fn face(&self, face_index: usize) -> [usize; 3] {
        self.load_face(face_index)
    }

    #[inline]
    pub fn edge(&self, edge_index: usize) -> [usize; 2] {
        self.load_edge(edge_index)
    }

    #[inline]
    pub fn bend(&self, bend_index: usize) -> [usize; 4] {
        self.load_bend(bend_index)
    }

    #[inline]
    pub fn x(&self, index: usize) -> Vec3 {
        let oriented = self.load_oriented_x(index);
        (self.shift + DVec3::from(oriented)).sub_to_f32(DVec3::ZERO)
    }

    pub fn pin_tag(&self, i: usize) -> u32 {
        match self.pins[i] {
            Pin::Free => 0,
            Pin::Fixed(_) => 1,
            Pin::Body(..) => 2,
        }
    }
    pub fn pin_anchor(&self, i: usize) -> Vec3 {
        self.relative(match self.pins[i] {
            Pin::Free => Vec3::ZERO,
            Pin::Fixed(x) | Pin::Body(_, x) => x,
        })
    }
    pub fn skinned_target(&self, i: usize) -> Vec3 {
        self.relative(self.skinned_curr[i])
    }
    pub fn skinned_normal(&self, i: usize) -> Vec3 {
        let n = self.skinned_normals[i];
        if self.local_frame_active {
            self.ref_rot.rotate(n)
        } else {
            n
        }
    }
}

impl<P: WorldPos3> FrameView<'_, P> {
    pub(crate) fn debug_batches<T>(
        &self,
        origin: P,
        count: usize,
        read: impl Fn(&DebugReader<'_, P>, usize) -> Option<T>,
        mut emit: impl FnMut(T),
    ) {
        let reader = DebugReader {
            view: self,
            shift: self.origin.to_dvec3() - origin.to_dvec3(),
        };
        for i in 0..count {
            if let Some(item) = read(&reader, i) {
                emit(item);
            }
        }
    }
    pub fn world_aabb(&self, radii: &[f32], margin: f32) -> Aabb3 {
        let origin = self.origin;
        let count = self.active_particles;
        let first_x = self.load_oriented_x(0);
        let mut lo = first_x;
        let mut hi = first_x;
        for i in 0..count {
            let x = self.load_oriented_x(i);
            let r = if let Some(&rad) = radii.get(i) {
                rad
            } else {
                self.dyn_radii[i]
            };
            let pad = Vec3::splat(r + margin);
            lo = lo.min(x - pad);
            hi = hi.max(x + pad);
        }
        origin.conservative_world_aabb(Aabb3::new(lo, hi))
    }

    /// Zero-allocation double-precision Moller-Trumbore raycast against surface triangles.
    pub fn cast_ray(
        &self,
        faces: &[[usize; 3]],
        ray_origin: P,
        dir: Vec3,
        max_t: f32,
    ) -> Result<Option<SoftBodyRayHit3d<P>>> {
        finite(ray_origin.to_dvec3().is_finite() && dir.is_finite() && max_t.is_finite())?;
        require(dir != Vec3::ZERO && max_t >= 0.0)?;
        if faces.is_empty() {
            return Ok(None);
        }
        let count = self.active_particles;
        if count == 0 {
            return Ok(None);
        }
        let frame_origin = self.origin;
        let o = ray_origin.to_dvec3() - frame_origin.to_dvec3();
        let d = DVec3::new(f64::from(dir.x), f64::from(dir.y), f64::from(dir.z));
        let mut best_t = f64::from(max_t);

        // Coarse local AABB slab reject before scanning triangles.
        let mut lo = self.load_oriented_x(0);
        let mut hi = lo;
        for i in 1..count {
            let p = self.load_oriented_x(i);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        if !ray_aabb_intersects(o, d, best_t, lo, hi) {
            return Ok(None);
        }

        let mut best: Option<(f64, usize, [f32; 3], Vec3, bool)> = None;
        for face_index in 0..faces.len() {
            if self.is_face_torn(face_index) {
                continue;
            }
            let [i0, i1, i2] = self.load_face(face_index);
            let p0 = self.load_oriented_x(i0);
            let p1 = self.load_oriented_x(i1);
            let p2 = self.load_oriented_x(i2);

            let a = DVec3::new(f64::from(p0.x), f64::from(p0.y), f64::from(p0.z));
            let b = DVec3::new(f64::from(p1.x), f64::from(p1.y), f64::from(p1.z));
            let c = DVec3::new(f64::from(p2.x), f64::from(p2.y), f64::from(p2.z));

            let e1 = b - a;
            let e2 = c - a;
            let pvec = d.cross(e2);
            let det = e1.dot(pvec);
            if abs_f64(det) < 1e-18 {
                continue;
            }
            let inv_det = 1.0 / det;
            let tvec = o - a;
            let u = tvec.dot(pvec) * inv_det;
            if !(-1e-9..=1.0 + 1e-9).contains(&u) {
                continue;
            }
            let qvec = tvec.cross(e1);
            let v = d.dot(qvec) * inv_det;
            if v < -1e-9 || u + v > 1.0 + 1e-9 {
                continue;
            }
            let t = e2.dot(qvec) * inv_det;
            if t < 0.0 || t > best_t || !t.is_finite() {
                continue;
            }
            if best.is_some_and(|(bt, bi, _, _, _)| t > bt || (t == bt && face_index >= bi)) {
                continue;
            }
            let raw_n = e1.cross(e2);
            let n_len = sqrt_f64(raw_n.dot(raw_n));
            if n_len < 1e-18 {
                continue;
            }
            let inv_n = 1.0 / n_len;
            let back_face = det < 0.0;
            let sign = if back_face { -1.0 } else { 1.0 };
            let normal = Vec3::new(
                (raw_n.x * inv_n * sign) as f32,
                (raw_n.y * inv_n * sign) as f32,
                (raw_n.z * inv_n * sign) as f32,
            )
            .flush_subnormal();
            let bu = clamp_f64(u, 0.0, 1.0);
            let bv = clamp_f64(v, 0.0, 1.0 - bu);
            let bw = 1.0 - bu - bv;
            best_t = t;
            best = Some((
                t,
                face_index,
                [bw as f32, bu as f32, bv as f32],
                normal,
                back_face,
            ));
        }

        Ok(best.map(|(t, face_index, barycentric, normal, back_face)| {
            let local_hit = DVec3::new(o.x + d.x * t, o.y + d.y * t, o.z + d.z * t);
            let world_hit = P::from_dvec3(frame_origin.to_dvec3() + local_hit);
            SoftBodyRayHit3d {
                t: flush_subnormal_f32(t as f32),
                point: world_hit,
                normal,
                face_index,
                barycentric,
                back_face,
            }
        }))
    }
}

fn ray_aabb_intersects(o: DVec3, d: DVec3, max_t: f64, lo: Vec3, hi: Vec3) -> bool {
    let mut tmin = 0.0_f64;
    let mut tmax = max_t;
    for (oc, dc, minc, maxc) in [
        (o.x, d.x, f64::from(lo.x) - 1e-5, f64::from(hi.x) + 1e-5),
        (o.y, d.y, f64::from(lo.y) - 1e-5, f64::from(hi.y) + 1e-5),
        (o.z, d.z, f64::from(lo.z) - 1e-5, f64::from(hi.z) + 1e-5),
    ] {
        if dc == 0.0 {
            if oc < minc || oc > maxc {
                return false;
            }
        } else {
            let inv = 1.0 / dc;
            let (t0, t1) = if inv >= 0.0 {
                ((minc - oc) * inv, (maxc - oc) * inv)
            } else {
                ((maxc - oc) * inv, (minc - oc) * inv)
            };
            if t0 > tmin {
                tmin = t0;
            }
            tmax = min_f64(tmax, t1);
            if tmin > tmax {
                return false;
            }
        }
    }
    true
}
