//! Deterministic CPU readback for interleaved vertex and affine palette buffers.
use crate::{
    Result, SoftBodyController3d, finite, require, skeleton_binding::validate_pose,
    state::effective_split_capacity,
};
use alloc::{vec, vec::Vec};
use baryx_3d::{Transform3, Vec3, WorldPos3};
use baryx_foundation::{
    fp_guard::DeterministicFpGuard,
    math::{abs_f32, build_orthonormal_basis},
};

/// Three consecutive float4 attributes with a 48-byte stride.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct RenderVertex3d {
    /// Relative world position, w = 1.
    pub position: [f32; 4],
    /// Area-weighted unit normal, w = 0.
    pub normal: [f32; 4],
    /// Orthogonal unit tangent with bitangent sign in w.
    pub tangent: [f32; 4],
}
/// Row-major affine 3x4 matrix with implicit fourth row (0, 0, 0, 1).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct SkinMatrix3d {
    /// Dot each row with a homogeneous position.
    pub rows: [[f32; 4]; 3],
}
/// Writes pose times inverse bind in palette order, leaving spare slots untouched.
pub fn write_bone_skin_matrices(
    poses: &[Transform3],
    inv_bind: &[Transform3],
    out: &mut [SkinMatrix3d],
) -> Result<usize> {
    let _fp = DeterministicFpGuard::enter();
    require(poses.len() == inv_bind.len() && out.len() >= poses.len())?;
    for (&p, &b) in poses.iter().zip(inv_bind) {
        validate_pose(validate_pose(p)? * validate_pose(b)?)?;
    }
    for ((&p, &b), dst) in poses.iter().zip(inv_bind).zip(out) {
        let m = validate_pose(validate_pose(p)? * validate_pose(b)?)?;
        let [x, y, z] = [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| m.q.rotate(axis).flush_subnormal());
        let t = m.p.flush_subnormal();
        dst.rows = [
            [x.x, y.x, z.x, t.x],
            [x.y, y.y, z.y, t.y],
            [x.z, y.z, z.z, t.z],
        ];
    }
    Ok(poses.len())
}

/// Summary relative to the last successful write using this scratch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderWrite3d {
    /// Active vertices including split seam copies.
    pub vertex_count: u32,
    /// Advances when vertex count, face connectivity or tear flags change.
    pub topology_epoch: u64,
    /// Advances when any output page changes.
    pub pose_epoch: u64,
    /// Number of changed 64-vertex pages.
    pub dirty_page_count: u32,
}

#[derive(Clone, Copy, Default)]
struct Basis {
    n: Vec3,
    t: Vec3,
    b: Vec3,
}

/// One persistent staging cache per stream. Rebuilds incidence only on topology changes.
pub struct RenderReadbackScratch3d {
    positions: Vec<Vec3>,
    faces: Vec<[usize; 3]>,
    previous_faces: Vec<[usize; 3]>,
    offsets: Vec<usize>,
    incident: Vec<usize>,
    bases: Vec<Basis>,
    previous: Vec<RenderVertex3d>,
    dirty: Vec<u64>,
    last: RenderWrite3d,
}
impl RenderReadbackScratch3d {
    /// Reserves the controller's full vertex-split capacity and all face storage.
    pub fn new<P: WorldPos3 + 'static>(controller: &SoftBodyController3d<P>) -> Result<Self> {
        let a = controller.asset();
        let n = a.particle_count() + effective_split_capacity(a, controller.config())?;
        let m = a.faces().len();
        Ok(Self {
            positions: vec![Vec3::ZERO; n],
            faces: vec![[0; 3]; m],
            previous_faces: vec![[0; 3]; m],
            offsets: vec![0; n + 1],
            incident: vec![0; m * 3],
            bases: vec![Basis::default(); m],
            previous: vec![RenderVertex3d::default(); n],
            dirty: vec![0; n.div_ceil(4096)],
            last: RenderWrite3d::default(),
        })
    }
    /// Bit i in little-endian bit order marks page i (vertices 64*i through 64*i+63).
    pub fn dirty_pages(&self) -> &[u64] {
        &self.dirty
    }

    fn rebuild(&mut self, n: usize) {
        self.offsets[..=n].fill(0);
        for face in &self.faces {
            if face[0] != usize::MAX {
                for &i in face {
                    self.offsets[i] += 1;
                }
            }
        }
        for i in 1..=n {
            self.offsets[i] += self.offsets[i - 1];
        }
        // Fill backwards from row ends, yielding ascending face IDs and row starts.
        for (fi, face) in self.faces.iter().enumerate().rev() {
            if face[0] != usize::MAX {
                for &i in face {
                    self.offsets[i] -= 1;
                    self.incident[self.offsets[i]] = fi;
                }
            }
        }
        self.previous_faces.copy_from_slice(&self.faces);
    }
}

impl<P: WorldPos3 + 'static> SoftBodyController3d<P> {
    /// Writes every active vertex. UVs, when supplied, include active split vertices.
    /// Missing or degenerate UVs use a deterministic orthogonal tangent. Isolated
    /// vertices use +Y. The first write and topology changes dirty every page.
    pub fn write_render_vertices(
        &self,
        origin: P,
        uv: Option<&[[f32; 2]]>,
        out: &mut [RenderVertex3d],
        scratch: &mut RenderReadbackScratch3d,
    ) -> Result<RenderWrite3d> {
        let _fp = DeterministicFpGuard::enter();
        let s = scratch;
        let n = self
            .shared
            .read_render_snapshot(origin, &mut s.positions, &mut s.faces)?;
        require(out.len() >= n)?;
        if let Some(uv) = uv {
            require(uv.len() >= n)?;
            finite(uv[..n].iter().flatten().all(|v| v.is_finite()))?;
        }
        for (face, basis) in s.faces.iter().zip(&mut s.bases) {
            let [a, b, c] = *face;
            if a == usize::MAX {
                continue;
            }
            let e = s.positions[b] - s.positions[a];
            let f = s.positions[c] - s.positions[a];
            *basis = Basis {
                n: e.cross(f),
                ..Basis::default()
            };
            if let Some(uv) = uv {
                let [u, v] = uv[a];
                let (du, dv) = (uv[b][0] - u, uv[b][1] - v);
                let (su, sv) = (uv[c][0] - u, uv[c][1] - v);
                let det = du * sv - dv * su;
                finite(det.is_finite())?;
                if abs_f32(det) > 1e-20 && basis.n != Vec3::ZERO {
                    let area2 = basis.n.length();
                    let weight = if det < 0.0 { -area2 } else { area2 };
                    basis.t = (e * sv - f * dv).normalize_or_zero() * weight;
                    basis.b = (f * du - e * su).normalize_or_zero() * weight;
                }
            }
            finite(basis.n.is_finite() && basis.t.is_finite() && basis.b.is_finite())?;
        }
        let changed = s.last.vertex_count as usize != n || s.faces != s.previous_faces;
        if changed {
            s.rebuild(n);
            s.last.topology_epoch = s.last.topology_epoch.wrapping_add(1);
        }
        s.dirty.fill(0);
        for (i, dst) in out[..n].iter_mut().enumerate() {
            let mut sum = Basis::default();
            for &fi in &s.incident[s.offsets[i]..s.offsets[i + 1]] {
                let face = s.bases[fi];
                sum.n += face.n;
                sum.t += face.t;
                sum.b += face.b;
            }
            let mut normal = sum.n.normalize_or_zero();
            if normal == Vec3::ZERO {
                normal = Vec3::Y;
            }
            let mut tangent = (sum.t - normal * normal.dot(sum.t)).normalize_or_zero();
            if tangent == Vec3::ZERO {
                tangent = build_orthonormal_basis(normal).0;
            }
            let sign = if normal.cross(tangent).dot(sum.b) < 0.0 {
                -1.0
            } else {
                1.0
            };
            let pack = |v: Vec3, w: f32| {
                let v = v.flush_subnormal();
                [v.x, v.y, v.z, w]
            };
            *dst = RenderVertex3d {
                position: pack(s.positions[i], 1.0),
                normal: pack(normal, 0.0),
                tangent: pack(tangent, sign),
            };
            if changed || s.previous[i] != *dst {
                s.dirty[i / 4096] |= 1u64 << ((i / 64) % 64);
                s.previous[i] = *dst;
            }
        }
        s.last.vertex_count = n as u32;
        s.last.dirty_page_count = s.dirty.iter().map(|v| v.count_ones()).sum();
        if s.last.dirty_page_count > 0 {
            s.last.pose_epoch = s.last.pose_epoch.wrapping_add(1);
        }
        Ok(s.last)
    }
}
