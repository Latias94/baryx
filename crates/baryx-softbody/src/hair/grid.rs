use super::StrandGradient3d;
use crate::{Result, SoftBodyAsset3d, finite, require};
use alloc::{vec, vec::Vec};
use baryx_3d::{Quat, Vec3};
use baryx_foundation::{
    hash::CanonicalHasher,
    math::{clamp_f32, flush_subnormal_f32, max_f32},
};

/// Configuration for the fixed-size deterministic 3D Eulerian hair velocity/density clumping grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HairGridConfig3d {
    /// Enables the 3D hair clumping grid (default `false`).
    pub enabled: bool,
    /// Grid resolution `[nx, ny, nz]` (each in `2..=64`, total cells `<= 65536`).
    pub grid_dims: [u32; 3],
    /// Padding added around rest bounds in metres (`>= 0.0`, default `0.1`).
    pub padding: f32,
    /// Root-to-tip velocity blending fraction toward cell average velocity (`0.0..=1.0`,
    /// defined at 360 Hz and automatically step-adjusted via [`StrandGradient3d::make_step_dependent`]).
    pub velocity_blend: StrandGradient3d,
    /// Density restoration force multiplier pushing local hair density toward rest density (`>= 0.0`).
    pub density_force_factor: f32,
}

impl Default for HairGridConfig3d {
    fn default() -> Self {
        Self {
            enabled: false,
            grid_dims: [8, 8, 8],
            padding: 0.1,
            velocity_blend: StrandGradient3d::new(0.05, 0.01, 0.0, 1.0),
            density_force_factor: 0.0,
        }
    }
}

impl HairGridConfig3d {
    pub(crate) fn validate(self) -> Result {
        self.velocity_blend.validate()?;
        finite(self.padding.is_finite() && self.density_force_factor.is_finite())?;
        require(
            self.padding >= 0.0
                && self.density_force_factor >= 0.0
                && (0.0..=1.0).contains(&self.velocity_blend.min)
                && (0.0..=1.0).contains(&self.velocity_blend.max),
        )?;
        if self.enabled {
            require(self.grid_dims.iter().all(|&d| (2..=64).contains(&d)))?;
            let total = (self.grid_dims[0] as usize)
                * (self.grid_dims[1] as usize)
                * (self.grid_dims[2] as usize);
            require(total <= 65_536)?;
        }
        Ok(())
    }

    pub(crate) fn hash(self, h: &mut CanonicalHasher) -> Result {
        h.push_u32(self.enabled as u32);
        for d in self.grid_dims {
            h.push_u32(d);
        }
        h.push_f32(self.padding)?;
        self.velocity_blend.hash(h)?;
        h.push_f32(self.density_force_factor)?;
        Ok(())
    }
}

/// Preallocated fixed-size 3D Eulerian clumping grid scratch (0 steady-state heap allocations).
pub(crate) struct HairGridScratch {
    dims: [usize; 3],
    bounds_min: Vec3,
    bounds_scale: Vec3,
    rest_anchor: Vec3,
    has_pinned_anchors: bool,
    cells: Vec<[f32; 4]>,
    neutral_density: Vec<f32>,
}

impl HairGridScratch {
    pub fn new(asset: &SoftBodyAsset3d, cfg: HairGridConfig3d) -> Self {
        if !cfg.enabled || asset.rest.is_empty() {
            return Self {
                dims: [0, 0, 0],
                bounds_min: Vec3::ZERO,
                bounds_scale: Vec3::ZERO,
                rest_anchor: Vec3::ZERO,
                has_pinned_anchors: false,
                cells: Vec::new(),
                neutral_density: Vec::new(),
            };
        }
        let dims = [
            cfg.grid_dims[0] as usize,
            cfg.grid_dims[1] as usize,
            cfg.grid_dims[2] as usize,
        ];
        let total = dims[0] * dims[1] * dims[2];
        let mut lo = asset.rest[0];
        let mut hi = lo;
        for &p in &asset.rest[1..] {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let pad = Vec3::splat(max_f32(cfg.padding, 0.05));
        lo -= pad;
        hi += pad;
        let extent = (hi - lo).max(Vec3::splat(1e-3));
        let bounds_scale = Vec3::new(
            (dims[0] - 1) as f32 / extent.x,
            (dims[1] - 1) as f32 / extent.y,
            (dims[2] - 1) as f32 / extent.z,
        );
        let mut pin_sum = Vec3::ZERO;
        let mut pin_count = 0usize;
        let mut all_sum = Vec3::ZERO;
        for (i, &p) in asset.rest.iter().enumerate() {
            all_sum += p;
            if asset.weights[i] == 0.0 {
                pin_sum += p;
                pin_count += 1;
            }
        }
        let (rest_anchor, has_pinned_anchors) = if pin_count > 0 {
            (pin_sum * (1.0 / pin_count as f32), true)
        } else {
            (all_sum * (1.0 / asset.rest.len() as f32), false)
        };
        let mut grid = Self {
            dims,
            bounds_min: lo,
            bounds_scale,
            rest_anchor,
            has_pinned_anchors,
            cells: vec![[0.0; 4]; total],
            neutral_density: vec![0.0; total],
        };
        // Populate neutral rest density once from rest vertices.
        for (i, &p) in asset.rest.iter().enumerate() {
            if asset.weights[i] > 0.0 {
                let mass = 1.0 / asset.weights[i];
                let (base, f) = grid.pos_to_cell(p);
                let sy = grid.dims[0];
                let sz = grid.dims[0] * grid.dims[1];
                let fx = [1.0 - f.x, f.x];
                let fy = [1.0 - f.y, f.y];
                let fz = [1.0 - f.z, f.z];
                for (dz, &wz) in fz.iter().enumerate() {
                    for (dy, &wy) in fy.iter().enumerate() {
                        for (dx, &wx) in fx.iter().enumerate() {
                            let idx = base + dx + dy * sy + dz * sz;
                            grid.neutral_density[idx] += wx * wy * wz * mass;
                        }
                    }
                }
            }
        }
        grid
    }

    #[inline]
    fn pos_to_cell(&self, p: Vec3) -> (usize, Vec3) {
        let max_c = Vec3::new(
            (self.dims[0] - 1) as f32,
            (self.dims[1] - 1) as f32,
            (self.dims[2] - 1) as f32,
        );
        let rel = Vec3::new(
            clamp_f32(
                (p.x - self.bounds_min.x) * self.bounds_scale.x,
                0.0,
                max_c.x,
            ),
            clamp_f32(
                (p.y - self.bounds_min.y) * self.bounds_scale.y,
                0.0,
                max_c.y,
            ),
            clamp_f32(
                (p.z - self.bounds_min.z) * self.bounds_scale.z,
                0.0,
                max_c.z,
            ),
        );
        let ix = (rel.x as usize).min(self.dims[0] - 2);
        let iy = (rel.y as usize).min(self.dims[1] - 2);
        let iz = (rel.z as usize).min(self.dims[2] - 2);
        let frac = Vec3::new(rel.x - ix as f32, rel.y - iy as f32, rel.z - iz as f32);
        let base = ix + iy * self.dims[0] + iz * self.dims[0] * self.dims[1];
        (base, frac)
    }

    /// Accumulates particle velocities and densities into the 3D grid, normalizes, and blends
    /// each movable particle's velocity toward the local neighborhood average plus optional
    /// neutral-density restoration force (0 heap allocations, deterministic order).
    ///
    /// When `!local_frame_active`, transforms queries into the asset's rest frame accounting for
    /// `initial_rot` and live root/centroid translation so rotated or translating world-space hair
    /// stays aligned with its rest density field.
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &mut self,
        cfg: HairGridConfig3d,
        asset: &SoftBodyAsset3d,
        x: &[Vec3],
        vel: &mut [Vec3],
        w: &[f32],
        initial_rot: Quat,
        local_frame_active: bool,
        h: f32,
    ) {
        if !cfg.enabled || self.cells.is_empty() {
            return;
        }
        self.cells.fill([0.0; 4]);
        let sy = self.dims[0];
        let sz = self.dims[0] * self.dims[1];

        let live_anchor = if local_frame_active {
            Vec3::ZERO
        } else {
            let base_n = asset.rest.len().min(x.len());
            let mut sum = Vec3::ZERO;
            let mut cnt = 0usize;
            if self.has_pinned_anchors {
                for i in 0..base_n {
                    if asset.weights[i] == 0.0 {
                        sum += x[i];
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                sum * (1.0 / cnt as f32)
            } else if base_n > 0 {
                for &p in &x[..base_n] {
                    sum += p;
                }
                sum * (1.0 / base_n as f32)
            } else {
                Vec3::ZERO
            }
        };
        let to_grid = |p: Vec3| -> Vec3 {
            if local_frame_active {
                p
            } else {
                (self.rest_anchor + initial_rot.inv_rotate(p - live_anchor)).flush_subnormal()
            }
        };

        // 1. Deterministic trilinear accumulation in canonical particle index order.
        for i in 0..x.len() {
            if w[i] <= 0.0 {
                continue;
            }
            let mass = 1.0 / w[i];
            let (base, f) = self.pos_to_cell(to_grid(x[i]));
            let fx = [1.0 - f.x, f.x];
            let fy = [1.0 - f.y, f.y];
            let fz = [1.0 - f.z, f.z];
            let v = vel[i];
            for (dz, &wz) in fz.iter().enumerate() {
                for (dy, &wy) in fy.iter().enumerate() {
                    for (dx, &wx) in fx.iter().enumerate() {
                        let wt = wx * wy * wz * mass;
                        let cell = &mut self.cells[base + dx + dy * sy + dz * sz];
                        cell[0] += v.x * wt;
                        cell[1] += v.y * wt;
                        cell[2] += v.z * wt;
                        cell[3] += wt;
                    }
                }
            }
        }

        // 2. Normalize cell velocities by accumulated mass density.
        for cell in &mut self.cells {
            if cell[3] > 1e-12 {
                let inv = 1.0 / cell[3];
                cell[0] = flush_subnormal_f32(cell[0] * inv);
                cell[1] = flush_subnormal_f32(cell[1] * inv);
                cell[2] = flush_subnormal_f32(cell[2] * inv);
            }
        }

        // 3. Blend particle velocities and apply density gradient restoration.
        let dt_ratio = max_f32(1e-6, h * 360.0);
        for i in 0..x.len() {
            if w[i] <= 0.0 {
                continue;
            }
            let (base, f) = self.pos_to_cell(to_grid(x[i]));
            let fx = [1.0 - f.x, f.x];
            let fy = [1.0 - f.y, f.y];
            let fz = [1.0 - f.z, f.z];
            let mut v_avg = Vec3::ZERO;
            for (dz, &wz) in fz.iter().enumerate() {
                for (dy, &wy) in fy.iter().enumerate() {
                    for (dx, &wx) in fx.iter().enumerate() {
                        let wt = wx * wy * wz;
                        let c = self.cells[base + dx + dy * sy + dz * sz];
                        v_avg.x += c[0] * wt;
                        v_avg.y += c[1] * wt;
                        v_avg.z += c[2] * wt;
                    }
                }
            }
            let frac = asset.strand_fractions.get(i).copied().unwrap_or(0.5);
            let k = cfg.velocity_blend.sample_step_dependent(frac, dt_ratio);
            if k > 0.0 {
                vel[i] = (vel[i] + (v_avg - vel[i]) * k).flush_subnormal();
            }
            if cfg.density_force_factor > 0.0 {
                let dd = |off: usize| -> f32 {
                    let idx = base + off;
                    self.cells[idx][3] - self.neutral_density[idx]
                };
                let dd000 = dd(0);
                let dd100 = dd(1);
                let dd010 = dd(sy);
                let dd110 = dd(sy + 1);
                let dd001 = dd(sz);
                let dd101 = dd(sz + 1);
                let dd011 = dd(sz + sy);
                let dd111 = dd(sz + sy + 1);
                let force_grid = Vec3::new(
                    fy[0] * fz[0] * (dd000 - dd100)
                        + fy[1] * fz[0] * (dd010 - dd110)
                        + fy[0] * fz[1] * (dd001 - dd101)
                        + fy[1] * fz[1] * (dd011 - dd111),
                    fx[0] * fz[0] * (dd000 - dd010)
                        + fx[1] * fz[0] * (dd100 - dd110)
                        + fx[0] * fz[1] * (dd001 - dd011)
                        + fx[1] * fz[1] * (dd101 - dd111),
                    fx[0] * fy[0] * (dd000 - dd001)
                        + fx[1] * fy[0] * (dd100 - dd101)
                        + fx[0] * fy[1] * (dd010 - dd011)
                        + fx[1] * fy[1] * (dd110 - dd111),
                );
                let force = if local_frame_active {
                    force_grid
                } else {
                    initial_rot.rotate(force_grid)
                };
                vel[i] = (vel[i] + force * (cfg.density_force_factor * h * w[i])).flush_subnormal();
            }
        }
    }
}
