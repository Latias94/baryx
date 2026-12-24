use crate::{FillMode, PhysicsError, Vec3, VhacdParams};
use PhysicsError::{CapacityExceeded, DegenerateShape, InvalidParameter, NonFinite};
use alloc::{vec, vec::Vec};
use baryx_foundation::math::{DVec3, max_f64};
use baryx_geom3d::MAX_FAST_HULL_VERTICES;

impl VhacdParams {
    /// Checks scalar ranges and hard allocation limits independently of any mesh.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        if !self.concavity.is_finite() || !self.convex_radius.is_finite() {
            return Err(NonFinite);
        }
        if !(16..=128).contains(&self.resolution)
            || !(1..=128 * 128 * 128).contains(&self.max_voxels)
            || !(1..=256).contains(&self.max_convex_hulls)
            || !(0.0..=1.0).contains(&self.concavity)
            || self.max_recursion_depth > 16
            || !(1..=128).contains(&self.min_edge_length)
            || !(4..=MAX_FAST_HULL_VERTICES).contains(&self.max_vertices_per_hull)
            || self.convex_radius < 0.0
        {
            return Err(InvalidParameter);
        }
        Ok(())
    }
}

pub(crate) struct Mesh<'a> {
    pub vertices: Vec<Vec3>,
    pub indices: &'a [[u32; 3]],
    pub origin: DVec3,
    pub size: f64,
    pub dims: [u32; 3],
    pub sources: Vec<Vec3>,
}

pub(crate) fn compare(a: &Vec3, b: &Vec3) -> core::cmp::Ordering {
    a.x.total_cmp(&b.x)
        .then(a.y.total_cmp(&b.y))
        .then(a.z.total_cmp(&b.z))
}

impl<'a> Mesh<'a> {
    pub fn new(
        vertices: &[Vec3],
        indices: &'a [[u32; 3]],
        params: &VhacdParams,
    ) -> Result<Self, PhysicsError> {
        params.validate()?;
        if vertices.is_empty() || indices.is_empty() {
            return Err(DegenerateShape);
        }
        if vertices.len() > 1 << 20 || indices.len() > 1 << 20 {
            return Err(CapacityExceeded);
        }
        if vertices.iter().any(|p| !p.is_finite()) {
            return Err(NonFinite);
        }
        let vertices: Vec<_> = vertices.iter().map(|v| v.flush_subnormal()).collect();
        let mut used = vec![false; vertices.len()];
        for &ids in indices {
            for i in ids {
                *used.get_mut(i as usize).ok_or(InvalidParameter)? = true;
            }
            let mut triangle = ids.map(|i| vertices[i as usize]);
            triangle.sort_unstable_by(compare);
            let [a, b, c] = triangle.map(DVec3::from);
            if (b - a).cross(c - a).length_squared() == 0.0 {
                return Err(DegenerateShape);
            }
        }
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        let mut sources = Vec::new();
        for (&p, referenced) in vertices.iter().zip(used) {
            if referenced {
                lo = lo.min(p);
                hi = hi.max(p);
                if params.shrink_wrap {
                    sources.push(p);
                }
            }
        }
        sources.sort_unstable_by(compare);
        sources.dedup();
        let span = DVec3::from(hi) - DVec3::from(lo);
        let longest = max_f64(span.x, max_f64(span.y, span.z));
        if longest <= 0.0
            || (params.fill_mode == FillMode::FloodFill && span.to_array().contains(&0.0))
        {
            return Err(DegenerateShape);
        }
        let size = longest / params.resolution as f64;
        let dims = span.to_array().map(|s| {
            let scaled = s * params.resolution as f64;
            let whole = (scaled / longest) as u32;
            (whole + u32::from(scaled > whole as f64 * longest)).clamp(1, params.resolution)
        });
        if dims.iter().product::<u32>() as usize > params.max_voxels {
            return Err(CapacityExceeded);
        }
        let origin = DVec3::from(lo) + (span - DVec3::from_array(dims.map(f64::from)) * size) * 0.5;
        Ok(Self {
            vertices,
            indices,
            origin,
            size,
            dims,
            sources,
        })
    }
}
