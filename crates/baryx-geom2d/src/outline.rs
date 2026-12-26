//! Deterministic local arc tessellation and world-space clipping.
use crate::{
    ShapeParts2d,
    precision::{Vector64, outward, wide},
    spatial::{slab, valid_box},
    sweep::{Core, valid},
};
use alloc::vec::Vec;
use baryx_foundation::math::{Aabb2, DVec2, Rot2, Transform2, Vec2, atan2};
use core::f32::consts::TAU;

/// Controls discretization of circular surfaces.
#[derive(Clone, Copy, Debug)]
pub struct TessellationConfig2d {
    /// Segments per full turn, clamped to 4 through 4096.
    pub arc_segments: u32,
}
impl Default for TessellationConfig2d {
    fn default() -> Self {
        Self { arc_segments: 24 }
    }
}
/// Geometry which can append its boundary to reusable storage.
pub trait Outline2d {
    /// Append the outline, optionally clipped against a world-space region.
    fn append_outline(
        &self,
        tf: Transform2,
        region: Option<Aabb2>,
        cfg: TessellationConfig2d,
        out: &mut Vec<[Vec2; 2]>,
    );
}
/// Append world-space segments. Solid outlines wind counterclockwise, including reflected shapes.
pub fn outline_shape_2d(
    s: &impl Outline2d,
    t: Transform2,
    cfg: TessellationConfig2d,
    out: &mut Vec<[Vec2; 2]>,
) {
    s.append_outline(t, None, cfg, out)
}
/// Collect a fresh outline.
pub fn outline_segments_2d(
    s: &impl Outline2d,
    t: Transform2,
    cfg: TessellationConfig2d,
) -> Vec<[Vec2; 2]> {
    let mut out = Vec::new();
    outline_shape_2d(s, t, cfg, &mut out);
    out
}
/// Append nonzero portions of boundary segments inside the closed AABB.
pub fn get_segments_in_aabb_2d(
    s: &impl Outline2d,
    t: Transform2,
    region: Aabb2,
    cfg: TessellationConfig2d,
    out: &mut Vec<[Vec2; 2]>,
) {
    if valid_box(region) {
        s.append_outline(t, Some(region), cfg, out)
    }
}
pub(crate) fn emit(
    t: Transform2,
    region: Option<Aabb2>,
    a: Vec2,
    b: Vec2,
    out: &mut Vec<[Vec2; 2]>,
) {
    let a = t.transform_point(a);
    let b = t.transform_point(b);
    if !a.is_finite() || !b.is_finite() {
        return;
    }
    let edge = if let Some(r) = region {
        let d = wide(b).sub(wide(a));
        let Some((l, h)) = slab(r, a, d, 1.) else {
            return;
        };
        [l, h].map(|x| wide(a).add(d.scale(x)).narrow().max(r.min).min(r.max))
    } else {
        [a, b]
    };
    if edge[0] != edge[1] {
        out.push(edge)
    }
}
pub(crate) fn local_box(t: Transform2, r: Aabb2) -> Aabb2 {
    local_bounds(
        t,
        [
            r.min,
            r.max,
            Vec2::new(r.min.x, r.max.y),
            Vec2::new(r.max.x, r.min.y),
        ]
        .map(wide),
    )
}

// Invert the actual rotation matrix, including its small deviation from unit
// length. Allow for rounding in the forward f32 multiply/add and translation:
// one world ULP can be many local ULPs after subtracting a large translation.
pub(crate) fn local_bounds(t: Transform2, points: impl IntoIterator<Item = DVec2>) -> Aabb2 {
    let (c, s) = (f64::from(t.q.cos), f64::from(t.q.sin));
    let inv = 1. / (c * c + s * s);
    points.into_iter().fold(Aabb2::EMPTY, |b, p| {
        let d = p.sub(wide(t.p));
        let x = (c * d.x + s * d.y) * inv;
        let y = (c * d.y - s * d.x) * inv;
        let eps = f64::from(f32::EPSILON);
        let rotation = 2. * eps * (d.x.abs() + d.y.abs());
        let dx = rotation + eps * (c.abs() * p.x.abs() + s.abs() * p.y.abs());
        let dy = rotation + eps * (s.abs() * p.x.abs() + c.abs() * p.y.abs());
        let q = DVec2::new(x, y);
        b.union(outward(q, q, dx, dy))
    })
}
impl<S: ShapeParts2d> Outline2d for S {
    fn append_outline(
        &self,
        t: Transform2,
        region: Option<Aabb2>,
        cfg: TessellationConfig2d,
        out: &mut Vec<[Vec2; 2]>,
    ) {
        if !valid(t) {
            return;
        }
        let count = cfg.arc_segments.clamp(4, 4096);
        let visit = |_: u32, s: &crate::Shape2d, t: Transform2| {
            if !valid(t)
                || s.validate().is_err()
                || region.is_some_and(|r| !r.intersects(s.compute_aabb(t)))
            {
                return false;
            }
            let core = Core::new(s, Transform2::IDENTITY);
            let v = core.points();
            let r = core.r;
            let mut line = |a, b| emit(t, region, a, b, out);
            if v.len() == 2 && r == 0. {
                line(v[0], v[1]);
                return false;
            }
            let circle = v.len() == 1 || v[0] == v[1];
            let normal = |i: usize| {
                let e = v[(i + 1) % v.len()] - v[i];
                Vec2::new(e.y, -e.x).normalize_or_zero()
            };
            for (i, &a) in v.iter().enumerate() {
                let b = v[(i + 1) % v.len()];
                let n = if circle { Vec2::X } else { normal(i) };
                if !circle {
                    line(a + n * r, b + n * r)
                }
                if r == 0. {
                    continue;
                }
                let next = if circle { n } else { normal((i + 1) % v.len()) };
                let angle = if circle {
                    TAU
                } else if v.len() == 2 {
                    TAU * 0.5
                } else {
                    atan2(n.perp_dot(next), n.dot(next))
                };
                let steps = ((angle / TAU * count as f32 + 0.5) as u32).max(1);
                let mut prev = b + n * r;
                for k in 1..=steps {
                    let dir = if k == steps {
                        next
                    } else {
                        Rot2::from_radians(angle * k as f32 / steps as f32).rotate(n)
                    };
                    let p = b + dir * r;
                    line(prev, p);
                    prev = p;
                }
                if circle {
                    break;
                }
            }
            false
        };
        if let Some(r) = region {
            self.visit_region(t, r, visit);
        } else {
            self.visit_parts(t, visit);
        }
    }
}
