//! Conservative advancement against the convex hull of two moving balls.
use crate::LocalColliderShape3d as Shape;
use baryx_3d::Vec3;
use baryx_foundation::math::{max_f32, min_f32};

type Ball = (Vec3, f32);
fn balls(shape: Shape) -> Option<[Ball; 2]> {
    match shape {
        Shape::Sphere { center, radius } => Some([(center, radius); 2]),
        Shape::Capsule { a, b, radius } => Some([(a, radius), (b, radius)]),
        Shape::TaperedCapsule {
            a,
            b,
            radius_a,
            radius_b,
        } => Some([(a, radius_a), (b, radius_b)]),
        _ => None,
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Sweep {
    start: Shape,
    end: Shape,
    lo: Vec3,
    hi: Vec3,
    min_radius: f32,
}
impl Sweep {
    pub fn new(start: Shape, end: Shape) -> Option<Self> {
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        let mut min_radius = f32::MAX;
        for (p, r) in balls(start)?.into_iter().chain(balls(end)?) {
            lo = lo.min(p - Vec3::splat(r));
            hi = hi.max(p + Vec3::splat(r));
            min_radius = min_f32(min_radius, r);
        }
        Some(Self {
            start,
            end,
            lo,
            hi,
            min_radius,
        })
    }

    pub fn contact(self, from: Vec3, to: Vec3, r: f32) -> Option<(Vec3, f32, f32)> {
        let lo = from.min(to) - Vec3::splat(r);
        let hi = from.max(to) + Vec3::splat(r);
        if lo.x > self.hi.x
            || lo.y > self.hi.y
            || lo.z > self.hi.z
            || hi.x < self.lo.x
            || hi.y < self.lo.y
            || hi.z < self.lo.z
        {
            return None;
        }
        let start = balls(self.start)?;
        let end = balls(self.end)?;
        let threshold = 0.5 * (r + self.min_radius);
        if (0..2).all(|i| {
            let dx = (to - from) - (end[i].0 - start[i].0);
            dx.length_squared() <= threshold * threshold
        }) {
            return None;
        }

        // For a fixed separating normal each endpoint's support gap is affine
        // in time, even for rotating, stretching and changing-radius proxies.
        // The first zero of either gap is a lower bound on the time of impact.
        let mut t = 0.0;
        for iteration in 0..32 {
            let shape = Shape::lerp(self.start, self.end, t);
            let p = from.lerp(to, t);
            let gap = shape.signed_distance(p) - r;
            let tol = max_f32(1e-7, (r + self.min_radius) * 1e-5);
            // Expanding the particle does not change the closest feature.
            let (n, _, u) = shape.evaluate_contact(p, r + max_f32(gap, 0.0) * 1.01 + 2.0 * tol)?;
            let current = balls(shape)?;
            let mut advance = 1.0;
            let mut depth = 0.0;
            for i in 0..2 {
                let d = (end[i].0 - to).dot(n) + end[i].1 + r;
                depth = max_f32(depth, d);
                if d > 0.0 {
                    let sep = max_f32(0.0, (p - current[i].0).dot(n) - current[i].1 - r);
                    advance = min_f32(advance, sep / (sep + d));
                }
            }
            if depth <= 0.0 {
                return None;
            }
            let next = t + (1.0 - t) * advance;
            if gap <= tol || next <= t || iteration == 31 {
                // Keep tangential travel. Transport the entry supporting plane
                // to the end pose, conservatively retaining it on stagnation.
                return Some((n, depth + tol, u));
            }
            t = next;
        }
        None
    }
}
