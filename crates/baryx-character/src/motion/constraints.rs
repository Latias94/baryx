use super::Hit;
use crate::state::{Tuning, Vector};
use alloc::vec::Vec;
use baryx_foundation::math::{max_f32, min_f32};

#[derive(Clone, Copy)]
struct Constraint<V> {
    normal: V,
    offset: f32,
    priority: u8,
}

pub(super) struct Constraints<V: Vector> {
    entries: Vec<Constraint<V>>,
    pub(super) planes: Vec<V::Plane>,
}

impl<V: Vector> Default for Constraints<V> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            planes: Vec::new(),
        }
    }
}

impl<V: Vector> Constraints<V> {
    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.planes.clear();
    }

    pub(super) fn add(
        &mut self,
        normal: V,
        minimum: f32,
        priority: u8,
        limit: usize,
        current_vel: Option<V>,
    ) -> bool {
        if normal == V::ZERO || !normal.finite() || !minimum.is_finite() {
            return false;
        }
        // Tight normal dedup (~0.00018 deg) avoids the 140x gap against blocking()'s 1e-5 threshold.
        if let Some(index) = self
            .entries
            .iter()
            .position(|old| (old.normal - normal).length_squared() <= 1e-11)
        {
            let old = self.entries[index];
            let stricter_for_vel = current_vel.is_some_and(|vel| normal.dot(vel) < minimum - 1e-6);
            if old.offset >= minimum && !stricter_for_vel {
                return false;
            }
            let next_offset = max_f32(old.offset, minimum);
            let next_priority = old.priority.max(priority);
            self.entries[index] = Constraint {
                normal,
                offset: next_offset,
                priority: next_priority,
            };
            self.planes[index] = V::plane(normal, next_offset);
            return true;
        }
        if self.entries.len() < limit {
            self.entries.push(Constraint {
                normal,
                offset: minimum,
                priority,
            });
            self.planes.push(V::plane(normal, minimum));
            return true;
        }
        // Capacity full: evict the most-slack inactive constraint relative to current_vel if any.
        if let Some(vel) = current_vel {
            let mut best_slot = None;
            let mut best_slack = 1e-4_f32;
            for (index, entry) in self.entries.iter().enumerate() {
                let slack = entry.normal.dot(vel) - entry.offset;
                if slack > best_slack {
                    best_slack = slack;
                    best_slot = Some(index);
                }
            }
            if let Some(slot) = best_slot {
                self.entries[slot] = Constraint {
                    normal,
                    offset: minimum,
                    priority,
                };
                self.planes[slot] = V::plane(normal, minimum);
                return true;
            }
        }
        false
    }

    pub(super) fn solve(&self, wish: V) -> V {
        if self.planes.is_empty() {
            return wish.clean();
        }
        // Reject directly opposing infeasible constraint pairs (e.g. closing corridor crush)
        // before `V::solve` can blow up on a near-parallel wedge intersection (P0-2).
        for i in 0..self.entries.len() {
            for j in (i + 1)..self.entries.len() {
                if self.entries[i].normal.dot(self.entries[j].normal) < -0.95
                    && self.entries[i].offset + self.entries[j].offset > 1e-4
                {
                    return self.solve_infeasible_fallback(wish);
                }
            }
        }
        let exact = V::solve(&self.planes, wish);
        // Near a cone apex the exact solution can round to a tiny infeasible vector.
        if exact.length_squared() <= 1e-12 * wish.length_squared()
            && self.entries.iter().all(|p| p.offset <= 0.)
        {
            return V::ZERO;
        }
        if exact.finite() && self.is_feasible(exact, wish) {
            return exact.clean();
        }
        self.solve_infeasible_fallback(wish)
    }

    fn is_feasible(&self, velocity: V, wish: V) -> bool {
        let wish_len = wish.length();
        let mut max_offset = 0.0_f32;
        for c in &self.entries {
            let a = c.offset.abs();
            if a > max_offset {
                max_offset = a;
            }
        }
        let bound = max_f32(wish_len, max_offset) * 8.0 + 16.0;
        let speed = velocity.length();
        if speed > bound {
            return false;
        }
        self.entries
            .iter()
            .all(|c| c.normal.dot(velocity) >= c.offset - 1e-5 * speed)
    }

    fn solve_infeasible_fallback(&self, wish: V) -> V {
        let count = self.entries.len().min(16);
        if count == 0 {
            return wish.clean();
        }
        let mut local = [Constraint {
            normal: V::ZERO,
            offset: 0.,
            priority: 0,
        }; 16];
        for (dst, &src) in local[..count].iter_mut().zip(&self.entries[..count]) {
            *dst = src;
        }
        // Neutralize conflicting opposing equal-priority planes (e.g., two closing pistons or
        // opposing static slab faces) so Gauss-Seidel converges to their midpoint instead of ping-ponging.
        for i in 0..count {
            for j in (i + 1)..count {
                if local[i].priority == local[j].priority
                    && local[i].normal.dot(local[j].normal) < -0.95
                {
                    let sum = local[i].offset + local[j].offset;
                    if sum > 0. {
                        let half = sum * 0.5;
                        local[i].offset -= half;
                        local[j].offset -= half;
                    }
                }
            }
        }
        // Sort ascending by priority so higher tiers (Static > Kinematic > Dynamic) run last and win.
        for i in 1..count {
            let item = local[i];
            let mut j = i;
            while j > 0 && local[j - 1].priority > item.priority {
                local[j] = local[j - 1];
                j -= 1;
            }
            local[j] = item;
        }
        let mut v = wish;
        // Opposing planes converge arbitrarily slowly along the wedge bisector.
        // Remove only inward travel, preserving the free tangent of a crushed corridor.
        for (i, a) in local[..count].iter().enumerate() {
            for b in &local[i + 1..count] {
                if a.normal.dot(b.normal) < -0.95 {
                    let sum = a.normal + b.normal;
                    if sum.length_squared() < 1e-8 {
                        continue;
                    }
                    let axis = sum.unit();
                    v = v - axis * min_f32(v.dot(axis), 0.);
                }
            }
        }
        for _ in 0..16 {
            let last_v = v;
            let mut changed = false;
            for c in &local[..count] {
                let deficit = c.offset - c.normal.dot(v);
                if deficit > 0. {
                    v = (v + c.normal * deficit).clean();
                    changed = true;
                }
            }
            if v.dot(last_v) < 0. {
                return V::ZERO;
            }
            if !changed {
                break;
            }
        }
        if v.finite() { v.clean() } else { V::ZERO }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Steep<V> {
    normal: V,
    horizontal: V,
    carry: V,
    priority: u8,
}

pub(super) fn record_steep_constraint<V: Vector, P: Copy>(
    cfg: Tuning<V>,
    slopes: &mut Vec<Steep<V>>,
    hit: Hit<V, P>,
    carry: V,
    priority: u8,
) {
    let normal = hit.normal();
    if cfg.steep(hit.contact.surface_normal) && normal.dot(cfg.up) > 1e-3 {
        let horizontal = normal.lateral(cfg.up).unit();
        if horizontal != V::ZERO {
            slopes.push(Steep {
                normal,
                horizontal,
                carry,
                priority,
            });
        }
    }
}

// A wall can redirect an initially separating wish back onto a steep face. Add
// its horizontal plane to the same projection and repeat until no plane activates.
pub(super) fn solve_slide<V: Vector>(
    constraints: &mut Constraints<V>,
    uphill: &mut Constraints<V>,
    slopes: &[Steep<V>],
    wish: V,
    limit: usize,
) -> V {
    if slopes.is_empty() {
        return constraints.solve(wish);
    }
    // Cancel uphill input before projection so it cannot cancel gravity on a cliff.
    uphill.clear();
    for slope in slopes {
        if (wish - slope.carry).dot(slope.normal) <= 0. {
            uphill.add(
                slope.horizontal,
                slope.horizontal.dot(slope.carry),
                slope.priority,
                limit,
                None,
            );
        }
    }
    let target = uphill.solve(wish);
    let mut v = target;
    for _ in 0..=slopes.len() {
        let mut changed = false;
        for slope in slopes {
            let relative = v - slope.carry;
            if (wish - slope.carry).dot(slope.normal) <= 0.
                || (relative.dot(slope.normal) <= 1e-4 && relative.dot(slope.horizontal) < -1e-5)
            {
                changed |= constraints.add(
                    slope.horizontal,
                    slope.horizontal.dot(slope.carry),
                    slope.priority,
                    limit,
                    None,
                );
            }
        }
        let next = constraints.solve(target);
        if !changed && next == v {
            break;
        }
        v = next;
    }
    v
}
