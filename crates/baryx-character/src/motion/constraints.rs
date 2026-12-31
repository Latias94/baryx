use super::Hit;
use crate::state::{Tuning, Vector};
use alloc::vec::Vec;
use baryx_foundation::math::{max_f32, min_f32};

// At cos(theta) = -0.9, equal closing speeds are amplified by sqrt(20)
// along the bisector. Treat narrower wedges as opposing constraints.
const OPPOSING_DOT: f32 = -0.9;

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
        if self.has_closing_pair(OPPOSING_DOT) {
            return self.solve_infeasible_fallback(wish);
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

    fn has_closing_pair(&self, dot_limit: f32) -> bool {
        self.entries.iter().enumerate().any(|(i, a)| {
            self.entries[i + 1..]
                .iter()
                .any(|b| a.offset + b.offset > 1e-5 && a.normal.dot(b.normal) <= dot_limit)
        })
    }

    // The speed guard can reject a perfectly feasible narrow wedge. A residual
    // only triggers the search, never proves a crush on its own.
    pub(super) fn pinched(&self, solved: V) -> bool {
        let planes = &self.entries;
        // If `solved` already satisfies every physical constraint half-space, the
        // feasible set is non-empty and the character is not crushed (even inside
        // a narrow wedge with near-antiparallel normals).
        if !planes
            .iter()
            .any(|c| c.offset - c.normal.dot(solved) > 1e-5)
        {
            return false;
        }
        if planes.iter().enumerate().any(|(i, a)| {
            planes[i + 1..].iter().any(|b| {
                a.offset + b.offset > 1e-5 && (a.normal + b.normal).length_squared() <= 1e-11
            })
        }) {
            return true;
        }
        if planes.len() < 3 {
            return false;
        }

        // Farkas' lemma: positive weights cancel the normals but leave a
        // strictly positive required speed. A minimal witness needs at most
        // dimension + 1 planes. Settings cap the search at C(16,3) + C(16,4).
        // Widen before taking minors so a tiny escape axis survives cancellation.
        for (i, a) in planes.iter().enumerate() {
            let x = a.normal.normal3();
            for (j, b) in planes.iter().enumerate().skip(i + 1) {
                let y = b.normal.normal3();
                let xy = x.cross(y);
                let xy_len = baryx_foundation::math::sqrt_f64(xy.dot(xy));
                for (k, c) in planes.iter().enumerate().skip(j + 1) {
                    let z = c.normal.normal3();
                    let xyz = xy.dot(z);
                    let yz = y.cross(z);
                    let zx = z.cross(x);
                    // f32 unit-normal quantization can shift a rotated coplanar triple
                    // product by ~1e-7 * ||x x y||. Bound the out-of-plane sine by 1e-5
                    // and verify the normalized weighted normal sum cancels tightly.
                    if xy_len > 1e-12 && xyz.abs() <= 1e-5 * xy_len {
                        // Project coplanar signed areas onto their common axis.
                        let weights = [xy.dot(yz), xy.dot(zx), xy.dot(xy)];
                        if closing_coplanar(weights, [x, y, z], [a.offset, b.offset, c.offset]) {
                            return true;
                        }
                        continue;
                    }
                    if xyz.abs() <= 1e-14 {
                        continue;
                    }
                    for d in &planes[k + 1..] {
                        let w = d.normal.normal3();
                        // Alternating 3x3 minors span the nullspace of [x y z w].
                        let weights = [yz.dot(w), zx.dot(w), xy.dot(w), -xyz];
                        if closing(weights, [a.offset, b.offset, c.offset, d.offset]) {
                            return true;
                        }
                    }
                }
            }
        }
        false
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
        // A nearly singular three-plane intersection need not contain an
        // opposing pair. Limit amplification relative to the actual input scale.
        let bound = wish_len + 4.5 * max_offset + 1e-5;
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
                if local[i].normal.dot(local[j].normal) <= OPPOSING_DOT {
                    let sum = local[i].offset + local[j].offset;
                    if sum > 0. {
                        // Preserve the higher priority surface. Split the correction
                        // evenly for equal priorities to avoid alternating winners.
                        let share = match local[i].priority.cmp(&local[j].priority) {
                            core::cmp::Ordering::Less => sum,
                            core::cmp::Ordering::Greater => 0.,
                            core::cmp::Ordering::Equal => sum * 0.5,
                        };
                        local[i].offset -= share;
                        local[j].offset -= sum - share;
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
                if a.normal.dot(b.normal) <= OPPOSING_DOT {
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
        // Stop a cycling active set at a closed apex. Project onto the
        // homogeneous cone so unconstrained tangential motion survives.
        if local[..count]
            .iter()
            .any(|c| c.normal.dot(v) < c.offset - 1e-4)
        {
            let mut cone = [V::plane(V::ZERO, 0.); 16];
            for (dst, c) in cone.iter_mut().zip(&local[..count]) {
                *dst = V::plane(c.normal, 0.);
            }
            v = V::solve(&cone[..count], wish);
        }
        if v.finite() { v.clean() } else { V::ZERO }
    }
}

fn closing_coplanar(
    weights: [f64; 3],
    normals: [baryx_foundation::math::DVec3; 3],
    offsets: [f32; 3],
) -> bool {
    let sign = if weights[0] > 0. { 1. } else { -1. };
    let mut sum = 0.;
    let mut speed = 0.;
    let mut residual = baryx_foundation::math::DVec3::ZERO;
    for ((weight, normal), offset) in weights.into_iter().zip(normals).zip(offsets) {
        let positive = weight * sign;
        if positive <= 1e-14 {
            return false;
        }
        sum += positive;
        speed += positive * offset as f64;
        residual += normal * positive;
    }
    speed > 1e-5 * sum && residual.dot(residual) <= (1e-5 * sum) * (1e-5 * sum)
}

fn closing<const N: usize>(weights: [f64; N], offsets: [f32; N]) -> bool {
    let sign = if weights[0] > 0. { 1. } else { -1. };
    let mut sum = 0.;
    let mut speed = 0.;
    for (weight, offset) in weights.into_iter().zip(offsets) {
        let positive = weight * sign;
        if positive <= 1e-14 {
            return false;
        }
        sum += positive;
        speed += positive * offset as f64;
    }
    speed > 1e-5 * sum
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
    constraints: &Constraints<V>,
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
    // Keep synthetic uphill blockers out of the physical crush certificate.
    // Reuse the uphill scratch for the augmented projection.
    uphill.entries.clone_from(&constraints.entries);
    uphill.planes.clone_from(&constraints.planes);
    let mut v = target;
    for _ in 0..=slopes.len() {
        let mut changed = false;
        for slope in slopes {
            let relative = v - slope.carry;
            if (wish - slope.carry).dot(slope.normal) <= 0.
                || (relative.dot(slope.normal) <= 1e-4 && relative.dot(slope.horizontal) < -1e-5)
            {
                changed |= uphill.add(
                    slope.horizontal,
                    slope.horizontal.dot(slope.carry),
                    slope.priority,
                    limit,
                    None,
                );
            }
        }
        let next = uphill.solve(target);
        if !changed && next == v {
            break;
        }
        v = next;
    }
    v
}

#[cfg(all(test, feature = "3d"))]
#[test]
fn three_closing_planes_do_not_amplify_small_axial_components() {
    use baryx_foundation::math::Vec3;
    // An almost flat tripod. No pair is opposed, but resolving all three
    // offsets exactly would launch the character along Z at 8 m/s.
    let mut constraints = Constraints::default();
    for normal in [
        Vec3::new(1., 0., 0.125),
        Vec3::new(-0.5, 0.866_025_4, 0.125),
        Vec3::new(-0.5, -0.866_025_4, 0.125),
    ] {
        constraints.add(normal.normalize_or_zero(), 1., 1, 8, None);
    }
    let mut v = Vec3::ZERO;
    for _ in 0..32 {
        v = constraints.solve(v);
        assert_eq!(v, Vec3::ZERO);
        assert!(!constraints.pinched(v));
    }
}

#[cfg(all(test, feature = "3d"))]
#[test]
fn rotated_coplanar_three_plane_crush_and_feasible_narrow_wedge() {
    use baryx_foundation::math::Vec3;
    // 1. Exact Audit B rotated coplanar 3-plane closure with f32 quantized normals.
    let inv_sqrt2 = 1.0_f32 / baryx_foundation::math::sqrt_f32(2.0);
    let normals = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.6, 0.8),
        Vec3::new(-inv_sqrt2, -0.6 * inv_sqrt2, -0.8 * inv_sqrt2),
    ];
    for perm in [[0, 1, 2], [2, 0, 1], [1, 2, 0]] {
        let mut c = Constraints::default();
        for i in perm {
            c.add(normals[i], 1.0, 1, 8, None);
        }
        let v = c.solve(Vec3::ZERO);
        assert!(
            c.pinched(v),
            "rotated coplanar 3-plane closure must detect crush for perm {perm:?}"
        );
    }

    // 2. Truly open tripod (even tiny 0.005 rad opening) must NOT report crush.
    let mut open = Constraints::default();
    for n in [
        Vec3::new(1.0, 0.0, 0.005),
        Vec3::new(-0.5, 0.866_025_4, 0.005),
        Vec3::new(-0.5, -0.866_025_4, 0.005),
    ] {
        open.add(n.normalize_or_zero(), 1.0, 1, 8, None);
    }
    assert!(!open.pinched(Vec3::ZERO));

    // 3. Near-antiparallel 2-plane wedge with a feasible escape velocity must NOT report crush.
    let mut wedge = Constraints::default();
    wedge.add(
        Vec3::new(1.0, 1.0e-6, 0.0).normalize_or_zero(),
        2.0e-5,
        1,
        8,
        None,
    );
    wedge.add(
        Vec3::new(-1.0, 1.0e-6, 0.0).normalize_or_zero(),
        2.0e-5,
        1,
        8,
        None,
    );
    let escape = Vec3::new(0.0, 21.0, 0.0);
    assert!(
        !wedge.pinched(escape),
        "feasible escape velocity inside narrow wedge must not report crush"
    );
    // Truly opposing pistons remain crushed even at zero velocity.
    let mut pistons = Constraints::default();
    pistons.add(Vec3::X, 1.0, 1, 8, None);
    pistons.add(-Vec3::X, 1.0, 1, 8, None);
    assert!(pistons.pinched(Vec3::ZERO));
}
