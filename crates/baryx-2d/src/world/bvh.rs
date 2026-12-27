//! Precision-sensitive 2D traversals over the foundation publication.
use baryx_foundation::bvh::{
    Bvh4Leaf2d, Bvh4Tree2d, CHILD_INDEX_MASK, CollisionFilter, EMPTY_SLOT, IS_LEAF_BIT,
};
use baryx_foundation::math::{DVec2, Vec2, max_f64, min_f64};
const TRAVERSAL_STACK_CAP: usize = 128;

pub(super) trait Traversal {
    fn cast_ray_slab<F>(
        &self,
        origin: DVec2,
        dir: Vec2,
        max_t: f64,
        rel_pad: f64,
        filter: CollisionFilter,
        leaf_eval: F,
    ) where
        F: FnMut(&Bvh4Leaf2d, f64, f64) -> Option<f64>;
    fn project_point_best_first<F>(
        &self,
        point: DVec2,
        rel_pad: f64,
        initial_max_d2: f64,
        filter: CollisionFilter,
        leaf_eval: F,
    ) -> f64
    where
        F: FnMut(&Bvh4Leaf2d, f64) -> Option<f64>;
}
impl Traversal for Bvh4Tree2d {
    /// Scale-invariant, `f64`-slab ray traversal supporting both exact `f32` rays (`rel_pad == 0.0`)
    /// and conservatively padded `f64`-origin rays.
    ///
    /// `leaf_eval(leaf, entry_t, current_limit)` returns `Some(new_limit)` whenever a closer hit
    /// tightens the traversal distance bound.
    #[allow(clippy::too_many_arguments)]
    fn cast_ray_slab<F>(
        &self,
        origin: DVec2,
        dir: Vec2,
        max_t: f64,
        rel_pad: f64,
        filter: CollisionFilter,
        mut leaf_eval: F,
    ) where
        F: FnMut(&Bvh4Leaf2d, f64, f64) -> Option<f64>,
    {
        if self.nodes().is_empty()
            || !origin.is_finite()
            || !dir.is_finite()
            || (dir.x == 0.0 && dir.y == 0.0)
            || !max_t.is_finite()
            || max_t < 0.0
            || !self.root_filter().matches(filter)
        {
            return;
        }
        let ox = origin.x;
        let oy = origin.y;
        let dx = f64::from(dir.x);
        let dy = f64::from(dir.y);
        let inv_dx = if dx != 0.0 { 1.0 / dx } else { 0.0 };
        let inv_dy = if dy != 0.0 { 1.0 / dy } else { 0.0 };

        let mut limit = max_t;
        let mut stack = [(0usize, 0.0f64); TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        stack[0] = (0, 0.0);

        while sp > 0 {
            sp -= 1;
            let (node_idx, node_t) = stack[sp];
            let limit_pad = padded_limit_f64(limit);
            if node_t > limit_pad {
                continue;
            }
            let node = &self.nodes()[node_idx];
            let mut child_hits = [(0usize, 0.0f64); 4];
            let mut child_count = 0usize;

            for slot in 0..4 {
                let cid = node.child_id[slot];
                if cid == EMPTY_SLOT {
                    continue;
                }
                if !CollisionFilter::new(node.memberships[slot], node.filters[slot]).matches(filter)
                {
                    continue;
                }
                let min_x = f64::from(node.min_x[slot]);
                let max_x = f64::from(node.max_x[slot]);
                let min_y = f64::from(node.min_y[slot]);
                let max_y = f64::from(node.max_y[slot]);
                let px = if rel_pad > 0.0 {
                    rel_pad * max_f64(max_f64(min_x.abs(), max_x.abs()), 1.0)
                } else {
                    0.0
                };
                let py = if rel_pad > 0.0 {
                    rel_pad * max_f64(max_f64(min_y.abs(), max_y.abs()), 1.0)
                } else {
                    0.0
                };
                let Some(entry_t) = slab_intersect_2d_f64(
                    ox,
                    oy,
                    dx,
                    dy,
                    inv_dx,
                    inv_dy,
                    min_x - px,
                    max_x + px,
                    min_y - py,
                    max_y + py,
                    padded_limit_f64(limit),
                ) else {
                    continue;
                };
                if (cid & IS_LEAF_BIT) != 0 {
                    let leaf = &self.leaves()[(cid & CHILD_INDEX_MASK) as usize];
                    if let Some(new_limit) = leaf_eval(leaf, entry_t, limit)
                        && new_limit >= 0.0
                        && new_limit < limit
                    {
                        limit = new_limit;
                    }
                } else {
                    child_hits[child_count] = ((cid & CHILD_INDEX_MASK) as usize, entry_t);
                    child_count += 1;
                }
            }

            // Sort descending by `entry_t` so the nearest child is popped first from LIFO stack.
            for i in 1..child_count {
                let key = child_hits[i];
                let mut j = i;
                while j > 0 && child_hits[j - 1].1 < key.1 {
                    child_hits[j] = child_hits[j - 1];
                    j -= 1;
                }
                child_hits[j] = key;
            }
            let cur_pad = padded_limit_f64(limit);
            for &(child_idx, entry_t) in child_hits.iter().take(child_count) {
                if entry_t <= cur_pad && sp < stack.len() {
                    stack[sp] = (child_idx, entry_t);
                    sp += 1;
                }
            }
        }
    }

    /// Best-first bounded squared-distance traversal for `project_point`,
    /// pruning subtrees whose padded AABB lies farther than the current best squared distance.
    ///
    /// `leaf_eval(leaf, current_best_d2)` returns `Some(new_d2)` when the leaf improves the bound.
    fn project_point_best_first<F>(
        &self,
        point: DVec2,
        rel_pad: f64,
        initial_max_d2: f64,
        filter: CollisionFilter,
        mut leaf_eval: F,
    ) -> f64
    where
        F: FnMut(&Bvh4Leaf2d, f64) -> Option<f64>,
    {
        if self.nodes().is_empty()
            || !point.is_finite()
            || initial_max_d2 < 0.0
            || !self.root_filter().matches(filter)
        {
            return initial_max_d2;
        }
        let qx = point.x;
        let qy = point.y;

        let mut best_d2 = initial_max_d2;
        let rmin_x = f64::from(self.root_bounds().min.x);
        let rmax_x = f64::from(self.root_bounds().max.x);
        let rmin_y = f64::from(self.root_bounds().min.y);
        let rmax_y = f64::from(self.root_bounds().max.y);
        let rpx = if rel_pad > 0.0 {
            rel_pad * max_f64(max_f64(rmin_x.abs(), rmax_x.abs()), 1.0)
        } else {
            0.0
        };
        let rpy = if rel_pad > 0.0 {
            rel_pad * max_f64(max_f64(rmin_y.abs(), rmax_y.abs()), 1.0)
        } else {
            0.0
        };
        let root_d2 = point_aabb_dist_sq_f64(
            qx,
            qy,
            rmin_x - rpx,
            rmax_x + rpx,
            rmin_y - rpy,
            rmax_y + rpy,
        );
        if root_d2 > padded_d2_f64(best_d2) {
            return best_d2;
        }

        let mut stack = [(0usize, 0.0f64); TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        stack[0] = (0, root_d2);

        while sp > 0 {
            sp -= 1;
            let (node_idx, node_d2) = stack[sp];
            if node_d2 > padded_d2_f64(best_d2) {
                continue;
            }
            let node = &self.nodes()[node_idx];
            let mut child_hits = [(0usize, 0.0f64); 4];
            let mut child_count = 0usize;

            for slot in 0..4 {
                let cid = node.child_id[slot];
                if cid == EMPTY_SLOT {
                    continue;
                }
                if !CollisionFilter::new(node.memberships[slot], node.filters[slot]).matches(filter)
                {
                    continue;
                }
                let min_x = f64::from(node.min_x[slot]);
                let max_x = f64::from(node.max_x[slot]);
                let min_y = f64::from(node.min_y[slot]);
                let max_y = f64::from(node.max_y[slot]);
                let px = if rel_pad > 0.0 {
                    rel_pad * max_f64(max_f64(min_x.abs(), max_x.abs()), 1.0)
                } else {
                    0.0
                };
                let py = if rel_pad > 0.0 {
                    rel_pad * max_f64(max_f64(min_y.abs(), max_y.abs()), 1.0)
                } else {
                    0.0
                };
                let d2 =
                    point_aabb_dist_sq_f64(qx, qy, min_x - px, max_x + px, min_y - py, max_y + py);
                if d2 > padded_d2_f64(best_d2) {
                    continue;
                }
                if (cid & IS_LEAF_BIT) != 0 {
                    let leaf = &self.leaves()[(cid & CHILD_INDEX_MASK) as usize];
                    if let Some(new_d2) = leaf_eval(leaf, best_d2)
                        && new_d2 < best_d2
                    {
                        best_d2 = new_d2;
                    }
                } else {
                    child_hits[child_count] = ((cid & CHILD_INDEX_MASK) as usize, d2);
                    child_count += 1;
                }
            }

            // Sort descending by `d2` so closest child is popped first.
            for i in 1..child_count {
                let key = child_hits[i];
                let mut j = i;
                while j > 0 && child_hits[j - 1].1 < key.1 {
                    child_hits[j] = child_hits[j - 1];
                    j -= 1;
                }
                child_hits[j] = key;
            }
            let limit_d2 = padded_d2_f64(best_d2);
            for &(child_idx, d2) in child_hits.iter().take(child_count) {
                if d2 <= limit_d2 && sp < stack.len() {
                    stack[sp] = (child_idx, d2);
                    sp += 1;
                }
            }
        }
        best_d2
    }
}
#[inline(always)]
fn padded_limit_f64(limit: f64) -> f64 {
    if limit == f64::INFINITY {
        f64::INFINITY
    } else {
        limit * (1.0 + 64.0 * f64::EPSILON) + 1.0e-12
    }
}

#[inline(always)]
fn padded_d2_f64(d2: f64) -> f64 {
    if d2 == f64::INFINITY {
        f64::INFINITY
    } else {
        d2 * (1.0 + 64.0 * f64::EPSILON) + 1.0e-12
    }
}

#[inline(always)]
fn point_aabb_dist_sq_f64(qx: f64, qy: f64, min_x: f64, max_x: f64, min_y: f64, max_y: f64) -> f64 {
    let dx = if qx < min_x {
        min_x - qx
    } else if qx > max_x {
        qx - max_x
    } else {
        0.0
    };
    let dy = if qy < min_y {
        min_y - qy
    } else if qy > max_y {
        qy - max_y
    } else {
        0.0
    };
    dx * dx + dy * dy
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn slab_intersect_2d_f64(
    ox: f64,
    oy: f64,
    dx: f64,
    dy: f64,
    inv_dx: f64,
    inv_dy: f64,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    limit: f64,
) -> Option<f64> {
    let (tx_lo, tx_hi) = if dx == 0.0 {
        if ox < min_x || ox > max_x {
            return None;
        }
        (f64::NEG_INFINITY, f64::INFINITY)
    } else {
        let t0 = (min_x - ox) * inv_dx;
        let t1 = (max_x - ox) * inv_dx;
        if t0 <= t1 { (t0, t1) } else { (t1, t0) }
    };
    let (ty_lo, ty_hi) = if dy == 0.0 {
        if oy < min_y || oy > max_y {
            return None;
        }
        (f64::NEG_INFINITY, f64::INFINITY)
    } else {
        let t0 = (min_y - oy) * inv_dy;
        let t1 = (max_y - oy) * inv_dy;
        if t0 <= t1 { (t0, t1) } else { (t1, t0) }
    };
    let t_enter = max_f64(max_f64(tx_lo, ty_lo), 0.0);
    let t_exit = min_f64(min_f64(tx_hi, ty_hi), limit);
    if t_enter <= t_exit {
        Some(t_enter)
    } else {
        None
    }
}
