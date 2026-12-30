// Shared by the dimension-specific trees. Along a single moving axis, the
// leading face orders children without reciprocal multiplication or division.
struct Axial<'a, const PASS_SLOT: bool, F> {
    tree: &'a Tree,
    bounds: Area,
    dir: Vector,
    max_t: f32,
    filter: CollisionFilter,
    refine: F,
}

impl<const PASS_SLOT: bool, F: FnMut(u32) -> Option<f32>> Simd4Dispatch
    for Axial<'_, PASS_SLOT, F>
{
    type Output = ();

    #[inline(always)]
    fn call<S: Simd4>(self, s: S) {
        let d = components(self.dir);
        let Some(axis) = d.iter().position(|&v| v != 0.) else {
            return;
        };
        let positive = d[axis] > 0.;
        match (axis, positive) {
            (0, true) => self.axial_walk::<S, 0, true>(s),
            (0, false) => self.axial_walk::<S, 0, false>(s),
            (1, true) => self.axial_walk::<S, 1, true>(s),
            (1, false) => self.axial_walk::<S, 1, false>(s),
            (_, true) => self.axial_walk::<S, { DIM - 1 }, true>(s),
            (_, false) => self.axial_walk::<S, { DIM - 1 }, false>(s),
        }
    }
}

impl<const PASS_SLOT: bool, F: FnMut(u32) -> Option<f32>> Axial<'_, PASS_SLOT, F> {
    #[inline(always)]
    fn axial_walk<S: Simd4, const AXIS: usize, const POSITIVE: bool>(mut self, s: S) {
        let d = components(self.dir);
        let speed = d[AXIS];
        let mut lo = components(self.bounds.min);
        let mut hi = components(self.bounds.max);
        let start = if POSITIVE { hi[AXIS] } else { lo[AXIS] };
        let endpoint = |limit: f32| {
            let end = f64::from(start) + f64::from(speed) * f64::from(limit);
            if POSITIVE {
                crate::math::narrow_up_f32(end)
            } else {
                narrow_down_f32(end)
            }
        };
        let mut limit = self.max_t;
        let mut end = endpoint(limit);
        if POSITIVE {
            hi[AXIS] = end;
        } else {
            lo[AXIS] = end;
        }
        let sweep_area = Area::new(vector(lo), vector(hi));
        if !self.tree.root_bounds.intersects(sweep_area) {
            return;
        }
        let all = self.filter == CollisionFilter::ALL;
        let proven = all && self.tree.nodes.all_leaves_accept_all_filters;

        // 1-leaf fast-out before zero-initializing `TraversalStack`.
        let root = &self.tree.nodes[0];
        if root.child_id[0] != EMPTY_SLOT
            && root.child_id[0] & IS_LEAF_BIT != 0
            && root.child_id[1] == EMPTY_SLOT
            && root.child_id[2] == EMPTY_SLOT
            && root.child_id[3] == EMPTY_SLOT
        {
            let slot = (root.child_id[0] & CHILD_INDEX_MASK) as usize;
            if self.tree.slot_aabb(0, 0).intersects(sweep_area)
                && (proven
                    || if all {
                        self.tree.leaves[slot].filter.matches(self.filter)
                    } else {
                        self.tree.slot_filter(0, 0).matches(self.filter)
                    })
            {
                let arg = if PASS_SLOT {
                    slot as u32
                } else {
                    self.tree.leaves[slot].leaf_id
                };
                let _ = (self.refine)(arg);
            }
            return;
        }

        let mut low = lo.map(|v| s.splat_f32(v));
        let mut high = hi.map(|v| s.splat_f32(v));
        let mut stack = TraversalStack::<(u32, f32)>::new();
        let mut node_idx = 0usize;

        macro_rules! eval_leaf {
            ($slot:expr) => {{
                let slot = $slot;
                let accepted =
                    proven || !all || self.tree.leaves[slot].filter.matches(self.filter);
                if accepted {
                    let arg = if PASS_SLOT {
                        slot as u32
                    } else {
                        self.tree.leaves[slot].leaf_id
                    };
                    if let Some(t) = (self.refine)(arg)
                        && t >= 0.
                        && t < limit
                    {
                        limit = t;
                        end = endpoint(t);
                        if POSITIVE {
                            high[AXIS] = s.splat_f32(end);
                        } else {
                            low[AXIS] = s.splat_f32(end);
                        }
                    }
                }
            }};
        }

        let farther = |a: f32, b: f32| if POSITIVE { a > b } else { a < b };
        let in_range = |key: f32, end: f32| if POSITIVE { key <= end } else { key >= end };

        'outer: loop {
            let node = &self.tree.nodes[node_idx];
            let (min0, max0) = node_axis(node, 0);
            let mut hit = s.mask_and(
                s.cmp_le(s.load_f32s(min0), high[0]),
                s.cmp_ge(s.load_f32s(max0), low[0]),
            );
            let (min1, max1) = node_axis(node, 1);
            hit = s.mask_and(
                hit,
                s.mask_and(
                    s.cmp_le(s.load_f32s(min1), high[1]),
                    s.cmp_ge(s.load_f32s(max1), low[1]),
                ),
            );
            if DIM == 3 {
                let (min2, max2) = node_axis(node, DIM - 1);
                hit = s.mask_and(
                    hit,
                    s.mask_and(
                        s.cmp_le(s.load_f32s(min2), high[DIM - 1]),
                        s.cmp_ge(s.load_f32s(max2), low[DIM - 1]),
                    ),
                );
            }
            let mut mask = s.bitmask(hit);
            // Empty slots have inverted infinite bounds. Only restricted
            // queries need internal filter masks (including the 3D sidecar).
            if !all {
                let mut pending = mask;
                while pending != 0 {
                    let k = pending.trailing_zeros() as usize;
                    pending &= pending - 1;
                    if !self.tree.slot_filter(node_idx, k).matches(self.filter) {
                        mask &= !(1 << k);
                    }
                }
            }
            if mask != 0 {
                let k = mask.trailing_zeros() as usize;
                let rest = mask & (mask - 1);
                if rest == 0 {
                    let cid = node.child_id[k];
                    if cid & IS_LEAF_BIT != 0 {
                        eval_leaf!((cid & CHILD_INDEX_MASK) as usize);
                    } else {
                        node_idx = (cid & CHILD_INDEX_MASK) as usize;
                        continue;
                    }
                } else {
                    let (min_a, max_a) = node_axis(node, AXIS);
                    let keys = if POSITIVE { min_a } else { max_a };
                    if rest & (rest - 1) == 0 {
                        let l = rest.trailing_zeros() as usize;
                        let (near, far) = if farther(keys[k], keys[l]) {
                            (l, k)
                        } else {
                            (k, l)
                        };
                        let c_near = node.child_id[near];
                        let c_far = node.child_id[far];
                        if c_near & IS_LEAF_BIT != 0 {
                            eval_leaf!((c_near & CHILD_INDEX_MASK) as usize);
                            if in_range(keys[far], end) {
                                if c_far & IS_LEAF_BIT != 0 {
                                    eval_leaf!((c_far & CHILD_INDEX_MASK) as usize);
                                } else {
                                    node_idx = (c_far & CHILD_INDEX_MASK) as usize;
                                    continue;
                                }
                            }
                        } else {
                            stack.push((c_far, keys[far]));
                            node_idx = (c_near & CHILD_INDEX_MASK) as usize;
                            continue;
                        }
                    } else {
                        let mut items = [(0u32, 0.0f32); 4];
                        let mut count = 0usize;
                        while mask != 0 {
                            let lane = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            let entry = (node.child_id[lane], keys[lane]);
                            let mut pos = count;
                            while pos > 0 && farther(items[pos - 1].1, entry.1) {
                                items[pos] = items[pos - 1];
                                pos -= 1;
                            }
                            items[pos] = entry;
                            count += 1;
                        }
                        for idx in 0..count {
                            let (cid, key) = items[idx];
                            if !in_range(key, end) {
                                break;
                            }
                            if cid & IS_LEAF_BIT != 0 {
                                eval_leaf!((cid & CHILD_INDEX_MASK) as usize);
                            } else {
                                for &(rem_id, rem_key) in items[idx + 1..count].iter().rev() {
                                    if in_range(rem_key, end) {
                                        stack.push((rem_id, rem_key));
                                    }
                                }
                                node_idx = (cid & CHILD_INDEX_MASK) as usize;
                                continue 'outer;
                            }
                        }
                    }
                }
            }
            loop {
                let Some((id, key)) = stack.pop() else {
                    return;
                };
                if !in_range(key, end) {
                    continue;
                }
                if id & IS_LEAF_BIT != 0 {
                    eval_leaf!((id & CHILD_INDEX_MASK) as usize);
                } else {
                    node_idx = (id & CHILD_INDEX_MASK) as usize;
                    break;
                }
            }
        }
    }
}
