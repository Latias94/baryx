// Shared by the dimension-specific trees. Along a single moving axis, the
// leading face orders children without reciprocal multiplication or division.
struct Axial<'a, F> {
    tree: &'a Tree,
    bounds: Area,
    dir: Vector,
    max_t: f32,
    filter: CollisionFilter,
    refine: F,
}

impl<F: FnMut(u32) -> Option<f32>> Simd4Dispatch for Axial<'_, F> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd4>(mut self, s: S) {
        let d = components(self.dir);
        let Some(axis) = d.iter().position(|&v| v != 0.) else {
            return;
        };
        let speed = d[axis];
        let positive = speed > 0.;
        let mut lo = components(self.bounds.min);
        let mut hi = components(self.bounds.max);
        let start = if positive { hi[axis] } else { lo[axis] };
        let endpoint = |limit: f32| {
            let end = f64::from(start) + f64::from(speed) * f64::from(limit);
            if positive {
                crate::math::narrow_up_f32(end)
            } else {
                narrow_down_f32(end)
            }
        };
        let mut limit = self.max_t;
        let mut end = endpoint(limit);
        if positive {
            hi[axis] = end;
        } else {
            lo[axis] = end;
        }
        if !self
            .tree
            .root_bounds
            .intersects(Area::new(vector(lo), vector(hi)))
        {
            return;
        }
        let mut low = lo.map(|v| s.splat_f32(v));
        let mut high = hi.map(|v| s.splat_f32(v));
        let mut stack = TraversalStack::new();
        let mut current = 0;
        loop {
            let i = (current & CHILD_INDEX_MASK) as usize;
            if current & IS_LEAF_BIT != 0 {
                let leaf = &self.tree.leaves[i];
                if leaf.filter.matches(self.filter)
                    && let Some(t) = (self.refine)(leaf.leaf_id)
                    && t >= 0.
                    && t < limit
                {
                    limit = t;
                    end = endpoint(t);
                    if positive {
                        high[axis] = s.splat_f32(end);
                    } else {
                        low[axis] = s.splat_f32(end);
                    }
                }
            } else {
                let node = &self.tree.nodes[i];
                let bounds = node_axes(node);
                let overlaps = |k: usize| {
                    s.mask_and(
                        s.cmp_le(s.load_f32s(bounds[k].0), high[k]),
                        s.cmp_ge(s.load_f32s(bounds[k].1), low[k]),
                    )
                };
                let mut hit = overlaps(0);
                for k in 1..DIM {
                    hit = s.mask_and(hit, overlaps(k));
                }
                let mut mask = s.bitmask(hit);
                // Empty slots have inverted infinite bounds. Only restricted
                // queries need internal filter masks (including the 3D sidecar).
                if self.filter != CollisionFilter::ALL {
                    let mut pending = mask;
                    while pending != 0 {
                        let k = pending.trailing_zeros() as usize;
                        pending &= pending - 1;
                        if !self.tree.slot_filter(i, k).matches(self.filter) {
                            mask &= !(1 << k);
                        }
                    }
                }
                if mask != 0 {
                    let k = mask.trailing_zeros() as usize;
                    let rest = mask & (mask - 1);
                    if rest == 0 {
                        current = node.child_id[k];
                        continue;
                    }
                    let keys = if positive {
                        bounds[axis].0
                    } else {
                        bounds[axis].1
                    };
                    let farther = |a: f32, b: f32| if positive { a > b } else { a < b };
                    if rest & (rest - 1) == 0 {
                        let l = rest.trailing_zeros() as usize;
                        let (near, far) = if farther(keys[k], keys[l]) {
                            (l, k)
                        } else {
                            (k, l)
                        };
                        stack.push((node.child_id[far], keys[far]));
                        current = node.child_id[near];
                        continue;
                    }
                    let base = stack.len;
                    while mask != 0 {
                        let k = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        stack.insert(base, (node.child_id[k], keys[k]), |a, b| farther(a.1, b.1));
                    }
                }
            }
            loop {
                let Some((id, key)) = stack.pop() else { return };
                if if positive { key <= end } else { key >= end } {
                    current = id;
                    break;
                }
            }
        }
    }
}
