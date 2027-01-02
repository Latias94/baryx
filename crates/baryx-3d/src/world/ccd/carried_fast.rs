//! Non-hook parallel outer refresh + linearized inner NGS kinematic containment fast path.
use super::*;

#[derive(Clone, Copy, Default)]
pub(super) struct LinearContact {
    pub(super) i: u32,
    pub(super) j: u32,
    pub(super) n: Vec3,
    pub(super) depth0: f32,
    pub(super) ma: Vec3,
    pub(super) mb: Vec3,
    pub(super) inv_eff_mass: f32,
    pub(super) budget: f32,
    pub(super) valid: bool,
    pub(super) dirty: bool,
}

#[derive(Clone, Copy)]
struct FastWallBox {
    wp: DVec3,
    wq: Quat,
    wt: Transform3,
    inv_wq: Quat,
    half: Vec3,
}

#[inline]
fn box_wall_close(wall: FastWallBox, bp: DVec3, bq: Quat, d: &ShapeDesc3d, aabb: Aabb3) -> bool {
    let center = wall.wq.inv_rotate((bp - wall.wp).sub_to_f32(DVec3::ZERO)) - wall.wt.p;
    let p_local = wall
        .wt
        .q
        .inv_rotate(center + wall.wq.inv_rotate(bq.rotate(d.local_transform.p)));
    // Cheap conservative sphere-vs-box reject before computing exact local AABB.
    let rad = (aabb.max - aabb.min).length() * 0.5;
    let lim = wall.half + Vec3::splat(rad);
    let abs_p = p_local.abs();
    if abs_p.x > lim.x || abs_p.y > lim.y || abs_p.z > lim.z {
        return false;
    }
    let local = Transform3 {
        p: p_local,
        q: wall.inv_wq * (bq * d.local_transform.q),
    };
    d.shape
        .compute_aabb(local)
        .intersects(Aabb3::new(-wall.half, wall.half))
}

// Merge sorted-deduped `new_pairs` into sorted `pairs` while preserving existing
// `LinearContact` entries and marking newly inserted or moved-incident pairs dirty.
fn merge_active_pairs(
    pairs: &mut Vec<(ShapeId, ShapeId)>,
    contacts: &mut Vec<LinearContact>,
    new_pairs: &mut Vec<(ShapeId, ShapeId)>,
    merged_pairs: &mut Vec<(ShapeId, ShapeId)>,
    merged_contacts: &mut Vec<LinearContact>,
    moved: &[bool],
    all_dirty: bool,
) {
    if new_pairs.is_empty() {
        for c in contacts.iter_mut() {
            if all_dirty || moved[c.i as usize] || moved[c.j as usize] {
                c.dirty = true;
            }
        }
        return;
    }
    new_pairs.sort_unstable();
    new_pairs.dedup();
    if pairs.is_empty() {
        ::core::mem::swap(pairs, new_pairs);
        contacts.clear();
        contacts.resize(
            pairs.len(),
            LinearContact {
                dirty: true,
                ..Default::default()
            },
        );
        return;
    }
    merged_pairs.clear();
    merged_contacts.clear();
    let (mut a, mut b) = (0usize, 0usize);
    while a < pairs.len() && b < new_pairs.len() {
        match pairs[a].cmp(&new_pairs[b]) {
            ::core::cmp::Ordering::Less => {
                let mut c = contacts[a];
                if all_dirty || moved[c.i as usize] || moved[c.j as usize] {
                    c.dirty = true;
                }
                merged_pairs.push(pairs[a]);
                merged_contacts.push(c);
                a += 1;
            }
            ::core::cmp::Ordering::Equal => {
                let mut c = contacts[a];
                if all_dirty || moved[c.i as usize] || moved[c.j as usize] {
                    c.dirty = true;
                }
                merged_pairs.push(pairs[a]);
                merged_contacts.push(c);
                a += 1;
                b += 1;
            }
            ::core::cmp::Ordering::Greater => {
                merged_pairs.push(new_pairs[b]);
                merged_contacts.push(LinearContact {
                    dirty: true,
                    ..Default::default()
                });
                b += 1;
            }
        }
    }
    while a < pairs.len() {
        let mut c = contacts[a];
        if all_dirty || moved[c.i as usize] || moved[c.j as usize] {
            c.dirty = true;
        }
        merged_pairs.push(pairs[a]);
        merged_contacts.push(c);
        a += 1;
    }
    while b < new_pairs.len() {
        merged_pairs.push(new_pairs[b]);
        merged_contacts.push(LinearContact {
            dirty: true,
            ..Default::default()
        });
        b += 1;
    }
    ::core::mem::swap(pairs, merged_pairs);
    ::core::mem::swap(contacts, merged_contacts);
    new_pairs.clear();
}

impl<P: WorldPos3> World3dCore<P> {
    // Non-hook fast path: precompute endpoint poses & exact AABBs once in parallel,
    // build a lightweight exact endpoint BVH on demand, and run up to 4 parallel
    // outer geometric refreshes x 8 linearized inner Gauss-Seidel sweeps in canonical
    // sorted pair order (bit-exact across SIMD widths and 1..=16 workers).
    pub(super) fn limit_carried_pairs_fast(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        scheduler: &dyn TaskScheduler,
    ) -> Res {
        const MAX_OUTER_ITERS: usize = 4;
        const MAX_INNER_ITERS: usize = 8;
        const PAIR_CHUNK: usize = 32;

        let mode = self.s.config.simd_mode;
        let slop = self.s.config.linear_slop;
        let spec = max_f32(slop, self.s.config.speculative_distance);
        let pair_spec = min_f32(spec, max_f32(slop * 2.0, 0.005));
        let tol = max_f32(1e-4, slop * 0.25);
        let len = self.s.sets.awake_set.sims.len();
        let shape_len = self.s.shapes.len();

        {
            let scratch = &mut self.broad.ccd;
            let carried = &mut scratch.carried;
            carried.begin_projection(&scratch.states);
            carried.wall_pairs.clear();
            carried.wall_contacts.clear();
            carried.dyn_contacts.clear();
            carried.wall_gather_pos.clear();
            carried.wall_gather_pos.resize(len, None);
            carried.iter_shift.resize(len, Vec3::ZERO);
            carried.end_pos.resize(len, DVec3::ZERO);
            carried.end_rot.resize(len, Quat::IDENTITY);
            carried.end_inv_mass.resize(len, Vec3::ZERO);
            carried.end_aabb_base.resize(shape_len, Aabb3::EMPTY);
            carried.end_aabb.resize(shape_len, Aabb3::EMPTY);

            let sims = &self.s.sets.awake_set.sims;
            let states = &scratch.states;
            let s = &self.s;
            if len >= 256 && scheduler.worker_count() > 1 {
                for_each_dense_indexed(
                    &mut carried.end_pos,
                    &mut carried.end_rot,
                    &mut carried.end_inv_mass,
                    TaskKind::ContinuousCcd,
                    scheduler,
                    |base, end_pos, end_rot, end_inv_mass| {
                        for (k, ((ep, er), eim)) in end_pos
                            .iter_mut()
                            .zip(end_rot)
                            .zip(end_inv_mass)
                            .enumerate()
                        {
                            let i = base + k;
                            let b = &sims[i];
                            let (p, q) = b.target.unwrap_or_else(|| b.integrated_pose(states[i]));
                            *ep = p.to_dvec3();
                            *er = q;
                            *eim = match s.slot(b.id) {
                                Ok(slot) => mask(Vec3::splat(b.inv_mass), slot.locked_axes().0),
                                Err(_) => Vec3::ZERO,
                            };
                        }
                    },
                )?;
            } else {
                for i in 0..len {
                    let b = &sims[i];
                    let (p, q) = b.target.unwrap_or_else(|| b.integrated_pose(states[i]));
                    carried.end_pos[i] = p.to_dvec3();
                    carried.end_rot[i] = q;
                    carried.end_inv_mass[i] = match s.slot(b.id) {
                        Ok(slot) => mask(Vec3::splat(b.inv_mass), slot.locked_axes().0),
                        Err(_) => Vec3::ZERO,
                    };
                }
            }

            let target_len = scratch.moving.targets.len();
            carried.end_aabb_targets.resize(target_len, Aabb3::EMPTY);
            let targets = &scratch.moving.targets;
            let end_pos = &carried.end_pos;
            let end_rot = &carried.end_rot;
            let compute_target_aabb = |sh_idx: u32| -> Aabb3 {
                let sh = s.by_index(sh_idx);
                let Ok(slot) = s.slot(sh.owner) else {
                    return Aabb3::EMPTY;
                };
                let idx = slot.local_index as usize;
                let mut body = *s.sim(slot);
                body.position = P::from_dvec3(end_pos[idx]);
                body.rotation = end_rot[idx];
                proxy_bounds(&body, sh.data(), 0.)
            };
            if target_len >= 256 && scheduler.worker_count() > 1 {
                for_each_dense_chunk(
                    &mut carried.end_aabb_targets,
                    CCD_BLOCK,
                    TaskKind::ContinuousCcd,
                    scheduler,
                    |base, chunk| {
                        for (k, out) in chunk.iter_mut().enumerate() {
                            *out = compute_target_aabb(targets[base + k].0);
                        }
                    },
                )?;
            } else {
                for (k, out) in carried.end_aabb_targets.iter_mut().enumerate() {
                    *out = compute_target_aabb(targets[k].0);
                }
            }
            for (&(sh_idx, _), &aabb) in targets.iter().zip(&carried.end_aabb_targets) {
                carried.end_aabb_base[sh_idx as usize] = aabb;
                carried.end_aabb[sh_idx as usize] = aabb;
            }
        }

        let eval_dirty_pairs = |s: &State<P>,
                                pairs: &[(ShapeId, ShapeId)],
                                contacts: &mut [LinearContact],
                                dirty_indices: &mut Vec<usize>,
                                dirty_out: &mut Vec<LinearContact>,
                                end_pos: &[DVec3],
                                end_rot: &[Quat],
                                end_inv_mass: &[Vec3],
                                end_aabb: &[Aabb3]|
         -> Res {
            dirty_indices.clear();
            for (k, c) in contacts.iter().enumerate() {
                if c.dirty {
                    dirty_indices.push(k);
                }
            }
            if dirty_indices.is_empty() {
                return Ok(());
            }
            let eval_one = |(a_id, b_id): (ShapeId, ShapeId)| -> LinearContact {
                let a = s.by_index(a_id.index);
                let b = s.by_index(b_id.index);
                let (Ok(sa), Ok(sb)) = (s.slot(a.owner), s.slot(b.owner)) else {
                    return LinearContact::default();
                };
                let (i, j) = (sa.local_index as usize, sb.local_index as usize);
                let (da, db) = (&a.data().shape, &b.data().shape);
                let pair_margin = min_f32(pair_spec, 0.25 * min_f32(width(da), width(db)));
                let has_plane = matches!(da.baked(), Shape3d::HalfSpace(_))
                    || matches!(db.baked(), Shape3d::HalfSpace(_));
                if !has_plane {
                    let aa = end_aabb[a_id.index as usize];
                    let ab = end_aabb[b_id.index as usize];
                    if aa.max.x + pair_margin < ab.min.x
                        || ab.max.x + pair_margin < aa.min.x
                        || aa.max.y + pair_margin < ab.min.y
                        || ab.max.y + pair_margin < aa.min.y
                        || aa.max.z + pair_margin < ab.min.z
                        || ab.max.z + pair_margin < aa.min.z
                    {
                        return LinearContact {
                            i: i as u32,
                            j: j as u32,
                            ..Default::default()
                        };
                    }
                }
                let origin = end_pos[i];
                let (ta, tb, shape_a, shape_b, _fa, _fb);
                if has_plane {
                    let mut ea = *s.sim(sa);
                    ea.position = P::from_dvec3(end_pos[i]);
                    ea.rotation = end_rot[i];
                    let mut eb = *s.sim(sb);
                    eb.position = P::from_dvec3(end_pos[j]);
                    eb.rotation = end_rot[j];
                    _fa = LocalFrameCollider3d::new(&ea, a.data(), origin);
                    _fb = LocalFrameCollider3d::new(&eb, b.data(), origin);
                    ta = _fa.pose;
                    tb = _fb.pose;
                    shape_a = _fa.shape(a.data());
                    shape_b = _fb.shape(b.data());
                } else {
                    let qa = end_rot[i];
                    let qb = end_rot[j];
                    let la = a.data().local_transform;
                    let lb = b.data().local_transform;
                    ta = Transform3 {
                        p: qa.rotate(la.p),
                        q: qa * la.q,
                    };
                    tb = Transform3 {
                        p: (end_pos[j] - origin).sub_to_f32(DVec3::ZERO) + qb.rotate(lb.p),
                        q: qb * lb.q,
                    };
                    shape_a = da;
                    shape_b = db;
                }
                let patch = geom::collide_shape_3d(shape_a, ta, shape_b, tb, pair_margin, mode);
                if patch.point_count == 0 {
                    return LinearContact {
                        i: i as u32,
                        j: j as u32,
                        ..Default::default()
                    };
                }
                let depth0 = patch
                    .points()
                    .iter()
                    .map(|p| -p.separation)
                    .fold(f32::NEG_INFINITY, max_f32);
                let n = patch.normal;
                let ma = end_inv_mass[i];
                let mb = end_inv_mass[j];
                let mass = n.dot(product(ma + mb, n));
                if !depth0.is_finite() || !n.is_finite() || !mass.is_finite() || mass <= 0. {
                    return LinearContact {
                        i: i as u32,
                        j: j as u32,
                        ..Default::default()
                    };
                }
                let budget = penetration_budget(shape_a, shape_b, slop);
                LinearContact {
                    i: i as u32,
                    j: j as u32,
                    n,
                    depth0,
                    ma,
                    mb,
                    inv_eff_mass: 1.0 / mass,
                    budget,
                    valid: true,
                    dirty: false,
                }
            };
            if dirty_indices.len() >= PAIR_CHUNK && scheduler.worker_count() > 1 {
                dirty_out.resize(dirty_indices.len(), LinearContact::default());
                let indices = &*dirty_indices;
                for_each_dense_chunk(
                    dirty_out,
                    PAIR_CHUNK,
                    TaskKind::ContinuousCcd,
                    scheduler,
                    |base, chunk| {
                        for (k, dst) in chunk.iter_mut().enumerate() {
                            *dst = eval_one(pairs[indices[base + k]]);
                        }
                    },
                )?;
                for (&idx, &c) in dirty_indices.iter().zip(dirty_out.iter()) {
                    contacts[idx] = c;
                }
            } else {
                for &idx in dirty_indices.iter() {
                    contacts[idx] = eval_one(pairs[idx]);
                }
            }
            Ok(())
        };

        let mut any_projected = false;
        let mut endpoint_tree_built = false;

        for outer in 0..MAX_OUTER_ITERS {
            self.gather_carried_walls_fast(outer == 0, pair_spec, filter, scheduler)?;
            {
                let carried = &mut self.broad.ccd.carried;
                eval_dirty_pairs(
                    &self.s,
                    &carried.wall_pairs,
                    &mut carried.wall_contacts,
                    &mut carried.dirty_pair_indices,
                    &mut carried.dirty_eval_out,
                    &carried.end_pos,
                    &carried.end_rot,
                    &carried.end_inv_mass,
                    &carried.end_aabb,
                )?;
            }
            if outer == 0 {
                let carried = &mut self.broad.ccd.carried;
                for c in &carried.wall_contacts {
                    if c.valid && c.depth0 > c.budget {
                        if c.ma != Vec3::ZERO {
                            carried.moved[c.i as usize] = true;
                        }
                        if c.mb != Vec3::ZERO {
                            carried.moved[c.j as usize] = true;
                        }
                    }
                }
                if !carried.any_moved() {
                    return Ok(());
                }
            }

            if !endpoint_tree_built {
                let scratch = &mut self.broad.ccd;
                let carried = &mut scratch.carried;
                let moving = &mut scratch.moving;
                carried.endpoint_leaves.clear();
                for &(sh_idx, _) in &moving.targets {
                    if moving.by_shape[sh_idx as usize] == usize::MAX {
                        continue;
                    }
                    let sh = self.s.by_index(sh_idx);
                    let Ok(slot) = self.s.slot(sh.owner) else {
                        continue;
                    };
                    if slot.body_type() != BodyType::Dynamic
                        || slot.flags() & body_flags::IS_BULLET != 0
                    {
                        continue;
                    }
                    let bounds = carried.end_aabb[sh_idx as usize];
                    if bounds.min.is_finite() && bounds.max.is_finite() {
                        carried.endpoint_leaves.push(Bvh4Leaf3d {
                            bounds,
                            leaf_id: sh_idx,
                            tie_key: sh.id.raw(),
                            filter: sh.data().filter,
                        });
                    }
                }
                if carried.endpoint_leaves.len() > LINEAR_TARGETS {
                    carried.endpoint_tree.try_rebuild_sah_with_scratch(
                        &carried.endpoint_leaves,
                        &mut moving.build,
                    )?;
                }
                endpoint_tree_built = true;
                self.include_carried_supports_fast(spec);
            }

            self.gather_carried_dynamics_fast(outer == 0, pair_spec, filter)?;
            {
                let carried = &mut self.broad.ccd.carried;
                eval_dirty_pairs(
                    &self.s,
                    &carried.dyn_pairs,
                    &mut carried.dyn_contacts,
                    &mut carried.dirty_pair_indices,
                    &mut carried.dirty_eval_out,
                    &carried.end_pos,
                    &carried.end_rot,
                    &carried.end_inv_mass,
                    &carried.end_aabb,
                )?;
            }

            let any_active = self
                .broad
                .ccd
                .carried
                .wall_contacts
                .iter()
                .chain(&self.broad.ccd.carried.dyn_contacts)
                .any(|c| c.valid && c.depth0 > c.budget);
            if !any_active {
                break;
            }

            // Linearized inner Gauss-Seidel sweeps in canonical sorted pair order.
            let carried = &mut self.broad.ccd.carried;
            carried.iter_shift.fill(Vec3::ZERO);
            for _ in 0..MAX_INNER_ITERS {
                let mut worst = 0.0f32;
                for c in carried
                    .wall_contacts
                    .iter()
                    .chain(carried.dyn_contacts.iter())
                {
                    if !c.valid {
                        continue;
                    }
                    let ii = c.i as usize;
                    let jj = c.j as usize;
                    let depth = c.depth0 - c.n.dot(carried.iter_shift[jj] - carried.iter_shift[ii]);
                    let excess = depth - c.budget;
                    if excess <= 0. {
                        continue;
                    }
                    any_projected = true;
                    worst = max_f32(worst, excess);
                    let correction = excess + min_f32(tol, c.budget);
                    let shift = c.n * (correction * c.inv_eff_mass);
                    let da_shift = product(c.ma, shift);
                    let db_shift = product(c.mb, shift);
                    if da_shift != Vec3::ZERO {
                        carried.iter_shift[ii] -= da_shift;
                    }
                    if db_shift != Vec3::ZERO {
                        carried.iter_shift[jj] += db_shift;
                    }
                }
                if worst <= tol {
                    break;
                }
            }

            // Commit accumulated inner shifts to states, end_pos, end_aabb, and dirty frontier.
            carried.begin_iteration();
            let mut outer_max_shift = 0.0f32;
            let awake_sims = &self.s.sets.awake_set.sims;
            let states = &mut self.broad.ccd.states;
            for idx in 0..len {
                let dx = carried.iter_shift[idx];
                if dx == Vec3::ZERO {
                    continue;
                }
                let next_delta = states[idx].delta_pos + dx;
                finite(dx.is_finite() && next_delta.is_finite())?;
                states[idx].delta_pos = next_delta;
                let total = next_delta - carried.before_projection[idx];
                let body = &awake_sims[idx];
                if P::DOUBLE {
                    let (p, q) = body.integrated_pose(states[idx]);
                    carried.end_pos[idx] = p.to_dvec3();
                    let mut end_body = *body;
                    end_body.position = p;
                    end_body.rotation = q;
                    let mut cursor = body.head;
                    while let Some(id) = cursor {
                        let sh = self.s.by_index(id.index);
                        cursor = sh.next;
                        let d = sh.data();
                        if !d.is_sensor && !d.shape.is_empty() {
                            carried.end_aabb[id.index as usize] = proxy_bounds(&end_body, d, 0.);
                        }
                    }
                } else {
                    carried.end_pos[idx] += DVec3::from(dx);
                    let mut cursor = body.head;
                    while let Some(id) = cursor {
                        let sh = self.s.by_index(id.index);
                        cursor = sh.next;
                        let d = sh.data();
                        if !d.is_sensor && !d.shape.is_empty() {
                            let base = carried.end_aabb_base[id.index as usize];
                            carried.end_aabb[id.index as usize] =
                                Aabb3::new(base.min + total, base.max + total);
                        }
                    }
                }
                carried.next[idx] = true;
                outer_max_shift = max_f32(outer_max_shift, dx.length());
                carried.index_pad = max_f32(carried.index_pad, total.length());
            }
            carried.advance_iteration();
            if outer_max_shift <= tol {
                break;
            }
        }

        if !any_projected {
            return Ok(());
        }
        self.clamp_carried_motion(filter, None)
    }

    // Fast endpoint-tree version of `include_carried_supports` (avoids doubly-inflated
    // committed-tree search areas when `endpoint_tree` is available).
    fn include_carried_supports_fast(&mut self, spec: f32) {
        let mode = self.s.config.simd_mode;
        let scratch = &mut self.broad.ccd;
        let frontier = &mut scratch.carried;
        let moving = &scratch.moving;
        let use_tree = frontier.endpoint_leaves.len() > LINEAR_TARGETS;
        for (i, body) in self.s.sets.awake_set.sims.iter().enumerate() {
            if !frontier.moved[i] {
                continue;
            }
            let mut cursor = body.head;
            while let Some(id) = cursor {
                let shape = self.s.by_index(id.index);
                cursor = shape.next;
                let a = frontier.end_aabb[id.index as usize];
                if a == Aabb3::EMPTY {
                    continue;
                }
                let span = a.max - a.min;
                let area = Aabb3::new(a.min - span, a.max + span);
                let filter = shape.data().filter;
                let mut visit = |j: u32| {
                    let midx = moving.by_shape[j as usize];
                    let Some(&(_, travel)) = moving.targets.get(midx) else {
                        return;
                    };
                    if travel <= spec {
                        return;
                    }
                    let neighbor = self.s.by_index(j);
                    let Ok(slot) = self.s.slot(neighbor.owner) else {
                        return;
                    };
                    if slot.body_type() == BodyType::Dynamic
                        && slot.flags() & body_flags::IS_BULLET == 0
                    {
                        frontier.supports[slot.local_index as usize] = true;
                    }
                };
                if use_tree {
                    frontier
                        .endpoint_tree
                        .query_aabb_with(area, filter, mode, visit);
                } else {
                    for leaf in &frontier.endpoint_leaves {
                        if leaf.filter.matches(filter) && leaf.bounds.intersects(area) {
                            visit(leaf.leaf_id);
                        }
                    }
                }
            }
        }
        for pair in self.s.contacts.live_pairs() {
            if pair.sensor.is_some() {
                continue;
            }
            let [Ok(a), Ok(b)] = pair.bodies.map(|id| self.s.slot(id)) else {
                continue;
            };
            if [a, b].iter().any(|slot| {
                slot.set_index != SET_AWAKE
                    || slot.body_type() != BodyType::Dynamic
                    || slot.flags() & body_flags::IS_BULLET != 0
            }) {
                continue;
            }
            let (i, j) = (a.local_index as usize, b.local_index as usize);
            frontier.supports[i] |= frontier.moved[j];
            frontier.supports[j] |= frontier.moved[i];
        }
    }

    fn gather_carried_walls_fast(
        &mut self,
        first: bool,
        pad_dist: f32,
        filter: &dyn PureParallelContactFilter,
        scheduler: &dyn TaskScheduler,
    ) -> Res {
        const PARALLEL_WALL_CAP: usize = 32;
        let mode = self.s.config.simd_mode;
        let quarter_pad_sq = (pad_dist * 0.25) * (pad_dist * 0.25);
        let pad = Vec3::splat(pad_dist);
        let scratch = &mut self.broad.ccd;
        let moving = &scratch.moving;
        let carried = &mut scratch.carried;
        let awake_sims = &self.s.sets.awake_set.sims;
        carried.new_pairs.clear();

        if first {
            if moving.kinematic_leaves.len() <= PARALLEL_WALL_CAP
                && awake_sims.len() >= 128
                && scheduler.worker_count() > 1
            {
                #[derive(Clone, Copy)]
                struct WallInfo {
                    kidx: u32,
                    owner: BodyId,
                    filter: CollisionFilter,
                    area: Aabb3,
                    box_info: Option<FastWallBox>,
                }
                let mut walls = [None; PARALLEL_WALL_CAP];
                let mut wall_count = 0usize;
                let mut all_walls = Aabb3::EMPTY;
                for kleaf in &moving.kinematic_leaves {
                    let kidx = moving.targets[kleaf.leaf_id as usize].0;
                    let wall_sh = self.s.by_index(kidx);
                    let wall_slot = self.s.slot(wall_sh.owner)?;
                    let widx = wall_slot.local_index as usize;
                    let wp = carried.end_pos[widx];
                    let wq = carried.end_rot[widx];
                    let wall_aabb = carried.end_aabb[kidx as usize];
                    let wall_area = Aabb3::new(wall_aabb.min - pad, wall_aabb.max + pad);
                    all_walls = all_walls.union(wall_area);
                    let box_info = match wall_sh.data().shape.baked() {
                        Shape3d::Box(cube) => {
                            let t = wall_sh.data().local_transform;
                            Some(FastWallBox {
                                wp,
                                wq,
                                wt: t,
                                inv_wq: (wq * t.q).conjugate(),
                                half: cube.half_extents + pad,
                            })
                        }
                        _ => None,
                    };
                    walls[wall_count] = Some(WallInfo {
                        kidx,
                        owner: wall_sh.owner,
                        filter: kleaf.filter,
                        area: wall_area,
                        box_info,
                    });
                    wall_count += 1;
                }
                let walls = &walls[..wall_count];
                carried.wall_hit_masks.resize(awake_sims.len(), 0);
                let s = &self.s;
                let end_pos = &carried.end_pos;
                let end_rot = &carried.end_rot;
                let end_aabb = &carried.end_aabb;
                for_each_dense_chunk(
                    &mut carried.wall_hit_masks,
                    CCD_BLOCK,
                    TaskKind::ContinuousCcd,
                    scheduler,
                    |base, masks| {
                        for (k, out_mask) in masks.iter_mut().enumerate() {
                            let i = base + k;
                            let b = &awake_sims[i];
                            let Ok(slot) = s.slot(b.id) else {
                                *out_mask = 0;
                                continue;
                            };
                            if slot.body_type() != BodyType::Dynamic
                                || slot.flags() & body_flags::IS_BULLET != 0
                            {
                                *out_mask = 0;
                                continue;
                            }
                            let bp = end_pos[i];
                            let bq = end_rot[i];
                            let mut mask = 0u32;
                            let mut cursor = b.head;
                            while let Some(id) = cursor {
                                let sh = s.by_index(id.index);
                                cursor = sh.next;
                                let d = sh.data();
                                if d.is_sensor || d.shape.is_empty() {
                                    continue;
                                }
                                let aabb = end_aabb[id.index as usize];
                                if !aabb.intersects(all_walls) {
                                    continue;
                                }
                                for (w_i, entry) in walls.iter().enumerate() {
                                    let Some(w) = entry else { continue };
                                    if (mask & (1u32 << w_i)) != 0
                                        || sh.owner == w.owner
                                        || !w.filter.matches(d.filter)
                                        || !aabb.intersects(w.area)
                                    {
                                        continue;
                                    }
                                    if let Some(wb) = w.box_info
                                        && !box_wall_close(wb, bp, bq, d, aabb)
                                    {
                                        continue;
                                    }
                                    mask |= 1u32 << w_i;
                                }
                            }
                            *out_mask = mask;
                        }
                    },
                )?;
                for (i, &mask) in carried.wall_hit_masks.iter().enumerate() {
                    if mask == 0 {
                        continue;
                    }
                    let b = &awake_sims[i];
                    let bp = carried.end_pos[i];
                    let bq = carried.end_rot[i];
                    let mut cursor = b.head;
                    while let Some(id) = cursor {
                        let sh = self.s.by_index(id.index);
                        cursor = sh.next;
                        let d = sh.data();
                        if d.is_sensor || d.shape.is_empty() {
                            continue;
                        }
                        let aabb = carried.end_aabb[id.index as usize];
                        let mut bits = mask;
                        while bits != 0 {
                            let w_i = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let Some(w) = walls[w_i] else { continue };
                            let wall_sh = self.s.by_index(w.kidx);
                            if sh.owner == wall_sh.owner
                                || !w.filter.matches(d.filter)
                                || !aabb.intersects(w.area)
                            {
                                continue;
                            }
                            if let Some(wb) = w.box_info
                                && b.head != Some(id)
                                && !box_wall_close(wb, bp, bq, d, aabb)
                            {
                                continue;
                            }
                            let (a, b) = if sh.id < wall_sh.id {
                                (sh, wall_sh)
                            } else {
                                (wall_sh, sh)
                            };
                            if !self.s.ignored.contains(a.owner, b.owner)
                                && self
                                    .broad
                                    .suppressed
                                    .binary_search(&sorted(a.owner, b.owner))
                                    .is_err()
                                && filter.should_collide(
                                    a.id,
                                    a.owner,
                                    a.data().user_data,
                                    b.id,
                                    b.owner,
                                    b.data().user_data,
                                )
                            {
                                carried.new_pairs.push((a.id, b.id));
                            }
                        }
                    }
                }
            } else {
                for kleaf in &moving.kinematic_leaves {
                    let kidx = moving.targets[kleaf.leaf_id as usize].0;
                    let wall_sh = self.s.by_index(kidx);
                    let wall_slot = self.s.slot(wall_sh.owner)?;
                    let widx = wall_slot.local_index as usize;
                    let wp = carried.end_pos[widx];
                    let wq = carried.end_rot[widx];
                    let wall_aabb = carried.end_aabb[kidx as usize];
                    let wall_area = Aabb3::new(wall_aabb.min - pad, wall_aabb.max + pad);
                    let wall_box = match wall_sh.data().shape.baked() {
                        Shape3d::Box(cube) => {
                            let t = wall_sh.data().local_transform;
                            Some(FastWallBox {
                                wp,
                                wq,
                                wt: t,
                                inv_wq: (wq * t.q).conjugate(),
                                half: cube.half_extents + pad,
                            })
                        }
                        _ => None,
                    };
                    moving.visit_targets(
                        (self.layers.awake.committed(), &self.s.shapes),
                        wall_area,
                        kleaf.filter,
                        mode,
                        MovingTargets::Dynamic,
                        |j, _| {
                            let sh = self.s.by_index(j);
                            let Ok(slot) = self.s.slot(sh.owner) else {
                                return;
                            };
                            if sh.owner == wall_sh.owner
                                || slot.body_type() != BodyType::Dynamic
                                || slot.flags() & body_flags::IS_BULLET != 0
                            {
                                return;
                            }
                            let aabb = carried.end_aabb[j as usize];
                            if !aabb.intersects(wall_area) {
                                return;
                            }
                            let i = slot.local_index as usize;
                            if let Some(wb) = wall_box
                                && !box_wall_close(
                                    wb,
                                    carried.end_pos[i],
                                    carried.end_rot[i],
                                    sh.data(),
                                    aabb,
                                )
                            {
                                return;
                            }
                            let (a, b) = if sh.id < wall_sh.id {
                                (sh, wall_sh)
                            } else {
                                (wall_sh, sh)
                            };
                            if !self.s.ignored.contains(a.owner, b.owner)
                                && self
                                    .broad
                                    .suppressed
                                    .binary_search(&sorted(a.owner, b.owner))
                                    .is_err()
                                && filter.should_collide(
                                    a.id,
                                    a.owner,
                                    a.data().user_data,
                                    b.id,
                                    b.owner,
                                    b.data().user_data,
                                )
                            {
                                carried.new_pairs.push((a.id, b.id));
                            }
                        },
                    );
                }
            }
        }

        // Check dirty dynamic bodies directly against cached kinematic wall AABBs.
        for (i, b) in awake_sims.iter().enumerate() {
            if !carried.moved[i] {
                continue;
            }
            let cur_pos = scratch.states[i].delta_pos;
            if !first
                && carried.wall_gather_pos[i]
                    .is_some_and(|p| (cur_pos - p).length_squared() <= quarter_pad_sq)
            {
                continue;
            }
            let slot = self.s.slot(b.id)?;
            if slot.body_type() != BodyType::Dynamic || slot.flags() & body_flags::IS_BULLET != 0 {
                continue;
            }
            carried.wall_gather_pos[i] = Some(cur_pos);
            let bp = carried.end_pos[i];
            let bq = carried.end_rot[i];
            let mut cursor = b.head;
            while let Some(id) = cursor {
                let sh = self.s.shape(id)?;
                cursor = sh.next;
                let d = sh.data();
                if d.is_sensor || d.shape.is_empty() {
                    continue;
                }
                let aabb = carried.end_aabb[id.index as usize];
                let area = Aabb3::new(aabb.min - pad, aabb.max + pad);
                for kleaf in &moving.kinematic_leaves {
                    if !kleaf.filter.matches(d.filter) {
                        continue;
                    }
                    let kidx = moving.targets[kleaf.leaf_id as usize].0;
                    if !carried.end_aabb[kidx as usize].intersects(area) {
                        continue;
                    }
                    let other = self.s.by_index(kidx);
                    if sh.owner == other.owner {
                        continue;
                    }
                    let Ok(target) = self.s.slot(other.owner) else {
                        continue;
                    };
                    if let Shape3d::Box(cube) = other.data().shape.baked() {
                        let widx = target.local_index as usize;
                        let wp = carried.end_pos[widx];
                        let wq = carried.end_rot[widx];
                        let t = other.data().local_transform;
                        let wb = FastWallBox {
                            wp,
                            wq,
                            wt: t,
                            inv_wq: (wq * t.q).conjugate(),
                            half: cube.half_extents + pad,
                        };
                        if !box_wall_close(wb, bp, bq, d, aabb) {
                            continue;
                        }
                    }
                    let (a, b) = if sh.id < other.id {
                        (sh, other)
                    } else {
                        (other, sh)
                    };
                    if !self.s.ignored.contains(a.owner, b.owner)
                        && self
                            .broad
                            .suppressed
                            .binary_search(&sorted(a.owner, b.owner))
                            .is_err()
                        && filter.should_collide(
                            a.id,
                            a.owner,
                            a.data().user_data,
                            b.id,
                            b.owner,
                            b.data().user_data,
                        )
                    {
                        carried.new_pairs.push((a.id, b.id));
                    }
                }
            }
        }
        merge_active_pairs(
            &mut carried.wall_pairs,
            &mut carried.wall_contacts,
            &mut carried.new_pairs,
            &mut carried.merged_pairs,
            &mut carried.merged_contacts,
            &carried.moved,
            first,
        );
        Ok(())
    }

    fn gather_carried_dynamics_fast(
        &mut self,
        first: bool,
        pad_dist: f32,
        filter: &dyn PureParallelContactFilter,
    ) -> Res {
        let mode = self.s.config.simd_mode;
        let quarter_pad = pad_dist * 0.25;
        let quarter_pad_sq = quarter_pad * quarter_pad;
        let scratch = &mut self.broad.ccd;
        let carried = &mut scratch.carried;
        let index_pad = carried.index_pad;
        let query_pad = Vec3::splat(pad_dist + index_pad);
        let neighbor_pad = Vec3::splat(pad_dist);
        let awake_sims = &self.s.sets.awake_set.sims;
        let use_tree = carried.endpoint_leaves.len() > LINEAR_TARGETS;
        carried.new_pairs.clear();

        for (i, b) in awake_sims.iter().enumerate() {
            if !(carried.moved[i] || first && carried.supports[i]) {
                continue;
            }
            let cur_pos = scratch.states[i].delta_pos;
            if !carried.needs_dynamic_gather(i, cur_pos, quarter_pad_sq) {
                continue;
            }
            let slot = self.s.slot(b.id)?;
            if slot.body_type() != BodyType::Dynamic || slot.flags() & body_flags::IS_BULLET != 0 {
                continue;
            }
            carried.gather_pos[i] = Some(cur_pos);
            let mut cursor = b.head;
            while let Some(id) = cursor {
                let sh = self.s.shape(id)?;
                cursor = sh.next;
                let d = sh.data();
                if d.is_sensor || d.shape.is_empty() {
                    continue;
                }
                let cur_aabb = carried.end_aabb[id.index as usize];
                let neighborhood =
                    Aabb3::new(cur_aabb.min - neighbor_pad, cur_aabb.max + neighbor_pad);
                let query_area = Aabb3::new(cur_aabb.min - query_pad, cur_aabb.max + query_pad);
                let mut visit_other = |j: u32| {
                    let other = self.s.by_index(j);
                    if sh.owner == other.owner {
                        return;
                    }
                    if !carried.end_aabb[j as usize].intersects(neighborhood) {
                        return;
                    }
                    let (a, b) = if sh.id < other.id {
                        (sh, other)
                    } else {
                        (other, sh)
                    };
                    if !self.s.ignored.contains(a.owner, b.owner)
                        && self
                            .broad
                            .suppressed
                            .binary_search(&sorted(a.owner, b.owner))
                            .is_err()
                        && filter.should_collide(
                            a.id,
                            a.owner,
                            a.data().user_data,
                            b.id,
                            b.owner,
                            b.data().user_data,
                        )
                    {
                        carried.new_pairs.push((a.id, b.id));
                    }
                };
                if use_tree {
                    carried
                        .endpoint_tree
                        .query_aabb_with(query_area, d.filter, mode, visit_other);
                } else {
                    for leaf in &carried.endpoint_leaves {
                        if leaf.filter.matches(d.filter) && leaf.bounds.intersects(query_area) {
                            visit_other(leaf.leaf_id);
                        }
                    }
                }
            }
        }
        merge_active_pairs(
            &mut carried.dyn_pairs,
            &mut carried.dyn_contacts,
            &mut carried.new_pairs,
            &mut carried.merged_pairs,
            &mut carried.merged_contacts,
            &carried.moved,
            first,
        );
        Ok(())
    }
}
