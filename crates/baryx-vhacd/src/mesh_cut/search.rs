use super::{
    CutContext,
    clip::clip_and_split_indexed,
    eval::{ConcavityScratch, F64Hull, compute_pair_concavity},
    mesh::{SplitMix64, aabb_dist_sq_dvec3, merge_two_indexed},
    planes::{
        CutPlane, MeshPart, PartEvaluation, Surface, Surfaces, build_parts_retaining_all,
        candidate_planes_for_part,
    },
};
use crate::{
    VhacdParams, VhacdStage,
    hull::compare_dvec3,
    neighbors::{all_pairs, candidate_pairs},
    observer::ProgressTracker,
};
use alloc::{collections::BTreeMap, sync::Arc, vec, vec::Vec};
use baryx_foundation::math::{DVec3, abs_f64, ln, max_f64, sqrt_f64};

// --- Bounded Deterministic MCTS Lookahead Cut Search ---

struct MctsNode {
    parent: Option<usize>,
    root_plane_idx: usize,
    parts: Vec<MeshPart>,
    candidates: Vec<CutPlane>,
    next_untried: usize,
    children: Vec<usize>,
    visits: u32,
    best_reward: f64,
    depth: u32,
}

fn state_worst_concavity(parts: &[MeshPart]) -> f64 {
    parts.iter().fold(0.0, |acc, p| max_f64(acc, p.concavity))
}

fn state_total_volume(parts: &[MeshPart]) -> f64 {
    parts.iter().fold(0.0, |acc, p| acc + p.hull_volume)
}

#[inline]
fn state_reward(worst_concavity: f64, total_vol: f64, root_vol: f64) -> f64 {
    let vol_ratio = if root_vol > 0.0 {
        total_vol / root_vol
    } else {
        1.0
    };
    1.0 / (1.0 + 4.0 * worst_concavity + 0.12 * vol_ratio)
}

// Candidate normals already have a canonical orientation. Keep the sign
// (it fixes child order), fold signed zero and ignore proposal priority.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct SplitKey {
    part: usize,
    plane: [u64; 4],
    cap: bool,
}

struct Split {
    sides: [Vec<Arc<Surface>>; 2],
    scores: BTreeMap<PartEvaluation, Option<Vec<MeshPart>>>,
}

// One search fixes extent and normalization. Discard losing surfaces before
// searching the next root. Failures are cached at the tier that rejected them.
pub(super) struct SplitCache {
    ctx: CutContext,
    surfaces: Surfaces,
    splits: BTreeMap<SplitKey, Option<Split>>,
    candidates: BTreeMap<usize, Arc<[CutPlane]>>,
}

impl SplitCache {
    pub(super) fn new(root: &MeshPart, ctx: CutContext) -> Self {
        Self {
            ctx,
            surfaces: Surfaces::for_root(root),
            splits: BTreeMap::new(),
            candidates: BTreeMap::new(),
        }
    }

    fn candidates(&mut self, part: &MeshPart) -> Arc<[CutPlane]> {
        self.candidates
            .entry(part.id)
            .or_insert_with(|| candidate_planes_for_part(&part.mesh, self.ctx.extent).into())
            .clone()
    }

    pub(super) fn evaluate(
        &mut self,
        part: &MeshPart,
        plane: CutPlane,
        evaluation: PartEvaluation,
        scratch: &mut ConcavityScratch,
    ) -> Option<&[MeshPart]> {
        let n = plane.normal;
        let key = SplitKey {
            part: part.id,
            plane: [n.x, n.y, n.z, plane.offset].map(|x| if x == 0. { 0 } else { x.to_bits() }),
            cap: self.ctx.cap_boundaries,
        };
        let split = self
            .splits
            .entry(key)
            .or_insert_with(|| {
                let (neg, pos) = clip_and_split_indexed(
                    &part.mesh,
                    n,
                    plane.offset,
                    self.ctx.extent,
                    self.ctx.cap_boundaries,
                )?;
                Some(Split {
                    sides: [neg, pos].map(|side| self.surfaces.prepare(side)),
                    scores: BTreeMap::new(),
                })
            })
            .as_mut()?;
        split
            .scores
            .entry(evaluation)
            .or_insert_with(|| {
                let mut children = Vec::new();
                for side in &split.sides {
                    children.extend(build_parts_retaining_all(
                        side,
                        &mut self.surfaces,
                        |_| part.depth + 1,
                        self.ctx.global_diag,
                        evaluation,
                        scratch,
                        false,
                    )?);
                }
                (children.len() >= 2).then_some(children)
            })
            .as_deref()
    }
}

fn worst_part_index(parts: &[MeshPart]) -> usize {
    let mut best_i = 0usize;
    for i in 1..parts.len() {
        let cmp = parts[i]
            .concavity
            .total_cmp(&parts[best_i].concavity)
            .then_with(|| compare_dvec3(&parts[best_i].canonical_key(), &parts[i].canonical_key()));
        if cmp.is_gt() {
            best_i = i;
        }
    }
    best_i
}

/// Deterministic bounded MCTS search with SplitMix64 selecting the best cutting plane for `root_part`.
pub(super) fn mcts_split(
    root_part: &MeshPart,
    ctx: CutContext,
    params: &VhacdParams,
    split_step: usize,
    tracker: &mut ProgressTracker<'_>,
    scratch: &mut ConcavityScratch,
) -> Option<Vec<MeshPart>> {
    let mut cache = SplitCache::new(root_part, ctx);
    let root_candidates = cache.candidates(root_part).to_vec();
    let expansion = PartEvaluation {
        sample_budget: 24,
        hull_vert_cap: 48,
        compute_rv: false,
    };
    let rollout = PartEvaluation {
        hull_vert_cap: 36,
        ..expansion
    };
    if root_candidates.is_empty() {
        return None;
    }

    let root_vol = root_part.hull_volume;
    let volume_tol = 1.0e-6 * root_vol;
    let max_depth = params.mcts_max_depth.max(1);
    let iterations = params.mcts_iterations.max(1) as usize;
    let threshold = params.hausdorff_threshold;
    let mut rng = SplitMix64::new(
        0xB4A7_C0AC_D001_0001_u64 ^ ((split_step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
    );

    let mut nodes: Vec<MctsNode> = Vec::with_capacity(iterations + 2);
    nodes.push(MctsNode {
        parent: None,
        root_plane_idx: usize::MAX,
        parts: vec![root_part.clone()],
        candidates: root_candidates,
        next_untried: 0,
        children: Vec::new(),
        visits: 0,
        best_reward: state_reward(root_part.concavity, root_vol, root_vol),
        depth: 0,
    });

    let mut best_root: Option<(f64, f64, f64, usize)> = None;
    const UCT_C: f64 = 0.25;

    let mut rollout_parts = Vec::new();
    for iter in 0..iterations {
        if iter % 4 == 0 && tracker.check_cancel(VhacdStage::Split) {
            return None;
        }

        // 1. Selection
        let mut cur = 0usize;
        while nodes[cur].depth < max_depth
            && nodes[cur].next_untried >= nodes[cur].candidates.len()
            && !nodes[cur].children.is_empty()
        {
            let parent_visits = nodes[cur].visits.max(1) as f32;
            let log_n = max_f64(ln(parent_visits) as f64, 0.0);
            let mut best_child = nodes[cur].children[0];
            let mut best_uct = f64::NEG_INFINITY;
            for &ch in &nodes[cur].children {
                let cv = nodes[ch].visits.max(1) as f64;
                let uct = nodes[ch].best_reward + UCT_C * sqrt_f64(log_n / cv);
                if uct > best_uct {
                    best_uct = uct;
                    best_child = ch;
                }
            }
            cur = best_child;
        }

        // 2. Expansion
        let expanded = if nodes[cur].depth < max_depth
            && nodes[cur].next_untried < nodes[cur].candidates.len()
            && state_worst_concavity(&nodes[cur].parts) > threshold
        {
            let cand_idx = if cur == 0 {
                let idx = nodes[cur].next_untried;
                nodes[cur].next_untried += 1;
                idx
            } else {
                let rem = nodes[cur].candidates.len() - nodes[cur].next_untried;
                let pick = nodes[cur].next_untried + rng.next_usize(rem);
                let slot = nodes[cur].next_untried;
                nodes[cur].candidates.swap(slot, pick);
                nodes[cur].next_untried += 1;
                slot
            };

            let plane = nodes[cur].candidates[cand_idx];
            let target_idx = worst_part_index(&nodes[cur].parts);
            let target_part = &nodes[cur].parts[target_idx];

            if let Some(split_children) = cache.evaluate(target_part, plane, expansion, scratch) {
                let mut next_parts =
                    Vec::with_capacity(nodes[cur].parts.len() + split_children.len());
                for (i, p) in nodes[cur].parts.iter().enumerate() {
                    if i != target_idx {
                        next_parts.push(p.clone());
                    }
                }
                next_parts.extend_from_slice(split_children);

                let imm_worst = state_worst_concavity(&next_parts);
                let imm_vol = state_total_volume(&next_parts);
                let imm_reward = state_reward(imm_worst, imm_vol, root_vol);
                let root_plane_idx = if cur == 0 {
                    cand_idx
                } else {
                    nodes[cur].root_plane_idx
                };

                let next_depth = nodes[cur].depth + 1;
                let next_cands = if next_depth < max_depth && imm_worst > threshold {
                    let wi = worst_part_index(&next_parts);
                    cache.candidates(&next_parts[wi]).to_vec()
                } else {
                    Vec::new()
                };

                let child_id = nodes.len();
                nodes.push(MctsNode {
                    parent: Some(cur),
                    root_plane_idx,
                    parts: next_parts,
                    candidates: next_cands,
                    next_untried: 0,
                    children: Vec::new(),
                    visits: 0,
                    best_reward: imm_reward,
                    depth: next_depth,
                });
                nodes[cur].children.push(child_id);
                Some(child_id)
            } else {
                None
            }
        } else {
            None
        };

        let eval_node = expanded.unwrap_or(cur);

        // 3. Fast Bounded Rollout Simulation up to `max_depth` (1 deterministic cut per depth step)
        rollout_parts.clone_from(&nodes[eval_node].parts);
        let mut d = nodes[eval_node].depth;
        while d < max_depth && state_worst_concavity(&rollout_parts) > threshold {
            let wi = worst_part_index(&rollout_parts);
            let cands = cache.candidates(&rollout_parts[wi]);
            if cands.is_empty() {
                break;
            }
            let mut stepped = false;
            // Try top-priority plane first on even steps, SplitMix64 pick on odd steps (max 2 tries).
            for attempt in 0..2 {
                let ci = if attempt == 0 && (d as usize + iter).is_multiple_of(2) {
                    0
                } else {
                    rng.next_usize(cands.len())
                };
                if let Some(ch) = cache.evaluate(&rollout_parts[wi], cands[ci], rollout, scratch) {
                    rollout_parts.swap_remove(wi);
                    rollout_parts.extend_from_slice(ch);
                    d += 1;
                    stepped = true;
                    break;
                }
            }
            if !stepped {
                break;
            }
        }

        let rollout_worst = state_worst_concavity(&rollout_parts);
        let rollout_vol = state_total_volume(&rollout_parts);
        let reward = state_reward(rollout_worst, rollout_vol, root_vol);

        // 4. Backpropagation
        let mut node_i = Some(eval_node);
        while let Some(ni) = node_i {
            nodes[ni].visits += 1;
            if reward > nodes[ni].best_reward {
                nodes[ni].best_reward = reward;
            }
            if nodes[ni].depth == 1 {
                let r_idx = nodes[ni].root_plane_idx;
                let imm_worst = state_worst_concavity(&nodes[ni].parts);
                let imm_vol = state_total_volume(&nodes[ni].parts);
                let cand_score = nodes[ni].best_reward;
                let replace = match best_root {
                    None => true,
                    Some((br, bw, bv, bi)) => {
                        cand_score > br + 1.0e-6
                            || (abs_f64(cand_score - br) <= 1.0e-6
                                && (imm_worst < bw - 1.0e-6
                                    || (abs_f64(imm_worst - bw) <= 1.0e-6
                                        && (imm_vol < bv - volume_tol
                                            || (abs_f64(imm_vol - bv) <= volume_tol
                                                && r_idx < bi)))))
                    }
                };
                if replace {
                    best_root = Some((cand_score, imm_worst, imm_vol, r_idx));
                }
            }
            node_i = nodes[ni].parent;
        }

        // Early exit if a root candidate achieves near-zero concavity after all interior face cuts were tried.
        let priority_zero_done = nodes[0]
            .candidates
            .get(nodes[0].next_untried)
            .is_none_or(|p| p.priority > 0);
        if priority_zero_done
            && let Some((_, imm_worst, _, _)) = best_root
            && imm_worst <= threshold * 0.25
        {
            break;
        }
    }

    let (_, _, _, idx) = best_root?;
    let winner = nodes[0].candidates[idx];
    cache
        .evaluate(root_part, winner, PartEvaluation::EXACT, scratch)
        .map(<[_]>::to_vec)
}

// --- Post-Split Spatial Neighbor Merging ---

fn active_bounds(
    parts: &[Option<MeshPart>],
) -> impl Iterator<Item = (usize, (DVec3, DVec3))> + Clone + '_ {
    parts
        .iter()
        .enumerate()
        .filter_map(|(i, part)| part.as_ref().map(|part| (i, part.aabb)))
}

pub(super) fn merge_mesh_parts(
    parts: Vec<MeshPart>,
    global_diag: f64,
    params: &VhacdParams,
    tracker: &mut ProgressTracker<'_>,
) -> Option<Vec<MeshPart>> {
    let n = parts.len();
    if n <= 1 {
        return Some(parts);
    }
    let mut slots: Vec<Option<MeshPart>> = parts.into_iter().map(Some).collect();
    let mut active = n;
    let total_merges = n.saturating_sub(params.max_convex_hulls).max(1);
    let mut merges_done = 0usize;
    // Cache (approx_concavity, vol_overhead, exact_rejected) per active pair.
    let mut costs: BTreeMap<(usize, usize), (f64, f64, bool)> = BTreeMap::new();
    let mut scratch = ConcavityScratch::default();
    let vol_eps = 1.0e-7 * global_diag * global_diag * global_diag;

    let build_pair_hull = |pa: &MeshPart,
                           pb: &MeshPart,
                           allow_aabb_fallback: bool,
                           scratch: &mut ConcavityScratch|
     -> Option<F64Hull> {
        scratch.combined_pts.clear();
        scratch.combined_pts.extend_from_slice(&pa.hull_verts);
        scratch.combined_pts.extend_from_slice(&pb.hull_verts);
        scratch.combined_pts.sort_unstable_by(compare_dvec3);
        scratch.combined_pts.dedup();
        if let Some(hull) = F64Hull::from_unique_sorted(&scratch.combined_pts, 64) {
            Some(hull)
        } else if allow_aabb_fallback {
            let lo = pa.aabb.0.min(pb.aabb.0);
            let hi = pa.aabb.1.max(pb.aabb.1);
            F64Hull::from_aabb_fallback(lo, hi)
        } else {
            None
        }
    };

    while active > 1 {
        if !tracker.report_sub(0.75, 0.90, merges_done, total_merges, VhacdStage::Merge) {
            return None;
        }
        let mut pairs = candidate_pairs(active_bounds(&slots), active, |a, b| {
            aabb_dist_sq_dvec3(a, b).to_bits()
        });
        if pairs.is_empty() {
            break;
        }

        let forced = active > params.max_convex_hulls;
        let mut expanded_all = active <= 16;
        let best = loop {
            let mut best_cand: Option<(f64, f64, usize, usize)> = None;

            for &(i, j) in &pairs {
                let (Some(pa), Some(pb)) = (slots[i].as_ref(), slots[j].as_ref()) else {
                    continue;
                };
                let (mut conc, vol_over, rejected) = if let Some(&cached) = costs.get(&(i, j)) {
                    cached
                } else {
                    let entry = if let Some(hull) = build_pair_hull(pa, pb, forced, &mut scratch) {
                        let vol_over = max_f64(hull.volume - pa.hull_volume - pb.hull_volume, 0.0);
                        // Defer BVH Hausdorff scoring during forced budget reduction where minimum
                        // excess volume governs spatial compactness.
                        let c = if forced {
                            -1.0
                        } else {
                            compute_pair_concavity(pa, pb, &hull, global_diag, 48, &mut scratch)
                        };
                        (c, vol_over, false)
                    } else {
                        (1.0, f64::MAX, true)
                    };
                    costs.insert((i, j), entry);
                    entry
                };

                if rejected {
                    continue;
                }
                if !forced && conc < 0.0 {
                    // Transitioned from forced phase to quality-preserving phase: compute pair concavity now.
                    if let Some(hull) = build_pair_hull(pa, pb, false, &mut scratch) {
                        conc = compute_pair_concavity(pa, pb, &hull, global_diag, 48, &mut scratch);
                        costs.insert((i, j), (conc, vol_over, false));
                    } else {
                        costs.insert((i, j), (1.0, f64::MAX, true));
                        continue;
                    }
                }

                let replace = match best_cand {
                    None => true,
                    Some((bc, bv, bi, bj)) => {
                        if forced {
                            // Forced budget reduction: minimize excess bounding volume first so
                            // spatially compact neighbors merge cleanly without scene-wide overlap.
                            vol_over < bv - vol_eps
                                || (abs_f64(vol_over - bv) <= vol_eps
                                    && (conc < bc - 1.0e-7
                                        || (abs_f64(conc - bc) <= 1.0e-7 && (i, j) < (bi, bj))))
                        } else {
                            // Quality-preserving simplification: minimize concavity, then volume overhead.
                            conc < bc - 1.0e-7
                                || (abs_f64(conc - bc) <= 1.0e-7
                                    && (vol_over < bv - vol_eps
                                        || (abs_f64(vol_over - bv) <= vol_eps
                                            && (i, j) < (bi, bj))))
                        }
                    }
                };
                if replace {
                    best_cand = Some((conc, vol_over, i, j));
                }
            }

            if best_cand.is_some() || !forced || expanded_all {
                break best_cand;
            }
            pairs = all_pairs(active_bounds(&slots));
            expanded_all = true;
        };

        let Some((best_conc, best_vol, i, j)) = best else {
            break;
        };
        if !forced && best_conc > params.hausdorff_threshold {
            break;
        }

        let Some((combined_mesh, merged_depth)) =
            slots[i].as_ref().zip(slots[j].as_ref()).map(|(pa, pb)| {
                (
                    merge_two_indexed(&pa.mesh, &pb.mesh),
                    pa.depth.min(pb.depth),
                )
            })
        else {
            break;
        };

        let merged = MeshPart::build(
            combined_mesh,
            merged_depth,
            global_diag,
            PartEvaluation::EXACT,
            forced,
            &mut scratch,
        );
        if let Some(m) = merged {
            if !forced && m.concavity > params.hausdorff_threshold {
                // Exact Hausdorff + Rv verification rejected this optional merge; mark pair and continue.
                costs.insert((i, j), (m.concavity, best_vol, true));
                continue;
            }
            slots[i] = Some(m);
            slots[j] = None;
            costs.retain(|&(a, b), _| a != i && b != i && a != j && b != j);
            active -= 1;
            merges_done += 1;
        } else {
            // Mark unbuildable pair rejected and continue trying remaining pairs even in forced mode.
            costs.insert((i, j), (1.0, f64::MAX, true));
        }
    }

    let mut out: Vec<MeshPart> = slots.into_iter().flatten().collect();
    out.sort_unstable_by(|a, b| compare_dvec3(&a.canonical_key(), &b.canonical_key()));
    Some(out)
}
