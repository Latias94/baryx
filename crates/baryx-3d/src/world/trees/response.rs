//! Point gathering and atomic impulse scatter for contact and user rows.
use super::*;
use crate::articulation::{PreparedResponse, ResponseMode};

#[derive(Default)]
pub(in crate::world::trees) struct ResponseScratch {
    pub(super) rows: Vec<RowResponse>,
    columns: Vec<[f64; 6]>,
    column_count: usize,
    modes: Vec<ResponseMode>,
    loads: Vec<Load>,
    staged: Vec<(usize, TreeStep)>,
}
#[derive(Default, Clone, Copy)]
pub(super) struct RowResponse {
    pub(super) iters: u32,
    // Side, then linear / angular. A paired self contact uses only side zero.
    prepared: [[Option<PreparedResponse>; 2]; 2],
}
#[derive(Clone, Copy)]
struct PairResponse {
    row: usize,
    paired: bool,
    coincident: bool,
}
#[derive(Clone, Copy)]
struct Load {
    tree: usize,
    side: usize,
    link: usize,
    arm: Vec3,
    p: Vec3,
    t: Vec3,
}
impl ResponseScratch {
    pub(in crate::world::trees) fn invalidate(&mut self) {
        self.columns.clear();
        for row in &mut self.rows {
            row.prepared = Default::default();
        }
    }
    pub(in crate::world::trees) fn invalidate_and_refresh<P>(&mut self, entries: &[Entry<P>]) {
        self.invalidate();
        if self.modes.is_empty() {
            return;
        }
        for (mode, e) in self.modes.iter_mut().zip(entries) {
            *mode = e.tree.response_mode(e.h);
        }
    }
    pub(super) fn begin<P>(
        &mut self,
        rows: &[Row],
        entries: &[Entry<P>],
        budgets: &[solver::Budget],
        base: u32,
        has_loops: bool,
    ) -> Res {
        self.columns.clear();
        self.rows.clear();
        self.modes.clear();
        if rows.is_empty() && !has_loops {
            self.column_count = 0;
            return Ok(());
        }
        reserve(&mut self.modes, entries.len())?;
        self.modes
            .extend(entries.iter().map(|e| e.tree.response_mode(e.h)));
        reserve(&mut self.rows, rows.len())?;
        let mut size = 0usize;
        for row in rows {
            let mut iters = base;
            for (side, end) in row.ends.into_iter().enumerate() {
                match end {
                    End::Body { index: Some(i), .. } if i < budgets.len() => {
                        iters = iters.max(budgets[i].iters)
                    }
                    End::Link { tree, .. } if side == 0 || !row.paired() => {
                        let model = &entries[tree].tree;
                        if self.modes[tree] == ResponseMode::Linear {
                            let count = if row.roll > 0.
                                || row.spin > 0.
                                || row.cache.angular != Vec3::ZERO
                            {
                                6
                            } else {
                                3
                            };
                            size = size.saturating_add(model.link_count().saturating_mul(count));
                        }
                    }
                    _ => {}
                }
            }
            self.rows.push(RowResponse {
                iters,
                ..Default::default()
            });
        }
        self.column_count = size;
        reserve(&mut self.columns, size)?;
        self.reserve_loads(2)
    }
    fn reserve_loads(&mut self, n: usize) -> Res {
        self.loads.clear();
        self.staged.clear();
        reserve(&mut self.loads, n)?;
        reserve(&mut self.staged, n)
    }
    // Each contiguous owner group gets exactly one projected RHS. Keep both
    // velocity and momentum candidates private until every owner succeeds.
    fn scatter<P>(
        &mut self,
        entries: &mut [Entry<P>],
        targets: &mut [TreeStep],
        pair: Option<PairResponse>,
        failed: &mut Option<usize>,
    ) -> Res {
        self.staged.clear();
        for group in self.loads.chunk_by(|a, b| a.tree == b.tree) {
            let first = group[0];
            let tree = first.tree;
            let model = &mut entries[tree].tree;
            let mut target = targets[tree];
            let result = (|| {
                if let Some(PairResponse { row, paired, .. }) = pair
                    && self.modes[tree] == ResponseMode::Linear
                {
                    if model.at_unilateral_stop() {
                        self.modes[tree] = ResponseMode::StopAware;
                        model
                            .stage_contact_loads(group.iter().map(|l| (l.link, l.arm, l.p, l.t)))?;
                    } else {
                        let second = paired.then(|| (group[1].link, group[1].arm));
                        let cache = &mut self.rows[row].prepared[first.side];
                        for (angular, load) in [(false, first.p), (true, first.t)] {
                            if load != Vec3::ZERO && cache[angular as usize].is_none() {
                                cache[angular as usize] = Some(model.prepare_response(
                                    (first.link, first.arm),
                                    second,
                                    angular,
                                    &mut self.columns,
                                )?);
                            }
                        }
                        model.stage_prepared(*cache, &self.columns, first.p, first.t)?;
                    }
                } else {
                    model.stage_contact_loads(group.iter().map(|l| (l.link, l.arm, l.p, l.t)))?;
                }
                // Only a coincident self-contact cancels exactly. Separated
                // anchors leave (r_a - r_b) cross p on a floating base.
                if !pair.is_some_and(|p| p.paired && p.coincident) {
                    let root = model.link_world_pose(0)?.p;
                    for load in group {
                        target.add_load(
                            model.link_world_pose(load.link)?.p,
                            root,
                            load.arm,
                            load.p,
                            load.t,
                        )?;
                    }
                }
                Ok(())
            })();
            if let Err(error) = result {
                *failed = Some(tree);
                self.invalidate();
                return Err(error);
            }
            self.staged.push((tree, target));
        }
        for &(tree, target) in &self.staged {
            entries[tree].tree.commit_contact();
            targets[tree] = target;
        }
        Ok(())
    }
}
fn link_velocity(model: &ArticulationTree, link: usize, arm: Vec3) -> Res<SpatialVec6> {
    let mut v = model.link_velocity(link)?;
    v.linear = (v.linear + v.angular.cross(arm)).flush_subnormal();
    finite(v.linear.is_finite())?;
    Ok(v)
}
fn com_arm(model: &ArticulationTree, link: usize) -> Res<Vec3> {
    Ok(model.link_world_pose(link)?.q.rotate(model.links[link].com))
}
impl<P: WorldPos3> Trees<P> {
    pub(in crate::world) fn gather_supports(
        &self,
        links: &[(usize, ArticulationLinkId)],
        sum: &mut f32,
        jacobian: impl Fn(ArticulationLinkId) -> (Vec3, Vec3),
    ) -> Res {
        for &(tree, id) in links {
            let model = &self.entries[tree].tree;
            let (j, k) = jacobian(id);
            let velocity = link_velocity(model, id.1, com_arm(model, id.1)?)?;
            *sum += j.dot(velocity.linear) + k.dot(velocity.angular);
        }
        Ok(())
    }
    pub(in crate::world) fn scatter_supports(
        &mut self,
        links: &[(usize, ArticulationLinkId)],
        jacobian: impl Fn(ArticulationLinkId) -> (Vec3, Vec3),
    ) -> Res {
        let scratch = &mut self.transaction.response;
        scratch.reserve_loads(links.len())?;
        // refresh_supports sorts and deduplicates by generational tree and link.
        for &(tree, id) in links {
            let (p, t) = jacobian(id);
            if p == Vec3::ZERO && t == Vec3::ZERO {
                continue;
            }
            let arm = com_arm(&self.entries[tree].tree, id.1)?;
            scratch.loads.push(Load {
                tree,
                side: 0,
                link: id.1,
                arm,
                p,
                t,
            });
        }
        scratch.scatter(&mut self.entries, &mut self.targets, None, &mut None)
    }
}
pub(in crate::world::trees) struct Velocities<'a, P> {
    pub(in crate::world::trees) entries: &'a mut [Entry<P>],
    pub(in crate::world::trees) targets: &'a mut [TreeStep],
    pub(in crate::world::trees) awake: &'a mut [BodyState3d],
    pub(in crate::world::trees) late: &'a mut [(BodyId, BodyState3d, u32)],
    pub(in crate::world::trees) failed_tree: Option<usize>,
    pub(in crate::world::trees) scratch: &'a mut ResponseScratch,
    pub(in crate::world::trees) row: usize,
}
impl<P: WorldPos3> Velocities<'_, P> {
    pub(in crate::world::trees) fn check_tree<T>(&mut self, tree: usize, result: Res<T>) -> Res<T> {
        if matches!(&result, Err(e) if numerical_tree_error(*e)) {
            self.failed_tree = Some(tree);
        }
        result
    }
    pub(super) fn state(&mut self, i: usize) -> &mut BodyState3d {
        if i < self.awake.len() {
            &mut self.awake[i]
        } else {
            &mut self.late[i - self.awake.len()].1
        }
    }
    pub(in crate::world::trees) fn velocity(&mut self, end: End, angular: bool) -> Res<Vec3> {
        match end {
            End::Link {
                tree, link, arm, ..
            } => {
                let t = &self.entries[tree].tree;
                let result =
                    link_velocity(t, link, arm).map(|v| if angular { v.angular } else { v.linear });
                self.check_tree(tree, result)
            }
            End::Body { index, arm, .. } => {
                let Some(i) = index else {
                    return Ok(Vec3::ZERO);
                };
                let v = self.state(i);
                Ok(if angular {
                    v.ang_vel
                } else {
                    v.lin_vel + v.ang_vel.cross(arm)
                })
            }
        }
    }
}
impl Row {
    pub(super) fn relative<P: WorldPos3>(
        &self,
        v: &mut Velocities<'_, P>,
        angular: bool,
    ) -> Res<Vec3> {
        Ok(v.velocity(self.ends[0], angular)? - v.velocity(self.ends[1], angular)?)
    }
    // Link responses are already reduced to a point or angular constraint.
    // Rigid endpoints carry their scaled tensor and linear mass directly.
    fn link_scale(&self, side: usize, angular: bool) -> f32 {
        if matches!(self.ends[side], End::Body { .. }) {
            1.
        } else if angular {
            self.scale.inv_inertia[side]
        } else {
            self.scale.inv_mass[side]
        }
    }

    fn paired(&self) -> bool {
        matches!(self.ends, [End::Link { tree: a, .. }, End::Link { tree: b, .. }] if a == b)
    }
    fn paired_scale(&self, angular: bool) -> f32 {
        self.link_scale(0, angular) * 0.5 + self.link_scale(1, angular) * 0.5
    }
    pub(super) fn inverse<P: WorldPos3>(
        &self,
        v: &mut Velocities<'_, P>,
        n: Vec3,
        angular: bool,
    ) -> Res<f32> {
        let mut sum = 0.;
        for (side, end) in self.ends.into_iter().enumerate() {
            let dir = if side == 0 { n } else { -n };
            match end {
                End::Body {
                    arm, mass, inertia, ..
                } => {
                    let torque = if angular { dir } else { arm.cross(dir) };
                    sum += torque.dot(inertia.mul_vec3(torque))
                        + if angular {
                            0.
                        } else {
                            dir.dot(product(mass, dir))
                        };
                }
                End::Link {
                    tree, link, arm, ..
                } => {
                    let second = match self.ends[1] {
                        End::Link { link, arm, .. } if self.paired() => Some((link, arm)),
                        _ => None,
                    };
                    let model = &mut v.entries[tree].tree;
                    if v.scratch.modes[tree] == ResponseMode::Linear && model.at_unilateral_stop() {
                        v.scratch.modes[tree] = ResponseMode::StopAware;
                    }
                    let cache = &mut v.scratch.rows[v.row].prepared[side][angular as usize];
                    let result = if v.scratch.modes[tree] == ResponseMode::Linear {
                        if let Some(response) = cache {
                            response.inverse(dir)
                        } else {
                            model
                                .prepare_response(
                                    (link, arm),
                                    second,
                                    angular,
                                    &mut v.scratch.columns,
                                )
                                .and_then(|response| {
                                    *cache = Some(response);
                                    response.inverse(dir)
                                })
                        }
                    } else {
                        model.contact_response((link, arm), second, dir, angular)
                    };
                    let response = v.check_tree(tree, result)?;
                    if second.is_some() {
                        return Ok(response * self.paired_scale(angular));
                    }
                    sum += response * self.link_scale(side, angular);
                }
            }
        }
        Ok(sum)
    }
    pub(super) fn apply<P: WorldPos3>(&self, v: &mut Velocities<'_, P>, p: Vec3, t: Vec3) -> Res {
        v.apply_loads(self.ends, p, t, Some(self))
    }
}
impl<P: WorldPos3> Velocities<'_, P> {
    pub(in crate::world::trees) fn apply_loads(
        &mut self,
        ends: [End; 2],
        p: Vec3,
        t: Vec3,
        contact: Option<&Row>,
    ) -> Res {
        let v = self;
        if p == Vec3::ZERO && t == Vec3::ZERO {
            return Ok(());
        }
        let paired =
            matches!(ends, [End::Link { tree: a, .. }, End::Link { tree: b, .. }] if a == b);
        v.scratch.loads.clear();
        let mut rigid = None;
        for (side, end) in ends.into_iter().enumerate() {
            let sign = if side == 0 { 1. } else { -1. };
            let scale = |angular| {
                sign * contact.map_or(1., |row| {
                    if paired {
                        row.paired_scale(angular)
                    } else {
                        row.link_scale(side, angular)
                    }
                })
            };
            let (p, t) = (p * scale(false), t * scale(true));
            if p == Vec3::ZERO && t == Vec3::ZERO {
                continue;
            }
            match end {
                End::Body {
                    index: Some(i),
                    arm,
                    mass,
                    inertia,
                    ..
                } => {
                    let mut body = Rigid {
                        state: *v.state(i),
                        inv_mass: mass,
                        inv_i: inertia,
                        ..Default::default()
                    };
                    body.stage_wrench(p, arm.cross(p) + t)?;
                    rigid = Some((i, body.state));
                }
                End::Link {
                    tree, link, arm, ..
                } => v.scratch.loads.push(Load {
                    tree,
                    side,
                    link,
                    arm,
                    p,
                    t,
                }),
                _ => {}
            }
        }
        v.scratch.scatter(
            v.entries,
            v.targets,
            Some(PairResponse {
                row: v.row,
                paired,
                coincident: contact.is_some(),
            }),
            &mut v.failed_tree,
        )?;
        if let Some((i, state)) = rigid {
            *v.state(i) = state;
        }
        Ok(())
    }
}

impl ResponseScratch {
    pub(in crate::world::trees) fn add_loop<P>(
        &mut self,
        ends: [End; 2],
        entries: &[Entry<P>],
        iters: u32,
        weld: bool,
    ) -> Res {
        let mut previous = None;
        for end in ends {
            if let End::Link { tree, .. } = end
                && Some(tree) != previous
                && self.modes[tree] == ResponseMode::Linear
            {
                previous = Some(tree);
                let count =
                    entries[tree]
                        .tree
                        .link_count()
                        .saturating_mul(if weld { 6 } else { 3 });
                self.column_count = self.column_count.saturating_add(count);
            }
        }
        reserve(&mut self.columns, self.column_count)?;
        self.rows
            .try_reserve(1)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        self.rows.push(RowResponse {
            iters,
            ..Default::default()
        });
        Ok(())
    }
}
impl<P: WorldPos3> Velocities<'_, P> {
    pub(in crate::world::trees) fn loop_matrix(
        &mut self,
        ends: [End; 2],
        weld: bool,
    ) -> Res<[[f64; 6]; 6]> {
        let mut matrix = [[0.; 6]; 6];
        for (side, end) in ends.into_iter().enumerate() {
            match end {
                End::Link {
                    tree, link, arm, ..
                } => {
                    let second = match ends[1] {
                        End::Link {
                            tree: b, link, arm, ..
                        } if side == 0 && tree == b => Some((link, arm)),
                        _ => None,
                    };
                    let model = &mut self.entries[tree].tree;
                    if self.scratch.modes[tree] == ResponseMode::Linear
                        && model.at_unilateral_stop()
                    {
                        self.scratch.modes[tree] = ResponseMode::StopAware;
                    }
                    if self.scratch.modes[tree] == ResponseMode::Linear {
                        let prepared = model.prepare_loop_response(
                            (link, arm),
                            second,
                            weld,
                            &mut self.scratch.columns,
                            &mut matrix,
                        );
                        self.scratch.rows[self.row].prepared[side] =
                            self.check_tree(tree, prepared)?;
                    } else {
                        // Unconstrained mobility bounds the projected mobility. Re-solve
                        // the active set on every scatter, never reuse linear columns.
                        let result = model.spatial_at_arms(
                            (link, arm.into()),
                            second.map(|(i, r)| (i, r.into())),
                        );
                        let k = self.check_tree(tree, result)?;
                        for (dst, row) in matrix.iter_mut().zip(k) {
                            for (x, y) in dst.iter_mut().zip(row) {
                                *x += y;
                            }
                        }
                    }
                    if second.is_some() {
                        break;
                    }
                }
                End::Body {
                    arm, mass, inertia, ..
                } => {
                    for col in 0..if weld { 6 } else { 3 } {
                        let n = [Vec3::X, Vec3::Y, Vec3::Z][col % 3];
                        let (p, t) = if col < 3 {
                            (n, arm.cross(n))
                        } else {
                            (Vec3::ZERO, n)
                        };
                        let w = inertia.mul_vec3(t);
                        let v = product(mass, p) + w.cross(arm);
                        for (r, x) in [v.x, v.y, v.z, w.x, w.y, w.z]
                            .into_iter()
                            .enumerate()
                            .take(col + 1)
                        {
                            matrix[r][col] += x as f64;
                            matrix[col][r] = matrix[r][col];
                        }
                    }
                }
            }
        }
        finite(matrix.iter().flatten().all(|v| v.is_finite()))?;
        Ok(matrix)
    }
}
