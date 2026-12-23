//! Reduced-coordinate dynamics and scalar external contact blocks (ADR-0013).
use super::*;
/// Generational tree handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ArticulationId(u32, u32);
impl ArticulationId {
    /// Shared conflict domain for every link in this tree.
    pub fn solver_owner(self) -> SolverOwner {
        SolverOwner::Articulation(self.0)
    }
}
/// Link handle. Dense link indices are immutable for the lifetime of their tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ArticulationLinkId(ArticulationId, usize);
struct Entry<P> {
    id: ArticulationId,
    origin: P,
    tree: ArticulationTree,
    shapes: Arc<Vec<(usize, ShapeDesc3d)>>,
}
impl<P: Copy> Clone for Entry<P> {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            origin: self.origin,
            tree: self.tree.clone(),
            shapes: self.shapes.clone(),
        }
    }
    fn clone_from(&mut self, b: &Self) {
        self.id = b.id;
        self.origin = b.origin;
        self.tree.clone_from(&b.tree);
        self.shapes.clone_from(&b.shapes);
    }
}
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Key(ArticulationId, usize, ShapeId, u32, FeatureId3d);
#[derive(Clone, Copy)]
struct Impulse {
    key: Key,
    n: Vec3,
    lambda: f32,
    tangent: Vec3,
}
struct Row {
    cache: Impulse,
    tree: usize,
    link: usize,
    body: BodyId,
    point: Vec3,
    gap: f32,
    friction: f32,
    bounce: f32,
    target: f32,
}
#[derive(Default)]
pub(super) struct Trees<P> {
    ids: IdPool,
    entries: Vec<Entry<P>>,
    cache: Vec<Impulse>,
    rows: Vec<Row>,
    order: Vec<(usize, usize)>,
    graph: ConstraintGraph,
}
impl<P: WorldPos3> Trees<P> {
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    fn index(&self, id: ArticulationId) -> Res<usize> {
        self.entries
            .binary_search_by_key(&id, |e| e.id)
            .map_err(|_| BAD)
    }
    fn get(&self, id: ArticulationId) -> Res<&Entry<P>> {
        Ok(&self.entries[self.index(id)?])
    }
    fn get_mut(&mut self, id: ArticulationId) -> Res<&mut Entry<P>> {
        let i = self.index(id)?;
        Ok(&mut self.entries[i])
    }
    pub fn bytes(&self) -> usize {
        self.entries.len() * size_of::<Entry<P>>()
            + self.cache.len() * size_of::<Impulse>()
            + self
                .entries
                .iter()
                .map(|e| e.tree.state_bytes())
                .sum::<usize>()
    }
    pub fn copy_to(&self, d: &mut Self) {
        self.ids.copy_into(&mut d.ids);
        d.entries.clone_from(&self.entries);
        d.cache.clone_from(&self.cache);
    }
    pub fn hash(&self, h: &mut CanonicalHasher, exact: bool) -> Res {
        if self.ids.epoch() == 0 {
            return Ok(());
        }
        h.push_u64(self.entries.len() as u64);
        for e in &self.entries {
            h.push_u32(e.id.0);
            h.push_u32(e.id.1);
            e.origin.encode_canonical(h)?;
            e.tree.hash(h, exact)?;
            if exact {
                h.push_u64(e.shapes.len() as u64);
                for (link, d) in e.shapes.iter() {
                    h.push_u64(*link as u64);
                    h.push_vec3(d.local_transform.p)?;
                    h.push_quat(d.local_transform.q)?;
                    h.push_f32(d.friction)?;
                    h.push_f32(d.restitution)?;
                    h.push_u32(d.filter.memberships);
                    h.push_u32(d.filter.filters);
                    h.push_u64(d.user_data);
                    rollback::hash_shape(h, &d.shape)?;
                }
            }
        }
        if exact {
            h.push_u64(self.ids.epoch());
            h.push_u64(self.ids.high_water_mark() as u64);
            for &g in self.ids.generations() {
                h.push_u32(g);
            }
            h.push_u64(self.cache.len() as u64);
            for c in &self.cache {
                let Key(id, i, sh, sub, f) = c.key;
                h.push_u32(id.0);
                h.push_u32(id.1);
                h.push_u64(i as u64);
                h.push_u64(sh.raw());
                h.push_u32(sub);
                h.push_u32(f.0);
                h.push_vec3(c.n)?;
                h.push_f32(c.lambda)?;
                h.push_vec3(c.tangent)?;
            }
        }
        Ok(())
    }
    // Internal ABA is linear. Each external directional response performs a separate tree solve.
    fn advance(&mut self, w: &mut World3dCore<P>, dt: f32) -> Res {
        let cfg = w.s.config;
        let steps = cfg.substeps + cfg.extra_substeps;
        let h = dt / steps as f32;
        for _ in 0..steps {
            self.rows.clear();
            self.order.clear();
            for (tree, e) in self.entries.iter_mut().enumerate() {
                e.tree.substep(h, w.s.gravity)?;
                for (index, (link, d)) in e.shapes.iter().enumerate() {
                    let ta = e.tree.link_world_pose(*link)? * d.local_transform;
                    let bounds = d.shape.compute_aabb(ta);
                    let pad = Vec3::splat(cfg.speculative_distance);
                    let area = e
                        .origin
                        .conservative_world_aabb(Aabb3::new(bounds.min - pad, bounds.max + pad));
                    let mut filter = QueryFilter3d::from(d.filter);
                    filter.exclude_sensors = true;
                    w.visit(area, filter, true, |sh, b| {
                        let desc = sh.data();
                        let tb = pose(b, e.origin, desc);
                        if w.s.passage.behind(sh.id, tb, ta.p) {
                            return;
                        }
                        geom::manifold::visit_contact_patches_3d(
                            &d.shape,
                            ta,
                            &desc.shape,
                            tb,
                            cfg.speculative_distance,
                            cfg.simd_mode,
                            |sub, m, _| {
                                for p in m.points() {
                                    let key = Key(e.id, index, sh.id, sub, p.feature_id);
                                    let n = -m.normal;
                                    let mut cache = Impulse {
                                        key,
                                        n,
                                        lambda: 0.,
                                        tangent: Vec3::ZERO,
                                    };
                                    if cfg.enable_warm_starting
                                        && let Ok(i) =
                                            self.cache.binary_search_by_key(&key, |c| c.key)
                                        && self.cache[i].n.dot(n) > 0.99
                                    {
                                        cache.lambda = self.cache[i].lambda;
                                        let t = self.cache[i].tangent;
                                        cache.tangent = t - n * t.dot(n);
                                    }
                                    self.rows.push(Row {
                                        cache,
                                        tree,
                                        link: *link,
                                        body: sh.owner,
                                        point: p.point,
                                        gap: p.separation,
                                        friction: sqrt_f32(d.friction) * sqrt_f32(desc.friction),
                                        bounce: max_f32(d.restitution, desc.restitution),
                                        target: 0.,
                                    });
                                }
                            },
                        );
                    });
                }
            }
            self.rows.sort_unstable_by_key(|r| r.cache.key);
            for row in &self.rows {
                if w.s.slot(row.body)?.set_index >= FIRST_SLEEPING_SET {
                    w.wake_body(row.body)?;
                }
            }
            self.graph
                .clear_for_awake_set(w.s.sets.awake_set.sims.len());
            for (i, r) in self.rows.iter_mut().enumerate() {
                let slot = w.s.slot(r.body)?;
                let owners = [
                    self.entries[r.tree].id.solver_owner(),
                    SolverOwner::Rigid(slot.local_index),
                ];
                let len = if slot.body_type() == BodyType::Dynamic {
                    2
                } else {
                    1
                };
                let color = self.graph.try_reserve_color_owners(&owners[..len])?;
                self.order.push((color, i));
                let entry = &self.entries[r.tree];
                let speed = r.relative(entry, w)?.dot(r.cache.n);
                r.target = if r.gap > 0. {
                    -r.gap / h
                } else {
                    min_f32(
                        cfg.max_contact_push_speed,
                        max_zero_f32(-r.gap - cfg.linear_slop) * 0.2 / h,
                    )
                };
                if speed < -cfg.restitution_threshold {
                    r.target = max_f32(r.target, -speed * r.bounce);
                }
            }
            self.order.sort_unstable();
            for &(_, i) in &self.order {
                let r = &self.rows[i];
                r.apply(
                    &mut self.entries[r.tree],
                    w,
                    r.cache.n * r.cache.lambda + r.cache.tangent,
                )?;
            }
            for _ in 0..=cfg.extra_solver_iterations {
                for &(_, i) in &self.order {
                    let r = &mut self.rows[i];
                    r.solve(&mut self.entries[r.tree], w)?;
                }
            }
            self.cache.clear();
            self.cache.extend(self.rows.iter().map(|r| r.cache));
        }
        Ok(())
    }
}
impl Row {
    fn relative<P: WorldPos3>(&self, e: &Entry<P>, w: &World3dCore<P>) -> Res<Vec3> {
        Ok(e.tree.link_velocity_at_point(self.link, self.point)?
            - w.try_velocity_at_point(self.body, e.origin.add_f32(self.point))?)
    }
    fn apply<P: WorldPos3>(&self, e: &mut Entry<P>, w: &mut World3dCore<P>, impulse: Vec3) -> Res {
        if impulse == Vec3::ZERO {
            return Ok(());
        }
        e.tree
            .apply_external_impulse(self.link, self.point, impulse, Vec3::ZERO)?;
        if w.s.slot(self.body)?.body_type() == BodyType::Dynamic {
            w.apply_impulse_at_point(self.body, -impulse, e.origin.add_f32(self.point))?;
        }
        Ok(())
    }
    fn inverse<P: WorldPos3>(&self, e: &mut Entry<P>, w: &World3dCore<P>, n: Vec3) -> Res<f32> {
        Ok(e.tree.link_impulse_response(self.link, self.point, n)?
            + w.try_inverse_mass_at_point(self.body, e.origin.add_f32(self.point), n)?)
    }
    fn solve<P: WorldPos3>(&mut self, e: &mut Entry<P>, w: &mut World3dCore<P>) -> Res {
        let n = self.cache.n;
        let k = self.inverse(e, w, n)?;
        if k <= 0. {
            return Ok(());
        }
        let old = self.cache.lambda;
        let new = max_zero_f32(old + (self.target - self.relative(e, w)?.dot(n)) / k);
        self.apply(e, w, n * (new - old))?;
        self.cache.lambda = new;
        let v = self.relative(e, w)?;
        let t = v - n * n.dot(v);
        let dir = t.normalize_or_zero();
        let mut next = self.cache.tangent;
        if dir != Vec3::ZERO
            && let k = self.inverse(e, w, dir)?
            && k > 0.
        {
            next -= t * (1. / k);
        }
        let max = new * self.friction;
        if next.length_squared() > max * max {
            next = next.normalize_or_zero() * max;
        }
        self.apply(e, w, next - self.cache.tangent)?;
        self.cache.tangent = next;
        Ok(())
    }
}
impl<P: WorldPos3> World3dCore<P> {
    /// Insert a validated tree in world coordinates.
    pub fn create_articulation(&mut self, tree: ArticulationTree) -> Res<ArticulationId> {
        self.create_articulation_at(tree, P::default())
    }
    /// Insert a tree relative to a high-precision, immutable frame origin.
    pub fn create_articulation_at(
        &mut self,
        tree: ArticulationTree,
        origin: P,
    ) -> Res<ArticulationId> {
        finite(valid_pos(origin))?;
        let t = &mut self.s.trees;
        let (i, g) = t.ids.try_alloc()?;
        let id = ArticulationId(i, g);
        let pos = t.entries.partition_point(|x| x.id < id);
        t.entries.insert(
            pos,
            Entry {
                id,
                origin,
                tree,
                shapes: Arc::default(),
            },
        );
        Ok(id)
    }
    /// Retire every link, attached collider and cached impulse.
    pub fn destroy_articulation(&mut self, id: ArticulationId) -> Res {
        let t = &mut self.s.trees;
        let i = t.index(id)?;
        t.entries.remove(i);
        t.ids.free(id.0, id.1);
        t.cache.retain(|x| x.key.0 != id);
        Ok(())
    }
    /// Resolve a dense link number, including base zero.
    pub fn articulation_link(&self, id: ArticulationId, index: usize) -> Res<ArticulationLinkId> {
        self.s.trees.get(id)?.tree.link_world_pose(index)?;
        Ok(ArticulationLinkId(id, index))
    }
    /// Add a convex collision shape in link coordinates. Mass comes from the ABA model.
    pub fn attach_articulation_shape(
        &mut self,
        id: ArticulationLinkId,
        mut shape: ShapeDesc3d,
    ) -> Res {
        validate_shape(&mut shape, BodyType::Dynamic)?;
        check(!shape.is_sensor)?;
        let e = self.s.trees.get_mut(id.0)?;
        e.tree.link_world_pose(id.1)?;
        Arc::make_mut(&mut e.shapes).push((id.1, shape));
        Ok(())
    }
    /// Global pose of the inboard frame.
    pub fn articulation_link_pose(&self, id: ArticulationLinkId) -> Res<BodyPose3d<P>> {
        let e = self.s.trees.get(id.0)?;
        let t = e.tree.link_world_pose(id.1)?;
        Ok(BodyPose3d::new(e.origin.add_f32(t.p), t.q))
    }
    /// World twist about the inboard frame.
    pub fn articulation_link_velocity(&self, id: ArticulationLinkId) -> Res<SpatialVec6> {
        self.s.trees.get(id.0)?.tree.link_velocity(id.1)
    }
    /// Generalized child coordinates and rates.
    pub fn articulation_joint_state(&self, id: ArticulationLinkId) -> Res<JointState> {
        self.s.trees.get(id.0)?.tree.joint_state(id.1)
    }
    /// Configure a joint motor, or disable it with None.
    pub fn set_articulation_joint_drive(
        &mut self,
        id: ArticulationLinkId,
        value: Option<Drive>,
    ) -> Res {
        use ArticulationJoint::*;
        self.s.trees.get_mut(id.0)?.tree.configure(id.1, |j| {
            match j {
                Fixed => return Err(PhysicsError::InvalidParameter),
                Revolute { drive, .. } | Prismatic { drive, .. } | Spherical { drive, .. } => {
                    *drive = value
                }
            }
            Ok(())
        })
    }
    /// Set scalar or twist bounds and optional spherical swing limit.
    pub fn set_articulation_joint_limits(
        &mut self,
        id: ArticulationLinkId,
        value: Option<(f32, f32)>,
        swing: Option<f32>,
    ) -> Res {
        use ArticulationJoint::*;
        self.s.trees.get_mut(id.0)?.tree.configure(id.1, |j| {
            match j {
                Revolute { limits, .. } | Prismatic { limits, .. } if swing.is_none() => {
                    *limits = value
                }
                Spherical {
                    twist_limit,
                    swing_limit,
                    ..
                } => {
                    *twist_limit = value;
                    *swing_limit = swing;
                }
                _ => return Err(PhysicsError::InvalidParameter),
            }
            Ok(())
        })
    }
    /// Apply a world point impulse and an independent angular impulse.
    pub fn apply_articulation_link_impulse(
        &mut self,
        id: ArticulationLinkId,
        p: P,
        linear: Vec3,
        angular: Vec3,
    ) -> Res {
        let e = self.s.trees.get_mut(id.0)?;
        e.tree
            .apply_external_impulse(id.1, p.sub_to_f32(e.origin), linear, angular)
    }
    pub(super) fn advance_trees(&mut self, dt: f32) -> Res {
        let mut trees = ::core::mem::take(&mut self.s.trees);
        let result = trees.advance(self, dt);
        self.s.trees = trees;
        result
    }
}
