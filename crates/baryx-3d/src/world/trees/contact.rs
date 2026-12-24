//! Build patches at the start of each common substep in the first tree's frame.
use super::*;

#[derive(Clone, Copy)]
struct Instance<'a> {
    shape: ShapeId,
    body: BodyId,
    link: Option<ArticulationLinkId>,
    desc: &'a ShapeDesc3d,
    pose: Transform3,
    end: End,
}
impl<'a> Instance<'a> {
    fn link<P: WorldPos3>(tree: usize, e: &'a Entry<P>, c: &'a Collider, origin: P) -> Res<Self> {
        let offset = e.origin.sub_to_f32(origin);
        let mut pose = e.tree.link_world_pose(c.link)? * c.desc.local_transform;
        pose.p += offset;
        Ok(Self {
            shape: c.id,
            body: e.id.body(),
            link: Some(ArticulationLinkId(e.id, c.link)),
            desc: &c.desc,
            pose,
            end: End::Link {
                tree,
                link: c.link,
                point: -offset,
            },
        })
    }
    fn body<P: WorldPos3>(s: &'a State<P>, sh: &'a ShapeSlot3d, slot: BodySlot, origin: P) -> Self {
        let mut sim = *s.sim(slot);
        let state = s.trees.body_state(s, slot, sh.owner);
        let center = sim.com().sub_to_f32(origin) + state.delta_pos;
        sim.rotation = state.delta_rot * sim.rotation;
        let d = sh.data();
        let pose = Transform3 {
            p: center + sim.rotation.rotate(d.local_transform.p - sim.center),
            q: sim.rotation * d.local_transform.q,
        };
        let r = sim.rigid(slot.locked_axes().0);
        Self {
            shape: sh.id,
            body: sh.owner,
            link: None,
            desc: d,
            pose,
            end: End::Body {
                id: sh.owner,
                index: None,
                arm: -center,
                mass: r.inv_mass,
                inertia: r.inv_i,
            },
        }
    }
    fn at(self, p: Vec3) -> End {
        let mut end = self.end;
        match &mut end {
            End::Link { point, .. } => *point += p,
            End::Body { arm, .. } => *arm += p,
        }
        end
    }
}
#[derive(Clone, Copy)]
enum Other {
    Body(ShapeId),
    Link(usize),
}
#[derive(Default)]
pub(super) struct LinkBounds {
    bvh: Bvh4Tree3d,
    scratch: Bvh4BuildScratch3d,
    leaves: Vec<Bvh4Leaf3d>,
    indices: Vec<(usize, usize)>,
    candidates: Vec<([ShapeId; 2], usize, Other)>,
    hits: Vec<u32>,
    edits: HookCache,
}
impl LinkBounds {
    // BVH order is private. Publish pairs in canonical handle order even
    // when the SAH split changes or a tree reuses an older slot.
    fn collect(
        &mut self,
        id: ShapeId,
        other: Other,
        area: Aabb3,
        filter: CollisionFilter,
        mode: SimdMode,
    ) -> Res {
        self.hits.clear();
        self.bvh.query_aabb(area, filter, mode, &mut self.hits);
        self.candidates
            .try_reserve(self.hits.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for &leaf in &self.hits {
            let i = leaf as usize;
            if let Other::Link(j) = other
                && self.indices[i].0 >= self.indices[j].0
            {
                continue;
            }
            let raw = self.leaves[i].tie_key;
            let link = ShapeId::from_raw((raw >> 32) as u32, raw as u32);
            self.candidates
                .push(([id.min(link), id.max(link)], i, other));
        }
        Ok(())
    }
}
struct Patches<'a> {
    policy: Policy<'a>,
    cfg: SolverConfig,
    rows: &'a mut Vec<Row>,
    passage: &'a mut Passage,
    pairs: usize,
    edits: &'a mut HookCache,
}
impl Patches<'_> {
    fn pair(&mut self, a: Instance<'_>, b: Instance<'_>, area: Aabb3) -> Res {
        if !a.desc.filter.matches(b.desc.filter)
            || (!matches!(b.desc.shape, Shape3d::HalfSpace(_))
                && !area.intersects(b.desc.shape.compute_aabb(b.pose)))
        {
            return Ok(());
        }
        let reversed = a.shape > b.shape;
        let [x, y] = if reversed { [b, a] } else { [a, b] };
        if !self.policy.filter.should_collide(
            x.shape,
            x.body,
            x.desc.user_data,
            y.shape,
            y.body,
            y.desc.user_data,
        ) {
            return Ok(());
        }
        if b.link.is_none()
            && let Some(link) = a.link
        {
            let key = (b.shape, link);
            if let Err(i) = self.passage.links.binary_search(&key) {
                if self
                    .passage
                    .behind(b.shape, b.pose, hooks::center(&a.desc.shape, a.pose))
                {
                    if geom::overlap_shape_3d(
                        &a.desc.shape,
                        a.pose,
                        &b.desc.shape,
                        b.pose,
                        self.cfg.simd_mode,
                    ) {
                        self.passage.links.insert(i, key);
                    }
                    return Ok(());
                }
            } else {
                return Ok(());
            }
        }
        let before = self.rows.len();
        let mut result = Ok(());
        geom::manifold::visit_contact_patches_3d(
            &a.desc.shape,
            a.pose,
            &b.desc.shape,
            b.pose,
            self.cfg.speculative_distance,
            self.cfg.simd_mode,
            |sub, m, _| {
                if result.is_ok() {
                    result = self.emit([x, y], sub, if reversed { m.flip() } else { m });
                }
            },
        );
        result?;
        if self.rows.len() != before {
            if self.pairs >= self.policy.pairs {
                return Err(PhysicsError::CapacityExceeded);
            }
            self.pairs += 1;
        }
        Ok(())
    }
    fn emit(&mut self, [a, b]: [Instance<'_>; 2], sub: u32, m: Manifold3d) -> Res {
        let shapes = [a.shape, b.shape];
        let bodies = [a.body, b.body];
        let gap = m
            .points()
            .iter()
            .fold(f32::INFINITY, |v, p| min_f32(v, p.separation));
        let mut edit = SolverContact3d {
            shapes,
            bodies,
            articulation_links: [a.link, b.link],
            normal: m.normal,
            separation: gap,
            enabled: true,
            latch_state: self.passage.get(shapes),
            friction: sqrt_f32(a.desc.friction) * sqrt_f32(b.desc.friction),
            restitution: max_f32(a.desc.restitution, b.desc.restitution),
            tangent_velocity: a.desc.tangent_speed - b.desc.tangent_speed,
        };
        if let Some(h) = self.policy.hooks {
            edit = self.edits.apply_link(h, edit, sub as usize)?;
            self.passage.set(shapes, edit.latch_state);
        } else {
            edit.validate()?;
        }
        if !edit.enabled {
            return Ok(());
        }
        let conveyor = build_orthonormal_basis(m.normal).0 * edit.tangent_velocity;
        self.rows
            .try_reserve(m.points().len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for p in m.points() {
            self.rows.push(Row {
                cache: Impulse {
                    key: Key(shapes, sub, p.feature_id),
                    n: -m.normal,
                    lambda: 0.,
                    tangent: Vec3::ZERO,
                    angular: Vec3::ZERO,
                },
                ends: [a.at(p.point), b.at(p.point)],
                gap: p.separation,
                target: 0.,
                friction: edit.friction,
                bounce: edit.restitution,
                conveyor,
                roll: max_f32(a.desc.rolling_resistance, b.desc.rolling_resistance),
                spin: max_f32(a.desc.twist_resistance, b.desc.twist_resistance),
                hit: (a.desc.enable_hit_events || b.desc.enable_hit_events).then_some((bodies, 0.)),
            });
        }
        Ok(())
    }
}
impl<P: WorldPos3> Trees<P> {
    fn body_state(&self, s: &State<P>, slot: BodySlot, id: BodyId) -> BodyState3d {
        if slot.set_index >= FIRST_SLEEPING_SET
            && let Some(item) = self.late.iter().find(|x| x.0 == id)
        {
            return item.1;
        }
        s.state(slot)
    }
    fn gather(&self, s: &State<P>, broad: &mut LinkBounds, patches: &mut Patches<'_>) -> Res {
        let count = self.shape_ids.live_count();
        if count == 0 {
            return Ok(());
        }
        if count > CHILD_INDEX_MASK as usize / 2 {
            return Err(PhysicsError::CapacityExceeded);
        }
        let pad = Vec3::splat(s.config.speculative_distance);
        let mode = s.config.simd_mode;
        broad.leaves.clear();
        broad.indices.clear();
        broad.candidates.clear();
        rollback::reserve(&mut broad.leaves, count)?;
        rollback::reserve(&mut broad.indices, count)?;
        rollback::reserve(&mut broad.hits, count)?;
        for (i, e) in self.entries.iter().enumerate() {
            for (j, c) in e.shapes.iter().enumerate() {
                let pose = e.tree.link_world_pose(c.link)? * c.desc.local_transform;
                let b = c.desc.shape.compute_aabb(pose);
                let bounds = e
                    .origin
                    .conservative_world_aabb(Aabb3::new(b.min - pad, b.max + pad));
                finite(bounds.min.is_finite() && bounds.max.is_finite())?;
                broad.leaves.push(Bvh4Leaf3d {
                    bounds,
                    leaf_id: broad.indices.len() as u32,
                    tie_key: c.id.raw(),
                    filter: c.desc.filter,
                });
                broad.indices.push((i, j));
            }
        }
        broad
            .bvh
            .try_rebuild_sah_with_scratch(&broad.leaves, &mut broad.scratch)?;
        if self.entries.len() > 1 {
            for j in 0..count {
                let (tree, shape) = broad.indices[j];
                let c = &self.entries[tree].shapes[shape];
                broad.collect(
                    c.id,
                    Other::Link(j),
                    broad.leaves[j].bounds,
                    c.desc.filter,
                    mode,
                )?;
            }
        }
        // Rigid BVHs still contain tick-start poses. Test the current solver
        // deltas against the link BVH exactly once per rigid instance.
        for k in 0..s.ids.shape.high_water_mark() {
            let sh = s.by_index(k as u32);
            if sh.id.is_null() || sh.data().is_sensor {
                continue;
            }
            let slot = s.slot(sh.owner)?;
            if slot.set_index == SET_DISABLED {
                continue;
            }
            // Infinite shapes never enter the BVH. Reuse the padded link
            // bounds and merge plane pairs into the same canonical ordering.
            if matches!(sh.data().shape, Shape3d::HalfSpace(_)) {
                for (i, leaf) in broad.leaves.iter().enumerate() {
                    if leaf.filter.matches(sh.data().filter)
                        && planes::intersects(s.sim(slot), sh.data(), leaf.bounds, 0.)
                    {
                        let (tree, shape) = broad.indices[i];
                        let link = self.entries[tree].shapes[shape].id;
                        broad
                            .candidates
                            .try_reserve(1)
                            .map_err(|_| PhysicsError::CapacityExceeded)?;
                        broad.candidates.push((
                            [sh.id.min(link), sh.id.max(link)],
                            i,
                            Other::Body(sh.id),
                        ));
                    }
                }
                continue;
            }
            let origin = s.sim(slot).position;
            let pose = Instance::body(s, sh, slot, origin).pose;
            let bounds = origin.conservative_world_aabb(sh.data().shape.compute_aabb(pose));
            broad.collect(sh.id, Other::Body(sh.id), bounds, sh.data().filter, mode)?;
        }
        broad.candidates.sort_unstable_by_key(|x| x.0);
        for &(_, i, other) in &broad.candidates {
            let (tree, shape) = broad.indices[i];
            let e = &self.entries[tree];
            let a = Instance::link(tree, e, &e.shapes[shape], e.origin)?;
            let b = match other {
                Other::Link(j) => {
                    let (idx, c) = broad.indices[j];
                    let other = &self.entries[idx];
                    Instance::link(idx, other, &other.shapes[c], e.origin)?
                }
                Other::Body(id) => {
                    let sh = s.shape(id)?;
                    Instance::body(s, sh, s.slot(sh.owner)?, e.origin)
                }
            };
            let area = a.desc.shape.compute_aabb(a.pose);
            patches.pair(a, b, Aabb3::new(area.min - pad, area.max + pad))?;
        }
        Ok(())
    }
    pub(in crate::world) fn pair_overlaps(&self, s: &State<P>, ids: [ShapeId; 2]) -> Res<bool> {
        let mut parts = [None; 2];
        let origin = self
            .entries
            .iter()
            .find(|e| e.shapes.iter().any(|c| ids.contains(&c.id)))
            .ok_or(BAD)?
            .origin;
        for (id, part) in ids.into_iter().zip(&mut parts) {
            if id.generation & 1 != 0 {
                let sh = s.shape(id)?;
                let slot = s.slot(sh.owner)?;
                if slot.set_index == SET_DISABLED {
                    return Ok(false);
                }
                *part = Some(Instance::body(s, sh, slot, origin));
            } else {
                for (i, e) in self.entries.iter().enumerate() {
                    if let Some(c) = e.shapes.iter().find(|c| c.id == id) {
                        *part = Some(Instance::link(i, e, c, origin)?);
                        break;
                    }
                }
            }
        }
        let [Some(a), Some(b)] = parts else {
            return Err(BAD);
        };
        Ok(geom::overlap_shape_3d(
            &a.desc.shape,
            a.pose,
            &b.desc.shape,
            b.pose,
            s.config.simd_mode,
        ))
    }
}
impl<P: WorldPos3> State<P> {
    pub(in crate::world) fn refresh_link_passage(&mut self) -> Res {
        for i in (0..self.passage.links.len()).rev() {
            let (platform, id) = self.passage.links[i];
            let e = self.trees.get(id.0)?;
            let mut overlap = false;
            for c in e.shapes.iter().filter(|c| c.link == id.1) {
                if self.trees.pair_overlaps(self, [platform, c.id])? {
                    overlap = true;
                    break;
                }
            }
            if !overlap {
                self.passage.links.remove(i);
            }
        }
        while let Some(key) = self.passage.requested_links.pop() {
            if let Err(i) = self.passage.links.binary_search(&key) {
                self.passage.links.insert(i, key);
            }
        }
        Ok(())
    }
    pub(in crate::world) fn tree_rows(&mut self, policy: Policy<'_>, first: bool) -> Res {
        let mut rows = ::core::mem::take(&mut self.trees.rows);
        rows.clear();
        let mut passage = ::core::mem::take(&mut self.passage);
        let mut bounds = self.trees.bounds.take().unwrap_or_default();
        let mut edits = ::core::mem::take(&mut bounds.edits);
        if first {
            edits.clear();
        }
        let result = self.trees.gather(
            self,
            &mut bounds,
            &mut Patches {
                policy,
                cfg: self.config,
                rows: &mut rows,
                passage: &mut passage,
                pairs: 0,
                edits: &mut edits,
            },
        );
        bounds.edits = edits;
        self.trees.bounds = Some(bounds);
        self.passage = passage;
        rows.sort_unstable_by_key(|r| r.cache.key);
        self.trees.rows = rows;
        result
    }
}
impl<P: WorldPos3> World3dCore<P> {
    /// Ignore this platform until the last collider of the link separates.
    pub fn request_articulation_drop_through(
        &mut self,
        link: ArticulationLinkId,
        platform: ShapeId,
    ) -> Res {
        let e = self.s.trees.get(link.0)?;
        check(
            e.shapes.iter().any(|c| c.link == link.1)
                && self.s.passage.surfaces.iter().any(|x| x.0 == platform),
        )?;
        let requests = &mut self.s.passage.requested_links;
        if let Err(i) = requests.binary_search(&(platform, link)) {
            requests.insert(i, (platform, link));
        }
        Ok(())
    }
}
