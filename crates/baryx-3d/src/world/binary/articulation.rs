//! Restore the solved spatial state directly. Reapplying the public constructors
//! would normalize frames twice and round the ABA matrices.
use super::*;
use crate::articulation::{
    self as art, ArticulationJoint as Joint, Base, SpatialMat6, SpatialVec6,
};
use crate::world::binary::*;
use alloc::collections::BTreeSet;
use foundation::binary::{BinaryBudget, BinaryReader, BinaryWriter};
fn matrix(r: &mut BinaryReader<'_>) -> Res<SpatialMat6> {
    let mut m = SpatialMat6::default();
    for x in m.0.iter_mut().flatten() {
        *x = r.finite_f64()?;
    }
    Ok(m)
}

fn write_tree(w: &mut BinaryWriter<'_>, t: &ArticulationTree) -> Res {
    w.u64(t.link_count() as u64)?;
    w.finite_f64(t.max_mass)?;
    w.finite_f64(t.min_mass_moment)?;
    w.u8(t.self_collision as u8)?;
    w.finite_f32(t.gravity_compensation)?;
    w.u64(t.disabled_pairs.len() as u64)?;
    for &(a, b) in &t.disabled_pairs {
        w.u64(a as u64)?;
        w.u64(b as u64)?;
    }
    for (i, (l, s)) in t.links.iter().zip(&t.states).enumerate() {
        w.u64(l.parent as u64)?;
        w.u8(l.n as u8)?;
        tfw(w, l.rest)?;
        match l.joint {
            Joint::Fixed => w.u8(0)?,
            Joint::Revolute { axis, limits, .. } | Joint::Prismatic { axis, limits, .. } => {
                w.u8(if matches!(l.joint, Joint::Revolute { .. }) {
                    1
                } else {
                    2
                })?;
                v3w(w, axis)?;
                encode_limit(w, limits)?;
            }
            Joint::Spherical {
                swing_limit,
                twist_limit,
                ..
            } => {
                w.u8(3)?;
                w.u8(swing_limit.is_some() as u8)?;
                if let Some(a) = swing_limit {
                    w.finite_f32(a)?;
                }
                encode_limit(w, twist_limit)?;
            }
        }
        let drive = t.drives[i];
        w.u8(drive.is_some() as u8)?;
        if let Some(d) = drive {
            v3w(w, d.target_pos)?;
            v3w(w, d.target_vel)?;
            w.finite_f32(d.stiffness)?;
            w.finite_f32(d.damping)?;
            w.finite_f32(d.max_force)?;
            w.u8(d.target_orientation.is_some() as u8)?;
            if let Some(q) = d.target_orientation {
                qw(w, q)?;
            }
        }
        w.finite_f32(l.armature)?;
        w.finite_f32(l.damping)?;
        w.finite_f32(l.friction)?;
        for m in [&l.inertia, &l.st, &s.x] {
            for &x in m.0.iter().flatten() {
                w.finite_f64(x)?;
            }
        }
        for v in [
            l.com,
            t.wrenches[i].linear,
            t.wrenches[i].angular,
            s.v.linear,
            s.v.angular,
        ] {
            v3w(w, v)?;
        }
        tfw(w, s.world)?;
        w.finite_f32(s.joint.position)?;
        qw(w, s.joint.orientation)?;
        v3w(w, s.joint.velocity)?;
        if i > 0 {
            let soft = t.soft_limits[i];
            w.finite_f32(soft.stiffness)?;
            w.finite_f32(soft.damping)?;
            v3w(w, t.feedforward_tau[i])?;
            let branch = t.soft_twist_branch[i];
            w.u8(branch.is_some() as u8)?;
            if let Some(ang) = branch {
                w.finite_f32(ang)?;
            }
        }
    }
    Ok(())
}
fn read_tree(r: &mut BinaryReader<'_>, budget: &mut BinaryBudget) -> Res<ArticulationTree> {
    let count = r.budget_records(budget, BinaryLimitKind::Bodies, 864)?;
    check(count > 0)?;
    let mut t = ArticulationTree::new(Base::Fixed, Transform3::default())?;
    t.max_mass = r.finite_f64()?;
    t.min_mass_moment = r.finite_f64()?;
    check(t.max_mass >= 0. && t.min_mass_moment > 0.)?;
    t.self_collision = flag(r)?;
    let gc = r.finite_f32()?;
    check((0.0..=1.0).contains(&gc) && gc == foundation::math::flush_subnormal_f32(gc))?;
    t.gravity_compensation = gc;
    let pair_count = records(r, count.saturating_mul(count), 16)?;
    let mut disabled_pairs = vec_reserve(pair_count)?;
    for _ in 0..pair_count {
        let a = usize::try_from(r.u64()?).map_err(|_| BAD)?;
        let b = usize::try_from(r.u64()?).map_err(|_| BAD)?;
        check(a < b && b < count && disabled_pairs.last().is_none_or(|&prev| prev < (a, b)))?;
        disabled_pairs.push((a, b));
    }
    t.disabled_pairs = disabled_pairs;
    t.drives = alloc::vec![None; count];
    t.wrenches = alloc::vec![SpatialVec6::default(); count];
    t.soft_limits = alloc::vec![ArticulationSoftLimit::HARD; count];
    t.feedforward_tau = alloc::vec![Vec3::ZERO; count];
    t.soft_twist_branch = alloc::vec![None; count];
    let mut links = vec_reserve(count)?;
    t.states.clear();
    for i in 0..count {
        let parent = usize::try_from(r.u64()?).map_err(|_| BAD)?;
        let n = r.u8()? as usize;
        let rest = tfr(r)?;
        check(parent < i.max(1))?;
        let tag = r.u8()?;
        let (axis, swing_limit, limits) = match tag {
            0 => (Vec3::ZERO, None, None),
            1 | 2 => (v3r(r)?, None, decode_limit(r)?),
            3 => (
                Vec3::ZERO,
                flag(r)?.then(|| r.finite_f32()).transpose()?,
                decode_limit(r)?,
            ),
            _ => return Err(BAD),
        };
        let drive = if flag(r)? {
            Some(Drive {
                target_pos: v3r(r)?,
                target_vel: v3r(r)?,
                stiffness: r.finite_f32()?,
                damping: r.finite_f32()?,
                max_force: r.finite_f32()?,
                target_orientation: if flag(r)? { Some(qr(r)?) } else { None },
            })
        } else {
            None
        };
        let dynamics = ArticulationJointDynamics {
            armature: r.finite_f32()?,
            damping: r.finite_f32()?,
            friction: r.finite_f32()?,
        }
        .validated()?;
        let joint = match tag {
            0 => {
                check(
                    drive.is_none()
                        && (n == 0 || (i == 0 && n == 6))
                        && dynamics == ArticulationJointDynamics::default(),
                )?;
                Joint::Fixed
            }
            1 => Joint::Revolute {
                axis,
                limits,
                drive,
            },
            2 => Joint::Prismatic {
                axis,
                limits,
                drive,
            },
            _ => Joint::Spherical {
                swing_limit,
                twist_limit: limits,
                drive,
            },
        };
        check(tag == 0 || (i != 0 && n == if tag == 3 { 3 } else { 1 }))?;
        let inertia = matrix(r)?;
        let st = matrix(r)?;
        let x = matrix(r)?;
        let com = v3r(r)?;
        let wrench = SpatialVec6 {
            linear: v3r(r)?,
            angular: v3r(r)?,
        };
        let v = SpatialVec6 {
            linear: v3r(r)?,
            angular: v3r(r)?,
        };
        let world = tfr(r)?;
        let coords = JointState {
            position: r.finite_f32()?,
            orientation: qr(r)?,
            velocity: v3r(r)?,
        };
        if i > 0 {
            let raw_soft = ArticulationSoftLimit::new(r.finite_f32()?, r.finite_f32()?);
            let validated = raw_soft.validated()?;
            check(validated == raw_soft)?;
            if validated.is_soft() {
                check(!matches!(joint, Joint::Fixed))?;
            }
            t.soft_limits[i] = validated;

            let ff = v3r(r)?;
            check(ff == ff.flush_subnormal())?;
            match joint {
                Joint::Fixed => check(ff == Vec3::ZERO)?,
                Joint::Revolute { .. } | Joint::Prismatic { .. } => {
                    check(ff.y == 0. && ff.z == 0.)?
                }
                Joint::Spherical { .. } => (),
            }
            t.feedforward_tau[i] = ff;

            if flag(r)? {
                let ang = r.finite_f32()?;
                check(
                    t.soft_limits[i].is_soft()
                        && matches!(
                            joint,
                            Joint::Spherical {
                                twist_limit: Some((lo, hi)),
                                ..
                            } if lo < hi
                        ),
                )?;
                t.soft_twist_branch[i] = Some(ang);
            }
        }
        t.drives[i] = drive;
        t.wrenches[i] = wrench;
        let mut stored_joint = joint;
        if let Some(slot) = stored_joint.drive_mut() {
            *slot = None;
        }
        links.push(art::Link {
            parent,
            n,
            rest,
            joint: stored_joint,
            inertia,
            st,
            com,
            armature: dynamics.armature,
            damping: dynamics.damping,
            friction: dynamics.friction,
            min_com_inertia: 0.,
        });
        t.states.push(art::State {
            joint: coords,
            world,
            x,
            v,
        });
    }

    validate_tree_stored_links(
        &links,
        &t.states,
        &t.drives,
        &t.soft_limits,
        &t.feedforward_tau,
        &t.soft_twist_branch,
    )?;

    for (i, link) in links.iter_mut().enumerate() {
        if i > 0 || link.n == 6 {
            link.min_com_inertia = art::link_min_inertia_at_com(link)?;
        }
    }

    t.links = Arc::new(links);
    let bounds = (t.max_mass, t.min_mass_moment);
    t.recompute_mass_bounds()?;
    check(bounds == (t.max_mass, t.min_mass_moment))?;
    t.reset_binary_scratch();
    Ok(t)
}

fn validate_tree_stored_links(
    links: &[art::Link],
    states: &[art::State],
    drives: &[Option<Drive>],
    soft_limits: &[ArticulationSoftLimit],
    feedforward_tau: &[Vec3],
    soft_twist_branch: &[Option<f32>],
) -> Res {
    let count = links.len();
    check(
        count > 0
            && states.len() == count
            && drives.len() == count
            && soft_limits.len() == count
            && feedforward_tau.len() == count
            && soft_twist_branch.len() == count,
    )?;
    for i in 0..count {
        let link = &links[i];
        check(link.parent < i.max(1))?;
        let dynamics = ArticulationJointDynamics {
            armature: link.armature,
            damping: link.damping,
            friction: link.friction,
        }
        .validated()?;
        if matches!(link.joint, Joint::Fixed) {
            check(
                drives[i].is_none()
                    && (link.n == 0 || (i == 0 && link.n == 6))
                    && dynamics == ArticulationJointDynamics::default(),
            )?;
        } else {
            let expected_n = if matches!(link.joint, Joint::Spherical { .. }) {
                3
            } else {
                1
            };
            check(i != 0 && link.n == expected_n)?;
        }
        if i > 0 {
            let raw_soft = soft_limits[i];
            let validated = raw_soft.validated()?;
            check(validated == raw_soft)?;
            if validated.is_soft() {
                check(!matches!(link.joint, Joint::Fixed))?;
            }
            let ff = feedforward_tau[i];
            finite(ff.is_finite())?;
            check(ff == ff.flush_subnormal())?;
            match link.joint {
                Joint::Fixed => check(ff == Vec3::ZERO)?,
                Joint::Revolute { .. } | Joint::Prismatic { .. } => {
                    check(ff.y == 0. && ff.z == 0.)?
                }
                Joint::Spherical { .. } => (),
            }
            if let Some(ang) = soft_twist_branch[i] {
                finite(ang.is_finite())?;
                check(
                    raw_soft.is_soft()
                        && matches!(
                            link.joint,
                            Joint::Spherical {
                                twist_limit: Some((lo, hi)),
                                ..
                            } if lo < hi
                        ),
                )?;
            }
        }
        let mut joint_with_drive = link.joint;
        if let Some(slot) = joint_with_drive.drive_mut() {
            *slot = drives[i];
        }
        let mut validated = joint_with_drive;
        let mut initial = states[i].joint;
        validated.validate_stored(&mut initial, soft_limits[i].is_soft())?;
        check(validated == joint_with_drive && initial == states[i].joint)?;
        let expected_branch =
            art::init_soft_twist_branch(link.joint, states[i].joint.orientation, soft_limits[i]);
        match (expected_branch.is_some(), soft_twist_branch[i]) {
            (true, Some(ang)) => {
                check(art::verify_soft_twist_branch_matches(
                    states[i].joint.orientation,
                    ang,
                ))?;
            }
            (false, None) => (),
            _ => return Err(PhysicsError::BinaryMalformed),
        }
        let parent_state = if i == 0 {
            None
        } else {
            Some(states[link.parent])
        };
        link.verify_state(states[i], parent_state)?;
    }
    Ok(())
}
impl<P: WorldPos3> Trees<P> {
    pub(in crate::world) fn count_hooked_shapes(&self) -> u32 {
        self.entries
            .iter()
            .flat_map(|e| e.shapes.iter())
            .filter(|c| c.desc.enable_contact_hooks)
            .count() as u32
    }
    pub(in crate::world) fn persisted(&self) -> bool {
        self.ids.epoch() != 0 || !self.entries.is_empty()
    }
    pub(in crate::world) fn has_collider(&self, id: ShapeId) -> bool {
        self.shape_ids.is_valid(id.index, !id.generation)
    }
    pub(in crate::world) fn validate_invariants(&self, s: &State<P>) -> Res {
        self.validate_loops(s)?;
        self.link_bvh.validate_invariants()?;
        check(self.entries.len() == self.ids.live_count())?;
        let mut seen_shapes = BTreeSet::new();
        let mut prev_id: Option<ArticulationId> = None;
        for e in &self.entries {
            check(
                self.ids.is_valid(e.id.0, e.id.1)
                    && prev_id.is_none_or(|p| p < e.id)
                    && e.sleep_time.is_finite()
                    && e.sleep_time >= 0.0,
            )?;
            finite(valid_pos(e.origin))?;
            let count = e.tree.link_count();
            check(
                count > 0
                    && e.tree.states.len() == count
                    && e.tree.drives.len() == count
                    && e.tree.wrenches.len() == count
                    && e.tree.soft_limits.len() == count
                    && e.tree.feedforward_tau.len() == count
                    && e.tree.soft_twist_branch.len() == count
                    && e.tree.max_mass.is_finite()
                    && e.tree.max_mass >= 0.0
                    && e.tree.min_mass_moment.is_finite()
                    && e.tree.min_mass_moment > 0.0
                    && e.tree.gravity_compensation.is_finite()
                    && (0.0..=1.0).contains(&e.tree.gravity_compensation),
            )?;
            let mut prev_pair = None;
            for &(a, b) in &e.tree.disabled_pairs {
                check(a < b && b < count && prev_pair.is_none_or(|p| p < (a, b)))?;
                prev_pair = Some((a, b));
            }
            validate_tree_stored_links(
                &e.tree.links,
                &e.tree.states,
                &e.tree.drives,
                &e.tree.soft_limits,
                &e.tree.feedforward_tau,
                &e.tree.soft_twist_branch,
            )?;
            for (link, st) in e.tree.links.iter().zip(&e.tree.states) {
                finite(
                    link.rest.p.is_finite()
                        && link.com.is_finite()
                        && st.world.p.is_finite()
                        && st.v.linear.is_finite()
                        && st.v.angular.is_finite()
                        && st.joint.position.is_finite()
                        && st.joint.velocity.is_finite(),
                )?;
                rotation(link.rest.q)?;
                rotation(st.world.q)?;
                rotation(st.joint.orientation)?;
                for m in [&link.inertia, &link.st, &st.x] {
                    finite(m.0.iter().flatten().all(|x| x.is_finite()))?;
                }
            }
            let owner = e.id.body();
            for c in e.shapes.iter() {
                check(
                    self.has_collider(c.id)
                        && seen_shapes.insert(c.id)
                        && c.link < count
                        && self.shape_owners.get(c.id.index as usize) == Some(&owner),
                )?;
                validate_shape(&mut c.desc.clone(), BodyType::Dynamic)?;
            }
            prev_id = Some(e.id);
        }
        check(seen_shapes.len() == self.shape_ids.live_count())?;
        let mut prev_cache_key = None;
        for c in &self.cache {
            let Key([a, b], _, _) = c.key;
            check(
                a != b
                    && (self.has_collider(a) || self.has_collider(b))
                    && prev_cache_key.is_none_or(|p| p <= c.key)
                    && c.last_h >= 0.0,
            )?;
            prev_cache_key = Some(c.key);
            for id in [a, b] {
                if !self.has_collider(id) {
                    check(
                        id.generation & 1 == 1
                            && s.ids
                                .shape
                                .generation_of(id.index)
                                .is_some_and(|g| g == 0 || id.generation <= g),
                    )?;
                }
            }
            finite(
                c.n.is_finite()
                    && c.lambda.is_finite()
                    && c.tangent.is_finite()
                    && c.angular.is_finite()
                    && c.last_h.is_finite(),
            )?;
        }
        Ok(())
    }
    pub(in crate::world) fn encode(
        &self,
        w: &mut BinaryWriter<'_>,
        pass: &hooks::Passage,
        table: &mut ShapeTable,
    ) -> Res {
        pool(w, &self.ids)?;
        pool(w, &self.shape_ids)?;
        w.u64(self.entries.len() as u64)?;
        for e in &self.entries {
            w.u32(e.id.0)?;
            w.u32(e.id.1)?;
            posw(w, e.origin)?;
            w.finite_f32(e.sleep_time)?;
            w.u8((e.sleeping as u8) | ((e.quarantined as u8) << 1))?;
            write_tree(w, &e.tree)?;
            w.u64(e.shapes.len() as u64)?;
            for c in e.shapes.iter() {
                w.u64(c.id.raw())?;
                w.u64(c.link as u64)?;
                encode_desc(w, &c.desc, table)?;
            }
        }
        w.u64(self.cache.len() as u64)?;
        for c in &self.cache {
            let Key([a, b], sub, f) = c.key;
            w.u64(a.raw())?;
            w.u64(b.raw())?;
            w.u32(sub)?;
            w.u32(f.0)?;
            v3w(w, c.n)?;
            w.finite_f32(c.lambda)?;
            v3w(w, c.tangent)?;
            v3w(w, c.angular)?;
            w.finite_f32(c.last_h)?;
        }
        for list in [&pass.links, &pass.requested_links] {
            w.u64(list.len() as u64)?;
            for &(id, ArticulationLinkId(ArticulationId(a, b), i)) in list {
                w.u64(id.raw())?;
                w.u32(a)?;
                w.u32(b)?;
                w.u64(i as u64)?;
            }
        }
        Ok(())
    }
    pub(in crate::world) fn decode(
        r: &mut BinaryReader<'_>,
        budget: &mut BinaryBudget,
        s: &mut State<P>,
        table: &[Shape3d],
    ) -> Res {
        let l = budget.limits();
        let mut t = Self {
            ids: pool_read(r, BinaryLimitKind::Bodies, l.max_bodies)?,
            shape_ids: pool_read(r, BinaryLimitKind::Shapes, l.max_shapes)?,
            ..Self::default()
        };
        let n = r.limited_records(BinaryLimitKind::Bodies, l.max_bodies, 864)?;
        check(n == t.ids.live_count())?;
        let mut seen = BTreeSet::new();
        for _ in 0..n {
            let id = ArticulationId(r.u32()?, r.u32()?);
            check(t.ids.is_valid(id.0, id.1) && t.entries.last().is_none_or(|x| x.id < id))?;
            let origin = posr(r)?;
            let sleep_time = r.finite_f32()?;
            check(sleep_time >= 0.)?;
            let flags = r.u8()?;
            if flags & !0x03 != 0 {
                return Err(PhysicsError::BinaryMalformed);
            }
            let sleeping = flags & 1 != 0;
            let tree = read_tree(r, budget)?;
            let shape_count = r.budget_records(budget, BinaryLimitKind::Shapes, 92)?;
            let owner = id.body();
            let mut shapes = Vec::new();
            for _ in 0..shape_count {
                let id = shape_id(r)?;
                let link = usize::try_from(r.u64()?).map_err(|_| BAD)?;
                check(t.has_collider(id) && seen.insert(id) && link < tree.link_count())?;
                let desc = decode_desc(r, budget, table)?;
                validate_shape(&mut desc.clone(), BodyType::Dynamic)?;

                t.set_shape_owner(id, owner);
                shapes.push(Collider { id, link, desc });
            }
            let mut entry = Entry {
                id,
                origin,
                tree,
                shapes: Arc::new(shapes),
                sleep_time,
                sleeping,
                cached_aabb: Aabb3::EMPTY,
                supported: false,
                quarantined: flags & 2 != 0,
                steps: 0,
                h: 0.,
            };
            entry.refresh_aabb(s.config.speculative_distance)?;
            t.entries.push(entry);
        }
        check(seen.len() == t.shape_ids.live_count())?;
        for _ in 0..records(r, l.max_shapes.saturating_mul(l.max_shapes), 68)? {
            let pair = [shape_id(r)?, shape_id(r)?];
            check(pair[0] != pair[1] && pair.iter().any(|&id| t.has_collider(id)))?;
            for id in pair {
                // A rigid endpoint may have been detached since the last solve.
                if !t.has_collider(id) {
                    check(
                        id.generation & 1 == 1
                            && s.ids
                                .shape
                                .generation_of(id.index)
                                .is_some_and(|g| g == 0 || id.generation <= g),
                    )?;
                }
            }
            let key = Key(pair, r.u32()?, FeatureId3d(r.u32()?));
            check(t.cache.last().is_none_or(|c| c.key <= key))?;
            let n = v3r(r)?;
            let lambda = r.finite_f32()?;
            let tangent = v3r(r)?;
            let angular = v3r(r)?;
            let last_h = r.finite_f32()?;
            check(last_h >= 0.)?;
            t.cache.push(Impulse {
                key,
                n,
                lambda,
                tangent,
                angular,
                last_h,
            });
        }
        for list in [&mut s.passage.links, &mut s.passage.requested_links] {
            for _ in 0..records(r, l.max_shapes.saturating_mul(l.max_bodies), 24)? {
                let platform = shape_id(r)?;
                let id = ArticulationId(r.u32()?, r.u32()?);
                let i = usize::try_from(r.u64()?).map_err(|_| BAD)?;
                check(
                    s.ids.shape.is_valid(platform.index, platform.generation)
                        && i < t.get(id)?.tree.link_count(),
                )?;
                let x = (platform, ArticulationLinkId(id, i));
                check(list.last().is_none_or(|y| *y < x))?;
                list.push(x);
            }
        }
        t.rebuild_links()?;
        s.trees = t;
        Ok(())
    }
}

#[cfg(test)]
mod flat_v1_tree_binary_tests {
    use super::*;

    fn single_revolute_tree(limits: Option<(f32, f32)>) -> ArticulationTree {
        let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
        let body = LinkBody::from_diagonal(1.0, Vec3::new(0.5, 0.0, 0.0), Vec3::splat(0.1));
        tree.add_link(
            0,
            Transform3::IDENTITY,
            body,
            Joint::Revolute {
                axis: Vec3::Z,
                limits,
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
        tree
    }

    fn single_fixed_child_tree() -> ArticulationTree {
        let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
        let body = LinkBody::from_diagonal(1.0, Vec3::new(0.5, 0.0, 0.0), Vec3::splat(0.1));
        tree.add_link(
            0,
            Transform3::IDENTITY,
            body,
            Joint::Fixed,
            JointState::default(),
        )
        .unwrap();
        tree
    }

    #[test]
    fn write_and_read_tree_flat_v1_roundtrip_and_defensive_validation() {
        let test_budget = || {
            BinaryBudget::new(foundation::binary::BinaryLimits {
                max_bodies: 64,
                ..foundation::binary::BinaryLimits::default()
            })
        };
        // Default tree round-trips cleanly with exact buffer consumption.
        let base_tree = single_revolute_tree(Some((-1.0, 1.0)));
        let mut base_bytes = Vec::new();
        write_tree(&mut BinaryWriter::new(&mut base_bytes), &base_tree).unwrap();
        let mut r = BinaryReader::new(&base_bytes);
        let mut b = test_budget();
        let decoded = read_tree(&mut r, &mut b).unwrap();
        assert_eq!(r.remaining(), 0);
        assert_eq!(decoded.gravity_compensation, 0.0);
        assert_eq!(decoded.soft_limits[1], ArticulationSoftLimit::HARD);
        assert_eq!(decoded.feedforward_tau[1], Vec3::ZERO);
        assert_eq!(decoded.soft_twist_branch[1], None);

        // Out-of-range gravity compensation (< 0 or > 1) must be rejected.
        for bad_gc in [-0.1_f32, 1.01_f32] {
            let mut bad = base_tree.clone();
            bad.gravity_compensation = bad_gc;
            let mut buf = Vec::new();
            write_tree(&mut BinaryWriter::new(&mut buf), &bad).unwrap();
            let mut b = test_budget();
            assert!(read_tree(&mut BinaryReader::new(&buf), &mut b).is_err());
        }

        // Invalid soft limit (stiffness == 0 with damping > 0) must be rejected.
        {
            let mut bad = base_tree.clone();
            bad.soft_limits[1] = ArticulationSoftLimit::new(0.0, 1.0);
            let mut buf = Vec::new();
            write_tree(&mut BinaryWriter::new(&mut buf), &bad).unwrap();
            let mut b = test_budget();
            assert!(read_tree(&mut BinaryReader::new(&buf), &mut b).is_err());
        }

        // Non-zero unused feedforward component on 1-DOF revolute joint must be rejected.
        {
            let mut bad = base_tree.clone();
            bad.feedforward_tau[1] = Vec3::new(1.0, 0.5, 0.0);
            let mut buf = Vec::new();
            write_tree(&mut BinaryWriter::new(&mut buf), &bad).unwrap();
            let mut b = test_budget();
            assert!(read_tree(&mut BinaryReader::new(&buf), &mut b).is_err());
        }

        // Soft limit or feedforward torque on a Fixed child joint must be rejected.
        {
            let mut bad_soft_fixed = single_fixed_child_tree();
            bad_soft_fixed.soft_limits[1] = ArticulationSoftLimit::new(10.0, 1.0);
            let mut buf = Vec::new();
            write_tree(&mut BinaryWriter::new(&mut buf), &bad_soft_fixed).unwrap();
            let mut b = test_budget();
            assert!(read_tree(&mut BinaryReader::new(&buf), &mut b).is_err());

            let mut bad_ff_fixed = single_fixed_child_tree();
            bad_ff_fixed.feedforward_tau[1] = Vec3::X;
            let mut buf2 = Vec::new();
            write_tree(&mut BinaryWriter::new(&mut buf2), &bad_ff_fixed).unwrap();
            let mut b2 = test_budget();
            assert!(read_tree(&mut BinaryReader::new(&buf2), &mut b2).is_err());
        }

        // Spurious soft_twist_branch on a non-spherical joint must be rejected.
        {
            let mut bad = base_tree;
            bad.set_joint_soft_limit(1, ArticulationSoftLimit::new(50.0, 2.0))
                .unwrap();
            bad.soft_twist_branch[1] = Some(0.0);
            let mut buf = Vec::new();
            write_tree(&mut BinaryWriter::new(&mut buf), &bad).unwrap();
            let mut b = test_budget();
            assert!(read_tree(&mut BinaryReader::new(&buf), &mut b).is_err());
        }
    }

    #[test]
    fn read_tree_rejects_locked_axis_violation_even_with_soft_limit() {
        let mut tree = single_revolute_tree(Some((0.0, 0.0)));
        tree.set_joint_soft_limit(1, ArticulationSoftLimit::new(100.0, 5.0))
            .unwrap();
        // Force an illegal locked-axis position directly in internal state and verify `read_tree` rejects it.
        tree.states[1].joint.position = 0.25;
        let mut buf = Vec::new();
        write_tree(&mut BinaryWriter::new(&mut buf), &tree).unwrap();
        let mut b = BinaryBudget::new(foundation::binary::BinaryLimits {
            max_bodies: 64,
            ..foundation::binary::BinaryLimits::default()
        });
        assert!(read_tree(&mut BinaryReader::new(&buf), &mut b).is_err());
    }

    #[test]
    fn articulation_collider_combine_rules_roundtrip_flat_without_sv04() {
        let mut world = World3d::new();
        let tree = single_revolute_tree(Some((-1.0, 1.0)));
        let aid = world.create_articulation(tree).unwrap();
        let link1 = world.articulation_link(aid, 1).unwrap();
        let mut desc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()));
        desc.friction_combine_rule = CoefficientCombineRule::Average;
        desc.restitution_combine_rule = CoefficientCombineRule::Multiply;
        world.attach_articulation_shape(link1, desc).unwrap();

        let mut bytes = Vec::new();
        world.encode_binary_state(&mut bytes).unwrap();
        assert!(!bytes.windows(4).any(|w| w == b"SV04"));

        let mut decoded = World3d::new();
        decoded.decode_binary_state(&bytes).unwrap();
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            decoded.state_digest(DigestMode::ExactInternal).unwrap()
        );
        let mut reencoded = Vec::new();
        decoded.encode_binary_state(&mut reencoded).unwrap();
        assert_eq!(bytes, reencoded);
    }

    #[test]
    fn read_tree_preserves_non_idempotent_unit_quaternion_and_rejects_unnormalized() {
        // IEEE-754 f32 quaternion whose `normalize()` shifts by 1-2 ULPs on a second pass.
        let q = Quat::from_xyzw(0.0, 0.0, -0.010424296, 0.99994564);
        assert_ne!(q.normalize(), q);
        let mut joint = ArticulationJoint::Spherical {
            swing_limit: Some(1.0),
            twist_limit: Some((-1.0, 1.0)),
            drive: None,
        };
        let mut stored = JointState {
            position: 0.0,
            orientation: q,
            velocity: Vec3::ZERO,
        };
        joint.validate_stored(&mut stored, false).unwrap();
        assert_eq!(stored.orientation, q);

        // Non-unit quaternions within `qr`'s 0.98..=1.02 gate must still be rejected.
        let mut bad = JointState {
            position: 0.0,
            orientation: Quat::from_xyzw(0.0, 0.0, 0.0, 0.995),
            velocity: Vec3::ZERO,
        };
        assert_eq!(
            joint.validate_stored(&mut bad, false),
            Err(PhysicsError::InvalidParameter)
        );
    }
}
