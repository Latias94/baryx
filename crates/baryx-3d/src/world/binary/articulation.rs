//! Restore the solved spatial state directly. Reapplying the public constructors
//! would normalize frames twice and round the ABA matrices.
use super::*;
use crate::articulation::{
    self as art, ArticulationJoint as Joint, Base, SpatialMat6, SpatialVec6,
};
use crate::world::binary::*;
use alloc::collections::BTreeSet;
use foundation::binary::{BinaryLimits, BinaryReader, BinaryWriter};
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
    w.u64(t.disabled_pairs.len() as u64)?;
    for &(a, b) in &t.disabled_pairs {
        w.u64(a as u64)?;
        w.u64(b as u64)?;
    }
    for (l, s) in t.links.iter().zip(&t.states) {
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
        let drive = l.joint.drive();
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
            l.wrench.linear,
            l.wrench.angular,
            s.v.linear,
            s.v.angular,
        ] {
            v3w(w, v)?;
        }
        tfw(w, s.world)?;
        w.finite_f32(s.joint.position)?;
        qw(w, s.joint.orientation)?;
        v3w(w, s.joint.velocity)?;
    }
    Ok(())
}
fn read_tree(r: &mut BinaryReader<'_>, remaining: &mut usize) -> Res<ArticulationTree> {
    let count = count(r, *remaining)?;
    check(count > 0 && count <= r.remaining() / 864)?;
    *remaining -= count;
    let mut t = ArticulationTree::new(Base::Fixed, Transform3::default())?;
    t.max_mass = r.finite_f64()?;
    t.min_mass_moment = r.finite_f64()?;
    check(t.max_mass >= 0. && t.min_mass_moment > 0.)?;
    t.self_collision = flag(r)?;
    let pair_count = records(r, count.saturating_mul(count), 16)?;
    let mut disabled_pairs = vec_reserve(pair_count)?;
    for _ in 0..pair_count {
        let a = usize::try_from(r.u64()?).map_err(|_| BAD)?;
        let b = usize::try_from(r.u64()?).map_err(|_| BAD)?;
        check(a < b && b < count && disabled_pairs.last().is_none_or(|&prev| prev < (a, b)))?;
        disabled_pairs.push((a, b));
    }
    t.disabled_pairs = disabled_pairs;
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
        let mut validated = joint;
        let mut initial = coords;
        validated.validate(&mut initial)?;
        check(validated == joint && initial == coords)?;
        let link = art::Link {
            parent,
            n,
            rest,
            joint,
            inertia,
            st,
            com,
            wrench,
            armature: dynamics.armature,
            damping: dynamics.damping,
            friction: dynamics.friction,
        };
        if i > 0 || n == 6 {
            inertia.inverse(6)?;
            art::link_min_inertia_at_com(&link)?;
        }
        let expected_x = if i == 0 {
            SpatialMat6::default()
        } else {
            let mut local = rest;
            match joint {
                Joint::Fixed => (),
                Joint::Revolute { axis, .. } => {
                    local.q = rotation(local.q * Quat::from_axis_angle(axis, coords.position))?;
                }
                Joint::Prismatic { axis, .. } => {
                    let p = local.transform_point(axis * coords.position);
                    if !p.is_finite() {
                        return Err(PhysicsError::NonFinite);
                    }
                    local.p = p.flush_subnormal();
                }
                Joint::Spherical { .. } => {
                    local.q = rotation(local.q * coords.orientation)?;
                }
            }
            SpatialMat6::x(local)
        };
        check(x.0 == expected_x.0)?;
        links.push(link);
        t.states.push(art::State {
            joint: coords,
            world,
            x,
            v,
        });
    }
    t.links = Arc::new(links);
    t.reset_binary_scratch();
    Ok(t)
}
impl<P: WorldPos3> Trees<P> {
    pub(in crate::world) fn persisted(&self) -> bool {
        self.ids.epoch() != 0 || !self.entries.is_empty()
    }
    pub(in crate::world) fn has_collider(&self, id: ShapeId) -> bool {
        self.shape_ids.is_valid(id.index, !id.generation)
    }
    pub(in crate::world) fn encode(&self, w: &mut BinaryWriter<'_>, pass: &hooks::Passage) -> Res {
        pool(w, &self.ids)?;
        pool(w, &self.shape_ids)?;
        w.u64(self.entries.len() as u64)?;
        for e in &self.entries {
            w.u32(e.id.0)?;
            w.u32(e.id.1)?;
            posw(w, e.origin)?;
            w.finite_f32(e.sleep_time)?;
            w.u8(e.sleeping as u8)?;
            write_tree(w, &e.tree)?;
            w.u64(e.shapes.len() as u64)?;
            for c in e.shapes.iter() {
                w.u64(c.id.raw())?;
                w.u64(c.link as u64)?;
                encode_desc(w, &c.desc)?;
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
        l: BinaryLimits,
        s: &mut State<P>,
    ) -> Res {
        let mut t = Self {
            ids: pool_read(r, l.max_bodies)?,
            shape_ids: pool_read(r, l.max_shapes)?,
            ..Self::default()
        };
        let n = records(r, l.max_bodies, 864)?;
        check(n == t.ids.live_count())?;
        let mut remaining = l.max_bodies;
        let mut seen = BTreeSet::new();
        for _ in 0..n {
            let id = ArticulationId(r.u32()?, r.u32()?);
            check(t.ids.is_valid(id.0, id.1) && t.entries.last().is_none_or(|x| x.id < id))?;
            let origin = posr(r)?;
            let sleep_time = r.finite_f32()?;
            check(sleep_time >= 0.)?;
            let sleeping = flag(r)?;
            let tree = read_tree(r, &mut remaining)?;
            let mut shapes = Vec::new();
            for _ in 0..records(r, l.max_shapes, 24)? {
                let id = shape_id(r)?;
                let link = usize::try_from(r.u64()?).map_err(|_| BAD)?;
                check(t.has_collider(id) && seen.insert(id) && link < tree.link_count())?;
                let desc = decode_desc(r, l)?;
                validate_shape(&mut desc.clone(), BodyType::Dynamic)?;
                check(!desc.is_sensor)?;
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
        s.trees = t;
        Ok(())
    }
}
