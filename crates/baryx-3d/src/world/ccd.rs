//! Swept bounds, time of impact, and ordered publication of continuous contacts.
use super::{
    query::{instance, relative_instance},
    solver::Scratch,
    *,
};

use ::core::cmp::Reverse;
use alloc::collections::BinaryHeap;

const CCD_BLOCK: usize = 64;
const LINEAR_TARGETS: usize = 16;

#[derive(Clone, Copy)]
pub(super) struct CcdImpact {
    pub source: BodyId,
    pub shapes: [ShapeId; 2],
    pub bodies: [BodyId; 2],
    pub hit: Option<(f32, f32)>,
}

#[derive(Default)]
pub(super) struct CcdScratch {
    moving: MovingShapes,
    states: Vec<BodyState3d>,
    hits: Vec<Res<Option<SweepHit>>>,
    order: BinaryHeap<Reverse<SweepOrder>>,
    clamped: Vec<bool>,
    passed: Vec<(ShapeId, ShapeId)>,
}

#[derive(Default)]
struct MovingShapes {
    kinematics: Option<Aabb3>,
    leaves: Vec<Bvh4Leaf3d>,
    targets: Vec<(u32, f32)>,
    tree: Bvh4Tree3d,
    build: Bvh4BuildScratch3d,
    by_shape: Vec<usize>,
    reuse: Option<SweepInflation>,
}

#[derive(Default)]
struct SweepInflation {
    negative: Vec3,
    positive: Vec3,
}
impl SweepInflation {
    fn include(&mut self, start: Aabb3, swept: Aabb3) {
        self.negative = self.negative.max(start.min - swept.min);
        self.positive = self.positive.max(swept.max - start.max);
    }
    fn fits_tree(&self, tree: &Bvh4Tree3d) -> bool {
        let bounds = tree.root_bounds();
        let span = self.negative + self.positive;
        let limit = (bounds.max - bounds.min) * 0.25;
        // Keep the committed tree when motion preserves separation along
        // most axes. Wide motion in several axes warrants a swept rebuild.
        usize::from(span.x > limit.x)
            + usize::from(span.y > limit.y)
            + usize::from(span.z > limit.z)
            <= 1
    }
    fn search_area(&self, area: Aabb3) -> Aabb3 {
        let up = |v: Vec3| Vec3::new(v.x.next_up(), v.y.next_up(), v.z.next_up());
        Aabb3::new(
            -up(up(self.positive) - area.min),
            up(area.max + up(self.negative)),
        )
    }
}

struct SweptShape {
    bounds: Aabb3,
    travel: f32,
}

fn sphere_at_pivot(shape: &Shape3d, arm: Vec3) -> bool {
    arm == Vec3::ZERO && matches!(shape.baked(), Shape3d::Sphere(s) if s.center == Vec3::ZERO)
}

// Each solver increment takes the short rotation arc. The rotated shape at
// both endpoints bounds the chord of every point. For a point at radius r,
// the sagitta is at most r * sin(half_angle)^2 for angles up to pi.
fn swept_shape(
    shape: &Shape3d,
    start: Quat,
    arm: Vec3,
    base: Aabb3,
    path: &[(Vec3, Quat)],
) -> SweptShape {
    let mut out = SweptShape {
        bounds: base,
        travel: 0.,
    };
    let (mut p, mut q, mut previous) = (Vec3::ZERO, Quat::IDENTITY, base);
    let mut local = base;
    let sphere_at_pivot = sphere_at_pivot(shape, arm);
    let mut radius = None;
    for &(next, rotation) in path {
        let mut pad = 0.;
        if !sphere_at_pivot && rotation != q {
            let r = *radius
                .get_or_insert_with(|| (base.min + arm).abs().max((base.max + arm).abs()).length());
            let turn = rotation * q.conjugate();
            let sin2 = Vec3::new(turn.x, turn.y, turn.z).length_squared();
            let offset = rotation.rotate(arm) - arm;
            local = shape.compute_aabb(Transform3 {
                p: offset,
                q: rotation * start,
            });
            pad = r * (sin2 + 8. * f32::EPSILON);
            out.travel += 2. * r * sqrt_f32(sin2) + pad;
        }
        let endpoint = Aabb3::new(local.min + next, local.max + next);
        let span = previous.union(endpoint);
        let pad = Vec3::splat(pad);
        out.bounds = out.bounds.union(Aabb3::new(span.min - pad, span.max + pad));
        out.travel += (next - p).length();
        (p, q, previous) = (next, rotation, endpoint);
    }
    out
}

impl MovingShapes {
    fn clear(&mut self) {
        self.leaves.clear();
        self.targets.clear();
        self.kinematics = None;
        self.reuse = None;
    }

    fn prepare<P: WorldPos3>(
        &mut self,
        s: &State<P>,
        solver: &Scratch<P>,
        ordered: bool,
        committed: Option<&Bvh4Tree3d>,
    ) -> Res {
        let awake = &s.sets.awake_set;
        let committed =
            committed.filter(|tree| solver.tracks.bullets && tree.leaf_count() > LINEAR_TARGETS);
        let mut inflation = SweepInflation::default();
        for (i, b) in awake.sims.iter().enumerate() {
            let kinematic = s.slot(b.id)?.body_type() == BodyType::Kinematic;
            if (!kinematic && !solver.tracks.bullets) || awake.states[i].flags != 0 {
                continue;
            }
            let path = solver.path(i);
            let mut cursor = b.head;
            while let Some(id) = cursor {
                let sh = s.shape(id)?;
                cursor = sh.next;
                let d = sh.data();
                if d.is_sensor {
                    continue;
                }
                let origin = instance(b, d);
                let q = b.rotation * d.local_transform.q;
                let arm = b.rotation.rotate(d.local_transform.p - b.center);
                let base = d.shape.compute_aabb(Transform3 { p: Vec3::ZERO, q });
                let swept = swept_shape(&d.shape, q, arm, base, path);
                let bounds = Aabb3::from_f64_offset(swept.bounds, origin);
                if !bounds.min.is_finite() || !bounds.max.is_finite() {
                    continue;
                }
                if kinematic {
                    self.kinematics = Some(self.kinematics.map_or(bounds, |a| a.union(bounds)));
                }
                if committed.is_some() {
                    inflation.include(s.bounds(sh), bounds);
                }
                self.leaves.push(Bvh4Leaf3d {
                    bounds,
                    leaf_id: self.targets.len() as u32,
                    tie_key: id.raw(),
                    filter: d.filter,
                });
                self.targets.push((id.index, swept.travel));
            }
        }
        if !ordered && self.leaves.len() > LINEAR_TARGETS {
            if committed.is_some_and(|tree| inflation.fits_tree(tree)) {
                self.by_shape.clear();
                self.by_shape.resize(s.shapes.len(), usize::MAX);
                for (i, &(shape, _)) in self.targets.iter().enumerate() {
                    self.by_shape[shape as usize] = i;
                }
                self.reuse = Some(inflation);
            } else {
                self.tree
                    .try_rebuild_sah_with_scratch(&self.leaves, &mut self.build)?;
            }
        }
        Ok(())
    }

    fn visit(
        &self,
        awake: &Bvh4Tree3d,
        area: Aabb3,
        filter: CollisionFilter,
        mode: SimdMode,
        ordered: bool,
        mut visit: impl FnMut(u32, f32),
    ) {
        let expanded = self.reuse.as_ref().map(|r| r.search_area(area));
        if let Some(query) = expanded.filter(|a| a.min.is_finite() && a.max.is_finite()) {
            awake.query_aabb_with(query, filter, mode, |shape| {
                let i = self.by_shape[shape as usize];
                if let Some(leaf) = self.leaves.get(i)
                    && leaf.bounds.intersects(area)
                {
                    visit(shape, self.targets[i].1);
                }
            });
        } else if expanded.is_none() && !ordered && self.leaves.len() > LINEAR_TARGETS {
            self.tree.query_aabb_with(area, filter, mode, |i| {
                let (shape, travel) = self.targets[i as usize];
                visit(shape, travel);
            });
        } else {
            for (leaf, &(shape, travel)) in self.leaves.iter().zip(&self.targets) {
                if leaf.bounds.intersects(area) && leaf.filter.matches(filter) {
                    visit(shape, travel);
                }
            }
        }
    }
}

struct SerialEffects<'a> {
    hooks: Option<(&'a dyn PhysicsHooks3d, &'a mut hooks::HookCache)>,
    passed: &'a mut Vec<(ShapeId, ShapeId)>,
}

struct SweepScene<'a, P> {
    s: &'a State<P>,
    solver: &'a Scratch<P>,
    inactive: &'a Bvh4Tree3d,
    awake: &'a Bvh4Tree3d,
    moving: &'a MovingShapes,
    suppressed: &'a [(BodyId, BodyId)],
    filter: &'a dyn PureParallelContactFilter,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct SweepOrder {
    // Nonnegative finite fractions have the same order as their bit patterns.
    time: u32,
    key: (ShapeId, ShapeId, u32),
    source: usize,
    secondary: bool,
}

#[derive(Clone, Copy)]
struct SweepHit {
    time: f32,
    capped: bool,
    target_motion: (Vec3, Quat),
    target_lever: Vec3,
    carry: Vec3,
    key: (ShapeId, ShapeId, u32),
    motion: (Vec3, Quat),
    lever: Vec3,
    normal: Vec3,
    bounce: f32,
}

fn min_component(v: Vec3) -> f32 {
    min_f32(v.x, min_f32(v.y, v.z))
}

fn width(shape: &Shape3d) -> f32 {
    match shape.baked() {
        Shape3d::Box(b) => 2. * min_component(b.half_extents),
        Shape3d::Sphere(s) => 2. * s.radius,
        Shape3d::Capsule(c) => 2. * c.radius,
        Shape3d::Cylinder(c) => 2. * min_f32(c.radius, c.half_height),
        _ => 0.,
    }
}

impl<P: WorldPos3> SweepScene<'_, P> {
    fn search(
        &self,
        b: &BodySim3d<P>,
        v: &BodyState3d,
        slot: BodySlot,
        mut effects: Option<&mut SerialEffects<'_>>,
        push: Option<&SweepHit>,
    ) -> Res<Option<SweepHit>> {
        let d = push.map_or(v.delta_pos, |h| h.motion.0 + h.carry);
        let bullet = push.is_some() || slot.flags() & body_flags::IS_BULLET != 0;
        let path = if push.is_some() {
            &[][..]
        } else {
            self.solver.path(slot.local_index as usize)
        };
        let pusher = push
            .map(|h| self.s.shape(h.key.1).map(|s| s.owner))
            .transpose()?;
        let ordered = effects.is_some();
        if !bullet && d == Vec3::ZERO && self.moving.kinematics.is_none() {
            return Ok(None);
        }
        let mut next = b.head;
        let mut fraction = 1.;
        let mut best = None;
        let mut error = None;
        while let Some(id) = next {
            let a = self.s.shape(id)?;
            next = a.next;
            let da = a.data();
            if da.is_sensor || da.shape.is_concave() {
                continue;
            }
            let origin = instance(b, da);
            let ta = Transform3 {
                p: Vec3::ZERO,
                q: b.rotation * da.local_transform.q,
            };
            let bounds = da.shape.compute_aabb(ta);
            let w = min_component(bounds.max - bounds.min);
            let sweep_static = bullet || d.length_squared() >= w * w * 0.0625;
            if !sweep_static && self.moving.kinematics.is_none() {
                continue;
            }
            let arm = b.rotation.rotate(da.local_transform.p - b.center);
            let end = [
                push.map_or((d, v.delta_rot), |h| h.motion),
                (d, push.map_or(v.delta_rot, |h| h.motion.1)),
            ];
            let swept = swept_shape(
                &da.shape,
                ta.q,
                arm,
                bounds,
                if push.is_some() {
                    &end
                } else if path.is_empty() {
                    &end[1..]
                } else {
                    path
                },
            );
            let area = Aabb3::from_f64_offset(swept.bounds, origin);
            let mode = self.s.config.simd_mode;
            let mut test = |i, travel: Option<f32>| {
                let sh = self.s.by_index(i);
                if sh.owner == b.id || Some(sh.owner) == pusher {
                    return;
                }
                let Ok(s) = self.s.slot(sh.owner) else { return };
                let dc = sh.data();
                if (!bullet && s.body_type() == BodyType::Dynamic)
                    || dc.is_sensor
                    || !da.filter.matches(dc.filter)
                    || self.s.ignored.contains(b.id, sh.owner)
                    || self
                        .suppressed
                        .binary_search(&sorted(b.id, sh.owner))
                        .is_ok()
                {
                    return;
                }
                let tb = relative_instance(self.s.sim(s), dc, origin);
                if let Some(travel) = travel {
                    // Moving through a face takes the sum of both widths.
                    // Keep CCD for relative travel that consumes a significant
                    // part of that distance, or for geometry of unknown width.
                    let wa = width(&da.shape);
                    let wb = width(&dc.shape);
                    if !bullet
                        && !ordered
                        && wa > 0.
                        && wb > 0.
                        && swept.travel + travel < 0.5 * (wa + wb)
                    {
                        return;
                    }
                    // A continuing dynamic contact already has a discrete row.
                    // Bound all motion (including spin) by both actual thicknesses
                    // before allowing the pair to keep moving together.
                    if s.body_type() == BodyType::Dynamic
                        && push.is_none()
                        && swept.travel + travel < 0.25 * min_f32(wa, wb)
                        && geom::collide_shape_3d(&da.shape, ta, &dc.shape, tb, 1e-5, mode)
                            .point_count
                            > 0
                    {
                        return;
                    }
                    // A diagonal wall has a wide world AABB. Reject shapes
                    // outside its start frame even after expanding by its travel.
                    if let Shape3d::Box(cube) = dc.shape.baked() {
                        let delta = swept.bounds.center() - tb.p;
                        let e = (swept.bounds.max - swept.bounds.min).length() * 0.5;
                        let pad =
                            e + travel + 8. * f32::EPSILON * (delta.abs().dot(Vec3::splat(1.)) + e);
                        let p = tb.q.inv_rotate(delta).abs();
                        let limit = cube.half_extents + Vec3::splat(pad);
                        if p.x > limit.x || p.y > limit.y || p.z > limit.z {
                            return;
                        }
                    }
                }
                let (a, c) = if a.id < sh.id { (a, sh) } else { (sh, a) };
                if !self.filter.should_collide(
                    a.id,
                    a.owner,
                    a.data().user_data,
                    c.id,
                    c.owner,
                    c.data().user_data,
                ) {
                    return;
                }
                if let Some(effects) = &mut effects {
                    if self.s.passage.ignores(sh.id, b.id) {
                        return;
                    }
                    if self
                        .s
                        .passage
                        .behind(sh.id, tb, hooks::center(&da.shape, ta))
                    {
                        effects.passed.push((sh.id, id));
                        return;
                    }
                }
                let target = self.s.state(s);
                if target.flags != 0 {
                    return;
                }
                let target_path = if s.set_index == SET_AWAKE {
                    self.solver.path(s.local_index as usize)
                } else {
                    &[]
                };
                let target_arm = self
                    .s
                    .sim(s)
                    .rotation
                    .rotate(dc.local_transform.p - self.s.sim(s).center);
                // Merge both substep grids without folding full-turn rotations.
                let mut t0 = push.map_or(0., |h| h.time);
                let mut prev = push.map_or((Vec3::ZERO, Quat::IDENTITY), |h| h.motion);
                let mut i = 1;
                let mut j = 1;
                let mut other_prev = (Vec3::ZERO, Quat::IDENTITY);
                if push.is_some() && t0 < 1. {
                    while j < target_path.len() && j as f32 / target_path.len() as f32 <= t0 {
                        j += 1;
                    }
                    other_prev = sample_path(target_path, j, t0, target.delta_pos);
                }
                while t0 < 1. && t0 <= fraction {
                    let a_end = i as f32 / path.len().max(1) as f32;
                    let b_end = j as f32 / target_path.len().max(1) as f32;
                    let t1 = min_f32(a_end, b_end);
                    let (p, q) = prev;
                    let (tp, tq) = other_prev;
                    prev = if let Some(h) = push {
                        (
                            h.motion.0 + h.carry * ((t1 - h.time) / (1. - h.time)),
                            h.motion.1,
                        )
                    } else {
                        sample_path(path, i, t1, d)
                    };
                    other_prev = sample_path(target_path, j, t1, target.delta_pos);
                    if t1 == a_end {
                        i += 1;
                    }
                    if t1 == b_end {
                        j += 1;
                    }
                    let (end, rot) = prev;
                    let (te, tr) = other_prev;
                    let delta_angle = |a: Quat, b: Quat| {
                        if a == b {
                            Vec3::ZERO
                        } else {
                            crate::joint::angular_error(Quat::IDENTITY, b * a.conjugate())
                        }
                    };
                    let target_rotation = delta_angle(tq, tr);
                    let rotation = delta_angle(q, rot);
                    // A centered sphere's spin changes its pose but not its support.
                    let sweep_spin = |shape: &Shape3d, arm: Vec3, spin: Vec3| {
                        if sphere_at_pivot(shape, arm) {
                            Vec3::ZERO
                        } else {
                            spin
                        }
                    };
                    let target_spin = sweep_spin(&dc.shape, target_arm, target_rotation);
                    let angular = sweep_spin(&da.shape, arm, rotation);
                    let arm0 = q.rotate(arm);
                    let start = Transform3 {
                        p: p + arm0 - arm,
                        q: q * ta.q,
                    };
                    let relative = end - p - (te - tp);
                    let target_arm0 = tq.rotate(target_arm);
                    let other = Transform3 {
                        p: tb.p + tp + (target_arm0 - target_arm),
                        q: tq * tb.q,
                    };
                    let bound = min_f32(1., ((fraction - t0) / (t1 - t0)).next_up());
                    let mut accept = |hit: SweepContact| {
                        let r = arm + hit.witness_query - p - relative * hit.fraction;
                        let target_lever = hit.witness_target - other.p + target_arm0;
                        let approach = hit
                            .normal
                            .dot(relative + angular.cross(r) - target_spin.cross(target_lever));
                        if approach > 0. || (approach == 0. && !hit.capped) {
                            return;
                        }
                        let time = t0 + (t1 - t0) * hit.fraction;
                        let hit_rel =
                            (p + (end - p) * hit.fraction) - (tp + (te - tp) * hit.fraction);
                        let tick_linear_intrusion = -hit.normal.dot(d - target.delta_pos - hit_rel);
                        let limit = 0.25 * geom::MIN_SHAPE_THICKNESS_3D;
                        let slop = self.s.config.linear_slop;
                        // A flush start alone cannot establish that the tick is safe.
                        let resting = min_f32(0.5 * slop, limit);
                        if time <= 0.
                            && !hit.capped
                            && tick_linear_intrusion <= resting
                            && -approach <= resting
                        {
                            return;
                        }
                        let slop_tol = min_f32(0.2 * slop, limit);
                        if angular == Vec3::ZERO
                            && target_spin == Vec3::ZERO
                            && !hit.capped
                            && -approach <= slop_tol
                            && tick_linear_intrusion <= slop_tol
                        {
                            return;
                        }
                        let restitution = if let Some((h, cache)) =
                            effects.as_mut().and_then(|e| e.hooks.as_mut())
                        {
                            let contact = SolverContact3d::new(
                                a,
                                c,
                                if a.id == id { -hit.normal } else { hit.normal },
                                hit.separation,
                            );
                            let contact = match cache.apply(
                                *h,
                                contact,
                                // An aggregate discrete mesh patch and triangle zero
                                // need distinct decisions when only one is disabled.
                                if dc.shape.is_concave() {
                                    8 + hit.subshape as usize
                                } else {
                                    0
                                },
                                self.s.passage.get(contact.shapes),
                            ) {
                                Ok(edit) => edit,
                                Err(e) => {
                                    error = Some(e);
                                    return;
                                }
                            };
                            if !contact.enabled {
                                return;
                            }
                            contact.restitution
                        } else {
                            max_f32(da.restitution, dc.restitution)
                        };
                        let key = (id, sh.id, hit.subshape);
                        if time < fraction
                            || (time == fraction
                                && best.as_ref().is_none_or(|old: &SweepHit| key < old.key))
                        {
                            fraction = time;
                            let at_hit = |q: Quat, angular: Vec3| {
                                if angular.length_squared() > 1e-16 {
                                    (Quat::from_axis_angle(
                                        angular.normalize_or_zero(),
                                        angular.length() * hit.fraction,
                                    ) * q)
                                        .normalize()
                                } else {
                                    q
                                }
                            };
                            let remaining = if !hit.capped && s.body_type() == BodyType::Kinematic {
                                target.delta_pos - tp - (te - tp) * hit.fraction
                            } else {
                                Vec3::ZERO
                            };
                            let carry = hit.normal * max_f32(0., hit.normal.dot(remaining));
                            best = Some(SweepHit {
                                key,
                                time,
                                capped: hit.capped,
                                carry,
                                motion: (
                                    p + (end - p) * hit.fraction,
                                    if bullet {
                                        at_hit(q, rotation)
                                    } else {
                                        v.delta_rot
                                    },
                                ),
                                target_motion: (
                                    tp + (te - tp) * hit.fraction,
                                    at_hit(tq, target_rotation),
                                ),
                                target_lever,
                                lever: r,
                                bounce: restitution,
                                normal: -hit.normal,
                            });
                        }
                    };
                    let face = if !ordered && angular == Vec3::ZERO && target_spin == Vec3::ZERO {
                        sphere_box_face(&da.shape, start, relative, &dc.shape, other, bound)
                    } else {
                        None
                    };
                    if let Some(face) = face {
                        if let Some(hit) = face {
                            accept(hit);
                        }
                    } else {
                        geom::visit_pivot_hits_3d(
                            &da.shape,
                            start,
                            relative,
                            angular,
                            arm0,
                            &dc.shape,
                            other,
                            target_spin,
                            target_arm0,
                            bound,
                            mode,
                            |hit| {
                                if matches!(
                                    hit.status,
                                    ShapeCastStatus::Hit | ShapeCastStatus::IterationCap
                                ) || (hit.status == ShapeCastStatus::InitialOverlap
                                    // A mathematically flush start can round just inside.
                                    // Existing penetrations belong to the discrete solver.
                                    && hit.separation >= -8. * f32::EPSILON
                                    && (t0 == 0. || push.is_some()))
                                {
                                    accept(SweepContact {
                                        capped: hit.status == ShapeCastStatus::IterationCap,
                                        fraction: hit.fraction,
                                        normal: hit.contact_normal,
                                        witness_query: hit.witness_query,
                                        witness_target: hit.witness_target,
                                        separation: hit.separation,
                                        subshape: hit.subshape,
                                    });
                                }
                            },
                        );
                    }
                    t0 = t1;
                }
            };
            if sweep_static {
                self.inactive
                    .query_aabb_with(area, da.filter, mode, |i| test(i, None));
            }
            if bullet || self.moving.kinematics.is_some_and(|a| a.intersects(area)) {
                self.moving
                    .visit(self.awake, area, da.filter, mode, ordered, |i, travel| {
                        if i != id.index {
                            test(i, Some(travel));
                        }
                    });
            }
            if sweep_static {
                self.s
                    .chunks
                    .visit(area, da.filter, mode, |i| test(i, None));
            }
        }
        error.map_or(Ok(best), Err)
    }
}

struct SweepContact {
    capped: bool,
    fraction: f32,
    normal: Vec3,
    witness_query: Vec3,
    witness_target: Vec3,
    separation: f32,
    subshape: u32,
}

// A sphere moving perpendicular to a box face with its centre strictly
// inside that face's transverse footprint can only hit the face. Leave
// grazing, rounded-edge and initial-touch cases to the general cast.
fn sphere_box_face(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
) -> Option<Option<SweepContact>> {
    let (Shape3d::Sphere(s), Shape3d::Box(b)) = (a.baked(), b.baked()) else {
        return None;
    };
    if s.center != Vec3::ZERO || tb.q != Quat::IDENTITY {
        return None;
    }
    let h = b.half_extents;
    let p = ta.p - tb.p;
    let (axis, speed, half) =
        if d.x != 0. && d.y == 0. && d.z == 0. && p.y.abs() < h.y && p.z.abs() < h.z {
            (Vec3::X, d.x, h.x)
        } else if d.y != 0. && d.x == 0. && d.z == 0. && p.x.abs() < h.x && p.z.abs() < h.z {
            (Vec3::Y, d.y, h.y)
        } else if d.z != 0. && d.x == 0. && d.y == 0. && p.x.abs() < h.x && p.y.abs() < h.y {
            (Vec3::Z, d.z, h.z)
        } else {
            return None;
        };
    let sign = if speed > 0. { -1. } else { 1. };
    let n = axis * sign;
    let gap = sign as f64 * (ta.p.dot(axis) as f64 - tb.p.dot(axis) as f64)
        - (half as f64 + s.radius as f64);
    if gap <= 8. * f32::EPSILON as f64 || !gap.is_finite() || !speed.is_finite() {
        return None;
    }
    let time = gap / speed.abs() as f64;
    if time > limit as f64 {
        return Some(None);
    }
    let fraction = narrow_down_f32(time);
    let witness = ta.p + d * fraction - n * s.radius;
    Some(Some(SweepContact {
        capped: false,
        fraction,
        normal: n,
        witness_query: witness,
        witness_target: witness + n * (n.dot(tb.p - witness) + half),
        separation: 0.,
        subshape: 0,
    }))
}

impl SweepHit {
    fn order(self, source: usize, secondary: bool) -> Reverse<SweepOrder> {
        Reverse(SweepOrder {
            time: self.time.to_bits(),
            key: self.key,
            source,
            secondary,
        })
    }

    fn resolve<P: WorldPos3>(
        self,
        s: &State<P>,
        b: &BodySim3d<P>,
        v: &mut BodyState3d,
        mut other: Option<&mut BodyState3d>,
    ) -> Res<Option<CcdImpact>> {
        let (moving, target, _) = self.key;
        let (a, bsh) = (s.shape(moving)?, s.shape(target)?);
        let slot = s.slot(b.id)?;
        let target_slot = s.slot(bsh.owner)?;
        // The path proves contact even if acceleration has since reversed the speed.
        (v.delta_pos, v.delta_rot) = self.motion;
        if let Some(t) = other.as_deref_mut() {
            (t.delta_pos, t.delta_rot) = self.target_motion;
        }
        // An unresolved cast certifies only the last safe pose. It supplies
        // neither a confirmed impact for events nor a restitution impulse.
        if self.capped {
            return Ok(None);
        }
        let t = other
            .as_deref()
            .copied()
            .unwrap_or_else(|| s.state(target_slot));
        let n = self.normal;
        let speed = n.dot(
            v.lin_vel + v.ang_vel.cross(self.lever)
                - (t.lin_vel + t.ang_vel.cross(self.target_lever)),
        );
        if speed <= 0. {
            return Ok(None);
        }
        let response = |b: &BodySim3d<P>, slot: BodySlot, rotation: Quat, lever: Vec3| {
            let rigid = BodySim3d {
                rotation: rotation * b.rotation,
                ..*b
            }
            .rigid(slot.locked_axes().0);
            let linear = product(rigid.inv_mass, n);
            let torque = lever.cross(n);
            let angular = rigid.inv_i.mul_vec3(torque);
            (linear, angular, n.dot(linear) + torque.dot(angular))
        };
        let (linear, angular, ma) = response(b, slot, self.motion.1, self.lever);
        let (target_linear, target_angular, mb) = if other.is_some() {
            response(
                s.sim(target_slot),
                target_slot,
                self.target_motion.1,
                self.target_lever,
            )
        } else {
            (Vec3::ZERO, Vec3::ZERO, 0.)
        };
        let mass = ma + mb;
        if !speed.is_finite() || !mass.is_finite() {
            v.flags = 1;
            return Ok(None);
        }
        if mass <= 0. {
            return Ok(None);
        }
        let threshold = s.config.restitution_threshold;
        let e = if speed > threshold { self.bounce } else { 0. };
        let impulse = (1.0 + e) * speed / mass;
        let velocity = v.lin_vel - linear * impulse;
        let spin = v.ang_vel - angular * impulse;
        let target_velocity = t.lin_vel + target_linear * impulse;
        let target_spin = t.ang_vel + target_angular * impulse;
        if !impulse.is_finite()
            || !velocity.is_finite()
            || !spin.is_finite()
            || !target_velocity.is_finite()
            || !target_spin.is_finite()
        {
            v.flags = 1;
            return Ok(None);
        }
        v.ang_vel = spin;
        v.lin_vel = velocity;
        if let Some(t) = other {
            t.lin_vel = target_velocity;
            t.ang_vel = target_spin;
        }
        let hit = (a.data().enable_hit_events || bsh.data().enable_hit_events) && speed > threshold;
        let (shapes, bodies) = if moving < target {
            ([moving, target], [b.id, bsh.owner])
        } else {
            ([target, moving], [bsh.owner, b.id])
        };
        Ok(Some(CcdImpact {
            source: b.id,
            shapes,
            bodies,
            hit: hit.then_some((speed, impulse)),
        }))
    }
}

impl<P: WorldPos3> World3dCore<P> {
    pub(super) fn stage_sweeps(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        scheduler: &dyn TaskScheduler,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res<bool> {
        self.broad.ccd.moving.clear();
        if !self.solver.tracks.kinematic && !self.solver.tracks.bullets {
            return Ok(false);
        }
        // Host edits and passage latches are observed in their original order.
        let ordered = hooks.is_some() || !self.s.passage.surfaces.is_empty();
        self.broad.ccd.moving.prepare(
            &self.s,
            &self.solver,
            ordered,
            (!self.dirty && !ordered).then(|| self.awake.committed()),
        )?;
        let len = self.s.sets.awake_set.sims.len();
        self.broad.ccd.states.resize(len, BodyState3d::default());
        self.broad.ccd.hits.resize(len, Ok(None));
        if ordered {
            for i in 0..len {
                let b = self.s.sets.awake_set.sims[i];
                let v = self.s.sets.awake_set.states[i];
                self.broad.ccd.states[i] = v;
                self.broad.ccd.hits[i] =
                    if v.flags == 0 && self.s.slot(b.id)?.body_type() == BodyType::Dynamic {
                        self.search_ordered(&b, &v, filter, hooks, None)
                    } else {
                        Ok(None)
                    };
                self.broad.ccd.hits[i]?;
            }
        } else {
            let b = &mut self.broad;
            let scene = SweepScene {
                s: &self.s,
                solver: &self.solver,
                inactive: self.inactive.committed(),
                awake: self.awake.committed(),
                moving: &b.ccd.moving,
                suppressed: &b.suppressed,
                filter,
            };
            let awake = &self.s.sets.awake_set;
            for_each_dense_pair(
                &mut b.ccd.states,
                &mut b.ccd.hits,
                CCD_BLOCK,
                TaskKind::ContinuousCcd,
                scheduler,
                |start, states, hits| {
                    for (i, (v, hit)) in states.iter_mut().zip(hits).enumerate() {
                        let b = &awake.sims[start + i];
                        *v = awake.states[start + i];
                        *hit = (|| {
                            let slot = scene.s.slot(b.id)?;
                            if v.flags == 0 && slot.body_type() == BodyType::Dynamic {
                                return scene.search(b, v, slot, None, None);
                            }
                            Ok(None)
                        })();
                    }
                },
            )?;
        }
        // Search the same immutable trajectories on every worker. Publish in TOI
        // order so a second bullet cannot move an already stopped target forward.
        let scratch = &mut self.broad.ccd;
        scratch.order.clear();
        scratch.clamped.clear();
        scratch.clamped.resize(len, false);
        for (i, result) in scratch.hits.iter().enumerate() {
            if let Some(hit) = (*result)? {
                scratch.order.push(hit.order(i, false));
            }
        }
        while let Some(Reverse(entry)) = self.broad.ccd.order.pop() {
            let i = entry.source;
            if self.broad.ccd.clamped[i] && !entry.secondary {
                continue;
            }
            let hit = self.broad.ccd.hits[i]?.ok_or(BAD)?;
            let b = self.s.sets.awake_set.sims[i];
            let mut v = self.broad.ccd.states[i];
            // A prescribed pusher may continue past another obstacle. Sweep only
            // its remaining normal displacement, starting at the contact pose.
            let blocker = if !entry.secondary && hit.carry != Vec3::ZERO && hit.time < 1. {
                self.search_ordered(&b, &v, filter, hooks, Some(&hit))?
            } else {
                None
            };
            self.commit_hit(hit, &b, &mut v)?;
            if let Some(stop) = blocker {
                self.broad.ccd.hits[i] = Ok(Some(stop));
                self.broad.ccd.order.push(stop.order(i, true));
            } else if !entry.secondary {
                v.delta_pos += hit.carry;
            }
            self.broad.ccd.states[i] = v;
            self.broad.ccd.clamped[i] = true;
        }
        ::core::mem::swap(
            &mut self.broad.ccd.states,
            &mut self.s.sets.awake_set.states,
        );
        Ok(true)
    }

    fn commit_hit(&mut self, hit: SweepHit, b: &BodySim3d<P>, v: &mut BodyState3d) -> Res {
        let target = self.s.shape(hit.key.1)?.owner;
        let mut slot = self.s.slot(target)?;
        let other = if slot.body_type() == BodyType::Dynamic {
            if slot.set_index >= FIRST_SLEEPING_SET {
                self.wake_body(target)?;
                slot = self.s.slot(target)?;
                let n = self.s.sets.awake_set.sims.len();
                self.broad.ccd.states.resize(n, BodyState3d::default());
                self.broad.ccd.clamped.resize(n, false);
            }
            let j = slot.local_index as usize;
            if self.broad.ccd.clamped[j] {
                (v.delta_pos, v.delta_rot) = hit.motion;
                return Ok(());
            }
            self.broad.ccd.clamped[j] = true;
            Some(&mut self.broad.ccd.states[j])
        } else {
            None
        };
        if let Some(impact) = hit.resolve(&self.s, b, v, other)? {
            self.s.contacts.impact(
                &mut self.broad.contact_index,
                self.s.slots.len(),
                impact,
                &mut self.events,
            );
        }
        Ok(())
    }

    pub(super) fn sweep(
        &mut self,
        b: &BodySim3d<P>,
        v: &mut BodyState3d,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        // With no tracked bullets or kinematics only static hits are possible.
        if let Some(hit) = self.search_ordered(b, v, filter, hooks, None)? {
            self.commit_hit(hit, b, v)?;
        }
        Ok(())
    }

    fn search_ordered(
        &mut self,
        b: &BodySim3d<P>,
        v: &BodyState3d,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
        push: Option<&SweepHit>,
    ) -> Res<Option<SweepHit>> {
        let slot = self.s.slot(b.id)?;
        let passed = &mut self.broad.ccd.passed;
        passed.clear();
        let mut effects = SerialEffects {
            hooks: hooks.map(|h| (h, &mut self.broad.hook_cache)),
            passed,
        };
        let scene = SweepScene {
            s: &self.s,
            solver: &self.solver,
            inactive: self.inactive.committed(),
            awake: self.awake.committed(),
            moving: &self.broad.ccd.moving,
            suppressed: &self.broad.suppressed,
            filter,
        };
        let ordered = hooks.is_some() || !self.s.passage.surfaces.is_empty();
        let hit = scene.search(b, v, slot, ordered.then_some(&mut effects), push)?;
        let truncated = hit.as_ref().map_or((v.delta_pos, v.delta_rot), |h| {
            (h.motion.0 + h.carry, h.motion.1)
        });
        for &(platform, child) in &*passed {
            let instance = self.s.shape(child)?.data();
            let surface = self.s.shape(platform)?;
            let slot = self.s.slot(surface.owner)?;
            let target = self.s.sim(slot);
            let motion = self.s.state(slot);
            let transform = |sim: &BodySim3d<P>, desc: &ShapeDesc3d, p: Vec3, q: Quat| {
                let rotation = q * sim.rotation;
                Transform3 {
                    p: sim.com().sub_to_f32(b.com())
                        + p
                        + rotation.rotate(desc.local_transform.p - sim.center),
                    q: rotation * desc.local_transform.q,
                }
            };
            if geom::overlap_shape_3d(
                &instance.shape,
                transform(b, instance, truncated.0, truncated.1),
                &surface.data().shape,
                transform(target, surface.data(), motion.delta_pos, motion.delta_rot),
                self.s.config.simd_mode,
            ) {
                self.s.passage.latch(platform, b.id, child);
            }
        }
        Ok(hit)
    }
}

// Interpolate only within a single bounded solver increment.
fn sample_path(path: &[(Vec3, Quat)], index: usize, t: f32, d: Vec3) -> (Vec3, Quat) {
    if path.is_empty() {
        return (d * t, Quat::IDENTITY);
    }
    if t == 0. {
        return (Vec3::ZERO, Quat::IDENTITY);
    }
    if t == index as f32 / path.len() as f32 {
        return path[index - 1];
    }
    let (p, q) = if index == 1 {
        (Vec3::ZERO, Quat::IDENTITY)
    } else {
        path[index - 2]
    };
    let (end, rot) = path[index - 1];
    let alpha = t * path.len() as f32 - (index - 1) as f32;
    let spin = crate::joint::angular_error(Quat::IDENTITY, rot * q.conjugate());
    let rotation = if spin.length_squared() > 1e-16 {
        (Quat::from_axis_angle(spin.normalize_or_zero(), spin.length() * alpha) * q).normalize()
    } else {
        q
    };
    (p + (end - p) * alpha, rotation)
}
