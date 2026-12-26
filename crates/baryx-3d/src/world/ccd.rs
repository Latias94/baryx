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
    solid_time: Vec<f32>,
    moving_sensors: Vec<ShapeId>,
    sensor_candidates: Vec<ShapeId>,
    versions: Vec<u32>,
    recasts: Vec<usize>,
    pushes: Vec<Option<SweepHit>>,
    passed: Vec<(ShapeId, ShapeId)>,
    carried_bodies: Vec<bool>,
    carried: Vec<(ShapeId, ShapeId)>,
    before_projection: Vec<Vec3>,
    carried_moved: Vec<bool>,
    carried_next: Vec<bool>,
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
            let arc = rotation * q.conjugate();
            let sin2 = Vec3::new(arc.x, arc.y, arc.z).length_squared();
            let offset = rotation.rotate(arm) - arm;
            local = shape.compute_aabb(Transform3 {
                p: offset,
                q: rotation * start,
            });
            pad = r * (sin2 + 8. * f32::EPSILON);
            out.travel += r * turn(q, rotation).length();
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

impl CcdScratch {
    // After publication swaps the buffers these are the Relax predictions.
    pub(super) fn predicted(&self, i: usize) -> BodyState3d {
        self.states[i]
    }

    pub(super) fn reserve(&mut self, bodies: usize, shapes: usize) -> Res {
        reserve(&mut self.states, bodies)?;
        reserve(&mut self.hits, bodies)?;
        reserve(&mut self.clamped, bodies)?;
        reserve(&mut self.solid_time, bodies)?;
        reserve(&mut self.versions, bodies)?;
        reserve(&mut self.recasts, shapes)?;
        reserve(&mut self.pushes, bodies)?;
        reserve(&mut self.carried_bodies, bodies)?;
        reserve(&mut self.before_projection, bodies)?;
        reserve(&mut self.carried_moved, bodies)?;
        reserve(&mut self.carried_next, bodies)?;
        reserve(&mut self.moving_sensors, shapes)?;
        reserve(&mut self.sensor_candidates, shapes)?;
        reserve(&mut self.moving.leaves, shapes)?;
        reserve(&mut self.moving.targets, shapes)?;
        reserve(&mut self.moving.by_shape, shapes)?;
        self.order
            .try_reserve(bodies.saturating_sub(self.order.len()))
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        reserve(&mut self.passed, shapes)?;
        reserve(&mut self.carried, shapes)?;
        Ok(())
    }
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
        _ordered: bool,
        committed: Option<&Bvh4Tree3d>,
    ) -> Res {
        let awake = &s.sets.awake_set;
        let committed = committed.filter(|tree| tree.leaf_count() > LINEAR_TARGETS);
        let mut inflation = SweepInflation::default();
        for (i, b) in awake.sims.iter().enumerate() {
            let kinematic = s.slot(b.id)?.body_type() == BodyType::Kinematic;
            if awake.states[i].flags != 0 {
                continue;
            }
            let path = solver.path(i);
            let mut cursor = b.head;
            while let Some(id) = cursor {
                let sh = s.shape(id)?;
                cursor = sh.next;
                let d = sh.data();
                if d.is_sensor || d.shape.is_empty() {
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
                if kinematic && swept.travel > 0. {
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
        if self.leaves.len() > LINEAR_TARGETS {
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
        _ordered: bool,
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
        } else if expanded.is_none() && self.leaves.len() > LINEAR_TARGETS {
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
    versions: &'a [u32],
    cutoffs: &'a [f32],
    finals: &'a [BodyState3d],
    suppressed: &'a [(BodyId, BodyId)],
    filter: &'a dyn PureParallelContactFilter,
    combiners: hooks::MaterialCombiners,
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
    target_carry: Vec3,
    target_lever: Vec3,
    carry: Vec3,
    key: (ShapeId, ShapeId, u32),
    motion: (Vec3, Quat),
    lever: Vec3,
    normal: Vec3,
    bounce: f32,
    friction: f32,
    tangent_speed: f32,
    target_version: u32,
    #[cfg(feature = "articulation")]
    link: Option<ArticulationLinkId>,
}

fn min_component(v: Vec3) -> f32 {
    min_f32(v.x, min_f32(v.y, v.z))
}

pub(super) fn sweep_threshold(shape: &Shape3d, c: SolverConfig) -> f32 {
    min_f32(
        width(shape) * 0.25,
        max_f32(c.speculative_distance, c.linear_slop),
    )
}

fn width(shape: &Shape3d) -> f32 {
    match shape.baked() {
        Shape3d::Box(b) => 2. * min_component(b.half_extents),
        Shape3d::Sphere(s) => 2. * s.radius,
        Shape3d::Capsule(c) => 2. * c.radius,
        Shape3d::HalfSpace(_)
        | Shape3d::TriMesh(_)
        | Shape3d::HeightField(_)
        | Shape3d::Voxels(_) => f32::INFINITY,
        Shape3d::TaperedCapsule(c) => 2. * min_f32(c.radius_a, c.radius_b),
        Shape3d::Cylinder(c) => 2. * min_f32(c.radius, c.half_height),
        Shape3d::TaperedCylinder(c) => {
            2. * min_f32(max_f32(c.top_radius, c.bottom_radius), c.half_height)
        }
        _ => geom::MIN_SHAPE_THICKNESS_3D,
    }
}

fn penetration_budget(a: &Shape3d, b: &Shape3d, slop: f32) -> f32 {
    // For triangle surfaces and hulls without an analytic width use the
    // minimum validated solid thickness, even when the host raises slop.
    min_f32(slop, 0.25 * min_f32(width(a), width(b)))
}

fn turn(a: Quat, b: Quat) -> Vec3 {
    if a == b {
        Vec3::ZERO
    } else {
        crate::joint::angular_error(Quat::IDENTITY, b * a.conjugate())
    }
}

fn rotate_by(q: Quat, spin: Vec3, t: f32) -> Quat {
    if spin.length_squared() > 1e-16 {
        (Quat::from_axis_angle(spin.normalize_or_zero(), spin.length() * t) * q).normalize()
    } else {
        q
    }
}

type Pose = (Vec3, Quat);
type Sample = (f32, Pose, Pose);

// Support is the maximum over all material points. The same upper chord
// bound applies to that maximum, including at a switch between features.
#[derive(Clone, Copy)]
struct Support<'a> {
    shape: &'a Shape3d,
    arm: Vec3,
    base: Quat,
}
impl Support<'_> {
    fn height(&self, q: Quat, n: Vec3) -> f32 {
        use geom::ConvexSupport3d;
        let axis = q.inv_rotate(n);
        let d = self.base.inv_rotate(axis);
        // Spherical margins are invariant and cancel from the difference.
        let v = match self.shape.baked() {
            Shape3d::Box(x) => x.support(d),
            Shape3d::Sphere(x) => x.center,
            Shape3d::Capsule(x) => x.support(d),
            Shape3d::TaperedCapsule(x) => x.support(d),
            Shape3d::Cylinder(x) => x.support(d),
            Shape3d::TaperedCylinder(x) => x.support(d),
            Shape3d::ConvexHull(x) => x.support(d),
            _ => return 0.,
        };
        self.arm.dot(axis) + v.dot(d)
    }
    fn radius(&self) -> f32 {
        match self.shape.baked() {
            Shape3d::Sphere(s) => (self.arm + self.base.rotate(s.center)).length(),
            Shape3d::HalfSpace(_) => 0.,
            _ => {
                let b = self.shape.compute_aabb(Transform3 {
                    p: self.arm,
                    q: self.base,
                });
                b.min.abs().max(b.max.abs()).length()
            }
        }
    }
}
fn fraction_plus_slop(
    mut start: Sample,
    rest: impl Iterator<Item = Sample>,
    normal: Vec3,
    mut r: Vec3,
    mut rt: Vec3,
    plane_query: Option<Support<'_>>,
    budget: f32,
) -> f32 {
    let mut depth = 0.;
    for end in rest {
        let (t, (p, q), (tp, tq)) = start;
        let (next, (ep, eq), (etp, etq)) = end;
        if next <= t {
            continue;
        }
        let linear = normal.dot(ep - p - (etp - tp));
        let a = turn(q, eq);
        let b = turn(tq, etq);
        // Against an infinite HalfSpace every corner sees the plane, so track
        // full convex support height. Between finite shapes track the actual
        // contact witness levers so distant corners (e.g. a 10 m tumbler wall)
        // cannot falsely clamp local motion.
        let curvature = |radius: f32, spin: Vec3| {
            let cross = normal.cross(spin).length();
            if cross == 0. {
                0.
            } else {
                cross * spin.length() * radius
            }
        };
        let (last, next_r, next_rt) = if let Some(query) = plane_query {
            let ca = curvature(query.radius(), a);
            let cb = curvature(rt.length(), b);
            let error = (ca + cb) * 0.125;
            let ha = if ca == 0. {
                0.
            } else {
                query.height(q, -normal)
            };
            let intrusion = |u: f32| {
                let da = if ca == 0. {
                    0.
                } else {
                    query.height(if u == 1. { eq } else { rotate_by(q, a, u) }, -normal) - ha
                };
                let dt = if cb == 0. {
                    Vec3::ZERO
                } else {
                    rotate_by(Quat::IDENTITY, b, u).rotate(rt) - rt
                };
                depth - linear * u + da + normal.dot(dt)
            };
            let last = intrusion(1.);
            if let Some(u) = first_crossing(&intrusion, budget, (0., depth), (1., last), error, 16)
            {
                return t + (next - t) * u;
            }
            (last, r, (etq * tq.conjugate()).rotate(rt))
        } else {
            let ca = curvature(r.length(), a);
            let cb = curvature(rt.length(), b);
            let error = (ca + cb) * 0.125;
            let intrusion = |u: f32| {
                let dr = if ca == 0. {
                    Vec3::ZERO
                } else {
                    rotate_by(Quat::IDENTITY, a, u).rotate(r) - r
                };
                let dt = if cb == 0. {
                    Vec3::ZERO
                } else {
                    rotate_by(Quat::IDENTITY, b, u).rotate(rt) - rt
                };
                depth - (linear * u + normal.dot(dr - dt))
            };
            let next_r = (eq * q.conjugate()).rotate(r);
            let next_rt = (etq * tq.conjugate()).rotate(rt);
            let last = depth - (linear + normal.dot((next_r - r) - (next_rt - rt)));
            if let Some(u) = first_crossing(&intrusion, budget, (0., depth), (1., last), error, 16)
            {
                return t + (next - t) * u;
            }
            (last, next_r, next_rt)
        };
        depth = last;
        (r, rt) = (next_r, next_rt);
        start = end;
    }
    1.
}

// First crossing of a normal displacement budget on one constant-twist arc.
// Linear motion gives Jolt's budget / closing_distance exactly. For rotation,
// the chord error is bounded by max |d''| / 8. Split only ambiguous arcs,
// left first, so an excursion that returns before the endpoint still blocks.
fn first_crossing(
    at: &impl Fn(f32) -> f32,
    budget: f32,
    lo: (f32, f32),
    hi: (f32, f32),
    error: f32,
    depth: u32,
) -> Option<f32> {
    if max_f32(lo.1, hi.1) + error <= budget {
        return None;
    }
    if error == 0. {
        // Never block separating or purely tangential motion (hi.1 <= lo.1),
        // and clamp cleanly to lo.0 if already at/above budget while deepening.
        if hi.1 <= lo.1 {
            return None;
        }
        if lo.1 >= budget {
            return Some(lo.0);
        }
        return Some(lo.0 + (hi.0 - lo.0) * ((budget - lo.1) / (hi.1 - lo.1)));
    }
    if depth == 0 {
        return (hi.1 > lo.1 || lo.1 + error > budget).then_some(lo.0);
    }
    let t = (lo.0 + hi.0) * 0.5;
    let mid = (t, at(t));
    first_crossing(at, budget, lo, mid, error * 0.25, depth - 1)
        .or_else(|| first_crossing(at, budget, mid, hi, error * 0.25, depth - 1))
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
        let ordered = effects.is_some();
        if !bullet
            && d == Vec3::ZERO
            && v.delta_rot == Quat::IDENTITY
            && path.is_empty()
            && self.moving.kinematics.is_none()
        {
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
            if da.is_sensor || da.shape.is_concave() || da.shape.is_empty() {
                continue;
            }
            let origin = instance(b, da);
            let ta = Transform3 {
                p: Vec3::ZERO,
                q: b.rotation * da.local_transform.q,
            };
            let bounds = da.shape.compute_aabb(ta);
            let thresh = sweep_threshold(&da.shape, self.s.config);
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
            let sweep_static =
                bullet || d.length_squared() >= thresh * thresh || swept.travel >= thresh;
            if !sweep_static && self.moving.kinematics.is_none() {
                continue;
            }
            let area = Aabb3::from_f64_offset(swept.bounds, origin);
            let mode = self.s.config.simd_mode;
            let mut test = |i, travel: Option<f32>| {
                let sh = self.s.by_index(i);
                if sh.owner == b.id {
                    return;
                }
                let Ok(s) = self.s.slot(sh.owner) else { return };
                let dc = sh.data();
                let j = s.local_index as usize;
                let version = if s.set_index == SET_AWAKE {
                    self.versions.get(j).copied().unwrap_or(0)
                } else {
                    0
                };
                let target = self.s.state(s);
                let stopped = (version != 0).then(|| (self.cutoffs[j], self.finals[j]));
                // Sum of the pivot paths bounds relative translation and both
                // angular arcs, even for opposing motion and full rotations.
                let relative_sweep = swept.travel + travel.unwrap_or(0.);
                if ((!bullet || !self.s.config.enable_dynamic_ccd)
                    && s.body_type() == BodyType::Dynamic)
                    || (!bullet && dc.shape.is_concave() && relative_sweep < thresh)
                    || dc.is_sensor
                    || dc.shape.is_empty()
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
                if s.body_type() == BodyType::Dynamic
                    && slot.flags() & body_flags::IS_BULLET == 0
                    && push.is_some_and(|h| {
                        self.s
                            .shape(h.key.1)
                            .and_then(|p| self.s.slot(p.owner))
                            .is_ok_and(|ps| ps.body_type() != BodyType::Kinematic)
                    })
                {
                    return;
                }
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
                let budget = penetration_budget(&da.shape, &dc.shape, self.s.config.linear_slop);
                // Merge both substep grids without folding full-turn rotations.
                let mut t0 = push.map_or(0., |h| h.time);
                let mut prev = push.map_or((Vec3::ZERO, Quat::IDENTITY), |h| h.motion);
                let mut i = 1;
                let mut j = 1;
                let sample_target = |index, t| {
                    if let Some((cut, final_state)) = stopped
                        && t >= cut
                    {
                        return (final_state.delta_pos, final_state.delta_rot);
                    }
                    sample_path(target_path, index, t, target.delta_pos, target.delta_rot)
                };
                let mut cut = stopped.map_or(1., |x| x.0);
                if cut <= t0 {
                    cut = 1.;
                }
                let mut other_prev = (Vec3::ZERO, Quat::IDENTITY);
                if push.is_some() && t0 < 1. {
                    while j < target_path.len() && j as f32 / target_path.len() as f32 <= t0 {
                        j += 1;
                    }
                    other_prev = sample_target(j, t0);
                }
                let mut grid = ::core::iter::from_fn(move || {
                    if i > path.len().max(1) || j > target_path.len().max(1) {
                        return None;
                    }
                    let a_end = i as f32 / path.len().max(1) as f32;
                    let b_end = j as f32 / target_path.len().max(1) as f32;
                    let t1 = min_f32(cut, min_f32(a_end, b_end));
                    if t1 == cut {
                        cut = 1.;
                    }
                    let pose = if let Some(h) = push {
                        (
                            h.motion.0 + h.carry * ((t1 - h.time) / (1. - h.time)),
                            h.motion.1,
                        )
                    } else {
                        sample_path(path, i, t1, d, v.delta_rot)
                    };
                    let other = sample_target(j, t1);
                    if t1 == a_end {
                        i += 1;
                    }
                    if t1 == b_end {
                        j += 1;
                    }
                    Some((t1, pose, other))
                });
                while t0 < 1. && t0 <= fraction {
                    let Some(sample @ (t1, pose, other_pose)) = grid.next() else {
                        break;
                    };
                    let (p, q) = prev;
                    let (tp, tq) = other_prev;
                    prev = pose;
                    other_prev = other_pose;
                    let (end, rot) = prev;
                    let (te, tr) = other_prev;
                    let target_rotation = turn(tq, tr);
                    let rotation = turn(q, rot);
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
                        // Suppress only the starting face of the retained interval.
                        if push.is_some_and(|h| {
                            h.key == (id, sh.id, hit.subshape)
                                && (hit.initial_overlap || hit.fraction <= f32::EPSILON)
                                && h.normal.dot(-hit.normal) > 0.999
                        }) {
                            return;
                        }
                        let r = arm + hit.witness_query - p - relative * hit.fraction;
                        let target_lever = hit.witness_target - other.p + target_arm0;
                        let toi = t0 + (t1 - t0) * hit.fraction;
                        let at = |u| {
                            (
                                (p + (end - p) * u, rotate_by(q, rotation, u)),
                                (tp + (te - tp) * u, rotate_by(tq, target_rotation, u)),
                            )
                        };
                        // A cap certifies only the last safe pose, never extra travel.
                        let (advance, support_arm) = {
                            let (a_hit, b_hit) = at(hit.fraction);
                            let support =
                                |shape: &Shape3d, arm: Vec3, base: Quat, delta: Quat, lever| {
                                    match shape.baked() {
                                        Shape3d::Sphere(s) => {
                                            delta.rotate(arm + base.rotate(s.center))
                                        }
                                        _ => lever,
                                    }
                                };
                            let ra = support(&da.shape, arm, ta.q, a_hit.1, r);
                            let rb = support(&dc.shape, target_arm, tb.q, b_hit.1, target_lever);
                            let u = if hit.capped && bullet && s.body_type() != BodyType::Dynamic {
                                hit.fraction
                            } else {
                                let plane_query = (matches!(
                                    dc.shape.baked(),
                                    Shape3d::HalfSpace(_)
                                        | Shape3d::Box(_)
                                        | Shape3d::TriMesh(_)
                                        | Shape3d::HeightField(_)
                                ) && target_spin == Vec3::ZERO)
                                    .then_some(Support {
                                        shape: &da.shape,
                                        arm,
                                        base: ta.q,
                                    });
                                let overlap_budget = if hit.initial_overlap
                                    && !bullet
                                    && s.body_type() == BodyType::Static
                                {
                                    // For an already-touching non-bullet body solved by discrete
                                    // TGS Soft contacts, only trigger CCD if penetration exceeds
                                    // the geometric quarter-width tunneling threshold (not 5 mm
                                    // linear_slop compression during a heavy landing).
                                    max_f32(
                                        budget,
                                        0.25 * min_f32(width(&da.shape), width(&dc.shape)),
                                    )
                                } else {
                                    budget
                                };
                                let allow = fraction_plus_slop(
                                    (toi, a_hit, b_hit),
                                    ::core::iter::once(sample).chain(grid.clone()),
                                    hit.normal,
                                    ra,
                                    rb,
                                    plane_query,
                                    overlap_budget,
                                );
                                if allow >= 1. {
                                    return;
                                }
                                if hit.capped {
                                    hit.fraction
                                } else {
                                    // Step just inside the skin to retain the discrete pair.
                                    let speed = relative.length()
                                        + angular.length() * ra.length()
                                        + target_spin.length() * rb.length();
                                    let extra = min_f32(
                                        (allow - toi) / (t1 - t0),
                                        32. * f32::EPSILON / speed,
                                    );
                                    min_f32(1., hit.fraction + extra)
                                }
                            };
                            (u, rb)
                        };
                        let time = t0 + (t1 - t0) * advance;
                        let material = if let Some((h, cache)) =
                            effects.as_mut().and_then(|e| e.hooks.as_mut())
                        {
                            let contact = match SolverContact3d::new(
                                a,
                                c,
                                if a.id == id { -hit.normal } else { hit.normal },
                                hit.separation,
                                self.combiners,
                            ) {
                                Ok(c) => c,
                                Err(e) => {
                                    error = Some(e);
                                    return;
                                }
                            };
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
                            contact
                        } else {
                            match SolverContact3d::new(
                                a,
                                c,
                                hit.normal,
                                hit.separation,
                                self.combiners,
                            ) {
                                Ok(c) => c,
                                Err(e) => {
                                    error = Some(e);
                                    return;
                                }
                            }
                        };
                        let key = (id, sh.id, hit.subshape);
                        if time < fraction
                            || (time == fraction
                                && best.as_ref().is_none_or(|old: &SweepHit| key < old.key))
                        {
                            fraction = time;
                            let (motion, target_motion) = at(advance);
                            // A prescribed target keeps moving. Sweep the remaining
                            // tangent too, so a support cannot pin an otherwise free body.
                            let mut target_carry = Vec3::ZERO;
                            // A capped rotation must stop. Translation tangent to a
                            // separating face of a fixed convex box remains safe.
                            let planar_cap = hit.capped
                                && !bullet
                                && s.body_type() == BodyType::Static
                                && matches!(
                                    dc.shape.baked(),
                                    Shape3d::Box(_) | Shape3d::HalfSpace(_)
                                )
                                && {
                                    let n = tb.q.inv_rotate(hit.normal).abs();
                                    max_f32(n.x, max_f32(n.y, n.z)) > 1. - 4. * f32::EPSILON
                                };
                            let carry = if s.body_type() != BodyType::Dynamic
                                && (!hit.capped || planar_cap)
                                && push.is_none()
                            {
                                let remaining = target.delta_pos - target_motion.0
                                    + (target.delta_rot * target_motion.1.conjugate())
                                        .rotate(support_arm)
                                    - support_arm;
                                let free = d - motion.0;
                                let axis = mask(hit.normal, slot.locked_axes().0);
                                let weight = hit.normal.dot(axis);
                                if weight > 0. {
                                    free + axis
                                        * (max_f32(0., hit.normal.dot(remaining - free)) / weight)
                                } else {
                                    free
                                }
                            } else if s.body_type() == BodyType::Dynamic
                                && version == 0
                                && !hit.capped
                                && push.is_none()
                                && hit.normal.dot(motion.0 - target_motion.0).abs() <= budget
                            {
                                // Two touching dynamic bodies moving together or sliding
                                // tangentially (excess <= budget) retain their remaining
                                // displacement, and BOTH bodies are conservatively re-swept
                                // against static/kinematic obstacles in stage_sweeps.
                                // High-speed normal slams (excess > budget) commit at the
                                // common impact TOI and transfer impulse velocity cleanly.
                                let n = hit.normal;
                                let ma = mask(n * b.inv_mass, slot.locked_axes().0);
                                let mb = mask(n * self.s.sim(s).inv_mass, s.locked_axes().0);
                                let mass = n.dot(ma + mb);
                                let free = d - motion.0;
                                let other = target.delta_pos - target_motion.0;
                                let excess = max_f32(0., n.dot(other - free));
                                if mass > 0. {
                                    target_carry = other - mb * (excess / mass);
                                    free + ma * (excess / mass)
                                } else {
                                    Vec3::ZERO
                                }
                            } else {
                                Vec3::ZERO
                            };
                            best = Some(SweepHit {
                                target_version: version,
                                #[cfg(feature = "articulation")]
                                link: None,
                                key,
                                time,
                                capped: hit.capped,
                                carry,
                                motion,
                                target_motion,
                                target_carry,
                                target_lever,
                                lever: r,
                                bounce: material.restitution,
                                friction: material.friction,
                                tangent_speed: if a.id == id {
                                    material.tangent_velocity
                                } else {
                                    flush_subnormal_f32(-material.tangent_velocity)
                                },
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
                                    // There is no new TOI for a pair already deeper than
                                    // the contact skin. Its recovery belongs to the solver.
                                    && hit.separation >= -budget
                                    && (t0 == 0. || push.is_some()))
                                {
                                    accept(SweepContact {
                                        capped: hit.status == ShapeCastStatus::IterationCap,
                                        initial_overlap: hit.status
                                            == ShapeCastStatus::InitialOverlap,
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
                for plane in &self.s.ids.planes {
                    test(plane.index, None)
                }
                self.inactive
                    .query_aabb_with(area, da.filter, mode, |i| test(i, None));
            }
            if (bullet && self.s.config.enable_dynamic_ccd)
                || self.moving.kinematics.is_some_and(|a| a.intersects(area))
            {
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
            #[cfg(feature = "articulation")]
            if bullet
                && self.s.config.enable_dynamic_ccd
                && push.is_none()
                && !self.s.trees.is_empty()
            {
                self.s
                    .trees
                    .ccd_link_sweeps(area, origin, |link, sid, desc, tb0, tb1| {
                        let owner = link.0.body();
                        if !da.filter.matches(desc.filter)
                            || !self.filter.should_collide(
                                id,
                                b.id,
                                da.user_data,
                                sid,
                                owner,
                                desc.user_data,
                            )
                        {
                            return Ok(());
                        }
                        let samples = if path.is_empty() { &end[1..] } else { path };
                        let inv_n = 1. / samples.len() as f32;
                        let target_delta = tb1.p - tb0.p;
                        let target_spin = turn(tb0.q, tb1.q);
                        let mut prev = (Vec3::ZERO, Quat::IDENTITY);
                        for (k, &(p, q)) in samples.iter().enumerate() {
                            let t = k as f32 * inv_n;
                            if t >= fraction {
                                break;
                            }
                            let r = prev.1.rotate(arm);
                            let spin = turn(prev.1, q);
                            let start = Transform3 {
                                p: prev.0 + (r - arm),
                                q: prev.1 * ta.q,
                            };
                            let target_step = target_delta * inv_n;
                            let relative = (p - prev.0) - target_step;
                            let other = Transform3 {
                                p: tb0.p + target_delta * t,
                                q: rotate_by(tb0.q, target_spin, t),
                            };
                            let mut result = None;
                            geom::visit_pivot_hits_3d(
                                &da.shape,
                                start,
                                relative,
                                spin,
                                r,
                                &desc.shape,
                                other,
                                target_spin * inv_n,
                                Vec3::ZERO,
                                min_f32(1., (fraction - t) * samples.len() as f32),
                                mode,
                                |h| {
                                    if matches!(
                                        h.status,
                                        ShapeCastStatus::Hit | ShapeCastStatus::IterationCap
                                    ) {
                                        result = Some(h);
                                    }
                                },
                            );
                            if let Some(h) = result {
                                let time = (k as f32 + h.fraction) * inv_n;
                                let key = (id, sid, h.subshape);
                                if time < fraction
                                    || (time == fraction
                                        && best.as_ref().is_none_or(|old| key < old.key))
                                {
                                    let normal = -h.contact_normal;
                                    let rigid_first = id <= sid;
                                    let (friction, restitution) =
                                        hooks::combine_material_coeffs_ordered(
                                            id,
                                            da,
                                            sqrt_f32(da.friction),
                                            sid,
                                            desc,
                                            sqrt_f32(desc.friction),
                                            self.combiners,
                                        )?;
                                    let mut edit = SolverContact3d {
                                        shapes: if rigid_first { [id, sid] } else { [sid, id] },
                                        bodies: if rigid_first {
                                            [b.id, owner]
                                        } else {
                                            [owner, b.id]
                                        },
                                        articulation_links: if rigid_first {
                                            [None, Some(link)]
                                        } else {
                                            [Some(link), None]
                                        },
                                        normal: if rigid_first { normal } else { -normal },
                                        separation: h.separation,
                                        enabled: true,
                                        latch_state: 0,
                                        friction,
                                        restitution,
                                        tangent_velocity: if rigid_first {
                                            da.tangent_speed - desc.tangent_speed
                                        } else {
                                            desc.tangent_speed - da.tangent_speed
                                        },
                                    };
                                    if let Some((hook, cache)) =
                                        effects.as_mut().and_then(|x| x.hooks.as_mut())
                                    {
                                        edit = cache.apply_link(*hook, edit, 0)?;
                                    }
                                    let hit_tangent_speed = if rigid_first {
                                        edit.tangent_velocity
                                    } else {
                                        flush_subnormal_f32(-edit.tangent_velocity)
                                    };
                                    if edit.enabled {
                                        fraction = time;
                                        let motion = (
                                            prev.0 + (p - prev.0) * h.fraction,
                                            rotate_by(prev.1, spin, h.fraction),
                                        );
                                        best = Some(SweepHit {
                                            time,
                                            key,
                                            motion,
                                            normal,
                                            link: Some(link),
                                            target_version: 0,
                                            capped: h.status == ShapeCastStatus::IterationCap,
                                            lever: arm + h.witness_query
                                                - prev.0
                                                - relative * h.fraction,
                                            carry: Vec3::ZERO,
                                            target_motion: (Vec3::ZERO, Quat::IDENTITY),
                                            target_carry: Vec3::ZERO,
                                            target_lever: Vec3::ZERO,
                                            bounce: edit.restitution,
                                            friction: edit.friction,
                                            tangent_speed: hit_tangent_speed,
                                        });
                                    }
                                }
                            }
                            prev = (p, q);
                        }
                        Ok(())
                    })?;
            }
        }
        error.map_or(Ok(best), Err)
    }
}

struct SweepContact {
    capped: bool,
    initial_overlap: bool,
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
        initial_overlap: false,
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
        let t = other.as_deref().copied().unwrap_or_else(|| {
            if self.target_version != 0 {
                BodyState3d::default()
            } else {
                s.state(target_slot)
            }
        });
        let n = self.normal;
        let speed = n.dot(
            v.lin_vel + v.ang_vel.cross(self.lever)
                - (t.lin_vel + t.ang_vel.cross(self.target_lever)),
        );
        if speed <= 0. {
            return Ok(None);
        }
        let response = |b: &BodySim3d<P>, slot: BodySlot, rotation: Quat, lever: Vec3, n: Vec3| {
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
        let (linear, angular, ma) = response(b, slot, self.motion.1, self.lever, n);
        let (target_linear, target_angular, mb) = if other.is_some() {
            response(
                s.sim(target_slot),
                target_slot,
                self.target_motion.1,
                self.target_lever,
                n,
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
        let mut velocity = v.lin_vel - linear * impulse;
        let mut spin = v.ang_vel - angular * impulse;
        let mut target_velocity = t.lin_vel + target_linear * impulse;
        let mut target_spin = t.ang_vel + target_angular * impulse;
        if self.friction > 0. {
            let slip = v.lin_vel + v.ang_vel.cross(self.lever)
                - t.lin_vel
                - t.ang_vel.cross(self.target_lever);
            let slip = slip + solver::conveyor_axis(n) * self.tangent_speed;
            let tangent = (slip - n * n.dot(slip)).normalize_or_zero();
            let (la, wa, ka) = response(b, slot, self.motion.1, self.lever, tangent);
            let (lb, wb, kb) = if other.is_some() {
                response(
                    s.sim(target_slot),
                    target_slot,
                    self.target_motion.1,
                    self.target_lever,
                    tangent,
                )
            } else {
                (Vec3::ZERO, Vec3::ZERO, 0.)
            };
            if ka + kb > 0. {
                let cap = self.friction * impulse;
                let jt = max_f32(-cap, min_f32(cap, slip.dot(tangent) / (ka + kb)));
                velocity -= la * jt;
                spin -= wa * jt;
                target_velocity += lb * jt;
                target_spin += wb * jt;
            }
        }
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
        let hit = (a.data().enable_hit_events || bsh.data().enable_hit_events)
            && solver::meets_hit_event_threshold(s.config, speed);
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
    // The discrete table owns endpoint overlaps. Only publish complete passes
    // through a sensor on the open interval preceding the first solid impact.
    pub(super) fn sensor_sweeps(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        staged: bool,
    ) -> Res {
        if self.s.sensors.ids.is_empty() {
            return Ok(());
        }
        let mode = self.s.config.simd_mode;
        let limit = self.limits.map_or(baryx_core::MAX_DENSE_SLOTS, |v| v.2);
        let moving = &mut self.broad.ccd.moving_sensors;
        moving.clear();
        for &sensor in &self.s.sensors.ids {
            let sh = self.s.shape(sensor)?;
            if self.s.slot(sh.owner)?.set_index == SET_AWAKE
                || matches!(sh.data().shape.baked(), Shape3d::HalfSpace(_))
            {
                moving.push(sensor);
            }
        }
        let candidates = &mut self.broad.ccd.sensor_candidates;
        for (i, b) in self.s.sets.awake_set.sims.iter().enumerate() {
            let slot = self.s.slot(b.id)?;
            if slot.body_type() != BodyType::Dynamic {
                continue;
            }
            let v = if staged {
                self.broad.ccd.states[i]
            } else {
                self.s.state(slot)
            };
            let path = self.solver.path(i);
            let cutoff = self.broad.ccd.solid_time[i];
            if cutoff <= 0. || v.flags != 0 {
                continue;
            }
            let mut cursor = b.head;
            while let Some(id) = cursor {
                let a = self.s.shapes.get(id.index as usize).ok_or(BAD)?;
                cursor = a.next;
                let da = a.data();
                if da.is_sensor || da.shape.is_concave() || da.shape.is_empty() {
                    continue;
                }
                let arm = b.rotation.rotate(da.local_transform.p - b.center);
                let origin = instance(b, da);
                let base = b.rotation * da.local_transform.q;
                let initial = Transform3 {
                    p: Vec3::ZERO,
                    q: base,
                };
                let bounds = da.shape.compute_aabb(initial);
                let end = [(v.delta_pos, v.delta_rot)];
                let path = if path.is_empty() { &end[..] } else { path };
                let swept = swept_shape(&da.shape, base, arm, bounds, path);
                let scan_static = slot.flags() & body_flags::IS_BULLET != 0
                    || swept.travel >= sweep_threshold(&da.shape, self.s.config);
                if !scan_static && moving.is_empty() {
                    continue;
                }
                let area = Aabb3::from_f64_offset(swept.bounds, origin);
                candidates.clear();
                if scan_static {
                    self.inactive
                        .committed()
                        .query_aabb_with(area, da.filter, mode, |i| {
                            let sh = self.s.by_index(i);
                            if sh.data().is_sensor {
                                candidates.push(sh.id);
                            }
                        });
                    candidates.sort_unstable();
                }
                for &sensor in candidates.iter().chain(moving.iter()) {
                    let sh = self.s.shape(sensor)?;
                    let ds = sh.data();
                    let ss = self.s.slot(sh.owner)?;
                    if sh.owner == b.id
                        || ss.set_index == SET_DISABLED
                        || !da.filter.matches(ds.filter)
                        || self.s.ignored.contains(b.id, sh.owner)
                        || self
                            .broad
                            .suppressed
                            .binary_search(&sorted(b.id, sh.owner))
                            .is_ok()
                        || self
                            .s
                            .sensors
                            .prev
                            .binary_search_by_key(&(sensor, id), sensors::key)
                            .is_ok()
                    {
                        continue;
                    }
                    if ss.set_index != SET_AWAKE
                        && !matches!(ds.shape.baked(), Shape3d::HalfSpace(_))
                        && !area.intersects(self.s.bounds(sh))
                    {
                        continue;
                    }
                    let (x, y) = if id < sensor { (a, sh) } else { (sh, a) };
                    if !filter.should_collide(
                        x.id,
                        x.owner,
                        x.data().user_data,
                        y.id,
                        y.owner,
                        y.data().user_data,
                    ) {
                        continue;
                    }
                    let target = self.s.sim(ss);
                    let tb = relative_instance(target, ds, origin);
                    let final_target = if ss.set_index == SET_AWAKE {
                        &self.finalized[ss.local_index as usize]
                            .as_ref()
                            .ok_or(BAD)?
                            .sim
                    } else {
                        target
                    };
                    let final_source = &self.finalized[i].as_ref().ok_or(BAD)?.sim;
                    if geom::overlap_shape_3d(
                        &da.shape,
                        relative_instance(final_source, da, origin),
                        &ds.shape,
                        relative_instance(final_target, ds, origin),
                        mode,
                    ) {
                        continue;
                    }
                    let other_arm = target.rotation.rotate(ds.local_transform.p - target.center);
                    let delta = final_target.com_delta(target);
                    let spin = final_target.rotation * target.rotation.conjugate();
                    let target_path = if ss.set_index == SET_AWAKE
                        && self.broad.ccd.solid_time[ss.local_index as usize] >= 1.
                    {
                        self.solver.path(ss.local_index as usize)
                    } else {
                        &[]
                    };
                    let mut prev = (Vec3::ZERO, Quat::IDENTITY);
                    let mut other_prev = prev;
                    let mut time = cutoff;
                    let mut t = 0.;
                    let (mut vi, mut si) = (1, 1);
                    while t < time {
                        let vt = vi as f32 / path.len() as f32;
                        let st = si as f32 / target_path.len().max(1) as f32;
                        let next = min_f32(vt, st);
                        let (p, q) = sample_path(path, vi, next, v.delta_pos, v.delta_rot);
                        let target_next = sample_path(target_path, si, next, delta, spin);
                        let dt = next - t;
                        let r = prev.1.rotate(arm);
                        let start = Transform3 {
                            p: prev.0 + (r - arm),
                            q: prev.1 * base,
                        };
                        let rot = other_prev.1;
                        let rt = rot.rotate(other_arm);
                        let other = Transform3 {
                            p: tb.p + other_prev.0 + (rt - other_arm),
                            q: rot * tb.q,
                        };
                        geom::visit_pivot_hits_3d(
                            &da.shape,
                            start,
                            p - prev.0 - (target_next.0 - other_prev.0),
                            turn(prev.1, q),
                            r,
                            &ds.shape,
                            other,
                            turn(rot, target_next.1),
                            rt,
                            min_f32(1., (time - t) / dt),
                            mode,
                            |hit| {
                                if hit.status == ShapeCastStatus::Hit {
                                    time = min_f32(time, t + dt * hit.fraction);
                                }
                            },
                        );
                        prev = (p, q);
                        other_prev = target_next;
                        vi += usize::from(vt == next);
                        si += usize::from(st == next);
                        t = next;
                    }
                    let e = SensorEvent {
                        sensor_shape: sensor,
                        visitor_shape: id,
                        sensor_body: sh.owner,
                        visitor_body: b.id,
                        entered: true,
                    };
                    if time < cutoff {
                        if self.s.sensors.passes.len() >= limit {
                            return Err(PhysicsError::CapacityExceeded);
                        }
                        self.s.sensors.passes.push((time, e));
                    }
                }
            }
        }
        Ok(())
    }
    // A previously empty cast can acquire a hit when a moving target stops.
    // Reverse-query the original swept bounds with the newly occupied pose.
    fn reschedule_bullets(
        &mut self,
        index: usize,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        let c = &mut self.broad.ccd;
        let mut target = self.s.sets.awake_set.sims[index];
        (target.position, target.rotation) = target.integrated_pose(c.states[index]);
        c.recasts.clear();
        let mut cursor = target.head;
        while let Some(id) = cursor {
            let shape = self.s.shape(id)?;
            cursor = shape.next;
            let d = shape.data();
            if d.is_sensor || d.shape.is_empty() {
                continue;
            }
            let bounds = proxy_bounds(&target, d, self.s.config.speculative_distance);
            c.moving.visit(
                self.awake.committed(),
                bounds,
                d.filter,
                self.s.config.simd_mode,
                false,
                |i, _| {
                    if let Ok(slot) = self.s.slot(self.s.by_index(i).owner)
                        && slot.flags() & body_flags::IS_BULLET != 0
                        && !c.clamped[slot.local_index as usize]
                    {
                        c.recasts.push(slot.local_index as usize);
                    }
                },
            );
        }
        c.recasts.sort_unstable();
        c.recasts.dedup();
        if c.recasts.is_empty() {
            return Ok(());
        }
        // One entry per source. Removing replaced entries also invalidates equal-time ties.
        c.order
            .retain(|entry| c.recasts.binary_search(&entry.0.source).is_err());
        for k in 0..self.broad.ccd.recasts.len() {
            let i = self.broad.ccd.recasts[k];
            let b = self.s.sets.awake_set.sims[i];
            let v = self.broad.ccd.states[i];
            if v.flags != 0 {
                continue;
            }
            let next = self.search_ordered(&b, &v, filter, hooks, None)?;
            self.broad.ccd.hits[i] = Ok(next);
            if let Some(h) = next {
                self.broad.ccd.order.push(h.order(i, false));
            }
        }
        Ok(())
    }

    pub(super) fn stage_sweeps(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        scheduler: &dyn TaskScheduler,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res<bool> {
        self.broad.ccd.moving.clear();
        let n = self.s.sets.awake_set.sims.len();
        let scratch = &mut self.broad.ccd;
        scratch.versions.clear();
        scratch.versions.resize(n, 0);
        scratch.solid_time.clear();
        scratch.solid_time.resize(n, 1.);

        if !self.solver.tracks.kinematic && !self.solver.tracks.bullets {
            return Ok(false);
        }
        scratch.pushes.clear();
        scratch.pushes.resize(n, None);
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
                versions: &[],
                cutoffs: &[],
                finals: &[],
                suppressed: &b.suppressed,
                filter,
                combiners: self.combiners,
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
        scratch.carried_bodies.clear();
        scratch.carried_bodies.resize(len, false);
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
            let Some(hit) = self.broad.ccd.hits[i]? else {
                continue;
            };
            if hit.key != entry.key || hit.time.to_bits() != entry.time {
                continue;
            }
            let b = self.s.sets.awake_set.sims[i];
            let mut v = self.broad.ccd.states[i];
            if let Ok(sh) = self.s.shape(hit.key.1)
                && let target = self.s.slot(sh.owner)?
                && target.set_index == SET_AWAKE
                && self.broad.ccd.versions[target.local_index as usize] != hit.target_version
            {
                // Only the retained source interval is eligible for a fresh cast.
                let push = self.broad.ccd.pushes[i];
                let next = self.search_ordered(&b, &v, filter, hooks, push.as_ref())?;
                self.broad.ccd.hits[i] = Ok(next);
                if let Some(h) = next {
                    self.broad.ccd.order.push(h.order(i, entry.secondary));
                } else if let Some(h) = push {
                    self.broad.ccd.states[i].delta_pos = h.motion.0 + h.carry;
                }
                continue;
            }
            // Recast any remaining motion from the contact pose so sliding or
            // being carried cannot move a bullet through a second obstacle.
            let blocker = if !entry.secondary && hit.carry != Vec3::ZERO && hit.time < 1. {
                self.search_ordered(&b, &v, filter, hooks, Some(&hit))?
            } else {
                None
            };
            if !entry.secondary && hit.carry != Vec3::ZERO {
                self.broad.ccd.carried_bodies[i] = true;
            }
            self.commit_hit(hit, &b, &mut v)?;
            self.broad.ccd.versions[i] += 1;
            self.broad.ccd.solid_time[i] = min_f32(self.broad.ccd.solid_time[i], hit.time);
            if let Some(stop) = blocker {
                self.broad.ccd.pushes[i] = Some(hit);
                self.broad.ccd.hits[i] = Ok(Some(stop));
                self.broad.ccd.order.push(stop.order(i, true));
            } else if !entry.secondary {
                v.delta_pos += hit.carry;
            }
            self.broad.ccd.states[i] = v;
            self.broad.ccd.clamped[i] = true;
            // Conservatively re-sweep a dynamic target's retained motion too,
            // so two-body skin carry can never push the target through a wall.
            if !entry.secondary && hit.target_carry != Vec3::ZERO && hit.time < 1. {
                let target_owner = self.s.shape(hit.key.1)?.owner;
                let tslot = self.s.slot(target_owner)?;
                if tslot.body_type() == BodyType::Dynamic && tslot.set_index == SET_AWAKE {
                    let j = tslot.local_index as usize;
                    let tb = self.s.sets.awake_set.sims[j];
                    let tv = self.broad.ccd.states[j];
                    let target_push = SweepHit {
                        key: (hit.key.1, hit.key.0, 0),
                        target_version: 0,
                        #[cfg(feature = "articulation")]
                        link: None,
                        time: hit.time,
                        capped: false,
                        motion: hit.target_motion,
                        carry: hit.target_carry,
                        target_motion: hit.motion,
                        target_carry: Vec3::ZERO,
                        lever: hit.target_lever,
                        target_lever: hit.lever,
                        normal: -hit.normal,
                        bounce: hit.bounce,
                        friction: hit.friction,
                        tangent_speed: -hit.tangent_speed,
                    };
                    if let Some(stop) =
                        self.search_ordered(&tb, &tv, filter, hooks, Some(&target_push))?
                    {
                        self.broad.ccd.pushes[j] = Some(target_push);
                        self.broad.ccd.hits[j] = Ok(Some(stop));
                        self.broad.ccd.order.push(stop.order(j, true));
                    } else {
                        self.broad.ccd.states[j].delta_pos += hit.target_carry;
                    }
                }
            }
            if self.s.config.enable_dynamic_ccd && self.solver.tracks.bullets {
                self.reschedule_bullets(i, filter, hooks)?;
                if let Ok(shape) = self.s.shape(hit.key.1)
                    && let slot = self.s.slot(shape.owner)?
                    && slot.body_type() == BodyType::Dynamic
                    && slot.set_index == SET_AWAKE
                    && hit.target_version == 0
                {
                    self.reschedule_bullets(slot.local_index as usize, filter, hooks)?;
                }
            }
        }
        if self.solver.tracks.kinematic {
            self.limit_carried_pairs(filter, hooks)?;
        }
        ::core::mem::swap(
            &mut self.broad.ccd.states,
            &mut self.s.sets.awake_set.states,
        );
        Ok(true)
    }

    // A moving support can drive a chain of non-bullets together beyond
    // the speculative contact range. Recheck the swept candidates at their
    // published endpoints. Spend only the excess normal displacement, with
    // the same inverse-mass split and axis locks as for an impact.
    fn limit_carried_pairs(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        let scratch = &mut self.broad.ccd;
        let moving = &scratch.moving;
        // Also seed awake dynamic bodies that are already in discrete contact
        // with a moving kinematic body (e.g. a rotating tumbler wall).
        for pair in self.s.contacts.live_pairs() {
            if pair.sensor.is_some() {
                continue;
            }
            let (Ok(sa), Ok(sb)) = (self.s.slot(pair.bodies[0]), self.s.slot(pair.bodies[1]))
            else {
                continue;
            };
            let is_moving_kin = |slot: BodySlot| {
                slot.body_type() == BodyType::Kinematic
                    && slot.set_index == SET_AWAKE
                    && scratch
                        .states
                        .get(slot.local_index as usize)
                        .is_some_and(|st| {
                            st.delta_pos != Vec3::ZERO || st.delta_rot != Quat::IDENTITY
                        })
            };
            if is_moving_kin(sa)
                && sb.body_type() == BodyType::Dynamic
                && sb.set_index == SET_AWAKE
                && (sb.local_index as usize) < scratch.carried_bodies.len()
            {
                scratch.carried_bodies[sb.local_index as usize] = true;
            } else if is_moving_kin(sb)
                && sa.body_type() == BodyType::Dynamic
                && sa.set_index == SET_AWAKE
                && (sa.local_index as usize) < scratch.carried_bodies.len()
            {
                scratch.carried_bodies[sa.local_index as usize] = true;
            }
        }
        if !scratch.carried_bodies.iter().any(|&v| v) {
            return Ok(());
        }
        let Some(region) = moving.kinematics else {
            return Ok(());
        };
        let pairs = &mut scratch.carried;
        pairs.clear();
        let mode = self.s.config.simd_mode;
        let ordered = hooks.is_some() || !self.s.passage.surfaces.is_empty();
        let eligible = |id| {
            self.s.slot(id).is_ok_and(|slot| {
                matches!(slot.body_type(), BodyType::Dynamic | BodyType::Kinematic)
                    && slot.flags() & body_flags::IS_BULLET == 0
            })
        };
        let is_dynamic = |id| {
            self.s
                .slot(id)
                .is_ok_and(|slot| slot.body_type() == BodyType::Dynamic)
        };
        for (leaf, &(i, _)) in moving.leaves.iter().zip(&moving.targets) {
            if !region.intersects(leaf.bounds) {
                continue;
            }
            let a = self.s.by_index(i);
            if !eligible(a.owner) {
                continue;
            }
            let a_dyn = is_dynamic(a.owner);
            moving.visit(
                self.awake.committed(),
                leaf.bounds,
                leaf.filter,
                mode,
                ordered,
                |j, _| {
                    let b = self.s.by_index(j);
                    if a.id < b.id
                        && a.owner != b.owner
                        && eligible(b.owner)
                        && (a_dyn || is_dynamic(b.owner))
                        && !self.s.ignored.contains(a.owner, b.owner)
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
                        pairs.push((a.id, b.id));
                    }
                },
            );
        }
        pairs.sort_unstable_by_key(|&(a, b)| {
            let ka = self
                .s
                .shape(a)
                .ok()
                .and_then(|sh| self.s.slot(sh.owner).ok())
                .is_some_and(|slot| slot.body_type() != BodyType::Dynamic);
            let kb = self
                .s
                .shape(b)
                .ok()
                .and_then(|sh| self.s.slot(sh.owner).ok())
                .is_some_and(|slot| slot.body_type() != BodyType::Dynamic);
            (ka || kb, a, b)
        });
        let state_len = self.broad.ccd.states.len();
        let scratch = &mut self.broad.ccd;
        scratch.before_projection.clear();
        scratch
            .before_projection
            .extend(scratch.states.iter().map(|v| v.delta_pos));
        self.broad.ccd.carried_moved.clear();
        self.broad.ccd.carried_moved.resize(state_len, true);
        self.broad.ccd.carried_next.clear();
        self.broad.ccd.carried_next.resize(state_len, false);
        for iter in 0..12 {
            let mut worst = 0.;
            if iter > 0 {
                self.broad.ccd.carried_next.fill(false);
            }
            for k in 0..self.broad.ccd.carried.len() {
                let (a, b) = self.broad.ccd.carried[k];
                let (a, b) = (self.s.shape(a)?, self.s.shape(b)?);
                let (sa, sb) = (self.s.slot(a.owner)?, self.s.slot(b.owner)?);
                let (i, j) = (sa.local_index as usize, sb.local_index as usize);
                if iter > 0 && !self.broad.ccd.carried_moved[i] && !self.broad.ccd.carried_moved[j]
                {
                    continue;
                }
                let origin = self.s.sim(sa).com();
                let pose = |slot: BodySlot, shape: &ShapeDesc3d| {
                    let idx = slot.local_index as usize;
                    let body = self.s.sim(slot);
                    let state = self.broad.ccd.states[idx];
                    let rotation = state.delta_rot * body.rotation;
                    let tf = Transform3 {
                        p: body.com().sub_to_f32(origin)
                            + state.delta_pos
                            + rotation.rotate(shape.local_transform.p - body.center),
                        q: rotation * shape.local_transform.q,
                    };
                    (tf, mask(Vec3::splat(body.inv_mass), slot.locked_axes().0))
                };
                let (ta, ma) = pose(sa, a.data());
                let (tb, mb) = pose(sb, b.data());
                let (da, db) = (&a.data().shape, &b.data().shape);
                if !da.compute_aabb(ta).intersects(db.compute_aabb(tb)) {
                    continue;
                }
                let patch = geom::collide_shape_3d(da, ta, db, tb, 0., mode);
                let depth = patch
                    .points()
                    .iter()
                    .map(|p| -p.separation)
                    .fold(0., max_f32);
                let excess = depth - penetration_budget(da, db, self.s.config.linear_slop);
                let n = patch.normal;
                let mass = n.dot(product(ma + mb, n));
                if excess > 0. && mass > 0. {
                    if let Some(h) = hooks {
                        let contact = SolverContact3d::new(a, b, n, -depth, self.combiners)?;
                        if !self
                            .broad
                            .hook_cache
                            .apply(h, contact, 0, self.s.passage.get(contact.shapes))?
                            .enabled
                        {
                            continue;
                        }
                    }
                    worst = max_f32(worst, excess);
                    let shift = n * (excess / mass);
                    let da_shift = product(ma, shift);
                    let db_shift = product(mb, shift);
                    if da_shift != Vec3::ZERO {
                        self.broad.ccd.states[i].delta_pos -= da_shift;
                        self.broad.ccd.carried_next[i] = true;
                    }
                    if db_shift != Vec3::ZERO {
                        self.broad.ccd.states[j].delta_pos += db_shift;
                        self.broad.ccd.carried_next[j] = true;
                    }
                }
            }
            if worst <= self.s.config.linear_slop {
                break;
            }
            ::core::mem::swap(
                &mut self.broad.ccd.carried_moved,
                &mut self.broad.ccd.carried_next,
            );
        }
        // Projection can drive a chain beyond its original swept bounds.
        // Static containment takes precedence over a prescribed pusher.
        for i in 0..state_len {
            let start = self.broad.ccd.before_projection[i];
            let v = self.broad.ccd.states[i];
            let delta = v.delta_pos - start;
            if delta == Vec3::ZERO {
                continue;
            }
            let body = self.s.sets.awake_set.sims[i];
            let rotation = v.delta_rot * body.rotation;
            let origin = body.com().to_dvec3().offset(start);
            let mut cursor = body.head;
            let mut fraction = 1.;
            while let Some(id) = cursor {
                let sh = self.s.shape(id)?;
                cursor = sh.next;
                let d = sh.data();
                if d.is_sensor || d.shape.is_concave() || d.shape.is_empty() {
                    continue;
                }
                let ta = Transform3 {
                    p: rotation.rotate(d.local_transform.p - body.center),
                    q: rotation * d.local_transform.q,
                };
                let bb = d.shape.compute_aabb(ta);
                let area = Aabb3::from_f64_offset(
                    bb.union(Aabb3::new(bb.min + delta, bb.max + delta)),
                    origin,
                );
                let mut error = None;
                let mut test = |j| {
                    let other = self.s.by_index(j);
                    let dc = other.data();
                    let Ok(slot) = self.s.slot(other.owner) else {
                        return;
                    };
                    if slot.body_type() != BodyType::Static
                        || dc.is_sensor
                        || !dc.filter.matches(d.filter)
                        || self.s.ignored.contains(body.id, other.owner)
                        || self
                            .broad
                            .suppressed
                            .binary_search(&sorted(body.id, other.owner))
                            .is_ok()
                    {
                        return;
                    }
                    let (a, b) = if sh.id < other.id {
                        (sh, other)
                    } else {
                        (other, sh)
                    };
                    if !filter.should_collide(
                        a.id,
                        a.owner,
                        a.data().user_data,
                        b.id,
                        b.owner,
                        b.data().user_data,
                    ) {
                        return;
                    }
                    let tb = relative_instance(self.s.sim(slot), dc, origin);
                    geom::visit_pivot_hits_3d(
                        &d.shape,
                        ta,
                        delta,
                        Vec3::ZERO,
                        Vec3::ZERO,
                        &dc.shape,
                        tb,
                        Vec3::ZERO,
                        Vec3::ZERO,
                        fraction,
                        mode,
                        |h| {
                            if delta.dot(h.contact_normal) >= 0. || h.fraction >= fraction {
                                return;
                            }
                            if let Some(hook) = hooks {
                                let edit = match SolverContact3d::new(
                                    a,
                                    b,
                                    if a.id == id {
                                        -h.contact_normal
                                    } else {
                                        h.contact_normal
                                    },
                                    h.separation,
                                    self.combiners,
                                ) {
                                    Ok(e) => e,
                                    Err(e) => {
                                        error = Some(e);
                                        return;
                                    }
                                };
                                match self.broad.hook_cache.apply(
                                    hook,
                                    edit,
                                    0,
                                    self.s.passage.get(edit.shapes),
                                ) {
                                    Ok(e) if !e.enabled => return,
                                    Err(e) => {
                                        error = Some(e);
                                        return;
                                    }
                                    _ => (),
                                }
                            }
                            fraction = h.fraction;
                        },
                    );
                };
                self.inactive
                    .committed()
                    .query_aabb_with(area, d.filter, mode, &mut test);
                for plane in &self.s.ids.planes {
                    test(plane.index);
                }
                self.s.chunks.visit(area, d.filter, mode, test);
                if let Some(e) = error {
                    return Err(e);
                }
            }
            if fraction < 1. {
                self.broad.ccd.states[i].delta_pos = start + delta * fraction;
            }
        }
        Ok(())
    }

    fn commit_hit(&mut self, hit: SweepHit, b: &BodySim3d<P>, v: &mut BodyState3d) -> Res {
        #[cfg(feature = "articulation")]
        if let Some(link) = hit.link {
            (v.delta_pos, v.delta_rot) = hit.motion;
            if hit.capped {
                return Ok(());
            }
            let n = hit.normal.normalize_or_zero();
            if n == Vec3::ZERO {
                return Ok(());
            }
            let p = b.com().add_f32(v.delta_pos + hit.lever);
            let (velocity, other_mass) = self.s.trees.ccd_response(link, p, n)?;
            let speed = (v.lin_vel + v.ang_vel.cross(hit.lever) - velocity).dot(n);
            let rigid = BodySim3d {
                rotation: v.delta_rot * b.rotation,
                ..*b
            }
            .rigid(self.s.slot(b.id)?.locked_axes().0);
            let linear = product(rigid.inv_mass, n);
            let axis = hit.lever.cross(n);
            let angular = rigid.inv_i.mul_vec3(axis);
            let mass = other_mass + linear.dot(n) + angular.dot(axis);
            if speed > 0. && mass > 0. {
                let bounce = if speed > self.s.config.restitution_threshold {
                    hit.bounce
                } else {
                    0.
                };
                let impulse = (1. + bounce) * speed / mass;
                self.apply_articulation_link_impulse(link, p, n * impulse, Vec3::ZERO)?;
                v.lin_vel -= linear * impulse;
                v.ang_vel -= angular * impulse;
            }
            return Ok(());
        }
        let target = self.s.shape(hit.key.1)?.owner;
        let mut slot = self.s.slot(target)?;
        let other = if slot.body_type() == BodyType::Dynamic {
            if slot.set_index >= FIRST_SLEEPING_SET {
                self.wake_body(target)?;
                slot = self.s.slot(target)?;
                let n = self.s.sets.awake_set.sims.len();
                self.broad.ccd.states.resize(n, BodyState3d::default());
                self.broad.ccd.hits.resize(n, Ok(None));
                self.broad.ccd.carried_bodies.resize(n, false);
                self.broad.ccd.clamped.resize(n, false);
                self.broad.ccd.versions.resize(n, 0);
                self.broad.ccd.solid_time.resize(n, 1.);
                self.broad.ccd.pushes.resize(n, None);
            }
            let j = slot.local_index as usize;
            if self.broad.ccd.clamped[j] {
                // A versioned recast sees the stopped endpoint as immovable.
                None
            } else {
                self.broad.ccd.clamped[j] = true;
                self.broad.ccd.versions[j] += 1;
                self.broad.ccd.solid_time[j] = hit.time;
                Some(&mut self.broad.ccd.states[j])
            }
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
            self.broad.ccd.solid_time[self.s.slot(b.id)?.local_index as usize] = hit.time;
            self.commit_hit(hit, b, v)?;
            if hit.carry != Vec3::ZERO && hit.time < 1. {
                if let Some(stop) = self.search_ordered(b, v, filter, hooks, Some(&hit))? {
                    self.commit_hit(stop, b, v)?;
                } else {
                    v.delta_pos += hit.carry;
                }
            }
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
            versions: &self.broad.ccd.versions,
            cutoffs: &self.broad.ccd.solid_time,
            finals: &self.broad.ccd.states,
            suppressed: &self.broad.suppressed,
            filter,
            combiners: self.combiners,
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
fn sample_path(path: &[(Vec3, Quat)], index: usize, t: f32, d: Vec3, rot: Quat) -> (Vec3, Quat) {
    if path.is_empty() {
        return (
            d * t,
            rotate_by(Quat::IDENTITY, turn(Quat::IDENTITY, rot), t),
        );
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
    (p + (end - p) * alpha, rotate_by(q, turn(q, rot), alpha))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn slop_tracks_opposite_corner_across_rotation() {
        let box_shape = Shape3d::Box(Box3d::try_new(Vec3::new(1., 0.1, 0.1)).unwrap());
        let still = (Vec3::ZERO, Quat::IDENTITY);
        let crossing = |angle, drop| {
            fraction_plus_slop(
                (0., still, still),
                ::core::iter::once((
                    1.,
                    (-Vec3::Y * drop, Quat::from_axis_angle(Vec3::Z, angle)),
                    still,
                )),
                Vec3::Y,
                Vec3::ZERO,
                Vec3::ZERO,
                Some(Support {
                    shape: &box_shape,
                    arm: Vec3::ZERO,
                    base: Quat::from_axis_angle(Vec3::Z, -0.6),
                }),
                0.005,
            )
        };
        // The original low corner rises away. Only the opposite corner
        // crosses the budget as the box rotates through horizontal.
        let t = crossing(0.7, 0.53);
        assert!((0.86..0.95).contains(&t), "{t}");
        // Tangential/separating linear motion never triggers a false crossing.
        assert_eq!(crossing(0., -0.01), 1.);
        assert_eq!(crossing(0., 0.), 1.);
    }
}
