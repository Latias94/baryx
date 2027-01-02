//! Swept bounds, time of impact, and ordered publication of continuous contacts.
use super::{
    query::{instance, relative_instance},
    solver::Scratch,
    *,
};

use ::core::cmp::Reverse;
use alloc::collections::BinaryHeap;

mod carried;
mod carried_fast;
#[cfg(test)]
mod hook_regressions;
mod pipeline;
#[cfg(test)]
mod reentry_tests;
mod response;
mod search;
mod static_sweep;
#[cfg(test)]
mod static_tests;
#[cfg(test)]
mod tests;
mod toi;

use pipeline::sample_path;
pub(in crate::world) use static_sweep::CompoundRotBasis;
use toi::*;
pub(super) use toi::{path_threshold, rotation_radius, sweep_threshold, turn};

#[inline]
pub(in crate::world) fn is_concave_terrain(shape: &Shape3d) -> bool {
    matches!(
        shape.baked(),
        Shape3d::TriMesh(_) | Shape3d::HeightField(_) | Shape3d::Voxels(_)
    )
}

#[derive(Clone, Copy)]
pub(super) enum SensorLeg {
    Initial,
    Wake(BodyId),
    Slide(BodyId),
    Projection,
}

// Casts identify triangles. Discrete grid manifolds identify their parent cells.
pub(super) fn contact_subshape(target: &Shape3d, primitive: u32) -> u32 {
    match target.baked() {
        Shape3d::Voxels(_) => primitive / 12,
        Shape3d::HeightField(_) => primitive / 2,
        _ => primitive,
    }
}

fn sweep_patch(
    cache: &hooks::HookCache,
    contact: &SolverContact3d,
    target: &Shape3d,
    primitive: u32,
) -> usize {
    if !target.is_concave() {
        return 0;
    }
    // Reserve the first eight keys for aggregate discrete patches. Keep the raw
    // primitive key for unclustered casts, including different sides of one cell.
    cache
        .mesh_sweep_patch(contact)
        .unwrap_or(8 + primitive as usize)
}

const MAX_CCD_RECASTS_PER_BODY: u8 = 4;
const CCD_BLOCK: usize = 64;
const LINEAR_TARGETS: usize = 16;

#[derive(Clone, Copy)]
pub(super) struct ImpactSeed {
    pub source: BodyId,
    pub shapes: [ShapeId; 2],
    pub bodies: [BodyId; 2],
    pub hit: Option<(f32, f32)>,
}
impl From<CcdImpact> for ImpactSeed {
    fn from(i: CcdImpact) -> Self {
        Self {
            source: i.source,
            shapes: i.shapes,
            bodies: i.bodies,
            hit: i.hit,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct CcdImpact {
    pub source: BodyId,
    pub shapes: [ShapeId; 2],
    pub bodies: [BodyId; 2],
    pub hit: Option<(f32, f32)>,
    pub impulse: ContactImpulse3d,
}

type StaticResult = (f32, Res<[Option<ImpactSeed>; 2]>);

#[derive(Default)]
pub(super) struct CcdScratch {
    moving: MovingShapes,
    states: Vec<BodyState3d>,
    hits: Vec<Res<Option<SweepHit>>>,
    // Same dense indices as the finalize proxies. A tangent recast can add a second impact.
    static_impacts: Vec<StaticResult>,
    pub(in crate::world) static_candidates: Vec<usize>,
    pub(in crate::world) static_mask: Vec<u8>,
    static_sparse_states: Vec<BodyState3d>,
    order: BinaryHeap<Reverse<SweepOrder>>,
    clamped: Vec<bool>,
    solid_time: Vec<f32>,
    bends: Vec<Option<pipeline::Bend>>,
    moving_sensors: Vec<Bvh4Leaf3d>,
    sensor_roots: Vec<Bvh4Leaf3d>,
    sensor_tree: Bvh4Tree3d,
    sensor_build: Bvh4BuildScratch3d,
    sensor_candidates: Vec<ShapeId>,
    versions: Vec<u32>,
    #[cfg(feature = "articulation")]
    tree_versions: Vec<u32>,
    pub(super) ordered_sources: Vec<usize>,
    recasts: Vec<usize>,
    recast_count: Vec<u8>,
    pushes: Vec<Option<SweepHit>>,
    passed: Vec<(ShapeId, ShapeId)>,
    carried: carried::CarriedFrontier,
}

#[derive(Clone, Copy)]
struct PreparedShape {
    id: ShapeId,
    filter: CollisionFilter,
    bounds: Aabb3,
    local_bounds: Aabb3,
    travel: f32,
    kinematic: bool,
    bullet: bool,
}

#[derive(Clone, Copy, Default)]
struct PreparedBody {
    entry: Option<PreparedShape>,
    multi: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MovingTargets {
    Dynamic,
    Kinematic,
    Both,
}

#[derive(Default)]
struct MovingShapes {
    bullet_filter: CollisionFilter,
    bullet_bounds: Option<Aabb3>,
    moving_kinematic_bounds: Option<Aabb3>,
    near_kinematic: Vec<bool>,
    kinematic_leaves: Vec<Bvh4Leaf3d>,
    linear_dynamics: Vec<u32>,
    leaves: Vec<Bvh4Leaf3d>,
    local_bounds: Vec<Aabb3>,
    targets: Vec<(u32, f32)>,
    prepared: Vec<PreparedBody>,
    tree: Bvh4Tree3d,
    build: Bvh4BuildScratch3d,
    by_shape: Vec<usize>,
    reuse: Option<SweepInflation>,
    tree_ready: bool,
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

// The rounded fixture origin is only an anchor. Both fixtures can have
// nonzero residuals even when their world positions coincide.
fn sweep_frame<P: WorldPos3>(body: &BodySim3d<P>, shape: &ShapeDesc3d) -> (DVec3, Transform3) {
    let origin = instance(body, shape);
    (origin, relative_instance(body, shape, origin))
}

// Match the pivot radius, turns and summation order used by search.
pub(super) fn sampled_travel<P: WorldPos3>(
    body: &BodySim3d<P>,
    d: &ShapeDesc3d,
    path: &[Pose],
) -> f32 {
    let (_, start) = sweep_frame(body, d);
    let arm = body.rotation.rotate(d.local_transform.p - body.center);
    sweep_path::<false>(&d.shape, start, arm, path.iter().copied(), |spin| {
        rotation_radius(body, d, spin)
    })
    .travel
}
// Each solver increment takes the short rotation arc. The rotated shape at
// both endpoints bounds the chord of every point. For a point at radius r,
// the sagitta is at most r * sin(half_angle)^2 for angles up to pi.
fn swept_points<P: WorldPos3>(
    body: &BodySim3d<P>,
    d: &ShapeDesc3d,
    start: Transform3,
    arm: Vec3,
    path: impl Iterator<Item = Pose>,
) -> SweptShape {
    sweep_path::<true>(&d.shape, start, arm, path, |spin| {
        rotation_radius(body, d, spin)
    })
}

// Eligibility needs only the arc length. Use the same radius and accumulation
// as the full search without building each intermediate oriented bound.
fn sweep_path<const BOUNDS: bool>(
    shape: &Shape3d,
    start: Transform3,
    arm: Vec3,
    path: impl Iterator<Item = Pose>,
    radius: impl Fn(Vec3) -> f32,
) -> SweptShape {
    let base = if BOUNDS {
        shape.compute_aabb(start)
    } else {
        Aabb3::new(Vec3::ZERO, Vec3::ZERO)
    };
    let mut out = SweptShape {
        bounds: base,
        travel: 0.,
    };
    let (mut p, mut q, mut previous) = (Vec3::ZERO, Quat::IDENTITY, base);
    let mut local = base;
    let sphere_at_pivot = sphere_at_pivot(shape, arm);
    let mut total_angle = 0.;
    for (next, rotation) in path {
        let mut pad = 0.;
        if !sphere_at_pivot && rotation != q {
            let spin = turn(q, rotation);
            let angle = spin.length();
            let r = radius(q.inv_rotate(spin));
            if r > 0. {
                total_angle += angle;
            }
            if BOUNDS {
                let arc = rotation * q.conjugate();
                let sin2 = Vec3::new(arc.x, arc.y, arc.z).length_squared();
                let offset = rotation.rotate(arm) - arm;
                local = shape.compute_aabb(Transform3 {
                    p: start.p + offset,
                    q: rotation * start.q,
                });
                pad = r * (sin2 + 8. * f32::EPSILON);
            }
            out.travel += r * angle;
        }
        if BOUNDS {
            let endpoint = Aabb3::new(local.min + next, local.max + next);
            let span = previous.union(endpoint);
            let pad = Vec3::splat(pad);
            out.bounds = out.bounds.union(Aabb3::new(span.min - pad, span.max + pad));
            previous = endpoint;
        }
        out.travel += (next - p).length();
        (p, q) = (next, rotation);
    }
    // Keep the large-arc eligibility guard in cached and uncached searches.
    if total_angle >= 0.25 && !shape.is_concave() {
        out.travel = max_f32(out.travel, sweep_threshold(shape));
    }
    out
}

// For an unrotated local box every corner satisfies |arm + v| <= |arm| + h.
// Bound each cross product component by the sum of its absolute products.
// The rounded products, sums of squares and sqrt are monotone in these
// nonnegative operands. Use the same normalized axis and TwoSum correction
// as ccd::rotation_radius, including its zero-axis full-radius fallback.
pub(super) fn box_radius_bound(center: Vec3, offset: Vec3, h: Vec3, axis: Vec3) -> f32 {
    let arm = offset - center;
    let r = arm.abs() + h;
    let bound = if axis == Vec3::ZERO {
        r
    } else {
        Vec3::new(
            axis.y * r.z + axis.z * r.y,
            axis.z * r.x + axis.x * r.z,
            axis.x * r.y + axis.y * r.x,
        )
    };
    // Use the full oracle for centered boxes (which have their own four-corner
    // path) and whenever the squared norm is outside the normal range.
    let squared = bound.length_squared();
    if arm == Vec3::ZERO || !squared.is_normal() {
        return f32::INFINITY;
    }
    let radius = sqrt_f32(squared);
    let back = arm - offset;
    let residual = (offset - (arm - back)) - (center + back);
    if residual == Vec3::ZERO {
        radius
    } else {
        (radius + residual.length()).next_up()
    }
}

impl SweptShape {
    // Apply the same clearance test during dispatch and search. An unrelated
    // fast mover staging a static pass must not change a resting contact.
    #[allow(clippy::too_many_arguments)]
    fn can_cross(
        &self,
        a: &Shape3d,
        ta: Transform3,
        b: &Shape3d,
        tb: Transform3,
        slop: f32,
        mode: SimdMode,
        check_mesh_bvh: bool,
    ) -> bool {
        // A persistent box overlap deeper than every point's travel cannot
        // separate and re-enter. The discrete solver owns that overlap.
        if ta.q == Quat::IDENTITY
            && tb.q == Quat::IDENTITY
            && let (Shape3d::Box(a), Shape3d::Box(b)) = (a.baked(), b.baked())
            && min_component(a.half_extents + b.half_extents - (ta.p - tb.p).abs()) > self.travel
        {
            return false;
        }
        // Padded proxies may touch while the complete sweep stays within slop.
        let bounds = b.compute_aabb(tb);
        let overlap = (self.bounds.max - bounds.min).min(bounds.max - self.bounds.min);
        if min_component(overlap) <= penetration_budget(a, b, slop) {
            return false;
        }
        if !check_mesh_bvh && matches!(b.baked(), Shape3d::TriMesh(_)) {
            return true;
        }
        // Large concave static shapes (terrains, level meshes, voxel worlds) have
        // a single giant world AABB. Reject swept paths in open space before staging
        // continuous sweeps or allocating mesh-search scratch.
        let local_area = |bounds: Aabb3| {
            let (lo, hi) = if tb.q == Quat::IDENTITY {
                (bounds.min - tb.p, bounds.max - tb.p)
            } else {
                let iq = tb.q.conjugate();
                let c = bounds.center();
                let he = (bounds.max - bounds.min) * 0.5;
                let lc = iq.rotate(c - tb.p);
                let m = Mat3::from_quat(iq);
                let ext = m.x_axis.abs() * he.x + m.y_axis.abs() * he.y + m.z_axis.abs() * he.z;
                (lc - ext, lc + ext)
            };
            let scale = lo.abs().max(hi.abs()).dot(Vec3::splat(1.)) + 1.;
            let pad = Vec3::splat(16. * f32::EPSILON * scale);
            Aabb3::new(lo - pad, hi + pad)
        };
        match b.baked() {
            Shape3d::TriMesh(mesh) => mesh.overlaps_local_aabb(local_area(self.bounds), mode),
            Shape3d::HeightField(hf) => hf.overlaps_local_aabb(local_area(self.bounds), mode),
            Shape3d::Voxels(voxels) => voxels.overlaps_local_aabb(local_area(self.bounds), mode),
            _ => true,
        }
    }
}

impl<P: WorldPos3> State<P> {
    // Avoid staging a whole static pass for free flight or tangential travel.
    // Keep the original core sweep for thin walls and initially fast movers.
    pub(super) fn static_sweep_candidate<'a>(
        &self,
        tree: &Bvh4Tree3d,
        solver: &Scratch,
        i: usize,
        mut shapes: impl Iterator<Item = Res<&'a ShapeSlot3d>>,
    ) -> bool {
        let b = &self.sets.awake_set.sims[i];
        let v = &self.sets.awake_set.states[i];
        let is_bullet = self
            .slot(b.id)
            .is_ok_and(|slot| slot.flags() & body_flags::IS_BULLET != 0);
        let path = solver.path(i);
        let end = [(v.delta_pos, v.delta_rot)];
        let points = if path.is_empty() { &end[..] } else { path };
        let static_root = tree.root_bounds();
        let no_planes_or_chunks = self.ids.planes.is_empty() && self.chunks.entries.is_empty();
        shapes.any(|child| {
            let Ok(sh) = child else { return true };
            let d = sh.data();
            if d.is_sensor || d.shape.is_empty() {
                return false;
            }
            let core = sweep_threshold(&d.shape);
            let (origin, ta) = sweep_frame(b, d);
            let arm = b.rotation.rotate(d.local_transform.p - b.center);
            let swept = swept_points(b, d, ta, arm, points.iter().copied());
            let area = Aabb3::from_f64_offset(swept.bounds, origin);
            if no_planes_or_chunks && !area.intersects(static_root) {
                return false;
            }
            if solver.fast_translation(i, v.delta_pos, core) || swept.travel >= core {
                return true;
            }
            if self.ids.planes.iter().any(|plane| {
                let target = self.by_index(plane.index);
                let other = target.data();
                d.filter.matches(other.filter)
                    && !other.is_sensor
                    && self
                        .slot(target.owner)
                        .is_ok_and(|slot| planes::intersects(self.sim(slot), other, area, 0.))
            }) {
                return true;
            }
            let mode = self.config.simd_mode;
            let mut candidate = false;
            tree.query_aabb_with(area, d.filter, mode, |j| {
                let target = self.by_index(j);
                let other = target.data();
                if candidate || other.is_sensor {
                    return;
                }
                if !is_bullet && path.is_empty() && is_concave_terrain(&other.shape) {
                    return;
                }
                let Ok(slot) = self.slot(target.owner) else {
                    candidate = true;
                    return;
                };
                let tb = relative_instance(self.sim(slot), other, origin);
                candidate = swept.can_cross(
                    &d.shape,
                    ta,
                    &other.shape,
                    tb,
                    self.config.linear_slop,
                    mode,
                    true,
                );
            });
            if !candidate {
                self.chunks
                    .visit(area, d.filter, mode, |_| candidate = true);
            }
            candidate
        })
    }
}

impl CcdScratch {
    #[cfg(test)]
    pub(super) fn sensor_scratch(&self) -> (usize, usize, usize, usize) {
        (
            self.moving_sensors.len(),
            self.sensor_roots.len(),
            self.sensor_candidates.len(),
            self.sensor_candidates.capacity(),
        )
    }
    // Sleeping and waking swap dense slots. Hook order follows stable body handles.
    pub(in crate::world) fn prepare_general(&mut self, n: usize) {
        self.versions.clear();
        self.versions.resize(n, 0);
        self.bends.clear();
        self.bends.resize(n, None);
        self.solid_time.clear();
        self.solid_time.resize(n, 1.);
    }
    pub(super) fn order_sources<P>(&mut self, sims: &[BodySim3d<P>]) {
        self.ordered_sources.clear();
        self.ordered_sources.extend(0..sims.len());
        self.ordered_sources.sort_unstable_by_key(|&i| sims[i].id);
    }

    // When one body exhausts its recast budget, halt only that body at the
    // certified frontier so unrelated free trajectories keep advancing.
    fn stop_recasts(&mut self, i: usize, frontier: f32, path: &[(Vec3, Quat)]) {
        self.clamp_free(i, frontier, path);
        self.hits[i] = Ok(None);
    }
    fn clamp_free(&mut self, i: usize, frontier: f32, path: &[(Vec3, Quat)]) {
        if self.clamped[i] {
            return;
        }
        let index = if path.is_empty() {
            1
        } else {
            ((frontier * path.len() as f32) as usize + 1).min(path.len())
        };
        let v = &mut self.states[i];
        (v.delta_pos, v.delta_rot) = sample_path(path, index, frontier, v.delta_pos, v.delta_rot);
        self.solid_time[i] = frontier;
        self.clamped[i] = true;
        self.versions[i] += 1;
    }
    fn allow_recast(&mut self, i: usize) -> bool {
        if self.recast_count[i] >= MAX_CCD_RECASTS_PER_BODY {
            self.hits[i] = Ok(None);
            return false;
        }
        self.recast_count[i] += 1;
        true
    }

    // After publication swaps the buffers these are the Relax predictions.
    pub(super) fn predicted(&self, i: usize) -> BodyState3d {
        self.states[i]
    }

    fn enqueue(&mut self, hit: SweepHit, i: usize, secondary: bool) {
        self.order
            .push(hit.order(i, secondary, self.recast_count[i]));
    }

    pub(super) fn reserve(&mut self, bodies: usize, shapes: usize) -> Res {
        reserve(&mut self.states, bodies)?;
        reserve(&mut self.hits, bodies)?;
        reserve(&mut self.static_impacts, bodies)?;
        reserve(&mut self.static_candidates, bodies)?;
        reserve(&mut self.static_mask, bodies)?;
        reserve(&mut self.static_sparse_states, bodies)?;
        reserve(&mut self.clamped, bodies)?;
        reserve(&mut self.solid_time, bodies)?;
        reserve(&mut self.bends, bodies)?;
        reserve(&mut self.versions, bodies)?;
        reserve(&mut self.ordered_sources, bodies)?;
        reserve(&mut self.recasts, shapes)?;
        reserve(&mut self.recast_count, bodies)?;
        reserve(&mut self.moving.near_kinematic, bodies)?;
        reserve(&mut self.moving.kinematic_leaves, shapes)?;
        reserve(&mut self.moving.linear_dynamics, shapes)?;
        reserve(&mut self.pushes, bodies)?;
        self.carried.reserve(bodies, shapes)?;
        reserve(&mut self.moving_sensors, shapes)?;
        reserve(&mut self.sensor_roots, bodies)?;
        reserve(&mut self.sensor_candidates, shapes)?;
        reserve(&mut self.moving.leaves, shapes)?;
        reserve(&mut self.moving.local_bounds, shapes)?;
        reserve(&mut self.moving.targets, shapes)?;
        reserve(&mut self.moving.prepared, bodies)?;
        reserve(&mut self.moving.by_shape, shapes)?;
        self.order
            .try_reserve(
                bodies
                    .saturating_mul(1 + usize::from(MAX_CCD_RECASTS_PER_BODY))
                    .saturating_sub(self.order.len()),
            )
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        reserve(&mut self.passed, shapes)?;
        Ok(())
    }
}
impl MovingShapes {
    fn clear(&mut self) {
        self.bullet_filter = CollisionFilter::NONE;
        self.bullet_bounds = None;
        self.by_shape.clear();
        self.leaves.clear();
        self.local_bounds.clear();
        self.near_kinematic.clear();
        self.kinematic_leaves.clear();
        self.linear_dynamics.clear();
        self.targets.clear();
        self.moving_kinematic_bounds = None;
        self.reuse = None;
        self.tree_ready = false;
    }

    // Every matching fixture pair also matches the OR of the two sets.
    // Keep the complete index for prescribed motion (including a stationary
    // support that may initiate a carry), wakes and mutable tree targets.
    fn needs_index<P: WorldPos3>(&mut self, s: &State<P>, sleeping: &Bvh4Tree3d) -> Res<bool> {
        let mut dynamics = CollisionFilter::NONE;
        let mut prescribed = CollisionFilter::NONE;
        for b in &s.sets.awake_set.sims {
            let slot = s.slot(b.id)?;
            let kinematic = slot.body_type() == BodyType::Kinematic;
            let bullet = slot.flags() & body_flags::IS_BULLET != 0;
            let mut next = b.head;
            while let Some(id) = next {
                let shape = s.shape(id)?;
                next = shape.next;
                let d = shape.data();
                if d.is_sensor || d.shape.is_empty() {
                    continue;
                }
                let aggregate = if kinematic {
                    &mut prescribed
                } else {
                    &mut dynamics
                };
                aggregate.memberships |= d.filter.memberships;
                aggregate.filters |= d.filter.filters;
                if bullet && !kinematic {
                    self.bullet_filter.memberships |= d.filter.memberships;
                    self.bullet_filter.filters |= d.filter.filters;
                }
            }
        }
        #[cfg(feature = "articulation")]
        if !s.trees.is_empty() {
            return Ok(true);
        }
        Ok(prescribed.matches(dynamics)
            || (s.config.enable_dynamic_ccd
                && (self.bullet_filter.matches(dynamics)
                    || self.bullet_filter.matches(sleeping.root_filter()))))
    }

    fn prepare<P: WorldPos3>(
        &mut self,
        s: &State<P>,
        solver: &Scratch,
        committed: Option<&Bvh4Tree3d>,
        scheduler: &dyn TaskScheduler,
    ) -> Res {
        let awake = &s.sets.awake_set;
        let committed = committed.filter(|tree| tree.leaf_count() > LINEAR_TARGETS);
        let mut inflation = SweepInflation::default();
        self.by_shape.resize(s.shapes.len(), usize::MAX);

        let mut push_shape = |p: PreparedShape, inflation: &mut SweepInflation| {
            if p.kinematic && p.travel > 0. {
                self.moving_kinematic_bounds = Some(
                    self.moving_kinematic_bounds
                        .map_or(p.bounds, |a| a.union(p.bounds)),
                );
            }
            if p.bullet && !p.kinematic {
                self.bullet_bounds =
                    Some(self.bullet_bounds.map_or(p.bounds, |a| a.union(p.bounds)));
            }
            if !p.kinematic {
                // Prescribed motion always has its own swept leaves; keep kinematic
                // entries at usize::MAX so committed-tree reuse never double-visits them.
                self.by_shape[p.id.index as usize] = self.targets.len();
                if committed.is_some() {
                    // Include each child's full rotational path. Expanding the
                    // search by the maximum excursion covers every child of a
                    // shared start proxy, including a closed orbit.
                    inflation.include(s.bounds(s.by_index(p.id.index)), p.bounds);
                }
            }
            let leaf = Bvh4Leaf3d {
                bounds: p.bounds,
                leaf_id: self.targets.len() as u32,
                tie_key: p.id.raw(),
                filter: p.filter,
            };
            if p.kinematic {
                self.kinematic_leaves.push(leaf);
            }
            self.leaves.push(leaf);
            self.local_bounds.push(p.local_bounds);
            self.targets.push((p.id.index, p.travel));
        };

        let compute_shape = |b: &BodySim3d<P>,
                             v: BodyState3d,
                             path: &[Pose],
                             kinematic: bool,
                             bullet: bool,
                             sh: &ShapeSlot3d|
         -> Option<PreparedShape> {
            let d = sh.data();
            if d.is_sensor || d.shape.is_empty() {
                return None;
            }
            let (origin, start) = sweep_frame(b, d);
            let arm = b.rotation.rotate(d.local_transform.p - b.center);
            let single = [(v.delta_pos, v.delta_rot)];
            let points = if path.is_empty() { &single[..] } else { path };
            let swept = swept_points(b, d, start, arm, points.iter().copied());
            let bounds = Aabb3::from_f64_offset(swept.bounds, origin);
            if !bounds.min.is_finite() || !bounds.max.is_finite() {
                return None;
            }
            Some(PreparedShape {
                id: sh.id,
                filter: d.filter,
                bounds,
                local_bounds: swept.bounds,
                travel: swept.travel,
                kinematic,
                bullet,
            })
        };

        if awake.sims.len() >= 256 && scheduler.worker_count() > 1 {
            self.prepared
                .resize(awake.sims.len(), PreparedBody::default());
            for_each_dense_chunk(
                &mut self.prepared,
                CCD_BLOCK,
                TaskKind::ContinuousCcd,
                scheduler,
                |base, chunk| {
                    for (k, out) in chunk.iter_mut().enumerate() {
                        let i = base + k;
                        *out = PreparedBody::default();
                        let v = awake.states[i];
                        if v.flags != 0 {
                            continue;
                        }
                        let b = &awake.sims[i];
                        let Some(head) = b.head else {
                            continue;
                        };
                        let sh = s.by_index(head.index);
                        if sh.next.is_some() {
                            out.multi = true;
                            continue;
                        }
                        let Ok(slot) = s.slot(b.id) else {
                            continue;
                        };
                        let kinematic = slot.body_type() == BodyType::Kinematic;
                        let bullet = slot.flags() & body_flags::IS_BULLET != 0;
                        out.entry = compute_shape(b, v, solver.path(i), kinematic, bullet, sh);
                    }
                },
            )?;
            // Deterministic reduction in awake body order (100% worker-count invariant).
            for i in 0..awake.sims.len() {
                let item = self.prepared[i];
                if item.multi {
                    let b = &awake.sims[i];
                    let slot = s.slot(b.id)?;
                    let kinematic = slot.body_type() == BodyType::Kinematic;
                    let bullet = slot.flags() & body_flags::IS_BULLET != 0;
                    let v = awake.states[i];
                    let path = solver.path(i);
                    let mut cursor = b.head;
                    while let Some(id) = cursor {
                        let sh = s.shape(id)?;
                        cursor = sh.next;
                        if let Some(p) = compute_shape(b, v, path, kinematic, bullet, sh) {
                            push_shape(p, &mut inflation);
                        }
                    }
                } else if let Some(p) = item.entry {
                    push_shape(p, &mut inflation);
                }
            }
        } else {
            for (i, b) in awake.sims.iter().enumerate() {
                let slot = s.slot(b.id)?;
                let kinematic = slot.body_type() == BodyType::Kinematic;
                let bullet = slot.flags() & body_flags::IS_BULLET != 0;
                let v = awake.states[i];
                if v.flags != 0 {
                    continue;
                }
                let path = solver.path(i);
                let mut cursor = b.head;
                while let Some(id) = cursor {
                    let sh = s.shape(id)?;
                    cursor = sh.next;
                    if let Some(p) = compute_shape(b, v, path, kinematic, bullet, sh) {
                        push_shape(p, &mut inflation);
                    }
                }
            }
        }
        if self.leaves.len() > LINEAR_TARGETS {
            if committed.is_some_and(|tree| !solver.tracks.bullets || inflation.fits_tree(tree)) {
                self.reuse = Some(inflation);
            } else if solver.tracks.bullets {
                self.tree
                    .try_rebuild_sah_with_scratch(&self.leaves, &mut self.build)?;
                self.tree_ready = true;
            }
        }
        // Even a large compound can have too few committed roots for reuse.
        // Collect dynamic indices once instead of crossing every wall with every wall.
        if self.reuse.is_none() && !self.tree_ready {
            for (i, &(shape, _)) in self.targets.iter().enumerate() {
                if self.by_shape[shape as usize] != usize::MAX {
                    self.linear_dynamics.push(i as u32);
                }
            }
        }
        Ok(())
    }

    // Reverse the same swept-index query used by forward searches. A rotating
    // compound contributes individual leaves, never the empty space between them.
    fn mark_near_kinematic<P: WorldPos3>(
        &mut self,
        s: &State<P>,
        solver: &Scratch,
        awake: &Bvh4Tree3d,
        scheduler: &dyn TaskScheduler,
    ) -> Res {
        let mut near = ::core::mem::take(&mut self.near_kinematic);
        let len = s.sets.awake_set.sims.len();
        near.clear();
        near.resize(len, false);
        if self.kinematic_leaves.is_empty() {
            self.near_kinematic = near;
            return Ok(());
        }
        const DIRECT_WALL_CAP: usize = 32;
        if self.kinematic_leaves.len() <= DIRECT_WALL_CAP
            && len >= 128
            && scheduler.worker_count() > 1
        {
            #[derive(Clone, Copy)]
            struct WallEntry {
                bounds: Aabb3,
                filter: CollisionFilter,
                wall: u32,
                travel: f32,
                slot: BodySlot,
                arm: Vec3,
                single_arc: bool,
                cube: Option<Box3d>,
            }
            let mut walls = [None; DIRECT_WALL_CAP];
            let mut wall_count = 0usize;
            let mut all_kin_bounds = Aabb3::EMPTY;
            for leaf in &self.kinematic_leaves {
                let (wall, travel) = self.targets[leaf.leaf_id as usize];
                let target = s.by_index(wall);
                let slot = s.slot(target.owner)?;
                let sim = s.sim(slot);
                let d = target.data();
                let arm = sim.rotation.rotate(d.local_transform.p - sim.center);
                let single_arc = solver.path(slot.local_index as usize).is_empty();
                let cube = match d.shape.baked() {
                    Shape3d::Box(c) => Some(*c),
                    _ => None,
                };
                all_kin_bounds = all_kin_bounds.union(leaf.bounds);
                walls[wall_count] = Some(WallEntry {
                    bounds: leaf.bounds,
                    filter: leaf.filter,
                    wall,
                    travel,
                    slot,
                    arm,
                    single_arc,
                    cube,
                });
                wall_count += 1;
            }
            let walls = &walls[..wall_count];
            let sims = &s.sets.awake_set.sims;
            let by_shape = &self.by_shape;
            let leaves = &self.leaves;
            let local_bounds = &self.local_bounds;
            for_each_dense_chunk(
                &mut near,
                CCD_BLOCK,
                TaskKind::ContinuousCcd,
                scheduler,
                |base, chunk| {
                    for (k, flag) in chunk.iter_mut().enumerate() {
                        let b = &sims[base + k];
                        let mut cursor = b.head;
                        let mut hit = false;
                        while let Some(id) = cursor {
                            let sh = s.by_index(id.index);
                            cursor = sh.next;
                            let idx = by_shape[id.index as usize];
                            if idx == usize::MAX {
                                continue;
                            }
                            let dyn_leaf = leaves[idx];
                            if !dyn_leaf.bounds.intersects(all_kin_bounds) {
                                continue;
                            }
                            let bounds = local_bounds[idx];
                            for entry in walls.iter().flatten() {
                                if !dyn_leaf.bounds.intersects(entry.bounds)
                                    || !dyn_leaf.filter.matches(entry.filter)
                                {
                                    continue;
                                }
                                if let Some(cube) = entry.cube {
                                    let target = s.by_index(entry.wall);
                                    let wsim = s.sim(entry.slot);
                                    let wv = s.state(entry.slot);
                                    let origin = instance(b, sh.data());
                                    let tb = relative_instance(wsim, target.data(), origin);
                                    if box_wall_disjoint(
                                        cube,
                                        tb,
                                        bounds,
                                        entry.travel,
                                        wv.delta_pos,
                                        wv.delta_rot,
                                        entry.arm,
                                        entry.single_arc,
                                    ) {
                                        continue;
                                    }
                                }
                                hit = true;
                                break;
                            }
                            if hit {
                                break;
                            }
                        }
                        *flag = hit;
                    }
                },
            )?;
            self.near_kinematic = near;
            return Ok(());
        }
        for leaf in &self.kinematic_leaves {
            let (wall, travel) = self.targets[leaf.leaf_id as usize];
            let target = s.by_index(wall);
            let slot = s.slot(target.owner)?;
            let sim = s.sim(slot);
            let v = s.state(slot);
            let d = target.data();
            let arm = sim.rotation.rotate(d.local_transform.p - sim.center);
            let single_arc = solver.path(slot.local_index as usize).is_empty();
            self.visit_targets(
                (awake, &s.shapes),
                leaf.bounds,
                leaf.filter,
                s.config.simd_mode,
                MovingTargets::Dynamic,
                |id, _| {
                    let index = self.by_shape[id as usize];
                    let Some(&bounds) = self.local_bounds.get(index) else {
                        return;
                    };
                    let sh = s.by_index(id);
                    let Ok(body) = s.slot(sh.owner) else { return };
                    let i = body.local_index as usize;
                    if near[i] {
                        return;
                    }
                    if let Shape3d::Box(cube) = d.shape.baked() {
                        let origin = instance(s.sim(body), sh.data());
                        let tb = relative_instance(sim, d, origin);
                        if box_wall_disjoint(
                            *cube,
                            tb,
                            bounds,
                            travel,
                            v.delta_pos,
                            v.delta_rot,
                            arm,
                            single_arc,
                        ) {
                            return;
                        }
                    }
                    near[i] = true;
                },
            );
        }
        self.near_kinematic = near;
        Ok(())
    }

    fn visit(
        &self,
        index: (&Bvh4Tree3d, &PagedCowVec<ShapeSlot3d, 256>),
        area: Aabb3,
        filter: CollisionFilter,
        mode: SimdMode,
        dynamic: bool,
        visit: impl FnMut(u32, f32),
    ) {
        let targets = if dynamic {
            MovingTargets::Both
        } else {
            MovingTargets::Kinematic
        };
        self.visit_targets(index, area, filter, mode, targets, visit);
    }

    fn visit_targets(
        &self,
        (awake, shapes): (&Bvh4Tree3d, &PagedCowVec<ShapeSlot3d, 256>),
        area: Aabb3,
        filter: CollisionFilter,
        mode: SimdMode,
        targets: MovingTargets,
        mut visit: impl FnMut(u32, f32),
    ) {
        let query = self
            .reuse
            .as_ref()
            .map(|r| r.search_area(area))
            .filter(|a| a.min.is_finite() && a.max.is_finite());
        // The committed query resolves only dynamic entries through by_shape.
        // Reverse wall queries must never scan the prescribed list again.
        if targets == MovingTargets::Kinematic || targets == MovingTargets::Both && query.is_some()
        {
            for leaf in &self.kinematic_leaves {
                if leaf.bounds.intersects(area) && leaf.filter.matches(filter) {
                    let (shape, travel) = self.targets[leaf.leaf_id as usize];
                    visit(shape, travel);
                }
            }
            if targets == MovingTargets::Kinematic {
                return;
            }
        }
        let accept = |shape: u32| {
            targets == MovingTargets::Both || self.by_shape[shape as usize] != usize::MAX
        };
        if let Some(query) = query {
            awake.query_shapes(shapes, query, filter, mode, |shape| {
                let i = self.by_shape[shape as usize];
                if let Some(leaf) = self.leaves.get(i)
                    && leaf.bounds.intersects(area)
                {
                    visit(shape, self.targets[i].1);
                }
            });
        } else if self.tree_ready {
            self.tree.query_aabb_with(area, filter, mode, |i| {
                let (shape, travel) = self.targets[i as usize];
                if accept(shape) {
                    visit(shape, travel);
                }
            });
        } else if targets == MovingTargets::Dynamic && self.reuse.is_none() {
            for &i in &self.linear_dynamics {
                let leaf = &self.leaves[i as usize];
                if leaf.bounds.intersects(area) && leaf.filter.matches(filter) {
                    let (shape, travel) = self.targets[i as usize];
                    visit(shape, travel);
                }
            }
        } else {
            for (leaf, &(shape, travel)) in self.leaves.iter().zip(&self.targets) {
                if accept(shape) && leaf.bounds.intersects(area) && leaf.filter.matches(filter) {
                    visit(shape, travel);
                }
            }
        }
    }
}
