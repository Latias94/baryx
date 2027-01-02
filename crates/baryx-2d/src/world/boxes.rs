//! Four-face SAT specialization for unrounded boxes. Keep face order,
//! hysteresis, clipping order and feature IDs identical to polygon contacts.
use super::*;
use baryx_geom2d::{FeatureId, Manifold2d, ManifoldPoint2d};

use baryx_foundation::simd::{Simd, SimdDispatch, SimdLevel, dispatch_simd};

#[derive(Clone, Copy, Debug)]
pub(super) struct Fixture {
    pub tf: Transform2,
    pub half: Vec2,
    pub box_kernel: bool,
    pub simple_filter: bool,
    pub friction_root: f32,
    pub rotation: usize,
    pub id: ShapeId,
    pub owner: BodyId,
    pub filter: CollisionFilter,
    pub dynamic: bool,
    pub teleported: bool,
    pub repeated: bool,
}

impl Fixture {
    // These are all the geometric inputs to the unrounded box kernel. In
    // particular, floating-point equality would conflate the two zero signs.
    pub(super) fn bits(&self) -> [u32; 6] {
        [
            self.tf.p.x.to_bits(),
            self.tf.p.y.to_bits(),
            self.tf.q.cos.to_bits(),
            self.tf.q.sin.to_bits(),
            self.half.x.to_bits(),
            self.half.y.to_bits(),
        ]
    }
}

// Candidate ordinals can shift even without a fat-pair change. Merge the
// previous sorted keys once so workers only touch disjoint byte slices.
#[derive(Clone, Debug, Default)]
pub(super) struct AxisCache {
    keys: Vec<(u32, u32)>,
    pub faces: Vec<u8>,
    next: Vec<u8>,
}
impl AxisCache {
    pub fn clear(&mut self) {
        self.keys.clear();
        self.faces.clear();
        self.next.clear();
    }
    pub fn reserve(&mut self, n: usize) -> Result<(), PhysicsError> {
        self.keys
            .try_reserve(n.saturating_sub(self.keys.len()))
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for v in [&mut self.faces, &mut self.next] {
            v.try_reserve(n.saturating_sub(v.len()))
                .map_err(|_| PhysicsError::CapacityExceeded)?;
        }
        Ok(())
    }
    pub fn align(&mut self, pairs: &[(u32, u32)]) {
        if pairs == self.keys {
            return;
        }
        if self.reserve(pairs.len()).is_err() {
            self.clear();
            return;
        }
        self.next.clear();
        let mut old = 0;
        for key in pairs {
            while old < self.keys.len() && self.keys[old] < *key {
                old += 1;
            }
            self.next.push(if self.keys.get(old) == Some(key) {
                self.faces[old]
            } else {
                0
            });
        }
        core::mem::swap(&mut self.faces, &mut self.next);
        self.keys.clear();
        self.keys.extend_from_slice(pairs);
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct PreparedFixtures {
    pub repeated: usize,
    pub has_box_pairs: bool,
}

#[derive(Debug, Default)]
pub(super) struct NarrowSpans(pub Vec<core::sync::atomic::AtomicU64>);

impl Clone for NarrowSpans {
    fn clone(&self) -> Self {
        Self(Vec::new())
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct Cache {
    pub axes: AxisCache,
    stamps: Vec<u32>,
    generation: u32,
    active_shapes: Vec<u32>,
    staged_fixtures: Vec<Option<Fixture>>,
    pub pending_latches: Vec<(BodyId, ShapeId, ShapeId)>,
    pub narrow_spans: NarrowSpans,
    pub has_rotations: bool,
    pub patches: Vec<CachedPatch>,
    pub rotations: Vec<Option<baryx_geom2d::PreparedPolygon2d>>,
}
impl Cache {
    pub fn reset(&mut self) {
        self.axes.clear();
        self.stamps.clear();
        self.active_shapes.clear();
        self.staged_fixtures.clear();
        self.pending_latches.clear();
        self.narrow_spans.0.clear();
        self.has_rotations = false;
        self.patches.clear();
        self.rotations.clear();
    }
    pub fn begin(&mut self, len: usize) {
        self.rotations.clear();
        self.has_rotations = false;
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.stamps.fill(0);
            self.generation = 1;
        }
        self.stamps.resize(len, 0);
    }
    pub fn first_visit(&mut self, i: usize) -> bool {
        core::mem::replace(&mut self.stamps[i], self.generation) != self.generation
    }
}

impl<Pos: WorldPos2> storage::World2d<Pos> {
    #[inline]
    fn build_fixture(
        &self,
        id: u32,
        previous: Option<[u32; 6]>,
        prepare_poly: bool,
        rotation_slot: usize,
    ) -> Option<(Fixture, Option<baryx_geom2d::PreparedPolygon2d>)> {
        let index = id as usize;
        let shape = &self.shapes[index];
        if !shape.alive {
            return None;
        }
        let rect = if let Shape2d::Box(rect) = shape.shape.shape() {
            Some(rect)
        } else {
            None
        };
        let owner = shape.body_id;
        let body = &self.bodies[owner.index as usize];
        if body.disabled || body.quarantined {
            return None;
        }
        let slot = self.body_slots.get(owner.index as usize)?;
        let generation = self.shape_ids.generation_of(id)?;
        let simple_filter =
            shape.one_way.is_none() && !shape.is_sensor && body.non_colliding_joint_count == 0;
        let box_kernel = rect.is_some() && simple_filter;
        let tf = self.fixture_transform(shape);
        let rotated = if prepare_poly || !box_kernel {
            baryx_geom2d::prepare_polygon_2d(&shape.shape, tf.q)
        } else {
            None
        };
        let rotation = if rotated.is_some() {
            rotation_slot
        } else {
            usize::MAX
        };
        let mut fixture = Fixture {
            tf,
            rotation,
            friction_root: shape.sqrt_friction,
            box_kernel,
            simple_filter,
            half: rect.map_or(Vec2::ZERO, |r| r.half_extents),
            id: ShapeId::from_raw(id, generation),
            owner,
            filter: shape.filter,
            dynamic: slot.body_type() == BodyType::Dynamic,
            teleported: body.teleported,
            repeated: false,
        };
        fixture.repeated = box_kernel && previous.is_some_and(|p| p == fixture.bits());
        Some((fixture, rotated))
    }

    // The f64 world subtracts fixture positions before narrowing each pair.
    pub(super) fn prepare_fixtures(
        &mut self,
        fixtures: &mut Vec<Option<Fixture>>,
        scheduler: &dyn TaskScheduler,
    ) -> Result<PreparedFixtures, PhysicsError> {
        let mut box_fixtures = 0usize;
        let mut dynamic_box_fixtures = 0usize;
        let mut repeated = 0usize;
        if self.candidate_pairs.is_empty() {
            self.islands.box_cache.rotations.clear();
            self.islands.box_cache.has_rotations = false;
            return Ok(PreparedFixtures::default());
        }
        fixtures.resize(self.shapes.len(), None);
        self.islands.box_cache.begin(self.shapes.len());

        let parallel = scheduler.worker_count() > 1
            && self.candidate_pairs.len() >= self.config.min_parallel_color_constraints.max(512);
        if !parallel {
            for &(a, b) in &self.candidate_pairs {
                for id in [a, b] {
                    let index = id as usize;
                    if !self.islands.box_cache.first_visit(index) {
                        continue;
                    }
                    let previous = fixtures[index]
                        .as_ref()
                        .filter(|f| f.box_kernel)
                        .map(Fixture::bits);
                    fixtures[index] = None;
                    let slot = self.islands.box_cache.rotations.len();
                    if let Some((fixture, rotated)) = self.build_fixture(id, previous, false, slot)
                    {
                        if let Some(r) = rotated {
                            self.islands.box_cache.rotations.push(Some(r));
                            self.islands.box_cache.has_rotations = true;
                        }
                        box_fixtures += usize::from(fixture.box_kernel);
                        dynamic_box_fixtures += usize::from(fixture.box_kernel && fixture.dynamic);
                        repeated += usize::from(fixture.repeated);
                        fixtures[index] = Some(fixture);
                    }
                }
                // Prepare raw box corners lazily on the first mixed pair. Box-only
                // batches use the existing rebased SIMD kernel and need no rotations.
                let rotations = &mut self.islands.box_cache.rotations;
                if box_fixtures != 0 && self.islands.box_cache.has_rotations {
                    let (a, b) = (a as usize, b as usize);
                    let (Some(left), Some(right)) = (&fixtures[a], &fixtures[b]) else {
                        continue;
                    };
                    let index = match (left.box_kernel, right.box_kernel) {
                        (true, false) if right.rotation != usize::MAX => a,
                        (false, true) if left.rotation != usize::MAX => b,
                        _ => continue,
                    };
                    if let Some(f) = &mut fixtures[index]
                        && f.rotation == usize::MAX
                        && let Some(r) =
                            baryx_geom2d::prepare_polygon_2d(&self.shapes[index].shape, f.tf.q)
                    {
                        f.rotation = rotations.len();
                        rotations.push(Some(r));
                    }
                }
            }
            return Ok(PreparedFixtures {
                repeated,
                has_box_pairs: box_fixtures >= 2 && dynamic_box_fixtures >= 1,
            });
        }

        // Parallel fixture & polygon rotation preparation for large multi-threaded scenes.
        let mut active_shapes = core::mem::take(&mut self.islands.box_cache.active_shapes);
        let mut staged_fixtures = core::mem::take(&mut self.islands.box_cache.staged_fixtures);
        let mut rotations = core::mem::take(&mut self.islands.box_cache.rotations);
        active_shapes.clear();
        let mut has_polygons = false;
        for &(a, b) in &self.candidate_pairs {
            for id in [a, b] {
                let index = id as usize;
                if self.islands.box_cache.first_visit(index) {
                    active_shapes.push(id);
                    has_polygons |=
                        matches!(self.shapes[index].shape.primitive(), Shape2d::Polygon(_));
                }
            }
        }
        let count = active_shapes.len();
        if staged_fixtures.len() < count {
            staged_fixtures.resize(count, None);
        }
        if has_polygons && rotations.len() < count {
            rotations.resize(count, None);
        }
        let grain = if !has_polygons || count < self.config.min_parallel_color_constraints.max(256)
        {
            count.max(1)
        } else {
            64
        };
        let status = if !has_polygons {
            for (&id, fix_slot) in active_shapes
                .iter()
                .zip(staged_fixtures[..count].iter_mut())
            {
                let prev = fixtures[id as usize]
                    .as_ref()
                    .filter(|f| f.box_kernel)
                    .map(Fixture::bits);
                *fix_slot = self
                    .build_fixture(id, prev, false, usize::MAX)
                    .map(|(f, _)| f);
            }
            Ok(())
        } else {
            baryx_core::disjoint::for_each_dense_pair(
                &mut staged_fixtures[..count],
                &mut rotations[..count],
                grain,
                baryx_core::scheduler::TaskKind::NarrowPhaseCollide,
                scheduler,
                |base, out_fix, out_rot| {
                    for (off, (fix_slot, rot_slot)) in
                        out_fix.iter_mut().zip(out_rot.iter_mut()).enumerate()
                    {
                        let k = base + off;
                        let id = active_shapes[k];
                        let prev = fixtures[id as usize]
                            .as_ref()
                            .filter(|f| f.box_kernel)
                            .map(Fixture::bits);
                        if let Some((fixture, rotated)) = self.build_fixture(id, prev, true, k) {
                            *fix_slot = Some(fixture);
                            *rot_slot = rotated;
                        } else {
                            *fix_slot = None;
                            *rot_slot = None;
                        }
                    }
                },
            )
        };
        let mut has_rotations = false;
        if status.is_ok() {
            for (k, &id) in active_shapes.iter().enumerate() {
                let f = staged_fixtures[k];
                if let Some(fix) = f {
                    box_fixtures += usize::from(fix.box_kernel);
                    dynamic_box_fixtures += usize::from(fix.box_kernel && fix.dynamic);
                    repeated += usize::from(fix.repeated);
                    has_rotations |= fix.rotation != usize::MAX;
                }
                fixtures[id as usize] = f;
            }
        }
        self.islands.box_cache.active_shapes = active_shapes;
        self.islands.box_cache.staged_fixtures = staged_fixtures;
        self.islands.box_cache.rotations = rotations;
        self.islands.box_cache.has_rotations = has_rotations;
        status?;
        Ok(PreparedFixtures {
            repeated,
            has_box_pairs: box_fixtures >= 2 && dynamic_box_fixtures >= 1,
        })
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct CachedPatch {
    inputs: [[u32; 6]; 2],
    margin: u32,
    wide: bool,
    patch: Option<Manifold2d>,
}
impl CachedPatch {
    fn matches(&self, a: &Fixture, b: &Fixture, margin: f32, wide: bool) -> bool {
        self.patch.is_some()
            && self.wide == wide
            && self.margin == margin.to_bits()
            && self.inputs == [a.bits(), b.bits()]
    }
}

struct Rect {
    tf: Transform2,
    half: Vec2,
    corners: [Vec2; 4],
    normals: [Vec2; 4],
}
impl Rect {
    #[inline(always)]
    fn new(tf: Transform2, half: Vec2) -> Self {
        let x = tf.q.rotate(Vec2::X);
        let y = tf.q.rotate(Vec2::Y);
        let r = tf.q.rotate(half);
        let l = tf.q.rotate(Vec2::new(-half.x, half.y));
        Self {
            tf,
            half,
            corners: [tf.p - r, tf.p - l, tf.p + r, tf.p + l],
            normals: [-y, x, y, -x],
        }
    }
    #[inline(always)]
    fn supports(&self, n: Vec2) -> (Vec2, Vec2) {
        // Opposite faces share the same rounded projections, with signs
        // reversed. Break ties independently in original vertex order.
        let d = self.tf.q.inv_rotate(n);
        let x = d.x * self.half.x;
        let y = d.y * self.half.y;
        let p = x + y;
        let q = x - y;
        // Corner projections in order are [-p, q, p, -q]. The last
        // two beat the first two exactly when p < q. Strict inequalities
        // keep the first corner when either projection rounds to a tie.
        let left = usize::from(q < -p);
        let right = usize::from(q > -p);
        let lo = if p < q { 2 + right } else { left };
        let hi = if p > q { 2 + left } else { right };
        (self.corners[lo], self.corners[hi])
    }
    #[inline(always)]
    fn face(&self, other: &Rect, aligned: bool) -> (usize, f32) {
        let support = if aligned {
            // Identity rotations, with vertex ties resolved in face order.
            let [a, b, c, _] = other.corners;
            [c, a, a, b]
        } else {
            let (bottom, top) = other.supports(self.normals[0]);
            let (right, left) = other.supports(self.normals[1]);
            [bottom, right, top, left]
        };
        let mut face = 0;
        let mut best = f32::NEG_INFINITY;
        for (i, p) in support.into_iter().enumerate() {
            let gap = self.normals[i].dot(p - self.corners[i]);
            if gap > best {
                face = i;
                best = gap;
            }
        }
        (face, best)
    }
}

const SIDE_CLIP_TOL: f32 = 1.0e-5;

#[inline(always)]
fn clip(edge: &mut [(Vec2, usize); 2], n: Vec2, limit: f32) -> bool {
    let a = n.dot(edge[0].0) - limit;
    let b = n.dot(edge[1].0) - limit;
    if a <= SIDE_CLIP_TOL && b <= SIDE_CLIP_TOL {
        return true;
    }
    if (a > SIDE_CLIP_TOL) == (b > SIDE_CLIP_TOL) {
        return false;
    }
    let t = if abs_f32(a - b) > 1.0e-20 {
        baryx_foundation::math::clamp_f32(a / (a - b), 0., 1.)
    } else {
        0.5
    };
    let hit = edge[0].0 + (edge[1].0 - edge[0].0) * t;
    if a > SIDE_CLIP_TOL {
        edge.swap(0, 1);
    }
    edge[1].0 = hit;
    true
}

#[inline(always)]
pub(super) fn collide(
    a: &ValidatedShape2d,
    ta: Transform2,
    b: &ValidatedShape2d,
    tb: Transform2,
    margin: f32,
) -> Manifold2d {
    let generic = || collide_validated_shapes_2d(a, ta, b, tb, margin);
    let (Shape2d::Box(ba), Shape2d::Box(bb)) = (a.shape(), b.shape()) else {
        return generic();
    };
    let origin = ta.p;
    let rebased = origin != Vec2::ZERO;
    let (ta_rel, tb_rel) = if rebased {
        (
            Transform2 {
                p: Vec2::ZERO,
                q: ta.q,
            },
            Transform2 {
                p: tb.p - origin,
                q: tb.q,
            },
        )
    } else {
        (ta, tb)
    };
    let ra = Rect::new(ta_rel, ba.half_extents);
    let rb = Rect::new(tb_rel, bb.half_extents);
    let aligned = ta_rel.q == Rot2::IDENTITY && tb_rel.q == Rot2::IDENTITY;
    let (ia, da) = ra.face(&rb, aligned);
    if da > margin {
        return Manifold2d::default();
    }
    let (ib, db) = rb.face(&ra, aligned);
    if db > margin {
        return Manifold2d::default();
    }
    // Defer separated speculative corner pairs (`> 0.1 * linear_slop`) to the generic polygon
    // path so Box2D v3's vertex-vertex diagonal normal override applies identically.
    if margin > 0. && max_f32(da, db) > 0.0005 {
        return generic();
    }
    let flip = db > 0.98 * da + 0.001;
    let (reference, incident, i) = if flip { (&rb, &ra, ib) } else { (&ra, &rb, ia) };
    let n = reference.normals[i];
    let mut j = (i + 2) & 3;
    if !aligned {
        j = 0;
        let mut dot = f32::INFINITY;
        for (k, &axis) in incident.normals.iter().enumerate() {
            let d = n.dot(axis);
            if d < dot {
                dot = d;
                j = k;
            }
        }
    }
    let k = (j + 1) & 3;
    let mut edge = [(incident.corners[j], j), (incident.corners[k], k)];
    let start = reference.corners[i];
    let end = reference.corners[(i + 1) & 3];
    let tangent = (end - start).normalize_or_zero();
    // Leave single-vertex and degenerate side clips to the generic path.
    if !clip(&mut edge, -tangent, -tangent.dot(start))
        || !clip(&mut edge, tangent, tangent.dot(end))
    {
        return generic();
    }
    let mut m = Manifold2d::default();
    let plane = n.dot(start);
    for (p, id) in edge {
        let separation = n.dot(p) - plane;
        if separation <= margin {
            let projected = p - n * separation;
            let mid = (projected + p) * 0.5;
            m.points[m.point_count as usize] = ManifoldPoint2d {
                local_anchor_a: reference.tf.q.inv_rotate(projected - reference.tf.p),
                local_anchor_b: incident.tf.q.inv_rotate(p - incident.tf.p),
                point: if rebased { mid + origin } else { mid },
                separation,
                feature_id: FeatureId::new(i as u8, id as u8, false),
                ..Default::default()
            };
            m.point_count += 1;
        }
    }
    if m.point_count == 0 && margin > 0. && max_f32(da, db) > 0. {
        return generic();
    }
    if m.point_count != 0 {
        m.normal = n;
        if flip {
            return m.flip();
        }
    }
    m
}
#[inline(always)]
pub(super) fn any_box_pair(fixtures: &[Option<Fixture>], pairs: &[(u32, u32)]) -> bool {
    let end = pairs.len().min(8);
    for &(a, b) in &pairs[..end] {
        if matches!(
            (&fixtures[a as usize], &fixtures[b as usize]),
            (Some(l), Some(r)) if l.box_kernel && r.box_kernel
        ) {
            return true;
        }
    }
    false
}

// Only a complete group of ordinary boxes reaches the wide kernel. Other
// shapes and speculative or degenerate lanes retain the scalar oracle.
pub(super) fn batch(
    shapes: &[ShapeRecord2d],
    fixtures: &[Option<Fixture>],
    pairs: &[(u32, u32)],
    cache: &mut [CachedPatch],
    margin: f32,
    level: SimdLevel,
    out: &mut [Option<Manifold2d>; 8],
) {
    out.fill(None);
    dispatch_simd(
        level,
        BatchDispatch {
            shapes,
            fixtures,
            pairs,
            cache,
            margin,
            out,
        },
    );
}

struct BatchDispatch<'a> {
    shapes: &'a [ShapeRecord2d],
    fixtures: &'a [Option<Fixture>],
    pairs: &'a [(u32, u32)],
    cache: &'a mut [CachedPatch],
    margin: f32,
    out: &'a mut [Option<Manifold2d>; 8],
}
impl SimdDispatch for BatchDispatch<'_> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        batch_simd(
            s,
            self.shapes,
            self.fixtures,
            self.pairs,
            self.cache,
            self.margin,
            self.out,
        );
    }
}

/// SIMD-specialized box-box batch kernel for chunk-level `dispatch_simd` callers.
/// Expects `out` to be `[None; 8]` on entry (every lane consumed via `.take()`).
#[inline(always)]
pub(super) fn batch_simd<S: Simd>(
    s: S,
    shapes: &[ShapeRecord2d],
    fixtures: &[Option<Fixture>],
    pairs: &[(u32, u32)],
    cache: &mut [CachedPatch],
    margin: f32,
    out: &mut [Option<Manifold2d>; 8],
) {
    let pairs = &pairs[..pairs.len().min(8)];
    let wide = pairs.len() == 8;
    // Keep the cold algorithm on a miss, even in mixed batches. No cached
    // lane can switch a neighbor from the wide kernel to the scalar oracle.
    let mut hits = 0u8;
    let mut refresh = 0u8;
    let mut a = [Input::default(); 8];
    let mut b = a;
    for (i, &(left, right)) in pairs.iter().enumerate() {
        let (Some(left), Some(right)) = (&fixtures[left as usize], &fixtures[right as usize])
        else {
            return;
        };
        if !left.box_kernel || !right.box_kernel {
            return;
        }
        if left.repeated
            && right.repeated
            && let Some(entry) = cache.get(i)
        {
            if entry.matches(left, right, margin, wide) {
                hits |= 1 << i;
                continue;
            }
            refresh |= 1 << i;
        }
        a[i] = Input {
            tf: left.tf,
            half: left.half,
        };
        b[i] = Input {
            tf: right.tf,
            half: right.half,
        };
    }
    // Publish only after checking eligibility of the complete group. A non-box
    // forces the same scalar fallback as a cold batch.
    for (i, entry) in cache.iter().take(pairs.len()).enumerate() {
        if hits & (1 << i) != 0 {
            out[i] = entry.patch;
        }
    }
    if hits.count_ones() as usize == pairs.len() {
        return;
    }
    if wide {
        BoxKernel {
            hits,
            a: &a,
            b: &b,
            margin,
            out,
        }
        .call(s);
    }
    if refresh != 0 {
        for (i, (&(l, r), entry)) in pairs.iter().zip(cache).enumerate() {
            if refresh & (1 << i) == 0 {
                continue;
            }
            if let (Some(left), Some(right)) = (&fixtures[l as usize], &fixtures[r as usize]) {
                let patch = if let Some(p) = out[i] {
                    p
                } else {
                    let p = collide(
                        &shapes[l as usize].shape,
                        left.tf,
                        &shapes[r as usize].shape,
                        right.tf,
                        margin,
                    );
                    out[i] = Some(p);
                    p
                };
                *entry = CachedPatch {
                    inputs: [left.bits(), right.bits()],
                    margin: margin.to_bits(),
                    wide,
                    patch: Some(patch),
                };
            }
        }
    }
}
#[derive(Clone, Copy, Default)]
struct Input {
    tf: Transform2,
    half: Vec2,
}
struct BoxKernel<'a> {
    hits: u8,
    a: &'a [Input; 8],
    b: &'a [Input; 8],
    margin: f32,
    out: &'a mut [Option<Manifold2d>; 8],
}
type Pair<F> = [F; 2];
#[derive(Clone, Copy)]
struct WideRect<F> {
    p: Pair<F>,
    q: Pair<F>,
    h: Pair<F>,
    corners: [Pair<F>; 4],
    normals: [Pair<F>; 4],
}
#[inline(always)]
fn choose<S: Simd>(s: S, m: S::Mask, a: Pair<S::F32s>, b: Pair<S::F32s>) -> Pair<S::F32s> {
    [s.select(m, a[0], b[0]), s.select(m, a[1], b[1])]
}
#[inline(always)]
fn dot<S: Simd>(s: S, a: Pair<S::F32s>, b: Pair<S::F32s>) -> S::F32s {
    s.add(s.mul(a[0], b[0]), s.mul(a[1], b[1]))
}
#[inline(always)]
fn diff<S: Simd>(s: S, a: Pair<S::F32s>, b: Pair<S::F32s>) -> Pair<S::F32s> {
    [s.sub(a[0], b[0]), s.sub(a[1], b[1])]
}
#[inline(always)]
fn inverse<S: Simd>(s: S, q: Pair<S::F32s>, p: Pair<S::F32s>) -> Pair<S::F32s> {
    [dot(s, q, p), dot(s, [s.neg(q[1]), q[0]], p)]
}
#[inline(always)]
fn wide_support<S: Simd>(
    s: S,
    b: &WideRect<S::F32s>,
    n: Pair<S::F32s>,
) -> (Pair<S::F32s>, Pair<S::F32s>) {
    let d = inverse(s, b.q, n);
    let x = s.mul(d[0], b.h[0]);
    let y = s.mul(d[1], b.h[1]);
    let p = s.add(x, y);
    let q = s.sub(x, y);
    let left = s.cmp_lt(q, s.neg(p));
    let right = s.cmp_gt(q, s.neg(p));
    let [u, v, w, z] = b.corners;
    (
        choose(
            s,
            s.cmp_lt(p, q),
            choose(s, right, z, w),
            choose(s, left, v, u),
        ),
        choose(
            s,
            s.cmp_gt(p, q),
            choose(s, left, z, w),
            choose(s, right, v, u),
        ),
    )
}
#[inline(always)]
fn wide_face<S: Simd>(s: S, a: &WideRect<S::F32s>, b: &WideRect<S::F32s>) -> (S::F32s, S::F32s) {
    let (bottom, top) = wide_support(s, b, a.normals[0]);
    let (right, left) = wide_support(s, b, a.normals[1]);
    let mut face = s.splat_f32(0.);
    let mut gap = s.splat_f32(f32::NEG_INFINITY);
    for (i, p) in [bottom, right, top, left].into_iter().enumerate() {
        let d = dot(s, a.normals[i], diff(s, p, a.corners[i]));
        let better = s.cmp_gt(d, gap);
        gap = s.select(better, d, gap);
        face = s.select(better, s.splat_f32(i as f32), face);
    }
    (face, gap)
}
// Keep every operation inside dispatch_avx2's target-feature boundary.
// In particular, generic array::map may outline its closure without AVX2.
macro_rules! load {
    ($a:expr,$off:expr,$s:expr,$($field:ident).+) => {{
        let mut values=[0.;8];
        for i in 0..S::LANES {values[i]=$a[$off+i].$($field).+;}
        $s.load_f32s(&values)
    }}
}
#[inline(always)]
fn rotate_corner<S: Simd>(s: S, c: S::F32s, sn: S::F32s, x: S::F32s, y: S::F32s) -> Pair<S::F32s> {
    [
        s.sub(s.mul(c, x), s.mul(sn, y)),
        s.add(s.mul(sn, x), s.mul(c, y)),
    ]
}

#[inline(always)]
fn add_pair<S: Simd>(s: S, p: Pair<S::F32s>, v: Pair<S::F32s>) -> Pair<S::F32s> {
    [s.add(p[0], v[0]), s.add(p[1], v[1])]
}

#[inline(always)]
fn store_lanes<S: Simd>(s: S, x: S::F32s) -> [f32; 8] {
    let mut values = [0.; 8];
    s.store_f32s(x, &mut values);
    values
}

#[inline(always)]
fn store_pair<S: Simd>(s: S, p: Pair<S::F32s>) -> Pair<[f32; 8]> {
    [store_lanes(s, p[0]), store_lanes(s, p[1])]
}

#[inline(always)]
fn wide_rect<S: Simd>(
    s: S,
    v: &[Input; 8],
    off: usize,
    origin: Pair<S::F32s>,
    rebased: S::Mask,
) -> WideRect<S::F32s> {
    let zero = s.splat_f32(0.);

    let pos = [load!(v, off, s, tf.p.x), load!(v, off, s, tf.p.y)];
    let p = choose(s, rebased, diff(s, pos, origin), pos);
    let c = load!(v, off, s, tf.q.cos);
    let sn = load!(v, off, s, tf.q.sin);
    let hx = load!(v, off, s, half.x);
    let hy = load!(v, off, s, half.y);
    let r = rotate_corner(s, c, sn, hx, hy);
    let l = rotate_corner(s, c, sn, s.neg(hx), hy);
    let x = [s.sub(c, s.mul(sn, zero)), s.add(sn, s.mul(c, zero))];
    let y = [s.sub(s.mul(c, zero), sn), s.add(s.mul(sn, zero), c)];
    WideRect {
        p,
        q: [c, sn],
        h: [hx, hy],
        corners: [
            diff(s, p, r),
            diff(s, p, l),
            add_pair(s, p, r),
            add_pair(s, p, l),
        ],
        normals: [[s.neg(y[0]), s.neg(y[1])], x, y, [s.neg(x[0]), s.neg(x[1])]],
    }
}
impl SimdDispatch for BoxKernel<'_> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        let zero = s.splat_f32(0.);
        let one = s.splat_f32(1.);
        for off in (0..8).step_by(S::LANES) {
            let active = (!self.hits >> off) as u32 & ((1 << S::LANES) - 1);
            if active == 0 {
                continue;
            }
            let origin = [load!(self.a, off, s, tf.p.x), load!(self.a, off, s, tf.p.y)];
            let rebased =
                s.mask_not(s.mask_and(s.cmp_eq(origin[0], zero), s.cmp_eq(origin[1], zero)));
            let a = wide_rect(s, self.a, off, origin, rebased);
            let b = wide_rect(s, self.b, off, origin, rebased);
            let (ia, da) = wide_face(s, &a, &b);
            let (ib, db) = wide_face(s, &b, &a);
            let flip = s.cmp_gt(db, s.add(s.mul(s.splat_f32(0.98), da), s.splat_f32(0.001)));
            let face = s.select(flip, ib, ia);
            let mut n = [zero; 2];
            let mut start = n;
            let mut end = n;
            for i in 0..4 {
                let m = s.cmp_eq(face, s.splat_f32(i as f32));
                let k = (i + 1) & 3;
                n = choose(s, m, choose(s, flip, b.normals[i], a.normals[i]), n);
                start = choose(s, m, choose(s, flip, b.corners[i], a.corners[i]), start);
                end = choose(s, m, choose(s, flip, b.corners[k], a.corners[k]), end);
            }
            let mut best = s.splat_f32(f32::INFINITY);
            let mut edge = [[zero; 2]; 2];
            let mut ids = [zero; 2];
            for j in 0..4 {
                let d = dot(s, n, choose(s, flip, a.normals[j], b.normals[j]));
                let m = s.cmp_lt(d, best);
                best = s.select(m, d, best);
                for t in 0..2 {
                    let k = (j + t) & 3;
                    edge[t] = choose(s, m, choose(s, flip, a.corners[k], b.corners[k]), edge[t]);
                    ids[t] = s.select(m, s.splat_f32(k as f32), ids[t]);
                }
            }
            let v = diff(s, end, start);
            let sq = dot(s, v, v);
            let inv = s.div(one, s.sqrt(sq));
            let tangent = [
                s.flush_subnormal(s.mul(v[0], inv)),
                s.flush_subnormal(s.mul(v[1], inv)),
            ];
            let mut ok = s.mask_and(
                s.cmp_gt(sq, s.splat_f32(1e-20)),
                s.cmp_lt(sq, s.splat_f32(f32::INFINITY)),
            );
            let tol = s.splat_f32(SIDE_CLIP_TOL);
            for (axis, limit) in [
                (
                    [s.neg(tangent[0]), s.neg(tangent[1])],
                    s.neg(dot(s, tangent, start)),
                ),
                (tangent, dot(s, tangent, end)),
            ] {
                let [x, y] = [
                    s.sub(dot(s, axis, edge[0]), limit),
                    s.sub(dot(s, axis, edge[1]), limit),
                ];
                let u = s.cmp_gt(x, tol);
                let v = s.cmp_gt(y, tol);
                let cut = s.mask_or(u, v);
                ok = s.mask_and(ok, s.mask_not(s.mask_and(u, v)));
                if s.any_true(cut) {
                    let den = s.sub(x, y);
                    let t = s.select(
                        s.cmp_gt(s.abs(den), s.splat_f32(1e-20)),
                        s.min(one, s.max(zero, s.div(x, s.select(cut, den, one)))),
                        s.splat_f32(0.5),
                    );
                    let delta = diff(s, edge[1], edge[0]);
                    let hit = [
                        s.add(edge[0][0], s.mul(delta[0], t)),
                        s.add(edge[0][1], s.mul(delta[1], t)),
                    ];
                    edge = [choose(s, u, edge[1], edge[0]), choose(s, cut, hit, edge[1])];
                    ids = [s.select(u, ids[1], ids[0]), s.select(u, ids[0], ids[1])];
                }
            }
            let plane = dot(s, n, start);
            macro_rules! point {
                ($j:literal) => {{
                    let p = edge[$j];
                    let sep = s.sub(dot(s, n, p), plane);
                    let proj = diff(s, p, [s.mul(n[0], sep), s.mul(n[1], sep)]);
                    let half = s.splat_f32(0.5);
                    let mid = [
                        s.mul(s.add(proj[0], p[0]), half),
                        s.mul(s.add(proj[1], p[1]), half),
                    ];
                    let point = choose(
                        s,
                        rebased,
                        [s.add(mid[0], origin[0]), s.add(mid[1], origin[1])],
                        mid,
                    );
                    (
                        store_lanes(s, sep),
                        store_lanes(s, ids[$j]),
                        store_pair(s, point),
                        store_pair(
                            s,
                            inverse(
                                s,
                                choose(s, flip, b.q, a.q),
                                diff(s, proj, choose(s, flip, b.p, a.p)),
                            ),
                        ),
                        store_pair(
                            s,
                            inverse(
                                s,
                                choose(s, flip, a.q, b.q),
                                diff(s, p, choose(s, flip, a.p, b.p)),
                            ),
                        ),
                    )
                }};
            }
            let outputs = [point!(0), point!(1)];
            let normal = store_pair(s, n);
            let faces = store_lanes(s, face);
            let flips = s.bitmask(flip);
            let gaps = store_lanes(s, s.max(da, db));
            let valid = s.bitmask(ok);
            for lane in 0..S::LANES {
                if active & (1 << lane) == 0 {
                    continue;
                }
                let gap = gaps[lane];
                if gap.is_finite() && gap > self.margin {
                    self.out[off + lane] = Some(Manifold2d::default());
                    continue;
                }
                if valid & (1 << lane) == 0 || !gap.is_finite() || gap > 0.0005 {
                    continue;
                }
                let vec = |p: &[[f32; 8]; 2]| Vec2::new(p[0][lane], p[1][lane]);
                let mut m = Manifold2d::default();
                for (sep, id, point, ra, rb) in &outputs {
                    if sep[lane] <= self.margin {
                        m.points[m.point_count as usize] = ManifoldPoint2d {
                            point: vec(point),
                            local_anchor_a: vec(ra),
                            local_anchor_b: vec(rb),
                            separation: sep[lane],
                            feature_id: FeatureId::new(faces[lane] as u8, id[lane] as u8, false),
                            ..Default::default()
                        };
                        m.point_count += 1;
                    }
                }
                if m.point_count != 0 {
                    m.normal = vec(&normal);
                    self.out[off + lane] = Some(if flips & (1 << lane) != 0 {
                        m.flip()
                    } else {
                        m
                    });
                }
            }
        }
    }
}

#[test]
fn wide_sat_clip_matches_scalar_bits() {
    use baryx_foundation::simd::SimdMode;
    let half = Vec2::splat(0.5);
    let shape = ValidatedShape2d::try_new(Shape2d::Box(baryx_geom2d::Box2d { half_extents: half }))
        .unwrap();
    let bits = |p: Vec2| [p.x.to_bits(), p.y.to_bits()];
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        let mut fast = 0;
        for i in -100..=100 {
            let angle = i as f32 * 0.007;
            let origin = if i % 3 == 0 {
                Vec2::ZERO
            } else {
                Vec2::new(4., -2.)
            };
            let a = [Input {
                tf: Transform2 {
                    p: origin,
                    q: Rot2::from_radians(angle),
                },
                half,
            }; 8];
            let b = core::array::from_fn(|j| {
                let delta = [
                    Vec2::ZERO,
                    Vec2::new(0.5, 0.5),
                    Vec2::new(SIDE_CLIP_TOL, 0.99),
                    Vec2::new(-SIDE_CLIP_TOL, 1.),
                    Vec2::new(1.00051, 0.),
                    Vec2::new(0., 1.00049),
                    Vec2::new(0.999, 0.999),
                    Vec2::new(0.8, 0.05),
                ][j];
                Input {
                    tf: Transform2 {
                        p: origin + delta,
                        q: Rot2::from_radians(-angle * j as f32),
                    },
                    half,
                }
            });
            let mut out = [None; 8];
            dispatch_simd(
                SimdLevel::resolve(mode),
                BoxKernel {
                    hits: 0,
                    a: &a,
                    b: &b,
                    margin: 0.02,
                    out: &mut out,
                },
            );
            for j in 0..8 {
                let expected = collide(&shape, a[j].tf, &shape, b[j].tf, 0.02);
                if out[j].is_some() {
                    fast += 1;
                }
                let got = out[j].unwrap_or_else(|| collide(&shape, a[j].tf, &shape, b[j].tf, 0.02));
                assert_eq!(got, expected, "{mode:?} i={i} j={j}");
                assert_eq!(bits(got.normal), bits(expected.normal));
                for (x, y) in got.points().iter().zip(expected.points()) {
                    assert_eq!(bits(x.point), bits(y.point));
                    assert_eq!(bits(x.local_anchor_a), bits(y.local_anchor_a));
                    assert_eq!(bits(x.local_anchor_b), bits(y.local_anchor_b));
                    assert_eq!(x.separation.to_bits(), y.separation.to_bits());
                }
            }
        }
        assert!(fast > 500);
    }
}

#[test]
fn cached_box_geometry_checks_every_input_and_zero_sign() {
    let mut a = Fixture {
        tf: Transform2::default(),
        half: Vec2::splat(0.5),
        id: ShapeId::from_raw(0, 1),
        owner: BodyId::from_raw(0, 1),
        filter: CollisionFilter::ALL,
        dynamic: true,
        teleported: false,
        repeated: true,
        box_kernel: true,
        simple_filter: true,
        rotation: usize::MAX,
        friction_root: 0.,
    };
    let mut b = a;
    b.tf.p = Vec2::Y;
    let mut patches = [None; 8];
    let mut cache = [CachedPatch::default()];
    let record = |f: Fixture| ShapeRecord2d {
        shape: ValidatedShape2d::try_new(Shape2d::Box(baryx_geom2d::Box2d {
            half_extents: f.half,
        }))
        .unwrap(),
        ..Default::default()
    };
    let run = |a, b, out: &mut [Option<Manifold2d>; 8], cache: &mut [CachedPatch]| {
        batch(
            &[record(a), record(b)],
            &[Some(a), Some(b)],
            &[(0, 1)],
            cache,
            0.02,
            SimdLevel::Scalar4,
            out,
        );
    };
    run(a, b, &mut patches, &mut cache);
    let expected = patches[0].unwrap();
    let mut lanes: [CachedPatch; 8] = core::array::from_fn(|_| CachedPatch::default());
    let mut moving = b;
    moving.repeated = false;
    let mut pairs = [(0, 1); 8];
    pairs[3] = (0, 2);
    batch(
        &[record(a), record(b), record(moving)],
        &[Some(a), Some(b), Some(moving)],
        &pairs,
        &mut lanes,
        0.02,
        SimdLevel::Scalar4,
        &mut patches,
    );
    for (i, entry) in lanes.iter().enumerate() {
        assert_eq!(entry.matches(&a, &b, 0.02, true), i != 3);
    }
    moving.tf.p.y = 2.;
    batch(
        &[record(a), record(b), record(moving)],
        &[Some(a), Some(b), Some(moving)],
        &pairs,
        &mut lanes,
        0.02,
        SimdLevel::Scalar4,
        &mut patches,
    );
    for (i, p) in patches.iter().enumerate() {
        assert_eq!(p.unwrap().point_count, if i == 3 { 0 } else { 2 });
    }
    assert_eq!(expected.point_count, 2);
    assert!(cache[0].matches(&a, &b, 0.02, false));
    assert!(!cache[0].matches(&a, &b, 0.01, false));
    assert!(!cache[0].matches(&b, &a, 0.02, false));
    run(a, b, &mut patches, &mut cache);
    assert_eq!(patches[0], Some(expected));
    a.tf.p.x = -0.;
    assert!(!cache[0].matches(&a, &b, 0.02, false));
    a.tf.p.x = 0.;
    b.tf.q.sin = f32::from_bits(1);
    assert!(!cache[0].matches(&a, &b, 0.02, false));
    b.tf.q = Rot2::IDENTITY;
    a.half.y = f32::from_bits(a.half.y.to_bits() + 1);
    assert!(!cache[0].matches(&a, &b, 0.02, false));
    b.tf.p.y = 1.1;
    run(a, b, &mut patches, &mut cache);
    assert_eq!(patches[0].unwrap().point_count, 0);
}

#[test]
fn stationary_manifolds_refresh_material_and_replay_from_cold_storage() {
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let floor = w
        .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.5))
        .unwrap();
    let rect = |x| {
        ShapeDesc2d::new(Shape2d::Box(
            baryx_geom2d::Box2d::try_new(Vec2::new(x, 0.5)).unwrap(),
        ))
    };
    w.attach_shape(floor, rect(20.)).unwrap();
    let mut shapes = Vec::new();
    for i in 0..9 {
        let mut desc = BodyDesc2d::dynamic_at(Vec2::new(2. * i as f32, 0.5));
        desc.enable_sleep = false;
        let id = w.create_body(desc).unwrap();
        shapes.push(w.attach_shape(id, rect(0.5)).unwrap());
    }
    let dt = 1. / 60.;
    for _ in 0..3 {
        w.step(dt).unwrap();
    }
    assert_eq!(w.contacts.len(), 9);
    assert_eq!(w.islands.box_cache.patches.len(), 9);
    assert!(
        w.islands
            .box_cache
            .patches
            .iter()
            .all(|c| c.patch.is_some())
    );
    let mut snapshot = World2dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    assert!(snapshot.islands.box_cache.patches.is_empty());
    let advance = |w: &mut World2d| {
        w.set_shape_material(shapes[0], 0., 0.25, 0.).unwrap();
        w.step(dt).unwrap();
        assert_eq!(w.contacts[0].friction, 0.);
        assert_eq!(w.contacts[0].restitution, 0.25);
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };
    let hot = advance(&mut w);
    w.restore_snapshot(&snapshot).unwrap();
    assert!(w.islands.box_cache.patches.is_empty());
    assert_eq!(hot, advance(&mut w));
}
