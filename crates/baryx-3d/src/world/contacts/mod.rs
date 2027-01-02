use super::ccd::{CcdScratch, ImpactSeed};
use super::*;

mod delta;
mod supports;
use supports::SupportIndex;
mod detect;
mod lifecycle;
mod narrow;
mod sleep;
pub(super) use sleep::extent;
#[cfg(test)]
mod tests;

pub(super) use narrow::NarrowBlock;
use narrow::*;

pub(super) fn override_at<'a>(
    indices: &[Vec<u32>],
    pool: &'a [SolverContact3d],
    index: usize,
) -> Option<&'a SolverContact3d> {
    let slot = indices
        .get(index / BLOCK_STRIDE)?
        .get(index % BLOCK_STRIDE)?;
    pool.get(*slot as usize)
}

#[derive(Clone, Copy, Default)]
pub(super) struct Warm {
    pub normal: Vec3,
    pub ids: [u32; 4],
    pub subshape_a: [u32; 4],
    pub subshape_b: [u32; 4],
    pub material_a: u16,
    pub material_b: u16,
    pub anchors: [[Vec3; 2]; 4],
    pub count: usize,
    pub lambda: [f32; 4],
    pub reported: [f32; 4],
    pub bounced: bool,
    pub slide: Vec3,
    pub roll: Vec3,
    pub spin: f32,
    pub last_h: f32,
}
impl Warm {
    // Ordinary projection impulses are transient output. Only a bounce clears
    // the supporting warm load and needs an independent wire record.
    pub(super) fn has_bounce_report(&self) -> bool {
        self.bounced && self.lambda != self.reported
    }

    // Populate only live witnesses. The rest of a fresh cache stays zero
    // even if geometry used the tail as scratch during clipping.
    pub(super) fn has_surface_ids(&self) -> bool {
        self.material_a != 0
            || self.material_b != 0
            || self.subshape_a != [0; 4]
            || self.subshape_b != [0; 4]
    }
    fn set_geometry(&mut self, m: &Manifold3d) {
        [self.material_a, self.material_b] = m.subshape_materials;
        self.count = m.point_count as usize;
        self.normal = m.normal;
        for (i, p) in m.points().iter().enumerate() {
            self.subshape_a[i] = p.subshape_a;
            self.subshape_b[i] = p.subshape_b;
            self.ids[i] = p.feature_id.0;
            self.anchors[i] = [p.local_anchor_a, p.local_anchor_b];
        }
    }
}
#[derive(Clone, Copy)]
#[expect(
    clippy::large_enum_variant,
    reason = "Inline warm starts keep the common single-patch pair Copy and allocation-free"
)]
enum Storage {
    Inline1(Warm),
    Slab2(usize),
    Slab4(usize),
    Slab8(usize),
}
#[derive(Clone, Copy)]
pub(super) struct Pair {
    pub key: PairKey,
    pub shapes: [ShapeId; 2],
    pub bodies: [BodyId; 2],
    pub sensor: Option<usize>,
    pub touching: bool,
    pub count: u8,
    pub start: usize,
    storage: Storage,
}
impl Pair {
    pub(super) fn empty() -> Self {
        Self {
            key: PairKey::new(0, 0),
            shapes: [ShapeId::NULL; 2],
            bodies: [BodyId::NULL; 2],
            sensor: None,
            touching: false,
            count: 0,
            start: 0,
            storage: Storage::Inline1(Warm::default()),
        }
    }
    fn is_live(&self) -> bool {
        !self.shapes[0].is_null()
    }
    pub(super) fn inline_warm_mut(&mut self) -> Option<&mut Warm> {
        match &mut self.storage {
            Storage::Inline1(w) if self.count == 1 => Some(w),
            _ => None,
        }
    }
    pub(super) fn event(&self, e: &mut StepEvents, kind: ContactEventKind) {
        if let Some(i) = self.sensor {
            e.sensors.push(SensorEvent {
                sensor_shape: self.shapes[i],
                visitor_shape: self.shapes[1 - i],
                sensor_body: self.bodies[i],
                visitor_body: self.bodies[1 - i],
                entered: matches!(kind, ContactEventKind::Begin),
            })
        } else {
            e.contacts.push(ContactEvent {
                shape_a: self.shapes[0],
                shape_b: self.shapes[1],
                body_a: self.bodies[0],
                body_b: self.bodies[1],
                kind,
            })
        }
    }
}

// Keep canonical views for exact digests and snapshots while queuing lifecycle
// events in constant payload space per removal. Only the small order indices
// move on insertion; StepEvents sorts and merges the payload once per tick.
#[derive(Default)]
pub(super) struct PendingEvents {
    events: PendingEndEvents,
    contact_order: Vec<usize>,
    sensor_order: Vec<usize>,
}
impl PendingEvents {
    pub(super) fn from_binary(contacts: Vec<ContactEvent>, sensors: Vec<SensorEvent>) -> Self {
        let mut out = Self::default();
        for e in contacts {
            out.events
                .push_contact_end(e.shape_a, e.shape_b, e.body_a, e.body_b);
        }
        for e in sensors {
            out.events.push_sensor_exit(
                e.sensor_shape,
                e.visitor_shape,
                e.sensor_body,
                e.visitor_body,
            );
        }
        out.contact_order.extend(0..out.events.contacts().len());
        out.sensor_order.extend(0..out.events.sensors().len());
        out
    }
    pub(super) fn sensor_exit(&mut self, e: SensorEvent) {
        let key = (e.sensor_shape, e.visitor_shape);
        let events = self.events.sensors();
        if let Err(i) = self
            .sensor_order
            .binary_search_by_key(&key, |&j| (events[j].sensor_shape, events[j].visitor_shape))
        {
            self.sensor_order.insert(i, events.len());
            self.events
                .push_sensor_exit(key.0, key.1, e.sensor_body, e.visitor_body);
        }
    }
    fn push(&mut self, p: &Pair) {
        if let Some(i) = p.sensor {
            let key = (p.shapes[i], p.shapes[1 - i]);
            let events = self.events.sensors();
            if let Err(index) = self
                .sensor_order
                .binary_search_by_key(&key, |&j| (events[j].sensor_shape, events[j].visitor_shape))
            {
                self.sensor_order.insert(index, events.len());
                self.events
                    .push_sensor_exit(key.0, key.1, p.bodies[i], p.bodies[1 - i]);
            }
        } else {
            let key = (p.shapes[0], p.shapes[1]);
            let events = self.events.contacts();
            if let Err(index) = self
                .contact_order
                .binary_search_by_key(&key, |&j| (events[j].shape_a, events[j].shape_b))
            {
                self.contact_order.insert(index, events.len());
                self.events
                    .push_contact_end(key.0, key.1, p.bodies[0], p.bodies[1]);
            }
        }
    }
    pub(super) fn contacts(&self) -> impl ExactSizeIterator<Item = &ContactEvent> {
        self.contact_order
            .iter()
            .map(|&i| &self.events.contacts()[i])
    }
    pub(super) fn sensors(&self) -> impl ExactSizeIterator<Item = &SensorEvent> {
        self.sensor_order.iter().map(|&i| &self.events.sensors()[i])
    }
    pub(super) fn bytes(&self) -> usize {
        ::core::mem::size_of_val(self.events.contacts())
            + ::core::mem::size_of_val(self.events.sensors())
            + (self.contact_order.len() + self.sensor_order.len()) * size_of::<usize>()
    }
    pub(super) fn copy_from(&mut self, source: &Self) {
        self.events.copy_from(&source.events);
        self.contact_order.clone_from(&source.contact_order);
        self.sensor_order.clone_from(&source.sensor_order);
    }
    pub(super) fn try_reserve(&mut self, pairs: usize) -> Res {
        self.events.try_reserve(pairs)?;
        reserve(&mut self.contact_order, pairs)?;
        reserve(&mut self.sensor_order, pairs)
    }
    pub(super) fn finish(&mut self, events: &mut StepEvents) {
        events.finalize_with_pending(&mut self.events);
        self.contact_order.clear();
        self.sensor_order.clear();
    }
}
#[derive(Clone, Default)]
pub(super) struct Contacts {
    pub pairs: Vec<Pair>,
    delta: delta::Delta,
    retired: usize,
    pub mutated: bool,
    two: Vec<[Warm; 2]>,
    four: Vec<[Warm; 4]>,
    eight: Vec<[Warm; 8]>,
}
impl Contacts {
    // Storage offsets and solver row offsets are rebuilt from live pairs.
    pub(super) fn push_binary(
        &mut self,
        shapes: [ShapeId; 2],
        bodies: [BodyId; 2],
        sensor: Option<usize>,
        touching: bool,
        warm: &[Warm],
    ) -> Res {
        check(warm.len() <= 8)?;
        self.mutated = true;
        self.add(
            Pair {
                key: PairKey::new(shapes[0].index, shapes[1].index),
                shapes,
                bodies,
                sensor,
                touching,
                count: warm.len() as u8,
                start: 0,
                storage: Storage::Inline1(Warm::default()),
            },
            warm,
        );
        Ok(())
    }
    pub(super) fn len(&self) -> usize {
        self.pairs.len() - self.retired
    }
    pub(super) fn live_pairs(&self) -> impl Iterator<Item = &Pair> + Clone {
        self.delta.ordered(&self.pairs).filter(|p| p.is_live())
    }
    fn append_wake(&mut self, p: Pair, w: &[Warm]) {
        self.add(p, w);
        self.delta.append(&self.pairs);
    }
    fn materialize(&mut self) -> bool {
        self.delta.materialize(&mut self.pairs)
    }
    fn compact(&mut self) -> bool {
        if self.retired == 0 {
            return false;
        }
        self.materialize();
        self.pairs.retain(Pair::is_live);
        self.retired = 0;
        true
    }
    pub(super) fn reserve(&mut self, pairs: usize) -> Res {
        self.delta.reserve(pairs)?;
        self.reserve_rows(pairs)
    }
    pub(super) fn reserve_rows(&mut self, pairs: usize) -> Res {
        reserve(&mut self.pairs, pairs)?;
        reserve(&mut self.two, pairs)?;
        reserve(&mut self.four, pairs)?;
        reserve(&mut self.eight, pairs)
    }
    // A CCD hit is already touching when it enters next tick's narrowphase.
    // Seed lifecycle only, never replay the time-of-impact impulse as a warm start.
    pub(super) fn impact(
        &mut self,
        index: &mut ContactIndex,
        slots: usize,
        impact: ImpactSeed,
        events: &mut StepEvents,
    ) {
        let ImpactSeed { source, shapes, .. } = impact;
        let key = PairKey::new(shapes[0].index, shapes[1].index);
        index.update(&self.pairs, slots);
        let existing = index
            .incident(&self.pairs, source)
            .find(|&i| self.pairs[i].key == key);
        self.publish_impact(impact, existing, events);
    }
    pub(super) fn publish_impact(
        &mut self,
        impact: ImpactSeed,
        existing: Option<usize>,
        events: &mut StepEvents,
    ) {
        let ImpactSeed {
            shapes,
            bodies,
            hit,
            ..
        } = impact;
        let p = if let Some(i) = existing {
            let p = &mut self.pairs[i];
            if !p.touching {
                p.event(events, ContactEventKind::Begin);
                p.touching = true;
            }
            *p
        } else {
            let p = Pair {
                key: PairKey::new(shapes[0].index, shapes[1].index),
                shapes,
                bodies,
                sensor: None,
                touching: true,
                count: 0,
                start: 0,
                storage: Storage::Inline1(Default::default()),
            };
            p.event(events, ContactEventKind::Begin);
            self.pairs.push(p);
            self.delta.append(&self.pairs);
            self.mutated = true;
            p
        };
        if let Some((approach_speed, normal_impulse)) = hit
            && (existing.is_none()
                || !events.contacts.iter().any(|e| {
                    e.shape_a == shapes[0]
                        && e.shape_b == shapes[1]
                        && matches!(e.kind, ContactEventKind::Hit { .. })
                }))
        {
            p.event(
                events,
                ContactEventKind::Hit {
                    approach_speed,
                    normal_impulse,
                },
            );
        }
    }

    pub(super) fn try_copy_into(&self, d: &mut Self) -> Res {
        reserve(&mut d.pairs, self.pairs.len())?;
        reserve(&mut d.two, self.two.len())?;
        reserve(&mut d.four, self.four.len())?;
        reserve(&mut d.eight, self.eight.len())?;
        self.copy_into(d);
        Ok(())
    }

    pub fn copy_into(&self, d: &mut Self) {
        d.delta.clear();
        if self.retired == 0 && self.delta.is_empty() {
            d.pairs.clone_from(&self.pairs);
        } else {
            d.pairs.clear();
            d.pairs.extend(self.live_pairs().copied());
        }
        d.retired = 0;
        d.mutated = true;
        d.two.clone_from(&self.two);
        d.four.clone_from(&self.four);
        d.eight.clone_from(&self.eight);
    }
    pub fn bytes(&self) -> usize {
        self.pairs.len() * size_of::<Pair>()
            + (2 * self.two.len() + 4 * self.four.len() + 8 * self.eight.len()) * size_of::<Warm>()
    }
    pub(super) fn clear(&mut self) {
        self.delta.clear();
        self.pairs.clear();
        self.retired = 0;
        self.two.clear();
        self.four.clear();
        self.eight.clear();
    }
    pub fn warm<'a>(&'a self, p: &'a Pair) -> &'a [Warm] {
        let a: &[Warm] = match &p.storage {
            Storage::Inline1(w) => ::core::slice::from_ref(w),
            Storage::Slab2(i) => &self.two[*i],
            Storage::Slab4(i) => &self.four[*i],
            Storage::Slab8(i) => &self.eight[*i],
        };
        &a[..p.count as usize]
    }
    pub(super) fn reset_body_impulses(&mut self, owner: BodyId) {
        for i in 0..self.pairs.len() {
            if self.pairs[i].bodies.contains(&owner) {
                for w in self.warm_mut(i) {
                    w.lambda.fill(0.);
                    w.reported.fill(0.);
                    w.bounced = false;
                    w.slide = Vec3::ZERO;
                    w.roll = Vec3::ZERO;
                    w.spin = 0.;
                }
            }
        }
    }
    pub fn warm_mut(&mut self, i: usize) -> &mut [Warm] {
        let p = &mut self.pairs[i];
        let a: &mut [Warm] = match &mut p.storage {
            Storage::Inline1(w) => ::core::slice::from_mut(w),
            Storage::Slab2(i) => &mut self.two[*i],
            Storage::Slab4(i) => &mut self.four[*i],
            Storage::Slab8(i) => &mut self.eight[*i],
        };
        &mut a[..p.count as usize]
    }
    fn add(&mut self, p: Pair, w: &[Warm]) {
        self.allocate(p).copy_from_slice(w);
    }
    fn allocate(&mut self, mut p: Pair) -> &mut [Warm] {
        p.storage = match p.count {
            0 | 1 => Storage::Inline1(Warm::default()),
            2 => {
                self.two.push(Default::default());
                Storage::Slab2(self.two.len() - 1)
            }
            3 | 4 => {
                self.four.push(Default::default());
                Storage::Slab4(self.four.len() - 1)
            }
            _ => {
                self.eight.push(Default::default());
                Storage::Slab8(self.eight.len() - 1)
            }
        };
        let i = self.pairs.len();
        self.pairs.push(p);
        self.warm_mut(i)
    }
    pub(super) fn allocate_slab_at(&mut self, i: usize) -> &mut [Warm] {
        let count = self.pairs[i].count;
        self.pairs[i].storage = match count {
            0 | 1 => Storage::Inline1(Warm::default()),
            2 => {
                self.two.push(Default::default());
                Storage::Slab2(self.two.len() - 1)
            }
            3 | 4 => {
                self.four.push(Default::default());
                Storage::Slab4(self.four.len() - 1)
            }
            _ => {
                self.eight.push(Default::default());
                Storage::Slab8(self.eight.len() - 1)
            }
        };
        self.warm_mut(i)
    }
}

// Reverse edges into the active cache. Retiring a pair leaves its position
// intact until detection compacts the cache, preserving warm-start order.
#[derive(Default)]
pub(super) struct ContactIndex {
    heads: Vec<usize>,
    previous: Vec<[usize; 2]>,
    valid: bool,
}
impl ContactIndex {
    pub(super) fn reset(&mut self) {
        self.valid = false;
    }
    fn update(&mut self, pairs: &[Pair], slots: usize) {
        const END: usize = usize::MAX;
        if !self.valid {
            self.previous.clear();
            self.heads.fill(END);
            self.valid = true;
        }
        self.heads.resize(slots, END);
        for (i, p) in pairs.iter().enumerate().skip(self.previous.len()) {
            let mut prev = [END; 2];
            if p.is_live() {
                for (body, prev) in p.bodies.into_iter().zip(&mut prev) {
                    *prev = ::core::mem::replace(&mut self.heads[body.index as usize], i);
                }
            }
            self.previous.push(prev);
        }
    }
    fn incident<'a>(&'a self, pairs: &'a [Pair], body: BodyId) -> impl Iterator<Item = usize> + 'a {
        let mut i = self.heads[body.index as usize];
        ::core::iter::from_fn(move || {
            while let Some(prev) = self.previous.get(i) {
                let p = &pairs[i];
                let edge = i;
                let side = usize::from(p.bodies[0].index != body.index);
                i = prev[side];
                if p.is_live() && p.bodies[side] == body {
                    return Some(edge);
                }
            }
            None
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Finalized<P> {
    pub(super) sim: BodySim3d<P>,
    state: BodyState3d,
    single: Option<(DynamicProxyId, Aabb3)>,
    movement: Vec3,
    quarantined: bool,
}

#[derive(Clone, Copy)]
pub(super) struct FinalizeProxy {
    pub(super) proxy: DynamicProxyId,
    pub(super) bounds: Aabb3,
    pub(super) movement: Vec3,
    pub(super) flags: u8,
}
impl Default for FinalizeProxy {
    fn default() -> Self {
        Self {
            proxy: DynamicProxyId(0),
            bounds: Aabb3::EMPTY,
            movement: Vec3::ZERO,
            flags: 0,
        }
    }
}

struct FinalizeChild {
    body: usize,
    shape: u32,
    bounds: Aabb3,
}

pub(super) struct LinkOrder {
    pub suppressed_dirty: bool,
    // Diagnostic observed by the solver order regression only. ActiveLinks
    // exclusively owns the production ordering state.
    #[cfg(test)]
    pub links_order_dirty: bool,
    pub len: usize,
}
impl Default for LinkOrder {
    fn default() -> Self {
        Self {
            suppressed_dirty: true,
            #[cfg(test)]
            links_order_dirty: true,
            len: 0,
        }
    }
}

#[derive(Default)]
pub(super) struct WakeQueue {
    pub bodies: Vec<BodyId>,
    sets: Vec<u32>,
    pairs: Vec<PairKey>,
    #[cfg(feature = "articulation")]
    pub trees: Vec<usize>,
}

use geom::manifold::{AxisHint, HullFeature};

impl<P: WorldPos3> State<P> {
    pub(super) fn excludes_pair(
        &self,
        a: BodyId,
        b: BodyId,
        suppressed: &[(BodyId, BodyId)],
    ) -> bool {
        (!self.ignored.entries().is_empty() && self.ignored.contains(a, b))
            || (!suppressed.is_empty() && suppressed.binary_search(&sorted(a, b)).is_ok())
    }
}

#[derive(Clone, Copy)]
struct AxisEntry {
    shapes: [ShapeId; 2],
    hint: AxisHint,
    feature: HullFeature,
    pose_tag: Option<u32>,
}

// Only the shape-to-slot directory follows the high water mark. The expensive
// f64 scans are dense and shared read-only by all blocks in this pass.
#[derive(Default)]
struct HullBounds {
    epoch: u32,
    slots: Vec<(u32, u32)>,
    active: Vec<(u32, [DVec3; 2])>,
}

pub(super) struct Broad {
    pub link_order: LinkOrder,
    pub contact_index: ContactIndex,
    retiring: Vec<usize>,
    pub ccd: CcdScratch,
    seam_entries: Vec<SeamEntry>,
    seams: Vec<Seam>,
    pub table: PersistentPairTable,
    pub keys: Vec<PairKey>,
    pub candidates: Vec<PairKey>,
    candidate_mask: Vec<u8>,
    pub root_runs: Vec<spatial::Run>,
    pub found: Vec<(u32, u32)>,
    pub query_chunks: Box<[Vec<(u32, u32)>]>,
    pub moved: Vec<u32>,
    blocks: Vec<NarrowBlock>,
    hull_bounds: HullBounds,
    awake_rots: Vec<Mat3>,
    sat_keys: Vec<PairKey>,
    right_shifts: Vec<(usize, usize)>,
    has_mesh_cache: bool,
    mesh_cache_keys: Vec<PairKey>,
    mesh_cache_scratch: Vec<(PairKey, [ShapeId; 2], geom::trimesh::MeshCandidateCache3d)>,
    offsets: Vec<usize>,
    pub(super) merge_pair_offsets: Vec<usize>,
    end_flags: Vec<u8>,
    finalize_proxy: Vec<FinalizeProxy>,
    finalize_children: Vec<FinalizeChild>,
    pub deferred_stage_moves: bool,
    pub next: Contacts,
    transitions: Vec<bool>,
    pub wakes: WakeQueue,
    preview: NarrowBlock,
    pub supports: SupportIndex,
    pub members: Vec<u32>,
    pub sleep: Vec<u32>,
    pub suppressed: Vec<(BodyId, BodyId)>,
    pub dirty_keys: bool,
    pub relink: bool,
    pub sleeping_changed: bool,
    pub static_changed: bool,
    pub parked_sensors: Vec<PairKey>,
    pub planes_changed: bool,
    pub hook_cache: hooks::HookCache,
    pub modified_contacts: bool,
    pub override_indices: Vec<Vec<u32>>,
    pub override_pool: Vec<SolverContact3d>,
    // Global invalidation (restore, decode or origin shift) takes precedence over local edits.
    pub chunks_changed: bool,
    pub chunk_awake_queries: u64,
    pub chunk_dirty_bounds: Vec<Aabb3>,
    pub halo_ids: Vec<ShapeId>,
    pub tlas_rebuilds: u64,
    pub persistent_contacts: bool,
    contacts_mutated: bool,
}

impl Default for Broad {
    fn default() -> Self {
        let mut query_chunks = Vec::with_capacity(32);
        query_chunks.resize_with(32, Vec::new);
        Self {
            link_order: Default::default(),
            contact_index: Default::default(),
            retiring: Vec::new(),
            ccd: Default::default(),
            seam_entries: Vec::new(),
            seams: Vec::new(),
            table: Default::default(),
            keys: Vec::new(),
            candidates: Vec::new(),
            candidate_mask: Vec::new(),
            root_runs: Vec::new(),
            found: Vec::new(),
            query_chunks: query_chunks.into_boxed_slice(),
            moved: Vec::new(),
            blocks: Vec::new(),
            hull_bounds: Default::default(),
            awake_rots: Vec::new(),
            sat_keys: Vec::new(),
            right_shifts: Vec::new(),
            has_mesh_cache: false,
            mesh_cache_keys: Vec::new(),
            mesh_cache_scratch: Vec::new(),
            offsets: Vec::new(),
            merge_pair_offsets: Vec::new(),
            end_flags: Vec::new(),
            finalize_proxy: Vec::new(),
            finalize_children: Vec::new(),
            deferred_stage_moves: false,
            next: Default::default(),
            transitions: Vec::new(),
            wakes: Default::default(),
            preview: Default::default(),
            supports: SupportIndex::default(),
            members: Vec::new(),
            sleep: Vec::new(),
            suppressed: Vec::new(),
            dirty_keys: false,
            relink: false,
            sleeping_changed: false,
            static_changed: false,
            parked_sensors: Vec::new(),
            planes_changed: false,
            hook_cache: Default::default(),
            modified_contacts: false,
            override_indices: Vec::new(),
            override_pool: Vec::new(),
            chunks_changed: false,
            chunk_awake_queries: 0,
            chunk_dirty_bounds: Vec::new(),
            halo_ids: Vec::new(),
            tlas_rebuilds: 0,
            persistent_contacts: false,
            contacts_mutated: false,
        }
    }
}

impl Broad {
    #[inline(never)]
    pub(super) fn new_boxed() -> Box<Self> {
        Box::new(Self::default())
    }

    pub(super) fn warm_mesh_scratches(&mut self) {
        self.preview.mesh_scratch.warm();
        for block in &mut self.blocks {
            block.mesh_scratch.warm();
        }
    }
}
pub(super) fn sorted(a: BodyId, b: BodyId) -> (BodyId, BodyId) {
    (a.min(b), a.max(b))
}

/// World-space cached patch impulses, in canonical shape order.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
#[repr(C)]
pub struct ContactImpulse3d {
    /// Unit normal from the lower handle to the higher one.
    pub normal: Vec3,
    /// Normal impulses in the original manifold slots. Disabled and unused slots are zero.
    pub point_loads: [f32; 4],
    /// Total compressive impulse.
    pub load: f32,
    /// Coulomb-limited tangential impulse.
    pub friction: Vec3,
    /// Rolling torque impulse in the contact plane.
    pub rolling: Vec3,
    /// Twist torque impulse about the contact normal.
    pub twist: f32,
}

const _: () = {
    use ::core::mem::{align_of, offset_of, size_of};
    assert!(size_of::<ContactImpulse3d>() == 60);
    assert!(align_of::<ContactImpulse3d>() == 4);
    assert!(offset_of!(ContactImpulse3d, normal) == 0);
    assert!(offset_of!(ContactImpulse3d, point_loads) == 12);
    assert!(offset_of!(ContactImpulse3d, load) == 28);
    assert!(offset_of!(ContactImpulse3d, friction) == 32);
    assert!(offset_of!(ContactImpulse3d, rolling) == 44);
    assert!(offset_of!(ContactImpulse3d, twist) == 56);
};
impl<P: WorldPos3> World3dCore<P> {
    /// Inspect one active contact patch without mutating the solver cache.
    pub fn contact_impulse(
        &self,
        a: ShapeId,
        b: ShapeId,
        patch: usize,
    ) -> Option<ContactImpulse3d> {
        let c = &self.s.contacts;
        let p = c.live_pairs().find(|p| p.shapes == [a.min(b), a.max(b)])?;
        let w = c.warm(p).get(patch)?;
        Some(w.impulse())
    }
}
impl Warm {
    pub(super) fn impulse(&self) -> ContactImpulse3d {
        let w = self;
        ContactImpulse3d {
            normal: w.normal,
            load: w.reported.iter().sum(),
            point_loads: w.reported,
            friction: w.slide,
            rolling: w.roll,
            twist: w.spin,
        }
    }
}

#[test]
fn rotated_compound_stack_cold_and_warm_sat_match_every_tick() {
    let mut warm = World3d::new();
    let floor = warm
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
        .unwrap();
    warm.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(10., 0.5, 10.)).unwrap(),
        )),
    )
    .unwrap();
    let mut desc = MutableCompoundShape3d::new();
    for x in [-0.19, 0.19] {
        desc.add_child(
            Shape3d::Box(Box3d::try_new(Vec3::new(0.18, 0.35, 0.32)).unwrap()),
            Transform3 {
                p: Vec3::X * x,
                ..Transform3::IDENTITY
            },
            1.,
        )
        .unwrap();
    }
    let mut seed = 721u32;
    for i in 0..20 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let a = (seed >> 8) as f32 / 16777216. - 0.5;
        let mut b = BodyDesc3d::dynamic_at(Vec3::new(
            (i % 4) as f32 * 0.81,
            0.36 + (i / 4) as f32 * 0.74,
            0.,
        ));
        b.rotation = Quat::from_axis_angle(Vec3::new(1., 2., 3.).normalize_or_zero(), a);
        let id = warm.create_body(b).unwrap();
        warm.attach_mutable_compound(id, &desc).unwrap();
    }
    let mut snapshot = World3dSnapshot::default();
    warm.capture_snapshot(&mut snapshot);
    let mut cold = World3d::new();
    cold.restore_snapshot(&snapshot).unwrap();
    let dt = 1. / 60.;
    warm.detect(dt, &InlineScheduler, &AllowAllContactFilter, None)
        .unwrap();
    cold.detect(dt, &InlineScheduler, &AllowAllContactFilter, None)
        .unwrap();
    for tick in 0..32 {
        cold.broad.clear_sat_cache();
        warm.step(dt).unwrap();
        cold.step(dt).unwrap();
        if tick == 0 {
            assert!(warm.step_profile().recycled_boxes > 0);
        }
        assert_eq!(cold.step_profile().recycled_boxes, 0);
        assert_eq!(
            warm.state_digest(DigestMode::ExactInternal).unwrap(),
            cold.state_digest(DigestMode::ExactInternal).unwrap(),
            "tick {tick}"
        );
    }
}

#[test]
fn moving_boxes_only_populate_axis_slots() {
    let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    let shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
    for i in 0..2 {
        let mut b = BodyDesc3d::dynamic_at(Vec3::X * (i as f32 * 0.98));
        b.angular_velocity = Vec3::Z * (i as f32 + 1.);
        let id = w.create_body(b).unwrap();
        w.attach_shape(id, shape.clone()).unwrap();
    }
    for _ in 0..3 {
        w.step(1. / 60.).unwrap();
        let block = &w.broad.blocks[0];
        assert!(block.axes[0].is_some());
        assert!(block.boxes.is_empty());
        assert!(block.patches.is_empty());
    }
}

#[test]
fn offset_box_sweep_matches_corner_oracle_across_thresholds() {
    let mut w = World3d::new();
    let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let mut shapes = Vec::new();
    for p in [Vec3::X * 0.24, -Vec3::Y * 0.12, Vec3::Z * 0.125] {
        let mut d = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.18, 0.18, 0.23)).unwrap(),
        ));
        d.local_transform.p = p;
        shapes.push(w.attach_shape(id, d).unwrap());
    }
    let slot = w.s.slot(id).unwrap();
    let sim = w.s.sim(slot);
    for i in 0..128 {
        let angle = i as f32 / 500.;
        let axis = Vec3::new(0.1, 0.5 - angle, angle).normalize_or_zero();
        let rotation = Quat::from_axis_angle(axis, angle);
        let spin = ccd::turn(Quat::IDENTITY, rotation);
        let angle = spin.length();
        for delta in [0., 0.025, 0.089999, 0.09] {
            let v = BodyState3d {
                delta_rot: rotation,
                delta_pos: Vec3::X * delta,
                ..Default::default()
            };
            let expected = shapes.iter().any(|&sh| {
                let d = w.shape(sh).unwrap();
                let threshold = ccd::sweep_threshold(&d.shape);
                let radius = ccd::rotation_radius(sim, d, spin);
                w.solver
                    .fast_translation(slot.local_index as usize, v.delta_pos, threshold)
                    || (radius > 0.
                        && (angle >= 0.25 || v.delta_pos.length() + angle * radius >= threshold))
            });
            assert_eq!(
                expected,
                World3d::body_needs_sweep(sim, &v, slot, &w.s.shapes, &w.solver, 1. / 60.)
            );
        }
    }
}
