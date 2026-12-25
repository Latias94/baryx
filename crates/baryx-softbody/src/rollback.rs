use crate::{
    Result, SoftBodyRayHit3d,
    asset::TearAdjacency,
    finite, require,
    state::{Frame, Pin, count_bits},
};
use alloc::{sync::Arc, vec::Vec};
use baryx_3d::{Aabb3, BodyId, DVec3, Vec3, WorldExtension, WorldPos3};
use baryx_foundation::{
    hash::CanonicalHasher,
    math::{abs_f64, canonicalize_zero_f64, clamp_f64, flush_subnormal_f32, min_f64, sqrt_f64},
};
use core::ops::Range;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

const HEADER_WORDS: usize = 18;
const FLAGS_OFFSET: usize = 17;
const PARTICLE_STRIDE: usize = 12;
const PARTICLE_X_OFFSET: usize = 3;
const PARTICLE_VEL_OFFSET: usize = 6;
const PARTICLE_ANCHOR_OFFSET: usize = 9;
const SKINNED_STRIDE: usize = 9;

const FLAG_SLEEPING: u32 = 1 << 0;
const FLAG_SKINNED_INIT: u32 = 1 << 1;
const FLAG_SKINNED_HAS_PREV: u32 = 1 << 2;

// Only the controller and the host extension access this fixed wire image.
// No scheduler, host code or user callback runs under the guard.
pub(crate) struct Shared {
    id: u32,
    config: [u8; 32],
    locked: AtomicBool,
    words: Vec<AtomicU32>,
    edges: Range<usize>,
    bends: Range<usize>,
    faces: Range<usize>,
}

struct Guard<'a>(&'a AtomicBool);
impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release)
    }
}

pub(crate) struct SharedDebugReader<'a> {
    shared: &'a Shared,
    particle_count: usize,
    shift: DVec3,
    pub sleeping: bool,
    pub skinned_init: bool,
}

impl SharedDebugReader<'_> {
    fn relative(&self, offset: usize) -> Vec3 {
        (self.shift + DVec3::from(self.shared.load_vec3(offset))).sub_to_f32(DVec3::ZERO)
    }

    pub fn edge_torn(&self, i: usize) -> bool {
        self.shared.bit(self.shared.edges.start, i)
    }

    pub fn bend_torn(&self, i: usize) -> bool {
        self.shared.bit(self.shared.bends.start, i)
    }

    pub fn face_torn(&self, i: usize) -> bool {
        self.shared.bit(self.shared.faces.start, i)
    }

    #[inline]
    pub fn x(&self, index: usize) -> Vec3 {
        self.relative(HEADER_WORDS + index * PARTICLE_STRIDE + PARTICLE_X_OFFSET)
    }

    #[inline]
    pub fn pin_tag(&self, index: usize) -> u32 {
        self.shared.words[HEADER_WORDS + index * PARTICLE_STRIDE].load(Ordering::Relaxed)
    }

    #[inline]
    pub fn pin_anchor(&self, index: usize) -> Vec3 {
        self.relative(HEADER_WORDS + index * PARTICLE_STRIDE + PARTICLE_ANCHOR_OFFSET)
    }

    #[inline]
    pub fn skinned_target(&self, skinned_index: usize) -> Vec3 {
        let base =
            HEADER_WORDS + self.particle_count * PARTICLE_STRIDE + skinned_index * SKINNED_STRIDE;
        self.relative(base)
    }

    #[inline]
    pub fn skinned_normal(&self, skinned_index: usize) -> Vec3 {
        let base = HEADER_WORDS
            + self.particle_count * PARTICLE_STRIDE
            + skinned_index * SKINNED_STRIDE
            + 6;
        self.shared.load_vec3(base)
    }
}

impl Shared {
    pub fn new<P: WorldPos3>(id: u32, config: [u8; 32], frame: &Frame<P>) -> Self {
        let mut words = Vec::new();
        frame.encode(|v| words.push(AtomicU32::new(v)));
        let start = HEADER_WORDS
            + frame.x.len() * PARTICLE_STRIDE
            + frame.skinned_curr.len() * SKINNED_STRIDE;
        let edges = start..start + frame.torn_edges.len();
        let bends = edges.end..edges.end + frame.torn_bends.len();
        let faces = bends.end..bends.end + frame.torn_faces.len();
        debug_assert_eq!(faces.end, words.len());
        Self {
            edges,
            bends,
            faces,
            id,
            config,
            locked: AtomicBool::new(false),
            words,
        }
    }

    fn lock(&self) -> Guard<'_> {
        while self
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        Guard(&self.locked)
    }

    fn read(&self) -> impl Iterator<Item = u32> + '_ {
        self.words.iter().map(|v| v.load(Ordering::Relaxed))
    }

    pub fn load<P: WorldPos3>(&self, f: &mut Frame<P>) {
        let _guard = self.lock();
        f.decode(self.read());
    }

    fn write<P: WorldPos3>(&self, f: &Frame<P>) {
        let mut i = 0;
        f.encode(|v| {
            self.words[i].store(v, Ordering::Relaxed);
            i += 1;
        });
    }

    pub fn publish<P: WorldPos3>(&self, f: &Frame<P>, backup: &mut Frame<P>) {
        let _guard = self.lock();
        backup.decode(self.read());
        self.write(f);
    }

    pub fn store<P: WorldPos3>(&self, f: &Frame<P>) {
        let _guard = self.lock();
        self.write(f);
    }

    fn has_tears(&self) -> bool {
        self.words[self.edges.start..]
            .iter()
            .any(|w| w.load(Ordering::Relaxed) != 0)
    }

    pub fn hash(&self, h: &mut CanonicalHasher) {
        for w in self.config.as_chunks::<4>().0 {
            h.push_u32(u32::from_le_bytes(*w));
        }
        let _guard = self.lock();
        // Intact meshes omit the all-zero tear suffix to stay bit-compatible with v0.3.0.
        // Any nonzero tear mask word commits all three masks to both the digest and Tier-1 wire image.
        let end = if self.has_tears() {
            self.words.len()
        } else {
            self.edges.start
        };
        for w in self.read().take(end) {
            h.push_u32(w);
        }
    }

    // Caller holds the shared guard throughout each lookup or traversal.
    fn bit(&self, start: usize, i: usize) -> bool {
        self.words[start + i / 32].load(Ordering::Relaxed) & (1 << (i % 32)) != 0
    }

    pub fn is_edge_torn(&self, i: usize) -> bool {
        let _guard = self.lock();
        self.bit(self.edges.start, i)
    }

    pub fn is_face_torn(&self, i: usize) -> bool {
        let _guard = self.lock();
        self.bit(self.faces.start, i)
    }

    fn count(&self, range: Range<usize>) -> usize {
        let _guard = self.lock();
        count_bits(self.words[range].iter().map(|w| w.load(Ordering::Relaxed)))
    }

    pub fn torn_edge_count(&self) -> usize {
        self.count(self.edges.clone())
    }

    pub fn torn_face_count(&self) -> usize {
        self.count(self.faces.clone())
    }

    pub fn is_sleeping(&self) -> bool {
        let _guard = self.lock();
        (self.words[FLAGS_OFFSET].load(Ordering::Relaxed) & FLAG_SLEEPING) != 0
    }

    /// Read each batch from one coherent frame, then release the lock before invoking the sink.
    pub(crate) fn debug_batches<P: WorldPos3, T: Copy>(
        &self,
        origin: P,
        particle_count: usize,
        count: usize,
        read: impl Fn(&SharedDebugReader<'_>, usize) -> Option<T>,
        mut emit: impl FnMut(T),
    ) {
        const BATCH: usize = 64;
        let mut batch = [None; BATCH];
        for start in (0..count).step_by(BATCH) {
            let items = &mut batch[..(count - start).min(BATCH)];
            {
                let _guard = self.lock();
                let flags = self.words[FLAGS_OFFSET].load(Ordering::Relaxed);
                let reader = SharedDebugReader {
                    shared: self,
                    particle_count,
                    shift: self.load_origin::<P>().to_dvec3() - origin.to_dvec3(),
                    sleeping: flags & FLAG_SLEEPING != 0,
                    skinned_init: flags & FLAG_SKINNED_INIT != 0,
                };
                for (i, item) in items.iter_mut().enumerate() {
                    *item = read(&reader, start + i);
                }
            }
            for &item in items.iter().flatten() {
                emit(item);
            }
        }
    }

    fn load_origin<P: WorldPos3>(&self) -> P {
        let wide = |offset: usize| {
            f64::from_bits(
                u64::from(self.words[offset].load(Ordering::Relaxed))
                    | (u64::from(self.words[offset + 1].load(Ordering::Relaxed)) << 32),
            )
        };
        P::from_dvec3(DVec3::new(wide(0), wide(2), wide(4)))
    }

    fn load_vec3(&self, offset: usize) -> Vec3 {
        Vec3::new(
            f32::from_bits(self.words[offset].load(Ordering::Relaxed)),
            f32::from_bits(self.words[offset + 1].load(Ordering::Relaxed)),
            f32::from_bits(self.words[offset + 2].load(Ordering::Relaxed)),
        )
    }

    pub fn particle_position<P: WorldPos3>(&self, index: usize) -> P {
        let _guard = self.lock();
        let origin = self.load_origin::<P>();
        let x = self.load_vec3(HEADER_WORDS + index * PARTICLE_STRIDE + PARTICLE_X_OFFSET);
        origin.add_f32(x)
    }

    pub fn particle_velocity(&self, index: usize) -> Vec3 {
        let _guard = self.lock();
        self.load_vec3(HEADER_WORDS + index * PARTICLE_STRIDE + PARTICLE_VEL_OFFSET)
    }

    pub fn read_positions<P: WorldPos3>(&self, count: usize, out: &mut [P]) {
        let _guard = self.lock();
        let origin = self.load_origin::<P>();
        for (i, dst) in out[..count].iter_mut().enumerate() {
            let x = self.load_vec3(HEADER_WORDS + i * PARTICLE_STRIDE + PARTICLE_X_OFFSET);
            *dst = origin.add_f32(x);
        }
    }

    pub fn read_velocities(&self, count: usize, out: &mut [Vec3]) {
        let _guard = self.lock();
        for (i, dst) in out[..count].iter_mut().enumerate() {
            *dst = self.load_vec3(HEADER_WORDS + i * PARTICLE_STRIDE + PARTICLE_VEL_OFFSET);
        }
    }

    pub fn read_positions_relative_to<P: WorldPos3>(
        &self,
        count: usize,
        origin: P,
        out: &mut [Vec3],
    ) -> Result<usize> {
        let _guard = self.lock();
        let frame_origin = self.load_origin::<P>();
        let shift = frame_origin.to_dvec3() - origin.to_dvec3();
        finite(shift.is_finite())?;
        for i in 0..count {
            let x = self.load_vec3(HEADER_WORDS + i * PARTICLE_STRIDE + PARTICLE_X_OFFSET);
            let rel = DVec3::new(
                shift.x + f64::from(x.x),
                shift.y + f64::from(x.y),
                shift.z + f64::from(x.z),
            )
            .sub_to_f32(DVec3::ZERO);
            finite(rel.is_finite())?;
        }
        for (i, dst) in out[..count].iter_mut().enumerate() {
            let x = self.load_vec3(HEADER_WORDS + i * PARTICLE_STRIDE + PARTICLE_X_OFFSET);
            *dst = DVec3::new(
                shift.x + f64::from(x.x),
                shift.y + f64::from(x.y),
                shift.z + f64::from(x.z),
            )
            .sub_to_f32(DVec3::ZERO);
        }
        Ok(count)
    }

    pub fn world_aabb<P: WorldPos3>(&self, radii: &[f32], margin: f32) -> Aabb3 {
        let _guard = self.lock();
        let origin = self.load_origin::<P>();
        let mut lo = self.load_vec3(HEADER_WORDS + PARTICLE_X_OFFSET);
        let mut hi = lo;
        for (i, &radius) in radii.iter().enumerate() {
            let x = self.load_vec3(HEADER_WORDS + i * PARTICLE_STRIDE + PARTICLE_X_OFFSET);
            let pad = Vec3::splat(radius + margin);
            lo = lo.min(x - pad);
            hi = hi.max(x + pad);
        }
        origin.conservative_world_aabb(Aabb3::new(lo, hi))
    }

    /// Zero-allocation double-precision Moller-Trumbore raycast against surface triangles.
    pub fn cast_ray<P: WorldPos3>(
        &self,
        count: usize,
        faces: &[[usize; 3]],
        ray_origin: P,
        dir: Vec3,
        max_t: f32,
    ) -> Result<Option<SoftBodyRayHit3d<P>>> {
        finite(ray_origin.to_dvec3().is_finite() && dir.is_finite() && max_t.is_finite())?;
        require(dir != Vec3::ZERO && max_t >= 0.0)?;
        if faces.is_empty() || count == 0 {
            return Ok(None);
        }
        let _guard = self.lock();
        let frame_origin = self.load_origin::<P>();
        let o = ray_origin.to_dvec3() - frame_origin.to_dvec3();
        let d = DVec3::new(f64::from(dir.x), f64::from(dir.y), f64::from(dir.z));
        let mut best_t = f64::from(max_t);

        // Coarse local AABB slab reject before scanning triangles.
        let mut lo = self.load_vec3(HEADER_WORDS + PARTICLE_X_OFFSET);
        let mut hi = lo;
        for i in 1..count {
            let p = self.load_vec3(HEADER_WORDS + i * PARTICLE_STRIDE + PARTICLE_X_OFFSET);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        if !ray_aabb_intersects(o, d, best_t, lo, hi) {
            return Ok(None);
        }

        let mut best: Option<(f64, usize, [f32; 3], Vec3, bool)> = None;
        for (face_index, &[i0, i1, i2]) in faces.iter().enumerate() {
            if self.bit(self.faces.start, face_index) {
                continue;
            }
            let p0 = self.load_vec3(HEADER_WORDS + i0 * PARTICLE_STRIDE + PARTICLE_X_OFFSET);
            let p1 = self.load_vec3(HEADER_WORDS + i1 * PARTICLE_STRIDE + PARTICLE_X_OFFSET);
            let p2 = self.load_vec3(HEADER_WORDS + i2 * PARTICLE_STRIDE + PARTICLE_X_OFFSET);

            let a = DVec3::new(f64::from(p0.x), f64::from(p0.y), f64::from(p0.z));
            let b = DVec3::new(f64::from(p1.x), f64::from(p1.y), f64::from(p1.z));
            let c = DVec3::new(f64::from(p2.x), f64::from(p2.y), f64::from(p2.z));

            let e1 = b - a;
            let e2 = c - a;
            let pvec = dvec_cross(d, e2);
            let det = dvec_dot(e1, pvec);
            if abs_f64(det) < 1e-18 {
                continue;
            }
            let inv_det = 1.0 / det;
            let tvec = o - a;
            let u = dvec_dot(tvec, pvec) * inv_det;
            if !(-1e-9..=1.0 + 1e-9).contains(&u) {
                continue;
            }
            let qvec = dvec_cross(tvec, e1);
            let v = dvec_dot(d, qvec) * inv_det;
            if v < -1e-9 || u + v > 1.0 + 1e-9 {
                continue;
            }
            let t = dvec_dot(e2, qvec) * inv_det;
            if t < 0.0 || t > best_t || !t.is_finite() {
                continue;
            }
            if best.is_some_and(|(bt, bi, _, _, _)| t > bt || (t == bt && face_index >= bi)) {
                continue;
            }
            let raw_n = dvec_cross(e1, e2);
            let n_len = sqrt_f64(dvec_dot(raw_n, raw_n));
            if n_len < 1e-18 {
                continue;
            }
            let inv_n = 1.0 / n_len;
            let back_face = det < 0.0;
            let sign = if back_face { -1.0 } else { 1.0 };
            let normal = Vec3::new(
                (raw_n.x * inv_n * sign) as f32,
                (raw_n.y * inv_n * sign) as f32,
                (raw_n.z * inv_n * sign) as f32,
            )
            .flush_subnormal();
            let bu = clamp_f64(u, 0.0, 1.0);
            let bv = clamp_f64(v, 0.0, 1.0 - bu);
            let bw = 1.0 - bu - bv;
            best_t = t;
            best = Some((
                t,
                face_index,
                [bw as f32, bu as f32, bv as f32],
                normal,
                back_face,
            ));
        }

        Ok(best.map(|(t, face_index, barycentric, normal, back_face)| {
            let local_hit = DVec3::new(o.x + d.x * t, o.y + d.y * t, o.z + d.z * t);
            let world_hit = P::from_dvec3(frame_origin.to_dvec3() + local_hit);
            SoftBodyRayHit3d {
                t: flush_subnormal_f32(t as f32),
                point: world_hit,
                normal,
                face_index,
                barycentric,
                back_face,
            }
        }))
    }
}

#[inline]
fn dvec_dot(a: DVec3, b: DVec3) -> f64 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

#[inline]
fn dvec_cross(a: DVec3, b: DVec3) -> DVec3 {
    DVec3::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )
}

fn ray_aabb_intersects(o: DVec3, d: DVec3, max_t: f64, lo: Vec3, hi: Vec3) -> bool {
    let mut tmin = 0.0_f64;
    let mut tmax = max_t;
    for (oc, dc, minc, maxc) in [
        (o.x, d.x, f64::from(lo.x) - 1e-5, f64::from(hi.x) + 1e-5),
        (o.y, d.y, f64::from(lo.y) - 1e-5, f64::from(hi.y) + 1e-5),
        (o.z, d.z, f64::from(lo.z) - 1e-5, f64::from(hi.z) + 1e-5),
    ] {
        if dc == 0.0 {
            if oc < minc || oc > maxc {
                return false;
            }
        } else {
            let inv = 1.0 / dc;
            let (t0, t1) = if inv >= 0.0 {
                ((minc - oc) * inv, (maxc - oc) * inv)
            } else {
                ((maxc - oc) * inv, (minc - oc) * inv)
            };
            if t0 > tmin {
                tmin = t0;
            }
            tmax = min_f64(tmax, t1);
            if tmin > tmax {
                return false;
            }
        }
    }
    true
}

pub(crate) struct Extension<P> {
    pub shared: Arc<Shared>,
    pub tears: Arc<TearAdjacency>,
    pub scratch: Frame<P>,
}

impl<P: WorldPos3> WorldExtension for Extension<P> {
    fn extension_id(&self) -> u32 {
        self.shared.id
    }

    fn on_shift_origin_3d(&mut self, delta: DVec3) -> Result {
        finite(delta.is_finite())?;
        let _guard = self.shared.lock();
        let f = &mut self.scratch;
        f.decode(self.shared.read());
        let p = f.origin.to_dvec3();
        f.origin = P::from_dvec3(DVec3::new(p.x - delta.x, p.y - delta.y, p.z - delta.z));
        f.validate()?;
        self.shared.write(f);
        Ok(())
    }

    fn capture_tier1(&self, out: &mut Vec<u8>) {
        // Reserve full torn capacity upfront so intact <-> torn transitions never reallocate.
        out.reserve(32 + 4 * self.shared.words.len());
        out.extend_from_slice(&self.shared.config);
        let _guard = self.shared.lock();
        let end = if self.shared.has_tears() {
            self.shared.words.len()
        } else {
            self.shared.edges.start
        };
        for w in self.shared.read().take(end) {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }

    fn restore_tier1(&mut self, bytes: &[u8]) -> Result {
        let base_len = 32 + 4 * self.shared.edges.start;
        let full_len = 32 + 4 * self.shared.words.len();
        let has_suffix = if bytes.len() == base_len {
            false
        } else if full_len > base_len && bytes.len() == full_len {
            true
        } else {
            return Err(baryx_3d::PhysicsError::InvalidParameter);
        };
        require(bytes.starts_with(&self.shared.config))?;
        let mut words = bytes[32..]
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes);
        self.scratch.decode(words.clone());
        self.scratch.validate()?;
        if has_suffix {
            // Canonical intact payloads omit an all-zero tear suffix; reject noncanonical zero tails.
            let f = &mut self.scratch;
            require(f.torn_edges.iter().any(|&w| w != 0))?;
            // Reuse the scratch masks. The canonical word comparison below checks both
            // derived masks against the original bytes before publishing anything.
            f.torn_faces.fill(0);
            f.torn_bends.fill(0);
            for (i, &word) in f.torn_edges.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    let edge = i * 32 + bits.trailing_zeros() as usize;
                    self.tears
                        .mark_dependents(edge, &mut f.torn_faces, &mut f.torn_bends);
                    bits &= bits - 1;
                }
            }
        }
        // Reject noncanonical tags, narrowing overflow and unused payload bits.
        let expected_words = if has_suffix {
            self.shared.words.len()
        } else {
            self.shared.edges.start
        };
        let mut emitted = 0usize;
        let mut valid = true;
        self.scratch.encode(|w| {
            if emitted < expected_words {
                valid &= words.next() == Some(w);
            }
            emitted += 1;
        });
        require(valid && words.next().is_none())?;
        self.shared.store(&self.scratch);
        Ok(())
    }

    fn encode_deterministic(&self, h: &mut CanonicalHasher) {
        self.shared.hash(h);
    }
}

fn xyz(p: Vec3) -> [u32; 3] {
    [p.x, p.y, p.z].map(|v| flush_subnormal_f32(v).to_bits())
}

impl<P: WorldPos3> Frame<P> {
    fn encode(&self, mut emit: impl FnMut(u32)) {
        let p = self.origin.to_dvec3();
        for v in [p.x, p.y, p.z] {
            let bits = canonicalize_zero_f64(v).to_bits();
            emit(bits as u32);
            emit((bits >> 32) as u32);
        }
        let tick = self.tick.unwrap_or_default();
        emit(self.tick.is_some() as u32);
        emit(tick as u32);
        emit((tick >> 32) as u32);
        xyz(self.wind).into_iter().for_each(&mut emit);
        xyz(self.last_gravity).into_iter().for_each(&mut emit);
        emit(flush_subnormal_f32(self.sleep_timer).to_bits());
        emit(flush_subnormal_f32(self.skinned_scale).to_bits());
        let mut flags = 0u32;
        if self.sleeping {
            flags |= FLAG_SLEEPING;
        }
        if self.skinned_initialized {
            flags |= FLAG_SKINNED_INIT;
        }
        if self.skinned_has_prev {
            flags |= FLAG_SKINNED_HAS_PREV;
        }
        emit(flags);

        for i in 0..self.x.len() {
            let (tag, body, anchor) = match self.pins[i] {
                Pin::Free => (0, BodyId::NULL, Vec3::ZERO),
                Pin::Fixed(p) => (1, BodyId::NULL, p),
                Pin::Body(id, p) => (2, id, p),
            };
            emit(tag);
            emit(body.index);
            emit(body.generation);
            for v in [self.x[i], self.velocity[i], anchor] {
                xyz(v).into_iter().for_each(&mut emit);
            }
        }
        for k in 0..self.skinned_curr.len() {
            for v in [
                self.skinned_curr[k],
                self.skinned_prev[k],
                self.skinned_normals[k],
            ] {
                xyz(v).into_iter().for_each(&mut emit);
            }
        }
        for mask in [&self.torn_edges, &self.torn_bends, &self.torn_faces] {
            mask.iter().copied().for_each(&mut emit);
        }
    }

    // Length is fixed by the validated asset and checked before decoding external bytes.
    fn decode(&mut self, mut words: impl Iterator<Item = u32>) {
        let mut word = || words.next().unwrap_or_default();
        let mut wide = || f64::from_bits(u64::from(word()) | u64::from(word()) << 32);
        fn vector(next: &mut impl FnMut() -> u32) -> Vec3 {
            Vec3::new(
                f32::from_bits(next()),
                f32::from_bits(next()),
                f32::from_bits(next()),
            )
        }
        self.origin = P::from_dvec3(DVec3::new(wide(), wide(), wide()));
        let present = word();
        let tick = u64::from(word()) | u64::from(word()) << 32;
        self.tick = (present == 1).then_some(tick);
        self.wind = vector(&mut word);
        self.last_gravity = vector(&mut word);
        self.sleep_timer = f32::from_bits(word());
        self.skinned_scale = f32::from_bits(word());
        let flags = word();
        self.sleeping = (flags & FLAG_SLEEPING) != 0;
        self.skinned_initialized = (flags & FLAG_SKINNED_INIT) != 0;
        self.skinned_has_prev = (flags & FLAG_SKINNED_HAS_PREV) != 0;

        for i in 0..self.x.len() {
            let tag = word();
            let id = BodyId::from_raw(word(), word());
            self.x[i] = vector(&mut word);
            self.velocity[i] = vector(&mut word);
            let anchor = vector(&mut word);
            self.pins[i] = match tag {
                1 => Pin::Fixed(anchor),
                2 if !id.is_null() => Pin::Body(id, anchor),
                _ => Pin::Free,
            };
        }
        for k in 0..self.skinned_curr.len() {
            self.skinned_curr[k] = vector(&mut word);
            self.skinned_prev[k] = vector(&mut word);
            self.skinned_normals[k] = vector(&mut word);
        }
        for mask in [
            &mut self.torn_edges,
            &mut self.torn_bends,
            &mut self.torn_faces,
        ] {
            for dst in mask {
                *dst = word();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SoftBodyAsset3d, state::mark_edge_torn};
    use baryx_3d::{BodyPose3d, PhysicsError, Quat};

    #[test]
    fn forged_tail_bits_are_rejected_without_publishing() {
        let asset = SoftBodyAsset3d::cloth_grid(2, 2, 1., 1., 0., 0.).unwrap();
        let mut frame = Frame::new(&asset, BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY)).unwrap();
        let shared = Arc::new(Shared::new(1, [0; 32], &frame));
        let mut ext = Extension {
            shared: shared.clone(),
            tears: asset.tears.clone(),
            scratch: frame.clone(),
        };
        let mut clean = Vec::new();
        ext.capture_tier1(&mut clean);
        assert!(mark_edge_torn(&asset, &mut frame, 0));
        shared.store(&frame);
        let mut cut = Vec::new();
        ext.capture_tier1(&mut cut);
        assert!(clean.len() < cut.len());
        assert_eq!(frame.torn_bends, [1]); // Side of the face, not the hinge itself.
        assert_eq!(frame.torn_faces, [2]);
        // Noncanonical all-zero tear suffix must be rejected without modifying live state.
        let mut zero_suffix = clean.clone();
        zero_suffix.resize(cut.len(), 0);
        assert_eq!(
            ext.restore_tier1(&zero_suffix),
            Err(PhysicsError::InvalidParameter)
        );
        for offset in [shared.edges.start, shared.bends.start, shared.faces.start] {
            let mut invalid = cut.clone();
            invalid[32 + offset * 4 + 3] |= 0x80;
            assert_eq!(
                ext.restore_tier1(&invalid),
                Err(PhysicsError::InvalidParameter)
            );
            let mut actual = Vec::new();
            ext.capture_tier1(&mut actual);
            assert_eq!(actual, cut);
        }
        ext.restore_tier1(&clean).unwrap();
        assert_eq!(shared.torn_edge_count(), 0);
        ext.restore_tier1(&cut).unwrap();
        assert_eq!(shared.torn_face_count(), 1);
    }

    #[test]
    fn inconsistent_tear_dependencies_are_rejected_without_publishing() {
        let asset = SoftBodyAsset3d::cloth_grid(3, 3, 1., 1., 0., 0.).unwrap();
        let mut frame = Frame::new(&asset, BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY)).unwrap();
        let shared = Arc::new(Shared::new(1, [0; 32], &frame));
        let mut ext = Extension {
            shared: shared.clone(),
            tears: asset.tears.clone(),
            scratch: frame.clone(),
        };
        let mut clean = Vec::new();
        ext.capture_tier1(&mut clean);
        assert!(mark_edge_torn(&asset, &mut frame, 0));
        shared.store(&frame);
        let mut cut = Vec::new();
        ext.capture_tier1(&mut cut);
        ext.restore_tier1(&clean).unwrap();
        for offset in [shared.faces.start, shared.bends.start] {
            // Flip every in-range bit independently, including missing and spurious tears.
            for bit in 0..8 {
                let mut forged = cut.clone();
                forged[32 + 4 * offset] ^= 1 << bit;
                assert_eq!(
                    ext.restore_tier1(&forged),
                    Err(PhysicsError::InvalidParameter)
                );
                let mut live = Vec::new();
                ext.capture_tier1(&mut live);
                assert_eq!(live, clean);
            }
        }
        ext.restore_tier1(&cut).unwrap();
        assert_eq!(shared.torn_edge_count(), 1);
    }
}
