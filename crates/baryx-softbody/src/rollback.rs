use crate::{
    Result, finite, require,
    state::{Frame, Pin},
};
use alloc::{sync::Arc, vec::Vec};
use baryx_3d::{Aabb3, BodyId, DVec3, Vec3, WorldExtension, WorldPos3};
use baryx_foundation::{
    hash::CanonicalHasher,
    math::{canonicalize_zero_f64, flush_subnormal_f32},
};
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

const HEADER_WORDS: usize = 12;
const PARTICLE_STRIDE: usize = 23;
const PARTICLE_X_OFFSET: usize = 5;
const PARTICLE_VEL_OFFSET: usize = 11;

// Only the controller and the host extension access this fixed wire image.
// No scheduler, host code or user callback runs under the guard.
pub(crate) struct Shared {
    id: u32,
    config: [u8; 32],
    locked: AtomicBool,
    words: Vec<AtomicU32>,
}

struct Guard<'a>(&'a AtomicBool);
impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release)
    }
}

impl Shared {
    pub fn new<P: WorldPos3>(id: u32, config: [u8; 32], frame: &Frame<P>) -> Self {
        let mut words = Vec::new();
        frame.encode(|v| words.push(AtomicU32::new(v)));
        Self {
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

    pub fn hash(&self, h: &mut CanonicalHasher) {
        for w in self.config.as_chunks::<4>().0 {
            h.push_u32(u32::from_le_bytes(*w));
        }
        let _guard = self.lock();
        for w in self.read() {
            h.push_u32(w);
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
}

pub(crate) struct Extension<P> {
    pub shared: Arc<Shared>,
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
        out.reserve(32 + 4 * self.shared.words.len());
        out.extend_from_slice(&self.shared.config);
        let _guard = self.shared.lock();
        for w in self.shared.read() {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }

    fn restore_tier1(&mut self, bytes: &[u8]) -> Result {
        require(
            bytes.len() == 32 + 4 * self.shared.words.len()
                && bytes.starts_with(&self.shared.config),
        )?;
        let mut words = bytes[32..]
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes);
        self.scratch.decode(words.clone());
        self.scratch.validate()?;
        // Reject noncanonical tags, narrowing overflow and unused payload bits.
        let mut valid = true;
        self.scratch.encode(|w| valid &= words.next() == Some(w));
        require(valid)?;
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
        for i in 0..self.x.len() {
            let (tag, body, anchor) = match self.pins[i] {
                Pin::Free => (0, BodyId::NULL, Vec3::ZERO),
                Pin::Fixed(p) => (1, BodyId::NULL, p),
                Pin::Body(id, p) => (2, id, p),
            };
            let c = self.contacts[i];
            for w in [
                tag,
                body.index,
                body.generation,
                c.body.index,
                c.body.generation,
            ] {
                emit(w);
            }
            for v in [
                self.x[i],
                self.previous[i],
                self.velocity[i],
                anchor,
                c.witness,
                c.impulse,
            ] {
                xyz(v).into_iter().for_each(&mut emit);
            }
        }
        for &v in self.lambda.iter().flatten() {
            emit(flush_subnormal_f32(v).to_bits());
        }
    }
    // Length is fixed by the validated asset and checked before decoding external bytes.
    fn decode(&mut self, mut words: impl Iterator<Item = u32>) {
        let mut word = || words.next().unwrap_or_default();
        let mut wide = || f64::from_bits(u64::from(word()) | u64::from(word()) << 32);
        self.origin = P::from_dvec3(DVec3::new(wide(), wide(), wide()));
        let present = word();
        let tick = u64::from(word()) | u64::from(word()) << 32;
        self.tick = (present == 1).then_some(tick);
        fn vector(next: &mut impl FnMut() -> u32) -> Vec3 {
            Vec3::new(
                f32::from_bits(next()),
                f32::from_bits(next()),
                f32::from_bits(next()),
            )
        }
        self.wind = vector(&mut word);
        for i in 0..self.x.len() {
            let tag = word();
            let id = BodyId::from_raw(word(), word());
            let c = &mut self.contacts[i];
            c.body = BodyId::from_raw(word(), word());
            self.x[i] = vector(&mut word);
            self.previous[i] = vector(&mut word);
            self.velocity[i] = vector(&mut word);
            let anchor = vector(&mut word);
            self.pins[i] = match tag {
                1 => Pin::Fixed(anchor),
                2 if !id.is_null() => Pin::Body(id, anchor),
                _ => Pin::Free,
            };
            c.witness = vector(&mut word);
            c.impulse = vector(&mut word);
        }
        for v in self.lambda.iter_mut().flatten() {
            *v = f32::from_bits(word());
        }
    }
}
