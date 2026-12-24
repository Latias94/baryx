use crate::{
    Result, finite, require,
    state::{Frame, Pin},
};
use alloc::{sync::Arc, vec::Vec};
use baryx_3d::{BodyId, DVec3, Vec3, WorldExtension, WorldPos3};
use baryx_foundation::{
    hash::CanonicalHasher,
    math::{canonicalize_zero_f64, flush_subnormal_f32},
};
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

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
