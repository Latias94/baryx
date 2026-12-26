mod codec;
mod debug_reader;

use crate::{
    Result, SoftBodyAsset3d, SoftBodyLod3d,
    asset::TearAdjacency,
    finite,
    hair::RenderStrandBinding3d,
    local_collider::LocalColliderState,
    require,
    skinning::ClothProxySkinning3d,
    state::{Frame, Pin, count_bits},
};
use alloc::{sync::Arc, vec::Vec};
use baryx_3d::{BodyId, BodyPose3d, DVec3, Quat, Vec3, WorldExtension, WorldPos3};
use baryx_foundation::{
    hash::CanonicalHasher,
    math::{canonicalize_zero_f64, flush_subnormal_f32},
};
use core::ops::Range;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use codec::max_wire_words;
#[allow(unused_imports)]
pub(crate) use debug_reader::SharedDebugReader;

const HEADER_WORDS: usize = 18;
const WIND_OFFSET: usize = 9;
const SLEEP_TIMER_OFFSET: usize = 15;
const SKINNED_SCALE_OFFSET: usize = 16;
const FLAGS_OFFSET: usize = 17;
const PARTICLE_STRIDE: usize = 12;
const PARTICLE_X_OFFSET: usize = 3;
const PARTICLE_VEL_OFFSET: usize = 6;
const PARTICLE_ANCHOR_OFFSET: usize = 9;
const SKINNED_STRIDE: usize = 9;

const FLAG_SLEEPING: u32 = 1 << 0;
const FLAG_SKINNED_INIT: u32 = 1 << 1;
const FLAG_SKINNED_HAS_PREV: u32 = 1 << 2;

const SEC_TEARS: u32 = 1 << 0;
const SEC_LOCAL_SPACE: u32 = 1 << 1;
const SEC_RODS: u32 = 1 << 2;
const SEC_LOCAL_COLLIDERS: u32 = 1 << 3;
const SEC_WIND_ZONES: u32 = 1 << 4;
const SEC_LOD: u32 = 1 << 5;
const SEC_PLASTICITY: u32 = 1 << 6;
const SEC_VERTEX_SPLIT: u32 = 1 << 7;
const SEC_ANIM_TARGETS: u32 = 1 << 8;
const SEC_FRAME_META: u32 = 1 << 9;
const ALL_SECTIONS: u32 = SEC_TEARS
    | SEC_LOCAL_SPACE
    | SEC_RODS
    | SEC_LOCAL_COLLIDERS
    | SEC_WIND_ZONES
    | SEC_LOD
    | SEC_PLASTICITY
    | SEC_VERTEX_SPLIT
    | SEC_ANIM_TARGETS
    | SEC_FRAME_META;

const LOCAL_SPACE_WORDS: usize = 33;
const LOD_WORDS: usize = 4;
const FRAME_META_WORDS: usize = 7; // initial_rot(4) + recenter_offset(3)
const SPARE_PARTICLE_STRIDE: usize = 15; // tag, body.idx, body.gen, x(3), vel(3), anchor(3), inv_mass, radius, parent

// Only the controller and the host extension access this fixed wire image.
// No scheduler, host code or user callback runs under the guard.
pub(crate) struct Shared {
    id: u32,
    config: [u8; 32],
    locked: AtomicBool,
    generation: AtomicU32,
    words: Vec<AtomicU32>,
    live_len: AtomicU32,
    section_mask: AtomicU32,
    active_particles: AtomicU32,
    active_edges: AtomicU32,
    local_collider_count: AtomicU32,
    local_frame_active: AtomicBool,
    ref_rot_bits: [AtomicU32; 4],
    initial_rot_bits: [AtomicU32; 4],
    recenter_offset_bits: [AtomicU32; 3],
    lod_blend_bits: AtomicU32,
    lod_interval: AtomicU32,
    sec_offsets: [AtomicU32; 9],
    base_words: usize,
    base_particles: usize,
    base_edges: usize,
    extra_edge_capacity: usize,
    edges: Range<usize>,
    bends: Range<usize>,
    faces: Range<usize>,
    asset: Arc<SoftBodyAsset3d>,
}

struct Guard<'a>(&'a AtomicBool);
impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release)
    }
}

impl Shared {
    pub fn new<P: WorldPos3>(
        id: u32,
        config: [u8; 32],
        asset: Arc<SoftBodyAsset3d>,
        frame: &Frame<P>,
    ) -> Self {
        let base_words = HEADER_WORDS
            + frame.base_particles * PARTICLE_STRIDE
            + frame.skinned_curr.len() * SKINNED_STRIDE;
        let tear_start = base_words + 1;
        let edges = tear_start..tear_start + frame.torn_edges.len();
        let bends = edges.end..edges.end + frame.torn_bends.len();
        let faces = bends.end..bends.end + frame.torn_faces.len();
        let max_words = max_wire_words(&asset, frame);
        let words: Vec<AtomicU32> = (0..max_words).map(|_| AtomicU32::new(0)).collect();
        let shared = Self {
            id,
            config,
            locked: AtomicBool::new(false),
            generation: AtomicU32::new(1),
            words,
            live_len: AtomicU32::new(0),
            section_mask: AtomicU32::new(0),
            active_particles: AtomicU32::new(frame.active_particles as u32),
            active_edges: AtomicU32::new(frame.active_edges as u32),
            local_collider_count: AtomicU32::new(frame.local_collider_count as u32),
            local_frame_active: AtomicBool::new(frame.local_frame_active),
            ref_rot_bits: [
                AtomicU32::new(frame.ref_rot.x.to_bits()),
                AtomicU32::new(frame.ref_rot.y.to_bits()),
                AtomicU32::new(frame.ref_rot.z.to_bits()),
                AtomicU32::new(frame.ref_rot.w.to_bits()),
            ],
            initial_rot_bits: [
                AtomicU32::new(frame.initial_rot.x.to_bits()),
                AtomicU32::new(frame.initial_rot.y.to_bits()),
                AtomicU32::new(frame.initial_rot.z.to_bits()),
                AtomicU32::new(frame.initial_rot.w.to_bits()),
            ],
            recenter_offset_bits: [
                AtomicU32::new(frame.recenter_offset.x.to_bits()),
                AtomicU32::new(frame.recenter_offset.y.to_bits()),
                AtomicU32::new(frame.recenter_offset.z.to_bits()),
            ],
            lod_blend_bits: AtomicU32::new(frame.lod_blend.to_bits()),
            lod_interval: AtomicU32::new(frame.lod_step_interval),
            sec_offsets: core::array::from_fn(|_| AtomicU32::new(0)),
            base_words,
            base_particles: frame.base_particles,
            base_edges: frame.base_edges,
            extra_edge_capacity: frame.extra_edge_capacity,
            edges,
            bends,
            faces,
            asset,
        };
        shared.write(frame);
        shared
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

    fn read_live(&self) -> impl Iterator<Item = u32> + '_ {
        let len = self.live_len.load(Ordering::Relaxed) as usize;
        self.words[..len].iter().map(|v| v.load(Ordering::Relaxed))
    }

    pub fn load<P: WorldPos3>(&self, f: &mut Frame<P>) -> Result {
        let _guard = self.lock();
        let len = self.live_len.load(Ordering::Relaxed) as usize;
        let res = f.decode_canonical(&self.asset, len, self.read_live());
        debug_assert!(res.is_ok(), "Shared canonical load failed: {res:?}");
        res
    }

    fn write<P: WorldPos3>(&self, f: &Frame<P>) {
        let mut i = 0usize;
        let mut offsets = [0u32; 9];
        let mask = f.section_mask(&self.asset);
        f.encode_canonical(&self.asset, mask, &mut offsets, |v| {
            self.words[i].store(v, Ordering::Relaxed);
            i += 1;
        });
        debug_assert!(i <= self.words.len());
        self.live_len.store(i as u32, Ordering::Relaxed);
        self.section_mask.store(mask, Ordering::Relaxed);
        self.active_particles
            .store(f.active_particles as u32, Ordering::Relaxed);
        self.active_edges
            .store(f.active_edges as u32, Ordering::Relaxed);
        self.local_collider_count
            .store(f.local_collider_count as u32, Ordering::Relaxed);
        self.local_frame_active
            .store(f.local_frame_active, Ordering::Relaxed);
        self.ref_rot_bits[0].store(f.ref_rot.x.to_bits(), Ordering::Relaxed);
        self.ref_rot_bits[1].store(f.ref_rot.y.to_bits(), Ordering::Relaxed);
        self.ref_rot_bits[2].store(f.ref_rot.z.to_bits(), Ordering::Relaxed);
        self.ref_rot_bits[3].store(f.ref_rot.w.to_bits(), Ordering::Relaxed);
        self.initial_rot_bits[0].store(f.initial_rot.x.to_bits(), Ordering::Relaxed);
        self.initial_rot_bits[1].store(f.initial_rot.y.to_bits(), Ordering::Relaxed);
        self.initial_rot_bits[2].store(f.initial_rot.z.to_bits(), Ordering::Relaxed);
        self.initial_rot_bits[3].store(f.initial_rot.w.to_bits(), Ordering::Relaxed);
        self.recenter_offset_bits[0].store(f.recenter_offset.x.to_bits(), Ordering::Relaxed);
        self.recenter_offset_bits[1].store(f.recenter_offset.y.to_bits(), Ordering::Relaxed);
        self.recenter_offset_bits[2].store(f.recenter_offset.z.to_bits(), Ordering::Relaxed);
        self.lod_blend_bits
            .store(f.lod_blend.to_bits(), Ordering::Relaxed);
        self.lod_interval
            .store(f.lod_step_interval, Ordering::Relaxed);
        for (dst, &off) in self.sec_offsets.iter().zip(&offsets) {
            dst.store(off, Ordering::Relaxed);
        }
    }

    pub fn publish<P: WorldPos3>(&self, f: &Frame<P>, backup: &mut Frame<P>) -> Result {
        let _guard = self.lock();
        let len = self.live_len.load(Ordering::Relaxed) as usize;
        let res = backup.decode_canonical(&self.asset, len, self.read_live());
        debug_assert!(
            res.is_ok(),
            "Shared canonical backup decode failed: {res:?}"
        );
        res?;
        self.write(f);
        Ok(())
    }

    #[inline]
    pub fn generation(&self) -> u32 {
        self.generation.load(Ordering::Acquire)
    }

    #[inline]
    fn bump_generation_locked(&self) {
        let next = self.generation.load(Ordering::Relaxed).wrapping_add(1);
        self.generation.store(next, Ordering::Release);
    }

    fn write_dvec3_locked<P: WorldPos3>(&self, offset: usize, pos: P) {
        let p = pos.to_dvec3();
        let mut idx = offset;
        for v in [p.x, p.y, p.z] {
            let bits = canonicalize_zero_f64(v).to_bits();
            self.words[idx].store(bits as u32, Ordering::Relaxed);
            self.words[idx + 1].store((bits >> 32) as u32, Ordering::Relaxed);
            idx += 2;
        }
    }

    fn write_words_locked(&self, offset: usize, slice: &[u32]) {
        for (i, &w) in slice.iter().enumerate() {
            self.words[offset + i].store(w, Ordering::Relaxed);
        }
    }

    fn wake_locked(&self) {
        self.words[SLEEP_TIMER_OFFSET].store(0, Ordering::Relaxed);
        let flags = self.words[FLAGS_OFFSET].load(Ordering::Relaxed);
        self.words[FLAGS_OFFSET].store(flags & !FLAG_SLEEPING, Ordering::Relaxed);
    }

    pub fn store<P: WorldPos3>(&self, f: &Frame<P>) {
        let _guard = self.lock();
        self.write(f);
    }

    fn store_external<P: WorldPos3>(&self, f: &Frame<P>) {
        let _guard = self.lock();
        self.write(f);
        self.bump_generation_locked();
    }

    /// Directly patches the wire words mutated by `set_reference_frame` when `SEC_LOCAL_SPACE`
    /// is already present, matching a full `store` bit-for-bit without re-encoding all words.
    pub fn patch_reference_frame<P: WorldPos3>(&self, f: &Frame<P>) {
        let _guard = self.lock();
        if (self.section_mask.load(Ordering::Relaxed) & SEC_LOCAL_SPACE) == 0 {
            self.write(f);
            return;
        }
        self.write_dvec3_locked(0, f.origin);
        self.words[SLEEP_TIMER_OFFSET].store(
            flush_subnormal_f32(f.sleep_timer).to_bits(),
            Ordering::Relaxed,
        );
        let flags = self.words[FLAGS_OFFSET].load(Ordering::Relaxed);
        let new_flags = if f.sleeping {
            flags | FLAG_SLEEPING
        } else {
            flags & !FLAG_SLEEPING
        };
        self.words[FLAGS_OFFSET].store(new_flags, Ordering::Relaxed);

        let off = self.sec_offsets[0].load(Ordering::Relaxed) as usize;
        self.words[off].store(
            (f.local_frame_active as u32) | ((f.ref_has_delta as u32) << 1),
            Ordering::Relaxed,
        );
        self.words[off + 6].store(
            flush_subnormal_f32(f.ref_step_dt).to_bits(),
            Ordering::Relaxed,
        );
        self.write_dvec3_locked(off + 7, f.ref_pos);
        self.write_words_locked(off + 13, &xyzw(f.ref_rot));

        self.local_frame_active
            .store(f.local_frame_active, Ordering::Relaxed);
        self.ref_rot_bits[0].store(f.ref_rot.x.to_bits(), Ordering::Relaxed);
        self.ref_rot_bits[1].store(f.ref_rot.y.to_bits(), Ordering::Relaxed);
        self.ref_rot_bits[2].store(f.ref_rot.z.to_bits(), Ordering::Relaxed);
        self.ref_rot_bits[3].store(f.ref_rot.w.to_bits(), Ordering::Relaxed);
    }

    /// Directly patches a single local proxy collider entry (20 words) + wake flags.
    pub fn patch_local_collider<P: WorldPos3>(&self, f: &Frame<P>, index: usize) {
        let _guard = self.lock();
        if (self.section_mask.load(Ordering::Relaxed) & SEC_LOCAL_COLLIDERS) == 0
            || index >= self.local_collider_count.load(Ordering::Relaxed) as usize
        {
            self.write(f);
            return;
        }
        let off = self.sec_offsets[2].load(Ordering::Relaxed) as usize;
        let mut cursor = off + 1 + index * LocalColliderState::WORDS_PER_ENTRY;
        f.local_colliders[index].encode(|w| {
            self.words[cursor].store(w, Ordering::Relaxed);
            cursor += 1;
        });
        self.wake_locked();
    }

    /// Directly patches all local proxy collider entries when their count is unchanged and > 0.
    pub fn patch_all_local_colliders<P: WorldPos3>(&self, f: &Frame<P>) {
        let _guard = self.lock();
        let count = f.local_collider_count;
        if count == 0
            || (self.section_mask.load(Ordering::Relaxed) & SEC_LOCAL_COLLIDERS) == 0
            || count != self.local_collider_count.load(Ordering::Relaxed) as usize
        {
            self.write(f);
            return;
        }
        let off = self.sec_offsets[2].load(Ordering::Relaxed) as usize;
        let mut cursor = off + 1;
        for c in &f.local_colliders[..count] {
            c.encode(|w| {
                self.words[cursor].store(w, Ordering::Relaxed);
                cursor += 1;
            });
        }
        self.wake_locked();
    }

    /// Directly patches wind zones when their count is unchanged and > 0.
    pub fn patch_wind_zones<P: WorldPos3>(&self, f: &Frame<P>) {
        let _guard = self.lock();
        let count = f.wind_zone_count;
        if count == 0 || (self.section_mask.load(Ordering::Relaxed) & SEC_WIND_ZONES) == 0 {
            self.write(f);
            return;
        }
        let off = self.sec_offsets[3].load(Ordering::Relaxed) as usize;
        if self.words[off].load(Ordering::Relaxed) as usize != count {
            self.write(f);
            return;
        }
        let mut cursor = off + 2;
        for z in &f.wind_zones[..count] {
            z.encode(|w| {
                self.words[cursor].store(w, Ordering::Relaxed);
                cursor += 1;
            });
        }
        self.wake_locked();
    }

    /// Directly patches global wind vector + wake flags.
    pub fn patch_wind<P: WorldPos3>(&self, f: &Frame<P>) {
        let _guard = self.lock();
        self.write_words_locked(WIND_OFFSET, &xyz(f.wind));
        self.wake_locked();
    }

    /// Directly patches sleep timer and sleeping flag.
    pub fn patch_wake(&self) {
        let _guard = self.lock();
        self.wake_locked();
    }

    /// Directly patches `skinned_scale` + wake flags.
    pub fn patch_skinned_scale<P: WorldPos3>(&self, f: &Frame<P>) {
        let _guard = self.lock();
        self.words[SKINNED_SCALE_OFFSET].store(
            flush_subnormal_f32(f.skinned_scale).to_bits(),
            Ordering::Relaxed,
        );
        self.wake_locked();
    }

    /// Directly patches a single base particle slot (pin, position, velocity) + wake flags.
    pub fn patch_base_particle<P: WorldPos3>(&self, f: &Frame<P>, i: usize) {
        let _guard = self.lock();
        if i >= self.base_particles {
            self.write(f);
            return;
        }
        let base = HEADER_WORDS + i * PARTICLE_STRIDE;
        let (tag, body, anchor) = match f.pins[i] {
            Pin::Free => (0, BodyId::NULL, Vec3::ZERO),
            Pin::Fixed(p) => (1, BodyId::NULL, p),
            Pin::Body(id, p) => (2, id, p),
        };
        self.words[base].store(tag, Ordering::Relaxed);
        self.words[base + 1].store(body.index, Ordering::Relaxed);
        self.words[base + 2].store(body.generation, Ordering::Relaxed);
        self.write_words_locked(base + 3, &xyz(f.x[i]));
        self.write_words_locked(base + 6, &xyz(f.velocity[i]));
        self.write_words_locked(base + 9, &xyz(anchor));
        self.wake_locked();
    }

    pub fn hash(&self, h: &mut CanonicalHasher) {
        for w in self.config.as_chunks::<4>().0 {
            h.push_u32(u32::from_le_bytes(*w));
        }
        let _guard = self.lock();
        for w in self.read_live() {
            h.push_u32(w);
        }
    }

    // Caller holds the shared guard throughout each lookup or traversal.
    fn bit(&self, start: usize, i: usize) -> bool {
        let len = self.live_len.load(Ordering::Relaxed) as usize;
        let idx = start + i / 32;
        if idx >= len {
            return false;
        }
        self.words[idx].load(Ordering::Relaxed) & (1 << (i % 32)) != 0
    }

    fn tear_bit(&self, start: usize, i: usize) -> bool {
        if (self.section_mask.load(Ordering::Relaxed) & SEC_TEARS) == 0 {
            return false;
        }
        self.bit(start, i)
    }

    /// Offsets inside `SEC_VERTEX_SPLIT` (caller holds `self.lock()` and verified `SEC_VERTEX_SPLIT` bit).
    fn split_layout_locked(&self) -> (usize, usize, usize, usize, usize, usize, usize, usize) {
        let split_off = self.sec_offsets[6].load(Ordering::Relaxed) as usize;
        let active_p = self.words[split_off].load(Ordering::Relaxed) as usize;
        let active_e = self.words[split_off + 1].load(Ordering::Relaxed) as usize;
        let spare_p = active_p - self.base_particles;
        let extra_e = active_e - self.base_edges;
        let base_im_off = split_off + 2 + spare_p * SPARE_PARTICLE_STRIDE;
        let faces_off = base_im_off + self.base_particles;
        let edges_off = faces_off + self.asset.faces.len() * 3;
        let extra_props_off = edges_off + active_e * 2;
        let extra_torn_off = extra_props_off + extra_e * 2;
        let extra_torn_words = self.extra_edge_capacity.div_ceil(32);
        let bends_off = extra_torn_off + extra_torn_words;
        let split_marks_off = bends_off + self.asset.bends.len() * 4;
        (
            split_off,
            active_p,
            active_e,
            base_im_off,
            faces_off,
            edges_off,
            extra_torn_off,
            split_marks_off,
        )
    }

    fn is_edge_disabled_locked(&self, i: usize) -> bool {
        let active_e = self.active_edges.load(Ordering::Relaxed) as usize;
        if i >= active_e {
            return false;
        }
        if i < self.base_edges {
            return self.tear_bit(self.edges.start, i);
        }
        let mask = self.section_mask.load(Ordering::Relaxed);
        if (mask & SEC_VERTEX_SPLIT) != 0 {
            let (_, _, _, _, _, _, extra_torn_off, _) = self.split_layout_locked();
            return self.bit(extra_torn_off, i - self.base_edges);
        }
        false
    }

    pub fn is_edge_torn(&self, i: usize) -> bool {
        let _guard = self.lock();
        self.is_edge_disabled_locked(i)
    }

    pub fn is_face_torn(&self, i: usize) -> bool {
        let _guard = self.lock();
        self.tear_bit(self.faces.start, i)
    }

    fn tear_count(&self, range: Range<usize>) -> usize {
        let _guard = self.lock();
        if (self.section_mask.load(Ordering::Relaxed) & SEC_TEARS) == 0 {
            return 0;
        }
        count_bits(self.words[range].iter().map(|w| w.load(Ordering::Relaxed)))
    }

    pub fn torn_edge_count(&self) -> usize {
        let _guard = self.lock();
        (0..self.active_edges.load(Ordering::Relaxed) as usize)
            .filter(|&i| self.is_edge_disabled_locked(i))
            .count()
    }

    pub fn torn_face_count(&self) -> usize {
        self.tear_count(self.faces.clone())
    }

    pub fn is_sleeping(&self) -> bool {
        let _guard = self.lock();
        (self.words[FLAGS_OFFSET].load(Ordering::Relaxed) & FLAG_SLEEPING) != 0
    }

    pub fn active_particle_count(&self) -> usize {
        let _guard = self.lock();
        self.active_particles.load(Ordering::Relaxed) as usize
    }

    pub fn active_edge_count(&self) -> usize {
        let _guard = self.lock();
        self.active_edges.load(Ordering::Relaxed) as usize
    }

    pub fn local_collider_count(&self) -> usize {
        let _guard = self.lock();
        self.local_collider_count.load(Ordering::Relaxed) as usize
    }

    pub fn lod_state(&self) -> SoftBodyLod3d {
        let _guard = self.lock();
        SoftBodyLod3d {
            blend: f32::from_bits(self.lod_blend_bits.load(Ordering::Relaxed)),
            step_interval: self.lod_interval.load(Ordering::Relaxed),
        }
    }

    pub fn reference_frame<P: WorldPos3>(&self) -> Option<BodyPose3d<P>> {
        let _guard = self.lock();
        if !self.local_frame_active.load(Ordering::Relaxed) {
            return None;
        }
        let origin = self.load_origin::<P>();
        let q = self.load_ref_rot_locked();
        Some(BodyPose3d::new(origin, q))
    }

    fn load_ref_rot_locked(&self) -> Quat {
        Quat::from_xyzw(
            f32::from_bits(self.ref_rot_bits[0].load(Ordering::Relaxed)),
            f32::from_bits(self.ref_rot_bits[1].load(Ordering::Relaxed)),
            f32::from_bits(self.ref_rot_bits[2].load(Ordering::Relaxed)),
            f32::from_bits(self.ref_rot_bits[3].load(Ordering::Relaxed)),
        )
    }

    fn load_initial_rot_locked(&self) -> Quat {
        Quat::from_xyzw(
            f32::from_bits(self.initial_rot_bits[0].load(Ordering::Relaxed)),
            f32::from_bits(self.initial_rot_bits[1].load(Ordering::Relaxed)),
            f32::from_bits(self.initial_rot_bits[2].load(Ordering::Relaxed)),
            f32::from_bits(self.initial_rot_bits[3].load(Ordering::Relaxed)),
        )
    }

    fn load_recenter_offset_locked(&self) -> Vec3 {
        Vec3::new(
            f32::from_bits(self.recenter_offset_bits[0].load(Ordering::Relaxed)),
            f32::from_bits(self.recenter_offset_bits[1].load(Ordering::Relaxed)),
            f32::from_bits(self.recenter_offset_bits[2].load(Ordering::Relaxed)),
        )
    }

    fn load_pin_tag_locked(&self, index: usize) -> u32 {
        if index < self.base_particles {
            self.words[HEADER_WORDS + index * PARTICLE_STRIDE].load(Ordering::Relaxed)
        } else {
            let split_off = self.sec_offsets[6].load(Ordering::Relaxed) as usize;
            let spare_idx = index - self.base_particles;
            self.words[split_off + 2 + spare_idx * SPARE_PARTICLE_STRIDE].load(Ordering::Relaxed)
        }
    }

    fn load_particle_x_locked(&self, index: usize) -> Vec3 {
        if index < self.base_particles {
            self.load_vec3(HEADER_WORDS + index * PARTICLE_STRIDE + PARTICLE_X_OFFSET)
        } else {
            let split_off = self.sec_offsets[6].load(Ordering::Relaxed) as usize;
            let spare_idx = index - self.base_particles;
            self.load_vec3(split_off + 2 + spare_idx * SPARE_PARTICLE_STRIDE + PARTICLE_X_OFFSET)
        }
    }

    fn load_particle_vel_locked(&self, index: usize) -> Vec3 {
        if index < self.base_particles {
            self.load_vec3(HEADER_WORDS + index * PARTICLE_STRIDE + PARTICLE_VEL_OFFSET)
        } else {
            let split_off = self.sec_offsets[6].load(Ordering::Relaxed) as usize;
            let spare_idx = index - self.base_particles;
            self.load_vec3(split_off + 2 + spare_idx * SPARE_PARTICLE_STRIDE + PARTICLE_VEL_OFFSET)
        }
    }

    fn load_blended_local_x_locked(&self, index: usize) -> Vec3 {
        let sim_x = self.load_particle_x_locked(index);
        let blend = f32::from_bits(self.lod_blend_bits.load(Ordering::Relaxed));
        if blend >= 1.0 {
            return sim_x;
        }
        let anim_x = self.load_anim_target_locked(index);
        if blend <= 0.0 {
            anim_x
        } else {
            anim_x.lerp(sim_x, blend).flush_subnormal()
        }
    }

    fn load_anim_target_locked(&self, index: usize) -> Vec3 {
        let base_idx = if index < self.base_particles {
            index
        } else {
            let split_off = self.sec_offsets[6].load(Ordering::Relaxed) as usize;
            let spare_idx = index - self.base_particles;
            self.words[split_off + 2 + spare_idx * SPARE_PARTICLE_STRIDE + 14]
                .load(Ordering::Relaxed) as usize
        };

        let mask = self.section_mask.load(Ordering::Relaxed);
        if (mask & SEC_ANIM_TARGETS) != 0 {
            let off = self.sec_offsets[7].load(Ordering::Relaxed) as usize;
            return self.load_vec3(off + 1 + base_idx * 3);
        }
        let flags = self.words[FLAGS_OFFSET].load(Ordering::Relaxed);
        if (flags & FLAG_SKINNED_INIT) != 0
            && let Some(k) = self.asset.skinned_row(base_idx)
        {
            let base = HEADER_WORDS + self.base_particles * PARTICLE_STRIDE + k * SKINNED_STRIDE;
            return self.load_vec3(base);
        }
        if self.local_frame_active.load(Ordering::Relaxed) {
            self.asset.rest[base_idx]
        } else {
            let initial_rot = self.load_initial_rot_locked();
            let recenter = self.load_recenter_offset_locked();
            (initial_rot.rotate(self.asset.rest[base_idx]) - recenter).flush_subnormal()
        }
    }

    fn load_oriented_x_locked(&self, index: usize) -> Vec3 {
        let local = self.load_blended_local_x_locked(index);
        if self.local_frame_active.load(Ordering::Relaxed) {
            self.load_ref_rot_locked().rotate(local).flush_subnormal()
        } else {
            local
        }
    }

    fn load_face_locked(&self, face_index: usize) -> [usize; 3] {
        let mask = self.section_mask.load(Ordering::Relaxed);
        if (mask & SEC_VERTEX_SPLIT) != 0 {
            let (_, _, _, _, faces_off, _, _, _) = self.split_layout_locked();
            let base = faces_off + face_index * 3;
            [
                self.words[base].load(Ordering::Relaxed) as usize,
                self.words[base + 1].load(Ordering::Relaxed) as usize,
                self.words[base + 2].load(Ordering::Relaxed) as usize,
            ]
        } else {
            self.asset.faces[face_index]
        }
    }

    fn load_edge_locked(&self, edge_index: usize) -> [usize; 2] {
        let mask = self.section_mask.load(Ordering::Relaxed);
        if (mask & SEC_VERTEX_SPLIT) != 0 {
            let (_, _, _, _, _, edges_off, _, _) = self.split_layout_locked();
            let base = edges_off + edge_index * 2;
            [
                self.words[base].load(Ordering::Relaxed) as usize,
                self.words[base + 1].load(Ordering::Relaxed) as usize,
            ]
        } else {
            self.asset.distances[edge_index].vertices
        }
    }

    fn load_bend_locked(&self, bend_index: usize) -> [usize; 4] {
        let mask = self.section_mask.load(Ordering::Relaxed);
        if (mask & SEC_VERTEX_SPLIT) != 0 {
            let (_, _, _, _, _, _, extra_torn_off, _) = self.split_layout_locked();
            let bends_off = extra_torn_off + self.extra_edge_capacity.div_ceil(32);
            let base = bends_off + bend_index * 4;
            [
                self.words[base].load(Ordering::Relaxed) as usize,
                self.words[base + 1].load(Ordering::Relaxed) as usize,
                self.words[base + 2].load(Ordering::Relaxed) as usize,
                self.words[base + 3].load(Ordering::Relaxed) as usize,
            ]
        } else {
            self.asset.bends[bend_index].vertices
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

    fn load_quat(&self, offset: usize) -> Quat {
        Quat::from_xyzw(
            f32::from_bits(self.words[offset].load(Ordering::Relaxed)),
            f32::from_bits(self.words[offset + 1].load(Ordering::Relaxed)),
            f32::from_bits(self.words[offset + 2].load(Ordering::Relaxed)),
            f32::from_bits(self.words[offset + 3].load(Ordering::Relaxed)),
        )
    }

    pub fn particle_position<P: WorldPos3>(&self, index: usize) -> P {
        let _guard = self.lock();
        let origin = self.load_origin::<P>();
        let x = self.load_oriented_x_locked(index);
        origin.add_f32(x)
    }

    pub fn particle_velocity(&self, index: usize) -> Vec3 {
        let _guard = self.lock();
        let v = self.load_particle_vel_locked(index);
        if self.local_frame_active.load(Ordering::Relaxed) {
            self.load_ref_rot_locked().rotate(v).flush_subnormal()
        } else {
            v
        }
    }

    pub fn read_positions<P: WorldPos3>(&self, out: &mut [P]) -> Result<usize> {
        let _guard = self.lock();
        let count = self.active_particles.load(Ordering::Relaxed) as usize;
        require(out.len() >= count)?;
        let origin = self.load_origin::<P>();
        for (i, dst) in out[..count].iter_mut().enumerate() {
            let x = self.load_oriented_x_locked(i);
            *dst = origin.add_f32(x);
        }
        Ok(count)
    }

    pub fn read_local_positions(&self, out: &mut [Vec3]) -> Result<usize> {
        let _guard = self.lock();
        let count = self.active_particles.load(Ordering::Relaxed) as usize;
        require(out.len() >= count)?;
        for (i, dst) in out[..count].iter_mut().enumerate() {
            *dst = self.load_blended_local_x_locked(i);
        }
        Ok(count)
    }

    pub fn read_velocities(&self, out: &mut [Vec3]) -> Result<usize> {
        let _guard = self.lock();
        let count = self.active_particles.load(Ordering::Relaxed) as usize;
        require(out.len() >= count)?;
        let local_active = self.local_frame_active.load(Ordering::Relaxed);
        let q = self.load_ref_rot_locked();
        for (i, dst) in out[..count].iter_mut().enumerate() {
            let v = self.load_particle_vel_locked(i);
            *dst = if local_active {
                q.rotate(v).flush_subnormal()
            } else {
                v
            };
        }
        Ok(count)
    }

    pub fn read_positions_relative_to<P: WorldPos3>(
        &self,
        origin: P,
        out: &mut [Vec3],
    ) -> Result<usize> {
        let _guard = self.lock();
        self.relative_locked(origin, out)
    }

    // Positions, tear flags and split indices must come from the same publication.
    pub fn read_render_snapshot<P: WorldPos3>(
        &self,
        origin: P,
        out: &mut [Vec3],
        faces: &mut [[usize; 3]],
    ) -> Result<usize> {
        require(faces.len() == self.asset.faces.len())?;
        let _guard = self.lock();
        let count = self.relative_locked(origin, out)?;
        for (i, face) in faces.iter_mut().enumerate() {
            *face = if self.tear_bit(self.faces.start, i) {
                [usize::MAX; 3]
            } else {
                self.load_face_locked(i)
            };
        }
        Ok(count)
    }

    fn relative_locked<P: WorldPos3>(&self, origin: P, out: &mut [Vec3]) -> Result<usize> {
        let count = self.active_particles.load(Ordering::Relaxed) as usize;
        require(out.len() >= count)?;
        let frame_origin = self.load_origin::<P>();
        let shift = frame_origin.to_dvec3() - origin.to_dvec3();
        finite(shift.is_finite())?;
        for i in 0..count {
            let x = self.load_oriented_x_locked(i);
            let rel = DVec3::new(
                shift.x + f64::from(x.x),
                shift.y + f64::from(x.y),
                shift.z + f64::from(x.z),
            )
            .sub_to_f32(DVec3::ZERO);
            finite(rel.is_finite())?;
        }
        for (i, dst) in out[..count].iter_mut().enumerate() {
            let x = self.load_oriented_x_locked(i);
            *dst = DVec3::new(
                shift.x + f64::from(x.x),
                shift.y + f64::from(x.y),
                shift.z + f64::from(x.z),
            )
            .sub_to_f32(DVec3::ZERO);
        }
        Ok(count)
    }

    fn blended_rod_locked(&self, off: usize, i: usize, local: bool) -> Quat {
        let q = self.load_quat(off + i * 7);
        let blend = f32::from_bits(self.lod_blend_bits.load(Ordering::Relaxed));
        if blend >= 1.0 {
            return q;
        }
        let bishop = self.asset.rods[i].bishop;
        let rest = if local {
            bishop
        } else {
            (self.load_initial_rot_locked() * bishop).normalize()
        };
        rest.slerp(q, blend)
    }

    pub fn read_rod_rotations(&self, out: &mut [Quat]) -> Result<usize> {
        let _guard = self.lock();
        let count = self.asset.rods.len();
        require(out.len() >= count)?;
        if count == 0 {
            return Ok(0);
        }
        let off = self.sec_offsets[1].load(Ordering::Relaxed) as usize;
        let local_active = self.local_frame_active.load(Ordering::Relaxed);
        let ref_q = self.load_ref_rot_locked();
        for (i, dst) in out[..count].iter_mut().enumerate() {
            let q = self.blended_rod_locked(off, i, local_active);
            *dst = if local_active {
                (ref_q * q).normalize()
            } else {
                q
            };
        }
        Ok(count)
    }

    pub fn interpolate_render_strands<P: WorldPos3>(
        &self,
        binding: &RenderStrandBinding3d,
        out: &mut [P],
    ) -> Result<usize> {
        let count = binding.render_vertex_count();
        require(out.len() >= count)?;
        let _guard = self.lock();
        let origin = self.load_origin::<P>();
        let local_active = self.local_frame_active.load(Ordering::Relaxed);
        let ref_q = self.load_ref_rot_locked();
        let initial_rot = self.load_initial_rot_locked();
        let rod_off = self.sec_offsets[1].load(Ordering::Relaxed) as usize;
        let has_rods = !self.asset.rods.is_empty() && rod_off > 0;
        let guide_n = self.active_particles.load(Ordering::Relaxed) as usize;

        for (out_p, row) in out[..count].iter_mut().zip(&binding.influences) {
            let mut accum = Vec3::ZERO;
            for inf in row {
                if inf.weight <= 0.0 || inf.guide_vertex == u32::MAX {
                    continue;
                }
                let gv = inf.guide_vertex as usize;
                require(gv < guide_n)?;
                let gpos = self.load_blended_local_x_locked(gv);
                let grot = if has_rods && (inf.guide_rod as usize) < self.asset.rods.len() {
                    self.blended_rod_locked(rod_off, inf.guide_rod as usize, local_active)
                } else if local_active {
                    Quat::IDENTITY
                } else {
                    initial_rot
                };
                accum += (gpos + grot.rotate(inf.local_offset)) * inf.weight;
            }
            let oriented = if local_active {
                ref_q.rotate(accum).flush_subnormal()
            } else {
                accum.flush_subnormal()
            };
            *out_p = origin.add_f32(oriented);
        }
        Ok(count)
    }

    pub fn evaluate_render_positions<P: WorldPos3>(
        &self,
        skinning: &ClothProxySkinning3d,
        out: &mut [P],
    ) -> Result<usize> {
        let count = skinning.render_vertex_count();
        require(out.len() >= count)?;
        let face_count = self.asset.faces.len();
        let _guard = self.lock();
        let origin = self.load_origin::<P>();
        for (out_p, b) in out[..count].iter_mut().zip(&skinning.bindings) {
            let fi = b.face_index as usize;
            require(fi < face_count)?;
            let [i0, i1, i2] = self.load_face_locked(fi);
            let p0 = self.load_oriented_x_locked(i0);
            let p1 = self.load_oriented_x_locked(i1);
            let p2 = self.load_oriented_x_locked(i2);
            let base = p0 * b.barycentric[0] + p1 * b.barycentric[1] + p2 * b.barycentric[2];
            let pos = if b.normal_offset != 0.0 {
                let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
                (base + n * b.normal_offset).flush_subnormal()
            } else {
                base.flush_subnormal()
            };
            *out_p = origin.add_f32(pos);
        }
        Ok(count)
    }

    pub fn edge_rest_length(&self, edge_index: usize) -> Result<f32> {
        let _guard = self.lock();
        require(edge_index < self.active_edges.load(Ordering::Relaxed) as usize)?;
        if edge_index >= self.base_edges {
            let (_, _, active, _, _, edges, _, _) = self.split_layout_locked();
            let offset = edges + 2 * (active + edge_index - self.base_edges);
            return Ok(f32::from_bits(self.words[offset].load(Ordering::Relaxed)));
        }
        let mask = self.section_mask.load(Ordering::Relaxed);
        if (mask & SEC_PLASTICITY) != 0 {
            let off = self.sec_offsets[5].load(Ordering::Relaxed) as usize;
            let edge_n = self.words[off].load(Ordering::Relaxed) as usize;
            if edge_index < edge_n {
                return Ok(f32::from_bits(
                    self.words[off + 2 + edge_index].load(Ordering::Relaxed),
                ));
            }
        }
        Ok(self.asset.distances[edge_index].rest_length)
    }

    pub fn bend_rest_angle(&self, bend_index: usize) -> Result<f32> {
        require(bend_index < self.asset.bends.len())?;
        let _guard = self.lock();
        let mask = self.section_mask.load(Ordering::Relaxed);
        if (mask & SEC_PLASTICITY) != 0 {
            let off = self.sec_offsets[5].load(Ordering::Relaxed) as usize;
            let edge_n = self.words[off].load(Ordering::Relaxed) as usize;
            let bend_n = self.words[off + 1].load(Ordering::Relaxed) as usize;
            if bend_index < bend_n {
                return Ok(f32::from_bits(
                    self.words[off + 2 + edge_n + bend_index].load(Ordering::Relaxed),
                ));
            }
        }
        Ok(self.asset.bends[bend_index].rest_angle)
    }

    pub fn total_mass(&self) -> f32 {
        let _guard = self.lock();
        let mask = self.section_mask.load(Ordering::Relaxed);
        let active_n = self.active_particles.load(Ordering::Relaxed) as usize;
        let def_w = self.asset.default_inv_mass;
        let eff_w = |pin_tag: u32, raw_w: f32| -> f32 {
            match pin_tag {
                1 => 0.0,
                _ if raw_w == 0.0 => def_w,
                _ => raw_w,
            }
        };
        let mut sum = 0.0_f64;
        if (mask & SEC_VERTEX_SPLIT) != 0 {
            let (split_off, _, _, base_im_off, _, _, _, _) = self.split_layout_locked();
            let spare_count = active_n - self.base_particles;
            for i in 0..self.base_particles {
                let raw_w = f32::from_bits(self.words[base_im_off + i].load(Ordering::Relaxed));
                let w = eff_w(self.load_pin_tag_locked(i), raw_w);
                if w > 0.0 {
                    sum += 1.0 / f64::from(w);
                }
            }
            for s in 0..spare_count {
                let raw_w = f32::from_bits(
                    self.words[split_off + 2 + s * SPARE_PARTICLE_STRIDE + 12]
                        .load(Ordering::Relaxed),
                );
                let w = eff_w(self.load_pin_tag_locked(self.base_particles + s), raw_w);
                if w > 0.0 {
                    sum += 1.0 / f64::from(w);
                }
            }
        } else {
            for (i, &raw_w) in self.asset.weights.iter().enumerate() {
                let w = eff_w(self.load_pin_tag_locked(i), raw_w);
                if w > 0.0 {
                    sum += 1.0 / f64::from(w);
                }
            }
        }
        sum as f32
    }

    pub fn read_active_faces(&self, out: &mut [[usize; 3]]) -> Result<usize> {
        let count = self.asset.faces.len();
        require(out.len() >= count)?;
        let _guard = self.lock();
        for (fi, dst) in out[..count].iter_mut().enumerate() {
            *dst = self.load_face_locked(fi);
        }
        Ok(count)
    }

    pub fn min_neo_hookean_det_f(&self) -> Option<f32> {
        if self.asset.neo_hookean_tets.is_empty() {
            return None;
        }
        let _guard = self.lock();
        let mut min_det = f32::INFINITY;
        for tet in &self.asset.neo_hookean_tets {
            let p = tet.vertices.map(|i| self.load_blended_local_x_locked(i));
            let ds = baryx_foundation::math::Mat3 {
                x_axis: p[1] - p[0],
                y_axis: p[2] - p[0],
                z_axis: p[3] - p[0],
            };
            let inv_dm = tet.inv_rest_matrix;
            let f0 = ds.mul_vec3(inv_dm.x_axis);
            let f1 = ds.mul_vec3(inv_dm.y_axis);
            let f2 = ds.mul_vec3(inv_dm.z_axis);
            let det = f0.cross(f1).dot(f2);
            if det < min_det {
                min_det = det;
            }
        }
        Some(min_det)
    }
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
        let len = self.shared.live_len.load(Ordering::Relaxed) as usize;
        f.decode_canonical(&self.shared.asset, len, self.shared.read_live())?;
        let shift = |pos: P| {
            let p = pos.to_dvec3();
            P::from_dvec3(DVec3::new(p.x - delta.x, p.y - delta.y, p.z - delta.z))
        };
        f.origin = shift(f.origin);
        if f.local_frame_active {
            f.ref_pos = shift(f.ref_pos);
            f.prev_ref_pos = shift(f.prev_ref_pos);
        }
        for z in &mut f.wind_zones[..f.wind_zone_count] {
            z.shift_origin(delta)?;
        }
        f.validate()?;
        self.shared.write(f);
        self.shared.bump_generation_locked();
        Ok(())
    }

    fn capture_tier1(&self, out: &mut Vec<u8>) {
        // Reserve full capacity upfront so optional section transitions never reallocate.
        out.reserve(32 + 4 * self.shared.words.len());
        out.extend_from_slice(&self.shared.config);
        let _guard = self.shared.lock();
        for w in self.shared.read_live() {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }

    fn restore_tier1(&mut self, bytes: &[u8]) -> Result {
        if bytes.len() < 32 || !(bytes.len() - 32).is_multiple_of(4) {
            return Err(baryx_3d::PhysicsError::InvalidParameter);
        }
        require(bytes.starts_with(&self.shared.config))?;
        let word_count = (bytes.len() - 32) / 4;
        require(word_count > self.shared.base_words && word_count <= self.shared.words.len())?;

        let mut words = bytes[32..]
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes);

        self.scratch
            .decode_canonical(&self.shared.asset, word_count, words.clone())?;
        self.scratch.validate()?;

        if !self.scratch.split_dirty {
            // When vertex-split has not rewritten faces/bends, tear dependencies remain exact;
            // unconditionally rebuild from torn_edges to reject forged torn faces/bends even when
            // torn_edges is all zeros.
            let f = &mut self.scratch;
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

        // Reject noncanonical tags, unused payload bits, forged masks, and narrowing overflow.
        let mask = self.scratch.section_mask(&self.shared.asset);
        let mut dummy_offsets = [0u32; 9];
        let mut valid = true;
        self.scratch
            .encode_canonical(&self.shared.asset, mask, &mut dummy_offsets, |w| {
                valid &= words.next() == Some(w);
            });
        require(valid && words.next().is_none())?;
        self.shared.store_external(&self.scratch);
        Ok(())
    }

    fn encode_deterministic(&self, h: &mut CanonicalHasher) {
        self.shared.hash(h);
    }
}

fn xyz(p: Vec3) -> [u32; 3] {
    [p.x, p.y, p.z].map(|v| flush_subnormal_f32(v).to_bits())
}

fn xyzw(q: Quat) -> [u32; 4] {
    [q.x, q.y, q.z, q.w].map(|v| flush_subnormal_f32(v).to_bits())
}
