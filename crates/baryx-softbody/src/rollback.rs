use crate::{
    LocalSpaceConfig3d, Result, SoftBodyAsset3d, SoftBodyLod3d, SoftBodyRayHit3d, WindZone3d,
    asset::TearAdjacency,
    finite,
    hair::RenderStrandBinding3d,
    local_collider::LocalColliderState,
    require,
    skinning::ClothProxySkinning3d,
    state::{Frame, Pin, count_bits, is_bit_set},
};
use alloc::{sync::Arc, vec::Vec};
use baryx_3d::{Aabb3, BodyId, BodyPose3d, DVec3, Quat, Vec3, WorldExtension, WorldPos3};
use baryx_foundation::{
    hash::CanonicalHasher,
    math::{abs_f64, canonicalize_zero_f64, clamp_f64, flush_subnormal_f32, min_f64, sqrt_f64},
};
use core::ops::Range;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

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

pub(crate) struct SharedDebugReader<'a> {
    shared: &'a Shared,
    particle_count: usize,
    pub active_particles: usize,
    pub active_edges: usize,
    shift: DVec3,
    local_frame_active: bool,
    ref_rot: Quat,
    pub sleeping: bool,
    pub skinned_init: bool,
}

impl SharedDebugReader<'_> {
    fn relative(&self, offset: usize) -> Vec3 {
        let local = self.shared.load_vec3(offset);
        let oriented = if self.local_frame_active {
            self.ref_rot.rotate(local)
        } else {
            local
        };
        (self.shift + DVec3::from(oriented)).sub_to_f32(DVec3::ZERO)
    }

    pub fn edge_disabled(&self, i: usize) -> bool {
        self.shared.is_edge_disabled_locked(i)
    }

    pub fn bend_torn(&self, i: usize) -> bool {
        self.shared.tear_bit(self.shared.bends.start, i)
    }

    pub fn face_torn(&self, i: usize) -> bool {
        self.shared.tear_bit(self.shared.faces.start, i)
    }

    #[inline]
    pub fn face(&self, face_index: usize) -> [usize; 3] {
        self.shared.load_face_locked(face_index)
    }

    #[inline]
    pub fn edge(&self, edge_index: usize) -> [usize; 2] {
        self.shared.load_edge_locked(edge_index)
    }

    #[inline]
    pub fn bend(&self, bend_index: usize) -> [usize; 4] {
        self.shared.load_bend_locked(bend_index)
    }

    #[inline]
    pub fn x(&self, index: usize) -> Vec3 {
        let oriented = self.shared.load_oriented_x_locked(index);
        (self.shift + DVec3::from(oriented)).sub_to_f32(DVec3::ZERO)
    }

    #[inline]
    pub fn pin_tag(&self, index: usize) -> u32 {
        self.shared.load_pin_tag_locked(index)
    }

    #[inline]
    pub fn pin_anchor(&self, index: usize) -> Vec3 {
        if index < self.shared.base_particles {
            self.relative(HEADER_WORDS + index * PARTICLE_STRIDE + PARTICLE_ANCHOR_OFFSET)
        } else {
            let split_off = self.shared.sec_offsets[6].load(Ordering::Relaxed) as usize;
            let spare_idx = index - self.shared.base_particles;
            self.relative(
                split_off + 2 + spare_idx * SPARE_PARTICLE_STRIDE + PARTICLE_ANCHOR_OFFSET,
            )
        }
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
        let n = self.shared.load_vec3(base);
        if self.local_frame_active {
            self.ref_rot.rotate(n)
        } else {
            n
        }
    }
}

fn max_wire_words<P>(a: &SoftBodyAsset3d, f: &Frame<P>) -> usize {
    let base_words =
        HEADER_WORDS + f.base_particles * PARTICLE_STRIDE + f.skinned_curr.len() * SKINNED_STRIDE;
    let mask_word = 1;
    let tear_words = f.torn_edges.len() + f.torn_bends.len() + f.torn_faces.len();
    let sec_local = LOCAL_SPACE_WORDS;
    let sec_rods = a.rods.len() * 7; // quat(4) + ang_vel(3)
    let sec_colliders = 1 + f.max_local_colliders * LocalColliderState::WORDS_PER_ENTRY;
    let sec_wind = 2 + f.max_wind_zones * WindZone3d::WORDS_PER_ENTRY;
    let sec_lod = LOD_WORDS;
    let sec_plast = 2 + f.plastic_edge_rest.len() + f.plastic_bend_rest.len();
    let sec_split = if f.split_capacity > 0 {
        2 + f.split_capacity * SPARE_PARTICLE_STRIDE
            + f.base_particles
            + f.dyn_faces.len() * 3
            + f.dyn_edges.len() * 2
            + f.extra_edge_capacity * 2
            + f.dyn_extra_torn_edges.len()
            + f.dyn_bends.len() * 4
            + f.split_edge_marks.len()
    } else {
        0
    };
    let sec_anim = 1 + f.base_particles * 6;
    let sec_meta = FRAME_META_WORDS;
    base_words
        + mask_word
        + tear_words
        + sec_local
        + sec_rods
        + sec_colliders
        + sec_wind
        + sec_lod
        + sec_plast
        + sec_split
        + sec_anim
        + sec_meta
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
            && !self.asset.skinned.is_empty()
            && let Some(k) = self.asset.skinned.iter().position(|s| s.vertex == base_idx)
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
                    active_particles: self.active_particles.load(Ordering::Relaxed) as usize,
                    active_edges: self.active_edges.load(Ordering::Relaxed) as usize,
                    shift: self.load_origin::<P>().to_dvec3() - origin.to_dvec3(),
                    local_frame_active: self.local_frame_active.load(Ordering::Relaxed),
                    ref_rot: self.load_ref_rot_locked(),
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

    pub fn world_aabb<P: WorldPos3>(&self, radii: &[f32], margin: f32) -> Aabb3 {
        let _guard = self.lock();
        let origin = self.load_origin::<P>();
        let count = self.active_particles.load(Ordering::Relaxed) as usize;
        let first_x = self.load_oriented_x_locked(0);
        let mut lo = first_x;
        let mut hi = first_x;
        let split_off = self.sec_offsets[6].load(Ordering::Relaxed) as usize;
        for i in 0..count {
            let x = self.load_oriented_x_locked(i);
            let r = if let Some(&rad) = radii.get(i) {
                rad
            } else {
                let s = i - self.base_particles;
                f32::from_bits(
                    self.words[split_off + 2 + s * SPARE_PARTICLE_STRIDE + 13]
                        .load(Ordering::Relaxed),
                )
            };
            let pad = Vec3::splat(r + margin);
            lo = lo.min(x - pad);
            hi = hi.max(x + pad);
        }
        origin.conservative_world_aabb(Aabb3::new(lo, hi))
    }

    /// Zero-allocation double-precision Moller-Trumbore raycast against surface triangles.
    pub fn cast_ray<P: WorldPos3>(
        &self,
        faces: &[[usize; 3]],
        ray_origin: P,
        dir: Vec3,
        max_t: f32,
    ) -> Result<Option<SoftBodyRayHit3d<P>>> {
        finite(ray_origin.to_dvec3().is_finite() && dir.is_finite() && max_t.is_finite())?;
        require(dir != Vec3::ZERO && max_t >= 0.0)?;
        if faces.is_empty() {
            return Ok(None);
        }
        let _guard = self.lock();
        let count = self.active_particles.load(Ordering::Relaxed) as usize;
        if count == 0 {
            return Ok(None);
        }
        let frame_origin = self.load_origin::<P>();
        let o = ray_origin.to_dvec3() - frame_origin.to_dvec3();
        let d = DVec3::new(f64::from(dir.x), f64::from(dir.y), f64::from(dir.z));
        let mut best_t = f64::from(max_t);

        // Coarse local AABB slab reject before scanning triangles.
        let mut lo = self.load_oriented_x_locked(0);
        let mut hi = lo;
        for i in 1..count {
            let p = self.load_oriented_x_locked(i);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        if !ray_aabb_intersects(o, d, best_t, lo, hi) {
            return Ok(None);
        }

        let mut best: Option<(f64, usize, [f32; 3], Vec3, bool)> = None;
        for face_index in 0..faces.len() {
            if self.tear_bit(self.faces.start, face_index) {
                continue;
            }
            let [i0, i1, i2] = self.load_face_locked(face_index);
            let p0 = self.load_oriented_x_locked(i0);
            let p1 = self.load_oriented_x_locked(i1);
            let p2 = self.load_oriented_x_locked(i2);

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

struct WordEmitter<F> {
    pos: u32,
    emit: F,
}

impl<F: FnMut(u32)> WordEmitter<F> {
    #[inline]
    fn push(&mut self, w: u32) {
        (self.emit)(w);
        self.pos += 1;
    }

    #[inline]
    fn push_slice(&mut self, slice: impl IntoIterator<Item = u32>) {
        for w in slice {
            self.push(w);
        }
    }

    fn push_dvec3<P: WorldPos3>(&mut self, pos: P) {
        let p = pos.to_dvec3();
        for v in [p.x, p.y, p.z] {
            let bits = canonicalize_zero_f64(v).to_bits();
            self.push(bits as u32);
            self.push((bits >> 32) as u32);
        }
    }
}

struct WordReader<I> {
    remaining: usize,
    iter: I,
}

impl<I: Iterator<Item = u32>> WordReader<I> {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.remaining = self.remaining.saturating_sub(1);
        self.iter.next().unwrap_or_default()
    }

    #[inline]
    fn next_dvec3<P: WorldPos3>(&mut self) -> P {
        let mut wide = || {
            let lo = u64::from(self.next_u32());
            let hi = u64::from(self.next_u32());
            f64::from_bits(lo | (hi << 32))
        };
        P::from_dvec3(DVec3::new(wide(), wide(), wide()))
    }

    #[inline]
    fn next_vec3(&mut self) -> Vec3 {
        Vec3::new(
            f32::from_bits(self.next_u32()),
            f32::from_bits(self.next_u32()),
            f32::from_bits(self.next_u32()),
        )
    }

    #[inline]
    fn next_quat(&mut self) -> Quat {
        Quat::from_xyzw(
            f32::from_bits(self.next_u32()),
            f32::from_bits(self.next_u32()),
            f32::from_bits(self.next_u32()),
            f32::from_bits(self.next_u32()),
        )
    }
}

impl<P: WorldPos3> Frame<P> {
    pub(crate) fn section_mask(&self, a: &SoftBodyAsset3d) -> u32 {
        let mut mask = 0u32;
        if self.has_any_tears() {
            mask |= SEC_TEARS;
        }
        if self.local_frame_active || self.local_space != self.default_local_space {
            mask |= SEC_LOCAL_SPACE;
        }
        if !self.rod_rotations.is_empty() {
            mask |= SEC_RODS;
        }
        if self.local_collider_count > 0 {
            mask |= SEC_LOCAL_COLLIDERS;
        }
        if self.wind_zone_count > 0 {
            mask |= SEC_WIND_ZONES;
        }
        if self.lod_blend != 1.0
            || self.lod_step_interval != 1
            || self.lod_tick_accum != 0
            || self.lod_dt_accum != 0.0
        {
            mask |= SEC_LOD;
        }
        if self.has_plasticity_delta(a) {
            mask |= SEC_PLASTICITY;
        }
        if self.split_dirty {
            mask |= SEC_VERTEX_SPLIT;
        }
        if self.anim_targets_active {
            mask |= SEC_ANIM_TARGETS;
        }
        if xyzw(self.initial_rot) != xyzw(Quat::IDENTITY) || xyz(self.recenter_offset) != [0; 3] {
            mask |= SEC_FRAME_META;
        }
        mask
    }

    fn has_any_tears(&self) -> bool {
        self.torn_edges
            .iter()
            .chain(&self.torn_bends)
            .chain(&self.torn_faces)
            .any(|&w| w != 0)
    }

    fn encode_canonical(
        &self,
        _a: &SoftBodyAsset3d,
        section_mask: u32,
        offsets: &mut [u32; 9],
        emit_raw: impl FnMut(u32),
    ) {
        let mut out = WordEmitter {
            pos: 0,
            emit: emit_raw,
        };

        out.push_dvec3(self.origin);
        let tick = self.tick.unwrap_or_default();
        out.push(self.tick.is_some() as u32);
        out.push(tick as u32);
        out.push((tick >> 32) as u32);
        out.push_slice(xyz(self.wind));
        out.push_slice(xyz(self.last_gravity));
        out.push(flush_subnormal_f32(self.sleep_timer).to_bits());
        out.push(flush_subnormal_f32(self.skinned_scale).to_bits());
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
        out.push(flags);

        for i in 0..self.base_particles {
            let (tag, body, anchor) = match self.pins[i] {
                Pin::Free => (0, BodyId::NULL, Vec3::ZERO),
                Pin::Fixed(p) => (1, BodyId::NULL, p),
                Pin::Body(id, p) => (2, id, p),
            };
            out.push(tag);
            out.push(body.index);
            out.push(body.generation);
            for v in [self.x[i], self.velocity[i], anchor] {
                out.push_slice(xyz(v));
            }
        }
        for k in 0..self.skinned_curr.len() {
            for v in [
                self.skinned_curr[k],
                self.skinned_prev[k],
                self.skinned_normals[k],
            ] {
                out.push_slice(xyz(v));
            }
        }

        out.push(section_mask);

        if (section_mask & SEC_TEARS) != 0 {
            for mask in [&self.torn_edges, &self.torn_bends, &self.torn_faces] {
                out.push_slice(mask.iter().copied());
            }
        }

        if (section_mask & SEC_LOCAL_SPACE) != 0 {
            offsets[0] = out.pos;
            out.push((self.local_frame_active as u32) | ((self.ref_has_delta as u32) << 1));
            for v in [
                self.local_space.linear_inertia_scale,
                self.local_space.angular_inertia_scale,
                self.local_space.max_frame_linear_velocity,
                self.local_space.max_frame_angular_velocity,
                self.local_space.induced_wind_scale,
                self.ref_step_dt,
            ] {
                out.push(flush_subnormal_f32(v).to_bits());
            }
            out.push_dvec3(self.ref_pos);
            out.push_slice(xyzw(self.ref_rot));
            out.push_dvec3(self.prev_ref_pos);
            out.push_slice(xyzw(self.prev_ref_rot));
            out.push_slice(xyz(self.ref_lin_vel));
            out.push_slice(xyz(self.ref_ang_vel));
        }

        if (section_mask & SEC_RODS) != 0 {
            offsets[1] = out.pos;
            for r in 0..self.rod_rotations.len() {
                out.push_slice(xyzw(self.rod_rotations[r]));
                out.push_slice(xyz(self.rod_ang_vel[r]));
            }
        }

        if (section_mask & SEC_LOCAL_COLLIDERS) != 0 {
            offsets[2] = out.pos;
            out.push(self.local_collider_count as u32);
            for c in &self.local_colliders[..self.local_collider_count] {
                c.encode(|w| out.push(w));
            }
        }

        if (section_mask & SEC_WIND_ZONES) != 0 {
            offsets[3] = out.pos;
            out.push(self.wind_zone_count as u32);
            out.push(flush_subnormal_f32(self.wind_time).to_bits());
            for z in &self.wind_zones[..self.wind_zone_count] {
                z.encode(|w| out.push(w));
            }
        }

        if (section_mask & SEC_LOD) != 0 {
            offsets[4] = out.pos;
            out.push(flush_subnormal_f32(self.lod_blend).to_bits());
            out.push(self.lod_step_interval);
            out.push(self.lod_tick_accum);
            out.push(flush_subnormal_f32(self.lod_dt_accum).to_bits());
        }

        if (section_mask & SEC_PLASTICITY) != 0 {
            offsets[5] = out.pos;
            out.push(self.plastic_edge_rest.len() as u32);
            out.push(self.plastic_bend_rest.len() as u32);
            for &r in &self.plastic_edge_rest {
                out.push(flush_subnormal_f32(r).to_bits());
            }
            for &r in &self.plastic_bend_rest {
                out.push(flush_subnormal_f32(r).to_bits());
            }
        }

        if (section_mask & SEC_VERTEX_SPLIT) != 0 {
            offsets[6] = out.pos;
            out.push(self.active_particles as u32);
            out.push(self.active_edges as u32);
            for i in self.base_particles..self.active_particles {
                let (tag, body, anchor) = match self.pins[i] {
                    Pin::Free => (0, BodyId::NULL, Vec3::ZERO),
                    Pin::Fixed(p) => (1, BodyId::NULL, p),
                    Pin::Body(id, p) => (2, id, p),
                };
                out.push(tag);
                out.push(body.index);
                out.push(body.generation);
                for v in [self.x[i], self.velocity[i], anchor] {
                    out.push_slice(xyz(v));
                }
                out.push(flush_subnormal_f32(self.dyn_inv_mass[i]).to_bits());
                out.push(flush_subnormal_f32(self.dyn_radii[i]).to_bits());
                out.push(self.split_parent[i - self.base_particles]);
            }
            for &w in &self.dyn_inv_mass[..self.base_particles] {
                out.push(flush_subnormal_f32(w).to_bits());
            }
            for &[f0, f1, f2] in &self.dyn_faces {
                out.push(f0);
                out.push(f1);
                out.push(f2);
            }
            for &[e0, e1] in &self.dyn_edges[..self.active_edges] {
                out.push(e0);
                out.push(e1);
            }
            for i in self.base_edges..self.active_edges {
                out.push(flush_subnormal_f32(self.dyn_edge_rest[i]).to_bits());
                out.push(flush_subnormal_f32(self.dyn_edge_comp[i]).to_bits());
            }
            for &w in &self.dyn_extra_torn_edges {
                out.push(w);
            }
            for &b in &self.dyn_bends {
                out.push_slice(b);
            }
            for &w in &self.split_edge_marks {
                out.push(w);
            }
        }

        if (section_mask & SEC_ANIM_TARGETS) != 0 {
            offsets[7] = out.pos;
            out.push(self.anim_targets_has_prev as u32);
            for &p in &self.anim_targets_curr {
                out.push_slice(xyz(p));
            }
            for &p in &self.anim_targets_prev {
                out.push_slice(xyz(p));
            }
        }

        if (section_mask & SEC_FRAME_META) != 0 {
            offsets[8] = out.pos;
            out.push_slice(xyzw(self.initial_rot));
            out.push_slice(xyz(self.recenter_offset));
        }
    }

    fn decode_canonical(
        &mut self,
        a: &SoftBodyAsset3d,
        total_words: usize,
        words: impl Iterator<Item = u32>,
    ) -> Result {
        let base_words = HEADER_WORDS
            + self.base_particles * PARTICLE_STRIDE
            + self.skinned_curr.len() * SKINNED_STRIDE;
        require(total_words > base_words)?;
        let mut rd = WordReader {
            remaining: total_words,
            iter: words,
        };

        self.origin = rd.next_dvec3();
        let present = rd.next_u32();
        let tick = u64::from(rd.next_u32()) | (u64::from(rd.next_u32()) << 32);
        self.tick = (present == 1).then_some(tick);
        self.wind = rd.next_vec3();
        self.last_gravity = rd.next_vec3();
        self.sleep_timer = f32::from_bits(rd.next_u32());
        self.skinned_scale = f32::from_bits(rd.next_u32());
        let flags = rd.next_u32();
        self.sleeping = (flags & FLAG_SLEEPING) != 0;
        self.skinned_initialized = (flags & FLAG_SKINNED_INIT) != 0;
        self.skinned_has_prev = (flags & FLAG_SKINNED_HAS_PREV) != 0;

        for i in 0..self.base_particles {
            let tag = rd.next_u32();
            let id = BodyId::from_raw(rd.next_u32(), rd.next_u32());
            self.x[i] = rd.next_vec3();
            self.velocity[i] = rd.next_vec3();
            let anchor = rd.next_vec3();
            self.pins[i] = match tag {
                1 => Pin::Fixed(anchor),
                2 if !id.is_null() => Pin::Body(id, anchor),
                _ => Pin::Free,
            };
        }
        for k in 0..self.skinned_curr.len() {
            self.skinned_curr[k] = rd.next_vec3();
            self.skinned_prev[k] = rd.next_vec3();
            self.skinned_normals[k] = rd.next_vec3();
        }

        self.reset_optional_sections(a);
        let section_mask = rd.next_u32();
        require((section_mask & !ALL_SECTIONS) == 0)?;

        if (section_mask & SEC_TEARS) != 0 {
            let tear_words = self.torn_edges.len() + self.torn_bends.len() + self.torn_faces.len();
            require(tear_words > 0 && rd.remaining >= tear_words)?;
            for mask in [
                &mut self.torn_edges,
                &mut self.torn_bends,
                &mut self.torn_faces,
            ] {
                for dst in mask {
                    *dst = rd.next_u32();
                }
            }
        }

        if (section_mask & SEC_LOCAL_SPACE) != 0 {
            require(rd.remaining >= LOCAL_SPACE_WORDS)?;
            let ls_flags = rd.next_u32();
            require((ls_flags & !0b11) == 0)?;
            self.local_frame_active = (ls_flags & 1) != 0;
            self.ref_has_delta = (ls_flags & 2) != 0;
            self.local_space = LocalSpaceConfig3d {
                linear_inertia_scale: f32::from_bits(rd.next_u32()),
                angular_inertia_scale: f32::from_bits(rd.next_u32()),
                max_frame_linear_velocity: f32::from_bits(rd.next_u32()),
                max_frame_angular_velocity: f32::from_bits(rd.next_u32()),
                induced_wind_scale: f32::from_bits(rd.next_u32()),
            };
            self.ref_step_dt = f32::from_bits(rd.next_u32());
            self.ref_pos = rd.next_dvec3();
            self.ref_rot = rd.next_quat();
            self.prev_ref_pos = rd.next_dvec3();
            self.prev_ref_rot = rd.next_quat();
            self.ref_lin_vel = rd.next_vec3();
            self.ref_ang_vel = rd.next_vec3();
        }

        if (section_mask & SEC_RODS) != 0 {
            let need = self.rod_rotations.len() * 7;
            require(need > 0 && rd.remaining >= need)?;
            for r in 0..self.rod_rotations.len() {
                self.rod_rotations[r] = rd.next_quat();
                self.rod_ang_vel[r] = rd.next_vec3();
            }
        } else if !self.rod_rotations.is_empty() {
            return Err(baryx_3d::PhysicsError::InvalidParameter);
        }

        if (section_mask & SEC_LOCAL_COLLIDERS) != 0 {
            require(rd.remaining >= 1)?;
            let count = rd.next_u32() as usize;
            require(
                count > 0
                    && count <= self.max_local_colliders
                    && rd.remaining >= count * LocalColliderState::WORDS_PER_ENTRY,
            )?;
            self.local_collider_count = count;
            for c in &mut self.local_colliders[..count] {
                *c = LocalColliderState::decode(&mut || rd.next_u32())?;
            }
        }

        if (section_mask & SEC_WIND_ZONES) != 0 {
            require(rd.remaining >= 2)?;
            let count = rd.next_u32() as usize;
            self.wind_time = f32::from_bits(rd.next_u32());
            require(
                count > 0
                    && count <= self.max_wind_zones
                    && rd.remaining >= count * WindZone3d::WORDS_PER_ENTRY,
            )?;
            self.wind_zone_count = count;
            for z in &mut self.wind_zones[..count] {
                *z = WindZone3d::decode(&mut || rd.next_u32())?;
            }
        }

        if (section_mask & SEC_LOD) != 0 {
            require(rd.remaining >= LOD_WORDS)?;
            self.lod_blend = f32::from_bits(rd.next_u32());
            self.lod_step_interval = rd.next_u32();
            self.lod_tick_accum = rd.next_u32();
            self.lod_dt_accum = f32::from_bits(rd.next_u32());
        }

        if (section_mask & SEC_PLASTICITY) != 0 {
            require(rd.remaining >= 2)?;
            let edge_n = rd.next_u32() as usize;
            let bend_n = rd.next_u32() as usize;
            require(
                edge_n == self.plastic_edge_rest.len()
                    && bend_n == self.plastic_bend_rest.len()
                    && rd.remaining >= edge_n + bend_n,
            )?;
            for dst in &mut self.plastic_edge_rest {
                *dst = f32::from_bits(rd.next_u32());
            }
            for dst in &mut self.plastic_bend_rest {
                *dst = f32::from_bits(rd.next_u32());
            }
            if !self.dyn_edge_rest.is_empty() && edge_n == self.base_edges {
                self.dyn_edge_rest[..self.base_edges].copy_from_slice(&self.plastic_edge_rest);
            }
        }

        if (section_mask & SEC_VERTEX_SPLIT) != 0 {
            require(self.split_capacity > 0 && rd.remaining >= 2)?;
            let active_p = rd.next_u32() as usize;
            let active_e = rd.next_u32() as usize;
            require(
                active_p >= self.base_particles
                    && active_p <= self.x.len()
                    && active_e >= self.base_edges
                    && active_e <= self.dyn_edges.len(),
            )?;
            let spare_p = active_p - self.base_particles;
            let extra_e = active_e - self.base_edges;
            let need = spare_p * SPARE_PARTICLE_STRIDE
                + self.base_particles
                + self.dyn_faces.len() * 3
                + active_e * 2
                + extra_e * 2
                + self.dyn_extra_torn_edges.len()
                + self.dyn_bends.len() * 4
                + self.split_edge_marks.len();
            require(rd.remaining >= need)?;
            self.active_particles = active_p;
            self.active_edges = active_e;
            self.split_dirty = true;
            for i in self.base_particles..active_p {
                let tag = rd.next_u32();
                let id = BodyId::from_raw(rd.next_u32(), rd.next_u32());
                self.x[i] = rd.next_vec3();
                self.velocity[i] = rd.next_vec3();
                let anchor = rd.next_vec3();
                self.pins[i] = match tag {
                    1 => Pin::Fixed(anchor),
                    2 if !id.is_null() => Pin::Body(id, anchor),
                    _ => Pin::Free,
                };
                self.dyn_inv_mass[i] = f32::from_bits(rd.next_u32());
                self.dyn_radii[i] = f32::from_bits(rd.next_u32());
                self.split_parent[i - self.base_particles] = rd.next_u32();
            }
            for dst in &mut self.dyn_inv_mass[..self.base_particles] {
                *dst = f32::from_bits(rd.next_u32());
            }
            for dst in &mut self.dyn_faces {
                *dst = [rd.next_u32(), rd.next_u32(), rd.next_u32()];
            }
            for dst in &mut self.dyn_edges[..active_e] {
                *dst = [rd.next_u32(), rd.next_u32()];
            }
            for i in self.base_edges..active_e {
                self.dyn_edge_rest[i] = f32::from_bits(rd.next_u32());
                self.dyn_edge_comp[i] = f32::from_bits(rd.next_u32());
            }
            for dst in &mut self.dyn_extra_torn_edges {
                *dst = rd.next_u32();
            }
            for dst in &mut self.dyn_bends {
                *dst = [rd.next_u32(), rd.next_u32(), rd.next_u32(), rd.next_u32()];
            }
            for dst in &mut self.split_edge_marks {
                *dst = rd.next_u32();
            }
            if !self.extra_edge_capacity.is_multiple_of(32) && !self.dyn_extra_torn_edges.is_empty()
            {
                let last = self.extra_edge_capacity / 32;
                require(self.dyn_extra_torn_edges[last] >> (self.extra_edge_capacity % 32) == 0)?;
            }
            for idx in extra_e..self.extra_edge_capacity {
                require(!is_bit_set(&self.dyn_extra_torn_edges, idx))?;
            }
            let total_cap_edges = self.base_edges + self.extra_edge_capacity;
            if !total_cap_edges.is_multiple_of(32) && !self.split_edge_marks.is_empty() {
                let last = total_cap_edges / 32;
                require(self.split_edge_marks[last] >> (total_cap_edges % 32) == 0)?;
            }
            for idx in active_e..total_cap_edges {
                require(!is_bit_set(&self.split_edge_marks, idx))?;
            }
        }

        if (section_mask & SEC_ANIM_TARGETS) != 0 {
            let need = 1 + self.base_particles * 6;
            require(rd.remaining >= need)?;
            let hp = rd.next_u32();
            require(hp <= 1)?;
            self.anim_targets_active = true;
            self.anim_targets_has_prev = hp == 1;
            for dst in &mut self.anim_targets_curr {
                *dst = rd.next_vec3();
            }
            for dst in &mut self.anim_targets_prev {
                *dst = rd.next_vec3();
            }
        }

        if (section_mask & SEC_FRAME_META) != 0 {
            require(rd.remaining >= FRAME_META_WORDS)?;
            self.initial_rot = rd.next_quat();
            self.recenter_offset = rd.next_vec3();
        }

        require(rd.remaining == 0)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SoftBodyAsset3d, SoftBodyConfig3d, state::mark_edge_torn};
    use baryx_3d::{BodyPose3d, PhysicsError, Quat};

    #[test]
    fn forged_tail_bits_are_rejected_without_publishing() {
        let asset = Arc::new(SoftBodyAsset3d::cloth_grid(2, 2, 1., 1., 0., 0.).unwrap());
        let mut frame = Frame::new(
            &asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d::default(),
        )
        .unwrap();
        let shared = Arc::new(Shared::new(1, [0; 32], asset.clone(), &frame));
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
        // Noncanonical all-zero tear section (SEC_TEARS set with zero words) and trailing bytes
        // must be rejected without modifying live state.
        let mut zero_suffix = clean.clone();
        zero_suffix.resize(cut.len(), 0);
        assert_eq!(
            ext.restore_tier1(&zero_suffix),
            Err(PhysicsError::InvalidParameter)
        );
        let mask_off = 32 + shared.base_words * 4;
        zero_suffix[mask_off..mask_off + 4].copy_from_slice(&SEC_TEARS.to_le_bytes());
        assert_eq!(
            ext.restore_tier1(&zero_suffix),
            Err(PhysicsError::InvalidParameter)
        );
        let mut unknown_bit = clean.clone();
        unknown_bit[mask_off..mask_off + 4].copy_from_slice(&(1u32 << 31).to_le_bytes());
        assert_eq!(
            ext.restore_tier1(&unknown_bit),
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
        let asset = Arc::new(SoftBodyAsset3d::cloth_grid(3, 3, 1., 1., 0., 0.).unwrap());
        let mut frame = Frame::new(
            &asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d::default(),
        )
        .unwrap();
        let shared = Arc::new(Shared::new(1, [0; 32], asset.clone(), &frame));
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

    #[test]
    fn single_section_tier1_roundtrips_and_local_space_33_word_layout() {
        use crate::{
            HairStrandDesc3d, LocalCollider3d, LocalSpaceConfig3d, PlasticityConfig3d, TearMode,
            WindZone3d, tearing::split_vertex_at_edge,
        };
        use baryx_3d::Vec3;

        let make_pair = |asset: Arc<SoftBodyAsset3d>,
                         pose: BodyPose3d<Vec3>,
                         cfg: SoftBodyConfig3d|
         -> (Frame<Vec3>, Arc<Shared>, Extension<Vec3>) {
            let frame = Frame::new(&asset, pose, cfg).unwrap();
            let shared = Arc::new(Shared::new(1, [0x5A; 32], asset.clone(), &frame));
            let ext = Extension {
                shared: shared.clone(),
                tears: asset.tears.clone(),
                scratch: frame.clone(),
            };
            (frame, shared, ext)
        };

        let verify_single_section = |asset: Arc<SoftBodyAsset3d>,
                                     pose: BodyPose3d<Vec3>,
                                     cfg: SoftBodyConfig3d,
                                     expected_mask: u32,
                                     mutate: &dyn Fn(&SoftBodyAsset3d, &mut Frame<Vec3>)|
         -> usize {
            let (mut frame, shared, mut ext) = make_pair(asset.clone(), pose, cfg);
            let mut clean = Vec::new();
            ext.capture_tier1(&mut clean);

            mutate(&asset, &mut frame);
            frame.validate().unwrap();
            assert_eq!(
                frame.section_mask(&asset),
                expected_mask,
                "expected single section mask {expected_mask:#x}"
            );
            shared.store(&frame);

            let mut snap = Vec::new();
            ext.capture_tier1(&mut snap);
            let total_words = (snap.len() - 32) / 4;
            let payload_words = total_words - shared.base_words - 1;

            // Restore back to clean, then restore single-section snapshot, then re-capture!
            ext.restore_tier1(&clean).unwrap();
            ext.restore_tier1(&snap).unwrap();
            let mut re = Vec::new();
            ext.capture_tier1(&mut re);
            assert_eq!(re, snap, "single-section mask {expected_mask:#x} drifted");
            payload_words
        };

        let cloth = Arc::new(
            SoftBodyAsset3d::cloth_grid(3, 3, 0.2, 0.02, 1e-4, 1e-3)
                .unwrap()
                .with_max_split_vertices(4)
                .unwrap(),
        );
        let id_pose = BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY);

        // 1. SEC_LOCAL_SPACE alone — must emit EXACTLY LOCAL_SPACE_WORDS (33) words!
        let ls_words = verify_single_section(
            cloth.clone(),
            id_pose,
            SoftBodyConfig3d::default(),
            SEC_LOCAL_SPACE,
            &|_, f| {
                f.local_frame_active = true;
                f.ref_has_delta = true;
                f.local_space = LocalSpaceConfig3d {
                    linear_inertia_scale: 0.4,
                    angular_inertia_scale: 0.6,
                    max_frame_linear_velocity: 12.0,
                    max_frame_angular_velocity: 8.0,
                    induced_wind_scale: 0.25,
                };
                f.ref_step_dt = 1.0 / 60.0;
                f.ref_pos = Vec3::new(1.0, 2.0, 3.0);
                f.ref_rot = Quat::from_axis_angle(Vec3::Y, 0.5).normalize();
                f.prev_ref_pos = Vec3::new(0.5, 2.0, 3.0);
                f.prev_ref_rot = Quat::IDENTITY;
                f.ref_lin_vel = Vec3::new(30.0, 0.0, 0.0);
                f.ref_ang_vel = Vec3::new(0.0, 1.5, 0.0);
            },
        );
        assert_eq!(ls_words, LOCAL_SPACE_WORDS);
        assert_eq!(LOCAL_SPACE_WORDS, 33);

        // 2. SEC_RODS alone
        let hair_desc = HairStrandDesc3d::new(
            (0..4)
                .map(|k| Vec3::new(0.0, -(k as f32) * 0.1, 0.0))
                .collect(),
            0.01,
        );
        let hair = Arc::new(SoftBodyAsset3d::hair_strands(&[hair_desc]).unwrap());
        let rod_words = verify_single_section(
            hair.clone(),
            id_pose,
            SoftBodyConfig3d::default(),
            SEC_RODS,
            &|_, f| {
                f.rod_rotations[0] = Quat::from_axis_angle(Vec3::Z, 0.3).normalize();
                f.rod_ang_vel[0] = Vec3::new(0.1, -0.2, 0.3);
            },
        );
        assert_eq!(rod_words, hair.rods.len() * 7);

        // 3. SEC_LOCAL_COLLIDERS alone
        let col_words = verify_single_section(
            cloth.clone(),
            id_pose,
            SoftBodyConfig3d::default(),
            SEC_LOCAL_COLLIDERS,
            &|_, f| {
                let c = LocalCollider3d::plane(Vec3::new(1.0, 1.0, 0.0), 0.25)
                    .validated()
                    .unwrap();
                f.local_colliders[0] = LocalColliderState {
                    curr: c,
                    prev_shape: c.shape,
                };
                f.local_collider_count = 1;
            },
        );
        assert_eq!(col_words, 1 + LocalColliderState::WORDS_PER_ENTRY);

        // 4. SEC_WIND_ZONES alone
        let wz_words = verify_single_section(
            cloth.clone(),
            id_pose,
            SoftBodyConfig3d::default(),
            SEC_WIND_ZONES,
            &|_, f| {
                f.wind_zones[0] = WindZone3d::Vortex {
                    center: Vec3::new(0.2, 0.1, 0.0),
                    axis: Vec3::new(1.0, 1.0, 0.0),
                    tangential_speed: 6.0,
                    inward_pull: 1.0,
                    radius: 1.5,
                }
                .validated()
                .unwrap();
                f.wind_zone_count = 1;
                f.wind_time = 0.25;
            },
        );
        assert_eq!(wz_words, 2 + WindZone3d::WORDS_PER_ENTRY);

        // 5. SEC_LOD alone
        let lod_words = verify_single_section(
            cloth.clone(),
            id_pose,
            SoftBodyConfig3d::default(),
            SEC_LOD,
            &|_, f| {
                f.lod_blend = 0.75;
                f.lod_step_interval = 4;
                f.lod_tick_accum = 2;
                f.lod_dt_accum = 2.0 / 60.0;
            },
        );
        assert_eq!(lod_words, LOD_WORDS);

        // 6. SEC_PLASTICITY alone
        let pl_cfg = SoftBodyConfig3d {
            plasticity: PlasticityConfig3d {
                yield_strain: 0.05,
                yield_angle: 0.1,
                creep_rate: 4.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let pl_words =
            verify_single_section(cloth.clone(), id_pose, pl_cfg, SEC_PLASTICITY, &|_, f| {
                f.plastic_edge_rest[0] *= 1.15;
                if !f.plastic_bend_rest.is_empty() {
                    f.plastic_bend_rest[0] += 0.2;
                }
            });
        assert_eq!(pl_words, 2 + cloth.distances.len() + cloth.bends.len());

        // 7. SEC_VERTEX_SPLIT (with any tears recorded via SEC_TEARS when hinges break)
        let vs_cfg = SoftBodyConfig3d {
            tear_mode: TearMode::VertexSplit,
            max_split_vertices: 4,
            ..Default::default()
        };
        let (mut vs_frame, vs_shared, mut vs_ext) = make_pair(cloth.clone(), id_pose, vs_cfg);
        let mut vs_clean = Vec::new();
        vs_ext.capture_tier1(&mut vs_clean);
        let mut vs_scratch = crate::tearing::VertexSplitScratch::new(
            cloth.particle_count() + vs_frame.split_capacity,
            cloth.faces.len(),
        );
        assert!(split_vertex_at_edge(
            &cloth,
            &mut vs_frame,
            &mut vs_scratch,
            4
        ));
        vs_frame.validate().unwrap();
        let vs_mask = vs_frame.section_mask(&cloth);
        assert_ne!(vs_mask & SEC_VERTEX_SPLIT, 0);
        assert_eq!(vs_mask & !(SEC_TEARS | SEC_VERTEX_SPLIT), 0);
        vs_shared.store(&vs_frame);
        let mut vs_snap = Vec::new();
        vs_ext.capture_tier1(&mut vs_snap);
        vs_ext.restore_tier1(&vs_clean).unwrap();
        vs_ext.restore_tier1(&vs_snap).unwrap();
        let mut vs_re = Vec::new();
        vs_ext.capture_tier1(&mut vs_re);
        assert_eq!(vs_re, vs_snap);

        // 8. SEC_ANIM_TARGETS alone
        let anim_words = verify_single_section(
            cloth.clone(),
            id_pose,
            SoftBodyConfig3d::default(),
            SEC_ANIM_TARGETS,
            &|_, f| {
                f.anim_targets_active = true;
                f.anim_targets_has_prev = true;
                f.anim_targets_curr[0] = Vec3::new(0.0, 0.1, 0.2);
                f.anim_targets_prev[0] = Vec3::new(0.0, 0.05, 0.1);
            },
        );
        assert_eq!(anim_words, 1 + cloth.particle_count() * 6);

        // 9. SEC_FRAME_META alone (default config + non-identity initial_rot, no other section active)
        let meta_words = verify_single_section(
            cloth,
            id_pose,
            SoftBodyConfig3d::default(),
            SEC_FRAME_META,
            &|_, f| {
                f.initial_rot =
                    Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2).normalize();
            },
        );
        assert_eq!(meta_words, FRAME_META_WORDS);
    }

    #[test]
    fn hostile_tier1_forgeries_are_rejected_without_publishing() {
        use crate::{TearMode, tearing::split_vertex_at_edge};
        use baryx_3d::Vec3;

        let patch_word = |bytes: &mut [u8], word_idx: usize, val: u32| {
            let off = 32 + word_idx * 4;
            bytes[off..off + 4].copy_from_slice(&val.to_le_bytes());
        };
        let read_word = |bytes: &mut [u8], word_idx: usize| -> u32 {
            let off = 32 + word_idx * 4;
            u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
        };

        let asset = Arc::new(
            SoftBodyAsset3d::cloth_grid(3, 3, 0.2, 0.02, 1e-4, 1e-3)
                .unwrap()
                .with_max_split_vertices(4)
                .unwrap(),
        );
        let cfg = SoftBodyConfig3d {
            tear_mode: TearMode::VertexSplit,
            max_split_vertices: 4,
            ..Default::default()
        };
        let mut frame =
            Frame::new(&asset, BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), cfg).unwrap();
        let shared = Arc::new(Shared::new(7, [0x33; 32], asset.clone(), &frame));
        let mut ext = Extension {
            shared: shared.clone(),
            tears: asset.tears.clone(),
            scratch: frame.clone(),
        };

        let mut clean = Vec::new();
        ext.capture_tier1(&mut clean);

        let assert_rejected = |ext: &mut Extension<Vec3>, forged: &[u8], baseline: &[u8]| {
            assert_eq!(
                ext.restore_tier1(forged),
                Err(PhysicsError::InvalidParameter),
                "hostile Tier-1 payload must be rejected"
            );
            let mut live = Vec::new();
            ext.capture_tier1(&mut live);
            assert_eq!(
                live, baseline,
                "rejected payload must not mutate live state"
            );
        };

        // A. SEC_LOCAL_SPACE forgeries: non-unit ref_rot/prev_ref_rot & ref_has_delta when inactive,
        //    AND forged torn_faces / torn_bends while torn_edges == 0 in a (!split_dirty) payload!
        frame.local_frame_active = true;
        frame.ref_has_delta = true;
        frame.ref_step_dt = 1.0 / 60.0;
        frame.ref_rot = Quat::IDENTITY;
        frame.prev_ref_rot = Quat::IDENTITY;
        shared.store(&frame);
        let mut ls_snap = Vec::new();
        ext.capture_tier1(&mut ls_snap);
        ext.restore_tier1(&clean).unwrap();

        let ls_start = shared.base_words + 1;
        // 1. Non-unit ref_rot (offset +13..+17 inside SEC_LOCAL_SPACE: flags(1)+6 f32+ref_pos(6) = 13)
        let mut bad_ref_rot = ls_snap.clone();
        patch_word(&mut bad_ref_rot, ls_start + 13, 2.0f32.to_bits());
        assert_rejected(&mut ext, &bad_ref_rot, &clean);

        // 2. Non-unit prev_ref_rot (offset +23..+27: +13+4+6 = 23)
        let mut bad_prev_rot = ls_snap.clone();
        patch_word(&mut bad_prev_rot, ls_start + 23, 2.0f32.to_bits());
        assert_rejected(&mut ext, &bad_prev_rot, &clean);

        // 3. ref_has_delta=true while local_frame_active=false (ls_flags = 0b10)
        let mut bad_delta_flag = ls_snap.clone();
        patch_word(&mut bad_delta_flag, ls_start, 0b10);
        assert_rejected(&mut ext, &bad_delta_flag, &clean);

        // 4. Forged torn_faces & torn_bends while torn_edges is all-zeros in !split_dirty!
        let tear_words = shared.faces.end - shared.edges.start;
        for off in [shared.faces.start, shared.bends.start] {
            let mut forged_tear = Vec::with_capacity(ls_snap.len() + tear_words * 4);
            let split_byte = 32 + (shared.base_words + 1) * 4;
            forged_tear.extend_from_slice(&ls_snap[..split_byte]);
            forged_tear.resize(split_byte + tear_words * 4, 0);
            forged_tear.extend_from_slice(&ls_snap[split_byte..]);
            patch_word(
                &mut forged_tear,
                shared.base_words,
                SEC_TEARS | SEC_LOCAL_SPACE,
            );
            patch_word(&mut forged_tear, off, 1);
            assert_rejected(&mut ext, &forged_tear, &clean);
        }

        // B. SEC_LOD forgeries: tick_accum >= interval, interval==1 with accum>0, frozen with accum>0
        let mut lod_frame =
            Frame::new(&asset, BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), cfg).unwrap();
        lod_frame.lod_blend = 0.5;
        lod_frame.lod_step_interval = 3;
        lod_frame.lod_tick_accum = 1;
        lod_frame.lod_dt_accum = 1.0 / 60.0;
        shared.store(&lod_frame);
        let mut lod_snap = Vec::new();
        ext.capture_tier1(&mut lod_snap);
        ext.restore_tier1(&clean).unwrap();

        let lod_start = shared.base_words + 1;
        // 1. lod_tick_accum == lod_step_interval (3 >= 3)
        let mut bad_accum = lod_snap.clone();
        patch_word(&mut bad_accum, lod_start + 2, 3);
        assert_rejected(&mut ext, &bad_accum, &clean);

        // 2. lod_step_interval == 1 with non-zero tick_accum
        let mut bad_int1 = lod_snap.clone();
        patch_word(&mut bad_int1, lod_start + 1, 1);
        patch_word(&mut bad_int1, lod_start + 2, 1);
        assert_rejected(&mut ext, &bad_int1, &clean);

        // 3. lod_blend == 0.0 (frozen) with non-zero tick_accum / dt_accum
        let mut bad_frozen = lod_snap.clone();
        patch_word(&mut bad_frozen, lod_start, 0.0f32.to_bits());
        assert_rejected(&mut ext, &bad_frozen, &clean);

        // C. SEC_FRAME_META forgery: non-unit initial_rot
        let mut meta_frame =
            Frame::new(&asset, BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), cfg).unwrap();
        meta_frame.initial_rot =
            Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2).normalize();
        shared.store(&meta_frame);
        let mut meta_snap = Vec::new();
        ext.capture_tier1(&mut meta_snap);
        ext.restore_tier1(&clean).unwrap();

        let meta_start = shared.base_words + 1;
        let mut bad_init_rot = meta_snap.clone();
        patch_word(&mut bad_init_rot, meta_start, 3.0f32.to_bits());
        assert_rejected(&mut ext, &bad_init_rot, &clean);

        // D. SEC_VERTEX_SPLIT forgeries: dyn_edge_rest <= 0, dyn_edge_comp < 0, duplicate vertices
        let mut vs_frame =
            Frame::new(&asset, BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), cfg).unwrap();
        let mut scratch = crate::tearing::VertexSplitScratch::new(
            asset.particle_count() + vs_frame.split_capacity,
            asset.faces.len(),
        );
        assert!(split_vertex_at_edge(&asset, &mut vs_frame, &mut scratch, 4));
        assert!(vs_frame.active_edges > vs_frame.base_edges);
        shared.store(&vs_frame);
        let vs_start = shared.sec_offsets[6].load(Ordering::Relaxed) as usize;
        let mut vs_snap = Vec::new();
        ext.capture_tier1(&mut vs_snap);
        ext.restore_tier1(&clean).unwrap();

        let active_p = read_word(&mut vs_snap, vs_start) as usize;
        let active_e = read_word(&mut vs_snap, vs_start + 1) as usize;
        let spare_p = active_p - vs_frame.base_particles;
        let faces_off = vs_start + 2 + spare_p * SPARE_PARTICLE_STRIDE + vs_frame.base_particles;
        let edges_off = faces_off + vs_frame.dyn_faces.len() * 3;
        let extra_params_off = edges_off + active_e * 2;
        let extra_torn_off = extra_params_off + (active_e - vs_frame.base_edges) * 2;
        let bends_off = extra_torn_off + vs_frame.dyn_extra_torn_edges.len();

        // 1. Duplicate vertex in dyn_faces ([v0, v0, v2])
        let mut dup_face = vs_snap.clone();
        let f0 = read_word(&mut dup_face, faces_off);
        patch_word(&mut dup_face, faces_off + 1, f0);
        assert_rejected(&mut ext, &dup_face, &clean);

        // 2. Duplicate vertex in dyn_edges ([e0, e0])
        let mut dup_edge = vs_snap.clone();
        let e0 = read_word(&mut dup_edge, edges_off);
        patch_word(&mut dup_edge, edges_off + 1, e0);
        assert_rejected(&mut ext, &dup_edge, &clean);

        // 3. dyn_edge_rest <= 0.0 on extra edge
        let mut zero_rest = vs_snap.clone();
        patch_word(&mut zero_rest, extra_params_off, 0.0f32.to_bits());
        assert_rejected(&mut ext, &zero_rest, &clean);

        // 4. dyn_edge_comp < 0.0 on extra edge
        let mut neg_comp = vs_snap.clone();
        patch_word(&mut neg_comp, extra_params_off + 1, (-1e-4f32).to_bits());
        assert_rejected(&mut ext, &neg_comp, &clean);

        // 5. Duplicate vertex in dyn_bends ([b0, b0, b2, b3])
        if !vs_frame.dyn_bends.is_empty() {
            let mut dup_bend = vs_snap.clone();
            let b0 = read_word(&mut dup_bend, bends_off);
            patch_word(&mut dup_bend, bends_off + 1, b0);
            assert_rejected(&mut ext, &dup_bend, &clean);
        }
    }
}
