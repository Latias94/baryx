use super::OneWaySurfaces2d;
use super::geometry::rotation_valid;
use crate::state::*;
use alloc::{boxed::Box, sync::Arc, vec::Vec};
use baryx_2d::geom::Shape2d;
use baryx_core::extension::WorldExtension;
use baryx_foundation::{
    error::PhysicsError,
    hash::CanonicalHasher,
    id::{BodyId, ShapeId},
    math::{DVec2, Rot2, Vec2},
};
use core::{
    array,
    marker::PhantomData,
    sync::atomic::{AtomicU32, Ordering},
};

pub(super) trait Position2dWords: Position<Vec2> {
    fn to_words(self) -> [u32; 4];
    fn from_words(words: [u32; 4]) -> Self;
    fn subtract_vec2(self, delta: Vec2) -> Self;
    fn difference_dvec2(self, origin: Self) -> DVec2;
}

impl Position2dWords for Vec2 {
    fn to_words(self) -> [u32; 4] {
        [self.x.to_bits(), self.y.to_bits(), 0, 0]
    }

    fn from_words(words: [u32; 4]) -> Self {
        Self::new(f32::from_bits(words[0]), f32::from_bits(words[1]))
    }

    fn subtract_vec2(self, delta: Vec2) -> Self {
        self - delta
    }

    fn difference_dvec2(self, origin: Self) -> DVec2 {
        DVec2::new(
            f64::from(self.x) - f64::from(origin.x),
            f64::from(self.y) - f64::from(origin.y),
        )
    }
}

#[cfg(feature = "f64-world")]
impl Position2dWords for DVec2 {
    fn to_words(self) -> [u32; 4] {
        let [xl, xh] = split_u64(self.x.to_bits());
        let [yl, yh] = split_u64(self.y.to_bits());
        [xl, xh, yl, yh]
    }

    fn from_words(words: [u32; 4]) -> Self {
        Self::new(
            f64::from_bits(join_u64(words[0], words[1])),
            f64::from_bits(join_u64(words[2], words[3])),
        )
    }

    fn subtract_vec2(self, delta: Vec2) -> Self {
        self - Self::from(delta)
    }

    fn difference_dvec2(self, origin: Self) -> DVec2 {
        self - origin
    }
}

const CONTACT_2D_WORDS: usize = 21;
const SHARED_2D_HEADER_WORDS: usize = 63;
const MIN_SHARED_SURFACES: usize = 64;

fn write_contact_2d<P: Position2dWords>(w: &mut AtomicWriter<'_>, c: CharacterContact<Vec2, P>) {
    w.wide(c.body.raw());
    w.wide(c.shape.raw());
    w.word(u32::from(c.peer.is_some()));
    w.wide(c.peer.unwrap_or(0));
    w.word(c.subshape);
    w.word(c.material);
    for word in c.position.to_words() {
        w.word(word);
    }
    for v in [c.normal, c.surface_normal, c.velocity] {
        w.word(v.x.to_bits());
        w.word(v.y.to_bits());
    }
    w.word(c.separation.to_bits());
    w.word(c.flags_bits());
}

fn read_contact_2d<P: Position2dWords>(r: &mut AtomicReader<'_>) -> CharacterContact<Vec2, P> {
    let body = read_body(r.wide());
    let shape = read_shape(r.wide());
    let has_peer = r.word();
    let peer_raw = r.wide();
    let peer = (has_peer != 0).then_some(peer_raw);
    let subshape = r.word();
    let material = r.word();
    let position = P::from_words([r.word(), r.word(), r.word(), r.word()]);
    let mut get_vec = || Vec2::new(f32::from_bits(r.word()), f32::from_bits(r.word()));
    let normal = get_vec();
    let surface_normal = get_vec();
    let velocity = get_vec();
    let separation = f32::from_bits(r.word());
    let flags = r.word();
    CharacterContact {
        body,
        shape,
        peer,
        subshape,
        material,
        position,
        normal,
        surface_normal,
        velocity,
        separation,
        is_sensor: flags & CONTACT_FLAG_SENSOR != 0,
        can_push_character: flags & CONTACT_FLAG_CAN_PUSH != 0,
        can_receive_impulses: flags & CONTACT_FLAG_CAN_RECEIVE != 0,
        had_collision: flags & CONTACT_FLAG_HAD_COLLISION != 0,
    }
}

pub(super) struct Shared2d<P> {
    extension_id: u32,
    static_cfg: StaticConfig,
    config_digest: [u8; 32],
    surface_digest: [AtomicU32; 8],
    surface_count: AtomicU32,
    surface_shapes: Box<[[AtomicU32; 2]]>,
    local_origin_shift: bool,
    pub(super) lock: SpinLock,
    words: [AtomicU32; SHARED_2D_HEADER_WORDS],
    active_words: Box<[AtomicU32]>,
    passages_len: AtomicU32,
    passages: Box<[AtomicU32]>,
    profiles: AtomicProfiles,
    _marker: PhantomData<fn() -> P>,
}

impl<P: Position2dWords> Shared2d<P> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        extension_id: u32,
        static_cfg: StaticConfig,
        config_digest: [u8; 32],
        surface_digest: [u8; 32],
        surfaces: &OneWaySurfaces2d,
        local_origin_shift: bool,
        state: Runtime<Vec2, P>,
        rotation: Rot2,
        ignored: Option<Surface>,
        passages: &[Surface],
        active: &[CharacterContact<Vec2, P>],
        profiles: &[Profile<Shape2d>],
    ) -> Result<Self> {
        let surface_cap = surfaces.entries.len().max(MIN_SHARED_SURFACES);
        let mut surface_shapes = Vec::new();
        surface_shapes
            .try_reserve_exact(surface_cap)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for _ in 0..surface_cap {
            surface_shapes.push([AtomicU32::new(0), AtomicU32::new(0)]);
        }
        let passage_words_len = surface_cap
            .checked_mul(4)
            .ok_or(PhysicsError::CapacityExceeded)?;
        let mut passage_words = Vec::new();
        passage_words
            .try_reserve_exact(passage_words_len)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for _ in 0..passage_words_len {
            passage_words.push(AtomicU32::new(0));
        }
        let total_active_words = MAX_ACTIVE_CONTACTS * CONTACT_2D_WORDS;
        let mut active_storage = Vec::new();
        active_storage
            .try_reserve_exact(total_active_words)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for _ in 0..total_active_words {
            active_storage.push(AtomicU32::new(0));
        }
        let digest_words = array::from_fn(|_| AtomicU32::new(0));
        write_digest_words(&digest_words, surface_digest);
        for (slot, &(shape, _)) in surface_shapes.iter().zip(&surfaces.entries) {
            let [lo, hi] = split_u64(shape.raw());
            slot[0].store(lo, Ordering::Relaxed);
            slot[1].store(hi, Ordering::Relaxed);
        }
        let shared = Self {
            extension_id,
            static_cfg,
            config_digest,
            surface_digest: digest_words,
            surface_count: AtomicU32::new(surfaces.entries.len() as u32),
            surface_shapes: surface_shapes.into_boxed_slice(),
            local_origin_shift,
            lock: SpinLock::new(),
            words: array::from_fn(|_| AtomicU32::new(0)),
            active_words: active_storage.into_boxed_slice(),
            passages_len: AtomicU32::new(0),
            passages: passage_words.into_boxed_slice(),
            profiles: AtomicProfiles::new(profiles)?,
            _marker: PhantomData,
        };
        shared.store(state, rotation, ignored, passages, active);
        Ok(shared)
    }

    fn has_surface_locked(&self, shape: ShapeId) -> bool {
        let count = self.surface_count.load(Ordering::Relaxed) as usize;
        let target = shape.raw();
        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let raw = join_u64(
                self.surface_shapes[mid][0].load(Ordering::Relaxed),
                self.surface_shapes[mid][1].load(Ordering::Relaxed),
            );
            if raw == target {
                return true;
            }
            if raw < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        false
    }

    pub(super) fn update_surfaces(&self, surfaces: &OneWaySurfaces2d, digest: [u8; 32]) -> Result {
        let _guard = self.lock.lock();
        if surfaces.entries.len() > self.surface_shapes.len() {
            return Err(PhysicsError::CapacityExceeded);
        }
        write_digest_words(&self.surface_digest, digest);
        self.surface_count
            .store(surfaces.entries.len() as u32, Ordering::Relaxed);
        for (slot, &(shape, _)) in self.surface_shapes.iter().zip(&surfaces.entries) {
            let [lo, hi] = split_u64(shape.raw());
            slot[0].store(lo, Ordering::Relaxed);
            slot[1].store(hi, Ordering::Relaxed);
        }
        self.passages_len.store(0, Ordering::Relaxed);
        Ok(())
    }

    fn store_header_locked(
        &self,
        state: Runtime<Vec2, P>,
        rotation: Rot2,
        ignored: Option<Surface>,
        active: &[CharacterContact<Vec2, P>],
    ) {
        let mut w = AtomicWriter::new(&self.words);
        let put_vec = |w: &mut AtomicWriter<'_>, v: Vec2| {
            w.word(v.x.to_bits());
            w.word(v.y.to_bits());
        };
        let put_pos = |w: &mut AtomicWriter<'_>, p: P| {
            for word in p.to_words() {
                w.word(word);
            }
        };
        w.word(rotation.cos.to_bits());
        w.word(rotation.sin.to_bits());
        w.surface_opt(ignored);
        put_pos(&mut w, state.position);
        put_vec(&mut w, state.velocity);
        w.word(state.ground as u32);
        w.word(state.profile.0);
        if let Some(contact) = state.support {
            w.word(1);
            write_contact_2d(&mut w, contact);
        } else {
            w.zeros(1 + CONTACT_2D_WORDS);
        }
        w.surface_opt(state.departed);
        put_vec(&mut w, state.params.up);
        w.word(state.params.slope_cos.to_bits());
        w.word(state.params.mass.to_bits());
        w.word(state.params.max_strength.to_bits());
        put_vec(&mut w, state.params.shape_offset);
        if let Some(plane) = state.params.supporting_volume {
            w.word(1);
            put_vec(&mut w, plane.normal);
            w.word(plane.offset.to_bits());
        } else {
            w.zeros(4);
        }
        put_vec(&mut w, state.params.step_up);
        put_vec(&mut w, state.params.step_extra);
        put_vec(&mut w, state.params.snap);
        w.word(u32::from(state.params.knockback.enable_dynamic_knockback));
        w.word(state.params.knockback.mass_ratio_scale.to_bits());
        w.word(state.params.knockback.max_knockback_speed.to_bits());
        w.word(state.params.knockback.min_impact_speed.to_bits());
        w.word(state.flags_bits());
        let count = active.len().min(MAX_ACTIVE_CONTACTS);
        w.word(count as u32);
        w.finish();

        for (index, &contact) in active[..count].iter().enumerate() {
            let base = index * CONTACT_2D_WORDS;
            let mut cw = AtomicWriter::new(&self.active_words[base..base + CONTACT_2D_WORDS]);
            write_contact_2d(&mut cw, contact);
            cw.finish();
        }
    }

    pub(super) fn load_header_locked(&self) -> (Runtime<Vec2, P>, Rot2, Option<Surface>, usize) {
        let mut r = AtomicReader::new(&self.words);
        let get_vec = |r: &mut AtomicReader<'_>| {
            Vec2::new(f32::from_bits(r.word()), f32::from_bits(r.word()))
        };
        let get_pos =
            |r: &mut AtomicReader<'_>| P::from_words([r.word(), r.word(), r.word(), r.word()]);
        let rotation = Rot2 {
            cos: f32::from_bits(r.word()),
            sin: f32::from_bits(r.word()),
        };
        let ignored = r.surface_opt();
        let position = get_pos(&mut r);
        let velocity = get_vec(&mut r);
        let ground = decode_ground(r.word());
        let profile = CharacterShapeId(r.word());
        let support = if r.word() != 0 {
            Some(read_contact_2d(&mut r))
        } else {
            r.skip(CONTACT_2D_WORDS);
            None
        };
        let departed = r.surface_opt();
        let up = get_vec(&mut r);
        let slope_cos = f32::from_bits(r.word());
        let mass = f32::from_bits(r.word());
        let max_strength = f32::from_bits(r.word());
        let shape_offset = get_vec(&mut r);
        let supporting_volume = if r.word() != 0 {
            let normal = get_vec(&mut r);
            let offset = f32::from_bits(r.word());
            Some(SupportingPlane { normal, offset })
        } else {
            r.skip(3);
            None
        };
        let step_up = get_vec(&mut r);
        let step_extra = get_vec(&mut r);
        let snap = get_vec(&mut r);
        let knockback = KnockbackSettings {
            enable_dynamic_knockback: r.word() != 0,
            mass_ratio_scale: f32::from_bits(r.word()),
            max_knockback_speed: f32::from_bits(r.word()),
            min_impact_speed: f32::from_bits(r.word()),
        };
        let flags = r.word();
        let active_count = (r.word() as usize).min(MAX_ACTIVE_CONTACTS);
        r.finish();
        (
            Runtime {
                position,
                velocity,
                ground,
                support,
                profile,
                departed,
                params: DynamicTuning {
                    up,
                    slope_cos,
                    mass,
                    max_strength,
                    shape_offset,
                    supporting_volume,
                    step_up,
                    step_extra,
                    snap,
                    enhanced_internal_edge_removal: flags
                        & RUNTIME_FLAG_ENHANCED_INTERNAL_EDGE_REMOVAL
                        != 0,
                    knockback,
                },
                max_hits_exceeded: flags & RUNTIME_FLAG_MAX_HITS_EXCEEDED != 0,
                proxy_shape_dirty: flags & RUNTIME_FLAG_PROXY_SHAPE_DIRTY != 0,
            },
            rotation,
            ignored,
            active_count,
        )
    }

    pub(super) fn load_active_contact_locked(&self, index: usize) -> CharacterContact<Vec2, P> {
        let base = index * CONTACT_2D_WORDS;
        let mut r = AtomicReader::new(&self.active_words[base..base + CONTACT_2D_WORDS]);
        let c = read_contact_2d(&mut r);
        r.finish();
        c
    }

    fn load_passage_locked(&self, index: usize) -> Surface {
        let base = index * 4;
        let body = read_body(join_u64(
            self.passages[base].load(Ordering::Relaxed),
            self.passages[base + 1].load(Ordering::Relaxed),
        ));
        let shape = read_shape(join_u64(
            self.passages[base + 2].load(Ordering::Relaxed),
            self.passages[base + 3].load(Ordering::Relaxed),
        ));
        Surface { body, shape }
    }

    fn store_passages_locked(&self, passages: &[Surface]) {
        let cap = self.surface_count.load(Ordering::Relaxed) as usize;
        let count = passages.len().min(cap);
        self.passages_len.store(count as u32, Ordering::Relaxed);
        for (index, surface) in passages[..count].iter().enumerate() {
            let base = index * 4;
            let [bl, bh] = split_u64(surface.body.raw());
            let [sl, sh] = split_u64(surface.shape.raw());
            self.passages[base].store(bl, Ordering::Relaxed);
            self.passages[base + 1].store(bh, Ordering::Relaxed);
            self.passages[base + 2].store(sl, Ordering::Relaxed);
            self.passages[base + 3].store(sh, Ordering::Relaxed);
        }
    }

    pub(super) fn load_header(&self) -> (Runtime<Vec2, P>, Rot2, Option<Surface>) {
        let _guard = self.lock.lock();
        let (state, rotation, ignored, _) = self.load_header_locked();
        (state, rotation, ignored)
    }

    pub(super) fn load_full(
        &self,
        passages_out: &mut Vec<Surface>,
        active_out: &mut Vec<CharacterContact<Vec2, P>>,
    ) -> (Runtime<Vec2, P>, Rot2, Option<Surface>) {
        let _guard = self.lock.lock();
        let (state, rotation, ignored, active_count) = self.load_header_locked();
        let count = self.passages_len.load(Ordering::Relaxed) as usize;
        passages_out.clear();
        for index in 0..count {
            passages_out.push(self.load_passage_locked(index));
        }
        active_out.clear();
        for index in 0..active_count {
            active_out.push(self.load_active_contact_locked(index));
        }
        (state, rotation, ignored)
    }

    pub(super) fn store(
        &self,
        state: Runtime<Vec2, P>,
        rotation: Rot2,
        ignored: Option<Surface>,
        passages: &[Surface],
        active: &[CharacterContact<Vec2, P>],
    ) {
        let _guard = self.lock.lock();
        self.store_header_locked(state, rotation, ignored, active);
        self.store_passages_locked(passages);
    }

    pub(super) fn push_profile(&self, digest: [u8; 32]) -> Result {
        let _guard = self.lock.lock();
        self.profiles.push_locked(digest)?;
        Ok(())
    }

    pub(super) fn write_state(&self, out: &mut impl Write) {
        let _guard = self.lock.lock();
        let (state, rotation, ignored, active_count) = self.load_header_locked();
        let count = self.passages_len.load(Ordering::Relaxed) as usize;
        let mut active_buf = [CharacterContact {
            body: BodyId::NULL,
            shape: ShapeId::NULL,
            peer: None,
            subshape: 0,
            material: 0,
            position: P::default(),
            normal: Vec2::ZERO,
            surface_normal: Vec2::ZERO,
            velocity: Vec2::ZERO,
            separation: 0.,
            is_sensor: false,
            can_push_character: false,
            can_receive_impulses: false,
            had_collision: false,
        }; MAX_ACTIVE_CONTACTS];
        for (i, slot) in active_buf[..active_count].iter_mut().enumerate() {
            *slot = self.load_active_contact_locked(i);
        }
        out.word(STATE_VERSION);
        out.signature(self.config_digest);
        out.signature(read_digest_words(&self.surface_digest));
        out.float(rotation.cos);
        out.float(rotation.sin);
        Surface::write_optional(ignored, out);
        state.write_with(out, &active_buf[..active_count], |id| {
            self.profiles.digest_locked(id).unwrap_or([0; 32])
        });
        out.wide(count as u64);
        for index in 0..count {
            self.load_passage_locked(index).write(out);
        }
    }

    pub(super) fn read_state(&self, bytes: &[u8]) -> Result {
        let _guard = self.lock.lock();
        let surface_digest = read_digest_words(&self.surface_digest);
        let surface_count = self.surface_count.load(Ordering::Relaxed) as usize;
        let mut active_buf = [CharacterContact {
            body: BodyId::NULL,
            shape: ShapeId::NULL,
            peer: None,
            subshape: 0,
            material: 0,
            position: P::default(),
            normal: Vec2::ZERO,
            surface_normal: Vec2::ZERO,
            velocity: Vec2::ZERO,
            separation: 0.,
            is_sensor: false,
            can_push_character: false,
            can_receive_impulses: false,
            had_collision: false,
        }; MAX_ACTIVE_CONTACTS];
        let (state, rotation, ignored, active_count, count, passages_bytes) = parse_state_2d_array(
            bytes,
            self.config_digest,
            surface_digest,
            self.static_cfg,
            surface_count,
            |shape| self.has_surface_locked(shape),
            |id| self.profiles.digest_locked(id),
            &mut active_buf,
        )?;
        self.store_header_locked(state, rotation, ignored, &active_buf[..active_count]);
        self.passages_len.store(count as u32, Ordering::Relaxed);
        let mut cursor = Read(passages_bytes);
        for index in 0..count {
            let surface =
                Surface::read_optional(&mut cursor)?.ok_or(PhysicsError::InvalidHandle)?;
            let base = index * 4;
            let [bl, bh] = split_u64(surface.body.raw());
            let [sl, sh] = split_u64(surface.shape.raw());
            self.passages[base].store(bl, Ordering::Relaxed);
            self.passages[base + 1].store(bh, Ordering::Relaxed);
            self.passages[base + 2].store(sl, Ordering::Relaxed);
            self.passages[base + 3].store(sh, Ordering::Relaxed);
        }
        Ok(())
    }

    pub(super) fn on_shift_origin_2d(&self, delta: Vec2) -> Result {
        finite(delta.is_finite())?;
        if self.local_origin_shift {
            let _guard = self.lock.lock();
            let (mut state, rotation, ignored, active_count) = self.load_header_locked();
            let mut active_buf = [CharacterContact {
                body: BodyId::NULL,
                shape: ShapeId::NULL,
                peer: None,
                subshape: 0,
                material: 0,
                position: P::default(),
                normal: Vec2::ZERO,
                surface_normal: Vec2::ZERO,
                velocity: Vec2::ZERO,
                separation: 0.,
                is_sensor: false,
                can_push_character: false,
                can_receive_impulses: false,
                had_collision: false,
            }; MAX_ACTIVE_CONTACTS];
            for (i, slot) in active_buf[..active_count].iter_mut().enumerate() {
                let mut c = self.load_active_contact_locked(i);
                let shifted = c.position.subtract_vec2(delta);
                finite(Position::finite(shifted))?;
                c.position = shifted;
                *slot = c;
            }
            state.rebase(|p| p.subtract_vec2(delta))?;
            self.store_header_locked(state, rotation, ignored, &active_buf[..active_count]);
        }
        Ok(())
    }
}

pub(super) struct CharacterExtension2d<P>(pub(super) Arc<Shared2d<P>>);

impl<P> Clone for CharacterExtension2d<P> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<P: Position2dWords> WorldExtension for CharacterExtension2d<P> {
    fn extension_id(&self) -> u32 {
        self.0.extension_id
    }

    fn capture_tier1(&self, out: &mut Vec<u8>) {
        self.0.write_state(out);
    }

    fn restore_tier1(&mut self, bytes: &[u8]) -> Result {
        self.0.read_state(bytes)
    }

    fn encode_deterministic(&self, hasher: &mut CanonicalHasher) {
        self.0.write_state(hasher);
    }

    fn on_shift_origin_2d(&mut self, delta: Vec2) -> Result {
        self.0.on_shift_origin_2d(delta)
    }
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub(super) fn parse_state_2d_array<'a, P: Position<Vec2>>(
    bytes: &'a [u8],
    config_digest: [u8; 32],
    surface_digest: [u8; 32],
    static_cfg: StaticConfig,
    surface_count: usize,
    has_surface: impl Fn(ShapeId) -> bool,
    digest_of: impl Fn(CharacterShapeId) -> Option<[u8; 32]>,
    active_buf: &mut [CharacterContact<Vec2, P>; MAX_ACTIVE_CONTACTS],
) -> Result<(
    Runtime<Vec2, P>,
    Rot2,
    Option<Surface>,
    usize,
    usize,
    &'a [u8],
)> {
    let mut input = Read(bytes);
    input.read_header(config_digest)?;
    check(input.take::<32>()? == surface_digest)?;
    let rotation = Rot2 {
        cos: input.float()?,
        sin: input.float()?,
    };
    check(rotation_valid(rotation))?;
    let ignored = Surface::read_optional(&mut input)?;
    let mut params = DynamicTuning::<Vec2>::read(&mut input, true)?;
    let flags = input.word()?;
    check(flags & !RUNTIME_FLAG_ALL == 0)?;
    let max_hits_exceeded = flags & RUNTIME_FLAG_MAX_HITS_EXCEEDED != 0;
    let proxy_shape_dirty = flags & RUNTIME_FLAG_PROXY_SHAPE_DIRTY != 0;
    params.enhanced_internal_edge_removal =
        flags & RUNTIME_FLAG_ENHANCED_INTERNAL_EDGE_REMOVAL != 0;
    if flags & RUNTIME_FLAG_CUSTOM_KNOCKBACK != 0 {
        let kb = KnockbackSettings::read(&mut input)?;
        check(!kb.is_default())?;
        params.knockback = kb;
    }
    let cfg = Tuning::from_parts(static_cfg, params);
    let position = P::read(&mut input)?;
    let velocity = <Vec2 as Vector>::read(&mut input)?;
    let ground = match input.word()? {
        0 => GroundState::OnGround,
        1 => GroundState::OnSteepGround,
        2 => GroundState::NotSupported,
        3 => GroundState::InAir,
        _ => return Err(PhysicsError::InvalidParameter),
    };
    let profile = CharacterShapeId(input.word()?);
    let signature = input.take::<32>()?;
    check(digest_of(profile).is_some_and(|expected| expected == signature))?;
    let support = if matches!(ground, GroundState::OnGround | GroundState::OnSteepGround) {
        let contact = CharacterContact::<Vec2, P>::read(&mut input)?;
        check(
            !contact.is_sensor
                && contact.normal.dot(cfg.up) > 1e-3
                && contact.surface_normal.dot(cfg.up) > 1e-3
                && cfg.in_support_band(contact.separation),
        )?;
        Some(contact)
    } else {
        None
    };
    let departed = Surface::read_optional(&mut input)?;
    check(departed.is_none() || support.is_none())?;
    let active_count = input.word()? as usize;
    check(active_count <= MAX_ACTIVE_CONTACTS)?;
    let mut last_key = None;
    let mut solid_active = 0usize;
    for slot in active_buf[..active_count].iter_mut() {
        let contact = CharacterContact::<Vec2, P>::read(&mut input)?;
        let key = contact.identity_key();
        check(last_key.is_none_or(|prev| prev < key))?;
        last_key = Some(key);
        if !contact.is_sensor {
            solid_active += 1;
        }
        *slot = contact;
    }
    if let Some(contact) = support {
        if ground == GroundState::OnSteepGround {
            check(cfg.steep(contact.surface_normal))?;
        } else {
            check(!cfg.steep(contact.surface_normal) || solid_active >= 2)?;
        }
    }
    let state = Runtime {
        position,
        velocity,
        ground,
        support,
        profile,
        departed,
        params,
        max_hits_exceeded,
        proxy_shape_dirty,
    };
    let allowed = |shape| {
        state.support.is_none_or(|contact| contact.shape != shape)
            && state.departed.is_none_or(|surface| surface.shape != shape)
            && has_surface(shape)
    };
    check(ignored.is_none_or(|ignored| allowed(ignored.shape)))?;
    let count = usize::try_from(input.wide()?).map_err(|_| PhysicsError::InvalidParameter)?;
    check(count <= surface_count && count <= input.0.len() / 16)?;
    let passages_bytes = input.0;
    let mut last_shape: Option<ShapeId> = None;
    for _ in 0..count {
        let surface = Surface::read_optional(&mut input)?.ok_or(PhysicsError::InvalidHandle)?;
        check(
            allowed(surface.shape)
                && ignored.is_none_or(|ignored| ignored.shape != surface.shape)
                && last_shape.is_none_or(|last| last < surface.shape),
        )?;
        last_shape = Some(surface.shape);
    }
    finite((state.velocity + state.carry()).is_finite())?;
    check(input.0.is_empty())?;
    Ok((
        state,
        rotation,
        ignored,
        active_count,
        count,
        passages_bytes,
    ))
}
