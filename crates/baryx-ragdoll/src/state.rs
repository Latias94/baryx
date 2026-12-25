use alloc::{boxed::Box, sync::Arc, vec::Vec};
use baryx_3d::{JointId, PhysicsError, Quat, Vec3, WorldExtension};
use baryx_foundation::hash::CanonicalHasher;
use core::{
    hint::spin_loop,
    sync::atomic::{AtomicBool, AtomicU32, Ordering},
};

use crate::{
    HitReactionBlend3d, RagdollBoneDesc3d, RagdollDrive3d,
    drive::Target,
    math::{Res, check, finite, unit},
};

const HIT_INACTIVE_BONE: u32 = u32::MAX;
const EXTENDED_DIGEST_TAG: u32 = 0x5733_5247;

/// Simulation mode of a preallocated ragdoll slot.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum RagdollMode {
    /// Vacant: all limbs are disabled and participate in neither contact nor joint solving.
    #[default]
    Parked,
    /// Animated kinematic limbs can push dynamic props without being displaced.
    Kinematic,
    /// Unpowered dynamic limbs, constrained only by joints and contacts.
    Dynamic,
    /// Dynamic limbs driven toward parent-local animation orientations.
    /// The floating root is not pinned or positioned by the drive.
    ActiveDrive {
        /// Global spring gain, capped by each joint's stiffness.
        stiffness: f32,
        /// Global damping gain, capped by each joint's damping.
        damping: f32,
        /// Global per-joint torque budget, capped by each joint's maximum.
        max_torque: f32,
    },
}

impl RagdollMode {
    pub(crate) fn drive(self) -> Option<RagdollDrive3d> {
        match self {
            Self::ActiveDrive {
                stiffness,
                damping,
                max_torque,
            } => Some(RagdollDrive3d {
                stiffness,
                damping,
                max_torque,
            }),
            _ => None,
        }
    }

    pub(crate) fn validated(self) -> Res<Self> {
        match self.drive() {
            Some(drive) => {
                let RagdollDrive3d {
                    stiffness,
                    damping,
                    max_torque,
                } = drive.validated()?;
                Ok(Self::ActiveDrive {
                    stiffness,
                    damping,
                    max_torque,
                })
            }
            None => Ok(self),
        }
    }

    pub(crate) fn words(self) -> [u32; 4] {
        match self {
            Self::Parked => [0, 0, 0, 0],
            Self::Kinematic => [1, 0, 0, 0],
            Self::Dynamic => [2, 0, 0, 0],
            Self::ActiveDrive {
                stiffness,
                damping,
                max_torque,
            } => [
                3,
                stiffness.to_bits(),
                damping.to_bits(),
                max_torque.to_bits(),
            ],
        }
    }

    fn from_words([tag, stiffness, damping, max_torque]: [u32; 4]) -> Self {
        match tag {
            1 => Self::Kinematic,
            2 => Self::Dynamic,
            3 => Self::ActiveDrive {
                stiffness: f32::from_bits(stiffness),
                damping: f32::from_bits(damping),
                max_torque: f32::from_bits(max_torque),
            },
            _ => Self::Parked,
        }
    }
}

pub(crate) struct SlotState {
    busy: AtomicBool,
    mode_epoch: AtomicU32,
    bone_count: usize,
    words: Box<[AtomicU32]>,
    bone_modes: Box<[AtomicU32]>,
    detached: Box<[AtomicU32]>,
    live_joints: Box<[AtomicU32]>,
    initial_joints: Box<[JointId]>,
    hit_reaction: [AtomicU32; 4],
}

impl SlotState {
    pub(crate) fn new(targets: &[Target], joints: &[JointId]) -> Self {
        let bone_count = targets.len();
        let words = RagdollMode::Parked
            .words()
            .into_iter()
            .chain(targets.iter().copied().flat_map(target_words))
            .map(AtomicU32::new)
            .collect();
        let bone_modes = (0..bone_count)
            .flat_map(|_| RagdollMode::Parked.words())
            .map(AtomicU32::new)
            .collect();
        let detached = (0..bone_count).map(|_| AtomicU32::new(0)).collect();
        let live_joints = joints
            .iter()
            .flat_map(|&id| [id.index, id.generation])
            .map(AtomicU32::new)
            .collect();
        Self {
            busy: AtomicBool::new(false),
            mode_epoch: AtomicU32::new(0),
            bone_count,
            words,
            bone_modes,
            detached,
            live_joints,
            initial_joints: joints.into(),
            hit_reaction: [
                AtomicU32::new(HIT_INACTIVE_BONE),
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
            ],
        }
    }

    pub(crate) fn lock(&self) -> StateGuard<'_> {
        while self
            .busy
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            spin_loop();
        }
        StateGuard(self)
    }

    // Polling mode never holds up a writer or waits for a target array copy.
    pub(crate) fn mode(&self) -> RagdollMode {
        loop {
            let before = self.mode_epoch.load(Ordering::SeqCst);
            let words = core::array::from_fn(|i| self.words[i].load(Ordering::SeqCst));
            if before.is_multiple_of(2) && before == self.mode_epoch.load(Ordering::SeqCst) {
                return RagdollMode::from_words(words);
            }
            spin_loop();
        }
    }

    /// Lock-free detachment read safe for parallel contact filters.
    pub(crate) fn is_detached_atomic(&self, bone: usize) -> bool {
        self.detached
            .get(bone)
            .is_some_and(|flag| flag.load(Ordering::Acquire) != 0)
    }

    /// Lock-free check for whether two bones lie in different connected components
    /// because of one or more detached limbs.
    pub(crate) fn is_separated_by_detachment(
        &self,
        bones: &[RagdollBoneDesc3d],
        a: usize,
        b: usize,
    ) -> bool {
        let root_of = |mut cur: usize| -> usize {
            loop {
                if self.is_detached_atomic(cur) {
                    return cur;
                }
                match bones[cur].parent {
                    Some(parent) => cur = parent,
                    None => return cur,
                }
            }
        };
        root_of(a) != root_of(b)
    }

    fn decode(&self, bytes: &mut &[u8], write: bool) -> Res {
        let mode = take_words(bytes)?;
        check(RagdollMode::from_words(mode).validated()?.words() == mode)?;
        let guard = write.then(|| self.lock());
        if let Some(guard) = &guard {
            guard.set_mode_only(RagdollMode::from_words(mode));
        }
        for offset in (4..self.words.len()).step_by(8) {
            let words = take_words(bytes)?;
            unit(to_quat(words))?;
            let velocity = take_words(bytes)?;
            check(velocity[3] == 0 && to_vec(velocity).is_finite())?;
            if let Some(guard) = &guard {
                guard.write(offset, words);
                guard.write(offset + 4, velocity);
            }
        }
        Ok(())
    }

    fn decode_extended(&self, bytes: &mut &[u8], write: bool) -> Res {
        let guard = write.then(|| self.lock());
        for bone in 0..self.bone_count {
            let mode_words = take_words(bytes)?;
            let parsed = RagdollMode::from_words(mode_words);
            check(parsed.validated()?.words() == mode_words)?;
            if let Some(guard) = &guard {
                guard.set_bone_mode(bone, parsed);
            }
        }
        for bone in 0..self.bone_count {
            let flag = take_u32(bytes)?;
            check(flag <= 1 && (bone != 0 || flag == 0))?;
            if let Some(guard) = &guard {
                guard.set_detached(bone, flag != 0);
            }
        }
        for joint_idx in 0..self.initial_joints.len() {
            let index = take_u32(bytes)?;
            let generation = take_u32(bytes)?;
            let id = JointId::from_raw(index, generation);
            if let Some(guard) = &guard {
                guard.set_live_joint(joint_idx, (!id.is_null()).then_some(id));
            }
        }
        let hit_words = take_words(bytes)?;
        let hit = decode_hit_reaction(hit_words, self.bone_count)?;
        if let Some(guard) = &guard {
            guard.set_hit_reaction(hit);
        }
        Ok(())
    }
}

pub(crate) struct StateGuard<'a>(&'a SlotState);

impl Drop for StateGuard<'_> {
    fn drop(&mut self) {
        self.0.busy.store(false, Ordering::Release);
    }
}

impl StateGuard<'_> {
    fn read(&self, offset: usize) -> [u32; 4] {
        core::array::from_fn(|lane| self.0.words[offset + lane].load(Ordering::Relaxed))
    }

    fn write(&self, offset: usize, words: [u32; 4]) {
        for (index, word) in words.into_iter().enumerate() {
            self.0.words[offset + index].store(word, Ordering::Relaxed);
        }
    }

    pub(crate) fn mode(&self) -> RagdollMode {
        RagdollMode::from_words(self.read(0))
    }

    pub(crate) fn bone_mode(&self, bone: usize) -> RagdollMode {
        let base = 4 * bone;
        let words =
            core::array::from_fn(|lane| self.0.bone_modes[base + lane].load(Ordering::Relaxed));
        RagdollMode::from_words(words)
    }

    pub(crate) fn set_bone_mode(&self, bone: usize, mode: RagdollMode) {
        let base = 4 * bone;
        for (lane, word) in mode.words().into_iter().enumerate() {
            self.0.bone_modes[base + lane].store(word, Ordering::Relaxed);
        }
    }

    pub(crate) fn is_partial(&self) -> bool {
        let slot_words = self.mode().words();
        for bone in 0..self.0.bone_count {
            let base = 4 * bone;
            for (lane, &expected) in slot_words.iter().enumerate() {
                if self.0.bone_modes[base + lane].load(Ordering::Relaxed) != expected {
                    return true;
                }
            }
        }
        false
    }

    pub(crate) fn has_any_kinematic(&self) -> bool {
        (0..self.0.bone_count).any(|b| self.bone_mode(b) == RagdollMode::Kinematic)
    }

    pub(crate) fn has_any_active_drive(&self) -> bool {
        (0..self.0.bone_count).any(|b| self.bone_mode(b).drive().is_some())
    }

    pub(crate) fn target(&self, bone: usize) -> Target {
        Target {
            orientation: to_quat(self.read(4 + 8 * bone)),
            velocity: to_vec(self.read(8 + 8 * bone)),
        }
    }

    fn set_mode_only(&self, mode: RagdollMode) {
        self.0.mode_epoch.fetch_add(1, Ordering::SeqCst);
        for (dst, word) in self.0.words.iter().zip(mode.words()) {
            dst.store(word, Ordering::SeqCst);
        }
        self.0.mode_epoch.fetch_add(1, Ordering::SeqCst);
    }

    pub(crate) fn set_mode(&self, mode: RagdollMode) {
        self.set_mode_only(mode);
        for bone in 0..self.0.bone_count {
            self.set_bone_mode(bone, mode);
        }
    }

    pub(crate) fn set_targets(&self, targets: &[Target]) {
        for (index, &target) in targets.iter().enumerate() {
            for (dst, word) in self.0.words[4 + 8 * index..]
                .iter()
                .zip(target_words(target))
            {
                dst.store(word, Ordering::Relaxed);
            }
        }
    }

    pub(crate) fn is_detached(&self, bone: usize) -> bool {
        self.0.detached[bone].load(Ordering::Acquire) != 0
    }

    pub(crate) fn any_detached(&self) -> bool {
        self.0
            .detached
            .iter()
            .any(|flag| flag.load(Ordering::Acquire) != 0)
    }

    pub(crate) fn set_detached(&self, bone: usize, detached: bool) {
        self.0.detached[bone].store(u32::from(detached), Ordering::Release);
    }

    pub(crate) fn live_joint(&self, joint_index: usize) -> Option<JointId> {
        let base = 2 * joint_index;
        let index = self.0.live_joints[base].load(Ordering::Relaxed);
        let generation = self.0.live_joints[base + 1].load(Ordering::Relaxed);
        let id = JointId::from_raw(index, generation);
        (!id.is_null()).then_some(id)
    }

    pub(crate) fn set_live_joint(&self, joint_index: usize, joint: Option<JointId>) {
        let id = joint.unwrap_or(JointId::NULL);
        let base = 2 * joint_index;
        self.0.live_joints[base].store(id.index, Ordering::Relaxed);
        self.0.live_joints[base + 1].store(id.generation, Ordering::Relaxed);
    }

    pub(crate) fn hit_reaction(&self) -> HitReactionBlend3d {
        let words: [u32; 4] =
            core::array::from_fn(|i| self.0.hit_reaction[i].load(Ordering::Relaxed));
        if words[0] == HIT_INACTIVE_BONE {
            return HitReactionBlend3d::default();
        }
        HitReactionBlend3d {
            bone_index: words[0] as usize,
            relax_strength: f32::from_bits(words[1]),
            recovery_seconds: f32::from_bits(words[2]),
            remaining_seconds: f32::from_bits(words[3]),
        }
    }

    pub(crate) fn set_hit_reaction(&self, hit: HitReactionBlend3d) {
        let words = encode_hit_reaction(hit);
        for (dst, word) in self.0.hit_reaction.iter().zip(words) {
            dst.store(word, Ordering::Relaxed);
        }
    }

    pub(crate) fn has_extended_state(&self) -> bool {
        if self.is_partial() || self.any_detached() || self.hit_reaction().is_active() {
            return true;
        }
        for (idx, &initial) in self.0.initial_joints.iter().enumerate() {
            if self.live_joint(idx) != Some(initial) {
                return true;
            }
        }
        false
    }

    fn reset_extended_to_default(&self) {
        let mode = self.mode();
        for bone in 0..self.0.bone_count {
            self.set_bone_mode(bone, mode);
            self.set_detached(bone, false);
        }
        for (idx, &initial) in self.0.initial_joints.iter().enumerate() {
            self.set_live_joint(idx, Some(initial));
        }
        self.set_hit_reaction(HitReactionBlend3d::default());
    }

    fn visit(&self, mut write: impl FnMut(u32)) {
        for word in &self.0.words {
            write(word.load(Ordering::Relaxed));
        }
    }

    fn visit_extended(&self, mut write: impl FnMut(u32)) {
        for word in &self.0.bone_modes {
            write(word.load(Ordering::Relaxed));
        }
        for word in &self.0.detached {
            write(word.load(Ordering::Acquire));
        }
        for word in &self.0.live_joints {
            write(word.load(Ordering::Relaxed));
        }
        for word in &self.0.hit_reaction {
            write(word.load(Ordering::Relaxed));
        }
    }
}

fn encode_hit_reaction(hit: HitReactionBlend3d) -> [u32; 4] {
    if !hit.is_active() {
        [HIT_INACTIVE_BONE, 0, 0, 0]
    } else {
        [
            hit.bone_index as u32,
            hit.relax_strength.to_bits(),
            hit.recovery_seconds.to_bits(),
            hit.remaining_seconds.to_bits(),
        ]
    }
}

fn decode_hit_reaction(words: [u32; 4], bone_count: usize) -> Res<HitReactionBlend3d> {
    if words[0] == HIT_INACTIVE_BONE {
        check(words[1] == 0 && words[2] == 0 && words[3] == 0)?;
        return Ok(HitReactionBlend3d::default());
    }
    let bone_index = words[0] as usize;
    let relax_strength = f32::from_bits(words[1]);
    let recovery_seconds = f32::from_bits(words[2]);
    let remaining_seconds = f32::from_bits(words[3]);
    check(bone_index < bone_count)?;
    finite(
        relax_strength.is_finite() && recovery_seconds.is_finite() && remaining_seconds.is_finite(),
    )?;
    check(
        (0.0..=1.0).contains(&relax_strength)
            && recovery_seconds > 0.0
            && remaining_seconds > 0.0
            && remaining_seconds <= recovery_seconds,
    )?;
    let hit = HitReactionBlend3d {
        bone_index,
        relax_strength,
        recovery_seconds,
        remaining_seconds,
    };
    check(encode_hit_reaction(hit) == words)?;
    Ok(hit)
}

fn to_vec(words: [u32; 4]) -> Vec3 {
    let [x, y, z, _] = words.map(f32::from_bits);
    Vec3::new(x, y, z)
}

fn target_words(target: Target) -> [u32; 8] {
    let Target {
        orientation: q,
        velocity: v,
    } = target;
    [q.x, q.y, q.z, q.w, v.x, v.y, v.z, 0.].map(f32::to_bits)
}

fn to_quat(words: [u32; 4]) -> Quat {
    let [x, y, z, w] = words.map(f32::from_bits);
    Quat::from_xyzw(x, y, z, w)
}

fn take_u32(bytes: &mut &[u8]) -> Res<u32> {
    let (record, rest) = bytes
        .split_first_chunk::<4>()
        .ok_or(PhysicsError::InvalidParameter)?;
    *bytes = rest;
    Ok(u32::from_le_bytes(*record))
}

fn take_words(bytes: &mut &[u8]) -> Res<[u32; 4]> {
    let (record, rest) = bytes
        .split_first_chunk::<16>()
        .ok_or(PhysicsError::InvalidParameter)?;
    *bytes = rest;
    Ok(core::array::from_fn(|index| {
        let start = 4 * index;
        u32::from_le_bytes(core::array::from_fn(|lane| record[start + lane]))
    }))
}

// A separate sequence protects the three-word preparation marker on 32-bit targets.
pub(crate) struct PoolState {
    pub(crate) slots: Box<[Arc<SlotState>]>,
    tick: [AtomicU32; 3],
    epoch: AtomicU32,
}

impl PoolState {
    pub(crate) fn new(slots: Box<[Arc<SlotState>]>) -> Self {
        Self {
            slots,
            tick: Default::default(),
            epoch: AtomicU32::new(0),
        }
    }

    pub(crate) fn prepared_tick(&self) -> Option<u64> {
        loop {
            let before = self.epoch.load(Ordering::SeqCst);
            let [present, lo, hi] = self.tick.each_ref().map(|v| v.load(Ordering::SeqCst));
            if before.is_multiple_of(2) && before == self.epoch.load(Ordering::SeqCst) {
                return (present != 0).then_some(u64::from(lo) | (u64::from(hi) << 32));
            }
            spin_loop();
        }
    }

    pub(crate) fn set_prepared_tick(&self, tick: Option<u64>) {
        // Preparation and restore both require exclusive access to the owning world.
        self.epoch.fetch_add(1, Ordering::SeqCst);
        for (dst, word) in self.tick.iter().zip(tick_words(tick)) {
            dst.store(word, Ordering::SeqCst);
        }
        self.epoch.fetch_add(1, Ordering::SeqCst);
    }
}

fn tick_words(tick: Option<u64>) -> [u32; 3] {
    let raw = tick.unwrap_or_default();
    [u32::from(tick.is_some()), raw as u32, (raw >> 32) as u32]
}

pub(crate) struct PoolExtension {
    pub(crate) id: u32,
    pub(crate) topology: [u8; 32],
    pub(crate) state: Arc<PoolState>,
}

impl WorldExtension for PoolExtension {
    fn extension_id(&self) -> u32 {
        self.id
    }

    fn schema_version(&self) -> u32 {
        3
    }

    fn capture_tier1(&self, out: &mut Vec<u8>) {
        let extended = self
            .state
            .slots
            .iter()
            .any(|slot| slot.lock().has_extended_state());
        out.extend_from_slice(&self.topology);
        for word in tick_words(self.state.prepared_tick()) {
            out.extend_from_slice(&word.to_le_bytes());
        }
        out.extend_from_slice(&u32::from(extended).to_le_bytes());
        for slot in &self.state.slots {
            slot.lock()
                .visit(|word| out.extend_from_slice(&word.to_le_bytes()));
        }
        if extended {
            for slot in &self.state.slots {
                slot.lock()
                    .visit_extended(|word| out.extend_from_slice(&word.to_le_bytes()));
            }
        }
    }

    fn restore_tier1(&mut self, bytes: &[u8]) -> Res {
        let (topology, bytes) = bytes
            .split_first_chunk::<32>()
            .ok_or(PhysicsError::InvalidParameter)?;
        check(topology == &self.topology)?;
        let mut bytes = bytes;
        let [present, lo, hi, flags] = take_words(&mut bytes)?;
        check(flags <= 1)?;
        let tick = (present != 0).then_some(u64::from(lo) | (u64::from(hi) << 32));
        check(tick_words(tick) == [present, lo, hi])?;
        for write in [false, true] {
            let mut cursor = bytes;
            for slot in &self.state.slots {
                slot.decode(&mut cursor, write)?;
            }
            if flags == 1 {
                for slot in &self.state.slots {
                    slot.decode_extended(&mut cursor, write)?;
                }
            } else if write {
                for slot in &self.state.slots {
                    slot.lock().reset_extended_to_default();
                }
            }
            check(cursor.is_empty())?;
        }
        self.state.set_prepared_tick(tick);
        Ok(())
    }

    fn encode_deterministic(&self, hasher: &mut CanonicalHasher) {
        let extended = self
            .state
            .slots
            .iter()
            .any(|slot| slot.lock().has_extended_state());
        for &word in self.topology.as_chunks::<4>().0 {
            hasher.push_u32(u32::from_le_bytes(word));
        }
        for word in tick_words(self.state.prepared_tick()) {
            hasher.push_u32(word);
        }
        for slot in &self.state.slots {
            slot.lock().visit(|word| hasher.push_u32(word));
        }
        if extended {
            hasher.push_u32(EXTENDED_DIGEST_TAG);
            for slot in &self.state.slots {
                slot.lock().visit_extended(|word| hasher.push_u32(word));
            }
        }
    }
}
