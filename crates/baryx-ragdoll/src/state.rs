use alloc::{boxed::Box, sync::Arc, vec::Vec};
use baryx_3d::{PhysicsError, Quat, Vec3, WorldExtension};
use baryx_foundation::hash::CanonicalHasher;
use core::{
    hint::spin_loop,
    sync::atomic::{AtomicBool, AtomicU32, Ordering},
};

use crate::{
    RagdollDrive3d,
    math::{Res, check, unit},
};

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

    fn words(self) -> [u32; 4] {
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
    words: Box<[AtomicU32]>,
}

impl SlotState {
    pub(crate) fn new(targets: &[Quat]) -> Self {
        let words = RagdollMode::Parked
            .words()
            .into_iter()
            .chain(targets.iter().copied().flat_map(quat_words))
            .map(AtomicU32::new)
            .collect();
        Self {
            busy: AtomicBool::new(false),
            words,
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

    fn decode(&self, bytes: &mut &[u8], write: bool) -> Res {
        let mode = take_words(bytes)?;
        check(RagdollMode::from_words(mode).validated()?.words() == mode)?;
        let guard = write.then(|| self.lock());
        if let Some(guard) = &guard {
            guard.write(0, mode);
        }
        for offset in (4..self.words.len()).step_by(4) {
            let words = take_words(bytes)?;
            unit(to_quat(words))?;
            if let Some(guard) = &guard {
                guard.write(offset, words);
            }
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

    pub(crate) fn target(&self, bone: usize) -> Quat {
        to_quat(self.read(4 + 4 * bone))
    }

    pub(crate) fn set_mode(&self, mode: RagdollMode) {
        self.write(0, mode.words());
    }

    pub(crate) fn set_targets(&self, targets: &[Quat]) {
        for (index, &target) in targets.iter().enumerate() {
            self.write(4 + 4 * index, quat_words(target));
        }
    }

    fn visit(&self, mut write: impl FnMut(u32)) {
        for word in &self.0.words {
            write(word.load(Ordering::Relaxed));
        }
    }
}

fn quat_words(q: Quat) -> [u32; 4] {
    [q.x.to_bits(), q.y.to_bits(), q.z.to_bits(), q.w.to_bits()]
}

fn to_quat(words: [u32; 4]) -> Quat {
    let [x, y, z, w] = words.map(f32::from_bits);
    Quat::from_xyzw(x, y, z, w)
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

pub(crate) struct PoolExtension {
    pub(crate) id: u32,
    pub(crate) topology: [u8; 32],
    pub(crate) slots: Box<[Arc<SlotState>]>,
}

impl WorldExtension for PoolExtension {
    fn extension_id(&self) -> u32 {
        self.id
    }

    fn capture_tier1(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.topology);
        for slot in &self.slots {
            slot.lock()
                .visit(|word| out.extend_from_slice(&word.to_le_bytes()));
        }
    }

    fn restore_tier1(&mut self, bytes: &[u8]) -> Res {
        let (topology, bytes) = bytes
            .split_first_chunk::<32>()
            .ok_or(PhysicsError::InvalidParameter)?;
        check(topology == &self.topology)?;
        for write in [false, true] {
            let mut cursor = bytes;
            for slot in &self.slots {
                slot.decode(&mut cursor, write)?;
            }
            check(cursor.is_empty())?;
        }
        Ok(())
    }

    fn encode_deterministic(&self, hasher: &mut CanonicalHasher) {
        for &word in self.topology.as_chunks::<4>().0 {
            hasher.push_u32(u32::from_le_bytes(word));
        }
        for slot in &self.slots {
            slot.lock().visit(|word| hasher.push_u32(word));
        }
    }

    fn on_shift_origin_3d(&mut self, _: Vec3) {}
}
