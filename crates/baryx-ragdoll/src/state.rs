use alloc::{boxed::Box, sync::Arc, vec::Vec};
use baryx_3d::{BodyPose3d, DVec3, JointId, PhysicsError, Quat, Vec3, WorldExtension, WorldPos3};
use baryx_foundation::hash::CanonicalHasher;
use baryx_foundation::math::flush_subnormal_f32;
use core::{
    hint::spin_loop,
    sync::atomic::{AtomicBool, AtomicU32, Ordering},
};

use crate::{
    BoneControl3d, HitReactionBlend3d, PhysicsControlSettings3d, RagdollBoneDesc3d, RagdollDrive3d,
    WorldSpaceControl3d,
    drive::Target,
    math::{Res, check, finite, rotation, unit, validate_position},
};

const HIT_INACTIVE_BONE: u32 = u32::MAX;
const WORLD_CONTROL_WORDS: usize = 12;
const BONE_CONTROL_WORDS: usize = 4;
const WORLD_TARGET_WORDS: usize = 16;

fn max_world_controls(bone_count: usize) -> usize {
    bone_count.saturating_mul(2).max(16)
}

fn canonical_f64(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

fn f64_to_words(x: f64) -> [u32; 2] {
    let bits = canonical_f64(x).to_bits();
    [bits as u32, (bits >> 32) as u32]
}

fn words_to_f64(lo: u32, hi: u32) -> f64 {
    f64::from_bits(u64::from(lo) | (u64::from(hi) << 32))
}

fn encode_world_control(ctrl: WorldSpaceControl3d) -> [u32; WORLD_CONTROL_WORDS] {
    [
        ctrl.bone_index as u32,
        ctrl.linear_stiffness.x.to_bits(),
        ctrl.linear_stiffness.y.to_bits(),
        ctrl.linear_stiffness.z.to_bits(),
        ctrl.linear_damping.x.to_bits(),
        ctrl.linear_damping.y.to_bits(),
        ctrl.linear_damping.z.to_bits(),
        ctrl.max_force.to_bits(),
        ctrl.angular_stiffness.to_bits(),
        ctrl.angular_damping.to_bits(),
        ctrl.max_torque.to_bits(),
        ctrl.gravity_support.to_bits(),
    ]
}

fn decode_world_control(
    words: [u32; WORLD_CONTROL_WORDS],
    bone_count: usize,
) -> Res<WorldSpaceControl3d> {
    let raw = WorldSpaceControl3d {
        bone_index: words[0] as usize,
        linear_stiffness: Vec3::new(
            f32::from_bits(words[1]),
            f32::from_bits(words[2]),
            f32::from_bits(words[3]),
        ),
        linear_damping: Vec3::new(
            f32::from_bits(words[4]),
            f32::from_bits(words[5]),
            f32::from_bits(words[6]),
        ),
        max_force: f32::from_bits(words[7]),
        angular_stiffness: f32::from_bits(words[8]),
        angular_damping: f32::from_bits(words[9]),
        max_torque: f32::from_bits(words[10]),
        gravity_support: f32::from_bits(words[11]),
    };
    let validated = raw.validated(bone_count)?;
    check(encode_world_control(validated) == words)?;
    Ok(validated)
}

fn encode_bone_control(ctrl: BoneControl3d) -> [u32; BONE_CONTROL_WORDS] {
    [
        ctrl.stiffness_scale.to_bits(),
        ctrl.damping_scale.to_bits(),
        ctrl.max_torque_scale.to_bits(),
        ctrl.gravity_compensation_scale.to_bits(),
    ]
}

fn decode_bone_control(words: [u32; BONE_CONTROL_WORDS]) -> Res<BoneControl3d> {
    let raw = BoneControl3d {
        stiffness_scale: f32::from_bits(words[0]),
        damping_scale: f32::from_bits(words[1]),
        max_torque_scale: f32::from_bits(words[2]),
        gravity_compensation_scale: f32::from_bits(words[3]),
    };
    let validated = raw.validated()?;
    check(encode_bone_control(validated) == words)?;
    Ok(validated)
}

fn encode_world_target(pose: BodyPose3d<DVec3>, lin: Vec3, ang: Vec3) -> [u32; WORLD_TARGET_WORDS] {
    let px = f64_to_words(pose.p.x);
    let py = f64_to_words(pose.p.y);
    let pz = f64_to_words(pose.p.z);
    let lin = lin.flush_subnormal();
    let ang = ang.flush_subnormal();
    [
        px[0],
        px[1],
        py[0],
        py[1],
        pz[0],
        pz[1],
        pose.q.x.to_bits(),
        pose.q.y.to_bits(),
        pose.q.z.to_bits(),
        pose.q.w.to_bits(),
        lin.x.to_bits(),
        lin.y.to_bits(),
        lin.z.to_bits(),
        ang.x.to_bits(),
        ang.y.to_bits(),
        ang.z.to_bits(),
    ]
}

fn decode_world_target(
    words: [u32; WORLD_TARGET_WORDS],
    is_f64: bool,
) -> Res<(BodyPose3d<DVec3>, Vec3, Vec3)> {
    let px = words_to_f64(words[0], words[1]);
    let py = words_to_f64(words[2], words[3]);
    let pz = words_to_f64(words[4], words[5]);
    finite(px.is_finite() && py.is_finite() && pz.is_finite())?;
    for v in [px, py, pz] {
        check(v.to_bits() != (-0.0f64).to_bits())?;
        if !is_f64 {
            let f = v as f32;
            finite(f.is_finite())?;
            check(f64::from(flush_subnormal_f32(f)).to_bits() == v.to_bits())?;
        }
    }
    let q = Quat::from_xyzw(
        f32::from_bits(words[6]),
        f32::from_bits(words[7]),
        f32::from_bits(words[8]),
        f32::from_bits(words[9]),
    );
    let q_norm = rotation(q)?;
    check(
        [q.x, q.y, q.z, q.w].map(f32::to_bits)
            == [q_norm.x, q_norm.y, q_norm.z, q_norm.w].map(f32::to_bits),
    )?;
    let lin = Vec3::new(
        f32::from_bits(words[10]),
        f32::from_bits(words[11]),
        f32::from_bits(words[12]),
    );
    let ang = Vec3::new(
        f32::from_bits(words[13]),
        f32::from_bits(words[14]),
        f32::from_bits(words[15]),
    );
    finite(lin.is_finite() && ang.is_finite())?;
    let pose = BodyPose3d::new(DVec3::new(px, py, pz), q_norm);
    check(encode_world_target(pose, lin, ang) == words)?;
    Ok((pose, lin, ang))
}

fn canonical_world_pos<P: WorldPos3>(p: P) -> Res<DVec3> {
    validate_position(p)?;
    let d = p.to_dvec3();
    if core::mem::size_of::<P>() == core::mem::size_of::<Vec3>() {
        Ok(DVec3::new(
            f64::from(flush_subnormal_f32(d.x as f32)),
            f64::from(flush_subnormal_f32(d.y as f32)),
            f64::from(flush_subnormal_f32(d.z as f32)),
        ))
    } else {
        Ok(DVec3::new(
            canonical_f64(d.x),
            canonical_f64(d.y),
            canonical_f64(d.z),
        ))
    }
}

pub(crate) struct ControlStorage {
    bone_count: usize,
    max_world_controls: usize,
    enabled: AtomicU32,
    gravity_compensation: AtomicU32,
    world_control_count: AtomicU32,
    world_controls: Box<[AtomicU32]>,
    has_bone_controls: AtomicU32,
    bone_controls: Box<[AtomicU32]>,
    world_targets_explicit: AtomicU32,
    world_targets: Box<[AtomicU32]>,
    initial_world_targets: Box<[u32]>,
}

impl ControlStorage {
    pub(crate) fn new<P: WorldPos3>(initial_poses: &[BodyPose3d<P>]) -> Res<Self> {
        let bone_count = initial_poses.len();
        let max_wc = max_world_controls(bone_count);
        let mut init_targets = Vec::with_capacity(bone_count * WORLD_TARGET_WORDS);
        for &pose in initial_poses {
            let p = canonical_world_pos(pose.p)?;
            let q = rotation(pose.q)?;
            init_targets.extend_from_slice(&encode_world_target(
                BodyPose3d::new(p, q),
                Vec3::ZERO,
                Vec3::ZERO,
            ));
        }
        let world_targets = init_targets.iter().copied().map(AtomicU32::new).collect();
        let world_controls = (0..max_wc * WORLD_CONTROL_WORDS)
            .map(|_| AtomicU32::new(0))
            .collect();
        let bone_controls = (0..bone_count)
            .flat_map(|_| encode_bone_control(BoneControl3d::default()))
            .map(AtomicU32::new)
            .collect();
        Ok(Self {
            bone_count,
            max_world_controls: max_wc,
            enabled: AtomicU32::new(0),
            gravity_compensation: AtomicU32::new(0),
            world_control_count: AtomicU32::new(0),
            world_controls,
            has_bone_controls: AtomicU32::new(0),
            bone_controls,
            world_targets_explicit: AtomicU32::new(0),
            world_targets,
            initial_world_targets: init_targets.into_boxed_slice(),
        })
    }

    pub(crate) fn is_default_control(&self) -> bool {
        self.enabled.load(Ordering::Relaxed) == 0
            && self.gravity_compensation.load(Ordering::Relaxed) == 0
            && self.world_control_count.load(Ordering::Relaxed) == 0
            && self.has_bone_controls.load(Ordering::Relaxed) == 0
    }

    pub(crate) fn has_control_payload(&self) -> bool {
        !self.is_default_control() || self.world_targets_explicit.load(Ordering::Relaxed) != 0
    }

    pub(crate) fn control_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed) != 0
    }

    pub(crate) fn gravity_compensation(&self) -> f32 {
        f32::from_bits(self.gravity_compensation.load(Ordering::Relaxed))
    }

    pub(crate) fn world_control_count(&self) -> usize {
        self.world_control_count.load(Ordering::Relaxed) as usize
    }

    pub(crate) fn world_control(&self, index: usize) -> WorldSpaceControl3d {
        let base = index * WORLD_CONTROL_WORDS;
        let words: [u32; WORLD_CONTROL_WORDS] =
            core::array::from_fn(|k| self.world_controls[base + k].load(Ordering::Relaxed));
        WorldSpaceControl3d {
            bone_index: words[0] as usize,
            linear_stiffness: Vec3::new(
                f32::from_bits(words[1]),
                f32::from_bits(words[2]),
                f32::from_bits(words[3]),
            ),
            linear_damping: Vec3::new(
                f32::from_bits(words[4]),
                f32::from_bits(words[5]),
                f32::from_bits(words[6]),
            ),
            max_force: f32::from_bits(words[7]),
            angular_stiffness: f32::from_bits(words[8]),
            angular_damping: f32::from_bits(words[9]),
            max_torque: f32::from_bits(words[10]),
            gravity_support: f32::from_bits(words[11]),
        }
    }

    pub(crate) fn bone_control(&self, bone: usize) -> BoneControl3d {
        if self.has_bone_controls.load(Ordering::Relaxed) == 0 {
            return BoneControl3d::default();
        }
        let base = bone * BONE_CONTROL_WORDS;
        BoneControl3d {
            stiffness_scale: f32::from_bits(self.bone_controls[base].load(Ordering::Relaxed)),
            damping_scale: f32::from_bits(self.bone_controls[base + 1].load(Ordering::Relaxed)),
            max_torque_scale: f32::from_bits(self.bone_controls[base + 2].load(Ordering::Relaxed)),
            gravity_compensation_scale: f32::from_bits(
                self.bone_controls[base + 3].load(Ordering::Relaxed),
            ),
        }
    }

    pub(crate) fn to_settings(&self) -> PhysicsControlSettings3d {
        let wc_count = self.world_control_count();
        let mut world_controls = Vec::with_capacity(wc_count);
        for i in 0..wc_count {
            world_controls.push(self.world_control(i));
        }
        let bone_controls = if self.has_bone_controls.load(Ordering::Relaxed) != 0 {
            let mut v = Vec::with_capacity(self.bone_count);
            for b in 0..self.bone_count {
                v.push(self.bone_control(b));
            }
            v
        } else {
            Vec::new()
        };
        PhysicsControlSettings3d {
            enabled: self.control_enabled(),
            gravity_compensation: self.gravity_compensation(),
            world_controls,
            bone_controls,
        }
    }

    pub(crate) fn set_settings(&self, settings: &PhysicsControlSettings3d) -> Res {
        if settings.world_controls.len() > self.max_world_controls {
            return Err(PhysicsError::CapacityExceeded);
        }
        self.enabled
            .store(u32::from(settings.enabled), Ordering::Relaxed);
        self.gravity_compensation
            .store(settings.gravity_compensation.to_bits(), Ordering::Relaxed);
        self.world_control_count
            .store(settings.world_controls.len() as u32, Ordering::Relaxed);
        for (i, &ctrl) in settings.world_controls.iter().enumerate() {
            let base = i * WORLD_CONTROL_WORDS;
            for (k, word) in encode_world_control(ctrl).into_iter().enumerate() {
                self.world_controls[base + k].store(word, Ordering::Relaxed);
            }
        }
        let has_bc = !settings.bone_controls.is_empty();
        self.has_bone_controls
            .store(u32::from(has_bc), Ordering::Relaxed);
        if has_bc {
            for (b, &bc) in settings.bone_controls.iter().enumerate() {
                let base = b * BONE_CONTROL_WORDS;
                for (k, word) in encode_bone_control(bc).into_iter().enumerate() {
                    self.bone_controls[base + k].store(word, Ordering::Relaxed);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn world_target(&self, bone: usize) -> (BodyPose3d<DVec3>, Vec3, Vec3) {
        let base = bone * WORLD_TARGET_WORDS;
        let words: [u32; WORLD_TARGET_WORDS] =
            core::array::from_fn(|k| self.world_targets[base + k].load(Ordering::Relaxed));
        let p = DVec3::new(
            words_to_f64(words[0], words[1]),
            words_to_f64(words[2], words[3]),
            words_to_f64(words[4], words[5]),
        );
        let q = Quat::from_xyzw(
            f32::from_bits(words[6]),
            f32::from_bits(words[7]),
            f32::from_bits(words[8]),
            f32::from_bits(words[9]),
        );
        let lin = Vec3::new(
            f32::from_bits(words[10]),
            f32::from_bits(words[11]),
            f32::from_bits(words[12]),
        );
        let ang = Vec3::new(
            f32::from_bits(words[13]),
            f32::from_bits(words[14]),
            f32::from_bits(words[15]),
        );
        (BodyPose3d::new(p, q), lin, ang)
    }

    pub(crate) fn set_world_target<P: WorldPos3>(
        &self,
        bone: usize,
        pose: BodyPose3d<P>,
        lin: Vec3,
        ang: Vec3,
        explicit: bool,
    ) -> Res {
        check(bone < self.bone_count)?;
        let p = canonical_world_pos(pose.p)?;
        let q = rotation(pose.q)?;
        finite(lin.is_finite() && ang.is_finite())?;
        let base = bone * WORLD_TARGET_WORDS;
        let words = encode_world_target(
            BodyPose3d::new(p, q),
            lin.flush_subnormal(),
            ang.flush_subnormal(),
        );
        for (k, word) in words.into_iter().enumerate() {
            self.world_targets[base + k].store(word, Ordering::Relaxed);
        }
        if explicit {
            self.world_targets_explicit.store(1, Ordering::Relaxed);
        }
        Ok(())
    }

    pub(crate) fn set_world_targets_from_poses<P: WorldPos3>(
        &self,
        poses: &[BodyPose3d<P>],
        explicit: bool,
    ) -> Res {
        check(poses.len() == self.bone_count)?;
        // Pass 1: validate ALL entries before writing ANY target (atomic batch setter).
        for &pose in poses {
            let _ = canonical_world_pos(pose.p)?;
            let _ = rotation(pose.q)?;
        }
        // Pass 2: commit all validated targets.
        let mut differs_from_initial = false;
        for (bone, &pose) in poses.iter().enumerate() {
            let p = canonical_world_pos(pose.p)?;
            let q = rotation(pose.q)?;
            let base = bone * WORLD_TARGET_WORDS;
            let words = encode_world_target(BodyPose3d::new(p, q), Vec3::ZERO, Vec3::ZERO);
            differs_from_initial |=
                words != self.initial_world_targets[base..base + WORLD_TARGET_WORDS];
            for (k, word) in words.into_iter().enumerate() {
                self.world_targets[base + k].store(word, Ordering::Relaxed);
            }
        }
        self.world_targets_explicit.store(
            u32::from(explicit || differs_from_initial),
            Ordering::Relaxed,
        );
        Ok(())
    }

    pub(crate) fn reset_to_default(&self) {
        self.enabled.store(0, Ordering::Relaxed);
        self.gravity_compensation.store(0, Ordering::Relaxed);
        self.world_control_count.store(0, Ordering::Relaxed);
        self.has_bone_controls.store(0, Ordering::Relaxed);
        self.world_targets_explicit.store(0, Ordering::Relaxed);
        for (dst, &word) in self
            .world_targets
            .iter()
            .zip(self.initial_world_targets.iter())
        {
            dst.store(word, Ordering::Relaxed);
        }
    }

    pub(crate) fn validate_shift_origin(&self, delta: DVec3, is_f64: bool) -> Res {
        finite(delta.x.is_finite() && delta.y.is_finite() && delta.z.is_finite())?;
        for bone in 0..self.bone_count {
            let (pose, _, _) = self.world_target(bone);
            let shifted = DVec3::new(pose.p.x - delta.x, pose.p.y - delta.y, pose.p.z - delta.z);
            finite(shifted.x.is_finite() && shifted.y.is_finite() && shifted.z.is_finite())?;
            if !is_f64 {
                finite(
                    (shifted.x as f32).is_finite()
                        && (shifted.y as f32).is_finite()
                        && (shifted.z as f32).is_finite(),
                )?;
            }
        }
        Ok(())
    }

    pub(crate) fn apply_shift_origin(&self, delta: DVec3, is_f64: bool) {
        for bone in 0..self.bone_count {
            let base = bone * WORLD_TARGET_WORDS;
            let (pose, _, _) = self.world_target(bone);
            let sx = pose.p.x - delta.x;
            let sy = pose.p.y - delta.y;
            let sz = pose.p.z - delta.z;
            let (px, py, pz) = if is_f64 {
                (f64_to_words(sx), f64_to_words(sy), f64_to_words(sz))
            } else {
                (
                    f64_to_words(f64::from(flush_subnormal_f32(sx as f32))),
                    f64_to_words(f64::from(flush_subnormal_f32(sy as f32))),
                    f64_to_words(f64::from(flush_subnormal_f32(sz as f32))),
                )
            };
            self.world_targets[base].store(px[0], Ordering::Relaxed);
            self.world_targets[base + 1].store(px[1], Ordering::Relaxed);
            self.world_targets[base + 2].store(py[0], Ordering::Relaxed);
            self.world_targets[base + 3].store(py[1], Ordering::Relaxed);
            self.world_targets[base + 4].store(pz[0], Ordering::Relaxed);
            self.world_targets[base + 5].store(pz[1], Ordering::Relaxed);
        }
        if delta != DVec3::ZERO {
            self.world_targets_explicit.store(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn visit(&self, mut write: impl FnMut(u32)) {
        write(self.enabled.load(Ordering::Relaxed));
        write(self.gravity_compensation.load(Ordering::Relaxed));
        let wc_count = self.world_control_count.load(Ordering::Relaxed);
        write(wc_count);
        for word in &self.world_controls[..(wc_count as usize) * WORLD_CONTROL_WORDS] {
            write(word.load(Ordering::Relaxed));
        }
        let has_bc = self.has_bone_controls.load(Ordering::Relaxed);
        write(has_bc);
        if has_bc != 0 {
            for word in &self.bone_controls {
                write(word.load(Ordering::Relaxed));
            }
        }
        write(self.world_targets_explicit.load(Ordering::Relaxed));
        for word in &self.world_targets {
            write(word.load(Ordering::Relaxed));
        }
    }

    pub(crate) fn decode(
        &self,
        bytes: &mut &[u8],
        write: bool,
        require_non_default: bool,
        is_f64: bool,
    ) -> Res {
        let enabled = take_u32(bytes)?;
        check(enabled <= 1)?;
        let gc_word = take_u32(bytes)?;
        let gc = f32::from_bits(gc_word);
        finite(gc.is_finite())?;
        check((0.0..=1.0).contains(&gc) && flush_subnormal_f32(gc).to_bits() == gc_word)?;
        let wc_count = take_u32(bytes)? as usize;
        check(wc_count <= self.max_world_controls)?;
        for i in 0..wc_count {
            let words: [u32; WORLD_CONTROL_WORDS] = take_array(bytes)?;
            let _ = decode_world_control(words, self.bone_count)?;
            if write {
                let base = i * WORLD_CONTROL_WORDS;
                for (k, word) in words.into_iter().enumerate() {
                    self.world_controls[base + k].store(word, Ordering::Relaxed);
                }
            }
        }
        let has_bc = take_u32(bytes)?;
        check(has_bc <= 1)?;
        if has_bc != 0 {
            for b in 0..self.bone_count {
                let words: [u32; BONE_CONTROL_WORDS] = take_array(bytes)?;
                let _ = decode_bone_control(words)?;
                if write {
                    let base = b * BONE_CONTROL_WORDS;
                    for (k, word) in words.into_iter().enumerate() {
                        self.bone_controls[base + k].store(word, Ordering::Relaxed);
                    }
                }
            }
        }
        let explicit = take_u32(bytes)?;
        check(explicit <= 1)?;
        let default_ctrl = enabled == 0 && gc_word == 0 && wc_count == 0 && has_bc == 0;
        if require_non_default {
            check(!default_ctrl || explicit != 0)?;
        }
        for b in 0..self.bone_count {
            let words: [u32; WORLD_TARGET_WORDS] = take_array(bytes)?;
            let _ = decode_world_target(words, is_f64)?;
            if write {
                let base = b * WORLD_TARGET_WORDS;
                for (k, word) in words.into_iter().enumerate() {
                    self.world_targets[base + k].store(word, Ordering::Relaxed);
                }
            }
        }
        if write {
            self.enabled.store(enabled, Ordering::Relaxed);
            self.gravity_compensation.store(gc_word, Ordering::Relaxed);
            self.world_control_count
                .store(wc_count as u32, Ordering::Relaxed);
            self.has_bone_controls.store(has_bc, Ordering::Relaxed);
            self.world_targets_explicit
                .store(explicit, Ordering::Relaxed);
        }
        Ok(())
    }
}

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
    motors_dirty: AtomicBool,
    bone_count: usize,
    words: Box<[AtomicU32]>,
    bone_modes: Box<[AtomicU32]>,
    sweep_tick: [AtomicU32; 3],
    sweep_velocities: Box<[[AtomicU32; 6]]>,
    detached: Box<[AtomicU32]>,
    live_joints: Box<[AtomicU32]>,
    joint_count: usize,
    hit_reaction: [AtomicU32; 4],
    control: ControlStorage,
}

impl SlotState {
    pub(crate) fn new<P: WorldPos3>(
        targets: &[Target],
        joints: &[JointId],
        initial_world_poses: &[BodyPose3d<P>],
    ) -> Res<Self> {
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
        let control = ControlStorage::new(initial_world_poses)?;
        Ok(Self {
            busy: AtomicBool::new(false),
            mode_epoch: AtomicU32::new(0),
            motors_dirty: AtomicBool::new(true),
            bone_count,
            words,
            bone_modes,
            sweep_tick: Default::default(),
            sweep_velocities: (0..bone_count).map(|_| Default::default()).collect(),
            detached,
            live_joints,
            joint_count: joints.len(),
            hit_reaction: [
                AtomicU32::new(HIT_INACTIVE_BONE),
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
            ],
            control,
        })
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

    fn decode(&self, bytes: &mut &[u8], write: bool) -> Res<RagdollMode> {
        let mode_words = take_words(bytes)?;
        let parsed = RagdollMode::from_words(mode_words);
        check(parsed.validated()?.words() == mode_words)?;
        let guard = write.then(|| self.lock());
        if let Some(guard) = &guard {
            guard.set_mode_only(parsed);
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
        Ok(parsed)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_details(
        &self,
        bytes: &mut &[u8],
        slot_mode: RagdollMode,
        write: bool,
        is_f64: bool,
        detached_scratch: &mut [bool],
        seen_joint_indices: &mut Vec<u32>,
    ) -> Res {
        let guard = write.then(|| self.lock());
        let mut has_kinematic = false;
        for bone in 0..self.bone_count {
            let mode_words = take_words(bytes)?;
            let parsed = RagdollMode::from_words(mode_words);
            check(parsed.validated()?.words() == mode_words)?;
            has_kinematic |= parsed == RagdollMode::Kinematic;
            if slot_mode == RagdollMode::Parked {
                check(parsed == RagdollMode::Parked)?;
            } else {
                check(parsed != RagdollMode::Parked)?;
            }
            if let Some(guard) = &guard {
                guard.set_bone_mode(bone, parsed);
            }
        }
        for (bone, slot_det) in detached_scratch
            .iter_mut()
            .enumerate()
            .take(self.bone_count)
        {
            let flag = take_u32(bytes)?;
            check(flag <= 1 && (bone != 0 || flag == 0))?;
            let det = flag != 0;
            *slot_det = det;
            if let Some(guard) = &guard {
                guard.set_detached(bone, det);
            }
        }
        let tree_joints = self.bone_count.saturating_sub(1);
        for joint_idx in 0..self.joint_count {
            let index = take_u32(bytes)?;
            let generation = take_u32(bytes)?;
            let id = JointId::from_raw(index, generation);
            if id.is_null() {
                // Only canonical JointId::NULL (0, 0) represents an absent joint.
                check(index == 0)?;
            } else {
                check(generation & 1 == 1 && (index as usize) < baryx_core::MAX_DENSE_SLOTS)?;
                if !write {
                    seen_joint_indices.push(index);
                }
            }
            if joint_idx < tree_joints {
                // `detached[b] <=> live_joints[b - 1].is_none()`
                check(detached_scratch[joint_idx + 1] == id.is_null())?;
            }
            let opt = (!id.is_null()).then_some(id);
            if let Some(guard) = &guard {
                guard.set_live_joint(joint_idx, opt);
            }
        }
        let hit_words = take_words(bytes)?;
        let hit = decode_hit_reaction(hit_words, self.bone_count)?;
        if slot_mode == RagdollMode::Parked {
            check(!hit.is_active())?;
        }
        if let Some(guard) = &guard {
            guard.set_hit_reaction(hit);
        }
        let control_mode = take_u32(bytes)?;
        // Bit 0 is the original control payload. Bit 1 adds an optional sweep,
        // so frames written before velocity caching still decode unchanged.
        check(control_mode <= 3)?;
        if control_mode & 2 != 0 {
            check(has_kinematic)?;
            let [lo, hi] = take_array::<2>(bytes)?;
            if let Some(g) = &guard {
                g.set_sweep_tick(Some(u64::from(lo) | (u64::from(hi) << 32)));
            }
            for velocity in &self.sweep_velocities {
                let words = take_array::<6>(bytes)?;
                finite(words.iter().all(|&w| f32::from_bits(w).is_finite()))?;
                if write {
                    for (dst, word) in velocity.iter().zip(words) {
                        dst.store(word, Ordering::Relaxed);
                    }
                }
            }
        } else if let Some(g) = &guard {
            g.set_sweep_tick(None);
        }
        if control_mode & 1 != 0 {
            self.control.decode(bytes, write, true, is_f64)?;
        } else if write {
            self.control.reset_to_default();
        }
        if let Some(guard) = &guard {
            guard.set_motors_dirty(true);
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

    pub(crate) fn motors_dirty(&self) -> bool {
        self.0.motors_dirty.load(Ordering::Relaxed)
    }

    pub(crate) fn set_motors_dirty(&self, dirty: bool) {
        self.0.motors_dirty.store(dirty, Ordering::Relaxed);
    }

    pub(crate) fn set_bone_mode(&self, bone: usize, mode: RagdollMode) {
        let base = 4 * bone;
        for (lane, word) in mode.words().into_iter().enumerate() {
            self.0.bone_modes[base + lane].store(word, Ordering::Relaxed);
        }
        self.0.motors_dirty.store(true, Ordering::Relaxed);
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
        self.0.motors_dirty.store(true, Ordering::Relaxed);
    }

    pub(crate) fn sweep_tick(&self) -> Option<u64> {
        let [valid, lo, hi] = self
            .0
            .sweep_tick
            .each_ref()
            .map(|v| v.load(Ordering::Relaxed));
        (valid != 0).then_some(u64::from(lo) | (u64::from(hi) << 32))
    }

    pub(crate) fn set_sweep_tick(&self, tick: Option<u64>) {
        for (dst, word) in self.0.sweep_tick.iter().zip(tick_words(tick)) {
            dst.store(word, Ordering::Relaxed);
        }
    }

    pub(crate) fn set_sweep(&self, i: usize, (v, w): (Vec3, Vec3)) {
        for (dst, f) in self.0.sweep_velocities[i]
            .iter()
            .zip([v.x, v.y, v.z, w.x, w.y, w.z])
        {
            dst.store(f.to_bits(), Ordering::Relaxed);
        }
    }

    pub(crate) fn sweep(&self, i: usize, tick: u64) -> Option<(Vec3, Vec3)> {
        let driven = self.sweep_tick()?;
        if tick.wrapping_sub(driven) > 1 {
            return None;
        }
        let [x, y, z, a, b, c] = self.0.sweep_velocities[i]
            .each_ref()
            .map(|v| f32::from_bits(v.load(Ordering::Relaxed)));
        Some((Vec3::new(x, y, z), Vec3::new(a, b, c)))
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
        self.0.motors_dirty.store(true, Ordering::Relaxed);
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
        self.0.motors_dirty.store(true, Ordering::Relaxed);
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
        self.0.motors_dirty.store(true, Ordering::Relaxed);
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
        self.0.motors_dirty.store(true, Ordering::Relaxed);
    }

    pub(crate) fn control(&self) -> &ControlStorage {
        &self.0.control
    }

    fn visit(&self, mut write: impl FnMut(u32)) {
        for word in &self.0.words {
            write(word.load(Ordering::Relaxed));
        }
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
        let payload = self.0.control.has_control_payload();
        let sweep = self.sweep_tick();
        write(u32::from(payload) | (u32::from(sweep.is_some()) << 1));
        if let Some(tick) = sweep {
            write(tick as u32);
            write((tick >> 32) as u32);
            for word in self.0.sweep_velocities.iter().flatten() {
                write(word.load(Ordering::Relaxed));
            }
        }
        if payload {
            self.0.control.visit(write);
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
    take_array::<4>(bytes)
}

fn take_array<const N: usize>(bytes: &mut &[u8]) -> Res<[u32; N]> {
    let byte_len = N * 4;
    if bytes.len() < byte_len {
        return Err(PhysicsError::InvalidParameter);
    }
    let (head, rest) = bytes.split_at(byte_len);
    *bytes = rest;
    Ok(core::array::from_fn(|index| {
        let start = 4 * index;
        u32::from_le_bytes([
            head[start],
            head[start + 1],
            head[start + 2],
            head[start + 3],
        ])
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
    pub(crate) is_f64: bool,
    pub(crate) detached_scratch: Vec<bool>,
    pub(crate) seen_joint_indices: Vec<u32>,
}

impl PoolExtension {
    pub(crate) fn new(
        id: u32,
        topology: [u8; 32],
        state: Arc<PoolState>,
        is_f64: bool,
        bone_count: usize,
        joint_count: usize,
    ) -> Self {
        let slot_count = state.slots.len();
        Self {
            id,
            topology,
            state,
            is_f64,
            detached_scratch: alloc::vec![false; bone_count],
            seen_joint_indices: Vec::with_capacity(slot_count.saturating_mul(joint_count)),
        }
    }
}

impl WorldExtension for PoolExtension {
    fn extension_id(&self) -> u32 {
        self.id
    }

    fn schema_version(&self) -> u32 {
        1
    }

    fn capture_tier1(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.topology);
        for word in tick_words(self.state.prepared_tick()) {
            out.extend_from_slice(&word.to_le_bytes());
        }
        for slot in &self.state.slots {
            slot.lock()
                .visit(|word| out.extend_from_slice(&word.to_le_bytes()));
        }
    }

    fn restore_tier1(&mut self, bytes: &[u8]) -> Res {
        let (topology, bytes) = bytes
            .split_first_chunk::<32>()
            .ok_or(PhysicsError::InvalidParameter)?;
        check(topology == &self.topology)?;
        let mut bytes = bytes;
        let [present, lo, hi] = take_array::<3>(&mut bytes)?;
        let tick = (present != 0).then_some(u64::from(lo) | (u64::from(hi) << 32));
        check(tick_words(tick) == [present, lo, hi])?;
        for write in [false, true] {
            let mut cursor = bytes;
            if !write {
                self.seen_joint_indices.clear();
            }
            for slot in &self.state.slots {
                let slot_mode = slot.decode(&mut cursor, write)?;
                slot.decode_details(
                    &mut cursor,
                    slot_mode,
                    write,
                    self.is_f64,
                    &mut self.detached_scratch,
                    &mut self.seen_joint_indices,
                )?;
            }
            if !write {
                // Enforce uniqueness of all live joint slot indices across the entire pool.
                self.seen_joint_indices.sort_unstable();
                check(self.seen_joint_indices.windows(2).all(|w| w[0] < w[1]))?;
            }
            check(cursor.is_empty())?;
        }
        self.state.set_prepared_tick(tick);
        Ok(())
    }

    fn encode_deterministic(&self, hasher: &mut CanonicalHasher) {
        for &word in self.topology.as_chunks::<4>().0 {
            hasher.push_u32(u32::from_le_bytes(word));
        }
        for word in tick_words(self.state.prepared_tick()) {
            hasher.push_u32(word);
        }
        for slot in &self.state.slots {
            slot.lock().visit(|word| hasher.push_u32(word));
        }
    }

    fn on_shift_origin_3d(&mut self, delta: DVec3) -> Res {
        for slot in &self.state.slots {
            slot.lock()
                .control()
                .validate_shift_origin(delta, self.is_f64)?;
        }
        for slot in &self.state.slots {
            slot.lock().control().apply_shift_origin(delta, self.is_f64);
        }
        Ok(())
    }
}

#[cfg(feature = "articulation")]
pub(crate) struct ArticulatedControlState {
    busy: AtomicBool,
    bone_count: usize,
    hit_reaction: [AtomicU32; 4],
    control: ControlStorage,
}

#[cfg(feature = "articulation")]
pub(crate) struct ArticulatedGuard<'a>(&'a ArticulatedControlState);

#[cfg(feature = "articulation")]
impl Drop for ArticulatedGuard<'_> {
    fn drop(&mut self) {
        self.0.busy.store(false, Ordering::Release);
    }
}

#[cfg(feature = "articulation")]
impl ArticulatedControlState {
    pub(crate) fn new<P: WorldPos3>(
        initial_poses: &[BodyPose3d<P>],
        control: &PhysicsControlSettings3d,
    ) -> Res<Self> {
        let storage = ControlStorage::new(initial_poses)?;
        storage.set_settings(control)?;
        Ok(Self {
            busy: AtomicBool::new(false),
            bone_count: initial_poses.len(),
            hit_reaction: [
                AtomicU32::new(HIT_INACTIVE_BONE),
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
            ],
            control: storage,
        })
    }

    pub(crate) fn lock(&self) -> ArticulatedGuard<'_> {
        while self
            .busy
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            spin_loop();
        }
        ArticulatedGuard(self)
    }
}

#[cfg(feature = "articulation")]
impl ArticulatedGuard<'_> {
    pub(crate) fn control(&self) -> &ControlStorage {
        &self.0.control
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

    fn visit(&self, mut write: impl FnMut(u32)) {
        for word in &self.0.hit_reaction {
            write(word.load(Ordering::Relaxed));
        }
        if self.0.control.has_control_payload() {
            write(1);
            self.0.control.visit(write);
        } else {
            write(0);
        }
    }
}

#[cfg(feature = "articulation")]
pub(crate) struct ArticulatedExtension {
    pub(crate) id: u32,
    pub(crate) topology: [u8; 32],
    pub(crate) state: Arc<ArticulatedControlState>,
    pub(crate) is_f64: bool,
}

#[cfg(feature = "articulation")]
impl WorldExtension for ArticulatedExtension {
    fn extension_id(&self) -> u32 {
        self.id
    }

    fn schema_version(&self) -> u32 {
        1
    }

    fn capture_tier1(&self, out: &mut Vec<u8>) {
        let guard = self.state.lock();
        out.extend_from_slice(&self.topology);
        guard.visit(|word| out.extend_from_slice(&word.to_le_bytes()));
    }

    fn restore_tier1(&mut self, bytes: &[u8]) -> Res {
        let (topology, cursor) = bytes
            .split_first_chunk::<32>()
            .ok_or(PhysicsError::InvalidParameter)?;
        check(topology == &self.topology)?;
        for write in [false, true] {
            let mut c = cursor;
            let hit_words = take_words(&mut c)?;
            let hit = decode_hit_reaction(hit_words, self.state.bone_count)?;
            let control_mode = take_u32(&mut c)?;
            check(control_mode <= 1)?;
            let guard = write.then(|| self.state.lock());
            if let Some(guard) = &guard {
                guard.set_hit_reaction(hit);
            }
            if control_mode == 1 {
                self.state
                    .control
                    .decode(&mut c, write, true, self.is_f64)?;
            } else if let Some(guard) = &guard {
                guard.control().reset_to_default();
            }
            check(c.is_empty())?;
        }
        Ok(())
    }

    fn encode_deterministic(&self, hasher: &mut CanonicalHasher) {
        let guard = self.state.lock();
        for &word in self.topology.as_chunks::<4>().0 {
            hasher.push_u32(u32::from_le_bytes(word));
        }
        guard.visit(|word| hasher.push_u32(word));
    }

    fn on_shift_origin_3d(&mut self, delta: DVec3) -> Res {
        let guard = self.state.lock();
        guard.control().validate_shift_origin(delta, self.is_f64)?;
        guard.control().apply_shift_origin(delta, self.is_f64);
        Ok(())
    }
}

#[cfg(test)]
mod tier1_validation_tests {
    use super::*;

    fn make_ext(slots_n: usize) -> PoolExtension {
        let bone_count = 2;
        let targets = [Target::default(); 2];
        let poses = [BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY); 2];
        let mut slots = Vec::with_capacity(slots_n);
        for s in 0..slots_n {
            let jid = JointId::from_raw(s as u32, 1);
            slots.push(Arc::new(SlotState::new(&targets, &[jid], &poses).unwrap()));
        }
        let state = Arc::new(PoolState::new(slots.into_boxed_slice()));
        PoolExtension::new(0x1234, [7u8; 32], state, false, bone_count, 1)
    }

    fn write_u32(out: &mut Vec<u8>, v: u32) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    fn push_slot_v1(
        out: &mut Vec<u8>,
        slot_mode: RagdollMode,
        bone_modes: [RagdollMode; 2],
        detached: [u32; 2],
        live_joint: JointId,
    ) {
        for w in slot_mode.words() {
            write_u32(out, w);
        }
        for _ in 0..2 {
            for w in target_words(Target::default()) {
                write_u32(out, w);
            }
        }
        for bm in bone_modes {
            for w in bm.words() {
                write_u32(out, w);
            }
        }
        for d in detached {
            write_u32(out, d);
        }
        write_u32(out, live_joint.index);
        write_u32(out, live_joint.generation);
        for w in encode_hit_reaction(HitReactionBlend3d::default()) {
            write_u32(out, w);
        }
        write_u32(out, 0); // control_mode = 0
    }

    fn build_v1_payload(
        ext: &PoolExtension,
        slot_mode: RagdollMode,
        bone_modes: [RagdollMode; 2],
        detached: [u32; 2],
        live_joint: JointId,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&ext.topology);
        for w in tick_words(None) {
            write_u32(&mut out, w);
        }
        push_slot_v1(&mut out, slot_mode, bone_modes, detached, live_joint);
        out
    }

    #[test]
    fn restore_tier1_flat_v1_enforces_parked_parity_detachment_control_and_joint_uniqueness() {
        let mut ext = make_ext(1);
        let init_j = JointId::from_raw(0, 1);

        // 1. Flat v1 default parked payload round-trips identically with capture_tier1.
        let all_default = build_v1_payload(
            &ext,
            RagdollMode::Parked,
            [RagdollMode::Parked, RagdollMode::Parked],
            [0, 0],
            init_j,
        );
        let mut captured = Vec::new();
        ext.capture_tier1(&mut captured);
        assert_eq!(captured, all_default);
        ext.restore_tier1(&all_default).unwrap();

        // 2. Truncated payload (missing per-bone/joint/control flat tail) must be rejected.
        assert_eq!(
            ext.restore_tier1(&all_default[..all_default.len() - 4]),
            Err(PhysicsError::InvalidParameter)
        );

        // 3. Parked slot with a non-Parked bone mode must be rejected.
        let parked_mismatch = build_v1_payload(
            &ext,
            RagdollMode::Parked,
            [RagdollMode::Parked, RagdollMode::Dynamic],
            [0, 0],
            init_j,
        );
        assert_eq!(
            ext.restore_tier1(&parked_mismatch),
            Err(PhysicsError::InvalidParameter)
        );

        // 4. Live slot with a Parked bone mode must be rejected.
        let live_with_parked_bone = build_v1_payload(
            &ext,
            RagdollMode::Dynamic,
            [RagdollMode::Dynamic, RagdollMode::Parked],
            [0, 0],
            init_j,
        );
        assert_eq!(
            ext.restore_tier1(&live_with_parked_bone),
            Err(PhysicsError::InvalidParameter)
        );

        // 5. detached[1] == true while live_joints[0].is_some() must be rejected.
        let detached_with_live_joint = build_v1_payload(
            &ext,
            RagdollMode::Dynamic,
            [RagdollMode::Dynamic, RagdollMode::Dynamic],
            [0, 1],
            init_j,
        );
        assert_eq!(
            ext.restore_tier1(&detached_with_live_joint),
            Err(PhysicsError::InvalidParameter)
        );

        // 6. Even (dead) live joint generation must be rejected.
        let even_gen = build_v1_payload(
            &ext,
            RagdollMode::Dynamic,
            [RagdollMode::Dynamic, RagdollMode::Dynamic],
            [0, 0],
            JointId::from_raw(0, 2),
        );
        assert_eq!(
            ext.restore_tier1(&even_gen),
            Err(PhysicsError::InvalidParameter)
        );

        // 7. Non-canonical null (non-zero index, generation 0) must be rejected.
        let non_canonical_null = build_v1_payload(
            &ext,
            RagdollMode::Dynamic,
            [RagdollMode::Dynamic, RagdollMode::Dynamic],
            [0, 1],
            JointId::from_raw(5, 0),
        );
        assert_eq!(
            ext.restore_tier1(&non_canonical_null),
            Err(PhysicsError::InvalidParameter)
        );

        // 8. Valid detached payload succeeds and round-trips identically.
        let valid_detached = build_v1_payload(
            &ext,
            RagdollMode::Dynamic,
            [RagdollMode::Dynamic, RagdollMode::Dynamic],
            [0, 1],
            JointId::NULL,
        );
        ext.restore_tier1(&valid_detached).unwrap();
        captured.clear();
        ext.capture_tier1(&mut captured);
        assert_eq!(captured, valid_detached);

        // 9. Non-canonical control_mode == 1 with all-default control payload must be rejected.
        let mut bad_ctrl = all_default.clone();
        let ctrl_off = bad_ctrl.len() - 4;
        bad_ctrl[ctrl_off..].copy_from_slice(&1u32.to_le_bytes());
        // enabled=0, gravity_compensation=0, wc_count=0, has_bc=0, explicit=0, 2 default world_targets
        for _ in 0..5 {
            write_u32(&mut bad_ctrl, 0);
        }
        for _ in 0..2 {
            for w in encode_world_target(
                BodyPose3d::new(DVec3::ZERO, Quat::IDENTITY),
                Vec3::ZERO,
                Vec3::ZERO,
            ) {
                write_u32(&mut bad_ctrl, w);
            }
        }
        assert_eq!(
            ext.restore_tier1(&bad_ctrl),
            Err(PhysicsError::InvalidParameter)
        );

        // 10. Duplicate live joint index across two slots must be rejected.
        let mut ext2 = make_ext(2);
        let mut dup = Vec::new();
        dup.extend_from_slice(&ext2.topology);
        for w in tick_words(None) {
            write_u32(&mut dup, w);
        }
        for _ in 0..2 {
            // Both slots claim joint index 0!
            push_slot_v1(
                &mut dup,
                RagdollMode::Dynamic,
                [RagdollMode::Dynamic, RagdollMode::Dynamic],
                [0, 0],
                JointId::from_raw(0, 1),
            );
        }
        assert_eq!(
            ext2.restore_tier1(&dup),
            Err(PhysicsError::InvalidParameter)
        );
    }
}
