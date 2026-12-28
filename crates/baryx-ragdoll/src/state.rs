use alloc::{boxed::Box, vec, vec::Vec};
use baryx_3d::{BodyPose3d, DVec3, JointId, PhysicsError, Quat, Vec3, WorldPos3};
use baryx_foundation::hash::CanonicalHasher;
use baryx_foundation::math::flush_subnormal_f32;

use crate::{
    BoneControl3d, HitReactionBlend3d, PhysicsControlSettings3d, RagdollBoneDesc3d, RagdollDrive3d,
    WorldSpaceControl3d,
    drive::Target,
    math::{Res, check, finite, rotation, validate_position},
};

const HIT_INACTIVE_BONE: u32 = u32::MAX;
const WORLD_CONTROL_WORDS: usize = 12;
const BONE_CONTROL_WORDS: usize = 4;
const WORLD_TARGET_WORDS: usize = 16;

fn max_world_controls(bone_count: usize) -> usize {
    bone_count.saturating_mul(2).max(16)
}

fn canonical_f64(x: f64) -> f64 {
    if x == 0.0 || x.is_subnormal() { 0.0 } else { x }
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
        check(v.to_bits() == canonical_f64(v).to_bits())?;
        if !is_f64 {
            let f = v as f32;
            finite(f.is_finite())?;
            check(f64::from(flush_subnormal_f32(f)).to_bits() == v.to_bits())?;
        }
    }
    let q = decode_rotation([words[6], words[7], words[8], words[9]])?;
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
    let pose = BodyPose3d::new(DVec3::new(px, py, pz), q);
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

type WorldTarget = (BodyPose3d<DVec3>, Vec3, Vec3);

pub(crate) struct ControlStorage {
    settings: PhysicsControlSettings3d,
    explicit: bool,
    targets: Box<[WorldTarget]>,
    initial: Box<[WorldTarget]>,
}

impl ControlStorage {
    pub(crate) fn new<P: WorldPos3>(initial_poses: &[BodyPose3d<P>]) -> Res<Self> {
        let n = initial_poses.len();
        let initial: Box<[_]> = initial_poses
            .iter()
            .copied()
            .map(Self::pose_target)
            .collect::<Res<_>>()?;
        Ok(Self {
            settings: PhysicsControlSettings3d {
                world_controls: Vec::with_capacity(max_world_controls(n)),
                bone_controls: Vec::with_capacity(n),
                ..Default::default()
            },
            explicit: false,
            targets: initial.clone(),
            initial,
        })
    }

    fn pose_target<P: WorldPos3>(pose: BodyPose3d<P>) -> Res<WorldTarget> {
        let p = canonical_world_pos(pose.p)?;
        let q = rotation(pose.q)?;
        Ok((BodyPose3d::new(p, q), Vec3::ZERO, Vec3::ZERO))
    }

    pub(crate) fn hash_initial_targets(&self, hash: &mut CanonicalHasher) {
        for &(pose, linear, angular) in &self.initial {
            for word in encode_world_target(pose, linear, angular) {
                hash.push_u32(word);
            }
        }
    }

    fn has_control_payload(&self) -> bool {
        self.explicit
            || self.settings.enabled
            || self.settings.gravity_compensation != 0.
            || !self.settings.world_controls.is_empty()
            || !self.settings.bone_controls.is_empty()
    }
    pub(crate) fn control_enabled(&self) -> bool {
        self.settings.enabled
    }
    pub(crate) fn gravity_compensation(&self) -> f32 {
        self.settings.gravity_compensation
    }
    pub(crate) fn world_control_count(&self) -> usize {
        self.settings.world_controls.len()
    }
    pub(crate) fn world_control(&self, i: usize) -> WorldSpaceControl3d {
        self.settings.world_controls[i]
    }
    pub(crate) fn bone_control(&self, i: usize) -> BoneControl3d {
        self.settings.bone_control(i)
    }
    pub(crate) fn to_settings(&self) -> PhysicsControlSettings3d {
        self.settings.clone()
    }
    pub(crate) fn set_settings(&mut self, settings: &PhysicsControlSettings3d) -> Res {
        if settings.world_controls.len() > max_world_controls(self.targets.len()) {
            return Err(PhysicsError::CapacityExceeded);
        }
        self.settings.enabled = settings.enabled;
        self.settings.gravity_compensation = settings.gravity_compensation;
        self.settings
            .world_controls
            .clone_from(&settings.world_controls);
        self.settings
            .bone_controls
            .clone_from(&settings.bone_controls);
        Ok(())
    }
    pub(crate) fn world_target(&self, bone: usize) -> WorldTarget {
        self.targets[bone]
    }
    pub(crate) fn set_world_target<P: WorldPos3>(
        &mut self,
        bone: usize,
        pose: BodyPose3d<P>,
        lin: Vec3,
        ang: Vec3,
        explicit: bool,
    ) -> Res {
        check(bone < self.targets.len())?;
        let (pose, _, _) = Self::pose_target(pose)?;
        finite(lin.is_finite() && ang.is_finite())?;
        self.targets[bone] = (pose, lin.flush_subnormal(), ang.flush_subnormal());
        self.explicit |= explicit;
        Ok(())
    }
    pub(crate) fn set_world_targets_from_poses<P: WorldPos3>(
        &mut self,
        poses: &[BodyPose3d<P>],
        explicit: bool,
    ) -> Res {
        check(poses.len() == self.targets.len())?;
        for &pose in poses {
            Self::pose_target(pose)?;
        }
        for (target, &pose) in self.targets.iter_mut().zip(poses) {
            *target = Self::pose_target(pose)?;
        }
        self.explicit = explicit || self.targets != self.initial;
        Ok(())
    }
    fn reset_to_default(&mut self) {
        self.settings.enabled = false;
        self.settings.gravity_compensation = 0.;
        self.settings.world_controls.clear();
        self.settings.bone_controls.clear();
        self.explicit = false;
        self.targets.copy_from_slice(&self.initial);
    }
    fn validate_shift_origin(&self, delta: DVec3, is_f64: bool) -> Res {
        finite(delta.is_finite())?;
        for (pose, _, _) in &self.targets {
            let shifted = pose.p - delta;
            finite(shifted.is_finite() && (is_f64 || shifted.sub_to_f32(DVec3::ZERO).is_finite()))?;
        }
        Ok(())
    }
    fn apply_shift_origin(&mut self, delta: DVec3, is_f64: bool) {
        for (pose, _, _) in &mut self.targets {
            let shifted = pose.p - delta;
            let canonical = |x: f64| {
                if is_f64 {
                    canonical_f64(x)
                } else {
                    f64::from(flush_subnormal_f32(x as f32))
                }
            };
            pose.p = DVec3::new(
                canonical(shifted.x),
                canonical(shifted.y),
                canonical(shifted.z),
            );
        }
        self.explicit |= delta != DVec3::ZERO;
    }
    fn visit(&self, mut write: impl FnMut(u32)) {
        write(u32::from(self.settings.enabled));
        write(self.settings.gravity_compensation.to_bits());
        write(self.world_control_count() as u32);
        for &ctrl in &self.settings.world_controls {
            encode_world_control(ctrl).into_iter().for_each(&mut write);
        }
        write(u32::from(!self.settings.bone_controls.is_empty()));
        for &ctrl in &self.settings.bone_controls {
            encode_bone_control(ctrl).into_iter().for_each(&mut write);
        }
        write(u32::from(self.explicit));
        for &(pose, lin, ang) in &self.targets {
            encode_world_target(pose, lin, ang)
                .into_iter()
                .for_each(&mut write);
        }
    }
    // The validation pass has no destination. The commit pass parses the same
    // immutable bytes, with capacities fixed by the asset at construction.
    fn decode(
        bytes: &mut &[u8],
        n: usize,
        is_f64: bool,
        required: bool,
        mut dst: Option<&mut Self>,
    ) -> Res {
        if let Some(s) = dst.as_deref_mut() {
            s.reset_to_default();
        }
        let enabled = take_u32(bytes)?;
        check(enabled <= 1)?;
        let gc_word = take_u32(bytes)?;
        let gc = f32::from_bits(gc_word);
        finite(gc.is_finite())?;
        check((0.0..=1.0).contains(&gc) && flush_subnormal_f32(gc).to_bits() == gc_word)?;
        let count = take_u32(bytes)? as usize;
        check(count <= max_world_controls(n))?;
        for _ in 0..count {
            let ctrl = decode_world_control(take_array(bytes)?, n)?;
            if let Some(s) = dst.as_deref_mut() {
                s.settings.world_controls.push(ctrl);
            }
        }
        let has_bc = take_u32(bytes)?;
        check(has_bc <= 1)?;
        if has_bc != 0 {
            for _ in 0..n {
                let ctrl = decode_bone_control(take_array(bytes)?)?;
                if let Some(s) = dst.as_deref_mut() {
                    s.settings.bone_controls.push(ctrl);
                }
            }
        }
        let explicit = take_u32(bytes)?;
        check(
            explicit <= 1
                && (required
                    || enabled != 0
                    || gc_word != 0
                    || count != 0
                    || has_bc != 0
                    || explicit != 0),
        )?;
        for i in 0..n {
            let target = decode_world_target(take_array(bytes)?, is_f64)?;
            if let Some(s) = dst.as_deref_mut() {
                s.targets[i] = target;
            }
        }
        if let Some(s) = dst {
            s.settings.enabled = enabled != 0;
            s.settings.gravity_compensation = gc;
            s.explicit = explicit != 0;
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
    motors_dirty: bool,
    mode: RagdollMode,
    targets: Box<[Target]>,
    bone_modes: Box<[RagdollMode]>,
    sweep_tick: Option<u64>,
    sweep_velocities: Box<[(Vec3, Vec3)]>,
    detached: Box<[bool]>,
    live_joints: Box<[Option<JointId>]>,
    hit_reaction: HitReactionBlend3d,
    pub(crate) control: ControlStorage,
}
impl SlotState {
    pub(crate) fn new<P: WorldPos3>(
        targets: &[Target],
        joints: &[JointId],
        initial_world_poses: &[BodyPose3d<P>],
    ) -> Res<Self> {
        let n = targets.len();
        Ok(Self {
            motors_dirty: true,
            mode: RagdollMode::Parked,
            targets: targets.into(),
            bone_modes: vec![RagdollMode::Parked; n].into_boxed_slice(),
            sweep_tick: None,
            sweep_velocities: vec![(Vec3::ZERO, Vec3::ZERO); n].into_boxed_slice(),
            detached: vec![false; n].into_boxed_slice(),
            live_joints: joints.iter().copied().map(Some).collect(),
            hit_reaction: HitReactionBlend3d::default(),
            control: ControlStorage::new(initial_world_poses)?,
        })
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
                if self.is_detached(cur) {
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

    fn decode(
        bytes: &mut &[u8],
        bones: usize,
        joints: usize,
        is_f64: bool,
        mut dst: Option<&mut Self>,
        mut check_joint: impl FnMut(usize, JointId) -> Res,
    ) -> Res {
        let mode_words = take_words(bytes)?;
        let mode = RagdollMode::from_words(mode_words);
        check(mode.validated()?.words() == mode_words)?;
        if let Some(s) = dst.as_deref_mut() {
            s.mode = mode;
            s.motors_dirty = true;
        }
        for i in 0..bones {
            let orientation = decode_rotation(take_words(bytes)?)?;
            let velocity = take_words(bytes)?;
            let v = to_vec(velocity);
            finite(v.is_finite())?;
            check([v.x, v.y, v.z, 0.].map(|x| flush_subnormal_f32(x).to_bits()) == velocity)?;
            if let Some(s) = dst.as_deref_mut() {
                s.targets[i] = Target {
                    orientation,
                    velocity: v,
                };
            }
        }
        let mut kinematic = false;
        for i in 0..bones {
            let words = take_words(bytes)?;
            let m = RagdollMode::from_words(words);
            check(
                m.validated()?.words() == words
                    && (m == RagdollMode::Parked) == (mode == RagdollMode::Parked),
            )?;
            kinematic |= m == RagdollMode::Kinematic;
            if let Some(s) = dst.as_deref_mut() {
                s.bone_modes[i] = m;
            }
        }
        // Read the same flag slice again in joint order without a temporary vector.
        let mut flags = *bytes;
        for i in 0..bones {
            let flag = take_u32(bytes)?;
            check(flag <= 1 && (i != 0 || flag == 0))?;
            if let Some(s) = dst.as_deref_mut() {
                s.detached[i] = flag != 0;
            }
        }
        take_u32(&mut flags)?;
        for j in 0..joints {
            let index = take_u32(bytes)?;
            let generation = take_u32(bytes)?;
            let id = JointId::from_raw(index, generation);
            if id.is_null() {
                check(index == 0)?;
            } else {
                check(generation & 1 == 1 && (index as usize) < baryx_core::MAX_DENSE_SLOTS)?;
            }
            check_joint(j, id)?;
            if j + 1 < bones {
                check((take_u32(&mut flags)? != 0) == id.is_null())?;
            }
            if let Some(s) = dst.as_deref_mut() {
                s.live_joints[j] = (!id.is_null()).then_some(id);
            }
        }
        let hit = decode_hit_reaction(take_words(bytes)?, bones)?;
        check(mode != RagdollMode::Parked || !hit.is_active())?;
        let payload = take_u32(bytes)?;
        check(payload <= 3)?;
        let mut sweep = None;
        if payload & 2 != 0 {
            check(kinematic)?;
            let [lo, hi] = take_array::<2>(bytes)?;
            sweep = Some(u64::from(lo) | (u64::from(hi) << 32));
            for i in 0..bones {
                let [x, y, z, a, b, c] = take_array::<6>(bytes)?.map(f32::from_bits);
                let pair = (Vec3::new(x, y, z), Vec3::new(a, b, c));
                finite(pair.0.is_finite() && pair.1.is_finite())?;
                check(
                    [x, y, z, a, b, c]
                        .into_iter()
                        .all(|v| v.to_bits() == flush_subnormal_f32(v).to_bits()),
                )?;
                if let Some(s) = dst.as_deref_mut() {
                    s.sweep_velocities[i] = pair;
                }
            }
        }
        if let Some(s) = dst.as_deref_mut() {
            s.sweep_tick = sweep;
            s.hit_reaction = hit;
        }
        if payload & 1 == 0 {
            if let Some(s) = dst {
                s.control.reset_to_default();
            }
            return Ok(());
        }
        ControlStorage::decode(bytes, bones, is_f64, false, dst.map(|s| &mut s.control))
    }
    pub(crate) fn mode(&self) -> RagdollMode {
        self.mode
    }
    pub(crate) fn bone_mode(&self, bone: usize) -> RagdollMode {
        self.bone_modes[bone]
    }
    pub(crate) fn motors_dirty(&self) -> bool {
        self.motors_dirty
    }
    pub(crate) fn set_motors_dirty(&mut self, dirty: bool) {
        self.motors_dirty = dirty;
    }
    pub(crate) fn set_bone_mode(&mut self, bone: usize, mode: RagdollMode) {
        self.bone_modes[bone] = mode;
        self.motors_dirty = true;
    }
    pub(crate) fn is_partial(&self) -> bool {
        self.bone_modes.iter().any(|&m| m != self.mode)
    }
    pub(crate) fn has_any_kinematic(&self) -> bool {
        self.bone_modes.contains(&RagdollMode::Kinematic)
    }
    pub(crate) fn has_any_active_drive(&self) -> bool {
        self.bone_modes.iter().any(|m| m.drive().is_some())
    }
    pub(crate) fn target(&self, bone: usize) -> Target {
        self.targets[bone]
    }
    pub(crate) fn sweep_tick(&self) -> Option<u64> {
        self.sweep_tick
    }
    pub(crate) fn set_sweep_tick(&mut self, tick: Option<u64>) {
        self.sweep_tick = tick;
    }
    pub(crate) fn set_sweep(&mut self, i: usize, pair: (Vec3, Vec3)) {
        self.sweep_velocities[i] = pair;
    }
    pub(crate) fn sweep(&self, i: usize, tick: u64) -> Option<(Vec3, Vec3)> {
        (tick.wrapping_sub(self.sweep_tick?) <= 1).then_some(self.sweep_velocities[i])
    }
    pub(crate) fn set_mode(&mut self, mode: RagdollMode) {
        self.mode = mode;
        self.bone_modes.fill(mode);
        self.motors_dirty = true;
    }
    pub(crate) fn set_targets(&mut self, targets: &[Target]) {
        self.targets.copy_from_slice(targets);
        self.motors_dirty = true;
    }
    pub(crate) fn is_detached(&self, bone: usize) -> bool {
        self.detached[bone]
    }
    pub(crate) fn any_detached(&self) -> bool {
        self.detached.contains(&true)
    }
    pub(crate) fn set_detached(&mut self, bone: usize, detached: bool) {
        self.detached[bone] = detached;
        self.motors_dirty = true;
    }
    pub(crate) fn live_joint(&self, j: usize) -> Option<JointId> {
        self.live_joints[j]
    }
    pub(crate) fn set_live_joint(&mut self, j: usize, id: Option<JointId>) {
        self.live_joints[j] = id;
        self.motors_dirty = true;
    }
    pub(crate) fn hit_reaction(&self) -> HitReactionBlend3d {
        self.hit_reaction
    }
    pub(crate) fn set_hit_reaction(&mut self, hit: HitReactionBlend3d) {
        self.hit_reaction = hit;
        self.motors_dirty = true;
    }
    pub(crate) fn control(&self) -> &ControlStorage {
        &self.control
    }
    fn visit(&self, mut write: impl FnMut(u32)) {
        self.mode.words().into_iter().for_each(&mut write);
        for &target in &self.targets {
            target_words(target).into_iter().for_each(&mut write);
        }
        for &mode in &self.bone_modes {
            mode.words().into_iter().for_each(&mut write);
        }
        for &flag in &self.detached {
            write(u32::from(flag));
        }
        for &joint in &self.live_joints {
            let id = joint.unwrap_or(JointId::NULL);
            write(id.index);
            write(id.generation);
        }
        encode_hit_reaction(self.hit_reaction)
            .into_iter()
            .for_each(&mut write);
        let payload = self.control.has_control_payload();
        write(u32::from(payload) | (u32::from(self.sweep_tick.is_some()) << 1));
        if let Some(tick) = self.sweep_tick {
            write(tick as u32);
            write((tick >> 32) as u32);
            for &(v, w) in &self.sweep_velocities {
                for x in [v.x, v.y, v.z, w.x, w.y, w.z] {
                    write(flush_subnormal_f32(x).to_bits());
                }
            }
        }
        if payload {
            self.control.visit(write);
        }
    }
}

fn encode_hit_reaction(hit: HitReactionBlend3d) -> [u32; 4] {
    if !hit.is_active() || flush_subnormal_f32(hit.remaining_seconds) == 0. {
        [HIT_INACTIVE_BONE, 0, 0, 0]
    } else {
        [
            hit.bone_index as u32,
            flush_subnormal_f32(hit.relax_strength).to_bits(),
            flush_subnormal_f32(hit.recovery_seconds).to_bits(),
            flush_subnormal_f32(hit.remaining_seconds).to_bits(),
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
    let q = q.canonical_hemisphere();
    [q.x, q.y, q.z, q.w, v.x, v.y, v.z, 0.].map(|x| flush_subnormal_f32(x).to_bits())
}

fn decode_rotation(words: [u32; 4]) -> Res<Quat> {
    let [x, y, z, w] = words.map(f32::from_bits);
    let q = Quat::from_xyzw(x, y, z, w);
    let norm = q.dot(q);
    finite(q.is_finite() && norm.is_finite())?;
    check((norm - 1.).abs() <= 1e-5 && q == q.canonical_hemisphere())?;
    check([x, y, z, w].map(|v| flush_subnormal_f32(v).to_bits()) == words)?;
    Ok(q)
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

fn tick_words(tick: Option<u64>) -> [u32; 3] {
    let raw = tick.unwrap_or_default();
    [u32::from(tick.is_some()), raw as u32, (raw >> 32) as u32]
}

fn read_tick(bytes: &mut &[u8]) -> Res<Option<u64>> {
    let [present, lo, hi] = take_array::<3>(bytes)?;
    let tick = (present != 0).then_some(u64::from(lo) | (u64::from(hi) << 32));
    check(tick_words(tick) == [present, lo, hi])?;
    Ok(tick)
}

pub(crate) struct PoolState<T> {
    pub(crate) slots: Vec<T>,
    pub(crate) tick: Option<u64>,
    pub(crate) topology: [u8; 32],
    pub(crate) is_f64: bool,
}
impl<T: AsRef<SlotState> + AsMut<SlotState>> PoolState<T> {
    // The static topology fixes the ordered bone endpoints for each slot and
    // brace. Bind the live handle sequence (including holes) to those endpoints.
    // Rollback may cross any number of detach/reattach cycles, so a comparison
    // against the current generation alone would reject legitimate snapshots.
    fn binding_hasher(&self) -> CanonicalHasher {
        let mut hash = CanonicalHasher::new("baryx.ragdoll.joint-bindings.v1");
        for &word in self.topology.as_chunks::<4>().0 {
            hash.push_u32(u32::from_le_bytes(word));
        }
        hash
    }

    fn binding_digest(&self) -> [u8; 32] {
        let mut hash = self.binding_hasher();
        for slot in &self.slots {
            for id in &slot.as_ref().live_joints {
                hash.push_u64(id.unwrap_or(JointId::NULL).raw());
            }
        }
        hash.finalize()
    }

    pub(crate) fn capture_tier1(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.binding_digest());
        for word in tick_words(self.tick) {
            out.extend_from_slice(&word.to_le_bytes());
        }
        for slot in &self.slots {
            slot.as_ref()
                .visit(|word| out.extend_from_slice(&word.to_le_bytes()));
        }
    }

    // A bounded bitmap covers ordinary dense handles in one pass. For sparse
    // handles resume at the first uncovered index without allocating scratch.
    pub(crate) fn validate(
        &self,
        bytes: &[u8],
        check_owner: impl Fn(&T, usize, JointId) -> Res,
    ) -> Res<Option<u64>> {
        let (expected_bindings, mut bytes) = bytes
            .split_first_chunk::<32>()
            .ok_or(PhysicsError::InvalidParameter)?;
        let mut bindings = self.binding_hasher();
        let tick = read_tick(&mut bytes)?;
        let mut base = 0;
        loop {
            let mut seen = [0u64; 256];
            let mut next = u32::MAX;
            let mut cursor = bytes;
            for instance in &self.slots {
                let slot = instance.as_ref();
                SlotState::decode(
                    &mut cursor,
                    slot.targets.len(),
                    slot.live_joints.len(),
                    self.is_f64,
                    None,
                    |j, id| {
                        if base == 0 {
                            // Alternate branches can allocate the same ID to different slots.
                            // Only the checkpoint's world can establish endpoint ownership.
                            if !id.is_null() {
                                check_owner(instance, j, id)?;
                            }
                            bindings.push_u64(id.raw());
                        }
                        if id.is_null() {
                            return Ok(());
                        }
                        let index = id.index;
                        if index >= base {
                            let offset = (index - base) as usize;
                            if let Some(word) = seen.get_mut(offset / 64) {
                                let mask = 1 << (offset % 64);
                                check(*word & mask == 0)?;
                                *word |= mask;
                            } else {
                                next = next.min(index);
                            }
                        }
                        Ok(())
                    },
                )?;
            }
            check(cursor.is_empty())?;
            if next == u32::MAX {
                check(*expected_bindings == bindings.finalize())?;
                return Ok(tick);
            }
            base = next;
        }
    }
    pub(crate) fn restore_tier1(&mut self, bytes: &[u8]) -> Res {
        self.restore_tier1_with(bytes, |_, _, _| Ok(()))
    }

    pub(crate) fn restore_tier1_with(
        &mut self,
        bytes: &[u8],
        check_owner: impl Fn(&T, usize, JointId) -> Res,
    ) -> Res {
        let tick = self.validate(bytes, check_owner)?;
        let mut cursor = &bytes[44..];
        for slot in &mut self.slots {
            let slot = slot.as_mut();
            SlotState::decode(
                &mut cursor,
                slot.targets.len(),
                slot.live_joints.len(),
                self.is_f64,
                Some(slot),
                |_, _| Ok(()),
            )?;
        }
        self.tick = tick;
        Ok(())
    }
    pub(crate) fn encode_deterministic(&self, hasher: &mut CanonicalHasher) {
        for &word in self.binding_digest().as_chunks::<4>().0 {
            hasher.push_u32(u32::from_le_bytes(word));
        }
        for word in tick_words(self.tick) {
            hasher.push_u32(word);
        }
        for slot in &self.slots {
            slot.as_ref().visit(|word| hasher.push_u32(word));
        }
    }

    pub(crate) fn on_shift_origin_3d(&mut self, delta: DVec3) -> Res {
        for slot in &self.slots {
            slot.as_ref()
                .control()
                .validate_shift_origin(delta, self.is_f64)?;
        }
        for slot in &mut self.slots {
            slot.as_mut().control.apply_shift_origin(delta, self.is_f64);
        }
        Ok(())
    }
}

#[cfg(feature = "articulation")]
pub(crate) struct ArticulatedControlState {
    pub(crate) topology: [u8; 32],
    pub(crate) prepared_tick: Option<u64>,
    pub(crate) is_f64: bool,
    bone_count: usize,
    hit_reaction: HitReactionBlend3d,
    pub(crate) control: ControlStorage,
}
#[cfg(feature = "articulation")]
impl ArticulatedControlState {
    pub(crate) fn new<P: WorldPos3>(
        initial_poses: &[BodyPose3d<P>],
        control: &PhysicsControlSettings3d,
    ) -> Res<Self> {
        let mut storage = ControlStorage::new(initial_poses)?;
        storage.set_settings(control)?;
        Ok(Self {
            topology: [0; 32],
            prepared_tick: None,
            is_f64: core::mem::size_of::<P>() == core::mem::size_of::<DVec3>(),
            bone_count: initial_poses.len(),
            hit_reaction: HitReactionBlend3d::default(),
            control: storage,
        })
    }

    pub(crate) fn control(&self) -> &ControlStorage {
        &self.control
    }

    pub(crate) fn hit_reaction(&self) -> HitReactionBlend3d {
        self.hit_reaction
    }
    pub(crate) fn set_hit_reaction(&mut self, hit: HitReactionBlend3d) {
        self.hit_reaction = hit;
    }
    fn visit(&self, mut write: impl FnMut(u32)) {
        encode_hit_reaction(self.hit_reaction)
            .into_iter()
            .for_each(&mut write);
        self.control.visit(&mut write);
        if self.prepared_tick.is_some() {
            tick_words(self.prepared_tick).into_iter().for_each(write);
        }
    }
}

#[cfg(feature = "articulation")]
impl ArticulatedControlState {
    pub(crate) fn capture_tier1(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.topology);
        self.visit(|word| out.extend_from_slice(&word.to_le_bytes()));
    }

    pub(crate) fn validate(&self, bytes: &[u8]) -> Res {
        Self::decode(bytes, self.topology, self.bone_count, self.is_f64, None)
    }
    pub(crate) fn restore(&mut self, bytes: &[u8]) -> Res {
        self.validate(bytes)?;
        Self::decode(
            bytes,
            self.topology,
            self.bone_count,
            self.is_f64,
            Some(self),
        )
    }
    fn decode(
        bytes: &[u8],
        topology: [u8; 32],
        n: usize,
        is_f64: bool,
        mut dst: Option<&mut Self>,
    ) -> Res {
        let mut cursor = bytes
            .strip_prefix(&topology)
            .ok_or(PhysicsError::InvalidParameter)?;
        let hit = decode_hit_reaction(take_words(&mut cursor)?, n)?;
        if let Some(s) = dst.as_deref_mut() {
            s.hit_reaction = hit;
        }
        ControlStorage::decode(
            &mut cursor,
            n,
            is_f64,
            true,
            dst.as_deref_mut().map(|s| &mut s.control),
        )?;
        let prepared_tick = if cursor.is_empty() {
            None
        } else {
            let tick = read_tick(&mut cursor)?;
            check(tick.is_some() && cursor.is_empty())?;
            tick
        };
        if let Some(state) = dst {
            state.prepared_tick = prepared_tick;
        }
        Ok(())
    }

    pub(crate) fn encode_deterministic(&self, hasher: &mut CanonicalHasher) {
        for &word in self.topology.as_chunks::<4>().0 {
            hasher.push_u32(u32::from_le_bytes(word));
        }
        self.visit(|word| hasher.push_u32(word));
    }

    pub(crate) fn on_shift_origin_3d(&mut self, delta: DVec3) -> Res {
        self.control().validate_shift_origin(delta, self.is_f64)?;
        self.control.apply_shift_origin(delta, self.is_f64);
        Ok(())
    }
}

#[cfg(test)]
mod tier1_validation_tests {
    use super::*;

    impl AsRef<SlotState> for SlotState {
        fn as_ref(&self) -> &SlotState {
            self
        }
    }
    impl AsMut<SlotState> for SlotState {
        fn as_mut(&mut self) -> &mut SlotState {
            self
        }
    }
    fn make_ext(slots_n: usize) -> PoolState<SlotState> {
        let targets = [Target::default(); 2];
        let poses = [BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY); 2];
        let mut slots = Vec::with_capacity(slots_n);
        for s in 0..slots_n {
            let jid = JointId::from_raw(s as u32, 1);
            slots.push(SlotState::new(&targets, &[jid], &poses).unwrap());
        }
        PoolState {
            slots,
            tick: None,
            topology: [7u8; 32],
            is_f64: false,
        }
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
        ext: &PoolState<SlotState>,
        slot_mode: RagdollMode,
        bone_modes: [RagdollMode; 2],
        detached: [u32; 2],
        live_joint: JointId,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        let mut bindings = ext.binding_hasher();
        bindings.push_u64(live_joint.raw());
        out.extend_from_slice(&bindings.finalize());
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
        let mut bindings = ext2.binding_hasher();
        for _ in 0..2 {
            bindings.push_u64(init_j.raw());
        }
        dup.extend_from_slice(&bindings.finalize());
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
