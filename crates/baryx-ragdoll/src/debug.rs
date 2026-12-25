//! Zero-allocation debug draw helpers for impulse-pooled and Featherstone articulated ragdolls.

#[cfg(feature = "articulation")]
use crate::ArticulatedRagdoll3d;
use crate::{RagdollMode, RagdollPool3d};
use baryx_3d::{
    AngularLimitRange3d, DebugDraw3d, JointKind3d, Quat, Vec3, World3dCore, WorldPos3,
    normalize_angular_limits,
};
use baryx_foundation::math::{clamp_f32, max_f32, sin, sin_cos, sqrt_f32};
use core::f32::consts::{PI, TAU};

const BONE_DYNAMIC: u32 = 0x57c4ffff;
const BONE_ACTIVE: u32 = 0x45efb5ff;
const BONE_KINEMATIC: u32 = 0xc792eaff;
const AXIS_X: u32 = 0xff5555ff;
const AXIS_Y: u32 = 0x55ee77ff;
const AXIS_Z: u32 = 0x5599ffff;
const SWING_CONE: u32 = 0xffd166ff;
const DRIVE_TARGET: u32 = 0xff8a65ff;

fn draw_triad(p: Vec3, q: Quat, len: f32, sink: &mut dyn DebugDraw3d) {
    sink.line(p, p + q.rotate(Vec3::X * len), AXIS_X);
    sink.line(p, p + q.rotate(Vec3::Y * len), AXIS_Y);
    sink.line(p, p + q.rotate(Vec3::Z * len), AXIS_Z);
}

fn draw_swing_cone(
    apex: Vec3,
    pivot_q: Quat,
    normal_half: f32,
    plane_half: f32,
    length: f32,
    sink: &mut dyn DebugDraw3d,
) {
    if normal_half <= 1e-4 && plane_half <= 1e-4 {
        return;
    }
    let sn = sin(0.5 * clamp_f32(normal_half, 0.0, PI));
    let sp = sin(0.5 * clamp_f32(plane_half, 0.0, PI));
    let rim_point = |phi: f32| -> Vec3 {
        let (s, c) = sin_cos(phi);
        let sy = sp * c;
        let sz = sn * s;
        let sq = sy * sy + sz * sz;
        let sw = sqrt_f32(max_f32(0.0, 1.0 - sq));
        let q_swing = Quat::from_xyzw(0.0, sy, sz, sw).normalize();
        apex + pivot_q.rotate(q_swing.rotate(Vec3::X)) * length
    };
    let steps = 20usize;
    let mut prev = rim_point(0.0);
    for i in 1..=steps {
        let phi = i as f32 * (TAU / steps as f32);
        let next = rim_point(phi);
        sink.line(prev, next, SWING_CONE);
        prev = next;
    }
    for k in 0..4 {
        let phi = k as f32 * (TAU * 0.25);
        sink.line(apex, rim_point(phi), SWING_CONE);
    }
}

fn draw_hinge_arc(
    apex: Vec3,
    pivot_q: Quat,
    lo: f32,
    hi: f32,
    radius: f32,
    sink: &mut dyn DebugDraw3d,
) {
    let axis = pivot_q.rotate(Vec3::X);
    let ref_y = pivot_q.rotate(Vec3::Y);
    let lo_dir = Quat::from_axis_angle(axis, lo).rotate(ref_y);
    let hi_dir = Quat::from_axis_angle(axis, hi).rotate(ref_y);
    sink.line(apex, apex + lo_dir * radius, SWING_CONE);
    sink.line(apex, apex + hi_dir * radius, SWING_CONE);
    let span = if lo > hi { (hi - lo) + TAU } else { hi - lo };
    let steps = 12usize;
    let mut prev = apex + lo_dir * radius;
    for i in 1..=steps {
        let ang = lo + span * (i as f32 / steps as f32);
        let next = apex + Quat::from_axis_angle(axis, ang).rotate(ref_y) * radius;
        sink.line(prev, next, SWING_CONE);
        prev = next;
    }
}

impl<P: WorldPos3> RagdollPool3d<P> {
    /// Emit bone segments, pivot frames, swing-cone arcs, and active-drive target axes
    /// for all non-parked slots relative to the world origin without heap allocations.
    pub fn debug_draw(&self, world: &World3dCore<P>, sink: &mut dyn DebugDraw3d) {
        self.debug_draw_relative_to(world, P::default(), sink);
    }

    /// Emit bone segments, pivot frames, swing-cone arcs, and active-drive target axes
    /// for all non-parked slots relative to `origin` without heap allocations.
    pub fn debug_draw_relative_to(
        &self,
        world: &World3dCore<P>,
        origin: P,
        sink: &mut dyn DebugDraw3d,
    ) {
        let bones = self.asset().bones();
        for slot in 0..self.capacity() {
            let Some(inst) = self.instance(slot) else {
                continue;
            };
            let mode = inst.mode();
            if mode == RagdollMode::Parked {
                continue;
            }
            let bodies = inst.body_ids();
            for (i, bone) in bones.iter().enumerate() {
                let bone_mode = inst.bone_mode(i).unwrap_or(mode);
                let bone_color = match bone_mode {
                    RagdollMode::Dynamic => BONE_DYNAMIC,
                    RagdollMode::ActiveDrive { .. } => BONE_ACTIVE,
                    RagdollMode::Kinematic => BONE_KINEMATIC,
                    RagdollMode::Parked => continue,
                };
                let Some(pose) = world.body_transform(bodies[i]) else {
                    continue;
                };
                let p = pose.p.sub_to_f32(origin);
                sink.point(p, 3.5, bone_color);
                let Some(parent_idx) = bone.parent else {
                    draw_triad(p, pose.q, 0.14, sink);
                    continue;
                };
                if inst.is_limb_detached(i) == Some(true) {
                    continue;
                }
                let Some(parent_pose) = world.body_transform(bodies[parent_idx]) else {
                    continue;
                };
                let parent_p = parent_pose.p.sub_to_f32(origin);
                sink.line(parent_p, p, bone_color);

                if let Some(jd) = bone.joint {
                    let pivot_p = parent_p + parent_pose.q.rotate(jd.parent_frame.p);
                    let pivot_q = parent_pose.q * jd.parent_frame.q;
                    draw_triad(pivot_p, pivot_q, 0.1, sink);
                    let st = jd.limits.settings();
                    if st.normal_half_cone_angle > 1e-4 || st.plane_half_cone_angle > 1e-4 {
                        draw_swing_cone(
                            pivot_p,
                            pivot_q,
                            st.normal_half_cone_angle,
                            st.plane_half_cone_angle,
                            0.22,
                            sink,
                        );
                    } else if let AngularLimitRange3d::Limited(lo, hi) =
                        normalize_angular_limits(st.twist_min, st.twist_max)
                    {
                        draw_hinge_arc(pivot_p, pivot_q, lo, hi, 0.18, sink);
                    }

                    if let Some(jid) = inst.live_joint_id(i - 1)
                        && let Some(desc) = world.joint_desc(jid)
                        && let JointKind3d::SwingTwist(live_st) = desc.kind
                        && let Some(motor) = live_st.motor
                    {
                        let target_q = pivot_q * motor.target_orientation;
                        let target_axis = target_q.rotate(Vec3::X);
                        sink.line(pivot_p, pivot_p + target_axis * 0.25, DRIVE_TARGET);
                        sink.point(pivot_p + target_axis * 0.25, 3.5, DRIVE_TARGET);
                    }
                }
            }
        }
    }
}

#[cfg(feature = "articulation")]
impl ArticulatedRagdoll3d {
    /// Emit bone segments, pivot frames, swing-cone arcs, and active-drive target axes
    /// relative to the world origin without heap allocations.
    pub fn debug_draw<P: WorldPos3>(&self, world: &World3dCore<P>, sink: &mut dyn DebugDraw3d) {
        self.debug_draw_relative_to(world, P::default(), sink);
    }

    /// Emit bone segments, pivot frames, swing-cone arcs, and active-drive target axes
    /// relative to `origin` without heap allocations.
    pub fn debug_draw_relative_to<P: WorldPos3>(
        &self,
        world: &World3dCore<P>,
        origin: P,
        sink: &mut dyn DebugDraw3d,
    ) {
        let bones = self.asset().bones();
        let links = self.link_ids();
        let offsets = self.bone_in_link();
        let bone_rel = |idx: usize| -> Option<(Vec3, Quat)> {
            let link_pose = world.articulation_link_pose(links[idx]).ok()?;
            let off = offsets[idx];
            let p = link_pose.p.sub_to_f32(origin) + link_pose.q.rotate(off.p);
            let q = link_pose.q * off.q;
            Some((p, q))
        };
        for (i, bone) in bones.iter().enumerate() {
            let Some((p, q)) = bone_rel(i) else {
                continue;
            };
            sink.point(p, 3.5, BONE_ACTIVE);
            let Some(parent_idx) = bone.parent else {
                draw_triad(p, q, 0.14, sink);
                continue;
            };
            let Some((parent_p, parent_q)) = bone_rel(parent_idx) else {
                continue;
            };
            sink.line(parent_p, p, BONE_ACTIVE);

            if let Some(jd) = bone.joint {
                let pivot_p = parent_p + parent_q.rotate(jd.parent_frame.p);
                let pivot_q = parent_q * jd.parent_frame.q;
                draw_triad(pivot_p, pivot_q, 0.1, sink);
                let st = jd.limits.settings();
                if st.normal_half_cone_angle > 1e-4 || st.plane_half_cone_angle > 1e-4 {
                    draw_swing_cone(
                        pivot_p,
                        pivot_q,
                        st.normal_half_cone_angle,
                        st.plane_half_cone_angle,
                        0.22,
                        sink,
                    );
                } else if let AngularLimitRange3d::Limited(lo, hi) =
                    normalize_angular_limits(st.twist_min, st.twist_max)
                {
                    draw_hinge_arc(pivot_p, pivot_q, lo, hi, 0.18, sink);
                }

                if let Ok(Some(drive)) = world.articulation_joint_drive(links[i]) {
                    let target_q = if let Some(tq) = drive.target_orientation {
                        pivot_q * tq
                    } else {
                        pivot_q * Quat::from_axis_angle(Vec3::X, drive.target_pos.x)
                    };
                    let target_axis = target_q.rotate(Vec3::X);
                    sink.line(pivot_p, pivot_p + target_axis * 0.25, DRIVE_TARGET);
                    sink.point(pivot_p + target_axis * 0.25, 3.5, DRIVE_TARGET);
                }
            }
        }
    }
}
