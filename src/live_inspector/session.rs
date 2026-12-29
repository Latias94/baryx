//! Stateful `#![no_std]` Live Inspector binary session (`BARYXLI1` + `BARYXDLT`).
//!
//! Decodes keyframes and BLAKE3-authenticated incremental deltas in a single pass,
//! maintains authoritative `f64` world positions across camera origin shifts, and
//! relies on body-local `local_center`/`local_com` offsets so rotations never drift.

use super::*;
use alloc::vec::Vec;
use baryx_foundation::{
    binary::{
        BinaryLimits, BodyDeltaFlags, DeltaFrame2d, DeltaFrame3d, DeltaLimits, DeltaPosition2d,
        DeltaPosition3d, SleepTransition, WorldKind, decode_delta_2d_into, decode_delta_3d_into,
        delta::checked_quantize_dyadic_i64,
    },
    error::PhysicsError,
    math::{Rot2, atan2, sin_cos},
    quant::dequantize_dyadic_i64,
};

type Result<T> = core::result::Result<T, PhysicsError>;
const MALFORMED: PhysicsError = PhysicsError::BinaryMalformed;

/// Stateful, buffer-reusing binary `BARYXLI1` + `BARYXDLT` consumer.
///
/// Errors during [`Self::ingest_binary`] or [`Self::ingest_binary_with_limits`] leave the
/// previously committed frame untouched.
#[derive(Clone, Debug, Default)]
pub struct LiveInspectorSession {
    frame: LiveInspectorFrame,
    abs_positions: Vec<[f64; 3]>,
    has_keyframe: bool,
    incoming: LiveInspectorFrame,
    delta_2d: DeltaFrame2d,
    delta_3d: DeltaFrame3d,
    next_bodies: Vec<LiveInspectorBody>,
    next_abs: Vec<[f64; 3]>,
    order: Vec<usize>,
}

impl LiveInspectorSession {
    /// Create an empty session awaiting its first `BARYXLI1` keyframe.
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear session state while retaining allocated scratch capacity.
    pub fn reset(&mut self) {
        self.has_keyframe = false;
        self.frame.bodies.clear();
        self.frame.world_positions.clear();
        self.frame.shapes.clear();
        self.frame.contacts.clear();
        self.frame.chunks.clear();
        self.frame.lines.clear();
        self.frame.telemetry.extensions.clear();
        self.frame.telemetry.profile = None;
        self.abs_positions.clear();
    }

    /// Returns the latest committed frame, if a keyframe has been ingested.
    pub fn frame(&self) -> Option<&LiveInspectorFrame> {
        self.has_keyframe.then_some(&self.frame)
    }

    /// Decode and commit one `BARYXLI1` keyframe or incremental delta message using
    /// default defensive [`BinaryLimits`].
    pub fn ingest_binary(&mut self, bytes: &[u8]) -> Result<&LiveInspectorFrame> {
        self.ingest_binary_with_limits(bytes, BinaryLimits::default())
    }

    /// Decode and commit one `BARYXLI1` keyframe or incremental delta message under
    /// caller-supplied [`BinaryLimits`].
    ///
    /// On error, the previously committed frame remains intact.
    pub fn ingest_binary_with_limits(
        &mut self,
        bytes: &[u8],
        limits: BinaryLimits,
    ) -> Result<&LiveInspectorFrame> {
        let delta_slice = self
            .incoming
            .decode_binary_with_limits_for_session(bytes, limits)?;
        if let Some(packet) = delta_slice {
            self.apply_delta_packet(packet, limits)?;
        } else {
            self.commit_keyframe()?;
        }
        Ok(&self.frame)
    }

    fn commit_keyframe(&mut self) -> Result<()> {
        let n = self.incoming.bodies.len();
        let has_world_pos = !self.incoming.world_positions.is_empty();
        if has_world_pos && self.incoming.world_positions.len() != n {
            return Err(MALFORMED);
        }

        let sorted = self
            .incoming
            .bodies
            .windows(2)
            .all(|pair| pair[0].id < pair[1].id);
        self.next_abs.clear();
        self.next_abs
            .try_reserve(n)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        let origin = self.incoming.origin;
        let is_2d = self.incoming.dim == 2;

        if sorted {
            for (i, b) in self.incoming.bodies.iter().enumerate() {
                let abs = if has_world_pos {
                    let p = self.incoming.world_positions[i];
                    let clean = [p[0], p[1], if is_2d { 0.0 } else { p[2] }];
                    if is_2d {
                        self.incoming.world_positions[i] = clean;
                    }
                    clean
                } else {
                    [
                        origin[0] + f64::from(b.pos[0]),
                        origin[1] + f64::from(b.pos[1]),
                        if is_2d {
                            0.0
                        } else {
                            origin[2] + f64::from(b.pos[2])
                        },
                    ]
                };
                if !abs.iter().all(|v| v.is_finite()) {
                    return Err(MALFORMED);
                }
                self.next_abs.push(abs);
            }
        } else {
            self.order.clear();
            self.order
                .try_reserve(n)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            self.order.extend(0..n);
            self.order.sort_by_key(|&i| self.incoming.bodies[i].id);
            if self
                .order
                .windows(2)
                .any(|w| self.incoming.bodies[w[0]].id == self.incoming.bodies[w[1]].id)
            {
                return Err(MALFORMED);
            }
            self.next_bodies.clear();
            self.next_bodies
                .try_reserve(n)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            for &idx in &self.order {
                let b = self.incoming.bodies[idx];
                let abs = if has_world_pos {
                    let p = self.incoming.world_positions[idx];
                    [p[0], p[1], if is_2d { 0.0 } else { p[2] }]
                } else {
                    [
                        origin[0] + f64::from(b.pos[0]),
                        origin[1] + f64::from(b.pos[1]),
                        if is_2d {
                            0.0
                        } else {
                            origin[2] + f64::from(b.pos[2])
                        },
                    ]
                };
                if !abs.iter().all(|v| v.is_finite()) {
                    return Err(MALFORMED);
                }
                self.next_bodies.push(b);
                self.next_abs.push(abs);
            }
            core::mem::swap(&mut self.incoming.bodies, &mut self.next_bodies);
            if has_world_pos {
                self.incoming.world_positions.clear();
                self.incoming
                    .world_positions
                    .try_reserve(n)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                self.incoming
                    .world_positions
                    .extend_from_slice(&self.next_abs);
            }
        }

        core::mem::swap(&mut self.frame, &mut self.incoming);
        core::mem::swap(&mut self.abs_positions, &mut self.next_abs);
        self.has_keyframe = true;
        Ok(())
    }

    fn apply_delta_packet(&mut self, packet: &[u8], limits: BinaryLimits) -> Result<()> {
        if !self.has_keyframe {
            return Err(MALFORMED);
        }
        if self.incoming.dim != self.frame.dim || self.incoming.is_f64 != self.frame.is_f64 {
            return Err(MALFORMED);
        }
        let expected_kind = match (self.frame.dim, self.frame.is_f64) {
            (2, false) => WorldKind::World2d,
            (2, true) => WorldKind::World2dF64,
            (3, false) => WorldKind::World3d,
            (3, true) => WorldKind::World3dF64,
            _ => return Err(MALFORMED),
        };
        let delta_limits = DeltaLimits {
            max_bodies: limits.max_bodies,
            max_removed: limits.max_bodies,
            max_total_bytes: limits.max_total_bytes,
        };

        if self.frame.dim == 2 {
            decode_delta_2d_into(packet, delta_limits, &mut self.delta_2d)?;
            if self.delta_2d.world_kind != expected_kind
                || self.delta_2d.base_tick != self.frame.tick
                || self.delta_2d.target_tick != self.incoming.tick
            {
                return Err(MALFORMED);
            }
            self.merge_2d(limits.max_bodies)?;
        } else {
            decode_delta_3d_into(packet, delta_limits, &mut self.delta_3d)?;
            if self.delta_3d.world_kind != expected_kind
                || self.delta_3d.base_tick != self.frame.tick
                || self.delta_3d.target_tick != self.incoming.tick
            {
                return Err(MALFORMED);
            }
            self.merge_3d(limits.max_bodies)?;
        }

        // Reserve fallible storage BEFORE mutating `self.frame` so OOM leaves
        // previously committed bodies and shapes intact.
        self.incoming.world_positions.clear();
        if self.incoming.is_f64 {
            self.incoming
                .world_positions
                .try_reserve(self.next_abs.len())
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            self.incoming
                .world_positions
                .extend_from_slice(&self.next_abs);
        }
        // Preserve keyframe shapes when an incremental packet omits the shape list.
        if self.incoming.shapes.is_empty() {
            core::mem::swap(&mut self.incoming.shapes, &mut self.frame.shapes);
        }
        core::mem::swap(&mut self.incoming.bodies, &mut self.next_bodies);
        core::mem::swap(&mut self.frame, &mut self.incoming);
        core::mem::swap(&mut self.abs_positions, &mut self.next_abs);
        Ok(())
    }

    fn merge_2d(&mut self, max_bodies: usize) -> Result<()> {
        let origin = self.incoming.origin;
        let pos_fb = self.delta_2d.quant.position_frac_bits;
        self.next_bodies.clear();
        self.next_abs.clear();

        let prev_bodies = &self.frame.bodies;
        let prev_abs = &self.abs_positions;
        let updates = &self.delta_2d.bodies;
        let removed = &self.delta_2d.removed_bodies;

        let mut bi = 0usize;
        let mut ui = 0usize;
        let mut ri = 0usize;

        while bi < prev_bodies.len() || ui < updates.len() {
            let b_id = prev_bodies.get(bi).map(|b| b.id);
            let u_id = updates.get(ui).map(|u| u.body_id.raw());

            match (b_id, u_id) {
                (Some(id), Some(uid)) if id < uid => {
                    while ri < removed.len() && removed[ri].raw() < id {
                        ri += 1;
                    }
                    if ri < removed.len() && removed[ri].raw() == id {
                        ri += 1;
                    } else {
                        let mut body = prev_bodies[bi];
                        let abs = prev_abs[bi];
                        body.pos = project_pos(abs, origin, true)?;
                        push_body(
                            &mut self.next_bodies,
                            &mut self.next_abs,
                            body,
                            abs,
                            max_bodies,
                        )?;
                    }
                    bi += 1;
                }
                (Some(id), None) => {
                    while ri < removed.len() && removed[ri].raw() < id {
                        ri += 1;
                    }
                    if ri < removed.len() && removed[ri].raw() == id {
                        ri += 1;
                    } else {
                        let mut body = prev_bodies[bi];
                        let abs = prev_abs[bi];
                        body.pos = project_pos(abs, origin, true)?;
                        push_body(
                            &mut self.next_bodies,
                            &mut self.next_abs,
                            body,
                            abs,
                            max_bodies,
                        )?;
                    }
                    bi += 1;
                }
                (Some(id), Some(uid)) if id == uid => {
                    let mut body = prev_bodies[bi];
                    let mut abs = prev_abs[bi];
                    let u = &updates[ui];
                    if let Some(pos) = u.position {
                        abs = apply_pos_2d(abs, pos, pos_fb)?;
                    }
                    body.pos = project_pos(abs, origin, true)?;
                    if let Some(rot) = u.rotation {
                        body.rot = rot2_to_quat(rot);
                    }
                    if let Some(vel) = u.linear_velocity {
                        body.vel = [vel.x, vel.y, 0.0];
                    }
                    body.awake = apply_sleep_existing(body.awake, u.flags)?;
                    push_body(
                        &mut self.next_bodies,
                        &mut self.next_abs,
                        body,
                        abs,
                        max_bodies,
                    )?;
                    bi += 1;
                    ui += 1;
                }
                (_, Some(uid)) => {
                    let u = &updates[ui];
                    let Some(DeltaPosition2d::Absolute(q)) = u.position else {
                        return Err(MALFORMED);
                    };
                    let abs = [
                        dequantize_dyadic_i64(q[0], u32::from(pos_fb)),
                        dequantize_dyadic_i64(q[1], u32::from(pos_fb)),
                        0.0,
                    ];
                    let body = LiveInspectorBody {
                        id: uid,
                        kind: 2,
                        awake: apply_sleep_new(u.flags)?,
                        pos: project_pos(abs, origin, true)?,
                        rot: u.rotation.map_or([0.0, 0.0, 0.0, 1.0], rot2_to_quat),
                        vel: u.linear_velocity.map_or([0.0; 3], |v| [v.x, v.y, 0.0]),
                        half_extents: [0.25, 0.25, 0.1],
                        local_center: [0.0; 3],
                        local_com: [0.0; 3],
                    };
                    push_body(
                        &mut self.next_bodies,
                        &mut self.next_abs,
                        body,
                        abs,
                        max_bodies,
                    )?;
                    ui += 1;
                }
                (None, None) => break,
            }
        }
        Ok(())
    }

    fn merge_3d(&mut self, max_bodies: usize) -> Result<()> {
        let origin = self.incoming.origin;
        let pos_fb = self.delta_3d.quant.position_frac_bits;
        self.next_bodies.clear();
        self.next_abs.clear();

        let prev_bodies = &self.frame.bodies;
        let prev_abs = &self.abs_positions;
        let updates = &self.delta_3d.bodies;
        let removed = &self.delta_3d.removed_bodies;

        let mut bi = 0usize;
        let mut ui = 0usize;
        let mut ri = 0usize;

        while bi < prev_bodies.len() || ui < updates.len() {
            let b_id = prev_bodies.get(bi).map(|b| b.id);
            let u_id = updates.get(ui).map(|u| u.body_id.raw());

            match (b_id, u_id) {
                (Some(id), Some(uid)) if id < uid => {
                    while ri < removed.len() && removed[ri].raw() < id {
                        ri += 1;
                    }
                    if ri < removed.len() && removed[ri].raw() == id {
                        ri += 1;
                    } else {
                        let mut body = prev_bodies[bi];
                        let abs = prev_abs[bi];
                        body.pos = project_pos(abs, origin, false)?;
                        push_body(
                            &mut self.next_bodies,
                            &mut self.next_abs,
                            body,
                            abs,
                            max_bodies,
                        )?;
                    }
                    bi += 1;
                }
                (Some(id), None) => {
                    while ri < removed.len() && removed[ri].raw() < id {
                        ri += 1;
                    }
                    if ri < removed.len() && removed[ri].raw() == id {
                        ri += 1;
                    } else {
                        let mut body = prev_bodies[bi];
                        let abs = prev_abs[bi];
                        body.pos = project_pos(abs, origin, false)?;
                        push_body(
                            &mut self.next_bodies,
                            &mut self.next_abs,
                            body,
                            abs,
                            max_bodies,
                        )?;
                    }
                    bi += 1;
                }
                (Some(id), Some(uid)) if id == uid => {
                    let mut body = prev_bodies[bi];
                    let mut abs = prev_abs[bi];
                    let u = &updates[ui];
                    if let Some(pos) = u.position {
                        abs = apply_pos_3d(abs, pos, pos_fb)?;
                    }
                    body.pos = project_pos(abs, origin, false)?;
                    if let Some(rot) = u.rotation {
                        let q = rot.to_quat();
                        body.rot = [q.x, q.y, q.z, q.w];
                    }
                    if let Some(vel) = u.linear_velocity {
                        body.vel = [vel.x, vel.y, vel.z];
                    }
                    body.awake = apply_sleep_existing(body.awake, u.flags)?;
                    push_body(
                        &mut self.next_bodies,
                        &mut self.next_abs,
                        body,
                        abs,
                        max_bodies,
                    )?;
                    bi += 1;
                    ui += 1;
                }
                (_, Some(uid)) => {
                    let u = &updates[ui];
                    let Some(DeltaPosition3d::Absolute(q)) = u.position else {
                        return Err(MALFORMED);
                    };
                    let abs = [
                        dequantize_dyadic_i64(q[0], u32::from(pos_fb)),
                        dequantize_dyadic_i64(q[1], u32::from(pos_fb)),
                        dequantize_dyadic_i64(q[2], u32::from(pos_fb)),
                    ];
                    let body = LiveInspectorBody {
                        id: uid,
                        kind: 2,
                        awake: apply_sleep_new(u.flags)?,
                        pos: project_pos(abs, origin, false)?,
                        rot: u.rotation.map_or([0.0, 0.0, 0.0, 1.0], |r| {
                            let q = r.to_quat();
                            [q.x, q.y, q.z, q.w]
                        }),
                        vel: u.linear_velocity.map_or([0.0; 3], |v| [v.x, v.y, v.z]),
                        half_extents: [0.25, 0.25, 0.25],
                        local_center: [0.0; 3],
                        local_com: [0.0; 3],
                    };
                    push_body(
                        &mut self.next_bodies,
                        &mut self.next_abs,
                        body,
                        abs,
                        max_bodies,
                    )?;
                    ui += 1;
                }
                (None, None) => break,
            }
        }
        Ok(())
    }
}

fn push_body(
    bodies: &mut Vec<LiveInspectorBody>,
    abs_positions: &mut Vec<[f64; 3]>,
    body: LiveInspectorBody,
    abs: [f64; 3],
    max_bodies: usize,
) -> Result<()> {
    if bodies.len() >= max_bodies {
        return Err(PhysicsError::BinaryLimitExceeded {
            kind: baryx_foundation::error::BinaryLimitKind::Bodies,
            limit: max_bodies,
            requested: bodies.len() + 1,
        });
    }
    bodies
        .try_reserve(1)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    abs_positions
        .try_reserve(1)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    bodies.push(body);
    abs_positions.push(abs);
    Ok(())
}

fn apply_coord_delta(base: f64, delta: i64, frac_bits: u8) -> Result<f64> {
    let q_base = checked_quantize_dyadic_i64(base, frac_bits).map_err(|_| MALFORMED)?;
    let q_next = q_base.checked_add(delta).ok_or(MALFORMED)?;
    Ok(dequantize_dyadic_i64(q_next, u32::from(frac_bits)))
}

fn apply_pos_2d(base: [f64; 3], pos: DeltaPosition2d, frac_bits: u8) -> Result<[f64; 3]> {
    let fb = u32::from(frac_bits);
    Ok(match pos {
        DeltaPosition2d::Absolute([qx, qy]) => [
            dequantize_dyadic_i64(qx, fb),
            dequantize_dyadic_i64(qy, fb),
            0.0,
        ],
        DeltaPosition2d::Relative([dx, dy]) => [
            apply_coord_delta(base[0], dx, frac_bits)?,
            apply_coord_delta(base[1], dy, frac_bits)?,
            0.0,
        ],
    })
}

fn apply_pos_3d(base: [f64; 3], pos: DeltaPosition3d, frac_bits: u8) -> Result<[f64; 3]> {
    let fb = u32::from(frac_bits);
    Ok(match pos {
        DeltaPosition3d::Absolute([qx, qy, qz]) => [
            dequantize_dyadic_i64(qx, fb),
            dequantize_dyadic_i64(qy, fb),
            dequantize_dyadic_i64(qz, fb),
        ],
        DeltaPosition3d::Relative([dx, dy, dz]) => [
            apply_coord_delta(base[0], dx, frac_bits)?,
            apply_coord_delta(base[1], dy, frac_bits)?,
            apply_coord_delta(base[2], dz, frac_bits)?,
        ],
    })
}

fn project_pos(abs: [f64; 3], origin: [f64; 3], is_2d: bool) -> Result<[f32; 3]> {
    let x = (abs[0] - origin[0]) as f32;
    let y = (abs[1] - origin[1]) as f32;
    let z = if is_2d {
        0.0
    } else {
        (abs[2] - origin[2]) as f32
    };
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return Err(MALFORMED);
    }
    Ok([
        if x == 0.0 { 0.0 } else { x },
        if y == 0.0 { 0.0 } else { y },
        if z == 0.0 { 0.0 } else { z },
    ])
}

fn rot2_to_quat(rot: Rot2) -> [f32; 4] {
    let (z, w) = sin_cos(atan2(rot.sin, rot.cos) * 0.5);
    [0.0, 0.0, z, w]
}

fn apply_sleep_existing(current: bool, flags: BodyDeltaFlags) -> Result<bool> {
    match flags.sleep_transition().map_err(|_| MALFORMED)? {
        SleepTransition::Unchanged => Ok(current),
        SleepTransition::Slept => Ok(false),
        SleepTransition::Woke => Ok(true),
    }
}

fn apply_sleep_new(flags: BodyDeltaFlags) -> Result<bool> {
    match flags.sleep_transition().map_err(|_| MALFORMED)? {
        SleepTransition::Unchanged | SleepTransition::Woke => Ok(true),
        SleepTransition::Slept => Ok(false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::delta::{
        BodyDelta2d, BodyDelta3d, DeltaFrame2d, DeltaFrame3d, DeltaQuantConfig, DeltaRotation3d,
        QuatPrecision, encode_delta_2d, encode_delta_3d,
    };
    use baryx_foundation::{
        id::BodyId,
        math::{Quat, Vec2, Vec3, abs_f32},
    };

    #[test]
    fn f64_origin_shift_preserves_world_positions_and_rejects_i64_lattice_overflow() {
        let kf = LiveInspectorFrame {
            v: LIVE_INSPECTOR_PROTOCOL_VERSION,
            dim: 3,
            is_f64: true,
            tick: 10,
            origin: [0.0, 0.0, 0.0],
            fixed_dt: 1.0 / 60.0,
            label: "f64-origin".into(),
            bodies: alloc::vec![LiveInspectorBody {
                id: BodyId::from_raw(0, 1).raw(),
                kind: 2,
                awake: true,
                pos: [1_000_000_000.0, 0.0, 0.0],
                rot: [0.0, 0.0, 0.0, 1.0],
                vel: [0.0; 3],
                half_extents: [0.5; 3],
                local_center: [0.0; 3],
                local_com: [0.0; 3],
            }],
            world_positions: alloc::vec![[1_000_000_012.25, -4.5, 8.75]],
            ..Default::default()
        };
        let mut kf_bytes = Vec::new();
        kf.write_binary(None, &mut kf_bytes).unwrap();

        let mut session = LiveInspectorSession::new();
        session.ingest_binary(&kf_bytes).unwrap();

        // Empty delta shifting origin by 1e9 must project 1_000_000_012.25 -> 12.25 exactly.
        let mut d_bytes = Vec::new();
        encode_delta_3d(
            &DeltaFrame3d {
                world_kind: WorldKind::World3dF64,
                quant: DeltaQuantConfig::default(),
                base_tick: 10,
                target_tick: 11,
                bodies: Vec::new(),
                removed_bodies: Vec::new(),
            },
            &mut d_bytes,
        )
        .unwrap();
        let mut inc = LiveInspectorFrame {
            v: LIVE_INSPECTOR_PROTOCOL_VERSION,
            dim: 3,
            is_f64: true,
            tick: 11,
            origin: [1_000_000_000.0, 0.0, 0.0],
            fixed_dt: 1.0 / 60.0,
            label: "f64-origin".into(),
            ..Default::default()
        };
        let mut inc_bytes = Vec::new();
        inc.write_binary(Some(&d_bytes), &mut inc_bytes).unwrap();

        let frame = session.ingest_binary(&inc_bytes).unwrap();
        assert_eq!(frame.bodies.len(), 1);
        assert_eq!(frame.bodies[0].pos, [12.25, -4.5, 8.75]);
        assert_eq!(
            frame.world_positions,
            alloc::vec![[1_000_000_012.25, -4.5, 8.75]]
        );

        // Relative delta overflowing i64 at position_frac_bits = 52 must fail cleanly without corrupting state.
        let mut kf2 = kf.clone();
        kf2.tick = 20;
        kf2.world_positions[0] = [2047.0, 0.0, 0.0];
        kf2.bodies[0].pos = [2047.0, 0.0, 0.0];
        kf2.write_binary(None, &mut kf_bytes).unwrap();
        session.ingest_binary(&kf_bytes).unwrap();

        let mut overflow_delta = Vec::new();
        encode_delta_3d(
            &DeltaFrame3d {
                world_kind: WorldKind::World3dF64,
                quant: DeltaQuantConfig {
                    position_frac_bits: 52,
                    velocity_frac_bits: 12,
                    quat_precision: QuatPrecision::Bits32,
                },
                base_tick: 20,
                target_tick: 21,
                bodies: alloc::vec![BodyDelta3d {
                    body_id: BodyId::from_raw(0, 1),
                    position: Some(DeltaPosition3d::Relative([i64::MAX, 0, 0])),
                    rotation: None,
                    linear_velocity: None,
                    angular_velocity: None,
                    flags: BodyDeltaFlags::default(),
                }],
                removed_bodies: Vec::new(),
            },
            &mut overflow_delta,
        )
        .unwrap();
        inc.tick = 21;
        inc.origin = [0.0; 3];
        inc.write_binary(Some(&overflow_delta), &mut inc_bytes)
            .unwrap();
        assert_eq!(
            session.ingest_binary(&inc_bytes),
            Err(PhysicsError::BinaryMalformed)
        );
        // Prior committed frame remains intact after rejected packet.
        assert_eq!(session.frame().unwrap().tick, 20);
    }

    #[test]
    fn eccentric_body_pure_rotation_delta_rotates_center_and_com_without_drift() {
        let kf = LiveInspectorFrame {
            v: LIVE_INSPECTOR_PROTOCOL_VERSION,
            dim: 3,
            is_f64: false,
            tick: 0,
            fixed_dt: 1.0 / 60.0,
            bodies: alloc::vec![LiveInspectorBody {
                id: BodyId::from_raw(0, 1).raw(),
                kind: 2,
                awake: true,
                pos: [0.0; 3],
                rot: [0.0, 0.0, 0.0, 1.0],
                vel: [0.0; 3],
                half_extents: [0.5; 3],
                local_center: [2.0, 0.0, 0.0],
                local_com: [1.0, 0.0, 0.0],
            }],
            ..Default::default()
        };
        let mut kf_bytes = Vec::new();
        kf.write_binary(None, &mut kf_bytes).unwrap();

        let mut session = LiveInspectorSession::new();
        session.ingest_binary(&kf_bytes).unwrap();

        let half_turn = Quat::from_axis_angle(Vec3::Z, core::f32::consts::PI);
        let mut d_bytes = Vec::new();
        encode_delta_3d(
            &DeltaFrame3d {
                world_kind: WorldKind::World3d,
                quant: DeltaQuantConfig {
                    position_frac_bits: 16,
                    velocity_frac_bits: 12,
                    quat_precision: QuatPrecision::Bits64,
                },
                base_tick: 0,
                target_tick: 1,
                bodies: alloc::vec![BodyDelta3d {
                    body_id: BodyId::from_raw(0, 1),
                    position: None,
                    rotation: Some(
                        DeltaRotation3d::from_quat(half_turn, QuatPrecision::Bits64).unwrap(),
                    ),
                    linear_velocity: None,
                    angular_velocity: None,
                    flags: BodyDeltaFlags::default(),
                }],
                removed_bodies: Vec::new(),
            },
            &mut d_bytes,
        )
        .unwrap();
        let inc = LiveInspectorFrame {
            v: LIVE_INSPECTOR_PROTOCOL_VERSION,
            dim: 3,
            is_f64: false,
            tick: 1,
            fixed_dt: 1.0 / 60.0,
            ..Default::default()
        };
        let mut inc_bytes = Vec::new();
        inc.write_binary(Some(&d_bytes), &mut inc_bytes).unwrap();

        let frame = session.ingest_binary(&inc_bytes).unwrap();
        let center = frame.bodies[0].center();
        let com = frame.bodies[0].com();
        assert!(abs_f32(center[0] + 2.0) < 1e-4, "{center:?}");
        assert!(abs_f32(center[1]) < 1e-4, "{center:?}");
        assert!(abs_f32(com[0] + 1.0) < 1e-4, "{com:?}");
        assert!(abs_f32(com[1]) < 1e-4, "{com:?}");
    }

    #[test]
    fn session_handles_2d_deltas_and_rejects_tampered_blake3() {
        let kf = LiveInspectorFrame {
            v: LIVE_INSPECTOR_PROTOCOL_VERSION,
            dim: 2,
            is_f64: true,
            tick: 5,
            origin: [100.0, 200.0, 0.0],
            fixed_dt: 1.0 / 60.0,
            bodies: alloc::vec![LiveInspectorBody {
                id: BodyId::from_raw(0, 1).raw(),
                kind: 2,
                awake: true,
                pos: [1.0, 2.0, 0.0],
                rot: [0.0, 0.0, 0.0, 1.0],
                vel: [0.0; 3],
                half_extents: [0.5, 0.5, 0.1],
                local_center: [1.0, 0.0, 0.0],
                local_com: [0.0, 0.5, 0.0],
            }],
            world_positions: alloc::vec![[101.0, 202.0, 0.0]],
            ..Default::default()
        };
        let mut kf_bytes = Vec::new();
        kf.write_binary(None, &mut kf_bytes).unwrap();
        let mut session = LiveInspectorSession::new();
        session.ingest_binary(&kf_bytes).unwrap();

        let mut d_bytes = Vec::new();
        encode_delta_2d(
            &DeltaFrame2d {
                world_kind: WorldKind::World2dF64,
                quant: DeltaQuantConfig {
                    position_frac_bits: 4,
                    velocity_frac_bits: 4,
                    quat_precision: QuatPrecision::Bits32,
                },
                base_tick: 5,
                target_tick: 6,
                bodies: alloc::vec![BodyDelta2d {
                    body_id: BodyId::from_raw(0, 1),
                    position: Some(DeltaPosition2d::Relative([8, -4])),
                    rotation: Some(Rot2::from_radians(core::f32::consts::FRAC_PI_2)),
                    linear_velocity: Some(Vec2::new(2.0, -1.0)),
                    angular_velocity: None,
                    flags: BodyDeltaFlags::from_transition(SleepTransition::Slept, false),
                }],
                removed_bodies: Vec::new(),
            },
            &mut d_bytes,
        )
        .unwrap();

        let inc = LiveInspectorFrame {
            v: LIVE_INSPECTOR_PROTOCOL_VERSION,
            dim: 2,
            is_f64: true,
            tick: 6,
            origin: [100.5, 200.0, 0.0],
            fixed_dt: 1.0 / 60.0,
            ..Default::default()
        };
        let mut inc_bytes = Vec::new();
        inc.write_binary(Some(&d_bytes), &mut inc_bytes).unwrap();

        // Tamper one byte inside the embedded BARYXDLT payload (breaks BLAKE3).
        let mut tampered = inc_bytes.clone();
        let delta_pos = tampered.windows(8).position(|w| w == b"BARYXDLT").unwrap();
        tampered[delta_pos + 65] ^= 0x01;
        assert_eq!(
            session.ingest_binary(&tampered),
            Err(PhysicsError::BinaryChecksum)
        );
        assert_eq!(session.frame().unwrap().tick, 5);

        let frame = session.ingest_binary(&inc_bytes).unwrap();
        assert_eq!(frame.bodies[0].pos, [1.0, 1.75, 0.0]);
        assert_eq!(frame.bodies[0].vel, [2.0, -1.0, 0.0]);
        assert!(!frame.bodies[0].awake);
        // Rotated +90 deg: local_center (1, 0) -> (0, 1), so center = (1.0, 2.75, 0.0).
        let c = frame.bodies[0].center();
        assert!(abs_f32(c[0] - 1.0) < 1e-3, "{c:?}");
        assert!(abs_f32(c[1] - 2.75) < 1e-3, "{c:?}");

        // Sorted 2D keyframe must canonicalize world_positions[i][2] to 0.0.
        let mut kf_z = kf;
        kf_z.world_positions = alloc::vec![[101.0, 202.0, 42.0]];
        let mut kf_z_bytes = Vec::new();
        kf_z.write_binary(None, &mut kf_z_bytes).unwrap();
        let mut session_z = LiveInspectorSession::new();
        let committed = session_z.ingest_binary(&kf_z_bytes).unwrap();
        assert_eq!(committed.world_positions[0][2], 0.0);

        // Relative or None delta for an unknown body must return BinaryMalformed.
        for bad_pos in [Some(DeltaPosition2d::Relative([1, 2])), None] {
            let mut bad_d = Vec::new();
            encode_delta_2d(
                &DeltaFrame2d {
                    world_kind: WorldKind::World2dF64,
                    quant: DeltaQuantConfig {
                        position_frac_bits: 4,
                        velocity_frac_bits: 4,
                        quat_precision: QuatPrecision::Bits32,
                    },
                    base_tick: 5,
                    target_tick: 6,
                    bodies: alloc::vec![BodyDelta2d {
                        body_id: BodyId::from_raw(99, 1),
                        position: bad_pos,
                        rotation: None,
                        linear_velocity: None,
                        angular_velocity: None,
                        flags: BodyDeltaFlags::from_transition(SleepTransition::Unchanged, false),
                    }],
                    removed_bodies: Vec::new(),
                },
                &mut bad_d,
            )
            .unwrap();
            let mut bad_inc = Vec::new();
            inc.write_binary(Some(&bad_d), &mut bad_inc).unwrap();
            assert_eq!(
                session_z.ingest_binary(&bad_inc),
                Err(PhysicsError::BinaryMalformed)
            );
            assert_eq!(session_z.frame().unwrap().tick, 5);
        }
    }
}
