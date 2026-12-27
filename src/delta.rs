//! Quantized incremental delta snapshot encoding and atomic world synchronization (`BARYXDLT` v1).
//!
//! Wires `baryx_foundation::binary::delta` to `World2d`, `World3d`, and (when `f64-world` is
//! enabled) `World2dF64` and `World3dF64`. Encoders track the live body baseline and emit ONLY
//! moved/changed bodies (relative dyadic lattice deltas when already in baseline, absolute when
//! newly discovered) plus removed `BodyId`s and sleep/wake/teleport lifecycle flags. Sleeping or
//! motionless scenes emit a minimal 92-byte header-only packet. Decoders authenticate BLAKE3 and
//! limits before mutating the target world and roll back atomically on any apply error.
//! Every update for a sleeping dynamic body reasserts sleep after the writes, including
//! motion sampled across a wake/sleep cycle whose events have already expired.
//! Hosts mirror enable/disable transitions separately. Disabled bodies participate in pose
//! updates only. Mounted static chunks are host-owned and excluded even from removal tracking.

pub use baryx_foundation::binary::delta::{
    BodyDelta2d, BodyDelta3d, BodyDeltaFlags, DELTA_HEADER_LEN, DELTA_MAGIC, DELTA_SCHEMA_MAJOR,
    DELTA_SCHEMA_MINOR, DeltaFrame2d, DeltaFrame3d, DeltaHeader, DeltaLimits, DeltaPosition2d,
    DeltaPosition3d, DeltaQuantConfig, DeltaRotation3d, MAX_POSITION_FRAC_BITS,
    MAX_VELOCITY_FRAC_BITS, QuatPrecision, decode_delta_2d, decode_delta_3d, decode_delta_header,
    encode_delta_2d, encode_delta_3d, pack_rot2_u16, unpack_rot2_u16,
};

/// Behavior when a decoded `BARYXDLT` frame references a `BodyId` not present in the target world.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MissingBodyPolicy {
    /// Reject the entire delta frame atomically with [`baryx_foundation::error::PhysicsError::InvalidHandle`].
    #[default]
    Strict,
    /// Ignore updates or removals targeting bodies absent from the local world (useful for
    /// interest-management / AOI clients).
    IgnoreMissing,
}

#[cfg(any(feature = "2d", feature = "3d"))]
mod shared {
    pub(super) use baryx_foundation::binary::delta::checked_quantize_dyadic_f32_canonical;
    use baryx_foundation::quant::{dequantize_dyadic_i64, quantize_dyadic_i64};

    #[inline]
    pub(super) fn quant_f32_canon(v: f32, frac_bits: u8) -> f32 {
        let q = quantize_dyadic_i64(f64::from(v), u32::from(frac_bits));
        let dq = dequantize_dyadic_i64(q, u32::from(frac_bits)) as f32;
        if dq == 0.0 { 0.0 } else { dq }
    }

    #[inline]
    pub(super) fn f32_bits_eq(a: f32, b: f32) -> bool {
        let canon = |x: f32| (if x == 0.0 { 0.0 } else { x }).to_bits();
        canon(a) == canon(b)
    }
}

#[cfg(feature = "2d")]
mod d2_delta {
    use super::shared::{checked_quantize_dyadic_f32_canonical, f32_bits_eq, quant_f32_canon};
    use super::*;
    use alloc::{collections::BTreeMap, vec::Vec};
    use baryx_2d::{BodyId, BodyType, Transform2, Vec2, World2d};
    use baryx_foundation::binary::WorldKind;
    use baryx_foundation::error::PhysicsError;
    use baryx_foundation::math::DVec2;

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Baseline2d {
        pos: DVec2,
        rot_bits: u16,
        lin_vel: Vec2,
        ang_vel: f32,
        awake: bool,
        pose_only: bool,
    }

    #[inline]
    fn quant_vec2(v: Vec2, frac_bits: u8) -> Vec2 {
        Vec2::new(
            quant_f32_canon(v.x, frac_bits),
            quant_f32_canon(v.y, frac_bits),
        )
    }

    #[inline]
    fn checked_quant_vec2(v: Vec2, frac_bits: u8) -> Result<Vec2, PhysicsError> {
        Ok(Vec2::new(
            checked_quantize_dyadic_f32_canonical(v.x, frac_bits)?,
            checked_quantize_dyadic_f32_canonical(v.y, frac_bits)?,
        ))
    }

    #[inline]
    fn vec2_bits_eq(a: Vec2, b: Vec2) -> bool {
        f32_bits_eq(a.x, b.x) && f32_bits_eq(a.y, b.y)
    }

    // The foundation decoder returns fresh Vecs. For caller-owned storage, keep the
    // header, authentication and limits in foundation and decode the v1 payload in place.
    fn decode_into(
        bytes: &[u8],
        limits: DeltaLimits,
        frame: &mut DeltaFrame2d,
    ) -> Result<(), PhysicsError> {
        use baryx_foundation::binary::{BinaryReader, delta::checked_quantize_dyadic_i64};
        use baryx_foundation::quant::dequantize_dyadic_i64;

        fn signed(r: &mut BinaryReader<'_>) -> Result<i64, PhysicsError> {
            let mut value = 0_u64;
            for shift in (0..=63).step_by(7) {
                let byte = r.u8()?;
                // Minimal ULEB128, with at most one bit in the tenth byte.
                if (shift > 0 && byte == 0) || (shift == 63 && byte > 1) {
                    return Err(PhysicsError::BinaryMalformed);
                }
                value |= u64::from(byte & 0x7f) << shift;
                if byte & 0x80 == 0 {
                    return Ok(((value >> 1) as i64) ^ -((value & 1) as i64));
                }
            }
            Err(PhysicsError::BinaryMalformed)
        }

        let (header, payload) = decode_delta_header(bytes, limits)?;
        if !matches!(
            header.world_kind,
            WorldKind::World2d | WorldKind::World2dF64
        ) || header.quant.quat_precision != QuatPrecision::Bits32
        {
            return Err(PhysicsError::BinarySchema);
        }
        let velocity = |r: &mut BinaryReader<'_>| {
            let q = signed(r)?;
            let bits = header.quant.velocity_frac_bits;
            let v = dequantize_dyadic_i64(q, u32::from(bits)) as f32;
            if checked_quantize_dyadic_i64(f64::from(v), bits) != Ok(q) {
                return Err(PhysicsError::BinaryMalformed);
            }
            Ok(if v == 0.0 { 0.0 } else { v })
        };
        let read_id = |r: &mut BinaryReader<'_>| -> Result<BodyId, PhysicsError> {
            let raw = r.u64()?;
            Ok(BodyId::from_raw((raw >> 32) as u32, raw as u32))
        };
        let mut r = BinaryReader::new(payload);
        frame.bodies.clear();
        frame.removed_bodies.clear();
        frame
            .bodies
            .try_reserve(header.body_count as usize)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        frame
            .removed_bodies
            .try_reserve(header.removed_count as usize)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for _ in 0..header.body_count {
            let body_id = read_id(&mut r)?;
            if frame.bodies.last().is_some_and(|b| b.body_id >= body_id) {
                return Err(PhysicsError::BinaryMalformed);
            }
            let flags = r.u8()?;
            let position = match flags & 0x03 {
                0 => None,
                1 => Some(DeltaPosition2d::Absolute([
                    signed(&mut r)?,
                    signed(&mut r)?,
                ])),
                3 => Some(DeltaPosition2d::Relative([
                    signed(&mut r)?,
                    signed(&mut r)?,
                ])),
                _ => return Err(PhysicsError::BinaryMalformed),
            };
            let rotation = if flags & 0x04 != 0 {
                Some(unpack_rot2_u16(r.u16()?))
            } else {
                None
            };
            let linear_velocity = if flags & 0x08 != 0 {
                Some(Vec2::new(velocity(&mut r)?, velocity(&mut r)?))
            } else {
                None
            };
            let angular_velocity = if flags & 0x10 != 0 {
                Some(velocity(&mut r)?)
            } else {
                None
            };
            frame.bodies.push(BodyDelta2d {
                body_id,
                position,
                rotation,
                linear_velocity,
                angular_velocity,
                flags: BodyDeltaFlags {
                    went_to_sleep: flags & 0x20 != 0,
                    woke_up: flags & 0x40 != 0,
                    teleported: flags & 0x80 != 0,
                },
            });
        }
        for _ in 0..header.removed_count {
            let id = read_id(&mut r)?;
            if frame.removed_bodies.last().is_some_and(|&prev| prev >= id)
                || frame
                    .bodies
                    .binary_search_by_key(&id, |b| b.body_id)
                    .is_ok()
            {
                return Err(PhysicsError::BinaryMalformed);
            }
            frame.removed_bodies.push(id);
        }
        if r.remaining() != 0 {
            return Err(PhysicsError::BinaryMalformed);
        }
        frame.world_kind = header.world_kind;
        frame.quant = header.quant;
        frame.base_tick = header.base_tick;
        frame.target_tick = header.target_tick;
        Ok(())
    }

    /// Stateful incremental `BARYXDLT` v1 encoder for [`World2d`].
    #[derive(Clone, Debug)]
    pub struct DeltaEncoder2d {
        quant: DeltaQuantConfig,
        initialized: bool,
        last_tick: u64,
        baseline: BTreeMap<BodyId, Baseline2d>,
    }

    impl DeltaEncoder2d {
        /// Creates a new 2D delta encoder with the validated quantization configuration.
        ///
        /// # Errors
        ///
        /// Returns [`PhysicsError::InvalidParameter`] if `quant.position_frac_bits` or
        /// `quant.velocity_frac_bits` exceeds [`MAX_POSITION_FRAC_BITS`] /
        /// [`MAX_VELOCITY_FRAC_BITS`].
        pub fn try_new(quant: DeltaQuantConfig) -> Result<Self, PhysicsError> {
            let mut quant = quant.validate()?;
            quant.quat_precision = QuatPrecision::Bits32;
            Ok(Self {
                quant,
                initialized: false,
                last_tick: 0,
                baseline: BTreeMap::new(),
            })
        }

        /// Creates a new 2D delta encoder with default quantization (`16` pos / `12` vel bits).
        pub fn new() -> Self {
            Self {
                quant: DeltaQuantConfig::default(),
                initialized: false,
                last_tick: 0,
                baseline: BTreeMap::new(),
            }
        }

        /// Active quantization configuration.
        pub fn quant(&self) -> DeltaQuantConfig {
            self.quant
        }

        /// Clears tracked baseline state (call after resetting or switching worlds).
        pub fn reset(&mut self) {
            self.initialized = false;
            self.last_tick = 0;
            self.baseline.clear();
        }

        /// Rebase the baseline when both peers shift their 2D worlds by the same delta.
        ///
        /// # Errors
        ///
        /// Returns [`PhysicsError::NonFinite`] without mutation if the delta or any shifted position is non-finite.
        pub fn shift_origin(&mut self, delta: Vec2) -> Result<(), PhysicsError> {
            let shift = |p: DVec2| Vec2::new(p.x as f32, p.y as f32) - delta;
            if !delta.is_finite() || self.baseline.values().any(|b| !shift(b.pos).is_finite()) {
                return Err(PhysicsError::NonFinite);
            }
            for b in self.baseline.values_mut() {
                b.pos = DVec2::from(shift(b.pos));
            }
            Ok(())
        }

        /// Captures `world`'s current live body poses as the baseline without emitting a frame.
        pub fn sync_baseline(&mut self, world: &World2d) {
            self.baseline.clear();
            world.visit_bodies(|id, tf| {
                let pose_only = world.body_type(id) == Some(BodyType::Static)
                    || world.is_body_enabled(id) != Some(true);
                let (lin_vel, ang_vel) = if pose_only {
                    (Vec2::ZERO, 0.0)
                } else {
                    let (lv, av) = world.body_velocity(id).unwrap_or((Vec2::ZERO, 0.0));
                    (
                        quant_vec2(lv, self.quant.velocity_frac_bits),
                        quant_f32_canon(av, self.quant.velocity_frac_bits),
                    )
                };
                let awake = world.is_body_awake(id).unwrap_or(false);
                self.baseline.insert(
                    id,
                    Baseline2d {
                        pos: DVec2::new(f64::from(tf.p.x), f64::from(tf.p.y)),
                        rot_bits: pack_rot2_u16(tf.q),
                        lin_vel,
                        ang_vel,
                        awake,
                        pose_only,
                    },
                );
            });
            self.last_tick = world.step_index();
            self.initialized = true;
        }

        /// Builds a [`DeltaFrame2d`] relative to the tracked baseline and encodes it into `out`.
        ///
        /// Updates the internal baseline atomically only after encoding succeeds.
        ///
        /// # Errors
        ///
        /// Returns [`PhysicsError::InvalidParameter`] if `world.step_index()` moved backwards
        /// relative to the tracked baseline, [`PhysicsError::NonFinite`] or
        /// [`PhysicsError::CapacityExceeded`] if any pose or velocity exceeds quantization bounds,
        /// or propagates [`encode_delta_2d`] wire errors.
        pub fn encode_delta(
            &mut self,
            world: &World2d,
            out: &mut Vec<u8>,
        ) -> Result<DeltaFrame2d, PhysicsError> {
            let target_tick = world.step_index();
            if self.initialized && target_tick < self.last_tick {
                return Err(PhysicsError::InvalidParameter);
            }
            let base_tick = if self.initialized {
                self.last_tick
            } else {
                target_tick
            };

            let mut moved_flags: BTreeMap<BodyId, (bool, bool, bool)> = BTreeMap::new();
            if !self.initialized || target_tick > self.last_tick {
                for m in world.moved_bodies() {
                    moved_flags.insert(m.body_id, (m.fell_asleep, m.woke_up, m.teleported));
                }
            }

            let mut live: BTreeMap<BodyId, Transform2> = BTreeMap::new();
            world.visit_bodies(|id, tf| {
                live.insert(id, tf);
            });

            let mut removed_bodies = Vec::new();
            for &id in self.baseline.keys() {
                if !live.contains_key(&id) {
                    removed_bodies.push(id);
                }
            }

            let mut bodies = Vec::new();
            let mut next_baseline = self.baseline.clone();
            for &id in &removed_bodies {
                next_baseline.remove(&id);
            }

            for (&id, &tf) in &live {
                let pos_d = DVec2::new(f64::from(tf.p.x), f64::from(tf.p.y));
                let rot_bits = pack_rot2_u16(tf.q);
                let (lin_vel, ang_vel) = world.body_velocity(id).unwrap_or((Vec2::ZERO, 0.0));
                let awake = world.is_body_awake(id).unwrap_or(false);
                let body_type = world.body_type(id);
                let pose_only =
                    body_type == Some(BodyType::Static) || world.is_body_enabled(id) != Some(true);
                let is_dynamic = body_type == Some(BodyType::Dynamic) && !pose_only;
                let (q_lin, q_ang) = if pose_only {
                    (Vec2::ZERO, 0.0)
                } else {
                    (
                        checked_quant_vec2(lin_vel, self.quant.velocity_frac_bits)?,
                        checked_quantize_dyadic_f32_canonical(
                            ang_vel,
                            self.quant.velocity_frac_bits,
                        )?,
                    )
                };
                let (moved_sleep, moved_wake, teleported) =
                    moved_flags.get(&id).copied().unwrap_or_default();

                match self.baseline.get(&id).copied() {
                    None => {
                        let qpos =
                            DeltaPosition2d::absolute_dvec2(pos_d, self.quant.position_frac_bits)?;
                        let resolved =
                            qpos.resolve_vec2(Vec2::ZERO, self.quant.position_frac_bits)?;
                        let went_to_sleep = is_dynamic && !awake;
                        let entry = BodyDelta2d {
                            body_id: id,
                            position: Some(qpos),
                            rotation: Some(tf.q),
                            linear_velocity: (!pose_only).then_some(q_lin),
                            angular_velocity: (!pose_only).then_some(q_ang),
                            flags: BodyDeltaFlags {
                                went_to_sleep,
                                woke_up: is_dynamic && awake && moved_wake,
                                teleported,
                            },
                        };
                        bodies.push(entry);
                        next_baseline.insert(
                            id,
                            Baseline2d {
                                pos: DVec2::new(f64::from(resolved.x), f64::from(resolved.y)),
                                rot_bits,
                                lin_vel: q_lin,
                                ang_vel: q_ang,
                                awake,
                                pose_only,
                            },
                        );
                    }
                    Some(prev) => {
                        let woke_up = is_dynamic && awake && (moved_wake || !prev.awake);
                        let pos_delta = DeltaPosition2d::relative_dvec2(
                            prev.pos,
                            pos_d,
                            self.quant.position_frac_bits,
                        )?;
                        let pos_changed = !matches!(pos_delta, DeltaPosition2d::Relative([0, 0]));
                        let rot_changed = rot_bits != prev.rot_bits;
                        let lin_changed =
                            !pose_only && (prev.pose_only || !vec2_bits_eq(q_lin, prev.lin_vel));
                        let ang_changed =
                            !pose_only && (prev.pose_only || !f32_bits_eq(q_ang, prev.ang_vel));
                        let went_to_sleep = is_dynamic && !awake;
                        let sleep_event = went_to_sleep && (prev.awake || moved_sleep);
                        let changed = pos_changed || rot_changed || lin_changed || ang_changed;
                        if changed || sleep_event || woke_up || teleported {
                            let resolved_pos = if pos_changed {
                                let rv = pos_delta.resolve_vec2(
                                    Vec2::new(prev.pos.x as f32, prev.pos.y as f32),
                                    self.quant.position_frac_bits,
                                )?;
                                DVec2::new(f64::from(rv.x), f64::from(rv.y))
                            } else {
                                prev.pos
                            };
                            bodies.push(BodyDelta2d {
                                body_id: id,
                                position: pos_changed.then_some(pos_delta),
                                rotation: rot_changed.then_some(tf.q),
                                linear_velocity: lin_changed.then_some(q_lin),
                                angular_velocity: ang_changed.then_some(q_ang),
                                flags: BodyDeltaFlags {
                                    went_to_sleep,
                                    woke_up,
                                    teleported,
                                },
                            });
                            next_baseline.insert(
                                id,
                                Baseline2d {
                                    pos: resolved_pos,
                                    rot_bits: if rot_changed { rot_bits } else { prev.rot_bits },
                                    lin_vel: if lin_changed { q_lin } else { prev.lin_vel },
                                    ang_vel: if ang_changed { q_ang } else { prev.ang_vel },
                                    awake,
                                    pose_only,
                                },
                            );
                        } else if pose_only && !prev.pose_only {
                            // A silent disable still requires both velocities on reactivation.
                            next_baseline.insert(
                                id,
                                Baseline2d {
                                    pose_only,
                                    awake,
                                    ..prev
                                },
                            );
                        }
                    }
                }
            }

            let frame = DeltaFrame2d {
                world_kind: WorldKind::World2d,
                quant: self.quant,
                base_tick,
                target_tick,
                bodies,
                removed_bodies,
            };
            encode_delta_2d(&frame, out)?;
            self.baseline = next_baseline;
            self.last_tick = target_tick;
            self.initialized = true;
            Ok(frame)
        }
    }

    impl Default for DeltaEncoder2d {
        fn default() -> Self {
            Self::new()
        }
    }

    /// Atomic `BARYXDLT` v1 decoder and applicator for [`World2d`].
    #[derive(Clone, Copy, Debug)]
    pub struct DeltaDecoder2d {
        limits: DeltaLimits,
        missing_policy: MissingBodyPolicy,
    }

    impl Default for DeltaDecoder2d {
        fn default() -> Self {
            Self::new()
        }
    }

    impl DeltaDecoder2d {
        /// Creates a 2D delta decoder with default [`DeltaLimits`] and [`MissingBodyPolicy::Strict`].
        pub const fn new() -> Self {
            Self {
                limits: DeltaLimits {
                    max_bodies: 1 << 20,
                    max_removed: 1 << 20,
                    max_total_bytes: 16 << 20,
                },
                missing_policy: MissingBodyPolicy::Strict,
            }
        }

        /// Configures explicit defensive decode limits.
        pub const fn with_limits(mut self, limits: DeltaLimits) -> Self {
            self.limits = limits;
            self
        }

        /// Configures how unknown body handles in a delta frame are handled.
        pub const fn with_missing_body_policy(mut self, policy: MissingBodyPolicy) -> Self {
            self.missing_policy = policy;
            self
        }

        /// Authenticates and decodes `bytes`, then atomically applies all pose, velocity,
        /// lifecycle, and removal updates to `world`.
        ///
        /// If validation, BLAKE3 authentication, or any mutation fails, `world` is rolled back
        /// bit-for-bit to its prior snapshot.
        ///
        /// # Errors
        ///
        /// Returns [`PhysicsError::BinarySchema`] if the packet is not a `World2d` delta,
        /// [`PhysicsError::BinaryChecksum`] / [`PhysicsError::BinaryMalformed`] /
        /// [`PhysicsError::BinaryLimitExceeded`] on invalid wire data, or
        /// [`PhysicsError::InvalidHandle`] / [`PhysicsError::NonFinite`] /
        /// [`PhysicsError::InvalidParameter`] if any body mutation fails.
        pub fn apply_delta(
            &self,
            world: &mut World2d,
            bytes: &[u8],
        ) -> Result<DeltaFrame2d, PhysicsError> {
            self.apply_delta_with_checkpoint(world, bytes, &mut Default::default())
        }

        /// Authenticates and applies a packet with a reusable core checkpoint.
        /// Nonempty packets allocate the returned frame's owned vectors during decoding.
        /// Use [Self::apply_delta_with_checkpoint_into] to reuse those vectors across packets.
        ///
        /// # Errors
        ///
        /// Same as [Self::apply_delta].
        pub fn apply_delta_with_checkpoint(
            &self,
            world: &mut World2d,
            bytes: &[u8],
            checkpoint: &mut baryx_2d::CoreCheckpoint2d,
        ) -> Result<DeltaFrame2d, PhysicsError> {
            let frame = decode_delta_2d(bytes, self.limits)?;
            self.apply_frame_with_checkpoint(world, &frame, checkpoint)?;
            Ok(frame)
        }

        /// Authenticates and applies a packet, reusing both the checkpoint and the decoded
        /// frame's buffers. Pass the result of [Self::apply_delta_with_checkpoint] as
        /// scratch on subsequent ticks. Stable-size pose and velocity updates need no heap
        /// allocations after warmup. The contents of the frame are unspecified on error.
        ///
        /// # Errors
        ///
        /// Same as [Self::apply_delta].
        pub fn apply_delta_with_checkpoint_into(
            &self,
            world: &mut World2d,
            bytes: &[u8],
            checkpoint: &mut baryx_2d::CoreCheckpoint2d,
            frame: &mut DeltaFrame2d,
        ) -> Result<(), PhysicsError> {
            decode_into(bytes, self.limits, frame)?;
            self.apply_frame_with_checkpoint(world, frame, checkpoint)
        }

        fn apply_frame_with_checkpoint(
            &self,
            world: &mut World2d,
            frame: &DeltaFrame2d,
            checkpoint: &mut baryx_2d::CoreCheckpoint2d,
        ) -> Result<(), PhysicsError> {
            if frame.world_kind != WorldKind::World2d {
                return Err(PhysicsError::BinarySchema);
            }
            if frame.bodies.is_empty() && frame.removed_bodies.is_empty() {
                return Ok(());
            }

            world.try_core_transaction(checkpoint, |world| {
                for &id in &frame.removed_bodies {
                    if world.body_transform(id).is_some() {
                        world.destroy_body(id)?;
                    } else if self.missing_policy == MissingBodyPolicy::Strict {
                        return Err(PhysicsError::InvalidHandle);
                    }
                }

                // Pass 1: apply transforms & velocities.
                for b in &frame.bodies {
                    let Some(cur_tf) = world.body_transform(b.body_id) else {
                        if self.missing_policy == MissingBodyPolicy::Strict {
                            return Err(PhysicsError::InvalidHandle);
                        }
                        continue;
                    };
                    if b.position.is_some() || b.rotation.is_some() || b.flags.teleported {
                        let new_p = match b.position {
                            Some(dp) => {
                                dp.resolve_vec2(cur_tf.p, frame.quant.position_frac_bits)?
                            }
                            None => cur_tf.p,
                        };
                        let new_q = b.rotation.unwrap_or(cur_tf.q);
                        world.sync_body_transform(
                            b.body_id,
                            Transform2 { p: new_p, q: new_q },
                            b.flags.teleported,
                        )?;
                    }
                    if (b.linear_velocity.is_some() || b.angular_velocity.is_some())
                        && world.body_type(b.body_id) != Some(BodyType::Static)
                        && world.is_body_enabled(b.body_id) == Some(true)
                    {
                        let (cur_lin, cur_ang) =
                            world.body_velocity(b.body_id).unwrap_or((Vec2::ZERO, 0.0));
                        world.set_body_velocity(
                            b.body_id,
                            b.linear_velocity.unwrap_or(cur_lin),
                            b.angular_velocity.unwrap_or(cur_ang),
                        )?;
                    }
                }

                // Sleep can affect an entire island. Explicit wakes must win regardless of ID order.
                for b in &frame.bodies {
                    if b.flags.went_to_sleep
                        && world.is_body_enabled(b.body_id) == Some(true)
                        && world.body_type(b.body_id) == Some(BodyType::Dynamic)
                    {
                        world.set_body_sleeping(b.body_id, true)?;
                    }
                }
                for b in &frame.bodies {
                    if b.flags.woke_up && world.is_body_enabled(b.body_id) == Some(true) {
                        world.wake_body(b.body_id)?;
                    }
                }

                Ok(())
            })
        }
    }

    /// Hybrid `f64` 2D delta encoder (`World2dF64`).
    #[cfg(feature = "f64-world")]
    #[derive(Clone, Debug)]
    pub struct DeltaEncoder2dF64 {
        quant: DeltaQuantConfig,
        initialized: bool,
        last_tick: u64,
        baseline: BTreeMap<BodyId, Baseline2d>,
    }

    #[cfg(feature = "f64-world")]
    impl DeltaEncoder2dF64 {
        /// Creates a new `f64` 2D delta encoder with the validated quantization config.
        ///
        /// # Errors
        ///
        /// Returns [`PhysicsError::InvalidParameter`] if `quant` exceeds supported fractional-bit
        /// bounds.
        pub fn try_new(quant: DeltaQuantConfig) -> Result<Self, PhysicsError> {
            let mut quant = quant.validate()?;
            quant.quat_precision = QuatPrecision::Bits32;
            Ok(Self {
                quant,
                initialized: false,
                last_tick: 0,
                baseline: BTreeMap::new(),
            })
        }

        /// Creates a new `f64` 2D delta encoder with default quantization.
        pub fn new() -> Self {
            Self {
                quant: DeltaQuantConfig::default(),
                initialized: false,
                last_tick: 0,
                baseline: BTreeMap::new(),
            }
        }

        /// Active quantization configuration.
        pub fn quant(&self) -> DeltaQuantConfig {
            self.quant
        }

        /// Clears tracked baseline state (call after resetting or switching worlds).
        pub fn reset(&mut self) {
            self.initialized = false;
            self.last_tick = 0;
            self.baseline.clear();
        }

        /// Captures `world`'s authoritative `f64` body poses as baseline without emitting a frame.
        pub fn sync_baseline(&mut self, world: &baryx_2d::World2dF64) {
            self.baseline.clear();
            world.inner().visit_bodies(|id, _| {
                if let Some(tf) = world.body_transform_f64(id) {
                    let pose_only = world.body_type(id) == Some(BodyType::Static)
                        || world.is_body_enabled(id) != Some(true);
                    let (lin_vel, ang_vel) = if pose_only {
                        (Vec2::ZERO, 0.0)
                    } else {
                        let (lv, av) = world.inner().body_velocity(id).unwrap_or((Vec2::ZERO, 0.0));
                        (
                            quant_vec2(lv, self.quant.velocity_frac_bits),
                            quant_f32_canon(av, self.quant.velocity_frac_bits),
                        )
                    };
                    let awake = world.inner().is_body_awake(id).unwrap_or(false);
                    self.baseline.insert(
                        id,
                        Baseline2d {
                            pos: tf.p,
                            rot_bits: pack_rot2_u16(tf.q),
                            lin_vel,
                            ang_vel,
                            awake,
                            pose_only,
                        },
                    );
                }
            });
            self.last_tick = world.inner().step_index();
            self.initialized = true;
        }

        /// Encodes incremental `BARYXDLT` v1 delta bytes from `world`.
        ///
        /// # Errors
        ///
        /// Returns [`PhysicsError::InvalidParameter`] if `world.step_index()` moved backwards,
        /// [`PhysicsError::NonFinite`] or [`PhysicsError::CapacityExceeded`] on out-of-range
        /// quantization inputs, or propagates [`encode_delta_2d`] wire errors.
        pub fn encode_delta(
            &mut self,
            world: &baryx_2d::World2dF64,
            out: &mut Vec<u8>,
        ) -> Result<DeltaFrame2d, PhysicsError> {
            let target_tick = world.inner().step_index();
            if self.initialized && target_tick < self.last_tick {
                return Err(PhysicsError::InvalidParameter);
            }
            let base_tick = if self.initialized {
                self.last_tick
            } else {
                target_tick
            };

            let mut moved_flags: BTreeMap<BodyId, (bool, bool, bool)> = BTreeMap::new();
            if !self.initialized || target_tick > self.last_tick {
                for m in world.moved_bodies_f64() {
                    moved_flags.insert(m.body_id, (m.fell_asleep, m.woke_up, m.teleported));
                }
            }

            let mut live: BTreeMap<BodyId, baryx_2d::WorldTransform2F64> = BTreeMap::new();
            world.inner().visit_bodies(|id, _| {
                if let Some(tf) = world.body_transform_f64(id) {
                    live.insert(id, tf);
                }
            });

            let mut removed_bodies = Vec::new();
            for &id in self.baseline.keys() {
                if !live.contains_key(&id) {
                    removed_bodies.push(id);
                }
            }

            let mut bodies = Vec::new();
            let mut next_baseline = self.baseline.clone();
            for &id in &removed_bodies {
                next_baseline.remove(&id);
            }

            for (&id, &tf) in &live {
                let rot_bits = pack_rot2_u16(tf.q);
                let (lin_vel, ang_vel) =
                    world.inner().body_velocity(id).unwrap_or((Vec2::ZERO, 0.0));
                let awake = world.inner().is_body_awake(id).unwrap_or(false);
                let body_type = world.body_type(id);
                let pose_only =
                    body_type == Some(BodyType::Static) || world.is_body_enabled(id) != Some(true);
                let is_dynamic = body_type == Some(BodyType::Dynamic) && !pose_only;
                let (q_lin, q_ang) = if pose_only {
                    (Vec2::ZERO, 0.0)
                } else {
                    (
                        checked_quant_vec2(lin_vel, self.quant.velocity_frac_bits)?,
                        checked_quantize_dyadic_f32_canonical(
                            ang_vel,
                            self.quant.velocity_frac_bits,
                        )?,
                    )
                };
                let (moved_sleep, moved_wake, teleported) =
                    moved_flags.get(&id).copied().unwrap_or_default();

                match self.baseline.get(&id).copied() {
                    None => {
                        let qpos =
                            DeltaPosition2d::absolute_dvec2(tf.p, self.quant.position_frac_bits)?;
                        let resolved =
                            qpos.resolve_dvec2(DVec2::ZERO, self.quant.position_frac_bits)?;
                        let went_to_sleep = is_dynamic && !awake;
                        bodies.push(BodyDelta2d {
                            body_id: id,
                            position: Some(qpos),
                            rotation: Some(tf.q),
                            linear_velocity: (!pose_only).then_some(q_lin),
                            angular_velocity: (!pose_only).then_some(q_ang),
                            flags: BodyDeltaFlags {
                                went_to_sleep,
                                woke_up: is_dynamic && awake && moved_wake,
                                teleported,
                            },
                        });
                        next_baseline.insert(
                            id,
                            Baseline2d {
                                pos: resolved,
                                rot_bits,
                                lin_vel: q_lin,
                                ang_vel: q_ang,
                                awake,
                                pose_only,
                            },
                        );
                    }
                    Some(prev) => {
                        let woke_up = is_dynamic && awake && (moved_wake || !prev.awake);
                        let pos_delta = DeltaPosition2d::relative_dvec2(
                            prev.pos,
                            tf.p,
                            self.quant.position_frac_bits,
                        )?;
                        let pos_changed = !matches!(pos_delta, DeltaPosition2d::Relative([0, 0]));
                        let rot_changed = rot_bits != prev.rot_bits;
                        let lin_changed =
                            !pose_only && (prev.pose_only || !vec2_bits_eq(q_lin, prev.lin_vel));
                        let ang_changed =
                            !pose_only && (prev.pose_only || !f32_bits_eq(q_ang, prev.ang_vel));
                        let went_to_sleep = is_dynamic && !awake;
                        let sleep_event = went_to_sleep && (prev.awake || moved_sleep);
                        let changed = pos_changed || rot_changed || lin_changed || ang_changed;
                        if changed || sleep_event || woke_up || teleported {
                            let resolved_pos = if pos_changed {
                                pos_delta.resolve_dvec2(prev.pos, self.quant.position_frac_bits)?
                            } else {
                                prev.pos
                            };
                            bodies.push(BodyDelta2d {
                                body_id: id,
                                position: pos_changed.then_some(pos_delta),
                                rotation: rot_changed.then_some(tf.q),
                                linear_velocity: lin_changed.then_some(q_lin),
                                angular_velocity: ang_changed.then_some(q_ang),
                                flags: BodyDeltaFlags {
                                    went_to_sleep,
                                    woke_up,
                                    teleported,
                                },
                            });
                            next_baseline.insert(
                                id,
                                Baseline2d {
                                    pos: resolved_pos,
                                    rot_bits: if rot_changed { rot_bits } else { prev.rot_bits },
                                    lin_vel: if lin_changed { q_lin } else { prev.lin_vel },
                                    ang_vel: if ang_changed { q_ang } else { prev.ang_vel },
                                    awake,
                                    pose_only,
                                },
                            );
                        } else if pose_only && !prev.pose_only {
                            // A silent disable still requires both velocities on reactivation.
                            next_baseline.insert(
                                id,
                                Baseline2d {
                                    pose_only,
                                    awake,
                                    ..prev
                                },
                            );
                        }
                    }
                }
            }

            let frame = DeltaFrame2d {
                world_kind: WorldKind::World2dF64,
                quant: self.quant,
                base_tick,
                target_tick,
                bodies,
                removed_bodies,
            };
            encode_delta_2d(&frame, out)?;
            self.baseline = next_baseline;
            self.last_tick = target_tick;
            self.initialized = true;
            Ok(frame)
        }
    }

    #[cfg(feature = "f64-world")]
    impl Default for DeltaEncoder2dF64 {
        fn default() -> Self {
            Self::new()
        }
    }

    /// Atomic `BARYXDLT` v1 decoder and applicator for [`baryx_2d::World2dF64`].
    #[cfg(feature = "f64-world")]
    #[derive(Clone, Copy, Debug)]
    pub struct DeltaDecoder2dF64 {
        limits: DeltaLimits,
        missing_policy: MissingBodyPolicy,
    }

    #[cfg(feature = "f64-world")]
    impl Default for DeltaDecoder2dF64 {
        fn default() -> Self {
            Self::new()
        }
    }

    #[cfg(feature = "f64-world")]
    impl DeltaDecoder2dF64 {
        /// Creates a hybrid `f64` 2D delta decoder with default limits and strict handle checks.
        pub const fn new() -> Self {
            Self {
                limits: DeltaLimits {
                    max_bodies: 1 << 20,
                    max_removed: 1 << 20,
                    max_total_bytes: 16 << 20,
                },
                missing_policy: MissingBodyPolicy::Strict,
            }
        }

        /// Configures explicit defensive decode limits.
        pub const fn with_limits(mut self, limits: DeltaLimits) -> Self {
            self.limits = limits;
            self
        }

        /// Configures unknown-handle policy.
        pub const fn with_missing_body_policy(mut self, policy: MissingBodyPolicy) -> Self {
            self.missing_policy = policy;
            self
        }

        /// Authenticates, decodes, and atomically applies `bytes` to a [`baryx_2d::World2dF64`].
        ///
        /// # Errors
        ///
        /// Returns [`PhysicsError::BinarySchema`] if the packet is not a `World2dF64` delta,
        /// decode / checksum / limit errors on corrupt wire data, or body mutation errors while
        /// rolling `world` back bit-for-bit on failure.
        pub fn apply_delta(
            &self,
            world: &mut baryx_2d::World2dF64,
            bytes: &[u8],
        ) -> Result<DeltaFrame2d, PhysicsError> {
            self.apply_delta_with_checkpoint(world, bytes, &mut Default::default())
        }

        /// Authenticates and applies a packet with a reusable core checkpoint.
        /// Nonempty packets allocate the returned frame's owned vectors during decoding.
        /// Use [Self::apply_delta_with_checkpoint_into] to reuse those vectors across packets.
        ///
        /// # Errors
        ///
        /// Same as [Self::apply_delta].
        pub fn apply_delta_with_checkpoint(
            &self,
            world: &mut baryx_2d::World2dF64,
            bytes: &[u8],
            checkpoint: &mut baryx_2d::CoreCheckpoint2dF64,
        ) -> Result<DeltaFrame2dF64, PhysicsError> {
            let frame = decode_delta_2d(bytes, self.limits)?;
            self.apply_frame_with_checkpoint(world, &frame, checkpoint)?;
            Ok(frame)
        }

        /// Authenticates and applies a packet, reusing both the checkpoint and the decoded
        /// frame's buffers. Pass the result of [Self::apply_delta_with_checkpoint] as
        /// scratch on subsequent ticks. Stable-size pose and velocity updates need no heap
        /// allocations after warmup. The contents of the frame are unspecified on error.
        ///
        /// # Errors
        ///
        /// Same as [Self::apply_delta].
        pub fn apply_delta_with_checkpoint_into(
            &self,
            world: &mut baryx_2d::World2dF64,
            bytes: &[u8],
            checkpoint: &mut baryx_2d::CoreCheckpoint2dF64,
            frame: &mut DeltaFrame2dF64,
        ) -> Result<(), PhysicsError> {
            decode_into(bytes, self.limits, frame)?;
            self.apply_frame_with_checkpoint(world, frame, checkpoint)
        }

        fn apply_frame_with_checkpoint(
            &self,
            world: &mut baryx_2d::World2dF64,
            frame: &DeltaFrame2dF64,
            checkpoint: &mut baryx_2d::CoreCheckpoint2dF64,
        ) -> Result<(), PhysicsError> {
            if frame.world_kind != WorldKind::World2dF64 {
                return Err(PhysicsError::BinarySchema);
            }
            if frame.bodies.is_empty() && frame.removed_bodies.is_empty() {
                return Ok(());
            }

            world.try_core_transaction(checkpoint, |world| {
                for &id in &frame.removed_bodies {
                    if world.body_transform_f64(id).is_some() {
                        world.destroy_body(id)?;
                    } else if self.missing_policy == MissingBodyPolicy::Strict {
                        return Err(PhysicsError::InvalidHandle);
                    }
                }
                for b in &frame.bodies {
                    let Some(cur_tf) = world.body_transform_f64(b.body_id) else {
                        if self.missing_policy == MissingBodyPolicy::Strict {
                            return Err(PhysicsError::InvalidHandle);
                        }
                        continue;
                    };
                    if b.position.is_some() || b.rotation.is_some() || b.flags.teleported {
                        let new_p = match b.position {
                            Some(dp) => {
                                dp.resolve_dvec2(cur_tf.p, frame.quant.position_frac_bits)?
                            }
                            None => cur_tf.p,
                        };
                        let new_q = b.rotation.unwrap_or(cur_tf.q);
                        world.sync_body_transform_f64(
                            b.body_id,
                            baryx_2d::WorldTransform2F64 { p: new_p, q: new_q },
                            b.flags.teleported,
                        )?;
                    }
                    if (b.linear_velocity.is_some() || b.angular_velocity.is_some())
                        && world.body_type(b.body_id) != Some(BodyType::Static)
                        && world.is_body_enabled(b.body_id) == Some(true)
                    {
                        let (cur_lin, cur_ang) = world
                            .inner()
                            .body_velocity(b.body_id)
                            .unwrap_or((Vec2::ZERO, 0.0));
                        world.set_body_velocity(
                            b.body_id,
                            b.linear_velocity.unwrap_or(cur_lin),
                            b.angular_velocity.unwrap_or(cur_ang),
                        )?;
                    }
                }
                // Sleep can affect an entire island. Explicit wakes must win regardless of ID order.
                for b in &frame.bodies {
                    if b.flags.went_to_sleep
                        && world.is_body_enabled(b.body_id) == Some(true)
                        && world.body_type(b.body_id) == Some(BodyType::Dynamic)
                    {
                        world.set_body_sleeping(b.body_id, true)?;
                    }
                }
                for b in &frame.bodies {
                    if b.flags.woke_up && world.is_body_enabled(b.body_id) == Some(true) {
                        world.wake_body(b.body_id)?;
                    }
                }
                Ok(())
            })
        }
    }
}

#[cfg(feature = "2d")]
pub use d2_delta::{DeltaDecoder2d, DeltaEncoder2d};
#[cfg(all(feature = "2d", feature = "f64-world"))]
pub use d2_delta::{DeltaDecoder2dF64, DeltaEncoder2dF64};

/// Hybrid 2D frames share the same wire representation and carry the world kind explicitly.
#[cfg(all(feature = "2d", feature = "f64-world"))]
pub type DeltaFrame2dF64 = DeltaFrame2d;

#[cfg(feature = "3d")]
mod d3_delta {
    use super::shared::{checked_quantize_dyadic_f32_canonical, f32_bits_eq, quant_f32_canon};
    use super::*;
    use alloc::{collections::BTreeMap, vec::Vec};
    use baryx_3d::{
        BodyId, BodyPose3d, BodyType, CoreCheckpoint3d, DVec3, Vec3, World3dCore, WorldPos3,
    };
    use baryx_foundation::binary::WorldKind;
    use baryx_foundation::error::PhysicsError;
    use core::marker::PhantomData;

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Baseline3d {
        pos: DVec3,
        rot: DeltaRotation3d,
        lin_vel: Vec3,
        ang_vel: Vec3,
        awake: bool,
        pose_only: bool,
    }

    #[inline]
    const fn is_f64_pos3<P: WorldPos3>() -> bool {
        core::mem::size_of::<P>() == core::mem::size_of::<DVec3>()
    }

    #[inline]
    const fn world_kind_3d<P: WorldPos3>() -> WorldKind {
        if is_f64_pos3::<P>() {
            WorldKind::World3dF64
        } else {
            WorldKind::World3d
        }
    }

    #[inline]
    fn resolve_pos3_for_baseline<P: WorldPos3>(
        dp: DeltaPosition3d,
        base_d: DVec3,
        frac_bits: u8,
    ) -> Result<DVec3, PhysicsError> {
        if is_f64_pos3::<P>() {
            dp.resolve_dvec3(base_d, frac_bits)
        } else {
            let rv = dp.resolve_vec3(
                Vec3::new(base_d.x as f32, base_d.y as f32, base_d.z as f32),
                frac_bits,
            )?;
            Ok(DVec3::new(
                f64::from(rv.x),
                f64::from(rv.y),
                f64::from(rv.z),
            ))
        }
    }

    #[inline]
    fn resolve_pos3_for_world<P: WorldPos3>(
        dp: DeltaPosition3d,
        cur: P,
        frac_bits: u8,
    ) -> Result<P, PhysicsError> {
        if is_f64_pos3::<P>() {
            Ok(P::from_dvec3(dp.resolve_dvec3(cur.to_dvec3(), frac_bits)?))
        } else {
            let rv = dp.resolve_vec3(cur.sub_to_f32(P::default()), frac_bits)?;
            Ok(P::from_dvec3(rv.to_dvec3()))
        }
    }

    #[inline]
    fn quant_vec3(v: Vec3, frac_bits: u8) -> Vec3 {
        Vec3::new(
            quant_f32_canon(v.x, frac_bits),
            quant_f32_canon(v.y, frac_bits),
            quant_f32_canon(v.z, frac_bits),
        )
    }

    #[inline]
    fn checked_quant_vec3(v: Vec3, frac_bits: u8) -> Result<Vec3, PhysicsError> {
        Ok(Vec3::new(
            checked_quantize_dyadic_f32_canonical(v.x, frac_bits)?,
            checked_quantize_dyadic_f32_canonical(v.y, frac_bits)?,
            checked_quantize_dyadic_f32_canonical(v.z, frac_bits)?,
        ))
    }

    #[inline]
    fn vec3_bits_eq(a: Vec3, b: Vec3) -> bool {
        f32_bits_eq(a.x, b.x) && f32_bits_eq(a.y, b.y) && f32_bits_eq(a.z, b.z)
    }

    /// Stateful incremental `BARYXDLT` v1 encoder for [`World3dCore<P>`].
    #[derive(Clone, Debug)]
    pub struct DeltaEncoder3dCore<P: WorldPos3> {
        quant: DeltaQuantConfig,
        initialized: bool,
        last_tick: u64,
        baseline: BTreeMap<BodyId, Baseline3d>,
        _pos: PhantomData<P>,
    }

    /// Single-precision (`Vec3`) 3D delta encoder for [`baryx_3d::World3d`].
    pub type DeltaEncoder3d = DeltaEncoder3dCore<Vec3>;

    /// Hybrid double-precision (`DVec3`) 3D delta encoder for [`baryx_3d::World3dF64`].
    #[cfg(feature = "f64-world")]
    pub type DeltaEncoder3dF64 = DeltaEncoder3dCore<DVec3>;

    impl<P: WorldPos3> DeltaEncoder3dCore<P> {
        /// Creates a new 3D delta encoder with validated quantization settings.
        ///
        /// # Errors
        ///
        /// Returns [`PhysicsError::InvalidParameter`] if `quant.position_frac_bits` or
        /// `quant.velocity_frac_bits` exceeds [`MAX_POSITION_FRAC_BITS`] /
        /// [`MAX_VELOCITY_FRAC_BITS`].
        pub fn try_new(quant: DeltaQuantConfig) -> Result<Self, PhysicsError> {
            let quant = quant.validate()?;
            Ok(Self {
                quant,
                initialized: false,
                last_tick: 0,
                baseline: BTreeMap::new(),
                _pos: PhantomData,
            })
        }

        /// Creates a new 3D delta encoder with default quantization (`16` pos, `12` vel, `Bits32` quat).
        pub fn new() -> Self {
            Self {
                quant: DeltaQuantConfig::default(),
                initialized: false,
                last_tick: 0,
                baseline: BTreeMap::new(),
                _pos: PhantomData,
            }
        }

        /// Active quantization configuration.
        pub fn quant(&self) -> DeltaQuantConfig {
            self.quant
        }

        /// Clears tracked baseline state.
        pub fn reset(&mut self) {
            self.initialized = false;
            self.last_tick = 0;
            self.baseline.clear();
        }

        /// Rebase the baseline when both peers shift their 3D worlds by the same delta.
        ///
        /// # Errors
        ///
        /// Returns [`PhysicsError::NonFinite`] without mutation if the delta or any shifted position is non-finite.
        pub fn shift_origin(&mut self, delta: P) -> Result<(), PhysicsError> {
            let d = delta.to_dvec3();
            let shift = |p: DVec3| P::from_dvec3(p - d).to_dvec3();
            if !d.is_finite() || self.baseline.values().any(|b| !shift(b.pos).is_finite()) {
                return Err(PhysicsError::NonFinite);
            }
            for b in self.baseline.values_mut() {
                b.pos = shift(b.pos);
            }
            Ok(())
        }

        /// Captures `world`'s live body poses as the baseline without emitting a frame.
        pub fn sync_baseline(&mut self, world: &World3dCore<P>) {
            self.baseline.clear();
            world.visit_bodies(|id, pose| {
                if world.is_body_mounted(id) == Some(true) {
                    return;
                }
                let pose_only = world.body_type(id) == Some(BodyType::Static)
                    || world.is_body_enabled(id) != Some(true);
                let (lin_vel, ang_vel) = if pose_only {
                    (Vec3::ZERO, Vec3::ZERO)
                } else {
                    let (lv, av) = world.body_velocity(id).unwrap_or((Vec3::ZERO, Vec3::ZERO));
                    (
                        quant_vec3(lv, self.quant.velocity_frac_bits),
                        quant_vec3(av, self.quant.velocity_frac_bits),
                    )
                };
                let awake = world.is_body_awake(id).unwrap_or(false);
                if let Ok(rot) = DeltaRotation3d::from_quat(pose.q, self.quant.quat_precision) {
                    self.baseline.insert(
                        id,
                        Baseline3d {
                            pos: pose.p.to_dvec3(),
                            rot,
                            lin_vel,
                            ang_vel,
                            awake,
                            pose_only,
                        },
                    );
                }
            });
            self.last_tick = world.step_index();
            self.initialized = true;
        }

        /// Encodes incremental `BARYXDLT` v1 delta bytes from `world` relative to the tracked
        /// baseline.
        ///
        /// Updates the internal baseline atomically only after encoding succeeds.
        ///
        /// # Errors
        ///
        /// Returns [`PhysicsError::InvalidParameter`] if `world.step_index()` moved backwards
        /// relative to the tracked baseline, [`PhysicsError::NonFinite`] or
        /// [`PhysicsError::CapacityExceeded`] if any pose, rotation, or velocity exceeds
        /// quantization bounds, or propagates [`encode_delta_3d`] wire errors.
        pub fn encode_delta(
            &mut self,
            world: &World3dCore<P>,
            out: &mut Vec<u8>,
        ) -> Result<DeltaFrame3d, PhysicsError> {
            let target_tick = world.step_index();
            if self.initialized && target_tick < self.last_tick {
                return Err(PhysicsError::InvalidParameter);
            }
            let base_tick = if self.initialized {
                self.last_tick
            } else {
                target_tick
            };

            let mut moved_flags: BTreeMap<BodyId, (bool, bool, bool)> = BTreeMap::new();
            if !self.initialized || target_tick > self.last_tick {
                for m in world.moved_bodies() {
                    moved_flags.insert(m.body_id, (m.went_to_sleep, m.woke_up, m.teleported));
                }
            }

            let mut live: BTreeMap<BodyId, BodyPose3d<P>> = BTreeMap::new();
            world.visit_bodies(|id, pose| {
                if world.is_body_mounted(id) == Some(true) {
                    return;
                }
                live.insert(id, pose);
            });

            let mut removed_bodies = Vec::new();
            for &id in self.baseline.keys() {
                if !live.contains_key(&id) {
                    removed_bodies.push(id);
                }
            }

            let mut bodies = Vec::new();
            let mut next_baseline = self.baseline.clone();
            for &id in &removed_bodies {
                next_baseline.remove(&id);
            }

            for (&id, &pose) in &live {
                let pos_d = pose.p.to_dvec3();
                let packed_rot = DeltaRotation3d::from_quat(pose.q, self.quant.quat_precision)?;
                let (lin_vel, ang_vel) =
                    world.body_velocity(id).unwrap_or((Vec3::ZERO, Vec3::ZERO));
                let awake = world.is_body_awake(id).unwrap_or(false);
                let body_type = world.body_type(id);
                let pose_only =
                    body_type == Some(BodyType::Static) || world.is_body_enabled(id) != Some(true);
                let is_dynamic = body_type == Some(BodyType::Dynamic) && !pose_only;
                let (q_lin, q_ang) = if pose_only {
                    (Vec3::ZERO, Vec3::ZERO)
                } else {
                    (
                        checked_quant_vec3(lin_vel, self.quant.velocity_frac_bits)?,
                        checked_quant_vec3(ang_vel, self.quant.velocity_frac_bits)?,
                    )
                };
                let (moved_sleep, moved_wake, teleported) = moved_flags
                    .get(&id)
                    .copied()
                    .unwrap_or((false, false, false));

                match self.baseline.get(&id).copied() {
                    None => {
                        let qpos =
                            DeltaPosition3d::absolute_dvec3(pos_d, self.quant.position_frac_bits)?;
                        let resolved = resolve_pos3_for_baseline::<P>(
                            qpos,
                            DVec3::ZERO,
                            self.quant.position_frac_bits,
                        )?;
                        let went_to_sleep = is_dynamic && !awake;
                        let woke_up = is_dynamic && awake && moved_wake;
                        bodies.push(BodyDelta3d {
                            body_id: id,
                            position: Some(qpos),
                            rotation: Some(packed_rot),
                            linear_velocity: (!pose_only).then_some(q_lin),
                            angular_velocity: (!pose_only).then_some(q_ang),
                            flags: BodyDeltaFlags {
                                went_to_sleep,
                                woke_up,
                                teleported,
                            },
                        });
                        next_baseline.insert(
                            id,
                            Baseline3d {
                                pos: resolved,
                                rot: packed_rot,
                                lin_vel: q_lin,
                                ang_vel: q_ang,
                                awake,
                                pose_only,
                            },
                        );
                    }
                    Some(prev) => {
                        let woke_up = is_dynamic && awake && (moved_wake || !prev.awake);
                        let pos_delta = DeltaPosition3d::relative_dvec3(
                            prev.pos,
                            pos_d,
                            self.quant.position_frac_bits,
                        )?;
                        let pos_changed =
                            !matches!(pos_delta, DeltaPosition3d::Relative([0, 0, 0]));
                        let rot_changed = packed_rot != prev.rot;
                        // Disabled bodies have no velocity buffer. Synchronize both components
                        // on reactivation, even when they match the last enabled sample.
                        let lin_changed =
                            !pose_only && (prev.pose_only || !vec3_bits_eq(q_lin, prev.lin_vel));
                        let ang_changed =
                            !pose_only && (prev.pose_only || !vec3_bits_eq(q_ang, prev.ang_vel));
                        let went_to_sleep = is_dynamic && !awake;
                        let sleep_event = went_to_sleep && (prev.awake || moved_sleep);
                        let changed = pos_changed || rot_changed || lin_changed || ang_changed;
                        if changed || sleep_event || woke_up || teleported {
                            let resolved_pos = if pos_changed {
                                resolve_pos3_for_baseline::<P>(
                                    pos_delta,
                                    prev.pos,
                                    self.quant.position_frac_bits,
                                )?
                            } else {
                                prev.pos
                            };
                            bodies.push(BodyDelta3d {
                                body_id: id,
                                position: pos_changed.then_some(pos_delta),
                                rotation: rot_changed.then_some(packed_rot),
                                linear_velocity: lin_changed.then_some(q_lin),
                                angular_velocity: ang_changed.then_some(q_ang),
                                flags: BodyDeltaFlags {
                                    went_to_sleep,
                                    woke_up,
                                    teleported,
                                },
                            });
                            next_baseline.insert(
                                id,
                                Baseline3d {
                                    pos: resolved_pos,
                                    rot: if rot_changed { packed_rot } else { prev.rot },
                                    lin_vel: if lin_changed { q_lin } else { prev.lin_vel },
                                    ang_vel: if ang_changed { q_ang } else { prev.ang_vel },
                                    awake,
                                    pose_only,
                                },
                            );
                        } else if pose_only && !prev.pose_only {
                            next_baseline.insert(
                                id,
                                Baseline3d {
                                    pose_only,
                                    awake,
                                    ..prev
                                },
                            );
                        }
                    }
                }
            }

            let frame = DeltaFrame3d {
                world_kind: world_kind_3d::<P>(),
                quant: self.quant,
                base_tick,
                target_tick,
                bodies,
                removed_bodies,
            };
            encode_delta_3d(&frame, out)?;
            self.baseline = next_baseline;
            self.last_tick = target_tick;
            self.initialized = true;
            Ok(frame)
        }
    }

    impl<P: WorldPos3> Default for DeltaEncoder3dCore<P> {
        fn default() -> Self {
            Self::new()
        }
    }

    /// Atomic `BARYXDLT` v1 decoder and applicator for [`World3dCore<P>`].
    #[derive(Clone, Copy, Debug)]
    pub struct DeltaDecoder3dCore<P: WorldPos3> {
        limits: DeltaLimits,
        missing_policy: MissingBodyPolicy,
        _pos: PhantomData<P>,
    }

    /// Single-precision (`Vec3`) 3D delta decoder for [`baryx_3d::World3d`].
    pub type DeltaDecoder3d = DeltaDecoder3dCore<Vec3>;

    /// Hybrid double-precision (`DVec3`) 3D delta decoder for [`baryx_3d::World3dF64`].
    #[cfg(feature = "f64-world")]
    pub type DeltaDecoder3dF64 = DeltaDecoder3dCore<DVec3>;

    impl<P: WorldPos3> Default for DeltaDecoder3dCore<P> {
        fn default() -> Self {
            Self::new()
        }
    }

    impl<P: WorldPos3> DeltaDecoder3dCore<P> {
        /// Creates a 3D delta decoder with default [`DeltaLimits`] and [`MissingBodyPolicy::Strict`].
        pub const fn new() -> Self {
            Self {
                limits: DeltaLimits {
                    max_bodies: 1 << 20,
                    max_removed: 1 << 20,
                    max_total_bytes: 16 << 20,
                },
                missing_policy: MissingBodyPolicy::Strict,
                _pos: PhantomData,
            }
        }

        /// Configures explicit defensive decode limits.
        pub const fn with_limits(mut self, limits: DeltaLimits) -> Self {
            self.limits = limits;
            self
        }

        /// Configures how unknown body handles in a delta frame are handled.
        pub const fn with_missing_body_policy(mut self, policy: MissingBodyPolicy) -> Self {
            self.missing_policy = policy;
            self
        }

        /// Authenticates and decodes `bytes`, then atomically applies all pose, velocity,
        /// lifecycle, and removal updates to `world`.
        ///
        /// Allocates a transient [`CoreCheckpoint3d`] when the delta carries body updates or
        /// removals. For zero-allocation steady-state rollback reuse across ticks, prefer
        /// [`Self::apply_delta_with_checkpoint`].
        ///
        /// # Errors
        ///
        /// Returns [`PhysicsError::BinarySchema`] if the packet world kind does not match `P`,
        /// [`PhysicsError::BinaryChecksum`] / [`PhysicsError::BinaryMalformed`] /
        /// [`PhysicsError::BinaryLimitExceeded`] on invalid wire data, or
        /// [`PhysicsError::InvalidHandle`] / [`PhysicsError::NonFinite`] /
        /// [`PhysicsError::InvalidParameter`] if any body mutation fails (rolling `world` back
        /// bit-for-bit on error).
        pub fn apply_delta(
            &self,
            world: &mut World3dCore<P>,
            bytes: &[u8],
        ) -> Result<DeltaFrame3d, PhysicsError> {
            let mut checkpoint = CoreCheckpoint3d::default();
            self.apply_delta_with_checkpoint(world, bytes, &mut checkpoint)
        }

        /// Like [`Self::apply_delta`], reusing a caller-owned [`CoreCheckpoint3d`] undo buffer
        /// across ticks so steady-state atomic transactions avoid repeated checkpoint allocations.
        ///
        /// # Errors
        ///
        /// Same as [`Self::apply_delta`].
        pub fn apply_delta_with_checkpoint(
            &self,
            world: &mut World3dCore<P>,
            bytes: &[u8],
            checkpoint: &mut CoreCheckpoint3d<P>,
        ) -> Result<DeltaFrame3d, PhysicsError> {
            let frame = decode_delta_3d(bytes, self.limits)?;
            if frame.world_kind != world_kind_3d::<P>() {
                return Err(PhysicsError::BinarySchema);
            }
            if frame.bodies.is_empty() && frame.removed_bodies.is_empty() {
                return Ok(frame);
            }

            world.try_core_transaction(checkpoint, |world| {
                for &id in &frame.removed_bodies {
                    if world.body_transform(id).is_some() {
                        world.destroy_body(id)?;
                    } else if self.missing_policy == MissingBodyPolicy::Strict {
                        return Err(PhysicsError::InvalidHandle);
                    }
                }

                // Pass 1: apply transforms & velocities.
                for b in &frame.bodies {
                    let Some(cur_tf) = world.body_transform(b.body_id) else {
                        if self.missing_policy == MissingBodyPolicy::Strict {
                            return Err(PhysicsError::InvalidHandle);
                        }
                        continue;
                    };
                    if b.position.is_some() || b.rotation.is_some() || b.flags.teleported {
                        let new_p = match b.position {
                            Some(dp) => resolve_pos3_for_world(
                                dp,
                                cur_tf.p,
                                frame.quant.position_frac_bits,
                            )?,
                            None => cur_tf.p,
                        };
                        let new_q = b.rotation.map_or(cur_tf.q, DeltaRotation3d::to_quat);
                        world.sync_body_transform(b.body_id, new_p, new_q, b.flags.teleported)?;
                    }
                    if (b.linear_velocity.is_some() || b.angular_velocity.is_some())
                        && world.is_body_enabled(b.body_id) == Some(true)
                        && world.body_type(b.body_id) != Some(BodyType::Static)
                    {
                        let (cur_lin, cur_ang) = world
                            .body_velocity(b.body_id)
                            .unwrap_or((Vec3::ZERO, Vec3::ZERO));
                        world.set_body_velocity(
                            b.body_id,
                            b.linear_velocity.unwrap_or(cur_lin),
                            b.angular_velocity.unwrap_or(cur_ang),
                        )?;
                    }
                }

                // Sleep can affect an entire island. Explicit wakes must win regardless of ID order.
                for b in &frame.bodies {
                    if b.flags.went_to_sleep
                        && world.is_body_enabled(b.body_id) == Some(true)
                        && world.body_type(b.body_id) == Some(BodyType::Dynamic)
                    {
                        world.set_body_sleeping(b.body_id, true)?;
                    }
                }
                for b in &frame.bodies {
                    if b.flags.woke_up && world.is_body_enabled(b.body_id) == Some(true) {
                        world.wake_body(b.body_id)?;
                    }
                }

                Ok(())
            })?;
            Ok(frame)
        }
    }
}

#[cfg(feature = "3d")]
pub use d3_delta::{DeltaDecoder3d, DeltaDecoder3dCore, DeltaEncoder3d, DeltaEncoder3dCore};
#[cfg(all(feature = "3d", feature = "f64-world"))]
pub use d3_delta::{DeltaDecoder3dF64, DeltaEncoder3dF64};
