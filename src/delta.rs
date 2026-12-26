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
//! Hosts mirror enable/disable transitions separately. Disabled 3D bodies participate in pose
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

        /// Captures `world`'s current live body poses as the baseline without emitting a frame.
        pub fn sync_baseline(&mut self, world: &World2d) {
            self.baseline.clear();
            world.visit_bodies(|id, tf| {
                let is_static = world.body_type(id) == Some(BodyType::Static);
                let (lin_vel, ang_vel) = if is_static {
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
                    },
                );
            });
            self.last_tick = world.step_index();
            self.initialized = true;
        }

        /// Builds a [`DeltaFrame2d`] relative to the tracked baseline and encodes it into `out`.
        ///
        /// Updates the internal baseline atomically only after encoding succeeds.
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

            let mut moved_flags: BTreeMap<BodyId, (bool, bool)> = BTreeMap::new();
            for m in world.moved_bodies() {
                moved_flags.insert(m.body_id, (m.fell_asleep, m.teleported));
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
                let is_static = body_type == Some(BodyType::Static);
                let is_dynamic =
                    body_type == Some(BodyType::Dynamic) && world.is_body_enabled(id) == Some(true);
                let (q_lin, q_ang) = if is_static {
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
                let (moved_sleep, teleported) =
                    moved_flags.get(&id).copied().unwrap_or((false, false));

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
                            linear_velocity: (!is_static).then_some(q_lin),
                            angular_velocity: (!is_static).then_some(q_ang),
                            flags: BodyDeltaFlags {
                                went_to_sleep,
                                woke_up: false,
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
                            },
                        );
                    }
                    Some(prev) => {
                        let woke_up = is_dynamic && awake && !prev.awake;
                        let pos_delta = DeltaPosition2d::relative_dvec2(
                            prev.pos,
                            pos_d,
                            self.quant.position_frac_bits,
                        )?;
                        let pos_changed = !matches!(pos_delta, DeltaPosition2d::Relative([0, 0]));
                        let rot_changed = rot_bits != prev.rot_bits;
                        let lin_changed = !is_static && !vec2_bits_eq(q_lin, prev.lin_vel);
                        let ang_changed = !is_static && !f32_bits_eq(q_ang, prev.ang_vel);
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
        pub fn apply_delta(
            &self,
            world: &mut World2d,
            bytes: &[u8],
        ) -> Result<DeltaFrame2d, PhysicsError> {
            let frame = decode_delta_2d(bytes, self.limits)?;
            if frame.world_kind != WorldKind::World2d {
                return Err(PhysicsError::BinarySchema);
            }
            if frame.bodies.is_empty() && frame.removed_bodies.is_empty() {
                return Ok(frame);
            }

            world.try_sync_transaction(|world| -> Result<(), PhysicsError> {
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

                // Pass 2: apply sleep / wake transitions after all island poses & velocities settle.
                for b in &frame.bodies {
                    if world.body_transform(b.body_id).is_none() {
                        continue;
                    }
                    if b.flags.woke_up {
                        world.wake_body(b.body_id)?;
                    } else if b.flags.went_to_sleep
                        && world.body_type(b.body_id) == Some(BodyType::Dynamic)
                    {
                        world.set_body_sleeping(b.body_id, true)?;
                    }
                }

                Ok(())
            })?;
            Ok(frame)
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
                    let is_static = world.inner().body_type(id) == Some(BodyType::Static);
                    let (lin_vel, ang_vel) = if is_static {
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
                        },
                    );
                }
            });
            self.last_tick = world.inner().step_index();
            self.initialized = true;
        }

        /// Encodes incremental `BARYXDLT` v1 delta bytes from `world`.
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

            let mut moved_flags: BTreeMap<BodyId, (bool, bool)> = BTreeMap::new();
            for m in world.moved_bodies_f64() {
                moved_flags.insert(m.body_id, (m.fell_asleep, m.teleported));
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
                let body_type = world.inner().body_type(id);
                let is_static = body_type == Some(BodyType::Static);
                let is_dynamic =
                    body_type == Some(BodyType::Dynamic) && world.is_body_enabled(id) == Some(true);
                let (q_lin, q_ang) = if is_static {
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
                let (moved_sleep, teleported) =
                    moved_flags.get(&id).copied().unwrap_or((false, false));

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
                            linear_velocity: (!is_static).then_some(q_lin),
                            angular_velocity: (!is_static).then_some(q_ang),
                            flags: BodyDeltaFlags {
                                went_to_sleep,
                                woke_up: false,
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
                            },
                        );
                    }
                    Some(prev) => {
                        let woke_up = is_dynamic && awake && !prev.awake;
                        let pos_delta = DeltaPosition2d::relative_dvec2(
                            prev.pos,
                            tf.p,
                            self.quant.position_frac_bits,
                        )?;
                        let pos_changed = !matches!(pos_delta, DeltaPosition2d::Relative([0, 0]));
                        let rot_changed = rot_bits != prev.rot_bits;
                        let lin_changed = !is_static && !vec2_bits_eq(q_lin, prev.lin_vel);
                        let ang_changed = !is_static && !f32_bits_eq(q_ang, prev.ang_vel);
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
        pub fn apply_delta(
            &self,
            world: &mut baryx_2d::World2dF64,
            bytes: &[u8],
        ) -> Result<DeltaFrame2d, PhysicsError> {
            let frame = decode_delta_2d(bytes, self.limits)?;
            if frame.world_kind != WorldKind::World2dF64 {
                return Err(PhysicsError::BinarySchema);
            }
            if frame.bodies.is_empty() && frame.removed_bodies.is_empty() {
                return Ok(frame);
            }

            world.try_sync_transaction(|world| -> Result<(), PhysicsError> {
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
                        && world.inner().body_type(b.body_id) != Some(BodyType::Static)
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
                for b in &frame.bodies {
                    if world.body_transform_f64(b.body_id).is_none() {
                        continue;
                    }
                    if b.flags.woke_up {
                        world.wake_body(b.body_id)?;
                    } else if b.flags.went_to_sleep
                        && world.inner().body_type(b.body_id) == Some(BodyType::Dynamic)
                    {
                        world.set_body_sleeping(b.body_id, true)?;
                    }
                }
                Ok(())
            })?;
            Ok(frame)
        }
    }
}

#[cfg(feature = "2d")]
pub use d2_delta::{DeltaDecoder2d, DeltaEncoder2d};
#[cfg(all(feature = "2d", feature = "f64-world"))]
pub use d2_delta::{DeltaDecoder2dF64, DeltaEncoder2dF64};

#[cfg(feature = "3d")]
mod d3_delta {
    use super::shared::{checked_quantize_dyadic_f32_canonical, f32_bits_eq, quant_f32_canon};
    use super::*;
    use alloc::{collections::BTreeMap, vec::Vec};
    use baryx_3d::{BodyId, BodyPose3d, BodyType, DVec3, Vec3, World3d};
    use baryx_foundation::binary::WorldKind;
    use baryx_foundation::error::PhysicsError;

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

    /// Stateful incremental `BARYXDLT` v1 encoder for [`World3d`].
    #[derive(Clone, Debug)]
    pub struct DeltaEncoder3d {
        quant: DeltaQuantConfig,
        initialized: bool,
        last_tick: u64,
        baseline: BTreeMap<BodyId, Baseline3d>,
    }

    impl DeltaEncoder3d {
        /// Creates a new 3D delta encoder with validated quantization settings.
        pub fn try_new(quant: DeltaQuantConfig) -> Result<Self, PhysicsError> {
            let quant = quant.validate()?;
            Ok(Self {
                quant,
                initialized: false,
                last_tick: 0,
                baseline: BTreeMap::new(),
            })
        }

        /// Creates a new 3D delta encoder with default quantization (`16` pos, `12` vel, `Bits32` quat).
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

        /// Clears tracked baseline state.
        pub fn reset(&mut self) {
            self.initialized = false;
            self.last_tick = 0;
            self.baseline.clear();
        }

        /// Captures `world`'s live body poses as the baseline without emitting a frame.
        pub fn sync_baseline(&mut self, world: &World3d) {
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
                            pos: DVec3::new(
                                f64::from(pose.p.x),
                                f64::from(pose.p.y),
                                f64::from(pose.p.z),
                            ),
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

        /// Encodes incremental `BARYXDLT` v1 delta bytes from `world` relative to the tracked baseline.
        pub fn encode_delta(
            &mut self,
            world: &World3d,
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
            for m in world.moved_bodies() {
                moved_flags.insert(m.body_id, (m.went_to_sleep, m.woke_up, m.teleported));
            }

            let mut live: BTreeMap<BodyId, BodyPose3d<Vec3>> = BTreeMap::new();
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
                let pos_d = DVec3::new(
                    f64::from(pose.p.x),
                    f64::from(pose.p.y),
                    f64::from(pose.p.z),
                );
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
                        let resolved =
                            qpos.resolve_vec3(Vec3::ZERO, self.quant.position_frac_bits)?;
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
                                pos: DVec3::new(
                                    f64::from(resolved.x),
                                    f64::from(resolved.y),
                                    f64::from(resolved.z),
                                ),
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
                                let rv = pos_delta.resolve_vec3(
                                    Vec3::new(
                                        prev.pos.x as f32,
                                        prev.pos.y as f32,
                                        prev.pos.z as f32,
                                    ),
                                    self.quant.position_frac_bits,
                                )?;
                                DVec3::new(f64::from(rv.x), f64::from(rv.y), f64::from(rv.z))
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
                world_kind: WorldKind::World3d,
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

    impl Default for DeltaEncoder3d {
        fn default() -> Self {
            Self::new()
        }
    }

    /// Atomic `BARYXDLT` v1 decoder and applicator for [`World3d`].
    #[derive(Clone, Copy, Debug)]
    pub struct DeltaDecoder3d {
        limits: DeltaLimits,
        missing_policy: MissingBodyPolicy,
    }

    impl Default for DeltaDecoder3d {
        fn default() -> Self {
            Self::new()
        }
    }

    impl DeltaDecoder3d {
        /// Creates a 3D delta decoder with default [`DeltaLimits`] and [`MissingBodyPolicy::Strict`].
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
        pub fn apply_delta(
            &self,
            world: &mut World3d,
            bytes: &[u8],
        ) -> Result<DeltaFrame3d, PhysicsError> {
            let frame = decode_delta_3d(bytes, self.limits)?;
            if frame.world_kind != WorldKind::World3d {
                return Err(PhysicsError::BinarySchema);
            }
            if frame.bodies.is_empty() && frame.removed_bodies.is_empty() {
                return Ok(frame);
            }

            world.try_core_transaction(&mut Default::default(), |world| {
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
                                dp.resolve_vec3(cur_tf.p, frame.quant.position_frac_bits)?
                            }
                            None => cur_tf.p,
                        };
                        let new_q = b.rotation.map_or(cur_tf.q, DeltaRotation3d::to_quat);
                        world.sync_body_transform(b.body_id, new_p, new_q, b.flags.teleported)?;
                    }
                    if (b.linear_velocity.is_some() || b.angular_velocity.is_some())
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

                // Pass 2: apply sleep / wake transitions after all island poses & velocities settle.
                for b in &frame.bodies {
                    if world.body_transform(b.body_id).is_none() {
                        continue;
                    }
                    if b.flags.woke_up {
                        world.wake_body(b.body_id)?;
                    } else if b.flags.went_to_sleep
                        && world.body_type(b.body_id) == Some(BodyType::Dynamic)
                    {
                        world.set_body_sleeping(b.body_id, true)?;
                    }
                }

                Ok(())
            })?;
            Ok(frame)
        }
    }

    /// Hybrid `f64` 3D delta encoder (`World3dF64`).
    #[cfg(feature = "f64-world")]
    #[derive(Clone, Debug)]
    pub struct DeltaEncoder3dF64 {
        quant: DeltaQuantConfig,
        initialized: bool,
        last_tick: u64,
        baseline: BTreeMap<BodyId, Baseline3d>,
    }

    #[cfg(feature = "f64-world")]
    impl DeltaEncoder3dF64 {
        /// Creates a new hybrid `f64` 3D delta encoder with validated quantization settings.
        pub fn try_new(quant: DeltaQuantConfig) -> Result<Self, PhysicsError> {
            let quant = quant.validate()?;
            Ok(Self {
                quant,
                initialized: false,
                last_tick: 0,
                baseline: BTreeMap::new(),
            })
        }

        /// Creates a new hybrid `f64` 3D delta encoder with default quantization.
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

        /// Clears tracked baseline state.
        pub fn reset(&mut self) {
            self.initialized = false;
            self.last_tick = 0;
            self.baseline.clear();
        }

        /// Captures `world`'s authoritative `DVec3` body poses as baseline without emitting a frame.
        pub fn sync_baseline(&mut self, world: &baryx_3d::World3dF64) {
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
                            pos: pose.p,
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

        /// Encodes incremental `BARYXDLT` v1 delta bytes from `world`.
        pub fn encode_delta(
            &mut self,
            world: &baryx_3d::World3dF64,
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
            for m in world.moved_bodies() {
                moved_flags.insert(m.body_id, (m.went_to_sleep, m.woke_up, m.teleported));
            }

            let mut live: BTreeMap<BodyId, BodyPose3d<DVec3>> = BTreeMap::new();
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
                            DeltaPosition3d::absolute_dvec3(pose.p, self.quant.position_frac_bits)?;
                        let resolved =
                            qpos.resolve_dvec3(DVec3::ZERO, self.quant.position_frac_bits)?;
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
                            pose.p,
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
                                pos_delta.resolve_dvec3(prev.pos, self.quant.position_frac_bits)?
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
                world_kind: WorldKind::World3dF64,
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

    #[cfg(feature = "f64-world")]
    impl Default for DeltaEncoder3dF64 {
        fn default() -> Self {
            Self::new()
        }
    }

    /// Atomic `BARYXDLT` v1 decoder and applicator for [`baryx_3d::World3dF64`].
    #[cfg(feature = "f64-world")]
    #[derive(Clone, Copy, Debug)]
    pub struct DeltaDecoder3dF64 {
        limits: DeltaLimits,
        missing_policy: MissingBodyPolicy,
    }

    #[cfg(feature = "f64-world")]
    impl Default for DeltaDecoder3dF64 {
        fn default() -> Self {
            Self::new()
        }
    }

    #[cfg(feature = "f64-world")]
    impl DeltaDecoder3dF64 {
        /// Creates a hybrid `f64` 3D delta decoder with default limits and strict handle checks.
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

        /// Authenticates, decodes, and atomically applies `bytes` to a [`baryx_3d::World3dF64`].
        pub fn apply_delta(
            &self,
            world: &mut baryx_3d::World3dF64,
            bytes: &[u8],
        ) -> Result<DeltaFrame3d, PhysicsError> {
            let frame = decode_delta_3d(bytes, self.limits)?;
            if frame.world_kind != WorldKind::World3dF64 {
                return Err(PhysicsError::BinarySchema);
            }
            if frame.bodies.is_empty() && frame.removed_bodies.is_empty() {
                return Ok(frame);
            }

            world.try_core_transaction(&mut Default::default(), |world| {
                for &id in &frame.removed_bodies {
                    if world.body_transform(id).is_some() {
                        world.destroy_body(id)?;
                    } else if self.missing_policy == MissingBodyPolicy::Strict {
                        return Err(PhysicsError::InvalidHandle);
                    }
                }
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
                                dp.resolve_dvec3(cur_tf.p, frame.quant.position_frac_bits)?
                            }
                            None => cur_tf.p,
                        };
                        let new_q = b.rotation.map_or(cur_tf.q, DeltaRotation3d::to_quat);
                        world.sync_body_transform(b.body_id, new_p, new_q, b.flags.teleported)?;
                    }
                    if (b.linear_velocity.is_some() || b.angular_velocity.is_some())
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
                for b in &frame.bodies {
                    if world.body_transform(b.body_id).is_none() {
                        continue;
                    }
                    if b.flags.woke_up {
                        world.wake_body(b.body_id)?;
                    } else if b.flags.went_to_sleep
                        && world.body_type(b.body_id) == Some(BodyType::Dynamic)
                    {
                        world.set_body_sleeping(b.body_id, true)?;
                    }
                }
                Ok(())
            })?;
            Ok(frame)
        }
    }
}

#[cfg(feature = "3d")]
pub use d3_delta::{DeltaDecoder3d, DeltaEncoder3d};
#[cfg(all(feature = "3d", feature = "f64-world"))]
pub use d3_delta::{DeltaDecoder3dF64, DeltaEncoder3dF64};
