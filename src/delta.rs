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
    MAX_VELOCITY_FRAC_BITS, QuatPrecision, decode_delta_2d, decode_delta_2d_into, decode_delta_3d,
    decode_delta_3d_into, decode_delta_header, encode_delta_2d, encode_delta_2d_into,
    encode_delta_3d, encode_delta_3d_into, pack_rot2_u16, unpack_rot2_u16,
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
mod engine {
    use super::*;
    use alloc::vec::Vec;
    use baryx_core::solver_sets::BodyType;
    use baryx_foundation::{
        binary::{WorldKind, delta::checked_quantize_dyadic_f32_canonical},
        error::PhysicsError,
        id::BodyId,
    };
    use core::{fmt::Debug, marker::PhantomData};

    type Res<T = ()> = Result<T, PhysicsError>;

    impl MissingBodyPolicy {
        fn absent(self) -> Res {
            match self {
                Self::Strict => Err(PhysicsError::InvalidHandle),
                Self::IgnoreMissing => Ok(()),
            }
        }
    }

    // The marker is separate from the world so cloning an encoder never requires a Clone world.
    pub trait DeltaWorld: Copy + Debug {
        type World;
        type Checkpoint: Default;
        type Pos: Copy + Debug + Default;
        type Orientation;
        type Rot: Copy + Debug + PartialEq;
        type Linear: Copy + Debug + PartialEq + Default;
        type Angular: Copy + Debug + PartialEq + Default;
        type PositionDelta: Copy;
        type Frame: Default + Clone + Debug;
        const KIND: WorldKind;
        fn tick(w: &Self::World) -> u64;
        fn visit(w: &Self::World, f: impl FnMut(BodyId, Self::Pos, Self::Orientation));
        fn moves(w: &Self::World, out: &mut Vec<(BodyId, BodyDeltaFlags)>);
        fn sample(
            w: &Self::World,
            id: BodyId,
            pos: Self::Pos,
            rot: Self::Orientation,
            quant: DeltaQuantConfig,
            checked: bool,
        ) -> Res<Sample<Self>>;
        fn quantize_pos(pos: Self::Pos, bits: u8) -> Res<Self::Pos>;
        fn position(
            base: Option<Self::Pos>,
            pos: Self::Pos,
            bits: u8,
        ) -> Res<(Self::Pos, Option<Self::PositionDelta>)>;
        fn begin(frame: &mut Self::Frame, q: DeltaQuantConfig, base: u64, target: u64);
        fn remove(frame: &mut Self::Frame, id: BodyId);
        fn emit(frame: &mut Self::Frame, update: Update<Self>);
        fn write(frame: &Self::Frame, scratch: &mut Vec<u8>, out: &mut Vec<u8>) -> Res;
        fn decode(bytes: &[u8], limits: DeltaLimits, frame: &mut Self::Frame) -> Res;
        type Body;
        fn parts(frame: &Self::Frame) -> Res<(&[BodyId], &[Self::Body])>;
        fn flags(b: &Self::Body) -> (BodyId, BodyDeltaFlags);
        fn transaction(
            w: &mut Self::World,
            cp: &mut Self::Checkpoint,
            run: impl FnOnce(&mut Self::World) -> Res,
        ) -> Res;
        fn destroy(w: &mut Self::World, id: BodyId, policy: MissingBodyPolicy) -> Res;
        fn update(
            w: &mut Self::World,
            b: &Self::Body,
            frame: &Self::Frame,
            policy: MissingBodyPolicy,
        ) -> Res;
        fn sleep(w: &mut Self::World, id: BodyId, sleeping: bool) -> Res;
    }

    #[derive(Clone, Copy, Debug)]
    pub struct Sample<D: DeltaWorld> {
        pos: D::Pos,
        rot: D::Rot,
        linear: D::Linear,
        angular: D::Angular,
        awake: bool,
        pose_only: bool,
        dynamic: bool,
    }
    pub struct Update<D: DeltaWorld> {
        id: BodyId,
        position: Option<D::PositionDelta>,
        rotation: Option<D::Rot>,
        linear: Option<D::Linear>,
        angular: Option<D::Angular>,
        flags: BodyDeltaFlags,
    }

    #[derive(Clone, Debug)]
    struct Baselines<D: DeltaWorld> {
        quant: DeltaQuantConfig,
        tick: Option<u64>,
        committed: Vec<(BodyId, Sample<D>)>,
        staged: Vec<(BodyId, Sample<D>)>,
        moves: Vec<(BodyId, BodyDeltaFlags)>,
        packet: Vec<u8>,
    }

    impl<D: DeltaWorld> Baselines<D> {
        fn capture(&mut self, w: &D::World, checked: bool) -> Res {
            self.staged.clear();
            let mut status = Ok(());
            D::visit(w, |id, pos, rot| {
                if checked {
                    match D::sample(w, id, pos, rot, self.quant, true) {
                        Ok(sample) => self.staged.push((id, sample)),
                        Err(e) => status = Err(e),
                    }
                } else if let Ok(qpos) = D::quantize_pos(pos, self.quant.position_frac_bits)
                    && let Ok(sample) = D::sample(w, id, qpos, rot, self.quant, true)
                {
                    self.staged.push((id, sample));
                }
            });
            self.staged.sort_unstable_by_key(|v| v.0);
            status
        }
        fn commit(&mut self, tick: u64) {
            core::mem::swap(&mut self.committed, &mut self.staged);
            self.tick = Some(tick);
        }
        fn encode(&mut self, w: &D::World, out: &mut Vec<u8>, frame: &mut D::Frame) -> Res {
            let target = D::tick(w);
            let base = self.tick.unwrap_or(target);
            if target < base {
                return Err(PhysicsError::InvalidParameter);
            }
            self.capture(w, true)?;
            self.moves.clear();
            if self.tick != Some(target) {
                D::moves(w, &mut self.moves);
                self.moves.sort_unstable_by_key(|v| v.0);
            }
            D::begin(frame, self.quant, base, target);
            // Linear merge in handle order. Until the authenticated packet is complete, the
            // committed lattice positions and tick stay untouched, including on overflow.
            let mut old = self.committed.iter().copied().peekable();
            let mut events = self.moves.iter().copied().peekable();
            for (id, sample) in &mut self.staged {
                let id = *id;
                while let Some((removed, _)) = old.next_if(|v| v.0 < id) {
                    D::remove(frame, removed);
                }
                let prev = old.next_if(|v| v.0 == id).map(|v| v.1);
                let mut event = BodyDeltaFlags::default();
                while let Some((key, flags)) = events.next_if(|v| v.0 <= id) {
                    if key == id {
                        event = flags;
                    }
                }
                let (resolved, position) = D::position(
                    prev.map(|p| p.pos),
                    sample.pos,
                    self.quant.position_frac_bits,
                )?;
                sample.pos = resolved;
                let rotation = prev
                    .is_none_or(|p| p.rot != sample.rot)
                    .then_some(sample.rot);
                // Both velocities must be sent on reactivation, even after a silent disable.
                let linear = (!sample.pose_only
                    && prev.is_none_or(|p| p.pose_only || p.linear != sample.linear))
                .then_some(sample.linear);
                let angular = (!sample.pose_only
                    && prev.is_none_or(|p| p.pose_only || p.angular != sample.angular))
                .then_some(sample.angular);
                let went_to_sleep = sample.dynamic && !sample.awake;
                let woke_up = sample.dynamic
                    && sample.awake
                    && (event.woke_up || prev.is_some_and(|p| !p.awake));
                let sleep_event =
                    went_to_sleep && (event.went_to_sleep || prev.is_some_and(|p| p.awake));
                if position.is_some()
                    || rotation.is_some()
                    || linear.is_some()
                    || angular.is_some()
                    || sleep_event
                    || woke_up
                    || event.teleported
                {
                    D::emit(
                        frame,
                        Update {
                            id,
                            position,
                            rotation,
                            linear,
                            angular,
                            flags: BodyDeltaFlags {
                                went_to_sleep,
                                woke_up,
                                teleported: event.teleported,
                            },
                        },
                    );
                }
            }
            for (id, _) in old {
                D::remove(frame, id);
            }
            D::write(frame, &mut self.packet, out)?;
            self.commit(target);
            Ok(())
        }
    }

    /// Incremental encoder with reusable packet, frame and sorted baseline buffers.
    #[derive(Clone, Debug)]
    pub struct Encoder<D: DeltaWorld> {
        state: Baselines<D>,
        frame: D::Frame,
    }
    impl<D: DeltaWorld> Default for Encoder<D> {
        fn default() -> Self {
            Self {
                state: Baselines {
                    quant: Default::default(),
                    tick: None,
                    committed: Vec::new(),
                    staged: Vec::new(),
                    moves: Vec::new(),
                    packet: Vec::new(),
                },
                frame: Default::default(),
            }
        }
    }
    impl<D: DeltaWorld> Encoder<D> {
        /// Validates the lattice precision. Two-dimensional packets always use Bits32.
        pub fn try_new(quant: DeltaQuantConfig) -> Res<Self> {
            let mut encoder = Self::default();
            encoder.state.quant = quant.validate()?;
            if matches!(D::KIND, WorldKind::World2d | WorldKind::World2dF64) {
                encoder.state.quant.quat_precision = QuatPrecision::Bits32;
            }
            Ok(encoder)
        }
        /// Active quantization settings.
        pub fn quant(&self) -> DeltaQuantConfig {
            self.state.quant
        }
        /// Discards the baseline, retaining scratch capacity.
        pub fn reset(&mut self) {
            self.state.tick = None;
            self.state.committed.clear();
        }
        /// Samples a new baseline without emitting a packet. Unrepresentable samples are
        /// omitted so the next encode must validate and send them as absolute updates.
        pub fn sync_baseline(&mut self, world: &D::World) {
            let _ = self.state.capture(world, false);
            self.state.commit(D::tick(world));
        }
        /// Commits the next packet on success and borrows its frame until the next mutable use.
        /// Clone the frame to keep a snapshot or use [Self::encode_delta_into] for owned storage.
        pub fn encode_delta(&mut self, world: &D::World, out: &mut Vec<u8>) -> Res<&D::Frame> {
            self.state.encode(world, out, &mut self.frame)?;
            Ok(&self.frame)
        }
        /// Encodes into caller-owned buffers without allocating after warmup at stable sizes.
        /// Errors leave the baseline and output bytes intact. Frame scratch may be partial.
        pub fn encode_delta_into(
            &mut self,
            world: &D::World,
            out: &mut Vec<u8>,
            frame: &mut D::Frame,
        ) -> Res {
            self.state.encode(world, out, frame)
        }
    }

    /// Authenticated atomic delta applicator.
    #[derive(Clone, Copy, Debug)]
    pub struct Decoder<D> {
        limits: DeltaLimits,
        missing_policy: MissingBodyPolicy,
        marker: PhantomData<D>,
    }
    impl<D> Default for Decoder<D> {
        fn default() -> Self {
            Self::strict()
        }
    }
    impl<D> Decoder<D> {
        const fn strict() -> Self {
            Self {
                limits: DeltaLimits {
                    max_bodies: 1 << 20,
                    max_removed: 1 << 20,
                    max_total_bytes: 16 << 20,
                },
                missing_policy: MissingBodyPolicy::Strict,
                marker: PhantomData,
            }
        }
        /// Configures defensive decode limits.
        pub const fn with_limits(mut self, limits: DeltaLimits) -> Self {
            self.limits = limits;
            self
        }
        /// Configures the treatment of unknown handles.
        pub const fn with_missing_body_policy(mut self, policy: MissingBodyPolicy) -> Self {
            self.missing_policy = policy;
            self
        }
    }
    impl<D: DeltaWorld> Decoder<D> {
        /// Authenticates and applies a packet, rolling back on mutation errors.
        pub fn apply_delta(&self, world: &mut D::World, bytes: &[u8]) -> Res<D::Frame> {
            self.apply_delta_with_checkpoint(world, bytes, &mut Default::default())
        }
        /// Reuses checkpoint storage and returns an owned decoded frame.
        pub fn apply_delta_with_checkpoint(
            &self,
            world: &mut D::World,
            bytes: &[u8],
            checkpoint: &mut D::Checkpoint,
        ) -> Res<D::Frame> {
            let mut frame = Default::default();
            self.apply_delta_with_checkpoint_into(world, bytes, checkpoint, &mut frame)?;
            Ok(frame)
        }
        /// Reuses checkpoint and frame buffers. Frame contents are unspecified on error.
        pub fn apply_delta_with_checkpoint_into(
            &self,
            world: &mut D::World,
            bytes: &[u8],
            checkpoint: &mut D::Checkpoint,
            frame: &mut D::Frame,
        ) -> Res {
            D::decode(bytes, self.limits, frame)?;
            let (removed, bodies) = D::parts(frame)?;
            if removed.is_empty() && bodies.is_empty() {
                return Ok(());
            }
            D::transaction(world, checkpoint, |w| {
                for &id in removed {
                    D::destroy(w, id, self.missing_policy)?;
                }
                for body in bodies {
                    D::update(w, body, frame, self.missing_policy)?;
                }
                // Sleep affects whole islands. Explicit wakes must win regardless of ID order.
                for sleeping in [true, false] {
                    for body in bodies {
                        let (id, flags) = D::flags(body);
                        let requested = if sleeping {
                            flags.went_to_sleep
                        } else {
                            flags.woke_up
                        };
                        if requested {
                            D::sleep(w, id, sleeping)?;
                        }
                    }
                }
                Ok(())
            })
        }
    }

    trait Velocity: Sized {
        fn quantized(self, bits: u8, checked: bool) -> Res<Self>;
    }
    impl Velocity for f32 {
        fn quantized(self, bits: u8, checked: bool) -> Res<Self> {
            if checked {
                return checked_quantize_dyadic_f32_canonical(self, bits);
            }
            // sync_baseline is infallible. Retain handle membership even when the
            // next checked encode will reject an out-of-range velocity.
            use baryx_foundation::quant::{dequantize_dyadic_i64, quantize_dyadic_i64};
            let bits = u32::from(bits);
            Ok(dequantize_dyadic_i64(quantize_dyadic_i64(f64::from(self), bits), bits) as f32)
        }
    }
    macro_rules! vector_velocity {
        ($vec:ty, $($axis:ident),+) => {
            impl Velocity for $vec {
                fn quantized(self, bits: u8, checked:bool) -> Res<Self> {
                    Ok(Self::new($(self.$axis.quantized(bits,checked)?),+))
                }
            }
        };
    }

    macro_rules! world_adapter {
        ($frame:ident,$body:ident,$position:ident,$encode:ident,$decode:ident,$moves:ident,$sleep:ident,$pose:ident) => {
            type Frame = $frame;
            type Body = $body;
            type PositionDelta = $position;
            fn tick(w: &Self::World) -> u64 {
                w.step_index()
            }
            fn moves(w: &Self::World, out: &mut Vec<(BodyId, BodyDeltaFlags)>) {
                out.extend(w.$moves().iter().map(|m| {
                    (
                        m.body_id,
                        BodyDeltaFlags {
                            went_to_sleep: m.$sleep,
                            woke_up: m.woke_up,
                            teleported: m.teleported,
                        },
                    )
                }));
            }
            fn sample(
                w: &Self::World,
                id: BodyId,
                pos: Self::Pos,
                rot: Self::Orientation,
                q: DeltaQuantConfig,
                checked: bool,
            ) -> Res<Sample<Self>> {
                let kind = w.body_type(id);
                let pose_only =
                    kind == Some(BodyType::Static) || w.is_body_enabled(id) != Some(true);
                let (lv, av) = if pose_only {
                    Default::default()
                } else {
                    w.body_velocity(id).unwrap_or_default()
                };
                Ok(Sample {
                    pos,
                    rot: Self::pack(rot, q.quat_precision)?,
                    linear: lv.quantized(q.velocity_frac_bits, checked)?,
                    angular: av.quantized(q.velocity_frac_bits, checked)?,
                    awake: w.is_body_awake(id).unwrap_or(false),
                    pose_only,
                    dynamic: !pose_only && kind == Some(BodyType::Dynamic),
                })
            }
            fn begin(f: &mut Self::Frame, q: DeltaQuantConfig, base: u64, target: u64) {
                f.world_kind = Self::KIND;
                f.quant = q;
                f.base_tick = base;
                f.target_tick = target;
                f.bodies.clear();
                f.removed_bodies.clear();
            }
            fn remove(f: &mut Self::Frame, id: BodyId) {
                f.removed_bodies.push(id);
            }
            fn emit(f: &mut Self::Frame, b: Update<Self>) {
                f.bodies.push($body {
                    body_id: b.id,
                    position: b.position,
                    rotation: b.rotation.map(Self::unpack),
                    linear_velocity: b.linear,
                    angular_velocity: b.angular,
                    flags: b.flags,
                });
            }
            fn write(f: &Self::Frame, scratch: &mut Vec<u8>, out: &mut Vec<u8>) -> Res {
                $encode(f, scratch, out)
            }
            fn decode(bytes: &[u8], limits: DeltaLimits, f: &mut Self::Frame) -> Res {
                $decode(bytes, limits, f)
            }
            fn parts(f: &Self::Frame) -> Res<(&[BodyId], &[Self::Body])> {
                if f.world_kind != Self::KIND {
                    return Err(PhysicsError::BinarySchema);
                }
                Ok((&f.removed_bodies, &f.bodies))
            }
            fn flags(b: &Self::Body) -> (BodyId, BodyDeltaFlags) {
                (b.body_id, b.flags)
            }
            fn transaction(
                w: &mut Self::World,
                cp: &mut Self::Checkpoint,
                run: impl FnOnce(&mut Self::World) -> Res,
            ) -> Res {
                w.try_core_transaction(cp, run)
            }
            fn destroy(w: &mut Self::World, id: BodyId, policy: MissingBodyPolicy) -> Res {
                if w.$pose(id).is_none() {
                    return policy.absent();
                }
                w.destroy_body(id)
            }
            fn update(
                w: &mut Self::World,
                b: &Self::Body,
                f: &Self::Frame,
                policy: MissingBodyPolicy,
            ) -> Res {
                let id = b.body_id;
                let Some(tf) = w.$pose(id) else {
                    return policy.absent();
                };
                if b.position.is_some() || b.rotation.is_some() || b.flags.teleported {
                    Self::sync(w, b, tf, f.quant.position_frac_bits)?;
                }
                if (b.linear_velocity.is_some() || b.angular_velocity.is_some())
                    && w.is_body_enabled(id) == Some(true)
                    && w.body_type(id) != Some(BodyType::Static)
                {
                    let (lv, av) = w.body_velocity(id).unwrap_or_default();
                    w.set_body_velocity(
                        id,
                        b.linear_velocity.unwrap_or(lv),
                        b.angular_velocity.unwrap_or(av),
                    )?;
                }
                Ok(())
            }
            fn sleep(w: &mut Self::World, id: BodyId, sleeping: bool) -> Res {
                if w.is_body_enabled(id) == Some(true) {
                    if !sleeping {
                        w.wake_body(id)?;
                    } else if w.body_type(id) == Some(BodyType::Dynamic) {
                        w.set_body_sleeping(id, true)?;
                    }
                }
                Ok(())
            }
        };
    }

    #[cfg(feature = "2d")]
    mod two {
        use super::*;
        use baryx_2d::{CoreCheckpoint2d, Rot2, Transform2, Vec2, World2d};
        #[cfg(feature = "f64-world")]
        use baryx_2d::{CoreCheckpoint2dF64, World2dF64, WorldTransform2F64};
        #[cfg(feature = "f64-world")]
        use baryx_foundation::math::DVec2;
        vector_velocity!(Vec2, x, y);

        macro_rules! two_dimensional {
            ($marker:ident,$world:ident,$cp:ident,$pos:ident,$tf:ident,$moves:ident,$get:ident,$set:ident,$resolve:ident) => {
                #[derive(Clone, Copy, Debug)]
                pub struct $marker;
                impl $marker {
                    fn pack(r: Rot2, _: QuatPrecision) -> Res<u16> {
                        Ok(pack_rot2_u16(r))
                    }
                    fn unpack(bits: u16) -> Rot2 {
                        unpack_rot2_u16(bits)
                    }
                    fn sync(w: &mut $world, b: &BodyDelta2d, mut tf: $tf, bits: u8) -> Res {
                        if let Some(dp) = b.position {
                            tf.p = dp.$resolve(tf.p, bits)?;
                        }
                        tf.q = b.rotation.unwrap_or(tf.q);
                        w.$set(b.body_id, tf, b.flags.teleported)
                    }
                }
                impl DeltaWorld for $marker {
                    type World = $world;
                    type Checkpoint = $cp;
                    type Pos = $pos;
                    type Orientation = Rot2;
                    type Rot = u16;
                    type Linear = Vec2;
                    type Angular = f32;
                    const KIND: WorldKind = WorldKind::$world;
                    world_adapter!(
                        DeltaFrame2d,
                        BodyDelta2d,
                        DeltaPosition2d,
                        encode_delta_2d_into,
                        decode_delta_2d_into,
                        $moves,
                        fell_asleep,
                        $get
                    );
                    fn visit(w: &$world, mut f: impl FnMut(BodyId, $pos, Rot2)) {
                        w.visit_bodies(|id, tf| f(id, tf.p, tf.q));
                    }
                    fn quantize_pos(pos: $pos, bits: u8) -> Res<$pos> {
                        let dp = DeltaPosition2d::absolute_dvec2(pos.into(), bits)?;
                        dp.$resolve($pos::default(), bits)
                    }
                    fn position(
                        base: Option<$pos>,
                        pos: $pos,
                        bits: u8,
                    ) -> Res<($pos, Option<DeltaPosition2d>)> {
                        let dp = match base {
                            Some(p) => DeltaPosition2d::relative_dvec2(p.into(), pos.into(), bits)?,
                            None => DeltaPosition2d::absolute_dvec2(pos.into(), bits)?,
                        };
                        let p = base.unwrap_or_default();
                        if matches!(dp, DeltaPosition2d::Relative([0, 0])) {
                            Ok((p, None))
                        } else {
                            Ok((dp.$resolve(p, bits)?, Some(dp)))
                        }
                    }
                }
            };
        }
        two_dimensional!(
            Single,
            World2d,
            CoreCheckpoint2d,
            Vec2,
            Transform2,
            moved_bodies,
            body_transform,
            sync_body_transform,
            resolve_vec2
        );
        #[cfg(feature = "f64-world")]
        two_dimensional!(
            Double,
            World2dF64,
            CoreCheckpoint2dF64,
            DVec2,
            WorldTransform2F64,
            moved_bodies_f64,
            body_transform_f64,
            sync_body_transform_f64,
            resolve_dvec2
        );
        fn shift_baseline<D: DeltaWorld>(
            committed: &mut [(BodyId, Sample<D>)],
            delta: D::Pos,
        ) -> Res
        where
            D::Pos: baryx_2d::WorldPos2 + core::ops::Sub<Output = D::Pos> + core::ops::SubAssign,
        {
            use baryx_2d::WorldPos2;
            if !delta.to_dvec2().is_finite()
                || committed
                    .iter()
                    .any(|(_, s)| !(s.pos - delta).to_dvec2().is_finite())
            {
                return Err(PhysicsError::NonFinite);
            }
            for (_, s) in committed {
                s.pos -= delta;
            }
            Ok(())
        }
        /// Single-precision 2D encoder.
        pub type DeltaEncoder2d = Encoder<Single>;
        /// Single-precision 2D decoder.
        pub type DeltaDecoder2d = Decoder<Single>;
        impl DeltaEncoder2d {
            /// Creates an encoder using the default lattice.
            pub fn new() -> Self {
                Self::default()
            }
            /// Rebases the committed positions atomically after a shared origin shift.
            pub fn shift_origin(&mut self, delta: Vec2) -> Res {
                shift_baseline(&mut self.state.committed, delta)
            }
        }
        impl DeltaDecoder2d {
            /// Creates a strict decoder with default limits.
            pub const fn new() -> Self {
                Self::strict()
            }
        }
        /// Hybrid 2D encoder tracking authoritative world coordinates.
        #[cfg(feature = "f64-world")]
        pub type DeltaEncoder2dF64 = Encoder<Double>;
        /// Hybrid 2D decoder.
        #[cfg(feature = "f64-world")]
        pub type DeltaDecoder2dF64 = Decoder<Double>;
        #[cfg(feature = "f64-world")]
        impl DeltaEncoder2dF64 {
            /// Creates an encoder using the default lattice.
            pub fn new() -> Self {
                Self::default()
            }
            /// Rebases the committed positions atomically after a shared origin shift.
            pub fn shift_origin(&mut self, delta: DVec2) -> Res {
                shift_baseline(&mut self.state.committed, delta)
            }
        }
        #[cfg(feature = "f64-world")]
        impl DeltaDecoder2dF64 {
            /// Creates a strict decoder with default limits.
            pub const fn new() -> Self {
                Self::strict()
            }
        }
    }
    #[cfg(feature = "2d")]
    pub use two::{DeltaDecoder2d, DeltaEncoder2d};
    #[cfg(all(feature = "2d", feature = "f64-world"))]
    pub use two::{DeltaDecoder2dF64, DeltaEncoder2dF64};

    #[cfg(feature = "3d")]
    mod three {
        use super::*;
        #[cfg(feature = "f64-world")]
        use baryx_3d::DVec3;
        use baryx_3d::{BodyPose3d, CoreCheckpoint3d, Quat, Vec3, World3dCore, WorldPos3};
        vector_velocity!(Vec3, x, y, z);
        #[derive(Clone, Copy, Debug)]
        pub struct Three<P>(PhantomData<P>);
        impl<P: WorldPos3> Three<P> {
            fn pack(r: Quat, q: QuatPrecision) -> Res<DeltaRotation3d> {
                DeltaRotation3d::from_quat(r, q)
            }
            fn unpack(r: DeltaRotation3d) -> DeltaRotation3d {
                r
            }
            fn resolve(dp: DeltaPosition3d, p: P, bits: u8) -> Res<P> {
                if P::IS_F64 {
                    Ok(P::from_dvec3(dp.resolve_dvec3(p.to_dvec3(), bits)?))
                } else {
                    Ok(P::from_dvec3(
                        dp.resolve_vec3(p.sub_to_f32(P::default()), bits)?
                            .to_dvec3(),
                    ))
                }
            }
            fn sync(w: &mut World3dCore<P>, b: &BodyDelta3d, tf: BodyPose3d<P>, bits: u8) -> Res {
                let p = match b.position {
                    Some(dp) => Self::resolve(dp, tf.p, bits)?,
                    None => tf.p,
                };
                w.sync_body_transform(
                    b.body_id,
                    p,
                    b.rotation.map_or(tf.q, DeltaRotation3d::to_quat),
                    b.flags.teleported,
                )
            }
        }
        impl<P: WorldPos3> DeltaWorld for Three<P> {
            type World = World3dCore<P>;
            type Checkpoint = CoreCheckpoint3d<P>;
            type Pos = P;
            type Orientation = Quat;
            type Rot = DeltaRotation3d;
            type Linear = Vec3;
            type Angular = Vec3;
            const KIND: WorldKind = if P::IS_F64 {
                WorldKind::World3dF64
            } else {
                WorldKind::World3d
            };
            world_adapter!(
                DeltaFrame3d,
                BodyDelta3d,
                DeltaPosition3d,
                encode_delta_3d_into,
                decode_delta_3d_into,
                moved_bodies,
                went_to_sleep,
                body_transform
            );
            fn visit(w: &Self::World, mut f: impl FnMut(BodyId, P, Quat)) {
                w.visit_bodies(|id, tf| {
                    if w.is_body_mounted(id) != Some(true) {
                        f(id, tf.p, tf.q);
                    }
                });
            }
            fn quantize_pos(pos: P, bits: u8) -> Res<P> {
                let dp = DeltaPosition3d::absolute_dvec3(pos.to_dvec3(), bits)?;
                Self::resolve(dp, P::default(), bits)
            }
            fn position(base: Option<P>, pos: P, bits: u8) -> Res<(P, Option<DeltaPosition3d>)> {
                let dp = match base {
                    Some(p) => DeltaPosition3d::relative_dvec3(p.to_dvec3(), pos.to_dvec3(), bits)?,
                    None => DeltaPosition3d::absolute_dvec3(pos.to_dvec3(), bits)?,
                };
                let p = base.unwrap_or_default();
                if matches!(dp, DeltaPosition3d::Relative([0, 0, 0])) {
                    Ok((p, None))
                } else {
                    Ok((Self::resolve(dp, p, bits)?, Some(dp)))
                }
            }
        }
        /// 3D encoder specialized by world position precision.
        pub type DeltaEncoder3dCore<P> = Encoder<Three<P>>;
        /// 3D decoder specialized by world position precision.
        pub type DeltaDecoder3dCore<P> = Decoder<Three<P>>;
        /// Single-precision 3D encoder.
        pub type DeltaEncoder3d = DeltaEncoder3dCore<Vec3>;
        /// Single-precision 3D decoder.
        pub type DeltaDecoder3d = DeltaDecoder3dCore<Vec3>;
        /// Hybrid 3D encoder.
        #[cfg(feature = "f64-world")]
        pub type DeltaEncoder3dF64 = DeltaEncoder3dCore<DVec3>;
        /// Hybrid 3D decoder.
        #[cfg(feature = "f64-world")]
        pub type DeltaDecoder3dF64 = DeltaDecoder3dCore<DVec3>;
        impl<P: WorldPos3> DeltaEncoder3dCore<P> {
            /// Creates an encoder using the default lattice.
            pub fn new() -> Self {
                Self::default()
            }
            /// Rebases the committed positions atomically after a shared origin shift.
            pub fn shift_origin(&mut self, delta: P) -> Res {
                let d = delta.to_dvec3();
                let shift = |p: P| P::from_dvec3(p.to_dvec3() - d);
                if !d.is_finite()
                    || self
                        .state
                        .committed
                        .iter()
                        .any(|(_, s)| !shift(s.pos).to_dvec3().is_finite())
                {
                    return Err(PhysicsError::NonFinite);
                }
                for (_, s) in &mut self.state.committed {
                    s.pos = shift(s.pos);
                }
                Ok(())
            }
        }
        impl<P: WorldPos3> DeltaDecoder3dCore<P> {
            /// Creates a strict decoder with default limits.
            pub const fn new() -> Self {
                Self::strict()
            }
        }
    }
    #[cfg(feature = "3d")]
    pub use three::{DeltaDecoder3d, DeltaDecoder3dCore, DeltaEncoder3d, DeltaEncoder3dCore};
    #[cfg(all(feature = "3d", feature = "f64-world"))]
    pub use three::{DeltaDecoder3dF64, DeltaEncoder3dF64};
}
#[cfg(feature = "2d")]
pub use engine::{DeltaDecoder2d, DeltaEncoder2d};
#[cfg(all(feature = "2d", feature = "f64-world"))]
pub use engine::{DeltaDecoder2dF64, DeltaEncoder2dF64};
#[cfg(feature = "3d")]
pub use engine::{DeltaDecoder3d, DeltaDecoder3dCore, DeltaEncoder3d, DeltaEncoder3dCore};
#[cfg(all(feature = "3d", feature = "f64-world"))]
pub use engine::{DeltaDecoder3dF64, DeltaEncoder3dF64};
/// Both 2D precisions share the same lattice representation.
#[cfg(all(feature = "2d", feature = "f64-world"))]
pub type DeltaFrame2dF64 = DeltaFrame2d;
