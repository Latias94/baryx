//! Position precision and authoritative transforms for the shared simulation.
use super::*;
use baryx_foundation::{
    binary::BinaryLimits,
    math::{canonicalize_zero_f64, compensated_offset_2d, compensated_sum4_f64},
};
/// An authoritative coordinate and its unrounded translation residual.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct WidePosition2d {
    pub(super) hi: DVec2,
    pub(super) lo: DVec2,
}
impl From<DVec2> for WidePosition2d {
    fn from(hi: DVec2) -> Self {
        Self {
            hi,
            lo: DVec2::ZERO,
        }
    }
}
impl WidePosition2d {
    pub(super) fn shifted(self, delta: DVec2) -> Self {
        let (hi, lo) = translated(self.hi, self.lo, delta);
        Self { hi, lo }
    }
    pub(super) fn relative(self, anchor: Self) -> DVec2 {
        DVec2::new(
            compensated_sum4_f64(self.hi.x, -anchor.hi.x, self.lo.x, -anchor.lo.x),
            compensated_sum4_f64(self.hi.y, -anchor.hi.y, self.lo.y, -anchor.lo.y),
        )
    }
    pub(super) fn local(self, origin: DVec2) -> Vec2 {
        self.relative(origin.into()).sub_to_f32(DVec2::ZERO)
    }
}
/// The two poses travel with their respective residuals through solver set migrations.
#[derive(Clone, Copy, Default, Debug)]
pub struct PoseHistory2d {
    pub(super) current: WidePosition2d,
    pub(super) previous: WidePosition2d,
}
impl PoseHistory2d {
    pub(super) fn at(&self, previous: bool) -> WidePosition2d {
        if previous {
            self.previous
        } else {
            self.current
        }
    }
    pub(super) fn errors(&self) -> [DVec2; 2] {
        [self.current.lo, self.previous.lo]
    }
}
mod sealed {
    use super::*;
    pub trait Sealed: Sized {
        fn pose(
            local: Transform2,
            history: Option<&PoseHistory2d>,
            previous: bool,
        ) -> Self::Transform
        where
            Self: WorldPos2;
        fn center(local: Vec2, precise: impl FnOnce() -> DVec2) -> Self;
        fn sync(
            world: &mut World2dCore<Self>,
            id: BodyId,
            tf: Self::Transform,
            teleported: bool,
        ) -> Result<(), PhysicsError>
        where
            Self: WorldPos2;
        fn publish(world: &mut World2dCore<Self>)
        where
            Self: WorldPos2;
        fn translate(world: &mut World2dCore<Self>, delta: Self) -> Result<(), PhysicsError>
        where
            Self: WorldPos2;
        fn moved_bodies(world: &World2dCore<Self>) -> &[BodyMoveRecord2d<Self::Transform>]
        where
            Self: WorldPos2;
        fn snapshot_pose(snap: &World2dCoreSnapshot<Self>, id: BodyId) -> Option<Self::Transform>
        where
            Self: WorldPos2;
        fn reconcile(
            world: &mut World2dCore<Self>,
            id: BodyId,
            pose: Self::Transform,
            lin_vel: Vec2,
            ang_vel: f32,
            policy: ReconcilePolicy,
        ) -> Result<ReconcileOutcome, PhysicsError>
        where
            Self: WorldPos2;
        fn reconcile_exceeds_threshold(
            world: &World2dCore<Self>,
            id: BodyId,
            pose: Self::Transform,
            lin_vel: Vec2,
            ang_vel: f32,
            policy: ReconcilePolicy,
        ) -> Result<bool, PhysicsError>
        where
            Self: WorldPos2;
        fn set_body_target_transform(
            world: &mut World2dCore<Self>,
            id: BodyId,
            target: Self::Transform,
            dt: f32,
        ) -> Result<(), PhysicsError>
        where
            Self: WorldPos2;
        fn set_kinematic_target(
            world: &mut World2dCore<Self>,
            id: BodyId,
            p: Self,
            q: Rot2,
        ) -> Result<(), PhysicsError>
        where
            Self: WorldPos2;
        fn pending_kinematic_target(
            world: &World2dCore<Self>,
            id: BodyId,
        ) -> Option<Self::Transform>
        where
            Self: WorldPos2;
        fn apply_force_at_point(
            world: &mut World2dCore<Self>,
            id: BodyId,
            force: Vec2,
            point: Self,
        ) -> Result<(), PhysicsError>
        where
            Self: WorldPos2;
        fn overlap_point(
            world: &World2dCore<Self>,
            point: Self,
            filter: QueryFilter2d<'_>,
            out: &mut Vec<ShapeId>,
        ) -> Result<(), PhysicsError>
        where
            Self: WorldPos2;
        fn state_digest(
            world: &World2dCore<Self>,
            mode: DigestMode,
        ) -> Result<[u8; 32], PhysicsError>
        where
            Self: WorldPos2;
        fn encode_binary(
            world: &World2dCore<Self>,
            out: &mut Vec<u8>,
            registry: &CustomConstraintRegistry2d,
        ) -> Result<(), PhysicsError>
        where
            Self: WorldPos2;
        fn decode_binary(
            world: &mut World2dCore<Self>,
            bytes: &[u8],
            registry: &CustomConstraintRegistry2d,
            limits: BinaryLimits,
        ) -> Result<(), PhysicsError>
        where
            Self: WorldPos2;
    }
}
/// Sealed position types supported by the 2D solver. Velocities and rotations remain f32.
pub trait WorldPos2:
    sealed::Sealed
    + Into<DVec2>
    + core::ops::Sub<Output = Self>
    + Copy
    + Default
    + core::fmt::Debug
    + PartialEq
    + Send
    + Sync
    + 'static
{
    /// Additional position storage per solver row. Empty for local f32 positions.
    type History: Copy
        + Default
        + core::fmt::Debug
        + AsRef<[PoseHistory2d]>
        + AsMut<[PoseHistory2d]>
        + Send
        + Sync;
    /// Whether authoritative positions use double precision.
    const DOUBLE: bool;
    /// Whether world positions use f64 components.
    const IS_F64: bool = Self::DOUBLE;
    /// Convert an absolute double-precision position.
    fn from_dvec2(v: DVec2) -> Self;
    /// Add a local displacement in world precision.
    fn add_f32(self, delta: Vec2) -> Self;
    /// Narrow the difference after subtracting in world precision.
    fn sub_to_f32(self, origin: Self) -> Vec2;
    /// Assemble an authoritative pose.
    fn pose_from_parts(p: Self, q: Rot2) -> Self::Transform;
    /// Widen an absolute position.
    fn to_dvec2(self) -> DVec2;
    /// Split an authoritative transform into position and rotation.
    fn pose_parts(tf: Self::Transform) -> (Self, Rot2);
    /// Pose in the selected coordinate type.
    type Transform: Copy + Default + core::fmt::Debug + PartialEq + Send + Sync;
}
impl WorldPos2 for Vec2 {
    fn from_dvec2(v: DVec2) -> Self {
        v.sub_to_f32(DVec2::ZERO)
    }
    fn add_f32(self, delta: Vec2) -> Self {
        self + delta
    }
    fn sub_to_f32(self, origin: Self) -> Vec2 {
        self - origin
    }
    fn pose_from_parts(p: Self, q: Rot2) -> Self::Transform {
        Transform2 { p, q }
    }
    type History = [PoseHistory2d; 0];
    const DOUBLE: bool = false;
    fn to_dvec2(self) -> DVec2 {
        self.into()
    }
    fn pose_parts(tf: Self::Transform) -> (Self, Rot2) {
        (tf.p, tf.q)
    }
    type Transform = Transform2;
}
impl sealed::Sealed for Vec2 {
    fn pose(local: Transform2, _: Option<&PoseHistory2d>, _: bool) -> Transform2 {
        local
    }
    fn center(local: Vec2, _: impl FnOnce() -> DVec2) -> Self {
        local
    }
    fn sync(
        world: &mut World2d,
        id: BodyId,
        tf: Transform2,
        teleported: bool,
    ) -> Result<(), PhysicsError> {
        world.local_sync_body_transform(id, tf, None, teleported)
    }
    fn publish(_: &mut World2d) {}
    fn translate(world: &mut World2d, delta: Self) -> Result<(), PhysicsError> {
        world.shift_local(delta)
    }
    fn moved_bodies(world: &World2d) -> &[BodyMoveRecord2d<Transform2>] {
        &world.moved_bodies
    }
    fn snapshot_pose(snap: &World2dSnapshot, id: BodyId) -> Option<Transform2> {
        snap.f32_body_transform(id)
    }
    fn reconcile(
        world: &mut World2d,
        id: BodyId,
        pose: Transform2,
        lin_vel: Vec2,
        ang_vel: f32,
        policy: ReconcilePolicy,
    ) -> Result<ReconcileOutcome, PhysicsError> {
        world.reconcile_body_state_f32(id, pose, lin_vel, ang_vel, policy)
    }
    fn reconcile_exceeds_threshold(
        world: &World2d,
        id: BodyId,
        pose: Transform2,
        lin_vel: Vec2,
        ang_vel: f32,
        policy: ReconcilePolicy,
    ) -> Result<bool, PhysicsError> {
        world.reconcile_exceeds_threshold_f32(id, pose, lin_vel, ang_vel, policy)
    }
    fn set_body_target_transform(
        world: &mut World2d,
        id: BodyId,
        target: Transform2,
        dt: f32,
    ) -> Result<(), PhysicsError> {
        world.set_body_target_transform_f32(id, target, dt)
    }
    fn set_kinematic_target(
        world: &mut World2d,
        id: BodyId,
        p: Vec2,
        q: Rot2,
    ) -> Result<(), PhysicsError> {
        world.set_kinematic_target_f32(id, p, q)
    }
    fn pending_kinematic_target(world: &World2d, id: BodyId) -> Option<Transform2> {
        Some(world.target(id)?.local)
    }
    fn apply_force_at_point(
        world: &mut World2d,
        id: BodyId,
        force: Vec2,
        point: Vec2,
    ) -> Result<(), PhysicsError> {
        world.apply_force_at_point_f32(id, force, point)
    }
    fn overlap_point(
        world: &World2d,
        point: Vec2,
        filter: QueryFilter2d<'_>,
        out: &mut Vec<ShapeId>,
    ) -> Result<(), PhysicsError> {
        world.local_overlap_point_checked(point, filter, out)
    }
    fn state_digest(world: &World2d, mode: DigestMode) -> Result<[u8; 32], PhysicsError> {
        world.state_digest_f32(mode)
    }
    fn encode_binary(
        world: &World2d,
        out: &mut Vec<u8>,
        registry: &CustomConstraintRegistry2d,
    ) -> Result<(), PhysicsError> {
        world.encode_binary_f32(out, registry)
    }
    fn decode_binary(
        world: &mut World2d,
        bytes: &[u8],
        registry: &CustomConstraintRegistry2d,
        limits: BinaryLimits,
    ) -> Result<(), PhysicsError> {
        world.decode_binary_f32(bytes, registry, limits)
    }
}
#[cfg(feature = "f64-world")]
impl WorldPos2 for DVec2 {
    fn from_dvec2(v: DVec2) -> Self {
        v
    }
    fn add_f32(self, delta: Vec2) -> Self {
        self.offset(delta)
    }
    fn sub_to_f32(self, origin: Self) -> Vec2 {
        DVec2::sub_to_f32(self, origin)
    }
    fn pose_from_parts(p: Self, q: Rot2) -> Self::Transform {
        WorldTransform2F64 { p, q }
    }
    // The f32 specialization keeps the same accessors with zero storage.
    type History = [PoseHistory2d; 1];
    const DOUBLE: bool = true;
    fn to_dvec2(self) -> DVec2 {
        self
    }
    fn pose_parts(tf: Self::Transform) -> (Self, Rot2) {
        (tf.p, tf.q)
    }
    type Transform = WorldTransform2F64;
}
#[cfg(feature = "f64-world")]
impl sealed::Sealed for DVec2 {
    fn pose(
        local: Transform2,
        history: Option<&PoseHistory2d>,
        previous: bool,
    ) -> WorldTransform2F64 {
        WorldTransform2F64 {
            p: history.expect("hybrid pose").at(previous).hi,
            q: local.q,
        }
    }
    fn center(_: Vec2, precise: impl FnOnce() -> DVec2) -> Self {
        precise()
    }
    fn sync(
        world: &mut World2dF64,
        id: BodyId,
        tf: WorldTransform2F64,
        teleported: bool,
    ) -> Result<(), PhysicsError> {
        world.sync_body_transform_f64(id, tf, teleported)
    }
    fn publish(world: &mut World2dF64) {
        world.publish_moves_f64();
    }
    fn translate(world: &mut World2dF64, delta: Self) -> Result<(), PhysicsError> {
        world.change_frame(world.origin, delta)
    }
    fn moved_bodies(world: &World2dF64) -> &[BodyMoveRecord2d<WorldTransform2F64>] {
        &world.moves
    }
    fn snapshot_pose(snap: &World2dF64Snapshot, id: BodyId) -> Option<WorldTransform2F64> {
        snap.f64_body_transform(id)
    }
    fn reconcile(
        world: &mut World2dF64,
        id: BodyId,
        pose: WorldTransform2F64,
        lin_vel: Vec2,
        ang_vel: f32,
        policy: ReconcilePolicy,
    ) -> Result<ReconcileOutcome, PhysicsError> {
        world.reconcile_body_state_f64(id, pose, lin_vel, ang_vel, policy)
    }
    fn reconcile_exceeds_threshold(
        world: &World2dF64,
        id: BodyId,
        pose: WorldTransform2F64,
        lin_vel: Vec2,
        ang_vel: f32,
        policy: ReconcilePolicy,
    ) -> Result<bool, PhysicsError> {
        world.reconcile_exceeds_threshold_f64(id, pose, lin_vel, ang_vel, policy)
    }
    fn set_body_target_transform(
        world: &mut World2dF64,
        id: BodyId,
        target: WorldTransform2F64,
        dt: f32,
    ) -> Result<(), PhysicsError> {
        world.set_body_target_transform_f64(id, target, dt)
    }
    fn set_kinematic_target(
        world: &mut World2dF64,
        id: BodyId,
        p: DVec2,
        q: Rot2,
    ) -> Result<(), PhysicsError> {
        world.set_kinematic_target_f64(id, p, q)
    }
    fn pending_kinematic_target(world: &World2dF64, id: BodyId) -> Option<WorldTransform2F64> {
        let t = world.target(id)?;
        Some(WorldTransform2F64 {
            p: t.world,
            q: t.local.q,
        })
    }
    fn apply_force_at_point(
        world: &mut World2dF64,
        id: BodyId,
        force: Vec2,
        point: DVec2,
    ) -> Result<(), PhysicsError> {
        world.apply_force_at_point_f64(id, force, point)
    }
    fn overlap_point(
        world: &World2dF64,
        point: DVec2,
        filter: QueryFilter2d<'_>,
        out: &mut Vec<ShapeId>,
    ) -> Result<(), PhysicsError> {
        world.overlap_point_f64_checked(point, filter, out)
    }
    fn state_digest(world: &World2dF64, mode: DigestMode) -> Result<[u8; 32], PhysicsError> {
        world.state_digest_f64(mode)
    }
    fn encode_binary(
        world: &World2dF64,
        out: &mut Vec<u8>,
        registry: &CustomConstraintRegistry2d,
    ) -> Result<(), PhysicsError> {
        world.encode_binary_f64(out, registry)
    }
    fn decode_binary(
        world: &mut World2dF64,
        bytes: &[u8],
        registry: &CustomConstraintRegistry2d,
        limits: BinaryLimits,
    ) -> Result<(), PhysicsError> {
        world.decode_binary_f64(bytes, registry, limits)
    }
}
// Keep the absolute body and anchor separate until the fixture offset is known.
// Either pair of large terms can cancel, leaving the third term significant.
#[derive(Clone, Copy)]
pub(super) struct FixtureFrame {
    pub(super) body: Transform2,
    pub(super) precise: Option<(WidePosition2d, DVec2)>,
}
impl FixtureFrame {
    // Both frames may come from different instants, e.g. a pre-correction pose
    // paired with an unchanged support. Cancel translation before narrowing.
    pub(super) fn relative_pair(
        self,
        sa: &ShapeRecord2d,
        b: Self,
        sb: &ShapeRecord2d,
    ) -> (WidePosition2d, Transform2, Transform2) {
        let anchor = self.wide_position(sa.local_transform.p);
        let delta = b.wide_position(sb.local_transform.p).relative(anchor);
        let ta = Transform2 {
            p: Vec2::ZERO,
            q: self.body.q * sa.local_transform.q,
        };
        let tb = Transform2 {
            p: delta.sub_to_f32(DVec2::ZERO),
            q: b.body.q * sb.local_transform.q,
        };
        (anchor, ta, tb)
    }
    pub(super) fn position(self, offset: Vec2) -> DVec2 {
        let q = self.body.q;
        let Some((wide, anchor)) = self.precise else {
            return DVec2::from(self.body.p).offset(q.rotate(offset));
        };
        let p = wide.hi;
        if wide.lo != DVec2::ZERO {
            return self.wide_position(offset).relative(anchor.into());
        }
        Self::rotated_position(p, q, offset, anchor)
    }
    fn rotated_position(p: DVec2, q: Rot2, offset: Vec2, anchor: DVec2) -> DVec2 {
        if q == Rot2::IDENTITY || offset == Vec2::ZERO {
            return compensated_offset_2d(p, offset, anchor);
        }
        // Retain the full products of f32 inputs for a rotated, distant fixture.
        let (c, s) = (f64::from(q.cos), f64::from(q.sin));
        let (x, y) = (f64::from(offset.x), f64::from(offset.y));
        DVec2::new(
            compensated_sum4_f64(p.x, c * x, -(s * y), -anchor.x),
            compensated_sum4_f64(p.y, s * x, c * y, -anchor.y),
        )
    }
    // Preserve both products and the low word through pairwise cancellation.
    pub(super) fn wide_position(self, offset: Vec2) -> WidePosition2d {
        let (p, _) = self.precise.expect("hybrid fixture");
        let q = self.body.q;
        if offset == Vec2::ZERO {
            return p;
        }
        if q == Rot2::IDENTITY {
            return p.shifted(-DVec2::from(offset));
        }
        // Recover the exact product-sum remainder against the rounded high
        // word before including any inherited translation residual.
        let hi = Self::rotated_position(p.hi, q, offset, DVec2::ZERO);
        let lo = Self::rotated_position(p.hi, q, offset, hi);
        WidePosition2d { hi, lo }.shifted(-p.lo)
    }
    pub(super) fn compose(self, local: Transform2) -> Transform2 {
        if self.precise.is_none() {
            return compose_transform_2d(self.body, local);
        }
        Transform2 {
            p: self.position(local.p).sub_to_f32(DVec2::ZERO),
            q: self.body.q * local.q,
        }
    }
}
impl<P: WorldPos2> BodyStore<P> {
    pub(super) fn center_offset(&self, i: usize, anchor: DVec2) -> Vec2 {
        self.fixture_frame(i, anchor, false)
            .position(self[i].local_center)
            .sub_to_f32(DVec2::ZERO)
    }

    pub(super) fn fixture_frame(&self, i: usize, anchor: DVec2, previous: bool) -> FixtureFrame {
        let mut body = if previous {
            self[i].prev_transform
        } else {
            self[i].transform
        };
        let precise = if P::DOUBLE {
            Some((self.history(i).at(previous), anchor))
        } else {
            body.p -= anchor.sub_to_f32(DVec2::ZERO);
            None
        };
        FixtureFrame { body, precise }
    }
    pub(super) fn relocated_fixture_transform(
        &self,
        s: &ShapeRecord2d,
        anchor: DVec2,
    ) -> Transform2 {
        self.fixture_frame(s.body_id.index as usize, anchor, false)
            .compose(s.local_transform)
    }
}
impl<P: WorldPos2> storage::World2d<P> {
    pub(super) fn fixture_offset(&self, s: &ShapeRecord2d, anchor: DVec2) -> DVec2 {
        self.body_offset(s.body_id, s.local_transform.p, anchor)
    }
    pub(super) fn body_offset(&self, id: BodyId, offset: Vec2, anchor: DVec2) -> DVec2 {
        let i = id.index as usize;
        if !P::DOUBLE {
            let tf = self.bodies[i].transform;
            return compensated_offset_2d(tf.p.into(), tf.q.rotate(offset), anchor);
        }
        self.bodies.fixture_frame(i, anchor, false).position(offset)
    }
    pub(super) fn fixture_transform(&self, s: &ShapeRecord2d) -> Transform2 {
        self.bodies
            .relocated_fixture_transform(s, self.local_origin())
    }
    /// Create a body at its authoritative world position.
    pub fn create_body(&mut self, desc: BodyDesc2d<P>) -> Result<BodyId, PhysicsError> {
        let (local, absolute) = self.local_descriptor(desc)?;
        let id = self.local_create_body(local)?;
        if let Some(p) = absolute {
            self.bodies.init_position(id.index as usize, p);
        }
        Ok(id)
    }
    pub(super) fn local_descriptor(
        &self,
        desc: BodyDesc2d<P>,
    ) -> Result<(BodyDesc2d, Option<DVec2>), PhysicsError> {
        let p = desc.position.to_dvec2();
        if !p.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let absolute = P::DOUBLE.then(|| canonical_position(p));
        Ok((
            desc.with_position(absolute.unwrap_or(p).sub_to_f32(self.local_origin())),
            absolute,
        ))
    }
    /// Current authoritative pose of this generation.
    pub fn body_transform(&self, id: BodyId) -> Option<P::Transform> {
        let local = self.body_local_transform(id)?;
        Some(P::pose(
            local,
            self.bodies.pose_history(id.index as usize),
            false,
        ))
    }
    /// Authoritative pose before the last integration.
    pub fn body_prev_transform(&self, id: BodyId) -> Option<P::Transform> {
        if !self.body_ids.is_valid(id.index, id.generation) {
            return None;
        }
        let i = id.index as usize;
        Some(P::pose(
            self.bodies[i].prev_transform,
            self.bodies.pose_history(i),
            true,
        ))
    }
    /// World center of mass, inverse mass vector and inverse rotational inertia.
    pub fn body_mobility_world(&self, id: BodyId) -> Option<(P, Vec2, f32)> {
        if !self.body_ids.is_valid(id.index, id.generation) {
            return None;
        }
        let i = id.index as usize;
        let b = &self.bodies[i];
        let center = P::center(b.world_center, || {
            self.bodies
                .fixture_frame(i, DVec2::ZERO, false)
                .wide_position(b.local_center)
                .hi
        });
        if b.disabled || b.quarantined {
            return Some((center, Vec2::ZERO, 0.));
        }
        Some((center, b.mobility(), b.inv_inertia))
    }
    /// Teleport to an authoritative position and wake the body.
    pub fn set_body_transform(&mut self, id: BodyId, tf: P::Transform) -> Result<(), PhysicsError> {
        self.sync_body_transform(id, tf, true)
    }
    /// Apply an authoritative pose, preserving contact history on ordinary motion.
    pub fn sync_body_transform(
        &mut self,
        id: BodyId,
        tf: P::Transform,
        teleported: bool,
    ) -> Result<(), PhysicsError> {
        P::sync(self, id, tf, teleported)
    }
    /// Visit live handles and authoritative poses in slot order, including sleeping bodies.
    pub fn visit_bodies(&self, mut visit: impl FnMut(BodyId, P::Transform)) {
        for (i, b) in self.bodies.iter().enumerate() {
            if self.body_slots.get(i).is_some_and(|s| s.is_alive())
                && let Some(g) = self.body_ids.generation_of(i as u32)
            {
                visit(
                    BodyId::from_raw(i as u32, g),
                    P::pose(b.transform, self.bodies.pose_history(i), false),
                );
            }
        }
    }
    /// Solver origin in absolute coordinates.
    pub fn local_origin(&self) -> DVec2 {
        self.origin.to_dvec2()
    }
    /// Subtract delta from all authoritative positions, targets and published moves.
    pub fn shift_origin(&mut self, delta: P) -> Result<(), PhysicsError> {
        P::translate(self, delta)
    }
}
pub(super) fn canonical_position(p: DVec2) -> DVec2 {
    DVec2::new(canonicalize_zero_f64(p.x), canonicalize_zero_f64(p.y))
}

// Error-free TwoSum followed by renormalization. A large shift must not
// permanently erase low bits when the caller restores the original frame.
pub(super) fn translated(p: DVec2, low: DVec2, delta: DVec2) -> (DVec2, DVec2) {
    let sum = |a: DVec2, b: DVec2| {
        let hi = a + b;
        let v = hi - a;
        (hi, (a - (hi - v)) + (b - v))
    };
    let (hi, tail) = sum(p, -delta);
    let (hi, tail) = sum(hi, tail + low);
    (canonical_position(hi), canonical_position(tail))
}

#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Creates a hybrid 2D world anchored at `origin: DVec2` (e.g. `100_000_000.0` m).
    pub fn try_with_origin(
        origin: DVec2,
        gravity: Vec2,
        config: SolverConfig,
    ) -> Result<Self, PhysicsError> {
        if !origin.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok(Self {
            origin: canonical_position(origin),
            ..Self::try_with_config(gravity, config)?
        })
    }

    /// Active floating world origin (`DVec2`).
    #[inline(always)]
    pub const fn origin(&self) -> DVec2 {
        self.origin
    }
    /// Creates a body using an `f64` world position, storing the authoritative `DVec2` and
    /// converting to local `f32` relative to [`Self::origin`].
    pub fn create_body_f64(
        &mut self,
        world_pos: DVec2,
        desc: BodyDesc2d,
    ) -> Result<BodyId, PhysicsError> {
        self.create_body(desc.with_position(world_pos))
    }

    /// Teleports `body_id` to an authoritative `f64` world transform.
    pub fn set_body_transform_f64(
        &mut self,
        body_id: BodyId,
        transform: WorldTransform2F64,
    ) -> Result<(), PhysicsError> {
        self.sync_body_transform_f64(body_id, transform, true)
    }

    /// Apply an authoritative pose, preserving contact history on ordinary motion.
    pub fn sync_body_transform_f64(
        &mut self,
        body_id: BodyId,
        transform: WorldTransform2F64,
        teleported: bool,
    ) -> Result<(), PhysicsError> {
        if !transform.p.is_finite() || !transform.q.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let local_tf = Transform2 {
            p: transform.p.sub_to_f32(self.origin),
            q: transform.q,
        };
        self.local_sync_body_transform(
            body_id,
            local_tf,
            Some(canonical_position(transform.p)),
            teleported,
        )
    }

    /// Returns the authoritative `f64` world transform of `body_id`.
    #[inline]
    pub fn body_transform_f64(&self, body_id: BodyId) -> Option<WorldTransform2F64> {
        self.body_transform(body_id)
    }
    /// Visit live handles and authoritative `f64` poses, including disabled and sleeping bodies.
    pub fn visit_bodies_f64(&self, f: impl FnMut(BodyId, WorldTransform2F64)) {
        self.visit_bodies(f)
    }

    /// Advances the local solver floating origin by `delta` (`origin <- origin + delta`).
    ///
    /// Authoritative world positions remain unchanged. See [Self::set_origin].
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::NonFinite`] if `delta`, `origin + delta`, or any rebased local
    /// coordinate overflows `f32`.
    pub fn rebase_local_origin(&mut self, delta: DVec2) -> Result<(), PhysicsError> {
        self.set_origin(self.origin + delta)
    }

    /// Rebases the internal `f32` local solver frame to an absolute floating origin `new_origin`,
    /// rebuilding local coordinates directly from authoritative `f64` world positions without
    /// accumulating drift and synchronizing query BVHs.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::NonFinite`] if `new_origin`, the origin delta, or any rebased
    /// local body, contact, or move coordinate overflows `f32`.
    pub fn set_origin(&mut self, new_origin: DVec2) -> Result<(), PhysicsError> {
        self.change_frame(new_origin, DVec2::ZERO)
    }
    fn change_frame(&mut self, new_origin: DVec2, shift: DVec2) -> Result<(), PhysicsError> {
        let new_origin = canonical_position(new_origin);
        let shifted = |p: DVec2| canonical_position(p - shift);
        if !shift.is_finite()
            || self
                .moves
                .iter()
                .any(|m| !shifted(m.prev_pose.p).is_finite() || !shifted(m.pose.p).is_finite())
        {
            return Err(PhysicsError::NonFinite);
        }
        if !new_origin.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        for idx in 0..self.bodies.len() {
            if self.body_slots.get(idx).is_some_and(|s| s.is_alive()) {
                let wp = self.bodies.history(idx).current.shifted(shift);
                let local_p = wp.local(new_origin);
                let b = &self.bodies[idx];
                if !b.quarantined {
                    self.validate_pose_bounds(
                        idx,
                        local_p,
                        b.transform.q,
                        Some((wp, new_origin)),
                        shift != DVec2::ZERO,
                    )?;
                }
                let previous = self.bodies.history(idx).previous.shifted(shift);
                if !previous.hi.is_finite()
                    || !local_p.is_finite()
                    || !previous.local(new_origin).is_finite()
                    || !(local_p + b.transform.q.rotate(b.local_center)).is_finite()
                {
                    return Err(PhysicsError::NonFinite);
                }
            }
        }
        let frame_delta = WidePosition2d::from(new_origin)
            .shifted(self.origin)
            .shifted(-shift);
        let delta = frame_delta.local(DVec2::ZERO);
        if !delta.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if self.targets.iter().any(|t| {
            !(WidePosition2d {
                hi: t.world,
                lo: t.error,
            })
            .shifted(shift)
            .local(new_origin)
            .is_finite()
        }) {
            return Err(PhysicsError::NonFinite);
        }

        // Publications can outlive a teleport or slot reuse.
        self.rebase_publications(frame_delta, shift, |moves, errors, i, m| {
            if let Some(record) = moves.get(i) {
                let [current, previous] = errors[i];
                (
                    WidePosition2d {
                        hi: record.prev_pose.p,
                        lo: previous,
                    }
                    .shifted(shift)
                    .local(new_origin),
                    WidePosition2d {
                        hi: record.pose.p,
                        lo: current,
                    }
                    .shifted(shift)
                    .local(new_origin),
                )
            } else {
                (m.prev_pose.p - delta, m.pose.p - delta)
            }
        })?;
        for (m, e) in self.moves.iter_mut().zip(&mut self.move_errors) {
            (m.pose.p, e[0]) = translated(m.pose.p, e[0], shift);
            (m.prev_pose.p, e[1]) = translated(m.prev_pose.p, e[1], shift);
        }
        for t in &mut self.targets {
            (t.world, t.error) = translated(t.world, t.error, shift);
            t.local.p = WidePosition2d {
                hi: t.world,
                lo: t.error,
            }
            .local(new_origin);
        }
        for idx in 0..self.bodies.len() {
            if self.body_slots.get(idx).is_some_and(|s| s.is_alive()) {
                let h = self.bodies.history_mut(idx);
                h.current = h.current.shifted(shift);
                h.previous = h.previous.shifted(shift);
                let local_p = h.current.local(new_origin);
                let local_prev = h.previous.local(new_origin);
                let b = &mut self.bodies[idx];

                b.transform.p = local_p;
                b.prev_transform.p = local_prev;
                b.world_center = local_p + b.transform.q.rotate(b.local_center);
            }
        }
        self.origin = new_origin;
        self.refresh_all_proxies();
        self.static_bvh_dirty = true;
        self.sleeping_bvh_dirty = true;
        self.awake_bvh_dirty = true;
        self.sync_queries()?;
        Ok(())
    }

    /// Published moves in absolute world coordinates, independent of the floating origin.
    pub fn moved_bodies_f64(&self) -> &[BodyMoveRecord2d<WorldTransform2F64>] {
        &self.moves
    }
    pub(super) fn publish_moves_f64(&mut self) {
        self.moves.clear();
        self.move_errors.clear();
        self.move_errors.extend(
            self.moved_bodies
                .iter()
                .map(|m| self.bodies.history(m.body_id.index as usize).errors()),
        );
        self.moves.extend(self.moved_bodies.iter().map(|m| {
            let i = m.body_id.index as usize;
            BodyMoveRecord2d {
                body_id: m.body_id,
                user_data: m.user_data,
                prev_pose: WorldTransform2F64 {
                    p: self.bodies.previous(i),
                    q: m.prev_pose.q,
                },
                pose: WorldTransform2F64 {
                    p: self.bodies.position(i),
                    q: m.pose.q,
                },
                linear_velocity: m.linear_velocity,
                angular_velocity: m.angular_velocity,
                went_to_sleep: m.went_to_sleep,
                teleported: m.teleported,
                woke_up: m.woke_up,
            }
        }));
    }
}
