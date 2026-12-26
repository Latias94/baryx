//! Side-scrolling and top-down character controllers over published 2D queries.

use crate::{
    motion::{self, ContactKey, Hit, Rotation, Scene, SceneVelocity, Scratch, StepMotion},
    state::*,
};
use alloc::{boxed::Box, sync::Arc, vec, vec::Vec};
use baryx_2d::{
    BackFaceMode2d, BodyWrite2d, BuoyancySurface2d, CommandBuffer2d,
    InternalEdgeRemovingCollector2d, OneWaySurface2d, QueryFilter2d, QueryView2d,
    ShapeCastOptions2d, ShapeCastStatus2d, ShapeDesc2d, World2d, WorldShapeCastHit2d,
    geom::{
        Capsule2d, Circle2d, Shape2d, ShapeCastHit2d, cast_relative_2d, collide_shape_2d,
        submerged_area_relative_2d, target_surface_2d,
    },
};
use baryx_core::{SensorMode, extension::WorldExtension, solver_sets::BodyType};
use baryx_foundation::{
    error::PhysicsError,
    hash::CanonicalHasher,
    id::{BodyId, ShapeId},
    math::{DVec2, Rot2, Transform2, Vec2, abs_f32, atan2, min_f32},
};
use core::{
    array,
    marker::PhantomData,
    sync::atomic::{AtomicU32, Ordering},
};
#[cfg(feature = "f64-world")]
use {baryx_2d::World2dF64, baryx_foundation::math::WorldTransform2F64};

/// Support classification for a 2D character.
pub type GroundState2d = GroundState;
/// Contact in 2D, using the world's position precision.
pub type CharacterContact2d<P = Vec2> = CharacterContact<Vec2, P>;
/// Contact in an f64 2D world.
#[cfg(feature = "f64-world")]
pub type CharacterContact2dF64 = CharacterContact2d<DVec2>;
/// Per-tick stair and snap assists for 2D.
pub type CharacterUpdateSettings2d = UpdateSettings;
/// Local-space ground-support bounding plane in 2D.
pub type SupportingPlane2d = SupportingPlane<Vec2>;
/// Climbable ledge geometry returned by 2D `probe_ledge`.
pub type LedgeHit2d<P = Vec2> = LedgeHit<Vec2, P>;
/// Climbable ledge geometry in an `f64` 2D world.
#[cfg(feature = "f64-world")]
pub type LedgeHit2dF64 = LedgeHit2d<DVec2>;
/// Submersion and fluid state returned by 2D `apply_buoyancy` and `sample_swimming_state`.
pub type SwimmingState2d = SwimmingState<Vec2>;

/// Read-only peer snapshot for deterministic 2D character-vs-character collision.
///
/// Supply a slice sorted strictly ascending by `id` to [`CharacterVirtual2d::extended_update_with`]
/// or [`CharacterVirtual2d::update_with`]. Peers whose `id` matches `self.peer_id()` are skipped.
#[derive(Clone, Copy, Debug)]
pub struct CharacterPeer2d<'a, P = Vec2> {
    /// Stable unique peer identifier for deterministic tie-breaking and self-exclusion.
    pub id: u64,
    /// Active solid convex shape of the peer character.
    pub shape: &'a Shape2d,
    /// World position of the peer's collision shape (including any `shape_offset`).
    pub position: P,
    /// Normalized world orientation of the peer.
    pub rotation: Rot2,
    /// World linear velocity of the peer.
    pub linear_velocity: Vec2,
    /// Peer character padding in meters (combined with `self`'s padding).
    pub padding: f32,
    /// Peer virtual mass in kilograms.
    pub mass: f32,
}

/// Read-only peer snapshot in an `f64` 2D world.
#[cfg(feature = "f64-world")]
pub type CharacterPeer2dF64<'a> = CharacterPeer2d<'a, DVec2>;

character_settings!(
    CharacterSettings2d,
    Shape2d,
    Vec2,
    QueryFilter2d,
    BackFaceMode2d,
    Shape2d::Capsule(Capsule2d {
        a: Vec2::new(0., -0.5),
        b: Vec2::new(0., 0.5),
        radius: 0.3
    }),
    true,
    /// Whether a platformer (`up != ZERO`) tilts its shape to match rotating platforms.
    /// Defaults to `false` so 2D platformer capsules stay upright on seesaws (`P1-5`).
    /// Top-down mode (`up == ZERO`) always follows platform rotation.
    follow_platform_rotation: bool = false
);

/// One-way policies mirrored from the host's fixture registrations.
///
/// Register the world's one-way shape IDs and rules here so that rigid and virtual bodies
/// agree on which side is solid.
#[derive(Clone, Debug, Default)]
pub struct OneWaySurfaces2d {
    entries: Vec<(ShapeId, OneWaySurface2d)>,
}

impl OneWaySurfaces2d {
    /// Sets the rule for a fixture, converting its local blocking direction to body space.
    /// Pass the fixture's rotation relative to its body.
    pub fn insert(
        &mut self,
        shape: ShapeId,
        rule: OneWaySurface2d,
        fixture_rotation: Rot2,
    ) -> Result {
        if !live_shape(shape) {
            return Err(PhysicsError::InvalidHandle);
        }
        finite(
            rule.normal.is_finite() && rule.tolerance.is_finite() && fixture_rotation.is_finite(),
        )?;
        let normal = rule.normal.normalize_or_zero();
        check(normal != Vec2::ZERO && rule.tolerance >= 0. && rotation_valid(fixture_rotation))?;
        let rule = OneWaySurface2d {
            normal: fixture_rotation.rotate(normal).normalize_or_zero(),
            tolerance: rule.tolerance,
        };
        match self
            .entries
            .binary_search_by_key(&shape.raw(), |entry| entry.0.raw())
        {
            Ok(index) => self.entries[index].1 = rule,
            Err(index) => {
                self.entries
                    .try_reserve(1)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                self.entries.insert(index, (shape, rule));
            }
        }
        Ok(())
    }

    /// Removes a fixture's one-way rule.
    pub fn remove(&mut self, shape: ShapeId) -> bool {
        if let Ok(index) = self
            .entries
            .binary_search_by_key(&shape.raw(), |entry| entry.0.raw())
        {
            self.entries.remove(index);
            true
        } else {
            false
        }
    }

    fn get(&self, shape: ShapeId) -> Option<OneWaySurface2d> {
        let index = self
            .entries
            .binary_search_by_key(&shape.raw(), |entry| entry.0.raw())
            .ok()?;
        Some(self.entries[index].1)
    }

    fn digest(&self) -> [u8; 32] {
        let mut digest = CanonicalHasher::new("baryx.character.one-way.2d.v1");
        digest.wide(self.entries.len() as u64);
        for (shape, rule) in &self.entries {
            digest.wide(shape.raw());
            Vector::write(rule.normal, &mut digest);
            digest.float(rule.tolerance);
        }
        digest.finalize()
    }
}

/// One capped impulse applied at a world contact point on a dynamic 2D body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterImpulse2d<P = Vec2> {
    /// Dynamic target body.
    pub body: BodyId,
    /// World-space application point (induces linear and angular response).
    pub point: P,
    /// World-space linear impulse.
    pub impulse: Vec2,
}

/// Reusable ordered 2D character command stream (impulses, inner-body poses, and shape updates).
///
/// Both `CharacterCommandBuffer2d<P>` and [`baryx_2d::CommandBuffer2d<P>`] implement
/// [`CharacterCommands2d<P>`] and may be passed directly to `update` / `extended_update` /
/// `sync_inner_body`.
pub struct CharacterCommandBuffer2d<P = Vec2> {
    impulses: Vec<CharacterImpulse2d<P>>,
    poses: Vec<(BodyId, P, Rot2)>,
    shape_updates: Vec<(BodyId, ShapeId, ShapeDesc2d)>,
}

impl<P> Default for CharacterCommandBuffer2d<P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<P> CharacterCommandBuffer2d<P> {
    /// Creates an empty stream.
    pub const fn new() -> Self {
        Self {
            impulses: Vec::new(),
            poses: Vec::new(),
            shape_updates: Vec::new(),
        }
    }

    /// Returns impulse writes in emission order.
    pub fn impulses(&self) -> &[CharacterImpulse2d<P>] {
        &self.impulses
    }

    /// Returns queued inner-body pose teleports in emission order.
    pub fn poses(&self) -> &[(BodyId, P, Rot2)] {
        &self.poses
    }

    /// Returns queued inner-body shape replacements in emission order.
    pub fn shape_updates(&self) -> &[(BodyId, ShapeId, ShapeDesc2d)] {
        &self.shape_updates
    }

    /// Clears submitted or abandoned commands without releasing their storage.
    pub fn clear(&mut self) {
        self.impulses.clear();
        self.poses.clear();
        self.shape_updates.clear();
    }

    /// Moves all recorded writes into an ordered [`CommandBuffer2d`] and clears `self`.
    pub fn drain_into(&mut self, out: &mut CommandBuffer2d<P>)
    where
        P: Copy,
    {
        for push in self.impulses.drain(..) {
            out.push(
                push.body,
                BodyWrite2d::ImpulseAtPoint(push.impulse, push.point),
            );
        }
        for (body, pos, rot) in self.poses.drain(..) {
            out.push(body, BodyWrite2d::Pose(pos, rot));
        }
        for (body, sid, desc) in self.shape_updates.drain(..) {
            out.push(body, BodyWrite2d::SetShape(sid, desc));
        }
    }
}

/// Push stream for a world with f64 positions.
#[cfg(feature = "f64-world")]
pub type CharacterCommandBuffer2dF64 = CharacterCommandBuffer2d<DVec2>;

mod sealed {
    pub trait Sealed {}
}

/// Command sink accepted by 2D character updates and inner-body synchronization.
///
/// Implemented for both [`CharacterCommandBuffer2d<P>`] and [`baryx_2d::CommandBuffer2d<P>`].
pub trait CharacterCommands2d<P>: sealed::Sealed {
    /// Records an impulse at a world-space application point.
    fn push_impulse_at_point(&mut self, body: BodyId, impulse: Vec2, point: P);
    /// Records an inner-body pose update without synthetic velocity.
    fn push_proxy_pose(&mut self, body: BodyId, position: P, rotation: Rot2);
    /// Records an inner-body fixture replacement.
    fn push_proxy_shape(&mut self, body: BodyId, shape: ShapeId, desc: ShapeDesc2d);
}

impl<P> sealed::Sealed for CharacterCommandBuffer2d<P> {}
impl<P: Copy> CharacterCommands2d<P> for CharacterCommandBuffer2d<P> {
    fn push_impulse_at_point(&mut self, body: BodyId, impulse: Vec2, point: P) {
        self.impulses.push(CharacterImpulse2d {
            body,
            point,
            impulse,
        });
    }

    fn push_proxy_pose(&mut self, body: BodyId, position: P, rotation: Rot2) {
        self.poses.push((body, position, rotation));
    }

    fn push_proxy_shape(&mut self, body: BodyId, shape: ShapeId, desc: ShapeDesc2d) {
        self.shape_updates.push((body, shape, desc));
    }
}

impl<P> sealed::Sealed for CommandBuffer2d<P> {}
impl<P: Copy> CharacterCommands2d<P> for CommandBuffer2d<P> {
    fn push_impulse_at_point(&mut self, body: BodyId, impulse: Vec2, point: P) {
        self.push(body, BodyWrite2d::ImpulseAtPoint(impulse, point));
    }

    fn push_proxy_pose(&mut self, body: BodyId, position: P, rotation: Rot2) {
        self.push(body, BodyWrite2d::Pose(position, rotation));
    }

    fn push_proxy_shape(&mut self, body: BodyId, shape: ShapeId, desc: ShapeDesc2d) {
        self.push(body, BodyWrite2d::SetShape(shape, desc));
    }
}

fn rotation_valid(rotation: Rot2) -> bool {
    (rotation.cos * rotation.cos + rotation.sin * rotation.sin - 1.).abs() <= 1e-4
}

fn validate_rotation(rotation: Rot2) -> Result<Rot2> {
    finite(rotation.is_finite())?;
    check(rotation_valid(rotation))?;
    Ok(rotation.normalize())
}

fn rotation_distance(a: Rot2, b: Rot2) -> f32 {
    let rel = Rot2 {
        cos: a.cos * b.cos + a.sin * b.sin,
        sin: a.cos * b.sin - a.sin * b.cos,
    };
    atan2(rel.sin, rel.cos).abs()
}

impl Rotation<Vec2> for Rot2 {
    const IDENTITY: Self = Self::IDENTITY;

    fn compose(self, rhs: Self) -> Self {
        (self * rhs).normalize()
    }

    fn inverse(self) -> Self {
        Self {
            cos: self.cos,
            sin: -self.sin,
        }
    }

    fn apply(self, vector: Vec2) -> Vec2 {
        self.rotate(vector)
    }

    fn interpolate(self, fraction: f32) -> Self {
        Self::from_radians(atan2(self.sin, self.cos) * fraction)
    }
}

fn align_up(up: Vec2) -> Rot2 {
    if up == Vec2::ZERO {
        Rot2::IDENTITY
    } else {
        Rot2 {
            cos: up.y,
            sin: -up.x,
        }
        .normalize()
    }
}

fn bottom(shape: &Shape2d, rotation: Rot2, up: Vec2) -> f32 {
    let up_frame = align_up(up);
    let local_rotation = (Rot2 {
        cos: up_frame.cos,
        sin: -up_frame.sin,
    } * rotation)
        .normalize();
    shape
        .compute_aabb(Transform2 {
            p: Vec2::ZERO,
            q: local_rotation,
        })
        .min
        .y
}

fn shape_center_local_2d(shape: &Shape2d) -> Vec2 {
    let aabb = shape.compute_aabb(Transform2::default());
    ((aabb.min + aabb.max) * 0.5).flush_subnormal()
}

fn head_submerged_2d<P: Into<DVec2> + Copy>(
    shape: &Shape2d,
    position: P,
    rotation: Rot2,
    shape_offset: Vec2,
    up: Vec2,
    surface: &BuoyancySurface2d<P>,
    head_height_fraction: f32,
) -> bool {
    let axis = if up != Vec2::ZERO {
        up
    } else {
        surface.surface_normal
    };
    let up_frame = align_up(axis);
    let local_q = (Rot2 {
        cos: up_frame.cos,
        sin: -up_frame.sin,
    } * rotation)
        .normalize();
    let aabb = shape.compute_aabb(Transform2 {
        p: Vec2::ZERO,
        q: local_q,
    });
    let local_head = Vec2::new(
        (aabb.min.x + aabb.max.x) * 0.5,
        aabb.min.y + (aabb.max.y - aabb.min.y) * head_height_fraction,
    );
    let head_offset =
        (rotation.rotate(shape_offset) + up_frame.rotate(local_head)).flush_subnormal();
    let head_pos: DVec2 = position.into();
    let surf_pt: DVec2 = surface.surface_point.into();
    let rel_head = DVec2::new(
        (head_pos.x - surf_pt.x) + f64::from(head_offset.x),
        (head_pos.y - surf_pt.y) + f64::from(head_offset.y),
    );
    let n = surface.surface_normal;
    rel_head.x * f64::from(n.x) + rel_head.y * f64::from(n.y) <= 0.0
}

fn horiz_extent_2d(shape: &Shape2d, rotation: Rot2, up: Vec2) -> f32 {
    let up_frame = align_up(up);
    let local_rotation = (Rot2 {
        cos: up_frame.cos,
        sin: -up_frame.sin,
    } * rotation)
        .normalize();
    let aabb = shape.compute_aabb(Transform2 {
        p: Vec2::ZERO,
        q: local_rotation,
    });
    (aabb.max.x - aabb.min.x) * 0.5
}

fn mid_up(shape: &Shape2d, rotation: Rot2, up: Vec2) -> f32 {
    let up_frame = align_up(up);
    let local_rotation = (Rot2 {
        cos: up_frame.cos,
        sin: -up_frame.sin,
    } * rotation)
        .normalize();
    let aabb = shape.compute_aabb(Transform2 {
        p: Vec2::ZERO,
        q: local_rotation,
    });
    (aabb.min.y + aabb.max.y) * 0.5
}

fn shape_radius_2d(shape: &Shape2d) -> f32 {
    match shape.primitive() {
        Shape2d::Circle(c) => c.radius,
        Shape2d::Capsule(c) => c.radius + (c.b - c.a).length() * 0.5,
        _ => {
            let aabb = shape.compute_aabb(Transform2::default());
            (aabb.max - aabb.min).length() * 0.5
        }
    }
}

fn inflate_shape_2d(shape: &Shape2d, extra: f32) -> Shape2d {
    if extra <= 0. {
        return shape.clone();
    }
    match shape.primitive() {
        Shape2d::Circle(c) => Shape2d::Circle(Circle2d {
            center: c.center,
            radius: c.radius + extra,
        }),
        Shape2d::Capsule(c) => Shape2d::Capsule(Capsule2d {
            a: c.a,
            b: c.b,
            radius: c.radius + extra,
        }),
        Shape2d::Box(b) => {
            let mut poly = b.to_polygon();
            poly.radius += extra;
            Shape2d::Polygon(poly)
        }
        Shape2d::Polygon(p) => {
            let mut poly = *p;
            poly.radius += extra;
            Shape2d::Polygon(poly)
        }
        _ => shape.clone(),
    }
}

fn merge_proxy_filter_2d(
    mut filter: QueryFilter2d,
    proxy: Option<BodyId>,
) -> (QueryFilter2d, Option<BodyId>) {
    let mut overflow_excluded = None;
    if let Some(proxy_id) = proxy {
        // Exclude BOTH proxy and user exclude_body BEFORE narrowphase and InternalEdgeRemovingCollector2d (CPR-P1-11).
        if filter.exclude_body.is_none() || filter.exclude_body == Some(proxy_id) {
            filter.exclude_body = Some(proxy_id);
        } else if filter.excluded_bodies.contains(&Some(proxy_id)) {
            // Already excluded inline.
        } else if let Some(slot) = filter.excluded_bodies.iter_mut().find(|s| s.is_none()) {
            *slot = Some(proxy_id);
        } else {
            overflow_excluded = filter.exclude_body;
            filter.exclude_body = Some(proxy_id);
        }
    }
    (filter, overflow_excluded)
}

fn conveyor_velocity_2d(world: &World2d, contact: CharacterContact<Vec2, impl Copy>) -> Vec2 {
    if contact.peer.is_some() {
        return Vec2::ZERO;
    }
    let Some(desc) = world.shape(contact.shape) else {
        return Vec2::ZERO;
    };
    if desc.tangent_speed == 0. || !desc.tangent_speed.is_finite() {
        return Vec2::ZERO;
    }
    let n = contact.surface_normal.normalize_or_zero();
    if n == Vec2::ZERO {
        return Vec2::ZERO;
    }
    // Matches crates/baryx-2d/src/solver.rs:930 (`t = (n.y, -n.x)`).
    (Vec2::new(n.y, -n.x) * desc.tangent_speed).flush_subnormal()
}

fn validate_peers_2d<P: Position<Vec2>>(peers: &[CharacterPeer2d<'_, P>]) -> Result {
    let mut prev_id: Option<u64> = None;
    for peer in peers {
        if let Some(prev) = prev_id {
            if peer.id == prev {
                return Err(PhysicsError::DuplicateOrderKey);
            }
            check(peer.id > prev)?;
        }
        prev_id = Some(peer.id);
        finite(
            Position::finite(peer.position)
                && peer.rotation.is_finite()
                && peer.linear_velocity.is_finite()
                && peer.padding.is_finite()
                && peer.mass.is_finite(),
        )?;
        check(
            rotation_valid(peer.rotation)
                && peer.padding >= 0.
                && peer.mass > 0.
                && !matches!(
                    peer.shape.primitive(),
                    Shape2d::Segment(_) | Shape2d::ChainSegment(_)
                ),
        )?;
        peer.shape.validate()?;
    }
    Ok(())
}

fn profile(shape: Shape2d) -> Result<Profile<Shape2d>> {
    shape.validate()?;
    let bounds = shape.compute_aabb(Transform2::default());
    finite(
        bounds.min.is_finite()
            && bounds.max.is_finite()
            && (bounds.max - bounds.min).length_squared().is_finite(),
    )?;
    let mut digest = CanonicalHasher::new("baryx.character.shape.2d.v1");
    match shape.primitive() {
        Shape2d::Circle(circle) => {
            digest.word(0);
            Vector::write(circle.center, &mut digest);
            digest.float(circle.radius);
        }
        Shape2d::Box(bbox) => {
            digest.word(1);
            Vector::write(bbox.half_extents, &mut digest);
        }
        Shape2d::Capsule(capsule) => {
            digest.word(2);
            Vector::write(capsule.a, &mut digest);
            Vector::write(capsule.b, &mut digest);
            digest.float(capsule.radius);
        }
        Shape2d::Polygon(polygon) => {
            digest.word(3);
            digest.float(polygon.radius);
            digest.word(polygon.vertices().len() as u32);
            for (&vertex, &normal) in polygon.vertices().iter().zip(polygon.normals()) {
                Vector::write(vertex, &mut digest);
                Vector::write(normal, &mut digest);
            }
        }
        _ => return Err(PhysicsError::InvalidParameter),
    }
    Ok(Profile {
        shape,
        digest: digest.finalize(),
    })
}

fn lift<P: Copy>(world: &World2d, hit: WorldShapeCastHit2d<P>) -> Hit<Vec2, P> {
    let is_sensor = world.shape(hit.shape).is_some_and(|desc| desc.is_sensor);
    Hit {
        fraction: hit.fraction,
        status: hit.status.into(),
        contact: CharacterContact {
            body: hit.body,
            shape: hit.shape,
            peer: None,
            subshape: hit.subshape,
            material: u32::from(hit.material),
            position: hit.witness_target,
            normal: hit.contact_normal,
            surface_normal: hit.surface_normal,
            velocity: Vec2::ZERO,
            separation: hit.separation,
            is_sensor,
            can_push_character: !is_sensor,
            can_receive_impulses: !is_sensor,
            had_collision: false,
        },
    }
}

struct QueryScratch2d<P> {
    edges: InternalEdgeRemovingCollector2d,
    hits: Vec<WorldShapeCastHit2d<P>>,
    candidates: Vec<Surface>,
}

impl<P> Default for QueryScratch2d<P> {
    fn default() -> Self {
        Self {
            edges: InternalEdgeRemovingCollector2d::default(),
            hits: Vec::new(),
            candidates: Vec::new(),
        }
    }
}

macro_rules! bind_scene {
    ($owner:ident, $scene:ident, $query:ident, $id:expr, $rotation:expr, $cfg:expr, $passages:ident, $peers:expr) => {{
        let shape = &$owner
            .profiles
            .get($id.0 as usize)
            .ok_or(PhysicsError::InvalidHandle)?
            .shape;
        let bounds = shape.compute_aabb(Transform2 {
            p: Vec2::ZERO,
            q: $rotation,
        });
        let radius = (bounds.max - bounds.min).length() * 0.5;
        let (effective_filter, overflow_excluded) =
            merge_proxy_filter_2d($owner.filter, $owner.proxy);
        let solid_filter = QueryFilter2d {
            sensor_mode: SensorMode::Exclude,
            ..effective_filter
        };
        $scene {
            query: $query,
            shape,
            rotation: $rotation,
            start_rotation: $rotation,
            shape_offset: $cfg.shape_offset,
            filter: effective_filter,
            solid_filter,
            back_face_mode: $owner.back_face_mode,
            follow_platform_rotation: $owner.follow_platform_rotation,
            enhanced_internal_edge_removal: $cfg.enhanced_internal_edge_removal,
            overflow_excluded,
            scratch: &mut $owner.query_scratch,
            surfaces: &$owner.surfaces,
            ignored: $owner.ignored_surface,
            passages: &mut $owner.$passages,
            peers: $peers,
            self_peer_id: $owner.peer_id,
            margin: $cfg.margin(),
            radius,
        }
    }};
}

trait Position2dWords: Position<Vec2> {
    fn to_words(self) -> [u32; 4];
    fn from_words(words: [u32; 4]) -> Self;
    fn subtract_vec2(self, delta: Vec2) -> Self;
    fn difference_dvec2(self, origin: Self) -> DVec2;
}

impl Position2dWords for Vec2 {
    fn to_words(self) -> [u32; 4] {
        [self.x.to_bits(), self.y.to_bits(), 0, 0]
    }

    fn from_words(words: [u32; 4]) -> Self {
        Self::new(f32::from_bits(words[0]), f32::from_bits(words[1]))
    }

    fn subtract_vec2(self, delta: Vec2) -> Self {
        self - delta
    }

    fn difference_dvec2(self, origin: Self) -> DVec2 {
        DVec2::new(
            f64::from(self.x) - f64::from(origin.x),
            f64::from(self.y) - f64::from(origin.y),
        )
    }
}

#[cfg(feature = "f64-world")]
impl Position2dWords for DVec2 {
    fn to_words(self) -> [u32; 4] {
        let [xl, xh] = split_u64(self.x.to_bits());
        let [yl, yh] = split_u64(self.y.to_bits());
        [xl, xh, yl, yh]
    }

    fn from_words(words: [u32; 4]) -> Self {
        Self::new(
            f64::from_bits(join_u64(words[0], words[1])),
            f64::from_bits(join_u64(words[2], words[3])),
        )
    }

    fn subtract_vec2(self, delta: Vec2) -> Self {
        self - Self::from(delta)
    }

    fn difference_dvec2(self, origin: Self) -> DVec2 {
        self - origin
    }
}

const CONTACT_2D_WORDS: usize = 21;
const SHARED_2D_HEADER_WORDS: usize = 63;
const MIN_SHARED_SURFACES: usize = 64;

fn write_contact_2d<P: Position2dWords>(w: &mut AtomicWriter<'_>, c: CharacterContact<Vec2, P>) {
    w.wide(c.body.raw());
    w.wide(c.shape.raw());
    w.word(u32::from(c.peer.is_some()));
    w.wide(c.peer.unwrap_or(0));
    w.word(c.subshape);
    w.word(c.material);
    for word in c.position.to_words() {
        w.word(word);
    }
    for v in [c.normal, c.surface_normal, c.velocity] {
        w.word(v.x.to_bits());
        w.word(v.y.to_bits());
    }
    w.word(c.separation.to_bits());
    w.word(c.flags_bits());
}

fn read_contact_2d<P: Position2dWords>(r: &mut AtomicReader<'_>) -> CharacterContact<Vec2, P> {
    let body = read_body(r.wide());
    let shape = read_shape(r.wide());
    let has_peer = r.word();
    let peer_raw = r.wide();
    let peer = (has_peer != 0).then_some(peer_raw);
    let subshape = r.word();
    let material = r.word();
    let position = P::from_words([r.word(), r.word(), r.word(), r.word()]);
    let mut get_vec = || Vec2::new(f32::from_bits(r.word()), f32::from_bits(r.word()));
    let normal = get_vec();
    let surface_normal = get_vec();
    let velocity = get_vec();
    let separation = f32::from_bits(r.word());
    let flags = r.word();
    CharacterContact {
        body,
        shape,
        peer,
        subshape,
        material,
        position,
        normal,
        surface_normal,
        velocity,
        separation,
        is_sensor: flags & CONTACT_FLAG_SENSOR != 0,
        can_push_character: flags & CONTACT_FLAG_CAN_PUSH != 0,
        can_receive_impulses: flags & CONTACT_FLAG_CAN_RECEIVE != 0,
        had_collision: flags & CONTACT_FLAG_HAD_COLLISION != 0,
    }
}

struct Shared2d<P> {
    extension_id: u32,
    static_cfg: StaticConfig,
    config_digest: [u8; 32],
    surface_digest: [AtomicU32; 8],
    surface_count: AtomicU32,
    surface_shapes: Box<[[AtomicU32; 2]]>,
    local_origin_shift: bool,
    lock: SpinLock,
    words: [AtomicU32; SHARED_2D_HEADER_WORDS],
    active_words: Box<[AtomicU32]>,
    passages_len: AtomicU32,
    passages: Box<[AtomicU32]>,
    profiles: AtomicProfiles,
    _marker: PhantomData<fn() -> P>,
}

impl<P: Position2dWords> Shared2d<P> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        extension_id: u32,
        static_cfg: StaticConfig,
        config_digest: [u8; 32],
        surface_digest: [u8; 32],
        surfaces: &OneWaySurfaces2d,
        local_origin_shift: bool,
        state: Runtime<Vec2, P>,
        rotation: Rot2,
        ignored: Option<Surface>,
        passages: &[Surface],
        active: &[CharacterContact<Vec2, P>],
        profiles: &[Profile<Shape2d>],
    ) -> Result<Self> {
        let surface_cap = surfaces.entries.len().max(MIN_SHARED_SURFACES);
        let mut surface_shapes = Vec::new();
        surface_shapes
            .try_reserve_exact(surface_cap)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for _ in 0..surface_cap {
            surface_shapes.push([AtomicU32::new(0), AtomicU32::new(0)]);
        }
        let passage_words_len = surface_cap
            .checked_mul(4)
            .ok_or(PhysicsError::CapacityExceeded)?;
        let mut passage_words = Vec::new();
        passage_words
            .try_reserve_exact(passage_words_len)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for _ in 0..passage_words_len {
            passage_words.push(AtomicU32::new(0));
        }
        let total_active_words = MAX_ACTIVE_CONTACTS * CONTACT_2D_WORDS;
        let mut active_storage = Vec::new();
        active_storage
            .try_reserve_exact(total_active_words)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for _ in 0..total_active_words {
            active_storage.push(AtomicU32::new(0));
        }
        let digest_words = array::from_fn(|_| AtomicU32::new(0));
        write_digest_words(&digest_words, surface_digest);
        for (slot, &(shape, _)) in surface_shapes.iter().zip(&surfaces.entries) {
            let [lo, hi] = split_u64(shape.raw());
            slot[0].store(lo, Ordering::Relaxed);
            slot[1].store(hi, Ordering::Relaxed);
        }
        let shared = Self {
            extension_id,
            static_cfg,
            config_digest,
            surface_digest: digest_words,
            surface_count: AtomicU32::new(surfaces.entries.len() as u32),
            surface_shapes: surface_shapes.into_boxed_slice(),
            local_origin_shift,
            lock: SpinLock::new(),
            words: array::from_fn(|_| AtomicU32::new(0)),
            active_words: active_storage.into_boxed_slice(),
            passages_len: AtomicU32::new(0),
            passages: passage_words.into_boxed_slice(),
            profiles: AtomicProfiles::new(profiles)?,
            _marker: PhantomData,
        };
        shared.store(state, rotation, ignored, passages, active);
        Ok(shared)
    }

    fn has_surface_locked(&self, shape: ShapeId) -> bool {
        let count = self.surface_count.load(Ordering::Relaxed) as usize;
        let target = shape.raw();
        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let raw = join_u64(
                self.surface_shapes[mid][0].load(Ordering::Relaxed),
                self.surface_shapes[mid][1].load(Ordering::Relaxed),
            );
            if raw == target {
                return true;
            }
            if raw < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        false
    }

    fn update_surfaces(&self, surfaces: &OneWaySurfaces2d, digest: [u8; 32]) -> Result {
        let _guard = self.lock.lock();
        if surfaces.entries.len() > self.surface_shapes.len() {
            return Err(PhysicsError::CapacityExceeded);
        }
        write_digest_words(&self.surface_digest, digest);
        self.surface_count
            .store(surfaces.entries.len() as u32, Ordering::Relaxed);
        for (slot, &(shape, _)) in self.surface_shapes.iter().zip(&surfaces.entries) {
            let [lo, hi] = split_u64(shape.raw());
            slot[0].store(lo, Ordering::Relaxed);
            slot[1].store(hi, Ordering::Relaxed);
        }
        self.passages_len.store(0, Ordering::Relaxed);
        Ok(())
    }

    fn store_header_locked(
        &self,
        state: Runtime<Vec2, P>,
        rotation: Rot2,
        ignored: Option<Surface>,
        active: &[CharacterContact<Vec2, P>],
    ) {
        let mut w = AtomicWriter::new(&self.words);
        let put_vec = |w: &mut AtomicWriter<'_>, v: Vec2| {
            w.word(v.x.to_bits());
            w.word(v.y.to_bits());
        };
        let put_pos = |w: &mut AtomicWriter<'_>, p: P| {
            for word in p.to_words() {
                w.word(word);
            }
        };
        w.word(rotation.cos.to_bits());
        w.word(rotation.sin.to_bits());
        w.surface_opt(ignored);
        put_pos(&mut w, state.position);
        put_vec(&mut w, state.velocity);
        w.word(state.ground as u32);
        w.word(state.profile.0);
        if let Some(contact) = state.support {
            w.word(1);
            write_contact_2d(&mut w, contact);
        } else {
            w.zeros(1 + CONTACT_2D_WORDS);
        }
        w.surface_opt(state.departed);
        put_vec(&mut w, state.params.up);
        w.word(state.params.slope_cos.to_bits());
        w.word(state.params.mass.to_bits());
        w.word(state.params.max_strength.to_bits());
        put_vec(&mut w, state.params.shape_offset);
        if let Some(plane) = state.params.supporting_volume {
            w.word(1);
            put_vec(&mut w, plane.normal);
            w.word(plane.offset.to_bits());
        } else {
            w.zeros(4);
        }
        put_vec(&mut w, state.params.step_up);
        put_vec(&mut w, state.params.step_extra);
        put_vec(&mut w, state.params.snap);
        w.word(u32::from(state.params.knockback.enable_dynamic_knockback));
        w.word(state.params.knockback.mass_ratio_scale.to_bits());
        w.word(state.params.knockback.max_knockback_speed.to_bits());
        w.word(state.params.knockback.min_impact_speed.to_bits());
        w.word(state.flags_bits());
        let count = active.len().min(MAX_ACTIVE_CONTACTS);
        w.word(count as u32);
        w.finish();

        for (index, &contact) in active[..count].iter().enumerate() {
            let base = index * CONTACT_2D_WORDS;
            let mut cw = AtomicWriter::new(&self.active_words[base..base + CONTACT_2D_WORDS]);
            write_contact_2d(&mut cw, contact);
            cw.finish();
        }
    }

    fn load_header_locked(&self) -> (Runtime<Vec2, P>, Rot2, Option<Surface>, usize) {
        let mut r = AtomicReader::new(&self.words);
        let get_vec = |r: &mut AtomicReader<'_>| {
            Vec2::new(f32::from_bits(r.word()), f32::from_bits(r.word()))
        };
        let get_pos =
            |r: &mut AtomicReader<'_>| P::from_words([r.word(), r.word(), r.word(), r.word()]);
        let rotation = Rot2 {
            cos: f32::from_bits(r.word()),
            sin: f32::from_bits(r.word()),
        };
        let ignored = r.surface_opt();
        let position = get_pos(&mut r);
        let velocity = get_vec(&mut r);
        let ground = decode_ground(r.word());
        let profile = CharacterShapeId(r.word());
        let support = if r.word() != 0 {
            Some(read_contact_2d(&mut r))
        } else {
            r.skip(CONTACT_2D_WORDS);
            None
        };
        let departed = r.surface_opt();
        let up = get_vec(&mut r);
        let slope_cos = f32::from_bits(r.word());
        let mass = f32::from_bits(r.word());
        let max_strength = f32::from_bits(r.word());
        let shape_offset = get_vec(&mut r);
        let supporting_volume = if r.word() != 0 {
            let normal = get_vec(&mut r);
            let offset = f32::from_bits(r.word());
            Some(SupportingPlane { normal, offset })
        } else {
            r.skip(3);
            None
        };
        let step_up = get_vec(&mut r);
        let step_extra = get_vec(&mut r);
        let snap = get_vec(&mut r);
        let knockback = KnockbackSettings {
            enable_dynamic_knockback: r.word() != 0,
            mass_ratio_scale: f32::from_bits(r.word()),
            max_knockback_speed: f32::from_bits(r.word()),
            min_impact_speed: f32::from_bits(r.word()),
        };
        let flags = r.word();
        let active_count = (r.word() as usize).min(MAX_ACTIVE_CONTACTS);
        r.finish();
        (
            Runtime {
                position,
                velocity,
                ground,
                support,
                profile,
                departed,
                params: DynamicTuning {
                    up,
                    slope_cos,
                    mass,
                    max_strength,
                    shape_offset,
                    supporting_volume,
                    step_up,
                    step_extra,
                    snap,
                    enhanced_internal_edge_removal: flags
                        & RUNTIME_FLAG_ENHANCED_INTERNAL_EDGE_REMOVAL
                        != 0,
                    knockback,
                },
                max_hits_exceeded: flags & RUNTIME_FLAG_MAX_HITS_EXCEEDED != 0,
                proxy_shape_dirty: flags & RUNTIME_FLAG_PROXY_SHAPE_DIRTY != 0,
            },
            rotation,
            ignored,
            active_count,
        )
    }

    fn load_active_contact_locked(&self, index: usize) -> CharacterContact<Vec2, P> {
        let base = index * CONTACT_2D_WORDS;
        let mut r = AtomicReader::new(&self.active_words[base..base + CONTACT_2D_WORDS]);
        let c = read_contact_2d(&mut r);
        r.finish();
        c
    }

    fn load_passage_locked(&self, index: usize) -> Surface {
        let base = index * 4;
        let body = read_body(join_u64(
            self.passages[base].load(Ordering::Relaxed),
            self.passages[base + 1].load(Ordering::Relaxed),
        ));
        let shape = read_shape(join_u64(
            self.passages[base + 2].load(Ordering::Relaxed),
            self.passages[base + 3].load(Ordering::Relaxed),
        ));
        Surface { body, shape }
    }

    fn store_passages_locked(&self, passages: &[Surface]) {
        let cap = self.surface_count.load(Ordering::Relaxed) as usize;
        let count = passages.len().min(cap);
        self.passages_len.store(count as u32, Ordering::Relaxed);
        for (index, surface) in passages[..count].iter().enumerate() {
            let base = index * 4;
            let [bl, bh] = split_u64(surface.body.raw());
            let [sl, sh] = split_u64(surface.shape.raw());
            self.passages[base].store(bl, Ordering::Relaxed);
            self.passages[base + 1].store(bh, Ordering::Relaxed);
            self.passages[base + 2].store(sl, Ordering::Relaxed);
            self.passages[base + 3].store(sh, Ordering::Relaxed);
        }
    }

    fn load_header(&self) -> (Runtime<Vec2, P>, Rot2, Option<Surface>) {
        let _guard = self.lock.lock();
        let (state, rotation, ignored, _) = self.load_header_locked();
        (state, rotation, ignored)
    }

    fn load_full(
        &self,
        passages_out: &mut Vec<Surface>,
        active_out: &mut Vec<CharacterContact<Vec2, P>>,
    ) -> (Runtime<Vec2, P>, Rot2, Option<Surface>) {
        let _guard = self.lock.lock();
        let (state, rotation, ignored, active_count) = self.load_header_locked();
        let count = self.passages_len.load(Ordering::Relaxed) as usize;
        passages_out.clear();
        for index in 0..count {
            passages_out.push(self.load_passage_locked(index));
        }
        active_out.clear();
        for index in 0..active_count {
            active_out.push(self.load_active_contact_locked(index));
        }
        (state, rotation, ignored)
    }

    fn store(
        &self,
        state: Runtime<Vec2, P>,
        rotation: Rot2,
        ignored: Option<Surface>,
        passages: &[Surface],
        active: &[CharacterContact<Vec2, P>],
    ) {
        let _guard = self.lock.lock();
        self.store_header_locked(state, rotation, ignored, active);
        self.store_passages_locked(passages);
    }

    fn push_profile(&self, digest: [u8; 32]) -> Result {
        let _guard = self.lock.lock();
        self.profiles.push_locked(digest)?;
        Ok(())
    }

    fn write_state(&self, out: &mut impl Write) {
        let _guard = self.lock.lock();
        let (state, rotation, ignored, active_count) = self.load_header_locked();
        let count = self.passages_len.load(Ordering::Relaxed) as usize;
        let mut active_buf = [CharacterContact {
            body: BodyId::NULL,
            shape: ShapeId::NULL,
            peer: None,
            subshape: 0,
            material: 0,
            position: P::default(),
            normal: Vec2::ZERO,
            surface_normal: Vec2::ZERO,
            velocity: Vec2::ZERO,
            separation: 0.,
            is_sensor: false,
            can_push_character: false,
            can_receive_impulses: false,
            had_collision: false,
        }; MAX_ACTIVE_CONTACTS];
        for (i, slot) in active_buf[..active_count].iter_mut().enumerate() {
            *slot = self.load_active_contact_locked(i);
        }
        out.word(STATE_VERSION);
        out.signature(self.config_digest);
        out.signature(read_digest_words(&self.surface_digest));
        out.float(rotation.cos);
        out.float(rotation.sin);
        Surface::write_optional(ignored, out);
        state.write_with(out, &active_buf[..active_count], |id| {
            self.profiles.digest_locked(id).unwrap_or([0; 32])
        });
        out.wide(count as u64);
        for index in 0..count {
            self.load_passage_locked(index).write(out);
        }
    }

    fn read_state(&self, bytes: &[u8]) -> Result {
        let _guard = self.lock.lock();
        let surface_digest = read_digest_words(&self.surface_digest);
        let surface_count = self.surface_count.load(Ordering::Relaxed) as usize;
        let mut active_buf = [CharacterContact {
            body: BodyId::NULL,
            shape: ShapeId::NULL,
            peer: None,
            subshape: 0,
            material: 0,
            position: P::default(),
            normal: Vec2::ZERO,
            surface_normal: Vec2::ZERO,
            velocity: Vec2::ZERO,
            separation: 0.,
            is_sensor: false,
            can_push_character: false,
            can_receive_impulses: false,
            had_collision: false,
        }; MAX_ACTIVE_CONTACTS];
        let (state, rotation, ignored, active_count, count, passages_bytes) = parse_state_2d_array(
            bytes,
            self.config_digest,
            surface_digest,
            self.static_cfg,
            surface_count,
            |shape| self.has_surface_locked(shape),
            |id| self.profiles.digest_locked(id),
            &mut active_buf,
        )?;
        self.store_header_locked(state, rotation, ignored, &active_buf[..active_count]);
        self.passages_len.store(count as u32, Ordering::Relaxed);
        let mut cursor = Read(passages_bytes);
        for index in 0..count {
            let surface =
                Surface::read_optional(&mut cursor)?.ok_or(PhysicsError::InvalidHandle)?;
            let base = index * 4;
            let [bl, bh] = split_u64(surface.body.raw());
            let [sl, sh] = split_u64(surface.shape.raw());
            self.passages[base].store(bl, Ordering::Relaxed);
            self.passages[base + 1].store(bh, Ordering::Relaxed);
            self.passages[base + 2].store(sl, Ordering::Relaxed);
            self.passages[base + 3].store(sh, Ordering::Relaxed);
        }
        Ok(())
    }

    fn on_shift_origin_2d(&self, delta: Vec2) -> Result {
        finite(delta.is_finite())?;
        if self.local_origin_shift {
            let _guard = self.lock.lock();
            let (mut state, rotation, ignored, active_count) = self.load_header_locked();
            let mut active_buf = [CharacterContact {
                body: BodyId::NULL,
                shape: ShapeId::NULL,
                peer: None,
                subshape: 0,
                material: 0,
                position: P::default(),
                normal: Vec2::ZERO,
                surface_normal: Vec2::ZERO,
                velocity: Vec2::ZERO,
                separation: 0.,
                is_sensor: false,
                can_push_character: false,
                can_receive_impulses: false,
                had_collision: false,
            }; MAX_ACTIVE_CONTACTS];
            for (i, slot) in active_buf[..active_count].iter_mut().enumerate() {
                let mut c = self.load_active_contact_locked(i);
                let shifted = c.position.subtract_vec2(delta);
                finite(Position::finite(shifted))?;
                c.position = shifted;
                *slot = c;
            }
            state.rebase(|p| p.subtract_vec2(delta))?;
            self.store_header_locked(state, rotation, ignored, &active_buf[..active_count]);
        }
        Ok(())
    }
}

struct CharacterExtension2d<P>(Arc<Shared2d<P>>);

impl<P> Clone for CharacterExtension2d<P> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<P: Position2dWords> WorldExtension for CharacterExtension2d<P> {
    fn extension_id(&self) -> u32 {
        self.0.extension_id
    }

    fn capture_tier1(&self, out: &mut Vec<u8>) {
        self.0.write_state(out);
    }

    fn restore_tier1(&mut self, bytes: &[u8]) -> Result {
        self.0.read_state(bytes)
    }

    fn encode_deterministic(&self, hasher: &mut CanonicalHasher) {
        self.0.write_state(hasher);
    }

    fn on_shift_origin_2d(&mut self, delta: Vec2) -> Result {
        self.0.on_shift_origin_2d(delta)
    }
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn parse_state_2d_array<'a, P: Position<Vec2>>(
    bytes: &'a [u8],
    config_digest: [u8; 32],
    surface_digest: [u8; 32],
    static_cfg: StaticConfig,
    surface_count: usize,
    has_surface: impl Fn(ShapeId) -> bool,
    digest_of: impl Fn(CharacterShapeId) -> Option<[u8; 32]>,
    active_buf: &mut [CharacterContact<Vec2, P>; MAX_ACTIVE_CONTACTS],
) -> Result<(
    Runtime<Vec2, P>,
    Rot2,
    Option<Surface>,
    usize,
    usize,
    &'a [u8],
)> {
    let mut input = Read(bytes);
    input.read_header(config_digest)?;
    check(input.take::<32>()? == surface_digest)?;
    let rotation = Rot2 {
        cos: input.float()?,
        sin: input.float()?,
    };
    check(rotation_valid(rotation))?;
    let ignored = Surface::read_optional(&mut input)?;
    let mut params = DynamicTuning::<Vec2>::read(&mut input, true)?;
    let flags = input.word()?;
    check(flags & !RUNTIME_FLAG_ALL == 0)?;
    let max_hits_exceeded = flags & RUNTIME_FLAG_MAX_HITS_EXCEEDED != 0;
    let proxy_shape_dirty = flags & RUNTIME_FLAG_PROXY_SHAPE_DIRTY != 0;
    params.enhanced_internal_edge_removal =
        flags & RUNTIME_FLAG_ENHANCED_INTERNAL_EDGE_REMOVAL != 0;
    if flags & RUNTIME_FLAG_CUSTOM_KNOCKBACK != 0 {
        let kb = KnockbackSettings::read(&mut input)?;
        check(!kb.is_default())?;
        params.knockback = kb;
    }
    let cfg = Tuning::from_parts(static_cfg, params);
    let position = P::read(&mut input)?;
    let velocity = <Vec2 as Vector>::read(&mut input)?;
    let ground = match input.word()? {
        0 => GroundState::OnGround,
        1 => GroundState::OnSteepGround,
        2 => GroundState::NotSupported,
        3 => GroundState::InAir,
        _ => return Err(PhysicsError::InvalidParameter),
    };
    let profile = CharacterShapeId(input.word()?);
    let signature = input.take::<32>()?;
    check(digest_of(profile).is_some_and(|expected| expected == signature))?;
    let support = if matches!(ground, GroundState::OnGround | GroundState::OnSteepGround) {
        let contact = CharacterContact::<Vec2, P>::read(&mut input)?;
        check(
            !contact.is_sensor
                && contact.normal.dot(cfg.up) > 1e-3
                && contact.surface_normal.dot(cfg.up) > 1e-3
                && cfg.in_support_band(contact.separation),
        )?;
        Some(contact)
    } else {
        None
    };
    let departed = Surface::read_optional(&mut input)?;
    check(departed.is_none() || support.is_none())?;
    let active_count = input.word()? as usize;
    check(active_count <= MAX_ACTIVE_CONTACTS)?;
    let mut last_key = None;
    let mut solid_active = 0usize;
    for slot in active_buf[..active_count].iter_mut() {
        let contact = CharacterContact::<Vec2, P>::read(&mut input)?;
        let key = contact.identity_key();
        check(last_key.is_none_or(|prev| prev < key))?;
        last_key = Some(key);
        if !contact.is_sensor {
            solid_active += 1;
        }
        *slot = contact;
    }
    if let Some(contact) = support {
        if ground == GroundState::OnSteepGround {
            check(cfg.steep(contact.surface_normal))?;
        } else {
            check(!cfg.steep(contact.surface_normal) || solid_active >= 2)?;
        }
    }
    let state = Runtime {
        position,
        velocity,
        ground,
        support,
        profile,
        departed,
        params,
        max_hits_exceeded,
        proxy_shape_dirty,
    };
    let allowed = |shape| {
        state.support.is_none_or(|contact| contact.shape != shape)
            && state.departed.is_none_or(|surface| surface.shape != shape)
            && has_surface(shape)
    };
    check(ignored.is_none_or(|ignored| allowed(ignored.shape)))?;
    let count = usize::try_from(input.wide()?).map_err(|_| PhysicsError::InvalidParameter)?;
    check(count <= surface_count && count <= input.0.len() / 16)?;
    let passages_bytes = input.0;
    let mut last_shape: Option<ShapeId> = None;
    for _ in 0..count {
        let surface = Surface::read_optional(&mut input)?.ok_or(PhysicsError::InvalidHandle)?;
        check(
            allowed(surface.shape)
                && ignored.is_none_or(|ignored| ignored.shape != surface.shape)
                && last_shape.is_none_or(|last| last < surface.shape),
        )?;
        last_shape = Some(surface.shape);
    }
    finite((state.velocity + state.carry()).is_finite())?;
    check(input.0.is_empty())?;
    Ok((
        state,
        rotation,
        ignored,
        active_count,
        count,
        passages_bytes,
    ))
}

macro_rules! controller2d {
    ($controller:ident, $scene:ident, $vel_view:ident, $world:ty, $point:ty, $transform:ident, $local:expr, $id:expr, $doc:literal) => {
        #[doc = $doc]
        /// Use an up axis for a platformer or a zero up vector and zero gravity for top-down sliding.
        /// For an optional kinematic proxy, both [`CharacterCommandBuffer2d`] and [`CommandBuffer2d`]
        /// emit `Pose` and `SetShape` updates alongside `ImpulseAtPoint` pushes.
        pub struct $controller {
            static_cfg: StaticConfig,
            filter: QueryFilter2d,
            back_face_mode: BackFaceMode2d,
            follow_platform_rotation: bool,
            proxy: Option<BodyId>,
            proxy_shape: Option<ShapeId>,
            peer_id: Option<u64>,
            config_digest: [u8; 32],
            state: Runtime<Vec2, $point>,
            rotation: Rot2,
            active_contacts: ActiveContacts<Vec2, $point>,
            profiles: Vec<Profile<Shape2d>>,
            surfaces: OneWaySurfaces2d,
            surface_digest: [u8; 32],
            ignored_surface: Option<Surface>,
            passages: Vec<Surface>,
            next_passages: Vec<Surface>,
            extension_id: u32,
            shared: Option<Arc<Shared2d<$point>>>,
            query_scratch: QueryScratch2d<$point>,
            scratch: Scratch<Vec2, $point>,
        }

        impl Clone for $controller {
            fn clone(&self) -> Self {
                let mut passages = Vec::new();
                let mut active_contacts = ActiveContacts::new();
                let (state, rotation, ignored_surface) = if let Some(shared) = &self.shared {
                    shared.load_full(&mut passages, &mut active_contacts.entries)
                } else {
                    passages.clone_from(&self.passages);
                    active_contacts
                        .entries
                        .clone_from(&self.active_contacts.entries);
                    (self.state, self.rotation, self.ignored_surface)
                };
                Self {
                    static_cfg: self.static_cfg,
                    filter: self.filter,
                    back_face_mode: self.back_face_mode,
                    follow_platform_rotation: self.follow_platform_rotation,
                    proxy: self.proxy,
                    proxy_shape: self.proxy_shape,
                    peer_id: self.peer_id,
                    config_digest: self.config_digest,
                    state,
                    rotation,
                    active_contacts,
                    profiles: self.profiles.clone(),
                    surfaces: self.surfaces.clone(),
                    surface_digest: self.surface_digest,
                    ignored_surface,
                    passages,
                    next_passages: Vec::new(),
                    extension_id: self.extension_id,
                    shared: None,
                    query_scratch: QueryScratch2d::default(),
                    scratch: Scratch::default(),
                }
            }
        }

        impl $controller {
            /// Creates a controller with local Y aligned to up, or identity in top-down mode.
            pub fn new(settings: CharacterSettings2d, position: $point) -> Result<Self> {
                finite(Position::finite(position))?;
                let (static_cfg, dynamic_cfg) = settings.split_tuning()?;
                let rotation = align_up(dynamic_cfg.up);
                let filter = settings.filter;
                let back_face_mode = settings.back_face_mode;
                let follow_platform_rotation = settings.follow_platform_rotation;
                let proxy = settings.enable_inner_body;
                let proxy_shape = settings.enable_inner_body_shape;
                let mut digest = CanonicalHasher::new("baryx.character.2d.v2");
                digest.word(size_of::<$point>() as u32);
                static_cfg.write(&mut digest);
                digest.word(back_face_mode as u32);
                digest.word(u32::from(follow_platform_rotation));
                settings.write_filter(&mut digest);
                digest.wide(proxy.unwrap_or(BodyId::NULL).raw());
                digest.wide(proxy_shape.unwrap_or(ShapeId::NULL).raw());
                let surfaces = OneWaySurfaces2d::default();
                let surface_digest = surfaces.digest();
                Ok(Self {
                    static_cfg,
                    filter,
                    back_face_mode,
                    follow_platform_rotation,
                    proxy,
                    proxy_shape,
                    peer_id: None,
                    config_digest: digest.finalize(),
                    state: Runtime::new(position, dynamic_cfg),
                    rotation,
                    active_contacts: ActiveContacts::new(),
                    profiles: vec![profile(settings.shape)?],
                    surfaces,
                    surface_digest,
                    ignored_surface: None,
                    passages: Vec::new(),
                    next_passages: Vec::new(),
                    extension_id: u32::from_le_bytes(*$id),
                    shared: None,
                    query_scratch: QueryScratch2d::default(),
                    scratch: Scratch::default(),
                })
            }

            /// Creates a controller and registers its rollback extension in `world` under
            /// the caller's stable, world-unique `extension_id`.
            ///
            /// Snapshot capture/restore, floating-origin shifts, and `BARYXWLD` binary state
            /// round-trips automatically synchronize with this live handle.
            pub fn register(
                world: &mut $world,
                extension_id: u32,
                settings: CharacterSettings2d,
                position: $point,
            ) -> Result<Self> {
                Self::register_with_one_way_surfaces(
                    world,
                    extension_id,
                    settings,
                    position,
                    OneWaySurfaces2d::default(),
                )
            }

            /// Creates a controller with immutable one-way fixture rules and registers its
            /// rollback extension in `world` under `extension_id`.
            pub fn register_with_one_way_surfaces(
                world: &mut $world,
                extension_id: u32,
                settings: CharacterSettings2d,
                position: $point,
                surfaces: OneWaySurfaces2d,
            ) -> Result<Self> {
                let mut controller = Self::new(settings, position)?
                    .with_extension_id(extension_id)
                    .with_one_way_surfaces(surfaces);
                controller
                    .passages
                    .try_reserve(controller.surfaces.entries.len())
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                controller
                    .next_passages
                    .try_reserve(controller.surfaces.entries.len())
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                let shared = Arc::new(Shared2d::new(
                    extension_id,
                    controller.static_cfg,
                    controller.config_digest,
                    controller.surface_digest,
                    &controller.surfaces,
                    $local,
                    controller.state,
                    controller.rotation,
                    controller.ignored_surface,
                    &controller.passages,
                    controller.active_contacts.as_slice(),
                    &controller.profiles,
                )?);
                world.register_extension(CharacterExtension2d(Arc::clone(&shared)))?;
                controller.shared = Some(shared);
                Ok(controller)
            }

            fn live_state(&self) -> (Runtime<Vec2, $point>, Rot2) {
                if let Some(shared) = &self.shared {
                    let (state, rotation, _) = shared.load_header();
                    (state, rotation)
                } else {
                    (self.state, self.rotation)
                }
            }

            fn sync_from_shared(&mut self) {
                if let Some(shared) = &self.shared {
                    let (state, rotation, ignored) =
                        shared.load_full(&mut self.passages, &mut self.active_contacts.entries);
                    self.state = state;
                    self.rotation = rotation;
                    self.ignored_surface = ignored;
                }
            }

            fn publish_shared(&self) {
                if let Some(shared) = &self.shared {
                    shared.store(
                        self.state,
                        self.rotation,
                        self.ignored_surface,
                        &self.passages,
                        self.active_contacts.as_slice(),
                    );
                }
            }

            fn ensure_shared_profile_capacity(&self, current_len: usize) -> Result {
                if self.shared.is_some() && current_len >= MAX_SHARED_PROFILES {
                    return Err(PhysicsError::CapacityExceeded);
                }
                Ok(())
            }

            fn push_shared_profile(&self, digest: [u8; 32]) -> Result {
                if let Some(shared) = &self.shared {
                    shared.push_profile(digest)?;
                }
                Ok(())
            }

            fn live_active_contact_count(&self) -> usize {
                if let Some(shared) = &self.shared {
                    let _guard = shared.lock.lock();
                    shared.load_header_locked().3
                } else {
                    self.active_contacts.entries.len()
                }
            }

            fn live_active_contact(&self, index: usize) -> Option<CharacterContact2d<$point>> {
                if let Some(shared) = &self.shared {
                    let _guard = shared.lock.lock();
                    let count = shared.load_header_locked().3;
                    (index < count).then(|| shared.load_active_contact_locked(index))
                } else {
                    self.active_contacts.entries.get(index).copied()
                }
            }

            fn copy_live_active_contacts(&self, out: &mut Vec<CharacterContact2d<$point>>) {
                if let Some(shared) = &self.shared {
                    let _guard = shared.lock.lock();
                    let count = shared.load_header_locked().3;
                    out.clear();
                    for i in 0..count {
                        out.push(shared.load_active_contact_locked(i));
                    }
                } else {
                    out.clear();
                    out.extend_from_slice(self.active_contacts.as_slice());
                }
            }

            fn live_has_collided_with(&self, body: BodyId) -> bool {
                if let Some(shared) = &self.shared {
                    let _guard = shared.lock.lock();
                    let count = shared.load_header_locked().3;
                    (0..count).any(|i| {
                        let c = shared.load_active_contact_locked(i);
                        c.peer.is_none() && c.body == body
                    })
                } else {
                    self.active_contacts
                        .entries
                        .iter()
                        .any(|c| c.peer.is_none() && c.body == body)
                }
            }

            fn live_has_collided_with_peer(&self, peer_id: u64) -> bool {
                if let Some(shared) = &self.shared {
                    let _guard = shared.lock.lock();
                    let count = shared.load_header_locked().3;
                    (0..count).any(|i| shared.load_active_contact_locked(i).peer == Some(peer_id))
                } else {
                    self.active_contacts
                        .entries
                        .iter()
                        .any(|c| c.peer == Some(peer_id))
                }
            }

            fn live_can_walk_stairs(&self, displacement: Vec2) -> bool {
                if let Some(shared) = &self.shared {
                    let _guard = shared.lock.lock();
                    let (state, _, _, count) = shared.load_header_locked();
                    let cfg = state.tuning(self.static_cfg);
                    let mut buf = [CharacterContact {
                        body: BodyId::NULL,
                        shape: ShapeId::NULL,
                        peer: None,
                        subshape: 0,
                        material: 0,
                        position: <$point>::default(),
                        normal: Vec2::ZERO,
                        surface_normal: Vec2::ZERO,
                        velocity: Vec2::ZERO,
                        separation: 0.,
                        is_sensor: false,
                        can_push_character: false,
                        can_receive_impulses: false,
                        had_collision: false,
                    }; MAX_ACTIVE_CONTACTS];
                    for (i, slot) in buf[..count].iter_mut().enumerate() {
                        *slot = shared.load_active_contact_locked(i);
                    }
                    motion::can_step(cfg, state, &buf[..count], displacement)
                } else {
                    let cfg = self.state.tuning(self.static_cfg);
                    motion::can_step(
                        cfg,
                        self.state,
                        self.active_contacts.as_slice(),
                        displacement,
                    )
                }
            }

            controller_accessors!(
                $point,
                Vec2,
                Shape2d,
                Rot2,
                CharacterContact2d<$point>,
                true
            );

            /// Builds a read-only peer snapshot for character-vs-character collision with other 2D controllers.
            pub fn as_peer(&self, id: u64) -> CharacterPeer2d<'_, $point> {
                let (state, rotation) = self.live_state();
                let shape_pos = state
                    .position
                    .shifted(rotation.rotate(state.params.shape_offset));
                CharacterPeer2d {
                    id,
                    shape: &self.profiles[state.profile.0 as usize].shape,
                    position: shape_pos,
                    rotation,
                    linear_velocity: (state.velocity + state.carry()).flush_subnormal(),
                    padding: self.static_cfg.padding,
                    mass: state.params.mass,
                }
            }

            /// Checked builder installing one-way rules before world registration (`P2-3a`).
            /// Returns `Err(PhysicsError::InvalidParameter)` if called on an already registered controller.
            pub fn try_with_one_way_surfaces(mut self, surfaces: OneWaySurfaces2d) -> Result<Self> {
                if self.shared.is_some() {
                    return Err(PhysicsError::InvalidParameter);
                }
                self.surface_digest = surfaces.digest();
                self.surfaces = surfaces;
                self.reset_support();
                Ok(self)
            }

            /// Installs one-way fixture rules on a controller. If already registered in a world,
            /// synchronizes the shared rollback table atomically when within capacity (`P2-3a`);
            /// prefer [`Self::register_with_one_way_surfaces`] or [`Self::try_with_one_way_surfaces`].
            pub fn with_one_way_surfaces(mut self, surfaces: OneWaySurfaces2d) -> Self {
                let digest = surfaces.digest();
                if let Some(shared) = &self.shared {
                    if shared.update_surfaces(&surfaces, digest).is_ok() {
                        self.sync_from_shared();
                        self.surface_digest = digest;
                        self.surfaces = surfaces;
                        self.reset_support();
                        self.publish_shared();
                    }
                    return self;
                }
                self.surface_digest = digest;
                self.surfaces = surfaces;
                self.reset_support();
                self
            }

            /// Drops through the current one-way support, ignoring it until leaving its contact band.
            /// Returns false if the character has no registered walkable one-way support.
            pub fn request_drop_through(&mut self) -> bool {
                self.sync_from_shared();
                let Some(contact) = self.state.support.filter(|hit| {
                    hit.peer.is_none()
                        && self.state.ground == GroundState::OnGround
                        && self.surfaces.get(hit.shape).is_some()
                }) else {
                    return false;
                };
                self.ignored_surface = Some(contact.surface());
                self.state.velocity = (self.state.velocity + self.state.carry()).flush_subnormal();
                self.state.detach();
                self.state.departed = None;
                self.publish_shared();
                true
            }

            /// Subtracts an absolute coordinate delta from the character, cached support, and active contacts.
            /// A hybrid world's local frame change alone leaves absolute coordinates intact.
            pub fn shift_origin(&mut self, delta: $point) -> Result {
                self.sync_from_shared();
                let mut next = self.state;
                next.rebase(|p| p - delta)?;
                self.active_contacts.rebase(|p| p - delta)?;
                self.state = next;
                self.publish_shared();
                Ok(())
            }

            fn validate_proxy(&self, query: &QueryView2d<'_, $world>) -> Result {
                if let Some(body) = self.proxy {
                    let kind = query.body_type(body).ok_or(PhysicsError::InvalidHandle)?;
                    check(
                        kind == BodyType::Kinematic && query.is_body_enabled(body) == Some(true),
                    )?;
                }
                if let Some(shape) = self.proxy_shape
                    && query.shape(shape).is_none()
                {
                    return Err(PhysicsError::InvalidHandle);
                }
                Ok(())
            }

            fn proxy_pose_for(state: Runtime<Vec2, $point>, rotation: Rot2) -> ($point, Rot2) {
                let pos = if state.params.shape_offset == Vec2::ZERO {
                    state.position
                } else {
                    state
                        .position
                        .shifted(rotation.rotate(state.params.shape_offset))
                };
                (pos, rotation)
            }

            fn probe_proxy_shape(
                &mut self,
                query: &QueryView2d<'_, $world>,
                proxy: BodyId,
            ) -> Result<Option<ShapeId>> {
                let Some(tf) = query.body_transform(proxy) else {
                    return Ok(None);
                };
                let filter = QueryFilter2d {
                    body_types: 1 << (BodyType::Kinematic as u8),
                    sensor_mode: SensorMode::Exclude,
                    ..QueryFilter2d::ALL
                };
                let probe_shape = &self.profiles[self.state.profile.0 as usize].shape;
                query.collide_shape(
                    probe_shape,
                    $transform { p: tf.p, q: tf.q },
                    0.01,
                    filter,
                    &mut self.query_scratch.hits,
                )?;
                Ok(self
                    .query_scratch
                    .hits
                    .iter()
                    .find(|hit| hit.body == proxy)
                    .map(|hit| hit.shape))
            }

            fn emit_proxy_sync(
                &mut self,
                query: &QueryView2d<'_, $world>,
                commands: &mut impl CharacterCommands2d<$point>,
                sync_shape: bool,
            ) -> Result {
                let Some(proxy) = self.proxy else {
                    return Ok(());
                };
                let (pos, rot) = Self::proxy_pose_for(self.state, self.rotation);
                // Always emit Pose (not Target!) for 2D/3D InnerBody parity (P0-7).
                commands.push_proxy_pose(proxy, pos, rot);
                if sync_shape && self.state.proxy_shape_dirty {
                    let target_shape_id = if let Some(sid) = self.proxy_shape {
                        Some(sid)
                    } else {
                        self.probe_proxy_shape(query, proxy)?
                    };
                    if let Some(sid) = target_shape_id
                        && let Some(mut desc) = query.shape(sid)
                    {
                        desc.shape = self.profiles[self.state.profile.0 as usize].shape.clone();
                        commands.push_proxy_shape(proxy, sid, desc);
                    }
                    self.state.proxy_shape_dirty = false;
                    self.publish_shared();
                }
                Ok(())
            }

            /// Queues the current inner-body pose (`Pose`) and any pending shape change (`SetShape`)
            /// into either [`CharacterCommandBuffer2d`] or [`CommandBuffer2d`] (`P0-7`).
            pub fn sync_inner_body(
                &mut self,
                query: &QueryView2d<'_, $world>,
                commands: &mut impl CharacterCommands2d<$point>,
            ) -> Result {
                self.validate_proxy(query)?;
                self.sync_from_shared();
                self.emit_proxy_sync(query, commands, true)
            }

            /// Refreshes the cached support point velocity plus conveyor tangent speed from this query epoch.
            pub fn update_ground_velocity(&mut self, query: &QueryView2d<'_, $world>) -> Result {
                self.sync_from_shared();
                motion::refresh_velocity(&mut self.state, |contact| {
                    if contact.peer.is_some() {
                        return Ok(Some(contact.velocity));
                    }
                    if query.is_body_enabled(contact.body) == Some(true) {
                        let base = query
                            .velocity_at_point(contact.body, contact.position)
                            .ok_or(PhysicsError::NonFinite)?;
                        let conv = conveyor_velocity_2d(query, contact);
                        Ok(Some((base + conv).flush_subnormal()))
                    } else {
                        Ok(None)
                    }
                })?;
                self.publish_shared();
                Ok(())
            }

            /// Refreshes the cached support velocity matching `step()`'s carrier chord at the character origin
            /// plus conveyor tangent speed (`P1-3`).
            pub fn update_ground_velocity_for_step(
                &mut self,
                query: &QueryView2d<'_, $world>,
                dt: f32,
            ) -> Result {
                finite(dt.is_finite())?;
                check((1e-8..=1e3).contains(&dt))?;
                self.sync_from_shared();
                let position = self.state.position;
                motion::refresh_velocity(&mut self.state, |contact| {
                    if contact.peer.is_some() {
                        return Ok(Some(contact.velocity));
                    }
                    if query.is_body_enabled(contact.body) != Some(true) {
                        return Ok(None);
                    }
                    let conv = conveyor_velocity_2d(query, contact);
                    match query.body_type(contact.body) {
                        Some(BodyType::Kinematic) => {
                            let start = query
                                .body_transform(contact.body)
                                .ok_or(PhysicsError::InvalidHandle)?;
                            let end = query.predicted_step_pose(contact.body, dt)?;
                            let motion = StepMotion::new(start.p, end.p, start.q, end.q);
                            let chord = motion.displacement(position, 1.) * (1. / dt);
                            Ok(Some((chord + conv).flush_subnormal()))
                        }
                        Some(BodyType::Dynamic) => {
                            let view = $vel_view { query, peers: &[] };
                            let base = if let Some(motion) = view.dynamic_motion(contact.body, dt) {
                                motion.displacement(position, 1.) * (1. / dt)
                            } else {
                                query
                                    .velocity_at_point(contact.body, position)
                                    .ok_or(PhysicsError::NonFinite)?
                            };

                            Ok(Some((base + conv).flush_subnormal()))
                        }
                        Some(BodyType::Static) => Ok(Some(conv.flush_subnormal())),
                        None => Ok(None),
                    }
                })?;
                self.publish_shared();
                Ok(())
            }

            /// Re-queries active contacts and ground support at the current pose without moving (`P1-7`).
            pub fn refresh_contacts(&mut self, query: &QueryView2d<'_, $world>) -> Result {
                self.refresh_contacts_with(query, &[], &mut DefaultContactListener)
            }

            /// Re-queries active contacts and ground support with optional peer characters and a contact listener.
            pub fn refresh_contacts_with(
                &mut self,
                query: &QueryView2d<'_, $world>,
                peers: &[CharacterPeer2d<'_, $point>],
                listener: &mut impl CharacterContactListener<Vec2, $point>,
            ) -> Result {
                self.validate_proxy(query)?;
                validate_peers_2d(peers)?;
                self.sync_from_shared();
                let cfg = self.state.tuning(self.static_cfg);
                let mut scene = bind_scene!(
                    self,
                    $scene,
                    query,
                    self.state.profile,
                    self.rotation,
                    cfg,
                    passages,
                    peers
                );
                motion::refresh_contacts(
                    cfg,
                    &mut self.state,
                    &mut self.active_contacts,
                    &mut scene,
                    listener,
                    &mut self.scratch,
                )?;
                self.publish_shared();
                Ok(())
            }

            /// Runs recovery, sliding and pushing without stair or floor assists.
            pub fn update(
                &mut self,
                dt: f32,
                gravity: Vec2,
                query: &QueryView2d<'_, $world>,
                commands: &mut impl CharacterCommands2d<$point>,
            ) -> Result {
                self.extended_update(
                    dt,
                    gravity,
                    UpdateSettings {
                        walk_stairs: false,
                        stick_to_floor: false,
                    },
                    query,
                    commands,
                )
            }

            /// Runs recovery, sliding and pushing with optional peer characters and a contact listener.
            #[allow(clippy::too_many_arguments)]
            pub fn update_with(
                &mut self,
                dt: f32,
                gravity: Vec2,
                query: &QueryView2d<'_, $world>,
                peers: &[CharacterPeer2d<'_, $point>],
                listener: &mut impl CharacterContactListener<Vec2, $point>,
                commands: &mut impl CharacterCommands2d<$point>,
            ) -> Result {
                self.extended_update_with(
                    dt,
                    gravity,
                    UpdateSettings {
                        walk_stairs: false,
                        stick_to_floor: false,
                    },
                    query,
                    peers,
                    listener,
                    commands,
                )
            }

            /// Runs one fixed-duration motion tick and appends ordered pushes and proxy commands.
            pub fn extended_update(
                &mut self,
                dt: f32,
                gravity: Vec2,
                settings: CharacterUpdateSettings2d,
                query: &QueryView2d<'_, $world>,
                commands: &mut impl CharacterCommands2d<$point>,
            ) -> Result {
                self.extended_update_with(
                    dt,
                    gravity,
                    settings,
                    query,
                    &[],
                    &mut DefaultContactListener,
                    commands,
                )
            }

            /// Runs one fixed-duration motion tick with character-vs-character peers and a contact listener.
            #[allow(clippy::too_many_arguments)]
            pub fn extended_update_with(
                &mut self,
                dt: f32,
                gravity: Vec2,
                settings: CharacterUpdateSettings2d,
                query: &QueryView2d<'_, $world>,
                peers: &[CharacterPeer2d<'_, $point>],
                listener: &mut impl CharacterContactListener<Vec2, $point>,
                commands: &mut impl CharacterCommands2d<$point>,
            ) -> Result {
                finite(dt.is_finite() && gravity.is_finite())?;
                check((1e-8..=1e3).contains(&dt))?;
                self.validate_proxy(query)?;
                validate_peers_2d(peers)?;
                self.sync_from_shared();
                let cfg = self.state.tuning(self.static_cfg);
                self.next_passages.clone_from(&self.passages);
                let mut scene = bind_scene!(
                    self,
                    $scene,
                    query,
                    self.state.profile,
                    self.rotation,
                    cfg,
                    next_passages,
                    peers
                );
                let state = motion::step(
                    cfg,
                    self.state,
                    &mut self.active_contacts,
                    dt,
                    gravity,
                    settings,
                    &mut scene,
                    listener,
                    &mut self.scratch,
                )?;
                let ignored = scene.retained_drop_through(state.position, dt)?;
                self.rotation = scene.rotation;
                for push in &self.scratch.pushes {
                    commands.push_impulse_at_point(push.body, push.impulse, push.point);
                }
                self.state = state;
                self.ignored_surface = ignored;
                core::mem::swap(&mut self.passages, &mut self.next_passages);
                self.emit_proxy_sync(query, commands, true)?;
                self.publish_shared();
                Ok(())
            }

            /// Tries an upward, forward and downward sweep from the current pose.
            pub fn walk_stairs(
                &mut self,
                displacement: Vec2,
                query: &QueryView2d<'_, $world>,
            ) -> Result<bool> {
                self.walk_stairs_with(displacement, query, &[], &mut DefaultContactListener)
            }
            /// Applies the same peer filtering and contact listener as an extended update.
            pub fn walk_stairs_with(
                &mut self,
                displacement: Vec2,
                query: &QueryView2d<'_, $world>,
                peers: &[CharacterPeer2d<'_, $point>],
                listener: &mut impl CharacterContactListener<Vec2, $point>,
            ) -> Result<bool> {
                self.validate_proxy(query)?;
                validate_peers_2d(peers)?;
                finite(displacement.length_squared().is_finite())?;
                self.sync_from_shared();
                let cfg = self.state.tuning(self.static_cfg);
                if !motion::stair_preconditions(cfg, self.state, displacement) {
                    return Ok(false);
                }
                let mut scene = bind_scene!(
                    self,
                    $scene,
                    query,
                    self.state.profile,
                    self.rotation,
                    cfg,
                    passages,
                    peers
                );

                let Some((position, contact)) = motion::stairs(
                    cfg,
                    self.state.position,
                    displacement,
                    &mut scene,
                    listener,
                    &mut self.scratch,
                )?
                else {
                    return Ok(false);
                };
                let mut state = self.state;
                state.position = position;
                motion::install_ground(
                    cfg,
                    &mut state,
                    &mut self.active_contacts,
                    contact,
                    &scene,
                    listener,
                )?;
                self.state = state;
                self.publish_shared();
                Ok(true)
            }

            /// Tries a downward support sweep. Does nothing in top-down mode or during a jump.
            pub fn stick_to_floor(&mut self, query: &QueryView2d<'_, $world>) -> Result<bool> {
                self.stick_to_floor_with(query, &[], &mut DefaultContactListener)
            }
            /// Applies the same peer filtering and contact listener as an extended update.
            pub fn stick_to_floor_with(
                &mut self,
                query: &QueryView2d<'_, $world>,
                peers: &[CharacterPeer2d<'_, $point>],
                listener: &mut impl CharacterContactListener<Vec2, $point>,
            ) -> Result<bool> {
                self.validate_proxy(query)?;
                validate_peers_2d(peers)?;
                self.sync_from_shared();
                let cfg = self.state.tuning(self.static_cfg);
                let mut scene = bind_scene!(
                    self,
                    $scene,
                    query,
                    self.state.profile,
                    self.rotation,
                    cfg,
                    passages,
                    peers
                );

                let snapped = motion::stick_to_floor(
                    cfg,
                    &mut self.state,
                    &mut self.active_contacts,
                    &mut scene,
                    listener,
                )?;
                if snapped {
                    self.publish_shared();
                }
                Ok(snapped)
            }

            /// Tries a registered shape, preserving foot height in platformer mode.
            /// Returns whether clearance was sufficient for the swap.
            pub fn set_shape(
                &mut self,
                id: CharacterShapeId,
                query: &QueryView2d<'_, $world>,
            ) -> Result<bool> {
                self.set_shape_with_tolerance(id, self.static_cfg.tolerance, None, query)
            }

            /// Tries a registered shape allowing up to `max_penetration_depth` overlap and optional `dt` (`P1-7`).
            pub fn set_shape_with_tolerance(
                &mut self,
                id: CharacterShapeId,
                max_penetration_depth: f32,
                dt: Option<f32>,
                query: &QueryView2d<'_, $world>,
            ) -> Result<bool> {
                self.set_shape_with_listener(
                    id,
                    max_penetration_depth,
                    dt,
                    query,
                    &[],
                    &mut DefaultContactListener,
                )
            }
            /// Applies the same peer filtering and contact listener as an extended update.
            pub fn set_shape_with_listener(
                &mut self,
                id: CharacterShapeId,
                max_penetration_depth: f32,
                dt: Option<f32>,
                query: &QueryView2d<'_, $world>,
                peers: &[CharacterPeer2d<'_, $point>],
                listener: &mut impl CharacterContactListener<Vec2, $point>,
            ) -> Result<bool> {
                self.validate_proxy(query)?;
                validate_peers_2d(peers)?;
                if let Some(dt) = dt {
                    finite(dt.is_finite())?;
                    check((1e-8..=1e3).contains(&dt))?;
                }
                self.sync_from_shared();
                let cfg = self.state.tuning(self.static_cfg);
                let shape = &self
                    .profiles
                    .get(id.0 as usize)
                    .ok_or(PhysicsError::InvalidHandle)?
                    .shape;
                let current_shape = &self.profiles[self.state.profile.0 as usize].shape;
                let position = if cfg.up == Vec2::ZERO {
                    self.state.position
                } else {
                    let change = bottom(current_shape, self.rotation, cfg.up)
                        - bottom(shape, self.rotation, cfg.up);
                    self.state.position.shifted(cfg.up * change)
                };
                let mut scene =
                    bind_scene!(self, $scene, query, id, self.rotation, cfg, passages, peers);
                let candidate = Runtime {
                    position,
                    profile: id,
                    proxy_shape_dirty: self.state.proxy_shape_dirty || id != self.state.profile,
                    ..self.state
                };

                let Some(state) = motion::swap_shape(
                    cfg,
                    candidate,
                    Some(&mut self.active_contacts),
                    max_penetration_depth,
                    dt,
                    &mut scene,
                    listener,
                    &mut self.scratch,
                )?
                else {
                    return Ok(false);
                };
                self.state = state;
                self.publish_shared();
                Ok(true)
            }

            /// Tries a registered shape and immediately queues inner-body `Pose` + `SetShape` commands on success.
            pub fn set_shape_with_commands(
                &mut self,
                id: CharacterShapeId,
                max_penetration_depth: f32,
                dt: Option<f32>,
                query: &QueryView2d<'_, $world>,
                commands: &mut impl CharacterCommands2d<$point>,
            ) -> Result<bool> {
                let swapped =
                    self.set_shape_with_tolerance(id, max_penetration_depth, dt, query)?;
                if swapped {
                    self.emit_proxy_sync(query, commands, true)?;
                }
                Ok(swapped)
            }

            /// Attempts to switch to registered shape `id`, preserving foot height in platformer mode.
            ///
            /// If the centered pose is blocked beyond `max_penetration_depth`, deterministically
            /// searches bounded lateral and vertical clearance offsets within `max_offset` meters
            /// (rejecting offsets that cannot be reached without tunneling through walls) and
            /// commits the nearest collision-free pose. Returns `Ok(Some(applied_offset))` on
            /// success (`Vec2::ZERO` if centered succeeded), or `Ok(None)` without mutating state
            /// when no valid offset exists (such as inside a low tunnel).
            pub fn try_switch_shape_with_offset(
                &mut self,
                id: CharacterShapeId,
                max_offset: f32,
                max_penetration_depth: f32,
                query: &QueryView2d<'_, $world>,
            ) -> Result<Option<Vec2>> {
                finite(max_offset.is_finite() && max_penetration_depth.is_finite())?;
                check(max_offset >= 0.0 && max_penetration_depth >= 0.0)?;
                self.validate_proxy(query)?;
                self.sync_from_shared();
                let cfg = self.state.tuning(self.static_cfg);
                let target_shape = &self
                    .profiles
                    .get(id.0 as usize)
                    .ok_or(PhysicsError::InvalidHandle)?
                    .shape;
                let current_id = self.state.profile;
                let current_shape = &self.profiles[current_id.0 as usize].shape;
                let foot_delta = if cfg.up == Vec2::ZERO {
                    Vec2::ZERO
                } else {
                    let change = bottom(current_shape, self.rotation, cfg.up)
                        - bottom(target_shape, self.rotation, cfg.up);
                    (cfg.up * change).flush_subnormal()
                };
                let center_shift = self
                    .rotation
                    .rotate(
                        shape_center_local_2d(target_shape) - shape_center_local_2d(current_shape),
                    )
                    .flush_subnormal();
                let orig_pos = self.state.position;
                let base_pos = orig_pos.shifted(foot_delta);
                let mut listener = DefaultContactListener;
                let centered_disp = (foot_delta + center_shift).flush_subnormal();
                let centered_reachable = motion::can_reach_shape_switch(
                    cfg,
                    orig_pos,
                    base_pos,
                    centered_disp,
                    |use_target, start, delta| {
                        let sweep_id = if use_target { id } else { current_id };
                        let mut sweep_scene = bind_scene!(
                            self,
                            $scene,
                            query,
                            sweep_id,
                            self.rotation,
                            cfg,
                            passages,
                            &[]
                        );
                        motion::can_reach_offset(cfg, start, delta, &mut sweep_scene)
                    },
                )?;
                let centered_candidate = Runtime {
                    position: base_pos,
                    profile: id,
                    proxy_shape_dirty: self.state.proxy_shape_dirty || id != current_id,
                    ..self.state
                };
                {
                    let mut scene =
                        bind_scene!(self, $scene, query, id, self.rotation, cfg, passages, &[]);
                    let centered_fit = motion::swap_shape(
                        cfg,
                        centered_candidate,
                        centered_reachable.then_some(&mut self.active_contacts),
                        max_penetration_depth,
                        None,
                        &mut scene,
                        &mut listener,
                        &mut self.scratch,
                    )?;
                    if centered_reachable && let Some(state) = centered_fit {
                        self.state = state;
                        self.publish_shared();
                        return Ok(Some(Vec2::ZERO));
                    }
                }
                if max_offset <= cfg.tolerance * 0.5 {
                    return Ok(None);
                }
                let mut offsets = [Vec2::ZERO; 64];
                let count = motion::generate_clearance_offsets(
                    cfg,
                    self.rotation,
                    max_offset,
                    &self.scratch.reduced,
                    &mut offsets,
                );
                for &offset in &offsets[..count] {
                    let cand_pos = base_pos.shifted(offset);
                    let total_disp = (foot_delta + offset + center_shift).flush_subnormal();
                    let reachable = motion::can_reach_shape_switch(
                        cfg,
                        orig_pos,
                        cand_pos,
                        total_disp,
                        |use_target, start, delta| {
                            let sweep_id = if use_target { id } else { current_id };
                            let mut sweep_scene = bind_scene!(
                                self,
                                $scene,
                                query,
                                sweep_id,
                                self.rotation,
                                cfg,
                                passages,
                                &[]
                            );
                            motion::can_reach_offset(cfg, start, delta, &mut sweep_scene)
                        },
                    )?;
                    if !reachable {
                        continue;
                    }
                    let candidate = Runtime {
                        position: cand_pos,
                        profile: id,
                        proxy_shape_dirty: self.state.proxy_shape_dirty || id != current_id,
                        ..self.state
                    };
                    let mut target_scene =
                        bind_scene!(self, $scene, query, id, self.rotation, cfg, passages, &[]);
                    if let Some(state) = motion::swap_shape(
                        cfg,
                        candidate,
                        Some(&mut self.active_contacts),
                        max_penetration_depth,
                        None,
                        &mut target_scene,
                        &mut listener,
                        &mut self.scratch,
                    )? {
                        self.state = state;
                        self.publish_shared();
                        return Ok(Some(offset));
                    }
                }
                Ok(None)
            }

            /// Deterministic 4-stage ledge / mantle probe: sweeps forward wall, probes downward
            /// past the lip for a walkable top surface, validates overhead ceiling and standing
            /// capsule clearance, and returns exact climbable ledge geometry without mutating state.
            pub fn probe_ledge(
                &mut self,
                forward: Vec2,
                settings: LedgeProbeSettings,
                query: &QueryView2d<'_, $world>,
            ) -> Result<Option<LedgeHit2d<$point>>> {
                self.validate_proxy(query)?;
                self.sync_from_shared();
                let cfg = self.state.tuning(self.static_cfg);
                let mut scene = bind_scene!(
                    self,
                    $scene,
                    query,
                    self.state.profile,
                    self.rotation,
                    cfg,
                    passages,
                    &[]
                );
                motion::probe_ledge(
                    cfg,
                    self.state,
                    forward,
                    settings,
                    &mut scene,
                    &mut self.scratch,
                )
            }

            /// Samples the character's current submersion fraction, swimming status, head submersion,
            /// and fluid velocity against a [`BuoyancySurface2d`] without modifying velocity.
            pub fn sample_swimming_state(
                &self,
                surface: &BuoyancySurface2d<$point>,
                settings: SwimmingSettings,
            ) -> Result<SwimmingState2d> {
                surface.validate()?;
                let settings = settings.validate()?;
                let (state, rotation) = self.live_state();
                let shape = &self.profiles[state.profile.0 as usize].shape;
                let rel_tf = Transform2 {
                    p: rotation.rotate(state.params.shape_offset),
                    q: rotation,
                };
                let sub = submerged_area_relative_2d(
                    shape,
                    state.position.into(),
                    rel_tf,
                    surface.surface_point.into(),
                    surface.surface_normal,
                )?;
                let head_submerged = head_submerged_2d(
                    shape,
                    state.position,
                    rotation,
                    state.params.shape_offset,
                    state.params.up,
                    surface,
                    settings.head_height_fraction,
                );
                let frac = sub.submerged_fraction;
                Ok(SwimmingState {
                    submerged_fraction: frac,
                    is_swimming: frac >= settings.swim_submersion_threshold,
                    head_submerged,
                    fluid_velocity: if frac > 0.0 {
                        surface.fluid_velocity
                    } else {
                        Vec2::ZERO
                    },
                })
            }

            /// Integrates deterministic Archimedes buoyancy acceleration, passive implicit linear +
            /// quadratic water drag, and fluid current drift against a [`BuoyancySurface2d`].
            ///
            /// Call before [`Self::extended_update`] on each fixed tick. Equilibrium depth satisfies
            /// `submerged_fraction == body_density / fluid_density` (where `body_density` defaults to
            /// `mass / active_shape_area`).
            pub fn apply_buoyancy(
                &mut self,
                dt: f32,
                gravity: Vec2,
                surface: &BuoyancySurface2d<$point>,
                settings: SwimmingSettings,
            ) -> Result<SwimmingState2d> {
                finite(dt.is_finite() && gravity.is_finite())?;
                check((1e-8..=1e3).contains(&dt))?;
                surface.validate()?;
                let settings = settings.validate()?;
                self.sync_from_shared();
                let shape = &self.profiles[self.state.profile.0 as usize].shape;
                let rotation = self.rotation;
                let rel_tf = Transform2 {
                    p: rotation.rotate(self.state.params.shape_offset),
                    q: rotation,
                };
                let sub = submerged_area_relative_2d(
                    shape,
                    self.state.position.into(),
                    rel_tf,
                    surface.surface_point.into(),
                    surface.surface_normal,
                )?;
                let head_submerged = head_submerged_2d(
                    shape,
                    self.state.position,
                    rotation,
                    self.state.params.shape_offset,
                    self.state.params.up,
                    surface,
                    settings.head_height_fraction,
                );
                let frac = sub.submerged_fraction;
                let swim_state = SwimmingState {
                    submerged_fraction: frac,
                    is_swimming: frac >= settings.swim_submersion_threshold,
                    head_submerged,
                    fluid_velocity: if frac > 0.0 {
                        surface.fluid_velocity
                    } else {
                        Vec2::ZERO
                    },
                };
                if frac <= 0.0 {
                    return Ok(swim_state);
                }
                let ratio = if let Some(rho_body) = settings.body_density {
                    (f64::from(surface.fluid_density) / f64::from(rho_body)) * f64::from(frac)
                } else if sub.total_area > 0.0 {
                    (sub.submerged_area * f64::from(surface.fluid_density))
                        / f64::from(self.state.params.mass)
                } else {
                    0.0
                };
                let upthrust_scale = (ratio
                    * f64::from(surface.buoyancy_scale)
                    * f64::from(settings.buoyancy_scale)) as f32;
                finite(upthrust_scale.is_finite())?;
                let a_buoy = (-gravity * upthrust_scale).flush_subnormal();
                let carry = self.state.carry();
                let v_world = (self.state.velocity + carry).flush_subnormal();
                let v_rel = (v_world - surface.fluid_velocity).flush_subnormal();
                let k_lin = (settings.linear_drag + surface.linear_drag) * frac;
                let k_quad = settings.quadratic_drag * v_rel.length() * frac;
                let alpha = (k_lin + k_quad) * dt;
                finite(alpha.is_finite())?;
                let v_rel_damped = (v_rel * (1.0 / (1.0 + alpha))).flush_subnormal();
                let v_next_world =
                    (surface.fluid_velocity + v_rel_damped + a_buoy * dt).flush_subnormal();
                let mut relative = (v_next_world - carry).flush_subnormal();
                finite(v_next_world.is_finite() && relative.is_finite())?;
                let up = self.state.params.up;
                if self.state.ground == GroundState::OnGround && up != Vec2::ZERO {
                    let prev_rel_up = self.state.velocity.dot(up);
                    let free_rel_up = (v_next_world + gravity * dt - carry).dot(up);
                    if prev_rel_up <= 1.0e-4 && free_rel_up <= 1.0e-6 {
                        let cap_up = min_f32(prev_rel_up, 0.0);
                        let excess = relative.dot(up) - cap_up;
                        if excess > 0.0 {
                            relative = (relative - up * excess).flush_subnormal();
                        }
                    }
                }
                self.state.velocity = relative;
                self.publish_shared();
                Ok(swim_state)
            }

            /// Clearance-checked rotation update rejecting orientations penetrating beyond `max_penetration_depth`.
            pub fn set_rotation_checked(
                &mut self,
                rotation: Rot2,
                max_penetration_depth: f32,
                query: &QueryView2d<'_, $world>,
            ) -> Result<bool> {
                let rotation = validate_rotation(rotation)?;
                finite(max_penetration_depth.is_finite())?;
                check(max_penetration_depth >= 0.)?;
                self.validate_proxy(query)?;
                self.sync_from_shared();
                let cfg = self.state.tuning(self.static_cfg);
                let mut scene = bind_scene!(
                    self,
                    $scene,
                    query,
                    self.state.profile,
                    rotation,
                    cfg,
                    passages,
                    &[]
                );
                let mut listener = DefaultContactListener;
                let Some(state) = motion::swap_shape(
                    cfg,
                    self.state,
                    Some(&mut self.active_contacts),
                    max_penetration_depth,
                    None,
                    &mut scene,
                    &mut listener,
                    &mut self.scratch,
                )?
                else {
                    return Ok(false);
                };
                self.rotation = rotation;
                self.state = state;
                self.publish_shared();
                Ok(true)
            }

            fn reset_support(&mut self) {
                self.state.detach();
                self.state.departed = None;
                self.state.max_hits_exceeded = false;
                self.ignored_surface = None;
                self.passages.clear();
                self.active_contacts.clear();
            }

            fn write_state(&self, out: &mut impl Write) {
                if let Some(shared) = &self.shared {
                    shared.write_state(out);
                    return;
                }
                out.word(STATE_VERSION);
                out.signature(self.config_digest);
                out.signature(self.surface_digest);
                out.float(self.rotation.cos);
                out.float(self.rotation.sin);
                Surface::write_optional(self.ignored_surface, out);
                self.state
                    .write_with(out, self.active_contacts.as_slice(), |id| {
                        self.profiles[id.0 as usize].digest
                    });
                out.wide(self.passages.len() as u64);
                for &surface in &self.passages {
                    surface.write(out);
                }
            }

            fn read_state(&mut self, bytes: &[u8]) -> Result {
                if let Some(shared) = &self.shared {
                    shared.read_state(bytes)?;
                    self.sync_from_shared();
                    return Ok(());
                }
                let mut active_buf = [CharacterContact {
                    body: BodyId::NULL,
                    shape: ShapeId::NULL,
                    peer: None,
                    subshape: 0,
                    material: 0,
                    position: <$point>::default(),
                    normal: Vec2::ZERO,
                    surface_normal: Vec2::ZERO,
                    velocity: Vec2::ZERO,
                    separation: 0.,
                    is_sensor: false,
                    can_push_character: false,
                    can_receive_impulses: false,
                    had_collision: false,
                }; MAX_ACTIVE_CONTACTS];
                let (state, rotation, ignored, active_count, count, passages_bytes) =
                    parse_state_2d_array(
                        bytes,
                        self.config_digest,
                        self.surface_digest,
                        self.static_cfg,
                        self.surfaces.entries.len(),
                        |shape| self.surfaces.get(shape).is_some(),
                        |id| self.profiles.get(id.0 as usize).map(|entry| entry.digest),
                        &mut active_buf,
                    )?;
                self.next_passages.clear();
                let mut cursor = Read(passages_bytes);
                for _ in 0..count {
                    let surface =
                        Surface::read_optional(&mut cursor)?.ok_or(PhysicsError::InvalidHandle)?;
                    self.next_passages.push(surface);
                }
                self.active_contacts.entries.clear();
                self.active_contacts
                    .entries
                    .extend_from_slice(&active_buf[..active_count]);
                self.state = state;
                self.rotation = rotation;
                self.ignored_surface = ignored;
                core::mem::swap(&mut self.passages, &mut self.next_passages);
                Ok(())
            }
        }

        impl WorldExtension for $controller {
            extension_payload!();

            fn on_shift_origin_2d(&mut self, delta: Vec2) -> Result {
                if let Some(shared) = &self.shared {
                    shared.on_shift_origin_2d(delta)?;
                    self.sync_from_shared();
                    return Ok(());
                }
                // Hybrid queries already expose absolute positions across local frame shifts.
                finite(delta.is_finite())?;
                if $local {
                    self.shift_origin(delta.into())?;
                }
                Ok(())
            }
        }

        impl CharacterCommandBuffer2d<$point> {
            /// Applies inner-body shape updates, pose teleports, and off-center point impulses
            /// in order, consuming the stream on success.
            pub fn apply(&mut self, world: &mut $world) -> Result {
                if self
                    .impulses
                    .iter()
                    .any(|push| world.body_transform(push.body).is_none())
                    || self
                        .poses
                        .iter()
                        .any(|&(body, _, _)| world.body_transform(body).is_none())
                    || self.shape_updates.iter().any(|(body, sid, _)| {
                        world.body_transform(*body).is_none() || world.shape(*sid).is_none()
                    })
                {
                    return Err(PhysicsError::InvalidHandle);
                }
                for (_, sid, desc) in &self.shape_updates {
                    world.replace_shape(*sid, desc.clone())?;
                }
                for &(body, pos, rot) in &self.poses {
                    world.set_body_transform(body, $transform { p: pos, q: rot })?;
                }
                for push in &self.impulses {
                    world.apply_impulse_at_point(push.body, push.impulse, push.point)?;
                }
                self.clear();
                Ok(())
            }
        }

        struct $scene<'a> {
            query: &'a QueryView2d<'a, $world>,
            shape: &'a Shape2d,
            rotation: Rot2,
            start_rotation: Rot2,
            shape_offset: Vec2,
            filter: QueryFilter2d,
            solid_filter: QueryFilter2d,
            back_face_mode: BackFaceMode2d,
            follow_platform_rotation: bool,
            enhanced_internal_edge_removal: bool,
            overflow_excluded: Option<BodyId>,
            scratch: &'a mut QueryScratch2d<$point>,
            surfaces: &'a OneWaySurfaces2d,
            ignored: Option<Surface>,
            passages: &'a mut Vec<Surface>,
            peers: &'a [CharacterPeer2d<'a, $point>],
            self_peer_id: Option<u64>,
            margin: f32,
            radius: f32,
        }

        impl $scene<'_> {
            fn shape_pos(&self, position: $point, rotation: Rot2) -> $point {
                if self.shape_offset == Vec2::ZERO {
                    position
                } else {
                    position.shifted(rotation.rotate(self.shape_offset))
                }
            }

            fn collect_raw(&mut self, position: $point, rotation: Rot2, margin: f32) -> Result {
                let shape_pos = self.shape_pos(position, rotation);
                self.query.collide_shape(
                    self.shape,
                    $transform {
                        p: shape_pos,
                        q: rotation,
                    },
                    margin,
                    self.solid_filter,
                    &mut self.scratch.hits,
                )
            }

            fn published_pose(
                &self,
                position: $point,
                body: BodyId,
                dt: Option<f32>,
            ) -> Result<($point, Rot2)> {
                if let Some(dt) = dt
                    && let Some(motion) = self.step_motion(body, dt)?
                {
                    Ok((
                        motion.rewind(position, 1.),
                        motion.rotation.inverse().compose(self.rotation),
                    ))
                } else {
                    Ok((position, self.rotation))
                }
            }

            fn retained_drop_through(
                &mut self,
                position: $point,
                dt: f32,
            ) -> Result<Option<Surface>> {
                let Some(ignored) = self.ignored else {
                    return Ok(None);
                };
                if self.query.body_transform(ignored.body).is_none() {
                    return Ok(None);
                }
                let (p, q) = self.published_pose(position, ignored.body, Some(dt))?;
                self.collect_raw(p, q, self.margin)?;
                Ok(self
                    .scratch
                    .hits
                    .iter()
                    .any(|hit| hit.shape == ignored.shape && hit.body == ignored.body)
                    .then_some(ignored))
            }

            fn foot(&self, position: $point, rotation: Rot2, witness: $point, normal: Vec2) -> f32 {
                let shape_pos = self.shape_pos(position, rotation);
                shape_pos.difference(witness).dot(normal) + bottom(self.shape, rotation, normal)
            }

            fn solid(
                &self,
                position: $point,
                rotation: Rot2,
                hit: &WorldShapeCastHit2d<$point>,
                sweep: Option<Vec2>,
            ) -> bool {
                let surface = Surface {
                    body: hit.body,
                    shape: hit.shape,
                };
                if self.overflow_excluded == Some(hit.body)
                    || (self.back_face_mode == BackFaceMode2d::IgnoreBackFaces && hit.back_face)
                    || self.ignored == Some(surface)
                    || self.passages.binary_search(&surface).is_ok()
                {
                    return false;
                }
                let Some(rule) = self.surfaces.get(hit.shape) else {
                    return true;
                };
                let Some(body) = self.query.body_transform(hit.body) else {
                    return false;
                };
                let normal = body.q.rotate(rule.normal);
                if hit.surface_normal.dot(normal) <= 0.5
                    || sweep.is_some_and(|delta| delta.dot(normal) >= 0.)
                {
                    return false;
                }
                let foot = self.foot(position, rotation, hit.witness_target, normal);
                foot >= -rule.tolerance
            }

            fn solid_probe(
                &self,
                origin: $point,
                probe_radius: f32,
                hit: &WorldShapeCastHit2d<$point>,
                delta: Vec2,
            ) -> bool {
                let surface = Surface {
                    body: hit.body,
                    shape: hit.shape,
                };
                if self.overflow_excluded == Some(hit.body)
                    || (self.back_face_mode == BackFaceMode2d::IgnoreBackFaces && hit.back_face)
                    || self.ignored == Some(surface)
                    || self.passages.binary_search(&surface).is_ok()
                {
                    return false;
                }
                let Some(rule) = self.surfaces.get(hit.shape) else {
                    return true;
                };
                let Some(body) = self.query.body_transform(hit.body) else {
                    return false;
                };
                let normal = body.q.rotate(rule.normal);
                if hit.surface_normal.dot(normal) <= 0.5 || delta.dot(normal) >= 0. {
                    return false;
                }
                let foot = origin.difference(hit.witness_target).dot(normal) - probe_radius;
                foot >= -rule.tolerance
            }

            fn vel_view(&self) -> $vel_view<'_> {
                $vel_view {
                    query: self.query,
                    peers: self.peers,
                }
            }
        }

        #[derive(Clone, Copy)]
        struct $vel_view<'a> {
            query: &'a QueryView2d<'a, $world>,
            peers: &'a [CharacterPeer2d<'a, $point>],
        }

        impl $vel_view<'_> {
            fn dynamic_motion(
                &self,
                body: BodyId,
                dt: f32,
            ) -> Option<StepMotion<Vec2, $point, Rot2>> {
                let (origin, lin, ang) = self.body_motion_state(body, None)?;
                if ang == 0. {
                    return None;
                }
                Some($scene::step_motion_from_velocities(origin, lin, ang, dt))
            }
            fn peer_by_id(&self, id: u64) -> Option<&CharacterPeer2d<'_, $point>> {
                let idx = self.peers.binary_search_by_key(&id, |p| p.id).ok()?;
                self.peers.get(idx)
            }
        }

        impl SceneVelocity<Vec2, $point> for $vel_view<'_> {
            fn predicted_contact_velocity(
                &self,
                contact: CharacterContact<Vec2, $point>,
                dt: f32,
            ) -> Result<Option<Vec2>> {
                if let Some(peer_id) = contact.peer {
                    return Ok(self.peer_by_id(peer_id).map(|p| p.linear_velocity));
                }
                if self.query.is_body_enabled(contact.body) != Some(true) {
                    return Ok(None);
                }
                let conv = conveyor_velocity_2d(self.query, contact);
                match self.query.body_type(contact.body) {
                    Some(BodyType::Static) => Ok(Some(conv)),
                    Some(BodyType::Kinematic) => {
                        let base = self.query.try_predicted_velocity_at_point(
                            contact.body,
                            contact.position,
                            dt,
                        )?;
                        Ok(Some((base + conv).flush_subnormal()))
                    }
                    Some(BodyType::Dynamic) => {
                        let base = self
                            .query
                            .velocity_at_point(contact.body, contact.position)
                            .ok_or(PhysicsError::NonFinite)?;
                        Ok(Some((base + conv).flush_subnormal()))
                    }
                    None => Ok(None),
                }
            }

            fn contact_velocity(&self, contact: CharacterContact<Vec2, $point>) -> Option<Vec2> {
                if let Some(peer_id) = contact.peer {
                    return self.peer_by_id(peer_id).map(|p| p.linear_velocity);
                }
                let base = self
                    .query
                    .velocity_at_point(contact.body, contact.position)?;
                let conv = conveyor_velocity_2d(self.query, contact);
                Some((base + conv).flush_subnormal())
            }

            fn conveyor_velocity(&self, contact: CharacterContact<Vec2, $point>) -> Vec2 {
                conveyor_velocity_2d(self.query, contact)
            }

            fn body_motion_state(
                &self,
                body: BodyId,
                dt: Option<f32>,
            ) -> Option<($point, Vec2, f32)> {
                let tf = self.query.body_transform(body)?;
                let (lin, ang) = match self.query.body_type(body)? {
                    BodyType::Static => (Vec2::ZERO, 0.0),
                    BodyType::Kinematic => {
                        if let Some(dt) = dt {
                            self.query
                                .try_predicted_step_velocity(body, dt)
                                .ok()
                                .or_else(|| self.query.body_velocity(body))?
                        } else {
                            self.query.body_velocity(body)?
                        }
                    }
                    BodyType::Dynamic => self.query.body_velocity(body)?,
                };
                let mut origin = tf.p;
                if self.query.body_type(body) == Some(BodyType::Dynamic) && ang.abs() > 1e-8 {
                    // At the body origin v - v_com = omega x (origin - com). The component
                    // parallel to omega cancels in both the chord and the point velocity.
                    let dv = self.query.velocity_at_point(body, tf.p)? - lin;
                    origin = tf.p.shifted(Vec2::new(-dv.y, dv.x) * (1. / ang));
                }
                Some((origin, lin, ang))
            }

            fn adjusted_origin(&self, body: BodyId, origin: $point) -> $point {
                // A listener can supply a different rotation axis, including on a stationary
                // body. The public query view exposes inverse effective mass, whose sum over
                // orthogonal directions is a quadratic centered on the world COM. Recover
                // its minimum from symmetric samples only when the angular hook changes it.
                if self.query.body_type(body) != Some(BodyType::Dynamic) {
                    return origin;
                }
                let estimate = (|| {
                    let component = |axis: Vec2, normal: Vec2| -> Option<f32> {
                        let m = |delta| {
                            self.query
                                .inverse_mass_at_point(body, origin.shifted(delta), normal)
                        };
                        let plus = m(axis)?;
                        let minus = m(-axis)?;
                        let curvature = plus + minus - 2. * m(Vec2::ZERO)?;
                        (curvature > 0.).then(|| 0.5 * (minus - plus) / curvature)
                    };
                    Some(Vec2::new(
                        component(Vec2::X, Vec2::Y)?,
                        component(Vec2::Y, Vec2::X)?,
                    ))
                })();
                estimate
                    .filter(|delta| delta.is_finite())
                    .map_or(origin, |delta| origin.shifted(delta))
            }
            fn point_velocity_from_body(
                origin: $point,
                point: $point,
                linear: Vec2,
                angular: f32,
            ) -> Vec2 {
                let arm = point.difference(origin);
                (linear + Vec2::new(-arm.y, arm.x) * angular).flush_subnormal()
            }
        }

        impl SceneVelocity<Vec2, $point> for $scene<'_> {
            fn predicted_contact_velocity(
                &self,
                contact: CharacterContact<Vec2, $point>,
                dt: f32,
            ) -> Result<Option<Vec2>> {
                self.vel_view().predicted_contact_velocity(contact, dt)
            }

            fn contact_velocity(&self, contact: CharacterContact<Vec2, $point>) -> Option<Vec2> {
                self.vel_view().contact_velocity(contact)
            }

            fn conveyor_velocity(&self, contact: CharacterContact<Vec2, $point>) -> Vec2 {
                self.vel_view().conveyor_velocity(contact)
            }

            fn body_motion_state(
                &self,
                body: BodyId,
                dt: Option<f32>,
            ) -> Option<($point, Vec2, f32)> {
                self.vel_view().body_motion_state(body, dt)
            }

            fn adjusted_origin(&self, body: BodyId, origin: $point) -> $point {
                self.vel_view().adjusted_origin(body, origin)
            }
            fn point_velocity_from_body(
                origin: $point,
                point: $point,
                linear: Vec2,
                angular: f32,
            ) -> Vec2 {
                $vel_view::point_velocity_from_body(origin, point, linear, angular)
            }
        }

        impl Scene<Vec2, $point> for $scene<'_> {
            type Rotation = Rot2;

            fn rotation(&self) -> Rot2 {
                self.rotation
            }

            fn foot_offset(&self, up: Vec2) -> f32 {
                bottom(self.shape, self.rotation, up)
                    + self.rotation.rotate(self.shape_offset).dot(up)
            }

            fn shape_mid_up(&self, up: Vec2) -> f32 {
                mid_up(self.shape, self.rotation, up)
            }

            fn shape_radius(&self) -> f32 {
                shape_radius_2d(self.shape)
            }

            fn shape_center(&self) -> Vec2 {
                self.rotation
                    .rotate(self.shape_offset + shape_center_local_2d(self.shape))
                    .flush_subnormal()
            }

            fn dynamic_candidates(
                &mut self,
                position: $point,
                margin: f32,
                out: &mut Vec<Hit<Vec2, $point>>,
            ) -> Result {
                out.clear();
                let dyn_bit = 1u8 << (BodyType::Dynamic as u8);
                let body_types = self.solid_filter.body_types & dyn_bit;
                if body_types == 0 {
                    return Ok(());
                }
                let dyn_filter = QueryFilter2d {
                    body_types,
                    ..self.solid_filter
                };
                let shape_pos = self.shape_pos(position, self.rotation);
                self.query.collide_shape(
                    self.shape,
                    $transform {
                        p: shape_pos,
                        q: self.rotation,
                    },
                    margin,
                    dyn_filter,
                    &mut self.scratch.hits,
                )?;
                for &hit in &self.scratch.hits {
                    if self.overflow_excluded == Some(hit.body) {
                        continue;
                    }
                    if self.solid(position, self.rotation, &hit, None) {
                        out.push(lift(self.query, hit));
                    }
                }
                Ok(())
            }

            fn contacts_at(
                &mut self,
                position: $point,
                rotation: Rot2,
                margin: f32,
                _movement_hint: Option<Vec2>,
                out: &mut Vec<Hit<Vec2, $point>>,
            ) -> Result {
                let shape_pos = self.shape_pos(position, rotation);
                self.query.collide_shape_with_collector(
                    self.shape,
                    $transform {
                        p: shape_pos,
                        q: rotation,
                    },
                    margin,
                    self.filter,
                    &mut self.scratch.edges,
                    self.radius,
                    &mut self.scratch.hits,
                )?;
                out.clear();
                for &hit in &self.scratch.hits {
                    if self.overflow_excluded == Some(hit.body) {
                        continue;
                    }
                    let lifted = lift(self.query, hit);
                    if lifted.contact.is_sensor {
                        out.push(lifted);
                    } else if self.solid(position, rotation, &hit, None) {
                        out.push(lifted);
                    }
                }

                // Pure read-only peer character-vs-character contacts with combined padding (P0-7).
                let simd_mode = self.query.config().simd_mode;
                let ta = Transform2 {
                    p: Vec2::ZERO,
                    q: rotation,
                };
                for peer in self.peers {
                    if self.self_peer_id == Some(peer.id) {
                        continue;
                    }
                    let rel_p = peer.position.difference(shape_pos);
                    if !rel_p.is_finite() {
                        continue;
                    }
                    let tb = Transform2 {
                        p: rel_p,
                        q: peer.rotation,
                    };
                    let m = collide_shape_2d(
                        self.shape,
                        ta,
                        peer.shape,
                        tb,
                        margin + peer.padding,
                        simd_mode,
                    );
                    for i in 0..m.points().len() {
                        if let Some(h) = ShapeCastHit2d::from_manifold(&m, i, ta, tb, 0) {
                            let (sn, _) = target_surface_2d(peer.shape, tb, h.contact_normal);
                            out.push(Hit {
                                fraction: 0.,
                                status: h.status.into(),
                                contact: CharacterContact {
                                    body: BodyId::NULL,
                                    shape: ShapeId::NULL,
                                    peer: Some(peer.id),
                                    subshape: 0,
                                    material: 0,
                                    position: shape_pos.shifted(h.witness_target),
                                    normal: h.contact_normal,
                                    surface_normal: sn,
                                    velocity: peer.linear_velocity,
                                    separation: h.separation - peer.padding,
                                    is_sensor: false,
                                    can_push_character: true,
                                    can_receive_impulses: false,
                                    had_collision: false,
                                },
                            });
                        }
                    }
                }
                Ok(())
            }

            fn cast(
                &mut self,
                position: $point,
                rotation: Rot2,
                delta: Vec2,
                extra_radius: f32,
                support: Option<CharacterContact<Vec2, $point>>,
                dt: Option<f32>,
                listener: &mut impl CharacterContactListener<Vec2, $point>,
                mut accept: impl FnMut(Hit<Vec2, $point>) -> bool,
            ) -> Result<Option<Hit<Vec2, $point>>> {
                let shape_pos = self.shape_pos(position, rotation);
                let vel_view = $vel_view {
                    query: self.query,
                    peers: self.peers,
                };
                let options = ShapeCastOptions2d {
                    extra_convex_radius: extra_radius,
                    back_face_mode: self.back_face_mode,
                    weld_internal_edges: true,
                };
                let mut callback_err: Option<PhysicsError> = None;
                let mut best_world_eval: Option<(f32, ContactKey, Vec2, bool, bool)> = None;
                let raw_world = self.query.cast_shape_with_options(
                    self.shape,
                    $transform {
                        p: shape_pos,
                        q: rotation,
                    },
                    delta,
                    self.solid_filter,
                    options,
                    |hit| {
                        if callback_err.is_some()
                            || !self.solid(position, rotation, hit, Some(delta))
                        {
                            return false;
                        }
                        let mut lifted = lift(self.query, *hit);
                        if support.is_some_and(|s| self.grazes_support(lifted, s, delta))
                            || !accept(lifted)
                        {
                            return false;
                        }
                        match motion::evaluate_sweep_hit(&vel_view, listener, &mut lifted, dt) {
                            Ok(true) => {
                                if best_world_eval
                                    .is_none_or(|(f, _, _, _, _)| lifted.fraction <= f)
                                {
                                    best_world_eval = Some((
                                        lifted.fraction,
                                        lifted.key(),
                                        lifted.contact.velocity,
                                        lifted.contact.can_push_character,
                                        lifted.contact.can_receive_impulses,
                                    ));
                                }
                                true
                            }
                            Ok(false) => false,
                            Err(e) => {
                                callback_err = Some(e);
                                false
                            }
                        }
                    },
                )?;
                if let Some(err) = callback_err {
                    return Err(err);
                }
                let mut best = match raw_world {
                    Some(h) => {
                        let mut winner = lift(self.query, h);
                        if let Some((f, k, v, cp, cr)) = best_world_eval
                            && winner.key() == k
                            && winner.fraction.to_bits() == f.to_bits()
                        {
                            winner.contact.velocity = v;
                            winner.contact.can_push_character = cp;
                            winner.contact.can_receive_impulses = cr;
                            Some(winner)
                        } else if motion::evaluate_sweep_hit(&vel_view, listener, &mut winner, dt)?
                        {
                            Some(winner)
                        } else {
                            None
                        }
                    }
                    None => None,
                };

                // Pure read-only peer sweeps with combined padding (P0-7).
                if !self.peers.is_empty() {
                    let ta = Transform2 {
                        p: Vec2::ZERO,
                        q: rotation,
                    };
                    for peer in self.peers {
                        if self.self_peer_id == Some(peer.id) {
                            continue;
                        }
                        let offset = peer.position.difference_dvec2(shape_pos);
                        if !offset.is_finite() {
                            continue;
                        }
                        let inflated_storage;
                        let query_shape = if extra_radius + peer.padding > 0. {
                            inflated_storage =
                                inflate_shape_2d(self.shape, extra_radius + peer.padding);
                            &inflated_storage
                        } else {
                            self.shape
                        };
                        if let Some(h) = cast_relative_2d(
                            query_shape,
                            ta,
                            Vec2::ZERO,
                            delta,
                            0.,
                            peer.shape,
                            offset,
                            peer.rotation,
                            Vec2::ZERO,
                            0.,
                            1.,
                            64,
                        ) {
                            let mut candidate = Hit {
                                fraction: h.fraction,
                                status: h.status.into(),
                                contact: CharacterContact {
                                    body: BodyId::NULL,
                                    shape: ShapeId::NULL,
                                    peer: Some(peer.id),
                                    subshape: h.subshape,
                                    material: 0,
                                    position: shape_pos.shifted(h.witness_target),
                                    normal: h.contact_normal,
                                    surface_normal: h.surface_normal,
                                    velocity: peer.linear_velocity,
                                    separation: h.separation,
                                    is_sensor: false,
                                    can_push_character: true,
                                    can_receive_impulses: false,
                                    had_collision: false,
                                },
                            };
                            if accept(candidate)
                                && motion::evaluate_sweep_hit(
                                    &vel_view,
                                    listener,
                                    &mut candidate,
                                    dt,
                                )?
                                && best.is_none_or(|old| {
                                    candidate
                                        .fraction
                                        .total_cmp(&old.fraction)
                                        .then(candidate.contact.peer.cmp(&old.contact.peer))
                                        .is_lt()
                                })
                            {
                                best = Some(candidate);
                            }
                        }
                    }
                }
                Ok(best)
            }

            fn step_motion(
                &self,
                body: BodyId,
                dt: f32,
            ) -> Result<Option<StepMotion<Vec2, $point, Rot2>>> {
                if self.query.is_body_enabled(body) != Some(true) {
                    return Ok(None);
                }
                match self.query.body_type(body) {
                    Some(BodyType::Dynamic) => return Ok(self.vel_view().dynamic_motion(body, dt)),
                    Some(BodyType::Kinematic) => {}
                    _ => return Ok(None),
                }

                let start = self
                    .query
                    .body_transform(body)
                    .ok_or(PhysicsError::InvalidHandle)?;
                let end = self.query.predicted_step_pose(body, dt)?;
                Ok(Some(StepMotion::new(start.p, end.p, start.q, end.q)))
            }

            fn follow_rotation(
                &mut self,
                cfg: Tuning<Vec2>,
                position: $point,
                body: BodyId,
                rotation: Rot2,
            ) -> Result {
                // Keep 2D platformer capsules upright unless explicitly opted in (P1-5).
                if cfg.up != Vec2::ZERO && !self.follow_platform_rotation {
                    return Ok(());
                }
                let angle = atan2(rotation.sin, rotation.cos);
                if angle != 0. {
                    let shape_pos = self.shape_pos(position, self.rotation);
                    let hit = self.query.cast_shape_nonlinear_with_collector(
                        self.shape,
                        $transform {
                            p: shape_pos,
                            q: self.rotation,
                        },
                        rotation.rotate(self.rotation.rotate(cfg.shape_offset))
                            - self.rotation.rotate(cfg.shape_offset),
                        angle,
                        self.solid_filter,
                        |hit| {
                            self.solid(position, self.rotation, hit, None)
                                && !(hit.body == body
                                    && hit.surface_normal.dot(cfg.up) >= cfg.slope_cos)
                                && !matches!(
                                    hit.status,
                                    ShapeCastStatus2d::Separating | ShapeCastStatus2d::ZeroMotion
                                )
                        },
                    )?;
                    let applied =
                        hit.map_or(rotation, |hit| Rot2::from_radians(angle * hit.fraction));
                    self.rotation = applied.compose(self.rotation);
                }
                Ok(())
            }

            fn track_passages(
                &mut self,
                position: $point,
                travel: Option<($point, f32)>,
            ) -> Result {
                if self.surfaces.entries.is_empty() {
                    return Ok(());
                }
                self.collect_raw(position, self.rotation, self.margin)?;
                if travel.is_none() {
                    self.passages
                        .retain(|surface| self.query.body_transform(surface.body).is_some());
                    self.scratch.candidates.clear();
                    self.scratch
                        .candidates
                        .extend(self.passages.iter().copied());
                }
                let ignored = self.ignored;
                self.scratch
                    .candidates
                    .extend(self.scratch.hits.iter().filter_map(|hit| {
                        let surface = Surface {
                            body: hit.body,
                            shape: hit.shape,
                        };
                        (self.overflow_excluded != Some(hit.body)
                            && ignored != Some(surface)
                            && self.surfaces.get(hit.shape).is_some())
                        .then_some(surface)
                    }));
                self.scratch.candidates.sort_unstable();
                self.scratch.candidates.dedup();
                for i in 0..self.scratch.candidates.len() {
                    let surface = self.scratch.candidates[i];
                    let Some(rule) = self.surfaces.get(surface.shape) else {
                        continue;
                    };
                    let Some(body) = self.query.body_transform(surface.body) else {
                        continue;
                    };
                    let (p, q) =
                        self.published_pose(position, surface.body, travel.map(|(_, dt)| dt))?;
                    self.collect_raw(p, q, 0.)?;
                    let normal = body.q.rotate(rule.normal);
                    let mut overlapping = false;
                    let mut blocking_side = false;
                    for hit in self
                        .scratch
                        .hits
                        .iter()
                        .filter(|hit| hit.shape == surface.shape && hit.body == surface.body)
                    {
                        overlapping = true;
                        let foot = self.foot(p, q, hit.witness_target, normal);
                        let before = travel.map_or(foot, |(start, _)| {
                            self.foot(start, self.start_rotation, hit.witness_target, normal)
                        });
                        blocking_side |= hit.surface_normal.dot(normal) > 0.5
                            && before >= -rule.tolerance
                            && !(before < 0. && foot > before);
                    }
                    match self.passages.binary_search(&surface) {
                        Ok(index) if !overlapping => {
                            self.passages.remove(index);
                        }
                        Err(index) if overlapping && !blocking_side => {
                            self.passages.insert(index, surface)
                        }
                        _ => {}
                    }
                }
                Ok(())
            }

            fn body_type(&self, body: BodyId) -> Option<BodyType> {
                self.query.body_type(body)
            }

            fn is_body_awake(&self, body: BodyId) -> Option<bool> {
                self.query.is_body_awake(body)
            }

            fn inverse_mass(&self, body: BodyId, point: $point, direction: Vec2) -> Option<f32> {
                self.query.inverse_mass_at_point(body, point, direction)
            }

            fn step_motion_from_velocities(
                origin: $point,
                linear: Vec2,
                angular: f32,
                dt: f32,
            ) -> StepMotion<Vec2, $point, Rot2> {
                let end_p = origin.shifted(linear * dt);
                let end_q = Rot2::from_radians(angular * dt);
                StepMotion::new(origin, end_p, Rot2::IDENTITY, end_q)
            }

            fn directional_extent(&self, dir: Vec2) -> f32 {
                let d = self.rotation.inv_rotate(dir).unit();
                match self.shape.primitive() {
                    Shape2d::Circle(c) => c.radius,
                    Shape2d::Box(b) => {
                        abs_f32(d.x) * b.half_extents.x + abs_f32(d.y) * b.half_extents.y
                    }
                    Shape2d::Capsule(c) => abs_f32((c.b - c.a).dot(d)) * 0.5 + c.radius,
                    Shape2d::Polygon(poly) => {
                        let support = |n: Vec2| {
                            poly.vertices()
                                .iter()
                                .map(|p| p.dot(n))
                                .fold(f32::MIN, baryx_foundation::math::max_f32)
                        };
                        (support(d) + support(-d)) * 0.5 + poly.radius
                    }
                    _ => {
                        -(bottom(self.shape, self.rotation, dir)
                            + bottom(self.shape, self.rotation, -dir))
                            * 0.5
                    }
                }
            }
            fn shape_horiz_extent(&self, up: Vec2) -> f32 {
                horiz_extent_2d(self.shape, self.rotation, up)
            }

            fn probe_sphere(
                &mut self,
                origin: $point,
                delta: Vec2,
            ) -> Result<Option<Hit<Vec2, $point>>> {
                const PROBE_RADIUS: f32 = 0.01;
                let probe = Shape2d::Circle(Circle2d {
                    center: Vec2::ZERO,
                    radius: PROBE_RADIUS,
                });
                let options = ShapeCastOptions2d {
                    extra_convex_radius: 0.0,
                    back_face_mode: self.back_face_mode,
                    weld_internal_edges: true,
                };
                let hit = self.query.cast_shape_with_options(
                    &probe,
                    $transform {
                        p: origin,
                        q: Rot2::IDENTITY,
                    },
                    delta,
                    self.solid_filter,
                    options,
                    |h| self.solid_probe(origin, PROBE_RADIUS, h, delta),
                )?;
                Ok(hit.map(|h| lift(self.query, h)))
            }

            fn grazes_support(
                &self,
                hit: Hit<Vec2, $point>,
                support: CharacterContact<Vec2, $point>,
                displacement: Vec2,
            ) -> bool {
                if !self.enhanced_internal_edge_removal {
                    return false;
                }
                let contact = hit.contact;
                if contact.peer.is_some() || support.peer.is_some() {
                    return false;
                }
                let n = support.surface_normal;
                let cos_normal = n.dot(contact.normal);
                n.dot(contact.surface_normal) >= 0.999
                    && cos_normal > 0.7
                    && cos_normal < 0.99999
                    && abs_f32(contact.position.difference(support.position).dot(n)) <= 2.0e-3
                    && displacement.dot(n) >= -1.0e-4 * displacement.length()
                    && (contact.body == support.body
                        || (support.velocity == Vec2::ZERO
                            && self.query.velocity_at_point(contact.body, contact.position)
                                == Some(Vec2::ZERO)))
            }
        }
    };
}

controller2d!(
    CharacterVirtual2d,
    Scene2d,
    VelView2d,
    World2d,
    Vec2,
    Transform2,
    true,
    b"CH2D",
    "Query-driven kinematic controller for a 32-bit 2D world."
);

#[cfg(feature = "f64-world")]
controller2d!(
    CharacterVirtual2dF64,
    Scene2dF64,
    VelView2dF64,
    World2dF64,
    DVec2,
    WorldTransform2F64,
    false,
    b"CH2W",
    "Query-driven 2D controller with authoritative 64-bit positions and 32-bit local motion."
);
