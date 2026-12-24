//! Side-scrolling and top-down character controllers over published 2D queries.

use crate::{
    motion::{self, Hit, Rotation, Scene, Scratch, StepMotion},
    state::*,
};
use alloc::{vec, vec::Vec};
use baryx_2d::{
    InternalEdgeRemovingCollector2d, OneWaySurface2d, QueryFilter2d, QueryView2d,
    ShapeCastStatus2d, World2d, WorldShapeCastHit2d,
    geom::{Capsule2d, Shape2d},
};
use baryx_core::{extension::WorldExtension, solver_sets::BodyType};
use baryx_foundation::{
    error::PhysicsError,
    hash::CanonicalHasher,
    id::{BodyId, ShapeId},
    math::{Rot2, Transform2, Vec2, atan2},
};
#[cfg(feature = "f64-world")]
use {
    baryx_2d::World2dF64,
    baryx_foundation::math::{DVec2, WorldTransform2F64},
};

/// Support classification for a 2D character.
pub type GroundState2d = GroundState;
/// Supporting contact in 2D, using the world's position precision.
pub type CharacterContact2d<P = Vec2> = CharacterContact<Vec2, P>;
/// Supporting contact in an f64 world.
#[cfg(feature = "f64-world")]
pub type CharacterContact2dF64 = CharacterContact2d<DVec2>;
/// Per-tick stair and snap assists for 2D.
pub type CharacterUpdateSettings2d = UpdateSettings;

character_settings!(
    CharacterSettings2d,
    Shape2d,
    Vec2,
    QueryFilter2d,
    Shape2d::Capsule(Capsule2d {
        a: Vec2::new(0., -0.5),
        b: Vec2::new(0., 0.5),
        radius: 0.3
    }),
    true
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

/// One capped, center-of-mass impulse for a dynamic body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterImpulse2d<P = Vec2> {
    /// Dynamic target.
    pub body: BodyId,
    /// Witness used to estimate the target's effective inverse mass.
    pub point: P,
    /// World-space linear impulse.
    pub impulse: Vec2,
}

/// Reusable ordered 2D push stream. Submit streams in stable producer order after releasing the view.
pub struct CharacterCommandBuffer2d<P = Vec2> {
    impulses: Vec<CharacterImpulse2d<P>>,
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
        }
    }

    /// Returns pushes in emission order. Each character emits at most one per target per tick.
    pub fn impulses(&self) -> &[CharacterImpulse2d<P>] {
        &self.impulses
    }

    /// Clears submitted or abandoned commands without releasing their storage.
    pub fn clear(&mut self) {
        self.impulses.clear();
    }
}

/// Push stream for a world with f64 positions.
#[cfg(feature = "f64-world")]
pub type CharacterCommandBuffer2dF64 = CharacterCommandBuffer2d<DVec2>;

fn rotation_valid(rotation: Rot2) -> bool {
    (rotation.cos * rotation.cos + rotation.sin * rotation.sin - 1.).abs() <= 1e-4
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

fn lift<P: Copy>(hit: WorldShapeCastHit2d<P>) -> Hit<Vec2, P> {
    Hit {
        fraction: hit.fraction,
        status: hit.status.into(),
        contact: CharacterContact {
            body: hit.body,
            shape: hit.shape,
            subshape: hit.subshape,
            material: u32::from(hit.material),
            position: hit.witness_target,
            normal: hit.contact_normal,
            surface_normal: hit.surface_normal,
            velocity: Vec2::ZERO,
            separation: hit.separation,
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

#[derive(Clone, Copy)]
struct DropThrough {
    shape: ShapeId,
    body: Option<BodyId>,
}

impl DropThrough {
    fn read(input: &mut Read<'_>) -> Result<Option<Self>> {
        let shape = read_shape(input.wide()?);
        let body = read_body(input.wide()?);
        if shape.raw() == 0 && body.raw() == 0 {
            return Ok(None);
        }
        if !live_shape(shape) || (body.raw() != 0 && !live_body(body)) {
            return Err(PhysicsError::InvalidHandle);
        }
        Ok(Some(Self {
            shape,
            body: (!body.is_null()).then_some(body),
        }))
    }
}

macro_rules! bind_scene {
    ($owner:ident, $scene:ident, $query:ident, $id:expr, $passages:ident) => {{
        let shape = &$owner
            .profiles
            .get($id.0 as usize)
            .ok_or(PhysicsError::InvalidHandle)?
            .shape;
        let bounds = shape.compute_aabb(Transform2 {
            p: Vec2::ZERO,
            q: $owner.rotation,
        });
        let radius = (bounds.max - bounds.min).length() * 0.5;
        let mut filter = $owner.filter;
        filter.exclude_body = $owner.proxy.or($owner.filter.exclude_body);
        $scene {
            query: $query,
            shape,
            rotation: $owner.rotation,
            start_rotation: $owner.rotation,
            filter,
            excluded: $owner.filter.exclude_body,
            scratch: &mut $owner.query_scratch,
            surfaces: &$owner.surfaces,
            ignored: $owner.ignored_surface,
            passages: &mut $owner.$passages,
            margin: $owner.cfg.margin(),
            radius,
        }
    }};
}

macro_rules! controller2d {
    ($controller:ident, $scene:ident, $world:ty, $point:ty, $transform:ident, $local:expr, $id:expr, $doc:literal) => {
        #[doc = $doc]
        /// Use an up axis for a platformer or a zero up vector and zero gravity for top-down sliding.
        /// The host owns any optional proxy body and is responsible for publishing its transform.
        pub struct $controller {
            cfg: Tuning<Vec2>,
            filter: QueryFilter2d,
            proxy: Option<BodyId>,
            config_digest: [u8; 32],
            state: Runtime<Vec2, $point>,
            rotation: Rot2,
            profiles: Vec<Profile<Shape2d>>,
            surfaces: OneWaySurfaces2d,
            surface_digest: [u8; 32],
            ignored_surface: Option<DropThrough>,
            passages: Vec<Surface>,
            next_passages: Vec<Surface>,
            extension_id: u32,
            query_scratch: QueryScratch2d<$point>,
            scratch: Scratch<Vec2, $point>,
        }

        impl Clone for $controller {
            fn clone(&self) -> Self {
                Self {
                    cfg: self.cfg,
                    filter: self.filter,
                    proxy: self.proxy,
                    config_digest: self.config_digest,
                    state: self.state,
                    rotation: self.rotation,
                    profiles: self.profiles.clone(),
                    surfaces: self.surfaces.clone(),
                    surface_digest: self.surface_digest,
                    ignored_surface: self.ignored_surface,
                    passages: self.passages.clone(),
                    next_passages: Vec::new(),
                    extension_id: self.extension_id,
                    query_scratch: QueryScratch2d::default(),
                    scratch: Scratch::default(),
                }
            }
        }

        impl $controller {
            /// Creates a controller with local Y aligned to up, or identity in top-down mode.
            pub fn new(settings: CharacterSettings2d, position: $point) -> Result<Self> {
                finite(Position::finite(position))?;
                let cfg = settings.tuning()?;
                let rotation = align_up(cfg.up);
                let filter = settings.filter;
                let proxy = settings.enable_inner_body;
                let mut digest = CanonicalHasher::new("baryx.character.2d.v1");
                digest.word(size_of::<$point>() as u32);
                cfg.write(&mut digest);
                digest.word(filter.collision.memberships);
                digest.word(filter.collision.filters);
                digest.word(filter.sensor_mode as u32);
                digest.word(u32::from(filter.body_types));
                digest.wide(filter.exclude_body.unwrap_or(BodyId::NULL).raw());
                digest.wide(proxy.unwrap_or(BodyId::NULL).raw());
                let surfaces = OneWaySurfaces2d::default();
                let surface_digest = surfaces.digest();
                Ok(Self {
                    cfg,
                    filter,
                    proxy,
                    config_digest: digest.finalize(),
                    state: Runtime::new(position),
                    rotation,
                    profiles: vec![profile(settings.shape)?],
                    surfaces,
                    surface_digest,
                    ignored_surface: None,
                    passages: Vec::new(),
                    next_passages: Vec::new(),
                    extension_id: u32::from_le_bytes(*$id),
                    query_scratch: QueryScratch2d::default(),
                    scratch: Scratch::default(),
                })
            }

            controller_accessors!($point, Vec2, Shape2d, Rot2, CharacterContact2d<$point>);

            /// Installs immutable one-way fixture rules. Restore requires a matching table.
            pub fn with_one_way_surfaces(mut self, surfaces: OneWaySurfaces2d) -> Self {
                self.surface_digest = surfaces.digest();
                self.surfaces = surfaces;
                self.reset_support();
                self
            }

            /// Drops through the current one-way support, ignoring it until leaving its contact band.
            /// Returns false if the character has no registered walkable one-way support.
            pub fn request_drop_through(&mut self) -> bool {
                let Some(contact) = self.state.support.filter(|hit| {
                    self.state.ground == GroundState::OnGround
                        && self.surfaces.get(hit.shape).is_some()
                }) else {
                    return false;
                };
                self.ignored_surface = Some(DropThrough {
                    shape: contact.shape,
                    body: Some(contact.body),
                });
                self.state.velocity = (self.state.velocity + self.state.carry()).flush_subnormal();
                self.state.detach();
                self.state.departed = None;
                true
            }

            /// Refreshes the exact cached support point velocity from this query epoch.
            pub fn update_ground_velocity(&mut self, query: &QueryView2d<'_, $world>) {
                motion::refresh_velocity(&mut self.state, |body, point| {
                    if query.is_body_enabled(body) == Some(true) {
                        query.velocity_at_point(body, point)
                    } else {
                        None
                    }
                });
            }

            /// Runs recovery, sliding and pushing without stair or floor assists.
            pub fn update(
                &mut self,
                dt: f32,
                gravity: Vec2,
                query: &QueryView2d<'_, $world>,
                commands: &mut CharacterCommandBuffer2d<$point>,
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

            /// Runs one fixed-duration motion tick and appends ordered pushes to the reusable stream.
            pub fn extended_update(
                &mut self,
                dt: f32,
                gravity: Vec2,
                settings: CharacterUpdateSettings2d,
                query: &QueryView2d<'_, $world>,
                commands: &mut CharacterCommandBuffer2d<$point>,
            ) -> Result {
                if self
                    .proxy
                    .is_some_and(|body| query.body_transform(body).is_none())
                {
                    return Err(PhysicsError::InvalidHandle);
                }
                self.next_passages.clone_from(&self.passages);
                let mut scene = bind_scene!(self, $scene, query, self.state.profile, next_passages);
                let state = motion::step(
                    self.cfg,
                    self.state,
                    dt,
                    gravity,
                    settings,
                    &mut scene,
                    &mut self.scratch,
                )?;
                let ignored = scene.retained_drop_through(state.position, dt)?;
                self.rotation = scene.rotation;
                commands
                    .impulses
                    .extend(self.scratch.pushes.iter().map(|push| CharacterImpulse2d {
                        body: push.body,
                        point: push.point,
                        impulse: push.impulse,
                    }));
                self.state = state;
                self.ignored_surface = ignored;
                core::mem::swap(&mut self.passages, &mut self.next_passages);
                Ok(())
            }

            /// Tries an upward, forward and downward sweep from the current pose.
            pub fn walk_stairs(
                &mut self,
                displacement: Vec2,
                query: &QueryView2d<'_, $world>,
            ) -> Result<bool> {
                finite(displacement.length_squared().is_finite())?;
                if !self.can_walk_stairs(displacement) {
                    return Ok(false);
                }
                let mut scene = bind_scene!(self, $scene, query, self.state.profile, passages);
                let Some((position, contact)) =
                    motion::stairs(self.cfg, self.state.position, displacement, &mut scene)?
                else {
                    return Ok(false);
                };
                let mut state = self.state;
                state.position = position;
                motion::install_ground(self.cfg, &mut state, contact, &scene);
                self.state = state;
                Ok(true)
            }

            /// Tries a downward support sweep. Does nothing in top-down mode or during a jump.
            pub fn stick_to_floor(&mut self, query: &QueryView2d<'_, $world>) -> Result<bool> {
                let mut scene = bind_scene!(self, $scene, query, self.state.profile, passages);
                motion::stick_to_floor(self.cfg, &mut self.state, &mut scene)
            }

            /// Tries a registered shape, preserving foot height in platformer mode.
            /// Returns whether clearance was sufficient for the swap.
            pub fn set_shape(
                &mut self,
                id: CharacterShapeId,
                query: &QueryView2d<'_, $world>,
            ) -> Result<bool> {
                let shape = &self
                    .profiles
                    .get(id.0 as usize)
                    .ok_or(PhysicsError::InvalidHandle)?
                    .shape;
                let position = if self.cfg.up == Vec2::ZERO {
                    self.state.position
                } else {
                    let change = bottom(self.shape(), self.rotation, self.cfg.up)
                        - bottom(shape, self.rotation, self.cfg.up);
                    self.state.position.shifted(self.cfg.up * change)
                };
                let mut scene = bind_scene!(self, $scene, query, id, passages);
                let candidate = Runtime {
                    position,
                    profile: id,
                    ..self.state
                };
                let Some(state) =
                    motion::swap_shape(self.cfg, candidate, &mut scene, &mut self.scratch)?
                else {
                    return Ok(false);
                };
                self.state = state;
                Ok(true)
            }

            fn reset_support(&mut self) {
                self.state.detach();
                self.state.departed = None;
                self.ignored_surface = None;
                self.passages.clear();
            }

            fn write_state(&self, out: &mut impl Write) {
                out.word(STATE_VERSION);
                out.signature(self.config_digest);
                out.signature(self.surface_digest);
                out.float(self.rotation.cos);
                out.float(self.rotation.sin);
                out.wide(
                    self.ignored_surface
                        .map_or(ShapeId::NULL, |ignored| ignored.shape)
                        .raw(),
                );
                out.wide(
                    self.ignored_surface
                        .and_then(|ignored| ignored.body)
                        .unwrap_or(BodyId::NULL)
                        .raw(),
                );
                self.state.write(out, &self.profiles);
                out.wide(self.passages.len() as u64);
                for &surface in &self.passages {
                    surface.write(out);
                }
            }

            fn read_state(&mut self, bytes: &[u8]) -> Result {
                let mut input = Read(bytes);
                input.read_header(self.config_digest)?;
                check(input.take::<32>()? == self.surface_digest)?;
                let rotation = Rot2 {
                    cos: input.float()?,
                    sin: input.float()?,
                };
                check(rotation_valid(rotation))?;
                let ignored = DropThrough::read(&mut input)?;
                let state = Runtime::<Vec2, $point>::read(&mut input, &self.profiles, self.cfg)?;
                let allowed = |shape| {
                    state.support.is_none_or(|contact| contact.shape != shape)
                        && state.departed.is_none_or(|surface| surface.shape != shape)
                        && self.surfaces.get(shape).is_some()
                };
                check(ignored.is_none_or(|ignored| allowed(ignored.shape)))?;
                let count =
                    usize::try_from(input.wide()?).map_err(|_| PhysicsError::InvalidParameter)?;
                check(count <= self.surfaces.entries.len() && count <= input.0.len() / 16)?;
                self.next_passages.clear();
                for _ in 0..count {
                    let surface =
                        Surface::read_optional(&mut input)?.ok_or(PhysicsError::InvalidHandle)?;
                    check(
                        allowed(surface.shape)
                            && ignored.is_none_or(|ignored| ignored.shape != surface.shape)
                            && self
                                .next_passages
                                .last()
                                .is_none_or(|last| last.shape < surface.shape),
                    )?;
                    self.next_passages.push(surface);
                }
                finite((state.velocity + state.carry()).is_finite())?;
                check(input.0.is_empty())?;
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
                if $local {
                    self.state.rebase(|p| p.shifted(-delta))?;
                }
                Ok(())
            }
        }

        impl CharacterCommandBuffer2d<$point> {
            /// Applies center impulses in order and consumes the stream on success.
            /// Submit to the same world epoch used to generate the commands.
            pub fn apply(&mut self, world: &mut $world) -> Result {
                if self
                    .impulses
                    .iter()
                    .any(|push| world.body_transform(push.body).is_none())
                {
                    return Err(PhysicsError::InvalidHandle);
                }
                for push in &self.impulses {
                    world.apply_impulse(push.body, push.impulse)?;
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
            filter: QueryFilter2d,
            excluded: Option<BodyId>,
            scratch: &'a mut QueryScratch2d<$point>,
            surfaces: &'a OneWaySurfaces2d,
            ignored: Option<DropThrough>,
            passages: &'a mut Vec<Surface>,
            margin: f32,
            radius: f32,
        }

        impl $scene<'_> {
            fn collect_raw(&mut self, position: $point, rotation: Rot2, margin: f32) -> Result {
                self.query.collide_shape(
                    self.shape,
                    $transform {
                        p: position,
                        q: rotation,
                    },
                    margin,
                    self.filter,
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
            ) -> Result<Option<DropThrough>> {
                let Some(mut ignored) = self.ignored else {
                    return Ok(None);
                };
                let (p, q) = if let Some(body) = ignored.body {
                    self.published_pose(position, body, Some(dt))?
                } else {
                    (position, self.rotation)
                };
                self.collect_raw(p, q, self.margin)?;
                let found = self.scratch.hits.iter().find(|hit| {
                    hit.shape == ignored.shape && ignored.body.is_none_or(|body| body == hit.body)
                });
                Ok(found.map(|hit| {
                    ignored.body = Some(hit.body);
                    ignored
                }))
            }

            fn foot(&self, position: $point, rotation: Rot2, witness: $point, normal: Vec2) -> f32 {
                position.difference(witness).dot(normal) + bottom(self.shape, rotation, normal)
            }

            fn ignored(&self, shape: ShapeId) -> bool {
                self.ignored.is_some_and(|ignored| ignored.shape == shape)
            }

            fn solid(
                &self,
                position: $point,
                rotation: Rot2,
                hit: &WorldShapeCastHit2d<$point>,
                sweep: Option<Vec2>,
            ) -> bool {
                if self.excluded == Some(hit.body)
                    || self.ignored(hit.shape)
                    || self
                        .passages
                        .binary_search_by_key(&hit.shape, |surface| surface.shape)
                        .is_ok()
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
        }

        impl Scene<Vec2, $point> for $scene<'_> {
            type Rotation = Rot2;

            fn rotation(&self) -> Rot2 {
                self.rotation
            }

            fn foot_offset(&self, up: Vec2) -> f32 {
                bottom(self.shape, self.rotation, up)
            }

            fn contacts_at(
                &mut self,
                position: $point,
                rotation: Rot2,
                margin: f32,
                out: &mut Vec<Hit<Vec2, $point>>,
            ) -> Result {
                self.query.collide_shape_with_collector(
                    self.shape,
                    $transform {
                        p: position,
                        q: rotation,
                    },
                    margin,
                    self.filter,
                    &mut self.scratch.edges,
                    self.radius,
                    &mut self.scratch.hits,
                )?;
                out.clear();
                out.extend(
                    self.scratch
                        .hits
                        .iter()
                        .copied()
                        .filter(|hit| self.solid(position, rotation, hit, None))
                        .map(lift),
                );
                Ok(())
            }

            fn cast(
                &mut self,
                position: $point,
                rotation: Rot2,
                delta: Vec2,
                _support: Option<CharacterContact<Vec2, $point>>,
                mut accept: impl FnMut(Hit<Vec2, $point>) -> bool,
            ) -> Result<Option<Hit<Vec2, $point>>> {
                let hit = self.query.cast_shape_with_collector(
                    self.shape,
                    $transform {
                        p: position,
                        q: rotation,
                    },
                    delta,
                    self.filter,
                    |hit| self.solid(position, rotation, hit, Some(delta)) && accept(lift(*hit)),
                )?;
                Ok(hit.map(lift))
            }

            fn step_motion(
                &self,
                body: BodyId,
                dt: f32,
            ) -> Result<Option<StepMotion<Vec2, $point, Rot2>>> {
                if self.query.is_body_enabled(body) != Some(true)
                    || self.query.body_type(body) == Some(BodyType::Static)
                {
                    return Ok(None);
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
                let angle = atan2(rotation.sin, rotation.cos);
                if angle != 0. {
                    let hit = self.query.cast_shape_nonlinear_with_collector(
                        self.shape,
                        $transform {
                            p: position,
                            q: self.rotation,
                        },
                        Vec2::ZERO,
                        angle,
                        self.filter,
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

            fn predicted_velocity(
                &self,
                body: BodyId,
                point: $point,
                dt: f32,
            ) -> Result<Option<Vec2>> {
                if self.query.is_body_enabled(body) != Some(true) {
                    return Ok(None);
                }
                self.query
                    .try_predicted_velocity_at_point(body, point, dt)
                    .map(Some)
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
                    self.scratch.candidates.clear();
                    self.scratch
                        .candidates
                        .extend(self.passages.iter().copied());
                    if let Some(ignored) = &mut self.ignored
                        && ignored.body.is_none()
                    {
                        ignored.body = self
                            .scratch
                            .hits
                            .iter()
                            .find(|hit| hit.shape == ignored.shape)
                            .map(|hit| hit.body);
                    }
                }
                let ignored = self.ignored.map(|ignored| ignored.shape);
                self.scratch
                    .candidates
                    .extend(self.scratch.hits.iter().filter_map(|hit| {
                        (self.excluded != Some(hit.body)
                            && ignored != Some(hit.shape)
                            && self.surfaces.get(hit.shape).is_some())
                        .then_some(Surface {
                            shape: hit.shape,
                            body: hit.body,
                        })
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

            fn velocity(&self, body: BodyId, point: $point) -> Option<Vec2> {
                self.query.velocity_at_point(body, point)
            }

            fn inverse_mass(&self, body: BodyId, point: $point, direction: Vec2) -> Option<f32> {
                self.query.inverse_mass_at_point(body, point, direction)
            }
        }
    };
}

controller2d!(
    CharacterVirtual2d,
    Scene2d,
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
    World2dF64,
    DVec2,
    WorldTransform2F64,
    false,
    b"CH2W",
    "Query-driven 2D controller with authoritative 64-bit positions and 32-bit local motion."
);
