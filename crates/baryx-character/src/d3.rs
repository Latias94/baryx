//! 3D character controllers over a published Baryx query epoch.

use crate::{
    motion::{self, Hit, Rotation, Scene, Scratch, StepMotion},
    state::*,
};
use alloc::{vec, vec::Vec};
use baryx_3d::{
    BodyId, BodyPose3d, BodyType, BodyWrite3d, Capsule3d, CommandBuffer3d, ContactCollector3d,
    PhysicsError, Quat, QueryFilter3d, QueryView3d, Shape3d, ShapeCastScratch3d, ShapeId,
    Transform3, Vec3, WorldExtension, WorldPos3, WorldShapeCastHit3d,
};
use baryx_foundation::{hash::CanonicalHasher, math::atan2};

/// Support classification for a 3D character.
pub type GroundState3d = GroundState;
/// Contact with a 3D target, using the world's position precision.
pub type CharacterContact3d<P = Vec3> = CharacterContact<Vec3, P>;
/// Per-tick stair and snap assists for 3D.
pub type CharacterUpdateSettings3d = UpdateSettings;

character_settings!(
    CharacterSettings3d,
    Shape3d,
    Vec3,
    QueryFilter3d,
    Shape3d::Capsule(Capsule3d {
        a: Vec3::new(0., -0.5, 0.),
        b: Vec3::new(0., 0.5, 0.),
        radius: 0.3
    }),
    false
);

/// 3D kinematic controller over a published query view.
///
/// After updating, submit the caller's command stream with the world's ordered batch API.
/// For an optional inner body, create a kinematic body and manage its fixtures in the host.
/// The controller submits the body's target pose.
///
/// Reuse the command buffer and controller to retain sweep and contact capacity on steady ticks.
///
/// ```
/// # use baryx_3d::{PhysicsError, Vec3, World3d, CommandBuffer3d};
/// # use baryx_character::CharacterVirtual3d;
/// # fn main() -> Result<(), PhysicsError> {
/// let mut world = World3d::new();
/// let mut player = CharacterVirtual3d::new(Default::default(), Vec3::ZERO)?;
/// player.set_relative_velocity(Vec3::X)?;
/// let mut commands = CommandBuffer3d::default();
/// player.update(0.01, Vec3::ZERO, &world.sync_queries()?, &mut commands)?;
/// assert!(player.position().x > 0.0);
/// # Ok(()) }
/// ```
///
/// # Errors
///
/// Construction rejects invalid settings and nonfinite positions. Updates require a duration
/// in `1e-8..=1e3` seconds and a live, enabled kinematic body when a proxy is configured.
pub struct CharacterVirtual3d<P: WorldPos3 = Vec3> {
    cfg: Tuning<Vec3>,
    filter: QueryFilter3d,
    proxy: Option<BodyId>,
    config_digest: [u8; 32],
    state: Runtime<Vec3, P>,
    rotation: Quat,
    profiles: Vec<Profile<Shape3d>>,
    extension_id: u32,
    query_scratch: QueryScratch3d<P>,
    scratch: Scratch<Vec3, P>,
}

/// Controller with authoritative 64-bit world positions and 32-bit local motion.
#[cfg(feature = "f64-world")]
pub type CharacterVirtual3dF64 = CharacterVirtual3d<baryx_3d::DVec3>;
/// Supporting contact in an f64 world.
#[cfg(feature = "f64-world")]
pub type CharacterContact3dF64 = CharacterContact3d<baryx_3d::DVec3>;

impl<P: WorldPos3> Clone for CharacterVirtual3d<P> {
    fn clone(&self) -> Self {
        Self {
            cfg: self.cfg,
            filter: self.filter,
            proxy: self.proxy,
            config_digest: self.config_digest,
            state: self.state,
            rotation: self.rotation,
            profiles: self.profiles.clone(),
            extension_id: self.extension_id,
            query_scratch: QueryScratch3d::default(),
            scratch: Scratch::default(),
        }
    }
}

impl<P: WorldPos3> CharacterVirtual3d<P> {
    /// Creates a controller with local Y aligned to the configured up direction.
    pub fn new(settings: CharacterSettings3d, position: P) -> Result<Self> {
        finite(Position::finite(position))?;
        let cfg = settings.tuning()?;
        let rotation = align_up(cfg.up);
        let filter = settings.filter;
        let proxy = settings.enable_inner_body;
        let mut digest = CanonicalHasher::new("baryx.character.3d.v1");
        digest.word(size_of::<P>() as u32);
        cfg.write(&mut digest);
        settings.write_filter(&mut digest);
        digest.wide(proxy.unwrap_or(BodyId::NULL).raw());
        Ok(Self {
            cfg,
            filter,
            proxy,
            config_digest: digest.finalize(),
            state: Runtime::new(position),
            rotation,
            profiles: vec![profile(settings.shape)?],
            extension_id: u32::from_le_bytes(*b"CH3D"),
            query_scratch: QueryScratch3d::default(),
            scratch: Scratch::default(),
        })
    }

    controller_accessors!(P, Vec3, Shape3d, Quat, CharacterContact3d<P>);

    /// Subtracts a world-precision delta from the character and cached support atomically.
    pub fn shift_origin(&mut self, delta: P) -> Result {
        self.on_shift_origin_3d(delta.to_dvec3())
    }

    fn validate_proxy(&self, query: &QueryView3d<'_, P>) -> Result {
        if let Some(body) = self.proxy {
            let kind = query.body_type(body).ok_or(PhysicsError::InvalidHandle)?;
            check(kind == BodyType::Kinematic && query.is_body_enabled(body) == Some(true))?;
        }
        Ok(())
    }

    /// Queues the current pose after manual stairs, floor snap or shape changes.
    /// Call once after the last successful edit. Without an inner body this is a no-op.
    pub fn sync_inner_body(
        &self,
        query: &QueryView3d<'_, P>,
        commands: &mut CommandBuffer3d<P>,
    ) -> Result {
        self.validate_proxy(query)?;
        if let Some(body) = self.proxy {
            commands.push(
                body,
                BodyWrite3d::Target(self.state.position, self.rotation),
            );
        }
        Ok(())
    }

    /// Refreshes the cached support velocity using the platform's linear and angular velocity.
    pub fn update_ground_velocity(&mut self, query: &QueryView3d<'_, P>) -> Result {
        motion::refresh_velocity(&mut self.state, |body, point| {
            if query.is_body_enabled(body) == Some(true) {
                query.try_velocity_at_point(body, point).map(Some)
            } else {
                Ok(None)
            }
        })
    }

    /// Runs recovery, swept sliding, ground selection and pushing without stair or floor assists.
    pub fn update(
        &mut self,
        dt: f32,
        gravity: Vec3,
        query: &QueryView3d<'_, P>,
        commands: &mut CommandBuffer3d<P>,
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

    /// Runs one fixed-duration motion tick and appends ordered pushes and the optional proxy target.
    /// Pass a finite positive duration and external gravity for airborne and steep-slope motion.
    pub fn extended_update(
        &mut self,
        dt: f32,
        gravity: Vec3,
        settings: CharacterUpdateSettings3d,
        query: &QueryView3d<'_, P>,
        commands: &mut CommandBuffer3d<P>,
    ) -> Result {
        finite(dt.is_finite() && gravity.is_finite())?;
        check((1e-8..=1e3).contains(&dt))?;
        self.validate_proxy(query)?;
        let shape = &self.profiles[self.state.profile.0 as usize].shape;
        let mut scene =
            self.query_scratch
                .bind(query, shape, self.rotation, self.filter, self.proxy);
        let state = motion::step(
            self.cfg,
            self.state,
            dt,
            gravity,
            settings,
            &mut scene,
            &mut self.scratch,
        )?;
        let rotation = scene.rotation;
        for push in &self.scratch.pushes {
            commands.push(push.body, BodyWrite3d::Impulse(push.impulse));
        }
        if let Some(proxy) = self.proxy {
            commands.push(proxy, BodyWrite3d::Target(state.position, rotation));
        }
        self.rotation = rotation;
        self.state = state;
        Ok(())
    }

    /// Tries a swept stair transition from the current pose. Returns false if any leg is blocked.
    /// After success, call [Self::sync_inner_body] if using a proxy.
    pub fn walk_stairs(&mut self, displacement: Vec3, query: &QueryView3d<'_, P>) -> Result<bool> {
        self.validate_proxy(query)?;
        finite(displacement.length_squared().is_finite())?;
        if !self.can_walk_stairs(displacement) {
            return Ok(false);
        }
        let mut scene = self.query_scratch.bind(
            query,
            &self.profiles[self.state.profile.0 as usize].shape,
            self.rotation,
            self.filter,
            self.proxy,
        );
        let Some((position, contact)) =
            motion::stairs(self.cfg, self.state.position, displacement, &mut scene)?
        else {
            return Ok(false);
        };
        let mut state = self.state;
        state.position = position;
        motion::install_ground(self.cfg, &mut state, contact, &scene)?;
        self.state = state;
        Ok(true)
    }

    /// Tries a downward support sweep, preserving world-space velocity and active jumps.
    /// After success, call [Self::sync_inner_body] if using a proxy.
    pub fn stick_to_floor(&mut self, query: &QueryView3d<'_, P>) -> Result<bool> {
        self.validate_proxy(query)?;
        let mut scene = self.query_scratch.bind(
            query,
            &self.profiles[self.state.profile.0 as usize].shape,
            self.rotation,
            self.filter,
            self.proxy,
        );
        motion::stick_to_floor(self.cfg, &mut self.state, &mut scene)
    }

    /// Tries a registered shape at the same foot height. A blocked swap changes no state.
    /// After success, call [Self::sync_inner_body] if using a proxy.
    pub fn set_shape(&mut self, id: CharacterShapeId, query: &QueryView3d<'_, P>) -> Result<bool> {
        self.validate_proxy(query)?;
        let shape = &self
            .profiles
            .get(id.0 as usize)
            .ok_or(PhysicsError::InvalidHandle)?
            .shape;
        let foot = |shape: &Shape3d| bottom(shape, self.rotation, self.cfg.up);
        let position = self
            .state
            .position
            .shifted(self.cfg.up * (foot(self.shape()) - foot(shape)));
        let mut scene =
            self.query_scratch
                .bind(query, shape, self.rotation, self.filter, self.proxy);
        let candidate = Runtime {
            position,
            profile: id,
            ..self.state
        };
        let Some(state) = motion::swap_shape(self.cfg, candidate, &mut scene, &mut self.scratch)?
        else {
            return Ok(false);
        };
        self.state = state;
        Ok(true)
    }

    fn reset_support(&mut self) {
        self.state.detach();
        self.state.departed = None;
    }

    fn write_state(&self, out: &mut impl Write) {
        out.word(STATE_VERSION);
        out.signature(self.config_digest);
        let rotation = self.rotation.canonical_hemisphere();
        for value in [rotation.x, rotation.y, rotation.z, rotation.w] {
            out.float(value);
        }
        self.state.write(out, &self.profiles);
    }

    fn read_state(&mut self, bytes: &[u8]) -> Result {
        let mut input = Read(bytes);
        input.read_header(self.config_digest)?;
        let rotation = Quat::from_xyzw(
            input.float()?,
            input.float()?,
            input.float()?,
            input.float()?,
        );
        check(
            (rotation.dot(rotation) - 1.).abs() <= 1e-4
                && rotation.rotate(Vec3::Y).dot(self.cfg.up) >= 0.9999,
        )?;
        let state = Runtime::<Vec3, P>::read(&mut input, &self.profiles, self.cfg)?;
        check(input.0.is_empty())?;
        finite((state.velocity + state.carry()).is_finite())?;
        self.state = state;
        self.rotation = rotation.canonical_hemisphere();
        Ok(())
    }
}

impl<P: WorldPos3> WorldExtension for CharacterVirtual3d<P> {
    extension_payload!();

    fn on_shift_origin_3d(&mut self, delta: baryx_3d::DVec3) -> Result {
        self.state.rebase(|p| P::from_dvec3(p.to_dvec3() - delta))
    }
}

fn align_up(up: Vec3) -> Quat {
    let axis = Vec3::Y.cross(up);
    let length = axis.length();
    if length > 1e-8 {
        Quat::from_axis_angle(axis * (1. / length), atan2(length, up.y))
            .normalize()
            .canonical_hemisphere()
    } else if up.y < 0. {
        Quat::from_xyzw(1., 0., 0., 0.)
    } else {
        Quat::IDENTITY
    }
}

fn bottom(shape: &Shape3d, rotation: Quat, up: Vec3) -> f32 {
    shape
        .compute_aabb(Transform3 {
            p: Vec3::ZERO,
            q: align_up(up).inv_mul(rotation).normalize(),
        })
        .min
        .y
}

fn profile(shape: Shape3d) -> Result<Profile<Shape3d>> {
    check(!shape.is_concave())?;
    shape.validate()?;
    let bounds = shape.compute_aabb(Transform3::default());
    finite(
        bounds.min.is_finite()
            && bounds.max.is_finite()
            && (bounds.max - bounds.min).length_squared().is_finite(),
    )?;
    let mut digest = CanonicalHasher::new("baryx.character.shape.3d.v1");
    match shape.baked() {
        Shape3d::Sphere(sphere) => {
            digest.word(0);
            Vector::write(sphere.center, &mut digest);
            digest.float(sphere.radius);
        }
        Shape3d::Box(bbox) => {
            digest.word(1);
            Vector::write(bbox.half_extents, &mut digest);
        }
        Shape3d::Capsule(capsule) => {
            digest.word(2);
            Vector::write(capsule.a, &mut digest);
            Vector::write(capsule.b, &mut digest);
            digest.float(capsule.radius);
        }
        Shape3d::Cylinder(cylinder) => {
            digest.word(3);
            digest.float(cylinder.half_height);
            digest.float(cylinder.radius);
        }
        Shape3d::ConvexHull(hull) => {
            digest.word(4);
            digest.float(hull.radius());
            digest.word(hull.vertices().len() as u32);
            for &vertex in hull.vertices() {
                Vector::write(vertex, &mut digest);
            }
            digest.word(hull.faces().len() as u32);
            for (face, plane) in hull.faces().iter().zip(hull.planes()) {
                digest.word(u32::from(face.first_edge));
                digest.word(u32::from(face.edge_count));
                Vector::write(plane.normal, &mut digest);
                digest.float(plane.offset);
            }
            digest.word(hull.half_edges().len() as u32);
            for edge in hull.half_edges() {
                for value in [edge.next, edge.twin, edge.origin, edge.face] {
                    digest.word(u32::from(value));
                }
            }
        }
        _ => return Err(PhysicsError::InvalidParameter),
    }
    Ok(Profile {
        shape,
        digest: digest.finalize(),
    })
}

struct QueryScratch3d<P> {
    collector: ContactCollector3d,
    casts: ShapeCastScratch3d,
    hits: Vec<WorldShapeCastHit3d<P>>,
}

impl<P> Default for QueryScratch3d<P> {
    fn default() -> Self {
        Self {
            collector: ContactCollector3d::default(),
            casts: ShapeCastScratch3d::default(),
            hits: Vec::new(),
        }
    }
}

impl<P: WorldPos3> QueryScratch3d<P> {
    fn bind<'a>(
        &'a mut self,
        query: &'a QueryView3d<'_, P>,
        shape: &'a Shape3d,
        rotation: Quat,
        mut filter: QueryFilter3d,
        proxy: Option<BodyId>,
    ) -> Scene3d<'a, P> {
        let excluded = filter.exclude_body;
        filter.exclude_body = proxy.or(excluded);
        Scene3d {
            query,
            shape,
            rotation,
            filter,
            excluded,
            scratch: self,
        }
    }
}

struct Scene3d<'a, P: WorldPos3> {
    query: &'a QueryView3d<'a, P>,
    shape: &'a Shape3d,
    rotation: Quat,
    filter: QueryFilter3d,
    excluded: Option<BodyId>,
    scratch: &'a mut QueryScratch3d<P>,
}

impl Rotation<Vec3> for Quat {
    const IDENTITY: Self = Self::IDENTITY;

    fn compose(self, rhs: Self) -> Self {
        (self * rhs).normalize().canonical_hemisphere()
    }

    fn inverse(self) -> Self {
        self.conjugate()
    }

    fn apply(self, vector: Vec3) -> Vec3 {
        self.rotate(vector)
    }

    fn interpolate(self, fraction: f32) -> Self {
        let axis = Vec3::new(self.x, self.y, self.z);
        let sine = axis.length();
        if sine > 0. {
            Self::from_axis_angle(axis * (1. / sine), 2. * atan2(sine, self.w) * fraction)
        } else {
            Self::IDENTITY
        }
    }
}

fn lift<P: Copy>(hit: WorldShapeCastHit3d<P>) -> Hit<Vec3, P> {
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
            velocity: Vec3::ZERO,
            separation: hit.separation,
        },
    }
}

impl<P: WorldPos3> Scene<Vec3, P> for Scene3d<'_, P> {
    type Rotation = Quat;

    fn rotation(&self) -> Quat {
        self.rotation
    }

    fn foot_offset(&self, up: Vec3) -> f32 {
        bottom(self.shape, self.rotation, up)
    }

    fn contacts_at(
        &mut self,
        position: P,
        rotation: Quat,
        margin: f32,
        out: &mut Vec<Hit<Vec3, P>>,
    ) -> Result {
        self.query.collide_shape_with_collector(
            self.shape,
            BodyPose3d::new(position, rotation),
            margin,
            self.filter,
            &mut self.scratch.collector,
            &mut self.scratch.hits,
        )?;
        out.clear();
        out.extend(
            self.scratch
                .hits
                .iter()
                .copied()
                .filter(|hit| self.excluded != Some(hit.body))
                .map(lift),
        );
        Ok(())
    }

    fn cast(
        &mut self,
        position: P,
        rotation: Quat,
        delta: Vec3,
        support: Option<CharacterContact<Vec3, P>>,
        mut accept: impl FnMut(Hit<Vec3, P>) -> bool,
    ) -> Result<Option<Hit<Vec3, P>>> {
        let query = self.query;
        let hit = query.cast_shape_with_scratch(
            self.shape,
            BodyPose3d::new(position, rotation),
            delta,
            self.filter,
            &mut self.scratch.casts,
            |hit| {
                let hit = lift(*hit);
                self.excluded != Some(hit.contact.body)
                    && !support.is_some_and(|support| grazes_support(query, hit, support, delta))
                    && accept(hit)
            },
        )?;
        Ok(hit.map(lift))
    }

    fn step_motion(&self, body: BodyId, dt: f32) -> Result<Option<StepMotion<Vec3, P, Quat>>> {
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
        cfg: Tuning<Vec3>,
        position: P,
        body: BodyId,
        rotation: Quat,
    ) -> Result {
        let angle = rotation.twist_angle(cfg.up);
        if angle != 0. {
            let hit = self.query.cast_shape_nonlinear_with_scratch(
                self.shape,
                BodyPose3d::new(position, self.rotation),
                Vec3::ZERO,
                cfg.up * angle,
                self.filter,
                &mut self.scratch.casts,
                |hit| {
                    self.excluded != Some(hit.body)
                        && !(hit.body == body && hit.surface_normal.dot(cfg.up) >= cfg.slope_cos)
                        && !matches!(
                            hit.status,
                            baryx_3d::ShapeCastStatus::Separating
                                | baryx_3d::ShapeCastStatus::ZeroMotion
                        )
                },
            )?;
            let fraction = hit.map_or(1., |hit| hit.fraction);
            self.rotation = Quat::from_axis_angle(cfg.up, angle * fraction).compose(self.rotation);
        }
        Ok(())
    }

    fn predicted_velocity(&self, body: BodyId, point: P, dt: f32) -> Result<Option<Vec3>> {
        if self.query.is_body_enabled(body) != Some(true) {
            return Ok(None);
        }
        if self.query.body_type(body) == Some(BodyType::Static) {
            return Ok(Some(Vec3::ZERO));
        }
        self.query
            .try_predicted_velocity_at_point(body, point, dt)
            .map(Some)
    }

    fn velocity(&self, body: BodyId, point: P) -> Option<Vec3> {
        self.query.velocity_at_point(body, point)
    }

    fn inverse_mass(&self, body: BodyId, point: P, direction: Vec3) -> Option<f32> {
        self.query.inverse_mass_at_point(body, point, direction)
    }

    fn grazes_support(
        &self,
        hit: Hit<Vec3, P>,
        support: CharacterContact<Vec3, P>,
        displacement: Vec3,
    ) -> bool {
        grazes_support(self.query, hit, support, displacement)
    }
}

fn grazes_support<P: WorldPos3>(
    query: &QueryView3d<'_, P>,
    hit: Hit<Vec3, P>,
    support: CharacterContact<Vec3, P>,
    displacement: Vec3,
) -> bool {
    let contact = hit.contact;
    let normal = support.surface_normal;
    contact.material == support.material
        && normal.dot(contact.surface_normal) >= 0.99999
        && normal.dot(support.normal) >= 0.99999
        && (0.999..0.99999).contains(&normal.dot(contact.normal))
        && contact
            .position
            .difference(support.position)
            .dot(normal)
            .abs()
            <= 1e-4
        && displacement.dot(normal) >= -1e-5 * displacement.length()
        && (contact.body == support.body
            || support.velocity == Vec3::ZERO
                && query.velocity_at_point(contact.body, contact.position) == Some(Vec3::ZERO))
        && query.shape(contact.shape).is_some_and(|target| {
            target.shape.is_concave()
                && query
                    .shape(support.shape)
                    .is_some_and(|floor| floor.filter.memberships == target.filter.memberships)
        })
}
