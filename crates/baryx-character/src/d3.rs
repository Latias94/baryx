//! 3D character controllers over a published Baryx query epoch.

use crate::{
    motion::{self, Hit, Scene, Scratch},
    state::*,
};
use alloc::{vec, vec::Vec};
use baryx_3d::{
    BodyId, BodyPose3d, BodyWrite3d, Capsule3d, CommandBuffer3d, ContactCollector3d, PhysicsError,
    Quat, QueryFilter3d, QueryView3d, Shape3d, ShapeId, Transform3, Vec3, WorldExtension,
    WorldPos3, WorldShapeCastHit3d,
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
        digest.word(filter.collision.memberships);
        digest.word(filter.collision.filters);
        digest.word(u32::from(filter.exclude_sensors));
        digest.word(u32::from(filter.body_types));
        digest.wide(filter.exclude_body.unwrap_or(BodyId::NULL).raw());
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

    /// Refreshes the cached support velocity using the platform's linear and angular velocity.
    pub fn update_ground_velocity(&mut self, query: &QueryView3d<'_, P>) {
        motion::refresh_velocity(&mut self.state, |body, point| {
            query.velocity_at_point(body, point)
        });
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
        check(dt > 0.)?;
        if self
            .proxy
            .is_some_and(|body| query.body_transform(body).is_none())
        {
            return Err(PhysicsError::InvalidHandle);
        }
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
        let rotation = scene.follow_yaw(self.cfg, state, dt)?;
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
    pub fn walk_stairs(&mut self, displacement: Vec3, query: &QueryView3d<'_, P>) -> Result<bool> {
        finite(displacement.length_squared().is_finite())?;
        if !self.can_walk_stairs(displacement) {
            return Ok(false);
        }
        let scene = self.query_scratch.bind(
            query,
            &self.profiles[self.state.profile.0 as usize].shape,
            self.rotation,
            self.filter,
            self.proxy,
        );
        let Some((position, contact)) =
            motion::stairs(self.cfg, self.state.position, displacement, &scene)?
        else {
            return Ok(false);
        };
        self.state.position = position;
        motion::install_ground(&mut self.state, contact, &scene);
        Ok(true)
    }

    /// Tries a downward support sweep without modifying velocity or canceling an active jump.
    pub fn stick_to_floor(&mut self, query: &QueryView3d<'_, P>) -> Result<bool> {
        let scene = self.query_scratch.bind(
            query,
            &self.profiles[self.state.profile.0 as usize].shape,
            self.rotation,
            self.filter,
            self.proxy,
        );
        motion::stick_to_floor(self.cfg, &mut self.state, &scene)
    }

    /// Tries a registered shape at the same foot height. A blocked swap changes no state.
    pub fn set_shape(&mut self, id: CharacterShapeId, query: &QueryView3d<'_, P>) -> Result<bool> {
        let shape = &self
            .profiles
            .get(id.0 as usize)
            .ok_or(PhysicsError::InvalidHandle)?
            .shape;
        let aligned = align_up(self.cfg.up).inv_mul(self.rotation).normalize();
        let bottom = |shape: &Shape3d| {
            shape
                .compute_aabb(Transform3 {
                    p: Vec3::ZERO,
                    q: aligned,
                })
                .min
                .y
        };
        let position = self
            .state
            .position
            .shifted(self.cfg.up * (bottom(self.shape()) - bottom(shape)));
        let mut scene =
            self.query_scratch
                .bind(query, shape, self.rotation, self.filter, self.proxy);
        if !motion::clearance(self.cfg, position, &mut scene, &mut self.scratch)? {
            return Ok(false);
        }
        self.state.profile = id;
        self.state.position = position;
        Ok(true)
    }

    fn reset_support(&mut self) {
        self.state.detach();
    }

    fn write_state(&self, out: &mut impl Write) {
        out.signature(self.config_digest);
        let rotation = self.rotation.canonical_hemisphere();
        for value in [rotation.x, rotation.y, rotation.z, rotation.w] {
            out.float(value);
        }
        self.state.write(out, &self.profiles);
    }

    fn read_state(&mut self, bytes: &[u8]) -> Result {
        let mut input = Read(bytes);
        check(input.take::<32>()? == self.config_digest)?;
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
        let state = Runtime::<Vec3, P>::read(&mut input, &self.profiles)?;
        check(input.0.is_empty())?;
        finite((state.velocity + state.carry()).is_finite())?;
        self.state = state;
        self.rotation = rotation.canonical_hemisphere();
        Ok(())
    }
}

impl<P: WorldPos3> WorldExtension for CharacterVirtual3d<P> {
    extension_payload!();

    fn on_shift_origin_3d(&mut self, delta: Vec3) {
        self.state.rebase(delta);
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
    hits: Vec<WorldShapeCastHit3d<P>>,
}

impl<P> Default for QueryScratch3d<P> {
    fn default() -> Self {
        Self {
            collector: ContactCollector3d::default(),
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

impl<P: WorldPos3> Scene3d<'_, P> {
    fn follow_yaw(&self, cfg: Tuning<Vec3>, state: Runtime<Vec3, P>, dt: f32) -> Result<Quat> {
        let Some(contact) = state
            .support
            .filter(|_| state.ground == GroundState::OnGround)
        else {
            return Ok(self.rotation);
        };
        let Some((_, angular)) = self.query.body_velocity(contact.body) else {
            return Ok(self.rotation);
        };
        let angle = angular.dot(cfg.up) * dt;
        finite((angle * angle).is_finite())?;
        if angle == 0. {
            return Ok(self.rotation);
        }
        let hit = self.query.cast_shape_nonlinear_with_collector(
            self.shape,
            BodyPose3d::new(state.position, self.rotation),
            Vec3::ZERO,
            cfg.up * angle,
            self.filter,
            |hit| {
                self.excluded != Some(hit.body)
                    && !(hit.body == contact.body
                        && hit.surface_normal.dot(cfg.up) >= cfg.slope_cos)
                    && !matches!(
                        hit.status,
                        baryx_3d::ShapeCastStatus::Separating
                            | baryx_3d::ShapeCastStatus::ZeroMotion
                    )
            },
        )?;
        let fraction = hit.map_or(1., |hit| hit.fraction);
        Ok(
            (Quat::from_axis_angle(cfg.up, angle * fraction) * self.rotation)
                .normalize()
                .canonical_hemisphere(),
        )
    }
}

fn lift<P: Copy>(hit: WorldShapeCastHit3d<P>) -> Hit<Vec3, P> {
    Hit {
        fraction: hit.fraction,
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
    fn contacts(&mut self, position: P, margin: f32, out: &mut Vec<Hit<Vec3, P>>) -> Result {
        self.query.collide_shape_with_collector(
            self.shape,
            BodyPose3d::new(position, self.rotation),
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
        &self,
        position: P,
        delta: Vec3,
        mut accept: impl FnMut(Hit<Vec3, P>) -> bool,
    ) -> Result<Option<Hit<Vec3, P>>> {
        let hit = self.query.cast_shape_with_collector(
            self.shape,
            BodyPose3d::new(position, self.rotation),
            delta,
            self.filter,
            |hit| self.excluded != Some(hit.body) && accept(lift(*hit)),
        )?;
        Ok(hit.map(lift))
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
                    && self.velocity(contact.body, contact.position) == Some(Vec3::ZERO))
            && self.query.shape(contact.shape).is_some_and(|target| {
                target.shape.is_concave()
                    && self
                        .query
                        .shape(support.shape)
                        .is_some_and(|floor| floor.filter.memberships == target.filter.memberships)
            })
    }
}
