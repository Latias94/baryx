//! Scalar unilateral winch constraints and ray-based cable guides.

use super::*;
use ::core::any::Any;

/// Maximum cable path nodes, including both endpoints.
pub const MAX_CABLE_NODES: usize = 16;

/// An attachment in world space or in a rigid body's local frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CableEndpoint3d<P = Vec3> {
    /// Fixed point in the world's position precision.
    World(P),
    /// Point relative to the body's origin.
    Body {
        /// Attachment owner.
        body: BodyId,
        /// Offset from the body origin, in body coordinates.
        local_anchor: Vec3,
    },
}

/// A cable endpoint or intermediate guide.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CableNode3d {
    /// Attachment owner. An absent body denotes a fixed world point.
    pub body: Option<BodyId>,
    /// Body-local point for an attached node.
    pub local_anchor: Vec3,
    /// World point for a fixed node.
    pub world_anchor: DVec3,
    /// Outward normal in the attachment frame, or zero for an endpoint.
    pub wrap_normal: Vec3,
}

/// Attachment, winch and obstacle settings for a cable.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CableDesc3d<P = Vec3> {
    /// First endpoint.
    pub anchor_a: CableEndpoint3d<P>,
    /// Last endpoint.
    pub anchor_b: CableEndpoint3d<P>,
    /// Initial paid-out length in metres.
    pub max_length: f32,
    /// Paid-out length change in metres per second. Negative reels in.
    pub reel_speed: f32,
    /// Lower winch stop in metres.
    pub min_length: f32,
    /// Upper winch stop in metres.
    pub max_reel_length: f32,
    /// Extension per unit tension in metres per newton. Zero is rigid.
    pub compliance: f32,
    /// Velocity damping rate in inverse seconds.
    pub damping: f32,
    /// Breaking tension in newtons. Positive infinity disables breaking.
    pub max_tension: f32,
    /// Surface clearance at newly inserted guides, in metres.
    pub wrap_offset: f32,
    /// Bilateral collision mask used by obstacle rays.
    pub wrap_filter: CollisionFilter,
}

impl<P> CableDesc3d<P> {
    /// A rigid, unbreakable cable with a stationary winch and 2 cm obstacle clearance.
    pub fn new(
        anchor_a: CableEndpoint3d<P>,
        anchor_b: CableEndpoint3d<P>,
        max_length: f32,
    ) -> Self {
        Self {
            anchor_a,
            anchor_b,
            max_length,
            reel_speed: 0.0,
            min_length: 0.0,
            max_reel_length: f32::MAX,
            compliance: 0.0,
            damping: 0.0,
            max_tension: f32::INFINITY,
            wrap_offset: 0.02,
            wrap_filter: CollisionFilter::ALL,
        }
    }
}

impl<P: Default> Default for CableDesc3d<P> {
    fn default() -> Self {
        Self::new(
            CableEndpoint3d::World(P::default()),
            CableEndpoint3d::World(P::default()),
            0.0,
        )
    }
}

#[derive(Clone, Copy, Default)]
struct Settings {
    compliance: f32,
    damping: f32,
    max_tension: f32,
    wrap_offset: f32,
    wrap_filter: CollisionFilter,
}

#[derive(Clone, Copy, Default)]
struct Guide {
    node: CableNode3d,
    obstacle: Option<BodyId>,
    linear: Vec3,
    angular: Vec3,
    inv_mass: f32,
    dynamic: bool,
}

#[derive(Clone, Copy, Default)]
struct Frame {
    guides: [Guide; MAX_CABLE_NODES],
    count: usize,
    support_velocity: f32,
}

#[derive(Clone, Copy, Default)]
struct Winch {
    limit: f32,
    speed: f32,
    min: f32,
    max: f32,
    length: f32,
    lambda: f32,
    tension: f32,
    broken: bool,
}

const WINCH_WORDS: usize = 4;
const GUIDE_WORDS: usize = 12;

fn pair(first: f32, second: f32) -> u64 {
    u64::from(first.to_bits()) | (u64::from(second.to_bits()) << 32)
}

fn unpack(word: u64) -> (f32, f32) {
    (
        f32::from_bits(word as u32),
        f32::from_bits((word >> 32) as u32),
    )
}

fn raw(body: Option<BodyId>) -> u64 {
    body.map_or(0, BodyId::raw)
}

fn body(word: u64) -> Option<BodyId> {
    (word != 0).then(|| BodyId::from_raw((word >> 32) as u32, word as u32))
}

impl Winch {
    fn words(self) -> [u64; WINCH_WORDS] {
        [
            pair(self.limit, self.speed),
            pair(self.min, self.max),
            pair(self.length, self.lambda),
            u64::from(self.tension.to_bits()) | (u64::from(self.broken) << 32),
        ]
    }

    fn from_words(words: [u64; WINCH_WORDS]) -> Self {
        let (limit, speed) = unpack(words[0]);
        let (min, max) = unpack(words[1]);
        let (length, lambda) = unpack(words[2]);
        Self {
            limit,
            speed,
            min,
            max,
            length,
            lambda,
            tension: f32::from_bits(words[3] as u32),
            broken: (words[3] >> 32) != 0,
        }
    }

    fn valid(self) -> bool {
        [
            self.limit,
            self.speed,
            self.min,
            self.max,
            self.length,
            self.lambda,
            self.tension,
        ]
        .into_iter()
        .all(f32::is_finite)
            && self.min >= 0.0
            && self.min <= self.limit
            && self.limit <= self.max
            && self.length >= 0.0
            && self.lambda >= 0.0
            && self.tension >= 0.0
    }
}

impl Guide {
    fn words(self) -> [u64; GUIDE_WORDS] {
        let node = self.node;
        [
            raw(node.body),
            raw(self.obstacle),
            canonicalize_zero_f64(node.world_anchor.x).to_bits(),
            canonicalize_zero_f64(node.world_anchor.y).to_bits(),
            canonicalize_zero_f64(node.world_anchor.z).to_bits(),
            pair(node.local_anchor.x, node.local_anchor.y),
            pair(node.local_anchor.z, node.wrap_normal.x),
            pair(node.wrap_normal.y, node.wrap_normal.z),
            pair(self.linear.x, self.linear.y),
            pair(self.linear.z, self.angular.x),
            pair(self.angular.y, self.angular.z),
            u64::from(self.inv_mass.to_bits()) | (u64::from(self.dynamic) << 32),
        ]
    }

    fn from_words(words: [u64; GUIDE_WORDS]) -> Self {
        let (local_x, local_y) = unpack(words[5]);
        let (local_z, normal_x) = unpack(words[6]);
        let (normal_y, normal_z) = unpack(words[7]);
        let (linear_x, linear_y) = unpack(words[8]);
        let (linear_z, angular_x) = unpack(words[9]);
        let (angular_y, angular_z) = unpack(words[10]);
        Self {
            node: CableNode3d {
                body: body(words[0]),
                local_anchor: Vec3::new(local_x, local_y, local_z),
                world_anchor: DVec3::new(
                    f64::from_bits(words[2]),
                    f64::from_bits(words[3]),
                    f64::from_bits(words[4]),
                ),
                wrap_normal: Vec3::new(normal_x, normal_y, normal_z),
            },
            obstacle: body(words[1]),
            linear: Vec3::new(linear_x, linear_y, linear_z),
            angular: Vec3::new(angular_x, angular_y, angular_z),
            inv_mass: f32::from_bits(words[11] as u32),
            dynamic: words[11] >> 32 != 0,
        }
    }

    fn valid(self) -> bool {
        self.node.body.is_none_or(|id| !id.is_null())
            && self.obstacle.is_none_or(|id| !id.is_null())
            && self.node.local_anchor.is_finite()
            && self.node.world_anchor.is_finite()
            && self.node.wrap_normal.is_finite()
            && self.linear.is_finite()
            && self.angular.is_finite()
            && self.inv_mass.is_finite()
            && self.inv_mass >= 0.0
    }
}

impl Frame {
    fn active(&self) -> &[Guide] {
        &self.guides[..self.count]
    }

    fn header(&self) -> u64 {
        self.count as u64 | (u64::from(self.support_velocity.to_bits()) << 32)
    }
}

/// Host binding for a cable block. Only its raw ordinal is portable.
pub type CableId = UserConstraintId;

/// Copyable controller. All simulation state belongs to the addressed world.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CableHandle3d {
    id: CableId,
}
/// Winch and guide controller for a 3D cable.
pub type Cable3d = CableHandle3d;
impl CableHandle3d {
    /// Underlying user constraint handle.
    pub fn constraint_id(&self) -> CableId {
        self.id
    }
    fn get<P: WorldPos3>(self, world: &World3dCore<P>) -> Res<&CableConstraint> {
        world
            .user_constraint(self.id)
            .ok_or(PhysicsError::InvalidHandle)
    }
    fn edit<P: WorldPos3>(self, world: &mut World3dCore<P>) -> Res<&mut CableConstraint> {
        world.edit_registered(self.id)
    }
    /// Set winch speed and travel stops and wake the coupled bodies.
    pub fn set_reel<P: WorldPos3>(
        &self,
        world: &mut World3dCore<P>,
        reel_speed: f32,
        min_length: f32,
        max_reel_length: f32,
    ) -> Res {
        validate_reel(reel_speed, min_length, max_reel_length)?;
        let winch = &mut self.edit(world)?.winch;
        winch.speed = flush_subnormal_f32(reel_speed);
        winch.min = flush_subnormal_f32(min_length);
        winch.max = flush_subnormal_f32(max_reel_length);
        winch.limit = clamp_f32(winch.limit, winch.min, winch.max);
        Ok(())
    }
    /// Change paid-out length within travel stops and wake the coupled bodies.
    pub fn set_max_length<P: WorldPos3>(&self, world: &mut World3dCore<P>, length: f32) -> Res {
        finite(length.is_finite())?;
        check(length >= 0.)?;
        let winch = &mut self.edit(world)?.winch;
        winch.limit = clamp_f32(flush_subnormal_f32(length), winch.min, winch.max);
        Ok(())
    }
    /// Paid-out length in metres.
    pub fn max_length<P: WorldPos3>(&self, world: &World3dCore<P>) -> Res<f32> {
        Ok(self.get(world)?.winch.limit)
    }
    /// Peak tension in newtons during the last substep or at breakage.
    pub fn tension<P: WorldPos3>(&self, world: &World3dCore<P>) -> Res<f32> {
        Ok(self.get(world)?.winch.tension)
    }
    /// Whether this cable has snapped.
    pub fn is_broken<P: WorldPos3>(&self, world: &World3dCore<P>) -> Res<bool> {
        Ok(self.get(world)?.winch.broken)
    }
    /// Resolve active node positions into a caller-owned array. Returns zero for a stale endpoint.
    pub fn nodes_world<P: WorldPos3>(
        &self,
        world: &World3dCore<P>,
        out: &mut [P; MAX_CABLE_NODES],
    ) -> usize {
        let Ok(cable) = self.get(world) else {
            return 0;
        };
        let frame = &cable.frame;
        if let Ok(points) = frame.points(world) {
            for (point, dst) in points[..frame.count].iter().zip(out) {
                *dst = P::from_dvec3(*point);
            }
            frame.count
        } else {
            0
        }
    }

    /// Total current path length in metres. Returns zero for a stale endpoint.
    pub fn current_length<P: WorldPos3>(&self, world: &World3dCore<P>) -> f32 {
        let Ok(cable) = self.get(world) else {
            return 0.;
        };
        let frame = &cable.frame;
        frame
            .points(world)
            .map_or(0.0, |points| path_length(&points[..frame.count]))
    }

    /// Draw cable segments relative to a high-precision origin. Slack is gray, taut is green,
    /// and the cable approaches red as tension reaches the breaking threshold.
    pub fn debug_draw_relative_to<P: WorldPos3>(
        &self,
        world: &World3dCore<P>,
        origin: DVec3,
        draw: &mut impl DebugDraw3d,
    ) {
        let Ok(cable) = self.get(world) else {
            return;
        };
        let (frame, winch) = (&cable.frame, cable.winch);
        let Ok(points) = frame.points(world) else {
            return;
        };
        let color = if winch.broken {
            0xff3030ff
        } else if winch.tension == 0.0 && path_length(&points[..frame.count]) < winch.limit {
            0x909090ff
        } else {
            let red = (255.0 * min_f32(1.0, winch.tension / cable.settings.max_tension)) as u32;
            (red << 24) | ((255 - red) << 16) | 0x30ff
        };
        for segment in points[..frame.count].windows(2) {
            let start = segment[0].sub_to_f32(origin);
            let end = segment[1].sub_to_f32(origin);
            if start.is_finite() && end.is_finite() {
                draw.line(start, end, color);
            }
        }
    }
}

fn validate_reel(speed: f32, min: f32, max: f32) -> Res {
    finite(speed.is_finite() && min.is_finite() && max.is_finite())?;
    check(min >= 0.0 && max >= min)
}

fn node<P: WorldPos3>(endpoint: CableEndpoint3d<P>) -> Res<CableNode3d> {
    let mut node = CableNode3d::default();
    match endpoint {
        CableEndpoint3d::World(point) => {
            finite(valid_pos(point))?;
            node.world_anchor = point.to_dvec3();
        }
        CableEndpoint3d::Body { body, local_anchor } => {
            finite(local_anchor.is_finite())?;
            node.body = Some(body);
            node.local_anchor = local_anchor.flush_subnormal();
        }
    }
    Ok(node)
}

fn path_length(points: &[DVec3]) -> f32 {
    flush_subnormal_f32(
        points
            .windows(2)
            .map(|segment| segment[1].sub_to_f32(segment[0]).length())
            .sum(),
    )
}

impl Guide {
    fn point<P: WorldPos3>(self, world: &World3dCore<P>) -> Res<DVec3> {
        let point = if let Some(body) = self.node.body {
            let slot = world.s.slot(body)?;
            let sim = world.s.sim(slot);
            sim.position
                .to_dvec3()
                .offset(sim.rotation.rotate(self.node.local_anchor))
        } else {
            self.node.world_anchor
        };
        finite(point.sub_to_f32(DVec3::ZERO).is_finite())?;
        Ok(point)
    }

    fn normal<P: WorldPos3>(self, world: &World3dCore<P>) -> Res<Vec3> {
        let normal = self.node.wrap_normal;
        if let Some(body) = self.node.body {
            Ok(world.s.sim(world.s.slot(body)?).rotation.rotate(normal))
        } else {
            Ok(normal)
        }
    }

    fn free_velocity<P: WorldPos3>(self, world: &World3dCore<P>, point: DVec3) -> Res<Vec3> {
        self.node.body.map_or(Ok(Vec3::ZERO), |body| {
            world.try_free_velocity_at_point(body, P::from_dvec3(point), 1.0 / 60.0)
        })
    }

    fn from_hit<P: WorldPos3>(
        world: &World3dCore<P>,
        hit: WorldRayHit3d<P>,
        offset: f32,
    ) -> Res<Self> {
        let point = hit.point.to_dvec3().offset(hit.normal * offset);
        finite(point.is_finite())?;
        let slot = world.s.slot(hit.body_id)?;
        let node = if slot.body_type() == BodyType::Static {
            CableNode3d {
                world_anchor: point,
                wrap_normal: hit.normal.flush_subnormal(),
                ..CableNode3d::default()
            }
        } else {
            let sim = world.s.sim(slot);
            let inverse = sim.rotation.conjugate();
            CableNode3d {
                body: Some(hit.body_id),
                local_anchor: inverse
                    .rotate(point.sub_to_f32(sim.position.to_dvec3()))
                    .flush_subnormal(),
                wrap_normal: inverse.rotate(hit.normal).flush_subnormal(),
                ..CableNode3d::default()
            }
        };
        Ok(Self {
            node,
            obstacle: Some(hit.body_id),
            ..Self::default()
        })
    }

    fn exclude(self) -> Option<BodyId> {
        self.node.body.or(self.obstacle)
    }
}

impl Frame {
    fn points<P: WorldPos3>(&self, world: &World3dCore<P>) -> Res<[DVec3; MAX_CABLE_NODES]> {
        let mut points = [DVec3::ZERO; MAX_CABLE_NODES];
        for (point, guide) in points.iter_mut().zip(self.active()) {
            *point = guide.point(world)?;
        }
        Ok(points)
    }

    fn remove(&mut self, index: usize) {
        self.guides.copy_within(index + 1..self.count, index);
        self.count -= 1;
    }

    fn prune<P: WorldPos3>(&mut self, world: &World3dCore<P>) {
        for index in (1..self.count - 1).rev() {
            if self.guides[index].exclude().is_some_and(|body| {
                world
                    .s
                    .slot(body)
                    .map_or(true, |slot| slot.set_index == SET_DISABLED)
            }) {
                self.remove(index);
            }
        }
    }

    fn sample<P: WorldPos3>(&mut self, world: &World3dCore<P>, permanent: &[BodyId]) -> Res<f32> {
        let points = self.points(world)?;
        let mut directions = [Vec3::ZERO; MAX_CABLE_NODES];
        let mut length = 0.0;
        self.support_velocity = 0.0;
        for (index, segment) in points[..self.count].windows(2).enumerate() {
            let delta = segment[1].sub_to_f32(segment[0]).flush_subnormal();
            let distance = delta.length();
            finite(distance.is_finite())?;
            let direction = if distance > 0.0 {
                (delta * (1.0 / distance)).flush_subnormal()
            } else {
                (self.guides[index + 1].free_velocity(world, segment[1])?
                    - self.guides[index].free_velocity(world, segment[0])?)
                .normalize_or_zero()
            };
            directions[index] += direction;
            directions[index + 1] -= direction;
            length += distance;
        }
        for guide in &mut self.guides[..self.count] {
            guide.linear = Vec3::ZERO;
            guide.angular = Vec3::ZERO;
            guide.inv_mass = 0.0;
            guide.dynamic = false;
        }
        for (index, linear) in directions[..self.count].iter().copied().enumerate() {
            let node = self.guides[index].node;
            let Some(body) = node.body else { continue };
            let slot = world.s.slot(body)?;
            let sim = world.s.sim(slot);
            let arm = sim.rotation.rotate(node.local_anchor - sim.center);
            let angular = arm.cross(linear);
            if slot.body_type() == BodyType::Kinematic && !permanent.contains(&body) {
                let state = world.s.state(slot);
                self.support_velocity += linear.dot(state.lin_vel) + angular.dot(state.ang_vel);
            } else {
                let first = self.guides[..index]
                    .iter()
                    .position(|guide| guide.node.body == Some(body))
                    .unwrap_or(index);
                let guide = &mut self.guides[first];
                guide.linear += linear;
                guide.angular += angular;
                guide.dynamic = slot.body_type() == BodyType::Dynamic;
            }
        }
        for guide in &mut self.guides[..self.count] {
            guide.linear = guide.linear.flush_subnormal();
            guide.angular = guide.angular.flush_subnormal();
            if guide.dynamic
                && let Some(body) = guide.node.body
            {
                let slot = world.s.slot(body)?;
                let rigid = world.s.sim(slot).rigid(slot.locked_axes().0);
                guide.inv_mass = flush_subnormal_f32(max_zero_f32(
                    guide.linear.dot(product(rigid.inv_mass, guide.linear))
                        + guide.angular.dot(rigid.inv_i.mul_vec3(guide.angular)),
                ));
            }
            finite(guide.valid())?;
        }
        self.support_velocity = flush_subnormal_f32(self.support_velocity);
        finite(length.is_finite() && self.support_velocity.is_finite())?;
        Ok(flush_subnormal_f32(length))
    }
}

fn cast_segment<P: WorldPos3>(
    query: &QueryView3d<'_, P>,
    start: Guide,
    end: Guide,
    filter: CollisionFilter,
) -> Res<Option<WorldRayHit3d<P>>> {
    let origin = start.point(query)?;
    let delta = (end.point(query)? - origin).sub_to_f32(DVec3::ZERO);
    let length = delta.length();
    finite(length.is_finite())?;
    if length < 1e-20 {
        return Ok(None);
    }
    query.cast_ray_f64(
        origin,
        delta * (1.0 / length),
        f64::from(length),
        QueryFilter3d {
            collision: filter,
            exclude_body: start.exclude(),
            sensor_mode: SensorMode::Exclude,
            ..QueryFilter3d::ALL
        },
    )
}

impl CableHandle3d {
    /// Resample anchors, directions, moment arms and inverse masses without issuing rays.
    pub fn sync_geometry<P: WorldPos3>(&self, world: &mut World3dCore<P>) -> Res {
        let mut frame = self.get(world)?.frame;
        frame.prune(world);
        self.publish_frame(world, frame)
    }
    fn publish_frame<P: WorldPos3>(&self, world: &mut World3dCore<P>, mut frame: Frame) -> Res {
        let length = frame.sample(world, self.get(world)?.bodies())?;
        let previous = &self.get(world)?.frame;
        let changed = previous.count != frame.count
            || previous
                .active()
                .iter()
                .zip(frame.active())
                .any(|(a, b)| a.node != b.node || a.obstacle != b.obstacle);
        let c = if changed {
            self.edit(world)?
        } else {
            world.registered_mut(self.id)?
        };
        c.frame = frame;
        c.winch.length = length;
        Ok(())
    }
}
impl<P: WorldPos3> World3dCore<P> {
    /// Resolve a portable cable ordinal after importing a snapshot or binary frame.
    pub fn cable_handle(&self, ordinal: u64) -> Option<CableHandle3d> {
        let id = self.constraint_handle(ordinal)?;
        self.user_constraint::<CableConstraint>(id)
            .map(|_| CableHandle3d { id })
    }
    /// Refresh obstacle guides and geometry using a synchronized spatial view.
    pub fn update_cable_wrapping(&mut self, id: CableId) -> Res<usize> {
        let handle = CableHandle3d { id };
        let cable = handle.get(self)?;
        let mut frame = cable.frame;
        let settings = cable.settings;
        let broken = cable.winch.broken;
        frame.prune(self);
        if !broken {
            let view = self.sync_queries()?;
            let query = &view;
            let mut index = 1;
            while index + 1 < frame.count {
                let before = frame.guides[index - 1];
                let corner = frame.guides[index];
                let after = frame.guides[index + 1];
                let point = corner.point(query)?;
                let outward =
                    before.point(query)?.sub_to_f32(point) + after.point(query)?.sub_to_f32(point);
                if outward.dot(corner.normal(query)?) >= 0.0
                    && cast_segment(query, before, after, settings.wrap_filter)?.is_none()
                {
                    frame.remove(index);
                } else {
                    index += 1;
                }
            }
            let mut index = 0;
            while index + 1 < frame.count && frame.count < MAX_CABLE_NODES {
                let before = frame.guides[index];
                let after = frame.guides[index + 1];
                if let Some(hit) = cast_segment(query, before, after, settings.wrap_filter)? {
                    let guide = Guide::from_hit(query, hit, settings.wrap_offset)?;
                    frame.guides.copy_within(index + 1..frame.count, index + 2);
                    frame.guides[index + 1] = guide;
                    frame.count += 1;
                    index += 1;
                }
                index += 1;
            }
        }
        handle.publish_frame(self, frame)?;
        Ok(frame.count - 2)
    }
    /// Register a cable with at least one dynamic endpoint. Registration allocates its controller
    /// and solver block. Reuse them for subsequent ticks and rollback.
    pub fn create_cable(&mut self, desc: CableDesc3d<P>) -> Res<CableHandle3d> {
        validate_reel(desc.reel_speed, desc.min_length, desc.max_reel_length)?;
        finite(
            [
                desc.max_length,
                desc.compliance,
                desc.damping,
                desc.wrap_offset,
            ]
            .into_iter()
            .all(f32::is_finite),
        )?;
        check(
            desc.max_length >= 0.0
                && desc.compliance >= 0.0
                && desc.damping >= 0.0
                && desc.wrap_offset >= 0.0
                && desc.max_tension > 0.0,
        )?;
        let first = node(desc.anchor_a)?;
        let last = node(desc.anchor_b)?;
        let mut bodies = [BodyId::NULL; 2];
        let mut body_count = 0;
        for body in [first.body, last.body].into_iter().flatten() {
            self.s.slot(body)?;
            if !bodies[..body_count].contains(&body) {
                bodies[body_count] = body;
                body_count += 1;
            }
        }
        let mut cable = CableConstraint {
            bodies,
            body_count,
            settings: Settings {
                compliance: flush_subnormal_f32(desc.compliance),
                damping: flush_subnormal_f32(desc.damping),
                max_tension: desc.max_tension,
                wrap_offset: flush_subnormal_f32(desc.wrap_offset),
                wrap_filter: desc.wrap_filter,
            },
            ..Default::default()
        };
        let mut frame = Frame {
            count: 2,
            ..Frame::default()
        };
        frame.guides[0].node = first;
        frame.guides[1].node = last;
        let min = flush_subnormal_f32(desc.min_length);
        let max = flush_subnormal_f32(desc.max_reel_length);
        let winch = Winch {
            min,
            max,
            speed: flush_subnormal_f32(desc.reel_speed),
            limit: clamp_f32(flush_subnormal_f32(desc.max_length), min, max),
            length: frame.sample(self, cable.bodies())?,
            ..Winch::default()
        };
        cable.frame = frame;
        cable.winch = winch;
        Ok(CableHandle3d {
            id: self.register_user_constraint(cable)?,
        })
    }
    /// Remove the addressed cable, retaining any snapshot copies.
    pub fn remove_cable(&mut self, cable: &CableHandle3d) -> Res {
        cable.get(self)?;
        self.remove_user_constraint(cable.id)
    }
}

/// The row uses the negative path-length gradient, so a positive impulse pulls every segment
/// inward. Push bounds the end-of-substep length. Relax removes rigid position correction from
/// velocity while retaining the current reel rate. Between samples, the same Jacobians advance
/// the path length using the velocities observed by the host.
#[derive(Clone, Default)]
pub(super) struct CableConstraint {
    settings: Settings,
    bodies: [BodyId; 2],
    body_count: usize,
    frame: Frame,
    winch: Winch,
    velocity: f32,
    inv_mass: f32,
    end_limit: f32,
    end_length: f32,
    peak_tension: f32,
}
impl CableConstraint {
    pub(super) fn shift(&mut self, delta: DVec3) -> Res {
        for guide in &mut self.frame.guides[..self.frame.count] {
            if guide.node.body.is_none() {
                let p = guide.node.world_anchor - delta;
                finite(p.sub_to_f32(DVec3::ZERO).is_finite())?;
                guide.node.world_anchor = DVec3::new(
                    canonicalize_zero_f64(p.x),
                    canonicalize_zero_f64(p.y),
                    canonicalize_zero_f64(p.z),
                );
            }
        }
        Ok(())
    }
    fn words(&self, mut emit: impl FnMut(u64)) {
        let s = self.settings;
        emit(pair(s.compliance, s.damping));
        emit(pair(s.max_tension, s.wrap_offset));
        emit(u64::from(s.wrap_filter.memberships) | (u64::from(s.wrap_filter.filters) << 32));
        for x in self.winch.words() {
            emit(x);
        }
        emit(self.frame.header());
        for guide in self.frame.active() {
            for x in guide.words() {
                emit(x);
            }
        }
    }
}
impl UserConstraint3d for CableConstraint {
    fn shift_origin(&mut self, delta: DVec3) -> Res {
        self.shift(delta)
    }
    fn quarantine_on_solver_error(&self) -> bool {
        true
    }

    fn dynamic_support_bodies(&self, out: &mut Vec<BodyId>) {
        if !self.winch.broken {
            for guide in self.frame.active() {
                if guide.dynamic
                    && let Some(body) = guide.node.body
                    && !self.bodies().contains(&body)
                {
                    out.push(body);
                }
            }
        }
    }
    fn prevents_sleep(&self) -> bool {
        !self.winch.broken && self.winch.speed != 0.
    }
    fn jacobian(&self, _row: usize, body: BodyId) -> (Vec3, Vec3) {
        self.frame
            .active()
            .iter()
            .find(|g| g.node.body == Some(body))
            .map_or((Vec3::ZERO, Vec3::ZERO), |g| (g.linear, g.angular))
    }
    fn row_velocity(&mut self, _row: usize, velocity: f32) {
        self.velocity = -(velocity + self.frame.support_velocity);
    }
    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Res {
        h.push_u32(CableCodec.codec_id());
        h.push_u32(CableCodec.schema_version());
        self.words(|x| h.push_u64(x));
        Ok(())
    }
}
impl UserConstraint for CableConstraint {
    fn bodies(&self) -> &[BodyId] {
        &self.bodies[..self.body_count]
    }
    fn prepare_step(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        self.inv_mass = 0.;
        for guide in self.frame.active() {
            if guide.dynamic
                && let Some(body) = guide.node.body
                && (self.bodies().contains(&body) || ctx.live_supports().contains(&body))
            {
                self.inv_mass += guide.inv_mass;
            }
        }
    }
    fn prepare_substep(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        self.end_limit = flush_subnormal_f32(clamp_f32(
            self.winch.limit + self.winch.speed * ctx.h,
            self.winch.min,
            self.winch.max,
        ));
        self.end_length = self.winch.length;
        self.peak_tension = 0.;
        ctx.rows_mut()[0] = ConstraintRow {
            max_impulse: f32::MAX,
            ..ConstraintRow::default()
        };
    }
    fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        if self.winch.broken || self.inv_mass <= 0.0 {
            ctx.rows_mut()[0].impulse = 0.0;
            return;
        }
        let h = ctx.h;
        let push = ctx.use_bias;
        let settings = self.settings;
        let old = ctx.rows()[0].impulse;
        if !push && (settings.compliance != 0.0 || old == 0.0) {
            return;
        }
        let reel = (f64::from(self.end_limit) - f64::from(self.winch.limit)) / f64::from(h);
        let target = if push {
            (f64::from(self.end_limit) - f64::from(self.winch.length)) / f64::from(h)
        } else {
            reel
        };
        let velocity_error = f64::from(self.velocity) - target;
        let alpha = f64::from(settings.compliance) / (f64::from(h) * f64::from(h));
        let damping = if push && settings.compliance > 0.0 && self.winch.length >= self.winch.limit
        {
            f64::from(settings.damping) * f64::from(h)
        } else {
            0.0
        };
        let damping_error = damping * (f64::from(self.velocity) - reel);
        let delta = (velocity_error + damping_error - alpha * f64::from(old))
            / (f64::from(self.inv_mass) * (1.0 + damping) + alpha);
        let impulse =
            flush_subnormal_f32(clamp_f64(f64::from(old) + delta, 0.0, f64::from(f32::MAX)) as f32);
        let tension = flush_subnormal_f32(min_f32(impulse / h, f32::MAX));
        self.peak_tension = max_f32(self.peak_tension, tension);
        let next = if tension > settings.max_tension {
            self.winch.broken = true;
            0.0
        } else {
            impulse
        };
        ctx.rows_mut()[0].impulse = next;
        if push {
            let path_velocity = self.velocity - self.inv_mass * (next - old);
            self.end_length = flush_subnormal_f32(clamp_f32(
                self.winch.length + path_velocity * h,
                0.0,
                f32::MAX,
            ));
        }
    }

    fn store_impulses(&mut self, ctx: &ConstraintStageContext<'_>) {
        self.winch.limit = self.end_limit;
        self.winch.length = self.end_length;
        self.winch.lambda = ctx.rows()[0].impulse;
        if !self.winch.broken || self.peak_tension > 0.0 {
            self.winch.tension = self.peak_tension;
        }
    }
}

/// Built-in wire codec. Endpoints are also framed by the custom block header.
pub(super) struct CableCodec;
impl CableCodec {
    fn read(bytes: &[u8]) -> Res<CableConstraint> {
        let mut r = foundation::binary::BinaryReader::new(bytes);
        let (compliance, damping) = unpack(r.u64()?);
        let (max_tension, wrap_offset) = unpack(r.u64()?);
        let wrap_filter = CollisionFilter {
            memberships: r.u32()?,
            filters: r.u32()?,
        };
        let words = [r.u64()?, r.u64()?, r.u64()?, r.u64()?];
        let winch = Winch::from_words(words);
        let header = r.u64()?;
        let count = header as u32 as usize;
        let support_velocity = f32::from_bits((header >> 32) as u32);
        if ![compliance, damping, wrap_offset]
            .into_iter()
            .all(|x| x.is_finite() && x >= 0.)
            || max_tension.is_nan()
            || max_tension <= 0.
            || !winch.valid()
            || words != winch.words()
            || !support_velocity.is_finite()
            || !(2..=MAX_CABLE_NODES).contains(&count)
            || r.remaining() != count * GUIDE_WORDS * 8
        {
            return Err(PhysicsError::BinaryMalformed);
        }
        let mut frame = Frame {
            count,
            support_velocity,
            ..Default::default()
        };
        for (i, guide) in frame.guides[..count].iter_mut().enumerate() {
            let mut record = [0; GUIDE_WORDS];
            for x in &mut record {
                *x = r.u64()?;
            }
            *guide = Guide::from_words(record);
            if !guide.valid()
                || guide.words() != record
                || (guide.dynamic && guide.node.body.is_none())
                || ((i == 0 || i + 1 == count) != guide.obstacle.is_none())
                || (guide.obstacle.is_some()
                    && guide.node.body.is_some()
                    && guide.node.body != guide.obstacle)
            {
                return Err(PhysicsError::BinaryMalformed);
            }
        }
        let mut cable = CableConstraint {
            settings: Settings {
                compliance,
                damping,
                max_tension,
                wrap_offset,
                wrap_filter,
            },
            winch,
            frame,
            ..Default::default()
        };
        for id in [frame.guides[0].node.body, frame.guides[count - 1].node.body]
            .into_iter()
            .flatten()
        {
            if !cable.bodies().contains(&id) {
                cable.bodies[cable.body_count] = id;
                cable.body_count += 1;
            }
        }
        Ok(cable)
    }
}
impl UserConstraintCodec3d for CableCodec {
    fn codec_id(&self) -> u32 {
        u32::from_le_bytes(*b"CABL")
    }
    fn schema_version(&self) -> u32 {
        1
    }
    fn validate_payload(&self, bytes: &[u8]) -> Res {
        Self::read(bytes).map(|_| ())
    }
    fn encode_payload(&self, object: &dyn Any, out: &mut Vec<u8>) -> Res<bool> {
        let Some(c) = object.downcast_ref::<CableConstraint>() else {
            return Ok(false);
        };
        c.words(|x| out.extend_from_slice(&x.to_le_bytes()));
        Ok(true)
    }
    fn decode_payload(&self, bodies: &[BodyId], bytes: &[u8]) -> Res<DecodedConstraint3d> {
        let cable = Self::read(bytes)?;
        check(cable.bodies() == bodies)?;
        Ok(DecodedConstraint3d::new(cable))
    }
}
