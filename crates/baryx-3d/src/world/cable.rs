//! Scalar unilateral winch constraints and ray-based cable guides.

use super::*;
use ::core::any::Any;
use ::core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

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

#[derive(Clone, Copy)]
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
const FRAME_WORDS: usize = 1 + MAX_CABLE_NODES * GUIDE_WORDS;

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

// A short guarded atomic record provides safe shared access on no_std targets.
// Geometry and winch words are separate so substeps touch only the four winch words.
struct CableShared {
    id: u32,
    settings: Settings,
    bodies: [BodyId; 2],
    body_count: usize,
    locked: AtomicBool,
    winch: [AtomicU64; WINCH_WORDS],
    frame: [AtomicU64; FRAME_WORDS],
}

struct CableGuard<'a>(&'a CableShared);

impl CableShared {
    fn lock(&self) -> CableGuard<'_> {
        while self.locked.swap(true, Ordering::Acquire) {
            while self.locked.load(Ordering::Relaxed) {
                ::core::hint::spin_loop();
            }
        }
        CableGuard(self)
    }

    fn bodies(&self) -> &[BodyId] {
        &self.bodies[..self.body_count]
    }
}

impl Drop for CableGuard<'_> {
    fn drop(&mut self) {
        self.0.locked.store(false, Ordering::Release);
    }
}

impl CableGuard<'_> {
    fn winch(&self) -> Winch {
        Winch::from_words(::core::array::from_fn(|index| {
            self.0.winch[index].load(Ordering::Relaxed)
        }))
    }

    fn set_winch(&self, winch: Winch) {
        for (slot, word) in self.0.winch.iter().zip(winch.words()) {
            slot.store(word, Ordering::Relaxed);
        }
    }

    fn frame(&self) -> Frame {
        let header = self.0.frame[0].load(Ordering::Relaxed);
        let mut frame = Frame {
            count: header as u32 as usize,
            support_velocity: f32::from_bits((header >> 32) as u32),
            ..Frame::default()
        };
        for (index, guide) in frame.guides[..frame.count].iter_mut().enumerate() {
            let start = 1 + GUIDE_WORDS * index;
            *guide = Guide::from_words(::core::array::from_fn(|word| {
                self.0.frame[start + word].load(Ordering::Relaxed)
            }));
        }
        frame
    }

    fn set_frame(&self, frame: &Frame) {
        self.0.frame[0].store(frame.header(), Ordering::Relaxed);
        for (index, guide) in frame.active().iter().enumerate() {
            let start = 1 + GUIDE_WORDS * index;
            for (slot, word) in self.0.frame[start..start + GUIDE_WORDS]
                .iter()
                .zip(guide.words())
            {
                slot.store(word, Ordering::Relaxed);
            }
        }
    }

    fn guide_records(&self) -> &[[AtomicU64; GUIDE_WORDS]] {
        let count = self.0.frame[0].load(Ordering::Relaxed) as u32 as usize;
        self.0.frame[1..1 + count * GUIDE_WORDS].as_chunks().0
    }

    fn write_words(&self, mut write: impl FnMut(u64)) {
        for word in self
            .0
            .winch
            .iter()
            .chain(&self.0.frame[..1])
            .chain(self.guide_records().as_flattened())
        {
            write(word.load(Ordering::Relaxed));
        }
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

/// A controller for a registered cable. Clones refer to the same cable.
///
/// Apply mutations between ticks. Call [Self::sync_geometry] after external pose or mass edits,
/// and before each tick for changing cable directions. [Self::update_wrapping] also refreshes
/// geometry. A straight radial cable can advance its length and reel without a query.
#[derive(Clone)]
pub struct CableHandle3d {
    id: UserConstraintId,
    shared: Arc<CableShared>,
}

/// Winch and guide controller for a 3D cable.
pub type Cable3d = CableHandle3d;

impl CableHandle3d {
    /// The underlying user constraint ID.
    pub fn constraint_id(&self) -> UserConstraintId {
        self.id
    }

    /// Extension ID carrying the cable's rollback and origin-shift state.
    pub fn extension_id(&self) -> u32 {
        self.shared.id
    }

    /// Register this cable's binding in a binary-state registry.
    ///
    /// On the receiver register a cable with the same extension ID, endpoint bodies and immutable
    /// settings, then use its binding in the receiver's registry.
    pub fn register_codec(&self, registry: &mut CustomConstraintRegistry3d) -> Res {
        registry.register(CableBinding(Arc::clone(&self.shared)))
    }

    /// Set winch speed and travel stops, clamping the currently paid-out length.
    pub fn set_reel(&self, reel_speed: f32, min_length: f32, max_reel_length: f32) -> Res {
        validate_reel(reel_speed, min_length, max_reel_length)?;
        let guard = self.shared.lock();
        let mut winch = guard.winch();
        winch.speed = flush_subnormal_f32(reel_speed);
        winch.min = flush_subnormal_f32(min_length);
        winch.max = flush_subnormal_f32(max_reel_length);
        winch.limit = clamp_f32(winch.limit, winch.min, winch.max);
        guard.set_winch(winch);
        Ok(())
    }

    /// Immediately set the paid-out length, subject to the winch travel stops.
    pub fn set_max_length(&self, length: f32) -> Res {
        finite(length.is_finite())?;
        check(length >= 0.0)?;
        let guard = self.shared.lock();
        let mut winch = guard.winch();
        winch.limit = clamp_f32(flush_subnormal_f32(length), winch.min, winch.max);
        guard.set_winch(winch);
        Ok(())
    }

    /// Current paid-out length in metres.
    pub fn max_length(&self) -> f32 {
        self.shared.lock().winch().limit
    }

    /// Peak tension in the last substep, or the triggering tension after a break, in newtons.
    pub fn tension(&self) -> f32 {
        self.shared.lock().winch().tension
    }

    /// Whether a tension-limited cable has snapped.
    pub fn is_broken(&self) -> bool {
        self.shared.lock().winch().broken
    }

    /// Resolve active node positions into a caller-owned array. Returns zero for a stale endpoint.
    pub fn nodes_world<P: WorldPos3>(
        &self,
        world: &World3dCore<P>,
        out: &mut [P; MAX_CABLE_NODES],
    ) -> usize {
        let frame = self.shared.lock().frame();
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
        let frame = self.shared.lock().frame();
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
        let (frame, winch) = {
            let guard = self.shared.lock();
            (guard.frame(), guard.winch())
        };
        let Ok(points) = frame.points(world) else {
            return;
        };
        let color = if winch.broken {
            0xff3030ff
        } else if winch.tension == 0.0 && path_length(&points[..frame.count]) < winch.limit {
            0x909090ff
        } else {
            let red =
                (255.0 * min_f32(1.0, winch.tension / self.shared.settings.max_tension)) as u32;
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
            excluded_bodies: [end.exclude(), None, None, None],
            sensor_mode: SensorMode::Exclude,
            ..QueryFilter3d::ALL
        },
    )
}

impl CableHandle3d {
    /// Resample anchors, directions, moment arms and inverse masses without issuing rays.
    pub fn sync_geometry<P: WorldPos3>(&self, world: &World3dCore<P>) -> Res {
        let guard = self.shared.lock();
        let mut frame = guard.frame();
        frame.prune(world);
        self.publish_frame(world, &guard, &mut frame)
    }

    /// Insert guides at ray hits and release clear, outward-facing corners.
    /// Returns the number of intermediate nodes. Call after publishing world queries.
    pub fn update_wrapping<P: WorldPos3>(&self, query: &QueryView3d<'_, P>) -> Res<usize> {
        let guard = self.shared.lock();
        let mut frame = guard.frame();
        frame.prune(query);
        if !guard.winch().broken {
            let settings = self.shared.settings;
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
        self.publish_frame(&**query, &guard, &mut frame)?;
        Ok(frame.count - 2)
    }

    fn publish_frame<P: WorldPos3>(
        &self,
        world: &World3dCore<P>,
        guard: &CableGuard<'_>,
        frame: &mut Frame,
    ) -> Res {
        let mut winch = guard.winch();
        winch.length = frame.sample(world, self.shared.bodies())?;
        guard.set_frame(frame);
        guard.set_winch(winch);
        Ok(())
    }
}

const CABLE_EXTENSION_START: u32 = u32::from_be_bytes(*b"CB\0\0");

impl<P: WorldPos3> World3dCore<P> {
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
        let mut id = CABLE_EXTENSION_START;
        for extension in &self.extensions {
            if extension.extension_id() == id {
                id += 1;
            }
        }
        if id - CABLE_EXTENSION_START > u32::from(u16::MAX) {
            return Err(PhysicsError::CapacityExceeded);
        }
        let shared = Arc::new(CableShared {
            id,
            bodies,
            body_count,
            settings: Settings {
                compliance: flush_subnormal_f32(desc.compliance),
                damping: flush_subnormal_f32(desc.damping),
                max_tension: desc.max_tension,
                wrap_offset: flush_subnormal_f32(desc.wrap_offset),
                wrap_filter: desc.wrap_filter,
            },
            locked: AtomicBool::new(false),
            winch: Default::default(),
            frame: ::core::array::from_fn(|_| AtomicU64::new(0)),
        });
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
            length: frame.sample(self, shared.bodies())?,
            ..Winch::default()
        };
        {
            let guard = shared.lock();
            guard.set_frame(&frame);
            guard.set_winch(winch);
        }
        self.register_extension(Box::new(CableBinding(Arc::clone(&shared))))?;
        match self.register_user_constraint(CableConstraint::new(Arc::clone(&shared))) {
            Ok(id) => Ok(CableHandle3d { id, shared }),
            Err(error) => {
                self.unregister_extension(id)?;
                Err(error)
            }
        }
    }

    /// Remove both the cable's solver block and its extension. Earlier snapshots require the
    /// old extension topology and cannot be restored after this operation.
    pub fn remove_cable(&mut self, cable: &CableHandle3d) -> Res {
        if !self
            .user_constraint::<CableConstraint>(cable.id)
            .is_some_and(|c| Arc::ptr_eq(&c.shared, &cable.shared))
            || self
                .extensions
                .binary_search_by_key(&cable.shared.id, |e| e.extension_id())
                .is_err()
        {
            return Err(PhysicsError::InvalidHandle);
        }
        self.remove_user_constraint(cable.id)?;
        self.unregister_extension(cable.shared.id)
    }
}

/// Inline, copyable winch and path state. World rollback captures this state automatically.
#[derive(Clone, Copy)]
pub struct CableState3d {
    frame: Frame,
    winch: Winch,
}

impl CableHandle3d {
    /// Capture cable state without allocating. World poses are captured separately by the world.
    pub fn capture_state(&self) -> CableState3d {
        CableBinding(Arc::clone(&self.shared)).state()
    }

    /// Restore state captured from this cable at the corresponding world poses.
    pub fn restore_state(&self, state: &CableState3d) -> Res {
        CableBinding(Arc::clone(&self.shared)).restore(state)
    }
}

#[derive(Clone)]
struct CableBinding(Arc<CableShared>);

impl CableBinding {
    fn state(&self) -> CableState3d {
        let guard = self.0.lock();
        CableState3d {
            frame: guard.frame(),
            winch: guard.winch(),
        }
    }

    fn restore(&self, state: &CableState3d) -> Res {
        let guard = self.0.lock();
        let previous = guard.frame();
        let frame = &state.frame;
        check(
            previous.guides[0].node.body == frame.guides[0].node.body
                && previous.guides[previous.count - 1].node.body
                    == frame.guides[frame.count - 1].node.body,
        )?;
        guard.set_frame(frame);
        guard.set_winch(state.winch);
        Ok(())
    }
}

impl WorldExtension for CableBinding {
    fn extension_id(&self) -> u32 {
        self.0.id
    }

    fn on_shift_origin_3d(&mut self, delta: DVec3) -> Res {
        let guard = self.0.lock();
        let mut frame = guard.frame();
        for guide in &mut frame.guides[..frame.count] {
            if guide.node.body.is_none() {
                let point = guide.node.world_anchor - delta;
                finite(point.sub_to_f32(DVec3::ZERO).is_finite())?;
                guide.node.world_anchor = DVec3::new(
                    canonicalize_zero_f64(point.x),
                    canonicalize_zero_f64(point.y),
                    canonicalize_zero_f64(point.z),
                );
            }
        }
        guard.set_frame(&frame);
        Ok(())
    }

    fn capture_tier1(&self, out: &mut Vec<u8>) {
        out.reserve((WINCH_WORDS + FRAME_WORDS) * size_of::<u64>());
        self.0
            .lock()
            .write_words(|word| out.extend_from_slice(&word.to_le_bytes()));
    }

    fn restore_tier1(&mut self, bytes: &[u8]) -> Res {
        let mut chunks = bytes.as_chunks::<8>().0.iter();
        let mut read = || {
            chunks
                .next()
                .copied()
                .map(u64::from_le_bytes)
                .ok_or(PhysicsError::BinaryMalformed)
        };
        let winch = Winch::from_words([read()?, read()?, read()?, read()?]);
        let header = read()?;
        let count = header as u32 as usize;
        let support_velocity = f32::from_bits((header >> 32) as u32);
        if !(2..=MAX_CABLE_NODES).contains(&count)
            || !winch.valid()
            || !support_velocity.is_finite()
            || bytes.len() != (WINCH_WORDS + 1 + count * GUIDE_WORDS) * size_of::<u64>()
        {
            return Err(PhysicsError::BinaryMalformed);
        }
        let mut frame = Frame {
            count,
            support_velocity,
            ..Frame::default()
        };
        for guide in &mut frame.guides[..count] {
            let mut words = [0; GUIDE_WORDS];
            for word in &mut words {
                *word = read()?;
            }
            *guide = Guide::from_words(words);
            if !guide.valid() {
                return Err(PhysicsError::BinaryMalformed);
            }
        }
        self.restore(&CableState3d { frame, winch })
    }

    fn encode_deterministic(&self, hasher: &mut CanonicalHasher) {
        let settings = self.0.settings;
        for setting in [
            settings.compliance,
            settings.damping,
            settings.max_tension,
            settings.wrap_offset,
        ] {
            hasher.push_u32(setting.to_bits());
        }
        hasher.push_u32(settings.wrap_filter.memberships);
        hasher.push_u32(settings.wrap_filter.filters);
        self.0.lock().write_words(|word| hasher.push_u64(word));
    }
}

impl UserConstraintCodec3d for CableBinding {
    fn codec_id(&self) -> u32 {
        self.0.id
    }

    fn schema_version(&self) -> u32 {
        1
    }

    fn validate_payload(&self, bytes: &[u8]) -> Res {
        if bytes.is_empty() {
            Ok(())
        } else {
            Err(PhysicsError::BinaryMalformed)
        }
    }

    fn encode_payload(&self, object: &dyn Any, _out: &mut Vec<u8>) -> Res<bool> {
        Ok(object
            .downcast_ref::<CableConstraint>()
            .is_some_and(|cable| Arc::ptr_eq(&cable.shared, &self.0)))
    }

    fn decode_payload(&self, bodies: &[BodyId], bytes: &[u8]) -> Res<DecodedConstraint3d> {
        self.validate_payload(bytes)?;
        check(bodies == self.0.bodies())?;
        Ok(DecodedConstraint3d::new(CableConstraint::new(Arc::clone(
            &self.0,
        ))))
    }
}

/// The row uses the negative path-length gradient, so a positive impulse pulls every segment
/// inward. Push bounds the end-of-substep length. Relax removes rigid position correction from
/// velocity while retaining the current reel rate. Between samples, the same Jacobians advance
/// the path length using the velocities observed by the host.
struct CableConstraint {
    shared: Arc<CableShared>,
    frame: Frame,
    winch: Winch,
    velocity: f32,
    visits: AtomicU32,
    transient: u32,
    endpoint_inv_mass: f32,
    inv_mass: f32,
    end_limit: f32,
    end_length: f32,
    peak_tension: f32,
}

impl CableConstraint {
    fn new(shared: Arc<CableShared>) -> Self {
        Self {
            shared,
            frame: Frame::default(),
            winch: Winch::default(),
            velocity: 0.0,
            visits: AtomicU32::new(0),
            transient: 0,
            endpoint_inv_mass: 0.0,
            inv_mass: 0.0,
            end_limit: 0.0,
            end_length: 0.0,
            peak_tension: 0.0,
        }
    }
}

impl Clone for CableConstraint {
    fn clone(&self) -> Self {
        Self::new(Arc::clone(&self.shared))
    }

    fn clone_from(&mut self, source: &Self) {
        self.shared.clone_from(&source.shared);
    }
}

impl UserConstraint3d for CableConstraint {
    fn dynamic_support_bodies(&self, out: &mut Vec<BodyId>) {
        let guard = self.shared.lock();
        if !guard.winch().broken {
            for guide in guard.guide_records() {
                if guide[11].load(Ordering::Relaxed) >> 32 != 0
                    && let Some(body) = body(guide[0].load(Ordering::Relaxed))
                    && !self.bodies().contains(&body)
                {
                    out.push(body);
                }
            }
        }
    }

    fn prevents_sleep(&self) -> bool {
        !self.shared.lock().winch().broken
    }

    fn jacobian(&self, _row: usize, body: BodyId) -> (Vec3, Vec3) {
        for (index, guide) in self.frame.active().iter().enumerate() {
            if guide.node.body == Some(body) {
                if self.transient & (1 << index) != 0 {
                    self.visits.fetch_or(1 << index, Ordering::Relaxed);
                }
                return (guide.linear, guide.angular);
            }
        }
        (Vec3::ZERO, Vec3::ZERO)
    }

    fn row_velocity(&mut self, _row: usize, velocity: f32) {
        self.velocity = -(velocity + self.frame.support_velocity);
        let mut live = *self.visits.get_mut();
        *self.visits.get_mut() = 0;
        self.inv_mass = self.endpoint_inv_mass;
        while live != 0 {
            let index = live.trailing_zeros();
            self.inv_mass += self.frame.guides[index as usize].inv_mass;
            live &= live - 1;
        }
    }

    fn encode_deterministic(&self, hasher: &mut CanonicalHasher) -> Res {
        hasher.push_u32(self.shared.id);
        Ok(())
    }
}

impl UserConstraint for CableConstraint {
    fn bodies(&self) -> &[BodyId] {
        self.shared.bodies()
    }

    fn prepare_step(&mut self, _ctx: &mut ConstraintStageContext<'_>) {
        let guard = self.shared.lock();
        self.frame = guard.frame();
        self.winch = guard.winch();
        self.transient = 0;
        self.endpoint_inv_mass = 0.0;
        for (index, guide) in self.frame.active().iter().enumerate() {
            if guide.dynamic
                && let Some(body) = guide.node.body
            {
                if self.shared.bodies().contains(&body) {
                    self.endpoint_inv_mass += guide.inv_mass;
                } else {
                    self.transient |= 1 << index;
                }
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
        self.peak_tension = 0.0;
        *self.visits.get_mut() = 0;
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
        let settings = self.shared.settings;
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
        self.shared.lock().set_winch(self.winch);
    }
}
