use super::protocol::*;
use baryx::d2::geom::{Box2d, Capsule2d, Circle2d, ConvexPolygon2d, Shape2d};
use baryx::d2::{BodyDesc2d, JointDesc2d, QueryFilter2d, ShapeDesc2d, World2d};
use baryx::d3::{
    Aabb3, ArticulationJoint, ArticulationLinkId, ArticulationTree, Base, BodyDesc3d, Box3d,
    Capsule3d, ConvexHull3d, InlineScheduler, JointDesc3d, JointFrame3d, JointState, LinkBody,
    QueryFilter3d, ResidentThreadPool, Shape3d, ShapeDesc3d, SolverConfig, Sphere3d, TaskScheduler,
    TriMesh3d, World3d,
};
use baryx::foundation::{
    bvh::{CollisionFilter, Ray2d, Ray3d},
    id::{BodyId, ShapeId},
    math::{Quat, Rot2, Transform2, Transform3, Vec2, Vec3},
};

pub fn build(f: &Fixture, t: u32) -> Result<Box<dyn Engine>> {
    let scheduler: Box<dyn TaskScheduler> = if t == 1 {
        Box::new(InlineScheduler)
    } else {
        Box::new(ResidentThreadPool::new(t as usize))
    };
    if scheduler.worker_count() != t as usize {
        return Err("resident pool worker count mismatch".into());
    }
    if f.joint_model == REDUCED && f.dimension == 3 {
        return Articulations::build(f, scheduler);
    }
    if f.joint_model != RIGID {
        return Err("missing: unsupported joint model".into());
    }
    if f.dimension == 3 {
        Baryx::<World3d>::build(f, scheduler)
    } else {
        Baryx::<World2d>::build(f, scheduler)
    }
}
// Fixed roots and their descendants occur in parent-first slot order. The tree's
// link frame is at the inboard pivot, while the protocol uses the box center.
struct Articulations {
    world: World3d,
    links: Vec<(ArticulationLinkId, ShapeId)>,
    scheduler: Box<dyn TaskScheduler>,
    profile_enabled: bool,
    step_idx: u64,
}
impl Articulations {
    fn build(f: &Fixture, scheduler: Box<dyn TaskScheduler>) -> Result<Box<dyn Engine>> {
        let profile_enabled = std::env::var_os("BARYX_PROFILE").is_some();
        let mut world = World3d::try_with_config(
            Vec3::Y * f.gravity,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )?;
        if profile_enabled {
            world.enable_profile();
        }
        let mut links = Vec::with_capacity(f.body_count as usize);
        let mut joints = f.joints().iter();
        while links.len() < f.bodies().len() {
            let first = links.len();
            let root = &f.bodies()[first];
            if root.body_type != STATIC {
                return Err("expected fixed articulation base".into());
            }
            let mut tree = ArticulationTree::new(
                Base::Fixed,
                Transform3 {
                    p: vec3(root.pose.position),
                    ..Default::default()
                },
            )?;
            let mut offsets = vec![Vec3::ZERO];
            for (i, d) in f.bodies().iter().enumerate().skip(first + 1) {
                if d.body_type == STATIC {
                    break;
                }
                let j = joints.next().ok_or("missing articulation joint")?;
                if j.kind != REVOLUTE || j.b as usize != i || j.a as usize != i - 1 || d.kind != BOX
                {
                    return Err("unsupported articulation topology".into());
                }
                let parent = i - first - 1;
                let pivot = offsets[parent] + vec3(j.anchor_a);
                let com = -vec3(j.anchor_b);
                let [x, y, z] = d.shapes()[0].half.map(|v| v * v);
                let inertia = Vec3::new(y + z, x + z, x + y) * (d.mass / 3.);
                tree.add_link(
                    parent,
                    Transform3 {
                        p: pivot,
                        ..Default::default()
                    },
                    LinkBody::from_diagonal(d.mass, com, inertia),
                    ArticulationJoint::Revolute {
                        axis: vec3(j.axis),
                        limits: None,
                        drive: None,
                    },
                    JointState::default(),
                )?;
                offsets.push(com);
            }
            let id = world.create_articulation(tree)?;
            for (i, com) in offsets.into_iter().enumerate() {
                let link = world.articulation_link(id, i)?;
                let d = &f.bodies()[first + i];
                let mut shape = ShapeDesc3d::new(geom3(&d.shapes()[0])?);
                shape.local_transform.p = com;
                shape.filter = CollisionFilter::new(d.group, d.mask);
                shape.density = d.density;
                shape.friction = d.friction;
                shape.user_data = d.id.into();
                world.attach_articulation_shape(link, shape)?;
                links.push((link, ShapeId::NULL));
            }
        }
        if joints.next().is_some() {
            return Err("extra articulation joints".into());
        }
        // Resolve the engine-owned ShapeId for every link so read() independently
        // verifies shape attachment and reads fixture IDs back from live world state.
        let mut by_link = std::collections::BTreeMap::new();
        world.visit_articulation_shapes_in_aabb(
            Vec3::ZERO,
            Aabb3::new(Vec3::splat(-1.0e6), Vec3::splat(1.0e6)),
            QueryFilter3d::ALL,
            |link, shape_id, _, _| {
                by_link.insert(link, shape_id);
            },
        )?;
        for (link, slot) in &mut links {
            *slot = by_link
                .remove(link)
                .ok_or("missing registered articulation shape")?;
        }
        if !by_link.is_empty() {
            return Err("unexpected extra articulation shape".into());
        }
        Ok(Box::new(Self {
            world,
            links,
            scheduler,
            profile_enabled,
            step_idx: 0,
        }))
    }
}
impl Engine for Articulations {
    fn step(&mut self, dt: f32) -> Result {
        self.world
            .step_with_scheduler(dt, self.scheduler.as_ref())?;
        self.step_idx += 1;
        if !self.world.events().quarantined.is_empty() {
            return Err("articulation quarantined".into());
        }
        Ok(())
    }
    fn read(&mut self, out: &mut [State]) -> Result {
        if self.profile_enabled && self.step_idx > 0 {
            self.world.log_profile(self.step_idx);
        }
        for (&(link, shape_id), state) in self.links.iter().zip(out) {
            let (actual_link, desc) = self
                .world
                .articulation_shape(shape_id)
                .ok_or("lost articulation shape")?;
            if actual_link != link {
                return Err("articulation shape link mismatch".into());
            }
            let id = u32::try_from(desc.user_data).map_err(|_| "invalid shape user_data")?;
            let t = self.world.articulation_link_pose(link)?;
            let r = self.world.articulation_link_com_offset(link)?;
            let v = self.world.articulation_link_velocity(link)?;
            *state = State {
                id,
                pose: Pose {
                    position: array3(t.p + r),
                    rotation: [t.q.x, t.q.y, t.q.z, t.q.w],
                },
                linear: array3(v.linear + v.angular.cross(r)),
                angular: array3(v.angular),
                awake: (!self
                    .world
                    .is_articulation_sleeping(link.articulation())
                    .ok_or("lost tree")?)
                .into(),
            };
        }
        Ok(())
    }
    fn command(&mut self, _: &Command) -> Result {
        Err("unsupported articulation command".into())
    }
    fn query(&mut self, _: &Batch, _: &mut [Hit]) -> Result {
        Err("unsupported articulation query".into())
    }
}
struct Baryx<W> {
    world: W,
    ids: Vec<(BodyId, u32)>,
    shapes: Vec<(ShapeId, u32)>,
    scratch: Vec<ShapeId>,
    scheduler: Box<dyn TaskScheduler>,
    profile_enabled: bool,
    step_idx: u64,
}
fn profile_clock() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_nanos() as u64
}
trait ProfileHook {
    fn enable_profile(&mut self) {}
    fn log_profile(&self, _step: u64) {}
}
impl ProfileHook for World2d {
    fn enable_profile(&mut self) {
        self.set_profile_clock(Some(profile_clock));
    }
    fn log_profile(&self, step: u64) {
        let p = self.step_profile();
        let total_ns: u64 = p.nanos.iter().sum();
        if step == 60 || step == 100 || step == 179 {
            eprintln!(
                "[BARYX2D_PROFILE step={step} total_ms={:.3} pairs={} man={} joints={} sub={} awake={} isl={} sleep={}] bp={:.3} narrow={:.3} isl={:.3} graph={:.3} solve={:.3} fin={:.3} ccd={:.3} repub={:.3}",
                total_ns as f64 / 1e6,
                p.broadphase_pairs,
                p.narrowphase_manifolds,
                p.active_joints,
                p.substeps,
                p.awake_bodies,
                p.islands,
                p.sleeping_bodies,
                p.nanos[0] as f64 / 1e6,
                p.nanos[1] as f64 / 1e6,
                p.nanos[2] as f64 / 1e6,
                p.nanos[3] as f64 / 1e6,
                p.nanos[4] as f64 / 1e6,
                p.nanos[5] as f64 / 1e6,
                p.ccd_us() / 1e3,
                p.nanos[6] as f64 / 1e6,
            );
        }
    }
}
impl ProfileHook for World3d {
    fn enable_profile(&mut self) {
        self.set_profile_clock(Some(profile_clock));
    }
    fn log_profile(&self, step: u64) {
        let p = self.step_profile();
        let total_ns: u64 = p.nanos.iter().sum();
        if total_ns >= 30_000_000 || step == 60 || step == 100 || step == 179 {
            eprintln!(
                "[BARYX_PROFILE step={step} total_ms={:.3} cand={} tight={} active={} splits={} links={} ovf={} reused={}] publish={:.3} narrow={:.3} merge={:.3} graph={:.3} prep={:.3} solve={:.3} store={:.3} fin={:.3} ccd={:.3} repub={:.3} ev={:.3}",
                total_ns as f64 / 1e6,
                p.candidates,
                p.tight,
                p.active,
                p.splits,
                p.links,
                p.overflow,
                p.reused_solver_plan,
                p.nanos[0] as f64 / 1e6,
                p.nanos[1] as f64 / 1e6,
                p.nanos[2] as f64 / 1e6,
                p.nanos[3] as f64 / 1e6,
                p.nanos[4] as f64 / 1e6,
                p.nanos[5] as f64 / 1e6,
                p.nanos[6] as f64 / 1e6,
                p.nanos[7] as f64 / 1e6,
                p.ccd_us() / 1e3,
                p.nanos[8] as f64 / 1e6,
                p.nanos[9] as f64 / 1e6,
            );
        }
    }
}
fn vec3([x, y, z]: [f32; 3]) -> Vec3 {
    Vec3::new(x, y, z)
}
fn vec2([x, y, _]: [f32; 3]) -> Vec2 {
    Vec2::new(x, y)
}
fn array3(v: Vec3) -> [f32; 3] {
    [v.x, v.y, v.z]
}
fn array2(v: Vec2) -> [f32; 3] {
    [v.x, v.y, 0.]
}
fn geom3(g: &Geometry) -> Result<Shape3d> {
    let [x, y, _] = g.half;
    Ok(match g.kind {
        BOX => Shape3d::Box(Box3d::try_new(vec3(g.half))?),
        SPHERE => Shape3d::Sphere(Sphere3d::try_new(x)?),
        CAPSULE => Shape3d::Capsule(Capsule3d::try_vertical(y, x)?),
        HULL | MESH => {
            let points: Vec<_> = g.vertices().iter().copied().map(vec3).collect();
            if g.kind == MESH {
                Shape3d::TriMesh(TriMesh3d::try_new(points, g.indices().to_vec())?.into())
            } else {
                Shape3d::ConvexHull(ConvexHull3d::try_from_points(&points, 0.)?.into())
            }
        }
        _ => return Err("missing: unknown 3D primitive".into()),
    })
}
fn geom2(g: &Geometry) -> Result<Shape2d> {
    let [x, y, _] = g.half;
    Ok(match g.kind {
        BOX => Shape2d::Box(Box2d::try_new(vec2(g.half))?),
        SPHERE => Shape2d::Circle(Circle2d::try_new(x)?),
        CAPSULE => Shape2d::Capsule(Capsule2d::try_vertical(y, x)?),
        HULL => {
            let points: Vec<_> = g.vertices().iter().copied().map(vec2).collect();
            Shape2d::Polygon(ConvexPolygon2d::try_from_points(&points, 0.)?)
        }
        _ => return Err("missing: unknown 2D primitive".into()),
    })
}
fn joint3(a: BodyId, b: BodyId, j: &Joint) -> JointDesc3d {
    let mut frame = JointFrame3d {
        local_anchor_a: vec3(j.anchor_a),
        local_anchor_b: vec3(j.anchor_b),
        ..Default::default()
    };
    if j.kind == REVOLUTE {
        let [x, y, z, w] = glam::Quat::from_rotation_arc(glam::Vec3::X, j.axis.into()).to_array();
        frame.local_rot_a = Quat::from_xyzw(x, y, z, w);
        frame.local_rot_b = frame.local_rot_a;
        let limits = (j.enable_limit != 0).then_some((j.lower_limit, j.upper_limit));
        JointDesc3d::revolute(a, b, frame, limits, None)
    } else {
        JointDesc3d::spherical(a, b, frame)
    }
}
fn joint2(a: BodyId, b: BodyId, j: &Joint) -> JointDesc2d {
    let mut joint = JointDesc2d::revolute(a, b, vec2(j.anchor_a), vec2(j.anchor_b));
    if let baryx::d2::JointKind2d::Revolute {
        enable_limit,
        lower_angle,
        upper_angle,
        ..
    } = &mut joint.kind
    {
        *enable_limit = j.enable_limit != 0;
        *lower_angle = j.lower_limit;
        *upper_angle = j.upper_limit;
    }
    joint
}
fn ray3(w: &World3d, r: Ray3d) -> Result<f32> {
    Ok(w.cast_ray(r, QueryFilter3d::ALL)?
        .map_or(-1., |h| h.t as f32))
}
fn ray2(w: &World2d, r: Ray2d) -> Result<f32> {
    Ok(w.cast_ray(r, QueryFilter2d::ALL)?
        .map_or(-1., |h| h.t as f32))
}
macro_rules! dimension {
    ($world:ty,$body:ident,$desc:ident,$geom:ident,$vec:ident,$array:ident,$rot:expr,$ang:expr,$outrot:expr,$outang:expr,$joint:ident,$step:ident,$ray:ident,$cast:ident,$tf:ident,$filter:ident,$shape:ident,$box:ident,$cap:ident) => {
        impl Baryx<$world> {
            fn build(f: &Fixture, scheduler: Box<dyn TaskScheduler>) -> Result<Box<dyn Engine>> {
                // Both presets use the stock four TGS substeps.
                let config = SolverConfig {
                    enable_sleeping: f.sleeping > 0,
                    ..Default::default()
                };
                let profile_enabled = std::env::var_os("BARYX_PROFILE").is_some();
                let mut world = <$world>::try_with_config($vec([0., f.gravity, 0.]), config)?;
                if profile_enabled {
                    world.enable_profile();
                }
                let mut this = Self {
                    world,
                    ids: Vec::with_capacity(f.body_count as usize),
                    shapes: Vec::new(),
                    scratch: Vec::with_capacity(4096),
                    scheduler,
                    profile_enabled,
                    step_idx: 0,
                };
                for d in f.bodies() {
                    let id = this.add(d)?;
                    this.ids.push((id, d.id));
                }
                for j in f.joints() {
                    let mut desc = $joint(this.ids[j.a as usize].0, this.ids[j.b as usize].0, j);
                    desc.collide_connected = j.collide != 0;
                    this.world.create_joint(desc)?;
                }
                // Inserting a constraint can wake the entire connected component.
                if f.sleeping > 0 && !f.joints().is_empty() {
                    for (d, &(id, _)) in f.bodies().iter().zip(&this.ids) {
                        if d.start_asleep != 0 && this.world.is_body_awake(id) == Some(true) {
                            this.world.set_body_sleeping(id, true)?;
                        }
                    }
                }
                if f.queries.kind != 0 && f.bodies().iter().all(|b| b.body_type == STATIC) {
                    this.step(1. / 60.)?;
                }
                Ok(Box::new(this))
            }
            fn add(&mut self, d: &Body) -> Result<BodyId> {
                let p = $vec(d.pose.position);
                let mut b = match d.body_type {
                    STATIC => $body::static_at(p),
                    KINEMATIC => $body::kinematic_at(p),
                    _ => $body::dynamic_at(p),
                };
                b.rotation = ($rot)(d.pose.rotation);
                b.enable_sleep = d.start_asleep != 0;
                b.start_asleep = d.start_asleep != 0;
                b.linear_velocity = $vec(d.linear);
                b.angular_velocity = ($ang)(d.angular);
                b.is_bullet = d.is_bullet != 0;
                b.user_data = d.id.into();
                let id = self.world.create_body(b)?;
                for g in d.shapes() {
                    let mut shape = $desc::new($geom(g)?);
                    shape.local_transform.p = $vec(g.offset);
                    shape.friction = d.friction;
                    shape.restitution = d.restitution;
                    shape.density = d.density;
                    shape.user_data = d.id.into();
                    shape.filter = CollisionFilter::new(d.group, d.mask);
                    let sh = self.world.attach_shape(id, shape)?;
                    let index = sh.index as usize;
                    if index >= self.shapes.len() {
                        self.shapes.resize(index + 1, (sh, 0));
                    }
                    self.shapes[index] = (sh, d.id);
                }
                Ok(id)
            }
        }
        impl Engine for Baryx<$world> {
            fn step(&mut self, dt: f32) -> Result {
                self.world.$step(dt, self.scheduler.as_ref())?;
                self.step_idx += 1;
                if !self.world.events().quarantined.is_empty() {
                    return Err("body quarantined".into());
                }
                Ok(())
            }
            fn command(&mut self, c: &Command) -> Result {
                let first = c.first as usize;
                match c.kind {
                    TARGET => self.world.set_kinematic_target(
                        self.ids[first].0,
                        $vec(c.target.position),
                        ($rot)(c.target.rotation),
                    )?,
                    DESTROY => {
                        for &(id, _) in &self.ids[first..first + c.count as usize] {
                            self.world.destroy_body(id)?;
                        }
                    }
                    APPLY_IMPULSE => {
                        for &(id, _) in &self.ids[first..first + c.count as usize] {
                            self.world.apply_impulse(id, $vec(c.impulse))?;
                        }
                    }
                    CREATE => {
                        for (i, d) in c.bodies().iter().enumerate() {
                            self.ids[first + i] = (self.add(d)?, d.id);
                        }
                    }
                    _ => return Err("unknown tick command".into()),
                }
                Ok(())
            }
            fn read(&mut self, out: &mut [State]) -> Result {
                if self.profile_enabled && self.step_idx > 0 {
                    self.world.log_profile(self.step_idx);
                }
                if self.world.body_count() != out.len() {
                    return Err("wrong live count".into());
                }
                for (&(id, key), s) in self.ids.iter().zip(out) {
                    let t = self.world.body_transform(id).ok_or("lost pose")?;
                    let (v, w) = self.world.body_velocity(id).ok_or("lost velocity")?;
                    *s = State {
                        pose: Pose {
                            position: $array(t.p),
                            rotation: ($outrot)(t.q),
                        },
                        linear: $array(v),
                        angular: ($outang)(w),
                        id: key,
                        awake: self.world.is_body_awake(id).ok_or("lost body")?.into(),
                    };
                }
                Ok(())
            }
            fn query(&mut self, b: &Batch, hits: &mut [Hit]) -> Result {
                for (q, h) in b.items().iter().zip(hits) {
                    let origin = $vec(q.origin);
                    let dir = $vec(q.direction);
                    let tf = $tf {
                        p: origin,
                        ..Default::default()
                    };
                    match b.kind {
                        RAY => {
                            h.distance = $cast(
                                &self.world,
                                $ray {
                                    origin,
                                    dir,
                                    max_t: q.length,
                                },
                            )?
                        }
                        SWEEP => {
                            let shape = $shape::Capsule($cap::try_vertical(q.half[1], q.half[0])?);
                            h.distance = self
                                .world
                                .cast_shape(&shape, tf, dir * q.length, $filter::ALL)?
                                .map_or(-1., |r| r.fraction * q.length);
                        }
                        _ => {
                            let shape = $shape::Box($box::try_new($vec(q.half))?);
                            self.world.overlap_shape(
                                &shape,
                                tf,
                                $filter::ALL,
                                &mut self.scratch,
                            )?;
                            h.collect(self.scratch.iter().map(|&id| {
                                self.shapes
                                    .get(id.index as usize)
                                    .filter(|(saved, _)| *saved == id)
                                    .map_or(0, |&(_, key)| key)
                            }));
                        }
                    }
                }
                Ok(())
            }
        }
    };
}
dimension!(
    World3d,
    BodyDesc3d,
    ShapeDesc3d,
    geom3,
    vec3,
    array3,
    |[x, y, z, w]: [f32; 4]| Quat::from_xyzw(x, y, z, w),
    vec3,
    |q: Quat| [q.x, q.y, q.z, q.w],
    array3,
    joint3,
    step_with_scheduler,
    Ray3d,
    ray3,
    Transform3,
    QueryFilter3d,
    Shape3d,
    Box3d,
    Capsule3d
);
dimension!(
    World2d,
    BodyDesc2d,
    ShapeDesc2d,
    geom2,
    vec2,
    array2,
    |[cos, sin, _, _]: [f32; 4]| Rot2 { cos, sin },
    |a: [f32; 3]| a[2],
    |q: Rot2| [q.cos, q.sin, 0., 0.],
    |w| [0., 0., w],
    joint2,
    step_with_scheduler,
    Ray2d,
    ray2,
    Transform2,
    QueryFilter2d,
    Shape2d,
    Box2d,
    Capsule2d
);
