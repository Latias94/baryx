//! Engine runners for `--diff-oracle`: built-in Baryx, built-in Rapier (2D/3D),
//! and optional external native Jolt 5.7.0 / Box2D 3.3.0 workers.

use super::scene::{
    BodySpec2d, BodySpec3d, DT, QuerySpec2d, QuerySpec3d, Scene2d, Scene3d, ShapeSpec2d,
    ShapeSpec3d,
};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use verim::math::max_f32;

/// Error string from an engine execution.
pub type EngineResult<T> = Result<T, String>;

/// Per-body final kinematic state (3D).
#[derive(Clone, Copy, Debug)]
pub struct BodyState3d {
    pub id: u32,
    pub pos: [f32; 3],
    pub rot: [f32; 4],
    pub linvel: [f32; 3],
    pub angvel: [f32; 3],
    pub awake: bool,
}

/// Per-body final kinematic state (2D).
#[derive(Clone, Copy, Debug)]
pub struct BodyState2d {
    pub id: u32,
    pub pos: [f32; 2],
    pub rot: [f32; 2],
    pub linvel: [f32; 2],
    pub angvel: f32,
    pub awake: bool,
}

/// Complete engine output for a 3D differential scene.
#[derive(Clone, Debug)]
pub struct RunOutcome3d {
    pub engine: String,
    pub bodies: Vec<BodyState3d>,
    pub query_hits: Vec<Option<f32>>,
    pub max_ke: f32,
}

/// Complete engine output for a 2D differential scene.
#[derive(Clone, Debug)]
pub struct RunOutcome2d {
    pub engine: String,
    pub bodies: Vec<BodyState2d>,
    pub query_hits: Vec<Option<f32>>,
    pub max_ke: f32,
}

fn approx_ke_3d(spec: &BodySpec3d, linvel: [f32; 3], angvel: [f32; 3]) -> f32 {
    if spec.is_static {
        return 0.0;
    }
    let v2 = linvel[0] * linvel[0] + linvel[1] * linvel[1] + linvel[2] * linvel[2];
    let w2 = angvel[0] * angvel[0] + angvel[1] * angvel[1] + angvel[2] * angvel[2];
    let r = spec.shape.bounding_radius();
    let i_approx = 0.4 * spec.mass * r * r;
    0.5 * spec.mass * v2 + 0.5 * i_approx * w2
}

fn approx_ke_2d(spec: &BodySpec2d, linvel: [f32; 2], angvel: f32) -> f32 {
    if spec.is_static {
        return 0.0;
    }
    let v2 = linvel[0] * linvel[0] + linvel[1] * linvel[1];
    let r = spec.shape.bounding_radius();
    let i_approx = 0.5 * spec.mass * r * r;
    0.5 * spec.mass * v2 + 0.5 * i_approx * angvel * angvel
}

/// Execute a 3D differential scene on **Baryx 3D**.
pub fn run_baryx_3d(scene: &Scene3d) -> EngineResult<RunOutcome3d> {
    use baryx::d3::*;
    let mut w = World3d::try_with_config(
        Vec3::new(scene.gravity[0], scene.gravity[1], scene.gravity[2]),
        SolverConfig {
            enable_sleeping: scene.enable_sleeping,
            ..Default::default()
        },
    )
    .map_err(|e| format!("baryx3d config: {e:?}"))?;

    let mut handles = Vec::with_capacity(scene.bodies.len());
    for b in &scene.bodies {
        let p = Vec3::new(b.pos[0], b.pos[1], b.pos[2]);
        let mut desc = if b.is_static {
            BodyDesc3d::static_at(p)
        } else {
            BodyDesc3d::dynamic_at(p)
        };
        desc.rotation = Quat::from_xyzw(b.rot[0], b.rot[1], b.rot[2], b.rot[3]);
        desc.linear_velocity = Vec3::new(b.linvel[0], b.linvel[1], b.linvel[2]);
        desc.angular_velocity = Vec3::new(b.angvel[0], b.angvel[1], b.angvel[2]);
        desc.enable_sleep = b.allow_sleep;
        desc.user_data = u64::from(b.id);
        let id = w
            .create_body(desc)
            .map_err(|e| format!("baryx3d create_body: {e:?}"))?;
        let shape = match &b.shape {
            ShapeSpec3d::Box { half: [x, y, z] } => Shape3d::Box(
                Box3d::try_new(Vec3::new(*x, *y, *z)).map_err(|e| format!("baryx3d box: {e:?}"))?,
            ),
            ShapeSpec3d::Sphere { radius } => {
                Shape3d::Sphere(Sphere3d::try_new(*radius).map_err(|e| format!("{e:?}"))?)
            }
            ShapeSpec3d::Capsule {
                half_height,
                radius,
            } => Shape3d::Capsule(
                Capsule3d::try_vertical(*half_height, *radius).map_err(|e| format!("{e:?}"))?,
            ),
            ShapeSpec3d::Cylinder {
                half_height,
                radius,
            } => Shape3d::Cylinder(
                Cylinder3d::try_new(*half_height, *radius).map_err(|e| format!("{e:?}"))?,
            ),
            ShapeSpec3d::ConvexHull { vertices } => {
                let pts: Vec<_> = vertices
                    .iter()
                    .map(|&[x, y, z]| Vec3::new(x, y, z))
                    .collect();
                Shape3d::ConvexHull(
                    ConvexHull3d::try_from_points(&pts, 0.0)
                        .map_err(|e| format!("baryx3d hull: {e:?}"))?
                        .into(),
                )
            }
            ShapeSpec3d::TriMesh { vertices, indices } => {
                let pts: Vec<_> = vertices
                    .iter()
                    .map(|&[x, y, z]| Vec3::new(x, y, z))
                    .collect();
                Shape3d::TriMesh(
                    TriMesh3d::try_new(pts, indices.clone())
                        .map_err(|e| format!("baryx3d trimesh: {e:?}"))?
                        .into(),
                )
            }
        };
        let mut sd = ShapeDesc3d::new(shape);
        sd.friction = b.friction;
        sd.restitution = b.restitution;
        sd.density = if b.is_static {
            1.0
        } else {
            b.mass / b.shape.volume()
        };
        w.attach_shape(id, sd)
            .map_err(|e| format!("baryx3d attach_shape: {e:?}"))?;
        handles.push(id);
    }

    let mut max_ke = 0.0f32;
    for _ in 0..scene.ticks {
        w.step(DT).map_err(|e| format!("baryx3d step: {e:?}"))?;
        if !w.events().quarantined.is_empty() {
            return Err("baryx3d quarantined a body".into());
        }
        let mut step_ke = 0.0f32;
        for (spec, &id) in scene.bodies.iter().zip(&handles) {
            if !spec.is_static {
                let (v, a) = w.body_velocity(id).ok_or("baryx3d missing velocity")?;
                step_ke += approx_ke_3d(spec, [v.x, v.y, v.z], [a.x, a.y, a.z]);
            }
        }
        max_ke = max_f32(max_ke, step_ke);
    }

    let mut query_hits = Vec::with_capacity(scene.queries.len());
    if !scene.queries.is_empty() {
        let _ = w
            .sync_queries()
            .map_err(|e| format!("sync_queries: {e:?}"))?;
        for q in &scene.queries {
            let hit = match q {
                QuerySpec3d::Raycast { origin, dir, max_t } => w
                    .cast_ray(
                        Ray3d {
                            origin: Vec3::new(origin[0], origin[1], origin[2]),
                            dir: Vec3::new(dir[0], dir[1], dir[2]),
                            max_t: *max_t,
                        },
                        QueryFilter3d::ALL,
                    )
                    .map_err(|e| format!("baryx3d cast_ray: {e:?}"))?
                    .map(|h| h.t as f32),
                QuerySpec3d::CapsuleSweep {
                    origin,
                    dir,
                    max_t,
                    half_height,
                    radius,
                } => {
                    let cap = Shape3d::Capsule(
                        Capsule3d::try_vertical(*half_height, *radius)
                            .map_err(|e| format!("{e:?}"))?,
                    );
                    let tf = Transform3 {
                        p: Vec3::new(origin[0], origin[1], origin[2]),
                        q: Quat::IDENTITY,
                    };
                    let d = Vec3::new(dir[0], dir[1], dir[2]) * *max_t;
                    w.cast_shape(&cap, tf, d, QueryFilter3d::ALL)
                        .map_err(|e| format!("baryx3d cast_shape: {e:?}"))?
                        .map(|h| h.fraction * *max_t)
                }
            };
            query_hits.push(hit);
        }
    }

    let mut bodies = Vec::with_capacity(scene.bodies.len());
    for (spec, &id) in scene.bodies.iter().zip(&handles) {
        let tf = w.body_transform(id).ok_or("baryx3d missing transform")?;
        let (v, a) = w.body_velocity(id).ok_or("baryx3d missing velocity")?;
        let awake = w.is_body_awake(id).ok_or("baryx3d missing awake")?;
        bodies.push(BodyState3d {
            id: spec.id,
            pos: [tf.p.x, tf.p.y, tf.p.z],
            rot: [tf.q.x, tf.q.y, tf.q.z, tf.q.w],
            linvel: [v.x, v.y, v.z],
            angvel: [a.x, a.y, a.z],
            awake,
        });
    }

    Ok(RunOutcome3d {
        engine: "baryx3d".into(),
        bodies,
        query_hits,
        max_ke,
    })
}

/// Execute a 2D differential scene on **Baryx 2D**.
pub fn run_baryx_2d(scene: &Scene2d) -> EngineResult<RunOutcome2d> {
    use baryx::d2::*;
    let mut w = World2d::try_with_config(
        Vec2::new(scene.gravity[0], scene.gravity[1]),
        SolverConfig {
            enable_sleeping: scene.enable_sleeping,
            ..Default::default()
        },
    )
    .map_err(|e| format!("baryx2d config: {e:?}"))?;

    let mut handles = Vec::with_capacity(scene.bodies.len());
    for b in &scene.bodies {
        let p = Vec2::new(b.pos[0], b.pos[1]);
        let mut desc = if b.is_static {
            BodyDesc2d::static_at(p)
        } else {
            BodyDesc2d::dynamic_at(p)
        };
        desc.rotation = Rot2 {
            cos: b.rot[0],
            sin: b.rot[1],
        };
        desc.linear_velocity = Vec2::new(b.linvel[0], b.linvel[1]);
        desc.angular_velocity = b.angvel;
        desc.enable_sleep = b.allow_sleep;
        desc.user_data = u64::from(b.id);
        let id = w
            .create_body(desc)
            .map_err(|e| format!("baryx2d create_body: {e:?}"))?;
        let shape = match &b.shape {
            ShapeSpec2d::Box { half: [x, y] } => {
                Shape2d::Box(Box2d::try_new(Vec2::new(*x, *y)).map_err(|e| format!("{e:?}"))?)
            }
            ShapeSpec2d::Circle { radius } => {
                Shape2d::Circle(Circle2d::try_new(*radius).map_err(|e| format!("{e:?}"))?)
            }
            ShapeSpec2d::Capsule {
                half_height,
                radius,
            } => Shape2d::Capsule(
                Capsule2d::try_vertical(*half_height, *radius).map_err(|e| format!("{e:?}"))?,
            ),
            ShapeSpec2d::ConvexPolygon { vertices } => {
                let pts: Vec<_> = vertices.iter().map(|&[x, y]| Vec2::new(x, y)).collect();
                Shape2d::Polygon(
                    ConvexPolygon2d::try_from_points(&pts, 0.0)
                        .map_err(|e| format!("baryx2d poly: {e:?}"))?,
                )
            }
        };
        let mut sd = ShapeDesc2d::new(shape);
        sd.friction = b.friction;
        sd.restitution = b.restitution;
        sd.density = if b.is_static {
            1.0
        } else {
            b.mass / b.shape.area()
        };
        w.attach_shape(id, sd)
            .map_err(|e| format!("baryx2d attach_shape: {e:?}"))?;
        handles.push(id);
    }

    let mut max_ke = 0.0f32;
    for _ in 0..scene.ticks {
        w.step_with_scheduler(DT, &InlineScheduler)
            .map_err(|e| format!("baryx2d step: {e:?}"))?;
        if !w.events().quarantined.is_empty() {
            return Err("baryx2d quarantined a body".into());
        }
        let mut step_ke = 0.0f32;
        for (spec, &id) in scene.bodies.iter().zip(&handles) {
            if !spec.is_static {
                let (v, a) = w.body_velocity(id).ok_or("baryx2d missing velocity")?;
                step_ke += approx_ke_2d(spec, [v.x, v.y], a);
            }
        }
        max_ke = max_f32(max_ke, step_ke);
    }

    let mut query_hits = Vec::with_capacity(scene.queries.len());
    if !scene.queries.is_empty() {
        w.sync_queries().unwrap();
        for q in &scene.queries {
            let hit = match q {
                QuerySpec2d::Raycast { origin, dir, max_t } => w
                    .cast_ray(
                        Ray2d {
                            origin: Vec2::new(origin[0], origin[1]),
                            dir: Vec2::new(dir[0], dir[1]),
                            max_t: *max_t,
                        },
                        QueryFilter2d::ALL,
                    )
                    .map_err(|e| format!("baryx2d cast_ray: {e:?}"))?
                    .map(|h| h.t as f32),
                QuerySpec2d::CircleSweep {
                    origin,
                    dir,
                    max_t,
                    radius,
                } => {
                    let circ =
                        Shape2d::Circle(Circle2d::try_new(*radius).map_err(|e| format!("{e:?}"))?);
                    let tf = Transform2 {
                        p: Vec2::new(origin[0], origin[1]),
                        q: Rot2::IDENTITY,
                    };
                    let d = Vec2::new(dir[0], dir[1]) * *max_t;
                    w.cast_shape(&circ, tf, d, QueryFilter2d::ALL)
                        .map_err(|e| format!("baryx2d cast_shape: {e:?}"))?
                        .map(|h| h.fraction * *max_t)
                }
            };
            query_hits.push(hit);
        }
    }

    let mut bodies = Vec::with_capacity(scene.bodies.len());
    for (spec, &id) in scene.bodies.iter().zip(&handles) {
        let tf = w.body_transform(id).ok_or("baryx2d missing transform")?;
        let (v, a) = w.body_velocity(id).ok_or("baryx2d missing velocity")?;
        let awake = w.is_body_awake(id).ok_or("baryx2d missing awake")?;
        bodies.push(BodyState2d {
            id: spec.id,
            pos: [tf.p.x, tf.p.y],
            rot: [tf.q.cos, tf.q.sin],
            linvel: [v.x, v.y],
            angvel: a,
            awake,
        });
    }

    Ok(RunOutcome2d {
        engine: "baryx2d".into(),
        bodies,
        query_hits,
        max_ke,
    })
}

/// Execute a 3D differential scene on **Rapier3D 0.36.1** (compiled into `bench/compare`).
pub fn run_rapier_3d(scene: &Scene3d) -> EngineResult<RunOutcome3d> {
    use rapier3d::{parry::query::ShapeCastOptions, prelude::*};
    let mut world = PhysicsWorld::new();
    world.gravity = Vector::from_array(scene.gravity);
    world.integration_parameters.dt = DT;

    let mut handles = Vec::with_capacity(scene.bodies.len());
    for b in &scene.bodies {
        let builder = if b.is_static {
            RigidBodyBuilder::fixed()
        } else {
            RigidBodyBuilder::dynamic()
        };
        let pose = Pose::from_parts(Vector::from_array(b.pos), Rotation::from_array(b.rot));
        let id = world.insert_body(
            builder
                .pose(pose)
                .linvel(Vector::from_array(b.linvel))
                .angvel(Vector::from_array(b.angvel))
                .user_data(u128::from(b.id))
                .can_sleep(scene.enable_sleeping && b.allow_sleep),
        );
        let shape = match &b.shape {
            ShapeSpec3d::Box { half } => SharedShape::new(Cuboid::new(Vector::from_array(*half))),
            ShapeSpec3d::Sphere { radius } => SharedShape::ball(*radius),
            ShapeSpec3d::Capsule {
                half_height,
                radius,
            } => SharedShape::capsule_y(*half_height, *radius),
            ShapeSpec3d::Cylinder {
                half_height,
                radius,
            } => SharedShape::cylinder(*half_height, *radius),
            ShapeSpec3d::ConvexHull { vertices } => {
                let pts: Vec<_> = vertices.iter().copied().map(Vector::from_array).collect();
                SharedShape::convex_hull(&pts).ok_or("rapier3d convex_hull cooking failed")?
            }
            ShapeSpec3d::TriMesh { vertices, indices } => {
                let pts: Vec<_> = vertices.iter().copied().map(Vector::from_array).collect();
                SharedShape::trimesh(pts, indices.clone())
                    .map_err(|_| "rapier3d trimesh cooking failed")?
            }
        };
        let density = if b.is_static {
            1.0
        } else {
            b.mass / b.shape.volume()
        };
        world.insert_collider(
            ColliderBuilder::new(shape)
                .user_data(u128::from(b.id))
                .friction(b.friction)
                .restitution(b.restitution)
                .density(density),
            Some(id),
        );
        handles.push(id);
    }

    let mut max_ke = 0.0f32;
    for _ in 0..scene.ticks {
        world.step();
        if !world.quarantine().is_empty() {
            return Err("rapier3d quarantined a body".into());
        }
        let mut step_ke = 0.0f32;
        for (spec, &id) in scene.bodies.iter().zip(&handles) {
            if !spec.is_static {
                let rb = world.bodies.get(id).ok_or("rapier3d missing body")?;
                step_ke += approx_ke_3d(spec, rb.linvel().to_array(), rb.angvel().to_array());
            }
        }
        max_ke = max_f32(max_ke, step_ke);
    }

    let mut query_hits = Vec::with_capacity(scene.queries.len());
    if !scene.queries.is_empty() {
        world.detect_collisions(&(), &());
        let pipeline = world.query_pipeline();
        for q in &scene.queries {
            let hit = match q {
                QuerySpec3d::Raycast { origin, dir, max_t } => pipeline
                    .cast_ray(
                        &Ray::new(Vector::from_array(*origin), Vector::from_array(*dir)),
                        *max_t,
                        true,
                    )
                    .map(|(_, t)| t),
                QuerySpec3d::CapsuleSweep {
                    origin,
                    dir,
                    max_t,
                    half_height,
                    radius,
                } => {
                    let cap = Capsule::new_y(*half_height, *radius);
                    let tf = Pose::from_translation(Vector::from_array(*origin));
                    pipeline
                        .cast_shape(
                            &tf,
                            Vector::from_array(*dir),
                            &cap,
                            ShapeCastOptions::with_max_time_of_impact(*max_t),
                        )
                        .map(|(_, hit)| hit.time_of_impact)
                }
            };
            query_hits.push(hit);
        }
    }

    let mut bodies = Vec::with_capacity(scene.bodies.len());
    for (spec, &id) in scene.bodies.iter().zip(&handles) {
        let rb = world.bodies.get(id).ok_or("rapier3d missing body")?;
        bodies.push(BodyState3d {
            id: spec.id,
            pos: rb.translation().to_array(),
            rot: rb.rotation().to_array(),
            linvel: rb.linvel().to_array(),
            angvel: rb.angvel().to_array(),
            awake: !rb.is_sleeping(),
        });
    }

    Ok(RunOutcome3d {
        engine: "rapier3d".into(),
        bodies,
        query_hits,
        max_ke,
    })
}

/// Execute a 2D differential scene on **Rapier2D 0.36.1** (compiled into `bench/compare`).
pub fn run_rapier_2d(scene: &Scene2d) -> EngineResult<RunOutcome2d> {
    use rapier2d::{parry::query::ShapeCastOptions, prelude::*};
    let mut world = PhysicsWorld::new();
    world.gravity = Vector::new(scene.gravity[0], scene.gravity[1]);
    world.integration_parameters.dt = DT;

    let mut handles = Vec::with_capacity(scene.bodies.len());
    for b in &scene.bodies {
        let builder = if b.is_static {
            RigidBodyBuilder::fixed()
        } else {
            RigidBodyBuilder::dynamic()
        };
        let pose = Pose::from_parts(
            Vector::new(b.pos[0], b.pos[1]),
            Rotation::from_cos_sin_unchecked(b.rot[0], b.rot[1]),
        );
        let id = world.insert_body(
            builder
                .pose(pose)
                .linvel(Vector::new(b.linvel[0], b.linvel[1]))
                .angvel(b.angvel)
                .user_data(u128::from(b.id))
                .can_sleep(scene.enable_sleeping && b.allow_sleep),
        );
        let shape = match &b.shape {
            ShapeSpec2d::Box { half: [hx, hy] } => {
                SharedShape::new(Cuboid::new(Vector::new(*hx, *hy)))
            }
            ShapeSpec2d::Circle { radius } => SharedShape::ball(*radius),
            ShapeSpec2d::Capsule {
                half_height,
                radius,
            } => SharedShape::capsule_y(*half_height, *radius),
            ShapeSpec2d::ConvexPolygon { vertices } => {
                let pts: Vec<_> = vertices.iter().map(|&[x, y]| Vector::new(x, y)).collect();
                SharedShape::convex_hull(&pts).ok_or("rapier2d convex_hull cooking failed")?
            }
        };
        let density = if b.is_static {
            1.0
        } else {
            b.mass / b.shape.area()
        };
        world.insert_collider(
            ColliderBuilder::new(shape)
                .user_data(u128::from(b.id))
                .friction(b.friction)
                .restitution(b.restitution)
                .density(density),
            Some(id),
        );
        handles.push(id);
    }

    let mut max_ke = 0.0f32;
    for _ in 0..scene.ticks {
        world.step();
        if !world.quarantine().is_empty() {
            return Err("rapier2d quarantined a body".into());
        }
        let mut step_ke = 0.0f32;
        for (spec, &id) in scene.bodies.iter().zip(&handles) {
            if !spec.is_static {
                let rb = world.bodies.get(id).ok_or("rapier2d missing body")?;
                let v = rb.linvel();
                step_ke += approx_ke_2d(spec, [v.x, v.y], rb.angvel());
            }
        }
        max_ke = max_f32(max_ke, step_ke);
    }

    let mut query_hits = Vec::with_capacity(scene.queries.len());
    if !scene.queries.is_empty() {
        world.detect_collisions(&(), &());
        let pipeline = world.query_pipeline();
        for q in &scene.queries {
            let hit = match q {
                QuerySpec2d::Raycast { origin, dir, max_t } => pipeline
                    .cast_ray(
                        &Ray::new(
                            Vector::new(origin[0], origin[1]),
                            Vector::new(dir[0], dir[1]),
                        ),
                        *max_t,
                        true,
                    )
                    .map(|(_, t)| t),
                QuerySpec2d::CircleSweep {
                    origin,
                    dir,
                    max_t,
                    radius,
                } => {
                    let ball = Ball::new(*radius);
                    let tf = Pose::from_translation(Vector::new(origin[0], origin[1]));
                    pipeline
                        .cast_shape(
                            &tf,
                            Vector::new(dir[0], dir[1]),
                            &ball,
                            ShapeCastOptions::with_max_time_of_impact(*max_t),
                        )
                        .map(|(_, hit)| hit.time_of_impact)
                }
            };
            query_hits.push(hit);
        }
    }

    let mut bodies = Vec::with_capacity(scene.bodies.len());
    for (spec, &id) in scene.bodies.iter().zip(&handles) {
        let rb = world.bodies.get(id).ok_or("rapier2d missing body")?;
        let t = rb.translation();
        let r = rb.rotation();
        let v = rb.linvel();
        bodies.push(BodyState2d {
            id: spec.id,
            pos: [t.x, t.y],
            rot: [r.re, r.im],
            linvel: [v.x, v.y],
            angvel: rb.angvel(),
            awake: !rb.is_sleeping(),
        });
    }

    Ok(RunOutcome2d {
        engine: "rapier2d".into(),
        bodies,
        query_hits,
        max_ke,
    })
}

/// Execute a 3D differential scene on an external native **Jolt 5.7.0** binary (`jolt_bench --diff-worker`).
pub fn run_jolt_native_3d(bin: &Path, scene: &Scene3d) -> EngineResult<RunOutcome3d> {
    let mut input = String::new();
    input.push_str(&format!(
        "SCENE3D {} {} {} {} {} {} {}\n",
        scene.ticks,
        u32::from(scene.enable_sleeping),
        scene.gravity[0],
        scene.gravity[1],
        scene.gravity[2],
        scene.bodies.len(),
        scene.queries.len()
    ));
    for b in &scene.bodies {
        let shape_line = match &b.shape {
            ShapeSpec3d::Box { half: [x, y, z] } => format!("BOX {x} {y} {z}"),
            ShapeSpec3d::Sphere { radius } => format!("SPHERE {radius}"),
            ShapeSpec3d::Capsule {
                half_height,
                radius,
            } => format!("CAPSULE {half_height} {radius}"),
            ShapeSpec3d::Cylinder {
                half_height,
                radius,
            } => format!("CYLINDER {half_height} {radius}"),
            ShapeSpec3d::ConvexHull { vertices } => {
                let mut s = format!("HULL {}", vertices.len());
                for &[x, y, z] in vertices {
                    s.push_str(&format!(" {x} {y} {z}"));
                }
                s
            }
            ShapeSpec3d::TriMesh { vertices, indices } => {
                let mut s = format!("MESH {} {}", vertices.len(), indices.len());
                for &[x, y, z] in vertices {
                    s.push_str(&format!(" {x} {y} {z}"));
                }
                for &[a, b, c] in indices {
                    s.push_str(&format!(" {a} {b} {c}"));
                }
                s
            }
        };
        input.push_str(&format!(
            "BODY {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {}\n",
            b.id,
            u32::from(b.is_static),
            u32::from(b.allow_sleep),
            b.pos[0],
            b.pos[1],
            b.pos[2],
            b.rot[0],
            b.rot[1],
            b.rot[2],
            b.rot[3],
            b.linvel[0],
            b.linvel[1],
            b.linvel[2],
            b.angvel[0],
            b.angvel[1],
            b.angvel[2],
            b.mass,
            b.friction,
            b.restitution,
            shape_line
        ));
    }
    for q in &scene.queries {
        match q {
            QuerySpec3d::Raycast { origin, dir, max_t } => input.push_str(&format!(
                "RAY {} {} {} {} {} {} {}\n",
                origin[0], origin[1], origin[2], dir[0], dir[1], dir[2], max_t
            )),
            QuerySpec3d::CapsuleSweep {
                origin,
                dir,
                max_t,
                half_height,
                radius,
            } => input.push_str(&format!(
                "CSWEEP {} {} {} {} {} {} {} {} {}\n",
                origin[0], origin[1], origin[2], dir[0], dir[1], dir[2], max_t, half_height, radius
            )),
        }
    }

    let mut child = Command::new(bin)
        .arg("--diff-worker")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn jolt worker {}: {e}", bin.display()))?;
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .map_err(|e| format!("write jolt stdin: {e}"))?;
    let out = child
        .wait_with_output()
        .map_err(|e| format!("wait jolt worker: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "jolt worker failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let text = String::from_utf8(out.stdout).map_err(|e| format!("jolt utf8: {e}"))?;
    let mut bodies = Vec::with_capacity(scene.bodies.len());
    let mut query_hits = Vec::with_capacity(scene.queries.len());
    let mut max_ke = 0.0f32;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("STATE") => {
                let f = |p: &mut std::str::SplitWhitespace<'_>| -> EngineResult<f32> {
                    p.next()
                        .ok_or_else(|| "jolt truncated STATE".to_string())?
                        .parse::<f32>()
                        .map_err(|e| format!("jolt float parse: {e}"))
                };
                let id: u32 = parts
                    .next()
                    .ok_or("jolt STATE id")?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
                let pos = [f(&mut parts)?, f(&mut parts)?, f(&mut parts)?];
                let rot = [
                    f(&mut parts)?,
                    f(&mut parts)?,
                    f(&mut parts)?,
                    f(&mut parts)?,
                ];
                let linvel = [f(&mut parts)?, f(&mut parts)?, f(&mut parts)?];
                let angvel = [f(&mut parts)?, f(&mut parts)?, f(&mut parts)?];
                let awake: u32 = parts
                    .next()
                    .ok_or("jolt STATE awake")?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
                bodies.push(BodyState3d {
                    id,
                    pos,
                    rot,
                    linvel,
                    angvel,
                    awake: awake != 0,
                });
            }
            Some("HIT") => {
                let d: f32 = parts
                    .next()
                    .ok_or("jolt HIT val")?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
                query_hits.push(if d < 0.0 { None } else { Some(d) });
            }
            Some("MAXKE") => {
                max_ke = parts
                    .next()
                    .ok_or("jolt MAXKE val")?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
            }
            _ => {}
        }
    }
    if bodies.len() != scene.bodies.len() || query_hits.len() != scene.queries.len() {
        return Err(format!(
            "jolt worker count mismatch: bodies {}/{}, queries {}/{}",
            bodies.len(),
            scene.bodies.len(),
            query_hits.len(),
            scene.queries.len()
        ));
    }
    // If worker didn't emit MAXKE, fall back to final KE.
    if max_ke == 0.0 {
        for (spec, st) in scene.bodies.iter().zip(&bodies) {
            max_ke += approx_ke_3d(spec, st.linvel, st.angvel);
        }
    }
    Ok(RunOutcome3d {
        engine: "jolt".into(),
        bodies,
        query_hits,
        max_ke,
    })
}

/// Execute a 2D differential scene on an external native **Box2D 3.3.0** binary (`box2d_bench --diff-worker`).
pub fn run_box2d_native_2d(bin: &Path, scene: &Scene2d) -> EngineResult<RunOutcome2d> {
    let mut input = String::new();
    input.push_str(&format!(
        "SCENE2D {} {} {} {} {} {}\n",
        scene.ticks,
        u32::from(scene.enable_sleeping),
        scene.gravity[0],
        scene.gravity[1],
        scene.bodies.len(),
        scene.queries.len()
    ));
    for b in &scene.bodies {
        let density = if b.is_static {
            1.0
        } else {
            b.mass / b.shape.area()
        };
        let shape_line = match &b.shape {
            ShapeSpec2d::Box { half: [x, y] } => format!("BOX {x} {y}"),
            ShapeSpec2d::Circle { radius } => format!("CIRCLE {radius}"),
            ShapeSpec2d::Capsule {
                half_height,
                radius,
            } => format!("CAPSULE {half_height} {radius}"),
            ShapeSpec2d::ConvexPolygon { vertices } => {
                let mut s = format!("POLY {}", vertices.len());
                for &[x, y] in vertices {
                    s.push_str(&format!(" {x} {y}"));
                }
                s
            }
        };
        input.push_str(&format!(
            "BODY {} {} {} {} {} {} {} {} {} {} {} {} {} {}\n",
            b.id,
            u32::from(b.is_static),
            u32::from(b.allow_sleep),
            b.pos[0],
            b.pos[1],
            b.rot[0],
            b.rot[1],
            b.linvel[0],
            b.linvel[1],
            b.angvel,
            density,
            b.friction,
            b.restitution,
            shape_line
        ));
    }
    for q in &scene.queries {
        match q {
            QuerySpec2d::Raycast { origin, dir, max_t } => input.push_str(&format!(
                "RAY {} {} {} {} {}\n",
                origin[0], origin[1], dir[0], dir[1], max_t
            )),
            QuerySpec2d::CircleSweep {
                origin,
                dir,
                max_t,
                radius,
            } => input.push_str(&format!(
                "CSWEEP {} {} {} {} {} {}\n",
                origin[0], origin[1], dir[0], dir[1], max_t, radius
            )),
        }
    }

    let mut child = Command::new(bin)
        .arg("--diff-worker")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn box2d worker {}: {e}", bin.display()))?;
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .map_err(|e| format!("write box2d stdin: {e}"))?;
    let out = child
        .wait_with_output()
        .map_err(|e| format!("wait box2d worker: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "box2d worker failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let text = String::from_utf8(out.stdout).map_err(|e| format!("box2d utf8: {e}"))?;
    let mut bodies = Vec::with_capacity(scene.bodies.len());
    let mut query_hits = Vec::with_capacity(scene.queries.len());
    let mut max_ke = 0.0f32;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("STATE") => {
                let f = |p: &mut std::str::SplitWhitespace<'_>| -> EngineResult<f32> {
                    p.next()
                        .ok_or_else(|| "box2d truncated STATE".to_string())?
                        .parse::<f32>()
                        .map_err(|e| format!("box2d float parse: {e}"))
                };
                let id: u32 = parts
                    .next()
                    .ok_or("box2d STATE id")?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
                let pos = [f(&mut parts)?, f(&mut parts)?];
                let rot = [f(&mut parts)?, f(&mut parts)?];
                let linvel = [f(&mut parts)?, f(&mut parts)?];
                let angvel = f(&mut parts)?;
                let awake: u32 = parts
                    .next()
                    .ok_or("box2d STATE awake")?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
                bodies.push(BodyState2d {
                    id,
                    pos,
                    rot,
                    linvel,
                    angvel,
                    awake: awake != 0,
                });
            }
            Some("HIT") => {
                let d: f32 = parts
                    .next()
                    .ok_or("box2d HIT val")?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
                query_hits.push(if d < 0.0 { None } else { Some(d) });
            }
            Some("MAXKE") => {
                max_ke = parts
                    .next()
                    .ok_or("box2d MAXKE val")?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
            }
            _ => {}
        }
    }
    if bodies.len() != scene.bodies.len() || query_hits.len() != scene.queries.len() {
        return Err(format!(
            "box2d worker count mismatch: bodies {}/{}, queries {}/{}",
            bodies.len(),
            scene.bodies.len(),
            query_hits.len(),
            scene.queries.len()
        ));
    }
    if max_ke == 0.0 {
        for (spec, st) in scene.bodies.iter().zip(&bodies) {
            max_ke += approx_ke_2d(spec, st.linvel, st.angvel);
        }
    }
    Ok(RunOutcome2d {
        engine: "box2d".into(),
        bodies,
        query_hits,
        max_ke,
    })
}
