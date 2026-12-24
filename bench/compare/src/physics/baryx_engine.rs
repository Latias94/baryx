use baryx::d2::geom::{Box2d, Shape2d};
use baryx::d2::{BodyDesc2d, QueryFilter2d, ShapeDesc2d, World2d};
use baryx::d3::{BodyDesc3d, Box3d, QueryFilter3d, Shape3d, ShapeDesc3d, World3d};
use baryx::d3::{InlineScheduler, ResidentThreadPool, SolverConfig, TaskScheduler};
use baryx::foundation::bvh::{Ray2d, Ray3d};
use baryx::foundation::id::BodyId;
use baryx::foundation::math::{Vec2, Vec3};

use super::protocol::{BoxSpec, Engine, Error, FRICTION, GRAVITY, Ray, Scene, State};

fn scheduler(threads: u32) -> Result<Box<dyn TaskScheduler>, Error> {
    if threads == 1 {
        return Ok(Box::new(InlineScheduler));
    }
    let pool = ResidentThreadPool::new(threads as usize);
    if pool.worker_count() != threads as usize {
        return Err("could not start Baryx resident workers".into());
    }
    Ok(Box::new(pool))
}

pub fn build(scene: &Scene, specs: &[BoxSpec], threads: u32) -> Result<Box<dyn Engine>, Error> {
    let scheduler = scheduler(threads)?;
    let config = SolverConfig {
        enable_sleeping: scene.sleeping != 0,
        ..SolverConfig::default()
    };
    let mut ids = Vec::with_capacity(specs.len());
    if scene.dimensions == 3 {
        let mut world = World3d::try_with_config(Vec3::Y * GRAVITY, config)?;
        for spec in specs {
            let [x, y, z] = spec.position;
            let p = Vec3::new(x, y, z);
            let mut body = if spec.fixed() {
                BodyDesc3d::static_at(p)
            } else {
                BodyDesc3d::dynamic_at(p)
            };
            body.enable_sleep = spec.cold();
            let [hx, hy, hz] = spec.half;
            let mut shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(hx, hy, hz))?));
            shape.friction = FRICTION;
            let id = world.create_body(body)?;
            world.attach_shape(id, shape)?;
            ids.push(id);
        }
        if scene.ray_count != 0 {
            world.step_with_scheduler(1.0 / 60.0, scheduler.as_ref())?;
        }
        Ok(Box::new(Baryx {
            world,
            ids,
            scheduler,
        }))
    } else {
        let mut world = World2d::try_with_config(Vec2::Y * GRAVITY, config)?;
        for spec in specs {
            let [x, y, _] = spec.position;
            let p = Vec2::new(x, y);
            let mut body = if spec.fixed() {
                BodyDesc2d::static_at(p)
            } else {
                BodyDesc2d::dynamic_at(p)
            };
            body.enable_sleep = spec.cold();
            let [hx, hy, _] = spec.half;
            let mut shape = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(hx, hy))?));
            shape.friction = FRICTION;
            let id = world.create_body(body)?;
            world.attach_shape(id, shape)?;
            ids.push(id);
        }
        if scene.ray_count != 0 {
            world.step(1.0 / 60.0, scheduler.as_ref())?;
        }
        Ok(Box::new(Baryx {
            world,
            ids,
            scheduler,
        }))
    }
}

struct Baryx<W> {
    world: W,
    ids: Vec<BodyId>,
    scheduler: Box<dyn TaskScheduler>,
}

impl Engine for Baryx<World3d> {
    fn step(&mut self, dt: f32) -> Result<(), Error> {
        self.world
            .step_with_scheduler(dt, self.scheduler.as_ref())?;
        if !self.world.events().quarantined.is_empty() {
            return Err("Baryx quarantined a body".into());
        }
        Ok(())
    }

    fn read(&mut self, states: &mut [State]) {
        for (&id, state) in self.ids.iter().zip(states) {
            if let (Some(pose), Some((linear, angular)), Some(awake)) = (
                self.world.body_transform(id),
                self.world.body_velocity(id),
                self.world.is_body_awake(id),
            ) {
                *state = State {
                    position: [pose.p.x, pose.p.y, pose.p.z],
                    rotation: [pose.q.x, pose.q.y, pose.q.z, pose.q.w],
                    alive_finite: u32::from(linear.is_finite() && angular.is_finite()),
                    awake: awake.into(),
                };
            }
        }
    }

    fn cast(&mut self, rays: &[Ray], distances: &mut [f32]) -> Result<(), Error> {
        for (ray, distance) in rays.iter().zip(distances) {
            let [x, y, z] = ray.origin;
            let [dx, dy, dz] = ray.direction;
            *distance = self
                .world
                .cast_ray(
                    Ray3d {
                        origin: Vec3::new(x, y, z),
                        dir: Vec3::new(dx, dy, dz),
                        max_t: ray.length,
                    },
                    QueryFilter3d::ALL,
                )?
                .map_or(-1.0, |hit| hit.t as f32);
        }
        Ok(())
    }
}

impl Engine for Baryx<World2d> {
    fn step(&mut self, dt: f32) -> Result<(), Error> {
        self.world.step(dt, self.scheduler.as_ref())?;
        if !self.world.events().quarantined.is_empty() {
            return Err("Baryx quarantined a body".into());
        }
        Ok(())
    }

    fn read(&mut self, states: &mut [State]) {
        for (&id, state) in self.ids.iter().zip(states) {
            if let (Some(pose), Some((linear, angular)), Some(awake)) = (
                self.world.body_transform(id),
                self.world.body_velocity(id),
                self.world.is_body_awake(id),
            ) {
                *state = State {
                    position: [pose.p.x, pose.p.y, 0.0],
                    rotation: [pose.q.cos, pose.q.sin, 0.0, 0.0],
                    alive_finite: u32::from(linear.is_finite() && angular.is_finite()),
                    awake: awake.into(),
                };
            }
        }
    }

    fn cast(&mut self, rays: &[Ray], distances: &mut [f32]) -> Result<(), Error> {
        for (ray, distance) in rays.iter().zip(distances) {
            let [x, y, _] = ray.origin;
            let [dx, dy, _] = ray.direction;
            *distance = self
                .world
                .cast_ray(
                    Ray2d {
                        origin: Vec2::new(x, y),
                        dir: Vec2::new(dx, dy),
                        max_t: ray.length,
                    },
                    QueryFilter2d::ALL,
                )
                .map_or(-1.0, |hit| hit.t);
        }
        Ok(())
    }
}
