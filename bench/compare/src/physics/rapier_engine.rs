use super::protocol::{BoxSpec, Engine, Error, FRICTION, GRAVITY, Ray, Scene, State};

pub const MAX_THREADS: u32 = if cfg!(feature = "parallel") { 8 } else { 1 };
pub const LABEL: &str = if cfg!(feature = "simd8") {
    "Rapier 0.36.1 (simd8)"
} else {
    "Rapier 0.36.1 (default SIMD)"
};

pub fn build(scene: &Scene, specs: &[BoxSpec], _: u32) -> Result<Box<dyn Engine>, Error> {
    Ok(if scene.dimensions == 3 {
        d3::build(scene, specs)
    } else {
        d2::build(scene, specs)
    })
}

pub fn with_pool<T: Send>(
    threads: u32,
    run: impl FnOnce() -> Result<T, Error> + Send,
) -> Result<T, Error> {
    #[cfg(feature = "parallel")]
    {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads as usize)
            .build()?
            .install(run)
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = threads;
        run()
    }
}

// Rapier publishes the same world API from dimension-specific crates. Only the
// boundary conversions differ, so keep the simulation options in one adapter.
macro_rules! adapter {
    ($module:ident, $rapier:ident, $vector:expr, $collider:expr, $position:expr, $rotation:expr, $angular_finite:expr) => {
        mod $module {
            use super::*;
            use $rapier::prelude::*;

            pub fn build(scene: &Scene, specs: &[BoxSpec]) -> Box<dyn Engine> {
                let mut world = PhysicsWorld::new();
                world.gravity = Vector::Y * GRAVITY;
                let mut ids = Vec::with_capacity(specs.len());
                for spec in specs {
                    let body = if spec.fixed() {
                        RigidBodyBuilder::fixed()
                    } else {
                        RigidBodyBuilder::dynamic()
                    }
                    .translation(($vector)(spec.position))
                    .can_sleep(spec.cold())
                    .sleeping(spec.cold());
                    let collider = ($collider)(spec.half)
                        .friction(FRICTION)
                        .restitution(0.0)
                        .density(1.0);
                    ids.push(world.insert(body, collider).0);
                }
                if scene.ray_count != 0 {
                    world.detect_collisions(&(), &());
                }
                Box::new(Rapier { world, ids })
            }

            struct Rapier {
                world: PhysicsWorld,
                ids: Vec<RigidBodyHandle>,
            }

            impl Engine for Rapier {
                fn step(&mut self, dt: f32) -> Result<(), Error> {
                    self.world.integration_parameters.dt = dt;
                    self.world.step();
                    if !self.world.quarantine().is_empty() {
                        return Err("Rapier quarantined a body".into());
                    }
                    Ok(())
                }

                fn read(&mut self, states: &mut [State]) {
                    for (&id, state) in self.ids.iter().zip(states) {
                        if let Some(body) = self.world.bodies.get(id) {
                            *state = State {
                                position: ($position)(body.translation()),
                                rotation: ($rotation)(body.rotation()),
                                alive_finite: u32::from(
                                    body.is_enabled()
                                        && body.linvel().is_finite()
                                        && ($angular_finite)(body.angvel()),
                                ),
                                awake: u32::from(!body.is_sleeping()),
                            };
                        }
                    }
                }

                fn cast(
                    &mut self,
                    rays: &[super::Ray],
                    distances: &mut [f32],
                ) -> Result<(), Error> {
                    let query = self.world.query_pipeline();
                    for (ray, distance) in rays.iter().zip(distances) {
                        let query_ray = $rapier::prelude::Ray::new(
                            ($vector)(ray.origin),
                            ($vector)(ray.direction),
                        );
                        *distance = query
                            .cast_ray(&query_ray, ray.length, true)
                            .map_or(-1.0, |(_, t)| t);
                    }
                    Ok(())
                }
            }
        }
    };
}

adapter!(
    d3,
    rapier3d,
    Vector::from_array,
    |[x, y, z]: [f32; 3]| ColliderBuilder::cuboid(x, y, z),
    |p: Vector| p.to_array(),
    |q: &Rotation| q.to_array(),
    |w: Vector| w.is_finite()
);
adapter!(
    d2,
    rapier2d,
    |[x, y, _]: [f32; 3]| Vector::new(x, y),
    |[x, y, _]: [f32; 3]| ColliderBuilder::cuboid(x, y),
    |p: Vector| [p.x, p.y, 0.0],
    |q: &Rotation| [q.re, q.im, 0.0, 0.0],
    f32::is_finite
);
