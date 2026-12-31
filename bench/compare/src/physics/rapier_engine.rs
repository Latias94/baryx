use super::protocol as p;

pub fn build(f: &p::Fixture, t: u32) -> p::Result<Box<dyn p::Engine>> {
    if f.dimension == 3 {
        d3::build(f, t)
    } else {
        d2::build(f, t)
    }
}
fn joint3(j: &p::Joint) -> rapier3d::prelude::GenericJoint {
    use rapier3d::prelude::*;
    let a = Vector::from_array(j.anchor_a);
    let b = Vector::from_array(j.anchor_b);
    if j.kind == p::REVOLUTE {
        let mut hinge = RevoluteJointBuilder::new(Vector::from_array(j.axis))
            .local_anchor1(a)
            .local_anchor2(b)
            .contacts_enabled(j.collide != 0);
        if j.enable_limit != 0 {
            hinge = hinge.limits([j.lower_limit, j.upper_limit]);
        }
        hinge.into()
    } else {
        SphericalJointBuilder::new()
            .local_anchor1(a)
            .local_anchor2(b)
            .contacts_enabled(j.collide != 0)
            .into()
    }
}
fn joint2(j: &p::Joint) -> rapier2d::prelude::GenericJoint {
    use rapier2d::prelude::*;
    let mut hinge = RevoluteJointBuilder::new()
        .local_anchor1(Vector::new(j.anchor_a[0], j.anchor_a[1]))
        .local_anchor2(Vector::new(j.anchor_b[0], j.anchor_b[1]))
        .contacts_enabled(j.collide != 0);
    if j.enable_limit != 0 {
        hinge = hinge.limits([j.lower_limit, j.upper_limit]);
    }
    hinge.into()
}
macro_rules! adapter {
    ($module:ident,$rapier:ident,$vec:expr,$array:expr,$rot:expr,$outrot:expr,$ang:expr,$outang:expr,$joint:ident) => {
        mod $module {
            use super::p;
            use $rapier::{parry::query::ShapeCastOptions, prelude::*};
            fn vector(v: [f32; 3]) -> Vector {
                ($vec)(v)
            }
            fn pose(t: p::Pose) -> Pose {
                Pose::from_parts(vector(t.position), ($rot)(t.rotation))
            }
            fn add(w: &mut PhysicsWorld, d: &p::Body) -> p::Result<RigidBodyHandle> {
                let builder = match d.body_type {
                    p::STATIC => RigidBodyBuilder::fixed(),
                    p::KINEMATIC => RigidBodyBuilder::kinematic_position_based(),
                    _ => RigidBodyBuilder::dynamic(),
                };
                let id = w.insert_body(
                    builder
                        .pose(pose(d.pose))
                        .linvel(vector(d.linear))
                        .angvel(($ang)(d.angular))
                        .user_data(d.id.into())
                        .can_sleep(d.start_asleep != 0)
                        .sleeping(d.start_asleep != 0)
                        .ccd_enabled(d.is_bullet != 0),
                );
                for g in d.shapes() {
                    let [x, y, _] = g.half;
                    let shape = match g.kind {
                        p::BOX => SharedShape::new(Cuboid::new(vector(g.half))),
                        p::SPHERE => SharedShape::ball(x),
                        p::CAPSULE => SharedShape::capsule_y(y, x),
                        p::HULL | p::MESH => {
                            let points: Vec<_> = g.vertices().iter().copied().map(vector).collect();
                            if g.kind == p::HULL {
                                SharedShape::convex_hull(&points).ok_or("hull cooking failed")?
                            } else {
                                SharedShape::trimesh(points, g.indices().to_vec())
                                    .map_err(|_| "mesh cooking failed")?
                            }
                        }
                        _ => return Err("missing: unsupported shape".into()),
                    };
                    let groups = InteractionGroups::new(
                        Group::from_bits_retain(d.group),
                        Group::from_bits_retain(d.mask),
                        Default::default(),
                    );
                    w.insert_collider(
                        ColliderBuilder::new(shape)
                            .translation(vector(g.offset))
                            .user_data(d.id.into())
                            .friction(d.friction)
                            .restitution(d.restitution)
                            .density(d.density)
                            .collision_groups(groups),
                        Some(id),
                    );
                }
                Ok(id)
            }
            pub fn build(f: &p::Fixture, t: u32) -> p::Result<Box<dyn p::Engine>> {
                #[cfg(not(feature = "parallel"))]
                if t > 1 {
                    return Err("missing: Rapier parallel feature disabled".into());
                }
                let mut world = PhysicsWorld::new();
                if f.preset == p::MATCHED {
                    world.integration_parameters.num_solver_iterations = 8;
                    world.integration_parameters.num_internal_pgs_iterations = 2;
                }
                world.gravity = Vector::Y * f.gravity;
                let ids = f
                    .bodies()
                    .iter()
                    .map(|d| add(&mut world, d))
                    .collect::<p::Result<Vec<_>>>()?;
                for j in f.joints() {
                    let (a, b) = (ids[j.a as usize], ids[j.b as usize]);
                    let joint = super::$joint(j);
                    match f.joint_model {
                        p::RIGID => {
                            world.impulse_joints.insert(a, b, joint, f.sleeping == 0);
                        }
                        p::REDUCED => {
                            world
                                .multibody_joints
                                .insert(a, b, joint, true)
                                .ok_or("multibody joint rejected")?;
                        }
                        _ => return Err("missing: unknown joint model".into()),
                    }
                }
                #[cfg(feature = "parallel")]
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(t as usize)
                    .build()?;
                if f.queries.kind != 0 && f.bodies().iter().all(|b| b.body_type == p::STATIC) {
                    world.detect_collisions(&(), &());
                }
                Ok(Box::new(Rapier {
                    world,
                    ids,
                    #[cfg(feature = "parallel")]
                    pool,
                }))
            }
            struct Rapier {
                world: PhysicsWorld,
                ids: Vec<RigidBodyHandle>,
                #[cfg(feature = "parallel")]
                pool: rayon::ThreadPool,
            }
            impl p::Engine for Rapier {
                fn step(&mut self, dt: f32) -> p::Result {
                    self.world.integration_parameters.dt = dt;
                    #[cfg(feature = "parallel")]
                    self.pool.install(|| self.world.step());
                    #[cfg(not(feature = "parallel"))]
                    self.world.step();
                    if !self.world.quarantine().is_empty() {
                        return Err("Rapier quarantine".into());
                    }
                    Ok(())
                }
                fn read(&mut self, out: &mut [p::State]) -> p::Result {
                    if self.world.bodies.len() != out.len() {
                        return Err("live count mismatch".into());
                    }
                    for (&id, s) in self.ids.iter().zip(out) {
                        let b = self
                            .world
                            .bodies
                            .get(id)
                            .filter(|b| b.is_enabled())
                            .ok_or("body missing")?;
                        *s = p::State {
                            pose: p::Pose {
                                position: ($array)(b.translation()),
                                rotation: ($outrot)(b.rotation()),
                            },
                            linear: ($array)(b.linvel()),
                            angular: ($outang)(b.angvel()),
                            id: b.user_data as u32,
                            awake: (!b.is_sleeping()).into(),
                        };
                    }
                    Ok(())
                }
                fn command(&mut self, c: &p::Command) -> p::Result {
                    let first = c.first as usize;
                    match c.kind {
                        p::TARGET => self.world.bodies[self.ids[first]]
                            .set_next_kinematic_position(pose(c.target)),
                        p::DESTROY => {
                            for &id in &self.ids[first..first + c.count as usize] {
                                self.world.remove_body(id).ok_or("destroy failed")?;
                            }
                        }
                        p::APPLY_IMPULSE => {
                            for &id in &self.ids[first..first + c.count as usize] {
                                self.world.bodies[id].apply_impulse(vector(c.impulse), true);
                            }
                        }
                        p::CREATE => {
                            for (i, d) in c.bodies().iter().enumerate() {
                                self.ids[first + i] = add(&mut self.world, d)?;
                            }
                        }
                        _ => return Err("unknown tick command".into()),
                    }
                    Ok(())
                }
                fn query(&mut self, b: &p::Batch, hits: &mut [p::Hit]) -> p::Result {
                    let pipeline = self.world.query_pipeline();
                    for (q, h) in b.items().iter().zip(hits) {
                        let origin = vector(q.origin);
                        let dir = vector(q.direction);
                        let tf = Pose::from_translation(origin);
                        match b.kind {
                            p::RAY => {
                                h.distance = pipeline
                                    .cast_ray(&Ray::new(origin, dir), q.length, true)
                                    .map_or(-1., |(_, t)| t)
                            }
                            p::SWEEP => {
                                let cap = Capsule::new_y(q.half[1], q.half[0]);
                                h.distance = pipeline
                                    .cast_shape(
                                        &tf,
                                        dir,
                                        &cap,
                                        ShapeCastOptions::with_max_time_of_impact(q.length),
                                    )
                                    .map_or(-1., |(_, hit)| hit.time_of_impact);
                            }
                            _ => {
                                let cuboid = Cuboid::new(vector(q.half));
                                h.collect(
                                    pipeline
                                        .intersect_shape(tf, &cuboid)
                                        .map(|(_, c)| c.user_data as u32),
                                );
                            }
                        }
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
    |v: Vector| v.to_array(),
    Rotation::from_array,
    |q: &Rotation| q.to_array(),
    Vector::from_array,
    |v: Vector| v.to_array(),
    joint3
);
adapter!(
    d2,
    rapier2d,
    |[x, y, _]: [f32; 3]| Vector::new(x, y),
    |v: Vector| [v.x, v.y, 0.],
    |[c, s, _, _]: [f32; 4]| Rotation::from_cos_sin_unchecked(c, s),
    |q: &Rotation| [q.re, q.im, 0., 0.],
    |v: [f32; 3]| v[2],
    |w| [0., 0., w],
    joint2
);
