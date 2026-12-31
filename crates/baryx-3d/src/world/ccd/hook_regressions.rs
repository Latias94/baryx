use super::*;
use ::core::cell::RefCell;

fn cube(half: Vec3) -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half).unwrap()))
}
fn ball(r: f32) -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(r).unwrap()))
}
fn fixed(w: &mut World3d, p: Vec3, shape: ShapeDesc3d) -> ShapeId {
    let body = w.create_body(BodyDesc3d::static_at(p)).unwrap();
    w.attach_shape(body, shape).unwrap()
}
struct Sensor;
impl PhysicsHooks3d for Sensor {
    fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
        c.mode = ContactResponseMode::Sensor;
    }
}
fn curtain() -> ShapeDesc3d {
    let mut wall = cube(Vec3::new(0.01, 0.4, 2.));
    wall.enable_contact_hooks = true;
    wall
}
#[test]
fn slide_sensors_obey_each_leg_cutoff() {
    for staged in [false, true] {
        for blocked in [false, true] {
            let mut w = World3d::try_with_config(
                Vec3::ZERO,
                SolverConfig {
                    enable_dynamic_ccd: staged,
                    substeps: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            // The unbent continuation crosses only the lower curtain, behind the floor.
            fixed(&mut w, Vec3::new(3., -2., 0.), curtain());
            let slide = fixed(&mut w, Vec3::new(3., 0., 0.), curtain());
            fixed(&mut w, -Vec3::Y * 0.1, cube(Vec3::new(6., 0.1, 2.)));
            if blocked {
                fixed(&mut w, Vec3::X * 2., cube(Vec3::new(0.1, 1., 2.)));
            }
            let mut d = BodyDesc3d::dynamic_at(Vec3::Y);
            d.linear_velocity = Vec3::new(240., -240., 0.);
            d.is_bullet = staged;
            let body = w.create_body(d).unwrap();
            let sphere = w.attach_shape(body, ball(0.1)).unwrap();
            w.step_with_hooks(1. / 60., &InlineScheduler, &Sensor)
                .unwrap();
            assert_eq!(w.solver.tracks.bullets, staged);
            let p = w.body_transform(body).unwrap().p;
            assert!(
                p.y > 0. && p.y < 0.2 && if blocked { p.x < 2. } else { p.x > 3.5 },
                "{p:?}"
            );
            let events = &w.events().sensors;
            if blocked {
                assert!(events.is_empty());
            } else {
                assert_eq!(events.len(), 2, "staged={staged}, {p:?}");
                assert_eq!(sensors::key(&events[0]), (slide, sphere));
                assert!(events[0].entered);
                assert_eq!(
                    events[1],
                    SensorEvent {
                        entered: false,
                        ..events[0]
                    }
                );
            }
        }
    }
}

// Start compressed against a moving piston. One velocity substep moves the
// sphere less than its radius, leaving the crossing to endpoint projection.
fn containment_world() -> World3d {
    World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            substeps: 1,
            enable_kinematic_containment: true,
            ..Default::default()
        },
    )
    .unwrap()
}
fn project(w: &mut World3d, h: &dyn PhysicsHooks3d) -> f32 {
    let body = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    w.attach_shape(body, ball(0.06)).unwrap();
    let mut d = BodyDesc3d::kinematic_at(-Vec3::X * 0.5);
    d.linear_velocity = Vec3::X * 0.6;
    let piston = w.create_body(d).unwrap();
    w.attach_shape(piston, cube(Vec3::splat(2.))).unwrap();
    w.step_with_hooks(1. / 60., &InlineScheduler, h).unwrap();
    w.body_transform(body).unwrap().p.x
}

#[test]
fn containment_publishes_only_reached_sensor_curtains() {
    for blocked in [false, true] {
        let mut w = containment_world();
        let near = fixed(&mut w, Vec3::X * 0.3, curtain());
        // A mesh can produce multiple witnesses for the same sensor pair.
        let mut mesh = curtain();
        mesh.shape = Shape3d::TriMesh(
            geom::TriMesh3d::try_new(
                alloc::vec![
                    Vec3::new(0., -1., -1.),
                    Vec3::new(0., -1., 1.),
                    Vec3::new(0., 1., -1.),
                    Vec3::new(0., 1., 1.),
                ],
                alloc::vec![[0, 1, 2], [1, 3, 2]],
            )
            .unwrap()
            .into(),
        );
        let far = fixed(&mut w, Vec3::X * 1.1, mesh);
        if blocked {
            fixed(&mut w, Vec3::X * 0.7, cube(Vec3::new(0.01, 1., 1.)));
        }
        let x = project(&mut w, &Sensor);
        assert!(if blocked { x > 0.6 && x < 0.7 } else { x > 1.5 }, "{x}");
        let events = &w.events().sensors;
        assert_eq!(events.len(), if blocked { 2 } else { 4 });
        for (pair, wall) in events.as_chunks::<2>().0.iter().zip([near, far]) {
            assert_eq!(pair[0].sensor_shape, wall);
            assert!(pair[0].entered);
            assert_eq!(
                pair[1],
                SensorEvent {
                    entered: false,
                    ..pair[0]
                }
            );
        }
    }
}

#[test]
fn containment_respects_both_faces_of_one_folded_mesh() {
    struct Faces(u32, RefCell<Vec<u32>>);
    impl PhysicsHooks3d for Faces {
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            let face = c.subshapes[0][0];
            self.1.borrow_mut().push(face);
            if face != self.0 {
                c.mode = ContactResponseMode::Ignore;
            }
        }
    }
    for solid in [0, 1] {
        let mut w = containment_world();
        let mesh = geom::TriMesh3d::try_new(
            alloc::vec![
                Vec3::new(0.8, -3., -1.),
                Vec3::new(0.8, 3., -1.),
                Vec3::new(0.1, 0., 1.),
                Vec3::new(1.5, 0., 1.),
            ],
            alloc::vec![[0, 1, 2], [1, 0, 3]],
        )
        .unwrap();
        let mut d = ShapeDesc3d::new(Shape3d::TriMesh(mesh.into()));
        d.enable_contact_hooks = true;
        fixed(&mut w, Vec3::ZERO, d);
        let h = Faces(solid, RefCell::default());
        let x = project(&mut w, &h);
        assert!(
            if solid == 0 {
                (0.35..0.45).contains(&x)
            } else {
                (1.05..1.15).contains(&x)
            },
            "solid={solid}, {x}, {:?}",
            h.1
        );
        assert!(h.1.borrow().contains(&solid));
        if solid == 1 {
            assert!(h.1.borrow().contains(&0));
        }
    }
}

#[test]
fn mesh_face_occludes_adjacent_box_rim_with_identity_hooks() {
    struct Identity;
    impl PhysicsHooks3d for Identity {
        fn modify_solver_contacts(&self, _: &mut SolverContact3d) {}
    }
    for hooked in [false, true] {
        let mut w = World3d::new();
        let mesh = geom::TriMesh3d::try_new(
            alloc::vec![
                Vec3::new(-3., 0., 0.),
                Vec3::new(0., 0., 2.),
                Vec3::new(0., 0., -2.)
            ],
            alloc::vec![[0, 1, 2]],
        )
        .unwrap();
        let mut d = ShapeDesc3d::new(Shape3d::TriMesh(mesh.into()));
        d.enable_contact_hooks = true;
        let left = fixed(&mut w, Vec3::ZERO, d);
        fixed(
            &mut w,
            Vec3::new(1., -0.5, 0.),
            cube(Vec3::new(1., 0.5, 1.)),
        );
        let mut mover = BodyDesc3d::dynamic_at(Vec3::new(-0.8, 0.45, 0.));
        mover.enhanced_internal_edge_removal = true;
        let id = w.create_body(mover).unwrap();
        let child = w.attach_shape(id, ball(0.5)).unwrap();
        w.publish_with(&InlineScheduler).unwrap();
        let hook = hooked.then_some(&Identity as &dyn PhysicsHooks3d);
        w.detect(1. / 64., &InlineScheduler, &AllowAllContactFilter, hook)
            .unwrap();
        if hooked {
            assert!(
                w.broad
                    .hook_cache
                    .can_occlude_mesh_primitive([left, child], [0, 0], [0, 0])
            );
        }
        let b = *w.s.sim(w.s.slot(id).unwrap());
        let v = BodyState3d {
            delta_pos: Vec3::X,
            ..Default::default()
        };
        let hit = w
            .search_ordered(&b, &v, &AllowAllContactFilter, hook, None)
            .unwrap();
        assert!(hit.is_none(), "hooked={hooked}");
    }
}

#[test]
fn debug_motion_uses_the_surviving_welded_patch() {
    struct Belts(RefCell<Vec<u32>>);
    impl PhysicsHooks3d for Belts {
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            let face = c.subshapes[0][0];
            self.0.borrow_mut().push(face);
            c.surface_motion.linear = if face == 0 { Vec3::X } else { Vec3::Z };
        }
    }
    #[derive(Default)]
    struct Lines(Vec<Vec3>);
    impl crate::DebugDraw3d for Lines {
        fn line(&mut self, a: Vec3, b: Vec3, color: u32) {
            if color == 0x26c6daff {
                self.0.push(b - a);
            }
        }
        fn point(&mut self, _: Vec3, _: f32, _: u32) {}
    }
    let mut w = World3d::new();
    fixed(
        &mut w,
        Vec3::new(-1., -0.5, 0.),
        cube(Vec3::new(1., 0.5, 1.)),
    );
    // The left floor hides the rim of triangle zero. Triangle one is a vertical wall.
    let mesh = geom::TriMesh3d::try_new(
        alloc::vec![
            Vec3::new(0., 0., -2.),
            Vec3::new(0., 0., 2.),
            Vec3::new(2., 0., 0.),
            Vec3::new(-0.59, -1., -2.),
            Vec3::new(-0.59, 2., 0.),
            Vec3::new(-0.59, -1., 2.),
        ],
        alloc::vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let mut d = ShapeDesc3d::new(Shape3d::TriMesh(mesh.into()));
    d.enable_contact_hooks = true;
    let target = fixed(&mut w, Vec3::ZERO, d);
    let mut mover = BodyDesc3d::dynamic_at(Vec3::new(-0.1, 0.45, 0.));
    mover.enhanced_internal_edge_removal = true;
    let id = w.create_body(mover).unwrap();
    let child = w.attach_shape(id, ball(0.5)).unwrap();
    let h = Belts(Default::default());
    w.step_with_hooks(1. / 64., &InlineScheduler, &h).unwrap();
    assert_eq!(*h.0.borrow(), [0, 1]);
    assert_eq!(w.manifold_count(target, child), 1);
    let mut sink = Lines::default();
    w.debug_draw(
        crate::DebugDrawFlags {
            surface_motion: true,
            ..Default::default()
        },
        &mut sink,
    );
    assert_eq!(sink.0.first(), Some(&(Vec3::Z * 0.25)));
}
