use super::*;
use crate::{Base, LinkBody};

fn ball() -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()))
}
fn scene() -> (World3d, ArticulationLinkId) {
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            simd_mode: SimdMode::Scalar4,
            substeps: 2,
            enable_sleeping: false,
            enable_dynamic_ccd: true,
            ..Default::default()
        },
    )
    .unwrap();
    let base = Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE));
    let tree = w
        .create_articulation(ArticulationTree::new(base, Transform3::IDENTITY).unwrap())
        .unwrap();
    let link = w.articulation_link(tree, 0).unwrap();
    w.attach_articulation_shape(link, ball()).unwrap();
    for y in [0., 1.] {
        let b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(200., y, 0.)))
            .unwrap();
        w.attach_shape(b, ball()).unwrap();
    }
    (w, link)
}
fn projectile(w: &mut World3d, x: f32, v: f32, extra: u32, bullet: bool) -> BodyId {
    let mut d = BodyDesc3d::dynamic_at(Vec3::X * x);
    d.is_bullet = bullet;
    d.extra_substeps = extra;
    d.linear_velocity = Vec3::X * v;
    let id = w.create_body(d).unwrap();
    w.attach_shape(id, ball()).unwrap();
    w.set_body_mass_properties(id, 1., Vec3::ZERO, SymMat3::from_diagonal(Vec3::ONE))
        .unwrap();
    id
}
#[test]
fn fast_bullet_hits_in_second_substep_beside_local_stack() {
    let (mut w, link) = scene();
    let b = projectile(&mut w, -17., 2048., 0, true);
    // Keep the coupled velocity below the floating base's 400 m/s cap.
    let mass = 0.125;
    w.set_body_mass_properties(b, mass, Vec3::ZERO, SymMat3::from_diagonal(Vec3::ONE))
        .unwrap();
    w.step(1. / 64.).unwrap();
    let plan = &w.solver.w4.islands;
    assert_eq!((plan.count, plan.global_count), (1, 1));
    assert_eq!(plan.groups[0].global.len(), 2);
    let v = w.body_velocity(b).unwrap().0.x;
    let u = w.articulation_link_velocity(link).unwrap().linear.x;
    assert!(u > 0. && v < 2048., "{u} {v}");
    assert!(abs_f32(u + mass * (v - 2048.)) < 0.01, "{u} {v}");
}
#[test]
fn deferred_contact_waits_for_common_clock_then_transfers_momentum() {
    let (mut w, link) = scene();
    let b = projectile(&mut w, -1.45, 64., 2, false);
    w.step(0.01).unwrap();
    assert_eq!(w.solver.w4.islands.global_count, 1);
    assert_eq!(w.body_velocity(b).unwrap().0.x, 64.);
    assert_eq!(w.articulation_link_velocity(link).unwrap().linear.x, 0.);
    w.step(0.01).unwrap();
    assert!(w.step_profile().reused_solver_plan);
    let u = w.articulation_link_velocity(link).unwrap().linear.x;
    let v = w.body_velocity(b).unwrap().0.x;
    assert!(u > 0. && v < 64. && abs_f32(u + v - 64.) < 1e-4, "{u} {v}");
}
#[test]
fn changing_dt_repartitions_whole_joint_component_only_on_scope_change() {
    let (mut w, _) = scene();
    let a = projectile(&mut w, 8., 0., 0, false);
    let b = projectile(&mut w, 60., 0., 0, false);
    w.create_joint(JointDesc3d::spherical(
        a,
        b,
        JointFrame3d {
            local_anchor_a: Vec3::X * 52.,
            ..Default::default()
        },
    ))
    .unwrap();
    for (dt, count, reused) in [
        (0.001, 0, false),
        (0.002, 0, true),
        (0.02, 2, false),
        (0.021, 2, true),
        (0.001, 0, false),
    ] {
        w.step(dt).unwrap();
        assert_eq!(w.solver.w4.islands.global_count, count, "dt={dt}");
        assert_eq!(w.step_profile().reused_solver_plan, reused, "dt={dt}");
    }
}

#[test]
fn native_loop_owns_only_the_attached_distant_island() {
    let (mut w, link) = scene();
    let body = projectile(&mut w, 100., 1., 3, false);
    w.create_articulation_loop(ArticulationLoopDesc3d {
        endpoints: [
            ArticulationLoopEndpoint3d::Link(link),
            ArticulationLoopEndpoint3d::Body(body),
        ],
        frames: [
            Transform3 {
                p: Vec3::X * 100.,
                q: Quat::IDENTITY,
            },
            Transform3::IDENTITY,
        ],
        kind: ArticulationLoopKind3d::Spherical,
        linear_stiffness: 5000.,
        linear_damping: 200.,
        max_force: 1000.,
        angular_stiffness: 0.,
        angular_damping: 0.,
        max_torque: 0.,
    })
    .unwrap();
    w.step(0.01).unwrap();
    let plan = &w.solver.w4.islands;
    assert_eq!((plan.count, plan.global_count), (1, 1));
    assert_eq!(plan.groups[0].global.len(), 2);
    assert_eq!(w.s.trees.steps, 5);
    assert!(w.articulation_link_velocity(link).unwrap().linear.x > 0.);
}
