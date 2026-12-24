//! Numerical, topology and replay gates exercised through the public API.
use baryx_3d::*;
use foundation::{
    bvh::Bvh4Leaf3d,
    math::{abs_f32, sqrt_f32},
};
const DT: f32 = 1. / 60.;
fn world(g: Vec3) -> World3d {
    let c = SolverConfig {
        enable_sleeping: false,
        ..Default::default()
    };
    World3d::try_with_config(g, c).unwrap()
}
fn cube(h: Vec3) -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(h).unwrap()))
}
fn unit() -> ShapeDesc3d {
    cube(Vec3::splat(0.5))
}
fn add(w: &mut World3d, b: BodyDesc3d, d: ShapeDesc3d) -> (BodyId, ShapeId) {
    let id = w.create_body(b).unwrap();
    (id, w.attach_shape(id, d).unwrap())
}
fn floor(w: &mut World3d) -> BodyId {
    add(
        w,
        BodyDesc3d::static_at(Vec3::Y * (-0.5)),
        cube(Vec3::new(20., 0.5, 20.)),
    )
    .0
}
fn pos(w: &World3d, b: BodyId) -> Vec3 {
    w.body_transform(b).unwrap().p
}
fn tick(w: &mut World3d, n: usize) {
    for _ in 0..n {
        w.step(DT).unwrap();
    }
}
fn chunk(o: DVec3, h: Vec3) -> StaticChunkBvh4_3d {
    StaticChunkBvh4_3d::prepare(
        o,
        vec![Bvh4Leaf3d {
            bounds: Aabb3::new(-h, h),
            leaf_id: 7,
            tie_key: 0,
            filter: CollisionFilter::ALL,
        }],
    )
}
fn planes(count: usize) -> Shape3d {
    let mut v = vec![];
    let mut idx = vec![];
    for i in 0..count {
        let n =
            Quat::from_axis_angle(Vec3::Y, i as f32 * std::f32::consts::FRAC_PI_4).rotate(Vec3::X);
        let u = Vec3::Y * 0.3;
        let t = n.cross(u);
        let p = n * (-0.499);
        let k = v.len() as u32;
        v.extend([p - u - t, p + u - t, p + t]);
        idx.push([k, k + 1, k + 2]);
    }
    Shape3d::TriMesh(TriMesh3d::try_new(v, idx).unwrap().into())
}
fn ball() -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()))
}
fn digest(w: &World3d) -> [u8; 32] {
    w.state_digest(DigestMode::ExactInternal).unwrap()
}

#[path = "physics_3d_gates/contacts.rs"]
mod contacts;

#[path = "physics_3d_gates/joints.rs"]
mod joints;

#[path = "physics_3d_gates/spatial.rs"]
mod spatial;

#[path = "physics_3d_gates/prediction.rs"]
mod prediction;

#[path = "physics_3d_gates/replay.rs"]
mod replay;

#[path = "physics_3d_gates/checkpoints.rs"]
mod checkpoints;
#[path = "physics_3d_gates/lifecycle.rs"]
mod lifecycle;

#[cfg(feature = "articulation")]
#[path = "physics_3d_gates/articulated.rs"]
mod articulated;
#[path = "physics_3d_gates/audit.rs"]
mod audit;
#[path = "physics_3d_gates/custom_audit.rs"]
mod custom_audit;
#[path = "physics_3d_gates/motion_audit.rs"]
mod motion_audit;
#[path = "physics_3d_gates/open_world.rs"]
mod open_world;
#[path = "physics_3d_gates/ray_fast_path.rs"]
mod ray_fast_path;
