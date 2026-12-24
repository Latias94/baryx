//! Dense linear and angular sweeps share the character's reusable spill buffer.
#![cfg(all(feature = "std", feature = "3d"))]
#![forbid(unsafe_code)]

use baryx_3d::{
    BodyDesc3d, BodyPose3d, Box3d, CommandBuffer3d, Quat, QueryFilter3d, Shape3d,
    ShapeCastScratch3d, ShapeDesc3d, Vec3, World3d,
};
use baryx_character::{CharacterSettings3d, CharacterVirtual3d};
use baryx_core::disjoint::CountingSystem;

#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();

fn cuboid(half: Vec3) -> Shape3d {
    Shape3d::Box(Box3d::try_new(half).unwrap())
}

#[test]
fn overlapping_raw_linear_and_angular_hits_do_not_allocate_after_warmup() {
    const RAW_HITS: usize = 24;
    const DT: f32 = 0.25;
    let mut world = World3d::new();
    let carrier = world
        .create_body(BodyDesc3d::kinematic_at(-Vec3::Y * 0.25))
        .unwrap();
    world
        .attach_shape(carrier, ShapeDesc3d::new(cuboid(Vec3::new(5., 0.25, 5.))))
        .unwrap();
    world
        .set_body_angular_velocity(carrier, Vec3::Y * 1.2)
        .unwrap();
    for (position, half) in [
        (Vec3::new(1.75, 0.5, 0.), Vec3::new(0.25, 0.5, 3.)),
        (Vec3::new(0., 0.5, -0.43), Vec3::new(3., 0.5, 0.25)),
    ] {
        for _ in 0..RAW_HITS {
            let body = world.create_body(BodyDesc3d::static_at(position)).unwrap();
            world
                .attach_shape(body, ShapeDesc3d::new(cuboid(half)))
                .unwrap();
        }
    }
    world.sync_queries().unwrap();
    let view = world.query_view().unwrap();
    let shape = cuboid(Vec3::new(0.55, 0.3, 0.12));
    let start = Vec3::Y * 0.32;
    let mut cast_scratch = ShapeCastScratch3d::default();
    let mut linear_hits = 0;
    view.cast_shape_with_scratch(
        &shape,
        BodyPose3d::new(start, Quat::IDENTITY),
        Vec3::X * 2.,
        QueryFilter3d::ALL,
        &mut cast_scratch,
        |hit| {
            linear_hits += usize::from(hit.contact_normal.x < -0.9);
            true
        },
    )
    .unwrap();
    assert!(linear_hits >= RAW_HITS, "{linear_hits} linear candidates");

    let mut controller =
        CharacterVirtual3d::new(CharacterSettings3d::new(shape.clone()), start).unwrap();
    let mut commands = CommandBuffer3d::default();
    controller.set_relative_velocity(Vec3::X * 8.).unwrap();
    let mut checkpoint = Vec::new();
    controller.capture_state(&mut checkpoint);
    let mut tick = || {
        controller.restore_state(&checkpoint).unwrap();
        controller
            .update(DT, Vec3::ZERO, &view, &mut commands)
            .unwrap();
        assert_eq!(controller.ground_body(), Some(carrier));
        assert!((controller.position().x - 0.93).abs() < 1e-4);
        let heading = -controller.rotation().rotate(Vec3::X).z;
        assert!((0.08..0.25).contains(&heading), "heading {heading}");
        controller.position()
    };
    let end = tick();
    let mut angular_hits = 0;
    view.cast_shape_nonlinear_with_scratch(
        &shape,
        BodyPose3d::new(end, Quat::IDENTITY),
        Vec3::ZERO,
        Vec3::Y * (1.2 * DT),
        QueryFilter3d::ALL,
        &mut cast_scratch,
        |hit| {
            angular_hits += usize::from(hit.contact_normal.z > 0.9);
            true
        },
    )
    .unwrap();
    assert!(
        angular_hits >= RAW_HITS,
        "{angular_hits} angular candidates"
    );
    for _ in 0..7 {
        tick();
    }
    let before = COUNTER.counts();
    for _ in 0..128 {
        tick();
    }
    assert_eq!(COUNTER.counts(), before);
}
