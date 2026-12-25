//! Showcase Baryx's mature-engine diagnostics: `DebugColorMode` palettes, AABB-culled and
//! camera-relative debug drawing, zero-allocation extension overlays, `WorldStats2d`/`WorldStats3d`,
//! `StepProfile2d`, and 1-ULP offline desync pinpointing via `diff_world_state_3d`.

#![forbid(unsafe_code)]

use baryx::character::{CharacterSettings3d, CharacterVirtual3d, GroundState3d, UpdateSettings};
use baryx::core::{DebugColorMode, DebugShapeMode};
use baryx::d2::{
    Aabb2, BodyDesc2d, Box2d, DebugDraw2d, JointDesc2d, Shape2d, ShapeDesc2d, Vec2, World2d,
};
use baryx::d3::{
    Aabb3, BodyDesc3d, Box3d, CommandBuffer3d, DebugDraw3d, DebugDrawFlags, DigestMode,
    JointDesc3d, JointFrame3d, PhysicsError, Shape3d, ShapeDesc3d, Sphere3d, Vec3, World3d,
    WorldStateDiff3d, diff_world_state_3d,
};

#[derive(Default)]
struct CounterSink {
    lines: usize,
    points: usize,
    triangles: usize,
}

impl DebugDraw3d for CounterSink {
    fn line(&mut self, a: Vec3, b: Vec3, _color: u32) {
        assert!(a.is_finite() && b.is_finite());
        self.lines += 1;
    }

    fn point(&mut self, p: Vec3, size: f32, _color: u32) {
        assert!(p.is_finite() && size.is_finite());
        self.points += 1;
    }

    fn triangle(&mut self, a: Vec3, b: Vec3, c: Vec3, _color: u32) {
        assert!(a.is_finite() && b.is_finite() && c.is_finite());
        self.triangles += 1;
    }
}

impl DebugDraw2d for CounterSink {
    fn line(&mut self, a: Vec2, b: Vec2, _color: u32) {
        assert!(a.is_finite() && b.is_finite());
        self.lines += 1;
    }

    fn point(&mut self, p: Vec2, size: f32, _color: u32) {
        assert!(p.is_finite() && size.is_finite());
        self.points += 1;
    }

    fn triangle(&mut self, a: Vec2, b: Vec2, c: Vec2, _color: u32) {
        assert!(a.is_finite() && b.is_finite() && c.is_finite());
        self.triangles += 1;
    }
}

fn build_3d_scene() -> Result<(World3d, baryx::d3::BodyId, CharacterVirtual3d), PhysicsError> {
    let mut world = World3d::new();
    let floor = world.create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))?;
    world.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(20.0, 0.5, 20.0))?)),
    )?;

    let post = world.create_body(BodyDesc3d::static_at(Vec3::new(-4.0, 2.0, 0.0)))?;
    let pendulum = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(-4.0, 1.0, 0.0)))?;
    world.attach_shape(
        pendulum,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.35))?)),
    )?;
    world.create_joint(JointDesc3d::revolute(
        post,
        pendulum,
        JointFrame3d {
            local_anchor_a: Vec3::ZERO,
            local_anchor_b: Vec3::Y,
            ..Default::default()
        },
        Some((-0.9, 0.9)),
        None,
    ))?;

    let sphere = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0)))?;
    world.attach_shape(
        sphere,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5)?)),
    )?;
    world.set_body_velocity(sphere, Vec3::new(2.0, 0.0, 0.0), Vec3::ZERO)?;

    let far_crate = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(12.0, 0.5, 0.0)))?;
    world.attach_shape(
        far_crate,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5))?)),
    )?;

    let player =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(3.0, 0.82, 0.0))?;
    Ok((world, sphere, player))
}

fn main() -> Result<(), PhysicsError> {
    let dt = 1.0 / 60.0;

    // 1. 3D scene with DebugColorMode, frustum AABB culling, extension overlay, and WorldStats3d.
    let (mut world_a, sphere, mut player) = build_3d_scene()?;
    let mut cmds = CommandBuffer3d::default();
    for tick in 0..30u64 {
        cmds.clear(tick);
        {
            let view = world_a.sync_queries()?;
            player.set_relative_velocity(Vec3::new(1.5, 0.0, 0.0))?;
            player.extended_update(
                dt,
                -Vec3::Y * 9.81,
                UpdateSettings::default(),
                &view,
                &mut cmds,
            )?;
        }
        world_a.apply_batch_ordered(core::slice::from_mut(&mut cmds))?;
        world_a.step(dt)?;
    }

    let stats3 = world_a.stats();
    let full_flags = DebugDrawFlags {
        color_mode: DebugColorMode::Island,
        shape_mode: DebugShapeMode::SolidWithWireframe,
        center_of_mass: true,
        velocities: true,
        joint_limits: true,
        contact_impulses: true,
        graph_colors: true,
        bvh: false,
        ..DebugDrawFlags::ALL
    };
    let mut full_sink = CounterSink::default();
    world_a.debug_draw(full_flags, &mut full_sink);
    player.debug_draw_relative_to(Vec3::ZERO, &mut full_sink);

    // Cull to a local camera frustum AABB around the origin (excludes the crate at x = 12 m).
    let mut culled_sink = CounterSink::default();
    let frustum = Aabb3::new(Vec3::new(-6.0, -2.0, -4.0), Vec3::new(4.0, 4.0, 4.0));
    world_a.debug_draw_in_bounds(Some(frustum), full_flags, &mut culled_sink);
    assert!(culled_sink.lines > 0 && culled_sink.lines < full_sink.lines);
    assert!(culled_sink.triangles > 0 && culled_sink.triangles < full_sink.triangles);
    assert_eq!(player.ground_state(), GroundState3d::OnGround);

    // 2. Offline 1-ULP state diff: clone via BARYXWLD, nudge one velocity by 1 ULP, and pinpoint.
    let mut wire = Vec::new();
    world_a.encode_binary_state(&mut wire)?;
    let mut world_b = World3d::new();
    world_b.decode_binary_state(&wire)?;
    assert_eq!(diff_world_state_3d(&world_a, &world_b), None);

    let (vel, ang) = world_b.body_velocity(sphere).unwrap();
    let nudged = Vec3::new(f32::from_bits(vel.x.to_bits() + 1), vel.y, vel.z);
    world_b.set_body_velocity(sphere, nudged, ang)?;
    assert_ne!(
        world_a.state_digest(DigestMode::ExactInternal)?,
        world_b.state_digest(DigestMode::ExactInternal)?
    );
    let diff = diff_world_state_3d(&world_a, &world_b).expect("1-ULP divergence must be reported");
    assert!(
        matches!(
            diff,
            WorldStateDiff3d::BodyField {
                id,
                field: "linear_velocity.x",
                a_bits,
                b_bits,
            } if id == sphere && b_bits == a_bits + 1
        ),
        "unexpected diff: {diff:?}"
    );

    // 3. 2D StepProfile2d, WorldStats2d, and in-bounds debug drawing.
    let mut w2 = World2d::new();
    let ground2 = w2.create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))?;
    w2.attach_shape(
        ground2,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(10.0, 0.5))?)),
    )?;
    let a2 = w2.create_body(BodyDesc2d::dynamic_at(Vec2::new(-1.0, 0.5)))?;
    let b2 = w2.create_body(BodyDesc2d::dynamic_at(Vec2::new(1.0, 0.5)))?;
    for id in [a2, b2] {
        w2.attach_shape(
            id,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.4))?)),
        )?;
    }
    w2.create_joint(JointDesc2d::distance(a2, b2, Vec2::ZERO, Vec2::ZERO, 2.0))?;
    for _ in 0..15 {
        w2.step_default(dt)?;
    }
    let stats2 = w2.stats();
    let prof2 = w2.step_profile();
    let mut sink2 = CounterSink::default();
    w2.debug_draw_in_bounds(
        Some(Aabb2::new(Vec2::new(-3.0, -2.0), Vec2::new(3.0, 3.0))),
        DebugDrawFlags {
            color_mode: DebugColorMode::SleepState,
            velocities: true,
            contact_impulses: true,
            graph_colors: true,
            bvh: false,
            ..DebugDrawFlags::ALL
        },
        &mut sink2,
    );
    assert!(
        stats2.body_count == 3
            && prof2.active_joints == 1
            && sink2.lines > 0
            && sink2.triangles > 0
    );

    println!(
        "3d_stats(bodies={} awake={} islands={} contacts={}) draw(lines={}/{} tris={}/{}) diff={diff:?} | 2d_profile(pairs={} manifolds={} joints={} substeps={})",
        stats3.body_count,
        stats3.awake_dynamic_body_count,
        stats3.awake_island_count + stats3.sleeping_island_count,
        stats3.contact_pair_count,
        full_sink.lines,
        culled_sink.lines,
        full_sink.triangles,
        culled_sink.triangles,
        prof2.broadphase_pairs,
        prof2.narrowphase_manifolds,
        prof2.active_joints,
        prof2.substeps,
    );
    Ok(())
}
