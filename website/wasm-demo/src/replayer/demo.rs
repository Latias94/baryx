use baryx::recording::{WorldRecorder2d, WorldRecorder3d};
use baryx_2d::{BodyDesc2d, BodyId as BodyId2d, Box2d, Shape2d, ShapeDesc2d, Vec2, World2d};
use baryx_3d::{BodyDesc3d, BodyId as BodyId3d, Box3d, Shape3d, ShapeDesc3d, Vec3, World3d};

pub(super) fn build_demo_3d(inject_desync: bool) -> Option<(Vec<u8>, Vec<u8>)> {
    let dt = 1.0 / 60.0;
    let edge_x = 1.5_f32;
    let make = || -> Option<(World3d, BodyId3d)> {
        let mut w = World3d::new();
        let floor = w
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
            .ok()?;
        w.attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(14.0, 0.5, 14.0)).ok()?,
            )),
        )
        .ok()?;

        // Elevated static ledge ending at exact x = 1.0 (top at y = 3.25).
        // A falling box with half_x = 0.5 at x = 1.5 clips the corner; at x = 1.5 + 1 ULP it misses cleanly.
        let ledge = w
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, 3.0, 0.0)))
            .ok()?;
        let mut ledge_shape = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(1.0, 0.25, 1.4)).ok()?,
        ));
        ledge_shape.friction = 0.4;
        ledge_shape.restitution = 0.1;
        w.attach_shape(ledge, ledge_shape).ok()?;

        for row in 0..3usize {
            let cols = 3 - row;
            for col in 0..cols {
                let bx = 1.55 + (col as f32 - (cols as f32 - 1.0) * 0.5) * 0.86;
                let by = 0.41 + row as f32 * 0.81;
                let b = w
                    .create_body(BodyDesc3d::dynamic_at(Vec3::new(bx, by, 0.0)))
                    .ok()?;
                w.attach_shape(
                    b,
                    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.39)).ok()?)),
                )
                .ok()?;
            }
        }

        let striker = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(edge_x, 5.1, 0.0)))
            .ok()?;
        let mut s = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).ok()?));
        s.density = 3.0;
        s.friction = 0.4;
        w.attach_shape(striker, s).ok()?;
        Some((w, striker))
    };

    let (mut wa, target_a) = make()?;
    let (mut wb, target_b) = make()?;
    let mut rec_a = WorldRecorder3d::try_new(dt, "peer-a-reference").ok()?;
    let mut rec_b = WorldRecorder3d::try_new(
        dt,
        if inject_desync {
            "peer-b-desync-1ulp"
        } else {
            "peer-b-control"
        },
    )
    .ok()?;
    rec_a
        .record_frame(&wa, Some("initial 3D ledge & stack"))
        .ok()?;
    rec_b
        .record_frame(&wb, Some("initial 3D ledge & stack"))
        .ok()?;

    let total_ticks = if inject_desync { 120 } else { 90 };
    let inject_tick = 16u64;
    for tick in 1..=total_ticks {
        wa.step(dt).ok()?;
        wb.step(dt).ok()?;
        let mut note_a = None;
        let mut note_b = None;
        if inject_desync && tick == inject_tick {
            let mut ta = wa.body_transform(target_a)?;
            let mut tb = wb.body_transform(target_b)?;
            ta.p.x = edge_x;
            tb.p.x = f32::from_bits(edge_x.to_bits() + 1);
            wa.set_body_transform(target_a, ta.p, ta.q).ok()?;
            wb.set_body_transform(target_b, tb.p, tb.q).ok()?;
            note_a = Some("reference position.x (clips ledge)");
            note_b = Some("+1 ULP position.x injected (0.12 µm)");
        }
        rec_a.record_frame(&wa, note_a).ok()?;
        rec_b.record_frame(&wb, note_b).ok()?;
    }
    Some((rec_a.to_bytes().ok()?, rec_b.to_bytes().ok()?))
}

pub(super) fn build_demo_2d_desync() -> Option<(Vec<u8>, Vec<u8>)> {
    let dt = 1.0 / 60.0;
    let edge_x = 1.5_f32;
    let make = || -> Option<(World2d, BodyId2d)> {
        let mut w = World2d::new();
        let floor = w
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
            .ok()?;
        w.attach_shape(
            floor,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(12.0, 0.5)).ok()?)),
        )
        .ok()?;

        let ledge = w
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, 3.0)))
            .ok()?;
        let mut ledge_shape =
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(1.0, 0.25)).ok()?));
        ledge_shape.friction = 0.4;
        w.attach_shape(ledge, ledge_shape).ok()?;

        for row in 0..3usize {
            let cols = 3 - row;
            for col in 0..cols {
                let bx = 1.55 + (col as f32 - (cols as f32 - 1.0) * 0.5) * 0.86;
                let by = 0.41 + row as f32 * 0.81;
                let b = w
                    .create_body(BodyDesc2d::dynamic_at(Vec2::new(bx, by)))
                    .ok()?;
                w.attach_shape(
                    b,
                    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.39)).ok()?)),
                )
                .ok()?;
            }
        }

        let striker = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(edge_x, 5.1)))
            .ok()?;
        let mut s = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).ok()?));
        s.density = 3.0;
        s.friction = 0.4;
        w.attach_shape(striker, s).ok()?;
        Some((w, striker))
    };

    let (mut wa, target_a) = make()?;
    let (mut wb, target_b) = make()?;
    let mut rec_a = WorldRecorder2d::try_new(dt, "peer-2d-a-reference").ok()?;
    let mut rec_b = WorldRecorder2d::try_new(dt, "peer-2d-b-desync-1ulp").ok()?;
    rec_a
        .record_frame(&wa, Some("initial 2D ledge & stack"))
        .ok()?;
    rec_b
        .record_frame(&wb, Some("initial 2D ledge & stack"))
        .ok()?;

    let inject_tick = 16u64;
    for tick in 1..=120u64 {
        wa.step_default(dt).ok()?;
        wb.step_default(dt).ok()?;
        let mut note_a = None;
        let mut note_b = None;
        if tick == inject_tick {
            let mut ta = wa.body_transform(target_a)?;
            let mut tb = wb.body_transform(target_b)?;
            ta.p.x = edge_x;
            tb.p.x = f32::from_bits(edge_x.to_bits() + 1);
            wa.set_body_transform(target_a, ta).ok()?;
            wb.set_body_transform(target_b, tb).ok()?;
            note_a = Some("reference position.x (clips ledge)");
            note_b = Some("+1 ULP position.x injected (0.12 µm)");
        }
        rec_a.record_frame(&wa, note_a).ok()?;
        rec_b.record_frame(&wb, note_b).ok()?;
    }
    Some((rec_a.to_bytes().ok()?, rec_b.to_bytes().ok()?))
}
