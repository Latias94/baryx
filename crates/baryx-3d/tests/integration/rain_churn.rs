use baryx_3d::*;

const DT: f32 = 1. / 60.;
const HALF: f32 = 0.23;

fn cuboid(half: Vec3) -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half).unwrap()))
}

fn scene() -> World3d {
    let mut w = World3d::new();
    let floor = w
        .create_body(BodyDesc3d::static_at(Vec3::Y * -0.5))
        .unwrap();
    let mut slab = cuboid(Vec3::new(256., 0.5, 256.));
    slab.filter = CollisionFilter::new(1, 3);
    w.attach_shape(floor, slab).unwrap();
    w
}

#[test]
fn rain_churn_tick_36_crosses_the_speculative_gap() {
    let mut w = scene();
    let id = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 1.95))
        .unwrap();
    w.attach_shape(id, cuboid(Vec3::splat(HALF))).unwrap();
    for tick in 1..=60 {
        w.step(DT).unwrap();
        let bottom = w.body_transform(id).unwrap().p.y - HALF;
        if tick == 35 {
            assert!((bottom - 0.03902).abs() < 0.0001, "{bottom}");
        }
        assert!(bottom >= -0.025, "tick {tick}, bottom {bottom}");
    }
}

#[test]
fn soak_rain_churn_2k_440_ticks() {
    let mut w = scene();
    let mut shape = cuboid(Vec3::splat(HALF));
    let h = f64::from(HALF);
    shape.density = (1. / (8. * h * h * h)) as f32;
    shape.filter = CollisionFilter::new(2, 3);
    let shapes = [shape];
    let block = |i: usize, replacement: bool| {
        let mut body = BodyDesc3d::dynamic_at(Vec3::new(
            ((i % 8) as f32 - 3.5) * 0.8,
            0.3 + 0.55 * (i / 64) as f32,
            ((i / 8 % 8) as f32 - 3.5) * 0.8,
        ));
        body.enable_sleep = false;
        if replacement {
            body.position.y = 20.;
            body.linear_velocity.y = -3.;
        }
        BodyBatchItem3d {
            body,
            shapes: &shapes,
            enabled: true,
        }
    };
    let mut ids = Vec::new();
    let initial: Vec<_> = (0..2048).map(|i| block(i, false)).collect();
    w.create_bodies_batch(&initial, &mut ids).unwrap();
    let replacements: Vec<_> = (0..64).map(|i| block(i, true)).collect();
    let mut batch = Vec::new();
    let mut peak = 0.0_f32;
    for tick in 1..=440 {
        if tick % 10 == 0 {
            let first = (tick / 10 - 1) % 32 * 64;
            let layer = &mut ids[first..first + 64];
            w.destroy_bodies_batch(layer).unwrap();
            batch.clear();
            w.create_bodies_batch(&replacements, &mut batch).unwrap();
            layer.copy_from_slice(&batch);
        }
        w.step(DT).unwrap();
        assert!(w.events().quarantined.is_empty());
        for &id in &ids {
            let pose = w.body_transform(id).unwrap();
            let axis = pose.q.inv_rotate(Vec3::Y).abs();
            let bottom = pose.p.y - HALF * (axis.x + axis.y + axis.z);
            peak = foundation::math::max_f32(peak, -bottom);
            assert!(
                bottom >= -0.025 && pose.p.x.abs() < 256. && pose.p.z.abs() < 256.,
                "tick {tick}, {id:?}, bottom {bottom}, position {:?}",
                pose.p
            );
        }
    }
    println!("peak floor penetration {peak} m");
}
