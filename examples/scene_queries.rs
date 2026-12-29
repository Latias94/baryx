//! Run rays, inside-solid fallback projection, convex sweeps, sensor overlaps, and collector filters.

use baryx::{d3::prelude::*, geom3d::ShapeCastStatus};

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();

    // Solid floor, elevated wall, and an overlapping trigger sensor volume.
    let floor = world.create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))?;
    world.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(10.0, 0.5, 10.0))?)),
    )?;

    let wall = world.create_body(BodyDesc3d::static_at(Vec3::new(3.0, 1.0, 0.0)))?;
    world.attach_shape(
        wall,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(0.5, 1.0, 2.0))?)),
    )?;

    let sensor_body = world.create_body(BodyDesc3d::static_at(Vec3::new(1.5, 1.0, 0.0)))?;
    let mut trigger = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.6))?));
    trigger.is_sensor = true;
    world.attach_shape(sensor_body, trigger)?;

    // Publish static edits before querying without stepping.
    let view = world.sync_queries()?;

    // 1. Solid-only ray skips the trigger sensor and hits the wall front face at x = 2.5.
    let mut solid_filter = QueryFilter3d::ALL;
    solid_filter.sensor_mode = SensorMode::Exclude;
    let ray = Ray3d {
        origin: Vec3::new(0.0, 1.0, 0.0),
        dir: Vec3::X,
        max_t: 10.0,
    };
    let wall_hit = view.cast_ray(ray, solid_filter)?.expect("wall hit");
    assert_eq!(wall_hit.body_id, wall);
    assert!(!wall_hit.started_inside);
    assert!((wall_hit.t - 2.5).abs() < 1e-4);

    // 2. Ray starting inside the wall reports started_inside=true; recover the outward normal via project_point.
    let embedded = Vec3::new(2.7, 1.0, 0.0);
    let inside_hit = view
        .cast_ray(
            Ray3d {
                origin: embedded,
                dir: Vec3::Y,
                max_t: 3.0,
            },
            solid_filter,
        )?
        .expect("embedded hit");
    assert!(inside_hit.started_inside);
    let projected = view
        .project_point(embedded, 1.0, solid_filter)?
        .expect("surface projection");
    assert!(projected.inside && projected.normal.x < -0.99);

    // 3. Convex sphere sweep reusing scratch storage and triaging ShapeCastStatus.
    let sphere = Shape3d::Sphere(Sphere3d::try_new(0.25)?);
    let mut scratch = ShapeCastScratch3d::default();
    let sweep = view
        .cast_shape_with_scratch(
            &sphere,
            BodyPose3d::new(Vec3::new(0.0, 1.0, 0.0), Quat::IDENTITY),
            Vec3::X * 5.0,
            solid_filter,
            &mut scratch,
            |_| true,
        )?
        .expect("sphere sweep hit");
    assert!(matches!(
        sweep.status,
        ShapeCastStatus::Hit | ShapeCastStatus::InitialOverlap | ShapeCastStatus::ZeroMotion
    ));
    let sweep_dist = (sweep.precise_fraction * 5.0) as f32;
    assert!((sweep_dist - 2.25).abs() < 1e-3 && sweep.surface_normal.x < -0.99);

    // 4. Sensor-only overlap vs solid-only overlap + multi-body exclusion.
    let mut hits = Vec::new();
    let mut sensor_only = QueryFilter3d::ALL;
    sensor_only.sensor_mode = SensorMode::Only;
    view.overlap_shape(
        &sphere,
        BodyPose3d::new(Vec3::new(1.5, 1.0, 0.0), Quat::IDENTITY),
        sensor_only,
        &mut hits,
    )?;
    assert_eq!(hits.len(), 1);

    let excluded = [wall];
    let exclude_wall = solid_filter.exclude_bodies(&excluded);
    assert!(view.cast_ray(ray, exclude_wall)?.is_none());

    println!(
        "ray_t={:.2} inside_proj_nx={:.2} sweep_dist={:.2} sensor_hits={}",
        wall_hit.t,
        projected.normal.x,
        sweep_dist,
        hits.len()
    );
    Ok(())
}
