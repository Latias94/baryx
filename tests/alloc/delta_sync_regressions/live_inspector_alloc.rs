use super::{COUNTER, isolated_allocator_test};
use baryx::live_inspector::*;
#[cfg(all(feature = "std", feature = "3d"))]
#[test]
fn warmed_capture_reuses_buffers_and_emits_overlays() {
    let _guard = crate::MEASURE.lock().unwrap();
    use baryx::d3::*;
    use baryx::foundation::bvh::{Bvh4Leaf3d, StaticChunkBvh4_3d};
    use baryx::foundation::math::{Aabb3, DVec3};
    if !isolated_allocator_test() {
        return;
    }
    let mut world = World3d::new();
    let origin = DVec3::new(10., 0., 0.);
    let leaf = Bvh4Leaf3d {
        bounds: Aabb3::new(Vec3::splat(-1.), Vec3::splat(1.)),
        leaf_id: 1,
        tie_key: 1,
        filter: CollisionFilter::ALL,
    };
    world
        .mount_static_chunk(StaticChunkBvh4_3d::prepare(origin, vec![leaf]))
        .unwrap();
    let ball = || ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
    let body = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(10., 1.49, 0.)))
        .unwrap();
    world.attach_shape(body, ball()).unwrap();
    let parent = world
        .create_body(BodyDesc3d::static_at(Vec3::X * 14.))
        .unwrap();
    let chunks = [0., 1.].map(|offset| {
        let mut shape = ball();
        shape.local_transform.p = Vec3::X * offset;
        FractureChunkDesc3d {
            shape,
            anchored: true,
        }
    });
    let bond = FractureBondDesc3d {
        a: 0,
        b: 1,
        centroid: Vec3::X * 0.5,
        normal: Vec3::X,
        area: 1.,
        strength: 2.,
        impulse_threshold: 0.,
    };
    let asset = FractureAsset3d::new(chunks.to_vec(), vec![bond]).unwrap();
    let fracture = FractureSystem3d::attach(&mut world, parent, asset.into()).unwrap();
    world.step(0.01).unwrap();
    let mut frame = LiveInspectorFrame::default();
    let mut scratch = LiveInspectorScratch::default();
    let mut capture = |frame: &mut LiveInspectorFrame| {
        capture_live_frame_3d_into(&world, origin, "scene", 0.01, &mut scratch, frame).unwrap();
        frame.push_fracture_stress(&world, origin, &fracture);
    };
    capture(&mut frame);
    let before = COUNTER.counts();
    for _ in 0..16 {
        capture(&mut frame);
    }
    assert_eq!(COUNTER.counts(), before);
    assert_eq!(frame.chunks.len(), 1);
    assert_eq!(frame.chunks[0].min, [-1.; 3]);
    assert_eq!(frame.lines.len(), 1);
    assert_eq!(frame.lines[0].a, [4., 0., 0.]);
    assert!(
        frame
            .contacts
            .iter()
            .any(|contact| contact.normal_impulse > 0. && contact.point[0] == 0.)
    );
    assert_eq!(
        frame.telemetry.phase_nanos(),
        Some(world.step_profile().nanos)
    );
    assert!(
        frame
            .shapes
            .iter()
            .any(|s| matches!(s.geometry, LiveInspectorGeometry::Ball { radius: 0.5, .. }))
    );
    frame
        .telemetry
        .extensions
        .push(LiveInspectorExtension { id: 9, value: 23 });
    let mut packet = Vec::new();
    baryx::delta::DeltaEncoder3d::new()
        .encode_delta(&world, &mut packet)
        .unwrap();
    check_binary_buffers(&frame, &packet);
    let json = frame.to_json();
    for key in [
        "\"contacts\":[{",
        "\"chunks\":[{",
        "\"lines\":[{",
        "\"normal_impulse\":",
    ] {
        assert!(json.contains(key));
    }
}

fn check_binary_buffers(frame: &LiveInspectorFrame, packet: &[u8]) {
    let mut out = Vec::new();
    let mut decoded = LiveInspectorFrame::default();
    for i in 0..16 {
        let before = COUNTER.counts();
        frame.write_binary(None, &mut out).unwrap();
        assert_eq!(decoded.decode_binary_into(&out).unwrap(), None);
        assert_eq!(&decoded, frame);
        frame.write_binary(Some(packet), &mut out).unwrap();
        assert_eq!(decoded.decode_binary_into(&out).unwrap(), Some(packet));
        assert!(decoded.bodies.is_empty());
        assert_eq!(decoded.shapes, frame.shapes);
        assert_eq!(decoded.telemetry, frame.telemetry);
        if i > 0 {
            assert_eq!(COUNTER.counts(), before);
        }
    }
}

#[cfg(feature = "2d")]
#[test]
fn warmed_2d_capture_contacts_and_binary_reuse() {
    let _guard = crate::MEASURE.lock().unwrap();
    use baryx::d2::*;
    use baryx::foundation::math::DVec2;
    if !isolated_allocator_test() {
        return;
    }
    macro_rules! check {
        ($world:expr,$encoder:expr,$origin:expr) => {{
            let mut world = $world;
            let origin = $origin;
            for desc in [
                BodyDesc2d::dynamic_at(WorldPos2::from_dvec2(
                    world.local_origin().offset(Vec2::Y * 0.99),
                )),
                BodyDesc2d::static_at(WorldPos2::from_dvec2(world.local_origin())),
            ] {
                let id = world.create_body(desc).unwrap();
                world
                    .attach_shape(
                        id,
                        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
                    )
                    .unwrap();
            }
            world.step(0.01).unwrap();
            let mut frame = LiveInspectorFrame::default();
            let mut scratch = LiveInspectorScratch2d::default();
            for i in 0..16 {
                let before = COUNTER.counts();
                capture_live_frame_2d_into(
                    &world,
                    origin,
                    "contacts",
                    0.01,
                    &mut scratch,
                    &mut frame,
                )
                .unwrap();
                if i > 0 {
                    assert_eq!(COUNTER.counts(), before);
                }
            }
            assert_eq!(frame.shapes.len(), 2);
            assert!(!frame.contacts.is_empty());
            assert_eq!(frame.contacts.len(), frame.stats.contacts as usize);
            assert!(frame.contacts[0].point[1].abs() < 1.);
            let mut packet = Vec::new();
            let mut encoder = $encoder;
            encoder.encode_delta(&world, &mut packet).unwrap();
            check_binary_buffers(&frame, &packet);
        }};
    }
    check!(
        World2d::new(),
        baryx::delta::DeltaEncoder2d::new(),
        DVec2::ZERO
    );
    #[cfg(feature = "f64-world")]
    check!(
        World2dF64::try_with_origin(DVec2::new(1e8, -1e8), Vec2::ZERO, Default::default()).unwrap(),
        baryx::delta::DeltaEncoder2dF64::new(),
        DVec2::new(1e8, -1e8)
    );
}

#[cfg(all(feature = "3d", feature = "f64-world"))]
#[test]
fn hybrid_3d_keyframe_then_incremental_update() {
    let _guard = crate::MEASURE.lock().unwrap();
    use baryx::d3::*;
    use baryx::delta::{DeltaDecoder3dF64, DeltaEncoder3dF64};
    if !isolated_allocator_test() {
        return;
    }
    let origin = DVec3::new(1e8, -1e8, 0.);
    let mut world = World3dF64::try_with_config(Vec3::ZERO, Default::default()).unwrap();
    let mut peer = World3dF64::try_with_config(Vec3::ZERO, Default::default()).unwrap();
    let desc = BodyDesc3d::dynamic_at(origin);
    let id = world.create_body(desc).unwrap();
    assert_eq!(id, peer.create_body(desc).unwrap());
    let shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
    world.attach_shape(id, shape.clone()).unwrap();
    peer.attach_shape(id, shape).unwrap();
    let mut encoder = DeltaEncoder3dF64::new();
    encoder.sync_baseline(&world);
    let mut frame = LiveInspectorFrame::default();
    let mut scratch = LiveInspectorScratch::default();
    let mut out = Vec::new();
    let mut decoded = LiveInspectorFrame::default();
    capture_live_frame_3d_into(&world, origin, "hybrid", 1. / 64., &mut scratch, &mut frame)
        .unwrap();
    frame.write_binary(None, &mut out).unwrap();
    assert_eq!(decoded.decode_binary_into(&out), Ok(None));
    assert_eq!(decoded, frame);
    world.set_body_velocity(id, Vec3::X, Vec3::ZERO).unwrap();
    world.step(1. / 64.).unwrap();
    let mut packet = Vec::new();
    encoder.encode_delta(&world, &mut packet).unwrap();
    let before = COUNTER.counts();
    capture_live_frame_3d_into(&world, origin, "hybrid", 1. / 64., &mut scratch, &mut frame)
        .unwrap();
    assert_eq!(COUNTER.counts(), before);
    check_binary_buffers(&frame, &packet);
    frame.write_binary(Some(&packet), &mut out).unwrap();
    let delta = decoded.decode_binary_into(&out).unwrap().unwrap();
    let update = DeltaDecoder3dF64::new()
        .apply_delta(&mut peer, delta)
        .unwrap();
    assert_eq!(update.base_tick, 0);
    assert_eq!(update.target_tick, 1);
    assert_eq!(
        peer.body_transform(id).unwrap().p,
        world.body_transform(id).unwrap().p
    );
}
