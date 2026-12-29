//! Compare the closest axial cast with the full welded collector.
use baryx_2d::{
    BodyDesc2d, QueryFilter2d, ShapeDesc2d, World2d,
    foundation::math::{Rot2, Transform2, Vec2},
    geom::{Box2d, Capsule2d, Shape2d},
};

fn tile() -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(1., 0.5)).unwrap()))
}
fn capsule() -> Shape2d {
    Shape2d::Capsule(Capsule2d::try_vertical(0.5, 0.5).unwrap())
}

#[test]
fn face_corner_flush_seam_step_tie_and_initial_contact() {
    for second in [
        None,
        Some(Vec2::ZERO),
        Some(Vec2::new(2., 0.)),
        Some(Vec2::new(2., 0.25)),
    ] {
        let mut w = World2d::new();
        for pos in [Some(Vec2::ZERO), second].into_iter().flatten() {
            let id = w.create_body(BodyDesc2d::static_at(pos)).unwrap();
            w.attach_shape(id, tile()).unwrap();
        }
        w.sync_queries().unwrap();
        for x in [0., 0.99, 1., 1.00001, 1.3, 1.49999, 1.5, 1.51, -1.3] {
            for y in [4., 1.5, 1., -4.] {
                let tf = Transform2 {
                    p: Vec2::new(x, y),
                    q: Rot2::IDENTITY,
                };
                let d = Vec2::new(-0., if y < 0. { 6. } else { -6. });
                let oracle = w
                    .cast_shape_with_collector(&capsule(), tf, d, QueryFilter2d::ALL, |_| true)
                    .unwrap();
                let hit = w.cast_shape(&capsule(), tf, d, QueryFilter2d::ALL).unwrap();
                assert_eq!(hit, oracle, "{tf:?} {second:?}");
                if second.is_none() && y == 4. && (x == 0. || x == 1.3) {
                    let h = hit.unwrap();
                    let t = if x == 0. { 2.5 / 6. } else { 2.6 / 6. };
                    assert!((h.fraction - t).abs() < 1.0e-6);
                    assert!(
                        (h.witness_target
                            - Vec2::new(baryx_2d::foundation::math::min_f32(x, 1.), 0.5))
                        .length()
                            < 1.0e-6
                    );
                    assert!((h.witness_target - h.witness_query).length() < 1.0e-6);
                    let n = if x == 0. {
                        Vec2::Y
                    } else {
                        Vec2::new(0.6, 0.8)
                    };
                    assert!((h.contact_normal - n).length() < 1.0e-6);
                }
            }
        }
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn submillimeter_offsets_at_100km() {
    use baryx_2d::{
        World2dF64,
        foundation::math::{DVec2, WorldTransform2F64},
    };
    let base = DVec2::new(100_000., -100_000.);
    let mut w = World2dF64::try_with_origin(base, Vec2::ZERO, Default::default()).unwrap();
    let mut top = None;
    for height in [0., 0.0001] {
        let id = w
            .create_body_f64(
                base + DVec2::new(0., height),
                BodyDesc2d::static_at(Vec2::ZERO),
            )
            .unwrap();
        top = Some(w.attach_shape(id, tile()).unwrap());
    }
    w.sync_queries().unwrap();
    for x in [0., 1.3] {
        let tf = WorldTransform2F64 {
            p: base + DVec2::new(x, 4.),
            q: Rot2::IDENTITY,
        };
        let d = Vec2::Y * -6.;
        let h = w.cast_shape(&capsule(), tf, d, QueryFilter2d::ALL).unwrap();
        assert_eq!(
            h,
            w.cast_shape_with_collector(&capsule(), tf, d, QueryFilter2d::ALL, |_| true)
                .unwrap()
        );
        assert_eq!(h.map(|h| h.shape), top);
    }
}
