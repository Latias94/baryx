use super::*;
use crate::{Box3d, gjk::convex, precision::wide};
use crate::{Capsule3d, Sphere3d};
use baryx_foundation::math::abs_f32;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub(super) fn rf(state: &mut u64, lo: f32, hi: f32) -> f32 {
    let u = ((splitmix64(state) >> 40) as f32) / ((1u32 << 24) as f32);
    lo + u * (hi - lo)
}

pub(super) fn rand_quat(state: &mut u64) -> Quat {
    let axis = Vec3::new(
        rf(state, -1.0, 1.0),
        rf(state, -1.0, 1.0),
        rf(state, -1.0, 1.0),
    )
    .normalize_or_zero();
    let axis = if axis == Vec3::ZERO { Vec3::Y } else { axis };
    Quat::from_axis_angle(
        axis,
        rf(state, -core::f32::consts::PI, core::f32::consts::PI),
    )
}

fn gjk_oracle(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    cube: Box3d,
    tb: Transform3,
    end: f32,
) -> Option<ShapeCastHit3d> {
    let b = Shape3d::Box(cube);
    let motion = Motion::new(a, ta, d, Vec3::ZERO, tb, end, 128, SimdMode::Scalar4)?;
    let target = convex(&b, SimdMode::Scalar4)?;
    motion.advance(
        &target,
        Some(&b),
        None,
        BackFaceMode::CollideWithBackFaces,
        None,
    )
}

fn check_against_oracle(
    label: &str,
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    cube: Box3d,
    tb: Transform3,
    end: f32,
) {
    let sweep = LinearRoundedBoxSweep3d::new(a, ta, d).expect("supported rounded-box sweep");
    let analytic = sweep
        .cast_box(cube, wide(tb.p), tb.q, f64::from(end))
        .expect("expected analytic handling");
    let oracle = gjk_oracle(a, ta, d, cube, tb, end);

    // Verify bit-exact SIMD parity through the public cast_shape_3d entry point.
    let via_pub_s = cast_shape_3d(a, ta, d, &Shape3d::Box(cube), tb, end, SimdMode::Scalar4);
    let via_pub_w = cast_shape_3d(a, ta, d, &Shape3d::Box(cube), tb, end, SimdMode::Wide4);
    let via_pub_a = cast_shape_3d(a, ta, d, &Shape3d::Box(cube), tb, end, SimdMode::Auto);
    assert_eq!(via_pub_s, analytic, "{label}: public Scalar4 != analytic");
    assert_eq!(via_pub_s, via_pub_w, "{label}: Scalar4 != Wide4");
    assert_eq!(via_pub_s, via_pub_a, "{label}: Scalar4 != Auto");
    #[cfg(target_arch = "x86_64")]
    {
        let via_pub_avx = cast_shape_3d(a, ta, d, &Shape3d::Box(cube), tb, end, SimdMode::Avx2);
        assert_eq!(via_pub_s, via_pub_avx, "{label}: Scalar4 != Avx2");
    }

    match (analytic, oracle) {
        (None, None) => {}
        (Some(ah), Some(oh)) => {
            // Skip exact status comparison when GJK hit its iteration cap on a grazing ray.
            if oh.status == ShapeCastStatus::IterationCap {
                return;
            }
            assert_eq!(
                ah.status, oh.status,
                "{label}: status mismatch analytic={ah:?} oracle={oh:?}"
            );
            assert!(
                abs_f32(ah.fraction - oh.fraction) <= 2.5e-4,
                "{label}: fraction mismatch {} vs {} (analytic={ah:?} oracle={oh:?})",
                ah.fraction,
                oh.fraction
            );
            assert!(
                abs_f32(ah.separation - oh.separation) <= 2.5e-4,
                "{label}: separation mismatch {} vs {}",
                ah.separation,
                oh.separation
            );
            // When deeply inside near an equal-depth tie between two box faces, normal axis
            // tie-breaking can differ by 90 deg while separation agrees.
            if ah.status != ShapeCastStatus::InitialOverlap || ah.separation > -0.2 {
                assert!(
                    ah.contact_normal.dot(oh.contact_normal) > 0.995,
                    "{label}: normal mismatch {:?} vs {:?} (analytic={ah:?} oracle={oh:?})",
                    ah.contact_normal,
                    oh.contact_normal
                );
            }
            if ah.status == ShapeCastStatus::Hit {
                assert!(
                    (ah.witness_query - ah.witness_target).length() <= 1.0e-4,
                    "{label}: witnesses diverged {:?} vs {:?}",
                    ah.witness_query,
                    ah.witness_target
                );
            }
        }
        (Some(ah), None) => {
            // Analytic exact solver can catch ultra-grazing tangencies that GJK CA misses
            // due to finite conservative margin. Verify such hits are truly grazing.
            assert!(
                ah.status == ShapeCastStatus::Hit
                    && abs_f32(ah.contact_normal.dot(d.normalize_or_zero())) < 0.05,
                "{label}: unexpected analytic hit without oracle hit: {ah:?}"
            );
        }
        (None, Some(oh)) => {
            assert!(
                oh.status == ShapeCastStatus::IterationCap || oh.separation > 0.0,
                "{label}: analytic missed confirmed oracle hit: {oh:?}"
            );
        }
    }
}

#[test]
fn analytic_rounded_box_matches_gjk_oracle_across_random_sphere_and_capsule_configs() {
    let mut rng = 0xC495_0B80_2026_u64;

    // 1. 200 random spheres (centered & eccentric) vs randomly oriented OBBs (face/edge/corner/miss/overlap).
    for i in 0..200 {
        let center = if i % 3 == 0 {
            Vec3::new(
                rf(&mut rng, -0.3, 0.3),
                rf(&mut rng, -0.3, 0.3),
                rf(&mut rng, -0.3, 0.3),
            )
        } else {
            Vec3::ZERO
        };
        let radius = rf(&mut rng, 0.08, 0.75);
        let sphere = Shape3d::Sphere(Sphere3d::try_new_at(center, radius).unwrap());
        let cube = Box3d::try_new(Vec3::new(
            rf(&mut rng, 0.05, 1.5),
            rf(&mut rng, 0.05, 1.5),
            rf(&mut rng, 0.05, 1.5),
        ))
        .unwrap();
        let tb = Transform3 {
            p: Vec3::new(
                rf(&mut rng, -2.0, 2.0),
                rf(&mut rng, -2.0, 2.0),
                rf(&mut rng, -2.0, 2.0),
            ),
            q: if i % 4 == 0 {
                Quat::IDENTITY
            } else {
                rand_quat(&mut rng)
            },
        };
        let ta = Transform3 {
            p: tb.p
                + Vec3::new(
                    rf(&mut rng, -3.5, 3.5),
                    rf(&mut rng, -3.5, 3.5),
                    rf(&mut rng, -3.5, 3.5),
                ),
            q: if i % 3 == 0 {
                rand_quat(&mut rng)
            } else {
                Quat::IDENTITY
            },
        };
        let d = if i % 15 == 0 {
            Vec3::ZERO
        } else if i % 5 == 0 {
            // Aim near an edge or corner of the OBB.
            let corner = tb.p
                + tb.q.rotate(Vec3::new(
                    cube.half_extents.x,
                    cube.half_extents.y,
                    cube.half_extents.z * 0.8,
                ));
            (corner - ta.p) * rf(&mut rng, 0.8, 1.6)
        } else {
            (tb.p - ta.p) * rf(&mut rng, -0.5, 2.0)
                + Vec3::new(
                    rf(&mut rng, -1.5, 1.5),
                    rf(&mut rng, -1.5, 1.5),
                    rf(&mut rng, -1.5, 1.5),
                )
        };
        let end = if i % 7 == 0 {
            rf(&mut rng, 0.2, 0.9)
        } else {
            1.0
        };
        check_against_oracle(&alloc::format!("sphere-{i}"), &sphere, ta, d, cube, tb, end);
    }

    // 2. 200 random axis-aligned capsules (vertical & horizontal, face/rim/corner/diagonal/OBB-90deg).
    for i in 0..200 {
        let radius = rf(&mut rng, 0.08, 0.5);
        let hh = rf(&mut rng, 0.1, 0.8);
        let axis = i % 3;
        let e = match axis {
            0 => Vec3::X,
            1 => Vec3::Y,
            _ => Vec3::Z,
        };
        let offset = if i % 4 == 0 {
            Vec3::new(
                rf(&mut rng, -0.2, 0.2),
                rf(&mut rng, -0.2, 0.2),
                rf(&mut rng, -0.2, 0.2),
            )
        } else {
            Vec3::ZERO
        };
        let cap = Shape3d::Capsule(
            Capsule3d::try_from_segment(offset - e * hh, offset + e * hh, radius).unwrap(),
        );
        let cube = Box3d::try_new(Vec3::new(
            rf(&mut rng, 0.1, 1.2),
            rf(&mut rng, 0.1, 1.2),
            rf(&mut rng, 0.1, 1.2),
        ))
        .unwrap();
        let q = if i % 5 == 0 {
            // Rotated OBB with matching capsule orientation (box-local aligned!).
            rand_quat(&mut rng)
        } else {
            Quat::IDENTITY
        };
        let tb = Transform3 {
            p: Vec3::new(
                rf(&mut rng, -2.0, 2.0),
                rf(&mut rng, -2.0, 2.0),
                rf(&mut rng, -2.0, 2.0),
            ),
            q,
        };
        let ta = Transform3 {
            p: tb.p
                + if i % 2 == 0 {
                    // Rim/edge stress: place near the transverse edge of the box.
                    let edge_x = cube.half_extents.x + rf(&mut rng, -0.2, radius * 1.15);
                    let edge_z = rf(
                        &mut rng,
                        -cube.half_extents.z - radius,
                        cube.half_extents.z + radius,
                    );
                    q.rotate(Vec3::new(
                        edge_x,
                        cube.half_extents.y + hh + radius + rf(&mut rng, -0.3, 2.5),
                        edge_z,
                    ))
                } else {
                    Vec3::new(
                        rf(&mut rng, -3.0, 3.0),
                        rf(&mut rng, -3.0, 3.0),
                        rf(&mut rng, -3.0, 3.0),
                    )
                },
            q,
        };
        let d = if i % 2 == 0 {
            q.rotate(-Vec3::Y * rf(&mut rng, 1.5, 6.0))
        } else if i % 13 == 0 {
            Vec3::ZERO
        } else {
            (tb.p - ta.p) * rf(&mut rng, -0.3, 1.8)
                + Vec3::new(
                    rf(&mut rng, -1.2, 1.2),
                    rf(&mut rng, -1.2, 1.2),
                    rf(&mut rng, -1.2, 1.2),
                )
        };
        let end = if i % 9 == 0 {
            rf(&mut rng, 0.3, 0.95)
        } else {
            1.0
        };
        check_against_oracle(&alloc::format!("capsule-{i}"), &cap, ta, d, cube, tb, end);
    }

    // 3. Explicit edge cases: exact boundary touch (ZeroMotion, Separating, Hit) & deep overlap.
    // Uses exact binary floats (3/16, 4/16, 5/16 Pythagorean triple) so f32 and f64 agree at t=0.
    let cap = Shape3d::Capsule(Capsule3d::try_vertical(0.25, 0.3125).unwrap());
    let cube = Box3d::try_new(Vec3::splat(0.5)).unwrap();
    for (name, p, d) in [
        ("touch-zero", Vec3::new(0.0, 1.0625, 0.0), Vec3::ZERO),
        ("touch-sep", Vec3::new(0.0, 1.0625, 0.0), Vec3::Y * 2.0),
        ("touch-hit", Vec3::new(0.0, 1.0625, 0.0), -Vec3::Y * 2.0),
        ("rim-touch-sep", Vec3::new(0.6875, 1.0, 0.0), Vec3::Y * 2.0),
        ("deep-inside", Vec3::new(0.1, 0.2, 0.05), -Vec3::Y * 2.0),
        ("side-rim", Vec3::new(0.6875, 2.0, 0.0), -Vec3::Y * 3.0),
        ("corner-rim", Vec3::new(0.625, 2.0, 0.625), -Vec3::Y * 3.0),
        ("side-slide-miss", Vec3::new(0.85, 2.0, 0.0), -Vec3::Y * 3.0),
    ] {
        check_against_oracle(
            name,
            &cap,
            Transform3 {
                p,
                q: Quat::IDENTITY,
            },
            d,
            cube,
            Transform3::IDENTITY,
            1.0,
        );
    }
}

#[test]
fn oblique_capsule_defers_to_general_sweep() {
    let cap = Shape3d::Capsule(Capsule3d::try_vertical(0.4, 0.2).unwrap());
    let cube = Box3d::try_new(Vec3::splat(0.5)).unwrap();
    let ta = Transform3 {
        p: Vec3::new(0.2, 2.5, 0.0),
        q: Quat::from_axis_angle(Vec3::Z, 0.65),
    };
    let sweep = LinearRoundedBoxSweep3d::new(&cap, ta, -Vec3::Y * 4.0).unwrap();
    assert!(
        sweep
            .cast_box(cube, DVec3::ZERO, Quat::IDENTITY, 1.0)
            .is_none(),
        "oblique capsule must return None so caller uses general GJK sweep"
    );
    let hit = cast_shape_3d(
        &cap,
        ta,
        -Vec3::Y * 4.0,
        &Shape3d::Box(cube),
        Transform3::IDENTITY,
        1.0,
        SimdMode::Auto,
    )
    .expect("oblique capsule must still hit via general fallback");
    assert_eq!(hit.status, ShapeCastStatus::Hit);
}

const BOX_MODES: &[SimdMode] = &[
    SimdMode::Scalar4,
    SimdMode::Wide4,
    #[cfg(target_arch = "x86_64")]
    SimdMode::Avx2,
];

fn assert_same_cast(a: Option<ShapeCastHit3d>, b: Option<ShapeCastHit3d>) {
    assert_eq!(a, b);
    if let (Some(a), Some(b)) = (a, b) {
        let bits = |v: Vec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
        let wide_bits = |v: DVec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
        let vectors = |h: ShapeCastHit3d| {
            [
                h.contact_normal,
                h.surface_normal,
                h.witness_query,
                h.witness_target,
            ]
            .map(bits)
        };
        assert_eq!(vectors(a), vectors(b));
        assert_eq!(
            a.precise_witnesses.map(wide_bits),
            b.precise_witnesses.map(wide_bits)
        );
        assert_eq!(a.fraction.to_bits(), b.fraction.to_bits());
        assert_eq!(a.precise_fraction.to_bits(), b.precise_fraction.to_bits());
        assert_eq!(a.separation.to_bits(), b.separation.to_bits());
    }
}

fn floor_triangle() -> crate::trimesh::SurfaceTriangle {
    crate::trimesh::SurfaceTriangle {
        vertices: [
            Vec3::new(-4., 0., -4.),
            Vec3::new(0., 0., 4.),
            Vec3::new(4., 0., -4.),
        ],
        normal: Vec3::Y,
        ..Default::default()
    }
}

#[test]
fn rotating_offset_sphere_reenters_front_of_one_sided_triangle() {
    let shape = Shape3d::Sphere(Sphere3d::try_new_at(-Vec3::Y, 0.1).unwrap());
    for &mode in BOX_MODES {
        let cast = |end, bf| {
            Motion::new(
                &shape,
                Transform3::IDENTITY,
                Vec3::ZERO,
                Vec3::Z * core::f32::consts::TAU,
                Transform3::IDENTITY,
                end,
                64,
                mode,
            )
            .unwrap()
            .cast_face(floor_triangle(), bf)
        };
        let back = cast(1., BackFaceMode::DoubleSided).unwrap();
        assert!(back.back_face && back.fraction < 0.25);
        assert!(cast(0.5, BackFaceMode::IgnoreBackFaces).is_none());
        // Also start behind a finite face and swing around its open edge,
        // without touching on the rising half of the orbit.
        let mut partial = floor_triangle();
        for p in &mut partial.vertices {
            p.x -= 2.;
        }
        let around = Motion::new(
            &shape,
            Transform3::IDENTITY,
            Vec3::ZERO,
            Vec3::Z * core::f32::consts::TAU,
            Transform3::IDENTITY,
            1.,
            64,
            mode,
        )
        .unwrap()
        .cast_face(partial, BackFaceMode::IgnoreBackFaces)
        .unwrap();
        assert_eq!(around.status, ShapeCastStatus::Hit);
        assert!((around.fraction - 0.73406).abs() < 1e-4);
        let front = cast(1., BackFaceMode::IgnoreBackFaces).unwrap();
        assert_eq!(front.status, ShapeCastStatus::Hit);
        assert!(!front.back_face && front.contact_normal.y > 0.999);
        assert!((front.fraction - 0.73406).abs() < 1e-4, "{front:?}");
    }
}

#[test]
fn grazing_rotating_box_resolves_twenty_microns_in_four_iterations() {
    // At mid-arc the descending corner's vertical velocity cancels the rise.
    let half = Vec3::new(0.25, 0.65, 0.02);
    let shape = Shape3d::Box(Box3d::try_new(half).unwrap());
    let omega = Vec3::Z * 0.06;
    // Keep the same support corner throughout by choosing a nonzero mid angle.
    let mid = Quat::from_axis_angle(Vec3::Z, 0.12).rotate(Vec3::new(half.x, half.y, 0.));
    let rise = omega.z * mid.x;
    for clearance in [0.00002, -0.00002] {
        let pose = Transform3 {
            p: Vec3::Y * (mid.y - rise * 0.5 + clearance),
            q: Quat::from_axis_angle(Vec3::Z, 0.09),
        };
        let cast = |mode| {
            Motion::new(
                &shape,
                pose,
                Vec3::Y * rise,
                omega,
                Transform3::IDENTITY,
                1.,
                if clearance > 0. { 1 } else { 4 },
                mode,
            )
            .unwrap()
            .cast_face(floor_triangle(), BackFaceMode::DoubleSided)
        };
        let result = cast(SimdMode::Scalar4);
        if clearance > 0. {
            assert!(result.is_none(), "{result:?}");
        } else {
            let hit = result.unwrap();
            assert_eq!(hit.status, ShapeCastStatus::Hit, "{hit:?}");
            assert!((0.33..0.40).contains(&hit.fraction), "{hit:?}");
        }
        for &mode in BOX_MODES {
            assert_same_cast(result, cast(mode));
        }
    }
}

#[test]
fn translating_box_triangle_sat_matches_gjk_on_1000_random_casts() {
    let mut state = 0x5397_21aa_0088;
    let vector = |s: &mut u64, lo, hi| Vec3::new(rf(s, lo, hi), rf(s, lo, hi), rf(s, lo, hi));
    let mut hits = 0;
    for i in 0..1000 {
        let shape = Shape3d::Box(Box3d::try_new(vector(&mut state, 0.1, 0.7)).unwrap());
        let ta = Transform3 {
            p: vector(&mut state, -2., 2.),
            q: rand_quat(&mut state),
        };
        let tb = Transform3 {
            p: vector(&mut state, -0.4, 0.4),
            q: rand_quat(&mut state),
        };
        let vertices = core::array::from_fn(|_| vector(&mut state, -1., 1.));
        let f = crate::trimesh::SurfaceTriangle {
            vertices,
            normal: crate::trimesh::triangle_normal(vertices),
            ..Default::default()
        };
        let d = if i % 2 == 0 {
            (tb.p - ta.p) * 1.5
        } else {
            vector(&mut state, -3., 3.)
        };
        let motion = |mode| Motion::new(&shape, ta, d, Vec3::ZERO, tb, 1., 128, mode).unwrap();
        let bf = BackFaceMode::DoubleSided;
        let oracle = motion(SimdMode::Scalar4).advance(
            &crate::gjk::ShapeSupport::Triangle(&vertices),
            None,
            Some(f),
            bf,
            None,
        );
        let cast = |mode| motion(mode).cast_face(f, bf);
        let result = cast(SimdMode::Scalar4);
        for &mode in BOX_MODES {
            assert_same_cast(result, cast(mode));
        }
        assert_eq!(
            result.is_some(),
            oracle.is_some(),
            "case {i}: {result:?} vs {oracle:?}"
        );
        if let (Some(a), Some(b)) = (result, oracle) {
            hits += 1;
            assert_ne!(a.status, ShapeCastStatus::IterationCap);
            assert!(
                (a.fraction - b.fraction).abs() < 0.00025,
                "case {i}: {a:?} vs {b:?}"
            );
        }
    }
    assert!((250..750).contains(&hits));
}

#[test]
fn box_triangle_linear_endpoint_overlap_and_back_face() {
    let shape = Shape3d::Box(Box3d::try_new(Vec3::splat(0.25)).unwrap());
    let f = floor_triangle();
    for &mode in BOX_MODES {
        let cast = |height, dy, bf| {
            Motion::new(
                &shape,
                Transform3 {
                    p: Vec3::Y * height,
                    ..Transform3::IDENTITY
                },
                Vec3::Y * dy,
                Vec3::ZERO,
                Transform3::IDENTITY,
                1.,
                1,
                mode,
            )
            .unwrap()
            .cast_face(f, bf)
        };
        let front = BackFaceMode::IgnoreBackFaces;
        let hit = cast(1.25, -1., front).unwrap();
        assert_eq!(hit.status, ShapeCastStatus::Hit);
        assert_eq!(hit.precise_fraction, 1.);
        assert_eq!(hit.contact_normal, Vec3::Y);
        assert!(cast(1.25002, -1., front).is_none());
        assert_eq!(
            cast(0.125, 0., front).unwrap().status,
            ShapeCastStatus::InitialOverlap
        );
        assert_eq!(
            cast(0.25, 1., front).unwrap().status,
            ShapeCastStatus::Separating
        );
        assert!(cast(-1.25, 2., front).is_none());
        assert!(
            cast(-1.25, 2., BackFaceMode::DoubleSided)
                .unwrap()
                .back_face
        );
    }
}

#[test]
fn rotating_thin_box_hits_mesh_between_clear_endpoints() {
    let shape = Shape3d::Box(Box3d::try_new(Vec3::new(1., 0.005, 0.01)).unwrap());
    let f = floor_triangle();
    let mesh = Shape3d::TriMesh(alloc::sync::Arc::new(
        crate::TriMesh3d::try_new(f.vertices.to_vec(), alloc::vec![[0, 1, 2]])
            .unwrap()
            .with_back_face_mode(BackFaceMode::IgnoreBackFaces),
    ));
    let cast = |mode| {
        cast_shape_nonlinear_3d(
            &shape,
            Transform3 {
                p: Vec3::Y * 0.9,
                ..Transform3::IDENTITY
            },
            Vec3::ZERO,
            Vec3::Z * core::f32::consts::PI,
            &mesh,
            Transform3::IDENTITY,
            1.,
            64,
            mode,
        )
    };
    let result = cast(SimdMode::Scalar4);
    let hit = result.unwrap();
    assert_eq!(hit.status, ShapeCastStatus::Hit, "{hit:?}");
    assert!((0.34..0.37).contains(&hit.fraction));
    for &mode in BOX_MODES {
        assert_same_cast(result, cast(mode));
    }
}

#[test]
fn rotating_box_grazing_edge_resolves_without_gjk_stall() {
    // The bottom Z edge crosses a tilted triangle's X edge. Its interior
    // recedes below the edge, so neither face normal separates this graze.
    let half = Vec3::new(0.25, 0.65, 0.08);
    let shape = Shape3d::Box(Box3d::try_new(half).unwrap());
    let spin = 0.12;
    let mid = Quat::from_axis_angle(Vec3::Z, 0.21).rotate(Vec3::new(half.x, half.y, 0.));
    let rise = spin * mid.x;
    for tilt in [0., 0.37, -0.89, 1.47] {
        let q = Quat::from_axis_angle(Vec3::new(2., -1., 3.).normalize_or_zero(), tilt);
        let vertices = [-Vec3::X * 2., Vec3::new(0., -2., 1.), Vec3::X * 2.].map(|v| q.rotate(v));
        let face = crate::trimesh::SurfaceTriangle {
            vertices,
            normal: crate::trimesh::triangle_normal(vertices),
            ..Default::default()
        };
        for clearance in [0.00002, -0.00002] {
            let pose = Transform3 {
                p: q.rotate(Vec3::Y * (mid.y - rise * 0.5 + clearance)),
                q: q * Quat::from_axis_angle(Vec3::Z, 0.15),
            };
            let cast = |mode| {
                Motion::new(
                    &shape,
                    pose,
                    q.rotate(Vec3::Y * rise),
                    q.rotate(Vec3::Z * spin),
                    Transform3::IDENTITY,
                    1.,
                    4,
                    mode,
                )
                .unwrap()
                .cast_face(face, BackFaceMode::DoubleSided)
            };
            let hit = cast(SimdMode::Scalar4);
            if clearance > 0. {
                assert!(hit.is_none(), "tilt {tilt}: {hit:?}");
            } else {
                let h = hit.unwrap();
                assert_eq!(h.status, ShapeCastStatus::Hit, "tilt {tilt}: {h:?}");
                assert!((0.39..0.47).contains(&h.fraction), "{h:?}");
            }
            for &mode in BOX_MODES {
                assert_same_cast(hit, cast(mode));
            }
        }
    }
}

#[test]
fn deep_mesh_queries_fit_half_megabyte_stack() {
    extern crate std;
    std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(|| {
            let mesh = crate::TriMesh3d::try_new(
                floor_triangle().vertices.to_vec(),
                alloc::vec![[0, 1, 2]],
            )
            .unwrap();
            let mut out = alloc::vec::Vec::with_capacity(8);
            let id = Transform3::IDENTITY;
            let pose = |y| Transform3 {
                p: Vec3::Y * y,
                ..id
            };
            let mode = SimdMode::Scalar4;
            for shape in [
                Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()),
                Shape3d::Cylinder(crate::Cylinder3d::try_new(0.5, 0.3).unwrap()),
            ] {
                crate::collide_shape_trimesh_3d(
                    &shape,
                    pose(0.28),
                    &mesh,
                    id,
                    0.01,
                    mode,
                    &mut out,
                );
                assert!(!out.is_empty());
                let hit =
                    cast_shape_trimesh_3d(&shape, pose(1.), -Vec3::Y, &mesh, id, 1., mode).unwrap();
                assert_eq!(hit.status, ShapeCastStatus3d::Hit);
                let surface = Shape3d::TriMesh(alloc::sync::Arc::new(mesh.clone()));
                assert!(
                    collide_shape_3d(&shape, pose(0.28), &surface, id, 0.01, mode).point_count > 0
                );
                assert!(
                    cast_shape_nonlinear_3d(
                        &shape,
                        pose(1.),
                        -Vec3::Y,
                        Vec3::Z * 0.02,
                        &surface,
                        id,
                        1.,
                        128,
                        mode
                    )
                    .is_some()
                );
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn unbounded_cap_sentinel_is_consistent_during_projection() {
    let x = 0.875 * f32::MAX;
    let v = Vec3::new(x, -1., 2.);
    for cap in [0.5 * f32::MAX, 0.75 * f32::MAX, f32::MAX] {
        let caps = Vec3::new(cap, 3., 1.);
        let result = solve_planes_3d(&[ConstraintPlane3d::fixed(Vec3::Y)], v, caps);
        assert_eq!(result, Vec3::new(x, 0., 1.));
    }
}

#[test]
fn collector_drain_and_clear_retain_no_stale_faces() {
    let shape = Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap());
    let hit = cast_shape_3d(
        &shape,
        Transform3::IDENTITY,
        Vec3::X,
        &shape,
        Transform3 {
            p: Vec3::X,
            ..Transform3::IDENTITY
        },
        1.,
        SimdMode::Scalar4,
    )
    .unwrap();
    let mut collector = InternalEdgeRemovingCollector3d::new();
    collector.add_edge(hit, 0, 0);
    collector.add_face(hit, 0, 0);
    collector.clear();
    collector.add_face(hit, 0, 0);
    let mut out = alloc::vec::Vec::new();
    collector.drain_with(0.25, |h| out.push(h));
    assert_eq!(out, [hit]);
    collector.drain_with(0.25, |_| panic!("stale hit"));
}

#[test]
fn cast_rejects_ghost_vertex_cone() {
    let o = Vec3::ZERO;
    let mesh = crate::TriMesh3d::try_new_with_ghost_halo(
        alloc::vec![o, Vec3::Z, Vec3::X],
        alloc::vec![[0, 1, 2]],
        alloc::vec![[o, -Vec3::Z, -Vec3::X]],
    )
    .unwrap();
    let ball = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
    let start = Transform3 {
        p: Vec3::new(-0.15, 0.48, -0.15),
        q: Quat::IDENTITY,
    };
    let hit = cast_shape_trimesh_3d(
        &ball,
        start,
        (Vec3::X + Vec3::Z) * 0.5,
        &mesh,
        Transform3::IDENTITY,
        1.,
        SimdMode::Scalar4,
    );
    assert!(hit.is_none_or(|h| h.contact_normal.y > 0.9999), "{hit:?}");
}

#[test]
fn rounded_box_tangent_preserves_first_contact_time() {
    let a = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
    let cube = Box3d::try_new(Vec3::splat(1.)).unwrap();
    let ta = Transform3 {
        p: Vec3::new(-3., 1.5, 0.),
        ..Transform3::IDENTITY
    };
    let d = Vec3::X * 4.;
    let hit = cast_shape_3d(
        &a,
        ta,
        d,
        &Shape3d::Box(cube),
        Transform3::IDENTITY,
        1.,
        SimdMode::Scalar4,
    )
    .unwrap();
    assert_eq!(hit.status, ShapeCastStatus::Hit);
    assert!((hit.precise_fraction - 0.5).abs() <= f64::EPSILON);
}

#[test]
fn mesh_sweep_context_streams_overflow_in_uncached_order() {
    use alloc::vec::Vec;
    let mut context = MeshSweepContext::default();
    let shape = Shape3d::Box(Box3d::try_new(Vec3::splat(0.1)).unwrap());
    let start = Transform3 {
        p: Vec3::Y,
        ..Transform3::IDENTITY
    };
    let d = -Vec3::Y * 2.;
    for count in [8, 9, 24, 3] {
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        for i in 0..count {
            let y = 0.03 * i as f32;
            vertices.extend([
                Vec3::new(-2., y, -2.),
                Vec3::new(0., y, 2.),
                Vec3::new(2., y, -2.),
            ]);
            triangles.push([3 * i, 3 * i + 1, 3 * i + 2]);
        }
        let mesh = alloc::sync::Arc::new(crate::TriMesh3d::try_new(vertices, triangles).unwrap());
        let target = Shape3d::TriMesh(mesh.clone());
        let mut expected = Vec::new();
        visit_pivot_hits_3d(
            &shape,
            start,
            d,
            Vec3::ZERO,
            Vec3::ZERO,
            &target,
            Transform3::IDENTITY,
            Vec3::ZERO,
            Vec3::ZERO,
            1.,
            SimdMode::Scalar4,
            |h| expected.push(h),
        );
        assert_eq!(expected.len(), count as usize);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
            let mut actual = Vec::new();
            context.visit(
                &shape,
                start,
                d,
                Vec3::ZERO,
                Vec3::ZERO,
                &mesh,
                Transform3::IDENTITY,
                1.,
                ShapeQueryOptions3d::default(),
                mode,
                |hit, cache| {
                    assert_eq!(cache.is_some(), count <= 8);
                    actual.push(hit);
                },
            );
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn rounded_cylinder_support_and_sharp_limit() {
    use crate::{ConvexSupport3d, Cylinder3d};
    let c = Cylinder3d::try_new(0.4, 0.6).unwrap();
    for invalid in [-0.01, 0.401, f32::NAN, f32::INFINITY] {
        assert!(c.rounded_support(invalid).is_err());
    }
    for c in [
        c,
        Cylinder3d::try_new(0.6, 0.4).unwrap(),
        Cylinder3d::try_new(0.4, 0.4).unwrap(),
    ] {
        for b in [0., 0.1, 0.4] {
            let rounded = c.rounded_support(b).unwrap();
            assert_eq!(rounded.radius(), b);
            for n in [
                Vec3::X,
                -Vec3::Y,
                Vec3::Z,
                Vec3::new(3., -4., 5.).normalize_or_zero(),
            ] {
                let h = (c.radius - b) * Vec3::Y.cross(n).length()
                    + (c.half_height - b) * n.y.abs()
                    + b;
                assert!((rounded.support(n).dot(n) + rounded.radius() - h).abs() < 2e-7);
                if b == 0. {
                    assert_eq!(rounded.support(n), c.support(n));
                }
            }
        }
    }
}

#[test]
fn wheel_sweep_meets_flat_step_and_curb_on_the_shoulder_arc() {
    use crate::Cylinder3d;
    let cylinder = Cylinder3d::try_new(0.4, 0.6).unwrap();
    let sharp = Shape3d::Cylinder(cylinder);
    let zero = Shape3d::from(cylinder.rounded_support(0.).unwrap());
    assert!(matches!(zero, Shape3d::Cylinder(_)));
    let rounded = Shape3d::from(cylinder.rounded_support(0.1).unwrap());
    let start = Transform3 {
        p: Vec3::Y * 2.,
        q: Quat::from_axis_angle(Vec3::X, core::f32::consts::FRAC_PI_2),
    };
    // The axle lies along Z. At the curb the core is 0.06 from the
    // edge laterally, leaving 0.08 vertical reach on the 0.1 shoulder.
    for (top, edge, reach) in [(0., -1., 0.6), (0.2, 0., 0.6), (0.2, 0.36, 0.58)] {
        let target = Shape3d::Box(Box3d::try_new(Vec3::new(1., 0.25, 1.)).unwrap());
        let pose = Transform3 {
            p: Vec3::new(0., top - 0.25, edge + 1.),
            ..Transform3::IDENTITY
        };
        let cast = |shape, mode| {
            cast_shape_3d(shape, start, -Vec3::Y * 2., &target, pose, 1., mode).unwrap()
        };
        let hit = cast(&rounded, SimdMode::Scalar4);
        assert_eq!(hit.status, ShapeCastStatus::Hit);
        assert!(
            (hit.fraction - (2. - top - reach) / 2.).abs() < 1e-4,
            "{hit:?}"
        );
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            assert_eq!(cast(&zero, mode), cast(&sharp, mode));
            assert_eq!(cast(&rounded, mode), hit);
        }
    }
}

#[test]
fn rotating_box_separating_witness_reenters_static_wall() {
    let f = f32::from_bits;
    let query = Shape3d::Box(Box3d::try_new(Vec3::new(0.399, 0.2, 0.22)).unwrap());
    let target = Shape3d::Box(Box3d::try_new(Vec3::new(30., 10., 1.)).unwrap());
    let start = Transform3 {
        p: Vec3::ZERO,
        q: Quat::from_xyzw(f(0x3cf40c48), f(0x3c60cf58), f(0x3befe468), f(0x3f7fdafc)),
    };
    let translation = Vec3::new(f(0x3d415f86), f(0xbb1f6129), f(0x3e09ac3b));
    let angular = Vec3::new(f(0xbdb469c4), f(0xbeb01c4f), f(0xbd88cb90));
    let z = f(0x3f9f01ea);
    for z in [z, z.next_down(), z.next_up()] {
        let wall = Transform3 {
            p: Vec3::new(f(0x404c9ec7), f(0x411c7fa0), z),
            q: Quat::IDENTITY,
        };
        let cast = |mode| {
            cast_shape_nonlinear_3d(
                &query,
                start,
                translation,
                angular,
                &target,
                wall,
                1.,
                128,
                mode,
            )
        };
        let result = cast(SimdMode::Scalar4);
        let hit = result.unwrap();
        assert_eq!(hit.status, ShapeCastStatus::Hit, "{hit:?}");
        assert!((0.08..0.09).contains(&hit.fraction), "{hit:?}");
        assert!(hit.witness_query.x > 0.38 && hit.contact_normal.z < -0.999);
        for &mode in BOX_MODES {
            assert_same_cast(result, cast(mode));
        }
    }
}

#[test]
fn separating_orbit_requires_a_proof_or_a_conservative_stop() {
    let sphere = Shape3d::Sphere(Sphere3d::try_new_at(Vec3::X * 0.15, 0.5).unwrap());
    let platform = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap());
    let start = Transform3 {
        p: Vec3::Y - Vec3::X * 0.15,
        ..Transform3::IDENTITY
    };
    let target = Transform3 {
        p: Vec3::X * 0.4,
        ..Transform3::IDENTITY
    };
    let angular = Vec3::Z * core::f32::consts::TAU;
    let cast = |end, budget| {
        cast_shape_nonlinear_3d(
            &sphere,
            start,
            Vec3::ZERO,
            angular,
            &platform,
            target,
            end,
            budget,
            SimdMode::Scalar4,
        )
        .unwrap()
    };
    assert_eq!(cast(0.125, 128).status, ShapeCastStatus::Separating);
    let capped = cast(1., 1);
    assert_eq!(capped.status, ShapeCastStatus::IterationCap);
    assert_eq!(capped.fraction, 0.);
    // At three quarters of a turn the center is (-0.15, 0.85, 0).
    // The nearest point on the finite box is (-0.1, 0.5, 0).
    let center = start.p - Vec3::Y * 0.15;
    assert!((center - Vec3::new(-0.1, 0.5, 0.)).length() < 0.5);
    let hit = cast(1., 128);
    assert_eq!(hit.status, ShapeCastStatus::Hit);
    assert!(
        (0.5..0.75).contains(&hit.fraction) && hit.contact_normal.x < 0.,
        "{hit:?}"
    );
}

#[test]
fn normalized_pivot_lever_reverses_the_initial_velocity_on_either_side() {
    let sphere = Shape3d::Sphere(Sphere3d::try_new_at(Vec3::X, 0.5).unwrap());
    let plate = Shape3d::Box(Box3d::try_new(Vec3::new(3., 0.5, 3.)).unwrap());
    let pose = Transform3 {
        p: Vec3::Y,
        q: Quat::from_xyzw(0., 0.99975586, 0., 0.),
    };
    let arm = Vec3::X * 0.999025;
    let spin = Vec3::Z * (3.5 * core::f32::consts::PI);
    let mode = SimdMode::Scalar4;
    let forward = cast_shape_about_pivot_3d(
        &sphere,
        pose,
        Vec3::ZERO,
        spin,
        arm,
        &plate,
        Transform3::IDENTITY,
        1.,
        mode,
    )
    .unwrap();
    let mut reverse = None;
    visit_pivot_hits_3d(
        &plate,
        Transform3::IDENTITY,
        Vec3::ZERO,
        Vec3::ZERO,
        Vec3::ZERO,
        &sphere,
        pose,
        spin,
        arm,
        1.,
        mode,
        |hit| reverse = Some(hit),
    );
    for hit in [forward, reverse.unwrap()] {
        assert_eq!(hit.status, ShapeCastStatus::Hit, "{hit:?}");
        assert_eq!(hit.fraction, 0.);
    }
}

#[test]
fn invariant_spin_separates_from_a_half_space() {
    let sphere = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
    let plane = Shape3d::HalfSpace(crate::HalfSpace3d::try_new(Vec3::Y, 0.).unwrap());
    let hit = cast_shape_nonlinear_3d(
        &sphere,
        Transform3 {
            p: Vec3::Y * 0.5,
            ..Transform3::IDENTITY
        },
        Vec3::Y,
        Vec3::Y,
        &plane,
        Transform3::IDENTITY,
        1.,
        128,
        SimdMode::Scalar4,
    )
    .unwrap();
    assert_eq!(hit.status, ShapeCastStatus::Separating);
}

#[test]
fn tiny_opening_with_a_rotating_core_is_not_an_iteration_cap() {
    // The nearer endpoint has x = 1.5 + 1e-6*t - 0.5*cos(0.1*t).
    // Its margin therefore opens strictly, including during the slide.
    let capsule =
        Shape3d::Capsule(Capsule3d::try_from_segment(-Vec3::X * 0.5, Vec3::X * 0.5, 0.5).unwrap());
    let wall = Shape3d::Box(Box3d::try_new(Vec3::new(0.5, 3., 3.)).unwrap());
    let hit = cast_shape_nonlinear_3d(
        &capsule,
        Transform3 {
            p: Vec3::X * 1.5,
            ..Transform3::IDENTITY
        },
        Vec3::new(1e-6, 0., 0.4),
        Vec3::Y * 0.1,
        &wall,
        Transform3::IDENTITY,
        1.,
        128,
        SimdMode::Scalar4,
    )
    .unwrap();
    assert_eq!(hit.status, ShapeCastStatus::Separating, "{hit:?}");
}
