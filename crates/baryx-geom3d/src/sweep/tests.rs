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

fn rf(state: &mut u64, lo: f32, hi: f32) -> f32 {
    let u = ((splitmix64(state) >> 40) as f32) / ((1u32 << 24) as f32);
    lo + u * (hi - lo)
}

fn rand_quat(state: &mut u64) -> Quat {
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
    motion.advance(&target, Some(&b), None, BackFaceMode::CollideWithBackFaces)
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
