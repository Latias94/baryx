use super::*;
use alloc::vec;
use core::f32::consts::TAU;

#[test]
fn circular_hermite_loop_arc_length_and_closest_point() {
    let r = 4.0_f32;
    // Standard 4-point cubic Hermite approximation of a circle of radius r (kappa = 4/3 (sqrt(2)-1) * 3).
    let k = 4.0 * (sqrt_f32(2.0) - 1.0) * r;
    let pts = vec![
        PathHermitePoint3d::new(Vec3::new(r, 0.0, 0.0), Vec3::new(0.0, 0.0, k), Vec3::Y),
        PathHermitePoint3d::new(Vec3::new(0.0, 0.0, r), Vec3::new(-k, 0.0, 0.0), Vec3::Y),
        PathHermitePoint3d::new(Vec3::new(-r, 0.0, 0.0), Vec3::new(0.0, 0.0, -k), Vec3::Y),
        PathHermitePoint3d::new(Vec3::new(0.0, 0.0, -r), Vec3::new(k, 0.0, 0.0), Vec3::Y),
    ];
    let path = PathConstraintPathHermite3d::try_new(pts, true).unwrap();
    assert_eq!(path.max_fraction(), 4.0);
    // Perimeter matches 2*pi*r within 0.05%.
    let expected_len = TAU * r;
    assert!(abs_f32(path.total_length() - expected_len) / expected_len < 5.0e-4);

    // Arc-length roundtrip across all 4 quadrants.
    for i in 0..16 {
        let f = i as f32 * 0.25;
        let s = path.arc_length_at_fraction(f);
        let f_back = path.fraction_at_arc_length(s);
        let diff = abs_f32(f - f_back);
        assert!(
            diff < 1.0e-4 || abs_f32(diff - 4.0) < 1.0e-4,
            "{f} -> {s} -> {f_back}"
        );
    }

    // Closest point on an exterior radial probe recovers exact spline point
    // even when fraction_hint is fixed at 0.0.
    for i in 0..32 {
        let f = i as f32 * (4.0 / 32.0);
        let sample = path.evaluate(f);
        let probe = sample.position + sample.binormal * 0.75 + sample.normal * 0.25;
        for hint in [f, 0.0] {
            let found = path.closest_point(probe, hint);
            let hit = path.evaluate(found);
            assert!((hit.position - sample.position).length() < 1.0e-3);
        }
    }
}
