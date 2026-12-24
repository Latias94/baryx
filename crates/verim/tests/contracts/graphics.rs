use verim::{Mat4, Quat, Rot2, Transform3, Vec3, Vec4, abs_f32};

fn close(a: f32, b: f32, tolerance: f32) {
    assert!(
        abs_f32(a - b) <= tolerance,
        "{a} vs {b}, tolerance {tolerance}"
    );
}

fn close_vec3(a: Vec3, b: Vec3, tolerance: f32) {
    close(a.x, b.x, tolerance);
    close(a.y, b.y, tolerance);
    close(a.z, b.z, tolerance);
}

fn quaternion_components(q: Quat) -> [f32; 4] {
    [q.x, q.y, q.z, q.w]
}

#[test]
fn vec4_operations_and_scaled_normalization() {
    let v = Vec4::extend(Vec3::new(-2.0, 3.0, -4.0), 5.0);
    assert_eq!(v.truncate(), Vec3::new(-2.0, 3.0, -4.0));
    assert_eq!(v.dot(Vec4::ONE), 2.0);
    assert_eq!(v.length_squared(), 54.0);
    assert_eq!(v.min(Vec4::ZERO), Vec4::new(-2.0, 0.0, -4.0, 0.0));
    assert_eq!(v.max(Vec4::ZERO), Vec4::new(0.0, 3.0, 0.0, 5.0));
    assert_eq!(v.abs(), Vec4::new(2.0, 3.0, 4.0, 5.0));
    assert_eq!(v.lerp(-v, 0.5), Vec4::ZERO);
    let mut sum = Vec4::ONE;
    sum += v;
    sum -= v;
    assert_eq!(sum, Vec4::ONE);
    assert_eq!(v * v, Vec4::new(4.0, 9.0, 16.0, 25.0));
    assert_eq!(Vec4::splat(f32::MAX).normalize_or_zero(), Vec4::splat(0.5));
    assert_eq!(Vec4::splat(1.0e-21).normalize_or_zero(), Vec4::ZERO);
    assert_eq!(Vec4::splat(f32::NAN).normalize_or_zero(), Vec4::ZERO);
    assert_eq!(Vec4::splat(-1.0e-30).flush_subnormal().w.to_bits(), 0);
    close(v.normalize_or_zero().length(), 1.0, 1.0e-7);
}

#[test]
fn rotations_normalize_at_extreme_scales() {
    let rot = Rot2 {
        cos: 1.0,
        sin: -0.5,
    }
    .normalize();
    let quat = Quat::from_xyzw(1.0, -0.5, 0.25, 0.5).normalize();
    for scale in [f32::MAX, 1.0e-19] {
        assert_eq!(
            Rot2 {
                cos: scale,
                sin: -0.5 * scale
            }
            .normalize(),
            rot
        );
        assert_eq!(
            Quat::from_xyzw(scale, -0.5 * scale, 0.25 * scale, 0.5 * scale).normalize(),
            quat
        );
    }
    let near_threshold = 0.75e-20;
    let rot = Rot2 {
        cos: near_threshold,
        sin: near_threshold,
    }
    .normalize();
    assert_eq!(
        rot.cos.to_bits(),
        core::f32::consts::FRAC_1_SQRT_2.to_bits()
    );
    assert_eq!(rot.cos, rot.sin);
    assert_eq!(
        Quat::from_xyzw(
            near_threshold,
            near_threshold,
            near_threshold,
            near_threshold
        )
        .normalize(),
        Quat::from_xyzw(0.5, 0.5, 0.5, 0.5)
    );
    assert_eq!(
        Rot2 {
            cos: 0.0,
            sin: 0.5e-20
        }
        .normalize(),
        Rot2::IDENTITY
    );
    assert_eq!(
        Quat::from_xyzw(0.5e-20, 0.0, 0.0, 0.0).normalize(),
        Quat::IDENTITY
    );
}

#[test]
#[allow(clippy::disallowed_methods)] // The spherical interpolation oracle uses host binary64 trig.
fn quaternion_interpolation_has_exact_endpoints_and_follows_the_shortest_arc() {
    let q = Quat::from_xyzw(-0.0, 0.0, 0.0, 1.0);
    let rhs = -Quat::from_axis_angle(Vec3::Z, 2.4);
    let close_rhs = Quat::from_axis_angle(Vec3::Y, 0.015);
    for interpolate in [Quat::nlerp, Quat::slerp] {
        let bits = |q| quaternion_components(q).map(f32::to_bits);
        assert_eq!(bits(interpolate(q, rhs, -0.0)), bits(q));
        assert_eq!(bits(interpolate(q, rhs, 1.0)), bits(rhs));
        assert_eq!(
            bits(interpolate(q, rhs, 0.25)),
            bits(interpolate(q, -rhs, 0.25))
        );
    }
    let theta = f64::from(rhs.z).atan2(f64::from(rhs.w)) + core::f64::consts::PI;
    for t in [0.0, 0.125, 0.25, 0.5, 0.875] {
        let actual = q.slerp(rhs, t);
        let argument = f64::from(t) * theta;
        close(actual.z, argument.sin() as f32, 3.0e-7);
        close(actual.w, argument.cos() as f32, 3.0e-7);
        close(actual.dot(actual), 1.0, 3.0e-7);

        let small = q.slerp(close_rhs, t);
        assert_eq!(small, q.nlerp(close_rhs, t));
        close(small.y, (0.0075 * f64::from(t)).sin() as f32, 1.0e-7);
    }
    let half_turn = Quat::from_xyzw(1.0, 0.0, 0.0, 0.0);
    assert_eq!(q.slerp(half_turn, 0.5), q.slerp(-half_turn, 0.5));
}

#[test]
fn quaternion_interpolation_resolves_a_rounded_zero_dot() {
    let start = Quat::from_xyzw(0.5, 0.5, 0.5, 0.5);
    let end = Quat::from_xyzw(-0.5, -0.5, verim::next_down_f32(0.5), 0.5);
    assert_eq!(start.dot(end), 0.0);
    for interp in [Quat::nlerp, Quat::slerp] {
        let midpoint = interp(start, end, 0.5);
        let diagonal = core::f32::consts::FRAC_1_SQRT_2;
        close(midpoint.x, diagonal, 1.0e-7);
        close(midpoint.y, diagonal, 1.0e-7);
        close(midpoint.z, 0.0, 1.0e-7);
        assert_eq!(midpoint.w.to_bits(), 0);
        assert_eq!(interp(start, -end, 0.5), midpoint);
    }
}

#[test]
fn mat4_matches_rigid_and_scaled_transforms_and_inverts_projection() {
    let rotation = Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0).normalize_or_zero(), 0.71);
    let transform = Transform3 {
        p: Vec3::new(3.0, -2.0, -7.0),
        q: rotation,
    };
    let point = Vec3::new(1.0, -0.25, 0.5);
    let scale = Vec3::new(2.0, -3.0, 0.5);
    let rigid = Mat4::from_transform3(transform);
    let scaled = Mat4::from_scale_rotation_translation(scale, transform.q, transform.p);
    close_vec3(
        rigid.transform_point3(point),
        transform.transform_point(point),
        1.0e-6,
    );
    let local = Vec3::new(point.x * scale.x, point.y * scale.y, point.z * scale.z);
    close_vec3(
        scaled.transform_point3(point),
        transform.transform_point(local),
        1.0e-6,
    );
    close_vec3(
        scaled.transform_vector3(point),
        transform.q.rotate(local),
        1.0e-6,
    );
    assert_eq!(scaled, Mat4::from_cols_array(&scaled.to_cols_array()));
    assert_eq!(scaled, scaled.transpose().transpose());
    assert_eq!(
        Mat4::from_translation(transform.p) * Mat4::from_quat(rotation) * Mat4::from_scale(scale),
        scaled
    );
    close(scaled.determinant(), -3.0, 1.0e-6);

    let perspective = Mat4::perspective_rh(1.2, 1.6, 0.25, 150.0);
    let extreme_scale = Mat4::from_scale(Vec3::new(1.0e-35, -1.0e35, 1.0e-12));
    assert_eq!(
        Mat4::IDENTITY
            .inverse_or_zero()
            .to_cols_array()
            .map(f32::to_bits),
        Mat4::IDENTITY.to_cols_array().map(f32::to_bits)
    );
    for matrix in [
        rigid,
        scaled,
        perspective,
        perspective * scaled,
        extreme_scale,
    ] {
        for result in [
            matrix * matrix.inverse_or_zero(),
            matrix.inverse_or_zero() * matrix,
        ] {
            for (got, expected) in result
                .to_cols_array()
                .into_iter()
                .zip(Mat4::IDENTITY.to_cols_array())
            {
                close(got, expected, 2.0e-5);
            }
        }
    }
    assert_eq!(
        Mat4::from_scale(Vec3::new(2.0, 0.0, 1.0)).inverse_or_zero(),
        Mat4::ZERO
    );
    assert_eq!(
        Mat4::from_cols(Vec4::X, Vec4::Z, Vec4::Z, Vec4::W).inverse_or_zero(),
        Mat4::ZERO
    );
    assert_eq!(
        Mat4::from_scale(Vec3::splat(f32::INFINITY)).inverse_or_zero(),
        Mat4::ZERO
    );
}

#[test]
fn camera_constructors_use_right_handed_zero_to_one_depth() {
    let eye = Vec3::new(5.0, 2.0, 10.0);
    let target = Vec3::new(1.0, 3.0, -2.0);
    let view = Mat4::look_at_rh(eye, target, Vec3::Y);
    close_vec3(view.transform_point3(eye), Vec3::ZERO, 1.0e-6);
    close_vec3(
        view.transform_point3(target),
        Vec3::new(0.0, 0.0, -(target - eye).length()),
        1.0e-6,
    );
    assert_eq!(Mat4::look_at_rh(eye, eye, Vec3::Y), Mat4::ZERO);
    let diagonal = Vec3::new(1.0, 5.0, 6.0);
    for up in [diagonal, -diagonal, diagonal * 4.0] {
        assert_eq!(Mat4::look_at_rh(Vec3::ZERO, diagonal, up), Mat4::ZERO);
    }

    let (near, far) = (0.25, 150.0);
    let fov = core::f32::consts::FRAC_PI_2;
    let perspective = Mat4::perspective_rh(fov, 2.0, near, far);
    close_vec3(
        perspective.project_point3(Vec3::new(0.5, 0.25, -near)),
        Vec3::new(1.0, 1.0, 0.0),
        2.0e-7,
    );
    close(
        perspective.project_point3(Vec3::new(0.0, 0.0, -far)).z,
        1.0,
        2.0e-7,
    );
    let reverse = Mat4::perspective_infinite_reverse_rh(fov, 2.0, near);
    assert_eq!(reverse.project_point3(Vec3::new(0.0, 0.0, -near)).z, 1.0);
    assert_eq!(
        reverse.project_point3(Vec3::new(0.0, 0.0, -1024.0)).z,
        near / 1024.0
    );
    let ortho = Mat4::orthographic_rh(-1.0, 3.0, -3.0, 5.0, near, far);
    close_vec3(
        ortho.project_point3(Vec3::new(-1.0, -3.0, -near)),
        Vec3::new(-1.0, -1.0, 0.0),
        2.0e-7,
    );
    close_vec3(
        ortho.project_point3(Vec3::new(3.0, 5.0, -far)),
        Vec3::new(1.0, 1.0, 1.0),
        2.0e-7,
    );
}

#[test]
fn orthographic_projection_handles_wide_bounds_and_rejects_invalid_spans() {
    for (left, right) in [(2.0e38, 3.0e38), (-3.0e38, 3.0e38)] {
        let projection = Mat4::orthographic_rh(left, right, -1.0, 1.0, 0.1, 10.0);
        assert!(projection.is_finite());
        assert!(projection.x_axis.x > 0.0);
        close_vec3(
            projection.transform_point3(Vec3::new(left, -1.0, -0.1)),
            Vec3::new(-1.0, -1.0, 0.0),
            1.0e-6,
        );
        close_vec3(
            projection.transform_point3(Vec3::new(right, 1.0, -10.0)),
            Vec3::new(1.0, 1.0, 1.0),
            1.0e-6,
        );
    }
    for (left, right) in [
        (1.0, 1.0),
        (0.0, f32::INFINITY),
        (f32::NAN, 1.0),
        (0.0, f32::from_bits(1)),
    ] {
        assert_eq!(
            Mat4::orthographic_rh(left, right, -1.0, 1.0, 0.1, 10.0),
            Mat4::ZERO
        );
    }
}

#[cfg(feature = "glam")]
#[test]
fn glam_affine_conversion_accepts_a_zeroed_transform() {
    let transform = Transform3 {
        p: Vec3::ZERO,
        q: Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
    };
    assert_eq!(glam::Affine3A::from(transform), glam::Affine3A::IDENTITY);
}

#[cfg(feature = "glam")]
#[test]
fn glam_matrix_and_vector_roundtrip_preserves_all_bits() {
    let source = [
        -0.0,
        f32::from_bits(1),
        0.0,
        -3.0,
        2.0,
        -10.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.25,
        42.0,
        f32::from_bits(0x7fc1_2345),
        3.0,
        -0.5,
        -1.0,
        2.0,
        0.875,
    ];
    let original = Mat4::from_cols_array(&source);
    let other: glam::Mat4 = original.into();
    let back: Mat4 = other.into();
    let from_vector = Vec4::from(glam::Vec4::from(original.x_axis));
    assert_eq!(
        back.to_cols_array().map(f32::to_bits),
        source.map(f32::to_bits)
    );
    assert_eq!(from_vector.x.to_bits(), 0x8000_0000);
    assert_eq!(from_vector.y.to_bits(), 1);
}

#[cfg(feature = "bytemuck")]
#[test]
fn vec4_and_mat4_have_contiguous_pod_layouts() {
    let matrix = Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(
        bytemuck::cast::<Mat4, [f32; 16]>(matrix),
        matrix.to_cols_array()
    );
    assert_eq!(
        bytemuck::cast::<Vec4, [f32; 4]>(matrix.w_axis),
        [1.0, 2.0, 3.0, 1.0]
    );
}
