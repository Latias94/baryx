//! Bit-exact closest mesh rays versus the general surface walker.
use baryx_foundation::{
    math::{DVec3, Transform3, Vec3},
    simd::SimdMode,
};
use baryx_geom3d::{BackFaceMode, Shape3d, TriMesh3d, visit_surface_ray_3d_with_mode};
use std::sync::Arc;

#[test]
fn axial_shared_vertices_and_quantized_boundaries() {
    for base in [0., 100_000.] {
        let mut v = Vec::new();
        let mut ix = Vec::new();
        for z in 0..9 {
            for x in 0..9 {
                v.push(Vec3::new(base + x as f32, 0., z as f32));
                let i = z * 9 + x;
                if z < 8 && x < 8 {
                    ix.extend([[i, i + 9, i + 1], [i + 1, i + 9, i + 10]]);
                }
            }
        }
        let mesh = Arc::new(TriMesh3d::try_new(v, ix).unwrap());
        let shape = Shape3d::TriMesh(mesh.clone());
        for x in [base, base + 1., base + 4., base + 8., base + 4.5] {
            for x in [x.next_down(), x, x.next_up()] {
                for z in [0., 4., 4.5, 8.] {
                    for sign in [-1., 1.] {
                        let origin = DVec3::new(x.into(), sign, z);
                        let dir = Vec3::new(-0., -sign as f32, 0.);
                        for face in [
                            BackFaceMode::CollideWithBackFaces,
                            BackFaceMode::IgnoreBackFaces,
                        ] {
                            let mut expected = None;
                            visit_surface_ray_3d_with_mode(
                                &shape,
                                Transform3::IDENTITY,
                                origin,
                                dir,
                                1.,
                                face,
                                |t, n, id, b| {
                                    if expected.is_none_or(|(ot, _, oi, _)| (t, id) < (ot, oi)) {
                                        expected = Some((t, n, id, b));
                                    }
                                },
                            );
                            for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
                                let got = mesh.closest_ray_f64_with_mode(
                                    Transform3::IDENTITY,
                                    origin,
                                    dir,
                                    1.,
                                    face,
                                    mode,
                                );
                                let bits = |(t, n, id, b): (f64, Vec3, u32, bool)| {
                                    (t.to_bits(), [n.x, n.y, n.z].map(f32::to_bits), id, b)
                                };
                                assert_eq!(
                                    got.map(bits),
                                    expected.map(bits),
                                    "{origin:?} {dir:?} {mode:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
