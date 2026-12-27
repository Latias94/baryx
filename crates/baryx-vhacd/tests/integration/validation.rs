//! Public input errors and bounded malformed-index fuzzing.
use baryx_foundation::{
    error::PhysicsError::{self, *},
    math::Vec3,
};
use baryx_vhacd::{VhacdParams, decompose_mesh};

const V: [Vec3; 4] = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z];
const T: [[u32; 3]; 4] = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 2, 3]];
fn error(v: &[Vec3], t: &[[u32; 3]]) -> PhysicsError {
    decompose_mesh(v, t, &VhacdParams::default()).unwrap_err()
}

#[test]
fn empty_flat_and_degenerate() {
    assert_eq!(error(&[], &[]), DegenerateShape);
    assert_eq!(error(&V, &[]), DegenerateShape);
    assert_eq!(error(&V, &[[0, 1, 2]]), DegenerateShape);
    assert_eq!(error(&V, &[[0, 1, 1], [1, 2, 3]]), DegenerateShape);
    assert_eq!(
        error(&[Vec3::ZERO, Vec3::X, Vec3::X * 2.0], &[[0, 1, 2]]),
        DegenerateShape
    );
    assert_eq!(error(&V.map(|p| p * 0.0001), &T), DegenerateShape);
    assert!(decompose_mesh(&V.map(|p| p * f32::MAX), &T, &Default::default()).is_err());
}

#[test]
fn malformed_indices_and_vertices() {
    let mut state = 5u32;
    for i in 0..256 {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let mut indices = T;
        indices[i % 4][i % 3] = state.max(4);
        assert_eq!(error(&V, &indices), InvalidParameter);
        let mut vertices = V;
        vertices[i % 4].x = f32::from_bits(state | 0x7f800000);
        assert_eq!(error(&vertices, &T), NonFinite);
    }
    for x in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        assert_eq!(
            error(&[Vec3::X, Vec3::Y, Vec3::splat(x)], &[[0, 1, 2]]),
            NonFinite
        );
    }
}

#[test]
fn reject_invalid_parameters_before_cooking() {
    let p = VhacdParams::default();
    for invalid in [
        VhacdParams { resolution: 0, ..p },
        VhacdParams {
            resolution: u32::MAX,
            ..p
        },
        VhacdParams { max_voxels: 0, ..p },
        VhacdParams {
            max_voxels: usize::MAX,
            ..p
        },
        VhacdParams {
            max_convex_hulls: 0,
            ..p
        },
        VhacdParams {
            max_convex_hulls: 257,
            ..p
        },
        VhacdParams {
            concavity: -0.1,
            ..p
        },
        VhacdParams {
            concavity: 1.01,
            ..p
        },
        VhacdParams {
            max_recursion_depth: 17,
            ..p
        },
        VhacdParams {
            min_edge_length: 0,
            ..p
        },
        VhacdParams {
            max_vertices_per_hull: 3,
            ..p
        },
        VhacdParams {
            max_vertices_per_hull: 129,
            ..p
        },
        VhacdParams {
            convex_radius: -1.0,
            ..p
        },
    ] {
        assert_eq!(invalid.validate(), Err(InvalidParameter));
        assert_eq!(
            decompose_mesh(&V, &T, &invalid).unwrap_err(),
            InvalidParameter
        );
    }
    assert_eq!(
        VhacdParams {
            convex_radius: f32::INFINITY,
            ..p
        }
        .validate(),
        Err(NonFinite)
    );
    assert_eq!(
        VhacdParams {
            concavity: f64::NAN,
            ..p
        }
        .validate(),
        Err(NonFinite)
    );
    assert_eq!(
        decompose_mesh(
            &V,
            &T,
            &VhacdParams {
                max_voxels: 63999,
                ..p
            }
        )
        .unwrap_err(),
        CapacityExceeded
    );
}

#[test]
fn excessive_islands_precluster_deterministically() {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for i in 0..513 {
        let p = Vec3::new((i % 23) as f32, (i / 23) as f32, 0.0);
        vertices.extend([p, p + Vec3::X * 0.1, p + Vec3::Y * 0.1]);
        triangles.push([i * 3, i * 3 + 1, i * 3 + 2]);
    }
    let params = VhacdParams {
        resolution: 128,
        fill_mode: baryx_vhacd::FillMode::SurfaceOnly,
        ..Default::default()
    };
    let a = decompose_mesh(&vertices, &triangles, &params).unwrap();
    let b = decompose_mesh(&vertices, &triangles, &params).unwrap();
    assert!(!a.hulls.is_empty() && a.hulls.len() <= params.max_convex_hulls);
    assert_eq!(a.hulls.len(), b.hulls.len());
    assert_eq!(a.total_volume.to_bits(), b.total_volume.to_bits());
}
