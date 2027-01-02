extern crate std;
use super::tests::VERTEX_BVH_VISITS;
use super::*;
use crate::{CookedMeshBlob, Shape3d, Sphere3d, collide_shape_trimesh_3d};
use baryx_foundation::{math::Transform3, simd::SimdMode};
use std::time::{Duration, Instant};

#[test]
fn book_spine_contact_has_bounded_vertex_work() {
    let mut vertices = vec![Vec3::ZERO, Vec3::X];
    let mut indices = Vec::new();
    for i in 0..10_000 {
        vertices.push(Vec3::new(0., 1., i as f32 * 0.0001));
        indices.push([0, 1, i + 2]);
    }
    let mesh = TriMesh3d::try_new(vertices, indices).unwrap();
    assert!(mesh.is_in_vertex_cone(0, 0, Vec3::X, false));
    let sphere = Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap());
    let mut patches = Vec::with_capacity(8);
    let start = Instant::now();
    collide_shape_trimesh_3d(
        &sphere,
        Transform3 {
            p: Vec3::new(-0.1, -0.1, 0.1),
            ..Transform3::IDENTITY
        },
        &mesh,
        Transform3::IDENTITY,
        0.,
        SimdMode::Auto,
        &mut patches,
    );
    let elapsed = start.elapsed();
    assert!(!patches.is_empty());
    assert!(
        elapsed < Duration::from_millis(50),
        "contact took {elapsed:?}"
    );
}

#[test]
fn cone_support_is_scale_invariant_beyond_f32_square_range() {
    for scale in [1., 3e19] {
        let mesh = TriMesh3d::try_new(
            vec![Vec3::ZERO, Vec3::X * scale, Vec3::Y * scale],
            vec![[0, 1, 2]],
        )
        .unwrap();
        assert!(!mesh.is_in_vertex_cone(0, 0, Vec3::X, false));
        assert!(mesh.is_in_vertex_cone(0, 0, Vec3::Z, false));
    }
}

#[test]
fn ghost_coordinates_obey_the_same_difference_bound_as_real_vertices() {
    for x in [f32::NAN, f32::INFINITY, f32::MAX, -f32::MAX] {
        let ghost = [Vec3::X, Vec3::ZERO, Vec3::new(x, -1., 0.)];
        let build = |halo| {
            TriMesh3d::try_new_with_ghost_halo(
                vec![Vec3::ZERO, Vec3::X, Vec3::Y],
                vec![[0, 1, 2]],
                vec![halo],
            )
        };
        assert_eq!(build(ghost).unwrap_err(), PhysicsError::NonFinite);
        let mut mesh = build([Vec3::X, Vec3::ZERO, -Vec3::Y]).unwrap();
        mesh.ghosts[0] = ghost;
        assert_eq!(
            CookedMeshBlob::cook(&mesh).verify_and_load().unwrap_err(),
            PhysicsError::NonFinite
        );
    }
}

#[test]
fn varying_radius_cloud_cooks_and_reloads_with_identical_welds() {
    const N: usize = 4000;
    let mut vertices = Vec::with_capacity(3 * N);
    let mut indices = Vec::with_capacity(N);
    for i in 0..N {
        let j = vertices.len() as u32;
        vertices.extend([Vec3::ZERO, Vec3::X, Vec3::Y * (0.01 + i as f32 * 1e-6)]);
        indices.push([j, j + 1, j + 2]);
    }
    let ghosts = vec![[Vec3::X, Vec3::ZERO, -Vec3::Y]; N];
    let start = Instant::now();
    let mesh = TriMesh3d::try_new_with_ghost_halo(vertices, indices, ghosts).unwrap();
    let blob = CookedMeshBlob::cook(&mesh);
    let loaded = blob.verify_and_load().unwrap();
    let elapsed = start.elapsed();
    assert_eq!(mesh.accel.fans.offsets[1], (2 * N) as u32);
    assert_eq!(loaded.accel.fans.canon, mesh.accel.fans.canon);
    assert_eq!(loaded.accel.fans.corners, mesh.accel.fans.corners);
    assert_eq!(loaded.accel.fans.adjacent, mesh.accel.fans.adjacent);
    assert_eq!(loaded.edge_angles, mesh.edge_angles);
    assert_eq!(CookedMeshBlob::cook(&loaded), blob);
    assert!(
        elapsed < Duration::from_secs(1),
        "cook and reload took {elapsed:?}"
    );
}

#[test]
fn offset_halo_requires_two_matching_radii_on_the_same_edge() {
    let shift = Vec3::Z * 5e-6;
    let vertices = [
        Vec3::ZERO,
        Vec3::X,
        Vec3::ZERO,
        Vec3::X,
        shift,
        Vec3::X + shift,
    ];
    let canon = [0, 1, 0, 1, 4, 5];
    for (radii, expected) in [
        (
            [1e-6, 1e-5, 1e-5, 1e-6, 1e-5, 1e-5],
            [Some(5), Some(4), None],
        ),
        (
            [1e-6, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5],
            [Some(1), Some(0), None],
        ),
    ] {
        let weld = WeldGeometry {
            vertices: &vertices,
            radii: &radii,
            indices: &[],
            ghosts: &[],
        };
        let halo = HaloIndex::build(&vertices, &radii, &canon, &[(0, 1, 0), (2, 3, 1)]).unwrap();
        assert_eq!(halo.verts.len(), 4);
        let mut candidates = Default::default();
        assert_eq!(
            weld.ghost_owners(
                &halo,
                &canon,
                [Vec3::X + shift, shift, -Vec3::Y],
                &mut candidates
            ),
            expected
        );
    }
}

#[test]
fn ghost_owners_avoid_quadratic_star_hub_and_coincident_vertex_scans() {
    // Exact P0-2 adversarial fixtures:
    // (1) Star hub: 2,000 real triangles sharing origin + 2,000 ghosts touching origin.
    const N: usize = 2_000;
    let mut verts = Vec::with_capacity(N + 2);
    verts.push(Vec3::ZERO);
    for k in 0..=N {
        let a = (k as f32) * (core::f32::consts::TAU / (N + 1) as f32);
        let (s, c) = baryx_foundation::math::sin_cos(a);
        verts.push(Vec3::new(c, s, 0.0));
    }
    let real: Vec<[u32; 3]> = (1..=N as u32).map(|k| [0, k, k + 1]).collect();
    let ghosts: Vec<[Vec3; 3]> = (1..=N)
        .map(|k| [verts[k + 1], Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0)])
        .collect();
    VERTEX_BVH_VISITS.set(0);
    let star = TriMesh3d::try_new_with_ghost_halo(verts, real, ghosts).unwrap();
    assert_eq!(star.indices.len(), N);
    assert!(VERTEX_BVH_VISITS.get() < 250_000);

    // (2) Coincident real vertices: 2,000 distinct indices all at origin + 2,000 ghosts.
    let mut c_verts = Vec::with_capacity(N * 3);
    let mut c_real = Vec::with_capacity(N);
    for i in 0..N {
        let base = c_verts.len() as u32;
        c_verts.push(Vec3::ZERO);
        c_verts.push(Vec3::new(1.0, 0.0, i as f32 * 0.01));
        c_verts.push(Vec3::new(0.0, 1.0, i as f32 * 0.01));
        c_real.push([base, base + 1, base + 2]);
    }
    let c_ghosts = vec![[Vec3::X, Vec3::ZERO, -Vec3::Y]; N];
    VERTEX_BVH_VISITS.set(0);
    let cloud = TriMesh3d::try_new_with_ghost_halo(c_verts, c_real, c_ghosts).unwrap();
    assert_eq!(cloud.indices.len(), N);
    assert!(
        VERTEX_BVH_VISITS.get() < 250_000,
        "coincident real vertices caused excessive halo visits: {}",
        VERTEX_BVH_VISITS.get()
    );
}
