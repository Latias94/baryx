use super::*;

fn dirty_plates() -> MeshFixture {
    let mut m = MeshFixture::default();
    for i in 0..8 {
        let y = i as f32 * 0.25;
        m.add_box([0., y, 0.], [2., y + 0.0625, 1.]);
        if i < 7 {
            m.add_box([0., y + 0.0625, 0.], [0.125, y + 0.25, 1.]);
        }
    }
    m.triangles.remove(3);
    m.triangles.extend([m.triangles[7], [0, 0, 1]]);
    m
}

#[test]
fn uncached_meshcut_baselines() {
    let params = VhacdParams {
        mode: DecomposeMode::MeshCut,
        max_convex_hulls: 5,
        mcts_iterations: 24,
        mcts_max_depth: 3,
        ..Default::default()
    };
    // Recorded from the pre-cache search. The archive checksum covers exact
    // metadata, vertex bits and ordered face topology as well as hull order.
    for (m, geometry, checksum) in [
        (
            build_torus(2., 0.65, 20, 12),
            [
                143, 119, 86, 56, 104, 188, 130, 135, 76, 44, 158, 179, 177, 100, 204, 188, 247,
                179, 245, 77, 53, 56, 107, 90, 25, 103, 198, 240, 115, 135, 29, 25,
            ],
            [
                231, 253, 53, 45, 130, 246, 27, 99, 124, 232, 171, 119, 77, 184, 113, 169, 47, 19,
                175, 193, 8, 69, 35, 163, 157, 237, 130, 240, 100, 72, 181, 118,
            ],
        ),
        (
            build_arch().0,
            [
                78, 6, 214, 167, 161, 201, 37, 119, 85, 206, 205, 55, 7, 67, 54, 119, 177, 224, 92,
                151, 84, 127, 100, 41, 86, 182, 227, 254, 73, 203, 183, 60,
            ],
            [
                130, 245, 51, 202, 243, 91, 58, 101, 5, 144, 55, 113, 119, 137, 240, 120, 43, 63,
                152, 230, 51, 51, 184, 137, 185, 83, 165, 99, 70, 144, 59, 166,
            ],
        ),
        (
            dirty_plates(),
            [
                246, 191, 210, 7, 86, 77, 156, 205, 83, 5, 184, 64, 209, 82, 49, 49, 142, 21, 183,
                152, 253, 205, 72, 29, 9, 10, 136, 196, 163, 235, 72, 76,
            ],
            [
                74, 13, 2, 25, 37, 143, 37, 201, 109, 179, 247, 79, 198, 82, 65, 213, 99, 36, 64,
                59, 16, 228, 128, 148, 40, 184, 73, 221, 164, 209, 86, 217,
            ],
        ),
    ] {
        let out = decompose_mesh(&m.vertices, &m.triangles, &params).unwrap();
        let blob = CookedCompoundBlob::encode(&out).unwrap();
        let bytes = blob.as_bytes();
        assert_eq!(canonical_output_digest(&out, Vec3::ZERO), geometry);
        assert_eq!(&bytes[bytes.len() - 32..], &checksum);
    }
}

#[test]
fn dense_dirty_staircase_cooks_through_meshcut() {
    // Open folded ribbon with a change of pitch halfway up. Every tread
    // contributes a different offset and shares its rim with the next riser.
    let mut m = MeshFixture::default();
    m.vertices.extend([Vec3::ZERO, Vec3::Z]);
    for i in 0..3072 {
        let x = (i + 1) as f32 / 1024.;
        let height = |j: usize| (j + j.saturating_sub(1536)) as f32 / 1024.;
        for y in [height(i), height(i + 1)] {
            let a = m.vertices.len() as u32 - 2;
            m.vertices
                .extend([Vec3::new(x, y, 0.), Vec3::new(x, y, 1.)]);
            m.triangles
                .extend([[a, a + 1, a + 2], [a + 1, a + 2, a + 3]]);
        }
    }
    m.triangles.extend([[0, 0, 1], [2, 1, 0]]);
    let params = VhacdParams {
        mode: DecomposeMode::MeshCut,
        max_convex_hulls: 2,
        max_recursion_depth: 1,
        mcts_iterations: 4,
        mcts_max_depth: 2,
        hausdorff_threshold: 0.,
        ..Default::default()
    };
    let out = decompose_mesh(&m.vertices, &m.triangles, &params).unwrap();
    assert_eq!(out.hulls.len(), 2);
    assert!(out.total_volume.is_finite() && out.total_volume > 0.);
}
