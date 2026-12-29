//! Wire compatibility and untrusted-input gates for cooked fracture assets.
use baryx_foundation::{
    BinaryLimitKind,
    error::PhysicsError,
    hash::CanonicalHasher,
    math::{Quat, Transform3, Vec3},
};
use baryx_geom3d::ConvexHull3d;
use baryx_vhacd::*;

fn blob() -> CookedFractureBlob {
    // Reflect the middle tetrahedron across two of its faces. The end
    // chunks share only an edge, so the archive has two area bonds.
    let hulls = [(-Vec3::X, Vec3::Y), (Vec3::X, Vec3::Y), (Vec3::X, -Vec3::Y)]
        .map(|(x, y)| ConvexHull3d::try_from_points(&[Vec3::ZERO, x, y, Vec3::Z], 0.).unwrap());
    let chunks = (0..3)
        .map(|i| CookedFractureChunk {
            local_transform: Transform3 {
                p: Vec3::ZERO,
                q: Quat::IDENTITY,
            },
            anchored: i != 1,
        })
        .collect();
    build_fracture_blob_from_hulls(hulls.to_vec(), chunks, 0., 3.25, 0.125).unwrap()
}

#[test]
fn canonical_archive_roundtrips_geometry_bonds_and_csr_bit_for_bit() {
    let source = blob();
    let bytes = source.encode_bytes().unwrap();
    assert_eq!(&bytes[..8], b"BARYXFRC");
    assert_eq!(&bytes[8..12], &1u32.to_le_bytes());
    assert_eq!(bytes, blob().encode_bytes().unwrap());
    assert_eq!(&bytes[bytes.len() - 32..], &source.digest());
    let decoded = CookedFractureBlob::decode_bytes(&bytes).unwrap();
    assert_eq!(decoded.digest(), source.digest());
    assert_eq!(decoded.chunks(), source.chunks());
    assert_eq!(decoded.bonds(), source.bonds());
    assert_eq!(decoded.adjacency_offsets(), &[0, 1, 3, 4]);
    assert_eq!(decoded.adjacency_bonds(), &[0, 0, 1, 1]);
    assert_eq!(decoded.hulls().len(), 3);
    for (a, b) in decoded.hulls().iter().zip(source.hulls()) {
        assert_eq!(a.vertices(), b.vertices());
    }
    assert_eq!(decoded.encode_bytes().unwrap(), bytes);
}

#[test]
fn schema_lengths_and_checksum_fail_closed() {
    let bytes = blob().encode_bytes().unwrap();
    for len in 0..bytes.len() {
        assert_eq!(
            CookedFractureBlob::decode_bytes(&bytes[..len]).unwrap_err(),
            PhysicsError::BinaryMalformed,
            "length {len}"
        );
    }
    for offset in [0, 8, 24, bytes.len() - 33, bytes.len() - 1] {
        let mut bad = bytes.clone();
        bad[offset] ^= 1;
        let error = if offset < 12 {
            PhysicsError::BinarySchema
        } else {
            PhysicsError::BinaryChecksum
        };
        assert_eq!(CookedFractureBlob::decode_bytes(&bad).unwrap_err(), error);
    }
    for offset in [12, 16, 20] {
        let mut bad = bytes.clone();
        bad[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            CookedFractureBlob::decode_bytes_with_limits(&bad, BinaryLimits::unbounded())
                .unwrap_err(),
            PhysicsError::BinaryMalformed
        );
    }
    let mut trailing = bytes;
    trailing.push(0);
    assert_eq!(
        CookedFractureBlob::decode_bytes(&trailing).unwrap_err(),
        PhysicsError::BinaryMalformed
    );
}

// Recompute the outer checksum to exercise semantic validation independently.
fn reseal(bytes: &mut [u8]) {
    let (content, tail) = bytes.split_at_mut(bytes.len() - 32);
    let mut h = CanonicalHasher::new("BARYXFRC.v1");
    let (words, rest) = content.as_chunks::<4>();
    for word in words {
        h.push_u32(u32::from_le_bytes(*word));
    }
    for &b in rest {
        h.push_u32(u32::from(b));
    }
    h.push_u64(content.len() as u64);
    tail.copy_from_slice(&h.finalize());
}

#[test]
fn valid_checksum_cannot_mask_invalid_topology_or_nonfinite_metadata() {
    let bytes = blob().encode_bytes().unwrap();
    let chunk = 24 + u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let bond = chunk + 3 * 29;
    for (at, value, error) in [
        (chunk, 2, PhysicsError::BinaryMalformed),
        (chunk + 1, f32::NAN.to_bits(), PhysicsError::NonFinite),
        (chunk + 25, 0, PhysicsError::BinaryMalformed),
        (bond + 4, 3, PhysicsError::BinaryMalformed),
        (bond + 32, 0, PhysicsError::BinaryMalformed),
        (bond + 88, 1, PhysicsError::BinaryMalformed),
        (bytes.len() - 36, 9, PhysicsError::BinaryMalformed),
        (24 + 16, u32::MAX, PhysicsError::BinaryMalformed),
        (24 + 20, 7, PhysicsError::BinaryChecksum),
    ] {
        let mut bad = bytes.clone();
        bad[at..at + 4].copy_from_slice(&value.to_le_bytes());
        reseal(&mut bad);
        assert_eq!(
            CookedFractureBlob::decode_bytes(&bad).unwrap_err(),
            error,
            "offset {at}"
        );
    }
}

#[test]
fn byte_shape_bond_and_nested_geometry_budgets_are_cumulative() {
    use BinaryLimitKind::*;
    let bytes = blob().encode_bytes().unwrap();
    let exact = BinaryLimits {
        max_total_bytes: bytes.len(),
        max_shapes: 3,
        max_joints: 2,
        max_vertices: 12,
        max_triangles: 12,
        ..Default::default()
    };
    let mut budget = BinaryBudget::new(exact);
    CookedFractureBlob::decode_bytes_with_budget(&bytes, &mut budget).unwrap();
    for kind in [TotalBytes, Shapes, Joints, Vertices, Triangles] {
        assert_eq!(budget.remaining(kind), 0);
    }
    assert!(matches!(
        CookedFractureBlob::decode_bytes_with_budget(&bytes, &mut budget),
        Err(PhysicsError::BinaryLimitExceeded {
            kind: TotalBytes,
            ..
        })
    ));
    for (kind, limits) in [
        (
            TotalBytes,
            BinaryLimits {
                max_total_bytes: bytes.len() - 1,
                ..exact
            },
        ),
        (
            Shapes,
            BinaryLimits {
                max_shapes: 2,
                ..exact
            },
        ),
        (
            Joints,
            BinaryLimits {
                max_joints: 1,
                ..exact
            },
        ),
        (
            Vertices,
            BinaryLimits {
                max_vertices: 11,
                ..exact
            },
        ),
        (
            Triangles,
            BinaryLimits {
                max_triangles: 11,
                ..exact
            },
        ),
    ] {
        let error = CookedFractureBlob::decode_bytes_with_limits(&bytes, limits).unwrap_err();
        assert!(
            matches!(error,PhysicsError::BinaryLimitExceeded{kind:k,..} if k==kind),
            "{error:?}"
        );
    }
}

#[test]
fn fracture_blob_tiny_span_and_budget_diagnostics() {
    let hull = ConvexHull3d::try_from_points(&[Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z], 0.).unwrap();
    let mut chunks = vec![CookedFractureChunk::default(); 2];
    // The second hull extends toward negative Y and Z, leaving two tiny positive spans.
    chunks[1].local_transform = Transform3 {
        p: Vec3::new(1., 1e-25, 1e-25),
        q: Quat {
            x: 1.,
            y: 0.,
            z: 0.,
            w: 0.,
        },
    };
    let tiny = build_fracture_blob_from_hulls(vec![hull; 2], chunks, 0., 1., 0.).unwrap();
    assert!(tiny.bonds().is_empty());
    let mut bytes = blob().encode_bytes().unwrap();
    let limit = bytes.len() + 2;
    let mut budget = BinaryBudget::new(BinaryLimits {
        max_total_bytes: limit,
        ..Default::default()
    });
    budget.charge(BinaryLimitKind::TotalBytes, 7).unwrap();
    assert_eq!(
        CookedFractureBlob::decode_bytes_with_budget(&bytes, &mut budget).unwrap_err(),
        PhysicsError::BinaryLimitExceeded {
            kind: BinaryLimitKind::TotalBytes,
            limit,
            requested: 7 + bytes.len()
        }
    );
    let normal = 24 + u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize + 3 * 29 + 20;
    bytes[normal..normal + 4].copy_from_slice(&2f32.to_le_bytes());
    reseal(&mut bytes);
    assert_eq!(
        CookedFractureBlob::decode_bytes(&bytes).unwrap_err(),
        PhysicsError::BinaryMalformed
    );
}

#[test]
fn negative_bond_direction_roundtrips_component_bits() {
    let hull = ConvexHull3d::from_box(Vec3::splat(0.5)).unwrap();
    let chunks = [Vec3::X, Vec3::ZERO].map(|p| CookedFractureChunk {
        local_transform: Transform3 {
            p,
            q: Quat::IDENTITY,
        },
        anchored: false,
    });
    let source =
        build_fracture_blob_from_hulls(vec![hull; 2], chunks.to_vec(), 0., 1., 1.).unwrap();
    let decoded = CookedFractureBlob::decode_bytes(&source.encode_bytes().unwrap()).unwrap();
    let a = &source.bonds()[0];
    let b = &decoded.bonds()[0];
    let bits = |v: Vec3| [v.x, v.y, v.z].map(f32::to_bits);
    assert_eq!(bits(a.normal), [(-1f32).to_bits(), 0, 0]);
    assert_eq!(bits(a.normal), bits(b.normal));
    assert_eq!(bits(a.centroid), bits(b.centroid));
}

fn diagonal_shards(distance: f32, proximity: f32) -> CookedFractureBlob {
    let hull = ConvexHull3d::from_box(Vec3::new(0.5, 1., 1.5)).unwrap();
    let q = Quat::from_axis_angle(Vec3::Z, core::f32::consts::FRAC_PI_4);
    let chunks = [Vec3::ZERO, q.rotate(Vec3::X * distance)].map(|p| CookedFractureChunk {
        local_transform: Transform3 { p, q },
        anchored: false,
    });
    build_fracture_blob_from_hulls(vec![hull; 2], chunks.to_vec(), proximity, 1., 0.).unwrap()
}
#[test]
fn overlapping_bounds_do_not_bond_disjoint_diagonal_shards() {
    assert!(diagonal_shards(1.25, 0.01).bonds().is_empty());
    assert_eq!(diagonal_shards(1.25, 0.26).bonds().len(), 1);
}
#[test]
fn flush_diagonal_shards_use_actual_interface_moments() {
    let blob = diagonal_shards(1., 0.);
    assert_eq!(blob.bonds().len(), 1);
    let b = blob.bonds()[0];
    let n = (Vec3::X + Vec3::Y).normalize_or_zero();
    assert!((b.normal - n).length() < 1e-6);
    assert!((b.area - 6.).abs() < 1e-5);
    assert!((b.centroid - n * 0.5).length() < 1e-6);
}

#[test]
fn tall_shards_require_proximity_across_a_short_axis_gap() {
    let h = ConvexHull3d::from_box(Vec3::new(0.5, 1024., 0.5)).unwrap();
    let gap = 1. / 2048.;
    let mut chunks = vec![CookedFractureChunk::default(); 2];
    chunks[1].local_transform.p = Vec3::X * (1. + gap);
    for (proximity, count) in [(0., 0), (gap, 1)] {
        let blob =
            build_fracture_blob_from_hulls(vec![h.clone(); 2], chunks.clone(), proximity, 1., 0.)
                .unwrap();
        assert_eq!(blob.bonds().len(), count);
    }
}

#[test]
fn a_shared_vertex_has_no_interface_area() {
    let h = ConvexHull3d::try_from_points(&[Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z], 0.).unwrap();
    let mut chunks = vec![CookedFractureChunk::default(); 2];
    chunks[1].local_transform.p = Vec3::X;
    let blob = build_fracture_blob_from_hulls(vec![h; 2], chunks, 0., 1., 0.).unwrap();
    assert!(blob.bonds().is_empty());
}

#[test]
fn partial_face_overlap_integrates_only_the_common_polygon() {
    let h = ConvexHull3d::from_box(Vec3::splat(0.5)).unwrap();
    let mut chunks = vec![CookedFractureChunk::default(); 2];
    chunks[1].local_transform.p = Vec3::new(1., 0.5, 0.25);
    let blob = build_fracture_blob_from_hulls(vec![h; 2], chunks, 0., 1., 0.).unwrap();
    assert_eq!(blob.bonds().len(), 1);
    let bond = blob.bonds()[0];
    assert_eq!(bond.area, 0.375);
    assert_eq!(bond.centroid, Vec3::new(0.5, 0.25, 0.125));
}

#[test]
fn translated_thin_shards_keep_their_flush_bond() {
    let origin = Vec3::new(10., 5., -7.);
    let q = Quat::from_axis_angle(Vec3::new(1., 2., 3.).normalize_or_zero(), 0.73);
    // Bake two independently rounded, partially overlapping faces.
    let shard = |center: Vec3| {
        let mut vertices = Vec::new();
        for i in 0..8 {
            let local = Vec3::new(
                if i & 1 == 0 { -0.125 } else { 0.125 },
                if i & 2 == 0 { -0.25 } else { 0.25 },
                if i & 4 == 0 { -0.025 } else { 0.025 },
            );
            vertices.push(origin + q.rotate(center + local));
        }
        ConvexHull3d::try_from_points(&vertices, 0.).unwrap()
    };
    let hulls = vec![
        shard(-Vec3::X * 0.125),
        shard(Vec3::X * 0.125 + Vec3::Y * 0.1),
    ];
    let blob =
        build_fracture_blob_from_hulls(hulls, vec![CookedFractureChunk::default(); 2], 0., 1., 0.)
            .unwrap();
    assert_eq!(blob.bonds().len(), 1);
    assert!((blob.bonds()[0].area - 0.4 * 0.05).abs() < 2e-6);

    let h = ConvexHull3d::from_box(Vec3::new(0.025, 0.25, 0.025)).unwrap();
    let mut chunks = vec![CookedFractureChunk::default(); 2];
    chunks[0].local_transform.p = origin;
    chunks[1].local_transform.p = origin + Vec3::X * 0.05;
    let blob = build_fracture_blob_from_hulls(vec![h; 2], chunks, 0., 1., 0.).unwrap();
    assert_eq!(blob.bonds().len(), 1);
}

#[test]
fn axis_aligned_bonds_are_invariant_under_quaternion_sign() {
    let hull = ConvexHull3d::from_box(Vec3::splat(0.5)).unwrap();
    let q = Quat::IDENTITY;
    for distance in [1., 1. + f32::EPSILON] {
        let cook = |a, b| {
            let chunks = [(0., a), (distance, b)].map(|(x, q)| CookedFractureChunk {
                local_transform: Transform3 { p: Vec3::X * x, q },
                anchored: false,
            });
            build_fracture_blob_from_hulls(vec![hull.clone(); 2], chunks.to_vec(), 0., 1., 0.)
                .unwrap()
        };
        let expected = cook(q, q);
        assert_eq!(expected.bonds().len(), usize::from(distance == 1.));
        for (a, b) in [(-q, q), (q, -q), (-q, -q)] {
            assert_eq!(cook(a, b).bonds(), expected.bonds());
        }
    }
}

#[test]
fn representable_gap_requires_the_same_proximity_after_translation() {
    let hull = ConvexHull3d::from_box(Vec3::splat(0.5)).unwrap();
    let gap = 1. / 128.;
    for x in [0., 65_536.] {
        let chunks = [x, x + 1. + gap].map(|center| CookedFractureChunk {
            local_transform: Transform3 {
                p: Vec3::X * center,
                q: Quat::IDENTITY,
            },
            anchored: false,
        });
        let cook = |proximity| {
            build_fracture_blob_from_hulls(
                vec![hull.clone(); 2],
                chunks.to_vec(),
                proximity,
                1.,
                0.,
            )
            .unwrap()
        };
        assert!(
            baryx_geom3d::manifold::convex_interface_3d(
                &hull,
                chunks[0].local_transform,
                &hull,
                chunks[1].local_transform,
                0.,
            )
            .is_none()
        );
        assert!(cook(0.).bonds().is_empty());
        let touching = cook(gap);
        assert_eq!(touching.bonds().len(), 1);
        assert_eq!(touching.bonds()[0].area, 1.);
    }
}

#[test]
fn far_origin_air_gap_excludes_both_interface_and_bond() {
    let hull = ConvexHull3d::from_box(Vec3::splat(0.55)).unwrap();
    let chunks = [16_777_216., 16_777_218.].map(|x| CookedFractureChunk {
        local_transform: Transform3 {
            p: Vec3::X * x,
            q: Quat::IDENTITY,
        },
        anchored: false,
    });
    assert!(
        baryx_geom3d::manifold::convex_interface_3d(
            &hull,
            chunks[0].local_transform,
            &hull,
            chunks[1].local_transform,
            0.
        )
        .is_none()
    );
    let blob = build_fracture_blob_from_hulls(vec![hull; 2], chunks.to_vec(), 0., 1., 0.).unwrap();
    assert!(blob.bonds().is_empty());
}
