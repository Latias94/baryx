use super::*;
use crate::{
    ScaledShape3d, Shape3d, Sphere3d, TriMesh3d, cast_shape_voxels_3d, collide_shape_voxels_3d,
    point_in_shape_3d, project_point_3d, raycast_shape_3d, raycast_voxels_3d,
};
use baryx_foundation::{bvh::Ray3d, math::Quat};
const I: Transform3 = Transform3::IDENTITY;
const MODE: SimdMode = SimdMode::Auto;

#[test]
fn validation_precedes_allocation_and_rejects_collapsed_cells() {
    use PhysicsError::*;
    let s = Vec3::splat(1.);
    let new = VoxelGrid3d::try_new;
    for (size, e) in [
        (Vec3::ZERO, InvalidParameter),
        (-s, InvalidParameter),
        (s * 0.001, DegenerateShape),
        (s * f32::NAN, NonFinite),
        (s * f32::INFINITY, NonFinite),
        (s * f32::MAX, NonFinite),
        (s * 1.1e19, NonFinite),
    ] {
        assert_eq!(new([1; 3], size, vec![1], None).unwrap_err(), e);
    }
    assert_eq!(
        new([1, 0, 1], s, vec![], None).unwrap_err(),
        InvalidParameter
    );
    for dims in [[1 << 25, 1, 1], [1024, 1024, 342], [u32::MAX; 3]] {
        assert_eq!(new(dims, s, vec![], None).unwrap_err(), CapacityExceeded);
    }
    for (bits, mats, e) in [
        (vec![], None, InvalidParameter),
        (vec![1, 0], None, InvalidParameter),
        (vec![1], Some(vec![1]), InvalidParameter),
    ] {
        assert_eq!(new([2, 1, 1], s, bits, mats).unwrap_err(), e);
    }
    // Unused trailing bits are canonicalized to zero; empty occupancy is a legal empty chunk.
    let empty = new([2, 1, 1], s, vec![0xfc], None).unwrap();
    assert!(empty.is_empty());
    assert!(!empty.has_exposed_surface());
    assert_eq!(empty.occupied(), &[0]);
    assert_eq!(empty.local_aabb(), Aabb3::EMPTY);
    assert_eq!(empty.world_aabb(I), Aabb3::EMPTY);
    assert_eq!(
        VoxelGrid3d::try_from_coords(s, &[]).unwrap_err(),
        DegenerateShape
    );
    assert_eq!(
        VoxelGrid3d::try_from_coords(s, &[[u32::MAX, 0, 0]]).unwrap_err(),
        CapacityExceeded
    );
    let v = VoxelGrid3d::try_from_coords(s, &[[0; 3]]).unwrap();
    assert_eq!(v.scaled(Vec3::ZERO).unwrap_err(), DegenerateShape);
    assert_eq!(v.scaled(Vec3::splat(f32::NAN)).unwrap_err(), NonFinite);
    // The first duplicate is near 2^24 / 1.5. The last two need not coincide.
    let n = 12_000_000;
    assert_eq!(
        new([1, n, 1], s * 1.5, vec![1; n as usize / 8], None).unwrap_err(),
        DegenerateShape
    );
}

#[test]
fn sparse_grid_canonical_bits_bounds_and_reserved_ids() {
    let s = Vec3::new(2., 3., 4.);
    let g = VoxelGrid3d::try_from_coords(s, &[[1, 1, 1], [2, 1, 1], [1, 1, 1]]).unwrap();
    assert_eq!(g.dims(), [3, 2, 2]);
    assert_eq!(g.occupied(), [0, 12]);
    let v = VoxelGrid3d::try_new(g.dims(), s, vec![0, 252], Some((1..=12).collect())).unwrap();
    assert_eq!(v.occupied(), g.occupied());
    assert_eq!(v.cell_material(2, 1, 1), 12);
    assert_eq!(v.cell_material(u32::MAX, 0, 0), 0);
    assert!(!v.is_solid(3, 1, 1));
    assert_eq!(v.local_aabb().min, s);
    assert_eq!(v.local_aabb().max, Vec3::new(6., 6., 8.));
    assert_eq!(v.subshape_id(2, 1, 1, 5, 1), Some(143));
    for i in 0..144 {
        let (x, y, z, f, t) = v.decode_subshape_id(i).unwrap();
        assert_eq!(v.subshape_id(x, y, z, f, t), Some(i));
    }
    assert!(v.decode_subshape_id(144).is_none());
    assert!(v.subshape_id(2, 1, 1, 6, 0).is_none());
    assert!(v.face_triangle(0, 0, 0, 0, 0).is_none());
    assert!(v.edge_angles(2, 1, 1, 5, 2).is_none());
    let tf = Transform3 {
        p: Vec3::new(1e6, 17., -1e6),
        q: Quat::from_axis_angle(Vec3::Y, 0.7),
    };
    let b = v.world_aabb(tf);
    v.visit_triangles(|_, tri| {
        for p in tri {
            let p = tf.transform_point(p);
            assert!(b.intersects(Aabb3::new(p, p)));
        }
    });
}

#[test]
fn culls_six_internal_directions_and_buried_blocks() {
    let g = VoxelGrid3d::try_new([2; 3], Vec3::splat(1.), vec![255], None).unwrap();
    let mut seen = [0; 6];
    g.visit(g.local_aabb(), MODE, |f| {
        let (x, y, z, face, t) = g.decode_subshape_id(f.id).unwrap();
        let axis = usize::from(face / 2);
        assert_eq!([x, y, z][axis], u32::from(face % 2));
        assert_eq!(g.face_triangle(x, y, z, face, t), Some(f.vertices));
        assert!(g.face_triangle(x, y, z, face ^ 1, t).is_none());
        assert!(g.edge_angles(x, y, z, face ^ 1, t).is_none());
        seen[face as usize] += 1;
    });
    assert_eq!(seen, [8; 6]);
    let g = VoxelGrid3d::try_new([12; 3], Vec3::splat(1.), vec![255; 216], None).unwrap();
    assert_eq!(
        g.blocks
            .leaves()
            .iter()
            .filter(|l| l.bounds.intersects(l.bounds))
            .count(),
        26
    );
    let mut count = 0;
    g.visit_triangles(|_, _| count += 1);
    assert_eq!(count, 12 * 12 * 12);
}

#[test]
fn every_fold_matches_indexed_mesh_under_all_reflections() {
    // Three mutually perpendicular arms expose convex, concave and flat edges.
    let base =
        VoxelGrid3d::try_from_coords(Vec3::splat(1.), &[[0; 3], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
            .unwrap();
    for mask in 0..8 {
        let sign = |bit| if mask & bit == 0 { 1. } else { -1. };
        let scale = Vec3::new(sign(1), 2. * sign(2), 3. * sign(4));
        let scaled = ScaledShape3d::try_new(Shape3d::Voxels(base.clone().into()), scale).unwrap();
        let Shape3d::Voxels(g) = scaled.shape() else {
            panic!()
        };
        assert_eq!(g.voxel_size(), scale);
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut codes = Vec::new();
        g.visit(g.local_aabb(), MODE, |f| {
            let (x, y, z, face, t) = g.decode_subshape_id(f.id).unwrap();
            let [a, b, c] = f.vertices;
            let center = (g.vertex([x, y, z]) + g.vertex([x + 1, y + 1, z + 1])) * 0.5;
            assert!((b - a).cross(c - a).dot(a - center) > 0.);
            let angles = g.edge_angles(x, y, z, face, t).unwrap();
            assert!(angles.contains(&-1));
            assert_eq!(angles, f.angles);
            indices.push(f.vertices.map(|v| {
                let i = vertices.iter().position(|&p| p == v).unwrap_or_else(|| {
                    vertices.push(v);
                    vertices.len() - 1
                });
                i as u32
            }));
            codes.push(f.angles);
        });
        let mesh = TriMesh3d::try_new(vertices, indices).unwrap();
        assert_eq!(codes, mesh.edge_angles());
        assert!(codes.iter().flatten().any(|&a| a < -1));
        assert!(codes.iter().flatten().any(|&a| a > 0));
        assert!(
            codes
                .iter()
                .any(|a| a.iter().filter(|&&x| x == -1).count() >= 2)
        );
    }
}

#[test]
fn watertight_ray_ties_on_block_seams_and_corners() {
    let g = VoxelGrid3d::try_new([8, 1, 8], Vec3::splat(1.), vec![255; 8], None).unwrap();
    let shape = Shape3d::Voxels(g.clone().into());
    for (x, z, owner) in [
        (4., 4., [3, 3]),
        (4., 3.5, [3, 3]),
        (0., 0., [0, 0]),
        (8., 8., [7, 7]),
    ] {
        let p = Vec3::new(x, 1., z);
        for dir in [-Vec3::Y, Vec3::new(0.25, -1., -0.125)] {
            let ray = Ray3d {
                origin: p - dir * 2.,
                dir,
                max_t: 2.,
            };
            let hit = raycast_voxels_3d(&g, I, ray, 2.).unwrap();
            // Oblique rays also intersect the side at an outer corner.
            // Both X faces precede +Y in the packed ID order.
            let (face, tri, normal) = if dir.x != 0. && x == 0. {
                (0, 1, -Vec3::X)
            } else if dir.x != 0. && x == 8. {
                (1, 0, -Vec3::X)
            } else {
                (3, u8::from(x != z), Vec3::Y)
            };
            assert_eq!((hit.point, hit.normal, hit.t), (p, normal, 2.));
            assert_eq!(
                g.decode_subshape_id(hit.subshape_id),
                Some((owner[0], 0, owner[1], face, tri))
            );
            assert_eq!(raycast_shape_3d(&shape, I, ray, MODE), Some(hit));
            assert!(raycast_voxels_3d(&g, I, ray, 1.99).is_none());
        }
    }
    assert!(!point_in_shape_3d(&shape, I, Vec3::splat(0.5)));
    let ray = Ray3d {
        origin: Vec3::splat(0.5),
        dir: Vec3::X,
        max_t: 8.,
    };
    assert_eq!(raycast_voxels_3d(&g, I, ray, 8.).unwrap().t, 7.5);
}

#[test]
fn projection_sweep_and_contacts_use_exposed_triangles() {
    let grid = VoxelGrid3d::try_from_coords(Vec3::splat(1.), &[[0; 3], [1, 0, 0]]).unwrap();
    let shape = Shape3d::Voxels(grid.clone().into());
    let at = |y| Transform3 {
        p: Vec3::new(1., y, 0.5),
        ..I
    };
    let p = project_point_3d(&shape, I, at(3.).p, MODE);
    assert_eq!(
        (p.point, p.normal, p.distance, p.inside),
        (at(1.).p, Vec3::Y, 2., false)
    );
    assert_eq!(grid.decode_subshape_id(p.subshape).unwrap().3, 3);
    assert_eq!(project_point_3d(&shape, I, at(0.5).p, MODE).distance, 0.5);
    let ball = Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap());
    let cast = |end| cast_shape_voxels_3d(&ball, at(3.25), -Vec3::Y * 4., &grid, I, end, MODE);
    assert!(cast(0.4).is_none());
    let hit = cast(1.).unwrap();
    assert!((hit.fraction - 0.5).abs() < 1e-5);
    assert_eq!(hit.surface_normal, Vec3::Y);
    let mut out = Vec::new();
    collide_shape_voxels_3d(&ball, at(1.24), &grid, I, 0.01, MODE, &mut out);
    assert_eq!(out.len(), 2);
    assert!(out[0].0 < out[1].0);
    assert!(out.iter().all(|(_, m)| m.normal == -Vec3::Y));
    collide_shape_voxels_3d(&ball, at(1.24), &grid, I, f32::NAN, MODE, &mut out);
    assert!(out.is_empty());
}

#[test]
fn voxel_hot_update_refits_locally_preserves_disjoint_clusters_and_is_atomic() {
    // Populate two solid blocks far apart plus cells inside block 0 so toggling one cell
    // preserves block topology and exercises local BVH4 refit.
    let mut coords = Vec::new();
    for x in 0..104u32 {
        coords.push([x, 0, 0]);
    }
    let mut grid = VoxelGrid3d::try_from_coords(Vec3::splat(1.0), &coords).unwrap();
    assert_eq!(grid.blocks.leaves().len(), 26);
    assert_eq!(grid.blocks.refit_count(), 0);

    // Empty and unchanged / self-canceling edits are pure no-ops.
    assert!(grid.preflight_modify_cells(&[]).unwrap().is_none());
    let noop = grid
        .try_modify_cells(&[([0, 0, 0], false), ([0, 0, 0], true)])
        .unwrap();
    assert!(!noop.intersects(noop));
    assert_eq!(grid.blocks.leaves().len(), 26);
    assert_eq!(grid.blocks.refit_count(), 0);

    // Disjoint edits at x=0 and x=100 stay separate dirty AABBs (never covering x=50).
    let (regions, _new_bounds) = grid
        .preflight_modify_cells(&[([0, 0, 0], false), ([100, 0, 0], false)])
        .unwrap()
        .expect("disjoint edits should produce dirty regions");
    assert_eq!(regions.len(), 2, "expected 2 disjoint dirty clusters");
    let mid_probe = Aabb3::new(Vec3::new(49.5, -1.0, -1.0), Vec3::new(50.5, 2.0, 2.0));
    assert!(
        regions.iter().all(|r| !r.intersects(mid_probe)),
        "disjoint dirty regions must not merge across x=50: {regions:?}"
    );

    // Mutating boundary cells inside populated 4x4x4 blocks shrinks their block AABBs and
    // refits locally up to the root without rebuilding SAH.
    let dirty = grid
        .try_modify_cells(&[([0, 0, 0], false), ([103, 0, 0], false)])
        .unwrap();
    assert!(dirty.intersects(dirty));
    assert_eq!(grid.blocks.leaves().len(), 26);
    assert!(grid.blocks.refit_count() >= 1);
    assert!(!grid.is_solid(0, 0, 0));
    assert!(!grid.is_solid(103, 0, 0));

    // Clearing the final solid cell transitions cleanly to a legal empty chunk and can be
    // refilled in place without reallocating or rebuilding the BVH4 topology.
    let mut tiny = VoxelGrid3d::try_from_coords(Vec3::splat(1.0), &[[0, 0, 0]]).unwrap();
    let tiny_nodes = tiny.blocks.nodes().as_ptr();
    let dirty_empty = tiny.try_modify_cells(&[([0, 0, 0], false)]).unwrap();
    assert!(dirty_empty.intersects(dirty_empty));
    assert!(tiny.is_empty());
    assert_eq!(tiny.solid_count(), 0);
    assert!(!tiny.has_exposed_surface());
    assert_eq!(tiny.local_aabb(), Aabb3::EMPTY);
    assert_eq!(tiny.world_aabb(I), Aabb3::EMPTY);
    assert_eq!(tiny.blocks.nodes().as_ptr(), tiny_nodes);
    assert!(
        raycast_voxels_3d(
            &tiny,
            I,
            Ray3d {
                origin: Vec3::new(0.5, 5.0, 0.5),
                dir: -Vec3::Y,
                max_t: 10.0,
            },
            10.0,
        )
        .is_none()
    );
    let dirty_refill = tiny.try_modify_cells(&[([0, 0, 0], true)]).unwrap();
    assert!(dirty_refill.intersects(dirty_refill));
    assert!(!tiny.is_empty());
    assert!(tiny.has_exposed_surface());
    assert_eq!(tiny.local_aabb(), Aabb3::new(Vec3::ZERO, Vec3::ONE));
    assert_eq!(tiny.blocks.nodes().as_ptr(), tiny_nodes);
}

#[test]
fn boundary_halo_culls_seam_faces_and_matches_monolithic_dihedrals_under_reflections() {
    // Build a 3-chunk monolithic grid along X (2x2x2 each -> 6x2x2 total):
    // left chunk (x=0..2): floor y=0 solid
    // middle chunk (x=2..4): floor y=0 solid + pillar at [2, 1, 0]
    // right chunk (x=4..6): floor y=0 solid + wall at [4, 1, 1] (diagonal neighbor of [3, 0, 1]!)
    let mut mono_coords = Vec::new();
    for x in 0..6 {
        for z in 0..2 {
            mono_coords.push([x, 0, z]);
        }
    }
    mono_coords.push([2, 1, 0]);
    mono_coords.push([4, 1, 1]);
    let mono = VoxelGrid3d::try_from_coords(Vec3::splat(1.0), &mono_coords).unwrap();

    // Build the middle chunk [2..4, 0..2, 0..2] standalone with a 6-face + 12-edge halo.
    let dims = [2, 2, 2];
    let mut mid_bits = vec![0u8; 1];
    for [x, y, z] in [[0, 0, 0], [1, 0, 0], [0, 0, 1], [1, 0, 1], [0, 1, 0]] {
        let i = index(dims, [x, y, z]) as usize;
        mid_bits[i / 8] |= 1 << (i % 8);
    }
    let mut halo = VoxelBoundaryHalo3d::try_empty_with_edges(dims).unwrap();
    // -X neighbor (x=1 in mono): y=0, z=0..2 solid
    halo.set_face_solid(0, 0, 0, true).unwrap();
    halo.set_face_solid(0, 0, 1, true).unwrap();
    // +X neighbor (x=4 in mono): y=0 z=0..2 solid, and y=1 z=1 solid
    halo.set_face_solid(1, 0, 0, true).unwrap();
    halo.set_face_solid(1, 0, 1, true).unwrap();
    halo.set_face_solid(1, 1, 1, true).unwrap();
    // Also test a diagonal chunk-edge solid at (+X, +Y, z=0) if we raise a wall above the chunk:
    // Wait: in mono above, y=1 is inside dims=[2,2,2]. Verify seam face culling and dihedrals!
    let mid =
        VoxelGrid3d::try_new_with_boundary_halo(dims, Vec3::splat(1.0), mid_bits, None, Some(halo))
            .unwrap();

    // Seam faces on -X (x=0, y=0) and +X (x=1, y=0) must be culled by the halo.
    assert!(mid.face_triangle(0, 0, 0, 0, 0).is_none());
    assert!(mid.face_triangle(0, 0, 1, 0, 0).is_none());
    assert!(mid.face_triangle(1, 0, 0, 1, 0).is_none());
    assert!(mid.face_triangle(1, 0, 1, 1, 0).is_none());

    // Compare every exposed face and edge dihedral angle against the monolithic grid under
    // all 8 sign reflection masks!
    for mask in 0..8 {
        let sign = |bit| if mask & bit == 0 { 1.0 } else { -1.0 };
        let scale = Vec3::new(sign(1), 2.0 * sign(2), 3.0 * sign(4));
        let mono_s = mono.scaled(scale).unwrap();
        let mid_s = mid.scaled(scale).unwrap();
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..2 {
                    for face in 0..6u8 {
                        for tri in 0..2u8 {
                            assert_eq!(
                                mid_s.edge_angles(x, y, z, face, tri),
                                mono_s.edge_angles(x + 2, y, z, face, tri),
                                "dihedral mismatch at [{x},{y},{z}] face={face} tri={tri} mask={mask}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn boundary_halo_12_edge_concave_corner_and_buried_chunk_zero_exposure() {
    // Test 12-edge diagonal neighbor: a 2x1x2 slab where cell [1, 0, 1] has +X neighbor
    // [2, 0, 1] solid AND diagonal (+X, +Y) neighbor [2, 1, 1] solid (wall rising on chunk seam).
    let dims = [2, 1, 2];
    let mut halo = VoxelBoundaryHalo3d::try_empty_with_edges(dims).unwrap();
    // +X face (face=1): (y=0, z=0) and (y=0, z=1) solid
    halo.set_face_solid(1, 0, 0, true).unwrap();
    halo.set_face_solid(1, 0, 1, true).unwrap();
    // +X, +Y edge running along Z: axis=2 (Z) -> base=8, u_pos(+X)=1, v_pos(+Y)=1 -> edge 11.
    halo.set_edge_solid(11, 1, true).unwrap();
    let slab = VoxelGrid3d::try_new_with_boundary_halo(
        dims,
        Vec3::splat(1.0),
        vec![0b1111],
        None,
        Some(halo),
    )
    .unwrap();
    // Compare top face (+Y, face=3) of [1, 0, 1] against a monolithic 3x2x2 grid with [2, 1, 1] solid.
    let mono = VoxelGrid3d::try_from_coords(
        Vec3::splat(1.0),
        &[
            [0, 0, 0],
            [1, 0, 0],
            [2, 0, 0],
            [0, 0, 1],
            [1, 0, 1],
            [2, 0, 1],
            [2, 1, 1],
        ],
    )
    .unwrap();
    for tri in 0..2u8 {
        let slab_angles = slab.edge_angles(1, 0, 1, 3, tri).unwrap();
        let mono_angles = mono.edge_angles(1, 0, 1, 3, tri).unwrap();
        assert_eq!(slab_angles, mono_angles);
    }
    // Without edge bit (z=0), the +X edge of [1, 0, 0]'s top face is flat (-1).
    let flat_angles = slab.edge_angles(1, 0, 0, 3, 1).unwrap();
    let mono_flat = mono.edge_angles(1, 0, 0, 3, 1).unwrap();
    assert_eq!(flat_angles, mono_flat);
    assert!(flat_angles.iter().filter(|&&a| a == -1).count() >= 2);
    // With edge bit (z=1), [1, 0, 1]'s top face has a concave fold (< -1).
    let concave_a = slab.edge_angles(1, 0, 1, 3, 0).unwrap();
    let concave_b = slab.edge_angles(1, 0, 1, 3, 1).unwrap();
    assert!(
        concave_a.iter().chain(&concave_b).any(|&a| a < -1),
        "expected concave fold across diagonal +X/+Y chunk edge"
    );

    // Buried 2x2x2 solid chunk sealed on all 6 faces has zero exposed surface & Aabb3::EMPTY.
    let sealed =
        VoxelBoundaryHalo3d::try_from_faces([2, 2, 2], core::array::from_fn(|_| vec![0x0f]))
            .unwrap();
    let mut buried = VoxelGrid3d::try_new_with_boundary_halo(
        [2, 2, 2],
        Vec3::splat(1.0),
        vec![0xff],
        None,
        Some(sealed),
    )
    .unwrap();
    assert!(!buried.is_empty());
    assert!(buried.is_filled());
    assert!(!buried.has_exposed_surface());
    assert_eq!(buried.local_aabb(), Aabb3::EMPTY);
    assert_eq!(buried.world_aabb(I), Aabb3::EMPTY);
    assert!(Shape3d::Voxels(buried.clone().into()).is_empty());
    // Clearing halo in place exposes all 6 outer faces without rebuilding BVH4.
    let nodes_ptr = buried.blocks.nodes().as_ptr();
    buried.try_set_boundary_halo(None).unwrap();
    assert!(buried.has_exposed_surface());
    assert_eq!(
        buried.local_aabb(),
        Aabb3::new(Vec3::ZERO, Vec3::splat(2.0))
    );
    assert_eq!(buried.blocks.nodes().as_ptr(), nodes_ptr);
}

#[test]
fn activating_and_emptying_blocks_matches_fresh_grid() {
    let mut g = VoxelGrid3d::try_new(
        [64, 1, 1],
        Vec3::splat(1.),
        vec![1, 0, 0, 0, 0, 0, 0, 128],
        None,
    )
    .unwrap();
    let slots = g.blocks.nodes().as_ptr();
    for edits in [
        [([0, 0, 0], false), ([4, 0, 0], true)],
        [([4, 0, 0], false), ([3, 0, 0], true)],
        [([63, 0, 0], false), ([44, 0, 0], true)],
    ] {
        let (_, expected) = g.preflight_modify_cells(&edits).unwrap().unwrap();
        g.try_modify_cells(&edits).unwrap();
        let fresh = VoxelGrid3d::try_new(g.dims, g.voxel_size, g.occupied.clone(), None).unwrap();
        assert_eq!(slots, g.blocks.nodes().as_ptr());
        assert_eq!(expected, g.local_aabb());
        assert_eq!(g.local_aabb(), fresh.local_aabb());
        assert_eq!(g.blocks.nodes(), fresh.blocks.nodes());
        assert_eq!(g.blocks.leaves(), fresh.blocks.leaves());
    }
}
