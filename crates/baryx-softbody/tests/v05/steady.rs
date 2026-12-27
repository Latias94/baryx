//! Runs inside the dedicated, single-test counting allocator binary.
use super::*;
const DT: f32 = 1. / 60.;
fn register(w: &mut World3d, a: SoftBodyAsset3d, surface: bool) -> SoftBodyController3d {
    SoftBodyController3d::register(
        w,
        1,
        a,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 1,
            iterations: 1,
            gravity_scale: 0.,
            enable_rigid_coupling: false,
            enable_self_collision: surface,
            damping: 0.,
            aerodynamic_drag: 0.,
            aerodynamic_lift: 0.,
            ..Default::default()
        },
    )
    .unwrap()
}

pub fn large_faces() {
    // Fifty disjoint lining triangles, each underneath a 14x14 outer patch
    // plus one probe. All probes beyond face 26 used to be skipped.
    let n = 10_000;
    let mut rest = Vec::with_capacity(n);
    let mut weights = vec![1.; n];
    let mut map = VertexWeightMap3d::uniform(n);
    let mut faces = Vec::new();
    let mut outer = Vec::new();
    for patch in 0..50 {
        let i = rest.len();
        let p = Vec3::X * (patch as f32 * 4.);
        rest.extend([p, p + Vec3::X * 3., p + Vec3::Y * 3.]);
        weights[i..i + 3].fill(0.);
        faces.push([i, i + 1, i + 2]);
        map.cloth_layer[i + 3..i + 200].fill(1);
        for y in 0..14 {
            for x in 0..14 {
                let j = rest.len();
                rest.push(p + Vec3::new(0.1 + x as f32 * 0.08, 0.1 + y as f32 * 0.08, 0.003));
                if x < 13 && y < 13 {
                    outer.extend([[j, j + 1, j + 14], [j + 1, j + 15, j + 14]]);
                }
            }
        }
        rest.push(p + Vec3::new(1.3, 1.3, 0.003));
    }
    faces.extend(outer);
    let a = SoftBodyAsset3d::try_new(rest, weights, vec![0.01; n], vec![], vec![], vec![])
        .unwrap()
        .with_faces(faces)
        .unwrap()
        .with_vertex_weight_map(map)
        .unwrap();
    let mut w = World3d::new();
    let mut c = register(&mut w, a, true);
    c.step(&mut w, DT).unwrap();
    for (i, patch) in c
        .particle_positions()
        .as_chunks::<200>()
        .0
        .iter()
        .enumerate()
    {
        assert!(patch[3..].iter().all(|p| p.z >= 0.01999), "lining face {i}");
    }
    let before = COUNTER.counts();
    c.step(&mut w, DT).unwrap();
    assert_eq!(
        COUNTER.counts(),
        before,
        "large-face BVH refit and traversal"
    );
}

pub fn palette_sweep_and_readback() {
    let a = SoftBodyAsset3d::try_new(
        vec![Vec3::ZERO],
        vec![1.],
        vec![0.01],
        vec![],
        vec![],
        vec![],
    )
    .unwrap();
    let mut w = World3d::new();
    let mut c = register(&mut w, a, false);
    let id = Transform3::IDENTITY;
    let mut binding = SkeletonBinding3d::new(
        &[Vec3::ZERO],
        vec![id],
        vec![SkinInfluence3d {
            joints: [0; 4],
            weights: [1., 0., 0., 0.],
        }],
        vec![BoneProxyBinding3d {
            bone: 0,
            local_shape: LocalCollider3d::capsule(-Vec3::Y, Vec3::Y, 0.03).shape,
            group_mask: 1,
            friction: 0.,
        }],
    )
    .unwrap();
    let mut scratch = RenderReadbackScratch3d::new(&c).unwrap();
    let mut out = [RenderVertex3d::default()];
    let mut snapshot = binding.capture_snapshot();
    let mut matrix = [SkinMatrix3d::default()];
    let mut tick = |sign: f32| {
        c.set_particle_pin(0, Vec3::ZERO).unwrap();
        c.clear_particle_pin(0).unwrap();
        let poses = [Transform3 {
            p: Vec3::X * sign,
            ..id
        }];
        binding.update_bone_transforms(&poses, DT).unwrap();
        binding.capture_snapshot_into(&mut snapshot);
        binding.restore_snapshot(&snapshot).unwrap();
        c.apply_skeleton_binding(&binding).unwrap();
        c.step(&mut w, DT).unwrap();
        write_bone_skin_matrices(&poses, &[id], &mut matrix).unwrap();
        c.write_render_vertices(Vec3::ZERO, None, &mut out, &mut scratch)
            .unwrap();
        out[0].position[0] * sign
    };
    tick(-1.);
    assert!(tick(1.) >= 1.04);
    let before = COUNTER.counts();
    for _ in 0..16 {
        assert!(tick(-1.) >= 1.04);
        assert!(tick(1.) >= 1.04);
    }
    assert_eq!(
        COUNTER.counts(),
        before,
        "palette, moving capsule CCD and render writes"
    );
}
