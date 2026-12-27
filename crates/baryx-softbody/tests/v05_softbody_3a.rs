//! Skeleton, local CCD and render readback contracts.
#![forbid(unsafe_code)]
#[path = "v05/kick.rs"]
mod kick;
#[path = "v05/streams.rs"]
mod streams;
use baryx_3d::*;
use baryx_softbody::*;
const DT: f32 = 1. / 60.;
fn particles(rest: Vec<Vec3>) -> SoftBodyAsset3d {
    let n = rest.len();
    SoftBodyAsset3d::try_new(rest, vec![1.; n], vec![0.01; n], vec![], vec![], vec![]).unwrap()
}
fn register(w: &mut World3d, a: SoftBodyAsset3d) -> SoftBodyController3d {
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
            damping: 0.,
            aerodynamic_drag: 0.,
            aerodynamic_lift: 0.,
            ..Default::default()
        },
    )
    .unwrap()
}
#[test]
fn row_permutation_drives_constraints_and_frozen_lod_in_vertex_order() {
    let mut w = World3d::new();
    let rest = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let a = particles(rest.to_vec())
        .with_faces(vec![[0, 1, 2]])
        .unwrap()
        .with_skinned_constraints(
            [2, 0, 1]
                .map(|i| SkinnedConstraint3d::new(i, 0., 0., 0.))
                .to_vec(),
        )
        .unwrap();
    assert_eq!(a.skinned_row(2), Some(0));
    assert_eq!(a.skinned_row(3), None);
    let mut c = register(&mut w, a);
    let vertices = rest.map(|p| p + Vec3::Z);
    let rows = [vertices[2], vertices[0], vertices[1]];
    c.set_skinned_targets(&rows, &[]).unwrap();
    c.step(&mut w, DT).unwrap();
    assert_eq!(c.particle_positions(), vertices);
    c.set_lod_state(0., 1).unwrap();
    assert_eq!(c.particle_positions(), vertices);
    c.set_skinned_targets_with_layout(&rest, Some(&[Vec3::Z; 3]), SkinTargetLayout3d::VertexOrder)
        .unwrap();
    assert_eq!(c.particle_positions(), rest);
    c.set_skinned_targets_with_layout(&rows, None, SkinTargetLayout3d::ConstraintOrder)
        .unwrap();
    assert!(
        c.set_skinned_targets_with_layout(&rest, Some(&[Vec3::X]), SkinTargetLayout3d::VertexOrder)
            .is_err()
    );
    assert_eq!(c.particle_positions(), vertices);
}

fn proxy(kind: usize, x: f32) -> LocalCollider3d {
    let p = Vec3::X * x;
    match kind {
        0 => LocalCollider3d::sphere(p, 0.025),
        1 => LocalCollider3d::capsule(p - Vec3::Y, p + Vec3::Y, 0.025),
        _ => LocalCollider3d::tapered_capsule(p - Vec3::Y, p + Vec3::Y, 0.04, 0.01),
    }
}
#[test]
fn swept_solid_proxies_block_complete_crossings_in_both_directions() {
    for kind in 0..3 {
        for (x0, x1, p0, p1) in [(-1., 1., 0., 0.), (0., 0., -2., 2.), (1., -1., -1., 1.)] {
            let mut w = World3d::new();
            let mut c = register(&mut w, particles(vec![Vec3::X * p0]));
            let start = proxy(kind, x0);
            let end = proxy(kind, x1);
            assert!(
                start.shape.signed_distance(Vec3::X * p0) > 0.1
                    && end.shape.signed_distance(Vec3::X * p1) > 0.1
            );
            c.set_local_colliders(&[start]).unwrap();
            c.update_local_collider_pose(0, end.shape).unwrap();
            c.apply_particle_impulse(0, Vec3::X * ((p1 - p0) / DT))
                .unwrap();
            c.step(&mut w, DT).unwrap();
            let p = c.particle_position(0).unwrap();
            assert!(
                (p.x - x1) * (p0 - x0) > 0.0 && end.shape.signed_distance(p) >= 0.01,
                "{kind} {p:?}"
            );
        }
    }
}
#[test]
fn ccd_rejects_near_miss_and_masked_proxy() {
    let mut w = World3d::new();
    let mut map = VertexWeightMap3d::uniform(2);
    map.collider_mask[0] = 2;
    let a = particles(vec![Vec3::ZERO, Vec3::new(0., 0.03, 0.03)])
        .with_vertex_weight_map(map)
        .unwrap();
    let mut c = register(&mut w, a);
    c.set_local_colliders(&[proxy(0, -1.).with_group(1)])
        .unwrap();
    c.update_local_collider_pose(0, proxy(0, 1.).shape).unwrap();
    c.step(&mut w, DT).unwrap();
    assert_eq!(
        c.particle_positions(),
        [Vec3::ZERO, Vec3::new(0., 0.03, 0.03)]
    );
}

#[test]
fn palette_distinguishes_bind_space_and_bone_space_and_rejects_invalid_updates() {
    let inf = SkinInfluence3d {
        joints: [0, 1, 0, 0],
        weights: [1., 3., 0., 0.],
    };
    let b = BoneProxyBinding3d {
        bone: 1,
        local_shape: proxy(1, 0.).shape,
        group_mask: 8,
        friction: 0.25,
    };
    let id = Transform3::IDENTITY;
    assert!(SkeletonBinding3d::new(&[Vec3::X], vec![id], vec![inf], vec![]).is_err());
    assert!(
        SkeletonBinding3d::new(
            &[Vec3::X],
            vec![id, id],
            vec![SkinInfluence3d {
                weights: [0.; 4],
                ..inf
            }],
            vec![b]
        )
        .is_err()
    );
    let inv = [id, Transform3 { p: -Vec3::X, ..id }];
    let mut skin = SkeletonBinding3d::new(&[Vec3::X], inv.to_vec(), vec![inf], vec![b]).unwrap();
    let poses = [id, Transform3 { p: Vec3::Y, ..id }];
    skin.update_bone_transforms(&poses, DT).unwrap();
    let p = Vec3::new(0.25, 0.75, 0.);
    assert_eq!(skin.skinned_targets(), [p]);
    assert_eq!(
        skin.local_colliders()[0].shape,
        b.local_shape.transformed(poses[1])
    );
    assert_eq!(skin.local_colliders()[0].collision_group, 8);
    assert!(
        skin.update_bone_transforms(
            &[
                id,
                Transform3 {
                    p: Vec3::splat(f32::NAN),
                    ..id
                }
            ],
            DT
        )
        .is_err()
    );
    assert_eq!(skin.skinned_targets(), [p]);
    let mut w = World3d::new();
    let mut c = register(&mut w, particles(vec![Vec3::X]));
    c.set_reference_frame(BodyPose3d::new(Vec3::Z, Quat::IDENTITY), DT)
        .unwrap();
    c.apply_skeleton_binding(&skin).unwrap();
    c.set_lod_state(0., 1).unwrap();
    assert_eq!(c.particle_position(0).unwrap(), p + Vec3::Z);
    assert_eq!(c.local_collider_count(), 1);
    skin.update_bone_transforms(&[id, id], 1.).unwrap();
    assert_eq!(skin.target_velocities(), [-Vec3::Y * 0.75]);
}

#[test]
fn vrm_reference_drag_and_independent_gravity() {
    let params = VrmSpringBoneParams3d {
        stiffness: 0.,
        drag_force: 0.2,
        gravity_power: 3.,
        gravity_dir: Vec3::X,
        hit_radius: 0.015,
        collider_mask: 17,
    };
    let m = params.to_hair_material(DT).unwrap();
    assert!((baryx_foundation::math::exp(-m.angular_damping * DT) - 0.8).abs() < 1e-6);
    assert_eq!(m.radius.sample(1.), 0.015);
    assert_eq!(m.collider_mask, 17);
    assert!(params.to_hair_material(0.).is_err());
    let strand = |sign: f32| {
        let mut d = HairStrandDesc3d::new(vec![Vec3::ZERO, -Vec3::Y], 0.01);
        d.material = VrmSpringBoneParams3d {
            gravity_dir: Vec3::X * sign,
            ..params
        }
        .to_hair_material(DT)
        .unwrap();
        d.pin_root = false;
        d
    };
    let mut w = World3d::new();
    let mut c = SoftBodyController3d::register(
        &mut w,
        1,
        SoftBodyAsset3d::hair_strands(&[strand(1.), strand(-1.)]).unwrap(),
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            enable_rigid_coupling: false,
            ..Default::default()
        },
    )
    .unwrap();
    c.step(&mut w, DT).unwrap();
    let p = c.particle_positions();
    assert!(p[0].x > 0. && p[2].x < 0.);
}

#[test]
fn staging_layout_handedness_and_dirty_pages() {
    assert_eq!(
        (size_of::<RenderVertex3d>(), align_of::<RenderVertex3d>()),
        (48, 16)
    );
    assert_eq!(
        (size_of::<SkinMatrix3d>(), align_of::<SkinMatrix3d>()),
        (48, 16)
    );
    #[cfg(feature = "bytemuck")]
    {
        fn pod<T: bytemuck::Pod + bytemuck::Zeroable>() {}
        pod::<RenderVertex3d>();
        pod::<SkinMatrix3d>();
    }
    let id = Transform3::IDENTITY;
    let pose = Transform3 {
        p: Vec3::Y,
        q: Quat::from_axis_angle(Vec3::Z, std::f32::consts::FRAC_PI_2),
    };
    let mut matrix = [SkinMatrix3d::default()];
    write_bone_skin_matrices(&[pose], &[Transform3 { p: Vec3::X, ..id }], &mut matrix).unwrap();
    assert!((matrix[0].rows[1][3] - 2.).abs() < 1e-5 && (matrix[0].rows[0][1] + 1.).abs() < 1e-5);
    let mut rest = vec![Vec3::ZERO; 129];
    rest[1] = Vec3::X;
    rest[2] = Vec3::Y;
    let mut w = World3d::new();
    let mut c = register(
        &mut w,
        particles(rest.clone()).with_faces(vec![[0, 1, 2]]).unwrap(),
    );
    let mut s = RenderReadbackScratch3d::new(&c).unwrap();
    let mut out = [RenderVertex3d::default(); 129];
    let mut uv = [[0., 0.]; 129];
    uv[1][0] = 1.;
    uv[2][1] = -1.;
    let first = c
        .write_render_vertices(Vec3::ZERO, Some(&uv), &mut out, &mut s)
        .unwrap();
    assert_eq!(first.dirty_page_count, 3);
    assert_eq!(s.dirty_pages(), [7]);
    assert_eq!(out[0].normal, [0., 0., 1., 0.]);
    assert_eq!(out[0].tangent, [1., 0., 0., -1.]);
    assert_eq!(
        c.write_render_vertices(Vec3::ZERO, Some(&uv), &mut out, &mut s)
            .unwrap()
            .dirty_page_count,
        0
    );
    rest[64] = Vec3::Z;
    c.set_skinned_targets(&rest, &[]).unwrap();
    c.set_lod_state(0., 1).unwrap();
    assert!(
        c.write_render_vertices(Vec3::ZERO, Some(&uv[..3]), &mut out, &mut s)
            .is_err()
    );
    let next = c
        .write_render_vertices(Vec3::ZERO, Some(&uv), &mut out, &mut s)
        .unwrap();
    assert_eq!(s.dirty_pages(), [2]);
    assert_eq!(next.pose_epoch, first.pose_epoch + 1);
    assert_eq!(next.topology_epoch, first.topology_epoch);
}
