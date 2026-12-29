use super::*;
#[test]
fn link_snapshot_shares_publication() {
    use crate::{Base, LinkBody};
    let mut w = World3d::new();
    let tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE)),
        Transform3::IDENTITY,
    )
    .unwrap();
    let id = w.create_articulation(tree).unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    w.attach_articulation_shape(
        link,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
    )
    .unwrap();
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    let mut snap = World3dSnapshot::default();
    for _ in 0..3 {
        w.capture_snapshot(&mut snap);
        let published = Arc::clone(&w.s.trees.link_bvh);
        assert!(Arc::strong_count(&published) >= 3);
        w.step(1. / 60.).unwrap();
        w.restore_snapshot(&snap).unwrap();
        assert!(Arc::ptr_eq(&published, &w.s.trees.link_bvh));
        assert!(
            !w.s.trees
                .link_buffers
                .iter()
                .any(|b| Arc::ptr_eq(b, &w.s.trees.link_bvh))
        );
        assert_eq!(before, w.state_digest(DigestMode::ExactInternal).unwrap());
        let mut hits = 0;
        w.s.trees.link_bvh.query_aabb_with(
            Aabb3::new(-Vec3::ONE, Vec3::ONE),
            CollisionFilter::ALL,
            SimdMode::Scalar4,
            |_| hits += 1,
        );
        assert_eq!(hits, 1);
    }
    drop(snap);
    assert_eq!(Arc::strong_count(&w.s.trees.link_bvh), 1);
}

#[test]
fn quarantined_tree_rejects_read_only_dynamics() {
    let mut w = World3d::new();
    let tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let id = w.create_articulation(tree).unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    w.s.trees.entries[0].quarantined = true;
    assert_eq!(
        w.articulation_dof_count(id),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w.articulation_link_dof_range(link),
        Err(PhysicsError::InvalidParameter)
    );
    assert!(
        w.articulation_generalized_gravity_force(id, Vec3::Y, &mut [])
            .is_err()
    );
    assert!(
        w.articulation_coriolis_and_centrifugal_force(id, &mut [])
            .is_err()
    );
    assert!(
        w.articulation_solve_ik(
            id,
            IkTarget3d::position(0, Vec3::ZERO, Vec3::ZERO),
            IkSettings3d::default(),
            &mut ArticulationPredictScratch::default(),
            &mut [Transform3::IDENTITY]
        )
        .is_err()
    );
}
