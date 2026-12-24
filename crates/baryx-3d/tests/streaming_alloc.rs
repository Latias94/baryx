//! Isolated process so unrelated tests cannot increment the global counter.
#![cfg(feature = "std")]
#![forbid(unsafe_code)]
use baryx_3d::core::disjoint::CountingSystem;
use baryx_3d::*;
#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();
struct Material;
impl PhysicsHooks3d for Material {
    fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
        c.friction = 0.4;
    }
}
#[derive(Clone)]
struct Row([BodyId; 1]);
impl UserConstraint for Row {
    fn bodies(&self) -> &[BodyId] {
        &self.0
    }
}
impl UserConstraint3d for Row {
    fn jacobian(&self, _: usize, _: BodyId) -> (Vec3, Vec3) {
        (Vec3::X, Vec3::ZERO)
    }
    fn encode_deterministic(
        &self,
        h: &mut foundation::hash::CanonicalHasher,
    ) -> Result<(), PhysicsError> {
        h.push_u64(self.0[0].raw());
        Ok(())
    }
}
#[test]
fn warmed_streamed_queries_and_replay_do_not_allocate() {
    let mut w = World3d::new();
    w.reserve_rollback_capacity(8, 8, 16, 8).unwrap();
    let grid = HeightField3d::try_new(3, 3, Vec3::splat(2.), vec![0.; 9], None, None).unwrap();
    w.queue_static_chunk_mount(
        0,
        7,
        1,
        prepare_static_chunk_heightfield(grid, DVec3::ZERO).unwrap(),
    )
    .unwrap();
    w.commit_static_chunks().unwrap();
    let sphere = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
    let p = Vec3::new(0.75, 0.5, 0.5);
    let id = w.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
    w.attach_shape(id, ShapeDesc3d::new(sphere.clone()))
        .unwrap();
    w.register_user_constraint(Row([id])).unwrap();
    #[cfg(feature = "articulation")]
    {
        let tree = ArticulationTree::new(
            Base::Floating(LinkBody {
                mass: 1.,
                com: Vec3::ZERO,
                inertia: Vec3::splat(0.2),
            }),
            Transform3 {
                p: p + Vec3::X * 2.,
                q: Quat::IDENTITY,
            },
        )
        .unwrap();
        let id = w.create_articulation(tree).unwrap();
        w.attach_articulation_shape(
            w.articulation_link(id, 0).unwrap(),
            ShapeDesc3d::new(sphere.clone()),
        )
        .unwrap();
    }
    let mut slots = RollbackRing::<World3dSnapshot>::try_with_capacity(4).unwrap();
    let mut scratch = ContactCollector3d::default();
    let mut hits = Vec::new();
    let filter = QueryFilter3d {
        body_types: 1,
        ..QueryFilter3d::ALL
    };
    let mut advance = || {
        w.queue_static_chunk_unmount(w.step_index(), 99, 1).unwrap();
        w.step_with_hooks(1. / 60., &Material).unwrap();
        let tick = w.step_index();
        w.capture_snapshot(slots.capture_slot_for_step(tick));
        w.restore_snapshot(slots.find_step(tick).unwrap()).unwrap();
        let view = w.sync_queries().unwrap();
        let t = BodyPose3d::new(p + Vec3::Y, Quat::IDENTITY);
        assert!(
            view.cast_shape(&sphere, t, -Vec3::Y * 2., filter)
                .unwrap()
                .is_some()
        );
        assert!(
            view.cast_ray(
                Ray3d {
                    origin: t.p,
                    dir: -Vec3::Y,
                    max_t: 3.
                },
                filter
            )
            .unwrap()
            .is_some()
        );
        view.collide_shape_with_collector(
            &sphere,
            BodyPose3d::new(p, t.q),
            0.02,
            filter,
            &mut scratch,
            &mut hits,
        )
        .unwrap();
        assert!(!hits.is_empty());
    };
    for _ in 0..32 {
        advance();
    }
    let before = COUNTER.counts();
    for _ in 0..128 {
        advance();
    }
    assert_eq!(COUNTER.counts(), before);
}
