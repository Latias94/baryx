//! One test process owns the global counters, including under cargo test.
#![cfg(feature = "std")]
#![forbid(unsafe_code)]
use baryx_3d::core::disjoint::CountingSystem;
use baryx_3d::*;

#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();

#[test]
fn dense_sweeps_and_one_page_transactions_reuse_storage() {
    dense_sweeps();
    one_page_transactions();
}

fn sphere() -> Shape3d {
    Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())
}
fn dense_sweeps() {
    let mut world = World3d::new();
    let shape = sphere();
    for _ in 0..32 {
        let body = world
            .create_body(BodyDesc3d::static_at(Vec3::ZERO))
            .unwrap();
        world
            .attach_shape(body, ShapeDesc3d::new(shape.clone()))
            .unwrap();
    }
    let view = world.sync_queries().unwrap();
    let mut scratch = ShapeCastScratch3d::default();
    let start = BodyPose3d::new(Vec3::Y * 2., Quat::IDENTITY);
    let d = -Vec3::Y * 3.;
    let f = QueryFilter3d::ALL;
    let best = view.cast_shape(&shape, start, d, f).unwrap().unwrap();
    let rotating = view
        .cast_shape_nonlinear_with_collector(&shape, start, d, Vec3::Y, f, |h| h.body != best.body)
        .unwrap()
        .unwrap();
    let mut sweep = || {
        let mut hits = 0;
        let hit = view
            .cast_shape_with_scratch(&shape, start, d, f, &mut scratch, |_| {
                hits += 1;
                true
            })
            .unwrap();
        assert_eq!(hits, 32);
        assert_eq!(hit, Some(best));
        assert_eq!(
            view.cast_shape_nonlinear_with_scratch(
                &shape,
                start,
                d,
                Vec3::Y,
                f,
                &mut scratch,
                |h| h.body != best.body
            )
            .unwrap(),
            Some(rotating)
        );
        assert_eq!(
            view.cast_shape_with_scratch(&shape, start, -d, f, &mut scratch, |_| true)
                .unwrap(),
            None
        );
    };
    sweep();
    let before = COUNTER.counts();
    for _ in 0..100 {
        sweep();
    }
    assert_eq!(COUNTER.counts(), before);
}

struct RejectRestore;
impl WorldExtension for RejectRestore {
    fn extension_id(&self) -> u32 {
        42
    }
    fn capture_tier1(&self, _: &mut Vec<u8>) {
        panic!("unexpected extension capture")
    }
    fn restore_tier1(&mut self, _: &[u8]) -> Result<(), PhysicsError> {
        Err(PhysicsError::InvalidParameter)
    }
    fn encode_deterministic(&self, _: &mut foundation::hash::CanonicalHasher) {}
}
fn one_page_transactions() {
    let mut world = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_determinism_log: true,
            ..Default::default()
        },
    )
    .unwrap();
    world.reserve_rollback_capacity(8, 8, 8, 1).unwrap();
    let ground = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    let body = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 0.99))
        .unwrap();
    for id in [ground, body] {
        world.attach_shape(id, ShapeDesc3d::new(sphere())).unwrap();
    }
    world.step(1. / 60.).unwrap();
    let events = world.events().contacts.clone();
    let log = world.last_determinism_log().entries().to_vec();
    assert!(!events.is_empty() && !log.is_empty());
    let epoch = world.query_view().unwrap().epoch;
    #[cfg(feature = "articulation")]
    {
        let tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
        world.create_articulation(tree).unwrap();
    }
    // Only public core transactions exclude extensions. The limited step above is journaled.
    world.register_extension(Box::new(RejectRestore)).unwrap();
    let mut scratch = World3dCoreCheckpoint::default();
    let mut nested = World3dCoreCheckpoint::default();
    let mut before_restore = None;
    // Restoring the old budget must restore its actual page pool too.
    assert_eq!(
        world.try_core_transaction(&mut scratch, |w| {
            w.try_core_transaction(&mut nested, |w| w.reserve_rollback_capacity(8, 8, 8, 0))?;
            before_restore = Some(COUNTER.counts());
            Err::<(), _>(PhysicsError::InvalidParameter)
        }),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(Some(COUNTER.counts()), before_restore);
    let mut cycle = |i: u8| {
        let locks = LockedAxes3d(1 + (i % 2));
        let value = world
            .try_core_transaction(&mut scratch, |w| {
                w.set_body_locked_axes(body, locks)?;
                Ok(i)
            })
            .unwrap();
        assert_eq!(value, i);
        let result = world.try_core_transaction(&mut scratch, |w| {
            assert_eq!(w.events().contacts, events);
            assert_eq!(w.last_determinism_log().entries(), log);
            w.set_body_locked_axes(body, LockedAxes3d(4))?;
            w.set_body_transform(body, Vec3::X, Quat::IDENTITY)?;
            w.sync_queries()?;
            Err::<(), _>(PhysicsError::NonFinite)
        });
        assert_eq!(result, Err(PhysicsError::NonFinite));
        assert_eq!(world.body_locked_axes(body), Some(locks));
        assert_eq!(world.query_view().unwrap().epoch, epoch);
        assert_eq!(world.events().contacts, events);
        assert_eq!(world.last_determinism_log().entries(), log);
    };
    for i in 0..6 {
        cycle(i);
    }
    let before = COUNTER.counts();
    for i in 0..100 {
        cycle(i);
    }
    assert_eq!(COUNTER.counts(), before);
}
