use super::*;
use foundation::hash::CanonicalHasher;
use std::sync::{Arc, Mutex};
#[derive(Clone, Copy, PartialEq, Eq)]
enum Action {
    Rebind,
    Poison,
    Overflow,
    Push,
    Observe,
    Sequential,
    NoWarm,
    Ground,
}
#[derive(Clone)]
struct Block {
    ids: Vec<BodyId>,
    action: Action,
    order: u32,
    owner: Option<SolverOwner>,
    trace: Arc<Mutex<Vec<(u32, f32)>>>,
}
impl Block {
    fn new(ids: &[BodyId], action: Action) -> Self {
        Self {
            ids: ids.to_vec(),
            action,
            order: 0,
            owner: None,
            trace: Arc::default(),
        }
    }
}
impl UserConstraint for Block {
    fn bodies(&self) -> &[BodyId] {
        &self.ids
    }
    fn collect_dependencies(&self, owners: &mut Vec<SolverOwner>) {
        owners.extend(self.owner);
    }
    fn prepare_step(&mut self, c: &mut ConstraintStageContext<'_>) {
        if self.action == Action::Rebind {
            *c = ConstraintStageContext::new(0, 0, 1, 0., 0, false, &mut []);
        }
    }
    fn prepare_substep(&mut self, c: &mut ConstraintStageContext<'_>) {
        match self.action {
            Action::Rebind => {
                c.rows_mut()[0].bias = 2.;
                *c = ConstraintStageContext::new(
                    0,
                    0,
                    1,
                    0.,
                    0,
                    false,
                    Box::leak(Box::new([ConstraintRow::default(); 7])),
                );
            }
            Action::NoWarm => c.rows_mut()[0].impulse = 3.,
            _ => {}
        }
    }
    fn warm_start(&mut self, c: &mut ConstraintStageContext<'_>) {
        match self.action {
            Action::NoWarm => panic!("warm start disabled"),
            Action::Rebind => {
                assert_eq!(c.rows()[0].bias, 2.);
                *c = ConstraintStageContext::new(0, 0, 1, 0., 0, false, &mut []);
            }
            _ => {}
        }
    }
    fn solve_rows(&mut self, c: &mut ConstraintStageContext<'_>) {
        if c.use_bias {
            self.trace.lock().unwrap().push((c.block_order, c.h));
        }
        match self.action {
            Action::Rebind => {
                assert_eq!(c.rows().len(), 1);
                c.rows_mut()[0].impulse = 1.;
                *c = ConstraintStageContext::new(
                    0,
                    0,
                    1,
                    0.,
                    0,
                    false,
                    Box::leak(Box::new([ConstraintRow::default(); 7])),
                );
            }
            Action::Poison => c.rows_mut()[0].bias = f32::NAN,
            Action::Overflow => c.rows_mut()[0].impulse = f32::MAX,
            Action::Push => c.rows_mut()[0].impulse = 1.,
            Action::Ground if !c.use_bias => c.rows_mut()[0].impulse += 1.,
            Action::NoWarm => assert_eq!(c.rows()[0].impulse, 0.),
            _ => {}
        }
    }
}
impl UserConstraint3d for Block {
    fn block_order(&self) -> u32 {
        self.order
    }
    fn row_count(&self) -> usize {
        if self.action == Action::Sequential {
            2
        } else {
            1
        }
    }
    fn sequential_rows(&self) -> bool {
        self.action == Action::Sequential
    }
    fn solve_row(&mut self, i: usize, v: f32, c: &mut ConstraintStageContext<'_>) {
        if c.use_bias {
            self.trace.lock().unwrap().push((i as u32, v));
            if i == 0 {
                c.rows_mut()[i].impulse = 1.;
            }
        }
    }
    fn jacobian(&self, _: usize, b: BodyId) -> (Vec3, Vec3) {
        match self.action {
            Action::Sequential => (Vec3::ZERO, Vec3::X),
            Action::Ground => (
                if b == self.ids[0] {
                    -Vec3::Y
                } else {
                    Vec3::ZERO
                },
                Vec3::ZERO,
            ),
            Action::Overflow if b == *self.ids.last().unwrap() => (Vec3::X * 2., Vec3::ZERO),
            _ => (Vec3::X, Vec3::ZERO),
        }
    }
    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u32(self.action as u32);
        Ok(())
    }
}
fn scene() -> (World3d, BodyId, BodyId) {
    let mut w = world(Vec3::ZERO);
    let a = add(&mut w, BodyDesc3d::dynamic_at(Vec3::ZERO), unit()).0;
    let b = add(&mut w, BodyDesc3d::dynamic_at(Vec3::X * 5.), unit()).0;
    (w, a, b)
}
#[test]
fn rebound_rows_never_replace_host_storage() {
    let (mut w, a, _) = scene();
    w.register_user_constraint(Block::new(&[a], Action::Rebind))
        .unwrap();
    tick(&mut w, 1);
    assert!(w.body_velocity(a).unwrap().0.x > 0.);
    digest(&w);
}
#[test]
fn removing_static_endpoint_splits_before_replay() {
    let mut w = world(-Vec3::Y);
    let mut desc = BodyDesc3d::dynamic_at(Vec3::ZERO);
    desc.extra_substeps = 5;
    let a = add(&mut w, desc, unit()).0;
    let b = add(&mut w, BodyDesc3d::dynamic_at(Vec3::X * 5.), unit()).0;
    let s = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    w.register_user_constraint(Block::new(&[a, b, s], Action::Observe))
        .unwrap();
    tick(&mut w, 1);
    w.destroy_body(s).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    tick(&mut w, 3);
    let h = digest(&w);
    w.restore_snapshot(&snap).unwrap();
    tick(&mut w, 3);
    assert_eq!(h, digest(&w));
}
#[test]
fn static_middle_preserves_dynamic_budget() {
    let mut w = world(-Vec3::Y);
    let mut desc = BodyDesc3d::dynamic_at(Vec3::ZERO);
    desc.extra_substeps = 5;
    desc.extra_solver_iterations = 2;
    let a = add(&mut w, desc, unit()).0;
    let b = add(&mut w, BodyDesc3d::dynamic_at(Vec3::X * 5.), unit()).0;
    let s = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let probe = Block::new(&[b], Action::Observe);
    w.register_user_constraint(Block::new(&[a, s, b], Action::Observe))
        .unwrap();
    w.register_user_constraint(probe.clone()).unwrap();
    tick(&mut w, 1);
    assert_eq!(pos(&w, a).y, pos(&w, b).y);
    assert_eq!(
        probe.trace.lock().unwrap().len(),
        (w.config().substeps + 5) as usize * 3
    );
}
#[test]
fn nonfinite_bias_never_enters_snapshot() {
    let (mut w, a, _) = scene();
    w.register_user_constraint(Block::new(&[a], Action::Poison))
        .unwrap();
    let h = digest(&w);
    assert_eq!(w.step(DT), Err(PhysicsError::NonFinite));
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(digest(&w), h);
}
#[test]
fn scatter_overflow_keeps_all_velocities() {
    let (mut w, a, b) = scene();
    w.register_user_constraint(Block::new(&[a, b], Action::Overflow))
        .unwrap();
    assert_eq!(w.step(DT), Err(PhysicsError::NonFinite));
    for id in [a, b] {
        assert_eq!(w.body_velocity(id), Some((Vec3::ZERO, Vec3::ZERO)));
    }
}
#[test]
fn quarantined_endpoint_cannot_push_partner() {
    let mut w = world(Vec3::ZERO);
    let a = add(&mut w, BodyDesc3d::default(), ball()).0;
    let b = add(&mut w, BodyDesc3d::dynamic_at(Vec3::X * 5.), unit()).0;
    w.apply_force(a, Vec3::X * f32::MAX).unwrap();
    w.register_user_constraint(Block::new(&[a, b], Action::Push))
        .unwrap();
    tick(&mut w, 1);
    assert!(!w.events().quarantined.is_empty());
    assert_eq!(w.body_velocity(b).unwrap().0, Vec3::ZERO);
}
#[test]
fn disabled_warm_start_skips_callback_and_scatter() {
    let (mut w, a, _) = scene();
    let mut c = *w.config();
    c.enable_warm_starting = false;
    w.set_config(c).unwrap();
    w.register_user_constraint(Block::new(&[a], Action::NoWarm))
        .unwrap();
    tick(&mut w, 1);
    assert_eq!(w.body_velocity(a).unwrap().0, Vec3::ZERO);
}
#[test]
fn raw_extra_owners_require_live_participants() {
    let (mut w, a, b) = scene();
    w.destroy_body(b).unwrap();
    let _replacement = w.create_body(BodyDesc3d::default()).unwrap();
    for owner in [SolverOwner::Rigid(b.index), SolverOwner::Articulation(0)] {
        let mut x = Block::new(&[a], Action::Observe);
        x.owner = Some(owner);
        assert!(w.register_user_constraint(x).is_err());
    }
}
#[test]
fn disabled_owner_skips_before_dependency_resolution() {
    let (mut w, a, b) = scene();
    let mut x = Block::new(&[a, b], Action::Push);
    x.owner = Some(SolverOwner::Rigid(b.index));
    w.register_user_constraint(x).unwrap();
    w.set_body_enabled(b, false).unwrap();
    tick(&mut w, 1);
    assert_eq!(w.body_velocity(a).unwrap().0, Vec3::ZERO);
}
#[test]
fn declared_block_order_survives_removal_and_restore() {
    let (mut w, a, b) = scene();
    let mut x = Block::new(&[a, b], Action::Observe);
    let tmp = w.register_user_constraint(x.clone()).unwrap();
    for order in [8, 2, 5] {
        x.order = order;
        w.register_user_constraint(x.clone()).unwrap();
    }
    w.remove_user_constraint(tmp).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    w.restore_snapshot(&snap).unwrap();
    tick(&mut w, 1);
    for pass in x.trace.lock().unwrap().chunks(3) {
        assert_eq!(pass.iter().map(|v| v.0).collect::<Vec<_>>(), [2, 5, 8]);
    }
}
#[test]
fn dynamic_custom_relax_precedes_floor() {
    let (mut w, a, b) = scene();
    w.set_body_transform(a, Vec3::Y * 0.5, Quat::IDENTITY)
        .unwrap();
    floor(&mut w);
    w.register_user_constraint(Block::new(&[a, b], Action::Ground))
        .unwrap();
    tick(&mut w, 1);
    assert!(w.body_velocity(a).unwrap().0.y > -0.5);
}
#[test]
fn sequential_rows_read_live_anisotropic_response() {
    let mut w = world(Vec3::ZERO);
    let mut d = BodyDesc3d::default();
    d.angular_velocity = Vec3::Z * 30.;
    let a = add(&mut w, d, cube(Vec3::new(1., 0.5, 0.25))).0;
    let block = Block::new(&[a], Action::Sequential);
    w.register_user_constraint(block.clone()).unwrap();
    tick(&mut w, 1);
    let trace = block.trace.lock().unwrap();
    assert!(trace[1].1 > trace[0].1);
    assert_ne!(trace[1].1 - trace[0].1, trace[3].1 - trace[2].1);
}
#[test]
fn registration_preflights_all_sleeping_pages() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let a = add(&mut w, BodyDesc3d::default(), unit()).0;
    for _ in 0..255 {
        w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    }
    let b = add(&mut w, BodyDesc3d::dynamic_at(Vec3::X * 5.), unit()).0;
    tick(&mut w, 90);
    w.reserve_rollback_capacity(257, 2, 4, 1).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let h = digest(&w);
    assert_eq!(
        w.register_user_constraint(Block::new(&[a, b], Action::Observe)),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(h, digest(&w));
    for id in [a, b] {
        assert_eq!(w.is_body_awake(id), Some(false));
    }
}

#[test]
fn disabling_static_participant_retires_dynamic_edges() {
    let mut w = world(-Vec3::Y);
    let mut d = BodyDesc3d::default();
    d.extra_substeps = 5;
    let a = add(&mut w, d, unit()).0;
    let b = add(&mut w, BodyDesc3d::dynamic_at(Vec3::X * 5.), unit()).0;
    let anchor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    w.register_user_constraint(Block::new(&[a, anchor, b], Action::Observe))
        .unwrap();
    tick(&mut w, 1);
    w.set_body_enabled(anchor, false).unwrap();
    let mut snapshot = World3dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    tick(&mut w, 2);
    let expected = digest(&w);
    w.restore_snapshot(&snapshot).unwrap();
    tick(&mut w, 2);
    assert_eq!(expected, digest(&w));
}

#[test]
fn sparse_constraint_lookup_checks_binding_type_and_transaction_owner() {
    let (mut w, a, _) = scene();
    let ids: Vec<_> = (0..64)
        .map(|_| {
            w.register_user_constraint(Block::new(&[a], Action::Observe))
                .unwrap()
        })
        .collect();
    for &id in ids.iter().step_by(2) {
        w.remove_user_constraint(id).unwrap();
    }
    let mut bytes = Vec::new();
    World3d::new().encode_binary_state(&mut bytes).unwrap();
    let err = w.try_sync_transaction(|world| {
        world.decode_binary_state(&bytes)?;
        Err::<(), _>(PhysicsError::InvalidParameter)
    });
    assert_eq!(
        err,
        Err(baryx_3d::TransactionError::Operation(
            PhysicsError::InvalidParameter
        ))
    );
    for (i, id) in ids.into_iter().enumerate() {
        assert_eq!(w.constraint_handle(id.raw()), (i % 2 == 1).then_some(id));
        let raw = UserConstraintId::from_raw(id.raw());
        assert!(w.user_constraint::<Block>(raw).is_none());
        assert!(w.user_constraint_mut::<Block>(raw).is_none());
        assert!(w.remove_user_constraint(raw).is_err());
        assert!(w.user_constraint_mut::<u32>(id).is_none());
        if i % 2 == 1 {
            w.user_constraint_mut::<Block>(id).unwrap().order = i as u32;
            assert_eq!(w.user_constraint::<Block>(id).unwrap().order, i as u32);
        }
    }
    w.step(DT).unwrap();
}

#[test]
fn opaque_constraint_digest_difference_is_not_reported_as_identical() {
    let build = |action| {
        let (mut w, a, _) = scene();
        w.register_user_constraint(Block::new(&[a], action))
            .unwrap();
        w
    };
    let a = build(Action::Observe);
    let b = build(Action::Push);
    assert_ne!(digest(&a), digest(&b));
    assert!(diff_world_state_3d(&a, &b).is_some());
}
