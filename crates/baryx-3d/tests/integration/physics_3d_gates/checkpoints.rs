use super::*;
use foundation::hash::CanonicalHasher;
use std::sync::{
    Arc,
    atomic::{AtomicU32, Ordering},
};

#[test]
fn failed_noop_transaction_preserves_pair_budget_validation() {
    let mut w = world(Vec3::ZERO);
    add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), unit());
    add(&mut w, BodyDesc3d::dynamic_at(Vec3::X * 0.99), unit());
    tick(&mut w, 1);
    let before = w.reserve_rollback_capacity(2, 2, 0, 1);
    assert_eq!(before, Err(PhysicsError::InvalidParameter));

    let mut checkpoint = World3dCoreCheckpoint::default();
    assert_eq!(
        w.try_core_transaction(&mut checkpoint, |_| Err::<(), _>(PhysicsError::NonFinite)),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(w.reserve_rollback_capacity(2, 2, 0, 1), before);
}

struct Counter(Arc<AtomicU32>);
impl RollbackParticipant<Vec3> for Counter {
    fn shift_origin(&mut self, _: Vec3) -> Result<(), PhysicsError> {
        Ok(())
    }
    fn validate_state(&self, b: &[u8]) -> Result<(), PhysicsError> {
        if b.len() == 4 {
            Ok(())
        } else {
            Err(PhysicsError::InvalidHandle)
        }
    }
    fn capture_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.0.load(Ordering::Relaxed).to_le_bytes());
    }
    fn restore_state(&mut self, bytes: &[u8]) -> Result<(), PhysicsError> {
        self.0.store(
            u32::from_le_bytes(bytes.try_into().map_err(|_| PhysicsError::InvalidHandle)?),
            Ordering::Relaxed,
        );
        Ok(())
    }
    fn encode_deterministic(&self, h: &mut CanonicalHasher) {
        h.push_u32(self.0.load(Ordering::Relaxed));
    }
}
#[test]
fn pending_generation_and_participant_restore() {
    let mut w = World3d::new();
    let n = Arc::new(AtomicU32::new(8));
    let mut participant = Counter(n.clone());
    let mut host = Vec::new();
    participant.capture_state(&mut host);
    floor(&mut w);
    let (b, old) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 0.5), unit());
    tick(&mut w, 1);
    w.detach_shape(old).unwrap();
    let new = w.attach_shape(b, unit()).unwrap();
    assert_ne!(old, new);
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let before = digest(&w);
    n.store(11, Ordering::Relaxed);
    assert_eq!(digest(&w), before);
    let mut changed = Vec::new();
    participant.capture_state(&mut changed);
    assert_ne!(host, changed);
    participant.validate_state(&host).unwrap();
    tick(&mut w, 1);
    w.restore_snapshot(&snap).unwrap();
    participant.restore_state(&host).unwrap();
    assert_eq!(n.load(Ordering::Relaxed), 8);
    assert_eq!(digest(&w), before);
    tick(&mut w, 1);
    let events = &w.events().contacts;
    assert!(
        events
            .iter()
            .any(|e| e.shape_b == old && e.kind == ContactEventKind::End)
    );
    assert!(
        events
            .iter()
            .any(|e| e.shape_b == new && e.kind == ContactEventKind::Begin)
    );
}

#[test]
fn replacing_touching_bodies_preserves_pending_ends_across_restore() {
    let mut w = world(Vec3::ZERO);
    floor(&mut w);
    let mut sensor = cube(Vec3::new(20., 0.5, 1.));
    sensor.is_sensor = true;
    let (_, sensor) = add(&mut w, BodyDesc3d::static_at(Vec3::Y * 0.5), sensor);
    let starts = [0., 2., 4., 6.].map(|x| BodyDesc3d::dynamic_at(Vec3::new(x, 0.5, 0.)));
    let bodies = starts.map(|start| add(&mut w, start, ball()));
    tick(&mut w, 1);
    let mut replacements = Vec::new();
    for i in [2, 0, 3, 1] {
        let (body, shape) = bodies[i];
        w.destroy_body(body).unwrap();
        let (_, new) = add(&mut w, starts[i], ball());
        assert_eq!(new.index, shape.index);
        assert_ne!(new, shape);
        assert_eq!(w.manifold_count(sensor, shape), 0);
        replacements.push((shape, new));
    }
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let pending = digest(&w);
    tick(&mut w, 1);
    let first = w.events().clone();
    let after = digest(&w);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(digest(&w), pending);
    tick(&mut w, 1);
    assert_eq!(digest(&w), after);
    assert_eq!(w.events().contacts, first.contacts);
    assert_eq!(w.events().sensors, first.sensors);
    for (old, new) in replacements {
        assert!(
            first
                .contacts
                .iter()
                .any(|e| e.shape_b == old && e.kind == ContactEventKind::End)
        );
        assert!(
            first
                .contacts
                .iter()
                .any(|e| e.shape_b == new && e.kind == ContactEventKind::Begin)
        );
        assert!(
            first
                .sensors
                .iter()
                .any(|e| e.visitor_shape == old && !e.entered)
        );
        assert!(
            first
                .sensors
                .iter()
                .any(|e| e.visitor_shape == new && e.entered)
        );
    }
}
#[test]
fn equal_revision_static_branches() {
    let mut w = World3d::new();
    let mut base = World3dSnapshot::default();
    w.capture_snapshot(&mut base);
    let mut snapshots = [World3dSnapshot::default(), World3dSnapshot::default()];
    let ray = Ray3d {
        origin: Vec3::ZERO,
        dir: Vec3::X,
        max_t: 20.,
    };
    let mut hashes = Vec::new();
    for (i, snapshot) in snapshots.iter_mut().enumerate() {
        w.restore_snapshot(&base).unwrap();
        let id = w
            .mount_static_chunk(chunk(DVec3::new(4. + i as f64, 0., 0.), Vec3::splat(0.5)))
            .unwrap();
        w.sync_queries().unwrap();
        assert_eq!(w.static_revision(), 1);
        hashes.push(digest(&w));
        w.capture_snapshot(snapshot);
        let h = w.cast_ray(ray, QueryFilter3d::ALL).unwrap().unwrap();
        assert!(w.destroy_body(h.body_id).is_err());
        assert!(w.detach_shape(h.shape_id).is_err());
        w.unmount_static_chunk(id).unwrap();
        assert!(w.cast_ray(ray, QueryFilter3d::ALL).unwrap().is_none());
    }
    assert_ne!(hashes[0], hashes[1]);
    for i in [1, 0, 1, 0] {
        w.restore_snapshot(&snapshots[i]).unwrap();
        assert_eq!(digest(&w), hashes[i]);
        assert_eq!(
            w.cast_ray(ray, QueryFilter3d::ALL).unwrap().unwrap().t,
            3.5 + i as f64
        );
    }
}
#[test]
fn multiple_sleeping_components_restore() {
    let mut w = World3d::new();
    let mut bases = vec![];
    let mut ids = vec![];
    for i in 0..5 {
        let p = Vec3::X * (i as f32 * 4.);
        bases.push(add(&mut w, BodyDesc3d::static_at(p), unit()).0);
        for j in 1..=3 {
            ids.push(
                add(
                    &mut w,
                    BodyDesc3d::dynamic_at(p + Vec3::Y * (j as f32)),
                    unit(),
                )
                .0,
            );
        }
    }
    let mut snap = World3dSnapshot::default();
    tick(&mut w, 12);
    w.capture_snapshot(&mut snap);
    tick(&mut w, 80);
    assert_eq!(w.awake_dynamic_body_count(), 0);
    let expected = digest(&w);
    w.destroy_body(bases[1]).unwrap();
    assert_eq!(w.awake_dynamic_body_count(), 3);
    w.restore_snapshot(&snap).unwrap();
    tick(&mut w, 80);
    assert_eq!(digest(&w), expected);
    w.wake_body(ids[4]).unwrap();
    assert_eq!(w.awake_dynamic_body_count(), 3);
    tick(&mut w, 1);
    assert!(w.events().contacts.is_empty());
}
#[test]
fn cold_state_budget() {
    let cfg = SolverConfig {
        sleep_time_threshold: 0.01,
        ..Default::default()
    };
    let mut w = World3d::try_with_config(Vec3::ZERO, cfg).unwrap();
    for i in 0..4900 {
        let mut d = BodyDesc3d::dynamic_at(Vec3::X * (i as f32 * 2.));
        d.enable_sleep = i >= 490;
        add(&mut w, d, unit());
    }
    tick(&mut w, 2);
    assert_eq!(w.awake_dynamic_body_count(), 490);
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    assert!(snap.estimated_tier1_bytes() <= 750_000);
    let initial = snap.estimated_tier1_bytes();
    for i in 4900..9900 {
        add(
            &mut w,
            BodyDesc3d::dynamic_at(Vec3::X * (i as f32 * 2.)),
            unit(),
        );
    }
    tick(&mut w, 2);
    assert_eq!(w.awake_dynamic_body_count(), 490);
    w.capture_snapshot(&mut snap);
    assert_eq!(snap.estimated_tier1_bytes(), initial);
}
#[test]
fn capacity_failures_are_typed() {
    let mut w = World3d::new();
    assert!(w.reserve_rollback_capacity(usize::MAX, 0, 0, 0).is_err());
    w.reserve_rollback_capacity(2, 2, 0, 2).unwrap();
    floor(&mut w);
    let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 0.5), unit());
    assert_eq!(
        w.create_body(BodyDesc3d::default()),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(
        w.attach_shape(b, unit()),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(w.step(DT), Err(PhysicsError::CapacityExceeded));
    assert_eq!(w.step_index(), 0);
}

#[test]
fn second_participant_failure_restores_both() {
    struct Reject(u32, Arc<AtomicU32>);
    impl RollbackParticipant<Vec3> for Reject {
        fn shift_origin(&mut self, _: Vec3) -> Result<(), PhysicsError> {
            Ok(())
        }
        fn validate_state(&self, b: &[u8]) -> Result<(), PhysicsError> {
            if b.len() == 1 {
                Ok(())
            } else {
                Err(PhysicsError::InvalidParameter)
            }
        }
        fn capture_state(&self, out: &mut Vec<u8>) {
            out.push(self.1.load(Ordering::Relaxed) as u8);
        }
        fn restore_state(&mut self, data: &[u8]) -> Result<(), PhysicsError> {
            self.1.store(data[0] as u32, Ordering::Relaxed);
            if self.0 == 2 && data[0] == 1 {
                Err(PhysicsError::InvalidParameter)
            } else {
                Ok(())
            }
        }
        fn encode_deterministic(&self, h: &mut CanonicalHasher) {
            h.push_u32(self.1.load(Ordering::Relaxed));
        }
    }
    let mut w = World3d::new();
    let a = Arc::new(AtomicU32::new(1));
    let b = Arc::new(AtomicU32::new(1));
    let mut participants = [Reject(1, a.clone()), Reject(2, b.clone())];
    let saved = participants.each_ref().map(|p| {
        let mut b = Vec::new();
        p.capture_state(&mut b);
        b
    });
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    a.store(2, Ordering::Relaxed);
    b.store(3, Ordering::Relaxed);
    let before = digest(&w);
    let undo = participants.each_ref().map(|p| {
        let mut b = Vec::new();
        p.capture_state(&mut b);
        b
    });
    let result = participants
        .iter_mut()
        .zip(saved)
        .try_for_each(|(p, b)| p.restore_state(&b));
    assert_eq!(result, Err(PhysicsError::InvalidParameter));
    for (p, b) in participants.iter_mut().zip(undo).rev() {
        p.restore_state(&b).unwrap();
    }
    assert_eq!(
        (a.load(Ordering::Relaxed), b.load(Ordering::Relaxed)),
        (2, 3)
    );
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(before, digest(&w));
}
