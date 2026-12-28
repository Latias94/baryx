//! Isolate the process-wide allocation counter from other tests.
#![cfg(feature = "std")]
#![forbid(unsafe_code)]

use baryx_core::{disjoint::CountingSystem, island::PersistentIslandGraph};

#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();

#[test]
fn warmed_island_rollback_split_and_slot_reuse_allocate_nothing() {
    let mut graph = PersistentIslandGraph::new();
    for body in 0..128 {
        assert_eq!(graph.try_add_body(body, true), Ok(body));
        assert_eq!(graph.link_bodies(0, body), Some(0));
    }
    assert!(graph.remove_body(0));
    let mut snapshot = PersistentIslandGraph::new();
    graph.copy_into(&mut snapshot);
    let mut replay = || {
        snapshot.copy_into(&mut graph);
        assert_eq!(
            graph.split_one_island((1..127).map(|b| (b, b + 1))),
            Some(0)
        );
        assert_eq!(graph.try_add_body(0, false), Ok(0));
        assert_eq!(graph.link_bodies(127, 0), Some(0));
        assert!(graph.remove_body(0));
        graph.copy_into(&mut snapshot);
    };
    replay();
    let before = COUNTER.counts();
    for _ in 0..64 {
        replay();
    }
    assert_eq!(COUNTER.counts(), before);
}
