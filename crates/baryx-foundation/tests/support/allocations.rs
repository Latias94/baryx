//! Isolated allocation check, linked by check_allocations.py.
#![forbid(unsafe_code)]
mod churn;

#[global_allocator]
static COUNTER: baryx_core::disjoint::CountingSystem = baryx_core::disjoint::CountingSystem::new();

fn main() {
    churn::churn(|run| {
        let before = COUNTER.counts();
        run();
        assert_eq!(COUNTER.counts(), before);
    });
    println!("2D and 3D reserved churn passed with zero allocations and reallocations");
}
