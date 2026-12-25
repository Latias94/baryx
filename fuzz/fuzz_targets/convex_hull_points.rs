#![forbid(unsafe_code)]
#![cfg_attr(fuzzing, no_main)]

#[cfg(fuzzing)]
libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    baryx_fuzz::fuzz_convex_hull_points(data);
});

#[cfg(not(fuzzing))]
fn main() {
    baryx_fuzz::run_seed_harness_convex_hull();
}
