#![forbid(unsafe_code)]
#![cfg_attr(fuzzing, no_main)]

#[cfg(fuzzing)]
libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    baryx_fuzz::fuzz_voxel_grid_ops(data);
});

#[cfg(not(fuzzing))]
fn main() {
    baryx_fuzz::run_seed_harness_voxel_grid_ops();
}
