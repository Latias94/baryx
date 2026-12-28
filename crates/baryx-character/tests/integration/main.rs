//! Character controller integration and regression tests.

#![forbid(unsafe_code)]

#[cfg(any(feature = "2d", feature = "3d"))]
mod anti_goodhart_invariants;
#[cfg(feature = "3d")]
mod articulation_and_materials;
mod character_2d_symmetry_regressions;
mod character_parity;
#[cfg(feature = "3d")]
mod contact_carrier_and_anim_regressions;
mod gameplay;
#[cfg(feature = "2d")]
mod proxy_sync_and_command_regressions_2d;
