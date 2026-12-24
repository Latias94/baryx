//! Shared world-state binary records.
mod config;
mod extension;
pub use config::{decode_solver_config, encode_solver_config};
pub use extension::{ExtensionRecord, decode_extensions, encode_extensions};
