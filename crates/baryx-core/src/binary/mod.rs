//! Shared world-state binary records.
mod config;
mod rollback;
mod shape_order;
pub use config::{
    SOLVER_CONFIG_WIRE_SIZE, decode_solver_config, encode_solver_config, encode_world_solver_config,
};
pub use rollback::validate_rollback_binary_limits;
pub use shape_order::{
    ShapeOrderCache, compute_dense_shape_order_ranks, decode_shape_order_suffix, encode_shape_order,
};
