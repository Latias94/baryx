//! Deterministic `#![no_std]` Live Inspector wire protocol (JSON v1, binary `BARYXLI1` v1) and `std`-gated zero-dependency
//! RFC 6455 WebSocket server.
//!
//! Matches the wire schema shared with the Baryx Website Replayer (`v: 1`), enabling live browser
//! visualization of desktop `World2d`, `World2dF64`, `World3d`, and `World3dF64` simulations
//! without adding external crates or blocking the physics thread.

use alloc::{string::String, vec::Vec};

#[cfg(any(feature = "2d", feature = "3d"))]
mod capture;
mod session;
mod wire;
#[cfg(feature = "std")]
mod ws;
#[cfg(any(feature = "2d", feature = "3d"))]
pub use capture::*;
pub use session::LiveInspectorSession;
pub use wire::*;
#[cfg(feature = "std")]
pub use ws::{LiveInspectorServer, compute_websocket_accept, encode_ws_frame};

/// Wire protocol schema version emitted in every [`LiveInspectorFrame`].
pub const LIVE_INSPECTOR_PROTOCOL_VERSION: u32 = 1;

/// Timing telemetry embedded inside a [`LiveInspectorFrame`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LiveInspectorProfile {
    /// Broadphase / tree maintenance time in microseconds.
    pub broadphase_us: u64,
    /// Narrowphase time in microseconds.
    pub narrowphase_us: u64,
    /// Solver time in microseconds.
    pub solver_us: u64,
    /// Total step time in microseconds.
    pub total_us: u64,
}

/// Entity and constraint counters embedded inside a [`LiveInspectorFrame`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LiveInspectorStats {
    /// Total live bodies.
    pub bodies: u32,
    /// Live awake dynamic bodies.
    pub awake: u32,
    /// Live sleeping dynamic bodies.
    pub sleeping: u32,
    /// Live contact points.
    pub contacts: u32,
    /// Live joints.
    pub joints: u32,
}

/// Renderable rigid-body snapshot emitted inside [`LiveInspectorFrame::bodies`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveInspectorBody {
    /// Stable 64-bit generational handle (`BodyId::raw()`).
    pub id: u64,
    /// Mobility class: `0 = Static`, `1 = Kinematic`, `2 = Dynamic`.
    pub kind: u8,
    /// Whether this body is currently awake.
    pub awake: bool,
    /// World (or origin-relative) position `[x, y, z]` in `m` (for 2D: `[x, y, 0.0]`).
    pub pos: [f32; 3],
    /// Unit orientation quaternion `[qx, qy, qz, qw]` (for 2D: `[0.0, 0.0, sin(a/2), cos(a/2)]`).
    pub rot: [f32; 4],
    /// Linear velocity `[vx, vy, vz]` in `m/s` (for 2D: `[vx, vy, 0.0]`).
    pub vel: [f32; 3],
    /// Local bounding half-extents `[hx, hy, hz]` in `m` (for 2D: `[hx, hy, 0.1]`).
    pub half_extents: [f32; 3],
    /// Body-local union shape AABB center `[cx, cy, cz]` in `m` relative to `pos` (for 2D: `[cx, cy, 0.0]`).
    pub local_center: [f32; 3],
    /// Body-local center of mass `[mx, my, mz]` in `m` relative to `pos` (for 2D: `[mx, my, 0.0]`).
    pub local_com: [f32; 3],
}

impl LiveInspectorBody {
    fn rotate_local(&self, local: [f32; 3]) -> [f32; 3] {
        use baryx_foundation::math::{Quat, Vec3};
        let q = Quat::from_xyzw(self.rot[0], self.rot[1], self.rot[2], self.rot[3])
            .normalize_or_identity_eps(1e-20);
        let rotated = q.rotate(Vec3::new(local[0], local[1], local[2]));
        [
            self.pos[0] + rotated.x,
            self.pos[1] + rotated.y,
            self.pos[2] + rotated.z,
        ]
    }

    /// World (or origin-relative) union shape AABB center derived from `pos`, `rot`, and `local_center`.
    pub fn center(&self) -> [f32; 3] {
        self.rotate_local(self.local_center)
    }

    /// World (or origin-relative) center of mass derived from `pos`, `rot`, and `local_com`.
    pub fn com(&self) -> [f32; 3] {
        self.rotate_local(self.local_com)
    }
}

/// A solved contact witness in the camera-relative frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveInspectorContact {
    /// Witness position in meters.
    pub point: [f32; 3],
    /// Unit normal in canonical shape order.
    pub normal: [f32; 3],
    /// Compressive impulse in newton seconds.
    pub normal_impulse: f32,
}

/// Camera-relative bounds of one mounted static chunk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveInspectorChunk {
    /// Lower corner in meters.
    pub min: [f32; 3],
    /// Upper corner in meters.
    pub max: [f32; 3],
}

/// Camera-relative debug overlay segment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveInspectorLine {
    /// Start point in meters.
    pub a: [f32; 3],
    /// End point in meters.
    pub b: [f32; 3],
    /// Packed RGBA color with alpha in the low byte.
    pub color: u32,
}

/// Baked collider geometry in shape-local coordinates. Large assets are summarized.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LiveInspectorGeometry {
    /// Sphere or 2D circle.
    Ball {
        /// Local center in meters.
        center: [f32; 3],
        /// Radius in meters.
        radius: f32,
    },
    /// Axis-aligned in local space.
    Box {
        /// Local half-extents in meters.
        half_extents: [f32; 3],
    },
    /// Swept ball, including tapered capsules.
    Capsule {
        /// First endpoint.
        a: [f32; 3],
        /// Second endpoint.
        b: [f32; 3],
        /// Radius at the first endpoint.
        radius_a: f32,
        /// Radius at the second endpoint.
        radius_b: f32,
    },
    /// Circular cylinder or frustum aligned with local Y.
    Cylinder {
        /// Half-height in meters.
        half_height: f32,
        /// Upper cap radius.
        top_radius: f32,
        /// Lower cap radius.
        bottom_radius: f32,
    },
    /// Tapered cylinder with rounded cap edges, aligned with local Y.
    RoundedTaperedCylinder {
        /// Half-height in meters.
        half_height: f32,
        /// Upper cap radius.
        top_radius: f32,
        /// Lower cap radius.
        bottom_radius: f32,
        /// Edge rounding in meters.
        convex_radius: f32,
    },
    /// Two-sided edge or one-sided chain segment.
    Segment {
        /// First endpoint.
        a: [f32; 3],
        /// Second endpoint.
        b: [f32; 3],
        /// Whether the edge belongs to a chain.
        chain: bool,
    },
    /// Convex polygon or hull.
    Convex {
        /// Vertex count.
        vertices: u32,
    },
    /// Static triangle surface.
    Mesh {
        /// Vertex count.
        vertices: u32,
        /// Triangle count.
        triangles: u32,
    },
    /// Terrain grid.
    HeightField {
        /// Sample rows.
        rows: u32,
        /// Sample columns.
        cols: u32,
    },
    /// Occupancy grid.
    Voxels {
        /// Cell counts along each axis.
        dims: [u32; 3],
        /// Cell dimensions in meters.
        voxel_size: [f32; 3],
    },
    /// Unbounded solid below a plane.
    HalfSpace {
        /// Outward unit normal.
        normal: [f32; 3],
        /// Signed plane distance in meters.
        offset: f32,
    },
    /// Non-colliding placeholder.
    Empty,
}

/// Collider identity and pose relative to its owning body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveInspectorShape {
    /// Raw shape handle.
    pub id: u64,
    /// Raw body handle.
    pub body_id: u64,
    /// Local translation in meters.
    pub pos: [f32; 3],
    /// Local orientation quaternion in xyzw order.
    pub rot: [f32; 4],
    /// Baked primitive or asset summary.
    pub geometry: LiveInspectorGeometry,
}

/// Host-defined metric. The host assigns stable IDs and units to counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveInspectorExtension {
    /// Host metric identifier.
    pub id: u32,
    /// Current counter value.
    pub value: u64,
}

/// Additional telemetry carried only by binary frames. Only the ten phase
/// durations of the 3D profile participate in wire serialization and equality.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LiveInspectorTelemetry {
    /// Awake island count.
    pub awake_islands: u32,
    /// Sleeping island count.
    pub sleeping_islands: u32,
    /// Optional 3D phase timings in nanoseconds.
    pub profile: Option<[u64; 10]>,
    /// Host metrics in host-supplied order.
    pub extensions: Vec<LiveInspectorExtension>,
}
impl LiveInspectorTelemetry {
    /// Nanoseconds in StepProfile3d phase order.
    pub fn phase_nanos(&self) -> Option<[u64; 10]> {
        self.profile
    }
}
/// Self-contained JSON-serializable Live Inspector frame (`v: 1`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LiveInspectorFrame {
    /// Wire schema version (always [`LIVE_INSPECTOR_PROTOCOL_VERSION`]).
    pub v: u32,
    /// World dimension (`2` or `3`).
    pub dim: u8,
    /// Monotonic simulation tick index.
    pub tick: u64,
    /// Canonical 256-bit `ExactInternal` BLAKE3 digest.
    pub digest: [u8; 32],
    /// Session or world label.
    pub label: String,
    /// Fixed timestep in seconds (`s`).
    pub fixed_dt: f32,
    /// Step timing breakdown in microseconds.
    pub profile: LiveInspectorProfile,
    /// Entity and constraint counters.
    pub stats: LiveInspectorStats,
    /// Sorted live bodies (ascending by `id`).
    pub bodies: Vec<LiveInspectorBody>,
    /// Absolute positions in body order for hybrid keyframes. Empty for single precision,
    /// legacy packets and deltas. Use these as the baseline for position deltas.
    pub world_positions: Vec<[f64; 3]>,
    /// Contact witnesses, omitted from JSON when empty.
    pub contacts: Vec<LiveInspectorContact>,
    /// Mounted static chunk bounds, omitted from JSON when empty.
    pub chunks: Vec<LiveInspectorChunk>,
    /// Host or fracture overlays, omitted from JSON when empty.
    pub lines: Vec<LiveInspectorLine>,
    /// Camera origin used to project absolute world positions.
    pub origin: [f64; 3],
    /// Whether the source world uses double-precision positions.
    pub is_f64: bool,
    /// Individual colliders, in shape slot order.
    pub shapes: Vec<LiveInspectorShape>,
    /// Binary-only counters and timings. Append host metrics after capture.
    pub telemetry: LiveInspectorTelemetry,
}
