//! Randomized deterministic 3D and 2D scene descriptors and generators for `--diff-oracle`.

use super::rng::SplitMix64;
use std::f32::consts::{PI, TAU};
use verim::math::{cos, max_f32, sin, sin_cos};

/// Fixed simulation step (`60 Hz`).
pub const DT: f32 = 1.0 / 60.0;

/// Default simulation horizon (3 seconds at `60 Hz`).
pub const DEFAULT_SIM_TICKS: u32 = 180;

/// Number of randomized spatial queries per seed.
pub const QUERIES_PER_SEED: usize = 100;

/// Differential test category.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Category {
    /// Multi-shape drop & bounce with randomized mass ratios, friction, restitution, and velocities.
    DropBounce,
    /// Inclined ramp static/sliding friction (and rolling circle in 2D).
    RampFriction,
    /// Multi-box stack / pyramid stability and sleep convergence.
    StackSleep,
    /// Randomized raycast + shape sweep spatial query parity.
    SpatialQueries,
}

impl Category {
    /// All four differential categories in canonical order.
    pub const ALL: [Self; 4] = [
        Self::DropBounce,
        Self::RampFriction,
        Self::StackSleep,
        Self::SpatialQueries,
    ];

    /// Short machine-readable name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DropBounce => "drop_bounce",
            Self::RampFriction => "ramp_friction",
            Self::StackSleep => "stack_sleep",
            Self::SpatialQueries => "spatial_queries",
        }
    }
}

/// 3D collider primitive specification.
#[derive(Clone, Debug)]
pub enum ShapeSpec3d {
    /// Axis-aligned local box with half-extents `[hx, hy, hz]`.
    Box { half: [f32; 3] },
    /// Sphere with radius `r`.
    Sphere { radius: f32 },
    /// Y-aligned capsule with segment half-height and radius.
    Capsule { half_height: f32, radius: f32 },
    /// Y-aligned cylinder with half-height and radius.
    Cylinder { half_height: f32, radius: f32 },
    /// Convex polyhedron specified by point cloud centered near origin.
    ConvexHull { vertices: Vec<[f32; 3]> },
    /// Static triangle mesh with CCW front-face winding.
    TriMesh {
        vertices: Vec<[f32; 3]>,
        indices: Vec<[u32; 3]>,
    },
}

impl ShapeSpec3d {
    /// Compute approximate or exact volume (`m^3`) used to match density to target mass.
    pub fn volume(&self) -> f32 {
        match self {
            Self::Box { half: [x, y, z] } => 8.0 * x * y * z,
            Self::Sphere { radius: r } => (4.0 / 3.0) * PI * r * r * r,
            Self::Capsule {
                half_height: hh,
                radius: r,
            } => PI * r * r * (2.0 * hh + (4.0 / 3.0) * r),
            Self::Cylinder {
                half_height: hh,
                radius: r,
            } => PI * r * r * (2.0 * hh),
            Self::ConvexHull { vertices } => {
                // Exact volume of cooked convex hull via baryx_geom3d unit density mass.
                let pts: Vec<baryx::d3::Vec3> = vertices
                    .iter()
                    .map(|&[x, y, z]| baryx::d3::Vec3::new(x, y, z))
                    .collect();
                let hull = baryx::d3::ConvexHull3d::try_from_points(&pts, 0.0).unwrap();
                max_f32(
                    baryx::d3::Shape3d::ConvexHull(hull.into())
                        .mass_properties(1.0)
                        .mass,
                    1e-4,
                )
            }
            Self::TriMesh { .. } => 1.0,
        }
    }

    /// Maximum local support distance along unit direction `dir` in local frame.
    pub fn support_extent(&self, dir: [f32; 3]) -> f32 {
        let [dx, dy, dz] = dir;
        match self {
            Self::Box { half: [hx, hy, hz] } => dx.abs() * hx + dy.abs() * hy + dz.abs() * hz,
            Self::Sphere { radius } => *radius,
            Self::Capsule {
                half_height,
                radius,
            } => dy.abs() * half_height + radius,
            Self::Cylinder {
                half_height,
                radius,
            } => dy.abs() * half_height + (dx * dx + dz * dz).sqrt() * radius,
            Self::ConvexHull { vertices } => vertices
                .iter()
                .map(|&[x, y, z]| x * dx + y * dy + z * dz)
                .fold(0.0f32, max_f32),
            Self::TriMesh { .. } => 0.0,
        }
    }

    /// Bounding radius around local origin.
    pub fn bounding_radius(&self) -> f32 {
        match self {
            Self::Box { half: [hx, hy, hz] } => (hx * hx + hy * hy + hz * hz).sqrt(),
            Self::Sphere { radius } => *radius,
            Self::Capsule {
                half_height,
                radius,
            } => half_height + radius,
            Self::Cylinder {
                half_height,
                radius,
            } => (half_height * half_height + radius * radius).sqrt(),
            Self::ConvexHull { vertices } => vertices
                .iter()
                .map(|&[x, y, z]| (x * x + y * y + z * z).sqrt())
                .fold(0.0f32, max_f32),
            Self::TriMesh { vertices, .. } => vertices
                .iter()
                .map(|&[x, y, z]| (x * x + y * y + z * z).sqrt())
                .fold(0.0f32, max_f32),
        }
    }
}

/// 3D rigid body descriptor.
#[derive(Clone, Debug)]
pub struct BodySpec3d {
    /// Stable user ID.
    pub id: u32,
    /// True for immovable static body; false for dynamic body.
    pub is_static: bool,
    /// Allow sleeping when world sleeping is enabled.
    pub allow_sleep: bool,
    /// Initial world position `[x, y, z]`.
    pub pos: [f32; 3],
    /// Initial unit quaternion `[x, y, z, w]`.
    pub rot: [f32; 4],
    /// Initial linear velocity `[vx, vy, vz]`.
    pub linvel: [f32; 3],
    /// Initial angular velocity `[wx, wy, wz]`.
    pub angvel: [f32; 3],
    /// Target mass in kg (dynamic bodies only).
    pub mass: f32,
    /// Surface friction coefficient.
    pub friction: f32,
    /// Surface restitution coefficient.
    pub restitution: f32,
    /// Attached primitive shape.
    pub shape: ShapeSpec3d,
}

/// 3D spatial query descriptor.
#[derive(Clone, Debug)]
pub enum QuerySpec3d {
    /// Linear raycast from `origin` along unit `dir` up to `max_t`.
    Raycast {
        origin: [f32; 3],
        dir: [f32; 3],
        max_t: f32,
    },
    /// Linear Y-aligned capsule sweep from `origin` along unit `dir` up to `max_t`.
    CapsuleSweep {
        origin: [f32; 3],
        dir: [f32; 3],
        max_t: f32,
        half_height: f32,
        radius: f32,
    },
}

/// Complete deterministic 3D differential test scene.
#[derive(Clone, Debug)]
pub struct Scene3d {
    /// Seed that produced this scene.
    pub seed: u64,
    /// Category of workload.
    pub category: Category,
    /// Gravity vector `[gx, gy, gz]`.
    pub gravity: [f32; 3],
    /// Enable sleeping in both engines.
    pub enable_sleeping: bool,
    /// Number of fixed `60 Hz` ticks to simulate (`0` for query-only scenes).
    pub ticks: u32,
    /// Optional inclined ramp angle in radians (for ramp diagnostics).
    pub ramp_angle_rad: Option<f32>,
    /// Optional shared ramp friction coefficient.
    pub ramp_friction: Option<f32>,
    /// Floor or ramp plane `(point, outward_unit_normal)` for analytical penetration checks.
    pub support_plane: Option<([f32; 3], [f32; 3])>,
    /// All static and dynamic bodies.
    pub bodies: Vec<BodySpec3d>,
    /// Spatial queries (non-empty for `SpatialQueries`).
    pub queries: Vec<QuerySpec3d>,
}

/// 2D collider primitive specification.
#[derive(Clone, Debug)]
pub enum ShapeSpec2d {
    /// Axis-aligned local box with half-extents `[hx, hy]`.
    Box { half: [f32; 2] },
    /// Circle with radius `r`.
    Circle { radius: f32 },
    /// Y-aligned capsule with segment half-height and radius.
    Capsule { half_height: f32, radius: f32 },
    /// CCW convex polygon (3..=8 vertices) centered near origin.
    ConvexPolygon { vertices: Vec<[f32; 2]> },
}

impl ShapeSpec2d {
    /// Exact 2D area (`m^2`) used to match density to target mass.
    pub fn area(&self) -> f32 {
        match self {
            Self::Box { half: [x, y] } => 4.0 * x * y,
            Self::Circle { radius: r } => PI * r * r,
            Self::Capsule {
                half_height: hh,
                radius: r,
            } => 4.0 * r * hh + PI * r * r,
            Self::ConvexPolygon { vertices } => {
                let mut sum = 0.0f32;
                let n = vertices.len();
                for i in 0..n {
                    let [x0, y0] = vertices[i];
                    let [x1, y1] = vertices[(i + 1) % n];
                    sum += x0 * y1 - x1 * y0;
                }
                max_f32(0.5 * sum.abs(), 1e-4)
            }
        }
    }

    /// Maximum local support distance along unit direction `dir` in local frame.
    pub fn support_extent(&self, dir: [f32; 2]) -> f32 {
        let [dx, dy] = dir;
        match self {
            Self::Box { half: [hx, hy] } => dx.abs() * hx + dy.abs() * hy,
            Self::Circle { radius } => *radius,
            Self::Capsule {
                half_height,
                radius,
            } => dy.abs() * half_height + radius,
            Self::ConvexPolygon { vertices } => vertices
                .iter()
                .map(|&[x, y]| x * dx + y * dy)
                .fold(0.0f32, max_f32),
        }
    }

    /// Bounding radius around local origin.
    pub fn bounding_radius(&self) -> f32 {
        match self {
            Self::Box { half: [hx, hy] } => (hx * hx + hy * hy).sqrt(),
            Self::Circle { radius } => *radius,
            Self::Capsule {
                half_height,
                radius,
            } => half_height + radius,
            Self::ConvexPolygon { vertices } => vertices
                .iter()
                .map(|&[x, y]| (x * x + y * y).sqrt())
                .fold(0.0f32, max_f32),
        }
    }
}

/// 2D rigid body descriptor.
#[derive(Clone, Debug)]
pub struct BodySpec2d {
    /// Stable user ID.
    pub id: u32,
    /// True for immovable static body; false for dynamic body.
    pub is_static: bool,
    /// Allow sleeping when world sleeping is enabled.
    pub allow_sleep: bool,
    /// Initial world position `[x, y]`.
    pub pos: [f32; 2],
    /// Initial rotation `(cos, sin)`.
    pub rot: [f32; 2],
    /// Initial linear velocity `[vx, vy]`.
    pub linvel: [f32; 2],
    /// Initial angular velocity `omega` (rad/s).
    pub angvel: f32,
    /// Target mass in kg (dynamic bodies only).
    pub mass: f32,
    /// Surface friction coefficient.
    pub friction: f32,
    /// Surface restitution coefficient.
    pub restitution: f32,
    /// Attached primitive shape.
    pub shape: ShapeSpec2d,
}

/// 2D spatial query descriptor.
#[derive(Clone, Debug)]
pub enum QuerySpec2d {
    /// Linear raycast from `origin` along unit `dir` up to `max_t`.
    Raycast {
        origin: [f32; 2],
        dir: [f32; 2],
        max_t: f32,
    },
    /// Linear circle sweep from `origin` along unit `dir` up to `max_t`.
    CircleSweep {
        origin: [f32; 2],
        dir: [f32; 2],
        max_t: f32,
        radius: f32,
    },
}

/// Complete deterministic 2D differential test scene.
#[derive(Clone, Debug)]
pub struct Scene2d {
    /// Seed that produced this scene.
    pub seed: u64,
    /// Category of workload.
    pub category: Category,
    /// Gravity vector `[gx, gy]`.
    pub gravity: [f32; 2],
    /// Enable sleeping in both engines.
    pub enable_sleeping: bool,
    /// Number of fixed `60 Hz` ticks to simulate (`0` for query-only scenes).
    pub ticks: u32,
    /// Optional inclined ramp angle in radians.
    pub ramp_angle_rad: Option<f32>,
    /// Optional shared ramp friction coefficient.
    pub ramp_friction: Option<f32>,
    /// Floor or ramp plane `(point, outward_unit_normal)` for analytical penetration checks.
    pub support_plane: Option<([f32; 2], [f32; 2])>,
    /// All static and dynamic bodies.
    pub bodies: Vec<BodySpec2d>,
    /// Spatial queries (non-empty for `SpatialQueries`).
    pub queries: Vec<QuerySpec2d>,
}

fn quat_from_z(angle: f32) -> [f32; 4] {
    let (s, c) = sin_cos(0.5 * angle);
    [0.0, 0.0, s, c]
}

fn random_convex_hull_3d(rng: &mut SplitMix64) -> ShapeSpec3d {
    // Build a clean, non-degenerate convex bipyramid / prism (8..10 vertices) with well-separated faces.
    let rx = rng.range_f32(0.28, 0.55);
    let ry = rng.range_f32(0.28, 0.55);
    let rz = rng.range_f32(0.28, 0.55);
    let sides = 4 + rng.range_usize(3); // 4..6 ring vertices + 2 poles
    let mut vertices = Vec::with_capacity(sides + 2);
    vertices.push([0.0, ry, 0.0]);
    vertices.push([0.0, -ry, 0.0]);
    for i in 0..sides {
        let a = (i as f32) * TAU / (sides as f32);
        let (sa, ca) = sin_cos(a);
        let jitter = rng.range_f32(0.85, 1.15);
        vertices.push([
            rx * jitter * ca,
            rng.range_f32(-0.08, 0.08),
            rz * jitter * sa,
        ]);
    }
    ShapeSpec3d::ConvexHull { vertices }
}

fn random_convex_poly_2d(rng: &mut SplitMix64) -> ShapeSpec2d {
    // Regular-ish CCW convex polygon with 4..7 vertices and clear edge lengths (>= 0.15 m).
    let n = 4 + rng.range_usize(4); // 4..=7
    let base_r = rng.range_f32(0.28, 0.55);
    let mut vertices = Vec::with_capacity(n);
    for i in 0..n {
        let a = (i as f32) * TAU / (n as f32);
        let (sa, ca) = sin_cos(a);
        let r = base_r * rng.range_f32(0.82, 1.12);
        vertices.push([r * ca, r * sa]);
    }
    ShapeSpec2d::ConvexPolygon { vertices }
}

fn make_terrain_mesh_3d(rng: &mut SplitMix64) -> ShapeSpec3d {
    // 6x6 tiled quad grid (72 triangles) spanning X,Z in [-6, 6], upward-facing CCW normals.
    let n = 7usize;
    let mut vertices = Vec::with_capacity(n * n);
    let phase_x = rng.range_f32(0.0, TAU);
    let phase_z = rng.range_f32(0.0, TAU);
    for gz in 0..n {
        for gx in 0..n {
            let x = (gx as f32 - 3.0) * 2.0;
            let z = (gz as f32 - 3.0) * 2.0;
            let y = 0.45 * sin(x * 0.45 + phase_x) * cos(z * 0.45 + phase_z);
            vertices.push([x, y, z]);
        }
    }
    let mut indices = Vec::with_capacity((n - 1) * (n - 1) * 2);
    for gz in 0..(n - 1) as u32 {
        for gx in 0..(n - 1) as u32 {
            let i00 = gz * (n as u32) + gx;
            let i10 = i00 + 1;
            let i01 = i00 + (n as u32);
            let i11 = i01 + 1;
            // CCW when viewed from +Y so front-face normals point upward (+Y).
            indices.push([i00, i01, i10]);
            indices.push([i10, i01, i11]);
        }
    }
    ShapeSpec3d::TriMesh { vertices, indices }
}

/// Generate a deterministic 3D differential oracle scene for `(seed, category)`.
pub fn generate_3d(seed: u64, category: Category) -> Scene3d {
    let mut rng = SplitMix64::derive(seed, 0x3D00 + category as u64);
    match category {
        Category::DropBounce => {
            let floor_friction = rng.range_f32(0.1, 0.9);
            let floor_restitution = rng.range_f32(0.0, 0.6);
            let mut bodies = vec![BodySpec3d {
                id: 1,
                is_static: true,
                allow_sleep: false,
                pos: [0.0, -0.5, 0.0],
                rot: [0.0, 0.0, 0.0, 1.0],
                linvel: [0.0; 3],
                angvel: [0.0; 3],
                mass: 0.0,
                friction: floor_friction,
                restitution: floor_restitution,
                shape: ShapeSpec3d::Box {
                    half: [40.0, 0.5, 40.0],
                },
            }];
            let count = 5 + rng.range_usize(4); // 5..=8 dynamic bodies, always covering all 5 shapes
            let max_ratio = rng.range_f32(1.0, 100.0);
            for i in 0..count {
                let shape = match i % 5 {
                    0 => ShapeSpec3d::Box {
                        half: [
                            rng.range_f32(0.25, 0.55),
                            rng.range_f32(0.25, 0.55),
                            rng.range_f32(0.25, 0.55),
                        ],
                    },
                    1 => ShapeSpec3d::Sphere {
                        radius: rng.range_f32(0.25, 0.55),
                    },
                    2 => ShapeSpec3d::Capsule {
                        half_height: rng.range_f32(0.25, 0.55),
                        radius: rng.range_f32(0.18, 0.35),
                    },
                    3 => ShapeSpec3d::Cylinder {
                        half_height: rng.range_f32(0.25, 0.55),
                        radius: rng.range_f32(0.20, 0.42),
                    },
                    _ => random_convex_hull_3d(&mut rng),
                };
                // Place on non-overlapping grid cells so t=0 has zero interpenetration.
                let gx = (i % 4) as f32 * 2.4 - 3.6;
                let gz = (i / 4) as f32 * 2.4 - 1.2;
                let gy = 1.6 + (i as f32) * 0.65 + rng.range_f32(0.0, 0.8);
                let mass = if i == 0 {
                    1.0
                } else if i == 1 {
                    max_ratio
                } else {
                    rng.range_f32(1.0, max_f32(max_ratio, 1.5))
                };
                bodies.push(BodySpec3d {
                    id: (i + 2) as u32,
                    is_static: false,
                    allow_sleep: false,
                    pos: [gx, gy, gz],
                    rot: rng.unit_quat(),
                    linvel: [
                        rng.range_f32(-1.5, 1.5),
                        rng.range_f32(-1.0, 1.0),
                        rng.range_f32(-1.5, 1.5),
                    ],
                    angvel: [
                        rng.range_f32(-1.5, 1.5),
                        rng.range_f32(-1.5, 1.5),
                        rng.range_f32(-1.5, 1.5),
                    ],
                    mass,
                    friction: rng.range_f32(0.0, 1.0),
                    restitution: rng.range_f32(0.0, 0.8),
                    shape,
                });
            }
            Scene3d {
                seed,
                category,
                gravity: [0.0, -9.81, 0.0],
                enable_sleeping: false,
                ticks: DEFAULT_SIM_TICKS,
                ramp_angle_rad: None,
                ramp_friction: None,
                support_plane: Some(([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])),
                bodies,
                queries: Vec::new(),
            }
        }
        Category::RampFriction => {
            let angle_deg = rng.range_f32(5.0, 45.0);
            let angle = angle_deg.to_radians();
            // Same mu on ramp & box so Average / GeometricMean / Min / Max all equal mu.
            let mu = rng.range_f32(0.05, 1.0);
            let ramp_half = [35.0f32, 0.5, 6.0];
            // Tilt ramp downward toward +X: rotate by -angle around Z.
            let rot = quat_from_z(-angle);
            let (nx, ny) = sin_cos(angle);
            // Place ramp center so its top surface passes through the origin (0, 0, 0).
            let ramp_center = [-nx * ramp_half[1], -ny * ramp_half[1], 0.0];
            let box_half = [0.45f32, 0.30, 0.45];
            // Place slider flush slightly above top surface (+2 mm gap) along normal.
            let box_pos = [nx * (box_half[1] + 0.002), ny * (box_half[1] + 0.002), 0.0];
            let bodies = vec![
                BodySpec3d {
                    id: 1,
                    is_static: true,
                    allow_sleep: false,
                    pos: ramp_center,
                    rot,
                    linvel: [0.0; 3],
                    angvel: [0.0; 3],
                    mass: 0.0,
                    friction: mu,
                    restitution: 0.0,
                    shape: ShapeSpec3d::Box { half: ramp_half },
                },
                BodySpec3d {
                    id: 2,
                    is_static: false,
                    allow_sleep: false,
                    pos: box_pos,
                    rot,
                    linvel: [0.0; 3],
                    angvel: [0.0; 3],
                    mass: rng.range_f32(1.0, 20.0),
                    friction: mu,
                    restitution: 0.0,
                    shape: ShapeSpec3d::Box { half: box_half },
                },
            ];
            Scene3d {
                seed,
                category,
                gravity: [0.0, -9.81, 0.0],
                enable_sleeping: false,
                ticks: DEFAULT_SIM_TICKS,
                ramp_angle_rad: Some(angle),
                ramp_friction: Some(mu),
                support_plane: Some(([0.0, 0.0, 0.0], [nx, ny, 0.0])),
                bodies,
                queries: Vec::new(),
            }
        }
        Category::StackSleep => {
            let mut bodies = vec![BodySpec3d {
                id: 1,
                is_static: true,
                allow_sleep: false,
                pos: [0.0, -0.5, 0.0],
                rot: [0.0, 0.0, 0.0, 1.0],
                linvel: [0.0; 3],
                angvel: [0.0; 3],
                mass: 0.0,
                friction: 0.7,
                restitution: 0.0,
                shape: ShapeSpec3d::Box {
                    half: [30.0, 0.5, 30.0],
                },
            }];
            let half = [0.5f32, 0.5, 0.5];
            let mut next_id = 2u32;
            if seed.is_multiple_of(2) {
                // Vertical stack of 3..=5 boxes with tiny horizontal jitter.
                let height = 3 + rng.range_usize(3);
                for layer in 0..height {
                    let jx = rng.range_f32(-0.015, 0.015);
                    let jz = rng.range_f32(-0.015, 0.015);
                    bodies.push(BodySpec3d {
                        id: next_id,
                        is_static: false,
                        allow_sleep: true,
                        pos: [jx, 0.5 + (layer as f32) * 1.002, jz],
                        rot: [0.0, 0.0, 0.0, 1.0],
                        linvel: [0.0; 3],
                        angvel: [0.0; 3],
                        mass: 1.0,
                        friction: 0.7,
                        restitution: 0.0,
                        shape: ShapeSpec3d::Box { half },
                    });
                    next_id += 1;
                }
            } else {
                // 3-layer pyramid (base 3 -> 2 -> 1 = 6 boxes).
                let layers = 3usize;
                for layer in 0..layers {
                    let count = layers - layer;
                    let y = 0.5 + (layer as f32) * 1.002;
                    let start_x = -0.5 * ((count - 1) as f32) * 1.04;
                    for col in 0..count {
                        bodies.push(BodySpec3d {
                            id: next_id,
                            is_static: false,
                            allow_sleep: true,
                            pos: [start_x + (col as f32) * 1.04, y, 0.0],
                            rot: [0.0, 0.0, 0.0, 1.0],
                            linvel: [0.0; 3],
                            angvel: [0.0; 3],
                            mass: 1.0,
                            friction: 0.7,
                            restitution: 0.0,
                            shape: ShapeSpec3d::Box { half },
                        });
                        next_id += 1;
                    }
                }
            }
            Scene3d {
                seed,
                category,
                gravity: [0.0, -9.81, 0.0],
                enable_sleeping: true,
                ticks: 240,
                ramp_angle_rad: None,
                ramp_friction: None,
                support_plane: Some(([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])),
                bodies,
                queries: Vec::new(),
            }
        }
        Category::SpatialQueries => {
            let mut bodies = Vec::with_capacity(14);
            // Static terrain mesh at y = 0.
            bodies.push(BodySpec3d {
                id: 1,
                is_static: true,
                allow_sleep: false,
                pos: [0.0, 0.0, 0.0],
                rot: [0.0, 0.0, 0.0, 1.0],
                linvel: [0.0; 3],
                angvel: [0.0; 3],
                mass: 0.0,
                friction: 0.5,
                restitution: 0.0,
                shape: make_terrain_mesh_3d(&mut rng),
            });
            // 12 randomized static boxes, spheres, capsules floating above terrain.
            let mut centers = Vec::new();
            for i in 0..12 {
                let shape = match i % 3 {
                    0 => ShapeSpec3d::Box {
                        half: [
                            rng.range_f32(0.35, 0.85),
                            rng.range_f32(0.35, 0.85),
                            rng.range_f32(0.35, 0.85),
                        ],
                    },
                    1 => ShapeSpec3d::Sphere {
                        radius: rng.range_f32(0.35, 0.75),
                    },
                    _ => ShapeSpec3d::Capsule {
                        half_height: rng.range_f32(0.30, 0.65),
                        radius: rng.range_f32(0.25, 0.45),
                    },
                };
                let gx = ((i % 4) as f32 - 1.5) * 3.0 + rng.range_f32(-0.4, 0.4);
                let gz = ((i / 4) as f32 - 1.0) * 3.0 + rng.range_f32(-0.4, 0.4);
                let gy = rng.range_f32(2.2, 5.2);
                centers.push([gx, gy, gz]);
                bodies.push(BodySpec3d {
                    id: (i + 2) as u32,
                    is_static: true,
                    allow_sleep: false,
                    pos: [gx, gy, gz],
                    rot: rng.unit_quat(),
                    linvel: [0.0; 3],
                    angvel: [0.0; 3],
                    mass: 0.0,
                    friction: 0.5,
                    restitution: 0.0,
                    shape,
                });
            }
            // Generate 100 random queries (60 Raycast + 40 CapsuleSweep) from clear exterior y in [9, 14].
            let mut queries = Vec::with_capacity(QUERIES_PER_SEED);
            for i in 0..QUERIES_PER_SEED {
                let origin = if i % 5 == 0 {
                    // Explicit miss-capable high outward/horizontal or skyward ray.
                    [
                        rng.range_f32(-8.0, 8.0),
                        rng.range_f32(10.0, 14.0),
                        rng.range_f32(-8.0, 8.0),
                    ]
                } else {
                    [
                        rng.range_f32(-7.0, 7.0),
                        rng.range_f32(9.5, 13.5),
                        rng.range_f32(-7.0, 7.0),
                    ]
                };
                let target = if i % 5 == 0 {
                    // Miss corridor outside arena bounds
                    [
                        rng.range_f32(14.0, 22.0),
                        rng.range_f32(12.0, 18.0),
                        rng.range_f32(-8.0, 8.0),
                    ]
                } else if i % 2 == 0 {
                    // Aim near one of the primitive centers (guarantees dense hit coverage)
                    let c = centers[rng.range_usize(centers.len())];
                    [
                        c[0] + rng.range_f32(-0.22, 0.22),
                        c[1] + rng.range_f32(-0.22, 0.22),
                        c[2] + rng.range_f32(-0.22, 0.22),
                    ]
                } else {
                    // Aim across the trimesh terrain patch
                    [rng.range_f32(-5.2, 5.2), 0.0, rng.range_f32(-5.2, 5.2)]
                };
                let dx = target[0] - origin[0];
                let dy = target[1] - origin[1];
                let dz = target[2] - origin[2];
                let len = max_f32((dx * dx + dy * dy + dz * dz).sqrt(), 1e-4);
                let dir = [dx / len, dy / len, dz / len];
                let max_t = rng.range_f32(18.0, 28.0);
                if i < 60 {
                    queries.push(QuerySpec3d::Raycast { origin, dir, max_t });
                } else {
                    queries.push(QuerySpec3d::CapsuleSweep {
                        origin,
                        dir,
                        max_t,
                        half_height: rng.range_f32(0.20, 0.45),
                        radius: rng.range_f32(0.15, 0.35),
                    });
                }
            }
            Scene3d {
                seed,
                category,
                gravity: [0.0, 0.0, 0.0],
                enable_sleeping: false,
                ticks: 0,
                ramp_angle_rad: None,
                ramp_friction: None,
                support_plane: None,
                bodies,
                queries,
            }
        }
    }
}

/// Generate a deterministic 2D differential oracle scene for `(seed, category)`.
pub fn generate_2d(seed: u64, category: Category) -> Scene2d {
    let mut rng = SplitMix64::derive(seed, 0x2D00 + category as u64);
    match category {
        Category::DropBounce => {
            let floor_friction = rng.range_f32(0.1, 0.9);
            let floor_restitution = rng.range_f32(0.0, 0.6);
            let mut bodies = vec![BodySpec2d {
                id: 1,
                is_static: true,
                allow_sleep: false,
                pos: [0.0, -0.5],
                rot: [1.0, 0.0],
                linvel: [0.0; 2],
                angvel: 0.0,
                mass: 0.0,
                friction: floor_friction,
                restitution: floor_restitution,
                shape: ShapeSpec2d::Box { half: [40.0, 0.5] },
            }];
            let count = 4 + rng.range_usize(5); // 4..=8 dynamic bodies covering all 4 2D shapes
            let max_ratio = rng.range_f32(1.0, 100.0);
            for i in 0..count {
                let shape = match i % 4 {
                    0 => ShapeSpec2d::Box {
                        half: [rng.range_f32(0.25, 0.55), rng.range_f32(0.25, 0.55)],
                    },
                    1 => ShapeSpec2d::Circle {
                        radius: rng.range_f32(0.25, 0.55),
                    },
                    2 => ShapeSpec2d::Capsule {
                        half_height: rng.range_f32(0.25, 0.55),
                        radius: rng.range_f32(0.18, 0.35),
                    },
                    _ => random_convex_poly_2d(&mut rng),
                };
                let gx = (i as f32) * 2.2 - (count as f32 - 1.0) * 1.1;
                let gy = 1.6 + ((i % 3) as f32) * 0.9 + rng.range_f32(0.0, 0.7);
                let mass = if i == 0 {
                    1.0
                } else if i == 1 {
                    max_ratio
                } else {
                    rng.range_f32(1.0, max_f32(max_ratio, 1.5))
                };
                bodies.push(BodySpec2d {
                    id: (i + 2) as u32,
                    is_static: false,
                    allow_sleep: false,
                    pos: [gx, gy],
                    rot: rng.rot2(),
                    linvel: [rng.range_f32(-1.5, 1.5), rng.range_f32(-1.0, 1.0)],
                    angvel: rng.range_f32(-1.5, 1.5),
                    mass,
                    friction: rng.range_f32(0.0, 1.0),
                    restitution: rng.range_f32(0.0, 0.8),
                    shape,
                });
            }
            Scene2d {
                seed,
                category,
                gravity: [0.0, -9.81],
                enable_sleeping: false,
                ticks: DEFAULT_SIM_TICKS,
                ramp_angle_rad: None,
                ramp_friction: None,
                support_plane: Some(([0.0, 0.0], [0.0, 1.0])),
                bodies,
                queries: Vec::new(),
            }
        }
        Category::RampFriction => {
            let angle_deg = rng.range_f32(5.0, 45.0);
            let angle = angle_deg.to_radians();
            let mu = rng.range_f32(0.05, 1.0);
            let ramp_half = [40.0f32, 0.5];
            // Tilt downward toward +X: angle = -theta.
            let (s, c) = sin_cos(-angle);
            let (nx, ny) = sin_cos(angle);
            let tx = ny;
            let ty = -nx;
            let ramp_center = [-nx * ramp_half[1], -ny * ramp_half[1]];
            let box_half = [0.45f32, 0.30];
            // Sliding box at s = -4m along ramp, rolling circle at s = +4m along ramp so they never collide.
            let box_pos = [
                -4.0 * tx + nx * (box_half[1] + 0.002),
                -4.0 * ty + ny * (box_half[1] + 0.002),
            ];
            let circle_r = 0.35f32;
            let circle_pos = [
                4.0 * tx + nx * (circle_r + 0.002),
                4.0 * ty + ny * (circle_r + 0.002),
            ];
            let bodies = vec![
                BodySpec2d {
                    id: 1,
                    is_static: true,
                    allow_sleep: false,
                    pos: ramp_center,
                    rot: [c, s],
                    linvel: [0.0; 2],
                    angvel: 0.0,
                    mass: 0.0,
                    friction: mu,
                    restitution: 0.0,
                    shape: ShapeSpec2d::Box { half: ramp_half },
                },
                BodySpec2d {
                    id: 2,
                    is_static: false,
                    allow_sleep: false,
                    pos: box_pos,
                    rot: [c, s],
                    linvel: [0.0; 2],
                    angvel: 0.0,
                    mass: rng.range_f32(1.0, 15.0),
                    friction: mu,
                    restitution: 0.0,
                    shape: ShapeSpec2d::Box { half: box_half },
                },
                BodySpec2d {
                    id: 3,
                    is_static: false,
                    allow_sleep: false,
                    pos: circle_pos,
                    rot: [1.0, 0.0],
                    linvel: [0.0; 2],
                    angvel: 0.0,
                    mass: rng.range_f32(1.0, 15.0),
                    friction: mu,
                    restitution: 0.0,
                    shape: ShapeSpec2d::Circle { radius: circle_r },
                },
            ];
            Scene2d {
                seed,
                category,
                gravity: [0.0, -9.81],
                enable_sleeping: false,
                ticks: DEFAULT_SIM_TICKS,
                ramp_angle_rad: Some(angle),
                ramp_friction: Some(mu),
                support_plane: Some(([0.0, 0.0], [nx, ny])),
                bodies,
                queries: Vec::new(),
            }
        }
        Category::StackSleep => {
            let mut bodies = vec![BodySpec2d {
                id: 1,
                is_static: true,
                allow_sleep: false,
                pos: [0.0, -0.5],
                rot: [1.0, 0.0],
                linvel: [0.0; 2],
                angvel: 0.0,
                mass: 0.0,
                friction: 0.7,
                restitution: 0.0,
                shape: ShapeSpec2d::Box { half: [30.0, 0.5] },
            }];
            let half = [0.5f32, 0.5];
            let mut next_id = 2u32;
            if seed.is_multiple_of(2) {
                let height = 3 + rng.range_usize(4); // 3..=6 boxes
                for layer in 0..height {
                    let jx = rng.range_f32(-0.015, 0.015);
                    bodies.push(BodySpec2d {
                        id: next_id,
                        is_static: false,
                        allow_sleep: true,
                        pos: [jx, 0.5 + (layer as f32) * 1.002],
                        rot: [1.0, 0.0],
                        linvel: [0.0; 2],
                        angvel: 0.0,
                        mass: 1.0,
                        friction: 0.7,
                        restitution: 0.0,
                        shape: ShapeSpec2d::Box { half },
                    });
                    next_id += 1;
                }
            } else {
                let layers = 3usize;
                for layer in 0..layers {
                    let count = layers - layer;
                    let y = 0.5 + (layer as f32) * 1.002;
                    let start_x = -0.5 * ((count - 1) as f32) * 1.04;
                    for col in 0..count {
                        bodies.push(BodySpec2d {
                            id: next_id,
                            is_static: false,
                            allow_sleep: true,
                            pos: [start_x + (col as f32) * 1.04, y],
                            rot: [1.0, 0.0],
                            linvel: [0.0; 2],
                            angvel: 0.0,
                            mass: 1.0,
                            friction: 0.7,
                            restitution: 0.0,
                            shape: ShapeSpec2d::Box { half },
                        });
                        next_id += 1;
                    }
                }
            }
            Scene2d {
                seed,
                category,
                gravity: [0.0, -9.81],
                enable_sleeping: true,
                ticks: 240,
                ramp_angle_rad: None,
                ramp_friction: None,
                support_plane: Some(([0.0, 0.0], [0.0, 1.0])),
                bodies,
                queries: Vec::new(),
            }
        }
        Category::SpatialQueries => {
            let mut bodies = Vec::with_capacity(12);
            let mut centers = Vec::new();
            for i in 0..12 {
                let shape = match i % 4 {
                    0 => ShapeSpec2d::Box {
                        half: [rng.range_f32(0.35, 0.85), rng.range_f32(0.35, 0.85)],
                    },
                    1 => ShapeSpec2d::Circle {
                        radius: rng.range_f32(0.35, 0.75),
                    },
                    2 => ShapeSpec2d::Capsule {
                        half_height: rng.range_f32(0.30, 0.65),
                        radius: rng.range_f32(0.25, 0.45),
                    },
                    _ => random_convex_poly_2d(&mut rng),
                };
                let gx = ((i % 4) as f32 - 1.5) * 3.2 + rng.range_f32(-0.35, 0.35);
                let gy = ((i / 4) as f32) * 2.8 + rng.range_f32(-0.35, 0.35);
                centers.push([gx, gy]);
                bodies.push(BodySpec2d {
                    id: (i + 1) as u32,
                    is_static: true,
                    allow_sleep: false,
                    pos: [gx, gy],
                    rot: rng.rot2(),
                    linvel: [0.0; 2],
                    angvel: 0.0,
                    mass: 0.0,
                    friction: 0.5,
                    restitution: 0.0,
                    shape,
                });
            }
            let mut queries = Vec::with_capacity(QUERIES_PER_SEED);
            for i in 0..QUERIES_PER_SEED {
                let origin = [rng.range_f32(-8.0, 8.0), rng.range_f32(9.5, 13.5)];
                let target = if i % 5 == 0 {
                    [rng.range_f32(14.0, 22.0), rng.range_f32(12.0, 18.0)]
                } else {
                    let c = centers[rng.range_usize(centers.len())];
                    [
                        c[0] + rng.range_f32(-0.22, 0.22),
                        c[1] + rng.range_f32(-0.22, 0.22),
                    ]
                };
                let dx = target[0] - origin[0];
                let dy = target[1] - origin[1];
                let len = max_f32((dx * dx + dy * dy).sqrt(), 1e-4);
                let dir = [dx / len, dy / len];
                let max_t = rng.range_f32(18.0, 28.0);
                if i < 60 {
                    queries.push(QuerySpec2d::Raycast { origin, dir, max_t });
                } else {
                    queries.push(QuerySpec2d::CircleSweep {
                        origin,
                        dir,
                        max_t,
                        radius: rng.range_f32(0.15, 0.38),
                    });
                }
            }
            Scene2d {
                seed,
                category,
                gravity: [0.0, 0.0],
                enable_sleeping: false,
                ticks: 0,
                ramp_angle_rad: None,
                ramp_friction: None,
                support_plane: None,
                bodies,
                queries,
            }
        }
    }
}

/// Format a minimal 3D scene as a standalone JSON descriptor.
pub fn scene3d_to_json(s: &Scene3d) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "{{\"dim\":\"3d\",\"seed\":{},\"category\":\"{}\",\"ticks\":{},\"sleeping\":{},\"bodies\":[",
        s.seed,
        s.category.as_str(),
        s.ticks,
        s.enable_sleeping
    ));
    for (i, b) in s.bodies.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let shape_str = match &b.shape {
            ShapeSpec3d::Box { half } => format!("{{\"kind\":\"box\",\"half\":{half:?}}}"),
            ShapeSpec3d::Sphere { radius } => {
                format!("{{\"kind\":\"sphere\",\"radius\":{radius}}}")
            }
            ShapeSpec3d::Capsule {
                half_height,
                radius,
            } => format!(
                "{{\"kind\":\"capsule\",\"half_height\":{half_height},\"radius\":{radius}}}"
            ),
            ShapeSpec3d::Cylinder {
                half_height,
                radius,
            } => format!(
                "{{\"kind\":\"cylinder\",\"half_height\":{half_height},\"radius\":{radius}}}"
            ),
            ShapeSpec3d::ConvexHull { vertices } => {
                format!(
                    "{{\"kind\":\"convex_hull\",\"vertex_count\":{}}}",
                    vertices.len()
                )
            }
            ShapeSpec3d::TriMesh { indices, .. } => {
                format!(
                    "{{\"kind\":\"trimesh\",\"triangle_count\":{}}}",
                    indices.len()
                )
            }
        };
        out.push_str(&format!(
            "{{\"id\":{},\"static\":{},\"pos\":{:?},\"rot\":{:?},\"linvel\":{:?},\"angvel\":{:?},\"mass\":{},\"friction\":{},\"restitution\":{},\"shape\":{}}}",
            b.id, b.is_static, b.pos, b.rot, b.linvel, b.angvel, b.mass, b.friction, b.restitution, shape_str
        ));
    }
    out.push_str("],\"queries\":[");
    for (i, q) in s.queries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        match q {
            QuerySpec3d::Raycast { origin, dir, max_t } => out.push_str(&format!(
                "{{\"kind\":\"raycast\",\"origin\":{origin:?},\"dir\":{dir:?},\"max_t\":{max_t}}}"
            )),
            QuerySpec3d::CapsuleSweep {
                origin,
                dir,
                max_t,
                half_height,
                radius,
            } => out.push_str(&format!(
                "{{\"kind\":\"capsule_sweep\",\"origin\":{origin:?},\"dir\":{dir:?},\"max_t\":{max_t},\"half_height\":{half_height},\"radius\":{radius}}}"
            )),
        }
    }
    out.push_str("]}");
    out
}

/// Format a minimal 2D scene as a standalone JSON descriptor.
pub fn scene2d_to_json(s: &Scene2d) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "{{\"dim\":\"2d\",\"seed\":{},\"category\":\"{}\",\"ticks\":{},\"sleeping\":{},\"bodies\":[",
        s.seed,
        s.category.as_str(),
        s.ticks,
        s.enable_sleeping
    ));
    for (i, b) in s.bodies.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let shape_str = match &b.shape {
            ShapeSpec2d::Box { half } => format!("{{\"kind\":\"box\",\"half\":{half:?}}}"),
            ShapeSpec2d::Circle { radius } => {
                format!("{{\"kind\":\"circle\",\"radius\":{radius}}}")
            }
            ShapeSpec2d::Capsule {
                half_height,
                radius,
            } => format!(
                "{{\"kind\":\"capsule\",\"half_height\":{half_height},\"radius\":{radius}}}"
            ),
            ShapeSpec2d::ConvexPolygon { vertices } => {
                format!("{{\"kind\":\"convex_polygon\",\"vertices\":{vertices:?}}}")
            }
        };
        out.push_str(&format!(
            "{{\"id\":{},\"static\":{},\"pos\":{:?},\"rot\":{:?},\"linvel\":{:?},\"angvel\":{},\"mass\":{},\"friction\":{},\"restitution\":{},\"shape\":{}}}",
            b.id, b.is_static, b.pos, b.rot, b.linvel, b.angvel, b.mass, b.friction, b.restitution, shape_str
        ));
    }
    out.push_str("],\"queries\":[");
    for (i, q) in s.queries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        match q {
            QuerySpec2d::Raycast { origin, dir, max_t } => out.push_str(&format!(
                "{{\"kind\":\"raycast\",\"origin\":{origin:?},\"dir\":{dir:?},\"max_t\":{max_t}}}"
            )),
            QuerySpec2d::CircleSweep {
                origin,
                dir,
                max_t,
                radius,
            } => out.push_str(&format!(
                "{{\"kind\":\"circle_sweep\",\"origin\":{origin:?},\"dir\":{dir:?},\"max_t\":{max_t},\"radius\":{radius}}}"
            )),
        }
    }
    out.push_str("]}");
    out
}

/// Format a minimal 3D scene as a copy-ready Rust reproduction snippet.
pub fn scene3d_to_rust_snippet(s: &Scene3d) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "// Minimal 3D differential oracle repro (seed={}, category={}, ticks={})\n",
        s.seed,
        s.category.as_str(),
        s.ticks
    ));
    out.push_str("use baryx::d3::*;\nfn repro_3d() {\n");
    out.push_str(&format!(
        "    let mut w = World3d::try_with_config(Vec3::new({:?}, {:?}, {:?}), SolverConfig {{ enable_sleeping: {}, ..Default::default() }}).unwrap();\n",
        s.gravity[0], s.gravity[1], s.gravity[2], s.enable_sleeping
    ));
    for b in &s.bodies {
        let ctor = if b.is_static {
            format!(
                "BodyDesc3d::static_at(Vec3::new({:?}, {:?}, {:?}))",
                b.pos[0], b.pos[1], b.pos[2]
            )
        } else {
            format!(
                "BodyDesc3d::dynamic_at(Vec3::new({:?}, {:?}, {:?}))",
                b.pos[0], b.pos[1], b.pos[2]
            )
        };
        let shape_expr = match &b.shape {
            ShapeSpec3d::Box { half: [x, y, z] } => {
                format!("Shape3d::Box(Box3d::try_new(Vec3::new({x:?}, {y:?}, {z:?})).unwrap())")
            }
            ShapeSpec3d::Sphere { radius } => {
                format!("Shape3d::Sphere(Sphere3d::try_new({radius:?}).unwrap())")
            }
            ShapeSpec3d::Capsule {
                half_height,
                radius,
            } => format!(
                "Shape3d::Capsule(Capsule3d::try_vertical({half_height:?}, {radius:?}).unwrap())"
            ),
            ShapeSpec3d::Cylinder {
                half_height,
                radius,
            } => format!(
                "Shape3d::Cylinder(Cylinder3d::try_new({half_height:?}, {radius:?}).unwrap())"
            ),
            ShapeSpec3d::ConvexHull { vertices } => format!(
                "Shape3d::ConvexHull(ConvexHull3d::try_from_points(&{vertices:?}.map(|[x,y,z]| Vec3::new(x,y,z)), 0.0).unwrap().into())"
            ),
            ShapeSpec3d::TriMesh { vertices, indices } => format!(
                "Shape3d::TriMesh(TriMesh3d::try_new({vertices:?}.into_iter().map(|[x,y,z]| Vec3::new(x,y,z)).collect(), vec!{indices:?}).unwrap().into())"
            ),
        };
        let density = if b.is_static {
            1.0
        } else {
            b.mass / b.shape.volume()
        };
        out.push_str(&format!(
            "    {{ let mut bd = {ctor}; bd.rotation = Quat::from_xyzw({:?}, {:?}, {:?}, {:?}); bd.linear_velocity = Vec3::new({:?}, {:?}, {:?}); bd.angular_velocity = Vec3::new({:?}, {:?}, {:?}); bd.enable_sleep = {}; let id = w.create_body(bd).unwrap(); let mut sd = ShapeDesc3d::new({shape_expr}); sd.density = {density:?}; sd.friction = {:?}; sd.restitution = {:?}; w.attach_shape(id, sd).unwrap(); }}\n",
            b.rot[0], b.rot[1], b.rot[2], b.rot[3], b.linvel[0], b.linvel[1], b.linvel[2], b.angvel[0], b.angvel[1], b.angvel[2], b.allow_sleep, b.friction, b.restitution
        ));
    }
    if s.ticks > 0 {
        out.push_str(&format!(
            "    for _ in 0..{} {{ w.step(1.0 / 60.0).unwrap(); }}\n",
            s.ticks
        ));
    } else {
        out.push_str("    let _ = w.sync_queries().unwrap();\n");
        for q in &s.queries {
            match q {
                QuerySpec3d::Raycast { origin, dir, max_t } => out.push_str(&format!(
                    "    let _hit = w.cast_ray(Ray3d {{ origin: Vec3::new({:?}, {:?}, {:?}), dir: Vec3::new({:?}, {:?}, {:?}), max_t: {max_t:?} }}, QueryFilter3d::ALL).unwrap();\n",
                    origin[0], origin[1], origin[2], dir[0], dir[1], dir[2]
                )),
                QuerySpec3d::CapsuleSweep {
                    origin,
                    dir,
                    max_t,
                    half_height,
                    radius,
                } => out.push_str(&format!(
                    "    let _hit = w.cast_shape(&Shape3d::Capsule(Capsule3d::try_vertical({half_height:?}, {radius:?}).unwrap()), Transform3 {{ p: Vec3::new({:?}, {:?}, {:?}), q: Quat::IDENTITY }}, Vec3::new({:?}, {:?}, {:?}) * {max_t:?}, QueryFilter3d::ALL).unwrap();\n",
                    origin[0], origin[1], origin[2], dir[0], dir[1], dir[2]
                )),
            }
        }
    }
    out.push('}');
    out
}

/// Format a minimal 2D scene as a copy-ready Rust reproduction snippet.
pub fn scene2d_to_rust_snippet(s: &Scene2d) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "// Minimal 2D differential oracle repro (seed={}, category={}, ticks={})\n",
        s.seed,
        s.category.as_str(),
        s.ticks
    ));
    out.push_str("use baryx::d2::*;\nfn repro_2d() {\n");
    out.push_str(&format!(
        "    let mut w = World2d::try_with_config(Vec2::new({:?}, {:?}), SolverConfig {{ enable_sleeping: {}, ..Default::default() }}).unwrap();\n",
        s.gravity[0], s.gravity[1], s.enable_sleeping
    ));
    for b in &s.bodies {
        let ctor = if b.is_static {
            format!(
                "BodyDesc2d::static_at(Vec2::new({:?}, {:?}))",
                b.pos[0], b.pos[1]
            )
        } else {
            format!(
                "BodyDesc2d::dynamic_at(Vec2::new({:?}, {:?}))",
                b.pos[0], b.pos[1]
            )
        };
        let shape_expr = match &b.shape {
            ShapeSpec2d::Box { half: [x, y] } => {
                format!("Shape2d::Box(Box2d::try_new(Vec2::new({x:?}, {y:?})).unwrap())")
            }
            ShapeSpec2d::Circle { radius } => {
                format!("Shape2d::Circle(Circle2d::try_new({radius:?}).unwrap())")
            }
            ShapeSpec2d::Capsule {
                half_height,
                radius,
            } => format!(
                "Shape2d::Capsule(Capsule2d::try_vertical({half_height:?}, {radius:?}).unwrap())"
            ),
            ShapeSpec2d::ConvexPolygon { vertices } => format!(
                "Shape2d::Polygon(ConvexPolygon2d::try_from_points(&{vertices:?}.map(|[x,y]| Vec2::new(x,y)), 0.0).unwrap())"
            ),
        };
        let density = if b.is_static {
            1.0
        } else {
            b.mass / b.shape.area()
        };
        out.push_str(&format!(
            "    {{ let mut bd = {ctor}; bd.rotation = Rot2 {{ cos: {:?}, sin: {:?} }}; bd.linear_velocity = Vec2::new({:?}, {:?}); bd.angular_velocity = {:?}; bd.enable_sleep = {}; let id = w.create_body(bd).unwrap(); let mut sd = ShapeDesc2d::new({shape_expr}); sd.density = {density:?}; sd.friction = {:?}; sd.restitution = {:?}; w.attach_shape(id, sd).unwrap(); }}\n",
            b.rot[0], b.rot[1], b.linvel[0], b.linvel[1], b.angvel, b.allow_sleep, b.friction, b.restitution
        ));
    }
    if s.ticks > 0 {
        out.push_str(&format!(
            "    for _ in 0..{} {{ w.step_with_scheduler(1.0 / 60.0, &InlineScheduler).unwrap(); }}\n",
            s.ticks
        ));
    } else {
        out.push_str("    w.sync_queries().unwrap();\n");
        for q in &s.queries {
            match q {
                QuerySpec2d::Raycast { origin, dir, max_t } => out.push_str(&format!(
                    "    let _hit = w.cast_ray(Ray2d {{ origin: Vec2::new({:?}, {:?}), dir: Vec2::new({:?}, {:?}), max_t: {max_t:?} }}, QueryFilter2d::ALL).unwrap();\n",
                    origin[0], origin[1], dir[0], dir[1]
                )),
                QuerySpec2d::CircleSweep {
                    origin,
                    dir,
                    max_t,
                    radius,
                } => out.push_str(&format!(
                    "    let _hit = w.cast_shape(&Shape2d::Circle(Circle2d::try_new({radius:?}).unwrap()), Transform2 {{ p: Vec2::new({:?}, {:?}), q: Rot2::IDENTITY }}, Vec2::new({:?}, {:?}) * {max_t:?}, QueryFilter2d::ALL).unwrap();\n",
                    origin[0], origin[1], dir[0], dir[1]
                )),
            }
        }
    }
    out.push('}');
    out
}
