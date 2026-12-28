/// Coloring scheme for debug-drawn bodies and shapes.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub enum DebugColorMode {
    /// Color rigid bodies by mobility class (static, kinematic, dynamic).
    #[default]
    MotionType,
    /// Color rigid bodies by activity state (awake, sleeping, disabled, static).
    SleepState,
    /// Color dynamic bodies by their deterministic simulation island identifier.
    Island,
    /// Color shapes by their underlying collision primitive type.
    ShapeType,
}

/// Rendering style applied to rigid body and sensor shapes.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub enum DebugShapeMode {
    /// Emit wireframe outlines via `line()` only (default for backward compatibility).
    #[default]
    Wireframe,
    /// Emit outward-wound triangles via `triangle()` without shape wireframes.
    Solid,
    /// Emit both outward-wound triangles and wireframe outlines (e.g. X-Ray or shaded + edges).
    SolidWithWireframe,
}

impl DebugShapeMode {
    /// Whether this mode emits shape wireframe lines.
    pub const fn draws_wireframe(self) -> bool {
        matches!(self, Self::Wireframe | Self::SolidWithWireframe)
    }

    /// Whether this mode emits solid shape triangles.
    pub const fn draws_solid(self) -> bool {
        matches!(self, Self::Solid | Self::SolidWithWireframe)
    }
}

/// Select geometry to emit to a host debug renderer.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct DebugDrawFlags {
    /// Rigid origins and shape geometry (wireframe and/or solid per [`Self::shape_mode`]).
    pub bodies: bool,
    /// Trigger shape geometry.
    pub sensors: bool,
    /// Joint anchors and connections.
    pub joints: bool,
    /// Contact witnesses and normals.
    pub contacts: bool,
    /// Tight shape bounds.
    pub aabbs: bool,
    /// Published broadphase hierarchy.
    pub bvh: bool,
    /// Coloring scheme applied to rigid body shapes.
    pub color_mode: DebugColorMode,
    /// Rendering style (wireframe, solid, or both) applied to body and sensor shapes.
    pub shape_mode: DebugShapeMode,
    /// Body center-of-mass cross or triad markers.
    pub center_of_mass: bool,
    /// Linear velocity arrows originating at body centers of mass.
    pub velocities: bool,
    /// Joint angular arcs, prismatic rails, and swing-twist limit cones.
    pub joint_limits: bool,
    /// Contact normal and friction impulse arrows scaled by solved impulse.
    pub contact_impulses: bool,
    /// Bounds of mounted static streaming chunks.
    pub streaming_chunks: bool,
    /// Surface velocity arrows from the latest contact edits.
    pub surface_motion: bool,
    /// Color constraints by deterministic solver graph color instead of fixed layer colors.
    pub graph_colors: bool,
    /// Reduced-coordinate articulation link frames, parent-child bones, and joint axes.
    pub articulations: bool,
}
impl DebugDrawFlags {
    /// Draw every layer using the default [`DebugColorMode::MotionType`] palette and
    /// [`DebugShapeMode::SolidWithWireframe`].
    pub const ALL: Self = Self {
        bodies: true,
        sensors: true,
        joints: true,
        contacts: true,
        aabbs: true,
        bvh: true,
        color_mode: DebugColorMode::MotionType,
        shape_mode: DebugShapeMode::SolidWithWireframe,
        center_of_mass: true,
        velocities: true,
        joint_limits: true,
        contact_impulses: true,
        streaming_chunks: true,
        surface_motion: true,
        graph_colors: true,
        articulations: true,
    };
}
