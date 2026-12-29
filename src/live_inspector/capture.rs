use super::*;
use LiveInspectorGeometry as Geometry;
use baryx_foundation::error::PhysicsError;
#[cfg(feature = "3d")]
fn xyz(value: baryx_foundation::math::Vec3) -> [f32; 3] {
    [value.x, value.y, value.z]
}

#[cfg(feature = "3d")]
impl baryx_3d::DebugDraw3d for LiveInspectorFrame {
    fn line(&mut self, a: baryx_3d::Vec3, b: baryx_3d::Vec3, color: u32) {
        self.lines.push(LiveInspectorLine {
            a: xyz(a),
            b: xyz(b),
            color,
        });
    }
    fn point(&mut self, _: baryx_3d::Vec3, _: f32, _: u32) {}
}

#[cfg(feature = "2d")]
impl baryx_2d::DebugDraw2d for LiveInspectorFrame {
    fn line(&mut self, a: baryx_2d::Vec2, b: baryx_2d::Vec2, color: u32) {
        self.lines.push(LiveInspectorLine {
            a: xy(a),
            b: xy(b),
            color,
        });
    }

    fn point(&mut self, _: baryx_2d::Vec2, _: f32, _: u32) {}
}

impl LiveInspectorFrame {
    /// Append 2D debug lines in the same camera-relative XY plane as frame capture.
    #[cfg(feature = "2d")]
    pub fn push_debug_draw_2d<'a>(
        &mut self,
        world: impl Into<LiveInspectorWorld2d<'a>>,
        origin: DVec2,
        flags: baryx_2d::DebugDrawFlags,
    ) -> Result<(), PhysicsError> {
        if !origin.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        match world.into() {
            LiveInspectorWorld2d::Single(world) => {
                let origin = origin.sub_to_f32(DVec2::ZERO);
                if !origin.is_finite() {
                    return Err(PhysicsError::NonFinite);
                }
                world.debug_draw_relative_to(origin, flags, self);
            }
            #[cfg(feature = "f64-world")]
            LiveInspectorWorld2d::Hybrid(world) => {
                world.debug_draw_relative_to(origin, flags, self)
            }
        }
        Ok(())
    }

    /// Append fracture bonds using the same camera origin as frame capture.
    #[cfg(feature = "3d")]
    pub fn push_fracture_stress<P: baryx_3d::WorldPos3>(
        &mut self,
        world: &baryx_3d::World3dCore<P>,
        origin: baryx_foundation::math::DVec3,
        fracture: &baryx_3d::FractureSystem3d,
    ) {
        fracture.debug_draw(world, origin, self);
    }
}

fn count(n: usize) -> u32 {
    n.min(u32::MAX as usize) as u32
}

#[cfg(feature = "2d")]
use baryx_foundation::math::{DVec2, Rot2, Vec2, atan2, sin_cos};
#[cfg(feature = "2d")]
fn xy(v: Vec2) -> [f32; 3] {
    [v.x, v.y, 0.]
}
#[cfg(feature = "2d")]
fn orientation(q: Rot2) -> [f32; 4] {
    let (z, w) = sin_cos(atan2(q.sin, q.cos) * 0.5);
    [0., 0., z, w]
}

/// Reusable shape bounds indexed by live body slot.
#[cfg(feature = "2d")]
#[derive(Default)]
pub struct LiveInspectorScratch2d {
    bounds: Vec<Option<baryx_foundation::math::Aabb2>>,
}

/// Source of authoritative world coordinates for shared 2D capture.
///
/// Downstream matches must include a fallback arm even with only the single
/// precision feature enabled. This keeps them valid if another dependency
/// later enables hybrid worlds.
///
/// ```compile_fail,E0004
/// use baryx::live_inspector::LiveInspectorWorld2d;
/// fn check(source: LiveInspectorWorld2d<'_>) {
///     match source {
///         LiveInspectorWorld2d::Single(_) => (),
///         #[cfg(feature = "f64-world")]
///         LiveInspectorWorld2d::Hybrid(_) => (),
///     }
/// }
/// ```
#[cfg(feature = "2d")]
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum LiveInspectorWorld2d<'a> {
    /// Single-precision source.
    Single(&'a baryx_2d::World2d),
    #[cfg(feature = "f64-world")]
    /// Hybrid double-precision source.
    Hybrid(&'a baryx_2d::World2dF64),
}
#[cfg(feature = "2d")]
impl<'a> From<&'a baryx_2d::World2d> for LiveInspectorWorld2d<'a> {
    fn from(w: &'a baryx_2d::World2d) -> Self {
        Self::Single(w)
    }
}
#[cfg(all(feature = "2d", feature = "f64-world"))]
impl<'a> From<&'a baryx_2d::World2dF64> for LiveInspectorWorld2d<'a> {
    fn from(w: &'a baryx_2d::World2dF64) -> Self {
        Self::Hybrid(w)
    }
}

/// Capture a single-precision 2D world at the zero origin.
#[cfg(feature = "2d")]
pub fn capture_live_frame_2d(
    world: &baryx_2d::World2d,
    label: &str,
    fixed_dt: f32,
) -> Result<LiveInspectorFrame, PhysicsError> {
    try_capture_live_frame_2d_relative(world, DVec2::ZERO, label, fixed_dt)
}

/// Project a 2D world about a finite camera origin before narrowing to f32.
#[cfg(feature = "2d")]
pub fn try_capture_live_frame_2d_relative<'a>(
    world: impl Into<LiveInspectorWorld2d<'a>>,
    origin: DVec2,
    label: &str,
    fixed_dt: f32,
) -> Result<LiveInspectorFrame, PhysicsError> {
    let mut frame = LiveInspectorFrame::default();
    capture_live_frame_2d_into(
        world,
        origin,
        label,
        fixed_dt,
        &mut LiveInspectorScratch2d::default(),
        &mut frame,
    )?;
    Ok(frame)
}

/// Capture a hybrid world using its authoritative double-precision poses.
#[cfg(all(feature = "2d", feature = "f64-world"))]
pub fn capture_live_frame_2d_f64(
    world: &baryx_2d::World2dF64,
    origin: DVec2,
    label: &str,
    fixed_dt: f32,
) -> Result<LiveInspectorFrame, PhysicsError> {
    try_capture_live_frame_2d_relative(world, origin, label, fixed_dt)
}

/// Refill a 2D frame, reusing all capacities. Validation and digest errors
/// leave the previous frame intact. Accepts references to either 2D world.
#[cfg(feature = "2d")]
pub fn capture_live_frame_2d_into<'a>(
    world: impl Into<LiveInspectorWorld2d<'a>>,
    origin: DVec2,
    label: &str,
    fixed_dt: f32,
    scratch: &mut LiveInspectorScratch2d,
    out: &mut LiveInspectorFrame,
) -> Result<(), PhysicsError> {
    use baryx_core::rollback::DigestMode::ExactInternal;
    if !origin.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    let source = world.into();
    out.digest = match source {
        LiveInspectorWorld2d::Single(w) => w.canonical_digest(ExactInternal)?,
        #[cfg(feature = "f64-world")]
        LiveInspectorWorld2d::Hybrid(w) => w.canonical_digest(ExactInternal)?,
    };
    fill_2d(source, origin, label, fixed_dt, scratch, out);
    Ok(())
}

#[cfg(feature = "2d")]
fn fill_2d(
    source: LiveInspectorWorld2d<'_>,
    origin: DVec2,
    label: &str,
    fixed_dt: f32,
    scratch: &mut LiveInspectorScratch2d,
    out: &mut LiveInspectorFrame,
) {
    match source {
        LiveInspectorWorld2d::Single(w) => fill_world_2d(w, origin, label, fixed_dt, scratch, out),
        #[cfg(feature = "f64-world")]
        LiveInspectorWorld2d::Hybrid(w) => fill_world_2d(w, origin, label, fixed_dt, scratch, out),
    }
}
#[cfg(feature = "2d")]
fn fill_world_2d<P: baryx_2d::WorldPos2>(
    world: &baryx_2d::World2dCore<P>,
    origin: DVec2,
    label: &str,
    fixed_dt: f32,
    scratch: &mut LiveInspectorScratch2d,
    out: &mut LiveInspectorFrame,
) {
    use baryx_2d::Shape2d;
    use baryx_core::solver_sets::BodyType;
    use baryx_foundation::math::max_f32;
    let local_origin = world.local_origin();
    let hybrid = P::DOUBLE;
    let stats = world.stats();
    let prof = world.step_profile();
    out.v = LIVE_INSPECTOR_PROTOCOL_VERSION;
    out.dim = 2;
    out.origin = [origin.x, origin.y, 0.];
    out.is_f64 = hybrid;
    out.tick = world.step_index();
    out.label.clear();
    out.label.push_str(label);
    out.fixed_dt = fixed_dt;
    out.profile = LiveInspectorProfile {
        broadphase_us: prof.broadphase_ns().saturating_add(prof.republish_ns()) / 1_000,
        narrowphase_us: prof.narrowphase_ns() / 1_000,
        solver_us: prof.solver_ns() / 1_000,
        total_us: prof.total_ns() / 1_000,
    };
    out.stats = LiveInspectorStats {
        bodies: count(stats.body_count),
        awake: count(stats.awake_dynamic_body_count),
        sleeping: count(stats.sleeping_dynamic_body_count),
        contacts: count(stats.contact_point_count),
        joints: count(stats.joint_count),
    };
    out.telemetry.awake_islands = count(stats.awake_island_count);
    out.telemetry.sleeping_islands = count(stats.sleeping_island_count);
    out.telemetry.extensions.clear();
    out.telemetry.profile = None;
    out.lines.clear();
    out.chunks.clear();
    out.shapes.clear();
    scratch.bounds.clear();
    world.visit_shapes(|id, owner, desc| {
        let geometry = match desc.shape.primitive() {
            Shape2d::Circle(v) => Geometry::Ball {
                center: xy(v.center),
                radius: v.radius,
            },
            Shape2d::Box(v) => Geometry::Box {
                half_extents: xy(v.half_extents),
            },
            Shape2d::Capsule(v) => Geometry::Capsule {
                a: xy(v.a),
                b: xy(v.b),
                radius_a: v.radius,
                radius_b: v.radius,
            },
            Shape2d::Segment(v) => Geometry::Segment {
                a: xy(v.a),
                b: xy(v.b),
                chain: false,
            },
            Shape2d::ChainSegment(v) => Geometry::Segment {
                a: xy(v.a),
                b: xy(v.b),
                chain: true,
            },
            Shape2d::Polygon(v) => Geometry::Convex {
                vertices: count(v.vertices().len()),
            },
            Shape2d::Scaled(_) => return,
        };
        let tf = desc.local_transform;
        out.shapes.push(LiveInspectorShape {
            id: id.raw(),
            body_id: owner.raw(),
            pos: xy(tf.p),
            rot: orientation(tf.q),
            geometry,
        });
        let i = owner.index as usize;
        if i >= scratch.bounds.len() {
            scratch.bounds.resize(i + 1, None);
        }
        let aabb = desc.shape.compute_aabb(tf);
        if aabb.min.is_finite()
            && aabb.max.is_finite()
            && aabb.max.x >= aabb.min.x
            && aabb.max.y >= aabb.min.y
        {
            scratch.bounds[i] = Some(scratch.bounds[i].map_or(aabb, |b| b.union(aabb)));
        }
    });
    out.world_positions.clear();
    out.bodies.clear();
    out.bodies.reserve(stats.body_count);
    world.visit_bodies(|id, tf| {
        let (p, rotation) = P::pose_parts(tf);
        let pos = p.to_dvec2();
        let com = world
            .body_mobility_world(id)
            .map_or(pos, |v| v.0.to_dvec2());
        if hybrid {
            out.world_positions.push([pos.x, pos.y, 0.]);
        }
        let relative = xy(pos.sub_to_f32(origin));
        let (half_extents, local_center) =
            if let Some(Some(b)) = scratch.bounds.get(id.index as usize) {
                let half = (b.max - b.min) * 0.5;
                (
                    [max_f32(half.x, 0.02), max_f32(half.y, 0.02), 0.1],
                    xy((b.min + b.max) * 0.5),
                )
            } else {
                ([0.25, 0.25, 0.1], [0.0; 3])
            };
        let local_com = xy(rotation.inv_rotate(com.sub_to_f32(pos)));
        let kind = match world.body_type(id).unwrap_or(BodyType::Static) {
            BodyType::Static => 0,
            BodyType::Kinematic => 1,
            BodyType::Dynamic => 2,
        };
        out.bodies.push(LiveInspectorBody {
            id: id.raw(),
            kind,
            awake: world.is_body_awake(id).unwrap_or(false),
            pos: relative,
            rot: orientation(rotation),
            vel: xy(world.body_velocity(id).map_or(Vec2::ZERO, |v| v.0)),
            half_extents,
            local_center,
            local_com,
        });
    });
    // Both visitors enumerate live slots in ascending raw ID order. Keep the
    // exact baseline and the projected bodies in that same order.
    debug_assert!(out.bodies.windows(2).all(|pair| pair[0].id < pair[1].id));
    out.contacts.clear();
    out.contacts.reserve(stats.contact_point_count);
    world.visit_contact_manifolds(|_, _, m| {
        for p in m.points() {
            out.contacts.push(LiveInspectorContact {
                point: xy(local_origin.offset(p.point).sub_to_f32(origin)),
                normal: xy(m.normal),
                normal_impulse: p.normal_impulse,
            });
        }
    });
}
/// Captures a [`LiveInspectorFrame`] from a 3D [`baryx_3d::World3dCore<P>`] projected relative to
/// `origin` (`m`) in `f64` before narrowing to `f32` for JSON transport.
///
/// Body positions, shape centers, and centers of mass are reported relative to `origin` in meters
/// (`m`), and linear velocities in meters per second (`m/s`).
///
/// # Errors
///
/// Returns [`baryx_foundation::error::PhysicsError::NonFinite`] if `origin` is non-finite, or
/// propagates digest computation errors.
#[cfg(feature = "3d")]
pub fn capture_live_frame_3d_relative<P: baryx_3d::WorldPos3>(
    world: &baryx_3d::World3dCore<P>,
    origin: baryx_foundation::math::DVec3,
    label: &str,
    fixed_dt: f32,
) -> Result<LiveInspectorFrame, baryx_foundation::error::PhysicsError> {
    let mut frame = LiveInspectorFrame::default();
    capture_live_frame_3d_into(
        world,
        origin,
        label,
        fixed_dt,
        &mut LiveInspectorScratch::default(),
        &mut frame,
    )?;
    Ok(frame)
}

/// Reusable per-body bounds and half-space flags for 3D frame capture.
#[cfg(feature = "3d")]
#[derive(Default)]
pub struct LiveInspectorScratch {
    bounds: Vec<(Option<baryx_foundation::math::Aabb3>, bool)>,
}

/// Capture a fresh frame, clearing prior overlays and reusing all warmed buffers.
/// Returns a validation or digest error before modifying the output.
#[cfg(feature = "3d")]
pub fn capture_live_frame_3d_into<P: baryx_3d::WorldPos3>(
    world: &baryx_3d::World3dCore<P>,
    origin: baryx_foundation::math::DVec3,
    label: &str,
    fixed_dt: f32,
    scratch: &mut LiveInspectorScratch,
    out_frame: &mut LiveInspectorFrame,
) -> Result<(), baryx_foundation::error::PhysicsError> {
    use baryx_3d::Shape3d;
    use baryx_core::rollback::DigestMode;
    use baryx_core::solver_sets::BodyType;

    use baryx_foundation::math::{Aabb3, Vec3, max_f32};

    if !origin.is_finite() {
        return Err(PhysicsError::NonFinite);
    }

    let digest = world.state_digest(DigestMode::ExactInternal)?;
    let prof = world.step_profile();
    let stats = world.stats();

    scratch.bounds.clear();
    out_frame.origin = [origin.x, origin.y, origin.z];
    out_frame.is_f64 = P::IS_F64;
    out_frame.telemetry.profile = Some(prof.nanos);
    out_frame.telemetry.awake_islands = count(stats.awake_island_count);
    out_frame.telemetry.sleeping_islands = count(stats.sleeping_island_count);
    out_frame.telemetry.extensions.clear();
    out_frame.shapes.clear();
    world.visit_shapes(|id, owner, desc| {
        let geometry = match desc.shape.baked() {
            Shape3d::Sphere(v) => Geometry::Ball {
                center: xyz(v.center),
                radius: v.radius,
            },
            Shape3d::Box(v) => Geometry::Box {
                half_extents: xyz(v.half_extents),
            },
            Shape3d::Capsule(v) => Geometry::Capsule {
                a: xyz(v.a),
                b: xyz(v.b),
                radius_a: v.radius,
                radius_b: v.radius,
            },
            Shape3d::TaperedCapsule(v) => Geometry::Capsule {
                a: xyz(v.a),
                b: xyz(v.b),
                radius_a: v.radius_a,
                radius_b: v.radius_b,
            },
            Shape3d::Cylinder(v) => Geometry::Cylinder {
                half_height: v.half_height,
                top_radius: v.radius,
                bottom_radius: v.radius,
            },
            Shape3d::TaperedCylinder(v) if v.convex_radius != 0. => {
                Geometry::RoundedTaperedCylinder {
                    half_height: v.half_height,
                    top_radius: v.top_radius,
                    bottom_radius: v.bottom_radius,
                    convex_radius: v.convex_radius,
                }
            }
            Shape3d::TaperedCylinder(v) => Geometry::Cylinder {
                half_height: v.half_height,
                top_radius: v.top_radius,
                bottom_radius: v.bottom_radius,
            },
            Shape3d::ConvexHull(v) => Geometry::Convex {
                vertices: count(v.vertices().len()),
            },
            Shape3d::TriMesh(v) => Geometry::Mesh {
                vertices: count(v.vertices().len()),
                triangles: count(v.indices().len()),
            },
            Shape3d::HeightField(v) => Geometry::HeightField {
                rows: v.rows(),
                cols: v.cols(),
            },
            Shape3d::Voxels(v) => Geometry::Voxels {
                dims: v.dims(),
                voxel_size: xyz(v.voxel_size()),
            },
            Shape3d::HalfSpace(v) => Geometry::HalfSpace {
                normal: xyz(v.normal),
                offset: v.offset,
            },
            Shape3d::Empty(_) => Geometry::Empty,
            Shape3d::Scaled(_) | Shape3d::OffsetCenterOfMass(_) => return,
        };
        let tf = desc.local_transform;
        out_frame.shapes.push(LiveInspectorShape {
            id: id.raw(),
            body_id: owner.raw(),
            pos: xyz(tf.p),
            rot: [tf.q.x, tf.q.y, tf.q.z, tf.q.w],
            geometry,
        });
        let index = owner.index as usize;
        if index >= scratch.bounds.len() {
            scratch.bounds.resize(index + 1, (None, false));
        }
        let (bounds, halfspace) = &mut scratch.bounds[index];
        if matches!(desc.shape.baked(), Shape3d::HalfSpace(_)) {
            *halfspace = true;
            return;
        }
        let aabb = desc.shape.compute_aabb(desc.local_transform);
        if aabb.min.x.is_finite()
            && aabb.min.y.is_finite()
            && aabb.min.z.is_finite()
            && aabb.max.x.is_finite()
            && aabb.max.y.is_finite()
            && aabb.max.z.is_finite()
            && aabb.max.x >= aabb.min.x
            && aabb.max.y >= aabb.min.y
            && aabb.max.z >= aabb.min.z
        {
            *bounds = Some(bounds.map_or(aabb, |previous| previous.union(aabb)));
        }
    });

    let bodies = &mut out_frame.bodies;
    out_frame.world_positions.clear();
    bodies.clear();
    bodies.reserve(stats.body_count);
    world.visit_bodies(|id, pose| {
        let kind = match world.body_type(id).unwrap_or(BodyType::Static) {
            BodyType::Static => 0u8,
            BodyType::Kinematic => 1u8,
            BodyType::Dynamic => 2u8,
        };
        let awake = world.is_body_awake(id).unwrap_or(false);
        let (lin, _) = world.body_velocity(id).unwrap_or((Vec3::ZERO, Vec3::ZERO));
        let pos_d = pose.p.to_dvec3();
        if P::IS_F64 {
            out_frame.world_positions.push([pos_d.x, pos_d.y, pos_d.z]);
        }
        let rel_p = pos_d.sub_to_f32(origin);
        let (half_extents, local_center) = match scratch
            .bounds
            .get(id.index as usize)
            .copied()
            .unwrap_or_default()
        {
            (Some(b), _) => {
                let local_mid = (b.min + b.max) * 0.5;
                (
                    [
                        max_f32((b.max.x - b.min.x) * 0.5, 0.02),
                        max_f32((b.max.y - b.min.y) * 0.5, 0.02),
                        max_f32((b.max.z - b.min.z) * 0.5, 0.02),
                    ],
                    [local_mid.x, local_mid.y, local_mid.z],
                )
            }
            (None, true) => ([20.0, 0.1, 20.0], [0.0; 3]),
            (None, false) => ([0.25, 0.25, 0.25], [0.0; 3]),
        };
        let com_d = world
            .body_mobility_world(id)
            .map_or(pos_d, |(com, _, _)| com.to_dvec3());
        let local_com = pose.q.inv_rotate(com_d.sub_to_f32(pos_d));
        bodies.push(LiveInspectorBody {
            id: id.raw(),
            kind,
            awake,
            pos: [rel_p.x, rel_p.y, rel_p.z],
            rot: [pose.q.x, pose.q.y, pose.q.z, pose.q.w],
            vel: [lin.x, lin.y, lin.z],
            half_extents,
            local_center,
            local_com: [local_com.x, local_com.y, local_com.z],
        });
    });
    // Both visitors enumerate live slots in ascending raw ID order. Keep the
    // exact baseline and the projected bodies in that same order.
    debug_assert!(bodies.windows(2).all(|pair| pair[0].id < pair[1].id));
    let contacts = &mut out_frame.contacts;
    contacts.clear();
    contacts.reserve(stats.contact_point_count);
    world.visit_relative_contacts(origin, |_, _, manifold| {
        for point in manifold.points() {
            contacts.push(LiveInspectorContact {
                point: xyz(point.point),
                normal: xyz(manifold.normal),
                normal_impulse: point.normal_impulse,
            });
        }
    });
    let chunks = &mut out_frame.chunks;
    chunks.clear();
    chunks.reserve(stats.static_chunk_count);
    world.visit_static_chunks(|_, chunk| {
        let bounds = Aabb3::from_f64_offset(chunk.tree.root_bounds(), chunk.origin - origin);
        chunks.push(LiveInspectorChunk {
            min: xyz(bounds.min),
            max: xyz(bounds.max),
        });
    });
    out_frame.lines.clear();
    out_frame.label.clear();
    out_frame.label.push_str(label);
    out_frame.v = LIVE_INSPECTOR_PROTOCOL_VERSION;
    out_frame.dim = 3;
    out_frame.tick = world.step_index();
    out_frame.digest = digest;
    out_frame.fixed_dt = fixed_dt;
    out_frame.profile = LiveInspectorProfile {
        broadphase_us: prof.broadphase_ns().saturating_add(prof.republish_ns()) / 1_000,
        narrowphase_us: prof.narrowphase_ns() / 1_000,
        solver_us: prof.solver_ns() / 1_000,
        total_us: prof.total_ns() / 1_000,
    };
    out_frame.stats = LiveInspectorStats {
        bodies: stats.body_count.min(u32::MAX as usize) as u32,
        awake: stats.awake_dynamic_body_count.min(u32::MAX as usize) as u32,
        sleeping: stats.sleeping_dynamic_body_count.min(u32::MAX as usize) as u32,
        contacts: stats.contact_point_count.min(u32::MAX as usize) as u32,
        joints: stats.joint_count.min(u32::MAX as usize) as u32,
    };
    Ok(())
}

/// Captures a [`LiveInspectorFrame`] from a 3D [`baryx_3d::World3d`].
///
/// Body positions, shape centers, and centers of mass are reported in meters (`m`) and linear
/// velocities in meters per second (`m/s`).
///
/// # Errors
///
/// Propagates [`baryx_foundation::error::PhysicsError`] if computing the canonical world digest
/// fails.
#[cfg(feature = "3d")]
pub fn capture_live_frame_3d(
    world: &baryx_3d::World3d,
    label: &str,
    fixed_dt: f32,
) -> Result<LiveInspectorFrame, baryx_foundation::error::PhysicsError> {
    capture_live_frame_3d_relative(world, baryx_foundation::math::DVec3::ZERO, label, fixed_dt)
}

/// Captures a [`LiveInspectorFrame`] from a hybrid double-precision [`baryx_3d::World3dF64`]
/// projected relative to `origin` (`m`).
///
/// # Errors
///
/// Returns [`baryx_foundation::error::PhysicsError::NonFinite`] if `origin` is non-finite, or
/// propagates digest computation errors.
#[cfg(all(feature = "3d", feature = "f64-world"))]
pub fn capture_live_frame_3d_f64(
    world: &baryx_3d::World3dF64,
    origin: baryx_foundation::math::DVec3,
    label: &str,
    fixed_dt: f32,
) -> Result<LiveInspectorFrame, baryx_foundation::error::PhysicsError> {
    capture_live_frame_3d_relative(world, origin, label, fixed_dt)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "2d")]
    #[test]
    fn relative_capture_subtracts_camera_before_narrowing() {
        use baryx_2d::{BodyDesc2d, Box2d, Shape2d, ShapeDesc2d, World2d};
        use baryx_foundation::math::{DVec2, Vec2};
        let mut world = World2d::new();
        let body = world
            .create_body(BodyDesc2d::static_at(Vec2::new(1.0e8, 4.)))
            .unwrap();
        let mut shape = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap()));
        shape.local_transform.p = Vec2::X * 0.5;
        world.attach_shape(body, shape).unwrap();
        let frame = try_capture_live_frame_2d_relative(
            &world,
            DVec2::new(1.0e8 + 0.25, 2.),
            "relative",
            0.01,
        )
        .unwrap();
        assert_eq!(frame.bodies[0].pos, [-0.25, 2., 0.]);
        assert_eq!(frame.bodies[0].local_center, [0.5, 0., 0.]);
        assert_eq!(frame.bodies[0].center(), [0.25, 2., 0.]);
        assert_eq!(
            capture_live_frame_2d(&world, "zero", 0.01).unwrap(),
            try_capture_live_frame_2d_relative(&world, DVec2::ZERO, "zero", 0.01).unwrap()
        );
    }

    #[cfg(all(feature = "2d", feature = "f64-world"))]
    #[test]
    fn capture_live_frame_2d_f64_preserves_precision_relative_to_large_origin() {
        use baryx_2d::{BodyDesc2d, Box2d, Rot2, Shape2d, ShapeDesc2d, World2dF64};

        use baryx_foundation::math::{DVec2, Vec2, abs_f32};

        let origin = DVec2::new(10_000_000.0, -25_000_000.0);
        let mut world = World2dF64::new();
        let mut bdesc = BodyDesc2d::dynamic_at(Vec2::ZERO);
        bdesc.rotation = Rot2::from_radians(core::f32::consts::FRAC_PI_2);
        let id = world
            .create_body_f64(origin + DVec2::new(2.0, 1.0), bdesc)
            .unwrap();
        let mut sdesc =
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.25)).unwrap()));
        sdesc.local_transform.p = Vec2::new(1.0, 0.0);
        world.attach_shape(id, sdesc).unwrap();
        world
            .set_body_mass_properties(id, 2.0, Vec2::new(0.0, 2.0), 1.0)
            .unwrap();

        assert_eq!(
            capture_live_frame_2d_f64(&world, DVec2::new(f64::NAN, 0.0), "bad", 1.0 / 60.0),
            Err(PhysicsError::NonFinite)
        );

        let frame = capture_live_frame_2d_f64(&world, origin, "f64-2d", 1.0 / 60.0).unwrap();
        assert_eq!(frame.dim, 2);
        assert_eq!(frame.bodies.len(), 1);
        let b = frame.bodies[0];
        assert!(abs_f32(b.pos[0] - 2.0) < 1e-4);
        assert!(abs_f32(b.pos[1] - 1.0) < 1e-4);
        assert!(abs_f32(b.local_center[0] - 1.0) < 1e-4);
        assert!(abs_f32(b.local_center[1]) < 1e-4);
        assert!(abs_f32(b.local_com[0]) < 1e-4);
        assert!(abs_f32(b.local_com[1] - 2.0) < 1e-4);
        // Local (1, 0) rotated +90 deg = (0, 1) -> relative center (2, 2, 0).
        let center = b.center();
        assert!(abs_f32(center[0] - 2.0) < 1e-4);
        assert!(abs_f32(center[1] - 2.0) < 1e-4);
        // Local COM (0, 2) rotated +90 deg = (-2, 0) -> relative com (0, 1, 0).
        let com = b.com();
        assert!(abs_f32(com[0] - 0.0) < 1e-4);
        assert!(abs_f32(com[1] - 1.0) < 1e-4);
    }

    #[cfg(all(feature = "3d", feature = "f64-world"))]
    #[test]
    fn capture_live_frame_3d_f64_preserves_precision_relative_to_large_origin() {
        use alloc::sync::Arc;
        use baryx_3d::{
            BodyDesc3d, Box3d, OffsetCenterOfMassShape3d, Shape3d, ShapeDesc3d, World3dF64,
        };

        use baryx_foundation::math::{DVec3, Quat, Vec3, abs_f32};

        let origin = DVec3::new(10_000_000.0, -5_000_000.0, 25_000_000.0);
        let mut world = World3dF64::new();
        let mut bdesc = BodyDesc3d::dynamic_at(origin + DVec3::new(3.0, 4.0, 5.0));
        bdesc.rotation = Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2);
        let id = world.create_body(bdesc).unwrap();
        let ocom = Shape3d::OffsetCenterOfMass(Arc::new(
            OffsetCenterOfMassShape3d::try_new(
                Arc::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
                Vec3::new(0.0, -0.5, 0.0),
            )
            .unwrap(),
        ));
        let mut sdesc = ShapeDesc3d::new(ocom);
        sdesc.local_transform.p = Vec3::new(1.0, 0.0, 0.0);
        world.attach_shape(id, sdesc).unwrap();

        assert_eq!(
            capture_live_frame_3d_f64(
                &world,
                DVec3::new(f64::INFINITY, 0.0, 0.0),
                "bad",
                1.0 / 60.0
            ),
            Err(PhysicsError::NonFinite)
        );

        let frame = capture_live_frame_3d_f64(&world, origin, "f64-3d", 1.0 / 60.0).unwrap();
        assert_eq!(frame.dim, 3);
        assert_eq!(frame.bodies.len(), 1);
        let b = frame.bodies[0];
        assert!(abs_f32(b.pos[0] - 3.0) < 1e-4);
        assert!(abs_f32(b.pos[1] - 4.0) < 1e-4);
        assert!(abs_f32(b.pos[2] - 5.0) < 1e-4);
        assert!(abs_f32(b.local_center[0] - 1.0) < 1e-4);
        assert!(abs_f32(b.local_center[1]) < 1e-4);
        assert!(abs_f32(b.local_center[2]) < 1e-4);
        assert!(abs_f32(b.local_com[0] - 1.0) < 1e-4);
        assert!(abs_f32(b.local_com[1] + 0.5) < 1e-4);
        assert!(abs_f32(b.local_com[2]) < 1e-4);
        // Local (1, 0, 0) rotated +90 deg around Y = (0, 0, -1) -> relative center (3, 4, 4).
        let center = b.center();
        assert!(abs_f32(center[0] - 3.0) < 1e-4);
        assert!(abs_f32(center[1] - 4.0) < 1e-4);
        assert!(abs_f32(center[2] - 4.0) < 1e-4);
        // True COM includes OffsetCenterOfMass (-0.5 on Y) -> (3, 3.5, 4).
        let com = b.com();
        assert!(abs_f32(com[0] - 3.0) < 1e-4);
        assert!(abs_f32(com[1] - 3.5) < 1e-4);
        assert!(abs_f32(com[2] - 4.0) < 1e-4);
    }
}
