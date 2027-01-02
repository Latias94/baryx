//! Fixed-tick physics sandbox.
mod car2d;
mod draw;
mod live_inspector;
mod replayer;
mod scenes;
mod tumbler;
mod vrm_bridge;
use baryx::foundation::hash::CanonicalHasher;
use baryx_2d::Vec2;
use baryx_3d::{
    BodyType, DebugColorMode, DebugDrawFlags, DebugShapeMode, DigestMode, InlineScheduler,
    PhysicsError, RollbackParticipant, Vec3,
};
use car2d::Car2d;
use draw::Geometry;
use scenes::{SceneId, Space, SpaceActivity};
use std::cell::RefCell;
use tumbler::Tumbler;
use verim::math::{clamp_f32, max_f32, sin_cos};

type Res<T = ()> = Result<T, PhysicsError>;
const DT: f32 = 1. / 60.;
enum Scene {
    Plane(Box<Tumbler>),
    Car2d(Box<Car2d>),
    Space(Box<Space>),
}
struct Demo {
    id: SceneId,
    scene: Scene,
    tick: u32,
    saved: Option<u32>,
    digest: Option<[u8; 32]>,
    stats: Option<WorldSummary>,
    telemetry: Option<TelemetrySnapshot>,
    geometry: Geometry,
    camera: [f32; 3],
}

#[derive(Clone, Copy, Default)]
struct WorldSummary {
    awake: u32,
    sleeping: u32,
    islands: u32,
    contacts: u32,
}

impl Demo {
    /// Deepest active rigid contact in meters. Speculative gaps contribute zero.
    pub fn telemetry_max_penetration(&self) -> f32 {
        let mut depth = 0.0_f32;
        let mut sample = |separation: f32| {
            if separation.is_finite() && -separation > depth {
                depth = -separation;
            }
        };
        let mut visit_2d = |world: &baryx_2d::World2d| {
            world.visit_contact_manifolds(|_, _, patch| {
                for point in patch.points() {
                    sample(point.separation);
                }
            });
        };
        match &self.scene {
            Scene::Plane(t) => visit_2d(&t.world),
            Scene::Car2d(c) => visit_2d(&c.world),
            Scene::Space(s) => s.world.visit_contact_manifolds(|_, _, patch| {
                for point in patch.points() {
                    sample(point.separation);
                }
            }),
        }
        depth
    }

    fn count(&self) -> usize {
        match &self.scene {
            Scene::Plane(t) => t.world.body_count(),
            Scene::Car2d(c) => c.world.body_count(),
            Scene::Space(s) => s.world.body_count(),
        }
    }
    fn stats(&mut self) -> WorldSummary {
        if let Some(stats) = self.stats {
            return stats;
        }
        let stats = self.sample_stats();
        self.stats = Some(stats);
        stats
    }

    fn telemetry(&mut self) -> TelemetrySnapshot {
        if let Some(telemetry) = self.telemetry {
            return telemetry;
        }
        let telemetry = sample_telemetry(self);
        self.telemetry = Some(telemetry);
        telemetry
    }

    fn sample_stats(&self) -> WorldSummary {
        match &self.scene {
            Scene::Plane(t) => {
                let s = t.world.stats();
                WorldSummary {
                    awake: s.awake_dynamic_body_count as u32,
                    sleeping: s.sleeping_dynamic_body_count as u32,
                    islands: (s.awake_island_count + s.sleeping_island_count) as u32,
                    contacts: s.contact_point_count as u32,
                }
            }
            Scene::Car2d(c) => {
                let s = c.world.stats();
                WorldSummary {
                    awake: s.awake_dynamic_body_count as u32,
                    sleeping: s.sleeping_dynamic_body_count as u32,
                    islands: (s.awake_island_count + s.sleeping_island_count) as u32,
                    contacts: s.contact_point_count as u32,
                }
            }
            Scene::Space(s) => {
                let s = s.world.stats();
                WorldSummary {
                    awake: s.awake_dynamic_body_count as u32,
                    sleeping: s.sleeping_dynamic_body_count as u32,
                    islands: (s.awake_island_count + s.sleeping_island_count) as u32,
                    contacts: s.contact_point_count as u32,
                }
            }
        }
    }
    fn digest(&mut self) -> Res<[u8; 32]> {
        if let Some(d) = self.digest {
            return Ok(d);
        }
        let bytes = match &self.scene {
            Scene::Plane(t) => t.world.state_digest(DigestMode::ExactInternal)?,
            Scene::Car2d(c) => c.digest()?,
            Scene::Space(s) => {
                let world = s.world.state_digest(DigestMode::ExactInternal)?;
                let domain = match &s.activity {
                    SpaceActivity::Walker(_) => "baryx.playground.walker.v1",
                    SpaceActivity::Vehicle(_) => "baryx.playground.vehicle.v1",
                    SpaceActivity::Areas(_) => "baryx.playground.areas.v1",
                    SpaceActivity::Cable(_) => "baryx.playground.cable.v1",
                    SpaceActivity::Tracked(_) => "baryx.playground.tracked.v1",
                    SpaceActivity::Cloth { .. } => "baryx.playground.cloth.v1",
                    SpaceActivity::Ragdoll { .. } => "baryx.playground.ragdoll.v1",
                    SpaceActivity::Rigid if s.scene == SceneId::StressCitadel => {
                        "baryx.playground.stress.v1"
                    }
                    _ => {
                        self.digest = Some(world);
                        return Ok(world);
                    }
                };
                let mut h = CanonicalHasher::new(domain);
                for chunk in world.as_chunks::<4>().0 {
                    h.push_u32(u32::from_le_bytes(*chunk));
                }
                match &s.activity {
                    SpaceActivity::Walker(w) => w.actor.encode_deterministic(&mut h),
                    SpaceActivity::Vehicle(v) => {
                        h.push_u32(u32::from(v.phase));
                        h.push_u32(u32::from(v.brake_ticks));
                    }
                    SpaceActivity::Areas(a) => h.push_u32(u32::from(a.inverted)),
                    SpaceActivity::Cable(c) => h.push_u32(u32::from(c.reel_in)),
                    SpaceActivity::Tracked(t) => {
                        h.push_u32(u32::from(t.dir > 0));
                        h.push_u32(u32::from(t.pivot));
                        h.push_u32(u32::from(t.brake_ticks));
                    }
                    SpaceActivity::Cloth { controller, .. } => {
                        controller.encode_deterministic(&mut h)
                    }
                    SpaceActivity::Ragdoll { pool, .. } => pool.encode_deterministic(&mut h),
                    _ => h.push_u32(s.stress_wave_seq),
                }
                h.finalize()
            }
        };
        self.digest = Some(bytes);
        Ok(bytes)
    }
}

// One single-threaded module instance per canvas. No borrowed memory crosses calls.
thread_local! {static STATE: RefCell<Option<Demo>> = const {RefCell::new(None)};}
fn read<T: Default>(f: impl FnOnce(&mut Demo) -> T) -> T {
    STATE.with_borrow_mut(|state| state.as_mut().map(f).unwrap_or_default())
}
// Mutations return 1 on success. Missing scenes and rejected commands return 0.
fn edit(f: impl FnOnce(&mut Demo) -> Res) -> u32 {
    read(|d| {
        d.digest = None;
        d.stats = None;
        d.telemetry = None;
        u32::from(f(d).is_ok())
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn init_scene(id: u32) -> u32 {
    let Some(id) = SceneId::from_raw(id) else {
        return 0;
    };
    let scene = match id {
        SceneId::Tumbler => Tumbler::new().map(Box::new).map(Scene::Plane),
        SceneId::SuspensionCar => Car2d::new().map(Box::new).map(Scene::Car2d),
        _ => Space::new(id).map(Box::new).map(Scene::Space),
    };
    let Ok(scene) = scene else { return 0 };
    STATE.set(Some(Demo {
        id,
        scene,
        tick: 0,
        saved: None,
        digest: None,
        stats: None,
        telemetry: None,
        geometry: Geometry::default(),
        camera: [0., 0., 14.],
    }));
    1
}
#[unsafe(no_mangle)]
pub extern "C" fn reset_scene() -> u32 {
    init_scene(read(|d| d.id) as u32)
}
#[unsafe(no_mangle)]
pub extern "C" fn step_scene() -> u32 {
    edit(|d| {
        match &mut d.scene {
            Scene::Plane(t) => t.world.step_with_scheduler(DT, &InlineScheduler)?,
            Scene::Car2d(c) => c.step(d.tick)?,
            Scene::Space(s) => s.step(d.tick)?,
        }
        d.tick = d.tick.wrapping_add(1);
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn spawn_object(x: f32, y: f32) -> u32 {
    interact(x, y, false)
}
#[unsafe(no_mangle)]
pub extern "C" fn trigger_toolbar_spawn() -> u32 {
    edit(|d| match &mut d.scene {
        Scene::Car2d(c) => c.explode_near_car(d.tick),
        _ => interact_inner(d, 0.0, 0.0, false),
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn excavate(x: f32, y: f32) -> u32 {
    interact(x, y, true)
}
fn interact(x: f32, y: f32, dig: bool) -> u32 {
    if !x.is_finite() || !y.is_finite() {
        return 0;
    }
    edit(|d| interact_inner(d, x, y, dig))
}
fn interact_inner(d: &mut Demo, x: f32, y: f32, dig: bool) -> Res {
    if dig && d.id != SceneId::VoxelTerrain {
        return Err(PhysicsError::InvalidParameter);
    }
    let body_cap = if d.id == SceneId::StressCitadel {
        360
    } else {
        160
    };
    if !dig
        && d.id != SceneId::AnimeCloth
        && d.id != SceneId::SuspensionCar
        && d.id != SceneId::CableCrane
        && d.count() >= body_cap
    {
        return Err(PhysicsError::CapacityExceeded);
    }
    let [yaw, pitch, dist] = d.camera;
    let (x, y) = (clamp_f32(x, -1., 1.), clamp_f32(y, -1., 1.));
    match &mut d.scene {
        Scene::Plane(t) => {
            // Keep even a capsule inside the frame at every rotor angle.
            let p = Vec2::new(x, y) * dist;
            t.spawn(p * (3.3 / max_f32(p.length(), 3.3)))
        }
        Scene::Car2d(c) => c.explode_at(x, y, dist, d.tick),
        Scene::Space(s) => {
            let (sy, cy) = sin_cos(yaw);
            let (sp, cp) = sin_cos(pitch);
            let dir = Vec3::new(-sy * cp, -sp, -cy * cp);
            let center = d.id.target_height();
            let target = Vec3::Y * center
                + (Vec3::new(cy, 0., -sy) * x + Vec3::new(-sy * sp, cp, -cy * sp) * y) * dist;
            let eye = Vec3::Y * center - dir * dist;
            let ray = target - eye;
            if dig {
                s.excavate(eye, ray.normalize_or_zero())
            } else if d.id.drop_at_pointer() {
                // Intersect the perspective ray with the horizontal drop surface.
                let hit = if ray.y < -0.001 && eye.y > center {
                    eye + ray * ((center - eye.y) / ray.y)
                } else {
                    target
                };
                s.launch(hit, dir, d.tick)
            } else {
                s.launch(
                    Vec3::new(target.x, max_f32(target.y, 0.6), target.z),
                    dir,
                    d.tick,
                )
            }
        }
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn toggle_pose() -> u32 {
    edit(|d| match &mut d.scene {
        Scene::Space(s) => s.toggle(d.tick),
        Scene::Car2d(c) => c.toggle_boost(),
        _ => Ok(()),
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn pose_active() -> u32 {
    read(|d| {
        u32::from(match &d.scene {
            Scene::Space(s) => s.active(),
            Scene::Car2d(c) => c.boost,
            Scene::Plane(_) => false,
        })
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn capture_snapshot() -> u32 {
    read(|d| {
        match &mut d.scene {
            Scene::Plane(t) => t.world.capture_snapshot(&mut t.snapshot),
            Scene::Car2d(c) => c.capture(),
            Scene::Space(s) => s.capture(),
        }
        d.saved = Some(d.tick);
        1
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn restore_snapshot() -> u32 {
    edit(|d| {
        let tick = d.saved.ok_or(PhysicsError::InvalidParameter)?;
        match &mut d.scene {
            Scene::Plane(t) => t.world.restore_snapshot(&t.snapshot)?,
            Scene::Car2d(c) => c.restore()?,
            Scene::Space(s) => s.restore()?,
        }
        d.tick = tick;
        Ok(())
    })
}
pub(crate) fn decode_debug_flags(flags: u32, is_2d: bool) -> DebugDrawFlags {
    let color_mode = match (flags >> 9) & 3 {
        1 => DebugColorMode::SleepState,
        2 => DebugColorMode::Island,
        3 => DebugColorMode::ShapeType,
        _ => DebugColorMode::MotionType,
    };
    let shape_mode = match (flags >> 11) & 3 {
        1 => {
            if is_2d {
                DebugShapeMode::SolidWithWireframe
            } else {
                DebugShapeMode::Solid
            }
        }
        2 => DebugShapeMode::SolidWithWireframe,
        _ => DebugShapeMode::Wireframe,
    };
    DebugDrawFlags {
        bodies: flags & (1 << 13) == 0,
        sensors: true,
        joints: true,
        contacts: flags & 1 != 0,
        aabbs: flags & 2 != 0,
        bvh: flags & 4 != 0,
        velocities: flags & 8 != 0,
        joint_limits: flags & 16 != 0,
        contact_impulses: flags & 32 != 0,
        graph_colors: flags & 64 != 0,
        center_of_mass: flags & 128 != 0,
        articulations: flags & 256 != 0,
        color_mode,
        shape_mode,
        ..Default::default()
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn render_debug(flags: u32, yaw: f32, pitch: f32, dist: f32) {
    read(|d| {
        if yaw.is_finite() && pitch.is_finite() && dist.is_finite() {
            d.camera = [yaw, pitch, clamp_f32(dist, 1., 100.)];
        }
        let is_2d = matches!(d.scene, Scene::Plane(_) | Scene::Car2d(_));
        let flags = decode_debug_flags(flags, is_2d);
        let g = &mut d.geometry;
        g.lines.clear();
        g.points.clear();
        g.tris.clear();
        match &mut d.scene {
            Scene::Plane(t) => t.world.debug_draw(flags, g),
            Scene::Car2d(c) => g.car2d(c, d.tick, flags),
            Scene::Space(s) => g.space(s, d.tick, flags),
        }
        g.finalize_tri_edges();
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn get_tick() -> u32 {
    read(|d| d.tick)
}
#[unsafe(no_mangle)]
pub extern "C" fn get_body_count() -> u32 {
    read(|d| d.count() as u32)
}
#[unsafe(no_mangle)]
pub extern "C" fn get_awake_count() -> u32 {
    read(|d| d.stats().awake)
}
#[unsafe(no_mangle)]
pub extern "C" fn get_sleeping_count() -> u32 {
    read(|d| d.stats().sleeping)
}
#[unsafe(no_mangle)]
pub extern "C" fn get_island_count() -> u32 {
    read(|d| d.stats().islands)
}
#[unsafe(no_mangle)]
pub extern "C" fn get_contact_count() -> u32 {
    read(|d| d.stats().contacts)
}
#[unsafe(no_mangle)]
pub extern "C" fn get_digest_word(index: u32) -> u32 {
    read(|d| {
        d.digest()
            .unwrap_or_default()
            .as_chunks::<4>()
            .0
            .get(index as usize)
            .copied()
            .map(u32::from_be_bytes)
            .unwrap_or_default()
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn get_digest_hi() -> u32 {
    get_digest_word(0)
}
#[unsafe(no_mangle)]
pub extern "C" fn get_digest_lo() -> u32 {
    get_digest_word(1)
}
#[unsafe(no_mangle)]
pub extern "C" fn line_buf_ptr() -> *const u32 {
    read(|d| d.geometry.lines.as_ptr().cast())
}
#[unsafe(no_mangle)]
pub extern "C" fn point_buf_ptr() -> *const u32 {
    read(|d| d.geometry.points.as_ptr().cast())
}
#[unsafe(no_mangle)]
pub extern "C" fn line_count() -> u32 {
    read(|d| d.geometry.lines.len() as u32)
}
#[unsafe(no_mangle)]
pub extern "C" fn point_count() -> u32 {
    read(|d| d.geometry.points.len() as u32)
}
#[unsafe(no_mangle)]
pub extern "C" fn tri_buf_ptr() -> *const u32 {
    read(|d| d.geometry.tris.as_ptr().cast())
}
#[unsafe(no_mangle)]
pub extern "C" fn tri_count() -> u32 {
    read(|d| d.geometry.tris.len() as u32)
}

fn dynamic_body(s: &Space, index: usize) -> Option<baryx_3d::BodyId> {
    let mut found = None;
    let mut current = 0;
    s.world.visit_bodies(|id, _| {
        if found.is_none() && s.world.body_type(id) == Some(BodyType::Dynamic) {
            if current == index {
                found = Some(id);
            }
            current += 1;
        }
    });
    found
}

#[unsafe(no_mangle)]
pub extern "C" fn get_dynamic_body_y(index: u32) -> f32 {
    read(|d| match &d.scene {
        Scene::Space(s) => dynamic_body(s, index as usize)
            .and_then(|id| s.world.body_transform(id))
            .map_or(f32::NAN, |pose| pose.p.y),
        Scene::Plane(_) | Scene::Car2d(_) => f32::NAN,
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn get_cloth_vertex_coord(index: u32, axis: u32) -> f32 {
    read(|d| match &mut d.scene {
        Scene::Space(s) => {
            let SpaceActivity::Cloth { controller, .. } = &mut s.activity else {
                return f32::NAN;
            };
            controller
                .particle_positions()
                .get(index as usize)
                .map_or(f32::NAN, |p| match axis {
                    0 => p.x,
                    1 => p.y,
                    2 => p.z,
                    _ => f32::NAN,
                })
        }
        Scene::Plane(_) | Scene::Car2d(_) => f32::NAN,
    })
}

#[derive(Clone, Copy)]
struct TelemetrySnapshot {
    nonfinite: u32,
    min_y: f32,
    max_y: f32,
    max_radius: f32,
    max_lin_speed: f32,
    max_ang_speed: f32,
}

fn sample_telemetry(d: &mut Demo) -> TelemetrySnapshot {
    let mut nonfinite = 0u32;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut max_radius = 0.0_f32;
    let mut max_lin_speed = 0.0_f32;
    let mut max_ang_speed = 0.0_f32;

    match &mut d.scene {
        Scene::Plane(t) => {
            t.world.visit_bodies(|id, pose| {
                let finite_pose =
                    pose.p.is_finite() && pose.q.cos.is_finite() && pose.q.sin.is_finite();
                if !finite_pose {
                    nonfinite += 1;
                    return;
                }
                if let Some((v, w)) = t.world.body_velocity(id) {
                    if !v.is_finite() || !w.is_finite() {
                        nonfinite += 1;
                    } else if t.world.body_type(id) == Some(baryx_2d::BodyType::Dynamic) {
                        max_lin_speed = max_f32(max_lin_speed, v.length());
                        max_ang_speed = max_f32(max_ang_speed, verim::math::abs_f32(w));
                    }
                }
                if t.world.body_type(id) == Some(baryx_2d::BodyType::Dynamic) {
                    min_y = verim::math::min_f32(min_y, pose.p.y);
                    max_y = max_f32(max_y, pose.p.y);
                    max_radius = max_f32(max_radius, pose.p.length());
                }
            });
        }
        Scene::Car2d(c) => {
            c.world.visit_bodies(|id, pose| {
                let finite_pose =
                    pose.p.is_finite() && pose.q.cos.is_finite() && pose.q.sin.is_finite();
                if !finite_pose {
                    nonfinite += 1;
                    return;
                }
                if let Some((v, w)) = c.world.body_velocity(id) {
                    if !v.is_finite() || !w.is_finite() {
                        nonfinite += 1;
                    } else if c.world.body_type(id) == Some(baryx_2d::BodyType::Dynamic) {
                        max_lin_speed = max_f32(max_lin_speed, v.length());
                        max_ang_speed = max_f32(max_ang_speed, verim::math::abs_f32(w));
                    }
                }
                if c.world.body_type(id) == Some(baryx_2d::BodyType::Dynamic) {
                    min_y = verim::math::min_f32(min_y, pose.p.y);
                    max_y = max_f32(max_y, pose.p.y);
                    max_radius = max_f32(max_radius, verim::math::abs_f32(pose.p.x));
                }
            });
        }
        Scene::Space(s) => {
            s.world.visit_bodies(|id, pose| {
                if !pose.p.is_finite() || !pose.q.is_finite() {
                    nonfinite += 1;
                    return;
                }
                if let Some((v, w)) = s.world.body_velocity(id) {
                    if !v.is_finite() || !w.is_finite() {
                        nonfinite += 1;
                    } else if s.world.body_type(id) == Some(BodyType::Dynamic) {
                        max_lin_speed = max_f32(max_lin_speed, v.length());
                        max_ang_speed = max_f32(max_ang_speed, w.length());
                    }
                }
                if s.world.body_type(id) == Some(BodyType::Dynamic) {
                    min_y = verim::math::min_f32(min_y, pose.p.y);
                    max_y = max_f32(max_y, pose.p.y);
                    let r_xz = verim::math::sqrt_f32(pose.p.x * pose.p.x + pose.p.z * pose.p.z);
                    max_radius = max_f32(max_radius, r_xz);
                }
            });
            if let SpaceActivity::Walker(walker) = &s.activity {
                let p = walker.actor.position();
                if !p.is_finite() {
                    nonfinite += 1;
                } else {
                    min_y = verim::math::min_f32(min_y, p.y);
                    max_y = max_f32(max_y, p.y);
                    let r_xz = verim::math::sqrt_f32(p.x * p.x + p.z * p.z);
                    max_radius = max_f32(max_radius, r_xz);
                }
            }
            if let SpaceActivity::Cloth {
                controller: cloth, ..
            } = &mut s.activity
            {
                for &p in cloth.particle_positions() {
                    if !p.is_finite() {
                        nonfinite += 1;
                    } else {
                        min_y = verim::math::min_f32(min_y, p.y);
                        max_y = max_f32(max_y, p.y);
                        let r_xz = verim::math::sqrt_f32(p.x * p.x + p.z * p.z);
                        max_radius = max_f32(max_radius, r_xz);
                    }
                }
                for &v in cloth.particle_velocities() {
                    if !v.is_finite() {
                        nonfinite += 1;
                    } else {
                        max_lin_speed = max_f32(max_lin_speed, v.length());
                    }
                }
            }
        }
    }

    if !min_y.is_finite() {
        min_y = 0.0;
    }
    if !max_y.is_finite() {
        max_y = 0.0;
    }
    TelemetrySnapshot {
        nonfinite,
        min_y,
        max_y,
        max_radius,
        max_lin_speed,
        max_ang_speed,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn telemetry_nonfinite_count() -> u32 {
    read(|d| d.telemetry().nonfinite)
}
#[unsafe(no_mangle)]
pub extern "C" fn telemetry_min_body_y() -> f32 {
    read(|d| sample_telemetry(d).min_y)
}
#[unsafe(no_mangle)]
pub extern "C" fn telemetry_max_body_y() -> f32 {
    read(|d| sample_telemetry(d).max_y)
}
#[unsafe(no_mangle)]
pub extern "C" fn telemetry_max_radius_xz() -> f32 {
    read(|d| sample_telemetry(d).max_radius)
}
#[unsafe(no_mangle)]
pub extern "C" fn telemetry_max_lin_speed() -> f32 {
    read(|d| sample_telemetry(d).max_lin_speed)
}
#[unsafe(no_mangle)]
pub extern "C" fn telemetry_max_ang_speed() -> f32 {
    read(|d| sample_telemetry(d).max_ang_speed)
}
#[unsafe(no_mangle)]
pub extern "C" fn telemetry_max_penetration() -> f32 {
    read(|d| d.telemetry_max_penetration())
}

#[cfg(test)]
mod tests {
    use super::*;
    use baryx_3d::BodyType;

    #[test]
    fn penetration_matches_deepest_sphere_below_floor() {
        use baryx_3d::{BodyDesc3d, Shape3d, ShapeDesc3d, Sphere3d};

        assert_eq!(init_scene(12), 1);
        let expected = read(|d| {
            let Scene::Space(s) = &mut d.scene else {
                unreachable!()
            };
            let world = &mut s.world;
            let ids = [(-2., 0.498), (0., 0.49), (2., 0.505)].map(|(x, y)| {
                let id = world
                    .create_body(BodyDesc3d::dynamic_at(Vec3::new(x, y, 0.)))
                    .unwrap();
                let shape = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
                world.attach_shape(id, ShapeDesc3d::new(shape)).unwrap();
                id
            });
            world.step(DT).unwrap();
            ids.map(|id| 0.5 - world.body_transform(id).unwrap().p.y)
        });
        assert!(expected[1] > expected[0] && expected[0] > 0. && expected[2] < 0.);
        assert!((telemetry_max_penetration() - expected[1]).abs() <= f32::EPSILON);
    }

    #[test]
    fn penetration_tracks_current_rigid_contacts_and_resets() {
        for id in [0, 2, 13, 12] {
            assert_eq!(init_scene(id), 1);
            assert_eq!(telemetry_max_penetration(), 0.0);
            let mut peak = 0.0_f32;
            for _ in 0..60 {
                assert_eq!(step_scene(), 1);
                let depth = telemetry_max_penetration();
                assert!(depth.is_finite() && depth >= 0.0);
                peak = max_f32(peak, depth);
            }
            assert_eq!(peak > 0.0, id != 12, "scene {id}: {peak}");
            assert_eq!(reset_scene(), 1);
            assert_eq!(telemetry_max_penetration(), 0.0);
        }
    }

    fn dynamics(s: &Space) -> Vec<baryx_3d::BodyId> {
        let mut ids = Vec::new();
        s.world.visit_bodies(|id, _| {
            if s.world.body_type(id) == Some(BodyType::Dynamic) {
                ids.push(id);
            }
        });
        ids
    }

    fn replay(s: &mut Space, tick: u32, steps: u32) {
        let digest = |s: &Space| {
            (
                s.world.state_digest(DigestMode::ExactInternal).unwrap(),
                match &s.activity {
                    SpaceActivity::Cloth { controller, .. } => Some(controller.state_digest()),
                    _ => None,
                },
            )
        };
        let saved = digest(s);
        s.capture();
        let run = |s: &mut Space| {
            s.launch(Vec3::Y, Vec3::new(0., -0.5, -0.866), tick)
                .unwrap();
            let mut events = Vec::new();
            for t in tick..tick + steps {
                s.step(t).unwrap();
                assert_all_3d_finite(s);
                events.extend(s.world.broken_joints().iter().map(|e| (t, *e)));
            }
            let mut g = Geometry::default();
            // A restored broadphase may refit its conservative BVH bounds.
            g.space(
                s,
                tick + steps,
                DebugDrawFlags {
                    bvh: false,
                    ..DebugDrawFlags::ALL
                },
            );
            assert!(
                !g.lines.is_empty()
                    && g.lines
                        .iter()
                        .all(|line| line[..6].iter().all(|&v| f32::from_bits(v).is_finite()))
            );
            assert!(
                g.points
                    .iter()
                    .all(|p| p[..4].iter().all(|&v| f32::from_bits(v).is_finite()))
            );
            (digest(s), events, g.lines, g.points)
        };
        let end = run(s);
        assert_ne!(end.0, saved);
        s.restore().unwrap();
        assert_eq!(digest(s), saved);
        let again = run(s);
        assert_eq!(again.0, end.0);
        assert_eq!(again.1, end.1);
        assert!(again.3 == end.3);
        assert!(again.2 == end.2);
    }

    #[test]
    fn playground_scene_8_cloth_catches_and_replays() {
        let mut s = Space::new(SceneId::Cloth).unwrap();
        let ball = dynamics(&s)[0];
        let mut low = 2.4_f32;
        let mut rebound = 0_f32;
        for t in 0..100 {
            s.step(t).unwrap();
            assert_all_3d_finite(&s);
            let SpaceActivity::Cloth { controller, .. } = &mut s.activity else {
                unreachable!()
            };
            let nodes = controller.particle_positions();
            assert!(nodes.iter().all(|p| p.is_finite()));
            low = verim::math::min_f32(low, nodes[nodes.len() / 2].y);
            rebound = max_f32(rebound, s.world.body_velocity(ball).unwrap().0.y);
            let y = s.world.body_transform(ball).unwrap().p.y;
            assert!(
                y > nodes[nodes.len() / 2].y + 0.35,
                "tick={t} ball={y} low={low}"
            );
        }
        assert!(low < 2.15 && rebound > 0.5, "low={low} rebound={rebound}");
        replay(&mut s, 100, 75);
    }

    #[test]
    fn playground_scene_9_floats_and_sinks() {
        let mut s = Space::new(SceneId::Buoyancy).unwrap();
        let SpaceActivity::Water(water) = &s.activity else {
            unreachable!()
        };
        let surface = water.surface;
        let ids = dynamics(&s);
        for t in 0..480 {
            s.step(t).unwrap();
            assert_all_3d_finite(&s);
        }
        for (i, &id) in ids.iter().enumerate() {
            let p = s.world.body_transform(id).unwrap().p;
            let displacement = s.world.query_buoyancy(id, &surface).unwrap();
            assert!(
                (displacement.submerged_fraction - [0.5, 0.25, 0.7, 0.42, 1.][i]).abs() < 0.05,
                "{i} {p:?} {displacement:?}"
            );
            if i == 0 {
                assert!(p.y.abs() < 0.06);
            }
            if i == 4 {
                assert!((p.y + 2.5).abs() < 0.05, "stone {p:?}");
            }
        }
        replay(&mut s, 480, 100);
    }

    #[test]
    fn playground_scene_10_holds_then_fractures() {
        let mut s = Space::new(SceneId::BreakableBridge).unwrap();
        let ids = dynamics(&s);
        let mut mid = 0.;
        for t in 0..480 {
            s.step(t).unwrap();
            assert!(
                s.world.broken_joints().is_empty(),
                "tick={t} {:?}",
                s.world.broken_joints()
            );
            let y = s.world.body_transform(ids[3]).unwrap().p.y;
            if t == 300 {
                mid = y;
            }
            if t > 300 {
                assert!((y - mid).abs() < 0.005);
            }
        }
        assert!(
            ids[8..]
                .iter()
                .all(|&b| s.world.body_transform(b).unwrap().p.y > 1.5)
        );
        replay(&mut s, 480, 100);
        assert!(
            s.fractures.iter().any(|f| f.tick > s.fractures[0].tick),
            "fractures={:?}",
            s.fractures
                .iter()
                .map(|f| (f.tick, f.position))
                .collect::<Vec<_>>()
        );
        assert!(s.fractures.len() >= 2 && s.fractures.iter().any(|f| f.position.x.abs() < 0.2));
        assert!(s.world.body_transform(ids[3]).unwrap().p.y < 1.);
    }

    #[test]
    fn playground_scene_11_voxel_support_and_replay() {
        let mut s = Space::new(SceneId::VoxelTerrain).unwrap();
        let ids = dynamics(&s);
        for t in 0..480 {
            s.step(t).unwrap();
            assert_all_3d_finite(&s);
            for &id in &ids {
                let p = s.world.body_transform(id).unwrap().p;
                assert!(p.y > 0.25, "fell through terrain at {t}: {p:?}");
                if t >= 450 {
                    let (v, w) = s.world.body_velocity(id).unwrap();
                    assert!(
                        v.length() < 0.05 && w.length() < 0.1,
                        "{id:?} {p:?} {v:?} {w:?}"
                    );
                }
            }
        }
        replay(&mut s, 480, 80);
        let digest = |s: &Space| s.world.state_digest(DigestMode::ExactInternal).unwrap();
        let before = digest(&s);
        s.capture();
        let dig = |s: &mut Space| {
            s.excavate(Vec3::new(5., 6., 0.), -Vec3::Y).unwrap();
            let SpaceActivity::Terrain(terrain) = &s.activity else {
                unreachable!()
            };
            let grid = terrain.grid(&s.world).unwrap();
            assert!(!grid.is_solid(10, 2, 5) && grid.is_solid(10, 1, 5));
            digest(s)
        };
        let after = dig(&mut s);
        assert_ne!(before, after);
        s.restore().unwrap();
        assert_eq!(before, digest(&s));
        assert_eq!(after, dig(&mut s));
    }

    fn assert_all_3d_finite(space: &Space) {
        let mut count = 0usize;
        space.world.visit_bodies(|id, pose| {
            count += 1;
            assert!(
                pose.p.is_finite() && pose.q.is_finite(),
                "non-finite pose on {id:?}: {pose:?}"
            );
            if let Some((v, w)) = space.world.body_velocity(id) {
                assert!(
                    v.is_finite() && w.is_finite(),
                    "non-finite velocity on {id:?}: v={v:?} w={w:?}"
                );
            }
        });
        assert!(count > 0);
    }

    #[test]
    fn playground_scene_0_pyramid_and_cannonball_stay_stable() {
        let mut space = Space::new(SceneId::Pyramid).unwrap();
        for t in 0..240 {
            space.step(t).unwrap();
        }
        assert_all_3d_finite(&space);
        let mut max_y = f32::NEG_INFINITY;
        space.world.visit_bodies(|id, pose| {
            if space.world.body_type(id) == Some(BodyType::Dynamic) {
                assert!(pose.p.y > 0.2, "pyramid block fell through floor: {pose:?}");
                max_y = max_f32(max_y, pose.p.y);
            }
        });
        assert!(max_y > 7.5, "9-row pyramid collapsed: max_y={max_y}");

        // Launch cannonball and verify impact + finite state.
        space
            .launch(Vec3::new(0.0, 3.0, 0.0), -Vec3::Z, 240)
            .unwrap();
        for t in 240..420 {
            space.step(t).unwrap();
        }
        assert_all_3d_finite(&space);
    }

    #[test]
    fn playground_default_camera_shot_never_hangs_in_midair() {
        let mut space = Space::new(SceneId::Pyramid).unwrap();
        for tick in 0..240 {
            space.step(tick).unwrap();
        }
        let mut cubes = Vec::new();
        space.world.visit_bodies(|id, pose| {
            if space.world.body_type(id) == Some(BodyType::Dynamic) {
                cubes.push((id, pose.p));
            }
        });
        let (sy, cy) = sin_cos(0.48);
        let (sp, cp) = sin_cos(0.29);
        let dir = Vec3::new(-sy * cp, -sp, -cy * cp);
        space.launch(Vec3::Y * 4., dir, 240).unwrap();
        let mut bodies = Vec::new();
        space.world.visit_bodies(|id, pose| {
            if space.world.body_type(id) == Some(BodyType::Dynamic) {
                bodies.push((id, pose.p, space.world.body_velocity(id).unwrap().0));
            }
        });
        let ball = bodies
            .iter()
            .find(|(id, _, _)| !cubes.iter().any(|(b, _)| b == id))
            .unwrap()
            .0;
        let mut landed = false;
        for tick in 240..420 {
            space.step(tick).unwrap();
            assert_all_3d_finite(&space);
            for (id, prev, velocity) in &mut bodies {
                let p = space.world.body_transform(*id).unwrap().p;
                let v = space.world.body_velocity(*id).unwrap().0;
                // A newly struck cube receives its impulse at the end of the sweep.
                let speed = verim::math::min_f32(velocity.length(), v.length());
                if speed > 1.5 && p.y > 0.6 {
                    assert!(
                        (p - *prev).length() >= 0.12 * speed * DT,
                        "stall tick={tick} id={id:?} ball={ball:?} p={p:?} prev={prev:?} v={v:?}"
                    );
                }
                if *id == ball && !landed {
                    assert!(p.y > 0.42, "missed floor at {p:?}");
                    landed = p.y < 0.5 && p.x.abs() < 9. && p.z.abs() < 7.;
                }
                (*prev, *velocity) = (p, v);
            }
        }
        assert!(landed, "cannonball never reached the floor");
        assert!(
            cubes
                .iter()
                .filter(|&&(id, p)| (space.world.body_transform(id).unwrap().p - p).length() > 0.3)
                .count()
                >= 4
        );
    }

    #[test]
    fn playground_scene_1_tall_stack_remains_upright() {
        let mut space = Space::new(SceneId::Tower).unwrap();
        for t in 0..300 {
            space.step(t).unwrap();
        }
        assert_all_3d_finite(&space);
        let mut max_y = 0.0_f32;
        space.world.visit_bodies(|id, pose| {
            if space.world.body_type(id) == Some(BodyType::Dynamic) {
                assert!(pose.p.y > -0.1, "stack box tunneled floor: {pose:?}");
                max_y = max_f32(max_y, pose.p.y);
            }
        });
        assert!(max_y > 18.0, "50-box stack collapsed: max_y={max_y}");
    }

    #[test]
    fn playground_scene_2_tumbler_keeps_bodies_contained() {
        let mut tumbler = Tumbler::new().unwrap();
        let mut max_depth = 0.0_f32;
        let mut bodies = Vec::new();
        for t in 0..900 {
            if t == 60 || t == 120 {
                tumbler.spawn(Vec2::new(0.0, 0.5)).unwrap();
            }
            tumbler
                .world
                .step_with_scheduler(DT, &InlineScheduler)
                .unwrap();
            // Recompute contacts at published poses, including pairs with no solver row.
            bodies.clear();
            tumbler.world.visit_shapes(|_, id, desc| {
                if tumbler.world.body_type(id) == Some(BodyType::Dynamic) {
                    let pose = tumbler.world.body_transform(id).unwrap();
                    assert!(pose.p.is_finite() && pose.p.length() < 6.);
                    bodies.push((id, desc.shape.clone(), pose, desc.shape.compute_aabb(pose)));
                }
            });
            for (i, (a, shape, pose, bounds)) in bodies.iter().enumerate() {
                for (b, other, target, area) in &bodies[..i] {
                    if bounds.intersects(*area) {
                        let patch =
                            baryx_2d::geom::collide_shapes_2d(shape, *pose, other, *target, 0.);
                        for point in patch.points() {
                            assert!(
                                point.separation > -0.045,
                                "tick {t}, {a:?} vs {b:?}: {point:?}"
                            );
                            max_depth = max_f32(max_depth, -point.separation);
                        }
                    }
                }
            }
        }
        assert!(max_depth > 0. && bodies.len() == 50);
        println!("maximum tumbler penetration: {max_depth} m");
        tumbler.world.visit_bodies(|id, pose| {
            assert!(
                pose.p.is_finite() && pose.p.length() < 6.0,
                "2D tumbler body escaped drum: {id:?} pos={:?}",
                pose.p
            );
        });
        let d1 = tumbler
            .world
            .state_digest(DigestMode::ExactInternal)
            .unwrap();
        let mut snap = baryx_2d::World2dSnapshot::default();
        tumbler.world.capture_snapshot(&mut snap);
        for _ in 0..60 {
            tumbler
                .world
                .step_with_scheduler(DT, &InlineScheduler)
                .unwrap();
        }
        let d2 = tumbler
            .world
            .state_digest(DigestMode::ExactInternal)
            .unwrap();
        tumbler.world.restore_snapshot(&snap).unwrap();
        for _ in 0..60 {
            tumbler
                .world
                .step_with_scheduler(DT, &InlineScheduler)
                .unwrap();
        }
        let d3 = tumbler
            .world
            .state_digest(DigestMode::ExactInternal)
            .unwrap();
        assert_ne!(d1, d2);
        assert_eq!(d2, d3);
    }

    #[test]
    fn playground_scene_3_character_climbs_stairs_and_rides_lift() {
        let mut space = Space::new(SceneId::Character).unwrap();
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for t in 0..480 {
            space.step(t).unwrap();
            let SpaceActivity::Walker(walker) = &space.activity else {
                unreachable!()
            };
            let p = walker.actor.position();
            assert!(p.is_finite(), "character non-finite at tick {t}: {p:?}");
            assert!(
                p.y > -0.2,
                "character fell through floor at tick {t}: {p:?}"
            );
            // Verify the physical capsule bottom (p.y - 0.8) never embeds into the step directly
            // beneath its center (x in [-4, 2]).
            if p.x >= -3.8 && p.x <= 1.8 {
                let step_idx = ((p.x + 4.0) as i32).clamp(0, 5) as f32;
                let step_top = (step_idx + 1.0) * 0.2;
                let foot_y = p.y - 0.8;
                assert!(
                    foot_y >= step_top - 0.04,
                    "character embedded in stair at tick {t}: x={:.3} foot_y={:.3} step_top={:.3}",
                    p.x,
                    foot_y,
                    step_top
                );
            }
            max_x = max_f32(max_x, p.x);
            max_y = max_f32(max_y, p.y);
        }
        assert_all_3d_finite(&space);
        assert!(
            max_x > 2.5,
            "character failed to climb stairs onto lift: max_x={max_x}"
        );
        assert!(
            max_y > 1.8,
            "character failed to ride lift upward: max_y={max_y}"
        );
    }

    #[test]
    fn playground_scene_4_ragdoll_falls_and_toggles_active_drive() {
        let mut space = Space::new(SceneId::Ragdoll).unwrap();
        for t in 0..150 {
            space.step(t).unwrap();
        }
        assert_all_3d_finite(&space);
        assert!(!space.active());
        space.toggle(150).unwrap();
        assert!(space.active());
        for t in 150..330 {
            space.step(t).unwrap();
        }
        assert_all_3d_finite(&space);
        space.world.visit_bodies(|id, pose| {
            if space.world.body_type(id) == Some(BodyType::Dynamic) {
                assert!(
                    pose.p.y > -0.25 && pose.p.y < 10.0,
                    "ragdoll bone exploded: {pose:?}"
                );
            }
        });
    }

    #[test]
    fn playground_scene_5_cannonball_rolls_and_replays_bit_exact() {
        let mut space = Space::new(SceneId::Rollback).unwrap();
        for t in 0..30 {
            space.step(t).unwrap();
        }
        space.capture();
        let run_launch = |space: &mut Space| -> (Vec3, [u8; 32]) {
            let before = space.world.body_count();
            space
                .launch(Vec3::new(0.0, 2.3, 0.0), -Vec3::Z, 30)
                .unwrap();
            assert_eq!(space.world.body_count(), before + 1);
            let mut ball_id = None;
            space.world.visit_bodies(|id, _| {
                if space.world.body_type(id) == Some(BodyType::Dynamic) {
                    ball_id = Some(id);
                }
            });
            let ball = ball_id.unwrap();
            let mut first_floor_pos = None;
            for t in 30..210 {
                space.step(t).unwrap();
                let p = space.world.body_transform(ball).unwrap().p;
                if first_floor_pos.is_none() && p.y < 0.55 {
                    first_floor_pos = Some(p);
                }
            }
            assert_all_3d_finite(space);
            let end_p = space.world.body_transform(ball).unwrap().p;
            let land_p = first_floor_pos.expect("cannonball should reach the floor");
            let roll_dist = Vec3::new(end_p.x - land_p.x, 0.0, end_p.z - land_p.z).length();
            assert!(
                roll_dist > 1.0,
                "cannonball glued to floor instead of rolling: land={land_p:?} end={end_p:?} dist={roll_dist}"
            );
            (
                end_p,
                space.world.state_digest(DigestMode::ExactInternal).unwrap(),
            )
        };
        let (pos_a, digest_a) = run_launch(&mut space);
        space.restore().unwrap();
        let (pos_b, digest_b) = run_launch(&mut space);
        assert_eq!(pos_a, pos_b);
        assert_eq!(digest_a, digest_b);
    }

    #[test]
    fn playground_scene_6_vehicle_crosses_speed_bumps_upright() {
        let mut space = Space::new(SceneId::Vehicle).unwrap();
        let vehicle_phase = |space: &Space| {
            let SpaceActivity::Vehicle(vehicle) = &space.activity else {
                unreachable!()
            };
            vehicle.phase
        };
        let SpaceActivity::Vehicle(vehicle) = &space.activity else {
            unreachable!()
        };
        let chassis = vehicle.controller.chassis();
        let mut min_z = f32::INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        let mut max_abs_x = 0.0_f32;
        let mut prev_phase = vehicle_phase(&space);
        let mut reversals = 0u32;
        // 3,600 ticks (60 simulated seconds): verify the closed-loop shuttle stays centered on
        // the deck across many forward & reverse speed-bump crossings without drifting off.
        for t in 0..3600u32 {
            space.step(t).unwrap();
            let pose = space.world.body_transform(chassis).unwrap();
            assert!(pose.p.is_finite() && pose.q.is_finite());
            let up_y = pose.q.rotate(Vec3::Y).y;
            assert!(up_y > 0.7, "vehicle flipped at tick {t}: up_y={up_y}");
            assert!(
                pose.p.y > 0.25 && pose.p.y < 2.2,
                "vehicle left road height at tick {t}: {pose:?}"
            );
            assert!(
                verim::math::abs_f32(pose.p.x) < 2.5 && verim::math::abs_f32(pose.p.z) < 8.5,
                "vehicle drifted toward platform edge at tick {t}: {pose:?}"
            );
            min_z = verim::math::min_f32(min_z, pose.p.z);
            max_z = max_f32(max_z, pose.p.z);
            max_abs_x = max_f32(max_abs_x, verim::math::abs_f32(pose.p.x));
            if vehicle_phase(&space) != prev_phase
                && (vehicle_phase(&space) == 2 || vehicle_phase(&space) == 4)
            {
                reversals += 1;
            }
            prev_phase = vehicle_phase(&space);
        }
        assert_all_3d_finite(&space);
        assert!(
            max_z >= 4.2 && min_z <= -4.2 && reversals >= 6,
            "vehicle failed closed-loop shuttle: min_z={min_z:.2} max_z={max_z:.2} reversals={reversals} max_abs_x={max_abs_x:.2}"
        );
    }

    #[test]
    fn playground_scene_7_bridge_and_boxes_settle_without_jitter_or_falls() {
        let mut space = Space::new(SceneId::JointBridge).unwrap();
        let mut dynamic_ids = Vec::new();
        space.world.visit_bodies(|id, _| {
            if space.world.body_type(id) == Some(BodyType::Dynamic) {
                dynamic_ids.push(id);
            }
        });
        assert_eq!(dynamic_ids.len(), 11, "expected 8 planks + 3 boxes");
        let planks = &dynamic_ids[..8];
        let boxes = &dynamic_ids[8..];

        let mut mid_y_min = f32::INFINITY;
        let mut mid_y_max = f32::NEG_INFINITY;
        for t in 0..480 {
            space.step(t).unwrap();
            if t >= 300 {
                let y = space.world.body_transform(planks[3]).unwrap().p.y;
                mid_y_min = verim::math::min_f32(mid_y_min, y);
                mid_y_max = max_f32(mid_y_max, y);
            }
        }
        assert_all_3d_finite(&space);
        let span = mid_y_max - mid_y_min;
        assert!(
            span < 0.005,
            "bridge still oscillating after settle: span={span:.5} m"
        );
        for &b in boxes {
            let pose = space.world.body_transform(b).unwrap();
            let (_, w) = space.world.body_velocity(b).unwrap();
            assert!(
                pose.p.y > 1.5,
                "box fell off bridge: body={b:?} pos={:?}",
                pose.p
            );
            assert!(
                w.length() < 0.1,
                "box still spinning on bridge: body={b:?} w={w:?}"
            );
        }
    }

    #[test]
    fn render_debug_and_stats_all_scenes() {
        assert_eq!(
            decode_debug_flags(0, false),
            DebugDrawFlags {
                bodies: true,
                sensors: true,
                joints: true,
                ..Default::default()
            }
        );

        let all_layers = 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256;
        let expected_modes = [
            DebugColorMode::MotionType,
            DebugColorMode::SleepState,
            DebugColorMode::Island,
            DebugColorMode::ShapeType,
        ];
        for (mode_bits, expected_mode) in expected_modes.into_iter().enumerate() {
            let decoded = decode_debug_flags(all_layers | ((mode_bits as u32) << 9), false);
            assert_eq!(
                decoded,
                DebugDrawFlags {
                    color_mode: expected_mode,
                    shape_mode: DebugShapeMode::Wireframe,
                    streaming_chunks: false,
                    surface_motion: false,
                    ..DebugDrawFlags::ALL
                }
            );
        }

        for id in 0..=11u32 {
            assert_eq!(init_scene(id), 1, "failed to init scene {id}");
            for t in 0..30 {
                if id == 4 && t == 15 {
                    assert_eq!(toggle_pose(), 1);
                }
                assert_eq!(step_scene(), 1, "scene {id} failed step {t}");
            }

            let bodies = get_body_count();
            let awake = get_awake_count();
            let sleeping = get_sleeping_count();
            let islands = get_island_count();
            let contacts = get_contact_count();
            assert!(bodies > 0, "scene {id} has no bodies");
            assert!(
                awake + sleeping <= bodies,
                "scene {id} awake({awake}) + sleeping({sleeping}) > bodies({bodies})"
            );
            if id == 3 {
                // Scene 3 uses a virtual character over static stairs and a kinematic lift.
                assert_eq!(awake + sleeping, 0, "scene 3 should have no dynamic bodies");
                assert_eq!(islands, 0, "scene 3 should have no dynamic islands");
            } else {
                assert!(
                    awake + sleeping >= 1,
                    "scene {id} missing dynamic bodies in stats"
                );
                assert!(islands >= 1, "scene {id} missing island count after step");
            }
            if matches!(id, 0 | 1 | 2 | 7) {
                assert!(contacts > 0, "scene {id} expected active contacts");
            }

            render_debug(0, 0.35, 0.22, 15.0);
            let base_lines = line_count();
            assert!(base_lines > 0, "scene {id} baseline lines empty");

            for mode in 0..=3u32 {
                render_debug(all_layers | (mode << 9), 0.35, 0.22, 15.0);
                let (lines_len, points_len) = read(|d| {
                    for (idx, line) in d.geometry.lines.iter().enumerate() {
                        assert!(
                            line[..6].iter().all(|&v| f32::from_bits(v).is_finite()),
                            "scene {id} mode {mode} non-finite line {idx}: {line:?}"
                        );
                    }
                    for (idx, pt) in d.geometry.points.iter().enumerate() {
                        assert!(
                            pt[..4].iter().all(|&v| f32::from_bits(v).is_finite()),
                            "scene {id} mode {mode} non-finite point {idx}: {pt:?}"
                        );
                        assert!(
                            f32::from_bits(pt[3]) > 0.0,
                            "scene {id} mode {mode} non-positive point size {idx}"
                        );
                    }
                    (d.geometry.lines.len(), d.geometry.points.len())
                });
                assert!(
                    lines_len > base_lines as usize,
                    "scene {id} mode {mode} expected Wave 4B layers to add lines ({lines_len} <= {base_lines})"
                );
                assert!(points_len > 0, "scene {id} mode {mode} points empty");
            }
        }
    }

    #[test]
    fn terrain_splice_preserves_prefix_layers() {
        let mut space = Space::new(SceneId::VoxelTerrain).unwrap();
        for t in 0..30 {
            space.step(t).unwrap();
        }
        let check = |space: &mut Space, flags: DebugDrawFlags| {
            let mut pre = Geometry::default();
            if flags.center_of_mass || flags.velocities {
                space.world.debug_draw(
                    DebugDrawFlags {
                        center_of_mass: flags.center_of_mass,
                        velocities: flags.velocities,
                        color_mode: flags.color_mode,
                        ..Default::default()
                    },
                    &mut pre,
                );
            }
            let prefix_len = pre.lines.len();

            let mut full = Geometry::default();
            full.space(space, 30, flags);
            assert!(
                full.lines
                    .iter()
                    .all(|line| line[..6].iter().all(|&v| f32::from_bits(v).is_finite()))
            );
            assert!(
                full.points
                    .iter()
                    .all(|pt| pt[..4].iter().all(|&v| f32::from_bits(v).is_finite()))
            );
            // Prefix COM/velocity lines must remain completely untouched.
            assert_eq!(&full.lines[..prefix_len], &pre.lines[..]);
            if flags.aabbs {
                // Next 12 lines belong to the terrain shape AABB (0xad94ffff).
                for line in &full.lines[prefix_len..prefix_len + 12] {
                    assert_eq!(line[6], 0xad94_ffff, "terrain AABB clobbered");
                }
            }
            if flags.color_mode == DebugColorMode::ShapeType {
                // Raw voxel triangle soup color (0xf06292ff) must be fully replaced.
                assert!(
                    full.lines.iter().all(|line| line[6] != 0xf062_92ff),
                    "stray raw voxel triangle-soup lines remained after splice"
                );
                assert!(
                    full.lines.iter().any(|line| line[6] == 0xf062_92aa),
                    "expected ShapeType-tinted terrain wireframe"
                );
            }
        };

        for mode in [
            DebugColorMode::MotionType,
            DebugColorMode::SleepState,
            DebugColorMode::Island,
            DebugColorMode::ShapeType,
        ] {
            check(
                &mut space,
                DebugDrawFlags {
                    color_mode: mode,
                    ..DebugDrawFlags::ALL
                },
            );
            check(
                &mut space,
                DebugDrawFlags {
                    bodies: true,
                    sensors: true,
                    joints: true,
                    center_of_mass: true,
                    velocities: true,
                    color_mode: mode,
                    ..Default::default()
                },
            );
        }

        // Excavate a terrace and re-verify splice consistency.
        space.excavate(Vec3::new(5., 6., 0.), -Vec3::Y).unwrap();
        check(
            &mut space,
            DebugDrawFlags {
                color_mode: DebugColorMode::ShapeType,
                ..DebugDrawFlags::ALL
            },
        );
    }

    #[test]
    fn solid_xray_wire_and_hide_bodies_all_scenes() {
        const VIEW_WIRE: u32 = 0;
        const VIEW_SOLID: u32 = 1 << 11;
        const VIEW_XRAY: u32 = 2 << 11;
        const HIDE_BODIES: u32 = 1 << 13;

        assert_eq!(
            decode_debug_flags(VIEW_WIRE, false).shape_mode,
            DebugShapeMode::Wireframe
        );
        assert_eq!(
            decode_debug_flags(VIEW_SOLID, false).shape_mode,
            DebugShapeMode::Solid
        );
        assert_eq!(
            decode_debug_flags(VIEW_XRAY, false).shape_mode,
            DebugShapeMode::SolidWithWireframe
        );
        assert_eq!(
            decode_debug_flags(VIEW_SOLID, true).shape_mode,
            DebugShapeMode::SolidWithWireframe
        );
        assert_eq!(
            decode_debug_flags(VIEW_XRAY, true).shape_mode,
            DebugShapeMode::SolidWithWireframe
        );
        assert!(!decode_debug_flags(VIEW_SOLID | HIDE_BODIES, false).bodies);

        for id in 0..=17u32 {
            if id == 12 {
                // Scene 12 is pure VRM via vrm_bridge.rs (no legacy geometric fallback doll).
                continue;
            }
            assert_eq!(init_scene(id), 1, "failed to init scene {id}");
            for _ in 0..10 {
                assert_eq!(step_scene(), 1, "scene {id} failed step");
            }

            // Wire mode (backward-compat default): no triangles, wireframe present.
            render_debug(VIEW_WIRE, 0.35, 0.22, 15.0);
            assert_eq!(tri_count(), 0, "scene {id} wire mode emitted triangles");
            assert!(line_count() > 0, "scene {id} wire mode missing lines");

            // Solid mode: finite triangles with finalized edge masks.
            render_debug(VIEW_SOLID, 0.35, 0.22, 15.0);
            let solid_tris = tri_count();
            assert!(solid_tris > 0, "scene {id} solid mode emitted no triangles");
            read(|d| {
                for (idx, tri) in d.geometry.tris.iter().enumerate() {
                    assert!(
                        tri[..9].iter().all(|&v| f32::from_bits(v).is_finite()),
                        "scene {id} solid tri {idx} has non-finite vertex: {tri:?}"
                    );
                    assert_eq!(
                        tri[10] & !31,
                        0,
                        "scene {id} solid tri {idx} unfinalized edge_mask: {:#x}",
                        tri[10]
                    );
                    if id == 2 || id == 13 {
                        assert_eq!(tri[10], 16, "2D tri must be unlit fill");
                        assert_eq!(f32::from_bits(tri[2]), 0.0);
                        assert_eq!(f32::from_bits(tri[5]), 0.0);
                        assert_eq!(f32::from_bits(tri[8]), 0.0);
                    }
                }
                if id == 8 {
                    assert!(
                        d.geometry.tris.iter().any(|t| t[10] & 8 != 0),
                        "scene {id} cloth missing double-sided triangles"
                    );
                }
                if id == 9 {
                    assert!(
                        d.geometry.tris.iter().any(|t| t[10] == (8 | 16)),
                        "scene 9 water missing double-sided unlit surface triangles"
                    );
                }
            });

            // X-Ray mode: emits both triangles and wireframe lines.
            render_debug(VIEW_XRAY, 0.35, 0.22, 15.0);
            assert_eq!(
                tri_count(),
                solid_tris,
                "scene {id} X-Ray triangle count drifted from Solid"
            );
            assert!(line_count() > 0, "scene {id} X-Ray missing wireframe lines");

            // Hide bodies: removes all body/virtual/cloth/water/terrain triangles (except scene 15 area overlay).
            render_debug(VIEW_SOLID | HIDE_BODIES, 0.35, 0.22, 15.0);
            if id != 15 {
                assert_eq!(tri_count(), 0, "scene {id} hide_bodies still emitted tris");
            }
        }
    }

    #[test]
    fn scene_11_voxel_solid_terrace_colors_and_splice_parity() {
        let mut space = Space::new(SceneId::VoxelTerrain).unwrap();
        for t in 0..20 {
            space.step(t).unwrap();
        }
        let check_solid = |space: &mut Space, color_mode: DebugColorMode, xray: bool| {
            let mut g = Geometry::default();
            let flags = DebugDrawFlags {
                bodies: true,
                sensors: true,
                joints: true,
                aabbs: true,
                color_mode,
                shape_mode: if xray {
                    DebugShapeMode::SolidWithWireframe
                } else {
                    DebugShapeMode::Solid
                },
                ..Default::default()
            };
            g.space(space, 20, flags);
            g.finalize_tri_edges();
            assert!(!g.tris.is_empty());
            // No flat underside triangles at BASIN_ORIGIN.y should remain.
            let min_y = crate::scenes::BASIN_ORIGIN.y + 1e-4;
            assert!(
                g.tris.iter().all(|t| {
                    let ay = f32::from_bits(t[1]);
                    let by = f32::from_bits(t[4]);
                    let cy = f32::from_bits(t[7]);
                    !(ay <= min_y && by <= min_y && cy <= min_y)
                }),
                "flat voxel underside triangles were not skipped"
            );
            if color_mode == DebugColorMode::ShapeType {
                assert!(g.tris.iter().any(|t| t[9] == 0xf062_92ff));
            } else {
                assert!(g.tris.iter().any(|t| t[9] == 0x3963_7cff));
                assert!(g.tris.iter().any(|t| t[9] == 0x368b_b5ff));
                assert!(g.tris.iter().any(|t| t[9] == 0x42cf_baff));
            }
            if !xray {
                // Solid-only with AABBs: only AABB lines (0xad94ffff), no terrain wireframe splice!
                assert!(
                    g.lines.iter().all(|l| l[6] == 0xad94_ffff),
                    "Solid mode unexpectedly emitted non-AABB wireframe lines"
                );
            } else if color_mode == DebugColorMode::ShapeType {
                assert!(g.lines.iter().any(|l| l[6] == 0xf062_92aa));
                assert!(g.lines.iter().all(|l| l[6] != 0xf062_92ff));
            }
        };

        check_solid(&mut space, DebugColorMode::MotionType, false);
        check_solid(&mut space, DebugColorMode::ShapeType, false);
        check_solid(&mut space, DebugColorMode::MotionType, true);
        check_solid(&mut space, DebugColorMode::ShapeType, true);

        space.excavate(Vec3::new(5., 6., 0.), -Vec3::Y).unwrap();
        check_solid(&mut space, DebugColorMode::MotionType, false);
        check_solid(&mut space, DebugColorMode::ShapeType, true);
    }

    #[test]
    fn playground_scene_14_stress_citadel_blasts_waves_and_replays() {
        let mut s = Space::new(SceneId::StressCitadel).unwrap();
        assert_eq!(s.world.body_count(), 181, "expected 180 dynamic + 1 floor");
        let tower_bodies: Vec<baryx_3d::BodyId> = dynamics(&s)[96..144].to_vec();
        for t in 0..60 {
            s.step(t).unwrap();
            assert_all_3d_finite(&s);
        }
        // All four 12-tier alternating 45-degree corner watchtowers must settle cleanly without
        // interpenetration (each tier height is 0.60 m).
        for corner in 0..4usize {
            let ys: Vec<f32> = tower_bodies[corner * 12..(corner + 1) * 12]
                .iter()
                .map(|&id| s.world.body_transform(id).unwrap().p.y)
                .collect();
            let min_dy = ys
                .windows(2)
                .map(|w| w[1] - w[0])
                .fold(f32::INFINITY, verim::math::min_f32);
            assert!(
                min_dy >= 0.585 && ys[11] >= 6.85,
                "watchtower {corner} sagged/interpenetrated: top={:.4} min_dy={:.4}",
                ys[11],
                min_dy
            );
        }
        s.capture();
        let saved = s.world.state_digest(DigestMode::ExactInternal).unwrap();
        s.toggle(60).unwrap(); // radial shockwave explosion
        s.launch(Vec3::ZERO, -Vec3::Y, 60).unwrap(); // +12 wave
        assert_eq!(s.world.body_count(), 193);
        for t in 60..140 {
            s.step(t).unwrap();
            assert_all_3d_finite(&s);
        }
        let after = s.world.state_digest(DigestMode::ExactInternal).unwrap();
        assert_ne!(after, saved);
        s.restore().unwrap();
        assert_eq!(s.world.body_count(), 181);
        assert_eq!(
            s.world.state_digest(DigestMode::ExactInternal).unwrap(),
            saved
        );
        s.toggle(60).unwrap();
        s.launch(Vec3::ZERO, -Vec3::Y, 60).unwrap();
        for t in 60..140 {
            s.step(t).unwrap();
        }
        assert_eq!(
            s.world.state_digest(DigestMode::ExactInternal).unwrap(),
            after
        );
    }

    #[test]
    fn playground_scene_15_physics_areas_zero_g_orbit_and_replay() {
        let mut s = Space::new(SceneId::PhysicsAreas).unwrap();
        for t in 0..120 {
            s.step(t).unwrap();
            assert_all_3d_finite(&s);
        }
        // Zero-G + orbital bodies should stay lofted well above floor rather than collapsing flat.
        let lofted = dynamics(&s)
            .into_iter()
            .filter(|&id| s.world.body_transform(id).unwrap().p.y > 1.2)
            .count();
        assert!(
            lofted >= 12,
            "expected >= 12 bodies lofted in zero-G/orbit areas, got {lofted}"
        );
        s.capture();
        let saved = s.world.state_digest(DigestMode::ExactInternal).unwrap();
        s.toggle(120).unwrap();
        assert!(s.active());
        for t in 120..180 {
            s.step(t).unwrap();
            assert_all_3d_finite(&s);
        }
        let inverted = s.world.state_digest(DigestMode::ExactInternal).unwrap();
        assert_ne!(inverted, saved);
        s.restore().unwrap();
        assert!(!s.active());
        s.toggle(120).unwrap();
        for t in 120..180 {
            s.step(t).unwrap();
        }
        assert_eq!(
            s.world.state_digest(DigestMode::ExactInternal).unwrap(),
            inverted
        );
    }

    #[test]
    fn playground_scene_16_cable_crane_wraps_and_replays() {
        let mut s = Space::new(SceneId::CableCrane).unwrap();
        let SpaceActivity::Cable(cable) = &s.activity else {
            unreachable!()
        };
        let ball = cable.ball;
        let crates: Vec<(baryx_3d::BodyId, Vec3)> = dynamics(&s)
            .into_iter()
            .filter(|&id| id != ball)
            .map(|id| (id, s.world.body_transform(id).unwrap().p))
            .collect();
        let mut max_nodes = 0usize;
        for t in 0..240 {
            s.step(t).unwrap();
            assert_all_3d_finite(&s);
            let mut pts = [Vec3::ZERO; baryx_3d::MAX_CABLE_NODES];
            let SpaceActivity::Cable(cable) = &s.activity else {
                unreachable!()
            };
            let count = cable.handle.nodes_world(&s.world, &mut pts);
            max_nodes = max_nodes.max(count);
        }
        let displaced = crates
            .iter()
            .filter(|&&(id, p0)| (s.world.body_transform(id).unwrap().p - p0).length() > 0.35)
            .count();
        assert!(
            max_nodes >= 3,
            "cable must actively wrap around the guide boom: max_nodes={max_nodes}"
        );
        assert!(
            displaced >= 4,
            "wrecking ball failed to smash the crate stack: displaced={displaced}"
        );
        s.capture();
        let saved = s.world.state_digest(DigestMode::ExactInternal).unwrap();
        s.toggle(240).unwrap(); // reel in
        for t in 240..300 {
            s.step(t).unwrap();
            assert_all_3d_finite(&s);
        }
        let reeled = s.world.state_digest(DigestMode::ExactInternal).unwrap();
        assert_ne!(reeled, saved);
        s.restore().unwrap();
        assert!(!s.active());
        s.toggle(240).unwrap();
        for t in 240..300 {
            s.step(t).unwrap();
        }
        assert_eq!(
            s.world.state_digest(DigestMode::ExactInternal).unwrap(),
            reeled
        );
    }

    #[test]
    fn playground_scene_17_tracked_vehicle_climbs_ramp_and_pivots() {
        let mut s = Space::new(SceneId::TrackedRamp).unwrap();
        let SpaceActivity::Tracked(tracked) = &s.activity else {
            unreachable!()
        };
        let chassis = tracked.controller.chassis();
        let mut max_y = 0.0_f32;
        for t in 0..360 {
            s.step(t).unwrap();
            let pose = s.world.body_transform(chassis).unwrap();
            assert!(pose.p.is_finite() && pose.q.is_finite());
            assert!(
                pose.q.rotate(Vec3::Y).y > 0.7,
                "tracked flipped at tick {t}"
            );
            max_y = max_f32(max_y, pose.p.y);
        }
        assert!(
            max_y > 1.25,
            "tracked vehicle failed to climb center ramp: max_y={max_y}"
        );
        s.capture();
        let saved = s.world.state_digest(DigestMode::ExactInternal).unwrap();
        let fwd_before = s.world.body_transform(chassis).unwrap().q.rotate(Vec3::Z);
        s.toggle(360).unwrap(); // neutral pivot turn
        for t in 360..450 {
            s.step(t).unwrap();
            assert_all_3d_finite(&s);
        }
        let fwd_after = s.world.body_transform(chassis).unwrap().q.rotate(Vec3::Z);
        assert!(
            fwd_before.dot(fwd_after) < 0.92,
            "tracked vehicle did not pivot in place: dot={}",
            fwd_before.dot(fwd_after)
        );
        let pivoted = s.world.state_digest(DigestMode::ExactInternal).unwrap();
        assert_ne!(pivoted, saved);
        s.restore().unwrap();
        assert_eq!(
            s.world.state_digest(DigestMode::ExactInternal).unwrap(),
            saved
        );
        assert!(!s.active());
        s.toggle(360).unwrap();
        for t in 360..450 {
            s.step(t).unwrap();
        }
        assert_eq!(
            s.world.state_digest(DigestMode::ExactInternal).unwrap(),
            pivoted
        );
    }

    #[test]
    fn playground_scene_13_wheel_car_2d_and_explode_replay() {
        let mut car = Car2d::new().unwrap();
        let start_x = car.world.body_transform(car.chassis).unwrap().p.x;
        for t in 0..120 {
            car.step(t).unwrap();
        }
        let mid_x = car.world.body_transform(car.chassis).unwrap().p.x;
        assert!(
            mid_x > start_x + 2.5,
            "car failed to drive across hills: {start_x} -> {mid_x}"
        );

        let saved = car.digest().unwrap();
        car.capture();
        car.toggle_boost().unwrap();
        car.explode_at(0.0, 0.0, 14.0, 120).unwrap();
        for t in 120..180 {
            car.step(t).unwrap();
        }
        let boosted = car.digest().unwrap();
        assert_ne!(boosted, saved);

        car.restore().unwrap();
        assert!(!car.boost);
        assert_eq!(car.digest().unwrap(), saved);
        car.toggle_boost().unwrap();
        car.explode_at(0.0, 0.0, 14.0, 120).unwrap();
        for t in 120..180 {
            car.step(t).unwrap();
        }
        assert_eq!(car.digest().unwrap(), boosted);

        // Verify center click (0, 0) blasts at true canvas center x == 0.0, whereas toolbar
        // explode_near_car blasts near the car's current position.
        let mut car2 = Car2d::new().unwrap();
        let chassis_x = car2.world.body_transform(car2.chassis).unwrap().p.x;
        assert!(chassis_x < -4.0, "expected car start on left: {chassis_x}");
        car2.explode_at(0.0, 0.0, 14.0, 0).unwrap();
        assert!(
            car2.blasts.last().unwrap().pos.x.abs() < 1e-4,
            "spawn_object(0, 0) must blast true canvas center x=0, got {:?}",
            car2.blasts.last().unwrap().pos
        );
        car2.explode_near_car(0).unwrap();
        assert!(
            (car2.blasts.last().unwrap().pos.x - (chassis_x + 0.9)).abs() < 0.05,
            "toolbar Blast must target near car, got {:?}",
            car2.blasts.last().unwrap().pos
        );
    }

    #[test]
    fn scene_13_paused_blasts_remain_bounded_and_visible() {
        assert_eq!(init_scene(13), 1);
        render_debug(1 << 11, 0.0, 0.0, 15.5);
        let base_lines = line_count();
        let base_points = point_count();

        assert_eq!(trigger_toolbar_spawn(), 1);
        render_debug(1 << 11, 0.0, 0.0, 15.5);
        let one_blast_lines = line_count();
        let one_blast_points = point_count();
        assert!(
            one_blast_lines > base_lines + 40,
            "blast ring + sparks must be clearly visible on tick 0 ({one_blast_lines} vs {base_lines})"
        );
        assert!(one_blast_points > base_points + 4);

        // Fire 29 more blasts while paused (total 30 blasts at tick 0).
        for i in 1..30 {
            let x = -0.5 + (i as f32 / 30.0);
            assert_eq!(spawn_object(x, 0.1), 1);
        }
        render_debug(1 << 11, 0.0, 0.0, 15.5);
        let max_lines = line_count();
        let max_points = point_count();
        let blast_len = read(|d| match &d.scene {
            Scene::Car2d(c) => c.blasts.len(),
            _ => 0,
        });
        assert_eq!(blast_len, crate::car2d::MAX_BLASTS);

        // One more blast while paused must NOT grow draw counts beyond MAX_BLASTS.
        assert_eq!(trigger_toolbar_spawn(), 1);
        render_debug(1 << 11, 0.0, 0.0, 15.5);
        assert_eq!(line_count(), max_lines);
        assert_eq!(point_count(), max_points);
    }

    #[test]
    fn scene_13_car_never_stalls_or_gets_stuck_upright_across_1200_ticks() {
        let mut car = Car2d::new().unwrap();
        let mut prev_x = car.world.body_transform(car.chassis).unwrap().p.x;
        let mut total_travel = 0.0_f32;
        let mut consecutive_tilted = 0u32;
        let mut max_consecutive_tilted = 0u32;
        let mut consecutive_stalled = 0u32;
        let mut max_consecutive_stalled = 0u32;

        for t in 0..1200u32 {
            if t == 300 {
                car.toggle_boost().unwrap();
            }
            if matches!(t, 180 | 420 | 680 | 920) {
                car.explode_near_car(t).unwrap();
            }
            car.step(t).unwrap();

            let pose = car.world.body_transform(car.chassis).unwrap();
            let (v, _) = car.world.body_velocity(car.chassis).unwrap();
            assert!(pose.p.is_finite() && pose.q.cos.is_finite() && pose.q.sin.is_finite());

            total_travel += verim::math::abs_f32(pose.p.x - prev_x);
            prev_x = pose.p.x;

            if pose.q.cos < 0.35 {
                consecutive_tilted += 1;
                max_consecutive_tilted = max_consecutive_tilted.max(consecutive_tilted);
            } else {
                consecutive_tilted = 0;
            }
            if verim::math::abs_f32(v.x) < 0.25 {
                consecutive_stalled += 1;
                max_consecutive_stalled = max_consecutive_stalled.max(consecutive_stalled);
            } else {
                consecutive_stalled = 0;
            }
        }

        assert!(
            max_consecutive_tilted <= 90,
            "car stayed tilted/vertical too long: {max_consecutive_tilted} ticks"
        );
        assert!(
            max_consecutive_stalled <= 75,
            "car stalled too long: {max_consecutive_stalled} ticks"
        );
        assert!(
            total_travel >= 35.0,
            "car barely drove across 1200 ticks: total_travel={total_travel:.2} m"
        );

        // Explicitly pitch the car onto its vertical 90-deg bumper and verify rapid self-righting!
        let mut upright_car = Car2d::new().unwrap();
        let cur = upright_car
            .world
            .body_transform(upright_car.chassis)
            .unwrap();
        upright_car
            .world
            .set_body_transform(
                upright_car.chassis,
                baryx_2d::Transform2 {
                    p: cur.p + Vec2::new(0.0, 0.35),
                    q: baryx_2d::Rot2::from_radians(std::f32::consts::FRAC_PI_2),
                },
            )
            .unwrap();
        let mut recovered = false;
        for t in 0..90u32 {
            upright_car.step(t).unwrap();
            let p = upright_car
                .world
                .body_transform(upright_car.chassis)
                .unwrap();
            if p.q.cos > 0.85 {
                recovered = true;
                break;
            }
        }
        assert!(
            recovered,
            "car stuck at 90-degree vertical bumper stand failed to self-right within 90 ticks"
        );
    }

    #[test]
    fn playground_scene_0_rollback_replay_bit_exact() {
        let mut space = Space::new(SceneId::Pyramid).unwrap();
        space.world.set_determinism_log_enabled(true);
        for t in 0..20 {
            space.step(t).unwrap();
        }
        space.capture();
        let (sy, cy) = sin_cos(0.35);
        let (sp, cp) = sin_cos(0.22);
        let dir = Vec3::new(-sy * cp, -sp, -cy * cp);
        let target = Vec3::Y * SceneId::Pyramid.target_height();

        let mut run1_snaps = Vec::new();
        space.launch(target, dir, 20).unwrap();
        for t in 0..45 {
            space.step(20 + t).unwrap();
            let mut s = baryx_3d::World3dSnapshot::default();
            space.world.capture_snapshot(&mut s);
            run1_snaps.push((
                space.world.state_digest(DigestMode::ExactInternal).unwrap(),
                space.world.last_determinism_log().entries().to_vec(),
                s,
            ));
        }
        space.restore().unwrap();
        space.launch(target, dir, 20).unwrap();
        for t in 0..45 {
            space.step(20 + t).unwrap();
            let d2 = space.world.state_digest(DigestMode::ExactInternal).unwrap();
            let log2 = space.world.last_determinism_log().entries();
            if d2 != run1_snaps[t as usize].0 || log2 != run1_snaps[t as usize].1.as_slice() {
                for (a, b) in run1_snaps[t as usize].1.iter().zip(log2.iter()) {
                    if a != b {
                        eprintln!("STAGE MISMATCH at step {}: {:?} vs {:?}", t + 1, a, b);
                        break;
                    }
                }
                let mut ref_world = baryx_3d::World3d::new();
                ref_world
                    .restore_snapshot(&run1_snaps[t as usize].2)
                    .unwrap();
                let diff = baryx_3d::diff_world_state_3d(&ref_world, &space.world).unwrap();
                panic!("diverged at step {}: {:#?}", t + 1, diff);
            }
        }
    }
}
