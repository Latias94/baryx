//! Fixed-tick physics sandbox.
mod draw;
mod scenes;
mod tumbler;
use baryx::foundation::hash::CanonicalHasher;
use baryx_2d::Vec2;
use baryx_3d::{DebugDrawFlags, DigestMode, InlineScheduler, PhysicsError, Vec3};
use draw::Geometry;
use scenes::Space;
use std::cell::RefCell;
use tumbler::Tumbler;
use verim::math::{clamp_f32, max_f32, sin_cos};

type Res<T = ()> = Result<T, PhysicsError>;
const DT: f32 = 1. / 60.;
enum Scene {
    Plane(Box<Tumbler>),
    Space(Box<Space>),
}
struct Demo {
    id: u32,
    scene: Scene,
    tick: u32,
    saved: Option<u32>,
    digest: Option<u64>,
    geometry: Geometry,
    camera: [f32; 3],
}

impl Demo {
    fn count(&self) -> usize {
        match &self.scene {
            Scene::Plane(t) => t.world.body_count(),
            Scene::Space(s) => s.world.body_count(),
        }
    }
    fn digest(&mut self) -> Res<u64> {
        if let Some(d) = self.digest {
            return Ok(d);
        }
        let bytes = match &self.scene {
            Scene::Plane(t) => t.world.canonical_digest(DigestMode::ExactInternal)?,
            Scene::Space(s) => {
                let world = s.world.state_digest(DigestMode::ExactInternal)?;
                if let Some(w) = &s.walker {
                    let mut h = CanonicalHasher::new("baryx.playground.walker.v1");
                    for chunk in world.as_chunks::<4>().0 {
                        h.push_u32(u32::from_le_bytes(*chunk));
                    }
                    w.actor.encode_deterministic(&mut h);
                    h.finalize()
                } else {
                    world
                }
            }
        };
        let d = u64::from_be_bytes(bytes.as_chunks::<8>().0[0]);
        self.digest = Some(d);
        Ok(d)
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
        u32::from(f(d).is_ok())
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn init_scene(id: u32) -> u32 {
    if id > 7 {
        return 0;
    }
    let scene = if id == 2 {
        Tumbler::new().map(Box::new).map(Scene::Plane)
    } else {
        Space::new(id).map(Box::new).map(Scene::Space)
    };
    let Ok(scene) = scene else { return 0 };
    STATE.set(Some(Demo {
        id,
        scene,
        tick: 0,
        saved: None,
        digest: None,
        geometry: Geometry::default(),
        camera: [0., 0., 14.],
    }));
    1
}
#[unsafe(no_mangle)]
pub extern "C" fn reset_scene() -> u32 {
    init_scene(read(|d| d.id))
}
#[unsafe(no_mangle)]
pub extern "C" fn step_scene() -> u32 {
    edit(|d| {
        match &mut d.scene {
            Scene::Plane(t) => t.world.step(DT, &InlineScheduler)?,
            Scene::Space(s) => s.step(d.tick)?,
        }
        d.tick = d.tick.wrapping_add(1);
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn spawn_object(x: f32, y: f32) -> u32 {
    if !x.is_finite() || !y.is_finite() {
        return 0;
    }
    edit(|d| {
        if d.count() >= 160 {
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
            Scene::Space(s) => {
                let (sy, cy) = sin_cos(yaw);
                let (sp, cp) = sin_cos(pitch);
                let dir = Vec3::new(-sy * cp, -sp, -cy * cp);
                let center = [4., 10., 0., 1.5, 1., 2.3, 1.0, 2.2][d.id as usize];
                let target = Vec3::Y * center
                    + (Vec3::new(cy, 0., -sy) * x + Vec3::new(-sy * sp, cp, -cy * sp) * y) * dist;
                s.launch(Vec3::new(target.x, max_f32(target.y, 0.6), target.z), dir)
            }
        }
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn toggle_pose() -> u32 {
    edit(|d| match &mut d.scene {
        Scene::Space(s) => s.toggle(),
        _ => Ok(()),
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn pose_active() -> u32 {
    read(|d| u32::from(matches!(&d.scene,Scene::Space(s) if s.active())))
}
#[unsafe(no_mangle)]
pub extern "C" fn capture_snapshot() -> u32 {
    read(|d| {
        match &mut d.scene {
            Scene::Plane(t) => t.world.capture_snapshot(&mut t.snapshot),
            Scene::Space(s) => {
                s.world.capture_snapshot(&mut s.snapshot);
                if let Some(w) = &mut s.walker {
                    w.actor.capture_state(&mut w.saved);
                }
            }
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
            Scene::Plane(t) => t.world.try_restore_snapshot(&t.snapshot)?,
            Scene::Space(s) => {
                s.world.restore_snapshot(&s.snapshot)?;
                if let Some(w) = &mut s.walker {
                    w.actor.restore_state(&w.saved)?;
                }
            }
        }
        d.tick = tick;
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn render_debug(flags: u32, yaw: f32, pitch: f32, dist: f32) {
    read(|d| {
        if yaw.is_finite() && pitch.is_finite() && dist.is_finite() {
            d.camera = [yaw, pitch, clamp_f32(dist, 1., 100.)];
        }
        let flags = DebugDrawFlags {
            bodies: true,
            sensors: true,
            joints: true,
            contacts: flags & 1 != 0,
            aabbs: flags & 2 != 0,
            bvh: flags & 4 != 0,
        };
        let g = &mut d.geometry;
        g.lines.clear();
        g.points.clear();
        match &d.scene {
            Scene::Plane(t) => t.world.debug_draw(flags, g),
            Scene::Space(s) => {
                s.world.debug_draw(flags, g);
                if let Some(w) = &s.walker {
                    g.character(w.actor.position());
                }
                if let Some(car) = &s.vehicle {
                    g.vehicle(&s.world, car);
                }
            }
        }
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
pub extern "C" fn get_digest_hi() -> u32 {
    read(|d| (d.digest().unwrap_or_default() >> 32) as u32)
}
#[unsafe(no_mangle)]
pub extern "C" fn get_digest_lo() -> u32 {
    read(|d| d.digest().unwrap_or_default() as u32)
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
