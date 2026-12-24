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
            Scene::Plane(t) => t.world.restore_snapshot(&t.snapshot)?,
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

#[cfg(test)]
mod tests {
    use super::*;
    use baryx_3d::BodyType;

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
        let mut space = Space::new(0).unwrap();
        for t in 0..240 {
            space.step(t).unwrap();
        }
        assert_all_3d_finite(&space);
        let mut max_y = f32::NEG_INFINITY;
        space.world.visit_bodies(|id, pose| {
            if space.world.body_type(id) == Some(BodyType::Dynamic) {
                assert!(pose.p.y > 0.2, "pyramid block fell through floor: {pose:?}");
                max_y = max_y.max(pose.p.y);
            }
        });
        assert!(max_y > 7.5, "9-row pyramid collapsed: max_y={max_y}");

        // Launch cannonball and verify impact + finite state.
        space.launch(Vec3::new(0.0, 3.0, 0.0), -Vec3::Z).unwrap();
        for t in 240..420 {
            space.step(t).unwrap();
        }
        assert_all_3d_finite(&space);
    }

    #[test]
    fn playground_default_camera_shot_never_hangs_in_midair() {
        let mut space = Space::new(0).unwrap();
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
        space.launch(Vec3::Y * 4., dir).unwrap();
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
        let mut space = Space::new(1).unwrap();
        for t in 0..300 {
            space.step(t).unwrap();
        }
        assert_all_3d_finite(&space);
        let mut max_y = 0.0_f32;
        space.world.visit_bodies(|id, pose| {
            if space.world.body_type(id) == Some(BodyType::Dynamic) {
                assert!(pose.p.y > -0.1, "stack box tunneled floor: {pose:?}");
                max_y = max_y.max(pose.p.y);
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
            tumbler.world.step(DT, &InlineScheduler).unwrap();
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
            .canonical_digest(DigestMode::ExactInternal)
            .unwrap();
        let mut snap = baryx_2d::World2dSnapshot::default();
        tumbler.world.capture_snapshot(&mut snap);
        for _ in 0..60 {
            tumbler.world.step(DT, &InlineScheduler).unwrap();
        }
        let d2 = tumbler
            .world
            .canonical_digest(DigestMode::ExactInternal)
            .unwrap();
        tumbler.world.restore_snapshot(&snap).unwrap();
        for _ in 0..60 {
            tumbler.world.step(DT, &InlineScheduler).unwrap();
        }
        let d3 = tumbler
            .world
            .canonical_digest(DigestMode::ExactInternal)
            .unwrap();
        assert_ne!(d1, d2);
        assert_eq!(d2, d3);
    }

    #[test]
    fn playground_scene_3_character_climbs_stairs_and_rides_lift() {
        let mut space = Space::new(3).unwrap();
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for t in 0..480 {
            space.step(t).unwrap();
            let p = space.walker.as_ref().unwrap().actor.position();
            assert!(p.is_finite(), "character non-finite at tick {t}: {p:?}");
            assert!(p.y > -0.2, "character fell through floor at tick {t}: {p:?}");
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
        assert_all_3d_finite(&space);
        assert!(max_x > 2.5, "character failed to climb stairs onto lift: max_x={max_x}");
        assert!(max_y > 1.8, "character failed to ride lift upward: max_y={max_y}");
    }

    #[test]
    fn playground_scene_4_ragdoll_falls_and_toggles_active_drive() {
        let mut space = Space::new(4).unwrap();
        for t in 0..150 {
            space.step(t).unwrap();
        }
        assert_all_3d_finite(&space);
        assert!(!space.active());
        space.toggle().unwrap();
        assert!(space.active());
        for t in 150..330 {
            space.step(t).unwrap();
        }
        assert_all_3d_finite(&space);
        space.world.visit_bodies(|id, pose| {
            if space.world.body_type(id) == Some(BodyType::Dynamic) {
                assert!(pose.p.y > -0.25 && pose.p.y < 10.0, "ragdoll bone exploded: {pose:?}");
            }
        });
    }

    #[test]
    fn playground_scene_5_cannonball_rolls_and_replays_bit_exact() {
        let mut space = Space::new(5).unwrap();
        for t in 0..30 {
            space.step(t).unwrap();
        }
        space.world.capture_snapshot(&mut space.snapshot);
        let run_launch = |space: &mut Space| -> (Vec3, [u8; 32]) {
            let before = space.world.body_count();
            space.launch(Vec3::new(0.0, 2.3, 0.0), -Vec3::Z).unwrap();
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
        space.world.restore_snapshot(&space.snapshot).unwrap();
        let (pos_b, digest_b) = run_launch(&mut space);
        assert_eq!(pos_a, pos_b);
        assert_eq!(digest_a, digest_b);
    }

    #[test]
    fn playground_scene_6_vehicle_crosses_speed_bumps_upright() {
        let mut space = Space::new(6).unwrap();
        let chassis = space.vehicle.as_ref().unwrap().chassis();
        let mut max_z = f32::NEG_INFINITY;
        for t in 0..440 {
            space.step(t).unwrap();
            let pose = space.world.body_transform(chassis).unwrap();
            assert!(pose.p.is_finite() && pose.q.is_finite());
            let up_y = pose.q.rotate(Vec3::Y).y;
            assert!(up_y > 0.7, "vehicle flipped at tick {t}: up_y={up_y}");
            assert!(pose.p.y > 0.2, "vehicle sunk through road at tick {t}: {pose:?}");
            max_z = max_z.max(pose.p.z);
        }
        assert_all_3d_finite(&space);
        assert!(max_z > 0.5, "vehicle failed to drive over speed bumps: max_z={max_z}");
    }

    #[test]
    fn playground_scene_7_bridge_and_boxes_settle_without_jitter_or_falls() {
        let mut space = Space::new(7).unwrap();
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
                mid_y_min = mid_y_min.min(y);
                mid_y_max = mid_y_max.max(y);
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
}
