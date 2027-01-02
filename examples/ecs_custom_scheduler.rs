//! Integrate a fixed tick with host jobs, opt-in contact hooks, deferred writes and a sparse transform update.

use baryx::{d3::prelude::*, foundation::fp_guard::DeterministicFpGuard};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Default)]
struct PhysicsScheduler {
    jobs: AtomicUsize,
}

impl TaskScheduler for PhysicsScheduler {
    fn worker_count(&self) -> usize {
        2
    }
    fn scope_workers(&self, _: TaskKind, count: usize, run: &(dyn Fn(usize) + Send + Sync)) {
        self.jobs.fetch_add(count, Ordering::Relaxed);
        // A production job pool can submit the same indices and join at this barrier.
        std::thread::scope(|scope| {
            for index in 0..count {
                scope.spawn(move || {
                    let _guard = DeterministicFpGuard::enter();
                    run(index);
                });
            }
        });
    }
}

#[derive(Default)]
struct Overlay(usize);

impl DebugDraw3d for Overlay {
    fn line(&mut self, _: Vec3, _: Vec3, _: u32) {
        self.0 += 1;
    }
    fn point(&mut self, _: Vec3, _: f32, _: u32) {}
}

#[derive(Default)]
struct OptInContactHooks {
    modified: AtomicUsize,
    solved: AtomicUsize,
}

impl PhysicsHooks3d for OptInContactHooks {
    fn hook_scope(&self) -> ContactHookScope {
        ContactHookScope::OptInShapes
    }

    fn modify_solver_contacts(&self, contact: &mut SolverContact3d) {
        self.modified.fetch_add(1, Ordering::Relaxed);
        // Scale per-contact inverse mass on opted-in pairs without affecting unflagged shapes.
        contact.mass_scale = ContactMassScale3d::new(0.5, 0.5, 1.0, 1.0);
        contact.report_solved = true;
    }

    fn on_contact_solved(&self, _pair: ContactContext3d, impulse: ContactImpulse3d) {
        if impulse.load > 0.0 {
            self.solved.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();
    let scheduler = PhysicsScheduler::default();
    // Lower the serial cutoff so even this scene dispatches contact jobs.
    let mut config = *world.config();
    config.min_parallel_color_constraints = 1;
    world.set_config(config)?;
    let floor = world.create_body(BodyDesc3d::static_at(Vec3::Y * -0.99))?;
    world.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(200.0, 0.5, 2.0))?)),
    )?;
    let mut positions = [Vec3::ZERO; 96];
    let mut ids = Vec::new();
    for (entity, position) in positions.iter_mut().enumerate() {
        *position = Vec3::X * entity as f32 * 2.0;
        let mut body = BodyDesc3d::dynamic_at(*position);
        body.user_data = entity as u64;
        let id = world.create_body(body)?;
        let shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5)?))
            .with_contact_hooks(entity == 1);
        world.attach_shape(id, shape)?;
        ids.push(id);
    }
    world.ignore_body_pair(ids[0], ids[1])?;

    // Producer keys determine application order even if jobs finish in reverse.
    let mut commands = [CommandBuffer3d::new(0, 0, 2), CommandBuffer3d::new(0, 0, 1)];
    commands[0].push(ids[0], BodyWrite3d::Impulse(Vec3::Y));
    commands[1].push(ids[1], BodyWrite3d::Impulse(Vec3::Z));
    world.apply_batch_ordered(&mut commands)?;
    let hooks = OptInContactHooks::default();
    world.step_with_hooks(1.0 / 60.0, &scheduler, &hooks)?;
    let hook_modified = hooks.modified.load(Ordering::Relaxed);
    let hook_solved = hooks.solved.load(Ordering::Relaxed);
    assert_eq!(hook_modified, 1);
    assert_eq!(hook_solved, 1);

    // This example maps entity bits to dense indices. A host ECS can look up handles here.
    for change in world.moved_bodies() {
        positions[change.user_data as usize] = change.pose.p;
    }
    let ray = Ray3d {
        origin: Vec3::ZERO,
        dir: Vec3::X,
        max_t: 8.0,
    };
    let hit = world
        .cast_ray(ray, QueryFilter3d::ALL.exclude_bodies(&ids[..2]))?
        .unwrap();
    assert_eq!(hit.body_id, ids[2]);
    let mut overlay = Overlay::default();
    world.debug_draw(DebugDrawFlags::ALL, &mut overlay);
    println!(
        "workers={} jobs={} moved={} entity0_y={:.4} ignored={} hook_modified={hook_modified} hook_solved={hook_solved} ray_entity={} lines={}",
        scheduler.worker_count(),
        scheduler.jobs.load(Ordering::Relaxed),
        world.moved_bodies().len(),
        positions[0].y,
        world.is_body_pair_ignored(ids[0], ids[1]),
        world.body_user_data(hit.body_id).unwrap(),
        overlay.0
    );
    Ok(())
}
