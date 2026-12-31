//! Shared by the byte stream and the deterministic root contract suite.
use super::{d2, d3};
use d2::{ContactHookScope, ContactResponseMode};

pub(super) struct Hooks(pub u8);
impl Hooks {
    fn scope(&self) -> ContactHookScope {
        if self.0 & 4 == 0 {
            ContactHookScope::OptInShapes
        } else {
            ContactHookScope::All
        }
    }
    fn mode(&self) -> ContactResponseMode {
        match self.0 & 3 {
            0 => ContactResponseMode::Solve,
            1 | 2 => ContactResponseMode::Sensor,
            _ => ContactResponseMode::Ignore,
        }
    }
    fn scale(&self) -> d2::ContactMassScale2d {
        let scale = [1. / 1024., 0.5, 1., 2.][usize::from((self.0 >> 3) & 3)];
        d2::ContactMassScale2d::new(scale, 1., scale, 1.)
    }
}
impl d2::PhysicsHooks2d for Hooks {
    fn hook_scope(&self) -> ContactHookScope {
        self.scope()
    }
    fn modify_solver_contacts(&self, _: d2::ContactContext2d, c: &mut d2::SolverContact2d) {
        c.mode = self.mode();
        c.enabled = self.0 & 3 != 2;
        c.mass_scale = self.scale();
        c.report_solved = true;
    }
    fn on_contact_solved(&self, _: d2::ContactContext2d, i: d2::ContactImpulse2d) {
        assert!(
            i.load.is_finite()
                && i.normal.is_finite()
                && i.point_loads.into_iter().all(f32::is_finite)
        );
        assert!(i.friction.is_finite() && i.rolling.is_finite());
    }
}
impl d3::PhysicsHooks3d for Hooks {
    fn hook_scope(&self) -> ContactHookScope {
        self.scope()
    }
    fn modify_solver_contacts(&self, c: &mut d3::SolverContact3d) {
        c.mode = self.mode();
        c.enabled = self.0 & 3 != 2;
        c.mass_scale = self.scale();
        c.report_solved = true;
    }
    fn on_contact_solved(&self, _: d3::ContactContext3d, i: d3::ContactImpulse3d) {
        assert!(
            i.load.is_finite()
                && i.normal.is_finite()
                && i.point_loads.into_iter().all(f32::is_finite)
        );
        assert!(i.friction.is_finite() && i.rolling.is_finite() && i.twist.is_finite());
    }
}

pub(super) fn edit_material(world: &mut d3::World3d, byte: u8) {
    let id = 1 + u16::from(byte & 1);
    if byte & 2 == 0 {
        let material = d3::PhysicsMaterial3d {
            friction: f32::from(byte) / 255.,
            ..Default::default()
        };
        world.register_material(id, material).unwrap();
        assert_eq!(world.material(id), Some(material));
    } else {
        let prior = world.material(id);
        assert_eq!(world.remove_material(id), prior);
        assert!(world.material(id).is_none());
    }
}

macro_rules! reserve {
    ($world:ident,$byte:expr) => {{
        let pairs = 128 + usize::from($byte);
        let capacity = $world.validate_rollback_capacity(64, 128, pairs, 8);
        match capacity {
            Ok(()) => {
                $world.reserve_rollback_capacity(64, 128, pairs, 8).unwrap();
                $world
                    .validate_rollback_capacity(64, 128, pairs, 8)
                    .unwrap();
            }
            Err(err) => assert_eq!(err, d2::PhysicsError::CapacityExceeded),
        }
    }};
}
pub(super) use reserve;
