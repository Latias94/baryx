use super::*;

/// Sub-shape material key. Zero selects the shape's own coefficients.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(transparent)]
pub struct MaterialId(pub u16);
impl From<u16> for MaterialId {
    fn from(id: u16) -> Self {
        Self(id)
    }
}
/// Uses the same precedence and combination rules as shape coefficients.
pub type MaterialCombineMode = CoefficientCombineRule;

/// Surface coefficients for a registered sub-shape material ID.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicsMaterial3d {
    /// Sliding friction coefficient.
    pub friction: f32,
    /// Restitution coefficient.
    pub restitution: f32,
    /// Rolling resistance length in metres.
    pub rolling_resistance: f32,
    /// Twist resistance length in metres.
    pub twist_resistance: f32,
    /// Rule used when combining sliding friction.
    pub friction_rule: CoefficientCombineRule,
    /// Rule used when combining restitution.
    pub restitution_rule: CoefficientCombineRule,
    /// Application data passed to the world's custom combiners.
    pub user_data: u64,
}

impl Default for PhysicsMaterial3d {
    fn default() -> Self {
        Self {
            friction: 0.6,
            restitution: 0.,
            rolling_resistance: 0.,
            twist_resistance: 0.,
            friction_rule: CoefficientCombineRule::DEFAULT_FRICTION,
            restitution_rule: CoefficientCombineRule::DEFAULT_RESTITUTION,
            user_data: 0,
        }
    }
}

impl PhysicsMaterial3d {
    pub(super) fn shape(d: &ShapeDesc3d) -> Self {
        Self {
            friction: d.friction,
            restitution: d.restitution,
            rolling_resistance: d.rolling_resistance,
            twist_resistance: d.twist_resistance,
            friction_rule: d.friction_combine_rule,
            restitution_rule: d.restitution_combine_rule,
            user_data: d.user_data,
        }
    }
    pub(super) fn coefficients(self) -> [f32; 4] {
        [
            self.friction,
            self.restitution,
            self.rolling_resistance,
            self.twist_resistance,
        ]
    }
}

impl<P: WorldPos3> State<P> {
    pub(super) fn register_material(&mut self, id: u16, material: PhysicsMaterial3d) -> Res {
        let coefficients = material.coefficients();
        finite(coefficients.iter().all(|value| value.is_finite()))?;
        check(
            id != 0 && material.restitution <= 1. && coefficients.iter().all(|&value| value >= 0.),
        )?;
        let index = usize::from(id);
        let table = Arc::make_mut(&mut self.materials);
        if index >= table.len() {
            reserve(table, index + 1)?;
            table.resize(index + 1, None);
        }
        table[index] = Some(material);
        Ok(())
    }

    fn remove_material(&mut self, id: u16) -> Option<PhysicsMaterial3d> {
        let previous = self.material(id)?;
        let table = Arc::make_mut(&mut self.materials);
        table[usize::from(id)] = None;
        table.truncate(
            table
                .iter()
                .rposition(Option::is_some)
                .map_or(0, |index| index + 1),
        );
        Some(previous)
    }

    pub(super) fn material(&self, id: u16) -> Option<PhysicsMaterial3d> {
        self.materials.get(usize::from(id)).copied().flatten()
    }
}

impl<P: WorldPos3> World3dCore<P> {
    /// Registers or replaces a sub-shape material. Zero is reserved. Restitution must be in [0, 1] and other coefficients finite and nonnegative.
    pub fn register_material(
        &mut self,
        id: impl Into<MaterialId>,
        material: PhysicsMaterial3d,
    ) -> Res {
        self.s.register_material(id.into().0, material)
    }

    /// Removes a sub-shape material and returns its previous value.
    pub fn remove_material(&mut self, id: impl Into<MaterialId>) -> Option<PhysicsMaterial3d> {
        self.s.remove_material(id.into().0)
    }

    /// Returns the material currently registered for an ID.
    pub fn material(&self, id: impl Into<MaterialId>) -> Option<PhysicsMaterial3d> {
        self.s.material(id.into().0)
    }
}
