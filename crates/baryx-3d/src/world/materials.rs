use super::*;

/// Queries use primitive IDs, while clustered grid contacts use cell ordinals.
pub(super) fn subshape_material(shape: &ShapeDesc3d, subshape: u32) -> u16 {
    let id = match shape.shape.baked() {
        Shape3d::Voxels(g) => g
            .decode_subshape_id(subshape)
            .map_or(0, |(x, y, z, _, _)| g.cell_material(x, y, z)),
        Shape3d::HeightField(g) => g
            .decode_subshape_id(subshape)
            .map_or(0, |(x, z, _)| g.cell_material(x, z)),
        Shape3d::TriMesh(mesh) => {
            if mesh.triangle_materials().is_empty() {
                0
            } else {
                mesh.surface_by_subshape(subshape).map_or(0, |(_, id)| id)
            }
        }
        _ => 0,
    };
    if id == 0 { shape.material_id } else { id }
}
pub(super) fn contact_material(d: &ShapeDesc3d, cell: u32) -> u16 {
    let primitive = match d.shape.baked() {
        Shape3d::Voxels(_) => cell.saturating_mul(12),
        Shape3d::HeightField(_) => cell.saturating_mul(2),
        _ => cell,
    };
    subshape_material(d, primitive)
}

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
    pub(super) fn normalized(self, id: u16) -> Res<Self> {
        let coefficients = self.coefficients();
        finite(coefficients.iter().all(|value| value.is_finite()))?;
        check(id != 0 && self.restitution <= 1. && coefficients.iter().all(|&value| value >= 0.))?;
        let [friction, restitution, rolling_resistance, twist_resistance] =
            coefficients.map(flush_subnormal_f32);
        Ok(Self {
            friction,
            restitution,
            rolling_resistance,
            twist_resistance,
            ..self
        })
    }
}

pub(super) fn lookup(table: &[(u16, PhysicsMaterial3d)], id: u16) -> Option<PhysicsMaterial3d> {
    if id == 0 {
        return None;
    }
    table
        .binary_search_by_key(&id, |entry| entry.0)
        .ok()
        .map(|i| table[i].1)
}

impl<P: WorldPos3> State<P> {
    pub(super) fn material(&self, id: u16) -> Option<PhysicsMaterial3d> {
        lookup(&self.materials, id)
    }
}

impl<P: WorldPos3> World3dCore<P> {
    /// Registers or replaces a sub-shape material. Zero is reserved. Restitution must be in [0, 1] and other coefficients finite and nonnegative.
    pub fn register_material(
        &mut self,
        id: impl Into<MaterialId>,
        material: PhysicsMaterial3d,
    ) -> Res {
        let id = id.into().0;
        let material = material.normalized(id)?;
        let index = self.s.materials.binary_search_by_key(&id, |entry| entry.0);
        match index {
            Ok(i) if self.s.materials[i].1 == material => return Ok(()),
            Err(_) => {
                let table = Arc::make_mut(&mut self.s.materials);
                reserve(table, table.len() + 1)?;
            }
            _ => {}
        }
        self.wake_for_material_change()?;
        let table = Arc::make_mut(&mut self.s.materials);
        match index {
            Ok(i) => table[i].1 = material,
            Err(i) => table.insert(i, (id, material)),
        }
        Ok(())
    }

    /// Removes a sub-shape material and returns its previous value.
    pub fn remove_material(&mut self, id: impl Into<MaterialId>) -> Option<PhysicsMaterial3d> {
        let index = self
            .s
            .materials
            .binary_search_by_key(&id.into().0, |entry| entry.0)
            .ok()?;
        self.wake_for_material_change().ok()?;
        Some(Arc::make_mut(&mut self.s.materials).remove(index).1)
    }

    /// Returns the material currently registered for an ID.
    pub fn material(&self, id: impl Into<MaterialId>) -> Option<PhysicsMaterial3d> {
        self.s.material(id.into().0)
    }
}
