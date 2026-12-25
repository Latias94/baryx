use super::*;
use alloc::vec;
use baryx_foundation::math::{abs_f64, clamp_f64, sqrt_f64};

/// Opt-in mass redistribution and principal moment floor for a connected skeleton.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StabilizeParams {
    /// Lower bound on child mass divided by parent mass (positive).
    pub min_mass_ratio: f32,
    /// Upper bound on child mass divided by parent mass.
    pub max_mass_ratio: f32,
    /// Upper bound on the multiplier for the smallest principal moment (at least one).
    pub max_inertia_scale: f32,
    /// Minimum principal-moment isotropy ratio (`0.0..=1.0`) applied to leaf/end-effector bones
    /// (e.g. hands/feet) so thin distal capsules resist spin blowup under high-speed impacts.
    pub end_effector_inertia_ratio: f32,
}
impl Default for StabilizeParams {
    fn default() -> Self {
        Self {
            min_mass_ratio: 0.8,
            max_mass_ratio: 1.2,
            max_inertia_scale: 2.,
            end_effector_inertia_ratio: 0.25,
        }
    }
}
impl StabilizeParams {
    /// Stricter mass-ratio and end-effector inertia stabilization tuned for extreme
    /// 100:1 mass-ratio ragdolls subjected to high-speed projectile impacts.
    pub const fn high_impact() -> Self {
        Self {
            min_mass_ratio: 0.85,
            max_mass_ratio: 1.15,
            max_inertia_scale: 4.0,
            end_effector_inertia_ratio: 0.5,
        }
    }
}

impl RagdollAsset3d {
    /// Return a mass-preserving variant with bounded adjacent mass ratios. The reverse pass
    /// raises small principal moments toward the sum of the descendant subtree's moments
    /// and enforces an end-effector isotropy floor on leaf limbs.
    /// Collider density and geometry remain the authored values.
    pub fn stabilized(&self, params: StabilizeParams) -> Res<Self> {
        let StabilizeParams {
            min_mass_ratio: lo,
            max_mass_ratio: hi,
            max_inertia_scale: cap,
            end_effector_inertia_ratio: ee_ratio,
        } = params;
        finite([lo, hi, cap, ee_ratio].into_iter().all(f32::is_finite))?;
        check(lo > 0. && lo <= hi && cap >= 1. && (0.0..=1.0).contains(&ee_ratio))?;
        let mut asset = (*self.0).clone();
        let mut weights = vec![1_f64; asset.bones.len()];
        let mut total = 0.;
        for (i, bone) in asset.bones.iter().enumerate() {
            let mass = asset.masses[i].mass as f64;
            total += mass;
            if let Some(parent) = bone.parent {
                let ratio = mass / asset.masses[parent].mass as f64;
                weights[i] = weights[parent] * clamp_f64(ratio, lo as f64, hi as f64);
            }
        }
        let scale = total / weights.iter().sum::<f64>();
        let mut children = vec![0_f32; weights.len()];
        let mut has_child = vec![false; weights.len()];
        for bone in &asset.bones {
            if let Some(parent) = bone.parent {
                has_child[parent] = true;
            }
        }
        for (i, m) in asset.masses.iter_mut().enumerate().rev() {
            let mass = flush_subnormal_f32((weights[i] * scale) as f32);
            finite(mass.is_finite())?;
            check(mass > 0.)?;
            let (axes, mut moments) = principal(m.inertia);
            moments = moments * (mass / m.mass);
            let smallest = min_f32(moments.x, min_f32(moments.y, moments.z));
            let largest = max_f32(moments.x, max_f32(moments.y, moments.z));
            let target_floor = if has_child[i] {
                children[i]
            } else {
                largest * ee_ratio
            };
            let floor = min_f32(cap * smallest, target_floor);
            moments = Vec3::new(
                max_f32(floor, moments.x),
                max_f32(floor, moments.y),
                max_f32(floor, moments.z),
            );
            finite(moments.is_finite())?;
            check(smallest > 0.)?;
            if let Some(parent) = asset.bones[i].parent {
                children[parent] += max_f32(moments.x, max_f32(moments.y, moments.z)) + children[i];
            }
            m.mass = mass;
            m.inv_mass = 1. / mass;
            m.inertia = SymMat3::rotate_diagonal(axes, moments);
            m.inv_inertia = m.inertia.inverse_or_zero();
            check(m.inv_inertia.xx > 0. && m.inv_inertia.yy > 0. && m.inv_inertia.zz > 0.)?;
        }
        asset.stabilized = true;
        Ok(Self(Arc::new(asset)))
    }
}

// Fixed-order Jacobi diagonalization. Accumulate eigenvectors in columns so that
// raising a moment leaves tilted principal axes and products of inertia intact.
fn principal(t: SymMat3) -> (Mat3, Vec3) {
    let mut a =
        [[t.xx, t.xy, t.xz], [t.xy, t.yy, t.yz], [t.xz, t.yz, t.zz]].map(|row| row.map(f64::from));
    let mut axes = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    for _ in 0..8 {
        for (i, j, k) in [(0, 1, 2), (0, 2, 1), (1, 2, 0)] {
            let off = a[i][j];
            if abs_f64(off) <= 1e-14 * (a[i][i] + a[j][j]) {
                continue;
            }
            let tau = (a[j][j] - a[i][i]) / (2. * off);
            let tan = (if tau < 0. { -1. } else { 1. }) / (abs_f64(tau) + sqrt_f64(1. + tau * tau));
            let c = 1. / sqrt_f64(1. + tan * tan);
            let s = c * tan;
            a[i][i] -= tan * off;
            a[j][j] += tan * off;
            a[i][j] = 0.;
            a[j][i] = 0.;
            let rotate = |row: &mut [f64; 3]| {
                (row[i], row[j]) = (c * row[i] - s * row[j], s * row[i] + c * row[j]);
            };
            rotate(&mut a[k]);
            a[i][k] = a[k][i];
            a[j][k] = a[k][j];
            for row in &mut axes {
                rotate(row);
            }
        }
    }
    let col = |i: usize| Vec3::new(axes[0][i] as f32, axes[1][i] as f32, axes[2][i] as f32);
    (
        Mat3 {
            x_axis: col(0),
            y_axis: col(1),
            z_axis: col(2),
        },
        Vec3::new(a[0][0] as f32, a[1][1] as f32, a[2][2] as f32),
    )
}
