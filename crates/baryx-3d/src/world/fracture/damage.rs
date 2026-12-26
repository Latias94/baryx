use super::*;

/// Local impulse applied to one chunk and optionally propagated within a radius.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FractureDamageEvent3d {
    /// Chunk receiving the direct impulse.
    pub chunk: u32,
    /// Application point in asset-local coordinates.
    pub point: Vec3,
    /// Impulse in asset-local coordinates.
    pub impulse: Vec3,
    /// Propagation radius in metres. Zero affects only incident bonds.
    pub radius: f32,
}

impl FractureSystem3d {
    pub(super) fn accumulate(&mut self, events: &mut [FractureDamageEvent3d]) -> Res<bool> {
        for event in events.iter_mut() {
            finite(
                event.point.is_finite() && event.impulse.is_finite() && event.radius.is_finite(),
            )?;
            check(event.radius >= 0.0 && (event.chunk as usize) < self.asset.chunks.len())?;
            event.point = event.point.flush_subnormal();
            event.impulse = event.impulse.flush_subnormal();
            event.radius = flush_subnormal_f32(event.radius);
        }
        let components = |event: &FractureDamageEvent3d| {
            let p = event.point;
            let j = event.impulse;
            [p.x, p.y, p.z, j.x, j.y, j.z, event.radius]
        };
        events.sort_unstable_by(|left, right| {
            left.chunk.cmp(&right.chunk).then_with(|| {
                components(left)
                    .into_iter()
                    .zip(components(right))
                    .map(|(a, b)| a.total_cmp(&b))
                    .find(|order| !order.is_eq())
                    .unwrap_or(::core::cmp::Ordering::Equal)
            })
        });
        let mut changed = false;
        for event in events {
            if marked(&self.state.released_chunks, event.chunk as usize) {
                continue;
            }
            let magnitude = DVec3::from(event.impulse).length();
            // Direct hits only visit the CSR row. Radial hits can reach other
            // edges, so they traverse the canonical bond table once.
            let incident = if event.radius == 0.0 {
                self.asset.graph.incident_bonds(event.chunk)
            } else {
                None
            };
            let len = incident.map_or(self.asset.bonds.len(), <[u32]>::len);
            for offset in 0..len {
                let index = incident.map_or(offset, |row| row[offset] as usize);
                let bond = &self.asset.bonds[index];
                if marked(&self.state.broken_bonds, index)
                    || marked(&self.state.released_chunks, bond.a as usize)
                    || marked(&self.state.released_chunks, bond.b as usize)
                {
                    continue;
                }
                let weight = if bond.a == event.chunk || bond.b == event.chunk {
                    1.0
                } else {
                    let distance = (DVec3::from(event.point) - DVec3::from(bond.centroid)).length();
                    if distance >= f64::from(event.radius) {
                        continue;
                    }
                    1.0 - distance / f64::from(event.radius)
                };
                let damage = max_f64(0.0, magnitude * weight - f64::from(bond.impulse_threshold));
                let health = &mut self.state.bond_health[index];
                *health = flush_subnormal_f32(max_f64(0.0, f64::from(*health) - damage) as f32);
                if *health == 0.0 {
                    mark(&mut self.state.broken_bonds, index);
                    changed = true;
                }
            }
        }
        Ok(changed)
    }
}
