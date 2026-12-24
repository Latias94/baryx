use crate::{
    hull::{Envelope, boundary},
    voxelize::Cell,
};
use alloc::vec::Vec;

pub(crate) struct Part {
    pub cells: Vec<Cell>,
    pub hull: Envelope,
    pub depth: u32,
}
impl Part {
    pub fn new(cells: Vec<Cell>, depth: u32) -> Self {
        let hull = Envelope::build(boundary(&cells));
        Self { cells, hull, depth }
    }
    pub fn error(&self) -> usize {
        self.hull.volume.saturating_sub(self.cells.len())
    }
    pub fn union(&self, other: &Self) -> Envelope {
        Envelope::build(
            self.hull
                .corners
                .iter()
                .chain(&other.hull.corners)
                .copied()
                .collect(),
        )
    }
}

pub(crate) fn total_volume(parts: &[Part]) -> usize {
    if let [part] = parts {
        return part.hull.volume;
    }
    if parts.is_empty() {
        return 0;
    }
    Envelope::build(
        parts
            .iter()
            .flat_map(|p| p.hull.corners.iter().copied())
            .collect(),
    )
    .volume
}
