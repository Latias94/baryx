use super::*;

/// Flat connectivity shared across instances. Broken edges are tracked per instance.
#[derive(Debug)]
pub struct FractureGraph3d {
    pub(super) offsets: Vec<u32>,
    pub(super) adjacency: Vec<u32>,
}

impl FractureGraph3d {
    /// Canonically ordered incident bond indices for a chunk.
    pub fn incident_bonds(&self, chunk: u32) -> Option<&[u32]> {
        let row = self.offsets.get(chunk as usize..)?.first_chunk::<2>()?;
        Some(&self.adjacency[row[0] as usize..row[1] as usize])
    }
}

pub(super) fn marked(bits: &[u64], index: usize) -> bool {
    bits[index / 64] & (1 << (index % 64)) != 0
}

pub(super) fn mark(bits: &mut [u64], index: usize) {
    bits[index / 64] |= 1 << (index % 64);
}

impl FractureSystem3d {
    pub(super) fn flood(&mut self, start: usize) {
        self.queue.clear();
        self.queue.push(start as u32);
        mark(&mut self.visited, start);
        let mut cursor = 0;
        while cursor < self.queue.len() {
            let chunk = self.queue[cursor];
            cursor += 1;
            for &index in self.asset.graph.incident_bonds(chunk).unwrap_or_default() {
                if marked(&self.state.broken_bonds, index as usize) {
                    continue;
                }
                let bond = self.asset.bonds[index as usize];
                let other = (if bond.a == chunk { bond.b } else { bond.a }) as usize;
                if !marked(&self.visited, other) {
                    mark(&mut self.visited, other);
                    self.queue.push(other as u32);
                }
            }
        }
    }
}
