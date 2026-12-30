use baryx_foundation::{error::PhysicsError, id::BodyId};

/// Sorted, generation-aware collision exclusions shared by snapshot roots.
#[derive(Clone, Debug, Default)]
pub struct IgnoredPairs(alloc::sync::Arc<PairDirectory>);

#[derive(Clone, Debug, Default)]
struct PairDirectory {
    pairs: alloc::vec::Vec<(BodyId, BodyId)>,
    masks: alloc::vec::Vec<u64>,
}
impl IgnoredPairs {
    /// Whether two snapshots still share the same exclusion directory.
    pub fn shares_root(&self, other: &Self) -> bool {
        alloc::sync::Arc::ptr_eq(&self.0, &other.0)
    }
    /// Canonical union of all layers.
    pub fn entries(&self) -> &[(BodyId, BodyId)] {
        &self.0.pairs
    }
    /// Source bits parallel to the sorted entries. Bit zero belongs to the host.
    pub fn masks(&self) -> &[u64] {
        &self.0.masks
    }
    /// All owners of a pair, in either order.
    pub fn mask(&self, a: BodyId, b: BodyId) -> u64 {
        self.entries()
            .binary_search(&(a.min(b), a.max(b)))
            .map_or(0, |i| self.0.masks[i])
    }
    /// Test the union of all exclusions.
    pub fn contains(&self, a: BodyId, b: BodyId) -> bool {
        self.mask(a, b) != 0
    }
    /// Change the host layer only.
    pub fn set(&mut self, a: BodyId, b: BodyId, value: bool) {
        let old = self.mask(a, b);
        self.set_mask(a, b, if value { old | 1 } else { old & !1 });
    }
    /// Install the complete validated source mask for a pair.
    pub fn set_mask(&mut self, a: BodyId, b: BodyId, mask: u64) {
        let key = (a.min(b), a.max(b));
        match self.entries().binary_search(&key) {
            Ok(i) if mask != self.0.masks[i] => {
                let d = alloc::sync::Arc::make_mut(&mut self.0);
                if mask == 0 {
                    d.pairs.remove(i);
                    d.masks.remove(i);
                } else {
                    d.masks[i] = mask;
                }
            }
            Err(i) if mask != 0 => {
                let d = alloc::sync::Arc::make_mut(&mut self.0);
                d.pairs.insert(i, key);
                d.masks.insert(i, mask);
            }
            _ => {}
        }
    }
    /// Release all layers for a retired generation.
    pub fn retire(&mut self, id: BodyId) {
        if self.entries().iter().any(|&(a, b)| a == id || b == id) {
            let d = alloc::sync::Arc::make_mut(&mut self.0);
            let mut i = 0;
            d.pairs.retain(|&(a, b)| {
                let keep = a != id && b != id;
                if !keep {
                    d.masks[i] = 0;
                }
                i += 1;
                keep
            });
            d.masks.retain(|&m| m != 0);
        }
    }
    /// Encode host-only pairs in their original format. Reversed endpoints
    /// introduce a non-default mask, impossible in a legacy sorted pair.
    pub fn encode_binary(
        &self,
        w: &mut baryx_foundation::binary::BinaryWriter<'_>,
    ) -> Result<(), PhysicsError> {
        w.u64(self.entries().len() as u64)?;
        for (&(a, b), &mask) in self.entries().iter().zip(self.masks()) {
            if mask == 1 {
                w.u64(a.raw())?;
                w.u64(b.raw())?;
            } else {
                w.u64(b.raw())?;
                w.u64(a.raw())?;
                w.u64(mask)?;
            }
        }
        Ok(())
    }
    /// Read the ownership suffix and normalize the pair before ordering checks.
    pub fn decode_pair(
        a: BodyId,
        b: BodyId,
        r: &mut baryx_foundation::binary::BinaryReader<'_>,
    ) -> Result<(BodyId, BodyId, u64), PhysicsError> {
        if a <= b {
            return Ok((a, b, 1));
        }
        let mask = r.u64()?;
        if mask < 2 {
            return Err(PhysicsError::BinaryMalformed);
        }
        Ok((b, a, mask))
    }
    /// Hash logical exclusions by slot, independently of allocation generations.
    pub fn encode_semantic(&self, h: &mut baryx_foundation::hash::CanonicalHasher) {
        h.push_u64(self.entries().len() as u64);
        for (&(a, b), &mask) in self.entries().iter().zip(self.masks()) {
            h.push_u32(a.index.min(b.index));
            h.push_u32(a.index.max(b.index));
            h.push_u64(mask);
        }
    }
    /// Include ownership while preserving legacy host-only hashes.
    pub fn encode_canonical(&self, h: &mut baryx_foundation::hash::CanonicalHasher) {
        if !self.entries().is_empty() {
            h.push_u32(0x50414952);
            h.push_u64(self.entries().len() as u64);
            for (&(a, b), &mask) in self.entries().iter().zip(self.masks()) {
                if mask == 1 {
                    h.push_u64(a.raw());
                    h.push_u64(b.raw());
                } else {
                    h.push_u64(b.raw());
                    h.push_u64(a.raw());
                    h.push_u64(mask);
                }
            }
        }
    }
}
