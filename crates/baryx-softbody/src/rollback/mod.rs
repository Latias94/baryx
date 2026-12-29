//! Canonical v1 snapshots. The version and reserved flags frame the payload,
//! while the configuration fingerprint and state fields form the simulation digest.
mod codec;
#[cfg(test)]
mod tests;

use crate::{Result, SoftBodyAsset3d, finite, require, state::Frame};
use alloc::vec::Vec;
use baryx_3d::{DVec3, PhysicsError, WorldPos3};
use baryx_foundation::{
    binary::{BinaryReader, BinaryWriter},
    hash::CanonicalHasher,
};

// Fixed-width v1 records, including the shape/zone discriminator and padding.
const COLLIDER_BYTES: usize = 80;
const WIND_ZONE_BYTES: usize = 40;
const FLAG_SLEEPING: u32 = 1 << 0;
const FLAG_SKINNED_INIT: u32 = 1 << 1;
const FLAG_SKINNED_HAS_PREV: u32 = 1 << 2;

const SEC_TEARS: u32 = 1 << 0;
const SEC_LOCAL_SPACE: u32 = 1 << 1;
const SEC_RODS: u32 = 1 << 2;
const SEC_LOCAL_COLLIDERS: u32 = 1 << 3;
const SEC_WIND_ZONES: u32 = 1 << 4;
const SEC_LOD: u32 = 1 << 5;
const SEC_PLASTICITY: u32 = 1 << 6;
const SEC_VERTEX_SPLIT: u32 = 1 << 7;
const SEC_ANIM_TARGETS: u32 = 1 << 8;
const SEC_FRAME_META: u32 = 1 << 9;
const SEC_MANUAL_PINS: u32 = 1 << 10;
const ALL_SECTIONS: u32 = SEC_TEARS
    | SEC_LOCAL_SPACE
    | SEC_RODS
    | SEC_LOCAL_COLLIDERS
    | SEC_WIND_ZONES
    | SEC_LOD
    | SEC_PLASTICITY
    | SEC_VERTEX_SPLIT
    | SEC_ANIM_TARGETS
    | SEC_FRAME_META
    | SEC_MANUAL_PINS;

impl<P: WorldPos3> Frame<P> {
    pub(crate) fn rebase(&mut self, delta: DVec3) -> Result {
        finite(delta.is_finite())?;
        let f = self;
        let shift = |pos: P| {
            let p = pos.to_dvec3();
            P::from_dvec3(DVec3::new(p.x - delta.x, p.y - delta.y, p.z - delta.z))
        };
        f.origin = shift(f.origin);
        if f.local_frame_active {
            f.ref_pos = shift(f.ref_pos);
            f.prev_ref_pos = shift(f.prev_ref_pos);
        }
        for z in &mut f.wind_zones[..f.wind_zone_count] {
            z.shift_origin(delta)?;
        }
        f.validate()
    }

    pub(crate) fn capture(&self, asset: &SoftBodyAsset3d, config: &[u8; 32], out: &mut Vec<u8>) {
        // Warm the buffer for a change of topology or newly active sections.
        // Respect an existing caller-provided buffer even when it is smaller
        // than the theoretical maximum but fits the current frame.
        if out.capacity() == 0 {
            let split = if self.split_capacity > 0 {
                8 + 60 * self.split_capacity
                    + 4 * self.base_particles
                    + 12 * self.dyn_faces.len()
                    + 8 * self.dyn_edges.len()
                    + 8 * self.extra_edge_capacity
                    + 4 * self.dyn_extra_torn_edges.len()
                    + 16 * self.dyn_bends.len()
                    + 4 * self.split_edge_marks.len()
            } else {
                0
            };
            let masks = self.manual_pins.len()
                + self.torn_edges.len()
                + self.torn_faces.len()
                + self.torn_bends.len();
            // Header, local frame, LOD, section counts, flags and frame metadata.
            const FIXED_BYTES: usize = 36 + 72 + 4 + 132 + 16 + 4 + 8 + 8 + 4 + 28;
            let max_bytes = FIXED_BYTES
                + (48 + 24) * self.base_particles
                + 36 * self.skinned_curr.len()
                + 4 * masks
                + 28 * self.rod_rotations.len()
                + COLLIDER_BYTES * self.max_local_colliders
                + WIND_ZONE_BYTES * self.max_wind_zones
                + 4 * (self.plastic_edge_rest.len() + self.plastic_bend_rest.len())
                + split;
            if out.try_reserve(max_bytes).is_err() {
                return;
            }
        }
        let start = out.len();
        let mut w = BinaryWriter::new(out);
        let result = (|| {
            w.u16(1)?;
            w.u16(0)?;
            w.bytes(config)?;
            self.encode(asset, &mut w)
        })();
        // The participant API is infallible. Never append a partial record.
        if result.is_err() {
            out.truncate(start);
        }
    }

    pub(crate) fn hash(&self, asset: &SoftBodyAsset3d, config: &[u8; 32], h: &mut CanonicalHasher) {
        for bytes in config.as_chunks::<4>().0 {
            h.push_u32(u32::from_le_bytes(*bytes));
        }
        // Hashing a validated frame has no fallible output operations.
        let _ = self.encode(asset, h);
    }

    pub(crate) fn decode_checked(
        &mut self,
        asset: &SoftBodyAsset3d,
        config: &[u8; 32],
        bytes: &[u8],
    ) -> Result {
        self.decode_v1(asset, config, bytes).map_err(|e| match e {
            PhysicsError::BinaryMalformed => PhysicsError::InvalidParameter,
            other => other,
        })
    }

    fn decode_v1(&mut self, asset: &SoftBodyAsset3d, config: &[u8; 32], bytes: &[u8]) -> Result {
        let mut r = BinaryReader::new(bytes);
        require((r.u16()?, r.u16()?) == (1, 0) && r.bytes(config.len())? == config)?;
        let mut canonical = BinaryReader::new(&bytes[r.position()..]);
        self.decode(asset, &mut r)?;
        require(r.remaining() == 0)?;
        self.validate()?;
        if !self.split_dirty {
            // When vertex-split has not rewritten faces/bends, tear dependencies remain exact;
            // unconditionally rebuild from torn_edges to reject forged torn faces/bends even when
            // torn_edges is all zeros.
            let f = &mut *self;
            f.torn_faces.fill(0);
            f.torn_bends.fill(0);
            for (i, &word) in f.torn_edges.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    let edge = i * 32 + bits.trailing_zeros() as usize;
                    asset
                        .tears
                        .mark_dependents(edge, &mut f.torn_faces, &mut f.torn_bends);
                    bits &= bits - 1;
                }
            }
        }

        // Compare the unique encoding directly against the input, including
        // inactive fields, narrowing, optional sections and rebuilt tear masks.
        self.encode(asset, &mut canonical)?;
        require(canonical.remaining() == 0)
    }
}
