mod codec;
mod debug_reader;
mod view;
use crate::{
    Result, SoftBodyAsset3d, finite, require,
    state::{Frame, Pin, is_bit_set},
};
use alloc::vec::Vec;
use baryx_3d::{DVec3, Quat, Vec3, WorldPos3};
use baryx_foundation::{hash::CanonicalHasher, math::flush_subnormal_f32};
use codec::max_wire_words;
pub(crate) use view::FrameView;
const HEADER_WORDS: usize = 18;
const PARTICLE_STRIDE: usize = 12;
const SKINNED_STRIDE: usize = 9;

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

const LOCAL_SPACE_WORDS: usize = 33;
const LOD_WORDS: usize = 4;
const FRAME_META_WORDS: usize = 7; // initial_rot(4) + recenter_offset(3)
const SPARE_PARTICLE_STRIDE: usize = 15; // tag, body.idx, body.gen, x(3), vel(3), anchor(3), inv_mass, radius, parent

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
        // Include the optional manual-pin mask and its trailing presence byte.
        out.reserve(33 + 4 * (max_wire_words(asset, self) + asset.particle_count().div_ceil(32)));
        out.extend_from_slice(config);
        self.encode_canonical(asset, self.section_mask(asset), &mut [0; 9], |w| {
            out.extend_from_slice(&w.to_le_bytes())
        });
    }
    pub(crate) fn hash(&self, asset: &SoftBodyAsset3d, config: &[u8; 32], h: &mut CanonicalHasher) {
        for w in config.as_chunks::<4>().0 {
            h.push_u32(u32::from_le_bytes(*w));
        }
        self.encode_canonical(asset, self.section_mask(asset), &mut [0; 9], |w| {
            h.push_u32(w)
        });
    }
    pub(crate) fn decode_checked(
        &mut self,
        asset: &SoftBodyAsset3d,
        config: &[u8; 32],
        bytes: &[u8],
    ) -> Result {
        if bytes.len() < 32 || !(bytes.len() - 32).is_multiple_of(4) {
            return Err(baryx_3d::PhysicsError::InvalidParameter);
        }
        require(bytes.starts_with(config))?;
        let word_count = (bytes.len() - 32) / 4;
        require(word_count > 0 && word_count <= max_wire_words(asset, self))?;

        let mut words = bytes[32..]
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes);

        self.decode_canonical(asset, word_count, words.clone())?;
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

        // Reject noncanonical tags, unused payload bits, forged masks, and narrowing overflow.
        let mask = self.section_mask(asset);
        let mut dummy_offsets = [0u32; 9];
        let mut valid = true;
        self.encode_canonical(asset, mask, &mut dummy_offsets, |w| {
            valid &= words.next() == Some(w);
        });
        require(valid && words.next().is_none())?;
        Ok(())
    }
}
fn xyz(p: Vec3) -> [u32; 3] {
    [p.x, p.y, p.z].map(|v| flush_subnormal_f32(v).to_bits())
}

fn xyzw(q: Quat) -> [u32; 4] {
    [q.x, q.y, q.z, q.w].map(|v| flush_subnormal_f32(v).to_bits())
}
