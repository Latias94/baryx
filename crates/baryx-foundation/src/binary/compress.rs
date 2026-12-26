//! Deterministic, `#![no_std]`, zero-`unsafe`, OOM-hardened LZ77/RLE block codec (`BXLZ`).
//!
//! Used by `BARYXREC` v1 and `BARYXSTR` v1 streaming recordings when `RECORDING_FLAG_COMPRESSED`
//! is enabled. The decoder verifies exact uncompressed size bounds before every write and
//! never trusts the declared uncompressed size for upfront full allocation, preventing memory
//! exhaustion from adversarial or truncated inputs.

use crate::error::PhysicsError;
use alloc::vec::Vec;

/// Fixed 4-byte wire magic prefix for compressed Baryx recording blocks.
pub const COMPRESS_MAGIC: &[u8; 4] = b"BXLZ";

const HEADER_LEN: usize = 12; // 4-byte magic + u64 uncompressed_len
const HASH_BITS: usize = 12;
const HASH_SIZE: usize = 1 << HASH_BITS;
const MAX_OFFSET: usize = 65_536;
const MIN_MATCH_LEN: usize = 4;
const MAX_LITERAL_CHUNK: usize = 128 + u16::MAX as usize;
const MAX_MATCH_CHUNK: usize = 67 + u16::MAX as usize;

#[inline]
fn hash4(bytes: &[u8]) -> usize {
    let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    (word.wrapping_mul(2_654_435_761) >> (32 - HASH_BITS)) as usize
}

fn emit_literals(mut slice: &[u8], out: &mut Vec<u8>) -> Result<(), PhysicsError> {
    while !slice.is_empty() {
        let take = slice.len().min(MAX_LITERAL_CHUNK);
        let overhead = if take <= 127 { 1 } else { 3 };
        out.try_reserve(overhead + take)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        if take <= 127 {
            out.push((take - 1) as u8);
        } else {
            out.push(127);
            let extra = (take - 128) as u16;
            out.extend_from_slice(&extra.to_le_bytes());
        }
        out.extend_from_slice(&slice[..take]);
        slice = &slice[take..];
    }
    Ok(())
}

fn emit_match(offset: usize, mut match_len: usize, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
    debug_assert!((1..=MAX_OFFSET).contains(&offset));
    debug_assert!(match_len >= MIN_MATCH_LEN);
    let long_offset = offset > 256;
    while match_len > 0 {
        let take = if match_len > MAX_MATCH_CHUNK {
            if match_len - MAX_MATCH_CHUNK < MIN_MATCH_LEN {
                MAX_MATCH_CHUNK - MIN_MATCH_LEN
            } else {
                MAX_MATCH_CHUNK
            }
        } else {
            match_len
        };
        let mut token = 0x80u8;
        if long_offset {
            token |= 0x40;
        }
        out.try_reserve(5)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        if take <= 66 {
            token |= (take - MIN_MATCH_LEN) as u8;
            out.push(token);
        } else {
            token |= 63;
            out.push(token);
            let extra = (take - 67) as u16;
            out.extend_from_slice(&extra.to_le_bytes());
        }
        if long_offset {
            let raw = (offset - 1) as u16;
            out.extend_from_slice(&raw.to_le_bytes());
        } else {
            out.push((offset - 1) as u8);
        }
        match_len -= take;
    }
    Ok(())
}

/// Deterministically compresses `input` into a self-describing `BXLZ` block.
///
/// The destination buffer `out` is replaced atomically only on success.
pub fn compress_block(input: &[u8], out: &mut Vec<u8>) -> Result<(), PhysicsError> {
    let mut encoded = Vec::new();
    let initial_cap = HEADER_LEN.saturating_add(input.len() / 2);
    encoded
        .try_reserve(initial_cap)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    encoded.extend_from_slice(COMPRESS_MAGIC);
    encoded.extend_from_slice(&(input.len() as u64).to_le_bytes());

    if input.len() < MIN_MATCH_LEN {
        emit_literals(input, &mut encoded)?;
        *out = encoded;
        return Ok(());
    }

    let mut table = Vec::new();
    table
        .try_reserve_exact(HASH_SIZE)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    table.resize(HASH_SIZE, u32::MAX);

    let mut anchor = 0usize;
    let mut pos = 0usize;
    let limit = input.len() - MIN_MATCH_LEN;

    while pos <= limit {
        // Fast RLE check (offset == 1) for zero runs and constant padding.
        let rle_match = pos > 0
            && input[pos - 1] == input[pos]
            && input[pos] == input[pos + 1]
            && input[pos] == input[pos + 2]
            && input[pos] == input[pos + 3];

        let h = hash4(&input[pos..pos + 4]);
        let cand = table[h];
        if pos <= u32::MAX as usize {
            table[h] = pos as u32;
        }

        let chosen = if rle_match {
            Some(1usize)
        } else if cand != u32::MAX {
            let cand_pos = cand as usize;
            let offset = pos.saturating_sub(cand_pos);
            if (1..=MAX_OFFSET).contains(&offset)
                && input[cand_pos..cand_pos + 4] == input[pos..pos + 4]
            {
                Some(offset)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(offset) = chosen {
            let mut match_len = MIN_MATCH_LEN;
            let max_len = input.len() - pos;
            if offset == 1 {
                let b = input[pos - 1];
                while match_len < max_len && input[pos + match_len] == b {
                    match_len += 1;
                }
            } else {
                let base = pos - offset;
                while match_len < max_len && input[base + match_len] == input[pos + match_len] {
                    match_len += 1;
                }
            }

            if anchor < pos {
                emit_literals(&input[anchor..pos], &mut encoded)?;
            }
            emit_match(offset, match_len, &mut encoded)?;

            // Populate hash entries near the end of long matches for better back-reference hits.
            if match_len >= 6
                && pos + match_len <= limit
                && pos + match_len - 2 <= u32::MAX as usize
            {
                let tail = pos + match_len - 2;
                table[hash4(&input[tail..tail + 4])] = tail as u32;
            }

            pos += match_len;
            anchor = pos;
        } else {
            pos += 1;
        }
    }

    if anchor < input.len() {
        emit_literals(&input[anchor..], &mut encoded)?;
    }

    *out = encoded;
    Ok(())
}

pub(super) fn decoded_len(input: &[u8]) -> Result<usize, PhysicsError> {
    if input.len() < HEADER_LEN || &input[..4] != COMPRESS_MAGIC {
        return Err(PhysicsError::BinaryMalformed);
    }
    let expected_u64 = u64::from_le_bytes([
        input[4], input[5], input[6], input[7], input[8], input[9], input[10], input[11],
    ]);
    usize::try_from(expected_u64).map_err(|_| PhysicsError::CapacityExceeded)
}

/// Validates and decompresses a `BXLZ` block into `out`, enforcing `max_output_bytes`.
///
/// Rejects truncated streams, invalid back-reference offsets, length overflows, zip-bomb
/// claims exceeding `max_output_bytes`, and trailing garbage deterministically without
/// mutating `out`.
pub fn decompress_block(
    input: &[u8],
    max_output_bytes: usize,
    out: &mut Vec<u8>,
) -> Result<(), PhysicsError> {
    let expected_len = decoded_len(input)?;
    if expected_len > max_output_bytes {
        return Err(PhysicsError::CapacityExceeded);
    }

    // Reserve conservatively so a tiny forged header claiming a huge length cannot OOM upfront.
    let initial_cap = expected_len.min(input.len().saturating_mul(8).max(64));
    let mut decoded = Vec::new();
    decoded
        .try_reserve(initial_cap)
        .map_err(|_| PhysicsError::CapacityExceeded)?;

    let mut pos = HEADER_LEN;
    while pos < input.len() {
        let token = input[pos];
        pos += 1;

        if token & 0x80 == 0 {
            let low = (token & 0x7F) as usize;
            let lit_len = if low < 127 {
                low + 1
            } else {
                let extra_bytes = input
                    .get(pos..pos.checked_add(2).ok_or(PhysicsError::BinaryMalformed)?)
                    .ok_or(PhysicsError::BinaryMalformed)?;
                pos += 2;
                128 + u16::from_le_bytes([extra_bytes[0], extra_bytes[1]]) as usize
            };
            let end = pos
                .checked_add(lit_len)
                .ok_or(PhysicsError::BinaryMalformed)?;
            let lit = input.get(pos..end).ok_or(PhysicsError::BinaryMalformed)?;
            pos = end;

            let new_len = decoded
                .len()
                .checked_add(lit_len)
                .ok_or(PhysicsError::BinaryMalformed)?;
            if new_len > expected_len || new_len > max_output_bytes {
                return Err(PhysicsError::BinaryMalformed);
            }
            decoded
                .try_reserve(lit_len)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            decoded.extend_from_slice(lit);
        } else {
            let long_offset = (token & 0x40) != 0;
            let low = (token & 0x3F) as usize;
            let match_len = if low < 63 {
                low + MIN_MATCH_LEN
            } else {
                let extra_bytes = input
                    .get(pos..pos.checked_add(2).ok_or(PhysicsError::BinaryMalformed)?)
                    .ok_or(PhysicsError::BinaryMalformed)?;
                pos += 2;
                67 + u16::from_le_bytes([extra_bytes[0], extra_bytes[1]]) as usize
            };
            let offset = if long_offset {
                let off_bytes = input
                    .get(pos..pos.checked_add(2).ok_or(PhysicsError::BinaryMalformed)?)
                    .ok_or(PhysicsError::BinaryMalformed)?;
                pos += 2;
                u16::from_le_bytes([off_bytes[0], off_bytes[1]]) as usize + 1
            } else {
                let raw = *input.get(pos).ok_or(PhysicsError::BinaryMalformed)?;
                pos += 1;
                raw as usize + 1
            };

            if offset == 0 || offset > decoded.len() {
                return Err(PhysicsError::BinaryMalformed);
            }
            let new_len = decoded
                .len()
                .checked_add(match_len)
                .ok_or(PhysicsError::BinaryMalformed)?;
            if new_len > expected_len || new_len > max_output_bytes {
                return Err(PhysicsError::BinaryMalformed);
            }
            decoded
                .try_reserve(match_len)
                .map_err(|_| PhysicsError::CapacityExceeded)?;

            if offset == 1 {
                let byte = decoded[decoded.len() - 1];
                decoded.resize(new_len, byte);
            } else if offset >= match_len {
                let start = decoded.len() - offset;
                decoded.extend_from_within(start..start + match_len);
            } else {
                for _ in 0..match_len {
                    let b = decoded[decoded.len() - offset];
                    decoded.push(b);
                }
            }
        }
    }

    if decoded.len() != expected_len {
        return Err(PhysicsError::BinaryMalformed);
    }

    *out = decoded;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn compress_and_decompress_roundtrip_edge_cases() {
        let cases: &[Vec<u8>] = &[
            vec![],
            vec![42],
            vec![1, 2, 3],
            vec![0u8; 4096],
            vec![0xAB; 140_000],
            (0..20_000u32)
                .flat_map(|i| (i % 97).to_le_bytes())
                .collect(),
            // Repeating multi-byte pattern longer than MAX_MATCH_CHUNK + 2 (tests remainder-4 split).
            b"BARYX_REC_PATTERN!"
                .iter()
                .copied()
                .cycle()
                .take(70_000)
                .collect(),
        ];

        for case in cases {
            let mut compressed = Vec::new();
            compress_block(case, &mut compressed).unwrap();
            assert!(compressed.starts_with(COMPRESS_MAGIC));
            if case.len() >= 1024 {
                assert!(
                    compressed.len() < case.len(),
                    "expected compression for len {}: {} >= {}",
                    case.len(),
                    compressed.len(),
                    case.len()
                );
            }
            let mut decoded = Vec::new();
            decompress_block(&compressed, case.len().max(16), &mut decoded).unwrap();
            assert_eq!(&decoded, case);
        }
    }

    #[test]
    fn hostile_decompression_inputs_fail_atomically() {
        let mut out = vec![0xDE, 0xAD];
        assert_eq!(
            decompress_block(b"NOPE", 1024, &mut out),
            Err(PhysicsError::BinaryMalformed)
        );
        assert_eq!(out, vec![0xDE, 0xAD]);

        // Zip bomb header claiming 100 MiB on tiny stream.
        let mut bomb = Vec::new();
        bomb.extend_from_slice(COMPRESS_MAGIC);
        bomb.extend_from_slice(&(100u64 << 20).to_le_bytes());
        bomb.push(0x00); // 1 literal
        bomb.push(0x41);
        assert_eq!(
            decompress_block(&bomb, 1 << 20, &mut out),
            Err(PhysicsError::CapacityExceeded)
        );
        // Even if max_output_bytes is huge, truncated stream fails cleanly without allocating 100 MiB.
        assert_eq!(
            decompress_block(&bomb, 200 << 20, &mut out),
            Err(PhysicsError::BinaryMalformed)
        );
        assert_eq!(out, vec![0xDE, 0xAD]);

        // Invalid offset exceeding current decoded length.
        let mut bad_offset = Vec::new();
        bad_offset.extend_from_slice(COMPRESS_MAGIC);
        bad_offset.extend_from_slice(&5u64.to_le_bytes());
        bad_offset.push(0x00); // 1 literal 'A'
        bad_offset.push(b'A');
        bad_offset.push(0x80); // short offset, match_len = 4
        bad_offset.push(5); // offset = 6 > decoded.len() (1)
        assert_eq!(
            decompress_block(&bad_offset, 1024, &mut out),
            Err(PhysicsError::BinaryMalformed)
        );
        assert_eq!(out, vec![0xDE, 0xAD]);

        // Valid block with trailing garbage byte must be rejected.
        let mut valid = Vec::new();
        compress_block(b"hello world hello world hello world", &mut valid).unwrap();
        valid.push(0x00);
        assert_eq!(
            decompress_block(&valid, 1024, &mut out),
            Err(PhysicsError::BinaryMalformed)
        );
        assert_eq!(out, vec![0xDE, 0xAD]);
    }
}
