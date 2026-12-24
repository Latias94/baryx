//! Bounds-checked little-endian primitive reader.
use crate::error::PhysicsError;
/// Borrowing reader that never indexes outside its input slice.
pub struct BinaryReader<'a> {
    bytes: &'a [u8],
    position: usize,
}
impl<'a> BinaryReader<'a> {
    /// Creates a reader at offset zero.
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }
    /// Number of unread bytes.
    pub fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.position)
    }
    /// Current byte offset.
    pub fn position(&self) -> usize {
        self.position
    }
    /// Reads an exact byte slice.
    pub fn bytes(&mut self, len: usize) -> Result<&'a [u8], PhysicsError> {
        let end = self
            .position
            .checked_add(len)
            .ok_or(PhysicsError::BinaryMalformed)?;
        let result = self
            .bytes
            .get(self.position..end)
            .ok_or(PhysicsError::BinaryMalformed)?;
        self.position = end;
        Ok(result)
    }
    /// Reads a u8.
    pub fn u8(&mut self) -> Result<u8, PhysicsError> {
        Ok(*self
            .bytes(1)?
            .first()
            .ok_or(PhysicsError::BinaryMalformed)?)
    }
    /// Reads a u16.
    pub fn u16(&mut self) -> Result<u16, PhysicsError> {
        Ok(u16::from_le_bytes(
            self.bytes(2)?
                .try_into()
                .map_err(|_| PhysicsError::BinaryMalformed)?,
        ))
    }
    /// Reads a u32.
    pub fn u32(&mut self) -> Result<u32, PhysicsError> {
        Ok(u32::from_le_bytes(
            self.bytes(4)?
                .try_into()
                .map_err(|_| PhysicsError::BinaryMalformed)?,
        ))
    }
    /// Reads a u64.
    pub fn u64(&mut self) -> Result<u64, PhysicsError> {
        Ok(u64::from_le_bytes(
            self.bytes(8)?
                .try_into()
                .map_err(|_| PhysicsError::BinaryMalformed)?,
        ))
    }
    /// Reads exact f32 bits.
    pub fn f32_bits(&mut self) -> Result<f32, PhysicsError> {
        Ok(f32::from_bits(self.u32()?))
    }
    /// Reads exact f64 bits.
    pub fn f64_bits(&mut self) -> Result<f64, PhysicsError> {
        Ok(f64::from_bits(self.u64()?))
    }
    /// Reads canonical finite f32 bits (rejecting non-canonical `-0.0`).
    pub fn finite_f32(&mut self) -> Result<f32, PhysicsError> {
        let value = self.f32_bits()?;
        if !value.is_finite() {
            Err(PhysicsError::NonFinite)
        } else if value.to_bits() == (-0.0f32).to_bits() {
            Err(PhysicsError::BinaryMalformed)
        } else {
            Ok(value)
        }
    }
    /// Reads canonical finite f64 bits (rejecting non-canonical `-0.0`).
    pub fn finite_f64(&mut self) -> Result<f64, PhysicsError> {
        let value = self.f64_bits()?;
        if !value.is_finite() {
            Err(PhysicsError::NonFinite)
        } else if value.to_bits() == (-0.0f64).to_bits() {
            Err(PhysicsError::BinaryMalformed)
        } else {
            Ok(value)
        }
    }
}
