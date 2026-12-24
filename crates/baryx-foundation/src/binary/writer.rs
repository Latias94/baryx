//! Checked little-endian primitive writer.
use crate::error::PhysicsError;
use alloc::vec::Vec;
/// Append-only writer for canonical binary fields.
pub struct BinaryWriter<'a> {
    out: &'a mut Vec<u8>,
}
impl<'a> BinaryWriter<'a> {
    /// Creates a writer over an existing output buffer.
    pub fn new(out: &'a mut Vec<u8>) -> Self {
        Self { out }
    }
    /// Returns the number of bytes written.
    pub fn len(&self) -> usize {
        self.out.len()
    }
    /// Returns whether no bytes have been written through this writer.
    pub fn is_empty(&self) -> bool {
        self.out.is_empty()
    }
    /// Appends raw bytes.
    pub fn bytes(&mut self, bytes: &[u8]) -> Result<(), PhysicsError> {
        self.out
            .try_reserve(bytes.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        self.out.extend_from_slice(bytes);
        Ok(())
    }
    /// Appends a byte.
    pub fn u8(&mut self, value: u8) -> Result<(), PhysicsError> {
        self.bytes(&[value])
    }
    /// Appends a little-endian u16.
    pub fn u16(&mut self, value: u16) -> Result<(), PhysicsError> {
        self.bytes(&value.to_le_bytes())
    }
    /// Appends a little-endian u32.
    pub fn u32(&mut self, value: u32) -> Result<(), PhysicsError> {
        self.bytes(&value.to_le_bytes())
    }
    /// Appends a little-endian u64.
    pub fn u64(&mut self, value: u64) -> Result<(), PhysicsError> {
        self.bytes(&value.to_le_bytes())
    }
    /// Appends exact IEEE-754 f32 bits.
    pub fn f32_bits(&mut self, value: f32) -> Result<(), PhysicsError> {
        self.u32(value.to_bits())
    }
    /// Appends exact IEEE-754 f64 bits.
    pub fn f64_bits(&mut self, value: f64) -> Result<(), PhysicsError> {
        self.u64(value.to_bits())
    }
    /// Appends canonical finite f32 bits (`-0.0` normalized to `+0.0`).
    pub fn finite_f32(&mut self, value: f32) -> Result<(), PhysicsError> {
        if !value.is_finite() {
            Err(PhysicsError::NonFinite)
        } else {
            self.f32_bits(if value == 0.0 { 0.0 } else { value })
        }
    }
    /// Appends canonical finite f64 bits (`-0.0` normalized to `+0.0`).
    pub fn finite_f64(&mut self, value: f64) -> Result<(), PhysicsError> {
        if !value.is_finite() {
            Err(PhysicsError::NonFinite)
        } else {
            self.f64_bits(if value == 0.0 { 0.0 } else { value })
        }
    }
}
