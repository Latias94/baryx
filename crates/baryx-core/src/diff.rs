//! Shared comparison and delta values for both dimensions.
use baryx_foundation::error::PhysicsError;

/// Two field values in comparison order. Floating-point values retain their raw bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiffValue {
    /// Binary32 bits.
    F32 {
        /// First value.
        a: u32,
        /// Second value.
        b: u32,
    },
    /// Binary64 bits.
    F64 {
        /// First value.
        a: u64,
        /// Second value.
        b: u64,
    },
    /// Unsigned 64-bit values.
    U64 {
        /// First value.
        a: u64,
        /// Second value.
        b: u64,
    },
    /// Integer field representations.
    Int {
        /// First value.
        a: u64,
        /// Second value.
        b: u64,
    },
    /// Boolean values.
    Bool {
        /// First value.
        a: bool,
        /// Second value.
        b: bool,
    },
}

/// Sleep state change encoded in a body delta.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SleepTransition {
    /// Preserve the prior state.
    Unchanged = 0,
    /// Enter sleep.
    Slept = 1,
    /// Leave sleep.
    Woke = 2,
}

impl SleepTransition {
    /// Decode a standalone tag, rejecting reserved or extraneous bits.
    pub const fn from_bits(bits: u8) -> Result<Self, PhysicsError> {
        match bits {
            0 => Ok(Self::Unchanged),
            1 => Ok(Self::Slept),
            2 => Ok(Self::Woke),
            _ => Err(PhysicsError::BinaryMalformed),
        }
    }

    /// Encode the canonical two-bit tag.
    pub const fn to_bits(self) -> u8 {
        self as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sleep_transition_roundtrips_only_defined_tags() {
        use SleepTransition::*;
        for (bits, tag) in [(0, Unchanged), (1, Slept), (2, Woke)] {
            assert_eq!(tag.to_bits(), bits);
            assert_eq!(SleepTransition::from_bits(bits), Ok(tag));
        }
        for bits in 3..=u8::MAX {
            assert_eq!(
                SleepTransition::from_bits(bits),
                Err(PhysicsError::BinaryMalformed)
            );
        }
    }

    #[test]
    fn diff_values_preserve_float_bits_and_integer_kinds() {
        use DiffValue::*;
        assert_ne!(
            F32 {
                a: (-0.0f32).to_bits(),
                b: 0
            },
            F32 { a: 0, b: 0 }
        );
        let nan = f64::NAN.to_bits();
        assert_ne!(F64 { a: nan, b: nan }, F64 { a: nan, b: nan + 1 });
        assert_ne!(U64 { a: u64::MAX, b: 1 }, Int { a: u64::MAX, b: 1 });
        assert_ne!(Bool { a: true, b: false }, Bool { a: false, b: true });
    }
}
