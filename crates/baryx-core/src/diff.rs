//! Shared comparison and delta values for both dimensions.
pub use baryx_foundation::binary::SleepTransition;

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

#[cfg(test)]
mod tests {
    use super::*;
    use baryx_foundation::error::PhysicsError;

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
