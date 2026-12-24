//! Power-of-two equilibration for small binary64 matrices.
use super::{DVec3, canonicalize_zero_f64};

// Unbiased exponent of a finite, nonzero magnitude, including subnormals.
fn exponent(x: f64) -> i32 {
    let bits = x.to_bits() & (u64::MAX >> 1);
    let biased = (bits >> 52) as i32;
    if biased == 0 {
        // A subnormal is its integer significand times 2^-1074.
        (63 - bits.leading_zeros() as i32) - 1074
    } else {
        biased - 1023
    }
}

fn power(e: i32) -> f64 {
    f64::from_bits(((e + 1023) as u64) << 52)
}

// Apply the combined exponent last, so opposite scales cancel before rounding.
fn rescale(mut x: f64, mut e: i32) -> f64 {
    while e > 1023 {
        x *= power(1023);
        e -= 1023;
    }
    // Leave at least 54 powers of two for the final step so that a representable
    // subnormal result only rounds once (969 = 1022 - 53).
    while e < -1022 {
        x *= power(-969);
        e += 969;
    }
    canonicalize_zero_f64(x * power(e))
}

/// Stores B = R^-1 A C^-1, with diagonal powers of two R and C.
pub(super) struct Balanced<const N: usize> {
    pub columns: [[f64; N]; N],
    rows: [i32; N],
    cols: [i32; N],
}

impl<const N: usize> Balanced<N> {
    pub fn new(mut columns: [[f64; N]; N]) -> Self {
        // Determine both shifts before applying either. Scaling a column first
        // could erase a tiny row in a rotation with highly anisotropic scale.
        let cols = columns.map(|c| {
            c.into_iter()
                .filter(|&x| x != 0.0)
                .map(exponent)
                .max()
                .unwrap_or(0)
        });
        let rows = core::array::from_fn(|i| {
            columns
                .iter()
                .zip(cols)
                .filter(|(c, _)| c[i] != 0.0)
                .map(|(c, e)| exponent(c[i]) - e)
                .max()
                .unwrap_or(0)
        });
        for (column, col_exp) in columns.iter_mut().zip(cols) {
            for (x, row_exp) in column.iter_mut().zip(rows) {
                *x = rescale(*x, -col_exp - row_exp);
            }
        }
        Self {
            columns,
            rows,
            cols,
        }
    }

    pub fn determinant(&self, det: f64) -> f64 {
        rescale(det, self.rows.iter().chain(&self.cols).sum())
    }

    // A^-1 = C^-1 B^-1 R^-1. In particular the column exponents now scale rows.
    pub fn inverse(&self, mut adjugate: [[f64; N]; N], det: f64) -> [[f64; N]; N] {
        for (column, row_exp) in adjugate.iter_mut().zip(self.rows) {
            for (x, col_exp) in column.iter_mut().zip(self.cols) {
                *x = rescale(*x / det, -col_exp - row_exp);
                if !x.is_finite() {
                    return [[0.0; N]; N];
                }
            }
        }
        adjugate
    }
}

// Sum the magnitudes of the six determinant products before cancellation.
pub(super) fn bound3(columns: [DVec3; 3]) -> f64 {
    let [a, b, c] = columns.map(DVec3::abs);
    a.x * (b.y * c.z + b.z * c.y) + a.y * (b.z * c.x + b.x * c.z) + a.z * (b.x * c.y + b.y * c.x)
}
