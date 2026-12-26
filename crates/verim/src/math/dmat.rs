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
    pub wide: bool,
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
        let original = columns;
        for (column, col_exp) in columns.iter_mut().zip(cols) {
            for (x, row_exp) in column.iter_mut().zip(rows) {
                // Leave exponent headroom for products of N entries and division.
                if *x != 0.0 && exponent(*x) - col_exp - row_exp < -1000 / N as i32 {
                    return Self {
                        wide: true,
                        columns: original,
                        rows,
                        cols,
                    };
                }
                *x = rescale(*x, -col_exp - row_exp);
            }
        }
        Self {
            wide: false,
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

// Keep powers of two separate through the minors and adjugate division
// when equilibration alone cannot protect the intermediate products.
#[derive(Clone, Copy, Default)]
struct Wide(f64, i32);
impl Wide {
    fn new(x: f64, shift: i32) -> Self {
        if x == 0.0 {
            return Self::default();
        }
        let e = exponent(x);
        Self(rescale(x, -e), e + shift)
    }
    fn add(self, rhs: Self) -> Self {
        if self.0 == 0.0 {
            return rhs;
        }
        if rhs.0 == 0.0 {
            return self;
        }
        let e = self.1.max(rhs.1);
        Self::new(rescale(self.0, self.1 - e) + rescale(rhs.0, rhs.1 - e), e)
    }
    fn mul(self, rhs: Self) -> Self {
        Self::new(self.0 * rhs.0, self.1 + rhs.1)
    }
    fn ratio(self, rhs: Self) -> f64 {
        rescale(self.0 / rhs.0, self.1 - rhs.1)
    }
}
impl<const N: usize> Balanced<N> {
    // Laplace expansion on the first remaining column, with the sum of
    // absolute products for the same relative singularity test as the fast path.
    fn minor(&self, cols: usize, mut rows: usize) -> (Wide, Wide) {
        if cols == 0 {
            return (Wide(1., 0), Wide(1., 0));
        }
        let c = cols.trailing_zeros() as usize;
        let all = rows;
        let (mut sum, mut bound) = (Wide::default(), Wide::default());
        let mut sign = 1.;
        while rows != 0 {
            let r = rows.trailing_zeros() as usize;
            let x = self.columns[c][r];
            if x != 0.0 {
                let (det, b) = self.minor(cols & (cols - 1), all ^ (1 << r));
                sum = sum.add(Wide::new(sign * x, 0).mul(det));
                bound = bound.add(Wide::new(super::abs_f64(x), 0).mul(b));
            }
            sign = -sign;
            rows &= rows - 1;
        }
        (sum, bound)
    }
    const ALL: usize = (1 << N) - 1;
    #[cold]
    pub fn wide_det(&self) -> f64 {
        let (d, _) = self.minor(Self::ALL, Self::ALL);
        rescale(d.0, d.1)
    }
    #[cold]
    pub fn wide_inverse(&self) -> [[f64; N]; N] {
        let (d, b) = self.minor(Self::ALL, Self::ALL);
        if d.0 == 0.0 || super::abs_f64(d.ratio(b)) <= 8. * f64::EPSILON {
            return [[0.; N]; N];
        }
        let mut out = [[0.; N]; N];
        for (c, col) in out.iter_mut().enumerate() {
            for (r, x) in col.iter_mut().enumerate() {
                let (mut m, _) = self.minor(Self::ALL ^ (1 << r), Self::ALL ^ (1 << c));
                if (c + r) % 2 != 0 {
                    m.0 = -m.0;
                }
                *x = m.ratio(d);
                if !x.is_finite() {
                    return [[0.; N]; N];
                }
            }
        }
        out
    }
}
