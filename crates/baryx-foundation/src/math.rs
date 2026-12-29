//! Deterministic arithmetic and coordinates relative to a wide anchor.
pub use verim::math::*;

/// Return the rounded sum and its exact residual for a finite sum.
#[inline]
pub fn two_sum_f64(a: f64, b: f64) -> (f64, f64) {
    // Magnitude-ordered FastTwoSum never reconstructs the larger input by
    // subtracting the smaller one from a rounded sum near the overflow limit.
    let (large, small) = if a.abs() >= b.abs() { (a, b) } else { (b, a) };
    let sum = large + small;
    (sum, small - (sum - large))
}

/// Return the rounded difference and its exact residual for a finite difference.
#[inline]
pub fn two_diff_f64(a: f64, b: f64) -> (f64, f64) {
    two_sum_f64(a, -b)
}

/// Return the rounded product and its residual without fused operations.
/// The decomposition is exact whenever both parts are representable.
#[inline]
pub fn two_prod_f64(mut a: f64, mut b: f64) -> (f64, f64) {
    let p = a * b;
    if !p.is_finite() || p == 0.0 {
        return (p, 0.0);
    }
    // Leave headroom for both the splitter and the high-half product.
    // Even MAX * min_subnormal retains a normal residual after this shift.
    const UP: f64 = f64::from_bits((1023 + 128) << 52);
    const DOWN: f64 = 1.0 / UP;
    let mut scale = 1.;
    if a.abs() > 1e150 {
        a *= DOWN;
        scale *= UP;
    }
    if b.abs() > 1e150 {
        b *= DOWN;
        scale *= UP;
    }
    if p.abs() < 1e-250 {
        // Split well above the subnormal range, then round the residual once.
        if a.abs() < b.abs() {
            a *= UP;
        } else {
            b *= UP;
        }
        scale *= DOWN;
    }
    let split = |v: f64| {
        let c = 134_217_729. * v;
        let hi = c - (c - v);
        (hi, v - hi)
    };
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    let err = (((ah * bh - p / scale) + al * bh) + ah * bl) + al * bl;
    (p, err * scale)
}

// Grow a non-overlapping expansion in place. Each input adds at most one
// component, and zero elimination leaves the low components in ascending order.
#[inline]
fn grow_expansion(terms: &mut [f64], count: usize) -> usize {
    let mut len = 0;
    for i in 0..count {
        let mut hi = terms[i];
        if hi == 0. {
            continue;
        }
        let mut n = 0;
        for j in 0..len {
            let (sum, lo) = two_sum_f64(hi, terms[j]);
            if lo != 0. {
                terms[n] = lo;
                n += 1;
            }
            hi = sum;
        }
        if hi != 0. {
            terms[n] = hi;
            n += 1;
        }
        len = n;
    }
    len
}

// Collapse from the high end. At a halfway case the sign of the next
// nonzero component (or an infinitesimal sticky tail) breaks ties exactly.
#[inline]
fn collapse_expansion(terms: &[f64], sticky_sign: f64) -> f64 {
    let mut hi = 0.;
    for j in (0..terms.len()).rev() {
        let (sum, lo) = two_sum_f64(hi, terms[j]);
        hi = sum;
        if lo != 0. {
            let next_sign = if j > 0 { terms[j - 1] } else { sticky_sign };
            if next_sign != 0. && lo.is_sign_negative() == next_sign.is_sign_negative() {
                let step = lo + lo;
                if (hi + step) - hi == step {
                    hi += step;
                }
            }
            break;
        }
    }
    canonicalize_zero_f64(hi)
}

#[cold]
fn expansion_sum_extreme<const N: usize>(terms: [f64; N]) -> f64 {
    if terms.iter().any(|x| !x.is_finite()) {
        return canonicalize_zero_f64(terms.into_iter().fold(0., |a, b| a + b));
    }
    // Split at an exact power of two so high terms can be scaled down by 2^-6
    // (eliminating all intermediate overflow up to N <= 64) without disturbing
    // subnormal/small low terms if the high terms cancel identically.
    const SPLIT: f64 = f64::from_bits((1023 + 256) << 52);
    const DOWN: f64 = 1.0 / 64.0;
    const UP: f64 = 64.0;
    let mut hi_terms = [0.; N];
    let mut lo_terms = [0.; N];
    let (mut hi_count, mut lo_count) = (0, 0);
    for x in terms {
        if x.abs() >= SPLIT {
            hi_terms[hi_count] = x * DOWN;
            hi_count += 1;
        } else if x != 0. {
            lo_terms[lo_count] = x;
            lo_count += 1;
        }
    }
    let hi_len = grow_expansion(&mut hi_terms, hi_count);
    let lo_len = grow_expansion(&mut lo_terms, lo_count);
    if hi_len == 0 {
        return collapse_expansion(&lo_terms[..lo_len], 0.);
    }
    if hi_terms[hi_len - 1].abs() < f64::MAX / (UP * 2.0) {
        let mut combined = [0.; N];
        let mut count = 0;
        for &x in &lo_terms[..lo_len] {
            combined[count] = x;
            count += 1;
        }
        for &x in &hi_terms[..hi_len] {
            combined[count] = x * UP;
            count += 1;
        }
        let len = grow_expansion(&mut combined, count);
        return collapse_expansion(&combined[..len], 0.);
    }
    let sticky = if lo_len > 0 { lo_terms[lo_len - 1] } else { 0. };
    canonicalize_zero_f64(collapse_expansion(&hi_terms[..hi_len], sticky) * UP)
}

#[inline]
fn expansion_sum<const N: usize>(mut terms: [f64; N]) -> f64 {
    // Any term >= f64::MAX / 4 could overflow during intermediate Shewchuk growth.
    if terms
        .iter()
        .any(|x| !x.is_finite() || x.abs() >= f64::MAX * 0.25)
    {
        return expansion_sum_extreme(terms);
    }
    let len = grow_expansion(&mut terms, N);
    collapse_expansion(&terms[..len], 0.)
}

/// Deterministic, zero-allocation, cross-ISA-identical pseudo-random bijection over `0..len`.
///
/// Uses a 4-round balanced Feistel network on the smallest even-bit domain `2^(2k) >= len`
/// with cycle-walking, guaranteeing `O(len)` total time and exact permutation semantics.
#[derive(Clone, Debug)]
pub struct DeterministicPermutation {
    len: u64,
    domain: u64,
    cursor: u64,
    half: u32,
    mask: u64,
}

impl DeterministicPermutation {
    /// Construct a deterministic permutation iterator over `0..len`.
    #[inline]
    pub fn new(len: usize) -> Self {
        let len64 = len as u64;
        if len64 <= 1 {
            return Self {
                len: len64,
                domain: len64,
                cursor: 0,
                half: 0,
                mask: 0,
            };
        }
        let raw_bits = (64 - (len64 - 1).leading_zeros()).max(2);
        let bits = (raw_bits + 1) & !1;
        let half = bits / 2;
        let mask = (1u64 << half) - 1;
        let domain = 1u64 << bits;
        Self {
            len: len64,
            domain,
            cursor: 0,
            half,
            mask,
        }
    }

    #[inline]
    fn feistel(&self, x: u64) -> u64 {
        let mut l = x & self.mask;
        let mut r = (x >> self.half) & self.mask;
        for k in [
            0x9E37_79B9_7F4A_7C15u64,
            0xBF58_476D_1CE4_E5B9u64,
            0x94D0_49BB_1331_11EBu64,
            0x27D4_EB2F_1656_67C5u64,
        ] {
            let f = r.wrapping_mul(k).wrapping_add(k ^ (r >> 1)) & self.mask;
            let next_r = l ^ f;
            l = r;
            r = next_r;
        }
        l | (r << self.half)
    }
}

impl Iterator for DeterministicPermutation {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.len <= 1 {
            if self.cursor < self.len {
                let out = self.cursor as usize;
                self.cursor += 1;
                return Some(out);
            }
            return None;
        }
        while self.cursor < self.domain {
            let x = self.cursor;
            self.cursor += 1;
            let y = self.feistel(x);
            if y < self.len {
                return Some(y as usize);
            }
        }
        None
    }
}

/// Add three finite terms, preserving cancellation and rounding only the final expansion.
#[inline]
pub fn compensated_sum3_f64(a: f64, b: f64, c: f64) -> f64 {
    expansion_sum([a, b, c])
}

/// Add four finite terms, preserving all residuals through pair cancellation.
#[inline]
pub fn compensated_sum4_f64(a: f64, b: f64, c: f64, d: f64) -> f64 {
    expansion_sum([a, b, c, d])
}

/// Closed interval with outward rounding at each arithmetic operation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntervalF64 {
    /// Inclusive lower endpoint.
    pub lo: f64,
    /// Inclusive upper endpoint.
    pub hi: f64,
}

#[allow(clippy::should_implement_trait)]
impl IntervalF64 {
    /// Construct a singleton.
    pub const fn exact(x: f64) -> Self {
        Self { lo: x, hi: x }
    }

    /// Enclose both endpoints, in either order.
    pub fn from_f64_pair(a: f64, b: f64) -> Self {
        Self {
            lo: min_f64(a, b),
            hi: max_f64(a, b),
        }
    }

    /// Enclose all sums.
    pub fn add(self, rhs: Self) -> Self {
        Self {
            lo: (self.lo + rhs.lo).next_down(),
            hi: (self.hi + rhs.hi).next_up(),
        }
    }

    /// Enclose all differences.
    pub fn sub(self, rhs: Self) -> Self {
        Self {
            lo: (self.lo - rhs.hi).next_down(),
            hi: (self.hi - rhs.lo).next_up(),
        }
    }

    /// Enclose all products, including intervals crossing zero.
    pub fn mul(self, rhs: Self) -> Self {
        let product = |x: f64, y: f64| if x == 0. || y == 0. { 0. } else { x * y };
        let a = Self::from_f64_pair(product(self.lo, rhs.lo), product(self.lo, rhs.hi));
        let b = Self::from_f64_pair(product(self.hi, rhs.lo), product(self.hi, rhs.hi));
        Self {
            lo: min_f64(a.lo, b.lo).next_down(),
            hi: max_f64(a.hi, b.hi).next_up(),
        }
    }

    /// Narrow both endpoints away from the interval interior.
    pub fn to_f32_bounds(self) -> (f32, f32) {
        (narrow_down_f32(self.lo), narrow_up_f32(self.hi))
    }
}

/// Oriented double-area vector, with the longest edge opposite the pivot.
/// Both the high and low parts of each edge contribute to the determinant.
pub fn exact_triangle_area_f64(a: DVec3, b: DVec3, c: DVec3) -> DVec3 {
    let magnitude = |v: DVec3| max_f64(v.x.abs(), max_f64(v.y.abs(), v.z.abs()));
    let scale = max_f64(magnitude(a), max_f64(magnitude(b), magnitude(c)));
    if scale == 0. {
        return DVec3::ZERO;
    }
    let distance = |u: DVec3, v: DVec3| (u / scale - v / scale).length_squared();
    let (ab, bc, ca) = (distance(a, b), distance(b, c), distance(c, a));
    let (a, b, c) = if ab >= bc && ab >= ca {
        (c, a, b)
    } else if ca >= bc {
        (b, c, a)
    } else {
        (a, b, c)
    };
    DVec3::new(
        determinant([a.y, b.y, c.y], [a.z, b.z, c.z]),
        determinant([a.z, b.z, c.z], [a.x, b.x, c.x]),
        determinant([a.x, b.x, c.x], [a.y, b.y, c.y]),
    )
}

fn determinant(x: [f64; 3], y: [f64; 3]) -> f64 {
    let [ax, bx, cx] = x;
    let [ay, by, cy] = y;
    // Reserve exponent headroom for differences, products and all low parts.
    if x.into_iter()
        .chain(y)
        .any(|v| v != 0. && !(1e-120..=1e150).contains(&v.abs()))
    {
        return wide_determinant(x, y);
    }
    let mut terms = [0.; 16];
    for (chunk, ((u, du), (v, dv))) in terms.as_chunks_mut::<8>().0.iter_mut().zip([
        (two_diff_f64(bx, ax), two_diff_f64(cy, ay)),
        (two_diff_f64(ax, cx), two_diff_f64(by, ay)),
    ]) {
        for (pair, (l, r)) in
            chunk
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip([(u, v), (u, dv), (du, v), (du, dv)])
        {
            let (p, e) = two_prod_f64(l, r);
            pair.copy_from_slice(&[p, e]);
        }
    }
    expansion_sum(terms)
}

// A common rescaling can erase a tiny coordinate whose product with a huge
// coordinate matters. For extreme exponents, sum the six signed shoelace
// products as integers in units of 2^-2148. Six products need < 4200 bits.
#[cold]
fn wide_determinant(x: [f64; 3], y: [f64; 3]) -> f64 {
    let mut words = [0u64; 66];
    let parts = |v: f64| {
        let bits = v.abs().to_bits();
        let exponent = (bits >> 52) as usize;
        let mantissa = (bits & ((1 << 52) - 1)) | (u64::from(exponent != 0) << 52);
        (u128::from(mantissa), exponent.saturating_sub(1))
    };
    for (i, j) in [(0, 1), (1, 2), (2, 0)] {
        for (a, b) in [(x[i], y[j]), (-x[j], y[i])] {
            let (ma, ea) = parts(a);
            let (mb, eb) = parts(b);
            let product = ma * mb;
            let offset = (ea + eb) % 64;
            let mut low = product << offset;
            let mut high = product.checked_shr(128 - offset as u32).unwrap_or(0);
            let negative = a.is_sign_negative() != b.is_sign_negative();
            let mut carry = 0i128;
            for word in &mut words[(ea + eb) / 64..] {
                if low == 0 && high == 0 && carry == 0 {
                    break;
                }
                let limb = i128::from(low as u64);
                let sum = i128::from(*word) + carry + if negative { -limb } else { limb };
                *word = sum as u64;
                carry = sum >> 64;
                low = (low >> 64) | (high << 64);
                high = 0;
            }
        }
    }
    let negative = words[65] >> 63 != 0;
    if negative {
        let mut carry = true;
        for word in &mut words {
            (*word, carry) = (!*word).overflowing_add(u64::from(carry));
        }
    }
    let Some(last) = words.iter().rposition(|&w| w != 0) else {
        return 0.;
    };
    let bits = last * 64 + 64 - words[last].leading_zeros() as usize;
    // Round once to 53 bits, or to the subnormal quantum, with ties to even.
    let shift = bits.saturating_sub(53).max(1074);
    let (i, k) = (shift / 64, shift % 64);
    let mut mantissa = ((u128::from(words[i])
        | (u128::from(words.get(i + 1).copied().unwrap_or(0)) << 64))
        >> k) as u64;
    let guard = (shift - 1) / 64;
    let bit = 1 << ((shift - 1) % 64);
    let sticky = words[guard] & (bit - 1) != 0 || words[..guard].iter().any(|&w| w != 0);
    if words[guard] & bit != 0 && (sticky || mantissa & 1 != 0) {
        mantissa += 1;
    }
    let encoded = (((shift - 1074) as u64) << 52)
        .saturating_add(mantissa)
        .min(f64::INFINITY.to_bits());
    canonicalize_zero_f64(f64::from_bits(encoded | (u64::from(negative) << 63)))
}

/// Compute `body_pos + rotated_offset - anchor` without losing a small term to cancellation.
#[inline]
pub fn compensated_offset_2d(body_pos: DVec2, rotated_offset: Vec2, anchor: DVec2) -> DVec2 {
    DVec2::new(
        compensated_sum3_f64(body_pos.x, f64::from(rotated_offset.x), -anchor.x),
        compensated_sum3_f64(body_pos.y, f64::from(rotated_offset.y), -anchor.y),
    )
}

/// Compute `body_pos + rotated_offset - anchor` without losing a small term to cancellation.
#[inline]
pub fn compensated_offset_3d(body_pos: DVec3, rotated_offset: Vec3, anchor: DVec3) -> DVec3 {
    DVec3::new(
        compensated_sum3_f64(body_pos.x, f64::from(rotated_offset.x), -anchor.x),
        compensated_sum3_f64(body_pos.y, f64::from(rotated_offset.y), -anchor.y),
        compensated_sum3_f64(body_pos.z, f64::from(rotated_offset.z), -anchor.z),
    )
}

/// Compute `origin + offset_a + offset_b - anchor` without pre-rounding any cancelling pair.
#[inline]
pub fn compensated_offset2_3d(
    origin: DVec3,
    offset_a: Vec3,
    offset_b: Vec3,
    anchor: DVec3,
) -> DVec3 {
    DVec3::new(
        compensated_sum4_f64(
            origin.x,
            f64::from(offset_a.x),
            f64::from(offset_b.x),
            -anchor.x,
        ),
        compensated_sum4_f64(
            origin.y,
            f64::from(offset_a.y),
            f64::from(offset_b.y),
            -anchor.y,
        ),
        compensated_sum4_f64(
            origin.z,
            f64::from(offset_a.z),
            f64::from(offset_b.z),
            -anchor.z,
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    const LARGE: f64 = (1_u64 << 54) as f64;

    #[test]
    fn planar_offset_preserves_small_anchor_and_small_offset() {
        assert_eq!(
            compensated_offset_2d(
                DVec2::new(-LARGE, LARGE),
                Vec2::new(LARGE as f32, 1.),
                DVec2::new(1., LARGE),
            ),
            DVec2::new(-1., 1.)
        );
    }

    #[test]
    fn spatial_offset_preserves_each_small_term() {
        assert_eq!(
            compensated_offset_3d(
                DVec3::new(-LARGE, LARGE, 3.),
                Vec3::new(LARGE as f32, 1., LARGE as f32),
                DVec3::new(1., LARGE, LARGE),
            ),
            DVec3::new(-1., 1., 3.)
        );
        assert_eq!(
            compensated_offset2_3d(
                DVec3::new(LARGE, LARGE, LARGE),
                Vec3::new(-(LARGE as f32), 1., 0.),
                Vec3::new(1., 0., 1.),
                DVec3::new(1., LARGE, LARGE),
            ),
            DVec3::new(0., 1., 1.)
        );
    }

    #[test]
    fn sum_and_difference_preserve_residuals_at_the_overflow_boundary() {
        let ulp = f64::from_bits((1023 + 971) << 52);
        let a = -1.5 * ulp;
        let b = f64::MAX;
        // MAX has odd significand. The nearer even neighbor is MAX - ulp.
        for (hi, lo) in [two_sum_f64(a, b), two_sum_f64(b, a), two_diff_f64(b, -a)] {
            assert_eq!(hi, b - ulp);
            assert_eq!(lo, -ulp * 0.5);
        }
        let tiny = f64::from_bits(1);
        assert_eq!(two_diff_f64(tiny, b), (-b, tiny));
        assert_eq!(compensated_sum3_f64(b, b, -b), b);
        assert_eq!(compensated_sum4_f64(-b, -b, b, b), 0.);
    }

    #[test]
    fn dekker_products_preserve_low_bits_across_exponents() {
        let x = 1. + f64::EPSILON;
        for power in [0, 500, 1000, 1023] {
            let scale = f64::from_bits((1023 + power) << 52);
            for (a, b) in [(x * scale, x / scale), (x / scale, -x * scale)] {
                // x/2^1023 rounds to a subnormal, so use its actual value.
                let expected = if power == 1023 {
                    0.
                } else {
                    f64::EPSILON * f64::EPSILON
                };
                let (p, e) = two_prod_f64(a, b);
                assert_eq!(p, a * b);
                assert_eq!(e.abs(), expected);
            }
        }
        let large = f64::MAX;
        assert_eq!(two_prod_f64(large, 1.), (large, 0.));
        assert_eq!(
            two_prod_f64(large, f64::from_bits(1)),
            (large * f64::from_bits(1), 0.)
        );
        let (p, e) = two_prod_f64(large, 1. - f64::EPSILON / 2.);
        assert_eq!(p, large.next_down());
        assert_eq!(e, f64::from_bits((1023 + 918) << 52));
        let scale = f64::from_bits((1023 + 501) << 52);
        assert_eq!(
            two_prod_f64(x * scale, x * scale).1,
            scale * scale * f64::EPSILON * f64::EPSILON
        );
    }

    #[test]
    fn four_term_cancellation_keeps_the_last_bit_in_every_permutation() {
        let half = f64::EPSILON * 0.5;
        let terms = [LARGE, -1., -(((1u64 << 54) - 2) as f64), -(1. - half)];
        let mut permutations = 0;
        for i in 0..4 {
            for j in 0..4 {
                for k in 0..4 {
                    if i == j || i == k || j == k {
                        continue;
                    }
                    let l = 6 - i - j - k;
                    assert_eq!(
                        compensated_sum4_f64(terms[i], terms[j], terms[k], terms[l]),
                        half
                    );
                    permutations += 1;
                }
            }
        }
        assert_eq!(permutations, 24);
        assert_eq!(
            compensated_sum3_f64(1., half, f64::from_bits(1)),
            1_f64.next_up()
        );
        assert_eq!(compensated_sum3_f64(1., half, -f64::from_bits(1)), 1.);
    }

    #[test]
    fn sums_and_offsets_canonicalize_signed_zero() {
        let z = -0.;
        for v in [
            compensated_sum3_f64(z, z, z),
            compensated_sum4_f64(z, z, z, z),
            compensated_offset_2d(DVec2::new(z, z), Vec2::splat(-0.), DVec2::ZERO).x,
            compensated_offset_3d(DVec3::new(z, z, z), Vec3::splat(-0.), DVec3::ZERO).y,
            compensated_offset2_3d(
                DVec3::new(z, z, z),
                Vec3::splat(-0.),
                Vec3::splat(-0.),
                DVec3::ZERO,
            )
            .z,
        ] {
            assert_eq!(v.to_bits(), 0);
        }
    }

    #[test]
    fn intervals_enclose_all_corner_operations_and_narrow_outward() {
        let x = IntervalF64::from_f64_pair(2., -3.);
        let y = IntervalF64::from_f64_pair(-4., 5.);
        for (v, lo, hi) in [
            (x.add(y), -7., 7.),
            (x.sub(y), -8., 6.),
            (x.mul(y), -15., 12.),
        ] {
            assert!(v.lo < lo && v.hi > hi);
            let (l, h) = v.to_f32_bounds();
            assert!(f64::from(l) <= v.lo && f64::from(h) >= v.hi);
        }
        let tiny = IntervalF64::exact(f64::from_bits(1));
        assert_eq!(tiny.to_f32_bounds(), (0., f32::from_bits(1)));
        let huge = IntervalF64::exact(f64::MAX).mul(IntervalF64::exact(2.));
        assert_eq!(huge.to_f32_bounds(), (f32::MAX, f32::INFINITY));
        assert!(huge.mul(IntervalF64::exact(0.)).lo <= 0.);
    }

    #[test]
    fn triangle_area_recovers_edge_and_product_residuals_with_winding() {
        let e = f64::EPSILON;
        let a = DVec3::new(1., 1., 0.);
        let b = DVec3::new(LARGE, LARGE, 0.);
        let c = DVec3::new(-LARGE, -LARGE + 2., 0.);
        for (p, q, r) in [(a, b, c), (b, c, a), (c, a, b)] {
            assert_eq!(exact_triangle_area_f64(p, q, r).z, 2. * LARGE);
            assert_eq!(exact_triangle_area_f64(p, r, q).z, -2. * LARGE);
        }
        let b = DVec3::new(1. + e, 1., 0.);
        let c = DVec3::new(1., 1. - e, 0.);
        assert_eq!(exact_triangle_area_f64(DVec3::ZERO, b, c).z, -e * e);
        assert_eq!(
            exact_triangle_area_f64(DVec3::X, DVec3::Y, DVec3::Z),
            DVec3::new(1., 1., 1.)
        );
    }

    #[test]
    fn expansion_determinants_match_integer_products_across_mixed_scales() {
        let mut seed = 7u64;
        let mut sample = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let exp = 640 + (seed >> 54) % 800;
            f64::from_bits((seed & 0x800f_ffff_ffff_ffff) | exp << 52)
        };
        for _ in 0..1024 {
            let x = [sample(), sample(), sample()];
            let y = [sample(), sample(), sample()];
            assert_eq!(
                determinant(x, y).to_bits(),
                wide_determinant(x, y).to_bits()
            );
        }
    }

    #[test]
    fn triangle_area_cancels_overflowing_products_and_spans_subnormals() {
        let huge = f64::MAX;
        let tiny = f64::from_bits(1);
        let a = DVec3::new(huge, huge, 0.);
        let b = DVec3::new(-huge, -huge, 0.);
        let c = DVec3::new(0., tiny, 0.);
        assert_eq!(exact_triangle_area_f64(a, b, c).z, -2. * (huge * tiny));
        assert_eq!(exact_triangle_area_f64(a, b, DVec3::ZERO), DVec3::ZERO);
        assert_eq!(
            exact_triangle_area_f64(DVec3::ZERO, DVec3::X * tiny, DVec3::Y * 1.5).z,
            2. * tiny
        );
        assert_eq!(
            exact_triangle_area_f64(DVec3::ZERO, DVec3::X * huge, DVec3::Y * huge).z,
            f64::INFINITY
        );
    }

    #[test]
    fn compensated_sum_handles_all_permutations_near_f64_max_without_overflow() {
        let m = f64::MAX;
        let h = f64::from_bits((1023 + 970) << 52);
        let a = m.next_down();
        let vals4 = [a, -h, -m, 3. * h];
        for i in 0..4 {
            for j in 0..4 {
                if j == i {
                    continue;
                }
                for k in 0..4 {
                    if k == i || k == j {
                        continue;
                    }
                    let l = 6 - i - j - k;
                    let sum = compensated_sum4_f64(vals4[i], vals4[j], vals4[k], vals4[l]);
                    assert_eq!(sum.to_bits(), 0, "perm ({i},{j},{k},{l}) gave {sum}");
                }
            }
        }
        let vals3 = [a, -h, -m];
        for i in 0..3 {
            for j in 0..3 {
                if j == i {
                    continue;
                }
                let k = 3 - i - j;
                assert_eq!(compensated_sum3_f64(vals3[i], vals3[j], vals3[k]), -3. * h);
            }
        }
        let sub = f64::from_bits(1);
        assert_eq!(compensated_sum3_f64(m, -m, sub), sub);
        assert_eq!(compensated_sum4_f64(m, sub, -m, 0.), sub);
    }

    #[test]
    fn deterministic_permutation_is_exact_bijection() {
        for n in [0usize, 1, 2, 3, 4, 5, 7, 16, 17, 100, 600, 1025] {
            let mut seen = alloc::vec![false; n];
            let mut count = 0;
            for idx in DeterministicPermutation::new(n) {
                assert!(idx < n);
                assert!(!seen[idx], "duplicate index {idx} for n={n}");
                seen[idx] = true;
                count += 1;
            }
            assert_eq!(count, n);
            assert!(seen.into_iter().all(|v| v));
        }
    }
}
