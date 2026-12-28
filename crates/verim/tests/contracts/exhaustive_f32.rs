//! Exhaustive 2^32 `f32` verification for `verim` unary functions.
//!
//! - Fast smoke test runs in regular CI to keep the harness exercised.
//! - Full 4,294,967,296-input parallel sweep (`#[ignore]`) verifies bit-exact parity across
//!   all native SIMD backends (`Scalar4 == Sse2 == Avx2` on x86_64, `Scalar4 == Neon` on
//!   aarch64), scalar-vs-SIMD equivalence for `sin_cos`, `tan`, `acos`, and `sqrt_f32`,
//!   exact IEEE rounding for
//!   `floor`/`ceil`/`trunc`/`round_rne`, and exact worst-case ULP bounds against `f64` oracles.
//!
//! Run full sweep in Release:
//! `cargo test --locked --release -p verim --test contracts -- exhaustive_f32 --ignored --nocapture`

#![allow(clippy::disallowed_methods)] // Host `f64` libm is used strictly as the reference oracle.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use verim::fp_guard::DeterministicFpGuard;
use verim::math::{
    acos, acos_simd, asin_simd, atan_simd, ceil_f32, exp_simd, exp2_simd, floor_f32, ln_simd,
    log2_simd, round_rne_f32, sin_cos, sin_cos_simd, sqrt_f32, tan, tan_simd, trunc_f32,
};
use verim::simd::{Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd};

const CHUNK: usize = 2048;

#[derive(Copy, Clone, Debug, Default)]
struct UlpStat {
    max_ulp: u32,
    worst_input_bits: u32,
    worst_got_bits: u32,
    worst_ref_bits: u32,
}

impl UlpStat {
    #[inline]
    fn record(&mut self, input_bits: u32, got: f32, reference: f32) {
        let ulp = ulp_distance(got, reference);
        if ulp > self.max_ulp {
            self.max_ulp = ulp;
            self.worst_input_bits = input_bits;
            self.worst_got_bits = got.to_bits();
            self.worst_ref_bits = reference.to_bits();
        }
    }

    fn merge(&mut self, other: Self) {
        if other.max_ulp > self.max_ulp {
            *self = other;
        }
    }
}

#[derive(Copy, Clone, Debug, Default)]
struct Stats {
    sin: UlpStat,
    cos: UlpStat,
    asin: UlpStat,
    acos: UlpStat,
    atan: UlpStat,
    exp: UlpStat,
    exp2: UlpStat,
    ln: UlpStat,
    log2: UlpStat,
    sqrt: UlpStat,
}

impl Stats {
    fn merge(&mut self, other: Self) {
        self.sin.merge(other.sin);
        self.cos.merge(other.cos);
        self.asin.merge(other.asin);
        self.acos.merge(other.acos);
        self.atan.merge(other.atan);
        self.exp.merge(other.exp);
        self.exp2.merge(other.exp2);
        self.ln.merge(other.ln);
        self.log2.merge(other.log2);
        self.sqrt.merge(other.sqrt);
    }
}

struct ChunkOutputs {
    sin: [u32; CHUNK],
    cos: [u32; CHUNK],
    tan: [u32; CHUNK],
    asin: [u32; CHUNK],
    acos: [u32; CHUNK],
    atan: [u32; CHUNK],
    exp: [u32; CHUNK],
    exp2: [u32; CHUNK],
    ln: [u32; CHUNK],
    log2: [u32; CHUNK],
    sqrt: [u32; CHUNK],
}

impl ChunkOutputs {
    fn boxed_zeroed() -> Box<Self> {
        Box::new(Self {
            sin: [0; CHUNK],
            cos: [0; CHUNK],
            tan: [0; CHUNK],
            asin: [0; CHUNK],
            acos: [0; CHUNK],
            atan: [0; CHUNK],
            exp: [0; CHUNK],
            exp2: [0; CHUNK],
            ln: [0; CHUNK],
            log2: [0; CHUNK],
            sqrt: [0; CHUNK],
        })
    }
}

struct EvalChunk<'a> {
    inputs: &'a [f32; CHUNK],
    len: usize,
    out: &'a mut ChunkOutputs,
}

impl SimdDispatch for EvalChunk<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(self, s: S) -> Self::Output {
        let mut i = 0;
        while i < self.len {
            let x = s.load_f32s(&self.inputs[i..]);
            let (sv, cv) = sin_cos_simd(s, x);
            let tv = tan_simd(s, x);
            let asv = asin_simd(s, x);
            let acv = acos_simd(s, x);
            let atv = atan_simd(s, x);
            let ev = exp_simd(s, x);
            let e2v = exp2_simd(s, x);
            let lnv = ln_simd(s, x);
            let l2v = log2_simd(s, x);
            let sqv = s.sqrt(x);

            s.store_u32s(s.f32_to_bits(sv), &mut self.out.sin[i..]);
            s.store_u32s(s.f32_to_bits(cv), &mut self.out.cos[i..]);
            s.store_u32s(s.f32_to_bits(tv), &mut self.out.tan[i..]);
            s.store_u32s(s.f32_to_bits(asv), &mut self.out.asin[i..]);
            s.store_u32s(s.f32_to_bits(acv), &mut self.out.acos[i..]);
            s.store_u32s(s.f32_to_bits(atv), &mut self.out.atan[i..]);
            s.store_u32s(s.f32_to_bits(ev), &mut self.out.exp[i..]);
            s.store_u32s(s.f32_to_bits(e2v), &mut self.out.exp2[i..]);
            s.store_u32s(s.f32_to_bits(lnv), &mut self.out.ln[i..]);
            s.store_u32s(s.f32_to_bits(l2v), &mut self.out.log2[i..]);
            s.store_u32s(s.f32_to_bits(sqv), &mut self.out.sqrt[i..]);
            i += S::LANES;
        }
    }
}

#[inline]
fn ordered_key(x: f32) -> i32 {
    if x == 0.0 {
        return 0;
    }
    let bits = x.to_bits() as i32;
    if bits < 0 {
        (bits & 0x7FFF_FFFF).wrapping_neg()
    } else {
        bits
    }
}

#[inline]
fn ulp_distance(a: f32, b: f32) -> u32 {
    if a.is_nan() && b.is_nan() {
        return 0;
    }
    if a.is_nan() || b.is_nan() {
        return u32::MAX;
    }
    if a == b {
        return 0;
    }
    if a.is_infinite() || b.is_infinite() {
        if a.is_infinite() && b.is_infinite() && a.is_sign_positive() == b.is_sign_positive() {
            return 0;
        }
        return u32::MAX;
    }
    ordered_key(a).abs_diff(ordered_key(b))
}

fn native_levels_to_compare() -> Vec<SimdLevel> {
    let mut levels = Vec::new();
    let wide4 = SimdLevel::resolve(SimdMode::Wide4);
    let fastest = SimdLevel::detect();
    if wide4 != SimdLevel::Scalar4 {
        levels.push(wide4);
    }
    if fastest != SimdLevel::Scalar4 && fastest != wide4 {
        levels.push(fastest);
    }
    levels
}

fn verify_chunk(
    inputs: &[f32; CHUNK],
    len: usize,
    levels: &[SimdLevel],
    scalar_out: &mut ChunkOutputs,
    simd_out: &mut ChunkOutputs,
    stats: &mut Stats,
) {
    assert!(len <= CHUNK && len % 8 == 0);

    dispatch_simd(
        SimdLevel::Scalar4,
        EvalChunk {
            inputs,
            len,
            out: scalar_out,
        },
    );

    for &level in levels {
        dispatch_simd(
            level,
            EvalChunk {
                inputs,
                len,
                out: simd_out,
            },
        );
        macro_rules! assert_slice_eq {
            ($field:ident, $name:literal) => {
                if scalar_out.$field[..len] != simd_out.$field[..len] {
                    for idx in 0..len {
                        let a = scalar_out.$field[idx];
                        let b = simd_out.$field[idx];
                        if a != b {
                            panic!(
                                "SIMD mismatch in {} for {level:?} on input 0x{:08x} ({:?}): Scalar4=0x{:08x} ({:?}) vs {level:?}=0x{:08x} ({:?})",
                                $name,
                                inputs[idx].to_bits(),
                                inputs[idx],
                                a,
                                f32::from_bits(a),
                                b,
                                f32::from_bits(b),
                            );
                        }
                    }
                }
            };
        }
        assert_slice_eq!(sin, "sin");
        assert_slice_eq!(cos, "cos");
        assert_slice_eq!(tan, "tan");
        assert_slice_eq!(asin, "asin");
        assert_slice_eq!(acos, "acos");
        assert_slice_eq!(atan, "atan");
        assert_slice_eq!(exp, "exp");
        assert_slice_eq!(exp2, "exp2");
        assert_slice_eq!(ln, "ln");
        assert_slice_eq!(log2, "log2");
        assert_slice_eq!(sqrt, "sqrt");
    }

    for i in 0..len {
        let x = inputs[i];
        let xb = x.to_bits();

        // Single-lane functions must match SIMD bit-for-bit.
        let (scalar_sin, scalar_cos) = sin_cos(x);
        assert_eq!(
            scalar_sin.to_bits(),
            scalar_out.sin[i],
            "scalar sin mismatch on 0x{xb:08x} ({x:?}): scalar=0x{:08x}, simd=0x{:08x}",
            scalar_sin.to_bits(),
            scalar_out.sin[i]
        );
        assert_eq!(
            scalar_cos.to_bits(),
            scalar_out.cos[i],
            "scalar cos mismatch on 0x{xb:08x} ({x:?}): scalar=0x{:08x}, simd=0x{:08x}",
            scalar_cos.to_bits(),
            scalar_out.cos[i]
        );
        assert_eq!(
            tan(x).to_bits(),
            scalar_out.tan[i],
            "scalar tan mismatch on 0x{xb:08x}"
        );
        let scalar_acos = acos(x).to_bits();
        assert_eq!(
            scalar_acos, scalar_out.acos[i],
            "scalar acos mismatch on 0x{xb:08x} ({x:?}): scalar=0x{scalar_acos:08x}, simd=0x{:08x}",
            scalar_out.acos[i]
        );
        let scalar_sqrt = sqrt_f32(x).to_bits();
        assert_eq!(
            scalar_sqrt, scalar_out.sqrt[i],
            "scalar sqrt_f32 mismatch on 0x{xb:08x} ({x:?}): scalar=0x{scalar_sqrt:08x}, simd=0x{:08x}",
            scalar_out.sqrt[i]
        );

        // Rounding primitives must match IEEE-754 exact rounding (including signed zeros and ±inf).
        if x.is_nan() {
            assert!(floor_f32(x).is_nan());
            assert!(ceil_f32(x).is_nan());
            assert!(trunc_f32(x).is_nan());
            assert!(round_rne_f32(x).is_nan());
            assert!(f32::from_bits(scalar_out.sin[i]).is_nan());
            assert!(f32::from_bits(scalar_out.cos[i]).is_nan());
            assert!(f32::from_bits(scalar_out.tan[i]).is_nan());
            assert!(f32::from_bits(scalar_out.asin[i]).is_nan());
            assert!(f32::from_bits(scalar_out.acos[i]).is_nan());
            assert!(f32::from_bits(scalar_out.atan[i]).is_nan());
            assert!(f32::from_bits(scalar_out.exp[i]).is_nan());
            assert!(f32::from_bits(scalar_out.exp2[i]).is_nan());
            assert!(f32::from_bits(scalar_out.ln[i]).is_nan());
            assert!(f32::from_bits(scalar_out.log2[i]).is_nan());
            assert!(f32::from_bits(scalar_out.sqrt[i]).is_nan());
            continue;
        }

        assert_eq!(
            floor_f32(x).to_bits(),
            x.floor().to_bits(),
            "floor_f32 mismatch on 0x{xb:08x}"
        );
        assert_eq!(
            ceil_f32(x).to_bits(),
            x.ceil().to_bits(),
            "ceil_f32 mismatch on 0x{xb:08x}"
        );
        assert_eq!(
            trunc_f32(x).to_bits(),
            x.trunc().to_bits(),
            "trunc_f32 mismatch on 0x{xb:08x}"
        );
        assert_eq!(
            round_rne_f32(x).to_bits(),
            x.round_ties_even().to_bits(),
            "round_rne_f32 mismatch on 0x{xb:08x}"
        );

        let xd = f64::from(x);
        if x.is_finite() {
            stats
                .sin
                .record(xb, f32::from_bits(scalar_out.sin[i]), xd.sin() as f32);
            stats
                .cos
                .record(xb, f32::from_bits(scalar_out.cos[i]), xd.cos() as f32);
            stats
                .atan
                .record(xb, f32::from_bits(scalar_out.atan[i]), xd.atan() as f32);
            stats
                .exp
                .record(xb, f32::from_bits(scalar_out.exp[i]), xd.exp() as f32);
            stats
                .exp2
                .record(xb, f32::from_bits(scalar_out.exp2[i]), xd.exp2() as f32);

            if (-1.0..=1.0).contains(&x) {
                stats
                    .asin
                    .record(xb, f32::from_bits(scalar_out.asin[i]), xd.asin() as f32);
                stats
                    .acos
                    .record(xb, f32::from_bits(scalar_out.acos[i]), xd.acos() as f32);
            } else {
                // `verim` contract clamps finite inputs outside [-1, 1] rather than returning NaN.
                assert!(f32::from_bits(scalar_out.asin[i]).is_finite());
                assert!(f32::from_bits(scalar_out.acos[i]).is_finite());
            }

            if x > 0.0 {
                stats
                    .ln
                    .record(xb, f32::from_bits(scalar_out.ln[i]), xd.ln() as f32);
                stats
                    .log2
                    .record(xb, f32::from_bits(scalar_out.log2[i]), xd.log2() as f32);
            } else if x == 0.0 {
                assert_eq!(f32::from_bits(scalar_out.ln[i]), f32::NEG_INFINITY);
                assert_eq!(f32::from_bits(scalar_out.log2[i]), f32::NEG_INFINITY);
            } else {
                assert!(f32::from_bits(scalar_out.ln[i]).is_nan());
                assert!(f32::from_bits(scalar_out.log2[i]).is_nan());
            }

            if x >= 0.0 {
                let got_sqrt = f32::from_bits(scalar_out.sqrt[i]);
                let ref_sqrt = xd.sqrt() as f32;
                stats.sqrt.record(xb, got_sqrt, ref_sqrt);
                assert_eq!(
                    got_sqrt.to_bits(),
                    ref_sqrt.to_bits(),
                    "sqrt not correctly rounded on 0x{xb:08x} ({x:?})"
                );
            } else {
                assert!(f32::from_bits(scalar_out.sqrt[i]).is_nan());
            }
        } else {
            // ±infinity special-case checks.
            assert!(f32::from_bits(scalar_out.sin[i]).is_nan());
            assert!(f32::from_bits(scalar_out.cos[i]).is_nan());
            assert!(f32::from_bits(scalar_out.tan[i]).is_nan());
            assert!(f32::from_bits(scalar_out.asin[i]).is_finite());
            assert!(f32::from_bits(scalar_out.acos[i]).is_finite());
            if x.is_sign_positive() {
                assert_eq!(f32::from_bits(scalar_out.exp[i]), f32::INFINITY);
                assert_eq!(f32::from_bits(scalar_out.exp2[i]), f32::INFINITY);
                assert_eq!(f32::from_bits(scalar_out.ln[i]), f32::INFINITY);
                assert_eq!(f32::from_bits(scalar_out.log2[i]), f32::INFINITY);
                assert_eq!(f32::from_bits(scalar_out.sqrt[i]), f32::INFINITY);
            } else {
                assert_eq!(f32::from_bits(scalar_out.exp[i]), 0.0);
                assert_eq!(f32::from_bits(scalar_out.exp2[i]), 0.0);
                assert!(f32::from_bits(scalar_out.ln[i]).is_nan());
                assert!(f32::from_bits(scalar_out.log2[i]).is_nan());
                assert!(f32::from_bits(scalar_out.sqrt[i]).is_nan());
            }
        }
    }
}

#[test]
fn exhaustive_f32_smoke_boundaries() {
    let _guard = DeterministicFpGuard::enter();
    let levels = native_levels_to_compare();
    let mut scalar_out = ChunkOutputs::boxed_zeroed();
    let mut simd_out = ChunkOutputs::boxed_zeroed();
    let mut stats = Stats::default();

    let special_bits: [u32; 32] = [
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x0000_0001, // +min subnormal
        0x8000_0001, // -min subnormal
        0x007F_FFFF, // +max subnormal
        0x0080_0000, // +min normal
        0x3EFF_FFFF, // 0.5 - 1 ULP
        0x3F00_0000, // 0.5
        0x3F00_0001, // 0.5 + 1 ULP
        0x3F7F_FFFF, // 1.0 - 1 ULP
        0x3F80_0000, // 1.0
        0x3F80_0001, // 1.0 + 1 ULP
        0xBF00_0000, // -0.5
        0xBF80_0000, // -1.0
        0xBF80_0001, // -1.0 - 1 ULP
        0x4480_0000, // 1024.0
        0x4480_0001, // 1024.0 + 1 ULP
        0xC480_0001, // -1024.0 - 1 ULP
        0x42B1_7217, // near exp overflow
        0x42B1_7218, // exp overflow
        0xC2CF_F1B5, // near exp underflow
        0xC316_0000, // -150.0 (exp2 underflow)
        0x4300_0000, // +128.0 (exp2 overflow)
        0x7F7F_FFFF, // +f32::MAX
        0xFF7F_FFFF, // -f32::MAX
        0x7F80_0000, // +inf
        0xFF80_0000, // -inf
        0x7FC0_0000, // canonical qNaN
        0x7FC0_1234, // custom qNaN payload
        0x7F80_0001, // signaling NaN
        0xFFC0_0000, // negative qNaN
        0xFFFF_FFFF, // all-ones NaN
    ];

    let mut inputs = [0.0_f32; CHUNK];
    for (dst, &bits) in inputs.iter_mut().zip(&special_bits) {
        *dst = f32::from_bits(bits);
    }
    verify_chunk(
        &inputs,
        special_bits.len(),
        &levels,
        &mut scalar_out,
        &mut simd_out,
        &mut stats,
    );
    assert_eq!(stats.sqrt.max_ulp, 0);
    assert!(stats.sin.max_ulp <= 2);
    assert!(stats.cos.max_ulp <= 2);
}

#[test]
#[ignore = "exhaustive 2^32 f32 sweep (~10-30s in release)"]
fn exhaustive_f32_all_4_billion_patterns() {
    let started = Instant::now();
    let levels = native_levels_to_compare();
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let total_chunks = (1_u64 << 32) / (CHUNK as u64);
    let next_chunk = AtomicU64::new(0);

    let merged = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let levels_ref = &levels;
            let next_ref = &next_chunk;
            handles.push(scope.spawn(move || {
                let _guard = DeterministicFpGuard::enter();
                let mut inputs = [0.0_f32; CHUNK];
                let mut scalar_out = ChunkOutputs::boxed_zeroed();
                let mut simd_out = ChunkOutputs::boxed_zeroed();
                let mut local = Stats::default();
                loop {
                    let chunk_idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if chunk_idx >= total_chunks {
                        break;
                    }
                    let base = (chunk_idx * CHUNK as u64) as u32;
                    for (offset, slot) in inputs.iter_mut().enumerate() {
                        *slot = f32::from_bits(base.wrapping_add(offset as u32));
                    }
                    verify_chunk(
                        &inputs,
                        CHUNK,
                        levels_ref,
                        &mut scalar_out,
                        &mut simd_out,
                        &mut local,
                    );
                }
                local
            }));
        }
        let mut all = Stats::default();
        for handle in handles {
            all.merge(handle.join().expect("exhaustive worker panicked"));
        }
        all
    });

    let elapsed = started.elapsed();
    println!(
        "\n=== verim exhaustive 2^32 f32 sweep ({threads}T, {elapsed:.2?}, backends=Scalar4 + {levels:?}) ==="
    );
    for (name, st) in [
        ("sin", merged.sin),
        ("cos", merged.cos),
        ("asin", merged.asin),
        ("acos", merged.acos),
        ("atan", merged.atan),
        ("exp", merged.exp),
        ("exp2", merged.exp2),
        ("ln", merged.ln),
        ("log2", merged.log2),
        ("sqrt_f32", merged.sqrt),
    ] {
        println!(
            "  {name:<10} max_ulp={:<4} worst_x=0x{:08x} ({:?}) got=0x{:08x} ref=0x{:08x}",
            st.max_ulp,
            st.worst_input_bits,
            f32::from_bits(st.worst_input_bits),
            st.worst_got_bits,
            st.worst_ref_bits,
        );
    }

    assert_eq!(merged.sqrt.max_ulp, 0, "sqrt_f32 must be 0 ULP everywhere");
    assert!(
        merged.sin.max_ulp <= 2,
        "sin max ULP {}",
        merged.sin.max_ulp
    );
    assert!(
        merged.cos.max_ulp <= 2,
        "cos max ULP {}",
        merged.cos.max_ulp
    );
    assert!(
        merged.asin.max_ulp <= 2,
        "asin max ULP {}",
        merged.asin.max_ulp
    );
    assert!(
        merged.acos.max_ulp <= 1,
        "acos max ULP {}",
        merged.acos.max_ulp
    );
    assert!(
        merged.atan.max_ulp <= 3,
        "atan max ULP {}",
        merged.atan.max_ulp
    );
    assert!(
        merged.exp.max_ulp <= 1,
        "exp max ULP {}",
        merged.exp.max_ulp
    );
    assert!(
        merged.exp2.max_ulp <= 1,
        "exp2 max ULP {}",
        merged.exp2.max_ulp
    );
    assert!(merged.ln.max_ulp <= 1, "ln max ULP {}", merged.ln.max_ulp);
    assert!(
        merged.log2.max_ulp <= 2,
        "log2 max ULP {}",
        merged.log2.max_ulp
    );
}

#[test]
#[ignore = "exhaustive 2^30 [0, 1] atan2 four-octant sweep (~2-5s in release)"]
fn exhaustive_atan2_all_unit_ratios_four_octants() {
    use verim::math::atan2;

    let started = Instant::now();
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    // Cover every binary32 value in [0.0, 1.0]: bit patterns 0x0000_0000..=0x3f80_0000.
    let end_bits: u32 = 1.0_f32.to_bits() + 1;
    let block: u32 = 1 << 16;
    let total_blocks = end_bits.div_ceil(block) as u64;
    let next_block = AtomicU64::new(0);

    let worst = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let next_ref = &next_block;
            handles.push(scope.spawn(move || {
                let _guard = DeterministicFpGuard::enter();
                let mut stat = UlpStat::default();
                loop {
                    let blk = next_ref.fetch_add(1, Ordering::Relaxed);
                    if blk >= total_blocks {
                        break;
                    }
                    let start = (blk as u32) * block;
                    let stop = start.saturating_add(block).min(end_bits);
                    for bits in start..stop {
                        let r = f32::from_bits(bits);
                        let rd = f64::from(r);
                        // Test all 4 octant reconstructions: (r, 1), (1, r), (1, -r), (r, -1).
                        for (y, x, ref_angle) in [
                            (r, 1.0_f32, rd.atan2(1.0) as f32),
                            (1.0_f32, r, 1.0_f64.atan2(rd) as f32),
                            (1.0_f32, -r, 1.0_f64.atan2(-rd) as f32),
                            (r, -1.0_f32, rd.atan2(-1.0) as f32),
                        ] {
                            stat.record(bits, atan2(y, x), ref_angle);
                        }
                    }
                }
                stat
            }));
        }
        let mut all = UlpStat::default();
        for handle in handles {
            all.merge(handle.join().expect("atan2 worker panicked"));
        }
        all
    });

    println!(
        "\n=== exhaustive atan2 [0, 1] x 4 octants ({threads}T, {:.2?}): max_ulp={} worst_r=0x{:08x} ({:?}) got=0x{:08x} ref=0x{:08x} ===",
        started.elapsed(),
        worst.max_ulp,
        worst.worst_input_bits,
        f32::from_bits(worst.worst_input_bits),
        worst.worst_got_bits,
        worst.worst_ref_bits,
    );
    assert!(
        worst.max_ulp <= 2,
        "atan2 max ULP {} exceeded 2 at r=0x{:08x}",
        worst.max_ulp,
        worst.worst_input_bits
    );
}
