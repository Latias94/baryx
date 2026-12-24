#![forbid(unsafe_code)]

use core::hint::black_box;
use std::process::ExitCode;
use std::time::Instant;

use nalgebra::{Matrix4, Quaternion, UnitQuaternion, Vector3};
use verim::simd::{MAX_SIMD_LANES, Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd};

const ITEMS: usize = 16_384;
const MATRICES: usize = 8_192;
const WARMUPS: usize = 3;
const ROUNDS: usize = 11;
const BATCHES: usize = 32;

struct Rng(u32);

impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 / 16_777_216.0
    }

    fn signed(&mut self) -> f32 {
        self.unit() * 2.0 - 1.0
    }

    fn quaternion(&mut self) -> [f32; 4] {
        let q: [f64; 4] = core::array::from_fn(|_| f64::from(self.signed()));
        let norm = q.iter().map(|value| value * value).sum::<f64>().sqrt();
        q.map(|value| (value / norm) as f32)
    }

    fn matrix(&mut self) -> [f32; 16] {
        // Dense, strictly diagonally dominant and invertible.
        core::array::from_fn(|i| self.signed() + if i % 5 == 0 { 5.0 } else { 0.0 })
    }
}

#[inline(always)]
fn measure<I, O: Clone>(
    kernel: &str,
    implementation: &str,
    inputs: &[I],
    zero: O,
    unit: &str,
    mut batch: impl FnMut(&[I], &mut [O]),
) {
    let mut output = vec![zero; inputs.len()];
    let mut samples = [0.0; ROUNDS];
    for round in 0..(WARMUPS + ROUNDS) {
        let start = Instant::now();
        for _ in 0..BATCHES {
            batch(black_box(inputs), black_box(&mut output));
            black_box(&output);
        }
        let ns = start.elapsed().as_secs_f64() * 1e9 / (inputs.len() * BATCHES) as f64;
        if round >= WARMUPS {
            samples[round - WARMUPS] = ns;
        }
    }
    samples.sort_unstable_by(f64::total_cmp);
    let median = samples[ROUNDS / 2];
    println!(
        "| {kernel} | {implementation} | {} | {median:.3} | {:.3} | {unit} |",
        inputs.len(),
        1000.0 / median,
    );
}

fn per_item<I, O: Clone>(
    kernel: &str,
    implementation: &str,
    input: &[I],
    zero: O,
    unit: &str,
    f: impl Fn(&I) -> O,
) {
    measure(kernel, implementation, input, zero, unit, |src, dst| {
        for (value, out) in src.iter().zip(dst) {
            *out = f(value);
        }
    });
}

fn graphics(rng: &mut Rng) {
    let vectors: Vec<([f32; 3], [f32; 3])> = (0..ITEMS)
        .map(|_| {
            (
                core::array::from_fn(|i| rng.signed() + if i == 0 { 2.0 } else { 0.0 }),
                core::array::from_fn(|_| rng.signed()),
            )
        })
        .collect();
    let rotations: Vec<_> = vectors
        .iter()
        .map(|(v, _)| (rng.quaternion(), rng.quaternion(), *v, rng.unit()))
        .collect();
    let matrices: Vec<_> = (0..MATRICES)
        .map(|_| (rng.matrix(), rng.matrix()))
        .collect();

    // Convert inputs before timing and preserve each library's native result layout.
    macro_rules! run {
        ($label:literal, $vec:expr, $quat:expr, $mat:expr, $normalize:ident, $rotate:expr, $inverse:expr) => {{
            let vectors: Vec<_> = vectors.iter().map(|&(a, b)| ($vec(a), $vec(b))).collect();
            let rotations: Vec<_> = rotations
                .iter()
                .map(|&(a, b, v, t)| ($quat(a), $quat(b), $vec(v), t))
                .collect();
            let matrices: Vec<_> = matrices.iter().map(|&(a, b)| ($mat(a), $mat(b))).collect();
            let v = vectors[0].0;
            let (q, _, _, _) = rotations[0];
            let m = matrices[0].0;
            per_item(
                "Vec3 dot + cross + normalize",
                $label,
                &vectors,
                (0.0, v, v),
                "M ops/s",
                |&(a, b)| (a.dot(b), a.cross(b), a.$normalize()),
            );
            per_item(
                "Quat multiply + rotate Vec3",
                $label,
                &rotations,
                v,
                "M ops/s",
                |&(a, b, v, _)| $rotate(a * b, v),
            );
            per_item(
                "Quat slerp",
                $label,
                &rotations,
                q,
                "M ops/s",
                |&(a, b, _, t)| a.slerp(b, t),
            );
            per_item(
                "Mat4 multiply",
                $label,
                &matrices,
                m,
                "M ops/s",
                |&(a, b)| a * b,
            );
            let inverse_inputs: Vec<_> = matrices.iter().map(|&(a, _)| a).collect();
            per_item(
                "Mat4 inverse",
                $label,
                &inverse_inputs,
                m,
                "M ops/s",
                $inverse,
            );
        }};
    }
    run!(
        "verim",
        |a: [f32; 3]| verim::Vec3::new(a[0], a[1], a[2]),
        |[x, y, z, w]: [f32; 4]| verim::Quat::from_xyzw(x, y, z, w),
        |a| verim::Mat4::from_cols_array(&a),
        normalize_or_zero,
        verim::Quat::rotate,
        |a| verim::Mat4::inverse_or_zero(*a)
    );
    run!(
        "glam 0.34.4",
        glam::Vec3::from_array,
        glam::Quat::from_array,
        |a| glam::Mat4::from_cols_array(&a),
        normalize,
        |q, v| q * v,
        glam::Mat4::inverse
    );

    let vectors: Vec<_> = vectors
        .iter()
        .map(|&(a, b)| (Vector3::from(a), Vector3::from(b)))
        .collect();
    let quaternion =
        |[x, y, z, w]: [f32; 4]| UnitQuaternion::new_unchecked(Quaternion::new(w, x, y, z));
    let rotations: Vec<_> = rotations
        .iter()
        .map(|&(a, b, v, t)| (quaternion(a), quaternion(b), Vector3::from(v), t))
        .collect();
    let matrices: Vec<_> = matrices
        .iter()
        .map(|&(a, b)| {
            (
                Matrix4::from_column_slice(&a),
                Matrix4::from_column_slice(&b),
            )
        })
        .collect();
    let label = "nalgebra 0.35.0";
    let v = Vector3::zeros();
    per_item(
        "Vec3 dot + cross + normalize",
        label,
        &vectors,
        (0.0, v, v),
        "M ops/s",
        |(a, b)| (a.dot(b), a.cross(b), a.normalize()),
    );
    per_item(
        "Quat multiply + rotate Vec3",
        label,
        &rotations,
        v,
        "M ops/s",
        |&(a, b, v, _)| (a * b) * v,
    );
    per_item(
        "Quat slerp",
        label,
        &rotations,
        UnitQuaternion::identity(),
        "M ops/s",
        |(a, b, _, t)| a.slerp(b, *t),
    );
    per_item(
        "Mat4 multiply",
        label,
        &matrices,
        Matrix4::zeros(),
        "M ops/s",
        |(a, b)| a * b,
    );
    let matrices: Vec<_> = matrices.into_iter().map(|(a, _)| a).collect();
    per_item(
        "Mat4 inverse",
        label,
        &matrices,
        Matrix4::zeros(),
        "M ops/s",
        |a| a.try_inverse().expect("diagonally dominant matrix"),
    );
}

struct Transcendentals {
    x: Vec<f32>,
    y: Vec<f32>,
    base: Vec<f32>,
    exponent: Vec<f32>,
}

fn binary(kernel: &str, label: &str, lhs: &[f32], rhs: &[f32], f: impl Fn(f32, f32) -> f32) {
    measure(kernel, label, lhs, 0.0, "M ops/s", |src, dst| {
        for ((&a, &b), out) in src.iter().zip(black_box(rhs)).zip(dst) {
            *out = f(a, b);
        }
    });
}

#[inline(always)]
fn unary_wide<S: Simd>(
    s: S,
    name: &str,
    label: &str,
    input: &[f32],
    f: impl Fn(S, S::F32s) -> S::F32s,
) {
    measure(name, label, input, 0.0, "M ops/s", |src, dst| {
        for (x, out) in src
            .chunks_exact(S::LANES)
            .zip(dst.chunks_exact_mut(S::LANES))
        {
            s.store_f32s(f(s, s.load_f32s(x)), out);
        }
    });
}

#[inline(always)]
fn binary_wide<S: Simd>(
    s: S,
    name: &str,
    label: &str,
    lhs: &[f32],
    rhs: &[f32],
    f: impl Fn(S, S::F32s, S::F32s) -> S::F32s,
) {
    measure(name, label, lhs, 0.0, "M ops/s", |src, dst| {
        for ((a, b), out) in src
            .chunks_exact(S::LANES)
            .zip(black_box(rhs).chunks_exact(S::LANES))
            .zip(dst.chunks_exact_mut(S::LANES))
        {
            s.store_f32s(f(s, s.load_f32s(a), s.load_f32s(b)), out);
        }
    });
}

impl SimdDispatch for &Transcendentals {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        let label = format!("verim {:?} ({} lanes)", S::LEVEL, S::LANES);
        measure(
            "sin_cos",
            &label,
            &self.x,
            (0.0, 0.0),
            "M ops/s",
            |src, dst| {
                for (x, out) in src
                    .chunks_exact(S::LANES)
                    .zip(dst.chunks_exact_mut(S::LANES))
                {
                    let (sin, cos) = verim::sin_cos_simd(s, s.load_f32s(x));
                    let mut sins = [0.0; MAX_SIMD_LANES];
                    let mut cosines = [0.0; MAX_SIMD_LANES];
                    s.store_f32s(sin, &mut sins);
                    s.store_f32s(cos, &mut cosines);
                    for (lane, value) in out.iter_mut().enumerate() {
                        *value = (sins[lane], cosines[lane]);
                    }
                }
            },
        );
        binary_wide(s, "atan2", &label, &self.y, &self.x, verim::atan2_simd);
        let lane_map = format!("{label}, scalar lanes");
        unary_wide(s, "exp", &lane_map, &self.exponent, verim::exp_simd);
        unary_wide(s, "ln", &lane_map, &self.base, verim::ln_simd);
        // Verim has no powf_simd entry point. Preserve its binary64 intermediates by mapping
        // powf per lane, with the same SIMD loads/stores as the other batched operations.
        binary_wide(
            s,
            "powf",
            &lane_map,
            &self.base,
            &self.exponent,
            |s, a, b| {
                let mut bases = [0.0; MAX_SIMD_LANES];
                let mut exponents = [0.0; MAX_SIMD_LANES];
                s.store_f32s(a, &mut bases);
                s.store_f32s(b, &mut exponents);
                for i in 0..S::LANES {
                    bases[i] = verim::powf(bases[i], exponents[i]);
                }
                s.load_f32s(&bases)
            },
        );
    }
}

fn transcendentals(rng: &mut Rng) {
    let inputs = Transcendentals {
        x: (0..ITEMS).map(|_| rng.signed() * 32.0).collect(),
        y: (0..ITEMS).map(|_| rng.signed() * 32.0).collect(),
        base: (0..ITEMS).map(|_| 0.125 + rng.unit() * 7.875).collect(),
        exponent: (0..ITEMS).map(|_| rng.signed() * 8.0).collect(),
    };
    let label = "verim scalar";
    per_item("sin_cos", label, &inputs.x, (0.0, 0.0), "M ops/s", |&x| {
        verim::sin_cos(x)
    });
    binary("atan2", label, &inputs.y, &inputs.x, verim::atan2);
    per_item("exp", label, &inputs.exponent, 0.0, "M ops/s", |&x| {
        verim::exp(x)
    });
    per_item("ln", label, &inputs.base, 0.0, "M ops/s", |&x| verim::ln(x));
    binary("powf", label, &inputs.base, &inputs.exponent, verim::powf);

    let wide4 = SimdLevel::resolve(SimdMode::Wide4);
    let auto = SimdLevel::resolve(SimdMode::Auto);
    if wide4 != SimdLevel::Scalar4 {
        dispatch_simd(wide4, &inputs);
    }
    if auto != SimdLevel::Scalar4 && auto != wide4 {
        dispatch_simd(auto, &inputs);
    }

    #[allow(
        clippy::disallowed_methods,
        reason = "the non-deterministic platform math is the comparison baseline"
    )]
    {
        let label = "std f32 (platform libm)";
        per_item("sin_cos", label, &inputs.x, (0.0, 0.0), "M ops/s", |&x| {
            x.sin_cos()
        });
        binary("atan2", label, &inputs.y, &inputs.x, f32::atan2);
        per_item("exp", label, &inputs.exponent, 0.0, "M ops/s", |&x| x.exp());
        per_item("ln", label, &inputs.base, 0.0, "M ops/s", |&x| x.ln());
        binary("powf", label, &inputs.base, &inputs.exponent, f32::powf);
    }
}

fn compression(rng: &mut Rng) {
    use verim::quant::*;
    let quats: Vec<_> = (0..ITEMS)
        .map(|_| {
            let [x, y, z, w] = rng.quaternion();
            verim::Quat::from_xyzw(x, y, z, w)
        })
        .collect();
    let u32s: Vec<_> = quats
        .iter()
        .copied()
        .map(pack_quat_smallest_three_u32)
        .collect();
    let u64s: Vec<_> = quats
        .iter()
        .copied()
        .map(pack_quat_smallest_three_u64)
        .collect();
    per_item("Quat pack u32", "verim", &quats, 0, "M quats/s", |&q| {
        pack_quat_smallest_three_u32(q)
    });
    per_item(
        "Quat unpack u32",
        "verim",
        &u32s,
        verim::Quat::IDENTITY,
        "M quats/s",
        |&bits| unpack_quat_smallest_three_u32(bits),
    );
    per_item("Quat pack u64", "verim", &quats, 0, "M quats/s", |&q| {
        pack_quat_smallest_three_u64(q)
    });
    per_item(
        "Quat unpack u64",
        "verim",
        &u64s,
        verim::Quat::IDENTITY,
        "M quats/s",
        |&bits| unpack_quat_smallest_three_u64(bits),
    );
}

fn main() -> ExitCode {
    println!(
        "f32, {WARMUPS} warmup and {ROUNDS} timed rounds of {BATCHES} batches each. One op is one item through the listed kernel.\n"
    );
    println!("| Kernel | Implementation | Items per batch | Median ns/op | Rate | Unit |");
    println!("| --- | --- | ---: | ---: | ---: | --- |");

    let mut rng = Rng(0xa913_70f5);
    graphics(&mut rng);
    transcendentals(&mut rng);
    compression(&mut rng);

    let scalar = verim::parity_digest(SimdMode::Scalar4);
    let auto = verim::parity_digest(SimdMode::Auto);
    let equal = scalar == auto;
    println!(
        "\nVerim bit parity Scalar4={scalar:016x} Auto({:?})={auto:016x} equal={equal}",
        SimdLevel::resolve(SimdMode::Auto)
    );
    if equal {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
