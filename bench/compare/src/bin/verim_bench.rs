#![forbid(unsafe_code)]

use core::hint::black_box;
use std::process::ExitCode;
use std::time::Instant;

use nalgebra::{Matrix4, Quaternion, UnitQuaternion, Vector3};
use verim::simd::{MAX_SIMD_LANES, Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd};

const ITEMS: usize = 16_384;
const MATRICES: usize = ITEMS;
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

struct Options {
    quick: bool,
    json: bool,
    mode: String,
}
static OPTIONS: std::sync::OnceLock<Options> = std::sync::OnceLock::new();
fn options() -> &'static Options {
    OPTIONS.get().unwrap()
}
fn enabled(mode: &str) -> bool {
    options().mode == "all" || options().mode == mode
}
fn emit(kernel: &str, implementation: &str, mode: &str, ns: f64, error: Option<u32>) {
    let items = if mode == "cold-single" { 1 } else { ITEMS };
    if options().json {
        static FIRST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
        if !FIRST.swap(false, std::sync::atomic::Ordering::Relaxed) {
            println!(",");
        }
        let error = error.map_or_else(|| "null".into(), |x| x.to_string());
        print!(
            r#"{{"kernel":"{kernel}","implementation":"{implementation}","mode":"{mode}","items":{items},"median_ns":{ns:.4},"max_ulp":{error}}}"#
        );
    } else {
        let error = error.map_or_else(|| "-".into(), |x| x.to_string());
        println!("| {kernel} | {implementation} | {mode} | {items} | {ns:.3} | {error} |");
    }
}
fn ulp(a: f32, b: f32) -> u32 {
    fn ordered(x: f32) -> u32 {
        let bits = x.to_bits();
        if x.is_sign_negative() {
            0x80000000 - (bits & 0x7fffffff)
        } else {
            bits | 0x80000000
        }
    }
    if !a.is_finite() || !b.is_finite() {
        return u32::MAX;
    }
    ordered(a).abs_diff(ordered(b))
}
trait Feedback: Clone {
    fn bits(&self) -> u32;
    fn error(&self, _: &Self) -> u32 {
        unreachable!("only transcendentals have references")
    }
}
impl Feedback for f32 {
    fn bits(&self) -> u32 {
        self.to_bits()
    }
    fn error(&self, b: &Self) -> u32 {
        ulp(*self, *b)
    }
}
impl Feedback for (f32, f32) {
    fn bits(&self) -> u32 {
        self.0.to_bits() ^ self.1.to_bits()
    }
    fn error(&self, b: &Self) -> u32 {
        ulp(self.0, b.0).max(ulp(self.1, b.1))
    }
}
impl<T: Clone + Feedback> Feedback for (f32, T, T) {
    fn bits(&self) -> u32 {
        self.0.to_bits() ^ self.1.bits() ^ self.2.bits()
    }
}
macro_rules! feedback {
    ($ty:ty,$f:expr) => {
        impl Feedback for $ty {
            fn bits(&self) -> u32 {
                ($f)(self)
            }
        }
    };
}
feedback!(u32, |x: &u32| *x);
feedback!(u64, |x: &u64| *x as u32);
feedback!(glam::Vec3, |v: &glam::Vec3| v.x.to_bits());
feedback!(verim::Vec3, |v: &verim::Vec3| v.x.to_bits());
feedback!(Vector3<f32>, |v: &Vector3<f32>| v.x.to_bits());
feedback!(glam::Quat, |q: &glam::Quat| q.x.to_bits());
feedback!(verim::Quat, |q: &verim::Quat| q.x.to_bits());
feedback!(UnitQuaternion<f32>, |q: &UnitQuaternion<f32>| q.i.to_bits());
feedback!(glam::Mat4, |m: &glam::Mat4| m.x_axis.x.to_bits());
feedback!(verim::Mat4, |m: &verim::Mat4| m.x_axis.x.to_bits());
feedback!(Matrix4<f32>, |m: &Matrix4<f32>| m[0].to_bits());
// Keep the entire timed loop inside the SIMD dispatch target-feature boundary.
// Outlining either the sampler or the batch closure forces per-op AVX2 shims.
#[inline(always)]
fn median(mut run: impl FnMut() -> f64) -> f64 {
    let mut samples = Vec::new();
    let warm = if options().quick { 1 } else { WARMUPS };
    let rounds = if options().quick { 3 } else { ROUNDS };
    for i in 0..warm + rounds {
        let ns = run();
        if i >= warm {
            samples.push(ns);
        }
    }
    samples.sort_unstable_by(f64::total_cmp);
    samples[rounds / 2]
}
#[inline(always)]
fn measure<I, O: Feedback>(
    kernel: &str,
    label: &str,
    input: &[I],
    zero: O,
    reference: Option<&[O]>,
    mut batch: impl FnMut(&[I], &mut [O]),
) -> Option<u32> {
    let mut output = vec![zero; input.len()];
    let error = reference.map(|expected| {
        batch(input, &mut output);
        output
            .iter()
            .zip(expected)
            .map(|(a, b)| a.error(b))
            .max()
            .unwrap()
    });
    if enabled("batch") {
        let batches = if options().quick { 1 } else { BATCHES };
        let ns = median(
            #[inline(always)]
            || {
                let start = Instant::now();
                for _ in 0..batches {
                    batch(black_box(input), black_box(&mut output));
                    black_box(&output);
                }
                start.elapsed().as_secs_f64() * 1e9 / (input.len() * batches) as f64
            },
        );
        emit(kernel, label, "batch", ns, error);
    }
    error
}
fn per_item<I, O: Feedback>(
    kernel: &str,
    label: &str,
    input: &[I],
    zero: O,
    reference: Option<&[O]>,
    f: impl Fn(&I) -> O,
) {
    let error = measure(kernel, label, input, zero, reference, |src, dst| {
        for (value, out) in src.iter().zip(dst) {
            *out = f(value);
        }
    });
    if enabled("dependency") {
        // Every load depends on the previous result. Mix in the iteration to avoid short cycles.
        let ns = median(|| {
            let mut next = black_box(0usize);
            let start = Instant::now();
            for i in 0..ITEMS {
                let value = black_box(f(&input[next]));
                next = (value.bits() as usize ^ i.wrapping_mul(40503)) & (ITEMS - 1);
            }
            black_box(next);
            start.elapsed().as_secs_f64() * 1e9 / ITEMS as f64
        });
        emit(kernel, label, "dependency", ns, error);
    }
    if enabled("cold-single") {
        let mut cache = vec![0u8; 32 * 1024 * 1024];
        let mut index = 0;
        let ns = median(|| {
            for x in cache.iter_mut().step_by(64) {
                *x = x.wrapping_add(1);
            }
            black_box(&cache);
            index = (index + 4051) % ITEMS;
            let x = black_box(&input[index]);
            let start = Instant::now();
            black_box(f(x));
            start.elapsed().as_secs_f64() * 1e9
        });
        emit(kernel, label, "cold-single", ns, error);
    }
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
            let single: Vec<_> = vectors.iter().map(|pair| pair.0).collect();
            per_item("Vec3 normalize_or_zero", $label, &single, v, None, |x| {
                x.normalize_or_zero()
            });
            let (q, _, _, _) = rotations[0];
            let m = matrices[0].0;
            per_item(
                concat!("Vec3 dot + cross + ", stringify!($normalize)),
                $label,
                &vectors,
                (0.0, v, v),
                None,
                |&(a, b)| (a.dot(b), a.cross(b), a.$normalize()),
            );
            per_item(
                "Quat multiply + rotate Vec3",
                $label,
                &rotations,
                v,
                None,
                |&(a, b, v, _)| $rotate(a * b, v),
            );
            per_item(
                "Quat slerp",
                $label,
                &rotations,
                q,
                None,
                |&(a, b, _, t)| a.slerp(b, t),
            );
            per_item("Mat4 multiply", $label, &matrices, m, None, |&(a, b)| a * b);
            let inverse_inputs: Vec<_> = matrices.iter().map(|&(a, _)| a).collect();
            per_item("Mat4 inverse", $label, &inverse_inputs, m, None, $inverse);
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
        normalize_or_zero,
        |q, v| q * v,
        glam::Mat4::inverse
    );

    let single: Vec<_> = vectors
        .iter()
        .map(|(v, _)| glam::Vec3::from_array(*v))
        .collect();
    per_item(
        "Vec3 normalize",
        "glam 0.34.4",
        &single,
        glam::Vec3::ZERO,
        None,
        |x| x.normalize(),
    );
    let glam_inputs: Vec<_> = vectors
        .iter()
        .map(|&(a, b)| (glam::Vec3::from_array(a), glam::Vec3::from_array(b)))
        .collect();
    per_item(
        "Vec3 dot + cross + normalize",
        "glam 0.34.4",
        &glam_inputs,
        (0., glam::Vec3::ZERO, glam::Vec3::ZERO),
        None,
        |&(a, b)| (a.dot(b), a.cross(b), a.normalize()),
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
        None,
        |(a, b)| (a.dot(b), a.cross(b), a.normalize()),
    );
    per_item(
        "Quat multiply + rotate Vec3",
        label,
        &rotations,
        v,
        None,
        |&(a, b, v, _)| (a * b) * v,
    );
    per_item(
        "Quat slerp",
        label,
        &rotations,
        UnitQuaternion::identity(),
        None,
        |(a, b, _, t)| a.slerp(b, *t),
    );
    per_item(
        "Mat4 multiply",
        label,
        &matrices,
        Matrix4::zeros(),
        None,
        |(a, b)| a * b,
    );
    let matrices: Vec<_> = matrices.into_iter().map(|(a, _)| a).collect();
    per_item(
        "Mat4 inverse",
        label,
        &matrices,
        Matrix4::zeros(),
        None,
        |a| a.try_inverse().expect("diagonally dominant matrix"),
    );
}

struct Transcendentals {
    x: Vec<f32>,
    y: Vec<f32>,
    base: Vec<f32>,
    exponent: Vec<f32>,
}

#[allow(clippy::disallowed_methods, reason = "independent binary64 reference")]
fn reference(name: &str, x: &[f32], y: &[f32]) -> Vec<f32> {
    x.iter()
        .enumerate()
        .map(|(i, &a)| {
            let a = f64::from(a);
            (match name {
                "atan2" => a.atan2(y[i] as f64),
                "powf" => a.powf(y[i] as f64),
                "exp" => a.exp(),
                "ln" => a.ln(),
                _ => unreachable!(),
            }) as f32
        })
        .collect()
}
#[allow(clippy::disallowed_methods, reason = "independent binary64 reference")]
fn trig(x: &[f32]) -> Vec<(f32, f32)> {
    x.iter()
        .map(|&a| {
            let (s, c) = f64::from(a).sin_cos();
            (s as f32, c as f32)
        })
        .collect()
}
fn binary(kernel: &str, label: &str, lhs: &[f32], rhs: &[f32], f: impl Fn(f32, f32) -> f32) {
    let pairs: Vec<_> = lhs.iter().copied().zip(rhs.iter().copied()).collect();
    per_item(
        kernel,
        label,
        &pairs,
        0.,
        Some(&reference(kernel, lhs, rhs)),
        |&(a, b)| f(a, b),
    );
}
#[inline(always)]
fn unary_wide<S: Simd>(
    s: S,
    name: &str,
    label: &str,
    input: &[f32],
    f: impl Fn(S, S::F32s) -> S::F32s,
) {
    measure(
        name,
        label,
        input,
        0.0,
        Some(&reference(name, input, &[])),
        #[inline(always)]
        |src, dst| {
            for (x, out) in src
                .chunks_exact(S::LANES)
                .zip(dst.chunks_exact_mut(S::LANES))
            {
                s.store_f32s(f(s, s.load_f32s(x)), out);
            }
        },
    );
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
    measure(
        name,
        label,
        lhs,
        0.0,
        Some(&reference(name, lhs, rhs)),
        #[inline(always)]
        |src, dst| {
            for ((a, b), out) in src
                .chunks_exact(S::LANES)
                .zip(black_box(rhs).chunks_exact(S::LANES))
                .zip(dst.chunks_exact_mut(S::LANES))
            {
                s.store_f32s(f(s, s.load_f32s(a), s.load_f32s(b)), out);
            }
        },
    );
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
            Some(&trig(&self.x)),
            #[inline(always)]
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
        binary_wide(
            s,
            "atan2",
            &label,
            &self.y,
            &self.x,
            #[inline(always)]
            |s, y, x| verim::atan2_simd(s, y, x),
        );
        unary_wide(
            s,
            "exp",
            &label,
            &self.exponent,
            #[inline(always)]
            |s, x| verim::exp_simd(s, x),
        );
        unary_wide(
            s,
            "ln",
            &label,
            &self.base,
            #[inline(always)]
            |s, x| verim::ln_simd(s, x),
        );
        binary_wide(
            s,
            "powf",
            &label,
            &self.base,
            &self.exponent,
            #[inline(always)]
            |s, a, b| verim::powf_simd(s, a, b),
        );
    }
}

fn simba_batch(inputs: &Transcendentals) {
    use simba::simd::{SimdComplexField, SimdRealField, WideF32x4 as Wide};
    let label = if cfg!(feature = "simba-deterministic") {
        "simba wide + libm_force"
    } else {
        "simba wide"
    };
    measure(
        "sin_cos",
        label,
        &inputs.x,
        (0., 0.),
        Some(&trig(&inputs.x)),
        |src, dst| {
            for (x, out) in src
                .as_chunks::<4>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<4>().0)
            {
                let (sin, cos) = Wide::from(*x).simd_sin_cos();
                let sins: [f32; 4] = sin.into();
                let cosines: [f32; 4] = cos.into();
                for i in 0..4 {
                    out[i] = (sins[i], cosines[i]);
                }
            }
        },
    );
    fn run(name: &str, label: &str, x: &[f32], y: Option<&[f32]>, op: impl Fn(Wide, Wide) -> Wide) {
        measure(
            name,
            label,
            x,
            0.,
            Some(&reference(name, x, y.unwrap_or_default())),
            |src, dst| {
                let rhs = y.map(black_box);
                for (i, (a, out)) in src
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<4>().0)
                    .enumerate()
                {
                    let b = rhs.map_or([0.; 4], |r| r.as_chunks::<4>().0[i]);
                    *out = op(Wide::from(*a), Wide::from(b)).into();
                }
            },
        );
    }
    run("atan2", label, &inputs.y, Some(&inputs.x), |y, x| {
        y.simd_atan2(x)
    });
    run("exp", label, &inputs.exponent, None, |x, _| x.simd_exp());
    run("ln", label, &inputs.base, None, |x, _| x.simd_ln());
    run(
        "powf",
        label,
        &inputs.base,
        Some(&inputs.exponent),
        |x, y| x.simd_powf(y),
    );
}

feedback!(f64, |x: &f64| x.to_bits() as u32);
struct Positions([Vec<f64>; 3]);
impl verim::simd::Simd64Kernel for &Positions {
    type Output = ();
    #[inline(always)]
    fn call<S: verim::simd::Simd64>(self, s: S) {
        let label = if S::LEVEL == SimdLevel::Scalar4 {
            "verim Scalar2 (2 lanes)".to_owned()
        } else {
            format!("verim {:?} ({} lanes)", S::LEVEL, S::LANES)
        };
        let origin = s.splat(1e7);
        let half = s.splat(0.5);
        let inv_dir = [1., 2., -4.].map(|v| s.splat(v));
        for slab in [false, true] {
            let name = if slab {
                "f64 slab_aabb"
            } else {
                "f64 distance (dot + sqrt)"
            };
            measure(
                name,
                &label,
                &self.0[0],
                0.,
                None,
                #[inline(always)]
                |src, out| {
                    let axes = [src, black_box(&self.0[1]), black_box(&self.0[2])];
                    for (i, dst) in out.chunks_exact_mut(S::LANES).enumerate() {
                        // Keep the three loads inside the AVX2 target-feature boundary.
                        // Array::map can outline the whole load stage on this hot path.
                        let k = i * S::LANES;
                        let delta = [
                            s.sub(s.load(&axes[0][k..]).unwrap(), origin),
                            s.sub(s.load(&axes[1][k..]).unwrap(), origin),
                            s.sub(s.load(&axes[2][k..]).unwrap(), origin),
                        ];
                        let result = if slab {
                            let mut enter = s.splat(0.);
                            let mut exit = s.splat(f64::INFINITY);
                            for j in 0..3 {
                                let a = s.mul(s.sub(delta[j], half), inv_dir[j]);
                                let b = s.mul(s.add(delta[j], half), inv_dir[j]);
                                enter = s.max(enter, s.min(a, b));
                                exit = s.min(exit, s.max(a, b));
                            }
                            s.select(s.le(enter, exit), enter, s.splat(f64::INFINITY))
                        } else {
                            s.sqrt(verim::simd::dot3_f64(s, delta, delta))
                        };
                        s.store(result, dst).unwrap();
                    }
                },
            );
        }
    }
}
fn binary64(rng: &mut Rng) {
    let positions = Positions(core::array::from_fn(|_| {
        (0..ITEMS)
            .map(|_| 1e7 + f64::from(rng.signed()) * 2.)
            .collect()
    }));
    let wide = SimdLevel::resolve(SimdMode::Wide4);
    let auto = SimdLevel::detect();
    verim::simd::dispatch_simd64(SimdLevel::Scalar4, &positions);
    if wide != SimdLevel::Scalar4 {
        verim::simd::dispatch_simd64(wide, &positions);
    }
    if auto != wide {
        verim::simd::dispatch_simd64(auto, &positions);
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
    per_item(
        "sin_cos",
        label,
        &inputs.x,
        (0.0, 0.0),
        Some(&trig(&inputs.x)),
        |&x| verim::sin_cos(x),
    );
    binary("atan2", label, &inputs.y, &inputs.x, verim::atan2);
    per_item(
        "exp",
        label,
        &inputs.exponent,
        0.0,
        Some(&reference("exp", &inputs.exponent, &[])),
        |&x| verim::exp(x),
    );
    per_item(
        "ln",
        label,
        &inputs.base,
        0.0,
        Some(&reference("ln", &inputs.base, &[])),
        |&x| verim::ln(x),
    );
    binary("powf", label, &inputs.base, &inputs.exponent, verim::powf);

    if enabled("batch") {
        dispatch_simd(SimdLevel::Scalar4, &inputs);
        simba_batch(&inputs);
    }
    let wide4 = SimdLevel::resolve(SimdMode::Wide4);
    let auto = SimdLevel::resolve(SimdMode::Auto);
    if enabled("batch") && wide4 != SimdLevel::Scalar4 {
        dispatch_simd(wide4, &inputs);
    }
    if enabled("batch") && auto != SimdLevel::Scalar4 && auto != wide4 {
        dispatch_simd(auto, &inputs);
    }

    #[allow(
        clippy::disallowed_methods,
        reason = "the non-deterministic platform math is the comparison baseline"
    )]
    {
        let label = "std f32 (platform libm)";
        per_item(
            "sin_cos",
            label,
            &inputs.x,
            (0.0, 0.0),
            Some(&trig(&inputs.x)),
            |&x| x.sin_cos(),
        );
        binary("atan2", label, &inputs.y, &inputs.x, f32::atan2);
        per_item(
            "exp",
            label,
            &inputs.exponent,
            0.0,
            Some(&reference("exp", &inputs.exponent, &[])),
            |&x| x.exp(),
        );
        per_item(
            "ln",
            label,
            &inputs.base,
            0.0,
            Some(&reference("ln", &inputs.base, &[])),
            |&x| x.ln(),
        );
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
    per_item("Quat pack u32", "verim", &quats, 0, None, |&q| {
        pack_quat_smallest_three_u32(q)
    });
    per_item(
        "Quat unpack u32",
        "verim",
        &u32s,
        verim::Quat::IDENTITY,
        None,
        |&bits| unpack_quat_smallest_three_u32(bits),
    );
    per_item("Quat pack u64", "verim", &quats, 0, None, |&q| {
        pack_quat_smallest_three_u64(q)
    });
    per_item(
        "Quat unpack u64",
        "verim",
        &u64s,
        verim::Quat::IDENTITY,
        None,
        |&bits| unpack_quat_smallest_three_u64(bits),
    );
}

fn main() -> ExitCode {
    let mut opts = Options {
        mode: "all".into(),
        json: false,
        quick: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--json" => opts.json = true,
            "--quick" => opts.quick = true,
            "--mode" => opts.mode = args.next().unwrap_or_default(),
            _ => {
                eprintln!(
                    "verim-bench [--mode batch|dependency|cold-single|all] [--quick] [--json]"
                );
                return if arg == "--help" {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                };
            }
        }
    }
    if !matches!(
        opts.mode.as_str(),
        "all" | "batch" | "dependency" | "cold-single"
    ) {
        eprintln!("invalid mode");
        return ExitCode::FAILURE;
    }
    let json = opts.json;
    let _ = OPTIONS.set(opts);
    if json {
        println!("{{\"results\":[");
    } else {
        println!(
            "| Kernel | Implementation | Mode | Items | Median ns/op | Max ULP |\n|---|---|---|---:|---:|---:|"
        );
    }
    let mut rng = Rng(0xa913_70f5);
    graphics(&mut rng);
    transcendentals(&mut rng);
    compression(&mut rng);
    let scalar = verim::parity_digest(SimdMode::Scalar4);
    let auto = verim::parity_digest(SimdMode::Auto);
    if enabled("batch") {
        binary64(&mut rng);
    }
    let scalar64 = verim::parity_digest_f64(SimdMode::Scalar4);
    let auto64 = verim::parity_digest_f64(SimdMode::Auto);
    let equal = scalar == auto
        && scalar64 == auto64
        && scalar64 == verim::parity_digest_f64(SimdMode::Wide4);
    if json {
        println!("],\"parity\":{equal}}}");
    } else {
        println!(
            "\nVerim parity Scalar4={scalar:016x} Auto={auto:016x} Scalar2={scalar64:016x} Auto64={auto64:016x} equal={equal}"
        );
    }
    if equal {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
#[test]
fn ulp_ordering() {
    assert_eq!(ulp(0., -0.), 0);
    assert_eq!(ulp(-1., -1.0000001), 1);
    assert_eq!(ulp(f32::from_bits(1), -f32::from_bits(1)), 2);
    assert_eq!((1., 0.).error(&(1., f32::from_bits(3))), 3);
}
