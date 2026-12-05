// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Micro-benchmarks for GEMV, head GEMV, and dot-product kernels (4x, 8x, 16x).
//!
//! Isolates measurement of:
//! - `fused_add_gemv_avx2` (generic) vs fully-unrolled specialized prototypes
//!   (1×4, 4×4, 4×6, 8×4, 8×6, 8×8 Out × In)
//! - `gemv_4gate` (LSTM 4-gate fused GEMV across AVX2, AVX-512, and scalar)
//! - `gemv_no_bias_f32_avx2` batched head paths (`head_gemv_12x6_masked`,
//!   `head_gemv_12x8_clean`, `gemv_out{1,4,12}_in64_batch64`)
//! - `dot_product` interleaved & f32 kernels (4x, 8x, 16x)
//!
//! ## Running
//!
//! ```sh
//! cargo bench --bench gemv_bench
//! ```

use criterion::{Criterion, criterion_group, criterion_main};
use neural_amp_modeler_rs::math::common::half::f32_to_f16_bits;
use neural_amp_modeler_rs::math::common::scalar_ref;
use neural_amp_modeler_rs::math::common::scalar_ref::fused_add_gemv_fallback;
use neural_amp_modeler_rs::math::gemm::dot_4x;
use neural_amp_modeler_rs::math::gemm::dot_product_8x_f32_avx2;
use neural_amp_modeler_rs::math::gemm::dot_product_8x_f32_scalar;
#[cfg(nam_avx512)]
use neural_amp_modeler_rs::math::gemm::dot_product_16x_f32_avx512;
use neural_amp_modeler_rs::math::gemm::dot_product_16x_f32_scalar;
use neural_amp_modeler_rs::math::gemm::gemv::{fused_add_gemv_avx2, gemv_no_bias_f32_avx2};
use neural_amp_modeler_rs::math::gemm::gemv_4gate::gemv_4gate_avx2;
#[cfg(nam_avx512)]
use neural_amp_modeler_rs::math::gemm::gemv_4gate::{gemv_4gate_avx512, gemv_4gate_avx512vl};

#[path = "common.rs"]
mod common;
#[path = "gemv/kernels.rs"]
mod kernels;

// ── Synthetic test data ────────────────────────────────────────────────────────

struct GemvTestData {
    in_frame: Vec<f32>,
    weights: Vec<u16>,
    weights_f32: Vec<f32>,
    bias: Vec<f32>,
    out_frame: Vec<f32>,
}

/// Creates deterministic test data for a given (in_len, out_len) pair.
/// Weights are derived from a sinusoidal pattern to avoid degenerate values.
///
/// The f32→f16 quantization here uses intentional truncation (no rounding),
/// producing a weight bit-pattern that diverges from the library's
/// `f32_to_f16_bits` (which uses round-to-nearest-even). Do NOT replace this
/// with the library helper — doing so would change the measured weights and
/// invalidate the benchmark workload.
fn make_test_data(in_len: usize, out_len: usize) -> GemvTestData {
    let in_frame: Vec<f32> = (0..in_len).map(|i| (i as f32 * 0.17).sin()).collect();
    let bias: Vec<f32> = (0..out_len)
        .map(|i| (i as f32 * 0.31).cos() * 0.1)
        .collect();
    let weights: Vec<u16> = (0..in_len * out_len)
        .map(|i| {
            let v = (i as f32 * 0.13).sin() * 0.5;
            let u = v.to_bits();
            let sign = (u >> 16) & 0x8000;
            let exp = (u >> 23) & 0xFF;
            let frac = (u & 0x7F_FFFF) >> 13;
            if exp < 112 {
                0
            } else if exp > 142 {
                (sign | 0x7BFF) as u16
            } else {
                (sign | ((exp - 112) << 10) | (frac & 0x3FF)) as u16
            }
        })
        .collect();
    let weights_f32: Vec<f32> = (0..in_len * out_len)
        .map(|i| (i as f32 * 0.13).sin() * 0.5)
        .collect();
    let out_frame = vec![0.0; out_len];
    GemvTestData {
        in_frame,
        weights,
        weights_f32,
        bias,
        out_frame,
    }
}

// ── Benchmarks ─────────────────────────────────────────────────────────────────

macro_rules! bench_dim {
    ($c:expr, $name:literal, $in_len:expr, $out_len:expr, $specialized:path) => {{
        let mut group = $c.benchmark_group($name);
        let data = make_test_data($in_len, $out_len);

        group.bench_function("generic_avx2", |b| {
            b.iter(|| {
                let mut out = data.out_frame.clone();
                unsafe {
                    fused_add_gemv_avx2(
                        &data.in_frame,
                        &data.weights_f32,
                        &data.bias,
                        &mut out,
                        true,
                    );
                }
                out
            })
        });

        group.bench_function("specialized_avx2", |b| {
            b.iter(|| {
                let mut out = data.out_frame.clone();
                unsafe {
                    $specialized(&data.in_frame, &data.weights, &data.bias, &mut out, true);
                }
                out
            })
        });

        group.bench_function("scalar_fallback", |b| {
            b.iter(|| {
                let mut out = data.out_frame.clone();
                unsafe {
                    fused_add_gemv_fallback(
                        &data.in_frame,
                        &data.weights_f32,
                        &data.bias,
                        &mut out,
                        true,
                    );
                }
                out
            })
        });

        group.finish();
    }};
}

fn bench_gemv_1x4(c: &mut Criterion) {
    bench_dim!(c, "gemv_1x4", 1, 4, kernels::gemv_specialized_1x4);
}

fn bench_gemv_4x4(c: &mut Criterion) {
    bench_dim!(c, "gemv_4x4", 4, 4, kernels::gemv_specialized_4x4);
}

fn bench_gemv_4x6(c: &mut Criterion) {
    bench_dim!(c, "gemv_4x6", 4, 6, kernels::gemv_specialized_4x6);
}

fn bench_gemv_8x4(c: &mut Criterion) {
    bench_dim!(c, "gemv_8x4", 8, 4, kernels::gemv_specialized_8x4);
}

fn bench_gemv_8x6(c: &mut Criterion) {
    bench_dim!(c, "gemv_8x6", 8, 6, kernels::gemv_specialized_8x6);
}

fn bench_gemv_8x8(c: &mut Criterion) {
    bench_dim!(c, "gemv_8x8", 8, 8, kernels::gemv_specialized_8x8);
}

// ── 4-Gate Benchmarks ──────────────────────────────────────────────────────────

struct Gemv4GateTestData {
    in_frame: Vec<f32>,
    w0: Vec<f32>,
    w1: Vec<f32>,
    w2: Vec<f32>,
    w3: Vec<f32>,
    bias: Vec<f32>,
    out_frame: Vec<f32>,
}

fn make_4gate_test_data(in_len: usize, out_len: usize) -> Gemv4GateTestData {
    let in_frame: Vec<f32> = (0..in_len).map(|i| (i as f32 * 0.17).sin() * 0.8).collect();
    let bias: Vec<f32> = (0..4 * out_len)
        .map(|i| (i as f32 * 0.31).cos() * 0.1)
        .collect();
    let w0: Vec<f32> = (0..in_len * out_len)
        .map(|i| (i as f32 * 0.07).sin() * 0.5)
        .collect();
    let w1: Vec<f32> = (0..in_len * out_len)
        .map(|i| (i as f32 * 0.11).cos() * 0.5)
        .collect();
    let w2: Vec<f32> = (0..in_len * out_len)
        .map(|i| (i as f32 * 0.13).sin() * 0.5)
        .collect();
    let w3: Vec<f32> = (0..in_len * out_len)
        .map(|i| (i as f32 * 0.19).cos() * 0.5)
        .collect();
    let out_frame = vec![0.0; 4 * out_len];
    Gemv4GateTestData {
        in_frame,
        w0,
        w1,
        w2,
        w3,
        bias,
        out_frame,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Diagnostic scalar 4-gate GEMV benchmark reference function requiring explicit gate weight buffers"
)]
fn scalar_gemv_4gate_bench(
    in_frame: &[f32],
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
    bias: &[f32],
    out_frame: &mut [f32],
    do_bias: bool,
) {
    let out_len = out_frame.len() / 4;
    let in_len = in_frame.len();

    for out_c in 0..out_len {
        let mut sum0 = if do_bias { bias[out_c] } else { 0.0 };
        let mut sum1 = if do_bias { bias[out_len + out_c] } else { 0.0 };
        let mut sum2 = if do_bias {
            bias[2 * out_len + out_c]
        } else {
            0.0
        };
        let mut sum3 = if do_bias {
            bias[3 * out_len + out_c]
        } else {
            0.0
        };

        for in_c in 0..in_len {
            let s = in_frame[in_c];
            sum0 += s * w0[in_c * out_len + out_c];
            sum1 += s * w1[in_c * out_len + out_c];
            sum2 += s * w2[in_c * out_len + out_c];
            sum3 += s * w3[in_c * out_len + out_c];
        }

        out_frame[out_c] = sum0;
        out_frame[out_len + out_c] = sum1;
        out_frame[2 * out_len + out_c] = sum2;
        out_frame[3 * out_len + out_c] = sum3;
    }
}

macro_rules! bench_4gate_dim {
    ($c:expr, $name:literal, $in_len:expr, $out_len:expr) => {{
        let mut group = $c.benchmark_group($name);
        let data = make_4gate_test_data($in_len, $out_len);
        #[cfg(nam_avx512)]
        let has_avx512 =
            is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vl");

        group.bench_function("avx2", |b| {
            b.iter(|| {
                let mut out = data.out_frame.clone();
                unsafe {
                    gemv_4gate_avx2(
                        &data.in_frame,
                        &data.w0,
                        &data.w1,
                        &data.w2,
                        &data.w3,
                        &data.bias,
                        &mut out,
                        true,
                    );
                }
                out
            })
        });

        #[cfg(nam_avx512)]
        if has_avx512 {
            group.bench_function("avx512_zmm", |b| {
                b.iter(|| {
                    let mut out = data.out_frame.clone();
                    unsafe {
                        gemv_4gate_avx512(
                            &data.in_frame,
                            &data.w0,
                            &data.w1,
                            &data.w2,
                            &data.w3,
                            &data.bias,
                            &mut out,
                            true,
                        );
                    }
                    out
                })
            });

            group.bench_function("avx512_vl256", |b| {
                b.iter(|| {
                    let mut out = data.out_frame.clone();
                    unsafe {
                        gemv_4gate_avx512vl(
                            &data.in_frame,
                            &data.w0,
                            &data.w1,
                            &data.w2,
                            &data.w3,
                            &data.bias,
                            &mut out,
                            true,
                        );
                    }
                    out
                })
            });
        }

        group.bench_function("scalar_fallback", |b| {
            b.iter(|| {
                let mut out = data.out_frame.clone();
                scalar_gemv_4gate_bench(
                    &data.in_frame,
                    &data.w0,
                    &data.w1,
                    &data.w2,
                    &data.w3,
                    &data.bias,
                    &mut out,
                    true,
                );
                out
            })
        });

        group.finish();
    }};
}

fn bench_gemv_4gate_17x16(c: &mut Criterion) {
    bench_4gate_dim!(c, "gemv_4gate_17x16", 17, 16);
}

fn bench_gemv_4gate_33x32(c: &mut Criterion) {
    bench_4gate_dim!(c, "gemv_4gate_33x32", 33, 32);
}

fn bench_gemv_4gate_49x48(c: &mut Criterion) {
    bench_4gate_dim!(c, "gemv_4gate_49x48", 49, 48);
}

fn bench_gemv_4gate_65x64(c: &mut Criterion) {
    bench_4gate_dim!(c, "gemv_4gate_65x64", 65, 64);
}

// ── Head GEMV Benchmarks ───────────────────────────────────────────────────────

fn batch_data(in_len: usize, out_len: usize, num_frames: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let in_frames: Vec<f32> = (0..in_len * num_frames)
        .map(|i| (i as f32 * 0.17).sin())
        .collect();
    let weights: Vec<f32> = (0..in_len * out_len)
        .map(|i| (i as f32 * 0.13).sin() * 0.5)
        .collect();
    let out_frames = vec![0.0f32; out_len * num_frames];
    (in_frames, weights, out_frames)
}

fn bench_head_gemv_12x6(c: &mut Criterion) {
    let (in_frames, weights, mut out_frames) = common::make_f32_test_data(12, 6);
    c.bench_function("head_gemv_12x6_masked", |b| {
        b.iter(|| unsafe {
            gemv_no_bias_f32_avx2(&in_frames, &weights, &mut out_frames, 1);
        });
    });
}

fn bench_head_gemv_12x8(c: &mut Criterion) {
    let (in_frames, weights, mut out_frames) = common::make_f32_test_data(12, 8);
    c.bench_function("head_gemv_12x8_clean", |b| {
        b.iter(|| unsafe {
            gemv_no_bias_f32_avx2(&in_frames, &weights, &mut out_frames, 1);
        });
    });
}

fn bench_gemv_out1_in64_batch64(c: &mut Criterion) {
    let (in_frames, weights, mut out_frames) = batch_data(64, 1, 64);
    c.bench_function("gemv_out1_in64_batch64", |b| {
        b.iter(|| unsafe {
            gemv_no_bias_f32_avx2(&in_frames, &weights, &mut out_frames, 64);
        });
    });
}

fn bench_gemv_out4_in64_batch64(c: &mut Criterion) {
    let (in_frames, weights, mut out_frames) = batch_data(64, 4, 64);
    c.bench_function("gemv_out4_in64_batch64", |b| {
        b.iter(|| unsafe {
            gemv_no_bias_f32_avx2(&in_frames, &weights, &mut out_frames, 64);
        });
    });
}

fn bench_gemv_out12_in64_batch64(c: &mut Criterion) {
    let (in_frames, weights, mut out_frames) = batch_data(64, 12, 64);
    c.bench_function("gemv_out12_in64_batch64", |b| {
        b.iter(|| unsafe {
            gemv_no_bias_f32_avx2(&in_frames, &weights, &mut out_frames, 64);
        });
    });
}

// ── Dot-Product Kernel Benchmarks ──────────────────────────────────────────────

fn generate_dot_f16_data(len: usize) -> (Vec<[u16; 4]>, Vec<f32>, Vec<f32>) {
    let weights: Vec<[u16; 4]> = (0..len)
        .map(|i| {
            let v = (i as f32 * 0.1).sin() * 0.5 + 0.5;
            let bits = f32_to_f16_bits(v);
            [bits; 4]
        })
        .collect();
    let state_f0: Vec<f32> = (0..len).map(|i| (i as f32 * 0.07).sin()).collect();
    let state_f1: Vec<f32> = (0..len).map(|i| (i as f32 * 0.07 + 1.0).sin()).collect();
    (weights, state_f0, state_f1)
}

fn generate_dot_f32_data<const N: usize>(len: usize) -> (Vec<[f32; N]>, Vec<f32>) {
    let weights: Vec<[f32; N]> = (0..len)
        .map(|i| {
            let v = (i as f32 * 0.1).sin() * 0.5 + 0.5;
            [v; N]
        })
        .collect();
    let state: Vec<f32> = (0..len).map(|i| (i as f32 * 0.07).sin()).collect();
    (weights, state)
}

fn bench_dot_4x_interleaved(c: &mut Criterion) {
    let sizes = [16, 64, 256, 1024, 4096];
    let mut group = c.benchmark_group("dot_4x_interleaved_avx512");

    for &size in &sizes {
        let (weights, state, _) = generate_dot_f16_data(size);

        group.bench_function(format!("fallback_{}", size), |b| {
            b.iter(|| unsafe { scalar_ref::dot_product_4x_interleaved_fallback(&weights, &state) })
        });

        group.bench_function(format!("avx2_{}", size), |b| {
            b.iter(|| unsafe { dot_4x::dot_product_4x_interleaved_avx2(&weights, &state) })
        });

        #[cfg(nam_avx512)]
        if std::is_x86_feature_detected!("avx512f") {
            group.bench_function(format!("avx512_{}", size), |b| {
                b.iter(|| unsafe { dot_4x::dot_product_4x_interleaved_avx512(&weights, &state) })
            });
        }
    }
    group.finish();
}

fn bench_dot_4x_interleaved_dual_frame(c: &mut Criterion) {
    let sizes = [16, 64, 256, 1024, 4096];
    let mut group = c.benchmark_group("dot_4x_dual_frame_avx512");

    for &size in &sizes {
        let (weights, state_f0, state_f1) = generate_dot_f16_data(size);

        group.bench_function(format!("fallback_{}", size), |b| {
            b.iter(|| unsafe {
                scalar_ref::dot_product_4x_interleaved_dual_frame_fallback(
                    &weights, &state_f0, &state_f1,
                )
            })
        });

        group.bench_function(format!("avx2_{}", size), |b| {
            b.iter(|| unsafe {
                dot_4x::dot_product_4x_interleaved_dual_frame_avx2(&weights, &state_f0, &state_f1)
            })
        });

        #[cfg(nam_avx512)]
        if std::is_x86_feature_detected!("avx512f") {
            group.bench_function(format!("avx512_{}", size), |b| {
                b.iter(|| unsafe {
                    dot_4x::dot_product_4x_interleaved_dual_frame_avx512(
                        &weights, &state_f0, &state_f1,
                    )
                })
            });
        }
    }
    group.finish();
}

fn bench_dot_8x_f32_avx2(c: &mut Criterion) {
    let sizes = [16, 64, 256, 1024, 4096];
    let mut group = c.benchmark_group("dot_8x_f32");

    for &size in &sizes {
        let (weights, state) = generate_dot_f32_data::<8>(size);

        group.bench_function(format!("scalar_{}", size), |b| {
            b.iter(|| unsafe { dot_product_8x_f32_scalar(&weights, &state) })
        });

        group.bench_function(format!("avx2_{}", size), |b| {
            b.iter(|| unsafe { dot_product_8x_f32_avx2(&weights, &state) })
        });
    }
    group.finish();
}

fn bench_dot_16x_f32_avx512(c: &mut Criterion) {
    let sizes = [16, 64, 256, 1024, 4096];
    let mut group = c.benchmark_group("dot_16x_f32");

    for &size in &sizes {
        let (weights, state) = generate_dot_f32_data::<16>(size);

        group.bench_function(format!("scalar_{}", size), |b| {
            b.iter(|| unsafe { dot_product_16x_f32_scalar(&weights, &state) })
        });

        #[cfg(nam_avx512)]
        if std::is_x86_feature_detected!("avx512f") {
            group.bench_function(format!("avx512_{}", size), |b| {
                b.iter(|| unsafe { dot_product_16x_f32_avx512(&weights, &state) })
            });
        }
    }
    group.finish();
}

fn bench_dot_4x_f32_avx2(c: &mut Criterion) {
    let sizes = [4, 8, 16, 64, 256, 1024, 4096];
    let mut group = c.benchmark_group("dot_4x_f32");

    for &size in &sizes {
        let (weights, state) = generate_dot_f32_data::<4>(size);

        group.bench_function(format!("scalar_{}", size), |b| {
            b.iter(|| unsafe { dot_4x::dot_product_4x_f32_scalar(&weights, &state) })
        });

        group.bench_function(format!("avx2_{}", size), |b| {
            b.iter(|| unsafe { dot_4x::dot_product_4x_f32_avx2(&weights, &state) })
        });
    }
    group.finish();
}

criterion_group!(
    gemv_benches,
    bench_gemv_1x4,
    bench_gemv_4x4,
    bench_gemv_4x6,
    bench_gemv_8x4,
    bench_gemv_8x6,
    bench_gemv_8x8,
    bench_gemv_4gate_17x16,
    bench_gemv_4gate_33x32,
    bench_gemv_4gate_49x48,
    bench_gemv_4gate_65x64,
    bench_head_gemv_12x6,
    bench_head_gemv_12x8,
    bench_gemv_out1_in64_batch64,
    bench_gemv_out4_in64_batch64,
    bench_gemv_out12_in64_batch64,
    bench_dot_4x_interleaved,
    bench_dot_4x_interleaved_dual_frame,
    bench_dot_4x_f32_avx2,
    bench_dot_8x_f32_avx2,
    bench_dot_16x_f32_avx512,
);
criterion_main!(gemv_benches);
