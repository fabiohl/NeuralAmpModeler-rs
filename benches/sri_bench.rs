// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Isolated performance suite for the polyphase (`SriModelBank`) oversampling
//! path at `4x`.
//!
//! ## Why a separate binary
//!
//! The canonical regression gate (`benches/regression_gate.rs`) owns a frozen
//! set of Criterion ids (`RT_BENCH_TABLE`) and its contract baselines
//! (`docs/quality-contract_x86_zen3_laptop.json`). Adding an id there would
//! change the expected-id set of the `regression_gate` suite and invalidate the
//! frozen contract, so the SRI measurement lives in its own binary and its own
//! id namespace (`RT_SRI_*`).
//!
//! The ids are intentionally **not** part of `RT_BENCH_TABLE`: the gate's
//! coverage check (`expected_bench_ids_for_suite`) only knows the canonical
//! regression-gate ids, and this suite is driven explicitly by the operator.
//!
//! ## What is measured
//!
//! * `RT_SRI_4x_Bank_Process` — the full `SriModelBank::process` path
//!   (`upsample → deinterleave → 4 × phase process → reinterleave →
//!   downsample`) at the standard 64-sample native block.
//! * `RT_SRI_4x_Kernels_Deinterleave` / `RT_SRI_4x_Kernels_Reinterleave` — the
//!   `x4` phase-plane transposition kernels in isolation, which is where the
//!   SIMD work of the Sprint 5 optimization lands.
//!
//! ## Running
//!
//! ```sh
//! # Machine-local (shared) core
//! cargo bench --bench sri_bench
//!
//! # Isolated core reserved for the operator (see NAM_BENCH_CORE)
//! NAM_BENCH_CORE=8 cargo bench --bench sri_bench
//! ```
//!
//! The measurement must be taken on an idle, isolated CPU core: the polyphase
//! bank keeps four model instances resident, so cache and frequency-scaling
//! noise dominates any difference smaller than a few percent.

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use neural_amp_modeler_rs::dsp::oversample::{
    OversampleFactor, SriModelBank, deinterleave_x4, reinterleave_x4,
};
use neural_amp_modeler_rs::loader::dispatcher::build_model;
use neural_amp_modeler_rs::loader::nam_json::parse_nam_json;
use neural_amp_modeler_rs::models::NamModel;
use std::hint::black_box;
use std::path::PathBuf;

/// Standard native-rate audio block (48 kHz, ~1.333 ms) used by every RT bench.
const BLOCK: usize = 64;

/// Phase planes of the `x4` kernel bench: one native block becomes four
/// oversampled planes of `4 * BLOCK` samples each.
const KERNEL_PLANE_LEN: usize = 4 * BLOCK;

/// Fixture used for the bank bench: the WaveNet Standard A1 model, the family
/// the adaptive layer-skip crossfade requires (`supports_layer_skip`).
const BANK_FIXTURE: &str = "BossWN-standard.nam";

/// Resolves the fixture root the same way the other benches do.
fn fixture_path(filename: &str) -> PathBuf {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Ok(dir) = std::env::var("NAM_MODELS_DIR") {
        let p = PathBuf::from(dir).join(filename);
        if p.exists() {
            return p;
        }
    }
    if let Ok(dir) = std::env::var("NAM_FIXTURES_DIR") {
        let root = PathBuf::from(dir);
        for sub in ["models", "models-nondist"] {
            let p = root.join(sub).join(filename);
            if p.exists() {
                return p;
            }
        }
    }
    let p = base.join("tests/fixtures/models").join(filename);
    if p.exists() {
        return p;
    }
    base.join("tests/fixtures/models-nondist").join(filename)
}

/// Builds one pre-warmed native model instance of the bank fixture.
fn build_phase_model() -> neural_amp_modeler_rs::models::StaticModel {
    let path = fixture_path(BANK_FIXTURE);
    let json = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "required bench fixture '{BANK_FIXTURE}' not readable at {}: {e}",
            path.display()
        )
    });
    let data = parse_nam_json(&json)
        .unwrap_or_else(|e| panic!("bench fixture '{BANK_FIXTURE}' must parse: {e:?}"));
    let mut model = build_model(&data)
        .unwrap_or_else(|e| panic!("bench fixture '{BANK_FIXTURE}' must build: {e:?}"));
    model.prewarm(2048);
    *model
}

/// Builds a `4x` polyphase bank over the fixture model.
fn synthetic_bank_4x() -> SriModelBank {
    let models: Vec<_> = (0..4).map(|_| build_phase_model()).collect();
    SriModelBank::from_models(OversampleFactor::X4, BLOCK, models)
        .expect("4x SriModelBank must assemble")
}

/// Full `4x` polyphase bank processing of one native block.
fn bench_sri_4x_bank_process(c: &mut Criterion) {
    let mut bank = synthetic_bank_4x();
    let input: Vec<f32> = (0..BLOCK).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
    let mut output = vec![0.0f32; BLOCK];

    let mut group = c.benchmark_group("SRI_4x");
    group.throughput(Throughput::Elements(BLOCK as u64));
    group.bench_function("RT_SRI_4x_Bank_Process", |b| {
        b.iter(|| {
            let written = bank.process(black_box(&input), black_box(&mut output), None);
            black_box(written);
        });
    });
    group.finish();
}

/// The `x4` deinterleave kernel in isolation: interleaved oversampled stream
/// → four phase planes.
fn bench_sri_4x_kernels_deinterleave(c: &mut Criterion) {
    let interleaved: Vec<f32> = (0..4 * KERNEL_PLANE_LEN)
        .map(|i| (i as f32 * 0.017).sin())
        .collect();
    let mut p0 = vec![0.0f32; KERNEL_PLANE_LEN];
    let mut p1 = vec![0.0f32; KERNEL_PLANE_LEN];
    let mut p2 = vec![0.0f32; KERNEL_PLANE_LEN];
    let mut p3 = vec![0.0f32; KERNEL_PLANE_LEN];

    let mut group = c.benchmark_group("SRI_4x_Kernels");
    group.throughput(Throughput::Elements((4 * KERNEL_PLANE_LEN) as u64));
    group.bench_function("RT_SRI_4x_Kernels_Deinterleave", |b| {
        b.iter(|| {
            deinterleave_x4(
                black_box(&interleaved),
                black_box(&mut p0),
                black_box(&mut p1),
                black_box(&mut p2),
                black_box(&mut p3),
            );
        });
    });
    group.finish();
}

/// The `x4` reinterleave kernel in isolation: four phase planes → interleaved
/// oversampled stream.
fn bench_sri_4x_kernels_reinterleave(c: &mut Criterion) {
    let plane: Vec<f32> = (0..KERNEL_PLANE_LEN)
        .map(|i| (i as f32 * 0.017).sin())
        .collect();
    let mut interleaved = vec![0.0f32; 4 * KERNEL_PLANE_LEN];

    let mut group = c.benchmark_group("SRI_4x_Kernels");
    group.throughput(Throughput::Elements((4 * KERNEL_PLANE_LEN) as u64));
    group.bench_function("RT_SRI_4x_Kernels_Reinterleave", |b| {
        b.iter(|| {
            reinterleave_x4(
                black_box(&plane),
                black_box(&plane),
                black_box(&plane),
                black_box(&plane),
                black_box(&mut interleaved),
            );
        });
    });
    group.finish();
}

criterion_group! {
    name = sri_benches;
    config = Criterion::default()
        .sample_size(100)
        .measurement_time(std::time::Duration::from_secs(5))
        .warm_up_time(std::time::Duration::from_secs(1))
        .noise_threshold(0.05);
    targets = bench_sri_4x_bank_process,
    bench_sri_4x_kernels_deinterleave,
    bench_sri_4x_kernels_reinterleave
}

criterion_main!(sri_benches);
