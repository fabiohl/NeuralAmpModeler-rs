// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//  RT deadline gate — asserts that all SKUs meet the 1.33 ms processing
//  deadline for a 64-sample block at 48 kHz.
//
//  Integrates `rt_preflight` environmental verification (CPU affinity +
//  performance governor). When the environment is uncontrolled, telemetry
//  is still collected but tail/max values are classified as
//  `INCONCLUSIVE_ENVIRONMENT`. When preflight passes, any block exceeding
//  the deadline causes a hard test failure.
//
//  Telemetry per SKU: P50, P90, P99, P99.9, exact max, and exact count
//  of blocks above the 1.330 µs deadline.
//
//  ## Running
//
//  ```sh
//  cargo test --release --test rt_deadline -- --nocapture
//  taskset -c 0 cargo test --release --test rt_deadline -- --nocapture
//  ```
//
//  ## Constants (single source: `super::budget`)
//
//  - `RT_DEADLINE_US`: 1330 (1.33 ms @ 48 kHz, 64-sample block)
//  - `WARMUP_BLOCKS`: 256 (stabilize CPU caches and branch predictor)
//  - `MEASURE_BLOCKS`: 2048 (sufficient for stable p99)
//  - `BLOCK_SIZE`: 64

pub(crate) use super::budget::{BLOCK_SIZE, RT_DEADLINE_US};
use super::common;
use common::rt_helpers::{self, RtPreflightStatus};
use common::*;

use std::fs;
use std::sync::OnceLock;

use neural_amp_modeler_rs::dsp::telemetry::{ExactLatencyReservoir, LatencyHistogram};
use neural_amp_modeler_rs::loader::dispatcher::build_model;
use neural_amp_modeler_rs::loader::nam_json::parse_nam_json;
use neural_amp_modeler_rs::models::NamModel;

/// Number of warmup blocks before measurement (stabilize CPU state).
const WARMUP_BLOCKS: usize = 256;

/// Number of measured blocks for stable p50/p99 statistics.
const MEASURE_BLOCKS: usize = 2048;

/// Preflight runs once per process; subsequent calls re-pin the calling test
/// thread (each `#[test]` runs on a fresh `libtest` thread) and return the
/// cached environment verdict.
fn preflight_ok() -> bool {
    static PREFLIGHT: OnceLock<bool> = OnceLock::new();
    let pinned_this_thread = rt_helpers::pin_current_thread_to_bench_core();
    let env_ok = *PREFLIGHT.get_or_init(|| {
        let result = rt_helpers::rt_preflight();
        rt_helpers::print_preflight(&result);
        result.status == RtPreflightStatus::Pass
    });
    env_ok && pinned_this_thread
}

#[derive(Debug, Default)]
struct DeadlineStats {
    p50_us: u64,
    p90_us: u64,
    p99_us: u64,
    p999_us: u64,
    exact_p99_us: u64,
    exact_max_us: u64,
    violations: u64,
    total_blocks: usize,
}

/// Loads a model from `tests/fixtures/models/<filename>`, returning `None`
/// if the file does not exist (skip gracefully with a typed marker).
fn load_model(filename: &str) -> Option<neural_amp_modeler_rs::models::StaticModel> {
    let path = model_path(filename);
    if !path.exists() {
        neural_amp_modeler_rs::testing::report_skip(
            "rt_deadline::load_model",
            &format!("model_not_found:{filename}"),
        );
        return None;
    }
    let json_data =
        fs::read_to_string(&path).unwrap_or_else(|e| panic!("Failed to read {filename}: {e}"));
    let model_data =
        parse_nam_json(&json_data).unwrap_or_else(|e| panic!("Failed to parse {filename}: {e}"));
    let mut model = build_model(&model_data)
        .unwrap_or_else(|e| panic!("Dispatcher failed for {filename}: {e}"));
    model.prewarm(2048);
    Some(*model)
}

/// Measures full tail-latency distribution and deadline violations for a model.
fn measure_rt_deadline(
    label: &str,
    model: &mut neural_amp_modeler_rs::models::StaticModel,
) -> DeadlineStats {
    let input = generate_sine_440hz(BLOCK_SIZE);
    let out_ch = match model {
        neural_amp_modeler_rs::models::StaticModel::ConvNet(c) => c.out_channels(),
        _ => 1,
    };
    let output_size = out_ch * BLOCK_SIZE;
    let mut output = vec![0.0f32; output_size];
    let hist = LatencyHistogram::new();
    let reservoir = ExactLatencyReservoir::<MEASURE_BLOCKS>::new();
    let mut violations: u64 = 0;

    // `black_box` around the process call and the output
    // consumption certifies the loop really exercises the buffers and
    // coefficients — the compiler can never elide the measurement. The
    // `Linear` SKU legitimately reports ~0 µs (the `linear_test.nam` fixture
    // is a receptive-field-4 tap: 64 samples × 4 FMAs ≈ tens of ns, below the
    // 1 µs histogram resolution) — a genuine sub-microsecond reading, not a
    // bypass.
    for _ in 0..WARMUP_BLOCKS {
        model.process(&input, &mut output);
        std::hint::black_box(&output);
    }

    for _ in 0..MEASURE_BLOCKS {
        let start = std::time::Instant::now();
        model.process(&input, &mut output);
        let elapsed_ns = start.elapsed().as_nanos() as u64;
        hist.record(elapsed_ns);
        reservoir.record(elapsed_ns);

        if elapsed_ns > RT_DEADLINE_US * 1000 {
            violations += 1;
        }

        // Consumed AFTER the timed region (still in the loop): the black_box
        // still prevents elision of the process call, but the histogram
        // measures only the process — never the barrier itself.
        std::hint::black_box(&output);
    }
    std::hint::black_box(&output);

    assert!(
        output.iter().all(|s| s.is_finite()),
        "[{label}] Non-finite output sample detected"
    );

    DeadlineStats {
        p50_us: hist.get_percentile(0.50) / 1000,
        p90_us: hist.get_percentile(0.90) / 1000,
        p99_us: hist.get_percentile(0.99) / 1000,
        p999_us: hist.get_percentile(0.999) / 1000,
        exact_p99_us: reservoir.percentile_exact(0.99) / 1000,
        exact_max_us: hist.get_exact_max() / 1000,
        violations,
        total_blocks: MEASURE_BLOCKS,
    }
}

/// Emits full telemetry receipt and asserts deadline compliance when the
/// environment is controlled. Release builds assert (hard failure on
/// violation); debug builds never assert and therefore emit an
/// `INCONCLUSIVE` receipt — a deadline receipt never claims `deadline_ok`
/// without having effectively asserted it. Limit convention: a block is a
/// violation when its elapsed time is strictly greater than the deadline
/// (nanoseconds), while the exact P99 (microseconds, truncated) must be strictly
/// below it. The `deadline_ok` marker is printed only after both assertions pass.
fn emit_and_assert(label: &str, stats: &DeadlineStats) {
    let pflight_ok = preflight_ok();

    println!(
        "[{label}] P50≈{}μs  P90≈{}μs  P99≈{}μs  P99.9≈{}μs  \
         exact_p99={}μs  exact_max={}μs  violations={}/{}  deadline={}μs",
        stats.p50_us,
        stats.p90_us,
        stats.p99_us,
        stats.p999_us,
        stats.exact_p99_us,
        stats.exact_max_us,
        stats.violations,
        stats.total_blocks,
        RT_DEADLINE_US,
    );

    if pflight_ok {
        if cfg!(debug_assertions) {
            // Deadline assertions below are compiled out in debug builds, so
            // the measured values are uncertified telemetry — never `deadline_ok`.
            println!(
                "[{label}] [RECEIPT] status=INCONCLUSIVE \
                 reason=\"debug_build_assertions_disabled\" violations={}/{} max={}μs",
                stats.violations, stats.total_blocks, stats.exact_max_us,
            );
            let strict = std::env::var("NAM_RT_STRICT").is_ok_and(|v| {
                let v = v.trim();
                v == "1" || v.eq_ignore_ascii_case("true")
            });
            if strict {
                panic!(
                    "[STRICT] [{label}] RT deadline assertions disabled in debug build under NAM_RT_STRICT=1 — \
                     run with --release"
                );
            }
        } else {
            assert!(
                stats.violations == 0,
                "[{label}] {}/{} blocks exceeded RT deadline {RT_DEADLINE_US}μs — \
                 hard failure in controlled environment",
                stats.violations,
                stats.total_blocks,
            );
            assert!(
                stats.exact_p99_us < RT_DEADLINE_US,
                "[{label}] exact P99={}μs (bucket P99≈{}μs) exceeds RT deadline {RT_DEADLINE_US}μs — regression detected",
                stats.exact_p99_us,
                stats.p99_us,
            );
            println!(
                "[{label}] RECEIPT: deadline_ok violations={}/{} max={}μs",
                stats.violations, stats.total_blocks, stats.exact_max_us,
            );
        }
    } else {
        println!(
            "[{label}] INCONCLUSIVE_ENVIRONMENT — tail/max values not certified \
             (environment preconditions not met)"
        );
        let strict = std::env::var("NAM_RT_STRICT").is_ok_and(|v| {
            let v = v.trim();
            v == "1" || v.eq_ignore_ascii_case("true")
        });
        if strict {
            panic!(
                "[STRICT] [{label}] RT preflight failed in strict mode (NAM_RT_STRICT=1) — \
                 uncontrolled environment is a failure under utils/tests-long.sh --strict"
            );
        }
    }
}

/// Convenience: loads a model, measures deadline telemetry, emits receipt and asserts.
/// Every scenario ends with a canonical terminal line (`[RECEIPT]`/`[STATUS]`/the
/// `INCONCLUSIVE_ENVIRONMENT` marker) — no scenario can truncate without a trace.
fn run_deadline_test(filename: &str, label: &str) {
    match load_model(filename) {
        Some(mut model) => {
            let stats = measure_rt_deadline(label, &mut model);
            emit_and_assert(label, &stats);
        }
        None => {
            println!("[{label}] [RECEIPT] status=SKIP_CAPABILITY reason=model_not_found");
        }
    }
}

// ── WaveNet SKUs ──

#[test]
#[ignore = "long: RT deadline / restrições de tempo real"]
fn test_rt_deadline_wavenet_standard() {
    run_deadline_test("BossWN-standard.nam", "WaveNet-Standard");
}

#[test]
#[ignore = "long: RT deadline / restrições de tempo real"]
fn test_rt_deadline_wavenet_feather() {
    run_deadline_test("BossWN-feather.nam", "WaveNet-Feather");
}

#[test]
#[ignore = "long: RT deadline / restrições de tempo real"]
fn test_rt_deadline_wavenet_lite() {
    run_deadline_test("BossWN-lite.nam", "WaveNet-Lite");
}

#[test]
#[ignore = "long: RT deadline / restrições de tempo real"]
fn test_rt_deadline_wavenet_nano() {
    run_deadline_test("BossWN-nano.nam", "WaveNet-Nano");
}

// ── A2 SKUs ──

#[test]
#[ignore = "long: RT deadline / restrições de tempo real"]
fn test_rt_deadline_a2_full() {
    run_deadline_test("wavenet_a2_full.nam", "A2-Full");
}

#[test]
#[ignore = "long: RT deadline / restrições de tempo real"]
fn test_rt_deadline_a2_lite() {
    run_deadline_test("wavenet_a2_lite.nam", "A2-Lite");
}

// ── LSTM SKUs ──

#[test]
#[ignore = "long: RT deadline / restrições de tempo real"]
fn test_rt_deadline_lstm_1x16() {
    run_deadline_test("BossLSTM-1x16.nam", "LSTM-1x16");
}

#[test]
#[ignore = "long: RT deadline / restrições de tempo real"]
fn test_rt_deadline_lstm_2x8() {
    run_deadline_test("BossLSTM-2x8.nam", "LSTM-2x8");
}

// ── Linear / ConvNet ──

#[test]
fn test_rt_deadline_linear() {
    run_deadline_test("linear_test.nam", "Linear");
}

#[test]
#[ignore = "long: RT deadline / restrições de tempo real"]
fn test_rt_deadline_convnet() {
    run_deadline_test("convnet_test.nam", "ConvNet");
}

// ── Container / Adaptive States ──

#[test]
#[ignore = "long: RT deadline / restrições de tempo real"]
fn test_rt_deadline_adaptive_states() {
    let path = model_path("wavenet_a2_container.nam");
    if !path.exists() {
        neural_amp_modeler_rs::testing::report_skip(
            "test_rt_deadline_adaptive_states",
            "model_not_found:wavenet_a2_container.nam",
        );
        return;
    }

    let json_data = fs::read_to_string(&path).expect("Failed to read container model");
    let model_data = parse_nam_json(&json_data).expect("Failed to parse container model");
    let mut model = build_model(&model_data).expect("Dispatcher failed for container model");
    model.prewarm(2048);

    let input = generate_sine_440hz(BLOCK_SIZE);
    let mut output = vec![0.0f32; BLOCK_SIZE];

    model.set_slimmable_size(1.0, None);
    for _ in 0..64 {
        model.process(&input, &mut output);
    }
    let stats = measure_rt_deadline("Container-Full", &mut model);
    emit_and_assert("Container-Full", &stats);

    model.set_slimmable_size(0.25, None);
    for _ in 0..64 {
        model.process(&input, &mut output);
    }
    let stats = measure_rt_deadline("Container-Reduced", &mut model);
    emit_and_assert("Container-Reduced", &stats);

    model.set_slimmable_size(0.0, None);
    for _ in 0..64 {
        model.process(&input, &mut output);
    }
    let stats = measure_rt_deadline("Container-Minimal", &mut model);
    emit_and_assert("Container-Minimal", &stats);
}

// ── WaveNet Dynamic (free-geometry fallback path) ──

#[test]
#[ignore = "long: RT deadline / restrições de tempo real"]
fn test_rt_deadline_wavenet_dynamic() {
    run_deadline_test("wavenet_dyn_free.nam", "WaveNet-Dynamic");
}

// ── LSTM Dynamic ──

#[test]
fn test_rt_deadline_lstm_dynamic() {
    run_deadline_test("lstm_dyn_test.nam", "LSTM-Dynamic");
}

// ── A2 Dynamic ──

#[test]
#[ignore = "long: RT deadline / restrições de tempo real"]
fn test_rt_deadline_a2_dynamic() {
    run_deadline_test("a2_dynamic_gated_ch8.nam", "A2-Dynamic-Gated");
}

#[test]
#[ignore = "long: RT deadline / restrições de tempo real"]
fn test_rt_deadline_a2_max() {
    run_deadline_test("wavenet_a2_max.nam", "A2-Max");
}

#[test]
fn test_latency_histogram_synthetic_percentiles_accuracy() {
    let hist = LatencyHistogram::new();
    let reservoir = ExactLatencyReservoir::<1024>::new();

    // Populate with 1000 synthetic samples covering realistic DSP durations
    // across multiple octaves and log-linear sub-bins (1234 ns to 1.234 ms).
    for i in 1..=1000 {
        let sample_ns = (i * 1234) as u64;
        hist.record(sample_ns);
        reservoir.record(sample_ns);
    }

    for &p in &[0.10f32, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99] {
        let bucket_ns = hist.get_percentile(p);
        let exact_ns = reservoir.percentile_exact(p as f64);
        assert!(
            bucket_ns >= exact_ns,
            "bucket upper edge {bucket_ns} must bound exact sample {exact_ns} for p={p}"
        );
        // Bounded <= 12.5% relative error (+ 1 ns margin)
        let max_upper = (exact_ns as f64 * 1.125 + 1.0).ceil() as u64;
        assert!(
            bucket_ns <= max_upper,
            "bucket {bucket_ns} exceeds exact {exact_ns} * 1.125 + 1 ({max_upper}) for p={p}"
        );
    }
}
