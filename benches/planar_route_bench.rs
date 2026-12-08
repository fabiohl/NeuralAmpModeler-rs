// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Performance benchmarks for the host-agnostic planar multichannel route.
//!
//! Covers the coupled geometries introduced by the `PlanarRoute` candidate
//! (`T4.1`): `1→2`, `2→2`, `4→4`, and the `MAX_PLANAR_CHANNELS` ceiling
//! `16→16`, with the oversampling multiplier disabled and `1→2` at `2×`/`4×`.
//! Latencies are reported **per 64-sample host block** so every row is directly
//! comparable to the 1.333 ms real-time deadline at 48 kHz.
//!
//! ## Running
//!
//! ```sh
//! taskset -c <isolated-cpu> cargo bench --bench planar_route_bench
//! ```
//!
//! Per the benchmark discipline, this suite is never a substitute for the
//! contract-driven `regression_gate`; it supplies the per-block/per-channel
//! evidence for the new route that the canonical 26-target roster does not
//! exercise.

#[path = "common.rs"]
mod common;

use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use neural_amp_modeler_rs::common::spsc::RtStatusFlags;
use neural_amp_modeler_rs::dsp::oversample::OversampleFactor;
use neural_amp_modeler_rs::dsp::pipeline::{MAX_PLANAR_CHANNELS, PlanarGeometry, PlanarRoute};
use neural_amp_modeler_rs::loader::nam_json::{LinearImplementation, LinearTopology};
use neural_amp_modeler_rs::models::linear::LinearModel;
use neural_amp_modeler_rs::models::sequential::SequentialModel;
use neural_amp_modeler_rs::models::{NamModel, StaticModel};

/// Host block size: 64 samples at 48 kHz (1.333 ms deadline).
const BLOCK: usize = 64;

/// Builds a bias-free direct Linear stage with one FIR kernel per channel pair.
fn linear_stage(in_ch: usize, out_ch: usize, kernel: &[f32]) -> StaticModel {
    let rf = kernel.len();
    let fan = in_ch.max(out_ch);
    let mut weights = Vec::with_capacity(fan * rf);
    for _ in 0..fan {
        weights.extend_from_slice(kernel);
    }
    let topo = LinearTopology {
        in_channels: in_ch,
        out_channels: out_ch,
        receptive_field: rf,
        has_bias: false,
        implementation: LinearImplementation::Direct,
    };
    StaticModel::Linear(Box::new(
        LinearModel::new_with_topology(topo, weights, Vec::new()).expect("linear stage"),
    ))
}

/// Wraps a single Linear stage in a `SequentialModel` to mirror the composite
/// chains that real multichannel cabinets use.
fn chain(in_ch: usize, out_ch: usize) -> StaticModel {
    let stage = linear_stage(in_ch, out_ch, &[0.5, -0.25]);
    StaticModel::Sequential(Box::new(
        SequentialModel::new(vec![stage], vec![None], Some(48_000.0)).expect("chain"),
    ))
}

fn make_route(geometry: (usize, usize), os_factor: OversampleFactor) -> PlanarRoute {
    PlanarRoute::new(
        PlanarGeometry::new(geometry.0, geometry.1).expect("geometry"),
        BLOCK,
        os_factor,
    )
    .expect("PlanarRoute::new")
}

/// Times `process_planar` for a coupled geometry with a synthetic sequential
/// chain, reporting per-block and per-channel throughput.
fn bench_geometry(
    c: &mut Criterion,
    id: &str,
    (in_ch, out_ch): (usize, usize),
    os_factor: OversampleFactor,
) {
    let mut group = c.benchmark_group("PLANAR_Route");
    let frames = BLOCK * os_factor.multiplier();
    group.throughput(Throughput::Elements((frames * out_ch) as u64));

    let mut model = chain(in_ch, out_ch);
    let mut route = make_route((in_ch, out_ch), os_factor);
    route.prepare_model(&mut model).expect("prepare_model");
    model
        .reset(48_000, frames)
        .expect("reset sized for oversampling");

    let inputs: Vec<Vec<f32>> = (0..in_ch)
        .map(|ch| {
            (0..BLOCK)
                .map(|i| {
                    let phase = (i as f32 * 0.017_3) + (ch as f32 * 0.31);
                    phase.sin() * 0.5
                })
                .collect()
        })
        .collect();
    let mut outputs: Vec<Vec<f32>> = (0..out_ch).map(|_| vec![0.0f32; BLOCK]).collect();
    let status = RtStatusFlags::default();

    // Build the channel-view tables once, off the timed path.
    let in_refs: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
    let mut out_refs: Vec<&mut [f32]> = outputs.iter_mut().map(Vec::as_mut_slice).collect();

    // Warm up once so lazy first-touch buffers are never measured.
    route
        .process_planar(&mut model, &in_refs, &mut out_refs, Some(&status))
        .expect("warmup");

    group.bench_function(id, |b| {
        b.iter(|| {
            black_box(
                route
                    .process_planar(&mut model, &in_refs, &mut out_refs, Some(&status))
                    .expect("process_planar"),
            )
        })
    });
    group.finish();
}

/// Times the in-place route for square geometries (the DAW aliasing case).
fn bench_geometry_in_place(c: &mut Criterion, id: &str, channels: usize) {
    let mut group = c.benchmark_group("PLANAR_Route");
    group.throughput(Throughput::Elements((BLOCK * channels) as u64));

    let mut model = chain(channels, channels);
    let mut route = make_route((channels, channels), OversampleFactor::Off);
    route.prepare_model(&mut model).expect("prepare_model");
    model.reset(48_000, BLOCK).expect("reset");

    let mut planes: Vec<Vec<f32>> = (0..channels)
        .map(|ch| {
            (0..BLOCK)
                .map(|i| ((i as f32 * 0.017_3) + (ch as f32 * 0.31)).sin() * 0.5)
                .collect()
        })
        .collect();
    let status = RtStatusFlags::default();

    {
        let mut refs: Vec<&mut [f32]> = planes.iter_mut().map(Vec::as_mut_slice).collect();
        route
            .process_planar_in_place(&mut model, &mut refs, Some(&status))
            .expect("warmup in place");
    }

    group.bench_function(id, |b| {
        b.iter(|| {
            let mut refs: Vec<&mut [f32]> = planes.iter_mut().map(Vec::as_mut_slice).collect();
            black_box(
                route
                    .process_planar_in_place(&mut model, &mut refs, Some(&status))
                    .expect("process_planar_in_place"),
            )
        })
    });
    group.finish();
}

/// Times a fixture-backed `1→2` Linear model (real `.nam` weights).
fn bench_fixture_1x2(c: &mut Criterion) {
    let Some(model) = common::load_and_prewarm("linear_1x2.nam") else {
        return;
    };
    let mut group = c.benchmark_group("PLANAR_Route");
    group.throughput(Throughput::Elements((BLOCK * 2) as u64));

    let mut model = model;
    let mut route = make_route((1, 2), OversampleFactor::Off);
    route.prepare_model(&mut model).expect("prepare_model");

    let input: Vec<f32> = (0..BLOCK)
        .map(|i| (i as f32 * 0.017_3).sin() * 0.5)
        .collect();
    let mut out_l = vec![0.0f32; BLOCK];
    let mut out_r = vec![0.0f32; BLOCK];
    let status = RtStatusFlags::default();

    let in_refs: Vec<&[f32]> = vec![input.as_slice()];
    let mut out_refs: Vec<&mut [f32]> = vec![out_l.as_mut_slice(), out_r.as_mut_slice()];

    route
        .process_planar(&mut model, &in_refs, &mut out_refs, Some(&status))
        .expect("warmup fixture 1x2");

    group.bench_function("PLANAR_Fixture_1x2_Off_64", |b| {
        b.iter(|| {
            black_box(
                route
                    .process_planar(&mut model, &in_refs, &mut out_refs, Some(&status))
                    .expect("process_planar"),
            )
        })
    });
    group.finish();
}

fn bench_planar_route(c: &mut Criterion) {
    bench_fixture_1x2(c);
    bench_geometry(c, "PLANAR_1x2_Off_64", (1, 2), OversampleFactor::Off);
    bench_geometry(c, "PLANAR_2x2_Off_64", (2, 2), OversampleFactor::Off);
    bench_geometry(c, "PLANAR_4x4_Off_64", (4, 4), OversampleFactor::Off);
    bench_geometry(
        c,
        "PLANAR_16x16_Off_64",
        (MAX_PLANAR_CHANNELS, MAX_PLANAR_CHANNELS),
        OversampleFactor::Off,
    );
    bench_geometry(c, "PLANAR_1x2_X2_64", (1, 2), OversampleFactor::X2);
    bench_geometry(c, "PLANAR_1x2_X4_64", (1, 2), OversampleFactor::X4);
    bench_geometry_in_place(c, "PLANAR_2x2_InPlace_Off_64", 2);
    bench_geometry_in_place(c, "PLANAR_16x16_InPlace_Off_64", MAX_PLANAR_CHANNELS);
}

criterion_group!(benches, bench_planar_route);
criterion_main!(benches);
