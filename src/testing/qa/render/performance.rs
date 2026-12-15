// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Performance (block latency & CPU budget) section renderer.

use super::super::ids::RT_BENCH_TABLE;
use super::palette::{Palette, budget_headroom, budget_pct, cpu_color_class, pad};
use super::types::QualityReport;

/// Median latency (µs) for a bench id, if a matching latency record exists.
fn latency_us(report: &QualityReport, bench_id: &str) -> Option<f64> {
    report
        .latency
        .iter()
        .find(|record| record.label == bench_id)
        .map(|record| record.median_latency_us)
}

pub(super) fn render_performance(report: &QualityReport, p: &Palette) -> String {
    let mut out = String::new();
    out.push_str("PERFORMANCE — Block Latency (µs per 64-sample block @ 48kHz)\n");
    out.push_str("══════════════════════════════════════════════════════════\n");
    out.push_str("  RT deadline: 1333 µs (1.33 ms)\n\n");

    if report.performance_failed() {
        let reason = report
            .phase_reason("regression_gate")
            .unwrap_or("regression_gate failed");
        out.push_str(&p.red(&format!(
            "  ✖ FAIL — performance regression gate failed ({reason}).\n"
        )));
        if !report.latency.is_empty() {
            out.push_str(&p.yellow(
                "    Measured latencies below are from this failed run for diagnostics (not green):\n\n",
            ));
        } else {
            out.push('\n');
        }
    } else if report.performance_not_verified() {
        out.push_str(&p.yellow("  ⚠ NOT_VERIFIED — performance not verified against baseline.\n"));
        out.push_str(&p.yellow(
            "    Performance is not certified in this run; full --check against the quality contract requires verified latency (skipped under --fidelity-only or incomparable environment).\n\n",
        ));
        if !report.latency.is_empty() {
            out.push_str(
                &p.yellow("    Raw measurements for reference (not comparable to baseline):\n\n"),
            );
        }
    }

    let mut model_rows: Vec<(&str, Option<f64>)> = Vec::new();
    let mut dsp_rows: Vec<(&str, Option<f64>)> = Vec::new();
    for entry in RT_BENCH_TABLE {
        let is_dsp = entry.display_label().starts_with("DSP ");
        let lat = latency_us(report, entry.bench_label);
        if is_dsp {
            dsp_rows.push((entry.display_label(), lat));
        } else {
            model_rows.push((entry.display_label(), lat));
        }
    }

    let header_line = || {
        format!(
            "  {:<28} | {:>16} | {:>10} | {:>18}\n",
            "Model / Component", "Median Latency", "% Budget", "Headroom"
        )
    };
    let rule_line = || format!("  {:-<28}-+-{:-<16}-+-{:-<10}-+-{:-<18}\n", "", "", "", "");
    let verified = !report.performance_not_verified();
    let perf_row = |display: &str, lat: Option<f64>| {
        let (latency, pct, headroom) = match lat {
            Some(lat) => {
                let pct = budget_pct(lat);
                let headroom = budget_headroom(pct);
                // NOT_VERIFIED is never green (S6 invariant): raw values only.
                let (pct, headroom) = if verified {
                    (
                        p.paint_class(cpu_color_class(pct), &format!("{pct:.1}%")),
                        p.paint_class(cpu_color_class(pct), &format!("{headroom:.1}%")),
                    )
                } else {
                    (format!("{pct:.1}%"), format!("{headroom:.1}%"))
                };
                let lat_str = if lat < 0.1 {
                    format!("{lat:.3} us")
                } else {
                    format!("{lat:.1} us")
                };
                (lat_str, pct, headroom)
            }
            None => ("N/A".to_string(), "N/A".to_string(), "N/A".to_string()),
        };
        format!(
            "  {:<28} | {:>16} | {:>10} | {:>18}\n",
            pad(display, 28),
            latency,
            pct,
            headroom
        )
    };

    let has_any = !model_rows.is_empty() || !dsp_rows.is_empty();
    if !has_any {
        out.push_str(&p.yellow("  (i) No performance data available.\n\n"));
        return out;
    }

    if !model_rows.is_empty() {
        out.push_str("  ── Model Inference Core ──\n\n");
        out.push_str(&header_line());
        out.push_str(&rule_line());
        for (display, lat) in &model_rows {
            out.push_str(&perf_row(display, *lat));
        }
        out.push('\n');
    }
    if !dsp_rows.is_empty() {
        out.push_str("  ── DSP Infrastructure ──\n\n");
        out.push_str(&header_line());
        out.push_str(&rule_line());
        for (display, lat) in &dsp_rows {
            out.push_str(&perf_row(display, *lat));
        }
        out.push('\n');
        out.push_str(
            "  (i) DSP micro-kernels (Resampler, CabSim) run 64 blocks per Criterion\n\
             \x20     iteration and are normalized here to µs per 64-sample block; Pipeline\n\
             \x20     rows already process one 64-sample block per iteration.\n\n",
        );
    }

    out.push_str("  (i) Headroom > 50%:  2x oversampling usually safe without xruns\n");
    out.push_str("  (i) Headroom > 75%:  4x oversampling usually safe without xruns\n");
    out.push_str("  (i) Headroom < 25%:  xrun risk with a 64-sample buffer\n\n");
    out
}
