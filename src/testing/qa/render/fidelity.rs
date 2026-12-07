// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Quick-summary and detailed audio-fidelity section renderers.

use super::super::metrics::FidelityRecord;
use super::super::verify::LatencyRecord;
use super::palette::{
    Palette, budget_pct, cpu_color_class, esr_color_class, esr_verdict_short, fmt_metric, fmt_snr,
    metric_f64, model_label, pad, truncate,
};
use super::types::QualityReport;

/// Representative quick-summary models (display label, latency bench id,
/// case-insensitive label substrings) — mirrors the bash quick-summary map.
const QUICK_REPS: &[(&str, &str, &[&str])] = &[
    (
        "WaveNet Standard (CH16)",
        "RT_WaveNet_Std_CH16",
        &["BossWN-standard", "WaveNet Std"],
    ),
    (
        "WaveNet A1 Standard",
        "RT_WaveNet_Std_CH16",
        &["wavenet_a1_standard", "A1 Standard"],
    ),
    (
        "WaveNet Nano (CH4)",
        "RT_WaveNet_Nano_CH4",
        &["BossWN-nano", "WaveNet Nano"],
    ),
    (
        "LSTM 1x16 (BossLSTM)",
        "RT_LSTM_1x16",
        &["BossLSTM-1x16", "LSTM 1x16"],
    ),
    ("LSTM 2x24", "RT_LSTM_2x24", &["lstm_2x24", "LSTM 2x24"]),
    (
        "A2 Full (CH8)",
        "RT_A2_Full_CH8",
        &["WaveNet A2-Full", "A2-Full", "A2 Full"],
    ),
    (
        "A2-FiLM Full (CH8)",
        "RT_A2_FiLM_Full_CH8",
        &["A2-FiLM-Full", "A2-FiLM Full"],
    ),
    (
        "A2 Lite (CH3)",
        "RT_A2_Lite_CH3",
        &["WaveNet A2-Lite", "A2-Lite", "A2 Lite"],
    ),
    (
        "A2-FiLM Lite (CH3)",
        "RT_A2_Lite_CH3",
        &["A2-FiLM-Lite", "A2-FiLM Lite"],
    ),
    ("ConvNet", "RT_ConvNet", &["ConvNet"]),
    (
        "Linear (RF=2048)",
        "RT_Linear_Fft_RF2048",
        &["linear_fft_rf2048", "Linear FFT RF=2048"],
    ),
];

fn find_representative<'a>(
    fidelity: &'a [FidelityRecord],
    patterns: &[&str],
) -> Option<&'a FidelityRecord> {
    for pat in patterns {
        let needle = pat.to_lowercase();
        let mut best: Option<(u8, &'a FidelityRecord)> = None;
        for record in fidelity {
            if !record.label.to_lowercase().contains(&needle) {
                continue;
            }
            let canonical = !is_redundant_measurement(&model_label(&record.label));
            let is_48k = record.label.contains("@48000");
            let is_proxy = record
                .f64_oracle_provenance
                .as_deref()
                .is_some_and(|p| p.starts_with("proxy:"));
            let has_real_f64 = metric_f64(&record.esr_f64).is_some() && !is_proxy;
            let tier = match (canonical, is_48k, has_real_f64) {
                (true, true, true) => 1,
                (true, true, false) => 2,
                (true, false, true) => 3,
                (true, false, false) => 4,
                (false, _, _) => 5,
            };
            if best.is_none_or(|(best_tier, _)| tier < best_tier) {
                best = Some((tier, record));
                if tier == 1 {
                    break;
                }
            }
        }
        if let Some((_, record)) = best {
            return Some(record);
        }
    }
    None
}

fn latency_by_bench<'a>(latency: &'a [LatencyRecord], bench_id: &str) -> Option<&'a LatencyRecord> {
    latency.iter().find(|record| record.label == bench_id)
}

pub(super) fn render_quick_summary(report: &QualityReport, p: &Palette) -> String {
    let mut out = String::new();
    out.push('\n');
    out.push_str("QUICK SUMMARY (non-specialist)\n");
    out.push_str("═══════════════════════════════════════\n\n");

    let mut has_proxy = false;
    for (display, bench_id, patterns) in QUICK_REPS {
        let Some(record) = find_representative(&report.fidelity, patterns) else {
            continue;
        };
        has_proxy |= record
            .f64_oracle_provenance
            .as_deref()
            .is_some_and(|p| p.starts_with("proxy:"));
        let esr_nam = fmt_metric(&record.esr);
        let esr_nam_colored = match metric_f64(&record.esr) {
            Some(esr) => p.paint_class(esr_color_class(esr), &esr_nam),
            None => esr_nam.clone(),
        };
        let verdict = match metric_f64(&record.esr) {
            Some(esr) => {
                let text = esr_verdict_short(esr);
                p.paint_class(esr_color_class(esr), text)
            }
            None => "N/A".to_string(),
        };
        let esr_f64 = fmt_f64_esr(record);
        let esr_f64_colored = match metric_f64(&record.esr_f64) {
            Some(esr) => p.paint_class(esr_color_class(esr), &esr_f64),
            None => esr_f64.clone(),
        };
        let cpu = match latency_by_bench(&report.latency, bench_id) {
            Some(record) => {
                let pct = budget_pct(record.median_latency_us);
                p.paint_class(cpu_color_class(pct), &format!("{pct:.1}%"))
            }
            None => "N/A".to_string(),
        };

        out.push_str(&format!(
            "  {:<24}  vs NAMCore: {:>10} {:<16}  |  vs Ideal (f64): {:>10}  |  CPU: {} of budget\n",
            display,
            esr_nam_colored,
            pad(&verdict, 16),
            esr_f64_colored,
            cpu,
        ));
    }
    if has_proxy {
        out.push_str("  * = f64 ESR measured on a substitute fixture (proxy), not on this model\n");
    }
    out.push('\n');
    out
}

fn is_redundant_measurement(label: &str) -> bool {
    let t_digit = label.chars().next().is_some_and(|c| c == 'T')
        && label.chars().nth(1).is_some_and(|c| c.is_ascii_digit());
    label.starts_with("Quick ")
        || label.starts_with("Container ")
        || label.starts_with("Container File ")
        || label.starts_with("T-")
        || t_digit
}

fn fidelity_mode(label: &str) -> &str {
    if label.contains(" HQ") { "HQ" } else { "Live" }
}

pub(super) fn render_fidelity_details(report: &QualityReport, p: &Palette) -> String {
    let mut out = String::new();
    out.push_str("AUDIO FIDELITY — Technical Details\n");
    out.push_str("═════════════════════════════════════════\n\n");

    if report.fidelity.is_empty() {
        out.push_str(&p.yellow("  (i) No fidelity data available.\n"));
        out.push('\n');
        return out;
    }

    let mut canonicals: Vec<&FidelityRecord> = Vec::new();
    let mut redundants: Vec<&FidelityRecord> = Vec::new();
    for record in &report.fidelity {
        if is_redundant_measurement(&model_label(&record.label)) {
            redundants.push(record);
        } else {
            canonicals.push(record);
        }
    }

    let header_line = || {
        format!(
            "  {:<38} | {:>10} | {:>10} | {:>8} | {:>8} | {:<4}\n",
            "Model", "ESR NAMCore", "ESR f64", "SNR dB", "MR-STFT", "Mode"
        )
    };
    let rule_line = || {
        format!(
            "  {:-<38}-+-{:-<10}-+-{:-<10}-+-{:-<8}-+-{:-<8}-+-{:-<4}\n",
            "", "", "", "", "", ""
        )
    };

    if !canonicals.is_empty() {
        out.push_str("  ── Canonical Fidelity (golden_vectors) ──\n\n");
        out.push_str(&header_line());
        out.push_str(&rule_line());
        for record in &canonicals {
            out.push_str(&fidelity_row(record, p));
        }
        out.push('\n');
    }

    if !redundants.is_empty() {
        out.push_str("  ── Additional Coverage (quick_parity, containers, regression gates) ──\n");
        out.push_str(
            "  (i) These measurements validate the same models via alternate entry points.\n",
        );
        out.push_str("       Equivalent rows from the canonical table above.\n\n");
        out.push_str(&header_line());
        out.push_str(&rule_line());
        for record in &redundants {
            out.push_str(&fidelity_row(record, p));
        }
        out.push('\n');
    }

    out.push_str("  Qualitative legend (ESR audibility bounds):\n");
    out.push_str(&format!(
        "    {} = imperceptible (ESR < 1e-5)\n",
        p.green("green")
    ));
    out.push_str(&format!(
        "    {} = audible only with scientific A/B (ESR < 1e-2)\n",
        p.yellow("yellow")
    ));
    out.push_str(&format!(
        "    {} = audible — needs investigation (ESR >= 1e-1)\n",
        p.red("red")
    ));
    out.push_str("    * = f64 ESR measured on a substitute fixture (proxy), not on this model\n");
    out.push('\n');
    out
}

fn fmt_f64_esr(record: &FidelityRecord) -> String {
    let mut value = fmt_metric(&record.esr_f64);
    if record
        .f64_oracle_provenance
        .as_deref()
        .is_some_and(|p| p.starts_with("proxy:"))
    {
        value.push('*');
    }
    value
}

fn fidelity_row(record: &FidelityRecord, p: &Palette) -> String {
    let esr_nam = fmt_metric(&record.esr);
    let esr_nam_colored = match metric_f64(&record.esr) {
        Some(esr) => p.paint_class(esr_color_class(esr), &esr_nam),
        None => esr_nam,
    };
    let esr_f64 = fmt_f64_esr(record);
    let esr_f64_colored = match metric_f64(&record.esr_f64) {
        Some(esr) => p.paint_class(esr_color_class(esr), &esr_f64),
        None => esr_f64,
    };
    let snr = fmt_snr(&record.snr_db);
    let mrstft = fmt_metric(&record.mrstft);
    let mode = fidelity_mode(&record.label);
    let display_key = truncate(&record.label, 38);
    format!(
        "  {:<38} | {:>10} | {:>10} | {:>8} | {:>8} | {:<4}\n",
        pad(&display_key, 38),
        esr_nam_colored,
        esr_f64_colored,
        snr,
        mrstft,
        mode
    )
}
