// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! ISA self-consistency, activation precision, and f64 error decomposition renderers.

use super::super::phases;
use super::palette::{Palette, fmt_metric, fmt_snr, metric_f64, pad, truncate};
use super::types::{ActivationRow, IsaRow, QualityReport};

pub(super) fn render_isa_parity(report: &QualityReport, p: &Palette) -> String {
    // The QA report must distinguish *self-consistency* (the local
    // dashboard phase `isa_self_consistency`, AVX2 vs AVX2, MSE=0 tautology)
    // from *real cross-ISA parity* (the remote gate `remote-simd-gate.sh`,
    // tracked as phase `isa_parity_cross_isa`). The local runner declares the
    // cross-ISA matrix as a SKIP_CAPABILITY gap instead of letting an
    // `isa_parity: PASS` line imply inter-ISA comparison.
    let mut out = String::new();
    out.push_str("ISA SELF-CONSISTENCY / CROSS-ISA\n");
    out.push_str("══════════════════════════════════\n\n");

    if report.isa.is_empty() {
        // No per-model ISA rows: reflect what the phases actually declared.
        let self_phase = phases::ISA_SELF_CONSISTENCY_PHASE;
        let cross_phase = phases::ISA_PARITY_CROSS_ISA_PHASE;
        if report.phase_status(self_phase) == "PASS" {
            out.push_str(
                "  (i) isa_self_consistency passed but no per-model metric rows recorded.\n",
            );
        } else if report.phase_status(self_phase) == "FAIL" {
            out.push_str(&p.red("  FAIL isa_self_consistency (AVX2 determinism violated).\n\n"));
            return out;
        } else {
            out.push_str(&p.yellow("  (i) isa_self_consistency not run.\n"));
        }
        match report.phase_status(cross_phase) {
            "PASS" => {
                out.push_str(
                    "  ok cross-ISA parity (AVX2 vs AVX-512) passed on the remote gate.\n",
                );
            }
            "SKIP_CAPABILITY" => {
                out.push_str(&p.yellow(&format!(
                    "  (i) cross-ISA parity NOT executed here — declared gap \
                     `{}` (multi-target/remote gate only).\n",
                    phases::CROSS_ISA_GAP_REASON
                )));
            }
            _ => {
                out.push_str(&p.yellow(
                    "  (i) cross-ISA parity not covered — run the remote SIMD gate \
                     (utils/remote-simd-gate.sh) for the real inter-ISA matrix.\n",
                ));
            }
        }
        out.push('\n');
        return out;
    }

    let self_consistency: Vec<&IsaRow> = report
        .isa
        .iter()
        .filter(|row| row.ref_isa == row.test_isa)
        .collect();
    let cross_isa: Vec<&IsaRow> = report
        .isa
        .iter()
        .filter(|row| row.ref_isa != row.test_isa)
        .collect();
    let cross_isa_pass = cross_isa
        .iter()
        .filter(|row| match row.esr.as_ref().and_then(metric_f64) {
            Some(esr) => esr < 1e-8,
            None => false,
        })
        .count();

    if cross_isa_pass == cross_isa.len() && !cross_isa.is_empty() {
        out.push_str(&p.green("  AVX2 vs AVX-512: within ESR budget (near-lossless)\n"));
    } else if !cross_isa.is_empty() {
        out.push_str(&p.yellow(&format!(
            "  AVX2 vs AVX-512: divergent on {}/{} models\n",
            cross_isa.len() - cross_isa_pass,
            cross_isa.len()
        )));
    } else {
        out.push_str(&p.yellow(
            "  cross-ISA parity: no data — declared gap `cross_isa_matrix_requires_avx512_remote`\n",
        ));
    }

    out.push_str(&format!(
        "  Self-consistency checks: {} executed\n",
        self_consistency.len()
    ));

    if !self_consistency.is_empty() {
        out.push_str("  Self-consistency details (AVX2 vs AVX2):\n");
        for row in &self_consistency {
            let mse_text = fmt_metric(&row.mse);
            let pass = match metric_f64(&row.mse) {
                Some(mse) => mse == 0.0,
                None => false,
            };
            let mark = if pass { p.green("ok") } else { p.yellow("⚠") };
            out.push_str(&format!(
                "    {} | MSE={} | {}\n",
                row.label, mse_text, mark
            ));
        }
        out.push('\n');
    }

    if !cross_isa.is_empty() {
        out.push_str("  Cross-ISA details:\n");
        for row in &cross_isa {
            let esr_text = row
                .esr
                .as_ref()
                .map(fmt_metric)
                .unwrap_or_else(|| "N/A".to_string());
            let pass = match row.esr.as_ref().and_then(metric_f64) {
                Some(esr) => esr < 1e-8,
                None => false,
            };
            let mark = if pass { p.green("ok") } else { p.yellow("⚠") };
            out.push_str(&format!("    {}  ESR={}  {}\n", row.label, esr_text, mark));
        }
        out.push('\n');
    }
    out
}

fn render_activation_table_body<'a>(
    title: &str,
    rows: impl IntoIterator<Item = &'a ActivationRow>,
    p: &Palette,
) -> String {
    let mut out = String::new();
    out.push_str(title);
    out.push('\n');
    out.push_str(&"═".repeat(title.chars().count()));
    out.push_str("\n\n");

    let rows: Vec<&'a ActivationRow> = rows.into_iter().collect();
    if rows.is_empty() {
        out.push_str(&p.yellow("  (i) No activation-precision results available.\n\n"));
        return out;
    }

    out.push_str(&format!(
        "  {:<20} | {:>14} | {:>14} | {:>10}\n",
        "Model", "Fast(Pade)", "Standard(exact)", "Δ SNR"
    ));
    out.push_str(&format!(
        "  {:-<20}-+-{:-<14}-+-{:-<14}-+-{:-<10}\n",
        "", "", "", ""
    ));

    let mut total: f64 = 0.0;
    let mut count: u64 = 0;
    for row in rows {
        let fast = fmt_snr(&row.snr_fast_db);
        let exact = fmt_snr(&row.snr_exact_db);
        let gain = fmt_snr(&row.gain_db);
        let gain_colored = match metric_f64(&row.gain_db) {
            Some(v) if v >= 3.0 => gain.clone(),
            Some(_) => p.yellow(&gain),
            None => gain.clone(),
        };
        if let Some(v) = metric_f64(&row.gain_db) {
            total += v;
            count += 1;
        }
        out.push_str(&format!(
            "  {:<20} | {:>14} | {:>14} | {:>10}\n",
            pad(&truncate(&row.model, 20), 20),
            format!("{fast} dB"),
            format!("{exact} dB"),
            gain_colored
        ));
    }
    if count > 0 {
        out.push_str(&format!(
            "  Mean SNR gain with Standard(exact): +{:.1} dB (over {count} LSTM model(s))\n",
            total / count as f64
        ));
    }
    out.push('\n');
    out
}

pub(super) fn render_activation_precision(report: &QualityReport, p: &Palette) -> String {
    if report.activation.is_empty() {
        return render_activation_table_body("ACTIVATION PRECISION", &[], p);
    }

    let has_explicit_oracle = report.activation.iter().any(|r| r.oracle.is_some());
    let mut seen = std::collections::HashSet::new();
    let has_duplicate_model = report.activation.iter().any(|r| !seen.insert(&r.model));

    if !has_explicit_oracle && !has_duplicate_model {
        // Single population (or backward-compatible single table)
        return render_activation_table_body("ACTIVATION PRECISION", &report.activation, p);
    }

    let mut namcore_rows = Vec::new();
    let mut f64_rows = Vec::new();

    if has_explicit_oracle {
        for row in &report.activation {
            match row.oracle.as_deref() {
                Some("f64") => f64_rows.push(row),
                _ => namcore_rows.push(row),
            }
        }
    } else {
        // Partition by first-seen vs repeated model name
        let mut first_seen = std::collections::HashSet::new();
        for row in &report.activation {
            if first_seen.insert(&row.model) {
                namcore_rows.push(row);
            } else {
                f64_rows.push(row);
            }
        }
    }

    let has_namcore = !namcore_rows.is_empty();
    let has_f64 = !f64_rows.is_empty();

    let mut out = String::new();
    if has_namcore {
        let title = if !has_f64 {
            "ACTIVATION PRECISION"
        } else {
            "ACTIVATION PRECISION — vs NAMCore (Warm, Goldens)"
        };
        out.push_str(&render_activation_table_body(title, namcore_rows, p));
    }
    if has_f64 {
        let title = if !has_namcore {
            "ACTIVATION PRECISION"
        } else {
            "ACTIVATION PRECISION — vs f64 Reference Oracle (Cold-Start / Stress)"
        };
        out.push_str(&render_activation_table_body(title, f64_rows, p));
    }
    out
}

pub(super) fn render_f64_decomposition(report: &QualityReport, p: &Palette) -> String {
    let mut out = String::new();
    if report.f64_decomp.is_empty() {
        return out;
    }
    out.push_str("F64 ORACLE — Error Source Decomposition\n");
    out.push_str("══════════════════════════════════════════════\n\n");
    out.push_str("  (i) These measurements are cold-start (256 samples, NO prewarm) — NOT\n");
    out.push_str("      comparable to the 'vs Ideal (f64)' values in the fidelity table\n");
    out.push_str("      above (measured with 24k-sample warmup).\n");
    out.push_str("      For WaveNet/A2 the receptive field can exceed the 256-sample\n");
    out.push_str("      window, so the measured total may include transient buffer fill-in;\n");
    out.push_str("      for other models the measured total is close to the real f32-vs-f64\n");
    out.push_str("      floor while `combined` is inflated by simulated F16C quantization,\n");
    out.push_str("      which the production f32 path does not execute.\n");
    out.push_str("      See docs/perceptual_validation.md#decomposition-cold-start.\n\n");

    for block in &report.f64_decomp {
        out.push_str(&format!("  {}:\n", block.label));
        out.push_str(&format!(
            "    ESR(f32 vs f64 oracle): {}\n",
            fmt_metric(&block.esr_f32_vs_f64)
        ));
        for (name, value) in [
            ("quant F16C", &block.esr_quant_f16c),
            ("quant BF16", &block.esr_quant_bf16),
            ("activation", &block.esr_activation),
            ("accumulation", &block.esr_accumulation),
            ("combined (F16C+Padé+F32)", &block.esr_combined),
        ] {
            if let Some(value) = value {
                out.push_str(&format!("    {name}: {}\n", fmt_metric(value)));
            }
        }

        let total = metric_f64(&block.esr_f32_vs_f64);
        let combined = block.esr_combined.as_ref().and_then(metric_f64);
        if let (Some(total), Some(combined)) = (total, combined)
            && combined != 0.0
            && total != 0.0
        {
            let ratio = (total / combined).abs().max((combined / total).abs());
            if ratio > 10.0 {
                let arch = block.architecture.to_ascii_lowercase();
                let label = block.label.to_ascii_lowercase();
                let is_transient_architecture = arch.contains("wavenet")
                    || arch.contains("a2")
                    || arch.contains("convnet")
                    || label.contains("wavenet")
                    || label.contains("a2")
                    || label.contains("convnet");

                let quant_f16c = block.esr_quant_f16c.as_ref().and_then(metric_f64);
                let quant_dominates_combined =
                    quant_f16c.map(|q| q >= 0.5 * combined).unwrap_or(false);

                if combined > total && quant_dominates_combined {
                    // `combined` includes the simulated F16C weight quantization,
                    // which the production f32 path never executes. The measured
                    // total is the real f32-vs-f64 error, so a large
                    // combined/total ratio here is an artifact of the simulation,
                    // not a cold-start transient.
                    out.push_str(&format!(
                        "    Note: combined/total ≈ {ratio:.0}x — combined is dominated by the simulated F16C weight quantization (absent from the production f32 path); the measured total is the real f32-vs-f64 error.\n"
                    ));
                } else if total > combined && is_transient_architecture {
                    out.push_str(&format!(
                        "    Rule 5 notice: total/combined ≈ {ratio:.0}x (expected cold-start buffer fill-in transient: receptive field exceeds the 256-sample, prewarm=0 window).\n"
                    ));
                    out.push_str(
                        "      Confirm against the paired warmup measurement before treating this as a precision floor.\n",
                    );
                } else {
                    let ratio_label = if combined > total {
                        "combined/total"
                    } else {
                        "total/combined"
                    };
                    out.push_str(&p.yellow(&format!(
                        "    Rule 5 (Σ sources ≈ total, within 10x) violated: {ratio_label} ≈ {ratio:.0}x.\n"
                    )));
                    out.push_str(&p.yellow(
                        "      Sources and total disagree in a regime that neither the simulated-quantization nor the cold-start transient explains.\n",
                    ));
                    out.push_str(&p.yellow(
                        "      Do not treat this number as a calibrated precision floor without paired prewarm measurement.\n",
                    ));
                }
            }
        }
        out.push('\n');
    }
    out
}
