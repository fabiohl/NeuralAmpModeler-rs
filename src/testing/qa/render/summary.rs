// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Header, spectral summary, governance coverage matrix, and footer renderers.

use super::palette::{Palette, pad};
use super::types::QualityReport;

pub(super) fn render_header(report: &QualityReport, p: &Palette) -> String {
    let mut out = String::new();
    let h = &report.header;
    let dirty = if h.git_dirty { "dirty" } else { "clean" };
    out.push_str(&p.bold("===============================================================\n"));
    out.push_str("   NeuralAmpModeler-rs Quality Dashboard\n");
    out.push_str("   ------------------------------\n");
    if let Some(measured_at) = &h.measured_at {
        out.push_str(&format!("   Measured at: {measured_at}\n"));
    }
    if let Some(cpu) = &h.cpu_model {
        out.push_str(&format!("   CPU:    {cpu}\n"));
    }
    out.push_str(&format!("   Commit: {} ({dirty})\n", h.git_commit));
    out.push_str(&format!("   Run ID: {}\n", h.run_id));
    match &h.host_isa {
        Some(host) if host != &h.effective_isa => {
            out.push_str(&format!(
                "   ISA:    {} (active engine dispatch; host CPU: {host})\n",
                h.effective_isa
            ));
        }
        _ => {
            out.push_str(&format!("   ISA:    {}\n", h.effective_isa));
        }
    }
    out.push_str(&format!("   rustc:  {}\n", h.rustc));
    out.push_str(&format!(
        "   profile: {} · target: {}\n",
        h.cargo_profile, h.target_triple
    ));
    out.push_str(&p.bold("===============================================================\n"));
    out
}

pub(super) fn render_spectral_summary(report: &QualityReport, p: &Palette) -> String {
    let mut out = String::new();
    out.push_str("SPECTRAL FIDELITY\n");
    out.push_str("═════════════════\n\n");
    let count = report.coverage.map(|c| c.spectral_baselines).unwrap_or(0);
    if count > 0 {
        out.push_str(&p.green(&format!(
            "  ok {count} model(s) with spectral metrics inside baseline.\n"
        )));
    } else if report.phase_status("spectral_fidelity") == "PASS" {
        // The phase receipt passed; "not covered" would misstate its status.
        out.push_str(
            "  ok spectral_fidelity phase passed; no per-model baseline counts in this report.\n",
        );
    } else {
        out.push_str(
            &p.yellow("  (i) Not covered in quick mode — run tests-long for full verification.\n"),
        );
    }
    out.push('\n');
    out
}

pub(super) fn render_coverage_matrix(report: &QualityReport, p: &Palette) -> String {
    let mut out = String::new();
    out.push_str("COVERAGE MATRIX BY AXIS (Governance)\n");
    out.push_str("════════════════════════════════════════════\n\n");

    let Some(coverage) = report.coverage else {
        out.push_str(&p.yellow("  (i) No coverage data available.\n\n"));
        return out;
    };

    let mut covered = 0u64;
    out.push_str(&format!(
        "  {:<28} | {:>10} | {:<20}\n",
        "Axis", "Records", "Coverage"
    ));
    out.push_str(&format!("  {:-<28}-+-{:-<10}-+-{:-<20}\n", "", "", ""));

    for (axis, records) in [
        ("NAMCore Parity", coverage.namcore_parity),
        ("f64 Oracle Fidelity", coverage.f64_oracle),
        ("ISA Optimizations", coverage.isa_optimizations),
        ("Spectral Baselines", coverage.spectral_baselines),
        ("RT Performance", coverage.rt_performance),
    ] {
        let status = if records > 0 {
            covered += 1;
            p.green("covered")
        } else {
            p.yellow("not covered")
        };
        out.push_str(&format!(
            "  {:<28} | {:>10} | {:<20}\n",
            pad(axis, 28),
            records,
            status
        ));
    }
    out.push('\n');
    out.push_str(&format!("  Coverage: {covered}/5 axes covered\n\n"));

    if let Some(counts) = report.test_counts {
        out.push_str("  Phases in the receipt:\n");
        out.push_str(&format!(
            "    passed:          {}\n",
            p.green(&counts.passed.to_string())
        ));
        out.push_str(&format!(
            "    failed:          {}\n",
            p.red(&counts.failed.to_string())
        ));
        out.push_str(&format!(
            "    skip_capability: {}\n",
            p.yellow(&counts.skip_capability.to_string())
        ));
        out.push_str(&format!("    ignored:         {}\n", counts.ignored));
        out.push_str(&format!("    filtered:        {}\n\n", counts.filtered));
    }
    out
}

pub(super) fn render_footer(report: &QualityReport, p: &Palette) -> String {
    let mut out = String::new();
    out.push_str("───────────────────────────────────────────────────────────────\n");

    if report.performance_failed() {
        out.push_str(&p.red(
            "  Performance FAIL (regression_gate) — fidelity gates validated independently.\n\n",
        ));
    } else if report.performance_not_verified() {
        out.push_str(
            &p.yellow("  Performance NOT_VERIFIED — fidelity gates validated independently.\n\n"),
        );
    }

    let phase_failures = report.phases.iter().any(|phase| phase.status == "FAIL");
    if phase_failures {
        out.push_str(&p.red("  One or more dashboard phases failed.\n\n"));
    }
    out
}
