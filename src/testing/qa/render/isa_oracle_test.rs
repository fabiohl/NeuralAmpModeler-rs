// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use crate::testing::qa::render::{
    QualityReport, RenderStyle, parse_quality_report, render_quality_report,
};

#[test]
fn render_isa_parity_uses_recorded_skip_reason() {
    let input = concat!(
        "{\"phase_id\":\"isa_self_consistency\",\"status\":\"PASS\",\"observed_records\":1,\"expected_records\":1}\n",
        "{\"phase_id\":\"isa_parity_cross_isa\",\"status\":\"SKIP_CAPABILITY\",\"observed_records\":0,\"expected_records\":0,\"reason\":\"avx512_feature_disabled_by_policy\"}\n",
        "{\"kind\":\"isa\",\"label\":\"A2-Full\",\"ref_isa\":\"AVX2\",\"test_isa\":\"AVX2\",\"mse\":0.0}\n",
    );
    let report: QualityReport = parse_quality_report(input).expect("valid report");
    assert_eq!(
        report.phase_reason("isa_parity_cross_isa"),
        Some("avx512_feature_disabled_by_policy")
    );
    let rendered = render_quality_report(&report, RenderStyle::Plain);
    assert!(
        rendered.contains("declared gap `avx512_feature_disabled_by_policy`"),
        "expected recorded skip reason in output:\n{rendered}"
    );
    assert!(
        !rendered.contains("cross_isa_matrix_requires_avx512_remote"),
        "must not emit remote-missing message when policy disabled AVX-512:\n{rendered}"
    );
}

#[test]
fn render_isa_parity_falls_back_to_remote_gap_reason_when_absent() {
    let input = concat!(
        "{\"phase_id\":\"isa_self_consistency\",\"status\":\"PASS\",\"observed_records\":1,\"expected_records\":1}\n",
        "{\"phase_id\":\"isa_parity_cross_isa\",\"status\":\"SKIP_CAPABILITY\",\"observed_records\":0,\"expected_records\":0}\n",
        "{\"kind\":\"isa\",\"label\":\"A2-Full\",\"ref_isa\":\"AVX2\",\"test_isa\":\"AVX2\",\"mse\":0.0}\n",
    );
    let report = parse_quality_report(input).expect("valid report");
    let rendered = render_quality_report(&report, RenderStyle::Plain);
    assert!(
        rendered.contains("declared gap `cross_isa_matrix_requires_avx512_remote`"),
        "expected fallback remote gap reason:\n{rendered}"
    );
}

#[test]
fn render_performance_shows_latencies_and_fail_banner_on_regression_gate_fail() {
    let input = concat!(
        "{\"phase_id\":\"regression_gate\",\"status\":\"FAIL\",\"observed_records\":0,\"expected_records\":10,\"reason\":\"REGRESSION_DETECTED\"}\n",
        "{\"kind\":\"latency\",\"label\":\"RT_A2_Dyn_Blended_CH3\",\"median_latency_us\":24.2}\n",
    );
    let report = parse_quality_report(input).expect("valid report");
    assert!(report.performance_failed());
    let rendered = render_quality_report(&report, RenderStyle::Plain);
    assert!(
        rendered.contains("FAIL — performance regression gate failed (REGRESSION_DETECTED)"),
        "expected regression gate failure banner:\n{rendered}"
    );
    assert!(
        rendered.contains("24.2 us"),
        "expected latency value rendered on regression_gate failure:\n{rendered}"
    );
    assert!(
        !rendered.contains("skipped under --fidelity-only"),
        "must not print --fidelity-only skip message on FAIL:\n{rendered}"
    );
}
