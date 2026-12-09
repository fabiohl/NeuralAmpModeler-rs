// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Model-level integration and validation test entry point.
//!
//! Aggregates integration submodules for loader verification, golden vector regression,
//! dynamic activation precision, proptest parsers/math, and spectral fidelity.

mod common;

use common::alloc_audit::CountingAllocator;

// Global allocator fixture unconditionally installed so the `heap-audit`
// configuration (diagnostic-bundle audit, `tests-long` phase 3) actually
// counts through `TrackingGuard`: the previous
// `cfg_attr(not(feature = "heap-audit"), ...)` gating stripped the attribute
// exactly in the audited configuration and left the System allocator blind.
#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

/// Affirmative regression guard for the `heap-audit` phases (see the twin
/// smoke test in `tests/rt_constraints.rs`): proves the counting allocator is
/// installed and counting in every feature configuration.
#[test]
fn audit_harness_counts_allocations() {
    let count = {
        let _guard = common::alloc_audit::TrackingGuard::new();
        let probe: Vec<Box<usize>> = (0..8).map(Box::new).collect();
        std::hint::black_box(&probe);
        common::alloc_audit::get_alloc_count()
    };
    assert!(
        count >= 8,
        "audit harness must count allocations (got {count}) — \
         counting allocator is not installed; zero-alloc audits would be vacuous"
    );
}

// ── Model Loading & Parsing Submodules ────────────────────────────────────────
#[path = "models/a2_head2_parity_test.rs"]
mod a2_head2_parity_test;
#[path = "models/a2_loader.rs"]
mod a2_loader;
#[path = "models/block_invariance_test.rs"]
mod block_invariance_test;
#[path = "models/catalog_test.rs"]
mod catalog_test;
#[path = "models/channel_geometry_test.rs"]
mod channel_geometry_test;
#[path = "models/condition_broadcast_test.rs"]
mod condition_broadcast_test;
#[path = "models/condition_lstm_condition_test.rs"]
mod condition_lstm_condition_test;
#[path = "models/container_slimmable.rs"]
mod container_slimmable;
#[path = "models/convnet_multichannel_test.rs"]
mod convnet_multichannel_test;
#[path = "models/dc_offset_clipping_proof.rs"]
mod dc_offset_clipping_proof;
#[path = "models/deterministic_energy_test.rs"]
mod deterministic_energy_test;
#[path = "models/diagnostic_bundle.rs"]
mod diagnostic_bundle;
#[path = "models/doc_inventory.rs"]
mod doc_inventory;
#[path = "models/ebu_lufs_compliance.rs"]
mod ebu_lufs_compliance;
#[path = "models/hostile_models_test.rs"]
mod hostile_models_test;
#[path = "models/loader_stderr_hygiene.rs"]
mod loader_stderr_hygiene;
#[path = "models/post_stack_head_parity_test.rs"]
mod post_stack_head_parity_test;
#[path = "models/reset_matrix_test.rs"]
mod reset_matrix_test;
#[path = "models/wavenet_clone_exact_test.rs"]
mod wavenet_clone_exact_test;
#[path = "models/wavenet_geometry_parity_test.rs"]
mod wavenet_geometry_parity_test;
#[path = "models/wavenet_parsing_parity_test.rs"]
mod wavenet_parsing_parity_test;

// ── Activation Precision & FSM Submodules ────────────────────────────────────
#[path = "models/activation_contract_test.rs"]
mod activation_contract_test;
#[path = "models/activation_precision.rs"]
mod activation_precision;
#[path = "models/adaptive_fsm_proptest.rs"]
mod adaptive_fsm_proptest;
#[path = "models/gate_fsm_proptest.rs"]
mod gate_fsm_proptest;

// ── Golden Vector & Parity Submodules ────────────────────────────────────────
#[path = "models/cabsim_golden.rs"]
mod cabsim_golden;
#[path = "models/fixture_b1_2_smoke.rs"]
mod fixture_b1_2_smoke;
#[path = "models/golden_vectors.rs"]
mod golden_vectors;
#[path = "models/linear_fft_test.rs"]
mod linear_fft_test;
#[path = "models/linear_golden.rs"]
mod linear_golden;
#[path = "models/lstm_activation_precision.rs"]
mod lstm_activation_precision;
#[path = "models/lstm_model_dyn_validation.rs"]
mod lstm_model_dyn_validation;
#[path = "models/lstm_multichannel_test.rs"]
mod lstm_multichannel_test;
#[path = "models/metrics_jsonl_test.rs"]
mod metrics_jsonl_test;
#[path = "models/mirror_buf_fault_injection.rs"]
mod mirror_buf_fault_injection;
#[path = "models/multichannel_contract_test.rs"]
mod multichannel_contract_test;
#[path = "models/nam_infer_test.rs"]
mod nam_infer_test;
#[path = "models/namb_matrix.rs"]
mod namb_matrix;
#[path = "models/namb_v2_roundtrip.rs"]
mod namb_v2_roundtrip;
#[path = "models/namb_v2_validation.rs"]
mod namb_v2_validation;
#[path = "models/nondist_validation.rs"]
mod nondist_validation;
#[path = "models/oversampling_characterization.rs"]
mod oversampling_characterization;
#[path = "models/plane_adapter_test.rs"]
mod plane_adapter_test;
#[path = "models/prewarm_test.rs"]
mod prewarm_test;
#[path = "models/process_contract_test.rs"]
mod process_contract_test;
#[path = "models/proptest_math.rs"]
mod proptest_math;
#[path = "models/proptest_parsers.rs"]
mod proptest_parsers;
#[path = "models/sample_rate_provenance_test.rs"]
mod sample_rate_provenance_test;
#[path = "models/self_consistency.rs"]
mod self_consistency;
#[path = "models/slimmable_2array_parity_test.rs"]
mod slimmable_2array_parity_test;
#[path = "models/spectral_fidelity.rs"]
mod spectral_fidelity;
#[path = "models/split_prewarm_equiv.rs"]
mod split_prewarm_equiv;
// Transparent huge pages and /proc/self/smaps_rollup are Linux-only.
#[cfg(target_os = "linux")]
#[path = "models/thp_coherence.rs"]
mod thp_coherence;
#[path = "models/threshold_calibration.rs"]
mod threshold_calibration;
#[path = "models/wavenet_dual_frame_guard.rs"]
mod wavenet_dual_frame_guard;
#[path = "models/wavenet_head_config_parity.rs"]
mod wavenet_head_config_parity;
#[path = "models/wavenet_layer1x1_parity_test.rs"]
mod wavenet_layer1x1_parity_test;
#[path = "models/wavenet_lite_block_invariance.rs"]
mod wavenet_lite_block_invariance;
#[path = "models/wavenet_prewarm_edge.rs"]
mod wavenet_prewarm_edge;
#[path = "models/zero_alloc_infer.rs"]
mod zero_alloc_infer;
