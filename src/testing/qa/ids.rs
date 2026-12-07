// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Label↔canonical-entity alias tables of the QA engine.
//!
//! Old reports may carry labels that predate the canonical `id`/`label`
//! space of `docs/quality-contract_x86_zen3_laptop.json` (e.g. quick_parity labels mapped
//! onto the golden_vectors key space by the bash `_LMAP` remap of
//! `parse_jsonl_fidelity`). The verify engine resolves those aliases **only**
//! through this table — never with ad-hoc string matching in `verify.rs`.
//!
//! This module includes the catalog label↔fixture map (projection of
//! `catalog.rs` `GOLDEN_GEN_CATALOG` — the bash `ESR_F64_MODEL_MAP` is **not**
//! a source) and the explicit `RT_*` benchmark table of
//! `benches/regression_gate.rs` (bench label → contract performance id +
//! fixture). Both tables are guarded by consistency tests against their Rust
//! sources, so they can never silently drift from the catalog or the bench.
//!
//! Additionally, the contract-label-family → f64-oracle fixture table provides: the ingest
//! join of `esr_f64` onto the fidelity records that `verify_contract` reads.
//! Unlike the catalog table, this one **is** a port of the legacy bash
//! `ESR_F64_MODEL_MAP` (pre-`nam_quality` `verify_contract`), because no Rust
//! source predates it — the join key is the family part of the contract
//! fidelity label, which neither the catalog nor the bench table carries.

/// Resolves an old-report fidelity label to its canonical contract label.
///
/// Ports the bash `_LMAP` remap of `parse_jsonl_fidelity`
/// (`quality-dashboard.sh:569-578`). Returns `None` for labels that are
/// already canonical or unknown.
pub fn resolve_fidelity_alias(label: &str) -> Option<&'static str> {
    match label {
        "Quick ConvNet @48000 Live" => Some("ConvNet Test @48000 Live"),
        _ => None,
    }
}

/// Golden-catalog label ↔ fixture file projection.
///
/// Sourced **from `catalog.rs`** (`GOLDEN_GEN_CATALOG`), not from the bash
/// `ESR_F64_MODEL_MAP`: every entry is mechanically derived from the Rust
/// catalog and `table_is_catalog_projection` enforces the equality. Used by
/// the future oracle-pairing lookups of the verify engine.
pub static FIXTURE_LABEL_TABLE: &[(&str, &str)] = &[
    ("WaveNet Standard (CH=16)", "BossWN-standard.nam"),
    ("WaveNet Lite (CH=12)", "EVH-5150-Lite.nam"),
    ("WaveNet Feather (CH=8)", "BossWN-feather.nam"),
    ("WaveNet Nano (CH=4)", "BossWN-nano.nam"),
    ("WaveNet A1 Standard (Official)", "wavenet_a1_standard.nam"),
    ("WaveNet Official (CH=3 free geom)", "wavenet_official.nam"),
    ("LSTM 1×16", "BossLSTM-1x16.nam"),
    ("LSTM 2×8", "BossLSTM-2x8.nam"),
    ("LSTM Official", "lstm.nam"),
    ("A2-Full (CH=8)", "wavenet_a2_full.nam"),
    ("A2-Lite (CH=3)", "wavenet_a2_lite.nam"),
    ("Condition DSP (CH=3, cond=3)", "wavenet_condition_dsp.nam"),
    (
        "Condition DSP LSTM (CH=3, cond=3, LSTM)",
        "wavenet_condition_lstm.nam",
    ),
    ("SlimmableContainer A2 Example (CH=3→6)", "a2_example.nam"),
    ("APP EVH Stealth 100", "APP-EVH-Stealth100-Dialled-xSTD.nam"),
    ("Boss BD-2 H2O Mod", "Boss BD-2 H2O Mod T-12_00 G-12_00.nam"),
    (
        "SLAMMIN MARSHALL J45",
        "SLAMMIN_MARSHALL_J45_VN9_TREBLEBOOSTER_P4_C.nam",
    ),
    ("WaveNetDyn Free-Shape (CH=7/4)", "wavenet_dyn_free.nam"),
    ("LSTM-Dyn 1×7", "lstm_dyn_test.nam"),
    ("ConvNet Test (CH=8, 6 blocks)", "convnet_test.nam"),
    (
        "WaveNet A2 Max (CH=4, cond=8, FiLM, head1x1)",
        "wavenet_a2_max.nam",
    ),
    ("A2 Dynamic Gated (CH=8)", "a2_dynamic_gated_ch8.nam"),
    ("A2 Dynamic Blended (CH=3)", "a2_dynamic_blended_ch3.nam"),
    ("A2-FiLM Lite (CH=3)", "wavenet_a2_film_lite.nam"),
    ("A2-FiLM Full (CH=8)", "wavenet_a2_film_full.nam"),
    (
        "A2-FiLM Chaos Stress (CH=3)",
        "wavenet_a2_film_chaos_stress.nam",
    ),
    (
        "A2-FiLM InputMixinPre (CH=3)",
        "wavenet_a2_film_input_mixin_pre.nam",
    ),
    ("Linear FFT RF=320", "linear_fft_rf320.nam"),
    ("Linear FFT RF=2048", "linear_fft_rf2048.nam"),
    ("Linear FFT RF=4096", "linear_fft_rf4096.nam"),
    ("Linear FFT RF=8192", "linear_fft_rf8192.nam"),
    ("LSTM 1×10 (uncat.)", "lstm_1x10.nam"),
    ("LSTM 2×24 (uncat.)", "lstm_2x24.nam"),
    ("LSTM 3×8", "lstm_3x8.nam"),
    ("ConvNet No BatchNorm", "convnet_nobn.nam"),
    ("ConvNet ReLU", "convnet_relu.nam"),
    ("ConvNet SiLU", "convnet_silu.nam"),
    ("Linear No Bias", "linear_nobias.nam"),
    (
        "WaveNet A1 Secondary Activation Rejection",
        "wavenet_a1_secondary_act.nam",
    ),
];

/// Resolves a golden-catalog label to its fixture file, if registered.
pub fn resolve_fixture_by_label(label: &str) -> Option<&'static str> {
    FIXTURE_LABEL_TABLE
        .iter()
        .find(|(catalog_label, _)| *catalog_label == label)
        .map(|(_, fixture)| *fixture)
}

/// One explicit benchmark entry of `benches/regression_gate.rs`.
///
/// The struct keeps the `4.0.0` public layout (`bench_label`, `contract_id`,
/// `fixture`) so downstream literal construction keeps compiling; the
/// report-only metadata added in `4.1.0` is exposed through the
/// [`display_label`](Self::display_label) and [`is_micro_batch`](Self::is_micro_batch)
/// accessor methods instead of new public fields, which would break struct
/// literals in downstream crates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RtBenchEntry {
    /// Criterion `bench_function` label of `benches/regression_gate.rs`.
    pub bench_label: &'static str,
    /// Canonical performance id of `docs/quality-contract_*.json` (identical to
    /// the bench label since the legacy-id rename — the resolver remains the
    /// explicit registry consulted by the verify engine).
    pub contract_id: &'static str,
    /// Model fixture file loaded by the bench (`None` for synthetic/DSP-only benches).
    pub fixture: Option<&'static str>,
}

impl RtBenchEntry {
    /// Human-readable display label for contracts and dashboard tables.
    pub fn display_label(&self) -> &'static str {
        RT_BENCH_METADATA
            .iter()
            .find(|(contract_id, _, _)| *contract_id == self.contract_id)
            .map(|(_, display_label, _)| *display_label)
            .unwrap_or(self.contract_id)
    }

    /// Whether the Criterion bench batches `DSP_MICRO_BATCH` blocks per sample.
    pub fn is_micro_batch(&self) -> bool {
        RT_BENCH_METADATA
            .iter()
            .find(|(contract_id, _, _)| *contract_id == self.contract_id)
            .map(|(_, _, is_micro_batch)| *is_micro_batch)
            .unwrap_or(false)
    }
}

/// Report-only metadata for [`RT_BENCH_TABLE`], keyed by `contract_id`.
/// Kept out of the public struct so adding/changing report metadata never
/// breaks downstream struct literals.
const RT_BENCH_METADATA: &[(&str, &str, bool)] = &[
    ("RT_WaveNet_Std_CH16", "WaveNet Standard CH16", false),
    (
        "RT_WaveNet_Std_CH16_FastAct",
        "WaveNet Std CH16 (Fast Act)",
        false,
    ),
    ("RT_WaveNet_Lite_CH12", "WaveNet Lite CH12", false),
    ("RT_WaveNet_Nano_CH4", "WaveNet Nano CH4", false),
    ("RT_A2_Full_CH8", "A2 Full CH8", false),
    ("RT_A2_Lite_CH3", "A2 Lite CH3", false),
    ("RT_A2_FiLM_Full_CH8", "A2 FiLM Full CH8", false),
    ("RT_LSTM_1x16", "LSTM 1x16", false),
    ("RT_LSTM_2x24", "LSTM 2x24", false),
    ("RT_Linear_Direct_RF4", "Linear RF=4 Direct", true),
    ("RT_Linear_Fft_RF2048", "Linear FFT RF=2048", false),
    ("RT_ConvNet", "ConvNet", false),
    ("RT_WaveNet_ConditionDsp", "WaveNet Condition DSP", false),
    ("RT_WaveNet_Dyn_Free", "WaveNet Dyn Free", false),
    ("RT_LSTM_Dyn_1x7", "LSTM Dyn 1x7", false),
    ("RT_A2_Dyn_Gated_CH8", "A2 Dyn Gated CH8", false),
    ("RT_A2_Dyn_Blended_CH3", "A2 Dyn Blended CH3", false),
    ("RT_A2_Max_CH4", "A2 Max CH4", false),
    ("RT_Container_Slimmable_A2", "Container Slimmable A2", false),
    ("RT_Sequential_Chain", "Sequential Linear+WaveNet", false),
    (
        "RT_DSP_Resampler_44k1_to_48k",
        "DSP Resampler 44.1k->48k",
        true,
    ),
    (
        "RT_DSP_Resampler_96k_to_48k",
        "DSP Resampler 96k->48k",
        true,
    ),
    ("RT_DSP_CabSim_IR_Medium", "DSP CabSim IR Medium", true),
    (
        "RT_DSP_Pipeline_DualMono_CabSim",
        "DSP Pipeline DualMono+CabSim",
        false,
    ),
    ("RT_DSP_Pipeline_HQ_4xOS", "DSP Pipeline HQ (4x OS)", false),
    (
        "RT_DSP_Pipeline_AdaptiveOn",
        "DSP Pipeline (Adaptive On)",
        false,
    ),
];

/// Explicit `RT_*` table of `benches/regression_gate.rs` — the canonical
/// source of truth for `nam_perf_gate`, Criterion latency extraction,
/// contract initialization, and dashboard rendering.
pub static RT_BENCH_TABLE: &[RtBenchEntry] = &[
    RtBenchEntry {
        bench_label: "RT_WaveNet_Std_CH16",
        contract_id: "RT_WaveNet_Std_CH16",
        fixture: Some("BossWN-standard.nam"),
    },
    RtBenchEntry {
        bench_label: "RT_WaveNet_Std_CH16_FastAct",
        contract_id: "RT_WaveNet_Std_CH16_FastAct",
        fixture: Some("BossWN-standard.nam"),
    },
    RtBenchEntry {
        bench_label: "RT_WaveNet_Lite_CH12",
        contract_id: "RT_WaveNet_Lite_CH12",
        fixture: Some("BossWN-lite.nam"),
    },
    RtBenchEntry {
        bench_label: "RT_WaveNet_Nano_CH4",
        contract_id: "RT_WaveNet_Nano_CH4",
        fixture: Some("BossWN-nano.nam"),
    },
    RtBenchEntry {
        bench_label: "RT_A2_Full_CH8",
        contract_id: "RT_A2_Full_CH8",
        fixture: Some("wavenet_a2_full.nam"),
    },
    RtBenchEntry {
        bench_label: "RT_A2_Lite_CH3",
        contract_id: "RT_A2_Lite_CH3",
        fixture: Some("wavenet_a2_lite.nam"),
    },
    RtBenchEntry {
        bench_label: "RT_A2_FiLM_Full_CH8",
        contract_id: "RT_A2_FiLM_Full_CH8",
        fixture: Some("wavenet_a2_film_full.nam"),
    },
    RtBenchEntry {
        bench_label: "RT_LSTM_1x16",
        contract_id: "RT_LSTM_1x16",
        fixture: Some("BossLSTM-1x16.nam"),
    },
    RtBenchEntry {
        bench_label: "RT_LSTM_2x24",
        contract_id: "RT_LSTM_2x24",
        fixture: Some("lstm_2x24.nam"),
    },
    RtBenchEntry {
        bench_label: "RT_Linear_Direct_RF4",
        contract_id: "RT_Linear_Direct_RF4",
        fixture: Some("linear_test.nam"),
    },
    RtBenchEntry {
        bench_label: "RT_Linear_Fft_RF2048",
        contract_id: "RT_Linear_Fft_RF2048",
        fixture: None,
    },
    RtBenchEntry {
        bench_label: "RT_ConvNet",
        contract_id: "RT_ConvNet",
        fixture: Some("convnet_test.nam"),
    },
    RtBenchEntry {
        bench_label: "RT_WaveNet_ConditionDsp",
        contract_id: "RT_WaveNet_ConditionDsp",
        fixture: Some("wavenet_condition_dsp.nam"),
    },
    RtBenchEntry {
        bench_label: "RT_WaveNet_Dyn_Free",
        contract_id: "RT_WaveNet_Dyn_Free",
        fixture: Some("wavenet_dyn_free.nam"),
    },
    RtBenchEntry {
        bench_label: "RT_LSTM_Dyn_1x7",
        contract_id: "RT_LSTM_Dyn_1x7",
        fixture: Some("lstm_dyn_test.nam"),
    },
    RtBenchEntry {
        bench_label: "RT_A2_Dyn_Gated_CH8",
        contract_id: "RT_A2_Dyn_Gated_CH8",
        fixture: Some("a2_dynamic_gated_ch8.nam"),
    },
    RtBenchEntry {
        bench_label: "RT_A2_Dyn_Blended_CH3",
        contract_id: "RT_A2_Dyn_Blended_CH3",
        fixture: Some("a2_dynamic_blended_ch3.nam"),
    },
    RtBenchEntry {
        bench_label: "RT_A2_Max_CH4",
        contract_id: "RT_A2_Max_CH4",
        fixture: Some("wavenet_a2_max.nam"),
    },
    RtBenchEntry {
        bench_label: "RT_Container_Slimmable_A2",
        contract_id: "RT_Container_Slimmable_A2",
        fixture: Some("a2_example.nam"),
    },
    RtBenchEntry {
        bench_label: "RT_Sequential_Chain",
        contract_id: "RT_Sequential_Chain",
        fixture: Some("sequential_linear_wavenet.nam"),
    },
    RtBenchEntry {
        bench_label: "RT_DSP_Resampler_44k1_to_48k",
        contract_id: "RT_DSP_Resampler_44k1_to_48k",
        fixture: None,
    },
    RtBenchEntry {
        bench_label: "RT_DSP_Resampler_96k_to_48k",
        contract_id: "RT_DSP_Resampler_96k_to_48k",
        fixture: None,
    },
    RtBenchEntry {
        bench_label: "RT_DSP_CabSim_IR_Medium",
        contract_id: "RT_DSP_CabSim_IR_Medium",
        fixture: None,
    },
    RtBenchEntry {
        bench_label: "RT_DSP_Pipeline_DualMono_CabSim",
        contract_id: "RT_DSP_Pipeline_DualMono_CabSim",
        fixture: Some("BossWN-standard.nam"),
    },
    RtBenchEntry {
        bench_label: "RT_DSP_Pipeline_HQ_4xOS",
        contract_id: "RT_DSP_Pipeline_HQ_4xOS",
        fixture: None,
    },
    RtBenchEntry {
        bench_label: "RT_DSP_Pipeline_AdaptiveOn",
        contract_id: "RT_DSP_Pipeline_AdaptiveOn",
        fixture: Some("BossWN-standard.nam"),
    },
];

/// Canonical fidelity entry specification for initializing new quality contracts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CanonicalFidelitySpec {
    /// Stable machine-readable contract id.
    pub id: &'static str,
    /// Human-readable metric label emitted by the test harness.
    pub label: &'static str,
    /// Whether absence is permitted (`optional` fixture).
    pub optional: bool,
    /// Whether an `esr_f64` baseline is expected (including proxy joins).
    pub expects_f64_oracle: bool,
}

/// Non-redundant canonical fidelity roster shared across platform contracts.
pub static CANONICAL_FIDELITY_SPECS: &[CanonicalFidelitySpec] = &[
    CanonicalFidelitySpec {
        id: "bosslstm-1x16@48000:live",
        label: "BossLSTM-1x16 @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "bosslstm-2x8@48000:live",
        label: "BossLSTM-2x8 @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "bosswn-feather@48000:live",
        label: "BossWN-feather @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "bosswn-nano@48000:live",
        label: "BossWN-nano @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "bosswn-standard@48000:live",
        label: "BossWN-standard @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "convnet-test@48000:live",
        label: "ConvNet Test @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "evh-5150-lite@48000:live",
        label: "EVH-5150-Lite @48000 Live",
        optional: true,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "lstm-dyn-1x7@48000:live",
        label: "LSTM-Dyn 1×7 (dynamic path) C++ cross-reference @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "linear-fft-rf2048@48000",
        label: "Linear FFT RF=2048 (C++ golden) @48000",
        optional: false,
        expects_f64_oracle: false,
    },
    CanonicalFidelitySpec {
        id: "linear-fft-rf8192@48000",
        label: "Linear FFT RF=8192 (C++ golden) @48000",
        optional: false,
        expects_f64_oracle: false,
    },
    CanonicalFidelitySpec {
        id: "slim-a2-example@48000:live",
        label: "SlimmableContainer A2 Example (CH=3→6) C++ cross-reference @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "wavenet-a2-dyn-blended@48000:live",
        label: "WaveNet A2 Dynamic Blended (CH=3, blended layers 2/23) C++ cross-reference @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "wavenet-a2-dyn-gated@48000:live",
        label: "WaveNet A2 Dynamic Gated (CH=8, gated layers 3/23) C++ cross-reference @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "wavenet-a2-film-chaos@48000:live",
        label: "WaveNet A2-FiLM Chaos Stress (CH=3, FiLM active) C++ cross-reference @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "wavenet-a2-film-full@48000:live",
        label: "WaveNet A2-FiLM-Full (CH=8, FiLM active) C++ cross-reference @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "wavenet-a2-film-input-mixin-pre@48000:live",
        label: "WaveNet A2-FiLM-InputMixinPre (CH=3, input_mixin_pre_film) C++ cross-reference @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "wavenet-a2-film-lite@48000:live",
        label: "WaveNet A2-FiLM-Lite (CH=3, FiLM active) C++ cross-reference @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "wavenet-a2-full@48000:live",
        label: "WaveNet A2-Full (CH=8) C++ cross-reference @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "wavenet-a2-lite@48000:live",
        label: "WaveNet A2-Lite (CH=3) C++ cross-reference @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "wavenet-a2-max@48000:live",
        label: "WaveNet A2 Max (CH=4, cond=8, FiLM, head1x1) C++ cross-reference @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "wavenet-condition-dsp@48000:live",
        label: "WaveNet Condition DSP (CH=3, cond=3, dynamic path) C++ cross-reference @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "wavenet-official@48000:live",
        label: "WaveNet Official (CH=3, dynamic path) C++ cross-reference @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "wavenetdyn-free-shape@48000:live",
        label: "WaveNetDyn Free-Shape (CH=7→4, dynamic path) C++ cross-reference @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "convnet-nobn@48000:live",
        label: "convnet_nobn @48000 Live",
        optional: false,
        expects_f64_oracle: false,
    },
    CanonicalFidelitySpec {
        id: "convnet-relu@48000:live",
        label: "convnet_relu @48000 Live",
        optional: false,
        expects_f64_oracle: false,
    },
    CanonicalFidelitySpec {
        id: "convnet-silu@48000:live",
        label: "convnet_silu @48000 Live",
        optional: false,
        expects_f64_oracle: false,
    },
    CanonicalFidelitySpec {
        id: "linear-nobias@48000:live",
        label: "linear_nobias @48000 Live",
        optional: false,
        expects_f64_oracle: false,
    },
    CanonicalFidelitySpec {
        id: "lstm-official@48000:live",
        label: "lstm (Official) @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "lstm-1x10@48000:live",
        label: "lstm_1x10 @48000 Live",
        optional: false,
        expects_f64_oracle: false,
    },
    CanonicalFidelitySpec {
        id: "lstm-2x24@48000:live",
        label: "lstm_2x24 @48000 Live",
        optional: false,
        expects_f64_oracle: false,
    },
    CanonicalFidelitySpec {
        id: "lstm-3x8@48000:live",
        label: "lstm_3x8 @48000 Live",
        optional: false,
        expects_f64_oracle: false,
    },
    CanonicalFidelitySpec {
        id: "wavenet-a1-standard@48000:live",
        label: "wavenet_a1_standard (Official) @48000 Live",
        optional: false,
        expects_f64_oracle: true,
    },
    CanonicalFidelitySpec {
        id: "quick-a2-full-v2@48000:live",
        label: "Quick A2-Full v2 @48000 Live",
        optional: false,
        expects_f64_oracle: false,
    },
    CanonicalFidelitySpec {
        id: "quick-slim-a2-v2@48000:live",
        label: "Quick SlimmableContainer A2 Example v2 @48000 Live",
        optional: false,
        expects_f64_oracle: false,
    },
    CanonicalFidelitySpec {
        id: "quick-wavenet-std-v2@48000:live",
        label: "Quick WaveNet Standard v2 @48000 Live",
        optional: false,
        expects_f64_oracle: false,
    },
];

/// Resolves a Criterion bench label of `regression_gate.rs` to its canonical
/// contract performance id. Since the legacy-id rename in
/// `docs/quality-contract_x86_zen3_laptop.json` (contract ids now equal the bench labels),
/// this is an identity projection over `RT_BENCH_TABLE`; it is kept as the
/// single join point for the verify engine so future label divergences stay
/// one-table fixes.
pub fn resolve_rt_contract_id(bench_label: &str) -> Option<&'static str> {
    RT_BENCH_TABLE
        .iter()
        .find(|entry| entry.bench_label == bench_label)
        .map(|entry| entry.contract_id)
}

/// Contract fidelity-label family → f64-oracle fixture projection.
///
/// Port of the legacy bash `ESR_F64_MODEL_MAP` of the pre-`nam_quality`
/// `verify_contract` (removed in the S2 refactor, which lost the `esr_f64`
/// join). The key is the *family* part of a contract fidelity label — the
/// label minus the ` @<rate> Live` suffix (e.g. `BossWN-standard` of
/// `BossWN-standard @48000 Live`); the value is the fixture file whose
/// prewarm-paired ESR the `reference_oracle_f64` phase measures. The ingest
/// joins that value onto the fidelity record as `esr_f64`, restoring the
/// verify key that `verify_contract` reads.
///
/// Guarded by `f64_oracle_fixture_table_covers_every_contract_esr_f64_entry`
/// against `docs/quality-contract_x86_zen3_laptop.json`, so it can never silently drift from
/// the contract.
pub static F64_ORACLE_FIXTURE_TABLE: &[(&str, &str)] = &[
    ("BossWN-standard", "BossWN-standard.nam"),
    ("BossWN-feather", "BossWN-feather.nam"),
    ("BossWN-nano", "BossWN-nano.nam"),
    ("EVH-5150-Lite", "EVH-5150-Lite.nam"),
    ("wavenet_a1_standard (Official)", "wavenet_a1_standard.nam"),
    (
        "WaveNet Condition DSP (CH=3, cond=3, dynamic path) C++ cross-reference",
        "wavenet_condition_dsp.nam",
    ),
    (
        "WaveNet Official (CH=3, dynamic path) C++ cross-reference",
        "wavenet_official.nam",
    ),
    (
        "WaveNetDyn Free-Shape (CH=7→4, dynamic path) C++ cross-reference",
        "wavenet_dyn_free.nam",
    ),
    ("BossLSTM-1x16", "BossLSTM-1x16.nam"),
    ("BossLSTM-2x8", "BossLSTM-2x8.nam"),
    ("lstm (Official)", "lstm.nam"),
    (
        "LSTM-Dyn 1×7 (dynamic path) C++ cross-reference",
        "lstm_dyn_test.nam",
    ),
    (
        "WaveNet A2-Full (CH=8) C++ cross-reference",
        "wavenet_a2_full.nam",
    ),
    (
        "WaveNet A2-Lite (CH=3) C++ cross-reference",
        "wavenet_a2_lite.nam",
    ),
    (
        "Container A2-Full (CH=8) C++ cross-reference",
        "wavenet_a2_full.nam",
    ),
    (
        "Container A2-Lite (CH=3) C++ cross-reference",
        "wavenet_a2_lite.nam",
    ),
    (
        "Container File A2-Lite (CH=3) C++ cross-reference",
        "wavenet_a2_lite.nam",
    ),
    (
        "Container File A2-Full (CH=8) C++ cross-reference",
        "wavenet_a2_full.nam",
    ),
    (
        "SlimmableContainer A2 Example (CH=3→6) C++ cross-reference",
        // Deliberate: the contract's `esr_f64` baselines for the
        // SlimmableContainer A2 Example and the A2-Lite family are IDENTICAL
        // (1.82e-14) — the legacy bash `ESR_F64_MODEL_MAP` used the A2-Lite
        // fixture for this family, and `--save` recorded its value. The
        // golden catalog's `a2_example.nam` is a different fixture (CH=8)
        // that the f64-oracle phase does not measure.
        "wavenet_a2_lite.nam",
    ),
    (
        "WaveNet A2 Dynamic Gated (CH=8, gated layers 3/23) C++ cross-reference",
        "a2_dynamic_gated_ch8.nam",
    ),
    (
        "WaveNet A2 Dynamic Blended (CH=3, blended layers 2/23) C++ cross-reference",
        "a2_dynamic_blended_ch3.nam",
    ),
    (
        "WaveNet A2-FiLM-Lite (CH=3, FiLM active) C++ cross-reference",
        "wavenet_a2_film_lite.nam",
    ),
    (
        "WaveNet A2-FiLM Chaos Stress (CH=3, FiLM active) C++ cross-reference",
        "wavenet_a2_film_chaos_stress.nam",
    ),
    (
        "WaveNet A2-FiLM-Full (CH=8, FiLM active) C++ cross-reference",
        "wavenet_a2_film_full.nam",
    ),
    (
        "WaveNet A2-FiLM-InputMixinPre (CH=3, input_mixin_pre_film) C++ cross-reference",
        "wavenet_a2_film_input_mixin_pre.nam",
    ),
    (
        "WaveNet A2 Max (CH=4, cond=8, FiLM, head1x1) C++ cross-reference",
        "wavenet_a2_max.nam",
    ),
    ("ConvNet Test", "convnet_test.nam"),
    ("Quick LSTM 1×16", "BossLSTM-1x16.nam"),
    ("Quick WaveNet CH16", "BossWN-standard.nam"),
    ("Quick A2-Full", "wavenet_a2_full.nam"),
];

/// Returns whether the f64-oracle fixture for `family` is a **substitute** for
/// the model actually measured by the fidelity contract.
///
/// Container families have no independent f64 reference in the oracle; their
/// `esr_f64` value comes from an A2 fixture. That value describes the
/// substitute fixture, not the container, and must never be presented as a
/// container f64 measurement.
pub fn f64_oracle_fixture_is_substitute(family: &str) -> bool {
    family.starts_with("Container ")
        || family.starts_with("Container File ")
        || family.starts_with("SlimmableContainer")
}

/// Family part of a contract fidelity label — everything before the
/// ` @<rate> Live` suffix (v1 golden, v2 golden and cpp-parity shapes all
/// end with ` @… Live`). Labels without the suffix resolve to themselves.
pub fn fidelity_label_family(label: &str) -> &str {
    label
        .split_once(" @")
        .map(|(family, _)| family)
        .unwrap_or(label)
}

/// Resolves the family part of a contract fidelity label to the f64-oracle
/// fixture file that measures its prewarm-paired ESR.
pub fn resolve_f64_oracle_fixture(family: &str) -> Option<&'static str> {
    F64_ORACLE_FIXTURE_TABLE
        .iter()
        .find(|(label_family, _)| *label_family == family)
        .map(|(_, fixture)| *fixture)
}

/// Resolves a Criterion bench label to the fixture file it loads.
///
/// Returns `None` for DSP-infrastructure benches, which exercise components
/// instead of model fixtures.
pub fn resolve_rt_fixture(bench_label: &str) -> Option<&'static str> {
    RT_BENCH_TABLE
        .iter()
        .find(|entry| entry.bench_label == bench_label)
        .and_then(|entry| entry.fixture)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// v4.0.0 literal construction must keep compiling: the public
    /// `RtBenchEntry` layout is frozen at `{ bench_label, contract_id, fixture }`.
    #[test]
    fn rt_bench_entry_v400_literal_layout_compiles() {
        const ENTRY: RtBenchEntry = RtBenchEntry {
            bench_label: "RT_Example",
            contract_id: "RT_Example",
            fixture: None,
        };
        assert_eq!(ENTRY.bench_label, "RT_Example");
        assert_eq!(ENTRY.display_label(), "RT_Example");
        assert!(!ENTRY.is_micro_batch());
    }

    /// Every table entry must have report metadata and vice versa.
    #[test]
    fn rt_bench_metadata_covers_table_exactly() {
        for entry in RT_BENCH_TABLE {
            assert!(
                RT_BENCH_METADATA
                    .iter()
                    .any(|(id, _, _)| *id == entry.contract_id),
                "missing metadata for {}",
                entry.contract_id
            );
        }
        for (id, _, _) in RT_BENCH_METADATA {
            assert!(
                RT_BENCH_TABLE.iter().any(|e| e.contract_id == *id),
                "metadata for unknown contract_id {id}"
            );
        }
    }
}
