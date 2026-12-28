<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
-->

# Fixture Governance & Golden Vector Reference - NeuralAmpModeler-rs

This document establishes the fixture supply chain, catalog governance, and ground-truth references for the `NeuralAmpModeler-rs` engine. It details how test vectors, model weights, impulse responses, and numerical anchors are generated, resolved, validated, and kept synchronized with upstream implementations.

---

## 1. Architectural Scope & Canonical Source of Truth

The original documentation and behavioral baseline of any neural architecture is its executable code. `NeuralAmpModeler-rs` anchors its numerical validation to upstream reference engines:

- **Primary C++ Inference Reference:** [NeuralAmpModelerCore](https://github.com/sdatkinson/NeuralAmpModelerCore) (Steven Atkinson). Canonical engine that trains and exports `.nam` models. Its CLI `render` tool generates the baseline golden vector outputs.
- **Upstream Impulse Response Reference:** [NeuralAmpModelerPlugin](https://github.com/sdatkinson/NeuralAmpModelerPlugin). Provides `dsp::ImpulseResponse` (from the `AudioDSPTools` submodule) for cabsim cross-validation.
- **Pinned Upstream Versions:** Tracked in [`variables.env`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/variables.env) (`NAM_CORE_COMMIT`, `NAM_CORE_TAG`, `NAM_PLUGIN_COMMIT`, `NAM_PLUGIN_TAG`). Sourced by all setup and generation scripts.
- **Repo-Local Vendor Mirrors:** Pinned mirrors live under the gitignored `third-party/` directory at the subproject root:
  - `third-party/NeuralAmpModelerCore/` (~143 MB): C++ render engine and reference models.
  - `third-party/NeuralAmpModelerPlugin/` (~164 MB): C++ cabsim impulse response engine.
  - `third-party/community_models/`: Optional symlink/directory to private non-distributable community models.
  - `build/namcore_render/` (~6 MB): Local CMake build artifacts for the C++ render tools.
- **Environment Overrides:** In Rust tests (`src/testing/fixtures.rs`), paths default to subproject-local roots and can be overridden via `NAM_THIRD_PARTY_DIR`, `NAM_CORE_DIR`, and `NAM_PLUGIN_DIR`. In shell scripts, `utils/setup-third-party.sh` honors `NAM_COMMUNITY_MODELS_SRC` (plus `VARIABLES_ENV`) relative to `THIRD_PARTY_DIR` in `utils/_lib.sh`, while `tests/fixtures/golden_gen_build.sh` honors `NAM_CORE_DIR` and `NAM_PLUGIN_DIR`.

Populate or refresh the vendor mirrors via:

```bash
./utils/setup-third-party.sh
```

---

## 2. Directory Layout & Model Resolution Protocol

### Directory Layout

```text
NeuralAmpModeler-rs/
├── tests/fixtures/
│   ├── models/                    # Version-controlled models (.nam, mocks)
│   ├── models-nondist/            # Local non-distributable models (gitignored)
│   ├── f64_anchors/               # Ground-truth f64 reference vectors
│   ├── state_compat/              # Serialized state compatibility fixtures
│   ├── dumps_a2_max/              # Forensic A2-Max intermediate activations (manifest.json, capture_meta.txt)
│   ├── scripts/                   # Specialized Python/NumPy reference generators
│   ├── .golden_manifest.sha256    # SHA-256 freshness integrity manifest
│   ├── .golden_attest             # Audited generator provenance attestation manifest
│   ├── render_ir.cpp              # C++ AudioDSPTools ImpulseResponse renderer
│   ├── render_multichannel.cpp    # C++ multichannel & in-place NAMCore renderer
│   ├── golden_*.bin               # Pre-committed golden vectors (v1 and v2)
│   └── stress_signal*.wav         # Deterministic multi-component stimulus signals
└── third-party/
    └── community_models/          # Optional symlink to private community model store
```

### Model Resolution Order

Model resolution is aligned between the Rust test harness ([`src/testing/fixtures.rs::model_path()`](../src/testing/fixtures.rs)) and the shell generation pipeline (`resolve_nam_model()` in [`tests/fixtures/golden_gen_build.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/fixtures/golden_gen_build.sh)) (with `NAM_THIRD_PARTY_DIR` honored at step 2 by the Rust harness, while `golden_gen_build.sh` resolves relative to `THIRD_PARTY_DIR` in `utils/_lib.sh`):

| Step  | Location                                   | Environment Variable                 | Distribution Status           |
|:----- |:------------------------------------------ |:------------------------------------ |:----------------------------- |
| **1** | `$NAM_MODELS_DIR/<filename>`               | `NAM_MODELS_DIR`                     | Explicit override             |
| **2** | `third-party/community_models/<filename>`  | `NAM_THIRD_PARTY_DIR` (Rust harness) | Private archive (symlink)     |
| **3** | `tests/fixtures/models-nondist/<filename>` | —                                    | Local non-distributable       |
| **4** | `tests/fixtures/models/<filename>`         | —                                    | Version-controlled repository |

### Distribution Contract (Published Crate)

Fixtures are **not redistributed** in the published crate package. The `include` list in [`Cargo.toml`](../Cargo.toml) retains `benches/`, `examples/`, `src/testing/`, and `docs/*.md`, while excluding `tests/` and `third-party/` so that zero entries under either directory appear in the packaged archive (`cargo package --list`). Redistribution is omitted because the full fixture tree (~150 MB) combines CC0/permissive models with non-distributable community captures (see the provenance registry below). No asset is copied mechanically from `third-party/`.

Consumer-facing contract:

- **Examples (`load_model`, `offline_render`, `inspect_model`):** A model path must be supplied explicitly on the command line. With no path and no local checkout fixture, `load_model` and `offline_render` print usage and exit with code `1`; they never report success or invent a fallback path. The fixture-free examples (`synthetic_model`, `cabsim`, `math_activations`, `diagnostics`, `streaming_partial`) run without any file on disk.
- **Benchmarks (`benches/common.rs`):** A repository checkout resolves models under `tests/fixtures/models*` and `third-party/community_models`. An external consumer must point the harness variables `NAM_MODELS_DIR` and/or `NAM_FIXTURES_DIR` at a fixture root; an absent file is reported on `stderr` and the benchmark skips instead of passing silently. `load_and_prewarm_required` panics with the searched path for regression gates that prohibit absence. `inference_bench` and `regression_gate` declare `required-features = ["testing"]` because they import the `testing` module; build them with `cargo bench --features testing --bench <name>`.
- **Library test utilities ([`src/testing/fixtures.rs`](../src/testing/fixtures.rs), `testing` feature):** The consumer supplies `NAM_MODELS_DIR`, `NAM_THIRD_PARTY_DIR`, and, when needed, the read-only vendor overrides `NAM_CORE_DIR` and `NAM_PLUGIN_DIR`. Required fixtures fail with `MissingModelFixture`; optional ones emit a typed skip.
- **Packaging verification:** Validated continuously by [`utils/consumer-smoke.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/consumer-smoke.sh) via `cargo package` and isolated `.crate` extraction into `${TMPDIR:-/tmp}` (consumer target/feature matrix, host link, and packaged examples).

### Skip Semantics & Honest Gating

- **Optional Models:** Non-distributable captures (e.g. `EVH-5150-Lite.nam`) are skipped gracefully (`[STATUS] SKIP_CAPABILITY`) if and only if the file is absent in **all** four search paths.
- **Fail-Closed Execution:** If a model file is located in any search path, validation runs fail-closed. Tests must pass calibrated thresholds or fail hard; silent skipping of present fixtures is prohibited.
- **Golden Artifacts:** Golden `.bin` files contain computed float32 activations, not model weights, and are committed to git to enable standalone `cargo test` execution without C++ build dependencies.

### Model Inspection & Manifest Tooling

The CLI tool [`utils/check-model.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/check-model.sh) (backed by [`examples/inspect_model.rs`](../examples/inspect_model.rs)) inspects model data, validates architectural topology, inspects input/output levels (dBu, loudness dB), and generates machine-readable catalogs:

```bash
# Inspect a model interactively:
./utils/check-model.sh tests/fixtures/models/BossWN-standard.nam

# Generate or update manifest.json for a collection of models:
./utils/check-model.sh --manifest tests/fixtures/models/*.nam > tests/fixtures/models/manifest.json
```

**Peek equivalence.** The host-neutral [`loader::peek_metadata`](../src/loader/peek.rs) API extracts the `metadata` object without materializing weights. Its unit suite (`src/loader/peek_test.rs`) asserts 100 % equivalence with `parse_nam_json` over **every** loadable `tests/fixtures/models/*.nam`, plus a `.namb` encode→peek round-trip and a property test where a `"metadata"` literal is embedded inside a string value. Any change to the metadata schema must keep that equivalence green before the fixture set can be trusted.

---

## 3. Model Inventory & Provenance Registry

The single source of truth for model identities and architectural categorization is [`src/testing/catalog/models.rs::MODEL_CATALOG`](../src/testing/catalog/models.rs) (51 unique SHA-256 identities) and `reference_architectures()` ([`ArchitectureFamily`](../src/testing/catalog/architectures.rs)).

### Model Provenance & Classification

| Model File                                                  | Nature               | Architecture & Topology                 | License & Provenance                                  | Purpose in Engine Validation                                                            |
|:----------------------------------------------------------- |:-------------------- |:--------------------------------------- |:----------------------------------------------------- |:--------------------------------------------------------------------------------------- |
| `wavenet_a1_standard.nam`                                   | Official Real        | WaveNet A1 (CH=16, K=3, HEAD=8, 20L)    | CC0 / S. Atkinson                                     | V1 and V2 multi-SR baseline; canonical A1 architecture.                                 |
| `wavenet.nam` (alias `wavenet_official.nam`)                | Official Real        | WaveNet (CH=3, K=3, free geom)          | CC0 / S. Atkinson                                     | V1/V2 golden tests; dynamic path clone determinism.                                     |
| `lstm.nam`                                                  | Official Real        | LSTM (1 layer, H=3)                     | CC0 / S. Atkinson                                     | Official LSTM sample; V1/V2 golden and live C++ parity.                                 |
| `wavenet_condition_dsp.nam`                                 | Official Real        | WaveNet (CH=3, cond=3 FiLM + DSP)       | CC0 / S. Atkinson                                     | FiLM dynamic path with post-FiLM DSP conditioning.                                      |
| `wavenet_condition_lstm.nam`                                | Synthetic            | WaveNet-Dynamic (CH=3, LSTM cond_dsp)   | Apache-2.0 / `generate_a2_fixtures.py`                | Concordant-rejection probe: LSTM conditioner emits 1 != `condition_size` 3 (Known Gap). |
| `BossWN-standard.nam`                                       | Community Real       | WaveNet (CH=16, K=3, 20L)               | Permissive / Boss Waza TAE                            | Full-scale WaveNet; V1/V2 golden and zero-allocation gates.                             |
| `BossWN-feather.nam`                                        | Community Real       | WaveNet (CH=8, K=3, 20L)                | Permissive / Boss Waza TAE                            | Medium-scale WaveNet; V1/V2 golden multi-SR validation.                                 |
| `BossWN-nano.nam`                                           | Community Real       | WaveNet (CH=4, K=3, 20L)                | Permissive / Boss Waza TAE                            | Compact WaveNet; V1/V2 golden multi-SR validation.                                      |
| `BossLSTM-1x16.nam`                                         | Community Real       | LSTM (1 layer, H=16)                    | Permissive / Boss Waza TAE                            | Real amp weights; V1/V2 multi-SR recurrent validation.                                  |
| `BossLSTM-2x8.nam`                                          | Community Real       | LSTM (2 layers, H=8)                    | Permissive / Boss Waza TAE                            | Multi-layer LSTM; V1/V2 multi-SR weight layout tests.                                   |
| `EVH-5150-Lite.nam`                                         | Community Real       | WaveNet Lite (CH=12, K=3, 20L)          | Non-distributable community                           | Real WaveNet Lite capture; replaces obsolete synthetic fixture.                         |
| `BossWN-lite.nam`                                           | Synthetic (obsolete) | WaveNet Lite (CH=12, K=3)               | Apache-2.0 / legacy generator                         | Superseded by `EVH-5150-Lite.nam`; retained for catalog identity only.                  |
| `APP-EVH-Stealth100-Dialled-xSTD.nam`                       | Community Real       | WaveNet-Dynamic (CH=8)                  | Non-distributable community (optional external)       | Optional capture; V2 `Sr48kOnly` golden and live C++/f64 parity.                        |
| `Boss BD-2 H2O Mod T-12_00 G-12_00.nam`                     | Community Real       | WaveNet-Dynamic (CH=9)                  | Non-distributable community (optional external)       | Optional capture; V2 `Sr48kOnly` golden and live C++/f64 parity.                        |
| `SLAMMIN_MARSHALL_J45_VN9_TREBLEBOOSTER_P4_C.nam`           | Community Real       | WaveNet-Dynamic (CH=32)                 | Non-distributable community (optional external)       | Optional capture; V2 `Sr48kOnly` golden and live C++/f64 parity.                        |
| `BOG UU II Gain BAL CAB.nam`                                | Community Real       | SlimmableContainer (CH=8)               | Non-distributable community (optional external)       | Optional external container capture; catalog identity.                                  |
| `ChandlerRedd47-Gain34-Standard.nam`                        | Community Real       | WaveNet (CH=16, Standard)               | Non-distributable community (optional external)       | Optional external capture; catalog identity.                                            |
| `little-bear-t7_phono-aux-tube-preamp_line-in_Standard.nam` | Community Real       | WaveNet (CH=16, Standard)               | Non-distributable community (optional external)       | Optional external capture; catalog identity.                                            |
| `NEVE1073-Standard.nam`                                     | Community Real       | WaveNet (CH=16, Standard)               | Non-distributable community (optional external)       | Optional external capture; catalog identity.                                            |
| `UA610B-Gain+10-Standard.nam`                               | Community Real       | WaveNet (CH=16, Standard)               | Non-distributable community (optional external)       | Optional external capture; catalog identity.                                            |
| `model.nam`                                                 | Host Fixture         | WaveNet (CH=16, Standard)               | Pinned upstream plugin mirror (REAPER example)        | Catalog identity; verifies loading of the pinned host example fixture.                  |
| `wavenet_a2_full.nam`                                       | Synthetic            | WaveNet A2 (CH=8, K=6/15, 23L)          | Apache-2.0 / `generate_a2_fixtures.py`                | Fast-path A2 parity; calibrated audio regime (LUFS ≈ −22.6).                            |
| `wavenet_a2_lite.nam`                                       | Synthetic            | WaveNet A2 (CH=3, K=6/15, 23L)          | Apache-2.0 / `generate_a2_fixtures.py`                | Fast-path A2 parity; calibrated audio regime (LUFS ≈ −20.0).                            |
| `wavenet_a2_max.nam`                                        | Official Real        | WaveNet A2-Dynamic (CH=4, cond=8, FiLM) | CC0 / S. Atkinson                                     | Flagship model; V1/V2 golden, live C++ and f64 triple parity; active CI gate.           |
| `wavenet_a2_film_full.nam`                                  | Synthetic            | WaveNet A2 (CH=8, 4 FiLM slots)         | Apache-2.0 / `generate_a2_fixtures.py`                | FiLM dynamic path parity against generic WaveNet reference.                             |
| `wavenet_a2_film_lite.nam`                                  | Synthetic            | WaveNet A2 (CH=3, 4 FiLM slots)         | Apache-2.0 / `generate_a2_fixtures.py`                | FiLM dynamic path parity against generic WaveNet reference.                             |
| `wavenet_a2_film_chaos_stress.nam`                          | Synthetic            | WaveNet A2 (CH=3, non-identity FiLM)    | Apache-2.0 / `generate_a2_fixtures.py`                | High-variance FiLM routing and dimension stress probe.                                  |
| `wavenet_a2_film_input_mixin_pre.nam`                       | Synthetic            | WaveNet A2 (CH=3, slot 2 FiLM only)     | Apache-2.0 / `generate_a2_fixtures.py`                | Regression fixture for `input_mixin_pre` channel dimensions.                            |
| `a2_example.nam`                                            | Synthetic            | SlimmableContainer (A2 submodels)       | Apache-2.0 / `generate_a2_fixtures.py`                | Container routing and submodel swapping for A2 architectures.                           |
| `wavenet_a2_container.nam`                                  | Synthetic            | SlimmableContainer (A2 Lite + Full)     | Apache-2.0 / `generate_a2_fixtures.py`                | A2 container structural decoding and submodel extraction validation.                    |
| `slimmable_wavenet.nam`                                     | Upstream Example     | WaveNet A2-Dynamic (slimmable metadata) | Pinned NAMCore example mirror                         | Known-gap heterogeneous channel-slicing parity fixture.                                 |
| `a2_dynamic_gated_ch8.nam`                                  | Synthetic            | WaveNet A2 (CH=8, dynamic gating)       | Apache-2.0 / `generate_a2_fixtures.py`                | Dynamic gating inference engine validation.                                             |
| `a2_dynamic_blended_ch3.nam`                                | Synthetic            | WaveNet A2 (CH=3, dynamic blending)     | Apache-2.0 / `generate_a2_fixtures.py`                | Dynamic blending inference engine validation.                                           |
| `wavenet_post_head_k13.nam`                                 | Synthetic            | WaveNet A1 + canonical head [1,3]       | Apache-2.0 / `generate_post_stack_head_fixtures.py`   | Post-stack head ordering, pre-head scale, bias and multi-stage parity.                  |
| `wavenet_post_head_single_k3.nam`                           | Synthetic            | WaveNet A1 + canonical head [3]         | Apache-2.0 / `generate_post_stack_head_fixtures.py`   | Single-stage canonical head with ReLU and positive scale.                               |
| `wavenet_post_head_multistage.nam`                          | Synthetic            | WaveNet A1 + canonical head [3,1,3]     | Apache-2.0 / `generate_post_stack_head_fixtures.py`   | Three-stage canonical head with distinct intermediate width.                            |
| `wavenet_per_layer_kernels.nam`                             | Synthetic            | WaveNet A1 + per-layer `kernel_sizes`   | Apache-2.0 / `generate_wavenet_geometry_fixtures.py`  | C++ per-layer kernel geometry parity (distinct kernel per layer).                       |
| `convnet_test.nam`                                          | Synthetic            | ConvNet (CH=8, 6 blocks, Tanh)          | Apache-2.0 / `generate_b1_2_fixtures.py`              | ConvNet baseline architecture parity.                                                   |
| `convnet_nobn.nam`                                          | Synthetic            | ConvNet (CH=8, no BatchNorm)            | Apache-2.0 / `generate_fixtures.py`                   | ConvNet batchnorm bypass topology validation.                                           |
| `convnet_relu.nam`                                          | Synthetic            | ConvNet (CH=8, ReLU activation)         | Apache-2.0 / `generate_fixtures.py`                   | ConvNet ReLU activation path validation.                                                |
| `convnet_silu.nam`                                          | Synthetic            | ConvNet (CH=8, SiLU activation)         | Apache-2.0 / `generate_fixtures.py`                   | ConvNet SiLU activation path validation.                                                |
| `linear_test.nam`                                           | Synthetic            | Linear (RF=4, direct FIR)               | Apache-2.0 / deterministic                            | Direct FIR time-domain dot-product parity.                                              |
| `linear_nobias.nam`                                         | Synthetic            | Linear (RF=4, bias=0.0)                 | Apache-2.0 / `generate_fixtures.py`                   | Zero-bias linear inference validation.                                                  |
| `linear_fft_rf{320,2048,4096,8192}.nam`                     | Synthetic            | Linear FFT (RF 320 to 8192)             | Apache-2.0 / deterministic                            | Partitioned frequency-domain convolution cross-validation.                              |
| `lstm_dyn_test.nam`                                         | Synthetic            | LSTM Dynamic (1 layer, H=7)             | Apache-2.0 / `generate_b1_2_fixtures.py`              | Uncatalogued hidden size routing to dynamic LSTM path.                                  |
| `lstm_1x10.nam`                                             | Synthetic            | LSTM (1 layer, H=10)                    | Apache-2.0 / `generate_fixtures.py`                   | LSTM hidden dimension boundary validation.                                              |
| `lstm_2x24.nam`                                             | Synthetic            | LSTM (2 layers, H=24)                   | Apache-2.0 / `generate_fixtures.py`                   | Multi-layer LSTM scaling validation.                                                    |
| `lstm_3x8.nam`                                              | Synthetic            | LSTM (3 layers, H=8)                    | Apache-2.0 / `generate_fixtures.py`                   | 3-layer recurrent topology validation.                                                  |
| `lstm_mc1x3.nam`                                            | Synthetic            | LSTM (1 layer, H=2, in=1→out=3)         | Apache-2.0 / `generate_lstm_multichannel_fixtures.py` | Multichannel head (3 outputs, non-zero initial state) f64 oracle validation.            |
| `lstm_mc2x2.nam`                                            | Synthetic            | LSTM (2 layers, H=3, in=2→out=2)        | Apache-2.0 / `generate_lstm_multichannel_fixtures.py` | Interleaved multichannel in/out stacked-layer f64 oracle validation.                    |
| `wavenet_dyn_free.nam`                                      | Synthetic            | WaveNetDyn (CH=7/4, free geom)          | Apache-2.0 / `generate_b1_2_fixtures.py`              | Dynamic WaveNet path with non-power-of-two channel geometries.                          |
| `keras_unsupported.json`                                    | Mock                 | Legacy Keras / H5 dictionary            | Apache-2.0 / clean structure                          | Verifies graceful rejection of unsupported legacy formats.                              |
| `mock_a2.nam`                                               | Mock                 | Zero weights / ReLU config              | Apache-2.0 / clean structure                          | Verifies audio thread error transition (`RT_STATUS_MODEL_LOAD_FAILED`).                 |
| `wavenet_a1_secondary_act.nam`                              | Mock                 | WaveNet A1 (non-null secondary)         | Apache-2.0 / `generate_fixtures.py`                   | Verifies rejection of unsupported secondary activations.                                |
| `slimmable_container.nam`                                   | Mock                 | Container (LSTM + WaveNet + Nano)       | Apache-2.0 / clean structure                          | Validates heterogeneous topology routing across submodels.                              |
| `linear_1x2.nam`                                            | Synthetic            | Multichannel Linear (1->2, RF=8)        | Apache-2.0 / `generate_namcore_v060_fixtures.py`      | Multichannel Linear 1-to-2 direct FIR time-domain parity.                               |
| `linear_2x1.nam`                                            | Synthetic            | Multichannel Linear (2->1, RF=8)        | Apache-2.0 / `generate_namcore_v060_fixtures.py`      | Multichannel Linear 2-to-1 direct FIR time-domain parity.                               |
| `linear_2x2_shared.nam`                                     | Synthetic            | Multichannel Linear (2->2, shared)      | Apache-2.0 / `generate_namcore_v060_fixtures.py`      | Multichannel Linear 2-to-2 shared direct FIR parity.                                    |
| `linear_1x2_fft.nam`                                        | Synthetic            | Multichannel Linear FFT (1->2)          | Apache-2.0 / `generate_namcore_v060_fixtures.py`      | Multichannel Linear 1-to-2 partitioned FFT convolution parity.                          |
| `sequential_linear_chain.nam`                               | Synthetic            | Sequential (Linear 1->1 into 1->1)      | Apache-2.0 / `generate_namcore_v060_fixtures.py`      | Two-stage mono Linear pipeline evaluation.                                              |
| `sequential_multichannel.nam`                               | Synthetic            | Sequential (1->2 into 2->1 Linear)      | Apache-2.0 / `generate_namcore_v060_fixtures.py`      | Multichannel stage transition (1->2 into 2->1) verification.                            |
| `sequential_nested.nam`                                     | Synthetic            | Sequential (Nested child Sequential)    | Apache-2.0 / `generate_namcore_v060_fixtures.py`      | Recursive/nested sequential container dispatch validation.                              |
| `sequential_sr_homogeneous.nam`                             | Synthetic            | Sequential (matching 48k/48k SR)        | Apache-2.0 / `generate_namcore_v060_fixtures.py`      | Homogeneous child sample rate validation.                                               |
| `sequential_sr_mixed_unknown.nam`                           | Synthetic            | Sequential (unknown + 48k SR)           | Apache-2.0 / `generate_namcore_v060_fixtures.py`      | Mixed unknown child sample rate resolution.                                             |
| `sequential_sr_conflict.nam`                                | Synthetic            | Sequential (44.1k vs 48k conflict)      | Apache-2.0 / `generate_namcore_v060_fixtures.py`      | Fail-closed validation of conflicting child sample rates.                               |
| `sequential_linear2.nam`                                    | Synthetic            | Sequential Linear (unspecified SR)      | Apache-2.0 / `generate_namcore_v060_fixtures.py`      | Unspecified rate propagation across linear stages.                                      |
| `sequential_linear_wavenet.nam`                             | Synthetic            | Sequential (Linear into WaveNet)        | Apache-2.0 / `generate_namcore_v060_fixtures.py`      | Heterogeneous stage pipeline (Linear into WaveNet) validation.                          |
| `sequential_double_lstm.nam`                                | Synthetic            | Sequential (LSTM into LSTM, 48k)        | Apache-2.0 / `generate_namcore_v060_fixtures.py`      | Recurrent multi-stage pipeline validation.                                              |
| `wavenet_head_dilation.nam`                                 | Synthetic            | WaveNet (head_dilation=2, K=3)          | Apache-2.0 / `generate_namcore_v060_fixtures.py`      | WaveNet non-unit head dilation inference validation.                                    |

> **Oracle Provenance Note on Containers:** The container model `a2_example.nam` (CH=8) validates structural decoding and submodel extraction. In numerical `f64`-oracle tests ([`src/testing/qa/ids.rs`](../src/testing/qa/ids.rs)), the baseline label `SlimmableContainer A2 Example (CH=3→6)` is evaluated against the `wavenet_a2_lite.nam` fixture (`esr_f64 = 7.18e-14` recorded in the refreshed `d4373c7` quality contract).

### Tracked Known Gaps & Specific Guardrails

1. **`wavenet_a2_max.nam`:**
   - Official flagship model; production×C++ parity verified (V1 SNR 135.90 dB, V2 SNR 135.97 dB) and triple parity closed against the double-precision `f64` oracle (Case A, SNR > 136 dB across all pairs). Active CI gate. Detailed analysis in [`docs/cpp_parity_map.md`](cpp_parity_map.md) §4.3.
2. **`wavenet_condition_lstm.nam` (Concordant Rejection — LSTM `condition_dsp`):**
   - WaveNet outer model with an embedded LSTM `condition_dsp` (rejection probe).
   - Rejected by both oracles, so no golden can be generated: the Rust loader rejects it fail-closed because the LSTM conditioner emits 1 output channel while the layer `condition_size` is 3; C++ NAMCore rejects at construction for the same reason. Tracked via `skip_reason` in [`src/testing/catalog/golden.rs`](../src/testing/catalog/golden.rs) and the stable receipt id `known_gap:condition_lstm_rejected_by_both`; tests skip gracefully when the golden is absent. Analysis in [`docs/cpp_parity_map.md`](cpp_parity_map.md) §7.5.
   - The separate channel-compatible fixture `wavenet_condition_lstm_valid.nam` is accepted by historical C++ references and by the current Rust production loader (exact-match validation: the LSTM conditioner must emit exactly `condition_size` channels per layer array). Multichannel `f64` LSTM oracle coverage is provided by independent anchors (`lstm_mc1x3_256_f64.bin`, `lstm_mc2x2_256_f64.bin` and `wavenet_condition_lstm_valid_256_f64.bin`, all ESR < 1e-12 vs the independent NumPy reference). Loader-built output is verified against the f64 oracle (ESR < 1e-6), block-size invariance, reset determinism and zero-allocation hot path (`tests/models/condition_lstm_condition_test.rs`, `tests/models/zero_alloc_infer.rs`). RT certification on the operator host (`tests-long`) remains pending ([`cpp_parity_map.md` §7.5](cpp_parity_map.md#75-concordant-rejection-ledger-known_gapcondition_lstm_rejected_by_both)).
3. **`slimmable_wavenet.nam` (Heterogeneous Slicing & Parity):**
   - Upstream NAMCore example fixture with declared `slimmable` metadata (`slice_channels_uniform`, `allowed_channels: [1, 2, 3]`); catalogued as `KnownGap` while the multi-size parity gate matures. Supported for dynamic channel-sliced inference across layer arrays with union breakpoint resolution. Cross-validated against upstream C++ `render --slim <ratio>` and a single-precision sliced-vs-prefix-masked equivalence oracle. Invariant: slicing strictly reduces channels, never expands beyond the loaded full model.
4. **`BossWN-lite.nam` (Obsolete):**
   - Legacy synthetic WaveNet Lite fixture (0.9 dB SNR). Superseded in all active gates by the real community capture `EVH-5150-Lite.nam` (≥ 105 dB SNR).

---

## 4. Golden Vector Matrix (V1 & V2 Multi-Sample-Rate)

Golden vectors capture the deterministic output of `NeuralAmpModelerCore`'s `render` tool when driven by standardized stress stimuli.

### Binary Layout (`.golden.bin`)

```text
[u32 num_samples]               4 bytes, Little-Endian
[f32 × N input samples]         N × 4 bytes, Little-Endian (Stimulus signal)
[f32 × N expected output]       N × 4 bytes, Little-Endian (C++ reference output)
```

### Stimulus Signals

- **Stress Signal v1 (`stress_signal.wav`):** 2048 samples @ 48 kHz (~42.7 ms). Contains a 220 Hz → 3520 Hz chirp sweep, guitar low-E harmonics (82/165/330/659 Hz), an isolated transient impulse (+0.9) at 25%, an attack-sustain-release envelope, and a fade tail for testing denormal/FTZ handling. Generated by `tools/qa/src/bin/gen_stress.rs --version v1`.
- **Stress Signal v2 (`stress_signal_v2_{sr}.wav`):** 5-second multi-rate stimulus (44.1k, 48k, 88.2k, 96k, 192k) concatenating 6 standardized segments:
  - `GA-1` (0.0–1.0s): Guitar Amp single-note Low-E with bend and vibrato.
  - `FRG-1` (1.0–2.0s): Full Rig Guitar power chord with ADSR envelope.
  - `P-1` / `P-2` (2.0–3.5s): Palm mutes (16 hits @ 120 BPM) and pinch harmonic train.
  - `BA-1` (3.5–4.5s): Bass amp Low-A (55 Hz) with 5 harmonics.
  - `PA-1` (4.5–5.0s): Post-amp chord ringing decay.

### V2 Multi-Sample-Rate Scopes

Governed by [`src/testing/catalog/golden.rs::GOLDEN_GEN_CATALOG`](../src/testing/catalog/golden.rs) (39 total entries: 24 validated active in V2 and 15 V1-only — 11 `NoV2` plus 4 V1-only `Sr48kOnly`):

| Scope               | Sample Rates                 | Target Models                                                                                                                                                                                                                                                                                                              | Architectural Rationale                                                                                                                                                                                                                                                                                                                                       |
|:------------------- |:---------------------------- |:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`AllRates`**      | 44.1k, 48k, 88.2k, 96k, 192k | `EVH-5150-Lite`, `BossWN-feather`, `BossWN-nano`, `wavenet_a1_standard`                                                                                                                                                                                                                                                    | Models without a fixed `sample_rate` JSON field; validate multi-rate resampling and inference across all supported host rates.                                                                                                                                                                                                                                |
| **`Exclude192k`**   | 44.1k, 48k, 88.2k, 96k       | `BossLSTM-1x16`, `BossLSTM-2x8`                                                                                                                                                                                                                                                                                            | At 192 kHz (960,000 samples), recursive LSTM evaluation exhibits cumulative drift across long sequences (unadjudicated cause). Formally capped at 96 kHz.                                                                                                                                                                                                     |
| **`Sr48kOnly`**     | 48 kHz only                  | `BossWN-standard`, `wavenet_official`, `lstm.nam`, `wavenet_a2_{full,lite}`, `wavenet_condition_{dsp,lstm}`, `a2_example`, optional community captures (`APP-EVH`, `Boss BD-2`, `SLAMMIN`), synthetic LSTM/ConvNet/Linear variants, plus V1-only `wavenet_dyn_free`, `lstm_dyn_test`, `convnet_test`, and `wavenet_a2_max` | Models declaring `"sample_rate": 48000` in their NAM JSON, or requiring single-rate rendering in the C++ render tool.                                                                                                                                                                                                                                         |
| **`v2_scope=none`** | None (V1 only)               | Dynamic gated/blended A2 (`a2_dynamic_gated_ch8`, `a2_dynamic_blended_ch3`), FiLM models (`wavenet_a2_film_*`), Linear FFT (`linear_fft_rf*`), and `wavenet_a1_secondary_act`                                                                                                                                              | C++ `a2_fast` rejects FiLM and dynamic gating/blending topologies, falling back to generic WaveNet or rejecting the topology; `wavenet_a1_secondary_act` is a rejection fixture. V1 paths are validated via live C++ cross-validation in [`tests/parity/cpp_parity.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/parity/cpp_parity.rs). |

---

## 5. Non-Neural & Ground-Truth Reference Fixtures

### CabSim Convolution Fixtures

The impulse response cabsim engine ([`src/dsp/cabsim/conv.rs`](../src/dsp/cabsim/conv.rs)) uses a dual-validation strategy:

1. **Inline Mathematical Oracle (Direct Convolution):**
   - UPOLS (Uniform Partitioned Overlap-Save) convolution is validated inline against an exact direct time-domain convolution ($O(N^2)$) reference in [`tests/models/cabsim_golden.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models/cabsim_golden.rs).
   - Evaluates short (64), medium (512), long (8192), and stress (32768/65536) synthetic IRs generated with deterministic PCG random noise. Eliminates circular dependencies.
2. **C++ Cross-Validation Goldens:**
   - Generated from `dsp::ImpulseResponse` in `AudioDSPTools` using [`tests/fixtures/render_ir.cpp`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/fixtures/render_ir.cpp).
   - Committed vectors: `golden_cabsim_cpp_short.bin` (64), `golden_cabsim_cpp_medium.bin` (512), `golden_cabsim_cpp_long.bin` (8192).
   - *Engine Constraint:* C++ `dsp::ImpulseResponse` hard-caps IR length at 8192 samples (`mMaxLength`). Tests exceeding 8192 samples are evaluated exclusively against the inline direct convolution oracle.

### A2-Max Intermediate C++ Anchors (Reproducible Forensic Record)

> The four raw little-endian `f32` tensors (`dump_array0.bin`, `dump_rechannel.bin`,
> `dump_condition_dsp.bin`, `dump_film.bin`, 712 KB total) are excluded from git
> because their role is forensic rather than gating — production `f32` × C++ golden
> verifies at SNR 135.90 dB (V1) / 135.97 dB (V2) (see [`docs/cpp_parity_map.md`](cpp_parity_map.md) §4.3),
> and structural tests prohibit `.bin` references in Phase 1 modules.
>
> Reproduce at any time with `bash utils/render-a2-dumps.sh` (tracked
> [`utils/namcore-a2-dumps.patch`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/namcore-a2-dumps.patch) instruments
> a disposable clone of the C++ revision selected by `variables.env` (currently
> Core v0.6.2) in `target/vendor-a2-dumps/<sha>/`,
> leaving `third-party/` untouched; it touches `NAM/dsp.cpp` and the split WaveNet
> implementation `NAM/wavenet/model.cpp`; CMake `NAM_A2_DUMPS` gate defaults OFF; runtime capture
> needs `NAM_A2_DUMP_DIR`; offline-only). The script regenerates
> `tests/fixtures/dumps_a2_max/` (gitignored `dump_*.bin` + `SHA256SUMS` and tracked `capture_meta.txt`; tracked `manifest.json` is preserved) and verifies the render reproduces the V1 golden output
> byte-identically.
>
> Reference SHA-256 digests from the recorded capture, for forensic comparison;
> they are not by themselves proof that a new capture at the current pin reproduces
> the same data:
>
> | File                     | SHA-256                                                            |
> |:------------------------ |:------------------------------------------------------------------ |
> | `dump_array0.bin`        | `8764236e76c9f2f5ff68daff1a720aea35f7f1e840eece929cb72d62860acf4a` |
> | `dump_rechannel.bin`     | `0552afcaebbc1fd45526b6dbcfb8c072d0193a2a91355227338806f107b41ec0` |
> | `dump_condition_dsp.bin` | `1227723e1466f390b60601f285bd744c204dfe21bf09cf75ffedd2e7eef1dceb` |
> | `dump_film.bin`          | `b30a14a1aa1cd6d91d6331f54013f9cdc0fd0b4b518abfbf107329546a4d1587` |
>
> Shapes: `[2048, 3]` (24576 B), `[2048, 4]` (32768 B), `[2048, 8]` (65536 B),
> `[2048, 72]` (589824 B); frame-major `f32` little-endian; stimulus is the
> 2048-frame, 48 kHz V1 input; frame zero is the first real input sample after
> the normal C++ reset/prewarm. FiLM slots ordered by layer, then `conv_pre`,
> `conv_post`, `input_mixin_pre`, `input_mixin_post`, `activation_pre`,
> `activation_post`, `layer1x1_post`, `head1x1_post` (slots 2 and 10 have
> 8 channels; other 14 have 4; recorded per-frame offsets in `manifest.json`).
>
> Reference input identities (SHA-256):
>
> | Asset                       | SHA-256                                                            |
> |:--------------------------- |:------------------------------------------------------------------ |
> | `models/wavenet_a2_max.nam` | `12384c6640e1126907b366584024c4abb129ac5920b3dc2d31b29e39315e820d` |
> | `stress_signal.wav`         | `3d7d24609f8c004023b9560f7842994800bec96e4d7d35e63ed09080d8b57434` |
> | `golden_wavenet_a2_max.bin` | `7248380f90391c14b75269310b7f5b0fc6146f69a4264ffea4a5e13d483c182b` |

### f64 Reference Anchors (`tests/fixtures/f64_anchors/`)

- Generated by [`tests/fixtures/scripts/validate_oracle_f64.py`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/fixtures/scripts/validate_oracle_f64.py) using an independent 64-bit floating-point NumPy implementation.
- Evaluates 256-sample chirp inputs across WaveNet, A2, A2+FiLM, ConvNet, and LSTM architectures.
- Consumed by [`tests/parity/reference_oracle_f64.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/parity/reference_oracle_f64.rs) to verify that the Rust `f64` oracle achieves $\text{ESR} < 10^{-12}$ against ground truth before decomposing `f32` numerical error budgets.
- `post_stack_head_256_input.bin` plus `wavenet_post_head_{k13,single_k3,multistage}_256_f64.bin` are generated by [`tests/fixtures/generate_post_stack_head_fixtures.py`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/fixtures/generate_post_stack_head_fixtures.py). They anchor the canonical post-stack head contract independently of the Rust parser and are consumed by [`tests/models/post_stack_head_parity_test.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models/post_stack_head_parity_test.rs).
- `wavenet_geometry_256_input.bin` plus `wavenet_per_layer_kernels_256_f64.bin` are generated by [`tests/fixtures/generate_wavenet_geometry_fixtures.py`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/fixtures/generate_wavenet_geometry_fixtures.py). They anchor the per-layer `kernel_sizes` contract independently of the Rust parser and are consumed by [`tests/models/wavenet_geometry_parity_test.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models/wavenet_geometry_parity_test.rs).
- `lstm_mc1x3_256_f64.bin`, `lstm_mc2x2_256_f64.bin` and `wavenet_condition_lstm_valid_256_f64.bin`, plus the interleaved-stereo input `stereo_256_48k.bin`, anchor the multichannel LSTM path: `lstm_mc1x3` (1 layer, H=2, 1→3) on the mono sweep, `lstm_mc2x2` (2 layers, H=3, 2→2 interleaved stereo input), and the full `wavenet_condition_lstm_valid.nam` WaveNet+condition-LSTM model. All three are produced by [`tests/fixtures/generate_lstm_multichannel_fixtures.py`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/fixtures/generate_lstm_multichannel_fixtures.py) (fixtures) and [`tests/fixtures/scripts/validate_oracle_f64.py`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/fixtures/scripts/validate_oracle_f64.py) (anchors), whose LSTM path supports `in_channels`/`out_channels` with interleaved I/O. Consumed by [`tests/parity/reference_oracle_f64.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/parity/reference_oracle_f64.rs) (`test_oracle_vs_python_anchor_lstm_multichannel_*`, `test_oracle_vs_python_anchor_condition_lstm_valid`).
- **Residual floor is arithmetic, not a clamp.** The `.bin` payloads are genuine `f64` (`[u32 count][f64 × count]`); both the NumPy script and the Rust oracle load weights as `f32` and compute in `f64`, and `compute_esr_f64` has no clamp. The recurring `ESR ≈ 5.00e-16` (`-153 dB`) reported for `wavenet_official`, the A2 Lite/Blended/FiLM/Gated paths, and `condition_lstm` is a reproducible ~`1.6e-9` absolute rounding residual between the two independent `f64` implementations on those paths; the remaining topologies (`convnet` `5.23e-33`, `condition_dsp` `3.18e-32`, `a2_generic` `5.79e-32`, `lstm` `3.49e-30`) agree to the `f64` agreement floor, proving the harness can match near-exactly and the `5.00e-16` is path-specific. It is ≥3 orders of magnitude below the `< 1e-12` gate and is recorded per model as `// Measured:` in the consuming tests. Anchors are **not** regenerated: they are already `f64`, and regenerating without a C++ golden would be circular (regeneration policy in [`docs/cpp_parity_map.md`](cpp_parity_map.md) §4.5.1).

### Resampler Reference Vectors

- Generated by [`tests/fixtures/generate_resampler_reference.py`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/fixtures/generate_resampler_reference.py) using `libsoxr` via `ffmpeg` (33-bit precision, Chebyshev passband). Reference-engine fingerprint: ffmpeg 8.0.1-3ubuntu2 with libsoxr 0.1.3 (host package 0.1.3-4.1) — record the host fingerprint when regenerating.
- Files: `resampler_input_{rate}.f32` (10 log-spaced tones) and `resampler_ref_{from}_to_{to}.f32`.
- Covers conversions across 44100 Hz, 48000 Hz, and 96000 Hz. Verified by Goertzel tone analysis in [`src/dsp/resampler_test.rs`](../src/dsp/resampler_test.rs) and by the cross-engine characterization in [`tests/resampler_cross_engine.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/resampler_cross_engine.rs) (see [`docs/benchmarks.md`](benchmarks.md) § 13).

### EBU Tech 3341 / R 128 Compliance Sequences

- Deterministic mono 48 kHz float32 WAV signals generated by [`tests/fixtures/generate_ebu_sequences.py`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/fixtures/generate_ebu_sequences.py):
  - `ebu_3341_1_sine_m23.wav`: 1 kHz sine target at −23.0 LUFS (± 0.1 LU).
  - `ebu_3341_7_sine_m33.wav`: 1 kHz sine target at −33.0 LUFS (± 0.1 LU).
  - `ebu_3341_sine_m18.wav`: 1 kHz sine target at −18.0 LUFS (± 0.1 LU).
  - `ebu_3341_dyn_alternating.wav`: Alternating −20/−46 dBFS signal testing BS.1770-4 two-pass gating.
- Verified exclusively by [`tests/models/ebu_lufs_compliance.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models/ebu_lufs_compliance.rs).

### Multi-Resolution STFT & Spectral Fidelity Baseline

- **`mrstft_golden.bin`:** Binary reference generated by [`tests/fixtures/scripts/gen_mrstft_golden.py`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/fixtures/scripts/gen_mrstft_golden.py) to validate multi-resolution spectral loss computation in [`tests/parity/parity_primitives.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/parity/parity_primitives.rs).
- **`spectral_fidelity_baseline.json`:** Multi-model baseline storing per-model spectral divergence limits for [`tests/models/spectral_fidelity.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models/spectral_fidelity.rs).

---

## 6. Generation Pipeline & Maintenance Workflow

### Generator Scripts Catalog

| Script / Binary                                         | Primary Outputs                                                                                  | Prerequisites                                               |
|:------------------------------------------------------- |:------------------------------------------------------------------------------------------------ |:----------------------------------------------------------- |
| `tests/fixtures/golden_gen_build.sh`                    | Orchestrates vendor checkout, C++ build, stimulus generation, and golden rendering               | `cmake`, C++20 (`g++`/`clang++`), `cargo`, `python3`, `git` |
| `tests/fixtures/render_ir.cpp`                          | C++ `dsp::ImpulseResponse` renderer for `golden_cabsim_cpp_*.bin`                                | C++20 (`g++`/`clang++`), `AudioDSPTools`                    |
| `tests/fixtures/render_multichannel.cpp`                | C++ multichannel & in-place NAMCore renderer for live parity tests                               | C++20 (`g++`/`clang++`), `NeuralAmpModelerCore`             |
| `tests/fixtures/generate_a2_fixtures.py`                | Synthetic A2, FiLM, container, and dynamic gating `.nam` models                                  | `python3`                                                   |
| `tests/fixtures/generate_b1_2_fixtures.py`              | Dynamic ConvNet, WaveNetDyn, and LstmDyn `.nam` models                                           | `python3`                                                   |
| `tests/fixtures/generate_fixtures.py`                   | Hidden-size LSTMs, ConvNet activation variants, linear `.nam` models                             | `python3`                                                   |
| `tests/fixtures/generate_namcore_v060_fixtures.py`      | Multichannel Linear (1->2, 2->1, 2->2), Sequential pipelines, and head dilation `.nam` models    | `python3`                                                   |
| `tests/fixtures/generate_ebu_sequences.py`              | EBU R 128 / Tech 3341 compliance WAV signals                                                     | `python3`                                                   |
| `tests/fixtures/generate_post_stack_head_fixtures.py`   | Canonical WaveNet post-stack head `.nam` models and f64 anchors                                  | `python3`, `numpy`                                          |
| `tests/fixtures/generate_lstm_multichannel_fixtures.py` | Synthetic multichannel LSTM `.nam` fixtures (`lstm_mc1x3`, `lstm_mc2x2`) and stereo anchor input | `python3`, `numpy`                                          |
| `tests/fixtures/generate_wavenet_geometry_fixtures.py`  | WaveNet A1 per-layer `kernel_sizes` `.nam` model and f64 anchors                                 | `python3`, `numpy`                                          |
| `tests/fixtures/generate_resampler_reference.py`        | Polyphase multitone input and reference output buffers (`.f32`)                                  | `python3`, `ffmpeg` (with `libsoxr`)                        |
| `tests/fixtures/scripts/gen_mrstft_golden.py`           | `mrstft_golden.bin`                                                                              | `python3`, `numpy`                                          |
| `tests/fixtures/scripts/validate_oracle_f64.py`         | `f64_anchors/*.bin`                                                                              | `python3`, `numpy`, C++20                                   |
| `tools/qa/src/bin/gen_stress.rs`                        | `stress_signal.wav`, `stress_signal_v2_{sr}.wav`                                                 | `cargo`                                                     |
| `tools/qa/src/bin/wav_to_golden.rs`                     | Converts rendered WAVs and stimuli into `.golden.bin`                                            | `cargo`                                                     |
| `tools/qa/src/bin/nam_golden_catalog.rs`                | Emits canonical golden catalog entries consumed by `golden_gen_build.sh`                         | `cargo`                                                     |
| `tools/qa/src/bin/nam_freshness.rs`                     | Verifies `.golden_manifest.sha256` and `.golden_attest` integrity                                | `cargo`                                                     |

### Full Regeneration Walkthrough

To perform a clean, reproducible regeneration of all golden vectors from scratch:

```bash
# 1. Ensure vendor mirrors match variables.env pins:
./utils/setup-third-party.sh

# 2. Run the 14-phase orchestrator (builds C++ renderers, generates models & goldens):
./tests/fixtures/golden_gen_build.sh
```

### Freshness Manifest & Provenance Attestation

The freshness manifest [`tests/fixtures/.golden_manifest.sha256`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/fixtures/.golden_manifest.sha256) records the SHA-256 digests and provenance metadata of the entire fixture supply chain across three structured sections:

1. **Catalog Section (`4`-column model + golden pairs):**

   ```text
   <sha256_model> <sha256_golden> <model_filename> <golden_filename>
   ```

   Annotated with `# TOOLCHAIN:` headers (`cxx`, `cmake`, `glibc`, `os`, `cxx-flags`), `# EXPECTED:` count directives, and `# MODEL-REGISTRY:` reverse-check entries for every `.nam` file in `tests/fixtures/models/`.

2. **`FIXTURES` Section (`2`-column non-golden fixture digests):** Tracks stimulus WAVs, resampler reference vectors, EBU sequences, `f64` anchors, and `mrstft_golden.bin`.

3. **`GENERATORS` Section (`2`-column generator digests):** Tracks all shell, C++, Python, and Rust generator sources listed in the table above.

- **Automated Gate:** Enforced fail-closed in **Phase 1 (`freshness`)** of [`utils/tests-quick.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/tests-quick.sh) via `cargo run --quiet --locked -p nam-qa --bin nam_freshness -- artifacts-hard` (implemented in [`src/testing/freshness.rs`](../src/testing/freshness.rs) and [`tools/qa/src/bin/nam_freshness.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tools/qa/src/bin/nam_freshness.rs)).
- **Audited Generator Attestation ([`tests/fixtures/.golden_attest`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/fixtures/.golden_attest)):** When a generator script undergoes an audited non-behavioral edit (such as header standardization or comment updates) while all generated artifact digests remain unchanged, [`GoldenAttestation`](../src/testing/freshness.rs) records the `manifest_sha256 -> current_sha256` transition with a mandatory rationale, certifying `generator_provenance=ATTESTED` without requiring a redundant full C++ golden rebuild.
- **Anti-Staleness Guarantee:** Any unattested generator modification, orphaned `.nam` file, or model/golden SHA-256 mismatch fails the freshness gate immediately.

### Gate Calibration & Anti-Placebo Rules

Numerical acceptance gates are defined exclusively in code:

- **Single Source of Truth:** [`tests/common/validation.rs::get_calibrated_threshold()`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/common/validation.rs).
- **Principle: "Every Golden Must Be Able to Fail":**
  1. No self-goldens (comparing output against itself).
  2. No neutralized thresholds (SNR ≤ 0 dB, ESR ≥ 1.0, or unbound MSE without rigid SNR/ESR compensation).
  3. No uncalibrated heuristic fallbacks.
- **Continuous Enforcement:** Calibration invariant tests in [`tests/models/threshold_calibration.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models/threshold_calibration.rs) (`test_all_golden_models_have_calibrated_thresholds`, `test_all_calibrated_entries_have_measurement_comments`, `test_all_thresholds_anti_placebo`) verify that every golden entry carries an empirical measurement comment (`// Measured: SNR=..., ESR=...`) and non-placebo threshold boundaries.
