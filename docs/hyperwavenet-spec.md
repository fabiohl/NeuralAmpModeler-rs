<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
-->

# HyperWaveNet Control Metadata & Evaluator Specification

This document specifies the control-metadata schema and hypernetwork evaluator
boundary required before implementing an end-to-end HyperWaveNet loader on top
of `WaveNetA2Dyn::update_weights` and `WaveNetA2Dyn::update_weights_crossfaded`.

## 1. Architectural Split

HyperWaveNet inference separates into two decoupled stages:

1. **Control / Hypernetwork Evaluator (control-rate, block boundary):**
   Maps normalized user controls `c ∈ [0, 1]^P` (or `[-1, 1]^P` per descriptor)
   to a flat serialized A2 coefficient stream `W(c) ∈ R^N`, where `N` matches
   `main_net.runtime_weight_count()`.
2. **Main WaveNet A2 Network (audio-rate, sample/block loop):**
   Executes `WaveNetA2Dyn` using caller-owned pre-allocated storage for `W(c)`.
   Swaps coefficients at block boundaries via `update_weights(&w)` or, when
   audible step suppression is requested, via
   `update_weights_crossfaded(&w, input, output, &mut scratch)`.

The audio thread must never allocate, parse JSON, or touch I/O during either
stage.

## 2. Control Metadata Schema (Version 1)

A parametric HyperWaveNet descriptor extends the model metadata with a
`controls` array and a `hypernet` block:

```json
{
  "schema_version": 1,
  "controls": [
    {
      "id": "gain",
      "label": "Gain",
      "min": 0.0,
      "max": 10.0,
      "default": 5.0,
      "normalization": "linear",
      "unit": "",
      "smoothing_ms": 15.0
    }
  ],
  "hypernet": {
    "architecture": "mlp",
    "input_dim": 1,
    "hidden_dims": [32, 32],
    "activation": "silu",
    "output_dim": 0,
    "output_mode": "delta_from_base",
    "update_cadence": "per_block"
  }
}
```

### Field Invariants

| Field | Contract |
| :--- | :--- |
| `schema_version` | Exact positive integer (`1`); unknown versions fail closed off-RT. |
| `controls[].id` | Non-empty unique ASCII identifier (`[a-z0-9_]+`). |
| `controls[].min` / `max` | Finite floats with `min < max`; `default ∈ [min, max]`. |
| `controls[].normalization` | One of `"linear"`, `"log"` (requires `min > 0`), or `"signed_linear"` (`[-1, 1]`). |
| `controls[].smoothing_ms` | Finite float `>= 0.0`; applied in host frames, never internal sub-chunks. |
| `hypernet.input_dim` | Must equal `controls.len()`. |
| `hypernet.output_dim` | Must equal `main_net.runtime_weight_count()` (or the declared subset mask count in future schema revisions). |
| `hypernet.output_mode` | `"absolute"` writes `W(c)` directly; `"delta_from_base"` writes `W_base + ΔW(c)`. |
| `hypernet.update_cadence` | `"per_block"` (default) or `"on_change"` (evaluate only when any normalized control changes beyond epsilon). |

All bounds, finiteness, and dimension checks run off-RT during model loading.

## 3. Evaluator Contract

```rust,ignore
pub trait HyperNetEvaluator: Send {
    /// Number of normalized control inputs expected by `evaluate`.
    fn input_dim(&self) -> usize;

    /// Exact number of serialized f32 coefficients written to `out`.
    fn output_dim(&self) -> usize;

    /// Evaluates the hypernetwork at control rate into caller-owned `out`.
    /// Must perform zero allocation, locking, I/O, or logging.
    fn evaluate(&mut self, controls: &[f32], out: &mut [f32]) -> Result<(), HyperNetEvalError>;
}
```

### Safety & Numerical Rules

1. **Pre-allocated scratch:** Hidden-layer activations and `base_weights` (for
   `"delta_from_base"`) live inside the evaluator struct constructed off-RT.
2. **Finite output gate:** `WaveNetA2Dyn::update_weights` already rejects any
   non-finite coefficient atomically before modifying layer buffers, preserving
   previous coefficients and streaming state.
3. **Smooth transitions:**
   - Control smoothing (1-pole IIR per `smoothing_ms`) runs in host frames before
     calling `evaluate`.
   - For abrupt control jumps or large step changes, hosts may opt into
     `update_weights_crossfaded` (single-block midpoint linear crossfade, zero
     allocation, consistent causal state after the transition block).
4. **Update ordering:** When combining `WaveNetA2Dyn` with precomputed FiLM
   modulation on the same model, hosts must explicitly decide whether a
   parameter drives `update_weights` (weight-space) or
   `set_activation_modulation` (activation-space), because `update_weights`
   preserves the FiLM override flag until `use_conditioned_modulation()` is
   called.

## 4. Loader Prerequisites (Next Phase)

Implementing the end-to-end HyperWaveNet loader requires:

1. Validating the JSON schema above and rejecting unknown versions/modes closed.
2. Implementing the RT-safe MLP evaluator (pre-allocated aligned layer scratch).
3. Verifying `f64` oracle parity for both `"absolute"` and `"delta_from_base"`
   modes across all supported A2 layouts (dense, grouped, depthwise, `head1x1`,
   and FiLM).
4. Adding a `heap-audit` integration test covering `evaluate` +
   `update_weights` + `update_weights_crossfaded` under steady-state and step
   changes.
