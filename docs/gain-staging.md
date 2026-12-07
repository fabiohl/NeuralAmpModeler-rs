<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
-->

# Gain staging and signal conditioning

This document is the reference for the engine's level contract shared by every
consumer and external embedder. It describes where gain is applied, how
calibration interacts with model metadata, and which blocks are always present
in the chain.

## Chain order

```text
input ──► input trim ──► input calibration ──► gate ──► model ──► cabinet/IR
      ──► DC blocker (5 Hz) ──► output calibration ──► output trim
      ──► output protection ──► host
```

Two rules are invariant across hosts:

1. **The gate detector sees the post-trim, pre-calibration signal.** The user
   trim changes the signal that reaches the gate; the model calibration only
   matches the model's documented input reference. Moving the detector would
   make the threshold depend on metadata.
2. **Cabinet level policy is applied to the IR kernel, not to the live signal.**
   A policy change requires rebuilding the IR pair off the real-time thread.

## Runtime smoothing

Gain changes are never applied as a hard step. Hosts should use
[`ParamSmoother`](../src/dsp/smoother.rs) (`dsp::smoother::ParamSmoother`,
one-pole, `f64` accumulator, 20 Hz by default, snap below the click threshold) for:

| Smoother           | Target                                         |
| ------------------ | ---------------------------------------------- |
| input trim         | user input gain                                |
| output trim        | user output gain                               |
| input calibration  | model `input_level_dbu` multiplier             |
| output calibration | `output_level_dbu` / loudness / raw multiplier |

Hosts should ramp these four values per sample on the audio thread so
automation, scripted changes and model swaps are click-free. Consumers that
apply block-rate changes can still use the same primitives; the smoothing state
is `Copy` and needs no allocation.

## Calibration

[`compute_calibration_gains`](../src/dsp/calibration.rs) resolves the multipliers
from model metadata:

- **Input:** `adc_dbu - input_level_dbu` when input calibration is enabled by
  the host. Missing metadata falls back to unity (`1.0`) unless the host treats
  absent calibration metadata as a strict configuration error.
- **Output:** `OutputMode::Raw` (unity), `OutputMode::Normalized` (targets
  `-18 LUFS` using the model's `loudness`), or `OutputMode::Calibrated` (uses
  `output_level_dbu`). Missing metadata follows the same resilient or strict
  host policy.

The engine never fabricates a dBu value. A readout should therefore show both
the model reference and the ADC reference so the resulting delta is explicit.

## Range contract

Two host-facing contracts are common in practice:

| Contract       | Input trim      | Output trim     | Notes                                                                             |
| -------------- | --------------- | --------------- | --------------------------------------------------------------------------------- |
| Narrow UI      | `[-24, +24] dB` | `[-48, +24] dB` | Ergonomic knob range; legacy project values outside it are soft-clamped on load.  |
| Wide scripting | `[-96, +30] dB` | `[-96, +30] dB` | Compatible with existing command-line scripts; per-sample smoothing avoids steps. |

The DSP accepts the wider union; the narrower contract is a UX choice, not an
engine limit.
