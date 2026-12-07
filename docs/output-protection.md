<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
-->

# Output protection

[`OutputLimiter`](../src/dsp/limiter.rs) (`dsp::limiter::OutputLimiter`) is the
engine's output-safety primitive for audio hosts and offline renderers. It is
deliberately separate from the cabinet stage and from recording.

## Policies

| Policy     | Processing                                                                                              | Latency     | Use                                 |
| ---------- | ------------------------------------------------------------------------------------------------------- | ----------- | ----------------------------------- |
| `Off`      | none                                                                                                    | 0           | bit-exact reference playback        |
| `Clamp`    | hard branchless clamp to `[-1, 1]`, `NaN → 0`                                                           | 0           | legacy hard-clamp compatibility     |
| `SoftClip` | residual ADAA soft clip (`-1.5 dBFS` threshold, `-0.1 dBFS` ceiling) with a Thiran all-pass linear path | 0           | default; transparent musical safety |
| `TruePeak` | 4× oversampled look-ahead detector, `-0.5 dBTP` ceiling, 1.5 ms look-ahead, 80 ms release               | `lookahead` | mastering-grade delivery            |

`SoftClip` and `TruePeak` are residual/ADAA designs: below the threshold the
signal is untouched; above it, the residual is integrated so the transfer
curve is continuous and does not add hard harmonic edges.

## Latency and PDC

Only `TruePeak` adds latency. A host that enables it must add
`OutputLimiter::latency_samples()` to its published process latency and delay
compensation when the policy is active. Hosts that cannot tolerate hidden
latency should expose only the zero-latency subset (`Off`, `Clamp`, `SoftClip`)
while still storing the full policy type for forward compatibility.

## Recording is never limited

A recording tap must read the processed float signal **before** the playback
limiter, so captured audio preserves the unclipped performance while the
selected policy protects only the DAC/monitor path. This is a hard invariant:
no limiter state or policy may be moved upstream of the recording tap.

## Defaults

`OutputLimitPolicy` defaults to `OutputLimitPolicy::Off` (`#[default]`) for
bit-exact reference playback. Hosts select their own runtime default according to
their use case:

- **Reference / DAW-style hosts:** `Off` (explicit user opt-in).
- **Live monitoring / standalone hosts:** `SoftClip` (zero-latency transparent
  clipping protection).

## DC blocking

A 5 Hz TDF-II DC blocker (`f64`, no allocation) sits after the cabinet and
before output calibration. It removes speaker/room DC and prevents the limiter
from wasting headroom on a DC offset. It can be enabled by default; hosts may
expose it as a boolean control and persist it with project state.
