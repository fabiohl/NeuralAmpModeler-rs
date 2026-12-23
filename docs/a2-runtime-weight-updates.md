<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
-->

# Runtime A2 weight updates

## Validated direct loading

For untrusted direct weight streams, `WaveNetA2::<3>::try_set_weights_finite`,
`WaveNetA2::<8>::try_set_weights_finite` and
`WaveNetA2Dyn::try_set_weights_finite` are additive preflight entry points. They
scan the complete slice for `NaN` and `±Inf` before calling `set_weights`; a
non-finite value returns `ModelError` with
`NamErrorCode::NamJsonWeightNotFinite`, reports the offending index in the
reason, and leaves coefficients, cached layout and streaming state unchanged.
Finite streams retain the exact `set_weights` semantics, including its
`WeightCountMismatch`/exhaustion errors.

The legacy `set_weights` entry points remain available and are not a validation
boundary for general coefficients; use the validated symbols for untrusted
input. Only non-finite preflight rejection is atomic. Other `set_weights` errors
follow the legacy behavior: the static model commits locally, while a dynamic
stream can be partially consumed and invalidate its cached runtime layout.

`WaveNetA2Cascade` has no `set_weights`: its arrays are loaded individually
before cascade construction (through either `WaveNetA2Dyn::set_weights` or
`try_set_weights_finite`), and `WaveNetA2Cascade::update_weights` already
validates the full concatenated stream and global `head_scale` atomically.

`WaveNetA2::<3>::update_weights`, `WaveNetA2::<8>::update_weights` and
`WaveNetA2Dyn::update_weights` replace coefficients in an already loaded A2
model. They accept the same serialized NAM weight order as `set_weights`,
including bias/scale for mono heads. Multichannel array streams have no scale
term: updates preserve their existing output scales. All
convolution layouts are refreshed in place, including SIMD padding.

Load with `set_weights` and negotiate the processing block size off the audio
thread first. Keep the replacement weight stream in caller-owned storage. At a
block boundary, call `update_weights(&weights)` through the same exclusive mutable
model reference used for processing. There is no concurrent writer or internal
synchronization. Errors are typed (`A2WeightUpdateError`); format/report them off
the audio thread.

The update performs no heap allocation or deallocation, locking, I/O, logging,
reset, or prewarm. The loader validates the topology and stores the result
alongside the loaded weights off-thread. Each runtime update checks the exact
weight count and coefficient finiteness before writing anything.
A rejected update leaves coefficients and streaming
state intact. A successful update preserves causal history, ring cursors and the
negotiated block size; subsequent samples use the new coefficients with that
existing history. This differs from resetting and replaying the model.

This is a bounded full-weight copy/transposition, not a constant-time operation.
Hosts must budget its cost at their intended update rate. Abrupt coefficient
changes can cause audible discontinuities when using `update_weights` directly.
For an opt-in single-block linear crossfade on mono-output dynamic models
without an embedded `condition_dsp`, pre-allocate an `A2WeightCrossfadeScratch`
off-thread via `WaveNetA2Dyn::prepare_weight_crossfade_scratch(max_block)` and
call `WaveNetA2Dyn::update_weights_crossfaded(&weights, input, output, &mut scratch)`.
That path evaluates the previous coefficients from the current causal state
`S0`, restores `S0`, installs the replacement coefficients, evaluates the new
coefficients (leaving the causal state consistent with the new weights), and
blends both outputs with a midpoint linear ramp (`t = (i + 0.5) / n`).
Input storage must remain available for the duration of the call; producing or
replacing that storage is the caller's responsibility.

Measured release cost of the complete validation + repack path on the reference
host (`runtime_update_cost_probe`, AMD Ryzen 7 5700U, x86-64-v3):

| Dense dynamic topology   | Serialized weights | Cost per call |
|:------------------------ | ------------------:| -------------:|
| ch=3, bn=3, kernel=6     | 161                | 558 ns        |
| ch=5, bn=7, kernel=2     | 421                | 427 ns        |
| ch=4, bn=3, gated, k=7   | 381                | 406 ns        |
| ch=9, bn=5, blended, k=1 | 778                | 784 ns        |
| ch=8, bn=8, kernel=15    | 1562               | 1983 ns       |

These values are context, not a portable deadline guarantee: a real-time
callback that must also process audio has a 1.33 ms budget at 48 kHz/64 frames,
so the measured update alone consumes under 0.2% of a block. They do not cover
an audio signal transition; the first sample after a successful update uses the
new coefficients with the existing history, so a discontinuity is possible by
design.

## Scope and parametric models

These APIs update already-loaded models; they do not load parametric model
formats. See [Parametric model support](hyperwavenet-spec.md) for the current
scope. Supported layouts are:

- Canonical 23-layer static CH=3/8 models (with or without active FiLM slots).

- Dynamic arrays with mono or multichannel output, arbitrary loaded channel and
  bottleneck widths, input/condition widths, kernels, dilations, gating/blending
  modes, grouped convolutions (including depthwise), grouped input mixins and
  `layer1x1` projections, dense or grouped `head1x1` projections, and all eight
  active FiLM slots. `runtime_weight_count()` returns the exact
  replacement-stream size cached during loading. A failed dynamic reload
  invalidates the cached result until a successful load. Nested condition-DSP
  weights are excluded from that stream and its state is preserved.

- Cascades of supported dynamic arrays, updated atomically through
  `WaveNetA2Cascade::update_weights(&weights, head_scale)`.

Inactive or mismatched FiLM descriptors and inconsistent destination buffers
return `UnsupportedTopology`; unloaded models return `NotLoaded`. Checks use
arithmetic that detects count overflow. When a FiLM layer uses host-precomputed
modulation, `update_weights` refreshes its projection weights/biases in place
while preserving the override flag until the caller calls
`use_conditioned_modulation()` or replaces the override.

For a cascade, concatenate the per-array streams accepted by each array's
`set_weights`. Supply the separate model-level scale as `head_scale`; if the
source file has an optional trailing global scalar, remove it from the array
stream and pass it separately. If it has none, use the current model-level
scale (normally 1). Each mono array's own serialized head bias/scale stays in
that array's stream. `runtime_weight_count()` returns the exact concatenated
array-stream size and does not include the separate global scale. There is no
stream-length inference or optional scalar in the runtime contract. Nested
condition-DSP state and per-array output scales remain intact.

The cascade checks each current array's cached result, the complete stream and
the separate global scale before modifying any array. Reading the current
arrays accounts for replacements through the public array list without walking
their layers. An invalid count, non-finite coefficient or unsupported destination
in the last array cannot partially update the first.

## Validation

The `runtime_updates` unit tests compare all stored coefficient layouts with the
existing loader and compare output bit for bit after processing a nonzero prefix,
including no-op updates, changed updates, varied blocks and history wraparound.
Both CH=3/8 specialized kernels and generic convolution fallback are covered.
Dynamic tests exercise repeated changes, noncanonical kernels, differing
bottlenecks, gating/blending and multichannel coefficient packing. Cascade
tests include biased/unbiased multichannel intermediate heads, mono and
multichannel final heads, temporal heads, global scaling, live changes and
atomic rejection across array boundaries.
Invalid streams and unsupported models are rejected atomically.

The runtime-update heap tests use the shared counting allocator for repeated
successful, wrong-length and non-finite updates, including dynamic processing:

```sh
cargo test --lib runtime_updates
cargo test --test rt_constraints --features heap-audit runtime_weight_updates_are_heap_free
```
