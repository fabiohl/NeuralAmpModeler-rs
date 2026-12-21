// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Sample-Rate-Independent (SRI) oversampling bank.
//!
//! Feeding a model trained at `fs` directly with a `M × fs` stream shortens every
//! internal `z^-1` by a factor `M`, stretching `H(e^{jω})` into `H(e^{jω/M})` and
//! shifting the tonal response by +1/+2 octaves. SRI fixes this without touching
//! the SIMD kernels:
//!
//! **Deinterleaved Polyphase Equivalence Theorem** — when every feed-forward
//! dilation is scaled by `M` (and every recurrent delay becomes `M` samples),
//! the model graph couples samples *only* within the same congruence class
//! `n ≡ p (mod M)`. Running the oversampled stream through the `M`-dilated graph
//! is therefore algebraically identical to:
//!
//! 1. deinterleaving `x_os[M·k + p] → u_p[k]` into `M` contiguous planes;
//! 2. running `M` **native** model instances, one per plane;
//! 3. reinterleaving `y_p[k] → y_os[M·k + p]`;
//! 4. downsampling `M × fs → fs`.
//!
//! The bank stores the `M` native instances plus every scratch buffer, so the
//! RT callback never allocates. All `M` phases must be advanced in lockstep
//! (`reset`, `prewarm_step`, `set_effective_layers`, `inject_rt_status_rt`):
//! a diverging phase would inject a spurious carrier at `fs/M`.
//!
//! A purely linear model (`StaticModel::Linear`) generates no aliasing, so the
//! bank keeps a single instance and reports zero added latency even when the
//! requested factor is `X2`/`X4`.

use super::kernels::{deinterleave_x2, deinterleave_x4, reinterleave_x2, reinterleave_x4};
use super::{OversampleEngine, OversampleFactor};
use crate::common::diagnostics::NamErrorCode;
use crate::common::spsc::RtStatusFlags;
use crate::loader::nam_json::NamModelData;
use crate::math::common::AlignedVec;
use crate::math::dsp::gain::crossfade_blend_ramp_mono_simd;
use crate::models::{ModelError, NamModel, StaticModel};
use std::sync::Arc;

/// Upper bound for the internal scratch planes. Mirrors the pipeline's
/// documented maximum block so a bank can be dropped into the existing
/// host contract unchanged.
const SRI_MAX_BLOCK: usize = crate::dsp::pipeline::MAX_RESAMP_BUF;

/// Pre-allocated polyphase model bank for scientifically correct oversampling.
///
/// See the module documentation for the construction and RT contract.
pub struct SriModelBank {
    /// Factor requested by the host (`Off`, `X2`, `X4`).
    configured_factor: OversampleFactor,
    /// Factor actually applied. Equals `configured_factor` except when a linear
    /// model triggers the intelligent pass-through bypass (`Off`).
    effective_factor: OversampleFactor,
    /// `true` when the active model is linear and oversampling was bypassed.
    linear_bypass: bool,
    /// Half-band resampler for the `effective_factor` (mono input + L output).
    os: OversampleEngine,
    /// Optional second half-band decimator for coupled `1→2` right output.
    ///
    /// Always `None` for `(1, 1)` models and `OversampleFactor::Off`.
    os_r: Option<OversampleEngine>,
    /// Output channel count owned by this bank (`1` for mono, `2` for coupled `1→2`).
    out_channels: usize,
    /// `M` native model instances, one per polyphase class.
    phases: Vec<StaticModel>,
    /// Interleaved oversampled input (`max_block × M`).
    os_in: AlignedVec<f32>,
    /// Deinterleaved input planes (`max_block × M`, contiguous `M × N`).
    phase_in: AlignedVec<f32>,
    /// Deinterleaved output planes for left/mono (`max_block × M`).
    phase_out: AlignedVec<f32>,
    /// Interleaved oversampled output for left/mono (`max_block × M`).
    os_out: AlignedVec<f32>,
    /// Deinterleaved output planes for coupled `1→2` right channel (empty for mono).
    phase_out_r: AlignedVec<f32>,
    /// Interleaved oversampled output for coupled `1→2` right channel (empty for mono).
    os_out_r: AlignedVec<f32>,
    /// Scratch plane for the second pass of the adaptive crossfade.
    ///
    /// Holds the first-pass output while the second pass runs, so the blend
    /// can mix them without allocating. Sized `max_block × M` (one plane per
    /// polyphase class) because the blend happens in the oversampled domain.
    xfade_scratch: AlignedVec<f32>,
    /// Snapshot of every phase's WaveNet `buffer_start` pointers, taken
    /// before the first crossfade pass.
    ///
    /// Sized for the maximum number of layer states across all phases, so the
    /// RT thread never allocates. Each phase consumes its own contiguous
    /// range, addressed through the `offset` cursor protocol.
    backup_starts: Vec<usize>,
    /// Snapshot of every phase's `buffer_start` pointers, taken *after* the
    /// first crossfade pass.
    ///
    /// Only needed when the first pass exercised more layers than the second
    /// (`first_eff > second_eff`); the extra layers must be rewound to keep
    /// them aligned with the retained ones across blocks.
    post_first_starts: Vec<usize>,
    /// Base offset of each phase's cursors inside
    /// [`backup_starts`](Self::backup_starts) and
    /// [`post_first_starts`](Self::post_first_starts).
    ///
    /// Every phase owns a contiguous range of the shared snapshot buffers, so
    /// phase `p` never reads or writes another phase's cursors.
    phase_state_bases: Vec<usize>,
    /// Maximum native-rate block size accepted by [`process`](Self::process).
    max_block: usize,
}

impl SriModelBank {
    /// Builds a bank from already-constructed native models.
    ///
    /// `models` must contain at least `factor.multiplier()` pre-warmed instances
    /// for a non-linear factor, or one instance for `Off`. Extra instances are
    /// dropped off-RT. A `Linear` model forces the intelligent bypass.
    ///
    /// # Errors
    /// Returns [`NamErrorCode::OutOfMemory`] when the scratch planes cannot be
    /// allocated, or a diagnostic error for an empty/mismatched model list.
    pub fn from_models(
        factor: OversampleFactor,
        max_block: usize,
        mut models: Vec<StaticModel>,
    ) -> Result<Self, NamErrorCode> {
        if models.is_empty() {
            return Err(NamErrorCode::InvalidModelTopology);
        }
        if max_block == 0 {
            return Err(NamErrorCode::InvalidModelTopology);
        }
        let is_linear = matches!(models[0], StaticModel::Linear(_));
        let effective = if is_linear {
            OversampleFactor::Off
        } else {
            factor
        };
        let m = effective.multiplier().max(1);
        if models.len() < m {
            return Err(NamErrorCode::InvalidModelTopology);
        }
        models.truncate(m);
        Self::assemble(factor, effective, is_linear, max_block, models)
    }

    /// Builds a bank directly from parsed model data, constructing and
    /// stabilizing the `M` native phases off-RT.
    ///
    /// This is the canonical loader path: [`StaticModel`] is intentionally not
    /// `Clone` (its SIMD kernels and scratch buffers are not shared), so the
    /// deterministic factory re-dispatches the same weights `M` times. Each
    /// instance is sized for the engine's maximum block and pre-warmed
    /// identically, which is the lockstep invariant the theorem requires.
    pub fn from_config(
        data: &NamModelData,
        factor: OversampleFactor,
        max_block: usize,
    ) -> Result<Self, ModelError> {
        if max_block == 0 {
            return Err(ModelError::new(
                NamErrorCode::InvalidModelTopology,
                "SriModelBank::from_config: max_block must be non-zero",
            ));
        }
        let linear = data.architecture == "Linear";
        let effective = if linear {
            OversampleFactor::Off
        } else {
            factor
        };
        let m = effective.multiplier().max(1);
        let sizing = max_block.max(SRI_MAX_BLOCK);
        let mut models = Vec::with_capacity(m);
        for _ in 0..m {
            // Avoid a duplicate container prewarm: the explicit sequence below
            // applies the same sizing + stabilization as the loader.
            let mut model = crate::loader::dispatcher::build_model_with_prewarm(data, false)?;
            model.set_max_buffer_size(sizing)?;
            let prev = model.prewarm_on_reset();
            model.prewarm(model.prewarm_samples().max(2048));
            model.set_prewarm_on_reset(prev);
            models.push(*model);
        }
        Self::assemble(factor, effective, linear, max_block, models).map_err(ModelError::from)
    }

    fn assemble(
        configured_factor: OversampleFactor,
        effective_factor: OversampleFactor,
        linear_bypass: bool,
        max_block: usize,
        phases: Vec<StaticModel>,
    ) -> Result<Self, NamErrorCode> {
        let m = effective_factor.multiplier();
        let os = OversampleEngine::new(effective_factor, max_block)?;
        let is_1to2 = !phases.is_empty()
            && phases
                .iter()
                .all(|p| p.in_channels() == 1 && p.num_output_channels() == 2);
        let out_channels = if is_1to2 { 2 } else { 1 };
        let os_r = if is_1to2 && effective_factor != OversampleFactor::Off {
            Some(OversampleEngine::new(effective_factor, max_block)?)
        } else {
            None
        };
        let scratch = max_block.checked_mul(m).ok_or(NamErrorCode::OutOfMemory)?;
        let scratch_r = if is_1to2 { scratch } else { 0 };
        // Every phase owns its own contiguous range of `buffer_start` cursors,
        // so the crossfade snapshots need room for the sum over all phases.
        // The `2x` factor covers the second (`post_first`) snapshot, which is
        // only taken when the first pass ran deeper than the second.
        let mut phase_state_bases = Vec::with_capacity(phases.len());
        let mut cursor = 0usize;
        for phase in &phases {
            phase_state_bases.push(cursor);
            cursor = cursor
                .checked_add(phase.buffer_state_count())
                .ok_or(NamErrorCode::OutOfMemory)?;
        }
        let state_slots = cursor.checked_mul(2).ok_or(NamErrorCode::OutOfMemory)?;
        Ok(Self {
            configured_factor,
            effective_factor,
            linear_bypass,
            os,
            os_r,
            out_channels,
            phases,
            os_in: AlignedVec::new(scratch, 0.0)?,
            phase_in: AlignedVec::new(scratch, 0.0)?,
            phase_out: AlignedVec::new(scratch, 0.0)?,
            os_out: AlignedVec::new(scratch, 0.0)?,
            phase_out_r: AlignedVec::new(scratch_r, 0.0)?,
            os_out_r: AlignedVec::new(scratch_r, 0.0)?,
            xfade_scratch: AlignedVec::new(scratch, 0.0)?,
            backup_starts: vec![0usize; state_slots],
            post_first_starts: vec![0usize; state_slots],
            phase_state_bases,
            max_block,
        })
    }

    /// Factor actually applied (`Off` for a linear bypass).
    #[inline]
    pub fn factor(&self) -> OversampleFactor {
        self.effective_factor
    }

    /// Factor originally requested by the host.
    #[inline]
    pub fn requested_factor(&self) -> OversampleFactor {
        self.configured_factor
    }

    /// `true` when the model is linear and oversampling was bypassed.
    #[inline]
    pub fn is_linear_bypass(&self) -> bool {
        self.linear_bypass
    }

    /// `true` when no oversampling is performed.
    #[inline]
    pub fn is_bypass(&self) -> bool {
        self.effective_factor == OversampleFactor::Off
    }

    /// Number of live model instances (`M`, or `1` when bypassed).
    #[inline]
    pub fn phase_count(&self) -> usize {
        self.phases.len()
    }

    /// Maximum native-rate block size the bank accepts per call.
    ///
    /// The pipeline must not hand the bank a block larger than this: the
    /// bank clamps its input to this bound, which would break the
    /// host-sample cardinality contract.
    #[inline]
    pub fn max_block(&self) -> usize {
        self.max_block
    }

    /// Returns the number of **heap** bytes owned by this bank.
    ///
    /// Sums the footprint of every polyphase model instance plus the bank's
    /// own scratch planes (deinterleaved input/output, interleaved
    /// input/output) and the half-band resampler state.
    ///
    /// The figure is a lower bound: allocator alignment padding is excluded.
    /// A bank with `M` phases costs roughly `M` times a single model, which
    /// is the budget an OOM rollback must reserve before committing to a
    /// factor.
    pub fn memory_bytes(&self) -> usize {
        let phases: usize = self.phases.iter().map(|m| m.memory_bytes()).sum();
        let snapshots = self.backup_starts.len() * std::mem::size_of::<usize>()
            + self.post_first_starts.len() * std::mem::size_of::<usize>();
        phases
            + snapshots
            + self.os.memory_bytes()
            + self.os_r.as_ref().map_or(0, OversampleEngine::memory_bytes)
            + self.os_in.memory_bytes()
            + self.phase_in.memory_bytes()
            + self.phase_out.memory_bytes()
            + self.os_out.memory_bytes()
            + self.phase_out_r.memory_bytes()
            + self.os_out_r.memory_bytes()
            + self.xfade_scratch.memory_bytes()
    }

    /// Returns `true` when every phase supports the adaptive layer-skip
    /// crossfade.
    ///
    /// The crossfade mechanism relies on the WaveNet A1 double-pass buffer
    /// rewind (`backup_buffer_starts` / `restore_buffer_starts`), which only
    /// the A1 family implements. A bank is usable with the crossfade **only**
    /// when *all* of its phases agree — a single divergent phase would break
    /// the lockstep invariant and inject a spurious carrier.
    pub fn supports_layer_skip(&self) -> bool {
        let mut phases = self.phases.iter();
        match phases.next() {
            Some(first) => first.supports_layer_skip() && phases.all(|m| m.supports_layer_skip()),
            None => false,
        }
    }

    /// Returns the number of layers in the model's graph.
    ///
    /// All phases are built from the same weights, so the count is taken from
    /// the first phase. A linear model reports `0` layers.
    pub fn layer_count(&self) -> usize {
        self.phases.first().map_or(0, |m| m.layer_count())
    }

    /// Returns `true` when the model is a recurrent (LSTM) architecture.
    ///
    /// All phases share the same architecture, so the first phase decides.
    pub fn is_lstm(&self) -> bool {
        self.phases.first().is_some_and(|m| m.is_lstm())
    }

    /// Returns `true` when the model is a WaveNet architecture.
    ///
    /// All phases share the same architecture, so the first phase decides.
    pub fn is_wavenet(&self) -> bool {
        self.phases.first().is_some_and(|m| m.is_wavenet())
    }

    /// Returns `true` when every phase is a mono `(1, 1)` model.
    ///
    /// Use [`Self::is_coupled_1x2`] to detect coupled `(1, 2)` models and
    /// [`Self::is_sri_supported`] to check whether the bank supports the loaded
    /// topology. Coupled `(2, 1)` and `(2, 2)` models remain fail-closed.
    pub fn is_mono_model(&self) -> bool {
        !self.phases.is_empty()
            && self
                .phases
                .iter()
                .all(|m| m.in_channels() == 1 && m.num_output_channels() == 1)
    }

    /// Returns `true` when every phase is a coupled mono-to-stereo `(1, 2)` model.
    pub fn is_coupled_1x2(&self) -> bool {
        self.out_channels == 2
            && !self.phases.is_empty()
            && self
                .phases
                .iter()
                .all(|m| m.in_channels() == 1 && m.num_output_channels() == 2)
    }

    /// Returns `true` when the bank supports the loaded topology:
    /// mono `(1, 1)` or coupled mono-to-stereo `(1, 2)`.
    pub fn is_sri_supported(&self) -> bool {
        self.is_mono_model() || self.is_coupled_1x2()
    }

    /// Output channel count handled by this bank (`1` for `(1, 1)`, `2` for `(1, 2)`).
    #[inline]
    pub fn out_channels(&self) -> usize {
        self.out_channels
    }

    /// Group delay in native samples. Always `0` for `Off`/linear bypass.
    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.os.latency_samples()
    }

    /// Alias of [`latency_samples`](Self::latency_samples) for PDC/SPA reporting.
    #[inline]
    pub fn effective_latency_samples(&self) -> usize {
        self.latency_samples()
    }

    /// Clears every phase and half-band delay line, then re-stabilizes all `M`
    /// phases identically. Off-RT/`reset` boundary only.
    pub fn reset(&mut self, sample_rate: u32, max_buffer: usize) -> Result<(), ModelError> {
        self.os.reset();
        if let Some(os_r) = &mut self.os_r {
            os_r.reset();
        }
        for model in &mut self.phases {
            model.reset(sample_rate, max_buffer)?;
        }
        Ok(())
    }

    /// Clears temporal state without running the stabilization pass.
    pub fn clear_state(&mut self) {
        self.os.reset();
        if let Some(os_r) = &mut self.os_r {
            os_r.reset();
        }
        for model in &mut self.phases {
            model.clear_state();
        }
    }

    /// Mirrors `prewarm_reset` across all phases.
    pub fn prewarm_reset(&mut self) {
        for model in &mut self.phases {
            model.prewarm_reset();
        }
    }

    /// Advances the split-stabilization of every phase in lockstep.
    ///
    /// Returns the largest outstanding work across the phases.
    pub fn prewarm_step(&mut self, samples: usize) -> usize {
        let mut pending = 0usize;
        for model in &mut self.phases {
            pending = pending.max(model.prewarm_step(samples));
        }
        pending
    }

    /// Mirrors `set_effective_layers` across all phases in lockstep.
    pub fn set_effective_layers(&mut self, layers: usize) {
        for model in &mut self.phases {
            model.set_effective_layers(layers);
        }
    }

    /// Mirrors `set_slimmable_size` across all phases in lockstep.
    ///
    /// The RT-safe path (`rt_status = Some(..)`) is used, so no phase may
    /// allocate or reset a submodel on the audio thread. Every phase
    /// receives the exact same quality value, which keeps the polyphase
    /// classes aligned.
    pub fn set_slimmable_size(&mut self, val: f32, rt_status: Option<&RtStatusFlags>) {
        for model in &mut self.phases {
            model.set_slimmable_size(val, rt_status);
        }
    }

    /// Mirrors `inject_rt_status_rt` across all phases in lockstep.
    pub fn inject_rt_status_rt(&mut self, rt_status: &Arc<RtStatusFlags>) {
        for model in &mut self.phases {
            model.inject_rt_status_rt(rt_status);
        }
    }

    /// Processes one native-rate block through the SRI bank.
    ///
    /// Equivalent to `upsample → deinterleave → M × process → reinterleave →
    /// downsample`. When bypassed (`Off` or linear) the call collapses to a
    /// single native `process` with zero extra instructions and zero latency.
    ///
    /// Returns the number of native samples written. Zero-allocation and
    /// lock-free on the RT path.
    #[inline]
    pub fn process(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        rt_status: Option<&RtStatusFlags>,
    ) -> usize {
        let n = input.len().min(output.len()).min(self.max_block);
        if self.out_channels != 1 {
            output[..n].fill(0.0);
            flag_contract(rt_status);
            return 0;
        }
        if self.effective_factor == OversampleFactor::Off {
            self.phases[0].process(&input[..n], &mut output[..n]);
            if n != input.len() {
                flag_contract(rt_status);
            }
            return n;
        }

        let n_os = {
            let Self {
                os,
                phases,
                os_in,
                phase_in,
                phase_out,
                os_out,
                ..
            } = self;
            run_oversampled(
                os,
                phases,
                os_in,
                phase_in,
                phase_out,
                os_out,
                &input[..n],
                rt_status,
            )
        };

        let written = self
            .os
            .downsample(&self.os_out[..n_os], &mut output[..n], rt_status);
        if written < n {
            output[written..n].fill(0.0);
            flag_contract(rt_status);
        }
        n
    }

    /// Processes one native-rate mono block through a coupled `(1, 2)` SRI bank,
    /// producing left and right stereo outputs with independent half-band
    /// decimators and the same `deinterleave_x2`/`x4` + `reinterleave_x2`/`x4`
    /// polyphase equivalence used for mono banks.
    ///
    /// Returns the number of native frames written to both output slices.
    /// Fails closed (zero-fill + contract flag + `0`) if called on a non-`1→2`
    /// bank or if a phase capacity contract is violated.
    #[inline]
    pub fn process_1to2(
        &mut self,
        input: &[f32],
        output_l: &mut [f32],
        output_r: &mut [f32],
        rt_status: Option<&RtStatusFlags>,
    ) -> usize {
        let n = input.len().min(output_l.len()).min(output_r.len());
        if n == 0 {
            return 0;
        }
        if self.out_channels != 2
            || n > self.max_block
            || self
                .phases
                .iter()
                .any(|m| m.max_process_frames().is_some_and(|mf| n > mf))
        {
            output_l[..n].fill(0.0);
            output_r[..n].fill(0.0);
            flag_contract(rt_status);
            return 0;
        }
        if self.effective_factor == OversampleFactor::Off {
            let in_ptrs = [input.as_ptr()];
            let out_ptrs = [output_l.as_mut_ptr(), output_r.as_mut_ptr()];
            // SAFETY: `self.out_channels == 2` guarantees every phase is `(1, 2)`,
            // `input`, `output_l`, and `output_r` are distinct slices of at least `n`
            // samples, and `n <= max_process_frames` was checked above.
            unsafe {
                self.phases[0].process_raw(in_ptrs.as_ptr(), out_ptrs.as_ptr(), n);
            }
            if n != input.len() {
                flag_contract(rt_status);
            }
            return n;
        }

        let n_os = {
            let Self {
                os,
                phases,
                os_in,
                phase_in,
                phase_out,
                phase_out_r,
                os_out,
                os_out_r,
                ..
            } = self;
            run_oversampled_1to2(
                os,
                phases,
                os_in,
                phase_in,
                phase_out,
                phase_out_r,
                os_out,
                os_out_r,
                &input[..n],
                rt_status,
            )
        };

        let Some(os_r) = self.os_r.as_mut() else {
            output_l[..n].fill(0.0);
            output_r[..n].fill(0.0);
            flag_contract(rt_status);
            return 0;
        };
        let written_l = self
            .os
            .downsample(&self.os_out[..n_os], &mut output_l[..n], rt_status);
        let written_r = os_r.downsample(&self.os_out_r[..n_os], &mut output_r[..n], rt_status);
        if written_l < n {
            output_l[written_l..n].fill(0.0);
            flag_contract(rt_status);
        }
        if written_r < n {
            output_r[written_r..n].fill(0.0);
            flag_contract(rt_status);
        }
        if n != input.len() {
            flag_contract(rt_status);
        }
        n
    }

    /// Crossfades the bank between two effective-layer counts.
    ///
    /// Mirrors the single-model adaptive crossfade of
    /// `dsp::pipeline::stages::inference`, but keeps **all `M` polyphase
    /// phases in strict lockstep**: every phase sees the same `old_eff`,
    /// `new_eff`, `t_start`, `t_end` and the same ramp, so the phases stay
    /// phase-aligned and the bank introduces no spurious carrier at `f_s / M`.
    ///
    /// The oversampled path upsamples **once** (preserving the half-band FIR
    /// delay-line state), then each phase runs the double-pass
    /// backup/rewind dance before the two branches are blended with
    /// [`crossfade_blend_ramp_mono_simd`], and the result is downsampled
    /// **once**.
    ///
    /// When `old_eff == new_eff` (or the model does not support the layer
    /// skip), the call degrades to a plain [`process`](Self::process) with the
    /// effective-layer count applied in lockstep.
    ///
    /// Returns the number of native samples written. Zero-allocation and
    /// lock-free on the RT path.
    #[expect(
        clippy::too_many_arguments,
        reason = "crossfade entry point needs the ramp bounds, the layer counts and the RT status"
    )]
    #[inline]
    pub fn process_crossfade(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        old_eff: usize,
        new_eff: usize,
        t_start: f32,
        t_end: f32,
        rt_status: Option<&RtStatusFlags>,
    ) -> usize {
        let n = input.len().min(output.len()).min(self.max_block);
        if self.out_channels != 1 {
            output[..n].fill(0.0);
            flag_contract(rt_status);
            return 0;
        }
        if n == 0 {
            return 0;
        }

        // Degenerate case: nothing to crossfade. Apply the layer count in
        // lockstep and delegate to the plain path.
        if old_eff == new_eff || !self.supports_layer_skip() {
            for phase in &mut self.phases {
                phase.set_effective_layers(new_eff);
            }
            return self.process(&input[..n], &mut output[..n], rt_status);
        }

        if self.effective_factor == OversampleFactor::Off {
            self.process_crossfade_native(
                &input[..n],
                &mut output[..n],
                old_eff,
                new_eff,
                t_start,
                t_end,
            );
            return n;
        }

        self.process_crossfade_oversampled(
            &input[..n],
            &mut output[..n],
            old_eff,
            new_eff,
            t_start,
            t_end,
            rt_status,
        );
        n
    }

    /// Native-rate (no oversampling) double-pass crossfade over `phases[0]`.
    ///
    /// The second-pass output lands in `xfade_scratch`, which is sized for one
    /// native block — the bypassed bank has a single phase.
    fn process_crossfade_native(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        old_eff: usize,
        new_eff: usize,
        t_start: f32,
        t_end: f32,
    ) {
        let mid_t = 0.5 * (t_start + t_end);
        let old_second = mid_t < 0.5;
        let (first_eff, second_eff) = if old_second {
            (new_eff, old_eff)
        } else {
            (old_eff, new_eff)
        };

        let n = input.len().min(output.len()).min(self.xfade_scratch.len());
        let scratch = &mut self.xfade_scratch[..n];
        // The bypassed bank has a single phase, so the cursor range starts at
        // offset 0.
        let base = self.phase_state_bases.first().copied().unwrap_or(0);

        // Pass 1 — snapshot the delay-line cursors, then run the branch that
        // will be blended *under* the other one.
        let mut offset = base;
        self.phases[0].backup_buffer_starts(&mut self.backup_starts, &mut offset);
        self.phases[0].set_effective_layers(first_eff);
        if old_second {
            self.phases[0].process(input, scratch);
        } else {
            self.phases[0].process(input, output);
        }

        // The first pass advanced the cursors of the layers it exercised. When
        // it ran *more* layers than the second pass will, those extra layers
        // must be rewound afterwards so they stay aligned with the retained
        // ones across blocks.
        if first_eff > second_eff {
            let mut post_off = base;
            self.phases[0].backup_buffer_starts(&mut self.post_first_starts, &mut post_off);
        }

        // Pass 2 — restore the cursors so the second branch starts from the
        // same state, then run it.
        let mut offset_restore = base;
        self.phases[0].restore_buffer_starts(&self.backup_starts, &mut offset_restore);
        self.phases[0].set_effective_layers(second_eff);
        if old_second {
            self.phases[0].process(input, output);
        } else {
            self.phases[0].process(input, scratch);
        }

        if first_eff > second_eff {
            let mut post_restore = base;
            self.phases[0].restore_buffer_starts(&self.post_first_starts, &mut post_restore);
        }

        let t_step = if n > 0 {
            (t_end - t_start) / n as f32
        } else {
            0.0
        };
        crossfade_blend_ramp_mono_simd(&mut output[..n], &scratch[..n], t_start, t_step);
    }

    /// Oversampled double-pass crossfade, keeping every phase in lockstep.
    #[expect(
        clippy::too_many_arguments,
        reason = "crossfade kernel needs the ramp bounds, the layer counts and the RT status"
    )]
    fn process_crossfade_oversampled(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        old_eff: usize,
        new_eff: usize,
        t_start: f32,
        t_end: f32,
        rt_status: Option<&RtStatusFlags>,
    ) {
        let m = self.effective_factor.multiplier();
        let n = input.len();

        // Upsample once so the half-band FIR delay lines advance continuously.
        let n_os = self.os.upsample(input, &mut self.os_in, rt_status);
        debug_assert_eq!(n_os, n * m);
        if n_os == 0 {
            output.fill(0.0);
            return;
        }
        let frames = n_os / m;

        // The ramp is defined over the *native* block; the oversampled block
        // spans the same time span, so the per-sample step scales by `m`.
        let t_step_os = (t_end - t_start) / n_os as f32;

        // Every phase walks the same ramp and the same branch order.
        let mid_t = 0.5 * (t_start + t_end);
        let old_second = mid_t < 0.5;
        let (first_eff, second_eff) = if old_second {
            (new_eff, old_eff)
        } else {
            (old_eff, new_eff)
        };

        // The scratch plane holds the first-pass output of *every* phase, so
        // the second pass can be blended into the phase outputs afterwards.
        let scratch_frames = frames.min(self.xfade_scratch.len() / m);

        // --- Deinterleave the oversampled block into the per-phase planes ---
        {
            let Self {
                os_in, phase_in, ..
            } = self;
            deinterleave_phases(&os_in[..n_os], phase_in, m, frames);
        }

        // --- Pass 1: snapshot + run the under-weighted branch -------------
        //
        // Each phase writes its cursor snapshot into its *own* contiguous
        // range of `backup_starts`, addressed through `phase_state_bases`, so
        // the phases never disturb each other's delay-line state.
        {
            let Self {
                phases,
                phase_in,
                phase_out,
                xfade_scratch,
                backup_starts,
                phase_state_bases,
                ..
            } = self;
            for (p, phase) in phases.iter_mut().enumerate() {
                let in_slice = phase_plane(phase_in, frames, p);
                let mut offset = phase_state_bases[p];
                phase.backup_buffer_starts(backup_starts, &mut offset);
                phase.set_effective_layers(first_eff);
                if old_second {
                    phase.process(in_slice, phase_plane_mut(xfade_scratch, scratch_frames, p));
                } else {
                    phase.process(in_slice, phase_plane_mut(phase_out, frames, p));
                }
            }
        }

        // --- Snapshot the post-first state where the first pass ran deeper --
        if first_eff > second_eff {
            let Self {
                phases,
                post_first_starts,
                phase_state_bases,
                ..
            } = self;
            for (p, phase) in phases.iter().enumerate() {
                let mut post_off = phase_state_bases[p];
                phase.backup_buffer_starts(post_first_starts, &mut post_off);
            }
        }

        // --- Pass 2: restore + run the dominant branch ----------------------
        {
            let Self {
                phases,
                phase_in,
                phase_out,
                xfade_scratch,
                backup_starts,
                phase_state_bases,
                ..
            } = self;
            for (p, phase) in phases.iter_mut().enumerate() {
                let in_slice = phase_plane(phase_in, frames, p);
                let mut offset_restore = phase_state_bases[p];
                phase.restore_buffer_starts(backup_starts, &mut offset_restore);
                phase.set_effective_layers(second_eff);
                if old_second {
                    phase.process(in_slice, phase_plane_mut(phase_out, frames, p));
                } else {
                    phase.process(in_slice, phase_plane_mut(xfade_scratch, scratch_frames, p));
                }
            }
        }

        if first_eff > second_eff {
            let Self {
                phases,
                post_first_starts,
                phase_state_bases,
                ..
            } = self;
            for (p, phase) in phases.iter_mut().enumerate() {
                let mut post_restore = phase_state_bases[p];
                phase.restore_buffer_starts(post_first_starts, &mut post_restore);
            }
        }

        // --- Blend both branches with the shared ramp -----------------------
        //
        // The ramp is a function of the *interleaved* oversampled timeline:
        // plane `p`, sample `k` sits at interleaved index `M * k + p`, so its
        // ramp value is `t_start + (M * k + p) * t_step_os`. Blending each
        // plane with that phase-specific start and step reproduces exactly the
        // interleaved ramp, and keeps every phase on the same continuous
        // blend curve. Blending the planes with a shared per-plane ramp would
        // advance the blend `M` times too fast and fold a spurious carrier
        // down to `fs / M`.
        let ramp_step = t_step_os * m as f32;
        for p in 0..self.phases.len() {
            let phase_t_start = t_start + p as f32 * t_step_os;
            crossfade_blend_ramp_mono_simd(
                phase_plane_mut(&mut self.phase_out, frames, p),
                phase_plane(&self.xfade_scratch, scratch_frames, p),
                phase_t_start,
                ramp_step,
            );
        }

        // --- Reinterleave + downsample once -------------------------------
        {
            let Self {
                phase_out, os_out, ..
            } = self;
            reinterleave_phases(phase_out, os_out, m, frames);
        }
        let written = self
            .os
            .downsample(&self.os_out[..n_os], &mut output[..n], rt_status);
        if written < n {
            output[written..n].fill(0.0);
            flag_contract(rt_status);
        }
    }

    /// Applies the slimmable quality tier to every phase in lockstep.
    ///
    /// Off-RT helper: it mutates the model topology, so it must not be called
    /// from the audio thread.
    pub fn set_slimmable_size_immediate(&mut self, size_value: f32) -> Result<(), ModelError> {
        for phase in &mut self.phases {
            phase.set_slimmable_size_immediate(size_value)?;
        }
        Ok(())
    }

    /// Renders the oversampled (pre-downsample) bank output into `os_out`.
    ///
    /// Exposed for the equivalence oracle and for hosts that need to inspect
    /// the oversampled domain. Returns the number of oversampled samples.
    #[cfg(any(test, feature = "testing"))]
    #[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
    pub fn process_oversampled(
        &mut self,
        input: &[f32],
        os_out: &mut [f32],
        rt_status: Option<&RtStatusFlags>,
    ) -> usize {
        let m = self.effective_factor.multiplier();
        let n = input.len().min(self.max_block).min(os_out.len() / m.max(1));
        if self.effective_factor == OversampleFactor::Off {
            self.phases[0].process(&input[..n], &mut os_out[..n]);
            return n;
        }
        {
            let Self {
                os,
                phases,
                os_in,
                phase_in,
                phase_out,
                ..
            } = self;
            run_oversampled(
                os,
                phases,
                os_in,
                phase_in,
                phase_out,
                os_out,
                &input[..n],
                rt_status,
            )
        }
    }

    /// Renders the oversampled (pre-downsample) stereo output of a coupled
    /// `(1, 2)` bank into `os_out_l` and `os_out_r`.
    #[cfg(any(test, feature = "testing"))]
    #[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
    pub fn process_oversampled_1to2(
        &mut self,
        input: &[f32],
        os_out_l: &mut [f32],
        os_out_r: &mut [f32],
        rt_status: Option<&RtStatusFlags>,
    ) -> usize {
        if self.out_channels != 2 {
            return 0;
        }
        let m = self.effective_factor.multiplier();
        let n = input
            .len()
            .min(self.max_block)
            .min(os_out_l.len() / m.max(1))
            .min(os_out_r.len() / m.max(1));
        if self.effective_factor == OversampleFactor::Off {
            let in_ptrs = [input.as_ptr()];
            let out_ptrs = [os_out_l.as_mut_ptr(), os_out_r.as_mut_ptr()];
            // SAFETY: `self.out_channels == 2`, disjoint slices of length >= n.
            unsafe {
                self.phases[0].process_raw(in_ptrs.as_ptr(), out_ptrs.as_ptr(), n);
            }
            return n;
        }
        let Self {
            os,
            phases,
            os_in,
            phase_in,
            phase_out,
            phase_out_r,
            ..
        } = self;
        run_oversampled_1to2(
            os,
            phases,
            os_in,
            phase_in,
            phase_out,
            phase_out_r,
            os_out_l,
            os_out_r,
            &input[..n],
            rt_status,
        )
    }
}

/// Fans the upsample/deinterleave/process/reinterleave steps over the `M`
/// phase planes for a coupled `(1, 2)` model.
#[expect(
    clippy::too_many_arguments,
    reason = "splits the bank fields to satisfy the borrow checker without allocating"
)]
#[inline(always)]
fn run_oversampled_1to2(
    os: &mut OversampleEngine,
    phases: &mut [StaticModel],
    os_in: &mut [f32],
    phase_in: &mut [f32],
    phase_out_l: &mut [f32],
    phase_out_r: &mut [f32],
    os_out_l: &mut [f32],
    os_out_r: &mut [f32],
    input: &[f32],
    rt_status: Option<&RtStatusFlags>,
) -> usize {
    let m = os.factor().multiplier();
    let n_os = os.upsample(input, os_in, rt_status);
    debug_assert_eq!(n_os, input.len() * m);
    let n = n_os / m;
    match m {
        2 => {
            let (p0_in, p1_in) = phase_in[..n_os].split_at_mut(n);
            deinterleave_x2(&os_in[..n_os], p0_in, p1_in);
            let (p0_l, p1_l) = phase_out_l[..n_os].split_at_mut(n);
            let (p0_r, p1_r) = phase_out_r[..n_os].split_at_mut(n);
            for ((phase, (pin, pl)), pr) in phases
                .iter_mut()
                .zip([p0_in, p1_in].into_iter().zip([p0_l, p1_l]))
                .zip([p0_r, p1_r])
            {
                let in_ptrs = [pin.as_ptr()];
                let out_ptrs = [pl.as_mut_ptr(), pr.as_mut_ptr()];
                // SAFETY: caller verified `(1, 2)` topology and disjoint `n`-sample planes.
                unsafe {
                    phase.process_raw(in_ptrs.as_ptr(), out_ptrs.as_ptr(), n);
                }
            }
            let (p0_l, p1_l) = phase_out_l[..n_os].split_at(n);
            let (p0_r, p1_r) = phase_out_r[..n_os].split_at(n);
            reinterleave_x2(p0_l, p1_l, &mut os_out_l[..n_os]);
            reinterleave_x2(p0_r, p1_r, &mut os_out_r[..n_os]);
        }
        4 => {
            let (p0_in, rest_in) = phase_in[..n_os].split_at_mut(n);
            let (p1_in, rest_in) = rest_in.split_at_mut(n);
            let (p2_in, p3_in) = rest_in.split_at_mut(n);
            deinterleave_x4(&os_in[..n_os], p0_in, p1_in, p2_in, p3_in);
            let (p0_l, rest_l) = phase_out_l[..n_os].split_at_mut(n);
            let (p1_l, rest_l) = rest_l.split_at_mut(n);
            let (p2_l, p3_l) = rest_l.split_at_mut(n);
            let (p0_r, rest_r) = phase_out_r[..n_os].split_at_mut(n);
            let (p1_r, rest_r) = rest_r.split_at_mut(n);
            let (p2_r, p3_r) = rest_r.split_at_mut(n);
            for ((phase, (pin, pl)), pr) in phases
                .iter_mut()
                .zip(
                    [p0_in, p1_in, p2_in, p3_in]
                        .into_iter()
                        .zip([p0_l, p1_l, p2_l, p3_l]),
                )
                .zip([p0_r, p1_r, p2_r, p3_r])
            {
                let in_ptrs = [pin.as_ptr()];
                let out_ptrs = [pl.as_mut_ptr(), pr.as_mut_ptr()];
                // SAFETY: caller verified `(1, 2)` topology and disjoint `n`-sample planes.
                unsafe {
                    phase.process_raw(in_ptrs.as_ptr(), out_ptrs.as_ptr(), n);
                }
            }
            let (p0_l, rest_l) = phase_out_l[..n_os].split_at(n);
            let (p1_l, rest_l) = rest_l.split_at(n);
            let (p2_l, p3_l) = rest_l.split_at(n);
            let (p0_r, rest_r) = phase_out_r[..n_os].split_at(n);
            let (p1_r, rest_r) = rest_r.split_at(n);
            let (p2_r, p3_r) = rest_r.split_at(n);
            reinterleave_x4(p0_l, p1_l, p2_l, p3_l, &mut os_out_l[..n_os]);
            reinterleave_x4(p0_r, p1_r, p2_r, p3_r, &mut os_out_r[..n_os]);
        }
        _ => unreachable!("OversampleFactor only yields M ∈ {{1, 2, 4}}"),
    }
    n_os
}

/// Fans the upsample/deinterleave/process/reinterleave steps over the `M`
/// phase planes. Returns the oversampled sample count.
#[expect(
    clippy::too_many_arguments,
    reason = "splits the bank fields to satisfy the borrow checker without allocating"
)]
#[inline(always)]
fn run_oversampled(
    os: &mut OversampleEngine,
    phases: &mut [StaticModel],
    os_in: &mut [f32],
    phase_in: &mut [f32],
    phase_out: &mut [f32],
    os_out: &mut [f32],
    input: &[f32],
    rt_status: Option<&RtStatusFlags>,
) -> usize {
    let m = os.factor().multiplier();
    let n_os = os.upsample(input, os_in, rt_status);
    debug_assert_eq!(n_os, input.len() * m);
    let n = n_os / m;
    match m {
        2 => {
            let (p0_in, p1_in) = phase_in[..n_os].split_at_mut(n);
            deinterleave_x2(&os_in[..n_os], p0_in, p1_in);
            let (p0_out, p1_out) = phase_out[..n_os].split_at_mut(n);
            phases[0].process(p0_in, p0_out);
            phases[1].process(p1_in, p1_out);
            reinterleave_x2(p0_out, p1_out, &mut os_out[..n_os]);
        }
        4 => {
            let (p0_in, rest_in) = phase_in[..n_os].split_at_mut(n);
            let (p1_in, rest_in) = rest_in.split_at_mut(n);
            let (p2_in, p3_in) = rest_in.split_at_mut(n);
            deinterleave_x4(&os_in[..n_os], p0_in, p1_in, p2_in, p3_in);
            let (p0_out, rest_out) = phase_out[..n_os].split_at_mut(n);
            let (p1_out, rest_out) = rest_out.split_at_mut(n);
            let (p2_out, p3_out) = rest_out.split_at_mut(n);
            phases[0].process(p0_in, p0_out);
            phases[1].process(p1_in, p1_out);
            phases[2].process(p2_in, p2_out);
            phases[3].process(p3_in, p3_out);
            reinterleave_x4(p0_out, p1_out, p2_out, p3_out, &mut os_out[..n_os]);
        }
        _ => unreachable!("OversampleFactor only yields M ∈ {{1, 2, 4}}"),
    }
    n_os
}

/// Latches the host-contract violation flag when a malformed block was truncated.
#[inline(always)]
fn flag_contract(rt_status: Option<&RtStatusFlags>) {
    if let Some(rt) = rt_status {
        rt.set_flag(crate::common::spsc::RT_STATUS_HOST_CONTRACT_VIOLATION);
    }
}

/// Returns the `p`-th phase plane of a deinterleaved buffer.
///
/// The planes are laid out contiguously: plane `p` occupies
/// `[p * frames, (p + 1) * frames)`.
#[inline(always)]
fn phase_plane(planes: &[f32], frames: usize, p: usize) -> &[f32] {
    let base = p * frames;
    &planes[base..base + frames]
}

/// Mutable counterpart of [`phase_plane`].
#[inline(always)]
fn phase_plane_mut(planes: &mut [f32], frames: usize, p: usize) -> &mut [f32] {
    let base = p * frames;
    &mut planes[base..base + frames]
}

/// Deinterleaves an oversampled block into `m` contiguous phase planes.
///
/// Dispatches to the SIMD `x2` / `x4` kernels. `m` is either `2` or `4`.
#[inline]
fn deinterleave_phases(interleaved: &[f32], planes: &mut [f32], m: usize, frames: usize) {
    match m {
        2 => {
            let (p0, p1) = planes[..frames * 2].split_at_mut(frames);
            deinterleave_x2(interleaved, p0, p1);
        }
        4 => {
            let (p0, rest) = planes[..frames * 4].split_at_mut(frames);
            let (p1, rest) = rest.split_at_mut(frames);
            let (p2, p3) = rest.split_at_mut(frames);
            deinterleave_x4(interleaved, p0, p1, p2, p3);
        }
        _ => unreachable!("OversampleFactor only yields M ∈ {{1, 2, 4}}"),
    }
}

/// Reinterleaves `m` contiguous phase planes into one oversampled block.
///
/// The inverse of [`deinterleave_phases`].
#[inline]
fn reinterleave_phases(planes: &[f32], interleaved: &mut [f32], m: usize, frames: usize) {
    match m {
        2 => {
            let (p0, p1) = planes[..frames * 2].split_at(frames);
            reinterleave_x2(p0, p1, interleaved);
        }
        4 => {
            let (p0, rest) = planes[..frames * 4].split_at(frames);
            let (p1, rest) = rest.split_at(frames);
            let (p2, p3) = rest.split_at(frames);
            reinterleave_x4(p0, p1, p2, p3, interleaved);
        }
        _ => unreachable!("OversampleFactor only yields M ∈ {{1, 2, 4}}"),
    }
}

/// Stereo SRI bank delivered together to the RT thread.
///
/// Mirrors [`super::OsEnginePair`]: L/R banks share a generation so stale
/// rebuild envelopes can be rejected before installation.
pub struct SriBankPair {
    /// Request generation this pair was built for.
    pub generation: u64,
    /// Left channel bank.
    pub l: Box<SriModelBank>,
    /// Optional right channel bank (mono models leave this `None`).
    pub r: Option<Box<SriModelBank>>,
}

#[cfg(test)]
#[path = "sri_test.rs"]
mod sri_test;
