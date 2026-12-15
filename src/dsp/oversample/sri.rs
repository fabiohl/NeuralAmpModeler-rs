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
    /// Half-band resampler for the `effective_factor`.
    os: OversampleEngine,
    /// `M` native model instances, one per polyphase class.
    phases: Vec<StaticModel>,
    /// Interleaved oversampled input (`max_block × M`).
    os_in: AlignedVec<f32>,
    /// Deinterleaved input planes (`max_block × M`, contiguous `M × N`).
    phase_in: AlignedVec<f32>,
    /// Deinterleaved output planes (`max_block × M`).
    phase_out: AlignedVec<f32>,
    /// Interleaved oversampled output (`max_block × M`).
    os_out: AlignedVec<f32>,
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
        let scratch = max_block.checked_mul(m).ok_or(NamErrorCode::OutOfMemory)?;
        Ok(Self {
            configured_factor,
            effective_factor,
            linear_bypass,
            os,
            phases,
            os_in: AlignedVec::new(scratch, 0.0)?,
            phase_in: AlignedVec::new(scratch, 0.0)?,
            phase_out: AlignedVec::new(scratch, 0.0)?,
            os_out: AlignedVec::new(scratch, 0.0)?,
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
        for model in &mut self.phases {
            model.reset(sample_rate, max_buffer)?;
        }
        Ok(())
    }

    /// Clears temporal state without running the stabilization pass.
    pub fn clear_state(&mut self) {
        self.os.reset();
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
