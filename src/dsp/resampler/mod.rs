// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Native Minimum-Phase Polyphase FIR Sinc Resampler with AVX2+FMA SIMD convolution.
//!
//! Implements `NamResampler`, an RT-safe sample rate conversion engine
//! that replaces the `rubato` crate with a custom Polyphase Sinc FIR filter.
//!
//! ## Advantages over rubato (linear phase)
//!
//! - **Pre-ringing elimination**: the minimum-phase transform via Real Cepstrum
//!   concentrates all filter energy into the shortest possible delay, removing 100%
//!   of the pre-echo artifacts on guitar transients.
//! - **Algorithmic latency reduction**: ~50% less latency than equivalent linear-phase.
//! - **Vectorized convolution**: AVX2+FMA inner product with coefficients aligned
//!   to 64 bytes, saturating the processor's FMA port throughput.
//!
//! ## Architecture: Polyphase Oversampled with Interpolation
//!
//! Instead of using discrete L/M phases (impractical for L=160 at ratio 44.1→48),
//! the resampler uses an overabundant bank of 256 phases with linear interpolation
//! between adjacent phases. This yields arbitrary conversion ratios with
//! measured passband ripple < 0.05 dB and stopband ≥ 100 dB.
//!
//! ## Quality Mode
//!
//! `NamResampler::new()` produces the production default: minimum-phase polyphase
//! with TAPS_PER_PHASE (currently 64). `NamResampler::new_linear()` produces a
//! linear-phase variant for offline/mixdown use. Both are RT-safe and zero-alloc
//! in the hot path after construction.
//!
//! ## Real-Time Guarantees
//!
//! All allocation happens in `NamResampler::new()` / `new_linear()`, outside the DSP thread.
//! In the RT callback, only `process_input()` / `process_output()` are invoked —
//! zero-alloc operations that manipulate pre-allocated ring buffers.

use anyhow::{Result, bail};
use log::info;
use std::ptr;

use crate::common::diagnostics::NamErrorCode;

/// Minimum sample rate to guard against catastrophic upsampling (4 kHz).
const MIN_RATE: u32 = 4_000;

/// Maximum sample rate for stability and reasonable mem usage (384 kHz).
const MAX_RATE: u32 = 384_000;

use super::sinc_kernel::{generate_polyphase_bank, generate_polyphase_bank_linear};

mod core;
mod delay_line;

use core::ResamplerCore;

pub use core::ResamplerProgress;

enum PhaseType {
    Minimum,
    Linear,
}

impl Copy for PhaseType {}

impl Clone for PhaseType {
    fn clone(&self) -> Self {
        *self
    }
}

/// RT-safe wrapper for bidirectional Minimum-Phase Polyphase Sinc FIR resampling.
///
/// Encapsulates two independent pre-allocated engines (input + output).
/// In the DSP thread only `process_input()` / `process_output()` are called —
/// zero-alloc operations that work on pre-allocated delay lines.
///
/// When `host_rate == nam_rate`, both engines are bypassed (`None`)
/// and the hot path passes through with zero overhead.
///
/// # Examples
///
/// ```no_run
/// use neural_amp_modeler_rs::dsp::resampler::NamResampler;
///
/// let host_rate = 44_100;
/// let nam_rate = 48_000;
/// let resampler = NamResampler::new_simple(host_rate, nam_rate).expect("valid sample rates");
///
/// let latency = resampler.latency_samples(host_rate);
/// assert!(latency > 0);
/// ```
pub struct NamResampler {
    /// Input engine: `host_rate → nam_rate`. `None` = bypass.
    inner: Option<ResamplerCore>,
    /// Output engine: `nam_rate → host_rate`. `None` = bypass.
    outer: Option<ResamplerCore>,
    /// Host sample rate.
    host_rate: u32,
    /// Target NAM model rate.
    nam_rate: u32,
    /// Phase type (minimum/linear) the engines were built with, so
    /// [`reconfigure`](Self::reconfigure) rebuilds with the same character.
    phase: PhaseType,
}

impl NamResampler {
    /// Validates the sample-rate window shared by the `anyhow` and typed
    /// constructors.
    ///
    /// # Errors
    ///
    /// Returns [`NamErrorCode::ResamplerBuildFailed`] (E2200) when either
    /// `host_rate` or `nam_rate` falls outside the supported
    /// `MIN_RATE..=MAX_RATE` window. In this constructor that code is unique
    /// to rate validation: allocation failures are reported separately as
    /// [`NamErrorCode::OutOfMemory`] (E5000).
    #[inline]
    fn validate_rates(host_rate: u32, nam_rate: u32) -> Result<(), NamErrorCode> {
        if (MIN_RATE..=MAX_RATE).contains(&host_rate) && (MIN_RATE..=MAX_RATE).contains(&nam_rate) {
            Ok(())
        } else {
            Err(NamErrorCode::ResamplerBuildFailed)
        }
    }

    #[cold]
    fn new_inner(host_rate: u32, nam_rate: u32, phase: PhaseType) -> Result<Self> {
        if Self::validate_rates(host_rate, nam_rate).is_err() {
            bail!(
                "NamResampler: sample rates must be in range {}-{}, got host={} nam={}",
                MIN_RATE,
                MAX_RATE,
                host_rate,
                nam_rate
            );
        }
        Self::build_inner(host_rate, nam_rate, phase).map_err(Into::into)
    }

    #[cold]
    fn new_typed_inner(
        host_rate: u32,
        nam_rate: u32,
        phase: PhaseType,
    ) -> Result<Self, NamErrorCode> {
        Self::validate_rates(host_rate, nam_rate)?;
        Self::build_inner(host_rate, nam_rate, phase)
    }

    /// Builds the resampler pair after rate validation has passed.
    ///
    /// Every fallible step here is already typed: `generate_polyphase_bank`
    /// and `ResamplerCore::new` report allocation failure as
    /// [`NamErrorCode::OutOfMemory`].
    #[cold]
    fn build_inner(host_rate: u32, nam_rate: u32, phase: PhaseType) -> Result<Self, NamErrorCode> {
        if host_rate == nam_rate {
            let label = match phase {
                PhaseType::Minimum => "Bypass",
                PhaseType::Linear => "Linear-phase bypass",
            };
            info!(
                "[Resampler] {label}: host_rate={}, nam_rate={} (match)",
                host_rate, nam_rate
            );
            return Ok(Self {
                inner: None,
                outer: None,
                host_rate,
                nam_rate,
                phase,
            });
        }

        let gen_bank = match phase {
            PhaseType::Minimum => generate_polyphase_bank,
            PhaseType::Linear => generate_polyphase_bank_linear,
        };

        let inner = ResamplerCore::new(host_rate, nam_rate, gen_bank(host_rate, nam_rate)?)?;
        let outer = ResamplerCore::new(nam_rate, host_rate, gen_bank(nam_rate, host_rate)?)?;

        let label = match phase {
            PhaseType::Minimum => "Minimum-phase",
            PhaseType::Linear => "Linear-phase",
        };
        info!(
            "[Resampler] {label} resampler built: host_rate={}, nam_rate={}",
            host_rate, nam_rate
        );

        Ok(Self {
            inner: Some(inner),
            outer: Some(outer),
            host_rate,
            nam_rate,
            phase,
        })
    }
    /// Creates the pair of resamplers (input+output), pre-allocating all buffers.
    ///
    /// Produces a **minimum-phase** polyphase resampler — the production default.
    /// Minimum-phase eliminates pre-ringing at the cost of non-linear phase response,
    /// ideal for live monitoring where transient fidelity dominates.
    ///
    /// If `host_rate == nam_rate`, full bypass with no overhead.
    ///
    /// # Parameters
    /// - `host_rate`: Host sample rate (e.g., 44100, 48000, 96000).
    /// - `nam_rate`: NAM model rate (e.g., 48000).
    /// - `_chunk_size`: intentionally ignored. The polyphase engine is fully
    ///   variable-block — it consumes/produces arbitrary slice lengths and
    ///   holds no chunk-dependent buffers, so there is nothing to pre-size
    ///   from it. The parameter stays in the signature for source
    ///   compatibility; sample-rate/quantum renegotiation is handled by
    ///   [`reconfigure`](Self::reconfigure), which documents the same
    ///   semantics for its own `chunk_size` parameter.
    ///
    /// # Errors
    ///
    /// Returns an error if `host_rate` or `nam_rate` is outside the supported
    /// range `4_000..=384_000` Hz, or if allocation of the polyphase filter
    /// banks or internal delay lines fails (out of memory).
    ///
    /// For a typed-error counterpart (no `anyhow`), see
    /// [`new_typed`](NamResampler::new_typed).
    #[deprecated(note = "use new_simple or new_simple_typed")]
    #[cold]
    pub fn new(host_rate: u32, nam_rate: u32, _chunk_size: usize) -> Result<Self> {
        Self::new_inner(host_rate, nam_rate, PhaseType::Minimum)
    }

    /// Creates the pair of resamplers (input+output) without the unused chunk-size parameter.
    ///
    /// See [`new`](NamResampler::new) for the full parameter and error documentation.
    #[cold]
    pub fn new_simple(host_rate: u32, nam_rate: u32) -> Result<Self> {
        Self::new_inner(host_rate, nam_rate, PhaseType::Minimum)
    }

    /// Creates the pair of resamplers using **linear-phase** polyphase banks.
    ///
    /// Linear-phase preserves perfect phase linearity at the cost of pre-ringing —
    /// suitable for offline rendering and mixdown where latency is irrelevant and
    /// phase accuracy is paramount.
    ///
    /// If `host_rate == nam_rate`, full bypass with no overhead.
    ///
    /// `_chunk_size` is intentionally ignored — see [`new`](Self::new) for the
    /// rationale (fully variable-block engine, nothing chunk-dependent to
    /// pre-size).
    ///
    /// # Errors
    ///
    /// Returns an error if `host_rate` or `nam_rate` is outside the supported
    /// range `4_000..=384_000` Hz, or if allocation of the polyphase filter
    /// banks or internal delay lines fails (out of memory).
    ///
    /// For a typed-error counterpart (no `anyhow`), see
    /// [`new_linear_typed`](NamResampler::new_linear_typed).
    #[deprecated(note = "use new_linear_simple or new_linear_simple_typed")]
    #[cold]
    pub fn new_linear(host_rate: u32, nam_rate: u32, _chunk_size: usize) -> Result<Self> {
        Self::new_inner(host_rate, nam_rate, PhaseType::Linear)
    }

    /// Creates the linear-phase pair of resamplers without the unused chunk-size parameter.
    ///
    /// See [`new_linear`](NamResampler::new_linear) for the full parameter and error documentation.
    #[cold]
    pub fn new_linear_simple(host_rate: u32, nam_rate: u32) -> Result<Self> {
        Self::new_inner(host_rate, nam_rate, PhaseType::Linear)
    }

    /// Typed-error counterpart of [`new`](NamResampler::new) (minimum-phase).
    ///
    /// Identical construction and semantics, but failures are reported as a
    /// structured [`NamErrorCode`] instead of an opaque `anyhow` error, so a
    /// consumer can triage the failure without a downcast. The `anyhow`
    /// constructors remain available; deprecation/replacement is deferred to
    /// the next breaking release.
    ///
    /// # Errors
    ///
    /// - [`NamErrorCode::ResamplerBuildFailed`] (E2200) when `host_rate` or
    ///   `nam_rate` is outside `4_000..=384_000` Hz.
    /// - [`NamErrorCode::OutOfMemory`] (E5000) when allocation of the
    ///   polyphase filter banks or internal delay lines fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use neural_amp_modeler_rs::dsp::resampler::NamResampler;
    /// use neural_amp_modeler_rs::common::diagnostics::NamErrorCode;
    ///
    /// assert!(NamResampler::new_simple_typed(44_100, 48_000).is_ok());
    /// assert_eq!(
    ///     NamResampler::new_simple_typed(1_000, 48_000).err(),
    ///     Some(NamErrorCode::ResamplerBuildFailed),
    /// );
    /// ```
    #[deprecated(note = "use new_simple_typed")]
    #[cold]
    pub fn new_typed(
        host_rate: u32,
        nam_rate: u32,
        _chunk_size: usize,
    ) -> Result<Self, NamErrorCode> {
        Self::new_typed_inner(host_rate, nam_rate, PhaseType::Minimum)
    }

    /// Typed-error counterpart of [`new_simple`](NamResampler::new_simple).
    #[cold]
    pub fn new_simple_typed(host_rate: u32, nam_rate: u32) -> Result<Self, NamErrorCode> {
        Self::new_typed_inner(host_rate, nam_rate, PhaseType::Minimum)
    }

    /// Typed-error counterpart of [`new_linear`](NamResampler::new_linear)
    /// (linear-phase).
    ///
    /// # Errors
    ///
    /// Same as [`new_typed`](NamResampler::new_typed):
    /// [`NamErrorCode::ResamplerBuildFailed`] (E2200) for an out-of-range
    /// sample rate, [`NamErrorCode::OutOfMemory`] (E5000) on allocation
    /// failure.
    #[deprecated(note = "use new_linear_simple_typed")]
    #[cold]
    pub fn new_linear_typed(
        host_rate: u32,
        nam_rate: u32,
        _chunk_size: usize,
    ) -> Result<Self, NamErrorCode> {
        Self::new_typed_inner(host_rate, nam_rate, PhaseType::Linear)
    }

    /// Typed-error counterpart of
    /// [`new_linear_simple`](NamResampler::new_linear_simple).
    #[cold]
    pub fn new_linear_simple_typed(host_rate: u32, nam_rate: u32) -> Result<Self, NamErrorCode> {
        Self::new_typed_inner(host_rate, nam_rate, PhaseType::Linear)
    }

    /// Returns `true` when `host_rate == nam_rate` (bypass).
    #[inline]
    pub fn is_bypass(&self) -> bool {
        self.inner.is_none()
    }

    /// Resets both resampler engines (input + output) to their post-construction
    /// state: phase accumulators and delay lines are cleared.
    ///
    /// RT-safe: zero allocations. Useful for stream resets and resource-swap
    /// protocols where pending filter state must be discarded.
    #[inline]
    pub fn reset(&mut self) {
        if let Some(ref mut core) = self.inner {
            core.reset_state();
        }
        if let Some(ref mut core) = self.outer {
            core.reset_state();
        }
    }

    /// Reconfigures the resampler in place for a new sample-rate pair and/or
    /// block size, reusing existing allocations whenever possible.
    ///
    /// This replaces the rebuild + SPSC-swap cycle consumers previously needed
    /// for any quantum/sample-rate renegotiation: the resampler itself is
    /// mutated off the RT thread and stays valid for the running audio
    /// thread through the caller's own synchronization.
    ///
    /// # Semantics
    ///
    /// - **Same ratio** (`input_rate == host_rate()` and
    ///   `output_rate == nam_rate()`): the polyphase banks and delay-line
    ///   allocations are reused wholesale — zero allocations — and only the
    ///   streaming state (phase accumulators + delay lines) is reset.
    /// - **Changed ratio**: both engines are rebuilt with freshly generated
    ///   banks (the allocation-heavy step) using the same phase type
    ///   (minimum/linear) the resampler was constructed with. On success the
    ///   old banks are released; on failure the previous configuration is
    ///   kept intact (fail-closed).
    /// - **Equal input/output rates**: full bypass — the engines are dropped
    ///   and the hot path passes through with zero overhead.
    ///
    /// Streaming state (in-flight filter content) is always discarded,
    /// mirroring the fresh-construction semantics of the rebuild+swap
    /// protocol this API replaces.
    ///
    /// Must be called only outside the audio thread (bank generation and
    /// engine (re)construction allocate); marked `#[cold]` accordingly.
    ///
    /// `_chunk_size` is accepted for constructor symmetry and intentionally
    /// ignored, exactly like in [`new`](Self::new) — the engine is fully
    /// variable-block and holds no chunk-dependent buffers to pre-size.
    ///
    /// # Errors
    ///
    /// - [`NamErrorCode::ResamplerBuildFailed`] (E2200) when either rate is
    ///   outside `4_000..=384_000` Hz (previous configuration untouched).
    /// - [`NamErrorCode::OutOfMemory`] (E5000) when the rebuilt polyphase
    ///   banks or delay lines fail to allocate (previous configuration
    ///   untouched).
    #[cold]
    pub fn reconfigure(
        &mut self,
        input_rate: u32,
        output_rate: u32,
        _chunk_size: usize,
    ) -> Result<(), NamErrorCode> {
        Self::validate_rates(input_rate, output_rate)?;
        if input_rate == self.host_rate && output_rate == self.nam_rate {
            // Same ratio: reuse the polyphase banks and delay-line
            // allocations wholesale; only the streaming state is discarded.
            self.reset();
            return Ok(());
        }
        // Ratio changed: rebuild both engines off-RT with the same phase
        // character. `build_inner` consumes no state from `self`, so a
        // failure leaves the previous configuration untouched.
        *self = Self::build_inner(input_rate, output_rate, self.phase)?;
        Ok(())
    }

    /// Returns the host sample rate.
    #[inline]
    pub fn host_rate(&self) -> u32 {
        self.host_rate
    }

    /// Returns the NAM model rate.
    #[inline]
    pub fn nam_rate(&self) -> u32 {
        self.nam_rate
    }

    /// Returns the input-stage polyphase group delay in input-rate (`host_rate`) samples.
    ///
    /// Multiply by `output_rate as f64 / input_rate as f64` to express this
    /// delay in output-rate samples. Returns `0.0` in bypass mode.
    #[inline]
    pub fn input_group_delay(&self) -> f64 {
        match self.inner {
            Some(ref core) => core.group_delay(),
            None => 0.0,
        }
    }

    /// Computes the total latency (input + output) in host-rate samples.
    ///
    /// Uses the empirical group delay from the polyphase bank:
    /// - Linear-phase: exactly `TAPS_PER_PHASE / 2` per stage.
    /// - Minimum-phase: energy centroid of the prototype divided by NUM_PHASES.
    ///
    /// The output-stage delay is rate-converted to host-rate samples.
    ///
    /// # Parameters
    /// - `_host_rate`: Host sample rate (ignored in favor of the configured `self.host_rate`;
    ///   retained for backward compatibility and scheduled for removal in a future release).
    ///
    /// # Returns
    /// Total latency in samples at `self.host_rate()`.
    pub fn latency_samples(&self, _host_rate: u32) -> u32 {
        if self.is_bypass() {
            return 0;
        }

        let delay_in = match self.inner {
            Some(ref core) => core.group_delay(),
            None => 0.0,
        };
        let delay_out = match self.outer {
            Some(ref core) => core.group_delay() * (self.host_rate as f64 / self.nam_rate as f64),
            None => 0.0,
        };
        (delay_in + delay_out).round() as u32
    }

    /// Computes the minimum guaranteed output buffer size that accommodates
    /// all output samples produced when consuming `input_samples` at the
    /// given sample rates, including worst-case fractional phase offset
    /// and tail-phase drain.
    ///
    /// Uses integer arithmetic only (`checked_mul`, `div_ceil`) with zero
    /// heap allocations. Overflow saturates at `usize::MAX`.
    ///
    /// Consumer-neutral capacity helper (host-agnostic).
    ///
    /// # Parameters
    /// - `input_samples`: number of input samples to be processed (`0` computes
    ///   the worst-case pending tail drain capacity).
    /// - `in_rate`: input sample rate (Hz).
    /// - `out_rate`: output sample rate (Hz).
    ///
    /// # Panics
    ///
    /// Panics if `in_rate` is zero (division by zero). Callers must validate
    /// the rate before using this helper; the resampler itself never accepts a
    /// zero rate.
    #[inline]
    pub fn min_output_samples(input_samples: usize, in_rate: u32, out_rate: u32) -> usize {
        Self::min_output_samples_checked(input_samples, in_rate, out_rate)
            .expect("min_output_samples: in_rate must be non-zero")
    }

    /// Checked variant of [`Self::min_output_samples`]: returns `None` when
    /// `in_rate` is zero instead of panicking. Overflow still saturates at
    /// `usize::MAX`, as documented for the unchecked helper.
    #[inline]
    pub fn min_output_samples_checked(
        input_samples: usize,
        in_rate: u32,
        out_rate: u32,
    ) -> Option<usize> {
        if in_rate == 0 {
            return None;
        }
        if out_rate == 0 {
            return Some(0);
        }
        if in_rate == out_rate {
            return Some(input_samples);
        }

        // Upsampling (`out_rate > in_rate`) may hold up to one input-sample
        // interval of fractional phase pending from a prior output-bounded
        // call, even when `input_samples == 0`. Downsampling (`in_rate > out_rate`)
        // always has `phase_step > 1.0` input samples per output, so `input_samples == 0`
        // produces zero outputs; for `input_samples > 0`, add `+ 1` headroom to
        // absorb fixed-point `phase_step` rounding over non-dyadic ratios.
        let pending = u64::from(out_rate > in_rate);
        let headroom = u64::from(input_samples > 0 || out_rate > in_rate);
        let Some(effective_in) = (input_samples as u64).checked_add(pending) else {
            return Some(usize::MAX);
        };
        let Some(numer) = effective_in.checked_mul(out_rate as u64) else {
            return Some(usize::MAX);
        };
        let min = numer.div_ceil(in_rate as u64).saturating_add(headroom);
        Some(if min > usize::MAX as u64 {
            usize::MAX
        } else {
            min as usize
        })
    }

    /// Computes the maximum number of input samples that can be safely
    /// processed without exceeding `output_capacity` output buffer samples,
    /// given the sample rates.
    ///
    /// Uses integer arithmetic only (`checked_mul`, `div_ceil`) with zero
    /// heap allocations. Overflow saturates at `usize::MAX`.
    ///
    /// Consumer-neutral capacity helper (host-agnostic).
    ///
    /// # Parameters
    /// - `output_capacity`: available output buffer size (samples).
    /// - `in_rate`: input sample rate (Hz).
    /// - `out_rate`: output sample rate (Hz).
    ///
    /// # Panics
    ///
    /// Panics if `out_rate` is zero (division by zero). Callers must validate
    /// the rate before using this helper; the resampler itself never accepts a
    /// zero rate.
    #[inline]
    pub fn max_input_samples(output_capacity: usize, in_rate: u32, out_rate: u32) -> usize {
        Self::max_input_samples_checked(output_capacity, in_rate, out_rate)
            .expect("max_input_samples: out_rate must be non-zero")
    }

    /// Checked variant of [`Self::max_input_samples`]: returns `None` when
    /// `out_rate` is zero instead of panicking. Overflow still saturates at
    /// `usize::MAX`, as documented for the unchecked helper.
    #[inline]
    pub fn max_input_samples_checked(
        output_capacity: usize,
        in_rate: u32,
        out_rate: u32,
    ) -> Option<usize> {
        if out_rate == 0 {
            return None;
        }
        let numer = if let Some(v) = (output_capacity as u64).checked_mul(in_rate as u64) {
            v
        } else {
            return Some(usize::MAX);
        };
        let max = numer / (out_rate as u64);
        Some(if max > usize::MAX as u64 {
            usize::MAX
        } else {
            max as usize
        })
    }

    /// **Input resampling** (input path): `host_rate → nam_rate`.
    ///
    /// RT-safe: zero allocations. On bypass, copies directly.
    ///
    /// **Non-overlap precondition (R-9 / A9):** `in_*` and `out_*` slices must
    /// not overlap. The bypass path uses `copy_nonoverlapping`, which requires
    /// disjoint source/destination regions. Safe Rust guarantees this between
    /// `&[f32]` inputs and distinct `&mut [f32]` outputs; callers that reach the
    /// buffers through raw pointers (FFI/host) must uphold it themselves.
    pub fn process_input(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> ResamplerProgress {
        let Some(ref mut core) = self.inner else {
            let n = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
            // SAFETY: `n` is the minimum length of the source and destination slices,
            // so each `copy_nonoverlapping` moves `n` initialized `f32` values within
            // bounds; in/out buffers are distinct (bypass path), so no overlap.
            unsafe {
                ptr::copy_nonoverlapping(in_l.as_ptr(), out_l.as_mut_ptr(), n);
                ptr::copy_nonoverlapping(in_r.as_ptr(), out_r.as_mut_ptr(), n);
            }
            return ResamplerProgress {
                samples_read: n,
                samples_written: n,
            };
        };
        core.process_static_stereo(in_l, in_r, out_l, out_r)
    }

    /// **Output resampling** (output path): `nam_rate → host_rate`.
    ///
    /// RT-safe: zero allocations. On bypass, copies directly.
    ///
    /// **Non-overlap precondition (R-9 / A9):** `in_*` and `out_*` slices must
    /// not overlap. The bypass path uses `copy_nonoverlapping`, which requires
    /// disjoint source/destination regions. Safe Rust guarantees this between
    /// `&[f32]` inputs and distinct `&mut [f32]` outputs; callers that reach the
    /// buffers through raw pointers (FFI/host) must uphold it themselves.
    pub fn process_output(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> ResamplerProgress {
        let Some(ref mut core) = self.outer else {
            let n = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
            // SAFETY: `n` is the minimum length of source and destination slices, so
            // each `copy_nonoverlapping` copies `n` `f32` values within bounds; the
            // in/out buffers are distinct on the bypass path (no overlap).
            unsafe {
                ptr::copy_nonoverlapping(in_l.as_ptr(), out_l.as_mut_ptr(), n);
                ptr::copy_nonoverlapping(in_r.as_ptr(), out_r.as_mut_ptr(), n);
            }
            return ResamplerProgress {
                samples_read: n,
                samples_written: n,
            };
        };
        core.process_static_stereo(in_l, in_r, out_l, out_r)
    }

    /// **Mono input resampling** (input path): `host_rate → nam_rate`.
    ///
    /// RT-safe: zero allocations. On bypass, copies directly.
    ///
    /// **Non-overlap precondition (R-9 / A9):** `in_l`, `out_l` and `out_r`
    /// must not overlap. The bypass path uses `copy_nonoverlapping`, which
    /// requires disjoint source/destination regions. Safe Rust guarantees this
    /// between a `&[f32]` input and distinct `&mut [f32]` outputs; callers that
    /// reach the buffers through raw pointers (FFI/host) must uphold it
    /// themselves.
    pub fn process_input_mono(
        &mut self,
        in_l: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> ResamplerProgress {
        let Some(ref mut core) = self.inner else {
            let n = in_l.len().min(out_l.len()).min(out_r.len());
            // SAFETY: `n` is the minimum of the source and both destination lengths,
            // so both copies stay in bounds; `out_l`/`out_r` are distinct buffers and
            // distinct from `in_l`, so the regions never overlap.
            unsafe {
                ptr::copy_nonoverlapping(in_l.as_ptr(), out_l.as_mut_ptr(), n);
                ptr::copy_nonoverlapping(in_l.as_ptr(), out_r.as_mut_ptr(), n);
            }
            return ResamplerProgress {
                samples_read: n,
                samples_written: n,
            };
        };
        core.process_static_mono(in_l, out_l, out_r)
    }

    /// **Mono output resampling** (output path): `nam_rate → host_rate`.
    ///
    /// RT-safe: zero allocations. On bypass, copies directly.
    ///
    /// **Non-overlap precondition (R-9 / A9):** `in_l`, `out_l` and `out_r`
    /// must not overlap. The bypass path uses `copy_nonoverlapping`, which
    /// requires disjoint source/destination regions. Safe Rust guarantees this
    /// between a `&[f32]` input and distinct `&mut [f32]` outputs; callers that
    /// reach the buffers through raw pointers (FFI/host) must uphold it
    /// themselves.
    pub fn process_output_mono(
        &mut self,
        in_l: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> ResamplerProgress {
        let Some(ref mut core) = self.outer else {
            let n = in_l.len().min(out_l.len()).min(out_r.len());
            // SAFETY: `n` is the minimum of the source and both destination lengths,
            // so both copies stay in bounds; `out_l`/`out_r` are distinct buffers and
            // distinct from `in_l`, so the regions never overlap.
            unsafe {
                ptr::copy_nonoverlapping(in_l.as_ptr(), out_l.as_mut_ptr(), n);
                ptr::copy_nonoverlapping(in_l.as_ptr(), out_r.as_mut_ptr(), n);
            }
            return ResamplerProgress {
                samples_read: n,
                samples_written: n,
            };
        };
        core.process_static_mono(in_l, out_l, out_r)
    }
}

#[cfg(test)]
#[path = "../resampler_test.rs"]
mod resampler_test;

#[cfg(test)]
#[path = "../resampler_drain_test.rs"]
mod resampler_drain_test;
