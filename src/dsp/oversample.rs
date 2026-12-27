// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Half-Band Oversampling Engine for the neural stage.
//!
//! Implements optional 2×/4× oversampling around the neural model to reduce
//! aliasing from non-linear activations, following the half-band filter design
//! principles of Kahles, Esqueda & Välimäki (JAES 2019).
//!
//! ## Polyphase Half-Band Filter Design & Efficiency
//!
//! Each 2× stage employs a symmetric Kaiser-windowed half-band FIR filter
//! (25 taps, `D = 12`, `beta = 12.0`, stop-band rejection > 100 dB).
//!
//! A half-band filter is defined by the frequency symmetry `H(e^{j*w}) + H(e^{j*(pi - w)}) = 1`,
//! meaning its impulse response satisfies:
//! - `h[D] = 0.5` (normalized center tap)
//! - `h[D ± 2k] = 0` for all integers `k != 0` (all other even offsets are strictly zero)
//! - `h[D ± (2k - 1)] != 0` (only odd offsets carry non-zero coefficients)
//!
//! This structural property yields a 2:1 reduction in Multiply-Accumulate (MAC) operations:
//! - **Upsampler (1 -> 2)**: zero-stuffing `x[n]` followed by filtering.
//!   - Even sub-phase: reads the single center tap `x[n - D/2] * h[D]` (direct scaled delay).
//!   - Odd sub-phase: convolved with the 12 non-zero odd taps using SIMD AVX2 FMA.
//! - **Downsampler (2 -> 1)**: anti-aliasing filtering followed by 2:1 decimation.
//!   - Evaluated via dual delay lines (even and odd phase streams), eliminating redundant
//!     evaluations of discarded output samples.
//!
//! ## RT-Safety
//!
//! All allocation is performed in `OversampleEngine::new()`. During `process()`,
//! only pre-allocated buffers are used — zero alloc, zero heap-drop.
//!
//! Factor changes require rebuilding or swapping off-RT, following the same
//! protocol as model hot-swapping.
//!
//! ## Sample-Rate-Independent (SRI) polyphase bank
//!
//! Feeding a fixed-rate model directly at `M × fs` shortens every internal
//! delay by `M`, shifting the tonal response by +1/+2 octaves. SriModelBank
//! fixes this with the Deinterleaved Polyphase Equivalence Theorem: the `M`
//! dilated graph is decomposed into `M` independent congruence classes, each
//! served by one native model instance, then reinterleaved and downsampled.
//! See the `sri` and `kernels` submodules for the RT contract and the AVX2/NEON
//! deinterleave/reinterleave primitives.

use super::stage::X2Stage;
use crate::common::diagnostics::NamErrorCode;
use crate::common::spsc::{RT_STATUS_HOST_CONTRACT_VIOLATION, RtStatusFlags};
use crate::math::common::AlignedVec;

mod kernels;
mod sri;

pub use kernels::{deinterleave_x2, deinterleave_x4, reinterleave_x2, reinterleave_x4};
pub use sri::{SriBankPair, SriModelBank};

/// Half-band FIR filter length (≡ 1 mod 4 so D=HB_TAPS/2 is even).
/// 25 taps, D=12. Kaiser β=12 → >100 dB stop-band rejection.
pub(crate) const HB_TAPS: usize = 25;
/// Filter delay (group delay = HB_TAPS/2 = 12 samples at the rate of the
/// stage where the filter runs: native rate for a single stage, 2× rate for
/// the second stage of 4× oversampling).
pub(crate) const HB_DELAY: usize = HB_TAPS / 2;

/// Oversampling factor.
#[non_exhaustive]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
pub enum OversampleFactor {
    /// No oversampling — pass-through with zero overhead.
    #[default]
    Off,
    /// 2× oversampling (one half-band stage).
    X2,
    /// 4× oversampling (two cascaded half-band stages).
    X4,
}

impl OversampleFactor {
    /// Creates an `OversampleFactor` from a host parameter value (0.0, 1.0, 2.0).
    pub fn from_f32(val: f32) -> Self {
        match val.round() as i32 {
            1 => Self::X2,
            2 => Self::X4,
            _ => Self::Off,
        }
    }

    /// Converts to its host parameter value (0.0, 1.0, 2.0).
    pub fn to_f32(self) -> f32 {
        match self {
            Self::Off => 0.0,
            Self::X2 => 1.0,
            Self::X4 => 2.0,
        }
    }

    /// Returns the sample count multiplier (1, 2, or 4).
    #[inline]
    pub const fn multiplier(self) -> usize {
        match self {
            Self::Off => 1,
            Self::X2 => 2,
            Self::X4 => 4,
        }
    }

    /// Returns the number of cascaded 2× stages (0, 1, or 2).
    #[inline]
    pub const fn stage_count(self) -> usize {
        match self {
            Self::Off => 0,
            Self::X2 => 1,
            Self::X4 => 2,
        }
    }
}

/// Typed bundle of oversampling stages, eliminating `Option::unwrap`
/// on the RT hot-path. Variant discriminant is a zero-cost compile-time
/// guarantee that the stages (when present) are always valid.
enum OsStages {
    Off,
    X2 {
        stage1: X2Stage,
    },
    X4 {
        stage1: X2Stage,
        stage2: Box<X2Stage>,
    },
}

/// RT-safe half-band oversampling engine.
///
/// Wraps 1–2 cascaded 2× stages. Off mode is zero-cost pass-through
/// (no state, infallible `copy_nonoverlapping`).
///
/// ## Usage (per stereo channel)
///
/// ```
/// use neural_amp_modeler_rs::dsp::oversample::{OversampleEngine, OversampleFactor};
///
/// const BLOCK_SIZE: usize = 128;
/// let mut engine = OversampleEngine::new(OversampleFactor::X2, BLOCK_SIZE)
///     .expect("Failed to create oversampling engine");
///
/// let input = [0.1_f32; BLOCK_SIZE];
/// let mut os_up_buf = [0.0_f32; BLOCK_SIZE * 2];
/// let mut os_model_buf = [0.0_f32; BLOCK_SIZE * 2];
/// let mut output = [0.0_f32; BLOCK_SIZE];
///
/// // 1. Upsample model-rate input to oversampled rate
/// let n_os = engine.upsample(&input, &mut os_up_buf, None);
/// // 2. Model processes at oversampled rate (simulated)
/// os_model_buf[..n_os].copy_from_slice(&os_up_buf[..n_os]);
/// // 3. Downsample back to native rate
/// let n_out = engine.downsample(&os_model_buf[..n_os], &mut output, None);
/// assert_eq!(n_out, BLOCK_SIZE);
/// ```
pub struct OversampleEngine {
    factor: OversampleFactor,
    stages: OsStages,
    /// Scratch for X4 cascaded inter-stage (2× intermediate).
    /// Sized for max_input × 2 (the intermediate upsampled rate between stages).
    inter_buf: AlignedVec<f32>,
    max_samples: usize,
}

impl OversampleEngine {
    /// Creates a new engine with pre-allocated buffers.
    ///
    /// `max_input_samples`: max block size at native model rate
    /// (e.g., `MAX_RESAMP_BUF = 8192`).
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use neural_amp_modeler_rs::dsp::oversample::{OversampleEngine, OversampleFactor};
    ///
    /// const BLOCK_SIZE: usize = 128;
    /// let mut engine = OversampleEngine::new(OversampleFactor::X4, BLOCK_SIZE)
    ///     .expect("Failed to create oversampling engine");
    ///
    /// // Upsample → model processes at 4× rate → downsample back
    /// let multiplier = OversampleFactor::X4.multiplier();
    /// let input = [0.1_f32; BLOCK_SIZE];
    /// let mut os_buf = [0.0_f32; BLOCK_SIZE * 4];
    /// let mut output = [0.0_f32; BLOCK_SIZE];
    /// let n_os = engine.upsample(&input, &mut os_buf, None);
    /// engine.downsample(&os_buf[..n_os], &mut output, None);
    /// ```
    pub fn new(factor: OversampleFactor, max_input_samples: usize) -> Result<Self, NamErrorCode> {
        let inter_size = if factor.stage_count() >= 2 {
            max_input_samples * 2
        } else {
            1
        };

        let stages = match factor {
            OversampleFactor::Off => OsStages::Off,
            OversampleFactor::X2 => OsStages::X2 {
                stage1: X2Stage::new()?,
            },
            OversampleFactor::X4 => OsStages::X4 {
                stage1: X2Stage::new()?,
                stage2: Box::new(X2Stage::new()?),
            },
        };
        Ok(Self {
            factor,
            stages,
            inter_buf: AlignedVec::new(inter_size, 0.0f32)?,
            max_samples: max_input_samples,
        })
    }

    /// Returns the current oversampling factor.
    #[inline]
    pub fn factor(&self) -> OversampleFactor {
        self.factor
    }

    /// Resets the engine to its post-construction state: clears every half-band
    /// stage delay line, phase counter and the X4 inter-stage scratch buffer.
    ///
    /// In-place and zero-alloc (RT-safe) — no instance is rebuilt or dropped.
    /// Preserves the configured `factor`/`max_samples`; a subsequent
    /// `upsample`/`downsample` is bit-identical to a freshly constructed
    /// engine with the same factor.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.inter_buf.fill(0.0);
        match &mut self.stages {
            OsStages::Off => {}
            OsStages::X2 { stage1 } => stage1.reset(),
            OsStages::X4 { stage1, stage2 } => {
                stage1.reset();
                stage2.reset();
            }
        }
    }

    /// Returns `true` when oversampling is bypassed (Off).
    #[inline]
    pub fn is_bypass(&self) -> bool {
        matches!(self.stages, OsStages::Off)
    }

    /// Returns the number of heap bytes owned by this engine.
    ///
    /// Covers the half-band delay lines of every cascaded stage plus the
    /// inter-stage scratch buffer. The bypassed (`Off`) engine owns only the
    /// one-element scratch placeholder, so it reports a negligible footprint.
    ///
    /// Used by hosts to size their OOM rollback budget before committing to an
    /// oversampling factor.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        let stages = match &self.stages {
            OsStages::Off => 0,
            OsStages::X2 { stage1 } => stage1.memory_bytes(),
            OsStages::X4 { stage1, stage2 } => stage1.memory_bytes() + stage2.memory_bytes(),
        };
        stages + self.inter_buf.memory_bytes()
    }

    /// Returns the group delay in samples at the native (model) rate.
    ///
    /// ## Mathematical Derivation
    /// Each 2× half-band stage uses a linear-phase Type I FIR of length `N = 25`
    /// taps. The phase response is linear with constant group delay
    /// `tau_g = (N - 1) / 2 = 12` samples **at the stage's processing rate**.
    ///
    /// For a full upsample -> neural processing -> downsample round trip, the
    /// delay must be converted to the native rate per stage:
    /// - Stage 1 (`X2`, running at 2×) up + down: `12 / 2 + 12 / 2 = 6 + 6 = 12`
    ///   native samples.
    /// - Stage 2 (`X4`, running at 4×) up + down: `12 / 4 + 12 / 4 = 3 + 3 = 6`
    ///   native samples.
    /// - Cascaded 4× total: `12 + 6 = 18` native samples (the previous
    ///   `2 * 12 = 24` figure double-counted stage 2 at the native rate instead
    ///   of its own 4× rate).
    ///
    /// ### Latency Table (measured against an impulse; see
    /// `dsp::oversample::tests::latency_matches_impulse_peak`)
    /// - `Off` -> 0 samples (zero added delay).
    /// - `X2`  -> 12 samples (0.25 ms @ 48 kHz).
    /// - `X4`  -> 18 samples (0.375 ms @ 48 kHz).
    #[inline]
    pub fn latency_samples(&self) -> usize {
        // Measured: impulse-peak round-trip delay is X2 = 12, X4 = 18 native
        // samples (see `dsp::oversample::tests::latency_matches_impulse_peak`).
        match self.factor {
            OversampleFactor::Off => 0,
            OversampleFactor::X2 => HB_DELAY,
            OversampleFactor::X4 => HB_DELAY + HB_DELAY / 2,
        }
    }

    /// Returns the required length in samples for external oversampling scratch buffers.
    ///
    /// When oversampling is disabled ([`OversampleFactor::Off`]), no external scratch buffer is needed,
    /// returning `0`. For active oversampling (`X2`, `X4`), returns `max_block * factor.multiplier()`.
    ///
    /// This enables host applications to bypass allocation of oversample buffers when
    /// oversampling is off (saving up to 512 KiB per channel).
    #[inline]
    pub const fn required_scratch_len(factor: OversampleFactor, max_block: usize) -> usize {
        match factor {
            OversampleFactor::Off => 0,
            factor => max_block * factor.multiplier(),
        }
    }

    /// Upsamples mono input from native rate to oversampled rate.
    ///
    /// `output` must have room for `input.len() * factor.multiplier()` samples.
    /// Returns number of oversampled samples written.
    ///
    /// **Non-overlap precondition (R-9 / A9):** `input` and `output` must not
    /// overlap. When oversampling is bypassed (`OversampleFactor::Off`), this
    /// method copies with `copy_nonoverlapping`, whose contract requires the
    /// source and destination regions to be disjoint. Safe Rust guarantees this
    /// between a `&[f32]` and a distinct `&mut [f32]`; callers that reach the
    /// buffers through raw pointers (FFI/host) must uphold it themselves.
    ///
    /// Fail-closed (F-05): the output capacity contract is enforced in release
    /// builds, not just by `debug_assert!`. When `output` is smaller than
    /// required, the processed input is clamped so the stages never write past
    /// `output`, and `RT_STATUS_HOST_CONTRACT_VIOLATION` is raised when
    /// `rt_status` is provided.
    ///
    /// Input blocks larger than `max_samples` are truncated defensively:
    /// when `rt_status` is provided the truncation raises
    /// `RT_STATUS_HOST_CONTRACT_VIOLATION` — no more silent truncation.
    pub fn upsample(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        rt_status: Option<&RtStatusFlags>,
    ) -> usize {
        let multiplier = self.factor.multiplier();
        let mut n_in = input.len().min(self.max_samples);
        // F-05: clamp to the output capacity so the half-band stages always
        // write within `output` (previously release builds relied on a
        // `debug_assert!` + `core::hint::assert_unchecked`, which was UB).
        n_in = n_in.min(output.len() / multiplier);
        if n_in != input.len()
            && let Some(rt) = rt_status
        {
            rt.set_flag(RT_STATUS_HOST_CONTRACT_VIOLATION);
        }
        let input = &input[..n_in];
        debug_assert!(input.len() <= self.max_samples);
        debug_assert!(output.len() >= input.len() * self.factor.multiplier());

        match &mut self.stages {
            OsStages::Off => {
                let n = input.len().min(output.len());
                // SAFETY: both input and output are valid for `n` elements
                // (`n` is the minimum of both lengths, computed from the
                // caller-provided slices which are already in scope). The
                // regions do not overlap because `output` is a distinct
                // mutable buffer.
                unsafe {
                    core::ptr::copy_nonoverlapping(input.as_ptr(), output.as_mut_ptr(), n);
                }
                n
            }
            OsStages::X2 { stage1 } => stage1.upsample(input, output),
            OsStages::X4 { stage1, stage2 } => {
                let n_x2 = stage1.upsample(input, &mut self.inter_buf[..input.len() * 2]);
                stage2.upsample(&self.inter_buf[..n_x2], output)
            }
        }
    }

    /// Downsamples mono input from oversampled rate back to native rate.
    ///
    /// `output` must have room for `input.len() / factor.multiplier()` samples.
    /// Returns number of native-rate samples written.
    ///
    /// **Non-overlap precondition (R-9 / A9):** `input` and `output` must not
    /// overlap. When oversampling is bypassed (`OversampleFactor::Off`), this
    /// method copies with `copy_nonoverlapping`, whose contract requires the
    /// source and destination regions to be disjoint. Safe Rust guarantees this
    /// between a `&[f32]` and a distinct `&mut [f32]`; callers that reach the
    /// buffers through raw pointers (FFI/host) must uphold it themselves.
    ///
    /// Fail-closed (F-05): the output capacity contract is enforced in release
    /// builds, not just by `debug_assert!`. When `output` is smaller than
    /// required, the processed input is clamped and
    /// `RT_STATUS_HOST_CONTRACT_VIOLATION` is raised when `rt_status` is
    /// provided.
    ///
    /// Input blocks larger than `max_samples × multiplier` are truncated
    /// defensively: when `rt_status` is provided the truncation
    /// raises `RT_STATUS_HOST_CONTRACT_VIOLATION` — no more silent truncation.
    ///
    /// Input blocks whose length is not a multiple of the oversampling factor
    /// (the decimation stages' even-length contract) are aligned down and also
    /// raise `RT_STATUS_HOST_CONTRACT_VIOLATION`, so a malformed host block can
    /// never trip a decimation-stage `debug_assert!`.
    pub fn downsample(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        rt_status: Option<&RtStatusFlags>,
    ) -> usize {
        let multiplier = self.factor.multiplier();
        let max_os = self.max_samples * multiplier;
        let mut n_in = input.len().min(max_os);
        // F-05: `output` must hold `n_in / multiplier` samples; clamp the
        // processed input so the decimation stages never write past `output`.
        n_in = n_in.min(output.len().saturating_mul(multiplier));
        // The decimation stages require an input length that is a multiple of
        // the oversampling factor (`X2Stage::downsample` needs an even length; the X4 path additionally needs its half-rate intermediate
        // to stay even, i.e. the input to be a multiple of 4). Real hosts always
        // feed `multiplier * native`, so this only fires on a contract violation;
        // align down and flag it rather than letting a stage trip its
        // `debug_assert!`.
        let aligned = n_in - (n_in % multiplier);
        if aligned != n_in {
            if let Some(rt) = rt_status {
                rt.set_flag(RT_STATUS_HOST_CONTRACT_VIOLATION);
            }
            n_in = aligned;
        } else if n_in != input.len()
            && let Some(rt) = rt_status
        {
            rt.set_flag(RT_STATUS_HOST_CONTRACT_VIOLATION);
        }
        let input = &input[..n_in];
        debug_assert!(
            input.len().is_multiple_of(multiplier),
            "oversample: input length must be a multiple of the oversampling factor"
        );
        debug_assert!(
            output.len() >= input.len() / self.factor.multiplier(),
            "oversample: output buffer too small for downsampling factor"
        );
        match &mut self.stages {
            OsStages::Off => {
                let n = input.len().min(output.len());
                // SAFETY: both input and output are valid for `n` elements
                // (minimum of both lengths). The regions do not overlap
                // because `output` is a distinct mutable buffer.
                unsafe {
                    core::ptr::copy_nonoverlapping(input.as_ptr(), output.as_mut_ptr(), n);
                }
                n
            }
            OsStages::X2 { stage1 } => stage1.downsample(input, output),
            OsStages::X4 { stage1, stage2 } => {
                let n_x2 = stage2.downsample(input, &mut self.inter_buf[..input.len() / 2]);
                stage1.downsample(&self.inter_buf[..n_x2], output)
            }
        }
    }
}

/// Converts native oversampling latency (in model-rate samples) into the
/// equivalent host-rate sample count.
///
/// The oversampler contributes `os_native` samples of group delay measured at
/// the **model** rate (`12` for `X2`, `18` for `X4`). A host running at a
/// different rate must be told the delay in **its own** samples, otherwise it
/// declares half (or more) of the real latency to the plugin host and the
/// dry/wet and bypass crossfades lose phase alignment.
///
/// The conversion is an integer ceiling, `ceil(os_native * host_rate /
/// model_rate)`, computed in `u64` so the product cannot overflow `u32`.
///
/// Returns `os_native` unchanged when any rate is zero or the oversampler is
/// bypassed (`os_native == 0`), which keeps the caller free of special-case
/// branches.
///
/// # Examples
///
/// ```
/// use neural_amp_modeler_rs::dsp::oversample::convert_os_latency_to_host;
///
/// // Same rate: no conversion.
/// assert_eq!(convert_os_latency_to_host(12, 48_000, 48_000), 12);
/// // 48 kHz model on a 96 kHz host: 12 native samples become 24 host samples.
/// assert_eq!(convert_os_latency_to_host(12, 96_000, 48_000), 24);
/// // 48 kHz model on a 44.1 kHz host: ceil(12 * 44100 / 48000) = 12.
/// assert_eq!(convert_os_latency_to_host(12, 44_100, 48_000), 12);
/// ```
#[inline]
pub const fn convert_os_latency_to_host(os_native: u32, host_rate: u32, model_rate: u32) -> u32 {
    if host_rate == 0 || model_rate == 0 || os_native == 0 {
        os_native
    } else {
        // `u64` intermediate: `os_native * host_rate` can exceed `u32::MAX`
        // for high host rates, and the ceiling division must not wrap.
        (((os_native as u64) * (host_rate as u64)).div_ceil(model_rate as u64)) as u32
    }
}

/// Atomic bundle of stereo oversampling engines delivered via SPSC.
///
/// L and R engines are built together on the main thread and consumed
/// together on the RT thread, ensuring they always share the same factor.
/// The `generation` timestamp guarantees stale envelopes from superseded
/// rebuilds are discarded before installation.
///
/// The optional `sri` bank pair travels in the same envelope so the polyphase
/// path swaps atomically with the half-band engines. `None` means the
/// consumer must run the legacy half-band path and retire any active bank.
#[non_exhaustive]
pub struct OsEnginePair {
    /// Request generation this pair was built for (F-RB-004 protocol).
    pub generation: u64,
    /// Left-channel oversampling engine.
    pub l: Box<OversampleEngine>,
    /// Right-channel oversampling engine.
    pub r: Box<OversampleEngine>,
    /// Polyphase SRI bank pair, or `None` for the legacy half-band path.
    pub sri: Option<SriBankPair>,
}

impl OsEnginePair {
    /// Bundles the L/R engines built for `generation` so they install together.
    pub fn new(generation: u64, l: Box<OversampleEngine>, r: Box<OversampleEngine>) -> Self {
        Self {
            generation,
            l,
            r,
            sri: None,
        }
    }

    /// Attaches the polyphase bank pair built for the same `generation`.
    #[must_use]
    pub fn with_sri(mut self, sri: SriBankPair) -> Self {
        self.sri = Some(sri);
        self
    }
}

impl std::fmt::Debug for OversampleEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OversampleEngine")
            .field("factor", &self.factor)
            .field("max_samples", &self.max_samples)
            .field("latency_samples", &self.latency_samples())
            .field("is_bypass", &self.is_bypass())
            .finish()
    }
}

#[cfg(test)]
#[path = "oversample_test.rs"]
mod oversample_test;
