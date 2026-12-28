// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! `ContainerModel` — A bundle of pre-trained submodels selected by a quality threshold.
//!
//! Each submodel covers values up to (but not including) its `max_value`.
//! The last submodel is the fallback for values at or above the last threshold.
//!
//! ## Architecture
//!
//! This implements the official NAM `SlimmableContainer` architecture
//! (registered since file version 0.7.0). It is the format used by the
//! mainstream A2 distribution (nano + standard bundle).
//!
//! ## Crossfade
//!
//! Submodel switching uses a linear crossfade (32 ms) to prevent audible
//! clicks. During the transition, input is processed through both submodels
//! and outputs are blended linearly. The scratch buffer is pre-allocated
//! (set_max_buffer_size) for zero alloc on the hot path.
//!
//! ## Real-time transition protocol
//!
//! The adaptive FSM calls `SlimmableModel::set_slimmable_size` from the
//! audio callback (`rt_status = Some`), so that path may not run a full
//! child `reset()`: for a nested `Sequential` that allocates (saved-flag
//! `Vec`, recreated pointer tables) and may log. Instead the RT path walks an
//! explicit state machine using the family-provided split-stabilization
//! primitives, which are documented as zero-allocation and lock-free:
//!
//! 1. **Idle → Preparing**: `prewarm_reset()` clears the target's temporal
//!    state and arms its zero-feed budget (no allocation, no logging).
//! 2. **Preparing**: every `process` call advances the armed budget by at
//!    most one host block, so the callback's added work is bounded by the
//!    work it already does for the active submodel. Output stays on the
//!    active submodel; the crossfade is never used to hide prewarm.
//! 3. **Preparing → Crossfading**: once the target converges, the usual
//!    32 ms linear crossfade starts. The target's scratch was sized by the
//!    off-RT `reset`/construction (`set_max_buffer_size` on every member), so
//!    the transition never allocates.
//!
//! A request that arrives while preparing supersedes the in-flight target
//! (latest wins). A request that arrives during the crossfade is queued and
//! honored only after the crossfade completes: the active index never jumps
//! mid-blend, preserving output continuity. Cancelling back to the current
//! active submodel aborts an in-flight preparation. No submodel is ever
//! replaced or dropped here — switch state only borrows the container's
//! permanent members — so the GC cascade is untouched by tier changes.

use std::cmp::Ordering;

use super::slimmable::SlimmableModel;
use super::{ModelError, NamModel, StaticModel};
use crate::common::CROSSFADE_DURATION_MS;
use crate::common::diagnostics::NamErrorCode;
use crate::dsp::pipeline::MAX_RESAMP_BUF;
use crate::math::dsp::gain::crossfade_blend_ramp_mono_simd;

/// A bundle of pre-trained submodels selected by a quality threshold.
///
/// Each submodel covers values up to (but not including) its `max_value`.
/// The last submodel is the fallback for values at or above the last threshold.
///
/// ## Architecture
///
/// This implements the official NAM `SlimmableContainer` architecture
/// (registered since file version 0.7.0). It is the format used by the
/// mainstream A2 distribution (nano + standard bundle).
pub struct ContainerModel {
    submodels: Vec<(f32, Box<StaticModel>)>,
    in_channels: usize,
    out_channels: usize,
    active_index: usize,
    pending_index: Option<usize>,
    /// Target whose zero-phase prewarm is in flight (`prewarm_step` budget
    /// advanced per audio block). Mutually exclusive with `pending_index`.
    preparing_index: Option<usize>,
    /// Latest requested target received while a crossfade was in flight.
    /// Honored only after the crossfade completes (replacement policy).
    requested_index: Option<usize>,
    crossfade_elapsed: usize,
    crossfade_duration: usize,
    scratch_buffer: Vec<f32>,
    /// Per-channel mutable pointers into `scratch_buffer` (`out_channels` entries),
    /// rebuilt off-RT whenever `scratch_buffer` resizes.
    scratch_ptrs: Vec<usize>,
    sample_rate: u32,
    max_buffer_size: usize,
    prewarm_on_reset: bool,
}

/// Structural validation failure for the submodel spec passed to
/// [`ContainerModel::new`] / [`ContainerModel::new_typed`].
///
/// Carries enough detail for the [`ContainerModel::new`] constructor to
/// preserve its human-readable messages in the [`ModelError`] reason, while
/// the typed constructor collapses every variant to
/// [`NamErrorCode::InvalidModelTopology`]. Both constructors share
/// a single validation pass ([`ContainerModel::validate_submodels`]) — no
/// drift between the two error paths.
#[derive(Debug)]
enum SpecError {
    /// `submodels` was empty.
    Empty,
    /// A `max_value` was non-finite or negative.
    InvalidMaxValue {
        /// Position of the offending submodel.
        index: usize,
        /// The rejected `max_value`.
        value: f32,
    },
    /// `max_value`s were not strictly ascending.
    NotAscending,
    /// The last `max_value` was `< 1.0`.
    LastBelowUnity,
    /// Submodels did not share a uniform, positive `(in_channels, out_channels)` geometry.
    ChannelMismatch {
        index: usize,
        expected_in: usize,
        expected_out: usize,
        actual_in: usize,
        actual_out: usize,
    },
}

impl SpecError {
    /// Maps every structural violation to the model-topology error code
    /// (E1305).
    fn code(&self) -> NamErrorCode {
        NamErrorCode::InvalidModelTopology
    }
}

impl std::fmt::Display for SpecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "ContainerModel: no submodels provided"),
            Self::InvalidMaxValue { index, value } => write!(
                f,
                "ContainerModel: submodel[{}] has invalid max_value={} \
                 (must be finite and >= 0.0)",
                index, value
            ),
            Self::NotAscending => write!(
                f,
                "ContainerModel: submodels must be sorted by ascending max_value"
            ),
            Self::LastBelowUnity => {
                write!(f, "ContainerModel: last submodel max_value must be >= 1.0")
            }
            Self::ChannelMismatch {
                index,
                expected_in,
                expected_out,
                actual_in,
                actual_out,
            } => write!(
                f,
                "ContainerModel: submodel[{index}] geometry ({actual_in}->{actual_out}) \
                 does not match expected ({expected_in}->{expected_out})"
            ),
        }
    }
}

impl std::error::Error for SpecError {}

impl ContainerModel {
    /// Returns the number of heap bytes owned by this container.
    ///
    /// Covers every bundled submodel (all of them stay resident, not only the
    /// active one) plus the crossfade scratch buffer.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        let submodels: usize = self.submodels.iter().map(|(_, m)| m.memory_bytes()).sum();
        submodels + self.scratch_buffer.len() * std::mem::size_of::<f32>()
    }

    /// Creates a new `ContainerModel` with a structured error type.
    ///
    /// Typed-error counterpart of [`new`](Self::new): identical validation and
    /// construction, but failures are reported as [`NamErrorCode`] instead of
    /// a [`ModelError`], so a caller can triage them without matching on the
    /// reason string.
    ///
    /// # Requirements (enforced)
    ///
    /// - `submodels` must be non-empty.
    /// - Sorted by `max_value` ascending (the constructor sorts in place).
    /// - Last `max_value` must be `>= 1.0`.
    ///
    /// # Errors
    ///
    /// - [`NamErrorCode::InvalidModelTopology`] (E1305) when `submodels` is
    ///   empty, a `max_value` is non-finite or negative, the `max_value`s are
    ///   not strictly ascending (duplicate or out-of-order), or the last
    ///   `max_value` is `< 1.0`.
    /// - [`NamErrorCode::OutOfMemory`] (E5000) when a submodel cannot allocate
    ///   its internal buffers (`set_max_buffer_size`).
    pub fn new_typed(
        mut submodels: Vec<(f32, Box<StaticModel>)>,
        sample_rate: u32,
    ) -> Result<Self, NamErrorCode> {
        Self::validate_submodels(&mut submodels).map_err(|e| e.code())?;
        Self::assemble(submodels, sample_rate, true)
    }

    /// Creates a new `ContainerModel`.
    ///
    /// # Requirements (enforced)
    ///
    /// - `submodels` must be non-empty.
    /// - Sorted by `max_value` ascending.
    /// - Last `max_value` must be `>= 1.0`.
    ///
    /// # Errors
    ///
    /// Returns an error when any of the enforced requirements above is
    /// violated, namely:
    /// - [`NamErrorCode::InvalidModelTopology`] (E1305) when `submodels` is
    ///   empty, a `max_value` is non-finite or negative, the `max_value`s are
    ///   not strictly ascending (duplicate or out-of-order), or the last
    ///   `max_value` is `< 1.0`;
    /// - [`NamErrorCode::OutOfMemory`] (E5000) when a submodel cannot allocate
    ///   its internal buffers (`set_max_buffer_size`).
    ///
    /// For a counterpart reporting the bare [`NamErrorCode`], see
    /// [`new_typed`](Self::new_typed).
    pub fn new(
        mut submodels: Vec<(f32, Box<StaticModel>)>,
        sample_rate: u32,
    ) -> Result<Self, ModelError> {
        Self::validate_submodels(&mut submodels)
            .map_err(|e| ModelError::new(e.code(), e.to_string()))?;
        Self::assemble(submodels, sample_rate, true).map_err(ModelError::from)
    }

    /// Typed-error constructor that honours the loader's `LoadOptions.prewarm`
    /// decision: when `prewarm` is `false` the construction-time stabilization
    /// pass is skipped, so a subsequent host reset (or the loader's
    /// `Some(false)` path) observes the raw cleared state.
    pub(crate) fn new_with_prewarm(
        mut submodels: Vec<(f32, Box<StaticModel>)>,
        sample_rate: u32,
        prewarm: bool,
    ) -> Result<Self, NamErrorCode> {
        Self::validate_submodels(&mut submodels).map_err(|e| e.code())?;
        Self::assemble(submodels, sample_rate, prewarm)
    }

    /// Validates the submodel ordering/value invariants shared by [`new`] and
    /// [`new_typed`](Self::new_typed), sorting `submodels` ascending by
    /// `max_value` in place first.
    fn validate_submodels(submodels: &mut [(f32, Box<StaticModel>)]) -> Result<(), SpecError> {
        if submodels.is_empty() {
            return Err(SpecError::Empty);
        }

        submodels.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));

        for (i, (max_value, _)) in submodels.iter().enumerate() {
            if !max_value.is_finite() || *max_value < 0.0 {
                return Err(SpecError::InvalidMaxValue {
                    index: i,
                    value: *max_value,
                });
            }
        }

        for w in submodels.windows(2) {
            if w[1].0 <= w[0].0 {
                return Err(SpecError::NotAscending);
            }
        }

        if let Some((last_max, _)) = submodels.last()
            && *last_max < 1.0
        {
            return Err(SpecError::LastBelowUnity);
        }

        let expected_in = submodels[0].1.in_channels();
        let expected_out = submodels[0].1.num_output_channels();
        if expected_in == 0 || expected_out == 0 {
            return Err(SpecError::ChannelMismatch {
                index: 0,
                expected_in: expected_in.max(1),
                expected_out: expected_out.max(1),
                actual_in: expected_in,
                actual_out: expected_out,
            });
        }
        for (i, (_, model)) in submodels.iter().enumerate().skip(1) {
            let actual_in = model.in_channels();
            let actual_out = model.num_output_channels();
            if actual_in != expected_in || actual_out != expected_out {
                return Err(SpecError::ChannelMismatch {
                    index: i,
                    expected_in,
                    expected_out,
                    actual_in,
                    actual_out,
                });
            }
        }

        Ok(())
    }

    fn rebuild_scratch_planes(&mut self, frames: usize) -> Result<(), NamErrorCode> {
        let total = frames
            .checked_mul(self.out_channels)
            .ok_or(NamErrorCode::OutOfMemory)?;
        self.scratch_buffer.resize(total, 0.0f32);
        self.scratch_ptrs.clear();
        self.scratch_ptrs.reserve(self.out_channels);
        let base = self.scratch_buffer.as_mut_ptr();
        for ch in 0..self.out_channels {
            // SAFETY: `scratch_buffer` holds `out_channels * frames` elements; each
            // channel slice starts at `ch * frames` inside that allocation.
            self.scratch_ptrs
                .push(unsafe { base.add(ch * frames) } as usize);
        }
        self.max_buffer_size = frames;
        Ok(())
    }

    /// Builds the container from an already-validated submodel list.
    ///
    /// Allocation failures while sizing each submodel's scratch buffers are
    /// reported as [`NamErrorCode::OutOfMemory`], per the
    /// `NamModel::set_max_buffer_size` contract.
    fn assemble(
        submodels: Vec<(f32, Box<StaticModel>)>,
        sample_rate: u32,
        prewarm: bool,
    ) -> Result<Self, NamErrorCode> {
        let active_index = submodels.len() - 1;
        let in_channels = submodels[0].1.in_channels();
        let out_channels = submodels[0].1.num_output_channels();
        let crossfade_duration =
            (CROSSFADE_DURATION_MS / 1000.0 * sample_rate as f32).round() as usize;
        // The scratch must accommodate the largest pipeline block (`MAX_RESAMP_BUF`),
        // even when no explicit `set_max_buffer_size` call precedes processing.
        let default_buf = 4096usize.max(MAX_RESAMP_BUF);

        let mut container = Self {
            submodels,
            in_channels,
            out_channels,
            active_index,
            pending_index: None,
            preparing_index: None,
            requested_index: None,
            crossfade_elapsed: 0,
            crossfade_duration: crossfade_duration.max(1),
            scratch_buffer: Vec::new(),
            scratch_ptrs: Vec::new(),
            sample_rate,
            max_buffer_size: default_buf,
            prewarm_on_reset: true,
        };
        container.rebuild_scratch_planes(default_buf)?;

        for (_, model) in &mut container.submodels {
            model
                .set_max_buffer_size(default_buf)
                .map_err(|_| NamErrorCode::OutOfMemory)?;
        }
        // The construction-time stabilization pass is governed by the
        // loader's `LoadOptions.prewarm` (threaded through
        // `ContainerModel::new_with_prewarm` via `src/loader/dispatcher/mod.rs`).
        // `new`/`new_typed` keep the historical prewarm for direct builders and
        // C++ golden references; `PrewarmPolicy::SkipInitial` (`prewarm == false`)
        // skips it so the raw cleared state is observable.
        if prewarm {
            container.prewarm(4096);
        }

        Ok(container)
    }

    /// Returns the list of `(max_value, StaticModel ref)` for diagnostics.
    pub fn submodels(&self) -> &[(f32, Box<StaticModel>)] {
        &self.submodels
    }

    /// Mutable access to submodels (for testing purposes only).
    pub fn submodels_mut(&mut self) -> &mut [(f32, Box<StaticModel>)] {
        &mut self.submodels
    }

    /// Returns the index of the currently active submodel.
    pub fn active_index(&self) -> usize {
        self.active_index
    }

    /// Sets the active submodel index directly, bypassing crossfade (testing only).
    pub fn set_active_index(&mut self, idx: usize) {
        assert!(idx < self.submodels.len());
        self.active_index = idx;
        self.pending_index = None;
        self.preparing_index = None;
        self.requested_index = None;
        self.crossfade_elapsed = 0;
    }

    /// Selects and activates the submodel for `val` immediately without crossfade,
    /// matching C++ `NAM::ContainerModel::SetSlimmableSize`.
    ///
    /// Unlike [`SlimmableModel::set_slimmable_size`], which performs a 32 ms linear
    /// crossfade for glitch-free live audio transitions, this method cancels any
    /// in-flight transition, resets and prewarms the selected submodel (if
    /// `prewarm_on_reset` is enabled), and switches `active_index` immediately
    /// so the very next output sample comes from the target tier.
    ///
    /// Intended for off-RT host initialization, offline rendering, and C++
    /// parity harnesses (where a subsequent `reset()` preserves the selected tier).
    /// Do not call on the real-time audio thread (`reset()` may allocate/log).
    pub fn set_slimmable_size_immediate(&mut self, val: f32) -> Result<(), ModelError> {
        let next = self.index_for_size(val);
        if next == self.active_index
            && self.pending_index.is_none()
            && self.preparing_index.is_none()
            && self.requested_index.is_none()
        {
            return Ok(());
        }

        self.preparing_index = None;
        self.pending_index = None;
        self.requested_index = None;
        self.crossfade_elapsed = 0;

        self.submodels[next]
            .1
            .reset(self.sample_rate, self.max_buffer_size)?;
        self.active_index = next;
        Ok(())
    }

    /// Returns the index of the pending submodel during crossfade, if any.
    pub fn pending_index(&self) -> Option<usize> {
        self.pending_index
    }

    /// Returns the index whose split prewarm is in flight, if any.
    pub fn preparing_index(&self) -> Option<usize> {
        self.preparing_index
    }

    /// Returns the target queued behind an in-flight crossfade, if any.
    pub fn requested_index(&self) -> Option<usize> {
        self.requested_index
    }

    /// Returns `true` if a split prewarm is converging.
    pub fn is_preparing(&self) -> bool {
        self.preparing_index.is_some()
    }

    /// Returns `true` if a crossfade is in progress.
    pub fn is_crossfading(&self) -> bool {
        self.pending_index.is_some()
    }

    /// Returns the sample rate used to validate submodels.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Returns the currently active submodel (the one producing the output).
    ///
    /// Exposed so hosts and reset-contract tests can inspect the active
    /// member's family without reaching into the private submodel list.
    pub fn active(&self) -> &StaticModel {
        &self.submodels[self.active_index].1
    }
}

impl NamModel for ContainerModel {
    #[inline(always)]
    fn process(&mut self, input: &[f32], output: &mut [f32]) {
        let in_ch = self.in_channels.max(1);
        let out_ch = self.out_channels.max(1);
        let n_frames = (input.len() / in_ch).min(output.len() / out_ch);
        let in_len = n_frames * in_ch;
        let out_len = n_frames * out_ch;

        // Phase 1: converge the target's split prewarm with a per-block budget
        // bounded by the block the callback is already paying for. Output
        // stays on the active submodel; the crossfade income is not used to
        // hide this work.
        if let Some(preparing_idx) = self.preparing_index {
            if n_frames > 0 {
                let remaining = self.submodels[preparing_idx].1.prewarm_step(n_frames);
                if remaining == 0 {
                    self.preparing_index = None;
                    self.pending_index = Some(preparing_idx);
                    self.crossfade_elapsed = 0;
                }
            }
            self.submodels[self.active_index]
                .1
                .process(&input[..in_len], &mut output[..out_len]);
            return;
        }

        if let Some(pending_idx) = self.pending_index {
            // Scratch capacity guard: never slice the scratch beyond its length.
            // If the block is larger than the scratch, abort the crossfade for
            // this block (process only the active submodel) without panicking;
            // the crossfade resumes on a subsequent fitting block.
            if out_len > self.scratch_buffer.len() {
                self.submodels[self.active_index]
                    .1
                    .process(&input[..in_len], &mut output[..out_len]);
                return;
            }

            let active_idx = self.active_index;

            // The pending model must render the whole block: it becomes the
            // active model at the end (possibly mid-block). The outgoing
            // model only needs to render the frames that still belong to the
            // ramp, so its state never advances past the frames it produced.
            self.submodels[pending_idx]
                .1
                .process(&input[..in_len], &mut self.scratch_buffer[..out_len]);

            let remaining = self
                .crossfade_duration
                .saturating_sub(self.crossfade_elapsed);
            let ramp_len = n_frames.min(remaining);
            if ramp_len > 0 {
                self.submodels[active_idx]
                    .1
                    .process(&input[..ramp_len * in_ch], &mut output[..ramp_len * out_ch]);

                // Per-sample ramp: fixes the block-constant envelope that left
                // an audible step when a block was as long as the crossfade.
                let t_start = self.crossfade_elapsed as f32 / self.crossfade_duration as f32;
                let t_step = 1.0 / self.crossfade_duration as f32;
                if out_ch == 1 {
                    crossfade_blend_ramp_mono_simd(
                        &mut output[..ramp_len],
                        &self.scratch_buffer[..ramp_len],
                        t_start,
                        t_step,
                    );
                } else {
                    for f in 0..ramp_len {
                        let t = (t_start + (f as f32) * t_step).clamp(0.0, 1.0);
                        let base = f * out_ch;
                        for c in 0..out_ch {
                            let a = output[base + c];
                            let b = self.scratch_buffer[base + c];
                            output[base + c] = a + (b - a) * t;
                        }
                    }
                }
            }
            if ramp_len < n_frames {
                // The ramp ended inside this block: the remaining frames are
                // fully owned by the incoming model.
                let tail_start = ramp_len * out_ch;
                output[tail_start..out_len]
                    .copy_from_slice(&self.scratch_buffer[tail_start..out_len]);
            }

            self.crossfade_elapsed += n_frames;
            if self.crossfade_elapsed >= self.crossfade_duration {
                self.active_index = pending_idx;
                self.pending_index = None;
                self.crossfade_elapsed = 0;

                // Replacement policy: the active index never jumps mid-blend.
                // A request queued during the crossfade is honored now, from
                // the newly active submodel, as a fresh preparation.
                if let Some(next) = self.requested_index.take()
                    && next != self.active_index
                {
                    self.begin_rt_transition(next);
                }
            }
        } else {
            self.submodels[self.active_index]
                .1
                .process(&input[..in_len], &mut output[..out_len]);
        }
    }

    /// Channel geometry delegated to the container's uniform submodel width.
    #[inline(always)]
    fn num_input_channels(&self) -> usize {
        self.in_channels
    }

    /// Channel geometry delegated to the container's uniform submodel width.
    #[inline(always)]
    fn num_output_channels(&self) -> usize {
        self.out_channels
    }

    #[inline(always)]
    fn max_process_frames(&self) -> Option<usize> {
        self.submodels
            .iter()
            .filter_map(|(_, m)| m.max_process_frames())
            .min()
    }

    /// Planar raw processing for any container submodel family and channel geometry.
    #[inline(always)]
    unsafe fn process_raw(
        &mut self,
        input: *const *const f32,
        output: *const *mut f32,
        num_frames: usize,
    ) {
        if self.in_channels == 0 || self.out_channels == 0 || num_frames == 0 {
            return;
        }
        if let Some(preparing_idx) = self.preparing_index {
            let remaining = self.submodels[preparing_idx].1.prewarm_step(num_frames);
            if remaining == 0 {
                self.preparing_index = None;
                self.pending_index = Some(preparing_idx);
                self.crossfade_elapsed = 0;
            }
            // SAFETY: Caller guarantees input/output pointer tables satisfy the container geometry.
            unsafe {
                self.submodels[self.active_index]
                    .1
                    .process_raw(input, output, num_frames);
            }
            return;
        }

        if let Some(pending_idx) = self.pending_index {
            let need_scratch = num_frames.saturating_mul(self.out_channels);
            if num_frames > self.max_buffer_size
                || self.scratch_buffer.len() < need_scratch
                || self.scratch_ptrs.len() < self.out_channels
            {
                // SAFETY: Caller guarantees input/output pointer tables satisfy the container geometry.
                unsafe {
                    self.submodels[self.active_index]
                        .1
                        .process_raw(input, output, num_frames);
                }
                return;
            }

            let active_idx = self.active_index;
            let scr_ptrs = self.scratch_ptrs.as_ptr().cast::<*mut f32>();
            // SAFETY: `scratch_ptrs` holds `out_channels` disjoint writable plane pointers,
            // each covering `max_buffer_size >= num_frames` samples.
            unsafe {
                self.submodels[pending_idx]
                    .1
                    .process_raw(input, scr_ptrs, num_frames);
            }

            let remaining = self
                .crossfade_duration
                .saturating_sub(self.crossfade_elapsed);
            let ramp_len = num_frames.min(remaining);
            if ramp_len > 0 {
                // SAFETY: Caller guarantees input/output pointer tables satisfy `ramp_len <= num_frames`.
                unsafe {
                    self.submodels[active_idx]
                        .1
                        .process_raw(input, output, ramp_len);
                }
                let t_start = self.crossfade_elapsed as f32 / self.crossfade_duration as f32;
                let t_step = 1.0 / self.crossfade_duration as f32;
                let stride = self.max_buffer_size;
                for ch in 0..self.out_channels {
                    // SAFETY: `output[ch]` covers `num_frames >= ramp_len` writable samples and
                    // `scratch_buffer[ch * stride .. ch * stride + ramp_len]` is disjoint.
                    let out_slice =
                        unsafe { core::slice::from_raw_parts_mut(*output.add(ch), ramp_len) };
                    let scr_slice = &self.scratch_buffer[ch * stride..ch * stride + ramp_len];
                    crossfade_blend_ramp_mono_simd(out_slice, scr_slice, t_start, t_step);
                }
            }
            if ramp_len < num_frames {
                let tail = num_frames - ramp_len;
                let stride = self.max_buffer_size;
                for ch in 0..self.out_channels {
                    // SAFETY: `output[ch]` covers `num_frames` samples (`ramp_len + tail`).
                    let out_tail = unsafe {
                        core::slice::from_raw_parts_mut((*output.add(ch)).add(ramp_len), tail)
                    };
                    let scr_tail =
                        &self.scratch_buffer[ch * stride + ramp_len..ch * stride + num_frames];
                    out_tail.copy_from_slice(scr_tail);
                }
            }

            self.crossfade_elapsed += num_frames;
            if self.crossfade_elapsed >= self.crossfade_duration {
                self.active_index = pending_idx;
                self.pending_index = None;
                self.crossfade_elapsed = 0;

                if let Some(next) = self.requested_index.take()
                    && next != self.active_index
                {
                    self.begin_rt_transition(next);
                }
            }
        } else {
            // SAFETY: Caller guarantees input/output pointer tables satisfy the container geometry.
            unsafe {
                self.submodels[self.active_index]
                    .1
                    .process_raw(input, output, num_frames);
            }
        }
    }

    fn prewarm(&mut self, num_samples: usize) {
        for (_, model) in &mut self.submodels {
            model.prewarm(num_samples);
        }
    }

    /// Zero phase of the deferred split flow: every submodel runs its own
    /// zero phase; their feeds stay armed and drain through
    /// [`prewarm_step`](Self::prewarm_step). Real-time safe.
    fn prewarm_reset(&mut self) {
        for (_, model) in &mut self.submodels {
            model.prewarm_reset();
        }
    }

    /// Advances every armed submodel feed within a single aggregate
    /// `samples`-frame budget and returns the maximum pending count
    /// (0 = all converged). Real-time safe.
    ///
    /// The budget is split across the still-incomplete submodels (ceiling
    /// split, so the shares sum to `samples`), guaranteeing that a nested
    /// container cannot multiply the per-callback work by the number of
    /// members. A child may consume less than its share when it converges
    /// early; unused budget is not reused, keeping the ceiling conservative.
    fn prewarm_step(&mut self, samples: usize) -> usize {
        let active = self
            .submodels
            .iter()
            .filter(|(_, m)| !m.prewarm_complete())
            .count();
        if active == 0 {
            return 0;
        }
        let mut budget = samples;
        let mut remaining_active = active;
        let mut rem = 0usize;
        for (_, model) in &mut self.submodels {
            if model.prewarm_complete() {
                continue;
            }
            let share =
                budget / remaining_active + usize::from(!budget.is_multiple_of(remaining_active));
            let pending = model.prewarm_step(share);
            budget = budget.saturating_sub(share);
            remaining_active -= 1;
            rem = rem.max(pending);
        }
        rem
    }

    /// Deferred pass pending? (`true` when no submodel has work left.)
    fn prewarm_complete(&self) -> bool {
        self.submodels.iter().all(|(_, m)| m.prewarm_complete())
    }

    /// Clears every submodel's temporal state (all members, not only the
    /// active one) by delegating to each child's [`NamModel::clear_state`].
    /// Real-time safe.
    fn clear_state(&mut self) {
        for (_, model) in &mut self.submodels {
            model.clear_state();
        }
    }

    fn reset(&mut self, sample_rate: u32, max_buffer_size: usize) -> Result<(), ModelError> {
        self.sample_rate = sample_rate;
        self.rebuild_scratch_planes(max_buffer_size)
            .map_err(ModelError::from)?;
        self.crossfade_duration =
            ((CROSSFADE_DURATION_MS / 1000.0 * sample_rate as f32).round() as usize).max(1);
        // A host reset is the off-RT preparation point: it sizes every
        // member's scratch, so later RT transitions never allocate. It also
        // cancels every in-flight transition component (preparation, armed
        // crossfade, queued request and the fade clock) *before* touching the
        // inactive members, so no post-reset block can resume a blend against
        // state that was just cleared. The active member is the tier that
        // survives a reset.
        self.preparing_index = None;
        self.pending_index = None;
        self.requested_index = None;
        self.crossfade_elapsed = 0;
        for (_, model) in &mut self.submodels {
            model.set_max_buffer_size(max_buffer_size)?;
        }
        // `set_max_buffer_size` is idempotent (equality is a no-op), so reset
        // semantics must not rely on it to wipe an inactive member. Clear the
        // inactive members explicitly; only the active member is prewarmed.
        for (idx, (_, model)) in self.submodels.iter_mut().enumerate() {
            if idx != self.active_index {
                model.clear_state();
            }
        }
        self.submodels[self.active_index]
            .1
            .reset(sample_rate, max_buffer_size)
    }

    fn set_max_buffer_size(&mut self, max_buf: usize) -> Result<(), ModelError> {
        self.rebuild_scratch_planes(max_buf)
            .map_err(ModelError::from)?;
        for (_, model) in &mut self.submodels {
            model.set_max_buffer_size(max_buf)?;
        }
        Ok(())
    }

    fn prewarm_samples(&self) -> usize {
        self.active().prewarm_samples()
    }

    fn prewarm_on_reset(&self) -> bool {
        self.prewarm_on_reset
    }

    fn set_prewarm_on_reset(&mut self, val: bool) {
        self.prewarm_on_reset = val;
        for (_, model) in &mut self.submodels {
            model.set_prewarm_on_reset(val);
        }
    }
}

impl SlimmableModel for ContainerModel {
    fn slimmable_breakpoints(&self) -> Box<[f64]> {
        if self.submodels.len() <= 1 {
            return Box::new([]);
        }
        self.submodels[..self.submodels.len() - 1]
            .iter()
            .map(|(max_value, _)| *max_value as f64)
            .collect()
    }

    fn set_slimmable_size(
        &mut self,
        val: f32,
        rt_status: Option<&crate::common::spsc::RtStatusFlags>,
    ) {
        let next = self.index_for_size(val);

        // Off-RT path (tests, direct builders, host housekeeping): keep the
        // historical full-reset semantics, including the immediate jump to a
        // pending target when a second request arrives mid-crossfade.
        if rt_status.is_none() {
            if next == self.active_index && self.pending_index.is_none() {
                self.preparing_index = None;
                self.requested_index = None;
                return;
            }
            if self.pending_index == Some(next) {
                self.requested_index = None;
                return;
            }

            debug_assert!(
                self.scratch_buffer.len() >= self.max_buffer_size,
                "scratch_buffer capacity invariant violated: {} < {}",
                self.scratch_buffer.len(),
                self.max_buffer_size
            );

            if let Some(idx) = self.pending_index {
                self.active_index = idx;
            }
            self.preparing_index = None;
            self.requested_index = None;

            if let Err(_e) = self.submodels[next]
                .1
                .reset(self.sample_rate, self.max_buffer_size)
            {
                return;
            }

            self.pending_index = Some(next);
            self.crossfade_elapsed = 0;
            return;
        }

        // Real-time path: never run a child `reset()`. The off-RT
        // `reset`/construction already sized every member's scratch, so the
        // transition reduces to the zero-allocation split-prewarm primitives.
        if next == self.active_index && self.pending_index.is_none() {
            // Desired equals the current output: cancel any in-flight
            // preparation and any queued replacement.
            self.preparing_index = None;
            self.requested_index = None;
            return;
        }
        if self.pending_index == Some(next) {
            self.requested_index = None;
            return;
        }
        if self.preparing_index == Some(next) {
            self.requested_index = None;
            return;
        }
        if self.pending_index.is_some() {
            // Continuity: finish the blend already in flight, then honor the
            // latest request from the newly active submodel.
            self.requested_index = Some(next);
            return;
        }

        // Idle or preparing: supersede with the latest target (latest wins).
        self.requested_index = None;
        self.begin_rt_transition(next);
    }
}

impl ContainerModel {
    /// Submodel index selected by a normalized quality value (C++
    /// `_get_index_for_slimmable_size`): the first member whose `max_value`
    /// is strictly greater than `val`, else the last member.
    fn index_for_size(&self, val: f32) -> usize {
        let mut next = self.submodels.len() - 1;
        for (i, (max_value, _)) in self.submodels.iter().enumerate() {
            if val < *max_value {
                next = i;
                break;
            }
        }
        next
    }

    /// Arms the RT-safe preparation of `next` (zero heap, zero I/O).
    ///
    /// The family split-stabilization primitive clears temporal state and
    /// arms a bounded zero-feed budget; `process` drains it one host block at
    /// a time before the crossfade starts. Members created without a
    /// split-stabilization implementation (infallible defaults) arm nothing
    /// and transition immediately, matching a `clear_state`-only reset.
    fn begin_rt_transition(&mut self, next: usize) {
        let target = &mut self.submodels[next].1;
        if target.prewarm_on_reset() {
            target.prewarm_reset();
            self.preparing_index = Some(next);
        } else {
            target.clear_state();
            self.preparing_index = None;
            self.pending_index = Some(next);
            self.crossfade_elapsed = 0;
        }
    }
}

impl super::sealed::Sealed for ContainerModel {}

#[cfg(test)]
#[path = "container_test.rs"]
mod tests;
