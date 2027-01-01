// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Dynamic WaveNet A1 model (`WaveNetModelDyn`) with `condition_dsp` and multi-stage post-stack head support.

use super::common::WAVENET_MAX_NUM_FRAMES;
use super::layer_array_dyn::WaveNetLayerArrayDyn;
use super::post_stack_head::PostStackHead;
use crate::common::diagnostics::NamErrorCode;
use crate::math::common::{AlignedVec, SimdMath};
use crate::models::{NamModel, StaticModel};

/// Complete WaveNet Model with runtime dimensions.
///
/// Mirrors the const-generic `WaveNetModel<CH, K, HEAD>` but accepts dimensions
/// at runtime, enabling arbitrary geometry loading without compile-time
/// specialization.
///
/// # Performance Characteristics — Dynamic vs. Static Path
///
/// The dynamic path has a **structural performance gap** relative to the static
/// const-generic path (`WaveNetModel<CH, K, HEAD>`). This gap was characterized and
/// partially addressed, but a residual overhead remains.
///
/// ## What was measured and evaluated
///
/// Benchmark: `WaveNet_Dynamic_CH5_64samp_48kHz` vs `A2Full_CH8_64samp_48kHz`:
/// - Dynamic CH5: **37.58 µs** (2.82% of RT budget @ 48kHz/64samp)
/// - A2Full CH8:  **27.16 µs** (2.04% of RT budget) — **38% faster** with more channels
///
/// **Root cause of the residual gap:** the dynamic convolution kernels
/// (`conv1d_dyn.rs`, `conv1d_dyn_dual.rs`) cannot use the fused SIMD K-tap accumulation
/// kernel (`dot_product_*x_accumulate`) because the channel count is not known at
/// compile time. Instead, they use runtime-dimensioned scalar accumulators
/// (`[0.0f32; 16]` per block, scalar init and accumulate), which prevents the compiler
/// from generating fully-vectorized code without the LLVM const-propagation that
/// drives the static path.
///
/// **What the optimization fixed:** eliminated the 4KB intermediate tap-copy buffer that was
/// copying each tap's data into a contiguous stack array before processing — that
/// was a +53-57% regression. The fix switched to direct pointer
/// accumulation, recovering most of the loss.
///
/// **What remains unfixed:** the accumulator scalar init + K sequential scalar
/// accumulations across K taps (instead of 1 fused SIMD pass). Addressable via:
///   - Option C: const-generic specializations for CH3/CH5/CH8 at the dispatcher level
///     (similar to how LSTM static profiles work for common hidden sizes)
///
/// ## Decision: not a priority
///
/// The dynamic path (`WaveNetModelDyn`) is a **fallback** for models whose geometry
/// does not match any of the static profiles. In practice, the standard NAM trainers
/// produce models with standard shapes (CH=4/8/12/16 for A1, CH=3/8 for A2), so
/// `WaveNetModelDyn` handles rare edge cases.
///
/// At 37.58 µs / 2.82% of RT budget on x86-64-v3 (AVX2), the dynamic path is
/// still very capable for real-time use. This issue should only be revisited if:
///   - Models with non-standard channel counts become common in the NAM ecosystem
///   - A new A2-Free trainer variant produces CH5/CH6/CH7 models at scale
///   - A user-reported use case requires better dynamic model performance
///
/// ## C++ Parity
///
/// Head scale is the **last** f32 read from the weights file
/// (`model.cpp:623-644`). The f32-native head_rechannel path is preserved
/// (`WaveNetLayerArray::head_rechannel`) for native f32 precision across both backbone and head.
///
/// ## Array Topology
///
/// The model is composed of `N` dynamically-sized layer arrays chained sequentially:
///   - Array 0: IN=1, COND=condition_size, CH channels, HEAD outputs, no HeadBias
///   - Arrays 1..N-2: IN=CH, COND=condition_size, CH channels, HEAD outputs, no HeadBias
///   - Array N-1: IN=CH, COND=condition_size, HEAD channels, 1 output, with HeadBias
///
/// The `output` of array `i` is used as the `input` of array `i+1`, and the
/// `head_outputs` of array `i` seed the `head_accum` of array `i+1` (cascaded head
/// pattern from C++).
///
/// ## condition_dsp (C++ `_process_condition`)
///
/// When `condition_dsp` is `Some`, the raw audio input is first processed by
/// the nested DSP sub-model before reaching the main layer arrays. The sub-model's
/// output channels replace the raw input as the `condition` parameter for both
/// arrays (layer_inputs remain the raw audio). This mirrors C++ `model.cpp:692-722`.
/// The sub-model is built eagerly during model construction and its `set_weights`
/// and `prewarm` are consumed independently from the main weight stream.
pub struct WaveNetModelDyn {
    /// Internal channel count (e.g., 16 for Standard).
    pub(crate) ch: usize,
    /// Kernel size (always 3 for WaveNet).
    pub(crate) k: usize,
    /// Head projection size (e.g., 8 for Standard).
    pub(crate) head: usize,
    /// Dynamically-sized layer arrays chained sequentially.
    /// - Array 0: IN=1, COND=cond, CH channels, HEAD outputs, no HeadBias
    /// - Middle arrays: IN=CH, COND=cond, CH channels, HEAD outputs, no HeadBias
    /// - Last array: IN=CH, COND=cond, HEAD channels, 1 output, with HeadBias
    pub(crate) arrays: Vec<WaveNetLayerArrayDyn>,
    /// Final voltage compensation scale (Target Output Scale).
    pub(crate) head_scale: f32,
    /// Largest circular buffer required at the Kernel's temporal root.
    pub(crate) receptive_field_size: usize,
    /// Optional nested condition DSP sub-model (C++ `_condition_dsp`).
    ///
    /// Built eagerly during model construction from the `condition_dsp` JSON
    /// object. Its `process()` is called with mono audio input; its multi-channel
    /// output replaces the raw input as the `condition` parameter passed to the
    /// layer arrays. When `None`, the raw input is used as both `layer_inputs`
    /// and `condition` (passthrough, cond≤1).
    pub(crate) condition_dsp: Option<Box<StaticModel>>,
    /// Pre-allocated output buffer for condition_dsp processing.
    ///
    /// Size: `cond × WAVENET_MAX_NUM_FRAMES`, where `cond` is the main model's
    /// `condition_size`. This matches the sub-model's `NumOutputChannels()`.
    pub(crate) condition_dsp_output: AlignedVec<f32>,
    /// Optional post-stack head sub-object (Conv1D + activation).
    ///
    /// Processes the signal after the last layer array. Canonical NAMCore
    /// heads receive `head_scale * head_outputs` (scale before the head);
    /// the legacy Rust-only head is applied before `head_scale` (scale after
    /// the head). When `None`, the last array output is scaled directly.
    pub(crate) post_stack_head: Option<PostStackHead>,
    /// Scratch buffer for post-stack head output.
    ///
    /// Size: `out_ch × WAVENET_MAX_NUM_FRAMES`, where `out_ch` is the head's
    /// output channel count (defaults to 1 for mono).
    pub(crate) head_output_scratch: AlignedVec<f32>,
    /// Whether to execute prewarm during `reset()`. Default: `true`.
    pub(crate) prewarm_on_reset: bool,
    /// Deferred-stabilization pending unit armed by the split flow
    /// ([`NamModel::prewarm_reset`]).
    /// This family's stabilization is a single one-shot backfill pass (no
    /// separate zero phase), so the pending unit is boolean. Always `false`
    /// for freshly built models; the integral
    /// [`Self::prewarm`](crate::models::NamModel::prewarm) completes it by
    /// construction and never consults it otherwise.
    pub(crate) prewarm_pending: bool,
    /// Whether this dynamic WaveNet model explicitly supports dynamic channel slimming.
    pub(crate) slimmable_capable: bool,
    /// Allowed channel breakpoints for slimmable channel slicing, one list per
    /// layer-array (C++ `SlimmableWavenet::_per_array_allowed_channels`).
    ///
    /// When `Some`, the outer `Vec` has one entry per layer-array; an empty
    /// inner list means that array is non-slimmable (keeps full channels).
    /// `None` means no slimmable breakpoints are defined.
    pub(crate) allowed_channels: Option<Vec<Vec<usize>>>,
    /// Pending slimmable channel targets set by `set_slimmable_size`, one per
    /// layer-array (C++ `_get_channels_for_slimmable_size`).
    ///
    /// Consumed before DSP processing. `None` means no pending change.
    pub(crate) pending_slim_channel: Option<Vec<usize>>,
}

impl Clone for WaveNetModelDyn {
    fn clone(&self) -> Self {
        let condition_dsp = crate::models::clone_condition_dsp(&self.condition_dsp);
        Self {
            ch: self.ch,
            k: self.k,
            head: self.head,
            arrays: self.arrays.clone(),
            head_scale: self.head_scale,
            receptive_field_size: self.receptive_field_size,
            condition_dsp,
            condition_dsp_output: self.condition_dsp_output.clone(),
            post_stack_head: self.post_stack_head.clone(),
            head_output_scratch: self.head_output_scratch.clone(),
            prewarm_on_reset: self.prewarm_on_reset,
            prewarm_pending: false,
            slimmable_capable: self.slimmable_capable,
            allowed_channels: self.allowed_channels.clone(),
            pending_slim_channel: self.pending_slim_channel.clone(),
        }
    }
}

impl WaveNetModelDyn {
    /// Returns the number of heap bytes owned by this model.
    ///
    /// Covers every chained layer array, the optional condition-DSP sub-model
    /// and its output buffer, the optional post-stack head and its scratch
    /// buffer.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        let arrays: usize = self.arrays.iter().map(|a| a.memory_bytes()).sum();
        let condition = match &self.condition_dsp {
            Some(sub) => sub.memory_bytes() + self.condition_dsp_output.memory_bytes(),
            None => 0,
        };
        let head = match &self.post_stack_head {
            Some(head) => head.memory_bytes() + self.head_output_scratch.memory_bytes(),
            None => self.head_output_scratch.memory_bytes(),
        };
        arrays + condition + head
    }

    /// Constructs a validated `WaveNetModelDyn` from pre-built layer arrays and
    /// optional conditioning/head sub-objects.
    ///
    /// Runs [`Self::validate_state`] once at construction so the real-time hot
    /// path can dispatch directly without per-callback validation.
    ///
    /// # Errors
    /// Returns [`NamErrorCode::InvalidModelTopology`] if `validate_state()` fails,
    /// or [`NamErrorCode::OutOfMemory`] on scratch buffer allocation failure.
    #[expect(
        clippy::too_many_arguments,
        reason = "Dynamic WaveNet constructor initializes arrays, conditioning, head, and slimmable metadata"
    )]
    pub fn from_parts(
        ch: usize,
        k: usize,
        head: usize,
        arrays: Vec<WaveNetLayerArrayDyn>,
        head_scale: f32,
        receptive_field_size: usize,
        condition_dsp: Option<Box<StaticModel>>,
        post_stack_head: Option<PostStackHead>,
        slimmable_capable: bool,
        allowed_channels: Option<Vec<Vec<usize>>>,
    ) -> Result<Self, NamErrorCode> {
        let cond = arrays.first().map_or(1, |a| a.cond);
        let cond_dsp_elems = cond
            .checked_mul(WAVENET_MAX_NUM_FRAMES)
            .ok_or(NamErrorCode::InvalidModelTopology)?;
        let head_out_ch = post_stack_head
            .as_ref()
            .map(|h| h.out_channels())
            .unwrap_or(1);
        let head_scratch_elems = head_out_ch
            .checked_mul(WAVENET_MAX_NUM_FRAMES)
            .ok_or(NamErrorCode::InvalidModelTopology)?;

        let model = Self {
            ch,
            k,
            head,
            arrays,
            head_scale,
            receptive_field_size,
            condition_dsp,
            condition_dsp_output: AlignedVec::new(cond_dsp_elems, 0.0f32)?,
            post_stack_head,
            head_output_scratch: AlignedVec::new(head_scratch_elems, 0.0f32)?,
            prewarm_on_reset: true,
            prewarm_pending: false,
            slimmable_capable,
            allowed_channels,
            pending_slim_channel: None,
        };
        if !model.validate_state() {
            return Err(NamErrorCode::InvalidModelTopology);
        }
        Ok(model)
    }

    /// Builds a minimal structurally-empty `WaveNetModelDyn` stub for
    /// downstream queue/GC unit tests (`arrays` is empty; never run DSP on it).
    #[cfg(feature = "testing")]
    #[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
    pub fn dummy_slimmable_stub(ch: usize) -> Self {
        Self {
            ch,
            k: 3,
            head: 1,
            arrays: Vec::new(),
            head_scale: 1.0,
            receptive_field_size: 1,
            condition_dsp: None,
            condition_dsp_output: AlignedVec::empty(),
            post_stack_head: None,
            head_output_scratch: AlignedVec::empty(),
            prewarm_on_reset: false,
            prewarm_pending: false,
            slimmable_capable: true,
            allowed_channels: None,
            pending_slim_channel: None,
        }
    }

    /// Returns the primary internal channel count.
    #[inline(always)]
    pub fn ch(&self) -> usize {
        self.ch
    }

    /// Returns the kernel size.
    #[inline(always)]
    pub fn k(&self) -> usize {
        self.k
    }

    /// Returns the final head projection width.
    #[inline(always)]
    pub fn head(&self) -> usize {
        self.head
    }

    /// Returns the dynamic layer arrays.
    #[inline(always)]
    pub fn arrays(&self) -> &[WaveNetLayerArrayDyn] {
        &self.arrays
    }

    /// Returns the final voltage compensation scale (`head_scale`).
    #[inline(always)]
    pub fn head_scale(&self) -> f32 {
        self.head_scale
    }

    /// Returns the receptive field size in samples.
    #[inline(always)]
    pub fn receptive_field_size(&self) -> usize {
        self.receptive_field_size
    }

    /// Returns the optional nested condition DSP sub-model.
    #[inline(always)]
    pub fn condition_dsp(&self) -> Option<&StaticModel> {
        self.condition_dsp.as_deref()
    }

    /// Returns the optional post-stack head.
    #[inline(always)]
    pub fn post_stack_head(&self) -> Option<&PostStackHead> {
        self.post_stack_head.as_ref()
    }

    /// Returns whether prewarm runs during `reset()`.
    #[inline(always)]
    pub fn prewarm_on_reset(&self) -> bool {
        self.prewarm_on_reset
    }

    /// Returns whether a deferred prewarm pass is pending.
    #[inline(always)]
    pub fn prewarm_pending(&self) -> bool {
        self.prewarm_pending
    }

    /// Returns the optional per-array allowed slimmable channel breakpoints.
    #[inline(always)]
    pub fn allowed_channels(&self) -> Option<&[Vec<usize>]> {
        self.allowed_channels.as_deref()
    }

    /// Returns the optional pending slimmable channel targets.
    #[inline(always)]
    pub fn pending_slim_channel(&self) -> Option<&[usize]> {
        self.pending_slim_channel.as_deref()
    }

    /// Returns whether the whole model satisfies its unchecked kernel invariants.
    ///
    /// Enforced once at construction (`from_parts`) and asserted in debug builds
    /// on the real-time path.
    pub fn validate_state(&self) -> bool {
        let Some(first) = self.arrays.first() else {
            return false;
        };
        let Some(last) = self.arrays.last() else {
            return false;
        };
        // Array 0 receives the raw mono input as its layer input.
        if first.in_ch != 1 {
            return false;
        }
        let cond = first.cond;
        if cond == 0 {
            return false;
        }
        if !self.arrays.iter().all(|array| array.is_sound()) {
            return false;
        }
        if self.arrays.iter().any(|array| array.cond != cond) {
            return false;
        }
        // Array chaining: `prev.array_outputs` feeds `curr.layer_inputs`, and
        // `prev.head_outputs` seeds `curr.head_accum` (seed must be at least as
        // long as the current block).
        if self
            .arrays
            .windows(2)
            .any(|pair| pair[0].ch != pair[1].in_ch || pair[0].head < pair[1].ch)
        {
            return false;
        }
        let needs_condition_buffer = self.condition_dsp.is_some() || cond > 1;
        if needs_condition_buffer {
            let Some(min_cond) = cond.checked_mul(WAVENET_MAX_NUM_FRAMES) else {
                return false;
            };
            if self.condition_dsp_output.len() < min_cond {
                return false;
            }
        }
        if let Some(ref head) = self.post_stack_head {
            let Some(min_scratch) = head.out_channels().checked_mul(WAVENET_MAX_NUM_FRAMES) else {
                return false;
            };
            if !head.is_sound(last.head) || self.head_output_scratch.len() < min_scratch {
                return false;
            }
        }
        true
    }

    /// Returns whether this dynamic WaveNet model was explicitly constructed as slimmable capable.
    #[inline(always)]
    pub fn is_slimmable_capable(&self) -> bool {
        self.slimmable_capable
    }

    /// Returns the number of layer states (delay-line ring buffers) owned by
    /// this model.
    ///
    /// This is the number of `buffer_start` cursors the adaptive crossfade
    /// has to snapshot and restore, so it sizes the crossfade scratch
    /// buffers.
    #[inline(always)]
    pub fn buffer_state_count(&self) -> usize {
        let array_states: usize = self
            .arrays
            .iter()
            .map(|a| {
                a.states.len()
                    + usize::from(matches!(
                        a.head_rechannel,
                        super::layer_array_dyn::HeadRechannelDyn::Conv1d { .. }
                    ))
            })
            .sum();
        let head_states = self.post_stack_head.as_ref().map_or(0, |h| h.stages.len());
        array_states + head_states
    }

    /// Sets the effective number of layers on all arrays for soft-degrade.
    #[inline(always)]
    pub fn set_effective_layers(&mut self, n: usize) {
        for array in &mut self.arrays {
            array.set_effective_layers(n);
        }
    }

    /// Backs up the `buffer_start` pointers of all layer arrays into a slice.
    #[inline(always)]
    pub fn backup_buffer_starts(&self, starts: &mut [usize], offset: &mut usize) {
        for array in &self.arrays {
            for state in &array.states {
                if *offset < starts.len() {
                    starts[*offset] = state.buffer_start;
                    *offset += 1;
                }
            }
            if let super::layer_array_dyn::HeadRechannelDyn::Conv1d { state, .. } =
                &array.head_rechannel
                && *offset < starts.len()
            {
                starts[*offset] = state.buffer_start;
                *offset += 1;
            }
        }
        if let Some(ref head) = self.post_stack_head {
            for stage in &head.stages {
                if *offset < starts.len() {
                    starts[*offset] = stage.state.buffer_start;
                    *offset += 1;
                }
            }
        }
    }

    /// Restores the `buffer_start` pointers of all layer arrays from a slice.
    ///
    /// Restores are all-or-nothing: every supplied candidate is validated
    /// against the release-stable delay-line bounds (see
    /// `WaveNetLayerState::start_is_sound`) before any state is modified. If a
    /// candidate is invalid, the model is left untouched. `offset` always
    /// advances for every visited state, so the caller's position contract is
    /// preserved.
    ///
    /// # Compatibility
    /// Previously every value was applied unconditionally. Restoring a
    /// corrupt or cross-version snapshot now leaves the model unchanged
    /// instead of partially rewinding it; callers that need to distinguish
    /// this case should validate their snapshot before calling.
    #[inline(always)]
    pub fn restore_buffer_starts(&mut self, starts: &[usize], offset: &mut usize) {
        let first = *offset;
        let mut cursor = first;
        let mut valid = true;
        for array in &self.arrays {
            let ch = array.ch;
            for state in &array.states {
                if cursor < starts.len() {
                    valid &= state.start_is_sound(starts[cursor], ch);
                    cursor += 1;
                }
            }
            if let super::layer_array_dyn::HeadRechannelDyn::Conv1d { state, .. } =
                &array.head_rechannel
                && cursor < starts.len()
            {
                valid &= state.start_is_sound(starts[cursor], ch);
                cursor += 1;
            }
        }
        if let Some(ref head) = self.post_stack_head {
            for stage in &head.stages {
                if cursor < starts.len() {
                    valid &= stage.state.start_is_sound(starts[cursor], stage.conv.in_ch);
                    cursor += 1;
                }
            }
        }
        *offset = cursor;
        if !valid {
            return;
        }
        let mut cursor = first;
        for array in &mut self.arrays {
            for state in &mut array.states {
                if cursor < starts.len() {
                    state.buffer_start = starts[cursor];
                    cursor += 1;
                }
            }
            if let super::layer_array_dyn::HeadRechannelDyn::Conv1d { state, .. } =
                &mut array.head_rechannel
                && cursor < starts.len()
            {
                state.buffer_start = starts[cursor];
                cursor += 1;
            }
        }
        if let Some(ref mut head) = self.post_stack_head {
            for stage in &mut head.stages {
                if cursor < starts.len() {
                    stage.state.buffer_start = starts[cursor];
                    cursor += 1;
                }
            }
        }
    }

    /// Returns a new `WaveNetModelDyn` with per-array target channel counts.
    ///
    /// Delegates to [`crate::models::slimmable::slice_wavenet_model_per_array`].
    pub fn slice_channels_per_array(
        &self,
        targets: &[usize],
    ) -> Result<Self, crate::models::slimmable::SlicingError> {
        crate::models::slimmable::slice_wavenet_model_per_array(self, targets)
    }

    /// Creates a new `WaveNetModelDyn` with uniform channel reduction on all slimmable arrays.
    ///
    /// Delegates to [`crate::models::slimmable::slice_wavenet_model`].
    pub fn slice_channels(
        &self,
        new_ch: usize,
    ) -> Result<Self, crate::models::slimmable::SlicingError> {
        crate::models::slimmable::slice_wavenet_model(self, new_ch)
    }

    /// Creates a dedicated exact structural clone of the WaveNet model,
    /// duplicating arrays, weights, topology, and state buffers without invoking
    /// `slice_wavenet_model` or applying any channel reductions.
    #[inline]
    pub fn clone_exact(&self) -> Self {
        self.clone()
    }

    /// Resolves the full forward pass and produces waveform samples in zero allocation (DSP).
    ///
    /// Combines the outputs of both arrays: sum(head1) + sum(head2) × `head_scale`.
    ///
    /// Dynamic WaveNet is hardcoded to `Avx2Math`. It does not call
    /// `dispatch_simd!` and has no AVX-512 monomorph.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) {
        debug_assert!(
            self.validate_state(),
            "WaveNetModelDyn::process called with invalid internal state"
        );
        // SAFETY: `process_internal` is an `unsafe fn` whose `M` is fixed to `Avx2Math` (this
        // model hardcodes the AVX2 backend and never dispatches AVX-512), and it clamps the frame
        // count to `input.len()`/`output.len()` per its documented contract.
        unsafe { self.process_internal::<crate::math::common::Avx2Math>(input, output) };
    }

    /// Fast, generic routine that implements the neural network (WaveNet).
    /// The `<M: SimdMath>` constraint forces the compiler to generate assembly focused on
    /// large registers (256-bit or 512-bit) without branches (branchless).
    ///
    /// ## Array chaining
    /// Array 0 receives the raw input and condition. Each subsequent array `i`
    /// receives the `array_outputs` of array `i-1` as layer inputs, and the
    /// `head_outputs` of array `i-1` seed its head accumulator (cascaded head
    /// pattern). The final output is the last array's `head_outputs × head_scale`.
    ///
    /// When `condition_dsp` is present, the raw input is first processed by the sub-DSP
    /// to produce multi-channel conditioning. The sub-model's output is used as the
    /// `condition` parameter for all arrays, while the raw input remains as
    /// `layer_inputs` for the first array. This mirrors C++ `model.cpp:737-825`.
    #[inline(always)]
    unsafe fn process_internal<M: SimdMath>(&mut self, input: &[f32], output: &mut [f32]) {
        // Each frame writes `out_per_frame` output samples; clamp the frame
        // count so the output is never indexed beyond its actual length.
        let out_per_frame = match self.post_stack_head {
            Some(ref h) => h.out_channels().max(1),
            None => self.arrays.last().map_or(1, |a| a.head.max(1)),
        };
        let total_frames = input.len().min(output.len() / out_per_frame);
        if total_frames == 0 {
            return;
        }

        let cond = self.arrays[0].cond;
        let mut pos = 0;

        while pos < total_frames {
            let num_frames = (total_frames - pos).min(WAVENET_MAX_NUM_FRAMES);
            let in_slice = &input[pos..pos + num_frames];

            let condition_slice: &[f32] = if let Some(ref mut cond_dsp) = self.condition_dsp {
                let cond_out = &mut self.condition_dsp_output[0..num_frames * cond];
                cond_dsp.process(in_slice, cond_out);
                let dsp_ch = cond_dsp.num_output_channels();
                if dsp_ch > 0 && dsp_ch < cond {
                    if dsp_ch == 1 {
                        for f in (0..num_frames).rev() {
                            let val = cond_out[f];
                            for c in 0..cond {
                                cond_out[f * cond + c] = val;
                            }
                        }
                    } else {
                        for f in (0..num_frames).rev() {
                            for c in (0..dsp_ch).rev() {
                                cond_out[f * cond + c] = cond_out[f * dsp_ch + c];
                            }
                            for c in dsp_ch..cond {
                                cond_out[f * cond + c] = cond_out[f * cond + (c % dsp_ch)];
                            }
                        }
                    }
                }
                cond_out
            } else if cond > 1 {
                // Free-geometry multi-condition WaveNet without condition_dsp (R-18):
                // Broadcast mono input across all `cond` channels so input_mixin
                // receives the full `num_frames * cond` slice safely.
                let cond_out = &mut self.condition_dsp_output[0..num_frames * cond];
                for f in 0..num_frames {
                    let val = in_slice[f];
                    for c in 0..cond {
                        cond_out[f * cond + c] = val;
                    }
                }
                cond_out
            } else {
                in_slice
            };

            // SAFETY: `arrays_ptr` is derived from `self.arrays` and `num_arrays = self.arrays.len()`,
            // so `arrays_ptr.add(i)` stays in bounds for `i < num_arrays`; each `&*`/`&mut *`
            // borrows a distinct array element (no aliasing), and `prev_head_out`/`prev_outputs`
            // are sized `num_frames * head`/`num_frames * ch` matching the chained arrays'
            // geometry, with `num_frames <= WAVENET_MAX_NUM_FRAMES`.
            unsafe {
                let num_arrays = self.arrays.len();
                let arrays_ptr = self.arrays.as_mut_ptr();

                // Array 0: layer_inputs = raw input, no prev_head_outputs
                (*arrays_ptr).process_block_internal::<M, false>(
                    in_slice,
                    condition_slice,
                    num_frames,
                    None,
                );

                // Chain arrays 1..N-1
                for i in 1..num_arrays {
                    let prev = &*arrays_ptr.add(i - 1);
                    let curr = &mut *arrays_ptr.add(i);
                    let prev_head_out = &prev.head_outputs[0..num_frames * prev.head];
                    let prev_outputs = &prev.array_outputs[0..num_frames * prev.ch];
                    curr.process_block_internal::<M, false>(
                        prev_outputs,
                        condition_slice,
                        num_frames,
                        Some(prev_head_out),
                    );
                }
            }

            let last = &self.arrays[self.arrays.len() - 1];
            let head_dim = last.head;
            let last_head = &last.head_outputs[0..num_frames * head_dim];

            if let Some(ref mut head_proc) = self.post_stack_head {
                let out_ch = head_proc.out_channels();
                let scratch = &mut self.head_output_scratch[0..num_frames * out_ch];
                let out_start = pos * out_ch;
                let out_slice = &mut output[out_start..out_start + num_frames * out_ch];
                if head_proc.is_canonical() {
                    // NAMCore applies head_scale to the layer-array head
                    // outputs before the post-stack head
                    // (`NAM/wavenet/model.cpp:855-866`).
                    // SAFETY: `last_head` has `num_frames * head_dim`, `out_slice`
                    // has `num_frames * out_ch`, and the head's internal
                    // scratch/ring buffers were sized by its constructor.
                    unsafe {
                        crate::math::common::dispatch_simd!(
                            head_proc,
                            process_block_scaled,
                            last_head,
                            self.head_scale,
                            out_slice,
                            num_frames
                        );
                    }
                } else {
                    // SAFETY: `last_head` has `num_frames * head_dim` and
                    // `scratch` has `num_frames * out_ch` (both indexed above).
                    unsafe {
                        head_proc.process_block(last_head, scratch, num_frames);
                    }
                    // SAFETY: both slices have exactly `num_frames * out_ch`
                    // f32s and refer to distinct buffers.
                    unsafe {
                        M::copy_with_scale(scratch, out_slice, self.head_scale);
                    }
                }
            } else {
                let out_start = pos * head_dim;
                let out_slice = &mut output[out_start..out_start + num_frames * head_dim];
                // SAFETY: `last_head` and `out_slice` both have exactly `num_frames * head_dim`
                // f32s, are non-null/`f32`-aligned, and refer to distinct buffers (no overlap).
                // `M` is supported by the CPU via runtime dispatch.
                unsafe {
                    M::copy_with_scale(last_head, out_slice, self.head_scale);
                }
            }
            pos += num_frames;
        }
    }

    /// Stabilizes the model by processing silence (Zero Input) for pre-warm.
    ///
    /// Fixed to the `Avx2Math` backend, like [`Self::process`]; this model has no
    /// AVX-512 monomorph and performs no runtime ISA dispatch.
    #[cold]
    pub fn prewarm(&mut self) {
        debug_assert!(
            self.validate_state(),
            "WaveNetModelDyn::prewarm called with invalid internal state"
        );
        // SAFETY: `prewarm_internal` is an `unsafe fn` reached here with `M` fixed to `Avx2Math`
        // (this model's only backend), and it only touches the model's own pre-allocated buffers
        // and the optional condition-DSP sub-model.
        unsafe {
            self.prewarm_internal::<crate::math::common::Avx2Math>();
        }
        // The integral one-shot pass completes any armed deferred unit.
        self.prewarm_pending = false;
    }

    /// Clears every layer array's delay-line state (including the optional
    /// head-rechannel convolution state), the optional post-stack head state
    /// and the nested condition-DSP state, returning the model to its
    /// freshly-built condition.
    ///
    /// In-place and zero-allocation, so it is safe to call off the critical
    /// stabilization path.
    pub fn clear_state(&mut self) {
        for array in &mut self.arrays {
            for state in &mut array.states {
                state.clear();
            }
            if let super::layer_array_dyn::HeadRechannelDyn::Conv1d { state, .. } =
                &mut array.head_rechannel
            {
                state.clear();
            }
        }
        if let Some(ref mut head) = self.post_stack_head {
            head.clear_state();
        }
        if let Some(ref mut cond_dsp) = self.condition_dsp {
            cond_dsp.clear_state();
        }
    }

    /// Prewarm strictly optimized for AVX2 architecture.
    ///
    /// # Safety
    /// Requires an x86-64-v3 (AVX2) processor.
    #[cold]
    pub unsafe fn prewarm_avx2(&mut self) {
        debug_assert!(
            self.validate_state(),
            "WaveNetModelDyn::prewarm_avx2 called with invalid internal state"
        );
        // SAFETY: `prewarm_avx2` is documented to require an x86-64-v3 (AVX2) host and
        // `Avx2Math` is selected only on such hosts, so its instructions are available;
        // `prewarm_internal` only touches the model's own pre-allocated buffers.
        unsafe { self.prewarm_internal::<crate::math::common::Avx2Math>() };
    }

    /// # Safety
    /// Call this via `dispatch_simd!` macro only.
    #[cold]
    unsafe fn prewarm_internal<M: SimdMath>(&mut self) {
        if let Some(ref mut cond_dsp) = self.condition_dsp {
            cond_dsp.prewarm(cond_dsp.prewarm_samples());
        }

        let zero_input = [0.0f32];
        let cond = self.arrays[0].cond;

        let condition: &[f32] = if let Some(ref mut cond_dsp) = self.condition_dsp {
            cond_dsp.process(&zero_input, &mut self.condition_dsp_output[0..cond]);
            let dsp_ch = cond_dsp.num_output_channels();
            if dsp_ch > 0 && dsp_ch < cond {
                if dsp_ch == 1 {
                    let val = self.condition_dsp_output[0];
                    for c in 1..cond {
                        self.condition_dsp_output[c] = val;
                    }
                } else {
                    for c in dsp_ch..cond {
                        self.condition_dsp_output[c] = self.condition_dsp_output[c % dsp_ch];
                    }
                }
            }
            &self.condition_dsp_output[0..cond]
        } else if cond > 1 {
            // Free-geometry multi-condition WaveNet without condition_dsp:
            // Zero-fill all `cond` channels for prewarm.
            self.condition_dsp_output[0..cond].fill(0.0);
            &self.condition_dsp_output[0..cond]
        } else {
            &zero_input
        };

        // SAFETY: `arrays_ptr` comes from `self.arrays` with `num_arrays = self.arrays.len()`, so
        // `arrays_ptr.add(i)` stays in bounds for `i < num_arrays`, and each `&*`/`&mut *`
        // borrows a distinct element; `prev_outputs`/`prev_head_out` are sized `prev.ch`/`prev.head`
        // for the single prewarm frame, and the arrays' buffers are pre-allocated.
        unsafe {
            let num_arrays = self.arrays.len();
            let arrays_ptr = self.arrays.as_mut_ptr();

            // Array 0: layer_inputs = silence, no prev_head_outputs
            (*arrays_ptr).prewarm_internal::<M>(&zero_input, condition, None);

            for i in 1..num_arrays {
                let prev = &*arrays_ptr.add(i - 1);
                let curr = &mut *arrays_ptr.add(i);
                let prev_outputs = &prev.array_outputs[0..prev.ch];
                let prev_head_out = &prev.head_outputs[0..prev.head];
                curr.prewarm_internal::<M>(prev_outputs, condition, Some(prev_head_out));
            }
        }

        if let Some(ref mut head_proc) = self.post_stack_head {
            if let Some(last) = self.arrays.last() {
                let head_dim = last.head.min(last.head_outputs.len());
                head_proc.prewarm_with_input(&last.head_outputs[..head_dim], self.head_scale);
            } else {
                head_proc.prewarm();
            }
        }
    }

    /// Returns per-array target channel counts for a given slimmable ratio.
    ///
    /// `ratio` is `f64` to preserve C++ `ratio_to_channels` parity at tier
    /// boundaries (see [`slimmable_tier_index`](crate::models::slimmable::slimmable_tier_index)).
    ///
    /// Pure function without side effects. Returns `None` if the model does not
    /// declare `allowed_channels` or if it is empty.
    pub fn slimmable_targets(&self, ratio: f64) -> Option<Vec<usize>> {
        let per_array = self.allowed_channels.as_ref()?;
        if per_array.is_empty() {
            return None;
        }
        let mut targets = Vec::with_capacity(per_array.len());
        for (i, allowed) in per_array.iter().enumerate() {
            if allowed.is_empty() {
                targets.push(self.arrays.get(i).map(|a| a.ch).unwrap_or(self.ch));
            } else {
                let idx = crate::models::slimmable::slimmable_tier_index(ratio, allowed.len());
                targets.push(allowed[idx]);
            }
        }
        Some(targets)
    }

    /// `f32` convenience wrapper for [`slimmable_targets`](Self::slimmable_targets),
    /// preserving the historical signature for callers whose ratio originates as
    /// `f32` (see the `f64` method for the C++ parity caveat).
    #[inline]
    pub fn slimmable_targets_f32(&self, ratio: f32) -> Option<Vec<usize>> {
        self.slimmable_targets(ratio as f64)
    }
}

use crate::models::slimmable::SlimmableModel;

impl SlimmableModel for WaveNetModelDyn {
    fn set_slimmable_size(
        &mut self,
        val: f32,
        rt_status: Option<&crate::common::spsc::RtStatusFlags>,
    ) {
        let Some(ref per_array) = self.allowed_channels else {
            return;
        };
        if per_array.is_empty() {
            return;
        }
        if let Some(ref mut targets) = self.pending_slim_channel
            && targets.len() == per_array.len()
        {
            for (i, allowed) in per_array.iter().enumerate() {
                let expected = if allowed.is_empty() {
                    self.arrays.get(i).map(|a| a.ch).unwrap_or(self.ch)
                } else {
                    let idx =
                        crate::models::slimmable::slimmable_tier_index(val as f64, allowed.len());
                    allowed[idx]
                };
                targets[i] = expected;
            }
            return;
        }
        if rt_status.is_some() {
            return;
        }
        self.pending_slim_channel = self.slimmable_targets(val as f64);
    }

    fn slimmable_breakpoints(&self) -> Box<[f64]> {
        let Some(ref per_array) = self.allowed_channels else {
            return Box::new([]);
        };
        crate::models::slimmable::slimmable_per_array_breakpoints(per_array)
    }
}
