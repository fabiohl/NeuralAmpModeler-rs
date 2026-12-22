// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Const-generic WaveNet A1 layer array (`WaveNetLayerArray`), rechanneling, and skip head accumulation.

use super::common::{WAVENET_MAX_NUM_FRAMES, WaveNetLayerState, WavenetProcessContext};
use super::dense::DenseLayer;
use super::layer::WaveNetLayer;
use crate::arch::simd::{_MM_HINT_T0, _mm_prefetch};
use crate::common::diagnostics::NamErrorCode;
use crate::math::common::{AlignedVec, SimdMath};

/// Grouped Multi-Layer WaveNet Unit.
#[derive(Clone)]
pub struct WaveNetLayerArray<
    const IN: usize,
    const COND: usize,
    const CH: usize,
    const K: usize,
    const HEAD: usize,
> {
    /// Vec with structural topology (length defines blocks).
    pub(crate) layers: Vec<WaveNetLayer<COND, CH, K>>,
    /// RingBuffer states, one for each Layer in the system.
    pub(crate) states: Vec<WaveNetLayerState>,
    /// Initial `Dense` tensor opening.
    pub(crate) rechannel: DenseLayer<IN, CH>,
    /// Final tensor closure generating Head projection.
    pub(crate) head_rechannel: DenseLayer<CH, HEAD>,

    /// Pre-allocated temporary output array.
    /// Array output temporary accumulator.
    pub(crate) array_outputs: AlignedVec<f32>,
    /// CH-sized intermediate accumulator for layer contributions before the Head projection.
    pub(crate) head_accum: AlignedVec<f32>,
    /// Allocated global Linear projection memory (HEAD-sized).
    pub(crate) head_outputs: AlignedVec<f32>,
    /// Dimensional field size (global receptive field) for routing.
    pub(crate) receptive_field_size: usize,
    /// Shared activation buffer size.
    pub(crate) block_size: usize,
    /// Temporary accumulator for blocks (pre-allocated).
    pub(crate) block_buffer: AlignedVec<f32>,
    /// Shared conditioning-mixin scratch (`CH * WAVENET_MAX_NUM_FRAMES`).
    ///
    /// Overwritten in full by every layer, so one pair per array replaces the
    /// former per-layer copies (~120 KiB → ~12 KiB on the Standard topology)
    /// and keeps the working set resident in L1D.
    pub(crate) scratch_mixin: AlignedVec<f32>,
    /// Shared Conv1D + mixin intermediate scratch (`CH * WAVENET_MAX_NUM_FRAMES`).
    pub(crate) scratch_conv: AlignedVec<f32>,

    /// Active number of layers for soft-degrade. Set to `layers.len()` by default.
    pub(crate) effective_layers: usize,
}

impl<const IN: usize, const COND: usize, const CH: usize, const K: usize, const HEAD: usize>
    WaveNetLayerArray<IN, COND, CH, K, HEAD>
{
    /// Returns the number of heap bytes owned by this layer array.
    ///
    /// Covers every layer (weights and projections), the per-layer ring-buffer
    /// states, the input/head rechannel projections and the array-level scratch
    /// buffers (including the shared mixin/conv scratch pair).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        let layers: usize = self.layers.iter().map(|l| l.memory_bytes()).sum();
        let states: usize = self.states.iter().map(|s| s.memory_bytes()).sum();
        layers
            + states
            + self.rechannel.memory_bytes()
            + self.head_rechannel.memory_bytes()
            + self.array_outputs.memory_bytes()
            + self.head_accum.memory_bytes()
            + self.head_outputs.memory_bytes()
            + self.block_buffer.memory_bytes()
            + self.scratch_mixin.memory_bytes()
            + self.scratch_conv.memory_bytes()
    }

    /// Constructs a validated static `WaveNetLayerArray`.
    ///
    /// Pre-allocates internal working buffers and validates all topology,
    /// layer/state pairing, and tensor invariants once at construction.
    ///
    /// # Errors
    /// Returns [`NamErrorCode::InvalidModelTopology`] if `is_sound()` fails, or
    /// [`NamErrorCode::OutOfMemory`] on allocation failure.
    pub fn from_parts(
        layers: Vec<WaveNetLayer<COND, CH, K>>,
        states: Vec<WaveNetLayerState>,
        rechannel: DenseLayer<IN, CH>,
        head_rechannel: DenseLayer<CH, HEAD>,
        receptive_field_size: usize,
    ) -> Result<Self, NamErrorCode> {
        let frame_elems = CH
            .checked_mul(WAVENET_MAX_NUM_FRAMES)
            .ok_or(NamErrorCode::InvalidModelTopology)?;
        let head_elems = HEAD
            .checked_mul(WAVENET_MAX_NUM_FRAMES)
            .ok_or(NamErrorCode::InvalidModelTopology)?;
        let num_layers = layers.len();
        let array = Self {
            layers,
            states,
            rechannel,
            head_rechannel,
            array_outputs: AlignedVec::new(frame_elems, 0.0f32)?,
            head_accum: AlignedVec::new(frame_elems, 0.0f32)?,
            head_outputs: AlignedVec::new(head_elems, 0.0f32)?,
            receptive_field_size,
            block_size: CH,
            block_buffer: AlignedVec::new(frame_elems, 0.0f32)?,
            scratch_mixin: AlignedVec::new(frame_elems, 0.0f32)?,
            scratch_conv: AlignedVec::new(frame_elems, 0.0f32)?,
            effective_layers: num_layers,
        };
        if !array.is_sound() {
            return Err(NamErrorCode::InvalidModelTopology);
        }
        Ok(array)
    }

    /// Returns the layers of this array.
    #[inline(always)]
    pub fn layers(&self) -> &[WaveNetLayer<COND, CH, K>] {
        &self.layers
    }

    /// Returns the delay-line states of this array.
    #[inline(always)]
    pub fn states(&self) -> &[WaveNetLayerState] {
        &self.states
    }

    /// Returns the input rechannel dense layer.
    #[inline(always)]
    pub fn rechannel(&self) -> &DenseLayer<IN, CH> {
        &self.rechannel
    }

    /// Returns the head rechannel dense layer.
    #[inline(always)]
    pub fn head_rechannel(&self) -> &DenseLayer<CH, HEAD> {
        &self.head_rechannel
    }

    /// Returns the pre-allocated array output buffer.
    #[inline(always)]
    pub fn array_outputs(&self) -> &[f32] {
        &self.array_outputs
    }

    /// Returns the intermediate head accumulator buffer.
    #[inline(always)]
    pub fn head_accum(&self) -> &[f32] {
        &self.head_accum
    }

    /// Returns the head projection output buffer.
    #[inline(always)]
    pub fn head_outputs(&self) -> &[f32] {
        &self.head_outputs
    }

    /// Returns the receptive field size of this array.
    #[inline(always)]
    pub fn receptive_field_size(&self) -> usize {
        self.receptive_field_size
    }

    /// Returns the block buffer width.
    #[inline(always)]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Returns the active number of layers for soft-degrade.
    #[inline(always)]
    pub fn effective_layers(&self) -> usize {
        self.effective_layers
    }
    /// Sets the effective number of layers for soft-degrade.
    /// Clamped to [1, layers.len()].
    #[inline(always)]
    pub fn set_effective_layers(&mut self, n: usize) {
        self.effective_layers = n.min(self.layers.len()).max(1);
    }

    /// Returns whether this array can be dispatched to its unchecked kernels.
    ///
    /// The public fields may be mutated after construction, so the safe model
    /// entry points consult this predicate before reaching the raw-pointer
    /// layer cascade.
    pub fn is_sound(&self) -> bool {
        if CH == 0 || COND == 0 || K == 0 {
            return false;
        }
        if self.layers.is_empty()
            || self.layers.len() != self.states.len()
            || self.effective_layers == 0
            || self.effective_layers > self.layers.len()
        {
            return false;
        }
        let Some(frame_elems) = CH.checked_mul(WAVENET_MAX_NUM_FRAMES) else {
            return false;
        };
        let Some(head_elems) = HEAD.checked_mul(WAVENET_MAX_NUM_FRAMES) else {
            return false;
        };
        let Some(block_elems) = self.block_size.checked_mul(WAVENET_MAX_NUM_FRAMES) else {
            return false;
        };
        if self.array_outputs.len() < frame_elems
            || self.head_accum.len() < frame_elems
            || self.head_outputs.len() < head_elems
            || self.block_buffer.len() < block_elems
            || self.scratch_mixin.len() < frame_elems
            || self.scratch_conv.len() < frame_elems
        {
            return false;
        }
        if !self.rechannel.is_sound() || !self.head_rechannel.is_sound() {
            return false;
        }
        self.layers
            .iter()
            .zip(self.states.iter())
            .all(|(layer, state)| {
                layer.is_sound()
                    && layer
                        .conv1d
                        .backreach()
                        .is_some_and(|back| back <= state.receptive_field_size)
                    && state.is_sound_for(CH)
            })
    }

    /// Array's central processing. Fully shielded against allocations.
    ///
    /// When `prev_head_outputs` is `Some`, it is passed as `seed` in the
    /// first layer's `WavenetProcessContext` — the layer then fuses seed
    /// accumulation with tanh in a single SIMD pass. This eliminates the
    /// dedicated `copy_from_slice` of `num_frames * CH` bytes.
    ///
    /// This implements the C++ cascaded head pattern (array N seeds its head
    /// accumulator with the post-head_rechannel output of array N−1).
    ///
    /// # Safety
    /// State pointers iterate internally without bounds checks.
    #[inline]
    pub unsafe fn process_block_internal<M: SimdMath, const PREWARM: bool>(
        &mut self,
        layer_inputs: &[f32],
        condition: &[f32],
        num_frames: usize,
        prev_head_outputs: Option<&[f32]>,
    ) {
        debug_assert_eq!(self.layers.len(), self.states.len());
        // Defense in depth: `effective_layers` is public and may exceed the
        // real vector lengths without `set_effective_layers`.
        let num_layers = self
            .effective_layers
            .min(self.layers.len())
            .min(self.states.len());
        if num_layers == 0 {
            return;
        }
        let states_ptr = self.states.as_mut_ptr();
        let is_hf = crate::math::activations::activation_precision()
            == crate::math::activations::ActivationPrecision::Standard;

        // SAFETY: `states_ptr` is derived from `self.states` with `layers.len() == states.len()`
        // (the `debug_assert_eq!` above), and every index used is `< num_layers <= states.len()`
        // (`states_ptr.add(0)`, `add(i)`, and `add(i + 1)` guarded by `i + 1 < num_layers`), so
        // each `&mut *` reborrow is valid and targets a distinct state slot per layer iteration;
        // the `_mm_prefetch` calls only touch the addresses, not the contents.
        unsafe {
            let state_0 = &mut *states_ptr.add(0);
            let start = state_0.buffer_start * CH;
            self.rechannel.process_block::<M>(
                layer_inputs,
                state_0.layer_buffer.window_mut(start, num_frames * CH),
                num_frames,
            );

            let last_layer = num_layers - 1;

            // [STEP 4: Layer Inference Cascade]
            for (i, layer) in self.layers.iter_mut().enumerate() {
                if i >= num_layers {
                    break;
                }
                let current_state = &mut *states_ptr.add(i);

                if PREWARM {
                    // [STEP 4.1: Static State Propagation (Backfill)]
                    // In prewarm mode, we replicate the current sample to the entire history (Receptive Field).
                    // This ensures the network stabilizes instantly to the stationary value.
                    let start_idx = current_state.buffer_start * CH;
                    let src_range = start_idx..start_idx + CH;

                    for offset in 1..=current_state.receptive_field_size {
                        debug_assert!(
                            current_state.buffer_start >= offset,
                            "backfill underflow: bs={}, off={}",
                            current_state.buffer_start,
                            offset
                        );
                        // SAFETY: Guaranteed by the WaveNetLayerState::new constructor, which enforces buffer_start >= receptive_field_size.
                        let dst_start = current_state.buffer_start - offset;
                        let dst_idx = dst_start * CH;
                        current_state
                            .layer_buffer
                            .copy_within(src_range.clone(), dst_idx);
                    }
                }

                // Software Prefetch the next state in the cascade.
                // Bring the cache line of state i+1 (and i+2 if possible) into L1
                // while the processor resolves the arithmetic pipeline of the current layer.
                if i + 1 < num_layers {
                    _mm_prefetch::<_MM_HINT_T0>(states_ptr.add(i + 1) as *const i8);
                }
                if i + 2 < num_layers {
                    _mm_prefetch::<_MM_HINT_T0>(states_ptr.add(i + 2) as *const i8);
                }

                if i == last_layer {
                    layer.process_block_with_precision::<M>(
                        WavenetProcessContext {
                            condition,
                            head_input: &mut self.head_accum[0..num_frames * CH],
                            output: &mut self.array_outputs[0..num_frames * CH],
                            layer_buffer: &current_state.layer_buffer[..],
                            buffer_start: current_state.buffer_start,
                            num_frames,
                            block: &mut self.block_buffer[0..num_frames * self.block_size],
                            is_first_layer: i == 0,
                            seed: if i == 0 { prev_head_outputs } else { None },
                            scratch_mixin: &mut self.scratch_mixin,
                            scratch_conv: &mut self.scratch_conv,
                        },
                        is_hf,
                    );
                } else {
                    let next_state = &mut *states_ptr.add(i + 1);
                    let n_start = next_state.buffer_start * CH;
                    let next_layer_buffer =
                        next_state.layer_buffer.window_mut(n_start, num_frames * CH);

                    layer.process_block_with_precision::<M>(
                        WavenetProcessContext {
                            condition,
                            head_input: &mut self.head_accum[0..num_frames * CH],
                            output: next_layer_buffer,
                            layer_buffer: &current_state.layer_buffer[..],
                            buffer_start: current_state.buffer_start,
                            num_frames,
                            block: &mut self.block_buffer[0..num_frames * self.block_size],
                            is_first_layer: i == 0,
                            seed: if i == 0 { prev_head_outputs } else { None },
                            scratch_mixin: &mut self.scratch_mixin,
                            scratch_conv: &mut self.scratch_conv,
                        },
                        is_hf,
                    );
                }

                if !PREWARM {
                    current_state.advance_frames(num_frames, CH);
                }
            }

            // [STEP 5: Dimensional Closure (Head Rechannel)]
            // The dense matrix funnels the accumulator (sum of skip-connections from all layers,
            // of size `CH`) into a smaller `HEAD` dimension (e.g., 16 -> 8 or 16 -> 1).
            // Uses f32 native precision for this critical final projection (tonal fidelity),
            // while the backbone runs quantized (BF16/F16) for performance.
            self.head_rechannel.process_block::<M>(
                &self.head_accum[0..num_frames * CH],
                &mut self.head_outputs[0..num_frames * HEAD],
                num_frames,
            );
        }
    }

    /// Processes data in Pre-warm mode to initialize and stabilize temporal memory.
    ///
    /// [SCIENTIFIC EXPLANATION]
    /// Causal convolution neural networks like WaveNet have an internal state that actively
    /// depends on N past steps (Receptive Field). When loading a fresh model, the allocated
    /// network memory (Ring Buffers) contains "pure zeros" or computational garbage.
    /// Pre-warm feeds a continuous inert signal (Absolute Silence) into the network so as to
    /// fill the entire past window. The resulting cold-start transients "drain"
    /// silently into oblivion, ensuring the first audio sample when turning on the device
    /// sounds organic and stable, without pops or clicks.
    /// # Safety
    /// Call this via `dispatch_simd!` macro only.
    #[inline(always)]
    pub unsafe fn prewarm_internal<M: SimdMath>(
        &mut self,
        layer_inputs: &[f32],
        condition: &[f32],
        prev_head_outputs: Option<&[f32]>,
    ) {
        // SAFETY: `prewarm_internal` is an `unsafe fn` only reachable through the `dispatch_simd!`
        // macro (per its docs), which dispatches on runtime CPUID feature checks to a matching
        // `#[target_feature]` backend `M`; the buffers are the same validated slices passed to
        // this safe wrapper.
        unsafe {
            // Unified via shared code: we process 1 frame with the prewarm flag active.
            // [STEP 4.1] inside `process_block_internal` handles the backfill.
            self.process_block_internal::<M, true>(layer_inputs, condition, 1, prev_head_outputs);
        }
    }
}
