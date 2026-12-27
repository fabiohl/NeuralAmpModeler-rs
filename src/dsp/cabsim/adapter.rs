// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! RT-safe variable-block adapter for
//! [`ConvEngine`](crate::dsp::cabsim::conv::ConvEngine).
//!
//! [`ConvEngine::process()`](crate::dsp::cabsim::conv::ConvEngine::process) requires exactly
//! `partition_size` samples per call.
//! Audio hosts fragment blocks into arbitrary-sized sub-blocks due to
//! sample-accurate parameter automation events. `CabSimAdapter` accumulates
//! sub-blocks until a full partition is available, processes it through
//! the UPOLS engine, and delivers output causally — matching the
//! engine's inherent `partition_size`-sample latency.
//!
//! ## Design
//!
//! *   **FIFO input accumulator** — sub-blocks are buffered until
//!     `partition_size` samples are collected.
//! *   **FIFO output queue** — [`ConvEngine::process()`](crate::dsp::cabsim::conv::ConvEngine::process)
//!     renders partitions directly into the output queue (`2 × partition_size`),
//!     with no intermediate scratch partition; slices are returned on subsequent
//!     [`process_variable()`](crate::dsp::cabsim::adapter::CabSimAdapter::process_variable) calls. The output
//!     buffer is `2 × partition_size` to avoid overwriting unconsumed
//!     output when a second partition completes before the first is fully
//!     drained.
//! *   **Zero-alloc hot path** — all buffers are pre-allocated in
//!     [`new()`](crate::dsp::cabsim::adapter::CabSimAdapter::new).
//! *   **In-place processing** — [`process_in_place()`](crate::dsp::cabsim::adapter::CabSimAdapter::process_in_place)
//!     reads and writes the same buffer, eliminating the destination copy
//!     on the audio callback.
//! *   **Constant latency** — the output queue starts with one partition of
//!     silence, so output is delayed by exactly `partition_size` for any
//!     sub-block sizes.

use super::conv::ConvEngine;
use super::level_policy::IrLevelPolicy;
use super::loader::CabSimLoadedIr;
use crate::common::diagnostics::NamErrorCode;
use crate::common::spsc::{RT_STATUS_CABSIM_CONTRACT_VIOLATION, RtStatusFlags};
use crate::math::common::AlignedVec;
use std::io;
use std::path::Path;

/// RT-safe adapter that bridges fixed-partition [`ConvEngine`] to
/// variable-size sub-blocks (as produced by host sample-accurate events).
pub struct CabSimAdapter {
    engine: Box<ConvEngine>,
    partition: usize,
    input_buf: AlignedVec<f32>,
    output_buf: AlignedVec<f32>,
    input_count: usize,
    output_read: usize,
    output_write: usize,
    /// Remaining ring-out budget (zero-input samples still to be fed before
    /// the IR tail is fully flushed). Armed by [`rearm_tail`](Self::rearm_tail)
    /// on the active-audio path and consumed by
    /// [`drain_tail`](Self::drain_tail) after the input went silent.
    tail_pending: usize,
}

impl CabSimAdapter {
    /// Creates an adapter wrapping the given convolution engine.
    ///
    /// Pre-allocates all FIFO and scratch buffers to the engine's
    /// `partition_size`. The hot path in [`process_variable`](CabSimAdapter::process_variable) is zero-alloc.
    pub fn new(engine: Box<ConvEngine>) -> Result<Self, NamErrorCode> {
        let partition = engine.partition_size();
        Ok(Self {
            engine,
            partition,
            input_buf: AlignedVec::new(2 * partition, 0.0_f32)?,
            output_buf: AlignedVec::new(2 * partition, 0.0_f32)?,
            input_count: 0,
            output_read: 0,
            // Primed with one partition of silence.
            output_write: partition,
            tail_pending: 0,
        })
    }

    /// Returns the engine's partition size in samples.
    #[inline(always)]
    pub fn partition_size(&self) -> usize {
        self.partition
    }

    /// Returns the algorithmic latency in samples (= `partition_size`).
    #[inline(always)]
    pub fn latency_samples(&self) -> usize {
        self.partition
    }

    /// Returns `true` if no IR is loaded (passthrough mode).
    #[inline(always)]
    pub fn is_passthrough(&self) -> bool {
        self.engine.is_passthrough()
    }

    /// Returns the number of IR partitions in the underlying engine.
    #[inline(always)]
    pub fn num_partitions(&self) -> usize {
        self.engine.num_partitions()
    }

    /// Returns a reference to the inner [`ConvEngine`].
    #[inline(always)]
    pub fn engine(&self) -> &ConvEngine {
        &self.engine
    }

    /// Returns a mutable reference to the inner [`ConvEngine`].
    #[inline(always)]
    pub fn engine_mut(&mut self) -> &mut ConvEngine {
        &mut self.engine
    }

    /// Returns `true` if the accumulator holds a partial partition.
    #[inline(always)]
    pub fn needs_flush(&self) -> bool {
        self.input_count > 0
    }

    /// Resets the adapter to its post-construction state: clears the input
    /// accumulator and output queue, rewinds both counters, and resets the
    /// underlying [`ConvEngine`] (zeroes its FDL so no tail from previous
    /// audio survives).
    ///
    /// In-place and zero-alloc (RT-safe) — preserves the loaded IR and the
    /// RFFT plan; a subsequent `process_variable` is bit-identical to a
    /// freshly constructed adapter with the same IR.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.input_buf.fill(0.0);
        self.output_buf.fill(0.0);
        self.input_count = 0;
        self.output_read = 0;
        // Re-prime the queue with one partition of silence.
        self.output_write = self.partition;
        self.tail_pending = 0;
        self.engine.reset();
    }

    /// Returns the estimated number of non-silent output samples remaining
    /// before the IR tail is fully drained. Blocks the round number of
    /// partitions needed to flush the FDL plus the accumulated input.
    #[inline(always)]
    pub fn tail_samples(&self) -> usize {
        if self.engine.is_passthrough() {
            return 0;
        }
        self.engine.num_partitions().saturating_mul(self.partition) + self.partition // one extra block for adapter fifo accumulator
    }

    /// Re-arms the IR ring-out budget to the full tail duration
    /// ([`tail_samples`](Self::tail_samples)).
    ///
    /// The pipeline calls this on the active-audio path — after a sub-block
    /// containing fresh signal was fed to the adapter — so the next silence
    /// event always flushes the complete IR response. A no-op for passthrough
    /// adapters (budget stays 0).
    ///
    /// RT-safe: plain counter write, zero-alloc.
    #[inline(always)]
    pub fn rearm_tail(&mut self) {
        self.tail_pending = self.tail_samples();
    }

    /// Returns the remaining ring-out budget in samples — the number of
    /// zero-input samples still to be fed through
    /// [`drain_tail`](Self::drain_tail) before the IR tail is fully flushed.
    ///
    /// `0` means there is nothing left to ring out (or the adapter is in
    /// passthrough mode); the pipeline can switch to true silence.
    #[inline(always)]
    pub fn remaining_tail_samples(&self) -> usize {
        self.tail_pending
    }

    /// Feeds zero-input flush sub-blocks through the engine, delivering the
    /// decaying IR ring-out into `output`.
    ///
    /// Called after the input went silent (noise gate closed): the convolution
    /// tail is intentional signal, so it is rendered to completion instead of
    /// being truncated by an instant cut to silence. Each full partition of
    /// zeros advances the engine FDL by one step; the tail stream is
    /// delivered causally into `output` and the remaining
    /// [`remaining_tail_samples`](Self::remaining_tail_samples) budget is
    /// consumed by the same amount; once the budget and the FDL are
    /// exhausted, further calls emit silence.
    ///
    /// Drain never re-arms the budget (no signal reaches the convolution),
    /// guaranteeing termination.
    ///
    /// Like [`process_block`](Self::process_block), the drain is
    /// block-size-agnostic: `output` has **no partition cap** — the driver
    /// chunks it internally (full partitions first, then the partial
    /// remainder), so a partition installed below the host quantum (e.g. a
    /// 128-sample policy under a 512-sample host buffer) still drains the
    /// ring-out contiguously per callback instead of clamping the stream and
    /// raising [`RT_STATUS_CABSIM_CONTRACT_VIOLATION`].
    ///
    /// # RT-Safety
    ///
    /// Zero-alloc, lock-free, never panics.
    pub fn drain_tail(&mut self, output: &mut [f32], rt_status: Option<&RtStatusFlags>) {
        if self.engine.is_passthrough() {
            output.fill(0.0);
            return;
        }

        // Single sweep of zero-input windows: exactly the accumulate/run/
        // deliver sequence a partition-capped call executes, repeated per
        // partition-sized window, so the ring-out stream is
        // blocking-invariant and the budget is consumed by the full block.
        for chunk in output.chunks_mut(self.partition) {
            let sub_n = chunk.len();
            self.input_buf[self.input_count..self.input_count + sub_n].fill(0.0);
            self.input_count += sub_n;
            self.run_partitions(rt_status);
            self.deliver(sub_n, chunk);
            self.tail_pending = self.tail_pending.saturating_sub(sub_n);
        }
    }

    /// Processes a variable-size sub-block through the convolution engine.
    ///
    /// Accumulates samples until a full partition is ready, then runs
    /// [`ConvEngine::process`] and stages the output. Delivers available
    /// output samples into `output`, filling the remainder with silence.
    ///
    /// # Constraints
    ///
    /// *   `input.len() == output.len() <= partition_size`
    /// *   `input.len() > 0` (use empty slice for flush passes)
    /// *   `input` and `output` must not overlap — use
    ///     [`process_in_place`](CabSimAdapter::process_in_place) to process a
    ///     single buffer in place.
    ///
    /// # Host Contract Violations (F-03)
    ///
    /// During host quantum renegotiation a sub-block may exceed `partition_size`
    /// (or `input`/`output` lengths may disagree) before the new adapter arrives
    /// via the SPSC swap. Instead of panicking on the audio thread, the adapter
    /// clamps processing to `min(input.len(), partition, output.len())` and
    /// raises [`RT_STATUS_CABSIM_CONTRACT_VIOLATION`] on `rt_status` (lock-free,
    /// zero-alloc, no RT logging) so the control thread can log/remediate.
    /// The main thread observes the flag together with
    /// [`crate::common::spsc::RT_STATUS_NEEDS_CABSIM_REBUILD`].
    ///
    /// # RT-Safety
    ///
    /// Zero-alloc, lock-free, never panics.
    pub fn process_variable(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        rt_status: Option<&RtStatusFlags>,
    ) {
        let sub_n = input.len().min(self.partition).min(output.len());
        debug_assert_eq!(output.len(), input.len());
        let contract_violation = input.len() > self.partition || output.len() != input.len();
        if contract_violation && let Some(rt) = rt_status {
            rt.set_flag(RT_STATUS_CABSIM_CONTRACT_VIOLATION);
        }

        if self.engine.is_passthrough() {
            output[..sub_n].copy_from_slice(&input[..sub_n]);
            output[sub_n..].fill(0.0);
            return;
        }

        self.accumulate(input, sub_n);
        self.run_partitions(rt_status);
        self.deliver(sub_n, output);
    }

    /// In-place variant of [`process_variable`](CabSimAdapter::process_variable)
    /// that reads and writes the same buffer, avoiding a separate destination
    /// slice (and its intermediate copy) on the audio callback.
    ///
    /// This is the preferred production variant: the pipeline (and any host)
    /// processing from a pre-filled work buffer saves the full sub-block copy
    /// that `process_variable` needs for its separate input/destination
    /// slices. All input samples are consumed into the internal input FIFO
    /// before any output is written back into `input_output`, so aliasing the
    /// source and destination is safe.
    ///
    /// `input_output` is modified in place: consumed samples are overwritten
    /// by the causal convolution output and the suffix is silenced.
    /// `rt_status` is optional telemetry plumbing — when `Some`, host contract
    /// violations (e.g. an oversize sub-block during quantum renegotiation)
    /// are reported through [`RT_STATUS_CABSIM_CONTRACT_VIOLATION`] instead of
    /// panicking on the audio thread.
    ///
    /// # Constraints
    ///
    /// *   `input_output.len() <= partition_size`
    /// *   `input_output.len() > 0` (use empty slice for flush passes)
    ///
    /// # RT-Safety
    ///
    /// Zero-alloc, lock-free, never panics.
    pub fn process_in_place(
        &mut self,
        input_output: &mut [f32],
        rt_status: Option<&RtStatusFlags>,
    ) {
        let sub_n = input_output.len().min(self.partition);
        let contract_violation = input_output.len() > self.partition;
        if contract_violation && let Some(rt) = rt_status {
            rt.set_flag(RT_STATUS_CABSIM_CONTRACT_VIOLATION);
        }

        if self.engine.is_passthrough() {
            input_output[sub_n..].fill(0.0);
            return;
        }

        self.accumulate(input_output, sub_n);
        self.run_partitions(rt_status);
        self.deliver(sub_n, input_output);
    }

    /// Processes a host block of arbitrary size through the fixed-partition
    /// engine, batching the FIFO mechanics internally in a single sweep.
    ///
    /// This is the driver-level entry point that decouples the partition
    /// size (an installation-time policy, chosen when the IR is built) from
    /// the host quantum: `input_output` has **no partition cap**, and the
    /// driver chunks it internally, so cab-sim algorithmic latency no longer
    /// tracks the host quantum and quantum renegotiations do not force a
    /// rebuild when only the block size changed.
    ///
    /// # Constraints
    ///
    /// *   `input_output.len() > 0` (an empty slice is a harmless no-op;
    ///     ring-out flushing remains the domain of
    ///     [`drain_tail`](CabSimAdapter::drain_tail))
    /// *   No partition cap on `input_output.len()` — the driver chunks
    ///     internally and therefore never raises
    ///     [`RT_STATUS_CABSIM_CONTRACT_VIOLATION`]
    ///
    /// # Semantics
    ///
    /// *   Output is causal; the first `partition_size` samples of a fresh
    ///     adapter remain silent ([`latency_samples`](Self::latency_samples)).
    /// *   Bit-identical to the current consumer path — slicing each host
    ///     block into `partition_size`-capped windows and calling
    ///     [`process_in_place`](Self::process_in_place) per window: same
    ///     accumulate order, same partition MAC order, same delivery order,
    ///     same constant `partition_size` delay. The number
    ///     of internal FIFO copies per partition is the same as the
    ///     consumer-side loop, minus the per-call contract checks and call
    ///     overhead.
    /// *   [`rearm_tail`](Self::rearm_tail) / [`drain_tail`](Self::drain_tail)
    ///     semantics are unchanged: re-arming stays per host block, never per
    ///     internal chunk.
    ///
    /// # RT-Safety
    ///
    /// Zero-alloc, lock-free, never panics.
    pub fn process_block(&mut self, input_output: &mut [f32], rt_status: Option<&RtStatusFlags>) {
        if self.engine.is_passthrough() {
            return;
        }
        // Single FIFO sweep: full partitions first, then the partial tail —
        // exactly the accumulate/run/deliver sequence `process_in_place`
        // executes per sub-block, so the output stream is blocking-invariant.
        let mut blocks = input_output.chunks_exact_mut(self.partition);
        for block in blocks.by_ref() {
            self.accumulate(block, self.partition);
            self.run_partitions(rt_status);
            self.deliver(self.partition, block);
        }
        let tail = blocks.into_remainder();
        if !tail.is_empty() {
            let sub_n = tail.len();
            self.accumulate(tail, sub_n);
            self.run_partitions(rt_status);
            self.deliver(sub_n, tail);
        }
    }

    /// Consumes `sub_n` samples from `input` into the input FIFO.
    #[inline(always)]
    fn accumulate(&mut self, input: &[f32], sub_n: usize) {
        if sub_n > 0 {
            self.input_buf[self.input_count..self.input_count + sub_n]
                .copy_from_slice(&input[..sub_n]);
            self.input_count += sub_n;
        }
    }

    /// Renders every accumulated full partition directly into the free region
    /// of `self.output_buf`, keeping the output FIFO contiguous via the
    /// shift-to-front compaction.
    #[inline(always)]
    fn run_partitions(&mut self, rt_status: Option<&RtStatusFlags>) {
        while self.input_count >= self.partition {
            if self.output_read > 0 {
                let remaining = self.output_write - self.output_read;
                if remaining > 0 {
                    self.output_buf
                        .copy_within(self.output_read..self.output_write, 0);
                }
                self.output_write = remaining;
                self.output_read = 0;
            }

            // Render straight into the output-FIFO partitions. The
            // compaction above guarantees at most `partition` samples remain
            // queued at the front, so the write region
            // `[output_write, output_write + partition)` never overflows the
            // `2 * partition` pre-allocated queue.
            debug_assert!(self.output_write + self.partition <= self.output_buf.len());
            self.engine.process(
                &self.input_buf[..self.partition],
                &mut self.output_buf[self.output_write..self.output_write + self.partition],
                rt_status,
            );
            self.output_write += self.partition;

            let remaining = self.input_count - self.partition;
            if remaining > 0 {
                self.input_buf
                    .copy_within(self.partition..self.input_count, 0);
            }
            self.input_count = remaining;
        }
    }

    /// Moves up to `sub_n` queued output samples into `output`, filling the
    /// remainder with silence.
    #[inline(always)]
    fn deliver(&mut self, sub_n: usize, output: &mut [f32]) {
        let available = self.output_write - self.output_read;
        let n = sub_n.min(available);
        if n > 0 {
            output[..n].copy_from_slice(&self.output_buf[self.output_read..self.output_read + n]);
            self.output_read += n;
        }
        // Unreachable: the primed queue never underruns.
        output[n..].fill(0.0);

        if self.output_read >= self.output_write {
            self.output_read = 0;
            self.output_write = 0;
        }
    }
}

/// Stereo pair of independent cab-sim convolution adapters.
///
/// One [`CabSimAdapter`] per channel so that the L and R streams never share
/// convolutional state (input FIFO, FDL partitions, accumulators). Each
/// channel's impulse response evolves strictly along its own time axis;
/// running a single stateful adapter over L and then R would process R as a
/// temporal continuation of L, corrupting the impulse response and creating
/// severe artificial crosstalk.
///
/// Both adapters are built from the same IR with identical configuration
/// (partition size, engine layout); only their mutable processing state is
/// independent.
///
/// `sample_rate` records the rate at which both adapters' IRs are
/// calibrated — the sample rate of the stream point where the pair is
/// inserted. Consumers compare it against their effective output rate to
/// detect rate drift and request a recalibrated rebuild: an IR must always
/// represent the rate where it runs.
///
/// Build pairs with [`CabSimPair::from_loaded_ir`], [`CabSimPair::from_samples`],
/// [`CabSimPair::from_path`] or [`CabSimPair::from_bytes`]; the fields stay public
/// for inspection, but construction is closed so the adapter invariants hold.
#[non_exhaustive]
pub struct CabSimPair {
    /// Left-channel adapter (owns its engine, FIFO, and FDL state).
    pub l: Box<CabSimAdapter>,
    /// Right-channel adapter (owns its engine, FIFO, and FDL state).
    pub r: Box<CabSimAdapter>,
    /// Sample rate both IRs are calibrated to (insertion-point rate).
    pub sample_rate: u32,
    /// `true` when both channels convolve the exact same IR (bit-identical
    /// after any policy/resample applied at build time). Mono-IR pairs may
    /// legally take the fused mono path (process L, mirror to R); pairs with
    /// distinct L/R IRs must run both adapters. Computed once at build time
    /// (off-RT) from the post-policy kernels; never mutated on the RT path.
    pub ir_is_mono: bool,
}

/// Failure while building a [`CabSimPair`] directly from an IR file or byte slice.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CabSimPairError {
    /// The IR could not be read, parsed, or resampled.
    #[error("cab-sim IR load failed: {0}")]
    Ir(#[from] io::Error),
    /// The convolution engine or adapter could not be allocated for the IR.
    #[error("cab-sim convolution build failed: {0}")]
    Build(#[from] NamErrorCode),
}

/// Returns `true` when both kernels hold identical samples (bitwise, so NaN never matches).
fn same_kernel(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn build_adapter(
    kernel: &[f32],
    partition_size: usize,
) -> Result<Box<CabSimAdapter>, NamErrorCode> {
    let engine = ConvEngine::new(kernel, partition_size)?;
    Ok(Box::new(CabSimAdapter::new(Box::new(engine))?))
}

impl CabSimPair {
    /// Assembles a pair from two already-built adapters.
    ///
    /// Both adapters must share the same partition size and be built from the
    /// same configuration; `ir_is_mono` must be `true` only when both kernels
    /// are bit-identical. Prefer the `from_*` constructors, which derive these
    /// invariants from the IR.
    pub fn new(
        l: Box<CabSimAdapter>,
        r: Box<CabSimAdapter>,
        sample_rate: u32,
        ir_is_mono: bool,
    ) -> Self {
        debug_assert_eq!(
            l.partition_size(),
            r.partition_size(),
            "stereo pair channels must share one partition size"
        );
        Self {
            l,
            r,
            sample_rate,
            ir_is_mono,
        }
    }

    /// Builds a pair from raw IR samples at `sample_rate`, one adapter per channel.
    ///
    /// `samples_r` of `None` is a mono IR: both channels convolve `samples_l`
    /// and `ir_is_mono` is `true`. A stereo IR sets `ir_is_mono` only when both
    /// kernels are bit-identical. Runs off-RT: allocates both engines.
    pub fn from_samples(
        samples_l: &[f32],
        samples_r: Option<&[f32]>,
        sample_rate: u32,
        partition_size: usize,
    ) -> Result<Box<Self>, NamErrorCode> {
        let ir_is_mono = samples_r.is_none_or(|r| same_kernel(samples_l, r));
        let l = build_adapter(samples_l, partition_size)?;
        let r = build_adapter(samples_r.unwrap_or(samples_l), partition_size)?;
        Ok(Box::new(Self::new(l, r, sample_rate, ir_is_mono)))
    }

    /// Builds a pair from a loaded IR, honouring its channel layout and rate.
    ///
    /// The pair runs at [`CabSimLoadedIr::sample_rate`]; the IR must already be
    /// resampled to the insertion rate.
    pub fn from_loaded_ir(
        ir: &CabSimLoadedIr,
        partition_size: usize,
    ) -> Result<Box<Self>, NamErrorCode> {
        Self::from_samples(
            &ir.samples_l,
            ir.samples_r.as_deref(),
            ir.sample_rate,
            partition_size,
        )
    }

    /// Loads a mono or stereo WAV IR from `path` and builds the pair off-RT.
    pub fn from_path(
        path: impl AsRef<Path>,
        target_rate: u32,
        policy: IrLevelPolicy,
        partition_size: usize,
    ) -> Result<Box<Self>, CabSimPairError> {
        let ir = CabSimLoadedIr::load_from_path(path, target_rate, policy)?;
        Ok(Self::from_loaded_ir(&ir, partition_size)?)
    }

    /// Loads a mono or stereo WAV IR from memory and builds the pair off-RT.
    pub fn from_bytes(
        data: &[u8],
        target_rate: u32,
        policy: IrLevelPolicy,
        partition_size: usize,
    ) -> Result<Box<Self>, CabSimPairError> {
        let ir = CabSimLoadedIr::load_from_memory(data, target_rate, policy)?;
        Ok(Self::from_loaded_ir(&ir, partition_size)?)
    }

    /// Returns the partition size in samples (identical on both channels by
    /// construction).
    #[inline(always)]
    pub fn partition_size(&self) -> usize {
        self.l.partition_size()
    }

    /// In-place stereo processing: runs both channel adapters over their
    /// slices without any intermediate copy.
    ///
    /// This is the preferred production variant over
    /// [`process_variable`](CabSimAdapter::process_variable)-style separate
    /// input/destination buffers — the host processes its work buffers
    /// directly, saving the per-callback copy of the copy-based API. Each
    /// slice is modified in place by its own adapter (`samples_l` through
    /// [`l`](CabSimPair::l), `samples_r` through [`r`](CabSimPair::r)); the
    /// two adapters never share convolutional state, so each channel's
    /// impulse response evolves strictly along its own time axis.
    ///
    /// `rt_status` is optional telemetry plumbing (contract-violation
    /// reporting, see [`RT_STATUS_CABSIM_CONTRACT_VIOLATION`]).
    ///
    /// # Constraints
    ///
    /// *   `samples_l.len() <= partition_size` and `samples_r.len() <=
    ///     partition_size`
    /// *   Both lengths must be equal for stereo content (the pipeline
    ///     contract; oversized or mismatched slices are clamped and reported
    ///     via `rt_status`).
    ///
    /// # RT-Safety
    ///
    /// Zero-alloc, lock-free, never panics.
    #[inline(always)]
    pub fn process_in_place_stereo(
        &mut self,
        samples_l: &mut [f32],
        samples_r: &mut [f32],
        rt_status: Option<&RtStatusFlags>,
    ) {
        self.l.process_in_place(samples_l, rt_status);
        self.r.process_in_place(samples_r, rt_status);
    }

    /// Block-size-agnostic stereo processing: runs both channel adapters
    /// over host blocks of any size, batching the FIFO mechanics internally.
    ///
    /// The pair-level mirror of [`CabSimAdapter::process_block`]: each slice
    /// has no partition cap and is chunked internally by its own adapter, so
    /// the pair's IR latency is decoupled from the host quantum. Channel
    /// state remains fully independent — the two adapters never share
    /// convolutional state.
    ///
    /// `rt_status` is optional telemetry plumbing (the driver never raises
    /// [`RT_STATUS_CABSIM_CONTRACT_VIOLATION`]; it chunks by construction).
    ///
    /// # Constraints
    ///
    /// *   `samples_l.len() == samples_r.len()` for stereo content (the
    ///     pipeline contract; each slice is processed fully by its own
    ///     adapter, no clamping).
    /// *   Non-empty slices; an empty slice is a harmless no-op.
    ///
    /// # RT-Safety
    ///
    /// Zero-alloc, lock-free, never panics.
    #[inline(always)]
    pub fn process_block_stereo(
        &mut self,
        samples_l: &mut [f32],
        samples_r: &mut [f32],
        rt_status: Option<&RtStatusFlags>,
    ) {
        debug_assert_eq!(
            samples_l.len(),
            samples_r.len(),
            "stereo pipeline contract: L and R host blocks must match"
        );
        self.l.process_block(samples_l, rt_status);
        self.r.process_block(samples_r, rt_status);
    }

    /// Maximum remaining IR ring-out budget across both channels.
    ///
    /// `0` means both channels finished ringing out; the pipeline can switch
    /// to true silence. See [`CabSimAdapter::remaining_tail_samples`].
    #[inline(always)]
    pub fn remaining_tail_samples(&self) -> usize {
        self.l
            .remaining_tail_samples()
            .max(self.r.remaining_tail_samples())
    }

    /// Re-arms both channels' IR ring-out budget to the full tail duration.
    ///
    /// Called on the active-audio path, after fresh signal was fed through
    /// the pair. See [`CabSimAdapter::rearm_tail`].
    #[inline(always)]
    pub fn rearm_tail(&mut self) {
        self.l.rearm_tail();
        self.r.rearm_tail();
    }

    /// Feeds zero-input flush sub-blocks through both channel engines,
    /// delivering the decaying IR ring-out into `out_l`/`out_r`.
    ///
    /// Both adapters always advance together (their FDLs must flush
    /// independently), even when the pipeline is currently mirroring one
    /// channel into the other. Each slice is block-size-agnostic (no
    /// partition cap; chunked internally). See
    /// [`CabSimAdapter::drain_tail`].
    #[inline(always)]
    pub fn drain_tail_stereo(
        &mut self,
        out_l: &mut [f32],
        out_r: &mut [f32],
        rt_status: Option<&RtStatusFlags>,
    ) {
        self.l.drain_tail(out_l, rt_status);
        self.r.drain_tail(out_r, rt_status);
    }
}

impl std::fmt::Debug for CabSimAdapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CabSimAdapter")
            .field("partition", &self.partition)
            .field("input_count", &self.input_count)
            .field("output_read", &self.output_read)
            .field("output_write", &self.output_write)
            .field("tail_pending", &self.tail_pending)
            .field("is_passthrough", &self.is_passthrough())
            .field("num_partitions", &self.num_partitions())
            .finish()
    }
}

impl std::fmt::Debug for CabSimPair {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CabSimPair")
            .field("sample_rate", &self.sample_rate)
            .field("ir_is_mono", &self.ir_is_mono)
            .field("partition_size", &self.partition_size())
            .field("l", &self.l)
            .field("r", &self.r)
            .finish()
    }
}

#[cfg(test)]
#[path = "adapter_test.rs"]
mod adapter_test;
