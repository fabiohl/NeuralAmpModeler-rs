// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! ## Final drain policy
//!
//! The `GcOverflowBuffer`, the GC consumer, and the RT parking lot must be
//! drained by a non-real-time control thread before the processing pipeline is
//! destroyed. Destruction of real-time shared state cannot perform that drain
//! because the consumer belongs to the control-plane lifecycle.
//!
//! `drain_gc_channels` is the canonical off-RT drain path. During live
//! processing, periodic housekeeping must pass a separate empty parking lot;
//! the non-atomic RT-owned lot must not be drained concurrently. Pass the live
//! lot only after all real-time producers have stopped and ownership has been
//! transferred to the control thread. Any residual item at abrupt process
//! termination is an integration-level shutdown concern, not permission to
//! drop heap-owned values on the audio thread.

use crate::common::atomics::AtomicU64;
use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicBool, Ordering};
use rtrb::Consumer;

/// Unified declaration of GcItem variants and their type IDs.
///
/// Each entry maps a variant name to its inner type and a unique `type_id`.
/// The macro generates the `GcItem` enum plus the `Debug` impl and the
/// `type_id` accessor from this single source of truth. To add a new GC item
/// type, only this invocation needs updating — no more duplicated match blocks.
///
/// The `type_id` is retained as stable, per-variant telemetry metadata; it is
/// no longer part of any wire format because the overflow buffer stores the
/// boxed item directly in a typed slot (crate-internal, `mem::forget`-safe).
macro_rules! define_gc_item {
    (
        $(
            $(#[$attr:meta])*
            $variant:ident($inner:ty) = $id:literal
        ),+ $(,)?
    ) => {
        /// Represents an item that should be safely disposed outside the audio thread.
        ///
        /// Dropping any variant may involve heavy memory deallocations and must
        /// always occur off the real-time audio thread (for example via
        /// [`drain_gc_channels`]).
        #[non_exhaustive]
        #[expect(missing_docs, reason = "Docs for generated enum variants are provided by the macro invocation site — repeating would duplicate the doc contract")]
        pub enum GcItem {
            $(
                $(#[$attr])*
                $variant(Box<$inner>),
            )*
        }

        impl std::fmt::Debug for GcItem {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                match self {
                    $(
                        $(#[$attr])*
                        GcItem::$variant(_) => f.debug_tuple(stringify!($variant)).finish(),
                    )*
                }
            }
        }

        impl GcItem {
            /// Returns the stable type ID for this GC item variant.
            ///
            /// Retained as stable, per-variant telemetry/metadata; it is no
            /// longer part of any wire format (the overflow buffer stores the
            /// boxed item directly in a typed slot).
            #[cfg_attr(not(test), expect(dead_code, reason = "documented per-variant metadata; consumed by the GC dispatch tests only"))]
            fn type_id(&self) -> u8 {
                match self {
                    $(
                        $(#[$attr])*
                        GcItem::$variant(_) => $id,
                    )*
                }
            }
        }
    };
}

define_gc_item! {
    Model(crate::models::StaticModel) = 1,
    Resampler(crate::dsp::resampler::NamResampler) = 2,
    CabConvAdapter(crate::dsp::cabsim::adapter::CabSimAdapter) = 4,
    Oversample(crate::dsp::oversample::OversampleEngine) = 5,
    Streaming(crate::dsp::resampling::StreamingResampleBuffer) = 6,
    CabSimPair(crate::dsp::cabsim::adapter::CabSimPair) = 7,
    ResamplerSwap(crate::common::spsc::ResamplerSwapPayload) = 8,
    CabSimSwap(crate::common::spsc::CabSimSwapPayload) = 9,
    SlimModelPair(crate::common::spsc::SlimModelPair) = 10,
    OsEnginePair(crate::dsp::oversample::OsEnginePair) = 11,
    SriBankPair(crate::dsp::oversample::SriBankPair) = 12,
    SriModelBank(crate::dsp::oversample::SriModelBank) = 13,
    #[cfg(test)]
    Test(std::sync::Arc<std::sync::atomic::AtomicU32>) = 255,
    #[cfg(test)]
    TestDrop(TestDropGuard) = 252,
    // Loom-model-checking payloads (long suite phase 7, `--cfg loom`): these
    // are never compiled into any normal build. `LoomProbe` wraps a loom
    // `UnsafeCell` so the permutation engine can detect a payload data race
    // (producer write vs. consumer read) across the overflow-buffer AcqRel
    // slot handoff; `LoomTag` carries a plain id for exactly-once cascade
    // bookkeeping (the SPSC tier uses `rtrb`, whose std atomics loom cannot
    // see, so a loom cell there would produce spurious races).
    #[cfg(loom)]
    LoomProbe(loom::cell::UnsafeCell<u32>) = 254,
    #[cfg(loom)]
    LoomTag(u32) = 253,
}

#[cfg(test)]
#[path = "gc_test.rs"]
mod gc_test;

/// Test-only drop-counting guard verifying exact destruction counts and zero double frees.
#[cfg(test)]
#[derive(Debug)]
pub struct TestDropGuard {
    drops: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    dropped: bool,
}

#[cfg(test)]
impl TestDropGuard {
    /// Creates a new guard incrementing `drops` when dropped.
    pub fn new(drops: std::sync::Arc<std::sync::atomic::AtomicUsize>) -> Self {
        Self {
            drops,
            dropped: false,
        }
    }
}

#[cfg(test)]
impl Drop for TestDropGuard {
    fn drop(&mut self) {
        assert!(!self.dropped, "double free detected in TestDropGuard");
        self.dropped = true;
        self.drops.fetch_add(1, Ordering::Relaxed);
    }
}

/// Slot state for the GC overflow buffer.
///
/// The state word is the *only* atomically synchronized field: `payload` is
/// non-atomic and is read/written only by the thread that owns the state
/// transition it observes through `compare_exchange`/`store`.
const SLOT_EMPTY: u64 = 0;
const SLOT_WRITING: u64 = 1;
const SLOT_READY: u64 = 2;
const SLOT_DRAINING: u64 = 3;

/// One overflow slot: an atomically-versioned state plus an inline payload.
///
/// Storing the `GcItem` directly (instead of packing its pointer into 56 bits
/// of a `u64`) keeps full pointer provenance for Miri and for platforms whose
/// heap addresses exceed 56 bits — e.g. ARM64 with top-byte-ignore (TBI) in
/// use, or 57-bit x86-64 (LA57) layouts where the top byte is not guaranteed
/// zero. The payload is never torn: it is published by the `Release` store of
/// [`SLOT_READY`] and reclaimed by the matching `Acquire` transition.
struct OverflowSlot {
    state: AtomicU64,
    payload: UnsafeCell<MaybeUninit<GcItem>>,
}

// SAFETY: exclusive access to `payload` is arbitrated by the AcqRel state
// transitions (EMPTY -> WRITING -> READY -> DRAINING -> EMPTY). A writer touches
// the payload only after winning `compare_exchange(EMPTY, WRITING)`, a reader
// only after winning `compare_exchange(READY, DRAINING)`, so at most one thread
// accesses the payload at a time; the Release/Acquire pair on `state` publishes
// the payload write to the reader.
unsafe impl Sync for OverflowSlot {}

impl OverflowSlot {
    /// Creates an empty slot with an uninitialized payload.
    fn new() -> Self {
        Self {
            state: AtomicU64::new(SLOT_EMPTY),
            payload: UnsafeCell::new(MaybeUninit::uninit()),
        }
    }
}

/// Circular "final parking" buffer for GC items.
///
/// Used when the main SPSC channel and the thread's parking lot are both full.
/// Under the backpressure policy, slots are never overwritten (`compare_exchange`
/// probes for an empty slot); off-RT callers reject new swaps before saturation,
/// and the audio thread never drops heap objects.
pub struct GcOverflowBuffer {
    slots: Box<[OverflowSlot]>,
    write_idx: AtomicU64,
    /// Monotonic count of undrained overflow slots overwritten (telemetry).
    overwritten_total: AtomicU64,
    /// Monotonic count of items discarded/rejected without entering a slot (telemetry).
    discarded_total: AtomicU64,
}

impl GcOverflowBuffer {
    #[cold]
    /// Creates a new overflow buffer with the specified capacity.
    pub fn new(capacity: usize) -> Self {
        assert!(
            capacity > 0,
            "GcOverflowBuffer: capacity must be greater than 0 to avoid division by zero panic."
        );
        let mut slots = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            slots.push(OverflowSlot::new());
        }
        Self {
            slots: slots.into_boxed_slice(),
            write_idx: AtomicU64::new(0),
            overwritten_total: AtomicU64::new(0),
            discarded_total: AtomicU64::new(0),
        }
    }

    /// Returns the total slot capacity of the overflow buffer.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Returns the number of slots currently occupied in the overflow buffer.
    #[inline]
    pub fn occupied(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| slot.state.load(Ordering::Acquire) != SLOT_EMPTY)
            .count()
    }

    /// Returns the number of currently free slots in the overflow buffer.
    #[inline]
    pub fn free_slots(&self) -> usize {
        self.slots.len().saturating_sub(self.occupied())
    }

    /// Returns `true` when every slot in the overflow buffer is occupied.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.slots
            .iter()
            .all(|slot| slot.state.load(Ordering::Acquire) != SLOT_EMPTY)
    }

    /// Returns the monotonic count of undrained slots overwritten in the overflow buffer.
    #[inline]
    pub fn overwritten_total(&self) -> u64 {
        self.overwritten_total.load(Ordering::Relaxed)
    }

    /// Returns the monotonic count of items discarded or rejected when full.
    #[inline]
    pub fn discarded_total(&self) -> u64 {
        self.discarded_total.load(Ordering::Relaxed)
    }

    /// Attempts to park `item` into an empty slot of the overflow buffer without
    /// overwriting any existing slot.
    ///
    /// Returns `Ok(())` on success, or `Err(item)` if every slot is currently
    /// occupied, preserving ownership so off-RT callers can retain or drop the
    /// item without leaking.
    pub fn try_push(&self, item: GcItem) -> Result<(), GcItem> {
        let len = self.slots.len();
        // Relaxed is safe: the cursor only distributes probe starting indices;
        // the happens-before edge comes from each slot's AcqRel compare_exchange.
        let start = (self.write_idx.fetch_add(1, Ordering::Relaxed) % len as u64) as usize;

        for offset in 0..len {
            let idx = (start + offset) % len;
            let slot = &self.slots[idx];
            if slot
                .state
                .compare_exchange(
                    SLOT_EMPTY,
                    SLOT_WRITING,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
            {
                continue;
            }
            // SAFETY: we won the EMPTY -> WRITING transition, so no other thread
            // can access this slot's payload until we publish SLOT_READY below.
            unsafe {
                (*slot.payload.get()).write(item);
            }
            slot.state.store(SLOT_READY, Ordering::Release);
            return Ok(());
        }

        self.discarded_total.fetch_add(1, Ordering::Relaxed);
        Err(item)
    }

    /// Attempts to park an item in the overflow buffer without RT allocations
    /// or heap drops.
    ///
    /// Scans for an empty slot using `compare_exchange` (`AcqRel`/`Acquire`) so
    /// existing parked items are never overwritten. If every slot is occupied
    /// (e.g. called directly on RT bypassing control-thread backpressure), the
    /// new item is intentionally leaked via `mem::forget` (`Zero-Heap-Drop`),
    /// `discarded_total` is incremented, and `true` is returned so `gc_cascade`
    /// raises `RT_STATUS_GC_OVERFLOW`.
    ///
    /// ## Concurrency note
    ///
    /// Both `push` and [`Self::try_push`] take `&self`, so the buffer can be
    /// shared with the off-RT drainer through an `Arc`/shared reference without
    /// an aliasing `&mut`. Soundness under concurrency comes from the `AcqRel`
    /// transitions on each slot's atomic `state`
    /// (`EMPTY -> WRITING -> READY -> DRAINING -> EMPTY`) over the
    /// `UnsafeCell<MaybeUninit<GcItem>>` payload: a slot payload is touched by
    /// at most one thread at a time (writer after winning `EMPTY -> WRITING`,
    /// reader after winning `READY -> DRAINING`), and the `Release`/`Acquire`
    /// pair on `state` publishes the write to the reader. `write_idx` uses
    /// `Relaxed` to distribute probe starting indices across pushes; the
    /// happens-before edge comes from each slot's `compare_exchange` paired with
    /// the `AcqRel` transition in [`Self::drain`].
    pub fn push(&self, item: GcItem) -> bool {
        match self.try_push(item) {
            Ok(()) => false,
            Err(rejected) => {
                // RT-safety: never call `drop(rejected)` on the audio thread.
                // Control-thread backpressure makes this path unreachable in
                // normal operation.
                std::mem::forget(rejected);
                true
            }
        }
    }

    /// Drains all accumulated items from the overflow buffer.
    /// Should be called periodically by the main thread (Cold Path).
    ///
    /// Returns ownership of the drained items so the caller can drop them.
    pub fn drain(&self, _rt_status: &super::RtStatusFlags) -> Vec<GcItem> {
        let mut items = Vec::with_capacity(self.slots.len());
        for slot in self.slots.iter() {
            if slot
                .state
                .compare_exchange(
                    SLOT_READY,
                    SLOT_DRAINING,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
            {
                continue;
            }
            // SAFETY: we won the READY -> DRAINING transition, so the producer
            // has finished writing the payload (its Release store pairs with our
            // Acquire) and no other thread can touch this slot. `assume_init_read`
            // moves the item out exactly once; the slot is freed for reuse below.
            let item = unsafe { (*slot.payload.get()).assume_init_read() };
            slot.state.store(SLOT_EMPTY, Ordering::Release);
            items.push(item);
        }
        items
    }
}

impl Drop for GcOverflowBuffer {
    fn drop(&mut self) {
        // Exclusive `&mut self`: no concurrent producer/consumer remains. A slot
        // left in READY holds a live `GcItem` that was never drained (e.g. abrupt
        // teardown after a saturated cascade); drop it here, on the owning
        // (non-RT) thread, so the heap allocation is released exactly once.
        for slot in self.slots.iter_mut() {
            // `&mut self` guarantees exclusivity, so no concurrent producer or
            // drainer can transition the state while teardown inspects it.
            if slot.state.load(Ordering::Relaxed) == SLOT_READY {
                // SAFETY: a READY slot was fully written by `try_push` and never
                // read, so it is initialized; the exclusive borrow prevents reuse.
                unsafe {
                    (*slot.payload.get()).assume_init_drop();
                }
                slot.state.store(SLOT_EMPTY, Ordering::Relaxed);
            }
        }
    }
}

impl Default for GcOverflowBuffer {
    fn default() -> Self {
        Self::new(64)
    }
}

/// Stores `value` into a slot the caller has proven empty, without emitting a
/// `drop_glue` call for the overwritten `None` on the RT thread.
#[inline(always)]
fn park_without_drop(slot: &mut Option<GcItem>, value: Option<GcItem>) {
    debug_assert!(slot.is_none(), "park_without_drop requires an empty slot");
    std::mem::forget(std::mem::replace(slot, value));
}

#[inline(always)]
fn flush_gc_parking_lot_inner(
    gc_producer: &mut rtrb::Producer<GcItem>,
    parking_lot: &mut [Option<GcItem>; 16],
) -> bool {
    for slot in parking_lot.iter_mut() {
        let Some(parked) = slot.take() else { continue };
        match gc_producer.push(parked) {
            Ok(()) => {}
            Err(rtrb::PushError::Full(returned)) => {
                park_without_drop(slot, Some(returned));
                return true;
            }
        }
    }
    false
}

/// Flushes parked GC items into the SPSC channel without dropping them.
///
/// The bounded scan covers at most 16 slots. The caller must set
/// `parking_lot_dirty` with `Release` whenever an item is parked. The latch is
/// conservative: `GcSink::retire` sets it before each cascade, and an
/// opportunistic cascade may empty the lot without clearing it, causing one
/// extra bounded sweep. This function clears the latch only after the lot has
/// been fully retried.
///
/// Returns `true` when the channel filled and at least one item remains parked.
#[inline(always)]
pub fn flush_gc_parking_lot(
    gc_producer: &mut rtrb::Producer<GcItem>,
    parking_lot: &mut [Option<GcItem>; 16],
    parking_lot_dirty: &AtomicBool,
) -> bool {
    if !parking_lot_dirty.load(Ordering::Acquire) {
        return false;
    }

    let any_remaining = flush_gc_parking_lot_inner(gc_producer, parking_lot);
    if !any_remaining {
        parking_lot_dirty.store(false, Ordering::Release);
    }
    any_remaining
}

/// RT-safe GC cascade: tries the SPSC channel, then a 16-slot parking lot,
/// then the overflow buffer as a last resort.
///
/// # Tier progression and status flags
///
/// - **Tier 1** (SPSC): no flag set — normal fast-path drain.
/// - **Tier 2** (parking lot): no flag set — auxiliary drain.
/// - **Tier 3** (overflow buffer): `RT_STATUS_GC_TIER3` is always set,
///   indicating the cascade reached the overflow buffer.
/// - `RT_STATUS_GC_OVERFLOW` is **only** set on an actual overwrite/leak
///   (i.e. the slot was already occupied), not on every Tier 3 entry.
///
/// Before parking a new item, the cascade opportunistically flushes any item
/// already parked in `parking_lot` back to the SPSC channel while there is
/// free capacity. This keeps the parking lot empty across successive audio
/// cycles so parked items reach the off-RT [`drain_gc_channels`] instead of
/// lingering in real-time state. On exhaustion, the item cascades into the
/// overflow buffer — it is **never** dropped on the audio thread.
///
/// `GcSink::retire` sets its optional dirty latch before calling this function.
/// Direct callers that later use [`flush_gc_parking_lot`] must likewise set
/// their latch with `Release` whenever a cascade can leave an item parked;
/// this function does not update an external latch.
///
/// # Parameters
/// - `item`: The `GcItem` to dispose of outside the RT thread.
/// - `gc_producer`: SPSC GC channel.
/// - `parking_lot`: 16-slot fallback array shared across all drainers.
/// - `gc_overflow`: Overflow ring buffer (shared `&`: its slot protocol is
///   safe against the concurrent off-RT drainer).
/// - `rt_status`: Status flags (sets `RT_STATUS_GC_TIER3` and
///   `RT_STATUS_GC_OVERFLOW` on actual overwrite).
#[inline(always)]
pub fn gc_cascade(
    mut item: Option<GcItem>,
    gc_producer: &mut rtrb::Producer<GcItem>,
    parking_lot: &mut [Option<GcItem>; 16],
    gc_overflow: &GcOverflowBuffer,
    rt_status: &super::RtStatusFlags,
) {
    // 0. Opportunistically flush items parked in a previous cycle back to the
    //    SPSC channel while it has free capacity, so the parking lot tends to
    //    empty every cycle and items reach the off-RT drain.
    let _ = flush_gc_parking_lot_inner(gc_producer, parking_lot);

    if let Some(i) = item.take() {
        if let Err(rtrb::PushError::Full(returned)) = gc_producer.push(i) {
            item = Some(returned);
        } else {
            return;
        }
    }

    if let Some(i) = item.take() {
        let mut i_opt = Some(i);
        for slot in parking_lot.iter_mut() {
            if slot.is_none() {
                park_without_drop(slot, i_opt.take());
                return;
            }
        }
        item = i_opt;
    }

    if let Some(i) = item.take() {
        rt_status.set_flag(super::RT_STATUS_GC_TIER3);
        if gc_overflow.push(i) {
            rt_status.set_flag(super::RT_STATUS_GC_OVERFLOW);
        }
    }
}

/// Drains the RT parking lot, dropping every parked item on the calling
/// (non-real-time) thread.
///
/// The parking lot is a 16-slot fixed-size contingency array owned by the
/// real-time producer. It is drained off-RT only after the producer has
/// stopped, so no heap object is ever dropped on the audio thread.
///
/// Returns the number of items dropped.
pub fn drain_parking_lot(parking_lot: &mut [Option<GcItem>; 16]) -> usize {
    let mut count = 0;
    for slot in parking_lot.iter_mut() {
        if let Some(item) = slot.take() {
            drop(item);
            count += 1;
        }
    }
    count
}

/// Aggressively drains the Garbage Collection channels to free memory.
///
/// This function executes `drop()` on obsolete objects (models, resamplers)
/// outside the RT thread. During live processing, periodic housekeeping must
/// pass a separate empty parking lot; never pass the RT-owned lot concurrently
/// with its producer. The RT parking lot may be passed only after all producers
/// have stopped and ownership has been transferred to the control thread.
///
/// It drains, in order: the SPSC channel, the overflow buffer, and the supplied
/// parking lot.
///
/// Returns the total number of GC items dropped during this call.
pub fn drain_gc_channels(
    gc_consumer: &mut Consumer<GcItem>,
    gc_overflow: &GcOverflowBuffer,
    parking_lot: &mut [Option<GcItem>; 16],
    rt_status: &super::RtStatusFlags,
) -> usize {
    let mut count = 0;
    // 1. Drain the main SPSC channel (Drop-Delegation)
    while let Ok(item) = gc_consumer.pop() {
        drop(item);
        count += 1;
    }

    // 2. Drain the overflow buffer (overwrite ring buffer)
    for item in gc_overflow.drain(rt_status) {
        drop(item);
        count += 1;
    }

    // 3. Drain the RT parking lot (16 slots of last-resort contingency)
    count += drain_parking_lot(parking_lot);
    count
}

/// Checks on the control thread whether `gc_overflow` has headroom for at least
/// `required_gc_slots` retired items before enqueueing a structural swap.
///
/// Returns `Err(NamErrorCode::GcOverflow)` (`E3101`) when saturated so the
/// caller rejects or retains the swap off-RT without dropping or leaking on RT.
pub fn check_gc_backpressure(
    gc_overflow: &GcOverflowBuffer,
    required_gc_slots: usize,
) -> Result<(), crate::common::diagnostics::NamErrorCode> {
    if required_gc_slots == 0 || gc_overflow.free_slots() >= required_gc_slots {
        Ok(())
    } else {
        Err(crate::common::diagnostics::NamErrorCode::GcOverflow)
    }
}

/// Pushes `payload` onto a control-to-RT SPSC `producer` with GC backpressure.
///
/// When `gc_overflow` lacks `required_gc_slots + pending_gc_slots` free slots,
/// the swap is rejected on the control thread with
/// [`NamErrorCode::GcOverflow`](crate::common::diagnostics::NamErrorCode::GcOverflow)
/// (`E3101`) and `payload` is returned intact to the caller (zero leak, zero RT
/// drop). If the forward SPSC ring itself is full, returns
/// [`NamErrorCode::ParamChannelFull`](crate::common::diagnostics::NamErrorCode::ParamChannelFull)
/// (`E3100`) together with `payload`.
pub fn try_push_with_gc_backpressure<T>(
    producer: &mut rtrb::Producer<T>,
    payload: T,
    gc_overflow: &GcOverflowBuffer,
    required_gc_slots: usize,
    pending_gc_slots: usize,
) -> Result<(), (crate::common::diagnostics::NamErrorCode, T)> {
    let needed = required_gc_slots.saturating_add(pending_gc_slots);
    if needed > 0 && gc_overflow.free_slots() < needed {
        return Err((
            crate::common::diagnostics::NamErrorCode::GcOverflow,
            payload,
        ));
    }
    producer.push(payload).map_err(|err| {
        let rtrb::PushError::Full(rejected) = err;
        (
            crate::common::diagnostics::NamErrorCode::ParamChannelFull,
            rejected,
        )
    })
}

// Off-RT diagnostic summary using `Ordering::Relaxed` loads only.
// Do not format from the real-time audio callback.
impl std::fmt::Debug for GcOverflowBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GcOverflowBuffer")
            .field("capacity", &self.slots.len())
            .field("write_idx", &self.write_idx.load(Ordering::Relaxed))
            .field(
                "overwritten_total",
                &self.overwritten_total.load(Ordering::Relaxed),
            )
            .field(
                "discarded_total",
                &self.discarded_total.load(Ordering::Relaxed),
            )
            .finish()
    }
}
