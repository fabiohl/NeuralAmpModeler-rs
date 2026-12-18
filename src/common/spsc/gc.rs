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
use core::sync::atomic::{AtomicBool, Ordering};
use rtrb::Consumer;

/// Unified declaration of GcItem variants and their dispatch methods.
///
/// Each entry maps a variant name to its inner type and a unique `type_id`.
/// The macro generates the `GcItem` enum plus the three dispatch methods
/// (`type_id`, `from_raw_parts`, `into_packed`) from this single source
/// of truth.  To add a new GC item type, only this invocation needs updating —
/// no more duplicated match blocks.
macro_rules! define_gc_item {
    (
        $(
            $(#[$attr:meta])*
            $variant:ident($inner:ty) = $id:literal
        ),+ $(,)?
    ) => {
        /// Represents an item that should be safely disposed outside the audio thread.
        /// Dropping these items may involve heavy memory deallocations.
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
            /// Returns the raw user-space address of the boxed allocation without
            /// transferring ownership.
            fn raw_addr(&self) -> u64 {
                match self {
                    $(
                        $(#[$attr])*
                        GcItem::$variant(b) => (&raw const **b as usize) as u64,
                    )*
                }
            }

            /// Returns the type ID for the overflow buffer.
            fn type_id(&self) -> u8 {
                match self {
                    $(
                        $(#[$attr])*
                        GcItem::$variant(_) => $id,
                    )*
                }
            }

            /// Reconstructs a `GcItem` from an exposed-provenance address and a type ID.
            ///
            /// Returns `None` if the type ID is unknown. In that case, the caller
            /// must intentionally leak the allocation to avoid UB from `Box::from_raw`
            /// with a mismatched type.
            ///
            /// # Safety
            /// `addr` must be the address of a pointer produced by `Box::into_raw`
            /// whose provenance was exposed via `expose_provenance`, and `type_id`
            /// must identify that allocation's type.
            ///
            /// ## Dispatch protocol
            ///
            /// Each variant is assigned a fixed `type_id`.
            /// The ID is validated before `Box::from_raw` — an unknown ID results in
            /// `None`, and the caller must leak the allocation. This ensures that
            /// even if the packed u64 is corrupted in the overflow buffer, the RT
            /// thread never calls `Box::from_raw` with a mismatched layout.
            unsafe fn from_raw_parts(addr: usize, type_id: u8) -> Option<Self> {
                match type_id {
                    $(
                        $(#[$attr])*
                        // SAFETY: `addr` was produced by `Box::into_raw` of a live
                        // `Box<$inner>` and its provenance exposed; the caller
                        // validated `type_id`, so this arm's `$inner` matches the
                        // original allocation. Provenance recovery goes through the
                        // stable `with_exposed_provenance_mut` API rather than an
                        // integer-to-pointer `as` cast, so Miri can track it.
                        $id => Some(GcItem::$variant(unsafe {
                            Box::from_raw(std::ptr::with_exposed_provenance_mut::<$inner>(addr))
                        })),
                    )*
                    _ => None,
                }
            }

            /// Converts this GcItem into a packed 64-bit representation for the
            /// overflow buffer.
            ///
            /// Returns `None` when the pointer **cannot** be represented — i.e. a
            /// heap address of 56 bits or more. In that case the raw allocation
            /// is **intentionally leaked** (never re-boxed via `Box::from_raw`
            /// and never freed): the RT thread must not perform a heap drop
            /// (Zero-Heap-Drop), and a truncated pack would corrupt the
            /// `type_id` and later dispatch `Box::from_raw` with a mismatched
            /// type — UB. See the [`GcItem`] docs and `GcOverflowBuffer::new`
            /// for the setup-time probe that makes this path unreachable on
            /// conforming systems (H-01 deterministic fail-fast, off-RT).
            ///
            /// Layout (little-endian):
            ///   Bits 0-55:  user-space pointer (≤ 56 bits)
            ///   Bits 56-63: type ID
            ///
            /// ## Platform dependency
            ///
            /// This packing scheme relies on **x86-64 canonical addressing**: under
            /// **4-level paging** (LA48, 48-bit) or **5-level paging** (LA57, 57-bit),
            /// the Linux kernel maps the user-space virtual address range so that the
            /// top byte (bits 56–63) of any `malloc`/`Box` pointer on the heap is
            /// guaranteed to be zero.  Consequently, all live heap pointers fit
            /// within 56 bits, and repurposing bits 56–63 for the type ID is safe.
            ///
            /// Should a future x86-64 extension widen the canonical address range
            /// beyond 57 bits or a non-Linux kernel violate this convention, this
            /// method returns `None` instead of panicking on the audio thread —
            /// the raw allocation is leaked (RT-safe, no heap drop, no unwinding)
            /// and `GcOverflowBuffer::new` fails deterministically at setup (H-01).
            /// A silent truncation would corrupt the `type_id` and later dispatch
            /// `Box::from_raw` with a mismatched type — UB — so it must never happen.
            pub(crate) fn into_packed(self) -> Option<u64> {
                let type_id = self.type_id();
                // Expose provenance explicitly (stable) before packing the address
                // into a plain integer, so the round trip in `from_packed` recovers
                // a pointer with the same provenance instead of a wildcard.
                let addr = match self {
                    $(
                        $(#[$attr])*
                        GcItem::$variant(b) => Box::into_raw(b).expose_provenance() as u64,
                    )*
                };

                // H-01: fail-fast without unwinding on the RT thread. Previously an
                // `assert!` (release check replacing a `debug_assert!`); the `assert!`
                // could panic across the host callback. A 57-bit+ address is unreachable
                // after `GcOverflowBuffer::new`'s setup probe on conforming systems, so
                // the defensive action is: leak the raw pointer (no `Box::from_raw`, no
                // heap drop on RT) and signal via `None` instead of aborting the thread.
                if addr >= (1u64 << 56) {
                    // Intentional leak: the raw pointer is dropped without
                    // `Box::from_raw`, so the allocation is never freed on the RT thread
                    // (Zero-Heap-Drop preserved). Deterministic fail-fast is owned by
                    // the `GcOverflowBuffer::new` probe.
                    return None;
                }

                Some(((type_id as u64) << 56) | (addr & 0x00FF_FFFF_FFFF_FFFF))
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

impl GcItem {
    /// Reconstructs a GcItem from a packed 64-bit value.
    ///
    /// The complement of [`into_packed`](Self::into_packed): unmarshals the
    /// raw pointer (bits 0–55) and type ID (bits 56–63) and dispatches via
    /// [`from_raw_parts`](Self::from_raw_parts).
    ///
    /// Returns `None` if the packed value is zero (empty slot), the type
    /// ID is zero, or the type ID is unknown. On unknown/zero type ID, the
    /// caller must leak the pointer to avoid UB.
    ///
    /// ## Platform dependency
    ///
    /// See [`into_packed`](Self::into_packed) — the same 56-bit canonical
    /// address assumption applies here, as the address is extracted via
    /// `packed & 0x00FF_FFFF_FFFF_FFFF` and its provenance is recovered with
    /// the stable `with_exposed_provenance_mut` API.  If that assumption does
    /// not hold, `into_packed` returns `None` (leaking the raw allocation in
    /// place on the RT thread — never freed, no heap drop) instead of ever
    /// producing a truncated pointer that could reach this function; the
    /// deterministic fail-fast owner is the setup probe in `GcOverflowBuffer::new`.
    ///
    /// # Safety
    /// The address embedded in `packed` must be valid for the type encoded
    /// in bits 56–63.  A corrupted type ID leads to a `None` return and a
    /// controlled leak by the caller.
    unsafe fn from_packed(packed: u64) -> Option<Self> {
        if packed == 0 {
            return None;
        }
        let type_id = ((packed >> 56) & 0xFF) as u8;
        if type_id == 0 {
            return None;
        }
        let addr = (packed & 0x00FF_FFFF_FFFF_FFFF) as usize;
        // SAFETY: `addr` and `type_id` were recovered from a value produced by
        // `GcItem::into_packed`, which packs the exact `Box::into_raw` address
        // after exposing its provenance (checked to fit in 56 bits; otherwise it
        // returns `None` and leaks the raw allocation instead of truncating) with
        // the type_id of that same box; `from_raw_parts` recovers the provenance
        // and re-boxes only known type_ids, leaking unknown ones.
        unsafe { Self::from_raw_parts(addr, type_id) }
    }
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

/// Circular "final parking" buffer for GC items.
///
/// Each slot is a single `AtomicU64` packing type_id (bits 56-63) and
/// pointer (bits 0-55) into one atomic word, eliminating the torn-read
/// window that existed when type and pointer were swapped independently.
///
/// Used when the main SPSC channel and the thread's parking lot are both full.
/// Under the backpressure policy, slots are never overwritten (`compare_exchange`
/// probes for an empty slot); off-RT callers reject new swaps before saturation,
/// and the audio thread never drops heap objects.
pub struct GcOverflowBuffer {
    pub(crate) slots: Box<[AtomicU64]>,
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
        // H-01: initialization probe — verify the 56-bit pointer packing scheme
        // is safe on this system before any real GC item is packed. On x86-64
        // with 4-level (LA48) or 5-level (LA57) paging this always passes; a
        // widened canonical address range fails deterministically here (off-RT,
        // at setup) instead of silently colliding with the type_id at runtime.
        let probe_addr = {
            let probe = Box::new(0u8);
            let raw = Box::into_raw(probe);
            let addr = raw.expose_provenance() as u64;
            // SAFETY: re-box the very raw pointer returned by `Box::into_raw` of
            // the probe (same type, same allocation, no aliasing) to restore its
            // ownership for a normal drop. No integer round trip is involved, so
            // this only observes the address; nothing is leaked or freed.
            unsafe {
                drop(Box::from_raw(raw));
            }
            addr
        };
        assert!(
            probe_addr < (1u64 << 56),
            "GC 56-bit packing scheme is unsafe on this system: heap probe pointer \
             0x{probe_addr:016X} exceeds 56 bits (requires LA48/LA57 canonical addressing)"
        );
        let mut slots = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            slots.push(AtomicU64::new(0));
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
            .filter(|slot| slot.load(Ordering::Acquire) != 0)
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
            .all(|slot| slot.load(Ordering::Acquire) != 0)
    }

    /// Returns the monotonic count of undrained slots overwritten in the overflow buffer.
    #[inline]
    pub fn overwritten_total(&self) -> u64 {
        self.overwritten_total.load(Ordering::Relaxed)
    }

    /// Returns the monotonic count of items discarded or rejected when full/unpackable.
    #[inline]
    pub fn discarded_total(&self) -> u64 {
        self.discarded_total.load(Ordering::Relaxed)
    }

    /// Attempts to park `item` into an empty slot of the overflow buffer without
    /// overwriting any existing slot.
    ///
    /// Returns `Ok(())` on success, or `Err(item)` if every slot is currently
    /// occupied (or if the heap address exceeds 56 bits), preserving ownership
    /// so off-RT callers can retain or drop the item without leaking.
    pub fn try_push(&self, item: GcItem) -> Result<(), GcItem> {
        if item.raw_addr() >= (1u64 << 56) {
            self.discarded_total.fetch_add(1, Ordering::Relaxed);
            return Err(item);
        }

        let Some(packed) = item.into_packed() else {
            // Unreachable after the `raw_addr` check above, kept fail-closed.
            self.discarded_total.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        };

        let len = self.slots.len();
        let start = (self.write_idx.fetch_add(1, Ordering::Relaxed) % len as u64) as usize; // Relaxed safe: cursor only distributes probe starts; happens-before via slot compare_exchange(AcqRel)

        for offset in 0..len {
            let idx = (start + offset) % len;
            if self.slots[idx]
                .compare_exchange(0, packed, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok(());
            }
        }

        self.discarded_total.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `packed` was produced by `GcItem::into_packed` just above and
        // was never stored into any slot; `from_packed` recovers the exact `Box`
        // with its exposed provenance.
        if let Some(rebuilt) = unsafe { GcItem::from_packed(packed) } {
            Err(rebuilt)
        } else {
            Ok(())
        }
    }

    /// Attempts to park an item in the overflow buffer without RT allocations
    /// or heap drops.
    ///
    /// Scans for an empty slot using `compare_exchange` (`AcqRel`/`Acquire`) so
    /// existing parked pointers are never overwritten. If every slot is occupied
    /// (e.g. called directly on RT bypassing control-thread backpressure), the
    /// new item is intentionally leaked via `mem::forget` (`Zero-Heap-Drop`),
    /// `discarded_total` is incremented, and `true` is returned so `gc_cascade`
    /// raises `RT_STATUS_GC_OVERFLOW`.
    ///
    /// ## Concurrency note
    ///
    /// `write_idx` uses `Relaxed` to distribute probe starting indices across
    /// pushes; the `AcqRel` `compare_exchange` on each slot paired with the
    /// `AcqRel` `swap(0)` in [`Self::drain`] establishes the happens-before edge.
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
    /// On corrupted slots (unknown type_id), the pointer is intentionally leaked
    /// and `RT_STATUS_GC_CORRUPTED` is set via the `rt_status` parameter.
    /// Returns ownership of the drained items so the caller can drop them.
    pub fn drain(&self, rt_status: &super::RtStatusFlags) -> Vec<GcItem> {
        let mut items = Vec::with_capacity(self.slots.len());
        for i in 0..self.slots.len() {
            let packed = self.slots[i].swap(0, Ordering::AcqRel);
            if packed == 0 {
                continue;
            }
            // SAFETY: each non-zero slot value was written by `push` via
            // `GcItem::into_packed` (a `Box::into_raw` pointer packed with its
            // matching type_id); `swap(0, AcqRel)` hands the slot over exactly
            // once, and `from_packed` re-boxes only known type_ids.
            unsafe {
                match GcItem::from_packed(packed) {
                    Some(item) => items.push(item),
                    None => {
                        rt_status.set_flag(super::RT_STATUS_GC_CORRUPTED);
                    }
                }
            }
        }
        items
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
/// - `gc_overflow`: Overflow ring buffer.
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
