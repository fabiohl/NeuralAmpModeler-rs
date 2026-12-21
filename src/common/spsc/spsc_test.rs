// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::*;
use std::sync::atomic::Ordering;

/// Tests whether the RingBuffer can pass data between two "processing lines" (threads)
/// concurrently without losing information or locking up.
#[test]
fn test_spsc_concurrency() {
    // Creates a buffer with 64 empty slots.
    // 'prod' (producer) sends data, 'cons' (consumer) receives.
    let (mut prod, mut cons) = RingBuffer::<i32>::new(64);

    // Creates a new processing line that will "produce" numbers from 0 to 999.
    let handle = std::thread::spawn(move || {
        let mut count = 0;
        while count < 1000 {
            // Attempt to push the number into the buffer. If full, retry later.
            if prod.push(count).is_ok() {
                count += 1;
            }
            std::thread::yield_now(); // A small pause to avoid overwhelming the processor.
        }
    });

    // This part (the main line) will "consume" the numbers sent.
    let mut count = 0;
    while count < 1000 {
        // Attempt to pop a number from the buffer.
        if let Ok(val) = cons.pop() {
            // Verify that the received number is exactly what we expected.
            assert_eq!(val, count);
            count += 1;
        }
        std::thread::yield_now();
    }
    // Wait for the other processing line to finish before ending the test.
    handle.join().unwrap();
}

/// Tests buffer limits: what happens when it is completely empty or completely full.
#[test]
fn test_spsc_full_empty() {
    // Creates a small buffer with only 4 slots.
    let (mut prod, mut cons) = RingBuffer::<i32>::new(4);

    // Attempt to pop from an empty buffer. Should return an error indicating nothing is there.
    assert!(cons.pop().is_err());

    // Fill the 4 available slots.
    assert!(prod.push(1).is_ok());
    assert!(prod.push(2).is_ok());
    assert!(prod.push(3).is_ok());
    assert!(prod.push(4).is_ok());

    // Attempt to push the 5th item into a 4-slot buffer. Should return a "full" error.
    assert!(prod.push(5).is_err());

    // Pop the first item (the number 1).
    assert_eq!(cons.pop(), Ok(1));

    // Now that a slot opened, the number 5 should push successfully.
    assert!(prod.push(5).is_ok());

    // Attempt to push the 6th item. Since the buffer is full again (contains 2, 3, 4, 5), it should fail.
    assert!(prod.push(6).is_err());
}

#[test]
fn test_gc_overflow_overwrite() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicU32;

    let rt_status = RtStatusFlags::new();
    let overflow = GcOverflowBuffer::new(64);
    let counter = Arc::new(AtomicU32::new(0));

    // 1. Fill the 64-slot buffer
    for _ in 0..64 {
        let item = GcItem::Test(Box::new(counter.clone()));
        assert!(!overflow.push(item));
    }

    // 2. Attempt to insert the 65th item (should overwrite the 1st)
    let item_65 = GcItem::Test(Box::new(counter.clone()));
    assert!(overflow.push(item_65));

    // 3. Validate that drain returns 64 items
    let drained = overflow.drain(&rt_status);
    assert_eq!(drained.len(), 64);
    drop(drained);
    assert_eq!(Arc::strong_count(&counter), 2);
}

#[test]
fn test_gc_stress_no_leak() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicU32;

    let (mut gc_prod, mut gc_cons) = RingBuffer::<GcItem>::new(32);
    let rt_status = RtStatusFlags::new();
    let overflow = GcOverflowBuffer::new(32);
    let counter = Arc::new(AtomicU32::new(0));
    let mut parking_lot: [Option<GcItem>; 16] = Default::default();

    // Stress: 1000 "resource" swaps
    let mut dropped = 0;
    for _ in 0..1000 {
        let item = GcItem::Test(Box::new(counter.clone()));
        if let Err(rtrb::PushError::Full(returned_item)) = gc_prod.push(item) {
            overflow.push(returned_item);
        }

        dropped += super::drain_gc_channels(&mut gc_cons, &overflow, &mut parking_lot, &rt_status);
    }

    drop(gc_cons);
    dropped += overflow.drain(&rt_status).len();
    assert_eq!(dropped, 1000);
    assert_eq!(Arc::strong_count(&counter), 1);
}

/// Simulates a corrupted slot (packed value with unknown type_id + valid pointer)
/// and verifies that drain leaks the pointer and sets the GC_CORRUPTED flag.
#[test]
fn test_gc_corrupted_slot_unknown_type() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicU32;

    let rt_status = RtStatusFlags::new();
    let overflow = GcOverflowBuffer::new(4);
    let counter = Arc::new(AtomicU32::new(0));

    // Create a valid packed value to extract a real pointer address from
    let valid_item = GcItem::Test(Box::new(counter.clone()));
    let valid_packed = valid_item
        .into_packed()
        .expect("56-bit packing must succeed on x86-64 (GcOverflowBuffer::new probe passed)");
    let ptr_bits = valid_packed & 0x00FF_FFFF_FFFF_FFFF;

    // Push 3 valid items (slots 0, 1, 2 — write_idx reaches 2)
    overflow.push(GcItem::Test(Box::new(counter.clone())));
    overflow.push(GcItem::Test(Box::new(counter.clone())));
    overflow.push(GcItem::Test(Box::new(counter.clone())));

    // Manually inject a corrupted slot at position 3 (beyond write_idx):
    // unknown type_id (99) with a valid pointer address.
    overflow.slots[3].store((99u64 << 56) | ptr_bits, Ordering::Release);

    assert!(!rt_status.check_flag(RT_STATUS_GC_CORRUPTED));

    let drained = overflow.drain(&rt_status);

    // 3 valid items; slot 3 should be leaked with corruption flag set
    assert_eq!(drained.len(), 3);
    drop(drained);

    // The corrupted flag should be set
    assert!(rt_status.check_flag(RT_STATUS_GC_CORRUPTED));

    // Verify all slots are now empty
    let drained_again = overflow.drain(&rt_status);
    assert_eq!(drained_again.len(), 0);
    drop(drained_again);
}

/// Simulates a slot with type_id=0 and non-null pointer (inconsistent).
#[test]
fn test_gc_corrupted_slot_null_type_non_null_ptr() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicU32;

    let rt_status = RtStatusFlags::new();
    let overflow = GcOverflowBuffer::new(4);
    let counter = Arc::new(AtomicU32::new(0));

    // Create a valid packed value to extract a real pointer address from
    let valid_item = GcItem::Test(Box::new(counter.clone()));
    let packed = valid_item
        .into_packed()
        .expect("56-bit packing must succeed on x86-64 (GcOverflowBuffer::new probe passed)");
    let ptr_bits = packed & 0x00FF_FFFF_FFFF_FFFF;

    // Push 2 valid items (slots 0, 1)
    overflow.push(GcItem::Test(Box::new(counter.clone())));
    overflow.push(GcItem::Test(Box::new(counter.clone())));

    // Manually inject inconsistent slot at position 2: type_id=0 with valid pointer
    overflow.slots[2].store(ptr_bits, Ordering::Release);

    assert!(!rt_status.check_flag(RT_STATUS_GC_CORRUPTED));

    let drained = overflow.drain(&rt_status);

    // Only 2 valid items; slot 2 is leaked with corruption flag
    assert_eq!(drained.len(), 2);
    drop(drained);

    assert!(rt_status.check_flag(RT_STATUS_GC_CORRUPTED));

    let drained_again = overflow.drain(&rt_status);
    assert_eq!(drained_again.len(), 0);
    drop(drained_again);
}

#[test]
fn test_t7_1_saturation_accounting_and_no_double_free() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    let (mut gc_prod, mut gc_cons) = RingBuffer::<GcItem>::new(4);
    let rt_status = RtStatusFlags::new();
    let overflow = GcOverflowBuffer::new(8);
    let mut parking_lot: [Option<GcItem>; 16] = Default::default();
    let drops = Arc::new(AtomicUsize::new(0));

    // Total capacity across SPSC (4) + parking lot (16) + overflow (8) = 28.
    // Push 35 items with consumer suspended -> 7 overwrites in overflow.
    let allocations = 35usize;
    for _ in 0..allocations {
        gc_cascade(
            Some(GcItem::TestDrop(Box::new(TestDropGuard::new(Arc::clone(
                &drops,
            ))))),
            &mut gc_prod,
            &mut parking_lot,
            &overflow,
            &rt_status,
        );
    }

    let overwritten = overflow.overwritten_total() as usize;
    let discarded = overflow.discarded_total() as usize;
    assert_eq!(overwritten, 0);
    assert_eq!(discarded, 7);
    // Consumer is suspended: zero drops on RT producer path.
    assert_eq!(drops.load(Ordering::Relaxed), 0);

    let pending_before_drain = 4 + 16 + 8;
    assert_eq!(
        allocations,
        drops.load(Ordering::Relaxed) + pending_before_drain + overwritten + discarded
    );

    // Resume consumer and drain everything off-RT.
    let drained = drain_gc_channels(&mut gc_cons, &overflow, &mut parking_lot, &rt_status);
    assert_eq!(drained, 28);
    assert_eq!(
        allocations,
        drops.load(Ordering::Relaxed) + overwritten + discarded
    );
}

#[test]
fn test_t7_2_gc_overflow_try_push_never_overwrites_or_leaks() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    let rt_status = RtStatusFlags::new();
    let overflow = GcOverflowBuffer::new(4);
    let drops = Arc::new(AtomicUsize::new(0));

    for _ in 0..4 {
        overflow
            .try_push(GcItem::TestDrop(Box::new(TestDropGuard::new(Arc::clone(
                &drops,
            )))))
            .expect("slot within capacity must succeed");
    }
    assert!(overflow.is_full());
    assert_eq!(overflow.free_slots(), 0);
    assert_eq!(overflow.occupied(), 4);

    // 5th item must be rejected without overwriting any existing slot.
    let rejected = overflow
        .try_push(GcItem::TestDrop(Box::new(TestDropGuard::new(Arc::clone(
            &drops,
        )))))
        .expect_err("full buffer must reject N+1th item");
    assert_eq!(overflow.overwritten_total(), 0);
    assert_eq!(overflow.discarded_total(), 1);
    assert_eq!(drops.load(Ordering::Relaxed), 0);

    // Caller owns the rejected item and drops it off-RT.
    drop(rejected);
    assert_eq!(drops.load(Ordering::Relaxed), 1);

    // All 4 original items remain intact and are recovered on drain.
    let drained = overflow.drain(&rt_status);
    assert_eq!(drained.len(), 4);
    drop(drained);
    assert_eq!(drops.load(Ordering::Relaxed), 5);
    assert_eq!(overflow.free_slots(), 4);
    assert!(!overflow.is_full());
}

#[test]
fn test_t7_2_control_backpressure_rejects_n_plus_1_swap_and_recovers() {
    use crate::common::diagnostics::NamErrorCode;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    const FORWARD_CAP: usize = 32;
    let (mut swap_tx, mut swap_rx) = RingBuffer::<Box<TestDropGuard>>::new(FORWARD_CAP);
    let (mut gc_prod, mut gc_cons) = RingBuffer::<GcItem>::new(4);
    let overflow = GcOverflowBuffer::new(8);
    let rt_status = RtStatusFlags::new();
    let mut parking_lot: [Option<GcItem>; 16] = Default::default();
    let drops = Arc::new(AtomicUsize::new(0));

    // Active object currently held on the RT thread.
    let mut rt_active = Box::new(TestDropGuard::new(Arc::clone(&drops)));
    let mut total_allocated = 1usize;

    // Total GC cascade capacity = 4 (SPSC) + 16 (parking lot) + 8 (overflow) = 28.
    // Run 28 swaps while GC consumer is suspended; RT processes each swap and retires old object.
    for _ in 0..28 {
        let pending_in_ring = FORWARD_CAP - swap_tx.slots();
        let next_obj = Box::new(TestDropGuard::new(Arc::clone(&drops)));
        total_allocated += 1;

        try_push_with_gc_backpressure(&mut swap_tx, next_obj, &overflow, 1, pending_in_ring)
            .expect("swap within GC capacity must succeed");

        if let Ok(incoming) = swap_rx.pop() {
            let old = std::mem::replace(&mut rt_active, incoming);
            gc_cascade(
                Some(GcItem::TestDrop(old)),
                &mut gc_prod,
                &mut parking_lot,
                &overflow,
                &rt_status,
            );
        }
    }

    assert_eq!(overflow.free_slots(), 0);
    assert_eq!(overflow.overwritten_total(), 0);
    assert_eq!(overflow.discarded_total(), 0);
    assert!(!rt_status.check_flag(RT_STATUS_GC_OVERFLOW));
    assert_eq!(drops.load(Ordering::Relaxed), 0);

    // N+1th swap: discard queue is full -> control thread rejects with typed error (E3101)
    // and retains payload without leaking or touching RT.
    let pending_in_ring = FORWARD_CAP - swap_tx.slots();
    let swap_29 = Box::new(TestDropGuard::new(Arc::clone(&drops)));
    total_allocated += 1;
    let (err_code, retained_29) =
        try_push_with_gc_backpressure(&mut swap_tx, swap_29, &overflow, 1, pending_in_ring)
            .expect_err("N+1th swap must be rejected with GcOverflow");
    assert_eq!(err_code, NamErrorCode::GcOverflow);
    assert_eq!(overflow.overwritten_total(), 0);
    assert_eq!(overflow.discarded_total(), 0);
    assert_eq!(drops.load(Ordering::Relaxed), 0);

    // Resume consumer and drain all 28 retired objects.
    let drained = drain_gc_channels(&mut gc_cons, &overflow, &mut parking_lot, &rt_status);
    assert_eq!(drained, 28);
    assert_eq!(drops.load(Ordering::Relaxed), 28);
    assert_eq!(overflow.free_slots(), 8);

    // Retry the retained 29th swap: succeeds now that GC has headroom.
    let pending_in_ring = FORWARD_CAP - swap_tx.slots();
    try_push_with_gc_backpressure(&mut swap_tx, retained_29, &overflow, 1, pending_in_ring)
        .expect("retained N+1th swap must succeed after GC drain");

    if let Ok(incoming) = swap_rx.pop() {
        let old = std::mem::replace(&mut rt_active, incoming);
        gc_cascade(
            Some(GcItem::TestDrop(old)),
            &mut gc_prod,
            &mut parking_lot,
            &overflow,
            &rt_status,
        );
    }

    // Final drain + teardown of active RT object: 100% of allocations destroyed once, zero leaks.
    let final_drained = drain_gc_channels(&mut gc_cons, &overflow, &mut parking_lot, &rt_status);
    assert_eq!(final_drained, 1);
    drop(rt_active);
    assert_eq!(drops.load(Ordering::Relaxed), total_allocated);
}

/// Concurrent push/drain stress test with real threads.
/// Exercises the race window between push overwrites and drain reads.
#[test]
fn test_gc_concurrent_push_drain() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    let rt_status = RtStatusFlags::new();
    let overflow = Arc::new(GcOverflowBuffer::new(32));

    let overflow_prod = Arc::clone(&overflow);
    let done = Arc::new(AtomicBool::new(false));
    let done_prod = Arc::clone(&done);

    // Producer thread: rapid pushes into the overflow buffer
    let producer = std::thread::spawn(move || {
        let counter = Arc::new(std::sync::atomic::AtomicU32::new(0));
        while !done_prod.load(Ordering::Relaxed) {
            let item = GcItem::Test(Box::new(counter.clone()));
            overflow_prod.push(item);
        }
    });

    // Consumer thread: drain repeatedly
    let overflow_cons = Arc::clone(&overflow);
    let done_cons = Arc::clone(&done);
    let consumer = std::thread::spawn(move || {
        let local_rt_status = RtStatusFlags::new();
        for _ in 0..2000 {
            let drained = overflow_cons.drain(&local_rt_status);
            drop(drained);
            std::thread::yield_now();
        }
        done_cons.store(true, Ordering::Relaxed);
    });

    producer.join().unwrap();
    consumer.join().unwrap();

    // Final drain — all items should be valid GcItem or empty
    let final_drained = overflow.drain(&rt_status);
    for item in final_drained {
        match item {
            GcItem::Test(_) => {} // expected
            _ => panic!("Unexpected GcItem variant in concurrent test"),
        }
    }
}

#[test]
fn test_drain_gc_empty_is_noop() {
    let (_, mut consumer) = RingBuffer::<GcItem>::new(16);
    let overflow = GcOverflowBuffer::new(16);
    let rt_status = RtStatusFlags::new();
    let mut parking_lot: [Option<GcItem>; 16] = Default::default();
    let drained = drain_gc_channels(&mut consumer, &overflow, &mut parking_lot, &rt_status);
    assert_eq!(drained, 0);
}

/// R-04: the canonical off-RT drain must also empty the RT parking lot.
///
/// Fills the SPSC (capacity 1) and parks 15 additional items in the parking
/// lot via `gc_cascade`, then verifies a single `drain_gc_channels` releases
/// all 16 items off-RT — no live `Arc` remains and no drop happened on the
/// producer side.
#[test]
fn test_gc_parking_lot_drain_off_rt() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicU32;

    let (mut gc_prod, mut gc_cons) = RingBuffer::<GcItem>::new(1);
    let rt_status = RtStatusFlags::new();
    let overflow = GcOverflowBuffer::new(16);
    let counter = Arc::new(AtomicU32::new(0));
    let mut parking_lot: [Option<GcItem>; 16] = Default::default();

    // 16 items: 1 lands in the SPSC (capacity 1), the remaining 15 park.
    for _ in 0..16 {
        gc_cascade(
            Some(GcItem::Test(Box::new(counter.clone()))),
            &mut gc_prod,
            &mut parking_lot,
            &overflow,
            &rt_status,
        );
    }

    // None of the items were dropped on the producer (RT) side: all 16 clones
    // are still alive before the drain.
    assert_eq!(Arc::strong_count(&counter), 17);

    let drained = drain_gc_channels(&mut gc_cons, &overflow, &mut parking_lot, &rt_status);
    assert_eq!(drained, 16);

    // Every clone was released off-RT: only the original `counter` remains.
    assert_eq!(Arc::strong_count(&counter), 1);
    assert!(parking_lot.iter().all(|slot| slot.is_none()));
    assert!(!rt_status.check_flag(RT_STATUS_GC_TIER3));
    assert!(!rt_status.check_flag(RT_STATUS_GC_OVERFLOW));
}

/// R-04: `gc_cascade` flushes parked items back to the SPSC channel at the
/// start of each cycle when capacity becomes available.
#[test]
fn test_gc_cascade_flushes_parking_lot_to_spsc() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicU32;

    let (mut gc_prod, mut gc_cons) = RingBuffer::<GcItem>::new(4);
    let rt_status = RtStatusFlags::new();
    let overflow = GcOverflowBuffer::new(4);
    let counter = Arc::new(AtomicU32::new(0));
    let mut parking_lot: [Option<GcItem>; 16] = Default::default();

    // Fill the SPSC completely.
    for _ in 0..4 {
        gc_prod
            .push(GcItem::Test(Box::new(counter.clone())))
            .expect("SPSC fill should succeed");
    }

    // One more item: SPSC full → parks in the parking lot.
    gc_cascade(
        Some(GcItem::Test(Box::new(counter.clone()))),
        &mut gc_prod,
        &mut parking_lot,
        &overflow,
        &rt_status,
    );
    assert!(parking_lot[0].is_some());

    // Drain the SPSC off-RT, freeing capacity.
    for _ in 0..4 {
        gc_cons.pop().expect("SPSC drain should succeed");
    }

    // Next cascade flushes the parked item back to the SPSC.
    gc_cascade(None, &mut gc_prod, &mut parking_lot, &overflow, &rt_status);
    assert!(parking_lot.iter().all(|slot| slot.is_none()));
    assert!(gc_cons.pop().is_ok(), "parked item was not flushed to SPSC");
}

#[test]
fn test_flush_gc_parking_lot_preserves_items_when_ring_is_saturated() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32};

    let (mut gc_prod, mut gc_cons) = RingBuffer::<GcItem>::new(1);
    let counter = Arc::new(AtomicU32::new(0));
    let mut parking_lot: [Option<GcItem>; 16] = Default::default();
    let dirty = AtomicBool::new(true);

    gc_prod
        .push(GcItem::Test(Box::new(counter.clone())))
        .expect("SPSC fill should succeed");
    parking_lot[0] = Some(GcItem::Test(Box::new(counter.clone())));
    parking_lot[1] = Some(GcItem::Test(Box::new(counter.clone())));

    assert!(flush_gc_parking_lot(&mut gc_prod, &mut parking_lot, &dirty,));
    assert!(dirty.load(Ordering::Acquire));
    assert!(parking_lot[0].is_some());
    assert!(parking_lot[1].is_some());
    assert_eq!(Arc::strong_count(&counter), 4);

    drop(gc_cons.pop().expect("initial SPSC item should be present"));
    assert!(flush_gc_parking_lot(&mut gc_prod, &mut parking_lot, &dirty,));
    assert!(dirty.load(Ordering::Acquire));
    assert!(parking_lot[0].is_none());
    assert!(parking_lot[1].is_some());

    drop(gc_cons.pop().expect("first parked item should be retried"));
    assert!(!flush_gc_parking_lot(
        &mut gc_prod,
        &mut parking_lot,
        &dirty,
    ));
    assert!(!dirty.load(Ordering::Acquire));
    assert!(parking_lot.iter().all(|slot| slot.is_none()));

    drop(gc_cons.pop().expect("second parked item should be retried"));
    assert_eq!(Arc::strong_count(&counter), 1);
}

#[test]
fn test_flush_gc_parking_lot_skips_clean_lot() {
    use std::sync::atomic::AtomicBool;

    let (mut gc_prod, _gc_cons) = RingBuffer::<GcItem>::new(1);
    let mut parking_lot: [Option<GcItem>; 16] = Default::default();
    let dirty = AtomicBool::new(false);

    assert!(!flush_gc_parking_lot(
        &mut gc_prod,
        &mut parking_lot,
        &dirty,
    ));
    assert!(!dirty.load(Ordering::Acquire));
    assert!(parking_lot.iter().all(|slot| slot.is_none()));
}

/// A Tier 3 overflow must be signaled atomically so the main
/// thread can consume and log the event instead of losing it silently.
///
/// Fills the SPSC (capacity 1), the parking lot (16) and the overflow buffer
/// (4), then keeps producing — the 22nd item overwrites an overflow slot. The
/// cascade must set `RT_STATUS_GC_TIER3` (reached the overflow buffer) and
/// `RT_STATUS_GC_OVERFLOW` (an actual overwrite/leak occurred), and the
/// main-thread consumption path (`check_and_clear_flag`) must report and
/// record the event into `flags_seen`.
#[test]
fn test_gc_tier3_overflow_sets_status_flag() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicU32;

    let (mut gc_prod, mut gc_cons) = RingBuffer::<GcItem>::new(1);
    let rt_status = RtStatusFlags::new();
    let overflow = GcOverflowBuffer::new(4);
    let counter = Arc::new(AtomicU32::new(0));
    let mut parking_lot: [Option<GcItem>; 16] = Default::default();

    assert!(!rt_status.check_flag(RT_STATUS_GC_TIER3));
    assert!(!rt_status.check_flag(RT_STATUS_GC_OVERFLOW));

    // 22 items: 1 lands in the SPSC, 16 park, 4 fill the overflow buffer, and
    // the 22nd overwrites an overflow slot → GC_OVERFLOW is set (the displaced
    // item is deliberately leaked — the overflow buffer's controlled-leak
    // contract, never a drop on the RT side).
    for _ in 0..22 {
        gc_cascade(
            Some(GcItem::Test(Box::new(counter.clone()))),
            &mut gc_prod,
            &mut parking_lot,
            &overflow,
            &rt_status,
        );
    }

    // None of the items were dropped on the producer (RT) side.
    assert_eq!(Arc::strong_count(&counter), 23);

    // Tier 3 entry AND actual overwrite are both signaled.
    assert!(
        rt_status.check_flag(RT_STATUS_GC_TIER3),
        "RT_STATUS_GC_TIER3 must be set when the cascade reaches the overflow buffer"
    );
    assert!(
        rt_status.check_flag(RT_STATUS_GC_OVERFLOW),
        "RT_STATUS_GC_OVERFLOW must be set when an overflow slot is overwritten"
    );

    // Main-thread consumption path: check_and_clear_flag reports the event and
    // preserves it in flags_seen for the off-RT telemetry drain.
    assert!(rt_status.check_and_clear_flag(RT_STATUS_GC_OVERFLOW));
    assert!(!rt_status.check_flag(RT_STATUS_GC_OVERFLOW));
    assert!(
        rt_status.flags_seen.load(Ordering::Relaxed) & RT_STATUS_GC_OVERFLOW != 0,
        "flags_seen must retain the overflow flag after consumption"
    );

    // Release all recoverable items off-RT: 1 (SPSC) + 4 (overflow survivors)
    // + 16 (parking lot) = 21. The 22nd (overwritten) item is a controlled
    // leak by design, so one Arc clone remains alive.
    let drained = drain_gc_channels(&mut gc_cons, &overflow, &mut parking_lot, &rt_status);
    assert_eq!(drained, 21);
    assert_eq!(Arc::strong_count(&counter), 2);
}

#[test]
fn test_setup_spsc_valid_capacities() {
    let channels = setup_spsc(64).expect("setup_spsc(64) should succeed");
    assert_eq!(channels.param_producer.slots(), 64);
    assert_eq!(channels.gc_producer.slots(), 256);
    assert_eq!(channels.resampler_producer.slots(), 4);
    assert_eq!(channels.cabsim_producer.slots(), 4);
    assert_eq!(channels.slimmable_producer.slots(), 4);
    assert_eq!(channels.os_producer.slots(), 4);

    let ch1 = setup_spsc(1).expect("setup_spsc(1) should succeed");
    assert_eq!(ch1.param_producer.slots(), 1);
    assert_eq!(ch1.gc_producer.slots(), 4);
}

#[test]
fn test_setup_spsc_invalid_zero_capacity() {
    let err = setup_spsc(0).expect_err("setup_spsc(0) must fail");
    assert_eq!(err, SpscSetupError::ZeroCapacity);
    assert_eq!(
        err.error_code(),
        crate::common::diagnostics::NamErrorCode::InvalidSpscCapacity
    );
    assert_eq!(err.error_code().code(), "E3103");
    assert_eq!(err.error_code().mnemonic(), "INVALID_SPSC_CAPACITY");
}

#[test]
fn test_setup_spsc_capacity_overflow() {
    let err_max = setup_spsc(usize::MAX).expect_err("setup_spsc(usize::MAX) must fail");
    assert_eq!(err_max, SpscSetupError::CapacityOverflow);
    assert_eq!(
        err_max.error_code(),
        crate::common::diagnostics::NamErrorCode::InvalidSpscCapacity
    );

    let err_half = setup_spsc(usize::MAX / 2).expect_err("setup_spsc(usize::MAX / 2) must fail");
    assert_eq!(err_half, SpscSetupError::CapacityOverflow);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "MirroredBuffer virtual memory mapping is unsupported under Miri"
)]
fn param_payload_discard_off_rt_retires_models_and_ignores_scalars() {
    use crate::common::diagnostics::SystemSnapshot;
    use crate::loader::ModelLoader;

    const MINIMAL_LINEAR: &[u8] = br#"{"version":"0.7.0","architecture":"Linear",
        "config":{"receptive_field":1,"bias":false},"weights":[1.0]}"#;

    let sys = SystemSnapshot::capture();
    let model = || {
        ModelLoader::from_bytes(MINIMAL_LINEAR)
            .load(&sys)
            .expect("minimal linear model")
            .model_l
            .expect("left channel model")
    };

    let mut parking_lot: [Option<GcItem>; 16] = std::array::from_fn(|_| None);
    let overflow = GcOverflowBuffer::new(8);
    let rt_status = RtStatusFlags::new();
    let (mut gc_prod, mut gc_cons) = RingBuffer::new(8);

    let mut retire = |payload: ParamPayload| {
        let mut sink = GcSink {
            producer: &mut gc_prod,
            parking_lot: &mut parking_lot,
            overflow: &overflow,
            rt_status: &rt_status,
            parking_lot_dirty: None,
        };
        payload.discard_off_rt(&mut sink);
    };

    retire(ParamPayload::InputGain(0.5));
    retire(ParamPayload::OutputGain(0.5));
    assert!(
        gc_cons.pop().is_err(),
        "scalar payloads carry no heap content"
    );

    retire(ParamPayload::LoadModel {
        model_l: Some(model()),
        model_r: Some(model()),
        input_mult_adj: 1.0,
        output_mult_adj: 1.0,
        sample_rate: 48000,
    });
    let mut retired = 0;
    while let Ok(item) = gc_cons.pop() {
        assert!(matches!(item, GcItem::Model(_)));
        retired += 1;
    }
    assert_eq!(
        retired, 2,
        "both channel models are handed to the GC cascade"
    );
}
