// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Benchmark suite for the RT structural-swap scheduler (`spsc::swap`)
//! and 3-tier GC cascade (`spsc::gc`).
//!
//! Measures:
//! - Phase 0–2 drain under quiescent (empty), low-contention (single),
//!   high-contention coalescing (burst of 16 same-key payloads), and budget-exceeded
//!   deferral scenarios.
//! - 3-tier GC cascade: Tier 1 (SPSC ring), Tier 2 (16-slot RT parking lot),
//!   and Tier 3 (atomic 64-bit overflow buffer).
//! - Off-RT housekeeping sweeping all 3 tiers via `drain_gc_channels`.
//!
//! Strictly zero `log::*` calls in hot-paths and zero heap allocations/drops
//! during the real-time measurement windows.

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use neural_amp_modeler_rs::common::spsc::{
    CabSimSwapPayload, GcItem, GcOverflowBuffer, GcSink, RT_STATUS_GC_TIER3, RtStatusFlags,
    RtSwapDrain, RtSwapHandler, SwapBudget, SwapTunables, drain_gc_channels, gc_cascade,
};
use rtrb::{Consumer, Producer, RingBuffer};
use std::hint::black_box;
use std::sync::atomic::AtomicBool;

#[derive(Clone, Copy, Debug)]
struct BenchPayload {
    _id: u64,
    is_structural: bool,
    key: u64,
}

impl BenchPayload {
    fn structural(id: u64, key: u64) -> Box<Self> {
        Box::new(Self {
            _id: id,
            is_structural: true,
            key,
        })
    }
}

struct BenchHandler {
    #[expect(
        clippy::vec_box,
        reason = "Audio-thread safety: retains Box without deallocation"
    )]
    retained_payloads: Vec<Box<BenchPayload>>,
    gc_pool: Vec<GcItem>,
}

impl BenchHandler {
    fn new(capacity: usize) -> Self {
        let mut gc_pool = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            gc_pool.push(GcItem::CabSimSwap(Box::new(CabSimSwapPayload::new(
                0, None,
            ))));
        }
        Self {
            retained_payloads: Vec::with_capacity(capacity),
            gc_pool,
        }
    }

    fn retire_one(&mut self, gc: &mut GcSink<'_>) {
        if let Some(item) = self.gc_pool.pop() {
            gc.retire(item);
        }
    }
}

impl RtSwapHandler for BenchHandler {
    type Payload = BenchPayload;

    #[inline(always)]
    fn is_structural(&self, payload: &Self::Payload) -> bool {
        payload.is_structural
    }

    #[inline(always)]
    fn coalesce_key(&self, payload: &Self::Payload) -> Option<u64> {
        if payload.is_structural {
            Some(payload.key)
        } else {
            None
        }
    }

    #[inline(always)]
    fn install(&mut self, payload: Box<Self::Payload>, gc: &mut GcSink<'_>) {
        self.retained_payloads.push(payload);
        self.retire_one(gc);
    }

    #[inline(always)]
    fn discard(&mut self, payload: Box<Self::Payload>, gc: &mut GcSink<'_>) {
        self.retained_payloads.push(payload);
        self.retire_one(gc);
    }
}

const DEFAULT_PARKING_LOT: [Option<GcItem>; 16] = [
    None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
];

struct SwapHarness {
    drain: RtSwapDrain<Consumer<Box<BenchPayload>>>,
    producer: Producer<Box<BenchPayload>>,
    handler: BenchHandler,
    gc_producer: Producer<GcItem>,
    _gc_consumer: Consumer<GcItem>,
    parking_lot: [Option<GcItem>; 16],
    /// Boxed so the single-RT-producer `&mut` borrow stays disjoint from the
    /// other fields under the borrow checker (the real callback holds it the same way).
    overflow: Box<GcOverflowBuffer>,
    rt_status: RtStatusFlags,
    dirty: AtomicBool,
}

impl SwapHarness {
    fn new(ring_cap: usize, pool_cap: usize) -> Self {
        let (producer, consumer) = RingBuffer::new(ring_cap);
        let (gc_producer, gc_consumer) = RingBuffer::new(64);
        let tunables = SwapTunables {
            pops_per_callback: 32,
            swaps_per_callback: 1,
            backlog_flag: false,
        };
        Self {
            drain: RtSwapDrain::new(consumer, tunables),
            producer,
            handler: BenchHandler::new(pool_cap),
            gc_producer,
            _gc_consumer: gc_consumer,
            parking_lot: DEFAULT_PARKING_LOT,
            overflow: Box::new(GcOverflowBuffer::new(32)),
            rt_status: RtStatusFlags::new(),
            dirty: AtomicBool::new(false),
        }
    }

    #[inline(always)]
    fn drain_once(&mut self, swaps_allowed: usize) {
        let mut budget = SwapBudget::new(swaps_allowed);
        // Field-disjoint split borrow: `RtSwapDrain` is borrow-based, so the
        // `GcSink` (which now needs `&self.overflow`) must not overlap `drain`.
        let Self {
            drain,
            handler,
            gc_producer,
            parking_lot,
            overflow,
            rt_status,
            dirty,
            ..
        } = self;
        let mut gc_sink = GcSink {
            producer: gc_producer,
            parking_lot,
            overflow,
            rt_status,
            parking_lot_dirty: Some(dirty),
        };
        drain.drain(handler, &mut budget, &mut gc_sink);
    }
}

fn bench_swap_drain_quiescent(c: &mut Criterion) {
    let mut harness = SwapHarness::new(16, 16);
    c.bench_function("Swap_Drain_Quiescent", |b| {
        b.iter(|| {
            harness.drain_once(1);
            black_box(&harness.drain);
        });
    });
}

fn bench_swap_drain_low_contention_single(c: &mut Criterion) {
    c.bench_function("Swap_Drain_LowContention_Single", |b| {
        b.iter_batched(
            || {
                let mut harness = SwapHarness::new(16, 16);
                let _ = harness.producer.push(BenchPayload::structural(1, 100));
                harness
            },
            |mut harness| {
                harness.drain_once(1);
                black_box(harness)
            },
            BatchSize::SmallInput,
        );
    });
}

fn bench_swap_drain_high_contention_coalescing(c: &mut Criterion) {
    c.bench_function("Swap_Drain_HighContention_Coalescing", |b| {
        b.iter_batched(
            || {
                let mut harness = SwapHarness::new(32, 32);
                for id in 1..=16 {
                    let _ = harness.producer.push(BenchPayload::structural(id, 42));
                }
                harness
            },
            |mut harness| {
                harness.drain_once(1);
                black_box(harness)
            },
            BatchSize::SmallInput,
        );
    });
}

fn bench_swap_drain_budget_exceeded_deferred(c: &mut Criterion) {
    c.bench_function("Swap_Drain_Budget_Exceeded_Deferred", |b| {
        b.iter_batched(
            || {
                let mut harness = SwapHarness::new(16, 16);
                // Push 2 structural payloads with different keys so they do not coalesce.
                let _ = harness.producer.push(BenchPayload::structural(1, 101));
                let _ = harness.producer.push(BenchPayload::structural(2, 102));
                harness
            },
            |mut harness| {
                // Callback 1: installs payload 1, budget (1) exhausted, parks payload 2 in deferred slot.
                harness.drain_once(1);
                // Callback 2: resolves deferred payload 2 in Phase 0.
                harness.drain_once(1);
                black_box(harness)
            },
            BatchSize::SmallInput,
        );
    });
}

fn gc_item() -> GcItem {
    GcItem::CabSimSwap(Box::new(CabSimSwapPayload::new(0, None)))
}

const GC_OVERFLOW_CAP: usize = 32;

struct GcCascadeFixture {
    producer: Producer<GcItem>,
    consumer: Consumer<GcItem>,
    parking_lot: [Option<GcItem>; 16],
    /// Boxed so the single-RT-producer `&mut` borrow is disjoint from the other fields.
    overflow: Box<GcOverflowBuffer>,
    rt_status: RtStatusFlags,
    item: Option<GcItem>,
}

fn gc_cascade_fixture(ring_cap: usize, ring_fill: usize, parking_fill: usize) -> GcCascadeFixture {
    let (mut producer, consumer) = RingBuffer::<GcItem>::new(ring_cap);
    for _ in 0..ring_fill {
        assert!(producer.push(gc_item()).is_ok(), "GC ring fill failed");
    }
    let mut parking_lot = DEFAULT_PARKING_LOT;
    for slot in parking_lot.iter_mut().take(parking_fill) {
        *slot = Some(gc_item());
    }
    GcCascadeFixture {
        producer,
        consumer,
        parking_lot,
        overflow: Box::new(GcOverflowBuffer::new(GC_OVERFLOW_CAP)),
        rt_status: RtStatusFlags::new(),
        item: Some(gc_item()),
    }
}

#[inline(always)]
fn run_gc_cascade(fixture: &mut GcCascadeFixture) {
    gc_cascade(
        fixture.item.take(),
        &mut fixture.producer,
        &mut fixture.parking_lot,
        &fixture.overflow,
        &fixture.rt_status,
    );
}

#[derive(Clone, Copy)]
enum GcTier {
    Spsc,
    ParkingLot,
    Overflow,
}

fn verify_gc_cascade_tier(ring_cap: usize, ring_fill: usize, parking_fill: usize, tier: GcTier) {
    let mut fixture = gc_cascade_fixture(ring_cap, ring_fill, parking_fill);
    run_gc_cascade(&mut fixture);
    let filled = fixture.consumer.slots();
    let parked = fixture
        .parking_lot
        .iter()
        .filter(|slot| slot.is_some())
        .count();
    let tier3 = fixture.rt_status.check_flag(RT_STATUS_GC_TIER3);
    let free = fixture.overflow.free_slots();
    let reached = match tier {
        GcTier::Spsc => {
            filled == ring_fill + 1 && parked == parking_fill && !tier3 && free == GC_OVERFLOW_CAP
        }
        GcTier::ParkingLot => {
            filled == ring_fill && parked == parking_fill + 1 && !tier3 && free == GC_OVERFLOW_CAP
        }
        GcTier::Overflow => {
            filled == ring_fill && parked == 16 && tier3 && free == GC_OVERFLOW_CAP - 1
        }
    };
    assert!(reached, "gc_cascade did not reach the expected tier");
}

fn bench_gc_cascade_tier1_spsc(c: &mut Criterion) {
    verify_gc_cascade_tier(64, 0, 0, GcTier::Spsc);
    c.bench_function("Gc_Cascade_Tier1_Spsc", |b| {
        b.iter_batched_ref(
            || gc_cascade_fixture(64, 0, 0),
            |fixture| {
                run_gc_cascade(fixture);
                black_box(fixture.consumer.slots())
            },
            BatchSize::SmallInput,
        );
    });
}

fn bench_gc_cascade_tier2_parking_lot(c: &mut Criterion) {
    verify_gc_cascade_tier(4, 4, 0, GcTier::ParkingLot);
    c.bench_function("Gc_Cascade_Tier2_ParkingLot", |b| {
        b.iter_batched_ref(
            || gc_cascade_fixture(4, 4, 0),
            |fixture| {
                run_gc_cascade(fixture);
                black_box(fixture.consumer.slots())
            },
            BatchSize::SmallInput,
        );
    });
}

fn bench_gc_cascade_tier3_overflow(c: &mut Criterion) {
    verify_gc_cascade_tier(4, 4, 16, GcTier::Overflow);
    c.bench_function("Gc_Cascade_Tier3_Overflow", |b| {
        b.iter_batched_ref(
            || gc_cascade_fixture(4, 4, 16),
            |fixture| {
                run_gc_cascade(fixture);
                black_box(fixture.consumer.slots())
            },
            BatchSize::SmallInput,
        );
    });
}

const GC_DRAIN_RING_CAP: usize = 16;
const GC_DRAIN_RING_FILL: usize = 8;
const GC_DRAIN_PARKING_FILL: usize = 4;
const GC_DRAIN_OVERFLOW_CAP: usize = 16;
const GC_DRAIN_OVERFLOW_FILL: usize = 4;

struct GcDrainFixture {
    consumer: Consumer<GcItem>,
    parking_lot: [Option<GcItem>; 16],
    /// Boxed for a uniform ownership story with the other fixtures.
    overflow: Box<GcOverflowBuffer>,
    rt_status: RtStatusFlags,
}

fn gc_drain_fixture() -> GcDrainFixture {
    let (mut producer, consumer) = RingBuffer::<GcItem>::new(GC_DRAIN_RING_CAP);
    for _ in 0..GC_DRAIN_RING_FILL {
        assert!(producer.push(gc_item()).is_ok(), "GC ring fill failed");
    }
    drop(producer);
    let mut parking_lot = DEFAULT_PARKING_LOT;
    for slot in parking_lot.iter_mut().take(GC_DRAIN_PARKING_FILL) {
        *slot = Some(gc_item());
    }
    let overflow = Box::new(GcOverflowBuffer::new(GC_DRAIN_OVERFLOW_CAP));
    for _ in 0..GC_DRAIN_OVERFLOW_FILL {
        // `push` returns `true` only when the item was rejected and leaked.
        assert!(
            !overflow.push(gc_item()),
            "GC overflow fill rejected an item"
        );
    }
    assert_eq!(
        overflow.free_slots(),
        GC_DRAIN_OVERFLOW_CAP - GC_DRAIN_OVERFLOW_FILL,
        "GC overflow fill did not store every item"
    );
    GcDrainFixture {
        consumer,
        parking_lot,
        overflow,
        rt_status: RtStatusFlags::new(),
    }
}

fn verify_gc_drain_housekeeping() {
    let mut fixture = gc_drain_fixture();
    let dropped = drain_gc_channels(
        &mut fixture.consumer,
        &fixture.overflow,
        &mut fixture.parking_lot,
        &fixture.rt_status,
    );
    assert_eq!(
        dropped,
        GC_DRAIN_RING_FILL + GC_DRAIN_PARKING_FILL + GC_DRAIN_OVERFLOW_FILL,
        "drain_gc_channels did not drop every fixture item"
    );
}

fn bench_gc_drain_housekeeping_all_tiers(c: &mut Criterion) {
    verify_gc_drain_housekeeping();
    c.bench_function("Gc_Drain_Housekeeping_AllTiers", |b| {
        b.iter_batched_ref(
            gc_drain_fixture,
            |fixture| {
                let dropped = drain_gc_channels(
                    &mut fixture.consumer,
                    &fixture.overflow,
                    &mut fixture.parking_lot,
                    &fixture.rt_status,
                );
                black_box(dropped)
            },
            BatchSize::SmallInput,
        );
    });
}

criterion_group! {
    name = spsc_swap_benches;
    config = Criterion::default()
        .sample_size(50)
        .noise_threshold(0.05);
    targets =
        bench_swap_drain_quiescent,
        bench_swap_drain_low_contention_single,
        bench_swap_drain_high_contention_coalescing,
        bench_swap_drain_budget_exceeded_deferred,
        bench_gc_cascade_tier1_spsc,
        bench_gc_cascade_tier2_parking_lot,
        bench_gc_cascade_tier3_overflow,
        bench_gc_drain_housekeeping_all_tiers,
}

criterion_main!(spsc_swap_benches);
