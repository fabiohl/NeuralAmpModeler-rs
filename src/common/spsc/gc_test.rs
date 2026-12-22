// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Unit tests for the `GcItem` dispatch surface — stable type IDs and
//! drop accounting for the heap-owning SRI variants (`SriBankPair`,
//! `SriModelBank`) travelling through the overflow buffer's typed slots.

use super::*;
use crate::common::spsc::RtStatusFlags;
use crate::dsp::oversample::{OversampleFactor, SriBankPair, SriModelBank};
use crate::loader::nam_json::LinearImplementation;
use crate::models::StaticModel;
use rtrb::RingBuffer;

/// Builds a minimal `StaticModel::Linear` fixture — cheap to construct and
/// still owns heap (aligned weights + mirrored history buffer).
fn linear_model(receptive_field: usize) -> StaticModel {
    let weights = vec![0.01f32; receptive_field];
    StaticModel::Linear(Box::new(
        crate::models::linear::LinearModel::new(weights, 0.0, LinearImplementation::Direct)
            .expect("linear fixture must build"),
    ))
}

/// Builds a single-phase SRI bank over a linear model.
///
/// A linear model triggers the intelligent bypass, so the bank keeps exactly
/// one phase and the `os` engine is idle — enough to exercise the GC
/// dispatch without allocating `M` full model instances.
fn linear_bank(max_block: usize) -> SriModelBank {
    SriModelBank::from_models(OversampleFactor::X2, max_block, vec![linear_model(8)])
        .expect("SRI bank must build")
}

/// A non-linear bank with `M` phases sharing the same weights.
///
/// The WaveNet fixture is used because a `Linear` model triggers the
/// intelligent bypass (single phase), which would not exercise the
/// multi-phase scratch planes.
fn multi_phase_bank(factor: OversampleFactor, max_block: usize) -> SriModelBank {
    let path = crate::testing::fixtures::model_path("BossWN-nano.nam");
    let json = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read fixture {}: {e}", path.display()));
    let data = crate::loader::nam_json::parse_nam_json(&json)
        .unwrap_or_else(|e| panic!("cannot parse fixture BossWN-nano.nam: {e}"));
    SriModelBank::from_config(&data, factor, max_block).expect("SRI bank must build")
}

#[test]
#[cfg_attr(
    miri,
    ignore = "MirroredBuffer virtual memory mapping is unsupported under Miri"
)]
fn test_gc_item_sri_type_ids_are_unique_and_stable() {
    // The type IDs are stable per-variant metadata and must not collide with
    // any other variant.
    let bank = GcItem::SriModelBank(Box::new(linear_bank(64)));
    assert_eq!(bank.type_id(), 13);

    let pair = GcItem::SriBankPair(Box::new(SriBankPair {
        generation: 7,
        l: Box::new(linear_bank(64)),
        r: None,
    }));
    assert_eq!(pair.type_id(), 12);

    // Distinct from the pre-existing oversampling variant.
    assert_ne!(pair.type_id(), 11);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "MirroredBuffer virtual memory mapping is unsupported under Miri"
)]
fn test_gc_item_sri_model_bank_overflow_round_trip() {
    let overflow = GcOverflowBuffer::new(4);
    let rt_status = RtStatusFlags::new();

    overflow
        .try_push(GcItem::SriModelBank(Box::new(linear_bank(64))))
        .expect("empty slot must accept the item");
    assert_eq!(overflow.occupied(), 1);

    let drained = overflow.drain(&rt_status);
    assert_eq!(drained.len(), 1);
    match drained.into_iter().next() {
        Some(GcItem::SriModelBank(bank)) => assert!(bank.phase_count() >= 1),
        other => panic!("expected SriModelBank, got {other:?}"),
    }
    assert_eq!(overflow.occupied(), 0);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "MirroredBuffer virtual memory mapping is unsupported under Miri"
)]
fn test_gc_item_sri_bank_pair_overflow_round_trip() {
    let overflow = GcOverflowBuffer::new(4);
    let rt_status = RtStatusFlags::new();

    overflow
        .try_push(GcItem::SriBankPair(Box::new(SriBankPair {
            generation: 42,
            l: Box::new(linear_bank(64)),
            r: Some(Box::new(linear_bank(64))),
        })))
        .expect("empty slot must accept the item");

    let drained = overflow.drain(&rt_status);
    assert_eq!(drained.len(), 1);
    match &drained[0] {
        GcItem::SriBankPair(p) => {
            assert_eq!(p.generation, 42);
            assert!(p.l.phase_count() >= 1);
            assert!(p.r.is_some());
        }
        other => panic!("expected SriBankPair, got {other:?}"),
    }
    // Dropping the drained item frees the original allocation exactly once.
    drop(drained);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "MirroredBuffer virtual memory mapping is unsupported under Miri"
)]
fn test_gc_item_sri_variants_drop_exactly_once_after_drain() {
    // The GC cascade must not leak the retired SRI payloads: every item that
    // entered the channel has to be dropped exactly once by the off-RT drain.
    let (mut gc_prod, mut gc_cons) = RingBuffer::<GcItem>::new(8);
    let rt_status = RtStatusFlags::new();
    let overflow = GcOverflowBuffer::new(4);
    let mut parking_lot: [Option<GcItem>; 16] = Default::default();

    gc_cascade(
        Some(GcItem::SriModelBank(Box::new(linear_bank(64)))),
        &mut gc_prod,
        &mut parking_lot,
        &overflow,
        &rt_status,
    );
    gc_cascade(
        Some(GcItem::SriBankPair(Box::new(SriBankPair {
            generation: 1,
            l: Box::new(linear_bank(64)),
            r: None,
        }))),
        &mut gc_prod,
        &mut parking_lot,
        &overflow,
        &rt_status,
    );

    // Nothing may be dropped on the producing (RT) side.
    assert_eq!(overflow.occupied(), 0);
    assert!(parking_lot.iter().all(|slot| slot.is_none()));

    // The off-RT drain owns the destruction.
    let drained = drain_gc_channels(&mut gc_cons, &overflow, &mut parking_lot, &rt_status);
    assert_eq!(drained, 2);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "MirroredBuffer virtual memory mapping is unsupported under Miri"
)]
fn test_gc_item_sri_variants_survive_overflow_buffer_round_trip() {
    // The overflow buffer is the last-resort tier; it must be able to park
    // and recover the heap-heavy SRI payloads without corrupting them.
    let overflow = GcOverflowBuffer::new(4);
    let rt_status = RtStatusFlags::new();

    overflow
        .try_push(GcItem::SriModelBank(Box::new(linear_bank(64))))
        .expect("empty slot must accept the item");
    overflow
        .try_push(GcItem::SriBankPair(Box::new(SriBankPair {
            generation: 9,
            l: Box::new(linear_bank(64)),
            r: None,
        })))
        .expect("empty slot must accept the item");
    assert_eq!(overflow.occupied(), 2);

    let drained = overflow.drain(&rt_status);
    assert_eq!(drained.len(), 2);
    let mut saw_bank = false;
    let mut saw_pair = false;
    for item in &drained {
        match item {
            GcItem::SriModelBank(_) => saw_bank = true,
            GcItem::SriBankPair(_) => saw_pair = true,
            other => panic!("unexpected item {other:?}"),
        }
    }
    assert!(saw_bank && saw_pair);

    // Dropping the drained items releases the banks exactly once.
    drop(drained);
    assert_eq!(overflow.occupied(), 0);
}

/// Items still parked in READY slots at buffer teardown must be dropped exactly
/// once by `Drop for GcOverflowBuffer` (the off-RT teardown path).
#[test]
fn test_gc_overflow_drop_releases_parked_items() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    let drops = Arc::new(AtomicUsize::new(0));
    {
        let overflow = GcOverflowBuffer::new(4);
        for _ in 0..3 {
            overflow
                .try_push(GcItem::TestDrop(Box::new(TestDropGuard::new(Arc::clone(
                    &drops,
                )))))
                .expect("slot within capacity must succeed");
        }
        assert_eq!(overflow.occupied(), 3);
        // No drop while the buffer is alive.
        assert_eq!(drops.load(Ordering::Relaxed), 0);
    }
    assert_eq!(
        drops.load(Ordering::Relaxed),
        3,
        "every parked item must be released exactly once on buffer drop"
    );
}

#[test]
#[cfg_attr(
    miri,
    ignore = "MirroredBuffer virtual memory mapping is unsupported under Miri"
)]
fn test_gc_item_sri_multi_phase_bank_is_gc_safe() {
    // A 4x bank owns `M` model instances plus the scratch planes; retiring it
    // through the GC must free the whole structure.
    let bank = multi_phase_bank(OversampleFactor::X4, 64);
    assert_eq!(bank.phase_count(), 4);

    let (mut gc_prod, mut gc_cons) = RingBuffer::<GcItem>::new(4);
    let rt_status = RtStatusFlags::new();
    let overflow = GcOverflowBuffer::new(4);
    let mut parking_lot: [Option<GcItem>; 16] = Default::default();

    gc_cascade(
        Some(GcItem::SriModelBank(Box::new(bank))),
        &mut gc_prod,
        &mut parking_lot,
        &overflow,
        &rt_status,
    );
    let drained = drain_gc_channels(&mut gc_cons, &overflow, &mut parking_lot, &rt_status);
    assert_eq!(drained, 1);
}
