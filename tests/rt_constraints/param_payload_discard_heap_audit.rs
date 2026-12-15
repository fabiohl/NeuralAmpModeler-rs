// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

// Integration Test for `ParamPayload::discard_off_rt` Heap-Audit Coverage (RT-Safety).
//
// Verifies that forwarding a payload variant the host does not recognize to the
// GC cascade performs zero heap allocations, zero reallocations and zero deallocations
// on the calling thread. Models must be handed over, never dropped in place.

#[cfg(feature = "heap-audit")]
mod discard_audit_tests {
    use neural_amp_modeler_rs::common::diagnostics::SystemSnapshot;
    use neural_amp_modeler_rs::common::spsc::{
        GcItem, GcOverflowBuffer, GcSink, ParamPayload, RtStatusFlags,
    };
    use neural_amp_modeler_rs::loader::ModelLoader;

    use crate::common::alloc_audit::{
        TrackingGuard, get_alloc_count, get_dealloc_count, get_realloc_count,
    };
    use crate::common::validation::report_heap_alloc;

    const MINIMAL_LINEAR: &[u8] = br#"{"version":"0.7.0","architecture":"Linear",
        "config":{"receptive_field":1,"bias":false},"weights":[1.0]}"#;

    #[test]
    fn param_payload_discard_off_rt_is_allocation_free() {
        {
            let _probe = TrackingGuard::new();
            let probe = std::hint::black_box(vec![0u8; 64]);
            assert!(
                get_alloc_count() > 0,
                "counting allocator inactive: audit would be vacuous"
            );
            drop(probe);
        }

        let sys = SystemSnapshot::capture();
        let load_model = || {
            ModelLoader::from_bytes(MINIMAL_LINEAR)
                .load(&sys)
                .expect("minimal linear model")
                .model_l
                .expect("left channel model")
        };

        let mut parking_lot: [Option<GcItem>; 16] = std::array::from_fn(|_| None);
        let overflow = GcOverflowBuffer::new(8);
        let rt_status = RtStatusFlags::new();
        let (mut gc_prod, mut gc_cons) = rtrb::RingBuffer::<GcItem>::new(8);

        let mut sink = GcSink {
            producer: &mut gc_prod,
            parking_lot: &mut parking_lot,
            overflow: &overflow,
            rt_status: &rt_status,
            parking_lot_dirty: None,
        };

        let payload = ParamPayload::LoadModel {
            model_l: Some(load_model()),
            model_r: Some(load_model()),
            input_mult_adj: 1.0,
            output_mult_adj: 1.0,
            sample_rate: 48_000,
        };
        let scalar = ParamPayload::InputGain(0.5);

        let (allocs, reallocs, deallocs) = {
            let _guard = TrackingGuard::new();
            scalar.discard_off_rt(&mut sink);
            payload.discard_off_rt(&mut sink);
            (get_alloc_count(), get_realloc_count(), get_dealloc_count())
        };

        report_heap_alloc("param_payload_discard_off_rt", allocs + reallocs + deallocs);
        assert_eq!(allocs, 0, "discard_off_rt allocated on the calling thread");
        assert_eq!(
            reallocs, 0,
            "discard_off_rt reallocated on the calling thread"
        );
        assert_eq!(deallocs, 0, "discard_off_rt dropped heap content in place");
        assert!(!rt_status.check_flag(neural_amp_modeler_rs::common::spsc::RT_STATUS_GC_OVERFLOW));

        let retired = std::iter::from_fn(|| gc_cons.pop().ok()).count();
        assert_eq!(retired, 2, "both channel models must reach the GC cascade");
    }
}
