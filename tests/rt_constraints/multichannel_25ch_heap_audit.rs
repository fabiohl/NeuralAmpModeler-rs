// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Heap allocation audit for 25-channel linear/sequential processing under `CountingAllocator`.

#[cfg(feature = "heap-audit")]
mod audit_tests {
    use neural_amp_modeler_rs::loader::nam_json::{LinearImplementation, LinearTopology};
    use neural_amp_modeler_rs::models::StaticModel;
    use neural_amp_modeler_rs::models::linear::LinearModel;

    use crate::common::alloc_audit::{
        TrackingGuard, get_alloc_count, get_dealloc_count, get_realloc_count,
    };

    fn model(input_channels: usize) -> StaticModel {
        let topology = LinearTopology {
            in_channels: input_channels,
            out_channels: 1,
            receptive_field: 1,
            has_bias: false,
            implementation: LinearImplementation::Direct,
        };
        let weights = vec![0.01; input_channels];
        let linear = LinearModel::new_with_topology(topology, weights, Vec::new())
            .expect("create multichannel Linear");
        StaticModel::Linear(Box::new(linear))
    }

    #[test]
    fn process_raw_is_heap_free_for_25_planes_and_multichannel_is_heap_free_at_16() {
        let mut model_25 = model(25);
        let input_planes: Vec<Vec<f32>> = (0..25).map(|channel| vec![channel as f32; 64]).collect();
        let input_ptrs: Vec<*const f32> = input_planes.iter().map(|plane| plane.as_ptr()).collect();
        let mut output = [0.0; 64];
        let output_ptrs = [output.as_mut_ptr()];
        let (allocs, reallocs, deallocs) = {
            let _guard = TrackingGuard::new();
            for _ in 0..100 {
                unsafe {
                    model_25.process_raw(input_ptrs.as_ptr(), output_ptrs.as_ptr(), output.len());
                }
                assert!(output.iter().all(|sample| sample.is_finite()));
            }
            (get_alloc_count(), get_realloc_count(), get_dealloc_count())
        };
        assert_eq!((allocs, reallocs, deallocs), (0, 0, 0));

        let mut model_16 = model(16);
        let inputs: Vec<Vec<f32>> = (0..16).map(|channel| vec![channel as f32; 64]).collect();
        let mut outputs = [vec![0.0; 64]];
        let input_slices: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
        let input_slices_25: Vec<&[f32]> = input_planes.iter().map(Vec::as_slice).collect();
        let mut output_slices: Vec<&mut [f32]> =
            outputs.iter_mut().map(Vec::as_mut_slice).collect();
        let (allocs, reallocs, deallocs) = {
            let _guard = TrackingGuard::new();
            assert_eq!(
                model_16.process_multichannel(&input_slices, &mut output_slices),
                Ok(64)
            );
            (get_alloc_count(), get_realloc_count(), get_dealloc_count())
        };
        assert_eq!((allocs, reallocs, deallocs), (0, 0, 0));
        assert!(output_slices[0].iter().all(|sample| sample.is_finite()));

        let mut model_25 = model(25);
        let mut outputs = [vec![0.0; 64]];
        let mut output_slices: Vec<&mut [f32]> =
            outputs.iter_mut().map(Vec::as_mut_slice).collect();
        let (allocs, reallocs, deallocs) = {
            let _guard = TrackingGuard::new();
            assert_eq!(
                model_25.process_multichannel(&input_slices_25, &mut output_slices),
                Ok(64)
            );
            (get_alloc_count(), get_realloc_count(), get_dealloc_count())
        };
        assert!(
            allocs > 0,
            "25-plane process_multichannel must allocate its pointer tables"
        );
        assert!(
            deallocs > 0,
            "25-plane process_multichannel must release its pointer tables"
        );
        assert_eq!(reallocs, 0);
        assert!(output_slices[0].iter().all(|sample| sample.is_finite()));
    }
}
