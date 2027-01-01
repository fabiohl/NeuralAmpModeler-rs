// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Shared one-block multichannel execution helper for libFuzzer targets.

use neural_amp_modeler_rs::loader::LoadedModelPair;
use neural_amp_modeler_rs::models::NamModel;

const BLOCK_SIZE: usize = 64;

pub(crate) fn run_one_block(pair: &mut LoadedModelPair, max_channels: usize, label: &str) {
    let Some(model) = pair.left_mut() else {
        return;
    };
    let in_ch = model.in_channels();
    let out_ch = model.num_output_channels();
    if in_ch == 0 || out_ch == 0 || in_ch > max_channels || out_ch > max_channels {
        return;
    }

    let block_len = model
        .max_process_frames()
        .map_or(BLOCK_SIZE, |m| m.min(BLOCK_SIZE));
    if block_len == 0 {
        return;
    }
    let in_plane = vec![0.1_f32; block_len];
    let in_refs: Vec<&[f32]> = (0..in_ch).map(|_| in_plane.as_slice()).collect();
    let mut out_planes = vec![vec![0.0_f32; block_len]; out_ch];
    let mut out_refs: Vec<&mut [f32]> = out_planes.iter_mut().map(|b| b.as_mut_slice()).collect();

    let frames = model
        .process_multichannel(&in_refs, &mut out_refs)
        .expect("process_multichannel must succeed for valid channel and frame bounds");
    assert_eq!(
        frames, block_len,
        "process_multichannel returned incomplete frame count: {frames} != {block_len}"
    );
    for plane in &out_planes {
        for &sample in &plane[..frames] {
            assert!(sample.is_finite(), "non-finite {label} output: {sample}");
        }
    }
}
