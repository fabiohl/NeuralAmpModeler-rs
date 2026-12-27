// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::*;

#[test]
fn model_info_retains_only_sanitized_basename() {
    let pair = LoadedModelPair {
        model_l: None,
        model_r: None,
        input_mult_adj: 1.0,
        output_mult_adj: 1.0,
        sample_rate: 48000,
        architecture: "WaveNet".to_string(),
        topology: "Standard".to_string(),
        metadata: None,
        weights_layout: "Interleaved4WaveNet".to_string(),
        model_data: None,
    };

    assert_eq!(
        pair.model_info(Path::new("/home/alice/secret/amps/lead.nam"))
            .path_basename,
        "lead.nam"
    );
    assert_eq!(
        pair.model_info(Path::new(r"C:\Users\Alice\Documents\Amps\crunch.nam"))
            .path_basename,
        "crunch.nam"
    );
    assert_eq!(
        pair.model_info(Path::new(r"\\fileserver\profiles\Alice\clean.namb"))
            .path_basename,
        "clean.namb"
    );
}
