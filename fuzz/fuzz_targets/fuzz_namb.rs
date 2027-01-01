// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! libFuzzer target for binary `.namb` parsing, model building, and one-block multichannel
//! inference (capped at `MAX_FUZZ_CHANNELS = 16` to avoid OOM on adversarial headers).

#![no_main]

mod common;

use libfuzzer_sys::fuzz_target;
use neural_amp_modeler_rs::common::diagnostics::SystemSnapshot;
use neural_amp_modeler_rs::loader::namb::parse_namb;
use neural_amp_modeler_rs::loader::{LoadOptions, load_and_build_model_from_bytes};
use std::sync::LazyLock;

const MAX_FUZZ_CHANNELS: usize = 16;

static SYS: LazyLock<SystemSnapshot> = LazyLock::new(SystemSnapshot::capture);

fuzz_target!(|data: &[u8]| {
    let _ = parse_namb(data);

    if let Ok(mut pair) = load_and_build_model_from_bytes(data, &SYS, false, LoadOptions::default())
    {
        common::run_one_block(&mut pair, MAX_FUZZ_CHANNELS, "model");
    }
});
