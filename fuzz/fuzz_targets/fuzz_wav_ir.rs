// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! libFuzzer target for WAV impulse-response parsing, cab-sim construction, and one-block
//! multichannel convolution (capped at `MAX_FUZZ_CHANNELS = 4` to bound fuzzer memory).

#![no_main]

mod common;

use libfuzzer_sys::fuzz_target;
use neural_amp_modeler_rs::common::diagnostics::SystemSnapshot;
use neural_amp_modeler_rs::loader::{LoadOptions, load_and_build_wav_ir_from_bytes, parse_wav_ir};
use std::sync::LazyLock;

const MAX_FUZZ_CHANNELS: usize = 4;

static SYS: LazyLock<SystemSnapshot> = LazyLock::new(SystemSnapshot::capture);

fuzz_target!(|data: &[u8]| {
    let _ = parse_wav_ir(data);

    if let Ok(mut pair) =
        load_and_build_wav_ir_from_bytes(data, &SYS, false, LoadOptions::default())
    {
        common::run_one_block(&mut pair, MAX_FUZZ_CHANNELS, "wav IR");
    }
});
