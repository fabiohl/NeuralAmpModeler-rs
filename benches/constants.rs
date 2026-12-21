// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Canonical bench constants shared across the benchmark binaries and the
//! quality dashboard.
//!
//! Single source of truth: re-exports `DSP_MICRO_BATCH` from
//! `neural_amp_modeler_rs::testing::qa::criterion` so benchmarks and QA ingest
//! never drift.

pub use neural_amp_modeler_rs::testing::qa::criterion::DSP_MICRO_BATCH;
