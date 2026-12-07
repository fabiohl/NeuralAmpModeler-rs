// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::*;

/// v4.0.0 literal construction must keep compiling: the public
/// `RtBenchEntry` layout is frozen at `{ bench_label, contract_id, fixture }`.
#[test]
fn rt_bench_entry_v400_literal_layout_compiles() {
    const ENTRY: RtBenchEntry = RtBenchEntry {
        bench_label: "RT_Example",
        contract_id: "RT_Example",
        fixture: None,
    };
    assert_eq!(ENTRY.bench_label, "RT_Example");
    assert_eq!(ENTRY.display_label(), "RT_Example");
    assert!(!ENTRY.is_micro_batch());
}

/// Every table entry must have report metadata and vice versa.
#[test]
fn rt_bench_metadata_covers_table_exactly() {
    for entry in RT_BENCH_TABLE {
        assert!(
            RT_BENCH_METADATA
                .iter()
                .any(|(id, _, _)| *id == entry.contract_id),
            "missing metadata for {}",
            entry.contract_id
        );
    }
    for (id, _, _) in RT_BENCH_METADATA {
        assert!(
            RT_BENCH_TABLE.iter().any(|e| e.contract_id == *id),
            "metadata for unknown contract_id {id}"
        );
    }
}
