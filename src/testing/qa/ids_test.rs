// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::*;

/// The constructor carries the report metadata that used to live in a
/// separate lookup table, so the accessors return the values it was given.
#[test]
fn rt_bench_entry_constructor_keeps_report_metadata() {
    const ENTRY: RtBenchEntry =
        RtBenchEntry::new("RT_Example", "RT_Example", None, "Example", true);
    assert_eq!(ENTRY.bench_label, "RT_Example");
    assert_eq!(ENTRY.contract_id, "RT_Example");
    assert_eq!(ENTRY.fixture, None);
    assert_eq!(ENTRY.display_label(), "Example");
    assert!(ENTRY.is_micro_batch());
}

/// Every table entry must carry a non-empty display label, and contract ids must be unique.
#[test]
fn rt_bench_table_entries_have_labels_and_unique_contract_ids() {
    let mut seen = std::collections::BTreeSet::new();
    for entry in RT_BENCH_TABLE {
        assert!(
            !entry.display_label().is_empty(),
            "empty label for {}",
            entry.contract_id
        );
        assert!(
            seen.insert(entry.contract_id),
            "duplicate contract_id {}",
            entry.contract_id
        );
    }
    assert_eq!(seen.len(), RT_BENCH_TABLE.len());
}
