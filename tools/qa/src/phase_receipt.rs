// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Shared phase-receipt JSONL schema and atomic append helpers for `nam-qa`.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;

use serde::Serialize;

/// Status values accepted by `receipt append` (byte-compatible across `nam_quality`
/// and `nam_perf_gate`).
pub const RECEIPT_STATUSES: [&str; 6] = [
    "PASS",
    "FAIL",
    "SKIP_CAPABILITY",
    "SKIP_OPTIONAL_FIXTURE",
    "NOT_RUN",
    "NOT_VERIFIED",
];

/// Phase receipt record — serde serializes fields in declaration order:
/// `phase_id, status, exit_code, observed_records, expected_records, reason, run_id`.
#[derive(Debug, Serialize)]
pub struct PhaseReceiptRecord<'a> {
    /// Phase identifier.
    pub phase_id: &'a str,
    /// Phase verdict status.
    pub status: &'a str,
    /// Process exit code associated with the phase.
    pub exit_code: u32,
    /// Observed record count.
    pub observed_records: u32,
    /// Expected record count.
    pub expected_records: u32,
    /// Human-readable reason or detail string.
    pub reason: &'a str,
    /// Run identifier linking records from one invocation.
    pub run_id: &'a str,
}

/// Appends one line followed by `\n`, creating parent directories as needed.
pub fn append_line(out: &str, line: &str) -> io::Result<()> {
    if let Some(parent) = Path::new(out).parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut file = OpenOptions::new().create(true).append(true).open(out)?;
    file.write_all(line.as_bytes())?;
    file.write_all(b"\n")
}

/// Publishes `records` as one block: a single write on an append-mode handle
/// followed by `sync_data`, rolling back to the previous file length on failure.
pub fn append_phase_receipts(out: &str, records: &[PhaseReceiptRecord<'_>]) -> io::Result<()> {
    let mut block = String::new();
    for record in records {
        block.push_str(&serde_json::to_string(record).map_err(io::Error::other)?);
        block.push('\n');
    }
    if let Some(parent) = Path::new(out).parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut file = OpenOptions::new().create(true).append(true).open(out)?;
    let before = file.metadata()?.len();
    let written = file
        .write_all(block.as_bytes())
        .and_then(|()| file.sync_data());
    if let Err(source) = written {
        return match file.set_len(before) {
            Ok(()) => Err(source),
            Err(rb) => Err(io::Error::other(format!("{source}; rollback failed: {rb}"))),
        };
    }
    Ok(())
}

/// Appends a single phase receipt record atomically.
#[expect(
    clippy::too_many_arguments,
    reason = "matches flat JSONL receipt schema columns"
)]
pub fn append_phase_receipt(
    out: &str,
    phase_id: &str,
    status: &str,
    exit_code: u32,
    observed_records: u32,
    expected_records: u32,
    reason: &str,
    run_id: &str,
) -> io::Result<()> {
    let record = PhaseReceiptRecord {
        phase_id,
        status,
        exit_code,
        observed_records,
        expected_records,
        reason,
        run_id,
    };
    append_phase_receipts(out, std::slice::from_ref(&record))
}
