// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Typed outcome of one `rt_jitter` run.
//!
//! The jitter test records exactly one state per run in
//! `target/logs/rt-jitter-state-<NAM_RUN_ID>.json`; `tests-long.sh` reads it
//! through `nam_long_receipt jitter-state` instead of grepping human output.
//! A missing, unparsable or foreign-run file is never a measurement.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Outcome of a jitter run, scoped to one `NAM_RUN_ID`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum JitterRunState {
    /// At least one block was measured; `blocks` is positive by construction.
    Measured {
        /// Number of measured blocks, always positive.
        blocks: u64,
    },
    /// The run was legitimately not measured (capability or precondition).
    NotMeasured {
        /// Machine-readable cause of the legitimate gap.
        reason: String,
    },
    /// The run hit an error after starting; it must never count as a gap.
    Error {
        /// Machine-readable cause of the failure.
        reason: String,
    },
}

/// On-disk document: the outcome plus the run it belongs to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JitterRunRecord {
    /// `NAM_RUN_ID` of the invocation that produced the outcome.
    pub run_id: String,
    /// Typed outcome, flattened next to `run_id`.
    #[serde(flatten)]
    pub outcome: JitterRunState,
}

/// Canonical state path for `run_id`, relative to the package root.
pub fn jitter_state_path(run_id: &str) -> PathBuf {
    PathBuf::from(format!("target/logs/rt-jitter-state-{run_id}.json"))
}

/// Writes the record through a sibling temporary file and a rename, so a
/// reader never observes a partial document.
pub fn write_jitter_state(run_id: &str, outcome: &JitterRunState) -> io::Result<()> {
    if run_id.is_empty()
        || !run_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid run id",
        ));
    }
    let record = JitterRunRecord {
        run_id: run_id.to_string(),
        outcome: outcome.clone(),
    };
    let text = serde_json::to_string(&record).map_err(io::Error::other)?;
    let path = jitter_state_path(run_id);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, format!("{text}\n"))?;
    fs::rename(&tmp, &path)
}

/// Failure to read or validate a jitter state record.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum JitterStateReadError {
    /// The state file could not be read.
    #[error("unreadable state: {source}")]
    Unreadable {
        /// Underlying filesystem error.
        #[source]
        source: io::Error,
    },
    /// The state file is not a valid jitter record.
    #[error("invalid state document: {source}")]
    InvalidDocument {
        /// Underlying JSON parse error.
        #[source]
        source: serde_json::Error,
    },
    /// The record belongs to a different `NAM_RUN_ID`.
    #[error("run id mismatch: file={file} expected={expected}")]
    RunIdMismatch {
        /// Run id stored in the file.
        file: String,
        /// Run id the caller expected.
        expected: String,
    },
    /// A measured record claims zero blocks.
    #[error("measured state with zero blocks")]
    ZeroBlocks,
}

/// Reads and validates the record of `run_id`; any absence, parse failure or
/// run-id mismatch is an error.
pub fn read_jitter_state(
    path: &Path,
    run_id: &str,
) -> Result<JitterRunState, JitterStateReadError> {
    let text =
        fs::read_to_string(path).map_err(|source| JitterStateReadError::Unreadable { source })?;
    let record: JitterRunRecord = serde_json::from_str(&text)
        .map_err(|source| JitterStateReadError::InvalidDocument { source })?;
    if record.run_id != run_id {
        return Err(JitterStateReadError::RunIdMismatch {
            file: record.run_id,
            expected: run_id.to_string(),
        });
    }
    match &record.outcome {
        JitterRunState::Measured { blocks } if *blocks == 0 => {
            Err(JitterStateReadError::ZeroBlocks)
        }
        _ => Ok(record.outcome),
    }
}
