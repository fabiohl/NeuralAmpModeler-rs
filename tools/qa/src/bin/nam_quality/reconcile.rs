// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! `nam_quality reconcile` — align the dashboard's `isa_parity_cross_isa`
//! phase with the remote SIMD gate receipt so the human verdict and the JSONL
//! report never disagree.
//!
//! Prints a single line `CROSS_ISA_RECONCILED=<cases>` when the receipt
//! reconciles for `--run-id`, or `CROSS_ISA_GAP=<reason>` otherwise. The exit
//! status is `0` for a typed verdict, including an absent receipt (a legitimate
//! gap). Usage errors exit `2`; an unreadable receipt, an unreadable, unparsable
//! or unwritable report exit `1` and must not be read as a gap. When `--report`
//! is provided, the reconciled report is written back in place.

use std::fs;
use std::process::exit;

use neural_amp_modeler_rs::testing::qa::cross_isa_reconcile::{
    reconcile_report_file, try_reconcile_cross_isa_receipt,
};

use crate::cli::{HELP_REQUEST, parse_flags, required, run_error, usage_error};

pub(crate) fn cmd_reconcile(args: &[String]) {
    let flags = match parse_flags(args, &["run-id", "receipt", "report"], &[]) {
        Ok(f) => f,
        Err(e) if e == HELP_REQUEST => {
            println!(
                "Usage: nam_quality reconcile --run-id <id> --receipt <path> [--report <path>]"
            );
            exit(0);
        }
        Err(e) => usage_error("reconcile", &e),
    };
    let run_id = match required(&flags, "run-id") {
        Ok(v) => v,
        Err(e) => usage_error("reconcile", &e),
    };
    let receipt = match required(&flags, "receipt") {
        Ok(v) => v,
        Err(e) => usage_error("reconcile", &e),
    };
    let receipt_path = std::path::Path::new(receipt);
    match fs::File::open(receipt_path) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => run_error(format!("cannot read receipt {receipt}: {e}")),
    }

    if let Some(report) = flags.get("report") {
        let report_path = std::path::Path::new(report);
        let lines = match reconcile_report_file(report_path, receipt_path, run_id) {
            Ok(lines) => lines,
            Err(e) => run_error(format!("cannot reconcile report {report}: {e}")),
        };
        let mut body = lines.join("\n");
        body.push('\n');
        if let Err(e) = fs::write(report_path, body) {
            run_error(format!("cannot write reconciled report {report}: {e}"));
        }
    }

    let recon = match try_reconcile_cross_isa_receipt(receipt_path, run_id) {
        Ok(recon) => recon,
        Err(e) => run_error(format!("cannot reconcile receipt {receipt}: {e}")),
    };
    if recon.reconciled {
        println!("CROSS_ISA_RECONCILED={}", recon.observed_cases);
    } else {
        let reason = recon.reason.as_deref().unwrap_or("unknown");
        println!("CROSS_ISA_GAP={reason}");
    }
}
