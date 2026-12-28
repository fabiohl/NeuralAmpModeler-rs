// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! `nam_quality` — the JSON-only quality gate engine.
//!
//! `utils/quality-dashboard.sh` delegates all phase execution and contract
//! interpretation to this binary (`cmd_dashboard`); there is **no** ASCII
//! contract loader and no `jq` anywhere in the pipeline. The contract authority
//! is `docs/quality-contract_x86_zen3_laptop.json`.
//!
//! Subcommands:
//! - `dashboard`: orchestrate the fidelity/latency verification phases cleanly
//!   without a separate bash harness.
//! - `ingest`: merge the dashboard artifacts (phase receipt, fidelity metrics
//!   JSONL, latency JSONL) into one fail-closed verify report (JSONL); `verify`
//!   consumes the result.
//! - `verify --contract <path> --report <path>`: compare the ingested report
//!   against the baseline contract and print the verdict lines
//!   (`PROVENANCE: OK/FAIL/NOT_RUN`, `FIDELITY: OK/FAIL/NOT_VERIFIED`,
//!   `PERFORMANCE: OK/FAIL/NOT_VERIFIED`, `CONTRACT VIOLATED`). Exit 0 only when
//!   both domains pass and no oracle review is pending.
//! - `receipt append`: append one serialized phase receipt record (serde JSONL).
//! - `save --contract <path> --receipt <path>`: transactional promotion of a
//!   validated contract JSON (temp file + atomic rename). Refuses when a
//!   fidelity phase FAILed or the provenance phase failed — the performance
//!   domain never blocks saving (`NOT_VERIFIED` performance must not block).
//!
//! Fail-closed CLI contract:
//! - exit 0: success;
//! - exit 1: run-time failure (unreadable input, invalid contract/report,
//!   violated gate, refused save);
//! - exit 2: usage error (unknown subcommand, unknown flag, missing required
//!   flag/value, malformed flag value). `--save`/`--check`-style entry points
//!   must therefore validate their path arguments.
//!
//! Defined in the workspace `nam-qa` package (`tools/qa/`, `publish = false`).

mod cli;
mod dashboard;
mod ingest;
mod receipt;
mod reconcile;
mod save;
mod third_party;
mod verify;

use std::env;
use std::process::exit;

use dashboard::cmd_dashboard;
use ingest::cmd_ingest;
use receipt::cmd_receipt;
use reconcile::cmd_reconcile;
use save::cmd_save;
use verify::{cmd_classify, cmd_render, cmd_verify};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("missing subcommand");
        print_help();
        exit(2);
    }
    match args[0].as_str() {
        "-h" | "--help" => {
            print_help();
            exit(0);
        }
        "dashboard" => cmd_dashboard(&args[1..]),
        "ingest" => cmd_ingest(&args[1..]),
        "verify" => cmd_verify(&args[1..]),
        "render" => cmd_render(&args[1..]),
        "classify" => cmd_classify(&args[1..]),
        "receipt" => cmd_receipt(&args[1..]),
        "reconcile" => cmd_reconcile(&args[1..]),
        "save" => cmd_save(&args[1..]),
        other => {
            eprintln!("unknown subcommand: {other}");
            print_help();
            exit(2);
        }
    }
}

fn print_help() {
    println!("NeuralAmpModeler-rs Quality Gate");
    println!();
    println!("The JSON-only verify engine: contracts come from");
    println!(
        "docs/quality-contract_x86_zen3_laptop.json; reports are JSONL. No ASCII loader, no jq."
    );
    println!();
    println!("Usage:");
    println!(
        "  nam_quality dashboard [--check [<contract>]] [--save [<contract>]] [--contract <path>]"
    );
    println!("                          [--fidelity-only] [--bench-core <core>]");
    println!("                          [--run-id <id>] [--log-dir <dir>] [--criterion-dir <dir>]");
    println!("                          [--ansi | --plain]");
    println!("  nam_quality ingest [--receipt <path>] [--metrics <path>] [--latency <path>]");
    println!("                          [--criterion-dir <path>] [--bench-constants-env <path>]");
    println!("                          [--contract <path>] [--out <path>]");
    println!("  nam_quality verify --contract <path> --report <path> [--fidelity-only]");
    println!("  nam_quality render --report <path> [--ansi | --plain]");
    println!("  nam_quality classify --status <STATUS> --reason <text>");
    println!("  nam_quality receipt append --phase-id <id> --status <STATUS> --out <path>");
    println!("                          [--exit-code <n>] [--observed-records <n>]");
    println!("                          [--expected-records <n>] [--reason <text>]");
    println!("                          [--run-id <id>]");
    println!("  nam_quality reconcile --run-id <id> --receipt <path> [--report <path>]");
    println!("  nam_quality save --contract <path> --receipt <path>");
    println!("  nam_quality --help");
    println!();
    println!("Exit codes: 0 success, 1 run-time failure (gate violated, unreadable input,");
    println!("refused save), 2 usage error (unknown subcommand/flag, missing argument).");
}
