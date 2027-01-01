// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Strict fail-closed CLI flag parsing and error exit helpers.

use std::collections::HashMap;

pub(crate) use nam_qa::cli::{Flags, HELP_REQUEST, required, run_error};

/// Parses `--flag value` pairs; only `allowed` flags are accepted. Flags in
/// `boolean` are valueless switches (stored as `"true"`). A `-h`/`--help`
/// request surfaces as [`HELP_REQUEST`].
pub(crate) fn parse_flags(
    args: &[String],
    allowed: &[&str],
    boolean: &[&str],
) -> Result<Flags, String> {
    let mut map = HashMap::new();
    let mut iter = args.iter();
    while let Some(flag) = iter.next() {
        if flag == "-h" || flag == "--help" {
            return Err(HELP_REQUEST.to_string());
        }
        let Some(name) = flag.strip_prefix("--") else {
            return Err(format!("{flag}: expected a --flag"));
        };
        if name.is_empty() {
            return Err(format!("{flag}: expected a flag name"));
        }
        if !allowed.contains(&name) {
            return Err(format!("unknown flag: --{name}"));
        }
        if boolean.contains(&name) {
            map.insert(name.to_string(), "true".to_string());
            continue;
        }
        let value = iter
            .next()
            .ok_or_else(|| format!("--{name} requires a value"))?;
        map.insert(name.to_string(), value.clone());
    }
    Ok(Flags::new(map))
}

/// Exits 2 with a usage message (fail-closed CLI contract).
pub(crate) fn usage_error(context: &str, message: &str) -> ! {
    nam_qa::cli::usage_error_for("nam_quality", context, message)
}

/// Parses a non-negative integer flag value.
pub(crate) fn parse_u32(flags: &Flags, name: &str, context: &str) -> u32 {
    nam_qa::cli::parse_u32_for("nam_quality", flags, name, context)
}
