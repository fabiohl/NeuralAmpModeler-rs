// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Shared fail-closed CLI flag parsing and exit helpers for `nam-qa` binaries.

use std::collections::HashMap;
use std::process::exit;

/// Sentinel used internally to forward a `--help` request from flag parsers.
pub const HELP_REQUEST: &str = "__help__";

/// Parsed `--flag value` and boolean switch map.
pub struct Flags {
    map: HashMap<String, String>,
}

impl Flags {
    /// Creates a `Flags` wrapper around a parsed map.
    pub fn new(map: HashMap<String, String>) -> Self {
        Self { map }
    }

    /// Returns the raw value of `name`, if provided.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.map.get(name).map(String::as_str)
    }

    /// Returns `true` when boolean switch `name` was set to `"true"`.
    pub fn get_bool(&self, name: &str) -> bool {
        self.map.get(name).is_some_and(|v| v == "true")
    }
}

/// Exits 2 with a usage message and help hint for `binary`.
pub fn usage_error_for(binary: &str, context: &str, message: &str) -> ! {
    eprintln!("{context}: {message}");
    eprintln!("Run `{binary} --help` for usage.");
    exit(2);
}

/// Exits 1 with an `ERROR:` line (fail-closed run-time contract).
pub fn run_error(message: String) -> ! {
    eprintln!("ERROR: {message}");
    exit(1);
}

/// Returns the value of required flag `name`, or an error message if missing.
pub fn required<'a>(flags: &'a Flags, name: &str) -> Result<&'a str, String> {
    flags
        .get(name)
        .ok_or_else(|| format!("missing required flag --{name}"))
}

/// Parses a non-negative integer flag value from the first non-empty trimmed line.
pub fn parse_u32_for(binary: &str, flags: &Flags, name: &str, context: &str) -> u32 {
    match flags.get(name) {
        None => 0,
        Some(v) => {
            let first_line = v
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .unwrap_or("");
            match first_line.parse() {
                Ok(n) => n,
                Err(_) => usage_error_for(
                    binary,
                    context,
                    &format!("--{name} must be a non-negative integer (got '{first_line}')"),
                ),
            }
        }
    }
}
