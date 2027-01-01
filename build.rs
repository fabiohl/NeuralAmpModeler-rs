// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
//
// Fix + permanent regression guard for an ELF symbol-interposition hang —
// see docs/postmortem-libm-symbol-interposition.md and
// .cargo/hide-libm-shadow.map for the full, GDB-verified root-cause
// analysis. Some part of the dependency graph pulls in libm-shaped
// fallback symbols (`log10f`, `atan2f`, `acosf`, ...) that end up compiled
// into the final binary with GLOBAL (exported) visibility and the same C
// name as the real functions in the system's `libm.so.6`. Under standard
// ELF symbol interposition rules, `ld.so` then resolves calls to those
// names back to our own binary instead of the real dynamic library,
// forming a self-referential `trampoline -> PLT -> GOT -> trampoline`
// infinite loop (zero computation, zero syscalls — exactly the observed
// hang).
//
// The fix: force every standard libm C symbol name to `local` binding via
// a linker version script, applied only to this crate's own link targets
// (not to dependency build-script helper binaries, which is why this is
// done here via `cargo:rustc-link-arg` rather than as a blanket
// `[build] rustflags` entry in `.cargo/config.toml` — see the comment
// there for why that approach failed).
fn main() {
    emit_avx512_cfg();

    // Declare the docs.rs switch before the early return so Cargo invalidates a
    // cached build-script run when DOCS_RS changes. Declaring it after the
    // return meant a cached docs build could keep the non-docs configuration
    // (and vice versa) until something else forced a rerun.
    println!("cargo:rerun-if-env-changed=DOCS_RS");

    if env_flag_enabled("DOCS_RS") {
        return;
    }

    println!("cargo:rerun-if-env-changed=CARGO_PRIMARY_PACKAGE");
    println!("cargo:rerun-if-changed=.cargo/hide-libm-shadow.map");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    let is_linux_elf = target_os == "linux" && target_env == "gnu";

    if target_arch == "x86_64" {
        check_x86_64_v3();
    }

    if is_linux_elf {
        let manifest_dir = env!("CARGO_MANIFEST_DIR");
        println!("cargo:rustc-link-arg=-Wl,--undefined-version");
        println!(
            "cargo:rustc-link-arg=-Wl,--version-script={manifest_dir}/.cargo/hide-libm-shadow.map"
        );
    }
}

/// Emits `nam_avx512` only when the `avx512` feature is enabled for an x86_64
/// target. The AVX-512 modules, tests, and benchmarks gate on this cfg, so
/// aarch64 `--all-features` and documentation builds (docs.rs `all-features`)
/// compile without them. Runs before the `DOCS_RS` early return so docs.rs
/// builds see the same gate.
fn emit_avx512_cfg() {
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_AVX512");
    let x86_64 = std::env::var("CARGO_CFG_TARGET_ARCH").is_ok_and(|arch| arch == "x86_64");
    if x86_64 && std::env::var_os("CARGO_FEATURE_AVX512").is_some() {
        println!("cargo:rustc-cfg=nam_avx512");
    }
}

/// Fails the build when an x86_64 target is compiled without the full
/// x86-64-v3 feature set (the AVX2/FMA kernels are selected at compile time).
fn check_x86_64_v3() {
    let target_feature = std::env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let features: Vec<&str> = target_feature.split(',').collect();

    let required_v3_features = [
        "avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "lzcnt", "movbe",
    ];

    let missing_features: Vec<&str> = required_v3_features
        .iter()
        .copied()
        .filter(|&req| !features.iter().any(|f| f.trim() == req))
        .collect();

    if !missing_features.is_empty() {
        let missing_str = missing_features.join(", ");
        let primary = is_primary_build();
        let role_id = if primary { "primary" } else { "dependency" };
        write_contract(&[
            ("schema", "1"),
            ("status", "reject"),
            ("code", "x86-64-v3-missing"),
            ("role", role_id),
            ("missing", &missing_str),
            ("detected", &target_feature),
        ]);
        // Cargo renders each `cargo:warning=` as a separate one-line warning:
        // `\n` escapes inside a value are not expanded and real newlines are
        // dropped by the line-based stdout parser, so the multi-line fix is
        // emitted as one warning per line. The `.cargo/config.toml` snippet
        // mirrors README.md verbatim so consumers can copy it as-is.
        let role = if primary {
            "NeuralAmpModeler-rs requires full x86-64-v3 target support."
        } else {
            "NeuralAmpModeler-rs is compiled as a dependency and requires full x86-64-v3 target support."
        };
        let mut msg_lines = vec![
            format!("NAM_CONTRACT code=x86-64-v3-missing role={role_id}"),
            role.to_string(),
            format!("Missing required feature(s): {missing_str} (detected: {target_feature})."),
            "Set RUSTFLAGS=\"-Ctarget-cpu=x86-64-v3\" to compile, or add the \
             following snippet to the .cargo/config.toml of your APPLICATION \
             (Cargo never propagates a dependency's RUSTFLAGS downstream):"
                .to_string(),
            "[target.'cfg(target_arch = \"x86_64\")']".to_string(),
            "rustflags = [\"-Ctarget-cpu=x86-64-v3\"]".to_string(),
            "To build documentation only without target flags, prefix cargo doc with DOCS_RS=1."
                .to_string(),
        ];
        if !primary {
            msg_lines
                .push("See README.md, section \"SIMD Baseline per Architecture\".".to_string());
        }
        for line in msg_lines {
            println!("cargo:warning={line}");
        }
        std::process::exit(1);
    } else if let Ok(out_dir) = std::env::var("OUT_DIR") {
        let _ = std::fs::remove_file(std::path::Path::new(&out_dir).join("nam-contract.txt"));
    }
}

/// Writes the structured rejection artifact consumed by `utils/consumer-smoke.sh`.
///
/// Cargo does not emit `build-script-executed` (and therefore no `out_dir`)
/// when a build script fails, so the smoke locates this file under the fresh,
/// isolated consumer target directory instead of grepping the human build log.
/// The format is intentionally stable and line-oriented: one `key=value` pair
/// per line. A write failure leaves the build failing (the smoke then reports a
/// missing contract artifact), so this path can never turn a rejection green.
fn write_contract(fields: &[(&str, &str)]) {
    let Ok(out_dir) = std::env::var("OUT_DIR") else {
        println!("cargo:warning=build.rs: cannot resolve OUT_DIR for the contract artifact");
        return;
    };
    let path = std::path::Path::new(&out_dir).join("nam-contract.txt");
    let mut body = String::new();
    for (key, value) in fields {
        body.push_str(key);
        body.push('=');
        body.push_str(value);
        body.push('\n');
    }
    if let Err(e) = std::fs::write(&path, body) {
        println!(
            "cargo:warning=build.rs: cannot write contract artifact {}: {e}",
            path.display()
        );
    }
}

/// Normalizes boolean environment flags (`1`/`true` enable; empty/`0`/`false` disable).
fn env_flag_enabled(name: &str) -> bool {
    std::env::var(name).is_ok_and(|value| {
        let trimmed = value.trim();
        trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
    })
}

/// Returns true when this package is the build root (the repository itself),
/// rather than a dependency compiled on behalf of a consumer.
fn is_primary_build() -> bool {
    if std::env::var_os("CARGO_PRIMARY_PACKAGE").is_some() {
        return true;
    }
    let (Some(manifest_dir), Some(out_dir)) = (
        std::env::var_os("CARGO_MANIFEST_DIR"),
        std::env::var_os("OUT_DIR"),
    ) else {
        return false;
    };
    std::path::Path::new(&out_dir).starts_with(std::path::Path::new(&manifest_dir).join("target"))
}
