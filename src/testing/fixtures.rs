// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Centralized fixture-path resolution for the crate's test infrastructure.
//!
//! Single source of truth for locating test models, catalog paths, vendor
//! mirrors, goldens, and the C++ render binary. All resolution is relative to
//! this crate's manifest directory (`CARGO_MANIFEST_DIR`). Optional third-party
//! trees are never required: callers should treat a missing path as SKIP.
//!
//! ## Model basename search (`model_path`)
//!
//! 1. `$NAM_MODELS_DIR/{name}`
//! 2. `$NAM_THIRD_PARTY_DIR/community_models/{name}`
//! 3. `tests/fixtures/models-nondist/{name}`
//! 4. `third-party/community_models/{name}`
//! 5. `tests/fixtures/models/{name}` (default, may be absent)
//!
//! ## Packaged crate
//!
//! `tests/` and `third-party/` are not part of the published package. A
//! consumer must supply fixture roots through `NAM_MODELS_DIR` and/or
//! `NAM_THIRD_PARTY_DIR` (vendor mirrors may be redirected with
//! `NAM_CORE_DIR`/`NAM_PLUGIN_DIR` when regenerating or cross-checking
//! fixtures), or pass absolute paths. Absent optional assets are treated as
//! SKIP; required ones fail with [`MissingModelFixture`] instead of handing
//! back a non-existent path.

use std::fmt;
use std::path::{Path, PathBuf};

use crate::loader::loaded_model_pair::{DEFAULT_INPUT_LEVEL_DBU, DEFAULT_LOUDNESS_DB};

/// Crate manifest directory (`CARGO_MANIFEST_DIR`).
pub fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Returns the root directory of all test fixtures.
///
/// Path: `{manifest}/tests/fixtures/`
pub fn fixture_dir() -> PathBuf {
    manifest_dir().join("tests/fixtures")
}

/// Repo-local third-party base (gitignored).
///
/// Override with `NAM_THIRD_PARTY_DIR`. Default: `{manifest}/third-party`.
pub fn third_party_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("NAM_THIRD_PARTY_DIR") {
        let p = PathBuf::from(dir);
        if !p.as_os_str().is_empty() {
            return p;
        }
    }
    manifest_dir().join("third-party")
}

/// NeuralAmpModelerCore vendor mirror directory.
///
/// Override with `NAM_CORE_DIR`. Default: `{third_party}/NeuralAmpModelerCore`.
pub fn nam_core_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("NAM_CORE_DIR") {
        let p = PathBuf::from(dir);
        if !p.as_os_str().is_empty() {
            return p;
        }
    }
    third_party_dir().join("NeuralAmpModelerCore")
}

/// NeuralAmpModelerPlugin vendor mirror directory.
///
/// Override with `NAM_PLUGIN_DIR`. Default: `{third_party}/NeuralAmpModelerPlugin`.
pub fn nam_plugin_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("NAM_PLUGIN_DIR") {
        let p = PathBuf::from(dir);
        if !p.as_os_str().is_empty() {
            return p;
        }
    }
    third_party_dir().join("NeuralAmpModelerPlugin")
}

/// Optional community / non-distributable model archive directory.
///
/// Default: `{third_party}/community_models` (often a symlink).
pub fn community_models_dir() -> PathBuf {
    third_party_dir().join("community_models")
}

/// Resolves the directory for non-distributable / community models.
///
/// Search order:
/// 1. `tests/fixtures/models-nondist` under the manifest dir (if exists)
/// 2. [`community_models_dir`] (if exists)
///
/// Returns `None` if neither directory exists on disk.
pub fn nondist_models_dir() -> Option<PathBuf> {
    let manifest = manifest_dir();
    let nondist = manifest.join("tests/fixtures/models-nondist");
    if nondist.is_dir() {
        return Some(nondist);
    }
    let community = community_models_dir();
    if community.is_dir() {
        return Some(community);
    }
    None
}

/// Resolves a path string relative to the crate manifest when present on disk.
///
/// Used for catalog `canonical_path` / `aliases` entries such as
/// `tests/fixtures/models/….nam` or `third-party/community_models/….nam`.
/// Returns `None` when the file is absent (caller should SKIP).
pub fn resolve_repo_path(path_str: &str) -> Option<PathBuf> {
    let p = Path::new(path_str);
    if p.is_absolute() {
        return p.exists().then(|| p.to_path_buf());
    }
    let cand = manifest_dir().join(p);
    cand.exists().then_some(cand)
}

/// Resolves the path to a test model file by basename.
///
/// Search order:
/// 1. `$NAM_MODELS_DIR/{name}`
/// 2. `$NAM_THIRD_PARTY_DIR/community_models/{name}` (via [`third_party_dir`])
/// 3. `tests/fixtures/models-nondist/{name}`
/// 4. `third-party/community_models/{name}`
/// 5. `tests/fixtures/models/{name}` (default return even if missing)
pub fn model_path(name: &str) -> PathBuf {
    if let Ok(dir) = std::env::var("NAM_MODELS_DIR") {
        let p = PathBuf::from(&dir).join(name);
        if p.exists() {
            return p;
        }
    }

    let community = community_models_dir().join(name);
    if community.exists() {
        return community;
    }

    let manifest = manifest_dir();
    let nondist = manifest.join("tests/fixtures/models-nondist").join(name);
    if nondist.exists() {
        return nondist;
    }

    manifest.join("tests/fixtures/models").join(name)
}

/// Returns the path to the models subdirectory under fixtures.
///
/// Path: `{manifest}/tests/fixtures/models/`
pub fn models_dir() -> PathBuf {
    manifest_dir().join("tests/fixtures/models")
}

/// Checks whether a named model fixture exists in any of the search locations.
pub fn has_model(name: &str) -> bool {
    model_path(name).exists()
}

/// Returns the canonical path for a golden binary fixture.
///
/// Path: `{manifest}/tests/fixtures/{name}`
pub fn golden_path(name: &str) -> PathBuf {
    fixture_dir().join(name)
}

/// Returns the path to the stress-signal WAV directory.
///
/// Path: `{manifest}/tests/fixtures/`
pub fn stress_signal_path(name: &str) -> PathBuf {
    fixture_dir().join(name)
}

/// Locates an existing compiled NAMCore C++ `render` executable if present.
///
/// Search order under `{manifest}/build/namcore_render/` (probing both plain
/// executable names and `.exe` on Windows):
/// 1. `tools/render`, `tools/Release/render`, `tools/Debug/render`
/// 2. `Release/render`, `Debug/render`, `render`
/// 3. Any direct subdirectory `<dir>/render` or `<dir>/Release/render`
#[must_use]
pub fn find_namcore_render_bin() -> Option<PathBuf> {
    let build_dir = manifest_dir().join("build/namcore_render");
    let candidate_rel = [
        "tools/render",
        "tools/Release/render",
        "tools/Debug/render",
        "Release/render",
        "Debug/render",
        "render",
    ];

    let probe = |base: PathBuf| -> Option<PathBuf> {
        #[cfg(windows)]
        {
            let exe = base.with_extension("exe");
            if exe.is_file() {
                return Some(exe);
            }
        }
        if base.is_file() { Some(base) } else { None }
    };

    for rel in candidate_rel {
        if let Some(found) = probe(build_dir.join(rel)) {
            return Some(found);
        }
    }

    if let Ok(entries) = std::fs::read_dir(&build_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                for sub in ["render", "Release/render", "Debug/render"] {
                    if let Some(found) = probe(p.join(sub)) {
                        return Some(found);
                    }
                }
            }
        }
    }

    None
}

/// Returns the path to the NAMCore C++ render binary built from source.
///
/// Delegates to [`find_namcore_render_bin`] and falls back to the canonical
/// `{manifest}/build/namcore_render/tools/render` path when not yet built
/// (callers should verify existence with `Path::exists()`).
pub fn render_bin_path() -> PathBuf {
    find_namcore_render_bin()
        .unwrap_or_else(|| manifest_dir().join("build/namcore_render/tools/render"))
}

/// Computes calibration multipliers from a NAM model JSON file.
///
/// Reads `metadata.loudness` and `metadata.input_level_dbu` from the JSON,
/// computes dB adjustments against internal defaults, and converts to linear
/// multipliers via the gain LUT, mirroring the production loader pipeline
/// (see `loader/build.rs`).
///
/// Returns `(input_mult_adj, output_mult_adj)` where:
/// - `input_mult_adj` scales the input signal before the model
/// - `output_mult_adj` scales the output signal after the model
///
/// This is the documented recomputation path for parity testing: it uses the
/// same `db_to_linear_fast` polynomial as the production loader, so residuals
/// reflect only DSP divergence, not LUT-vs-exact mismatch.
pub fn calibration_multipliers_from_model_json(model_json_path: &Path) -> (f32, f32) {
    let file =
        std::fs::File::open(model_json_path).expect("Failed to open model JSON for calibration");
    let reader = std::io::BufReader::new(file);
    let model_data: serde_json::Value =
        serde_json::from_reader(reader).expect("Failed to parse model JSON for calibration");

    let metadata = model_data.get("metadata");

    let loudness = metadata
        .and_then(|m| m.get("loudness"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(DEFAULT_LOUDNESS_DB);

    let input_level_dbu = metadata
        .and_then(|m| m.get("input_level_dbu"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(DEFAULT_INPUT_LEVEL_DBU);

    let input_db_adj = DEFAULT_INPUT_LEVEL_DBU - input_level_dbu;
    let output_db_adj = DEFAULT_LOUDNESS_DB - loudness;

    let input_mult_adj = crate::math::dsp::gain_lut::db_to_linear_fast(input_db_adj);
    let output_mult_adj = crate::math::dsp::gain_lut::db_to_linear_fast(output_db_adj);

    (input_mult_adj, output_mult_adj)
}

/// Error returned by [`require_model_path`] when a required model fixture is
/// absent from every search location.
///
/// Published crates ship without the test assets, so this makes the failure
/// explicit and actionable instead of handing back a non-existent path the
/// caller might mistake for a valid fixture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingModelFixture {
    /// Requested model basename.
    pub name: String,
    /// Resolved path that does not exist on disk.
    pub resolved: PathBuf,
}

impl fmt::Display for MissingModelFixture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "required model fixture '{}' not found (resolved: {}); the published crate ships \
             without test assets — point NAM_MODELS_DIR (or \
             NAM_THIRD_PARTY_DIR/community_models) at a directory that contains it",
            self.name,
            self.resolved.display()
        )
    }
}

impl std::error::Error for MissingModelFixture {}

/// Resolves a model fixture path and fails loudly when it is absent.
///
/// Unlike [`model_path`] — which always returns a candidate path so callers can
/// SKIP on absence — this returns a typed [`MissingModelFixture`] naming the
/// resolved path and the environment override that would satisfy the request.
/// Use it where a missing fixture must be a hard, legible error rather than a
/// silent non-existent path.
pub fn require_model_path(name: &str) -> Result<PathBuf, MissingModelFixture> {
    let resolved = model_path(name);
    if resolved.exists() {
        Ok(resolved)
    } else {
        Err(MissingModelFixture {
            name: name.to_string(),
            resolved,
        })
    }
}

#[cfg(test)]
#[path = "fixtures_test.rs"]
mod fixtures_test;
