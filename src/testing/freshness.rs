// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Freshness verification for golden vectors and build artifacts.
//!
//! Centralizes the logic that used to live in `utils/_lib.sh::check_freshness`,
//! making it robust against shell locale/timestamp/portability differences.
//! Provides:
//!
//! - SHA-256 manifest verification against models, fixtures, and generators.
//! - Toolchain drift detection against `# TOOLCHAIN:` manifest annotations.
//! - mtime-based freshness check for source trees vs compiled artifacts.

use std::collections::HashSet;
use std::fmt;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::str::FromStr;
use std::time::SystemTime;

use sha2::{Digest, Sha256};

/// Gating mode for the freshness check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreshnessMode {
    /// Emit warnings but always succeed (exit 0).
    WarnOnly,
    /// Fail on artifact integrity issues; warn on generator drift.
    ArtifactsHard,
    /// Fail on artifact integrity or generator provenance drift (toolchain drift remains informational).
    HardFail,
}

/// Error returned when parsing an unrecognized freshness mode name.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown freshness mode: {0}")]
pub struct ParseFreshnessModeError(pub String);

impl FromStr for FreshnessMode {
    type Err = ParseFreshnessModeError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "warn-only" | "soft" => Ok(Self::WarnOnly),
            "artifacts-hard" => Ok(Self::ArtifactsHard),
            "hard-fail" => Ok(Self::HardFail),
            _ => Err(ParseFreshnessModeError(s.to_string())),
        }
    }
}

impl FreshnessMode {
    /// Whether generator drift is a hard failure.
    pub fn generator_hard(self) -> bool {
        matches!(self, Self::HardFail)
    }

    /// Whether artifact integrity issues are a hard failure.
    pub fn artifact_hard(self) -> bool {
        matches!(self, Self::ArtifactsHard | Self::HardFail)
    }
}

impl fmt::Display for FreshnessMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WarnOnly => write!(f, "warn-only"),
            Self::ArtifactsHard => write!(f, "artifacts-hard"),
            Self::HardFail => write!(f, "hard-fail"),
        }
    }
}

/// Machine-readable outcome classification for the freshness gate wrapper.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreshnessReason {
    /// No drift detected.
    Ok,
    /// Generator script drifted (fixture provenance changed).
    GeneratorDrift,
    /// At least one fixture/model hash changed.
    StaleFixtures,
    /// At least one expected fixture/golden is missing on disk.
    MissingFixtures,
    /// A model file exists outside the manifest registry.
    OrphanFixture,
    /// Any other failure.
    FreshnessFailed,
}

impl fmt::Display for FreshnessReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ok => write!(f, "OK"),
            Self::GeneratorDrift => write!(f, "GENERATOR_DRIFT"),
            Self::StaleFixtures => write!(f, "STALE_FIXTURES"),
            Self::MissingFixtures => write!(f, "MISSING_FIXTURES"),
            Self::OrphanFixture => write!(f, "ORPHAN_FIXTURE"),
            Self::FreshnessFailed => write!(f, "FRESHNESS_FAILED"),
        }
    }
}

/// Result of a freshness gate run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FreshnessOutcome {
    /// Fixture/golden files that were expected but not found on disk.
    pub missing: Vec<PathBuf>,
    /// Files whose SHA-256 no longer matches the manifest.
    pub stale: Vec<PathBuf>,
    /// `.nam` model files not registered in the manifest.
    pub orphans: Vec<PathBuf>,
    /// Generator scripts whose SHA-256 changed without valid attestation.
    pub generator_drift: Vec<PathBuf>,
    /// Generator scripts whose SHA-256 changed but are certified via `.golden_attest`.
    pub attested_generators: Vec<PathBuf>,
    /// Human-readable toolchain drift descriptions.
    pub toolchain_drift: Vec<String>,
    /// True when no artifact is missing, stale, or orphaned.
    pub artifact_integrity_ok: bool,
    /// True when no generator script drifted without valid attestation.
    pub generator_provenance_ok: bool,
    /// True when the toolchain fingerprint matches the manifest.
    pub toolchain_provenance_ok: bool,
    /// Canonical reason code for the bash wrapper.
    pub reason: FreshnessReason,
}

impl FreshnessOutcome {
    /// True when the gate passed in every actionable dimension (artifact integrity and generator provenance).
    ///
    /// Toolchain drift (e.g. host OS kernel minor updates) is informational and non-blocking,
    /// though still recorded in `toolchain_provenance_ok` and `toolchain_drift`.
    pub fn is_ok(&self) -> bool {
        self.artifact_integrity_ok && self.generator_provenance_ok
    }
}

/// An entry in `tests/fixtures/.golden_attest` certifying an audited generator change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoldenAttestation {
    /// SHA-256 of the generator script on disk when attested.
    pub generator: String,
    /// Author / identifier who reviewed and certified the change.
    pub author: String,
    /// ISO-8601 date of attestation.
    pub date: String,
    /// Command or change description.
    pub command: String,
    /// Target file scope (e.g. `utils/check-model.sh`).
    pub scope: Vec<String>,
    /// Optional justification / rationale.
    pub reason: Option<String>,
}

impl GoldenAttestation {
    /// Parse a single line of `key=value` pairs from `.golden_attest`.
    pub fn parse_line(line: &str) -> Option<Self> {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            return None;
        }

        let mut generator = None;
        let mut author = None;
        let mut date = None;
        let mut command = None;
        let mut scope = Vec::new();
        let mut reason = None;

        let mut current_key: Option<&str> = None;
        let mut in_quote = false;
        let mut current_token = String::new();
        let mut tokens = Vec::new();

        for ch in trimmed.chars() {
            if ch == '"' {
                in_quote = !in_quote;
            } else if ch.is_whitespace() && !in_quote {
                if !current_token.is_empty() {
                    tokens.push(current_token.clone());
                    current_token.clear();
                }
            } else {
                current_token.push(ch);
            }
        }
        if !current_token.is_empty() {
            tokens.push(current_token);
        }

        for token in tokens {
            if let Some((k, v)) = token.split_once('=') {
                let v = v.trim_matches('"');
                match k {
                    "generator" => generator = Some(v.to_lowercase()),
                    "author" => author = Some(v.to_string()),
                    "date" => date = Some(v.to_string()),
                    "command" => command = Some(v.to_string()),
                    "scope" => {
                        scope = v
                            .split(',')
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                            .collect();
                    }
                    "reason" => reason = Some(v.to_string()),
                    _ => {}
                }
                current_key = Some(match k {
                    "author" => "author",
                    "command" => "command",
                    "reason" => "reason",
                    _ => "",
                });
            } else if let Some(k) = current_key {
                match k {
                    "author" => {
                        if let Some(a) = author.as_mut() {
                            a.push(' ');
                            a.push_str(token.trim_matches('"'));
                        }
                    }
                    "command" => {
                        if let Some(c) = command.as_mut() {
                            c.push(' ');
                            c.push_str(token.trim_matches('"'));
                        }
                    }
                    "reason" => {
                        if let Some(r) = reason.as_mut() {
                            r.push(' ');
                            r.push_str(token.trim_matches('"'));
                        }
                    }
                    _ => {}
                }
            }
        }

        Some(Self {
            generator: generator?,
            author: author?,
            date: date?,
            command: command?,
            scope,
            reason,
        })
    }

    /// Check if this attestation certifies the given generator at `file_path` with `current_sha`.
    pub fn matches(&self, file_path: &str, current_sha: &str) -> bool {
        if !self.generator.eq_ignore_ascii_case(current_sha) {
            return false;
        }
        let norm_file = file_path.trim_start_matches("./");
        self.scope.iter().any(|s| {
            let norm_s = s.trim_start_matches("./");
            norm_s == norm_file
        })
    }
}

/// Load and parse all attestation records from `tests/fixtures/.golden_attest`.
pub fn load_attestations(fixtures_dir: &Path) -> Vec<GoldenAttestation> {
    let attest_path = fixtures_dir.join(".golden_attest");
    if !attest_path.exists() {
        return Vec::new();
    }
    let text = match fs::read_to_string(&attest_path) {
        Ok(t) => t,
        Err(_) => return Vec::new(),
    };
    text.lines()
        .filter_map(GoldenAttestation::parse_line)
        .collect()
}

/// Errors that can occur while running the freshness gate.
#[derive(Debug, thiserror::Error)]
pub enum FreshnessError {
    /// Freshness manifest is missing.
    #[error("freshness manifest not found: {0}")]
    ManifestNotFound(PathBuf),
    /// I/O error while reading a file or directory.
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    /// A non-comment manifest line has an unexpected number of fields.
    #[error("invalid manifest line {line}: {message}")]
    InvalidManifestLine {
        /// 1-based line number.
        line: usize,
        /// Human-readable explanation.
        message: String,
    },
}

/// Manifest filenames searched under `tests/fixtures/`, in priority order.
///
/// `.manifest.sha256` is the canonical name shared with the downstream sibling
/// repositories, which ship no engine golden entries; `.golden_manifest.sha256`
/// is this crate's own checked-in golden catalog and is retained so existing
/// callers keep resolving their manifest unchanged.
pub const MANIFEST_FILENAMES: [&str; 2] = [".manifest.sha256", ".golden_manifest.sha256"];

/// Run the SHA-256 freshness gate against the fixture manifest under `root`.
///
/// The manifest is resolved by searching [`MANIFEST_FILENAMES`] under
/// `tests/fixtures/`; the first candidate present on disk wins. The layout
/// expected under `root` mirrors the crate checkout:
///
/// - `tests/fixtures/{.manifest,.golden_manifest}.sha256` — the manifest.
/// - `tests/fixtures/models/*.nam` — model files.
/// - `tests/fixtures/*` — fixture/golden files.
///
/// Returns an error only for I/O or manifest parsing failures. Drift is reported
/// inside the returned [`FreshnessOutcome`].
pub fn check_freshness(
    root: impl AsRef<Path>,
    mode: FreshnessMode,
) -> Result<FreshnessOutcome, FreshnessError> {
    let root = root.as_ref();
    let fixtures_dir = root.join("tests/fixtures");
    let manifest_path = MANIFEST_FILENAMES
        .iter()
        .map(|name| fixtures_dir.join(name))
        .find(|p| p.exists())
        .unwrap_or_else(|| fixtures_dir.join(MANIFEST_FILENAMES[0]));

    if !manifest_path.exists() {
        return Err(FreshnessError::ManifestNotFound(manifest_path));
    }

    check_freshness_manifest(root, &manifest_path, mode)
}

/// Core freshness gate for an explicit, already-resolved `manifest_path`.
fn check_freshness_manifest(
    root: &Path,
    manifest_path: &Path,
    mode: FreshnessMode,
) -> Result<FreshnessOutcome, FreshnessError> {
    let models_dir = root.join("tests/fixtures/models");
    let fixtures_dir = root.join("tests/fixtures");

    let manifest_text = fs::read_to_string(manifest_path)?;
    let manifest_toolchain = ToolchainFingerprint::from_manifest(&manifest_text);
    let current_toolchain = ToolchainFingerprint::current();
    let toolchain_drift = manifest_toolchain.drift_against(&current_toolchain);
    let attestations = load_attestations(&fixtures_dir);

    let mut missing = Vec::new();
    let mut stale = Vec::new();
    let mut orphans = Vec::new();
    let mut raw_generators: Vec<(PathBuf, String, String)> = Vec::new();
    let mut registered_models: HashSet<String> = HashSet::new();

    enum Section {
        Catalog,
        Fixtures,
        Generators,
    }
    let mut section = Section::Catalog;

    for (line_no, line) in manifest_text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        if let Some(expected) = trimmed.strip_prefix("# EXPECTED:") {
            let expected_file = expected.trim();
            if !fixtures_dir.join(expected_file).exists() {
                missing.push(PathBuf::from(expected_file));
            }
            continue;
        }

        if let Some(model) = trimmed.strip_prefix("# MODEL-REGISTRY:") {
            registered_models.insert(model.trim().to_string());
            continue;
        }

        if trimmed.starts_with('#') {
            if trimmed.contains("FIXTURES") {
                section = Section::Fixtures;
            } else if trimmed.contains("GENERATORS") {
                section = Section::Generators;
            }
            continue;
        }

        let fields: Vec<&str> = trimmed.split_whitespace().collect();
        match section {
            Section::Catalog => {
                if fields.len() != 4 {
                    return Err(FreshnessError::InvalidManifestLine {
                        line: line_no + 1,
                        message: format!("expected 4 fields, got {}", fields.len()),
                    });
                }
                let expected_model_sha = fields[0].to_lowercase();
                let nam_file = fields[2];

                registered_models.insert(nam_file.to_string());

                let model_path = models_dir.join(nam_file);
                if model_path.exists() {
                    let current_sha = sha256_file(&model_path)?;
                    if current_sha != expected_model_sha {
                        stale.push(PathBuf::from(nam_file));
                    }
                }
            }
            Section::Fixtures => {
                if fields.len() != 2 {
                    return Err(FreshnessError::InvalidManifestLine {
                        line: line_no + 1,
                        message: format!("expected 2 fields, got {}", fields.len()),
                    });
                }
                let expected_sha = fields[0].to_lowercase();
                let file_path = fields[1];
                let fixture_path = fixtures_dir.join(file_path);
                if fixture_path.exists() {
                    let current_sha = sha256_file(&fixture_path)?;
                    if current_sha != expected_sha {
                        stale.push(PathBuf::from(file_path));
                    }
                } else {
                    missing.push(PathBuf::from(file_path));
                }
            }
            Section::Generators => {
                if fields.len() != 2 {
                    return Err(FreshnessError::InvalidManifestLine {
                        line: line_no + 1,
                        message: format!("expected 2 fields, got {}", fields.len()),
                    });
                }
                let expected_sha = fields[0].to_lowercase();
                let file_path = fields[1];
                let gen_path = root.join(file_path);
                if gen_path.exists() {
                    let current_sha = sha256_file(&gen_path)?;
                    raw_generators.push((PathBuf::from(file_path), expected_sha, current_sha));
                }
            }
        }
    }

    // Reverse-check: scan models/ for .nam files not registered in the manifest.
    if models_dir.is_dir() {
        for entry in fs::read_dir(&models_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("nam") {
                let name = path.file_name().unwrap().to_string_lossy().to_string();
                if !registered_models.contains(&name) {
                    orphans.push(PathBuf::from(name));
                }
            }
        }
    }

    let artifact_integrity_ok = missing.is_empty() && stale.is_empty() && orphans.is_empty();

    let mut generator_drift = Vec::new();
    let mut attested_generators = Vec::new();

    for (path, expected_sha, current_sha) in raw_generators {
        if current_sha != expected_sha {
            let file_str = path.to_string_lossy();
            if artifact_integrity_ok
                && attestations
                    .iter()
                    .any(|a| a.matches(&file_str, &current_sha))
            {
                attested_generators.push(path);
            } else {
                generator_drift.push(path);
            }
        }
    }

    let generator_provenance_ok = generator_drift.is_empty();
    let toolchain_provenance_ok = toolchain_drift.is_empty();

    let natural_reason = if !stale.is_empty() {
        FreshnessReason::StaleFixtures
    } else if !missing.is_empty() {
        FreshnessReason::MissingFixtures
    } else if !orphans.is_empty() {
        FreshnessReason::OrphanFixture
    } else if !generator_drift.is_empty() {
        FreshnessReason::GeneratorDrift
    } else {
        FreshnessReason::Ok
    };

    let should_fail = mode.artifact_hard() && !artifact_integrity_ok
        || mode.generator_hard() && !generator_provenance_ok;

    let reason = if should_fail {
        natural_reason
    } else if !generator_drift.is_empty() {
        FreshnessReason::GeneratorDrift
    } else {
        FreshnessReason::Ok
    };

    Ok(FreshnessOutcome {
        missing,
        stale,
        orphans,
        generator_drift,
        attested_generators,
        toolchain_drift,
        artifact_integrity_ok,
        generator_provenance_ok,
        toolchain_provenance_ok,
        reason,
    })
}

/// Compute the SHA-256 hex digest of a file, lower-case.
fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 8192];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// Toolchain fingerprint extracted from manifest comments or the current host.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ToolchainFingerprint {
    /// C++ compiler version string.
    pub cxx: Option<String>,
    /// CMake version string.
    pub cmake: Option<String>,
    /// GNU libc version string.
    pub glibc: Option<String>,
    /// Kernel release string.
    pub os: Option<String>,
    /// C++ compiler flags stored in the manifest (not compared).
    pub cxx_flags: Option<String>,
}

impl ToolchainFingerprint {
    /// Parse `# TOOLCHAIN:` annotations from the manifest text.
    pub fn from_manifest(text: &str) -> Self {
        let mut fp = Self::default();
        for line in text.lines() {
            let trimmed = line.trim();
            if let Some(v) = trimmed.strip_prefix("# TOOLCHAIN: cxx:") {
                fp.cxx = Some(v.trim().to_string());
            } else if let Some(v) = trimmed.strip_prefix("# TOOLCHAIN: cmake:") {
                fp.cmake = Some(v.trim().to_string());
            } else if let Some(v) = trimmed.strip_prefix("# TOOLCHAIN: glibc:") {
                fp.glibc = Some(v.trim().to_string());
            } else if let Some(v) = trimmed.strip_prefix("# TOOLCHAIN: os:") {
                fp.os = Some(v.trim().to_string());
            } else if let Some(v) = trimmed.strip_prefix("# TOOLCHAIN: cxx-flags:") {
                fp.cxx_flags = Some(v.trim().to_string());
            }
        }
        fp
    }

    /// Probe the current host for the same toolchain fields.
    pub fn current() -> Self {
        #[cfg(target_os = "linux")]
        let (glibc, os) = (
            first_line_of_command(&["ldd", "--version"])
                .or_else(|| first_line_of_command(&["getconf", "GNU_LIBC_VERSION"])),
            first_line_of_command(&["uname", "-r"]),
        );
        #[cfg(not(target_os = "linux"))]
        let (glibc, os) = (None, None);

        Self {
            cxx: first_line_of_command(&[cxx_compiler().as_str(), "--version"]),
            cmake: first_line_of_command(&["cmake", "--version"]),
            glibc,
            os,
            cxx_flags: None,
        }
    }

    /// Compare this manifest fingerprint against the current host.
    ///
    /// Returns a list of human-readable drift descriptions. Only fields present
    /// in the manifest are compared; missing manifest fields are ignored.
    pub fn drift_against(&self, current: &Self) -> Vec<String> {
        let mut drifts = Vec::new();
        if let (Some(manifest), Some(now)) = (&self.cxx, &current.cxx)
            && manifest != now
        {
            drifts.push(format!("compiler changed: manifest={manifest} now={now}"));
        }
        if let (Some(manifest), Some(now)) = (&self.cmake, &current.cmake)
            && manifest != now
        {
            drifts.push(format!("cmake changed: manifest={manifest} now={now}"));
        }
        if let (Some(manifest), Some(now)) = (&self.glibc, &current.glibc)
            && manifest != now
        {
            drifts.push(format!("glibc changed: manifest={manifest} now={now}"));
        }
        if let (Some(manifest), Some(now)) = (&self.os, &current.os)
            && manifest != now
        {
            drifts.push(format!("kernel changed: manifest={manifest} now={now}"));
        }
        drifts
    }
}

fn cxx_compiler() -> String {
    std::env::var("CXX").unwrap_or_else(|_| "g++".to_string())
}

fn first_line_of_command(parts: &[&str]) -> Option<String> {
    if parts.is_empty() {
        return None;
    }
    let output = Command::new(parts[0]).args(&parts[1..]).output().ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .next()
        .map(|s| s.trim().to_string())
}

/// Compare the newest modification time among `sources` against each existing
/// `artifact`, returning the paths of artifacts older than the newest source.
///
/// `sources` may be files or directories; directories are recursively scanned.
/// Non-existent artifacts are ignored. If no source exists, the result is
/// empty.
pub fn check_artifact_freshness_mtime(
    sources: &[impl AsRef<Path>],
    artifacts: &[impl AsRef<Path>],
) -> io::Result<Vec<PathBuf>> {
    let newest = newest_mtime(sources)?;
    let Some(newest) = newest else {
        return Ok(Vec::new());
    };

    let mut stale = Vec::new();
    for artifact in artifacts {
        let artifact = artifact.as_ref();
        if !artifact.exists() {
            continue;
        }
        if let Some(mtime) = mtime(artifact)?
            && mtime < newest
        {
            stale.push(artifact.to_path_buf());
        }
    }
    Ok(stale)
}

/// Newest modification time among a list of files or directories.
fn newest_mtime(paths: &[impl AsRef<Path>]) -> io::Result<Option<SystemTime>> {
    let mut newest: Option<SystemTime> = None;
    for path in paths {
        let path = path.as_ref();
        if path.is_dir() {
            for entry in fs::read_dir(path)? {
                let entry = entry?;
                let sub = entry.path();
                if let Some(candidate) = newest_mtime(&[sub])? {
                    newest = Some(newest.map_or(candidate, |n| n.max(candidate)));
                }
            }
        } else if path.is_file()
            && let Some(mtime) = mtime(path)?
        {
            newest = Some(newest.map_or(mtime, |n| n.max(mtime)));
        }
    }
    Ok(newest)
}

fn mtime(path: &Path) -> io::Result<Option<SystemTime>> {
    match fs::metadata(path) {
        Ok(meta) => Ok(Some(meta.modified()?)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}
