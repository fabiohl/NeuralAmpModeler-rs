// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Diagnostic bundle — captures and renders system/runtime snapshots
//! with optional error context for support triage.

use super::error_codes::NamErrorCode;
use super::format::{
    format_model_path, is_portable_absolute_path, redact_path, redact_text, timestamp,
};
use super::logger::NamLogger;
use super::snapshot::{
    ACTIVE_MODEL_MEMORY_BYTES, ACTIVE_MODEL_NAME, ACTIVE_SAMPLE_RATE, RuntimeSnapshot,
};
use super::system_info::SystemSnapshot;
use std::sync::atomic::Ordering;

/// Context of the error for the diagnostic bundle.
#[derive(Debug, Clone)]
pub struct ErrorContext {
    /// Typed error code.
    pub code: NamErrorCode,
    /// Contextual parameters (key=value).
    pub params: Vec<(&'static str, String)>,
}

/// Decoupled diagnostic bundle containing system information, runtime state, and optional error.
///
/// # Privacy & Redaction Policy
/// To protect user privacy when sharing support blocks publicly:
/// - By default (when `full` is false), absolute path prefixes like `$HOME` are replaced with `~`,
///   and `$XDG_RUNTIME_DIR` paths are replaced with a placeholder. Basenames of model files are shown
///   instead of full paths.
/// - When `full` is true (e.g. `--diagnose-full` or interactive `:diag --full`), paths are shown unredacted (bruto).
/// - Weights content, audio signals, and user/host names are never captured or included.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct DiagnosticBundle {
    /// System snapshot (OS, kernel, etc).
    pub system: SystemSnapshot,
    /// Runtime snapshot (buffers, samplerate, etc).
    pub runtime: RuntimeSnapshot,
    /// Error context if captured due to an error.
    pub error: Option<ErrorContext>,
    /// Optional instance identifier for multi-instance isolation.
    pub instance_id: Option<u64>,
    /// Whether to print absolute paths unredacted.
    pub full: bool,
}

impl DiagnosticBundle {
    /// Captures a nominal diagnostic bundle without error context.
    pub fn capture() -> Self {
        Self {
            system: SystemSnapshot::capture(),
            runtime: RuntimeSnapshot::default(),
            error: None,
            instance_id: None,
            full: false,
        }
    }

    /// Captures a nominal diagnostic bundle for a specific instance.
    pub fn capture_for_instance(instance_id: u64) -> Self {
        Self {
            system: SystemSnapshot::capture(),
            runtime: RuntimeSnapshot::default(),
            error: None,
            instance_id: Some(instance_id),
            full: false,
        }
    }

    /// Captures a nominal diagnostic bundle, capturing dynamic runtime state via the given provider.
    pub fn capture_with_runtime(
        provider: &impl super::snapshot::HasRuntimeSnapshot,
        consumer: &super::snapshot::AudioMetadata,
    ) -> Self {
        Self {
            system: SystemSnapshot::capture(),
            runtime: RuntimeSnapshot::capture(provider, consumer),
            error: None,
            instance_id: None,
            full: false,
        }
    }

    /// Captures a diagnostic bundle for a specific instance with dynamic runtime provider.
    pub fn capture_for_instance_with_runtime(
        instance_id: u64,
        provider: &impl super::snapshot::HasRuntimeSnapshot,
        consumer: &super::snapshot::AudioMetadata,
    ) -> Self {
        Self {
            system: SystemSnapshot::capture(),
            runtime: RuntimeSnapshot::capture(provider, consumer),
            error: None,
            instance_id: Some(instance_id),
            full: false,
        }
    }

    /// Captures a diagnostic bundle with the given error code and parameters.
    pub fn capture_with_error(code: NamErrorCode, params: Vec<(&'static str, String)>) -> Self {
        Self {
            system: SystemSnapshot::capture(),
            runtime: RuntimeSnapshot::default(),
            error: Some(ErrorContext { code, params }),
            instance_id: None,
            full: false,
        }
    }

    /// Captures a diagnostic bundle with error and runtime provider.
    pub fn capture_with_error_and_runtime(
        code: NamErrorCode,
        params: Vec<(&'static str, String)>,
        provider: &impl super::snapshot::HasRuntimeSnapshot,
        consumer: &super::snapshot::AudioMetadata,
    ) -> Self {
        Self {
            system: SystemSnapshot::capture(),
            runtime: RuntimeSnapshot::capture(provider, consumer),
            error: Some(ErrorContext { code, params }),
            instance_id: None,
            full: false,
        }
    }

    /// Builder method to specify an instance ID for isolation.
    pub fn with_instance_id(mut self, instance_id: u64) -> Self {
        self.instance_id = Some(instance_id);
        self
    }

    /// Builder method to specify whether to use full (unredacted) paths.
    pub fn with_full(mut self, full: bool) -> Self {
        self.full = full;
        self
    }

    /// Builder method to specify model memory footprint in bytes.
    pub fn with_model_memory_bytes(mut self, bytes: usize) -> Self {
        self.runtime.model_memory_bytes = Some(bytes);
        self
    }

    /// Returns the model memory footprint in bytes, if known.
    ///
    /// Falls back to the process-global active-model metric only when no
    /// specific `instance_id` is attached, preventing cross-instance bleed in
    /// multi-instance hosts.
    pub fn model_memory_bytes(&self) -> Option<usize> {
        self.runtime.model_memory_bytes.or_else(|| {
            if self.instance_id.is_some() {
                return None;
            }
            let b = ACTIVE_MODEL_MEMORY_BYTES.load(Ordering::Relaxed);
            if b > 0 { Some(b) } else { None }
        })
    }

    /// Renders the support block as a formatted string.
    pub fn render(&self) -> String {
        let separator = "────────────────────────────────────────────────";

        // Section 1: Header Banner (engine version, error code, and mnemonic description).
        let mut block = if let Some(ref err) = self.error {
            format!(
                "──── NeuralAmpModeler-rs Diagnostic {separator}\n\
                 NeuralAmpModeler-rs v{} | {} | {}\n",
                self.system.version,
                err.code.code(),
                err.code.mnemonic(),
            )
        } else {
            format!(
                "──── NeuralAmpModeler-rs Diagnostic {separator}\n\
                 NeuralAmpModeler-rs v{}\n",
                self.system.version,
            )
        };

        // Section 2: Contextual Error Parameters.
        // Formats parameters as key=value pairs, redacting absolute paths (e.g. $HOME -> ~)
        // unless unredacted output (`self.full == true`) was explicitly requested.
        if let Some(err) = self.error.as_ref().filter(|e| !e.params.is_empty()) {
            let param_line: String = err
                .params
                .iter()
                .map(|(k, v)| {
                    let v_redacted = if is_portable_absolute_path(v) {
                        redact_path(std::path::Path::new(v), self.full)
                    } else {
                        v.clone()
                    };
                    format!("{k}={v_redacted}")
                })
                .collect::<Vec<_>>()
                .join(" ");
            block.push_str(&param_line);
            block.push('\n');
        }

        // Section 3: Runtime State and Telemetry.
        // Captures active model metadata, sample rate, memory usage, RT priorities, and latency percentiles.
        let model_name = self
            .runtime
            .model
            .as_ref()
            .map(|m| m.path_basename.clone())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| {
                if self.instance_id.is_some() {
                    String::new()
                } else {
                    ACTIVE_MODEL_NAME
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone()
                }
            });
        let active_rate = if self.runtime.audio.sample_rate != 0 || self.instance_id.is_some() {
            self.runtime.audio.sample_rate
        } else {
            let r = ACTIVE_SAMPLE_RATE.load(Ordering::Relaxed);
            if r == 0 {
                self.runtime.audio.sample_rate
            } else {
                r
            }
        };

        block.push_str("──── Runtime State ─────────────────────────────\n");
        if let Some(inst_id) = self.instance_id {
            block.push_str(&format!("instance_id={}\n", inst_id));
        }
        let mut model_printed = false;
        if !model_name.is_empty() {
            let formatted = format_model_path(&model_name, self.full);
            block.push_str(&format!("model={}\n", formatted));
            model_printed = true;
        }
        if active_rate != 0 {
            block.push_str(&format!("sample_rate={}\n", active_rate));
        }

        if let Some(ref model) = self.runtime.model {
            let path_val = format_model_path(&model.path_basename, self.full);
            block.push_str(&format!(
                "model.arch={}\n\
                 model.topology={}\n\
                 model.channels={}\n\
                 model.receptive_field={}\n\
                 model.sample_rate={}\n\
                 model.weights_layout={}\n\
                 model.path_basename={}\n",
                model.arch_label,
                model.topology,
                model.channels,
                model.receptive_field,
                model.model_sample_rate,
                model.weights_layout,
                path_val
            ));
            model_printed = true;
        }

        if let Some(bytes) = self.model_memory_bytes() {
            block.push_str(&format!("model.memory_bytes={}\n", bytes));
            block.push_str(&format!(
                "  Model memory footprint: {} bytes ({:.1} KiB)\n",
                bytes,
                bytes as f64 / 1024.0
            ));
            model_printed = true;
        }

        if !model_printed {
            block.push_str("model=none\n");
        }

        block.push_str(&format!(
            "audio.sr={}\n\
             audio.buffer_size={}\n\
             audio.channel_count={}\n\
             audio.host_name={}\n\
             rt.prio={}\n\
             rt.scheduler={}\n\
             rt.cpu_pinned={}\n\
             rt.huge_pages_active={}\n\
             rt.huge_page_mode={}\n\
             telemetry.p50_us={}\n\
             telemetry.p99_us={}\n\
             telemetry.p999_us={}\n\
             telemetry.max_us={}\n\
             telemetry.total_blocks={}\n\
             telemetry.xruns={}\n\
             telemetry.drains={}\n\
             telemetry.elapsed_discarded={}\n\
             flags_seen={:#x}\n",
            self.runtime.audio.sample_rate,
            self.runtime.audio.buffer_size,
            self.runtime.audio.channel_count,
            self.runtime.audio.host_name,
            self.runtime.rt.thread_priority,
            self.runtime.rt.scheduler,
            self.runtime
                .rt
                .cpu_pinned
                .map(|c| c.to_string())
                .unwrap_or_else(|| "none".to_string()),
            self.runtime.rt.huge_pages_active,
            self.runtime.rt.huge_page_mode,
            self.runtime.telemetry.p50_us,
            self.runtime.telemetry.p99_us,
            self.runtime.telemetry.p999_us,
            self.runtime.telemetry.max_us,
            self.runtime.telemetry.total_blocks,
            self.runtime.telemetry.xruns,
            self.runtime.telemetry.drains,
            self.runtime.telemetry.elapsed_discarded_total,
            self.runtime.flags_seen
        ));

        for (key, value) in &self.runtime.extra_telemetry {
            block.push_str(&format!("telemetry.{key}={value}\n"));
        }

        // System information
        block.push_str(&format!(
            "arch={}\n\
             os={} kernel={}\n\
             host_library={}\n\
             features={}\n\
             timestamp={}\n",
            self.system.arch,
            self.system.os,
            self.system.kernel,
            self.system.host_library_version.as_deref().unwrap_or("N/A"),
            if self.system.features.is_empty() {
                std::borrow::Cow::Borrowed(super::system_info::baseline_isa_label())
            } else {
                std::borrow::Cow::Owned(self.system.features.join(", "))
            },
            timestamp(),
        ));

        // Recent Log Trace
        if let Some(buffer) = NamLogger::log_buffer() {
            let trace = if let Some(id) = self.instance_id {
                buffer.render_trace_for_instance(id, 50)
            } else {
                buffer.render_trace(50)
            };
            if !trace.is_empty() {
                let trace_formatted = redact_text(&trace, self.full);
                block.push_str("──── Recent Log Trace ─────────────────────────\n");
                block.push_str(&trace_formatted);
            }
        }

        block.push_str(&format!(
            "{separator}\n\
             Copy the block above when opening a support ticket.",
        ));

        block
    }

    /// Purges crash report files from `~/.cache/neural-amp-modeler-rs/` older than `max_age_secs`.
    ///
    /// This is an off-RT maintenance function intended to be called on the main thread
    /// (e.g. during application initialization or periodic housekeeping). Returns the
    /// number of files removed, or `Ok(0)` if the cache directory does not exist.
    pub fn purge_old_reports(max_age_secs: u64) -> std::io::Result<usize> {
        let Some(cache_dir) = crate::common::panic_hook::crash_directory() else {
            return Ok(0);
        };
        Self::purge_old_reports_in_dir(&cache_dir, max_age_secs)
    }

    /// Purges crash report files in the specified directory older than `max_age_secs`.
    ///
    /// Identifies crash logs matching the `crash-*.txt` and `crash-*.tmp` patterns.
    pub fn purge_old_reports_in_dir(
        dir: &std::path::Path,
        max_age_secs: u64,
    ) -> std::io::Result<usize> {
        if !dir.exists() {
            return Ok(0);
        }
        let max_age = std::time::Duration::from_secs(max_age_secs);
        let now = std::time::SystemTime::now();
        let mut purged = 0;

        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            let is_crash_file = path
                .file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.starts_with("crash-") && (n.ends_with(".txt") || n.ends_with(".tmp")))
                .unwrap_or(false);

            if !is_crash_file {
                continue;
            }

            let Ok(metadata) = entry.metadata() else {
                continue;
            };
            let Ok(modified) = metadata.modified() else {
                continue;
            };
            let Ok(age) = now.duration_since(modified) else {
                continue;
            };
            if age >= max_age && std::fs::remove_file(&path).is_ok() {
                purged += 1;
            }
        }

        Ok(purged)
    }
}

#[cfg(test)]
#[path = "bundle_test.rs"]
mod tests;
