// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Ring buffer `LogBuffer` — in-memory circular history of formatted log
//! entries, suitable for rendering into diagnostic dumps and crash reports.
//!
//! # RT-Safety
//!
//! The `LogBuffer` is strictly off-RT. RT callers must **never** invoke `log::*`
//! and therefore never touch this buffer from the audio thread. The public API
//! uses `std::sync::Mutex` — ordinary (blocking) `lock()` for off-RT use,
//! `try_lock()` for panic-hook contexts where deadlock must be avoided.
//!
//! # NamLogger — Facade Bridge
//!
//! The `NamLogger` struct implements the `log::Log` trait, acting as the
//! global backend for the `log` crate facade. It maintains:
//! 1. A global `LogBuffer` ring buffer for diagnostic trace.
//! 2. A list of registered host-log sinks (host application instances).
//! 3. Optional stderr output for standalone/CLI mode.
//!
//! ## Multi-instance safety
//!
//! `NamLogger::init()` is protected by `OnceLock`, so the first host instance
//! installs the global logger and subsequent instances reuse it without
//! triggering `SetLoggerError`.

use core::fmt::NumBuffer;
use log::{LevelFilter, Log, Metadata, Record, SetLoggerError};
use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{SystemTime, UNIX_EPOCH};

thread_local! {
    static CURRENT_INSTANCE_ID: Cell<Option<u64>> = const { Cell::new(None) };
}

/// Returns the active instance ID on the calling thread, if any.
#[inline]
pub fn current_instance_id() -> Option<u64> {
    CURRENT_INSTANCE_ID.with(|c| c.get())
}

/// Sets or clears the active instance ID on the calling thread.
#[inline]
pub fn set_current_instance_id(id: Option<u64>) {
    CURRENT_INSTANCE_ID.with(|c| c.set(id));
}

/// Executes a closure within the context of a specific instance ID,
/// restoring the previous context upon return (even on panic).
pub fn with_instance_id<R>(id: u64, f: impl FnOnce() -> R) -> R {
    let prev = current_instance_id();
    set_current_instance_id(Some(id));
    struct Guard(Option<u64>);
    impl Drop for Guard {
        fn drop(&mut self) {
            set_current_instance_id(self.0);
        }
    }
    let _guard = Guard(prev);
    f()
}

/// RAII guard that sets the active instance ID on creation and
/// restores the previous instance ID when dropped.
#[derive(Debug)]
pub struct InstanceLogScope {
    prev: Option<u64>,
}

impl Drop for InstanceLogScope {
    fn drop(&mut self) {
        set_current_instance_id(self.prev);
    }
}

/// Creates a new `InstanceLogScope` on the current thread.
#[inline]
pub fn scope_instance(id: u64) -> InstanceLogScope {
    let prev = current_instance_id();
    set_current_instance_id(Some(id));
    InstanceLogScope { prev }
}

/// Default maximum number of log records held in the ring buffer.
const DEFAULT_CAPACITY: usize = 256;

/// Callback type for host-log sinks.
///
/// Each host instance registers a sink via `register_sink()` or `register_instance_sink()`.
/// The callback receives (severity-as-string, formatted-message).
pub type HostLogFn = dyn for<'a, 'b> Fn(&'a str, &'b str) + Send + Sync;

/// A single log record stored in the `LogBuffer`.
#[derive(Debug, Clone)]
pub struct LogRecord {
    /// UNIX timestamp (seconds) when the log entry was emitted.
    pub timestamp_secs: u64,
    /// Log level string (`ERROR`, `WARN`, `INFO`, `DEBUG`, `TRACE`).
    pub level: String,
    /// Target / module that produced the log entry.
    pub target: String,
    /// Formatted log message.
    pub message: String,
    /// Optional instance identifier for multi-instance isolation.
    pub instance_id: Option<u64>,
}

impl LogRecord {
    /// Creates a new `LogRecord` with the current wall-clock timestamp
    /// and the caller thread's active `instance_id`.
    pub fn now(
        level: impl Into<String>,
        target: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        Self {
            timestamp_secs: ts,
            level: level.into(),
            target: target.into(),
            message: message.into(),
            instance_id: current_instance_id(),
        }
    }

    /// Creates a new `LogRecord` with an explicit instance ID.
    pub fn now_with_instance(
        level: impl Into<String>,
        target: impl Into<String>,
        message: impl Into<String>,
        instance_id: Option<u64>,
    ) -> Self {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        Self {
            timestamp_secs: ts,
            level: level.into(),
            target: target.into(),
            message: message.into(),
            instance_id,
        }
    }
}

/// Thread-safe ring buffer for retaining a bounded history of log entries.
///
/// Uses a `Mutex<VecDeque<LogRecord>>` with a fixed maximum capacity. When
/// capacity is exceeded, the oldest entry is discarded (FIFO). Designed
/// exclusively for off-RT use; the `try_push` variant is safe to call from
/// panic hooks because it falls back gracefully on lock contention.
/// Writes a single log record line to `writer` without heap allocations,
/// appending ` (repeated {count}x)` when `repeat_count > 1`.
fn write_log_line(writer: &mut impl std::fmt::Write, record: &LogRecord, repeat_count: u32) {
    let mut ts_buf = NumBuffer::new();
    let _ = write!(
        writer,
        "[{}] {} {}: {}",
        record.timestamp_secs.format_into(&mut ts_buf),
        record.level,
        record.target,
        record.message
    );
    if repeat_count > 1 {
        let mut count_buf = NumBuffer::new();
        let _ = write!(
            writer,
            " (repeated {}x)",
            repeat_count.format_into(&mut count_buf)
        );
    }
    let _ = writeln!(writer);
}

/// Thread-safe ring buffer for retaining a bounded history of log entries.
///
/// Uses a `Mutex<VecDeque<(LogRecord, u32)>>` with a fixed maximum capacity.
/// Consecutive identical records are coalesced in place by incrementing the
/// repeat counter; when capacity is exceeded, the oldest entry is discarded
/// (FIFO). Designed exclusively for off-RT use; the `try_push` variant is safe
/// to call from panic hooks because it falls back gracefully on lock contention.
#[derive(Debug)]
pub struct LogBuffer {
    inner: Mutex<VecDeque<(LogRecord, u32)>>,
    capacity: usize,
}

impl Default for LogBuffer {
    fn default() -> Self {
        Self::new(DEFAULT_CAPACITY)
    }
}

impl LogBuffer {
    /// Creates a new `LogBuffer` with the given capacity.
    ///
    /// # Panics
    ///
    /// Panics when `capacity == 0`. A zero-capacity FIFO has no meaningful
    /// retention semantics, so this is a documented constructor contract rather
    /// than a recoverable error; changing it to `Result` would be a breaking
    /// public API change.
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "LogBuffer capacity must be > 0");
        Self {
            inner: Mutex::new(VecDeque::with_capacity(capacity)),
            capacity,
        }
    }

    fn push_coalesced(inner: &mut VecDeque<(LogRecord, u32)>, capacity: usize, record: LogRecord) {
        if let Some((last, count)) = inner.back_mut()
            && last.level == record.level
            && last.target == record.target
            && last.message == record.message
            && last.instance_id == record.instance_id
        {
            last.timestamp_secs = record.timestamp_secs;
            *count = count.saturating_add(1);
            return;
        }
        if inner.len() >= capacity {
            inner.pop_front();
        }
        inner.push_back((record, 1));
    }

    /// Pushes a `LogRecord` into the buffer, coalescing consecutive identical
    /// records or discarding the oldest entry if capacity is reached.
    ///
    /// Uses a blocking `lock()` — intended for off-RT callers.
    pub fn push(&self, record: LogRecord) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::push_coalesced(&mut inner, self.capacity, record);
    }

    /// Attempts to push without blocking. Returns `false` if the lock could
    /// not be acquired (e.g. held by a panicking thread), `true` on success.
    ///
    /// Safe to call from panic hooks and crash-report paths.
    pub fn try_push(&self, record: LogRecord) -> bool {
        let Some(mut inner) = self.inner.try_lock().ok() else {
            return false;
        };
        Self::push_coalesced(&mut inner, self.capacity, record);
        true
    }

    /// Returns a snapshot of all currently buffered log records (cloned).
    /// Does not mutate the original state.
    pub fn snapshot(&self) -> Vec<LogRecord> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|(r, _)| r.clone())
            .collect()
    }

    /// Returns a snapshot of log records filtered for a specific `instance_id`.
    pub fn snapshot_for_instance(&self, instance_id: u64) -> Vec<LogRecord> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|(r, _)| r.instance_id == Some(instance_id))
            .map(|(r, _)| r.clone())
            .collect()
    }

    /// Attempts to take a snapshot without blocking. Returns `None` if the
    /// lock could not be acquired.
    pub fn try_snapshot(&self) -> Option<Vec<LogRecord>> {
        let inner = self.inner.try_lock().ok()?;
        Some(inner.iter().map(|(r, _)| r.clone()).collect())
    }

    /// Attempts to take a snapshot for a specific `instance_id` without blocking.
    pub fn try_snapshot_for_instance(&self, instance_id: u64) -> Option<Vec<LogRecord>> {
        let inner = self.inner.try_lock().ok()?;
        Some(
            inner
                .iter()
                .filter(|(r, _)| r.instance_id == Some(instance_id))
                .map(|(r, _)| r.clone())
                .collect(),
        )
    }

    /// Renders up to `limit` most recent log entries as a formatted string
    /// suitable for embedding in diagnostic dumps and crash reports.
    ///
    /// Each line follows the format:
    /// `[timestamp_secs] LEVEL target: message`
    pub fn render_trace(&self, limit: usize) -> String {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let start = inner.len().saturating_sub(limit);
        let mut out = String::with_capacity(limit * 128);
        for (record, repeat_count) in inner.range(start..) {
            write_log_line(&mut out, record, *repeat_count);
        }
        out
    }

    /// Renders up to `limit` most recent log entries matching `instance_id`
    /// as a formatted string suitable for embedding in diagnostic dumps.
    pub fn render_trace_for_instance(&self, instance_id: u64, limit: usize) -> String {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let filtered: Vec<&(LogRecord, u32)> = inner
            .iter()
            .filter(|(r, _)| r.instance_id == Some(instance_id))
            .collect();
        let start = filtered.len().saturating_sub(limit);
        let mut out = String::with_capacity(limit * 128);
        for (record, repeat_count) in &filtered[start..] {
            write_log_line(&mut out, record, *repeat_count);
        }
        out
    }

    /// Attempts to render a trace without blocking. Returns `None` if the
    /// lock could not be acquired.
    pub fn try_render_trace(&self, limit: usize) -> Option<String> {
        let inner = self.inner.try_lock().ok()?;
        let start = inner.len().saturating_sub(limit);
        let mut out = String::with_capacity(limit * 128);
        for (record, repeat_count) in inner.range(start..) {
            write_log_line(&mut out, record, *repeat_count);
        }
        Some(out)
    }

    /// Attempts to render a trace for a specific `instance_id` without blocking.
    pub fn try_render_trace_for_instance(&self, instance_id: u64, limit: usize) -> Option<String> {
        let inner = self.inner.try_lock().ok()?;
        let filtered: Vec<&(LogRecord, u32)> = inner
            .iter()
            .filter(|(r, _)| r.instance_id == Some(instance_id))
            .collect();
        let start = filtered.len().saturating_sub(limit);
        let mut out = String::with_capacity(limit * 128);
        for (record, repeat_count) in &filtered[start..] {
            write_log_line(&mut out, record, *repeat_count);
        }
        Some(out)
    }

    /// Attempts to render a trace directly into a [`std::fmt::Write`] without
    /// blocking or allocating. Returns the number of records written (0 if the
    /// lock could not be acquired).
    ///
    /// Designed for zero-alloc use in panic hooks and crash-report paths.
    pub fn try_render_trace_into(&self, writer: &mut impl std::fmt::Write, limit: usize) -> usize {
        let inner = match self.inner.try_lock() {
            Ok(guard) => guard,
            Err(_) => return 0,
        };
        let start = inner.len().saturating_sub(limit);
        let mut count = 0;
        for (record, repeat_count) in inner.range(start..) {
            write_log_line(writer, record, *repeat_count);
            count += 1;
        }
        count
    }

    /// Attempts to render a trace for a specific `instance_id` directly into a
    /// [`std::fmt::Write`] without blocking or allocating.
    pub fn try_render_trace_for_instance_into(
        &self,
        instance_id: u64,
        writer: &mut impl std::fmt::Write,
        limit: usize,
    ) -> usize {
        let inner = match self.inner.try_lock() {
            Ok(guard) => guard,
            Err(_) => return 0,
        };
        let filtered: Vec<&(LogRecord, u32)> = inner
            .iter()
            .filter(|(r, _)| r.instance_id == Some(instance_id))
            .collect();
        let start = filtered.len().saturating_sub(limit);
        let mut count = 0;
        for (record, repeat_count) in &filtered[start..] {
            write_log_line(writer, record, *repeat_count);
            count += 1;
        }
        count
    }

    /// Returns the current number of records in the buffer.
    pub fn len(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Returns `true` if the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the fixed capacity of the ring buffer.
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

// ---------------------------------------------------------------------------
// NamLogger — Global log::Log backend
// ---------------------------------------------------------------------------

/// Global `NamLogger` instance (initialized once per process).
static NAM_LOGGER: OnceLock<NamLogger> = OnceLock::new();

/// Converts a `log::Level` to a static string slice.
fn level_str(level: log::Level) -> &'static str {
    match level {
        log::Level::Error => "ERROR",
        log::Level::Warn => "WARN",
        log::Level::Info => "INFO",
        log::Level::Debug => "DEBUG",
        log::Level::Trace => "TRACE",
    }
}

fn format_wall_clock_time() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = now.as_secs();
    let millis = now.subsec_millis();
    let hours = (secs / 3600) % 24;
    let minutes = (secs / 60) % 60;
    let seconds = secs % 60;
    format!("{:02}:{:02}:{:02}.{:03}", hours, minutes, seconds, millis)
}

/// Central bridge between the `log` crate facade and NeuralAmpModeler-rs logging infra.
///
/// Implements `log::Log` and routes every log record to:
/// 1. The global `LogBuffer` ring buffer (tagged with `instance_id` when active).
/// 2. stderr (if configured via `LoggerConfig::emit_stderr`).
/// 3. Matching registered host-log sinks (`Weak<HostLogFn>`).
///
/// ## Multi-instance safety
///
/// `NamLogger::init()` installs the global `log` backend exactly once
/// via `OnceLock`. Subsequent calls are no-ops, so multiple host instances
/// in the same process never trigger `SetLoggerError`.
#[derive(Debug)]
pub struct NamLogger {
    buffer: LogBuffer,
    sinks: Mutex<Vec<(Option<u64>, Weak<HostLogFn>)>>,
    emit_stderr: Mutex<bool>,
    max_level: Mutex<LevelFilter>,
}

/// Configuration for `NamLogger::init()`.
///
/// Construct with [`LoggerConfig::new`] plus the `with_*` builder methods, or
/// [`LoggerConfig::default`]. The struct is `#[non_exhaustive]` so additional
/// optional settings can be introduced without a downstream-breaking change.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct LoggerConfig {
    /// Maximum log level to record.
    pub level_filter: LevelFilter,
    /// Whether to emit log records to stderr (standalone/CLI mode).
    pub emit_stderr: bool,
    /// Optional override for the diagnostic `LogBuffer` capacity (ring slots).
    ///
    /// `None` keeps [`LogBuffer::default`] (256 slots). Verbose
    /// diagnostic/test hosts can raise it to avoid evicting early records.
    pub buffer_capacity: Option<usize>,
}

impl Default for LoggerConfig {
    fn default() -> Self {
        Self {
            level_filter: LevelFilter::Info,
            emit_stderr: false,
            buffer_capacity: None,
        }
    }
}

impl LoggerConfig {
    /// Creates a config that records up to `level_filter`, with the default
    /// buffer capacity and stderr emission disabled.
    pub fn new(level_filter: LevelFilter) -> Self {
        Self {
            level_filter,
            ..Self::default()
        }
    }

    /// Enables or disables stderr emission (standalone/CLI mode).
    pub fn with_stderr(mut self, emit_stderr: bool) -> Self {
        self.emit_stderr = emit_stderr;
        self
    }

    /// Overrides the diagnostic [`LogBuffer`] capacity (ring slots).
    ///
    /// A capacity of `0` is clamped to `1` so the underlying ring always has a
    /// valid positive capacity.
    pub fn with_buffer_capacity(mut self, capacity: usize) -> Self {
        self.buffer_capacity = Some(capacity);
        self
    }
}

impl NamLogger {
    /// Creates and installs the global `NamLogger` as the `log` crate backend.
    ///
    /// Safe to call multiple times — only the first call takes effect.
    /// Returns a reference to the global instance (or `None` if already
    /// initialized without setting the logger).
    pub fn init(config: LoggerConfig) -> Result<&'static NamLogger, SetLoggerError> {
        // `None` keeps the historical default (256 slots); `0` is clamped so the
        // ring always gets a valid positive capacity.
        let capacity = config.buffer_capacity.unwrap_or(DEFAULT_CAPACITY).max(1);
        let logger = NAM_LOGGER.get_or_init(|| NamLogger {
            buffer: LogBuffer::new(capacity),
            sinks: Mutex::new(Vec::new()),
            emit_stderr: Mutex::new(config.emit_stderr),
            max_level: Mutex::new(config.level_filter),
        });
        static NAM_LOGGER_INSTALLED: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        match log::set_logger(logger) {
            Ok(()) => {
                NAM_LOGGER_INSTALLED.store(true, std::sync::atomic::Ordering::Release);
                log::set_max_level(config.level_filter);
                Ok(logger)
            }
            Err(_) => {
                // Only update the global `log` max level when `NamLogger` itself
                // owns the backend; never clobber an external logger's filter.
                if NAM_LOGGER_INSTALLED.load(std::sync::atomic::Ordering::Acquire) {
                    logger.set_max_level(config.level_filter);
                }
                Ok(logger)
            }
        }
    }

    /// Returns a reference to the global `NamLogger`, if initialized.
    pub fn global() -> Option<&'static NamLogger> {
        NAM_LOGGER.get()
    }

    /// Returns a reference to the global `LogBuffer`, if the logger is initialized.
    pub fn log_buffer() -> Option<&'static LogBuffer> {
        NAM_LOGGER.get().map(|l| &l.buffer)
    }

    /// Registers a global host-log sink. The sink is stored as a `Weak`
    /// reference — when the host instance is destroyed and its `Arc` drops,
    /// the `Weak` becomes dead and is automatically purged on the next log
    /// dispatch.
    pub fn register_sink(&self, sink: &Arc<HostLogFn>) {
        let mut sinks = self.sinks.lock().unwrap_or_else(|e| e.into_inner());
        sinks.push((None, Arc::downgrade(sink)));
    }

    /// Registers an instance-specific host-log sink. When log records are
    /// emitted under that `instance_id`, only this sink (and global sinks)
    /// receive the dispatched message.
    pub fn register_instance_sink(&self, instance_id: u64, sink: &Arc<HostLogFn>) {
        let mut sinks = self.sinks.lock().unwrap_or_else(|e| e.into_inner());
        sinks.push((Some(instance_id), Arc::downgrade(sink)));
    }

    /// Unregisters any host-log sinks associated with `instance_id`.
    ///
    /// Called by plugin or host instances during teardown/destruction to ensure
    /// no subsequent log dispatches attempt to notify a dead instance's sink.
    pub fn unregister_instance_sink(&self, instance_id: u64) {
        let mut sinks = self.sinks.lock().unwrap_or_else(|e| e.into_inner());
        sinks.retain(|(sink_inst_id, _)| *sink_inst_id != Some(instance_id));
    }

    /// Updates the maximum log level filter at runtime.
    pub fn set_max_level(&self, level: LevelFilter) {
        *self.max_level.lock().unwrap_or_else(|e| e.into_inner()) = level;
        log::set_max_level(level);
    }
}

impl Log for NamLogger {
    fn enabled(&self, metadata: &Metadata) -> bool {
        let max = *self.max_level.lock().unwrap_or_else(|e| e.into_inner());
        metadata.level() <= max
    }

    fn log(&self, record: &Record) {
        if !self.enabled(record.metadata()) {
            return;
        }

        let level = record.level();
        let target = record.target();
        let message = record.args().to_string();
        let inst_id = current_instance_id();

        let log_record = LogRecord::now_with_instance(level_str(level), target, &message, inst_id);
        self.buffer.push(log_record);

        // stderr output if configured
        if *self.emit_stderr.lock().unwrap_or_else(|e| e.into_inner()) {
            eprintln!(
                "{time} {level:5} {target}: {message}",
                time = format_wall_clock_time(),
                level = level_str(level),
                target = record.target(),
                message = record.args()
            );
        }

        // Dispatch to registered host-log sinks
        // Contention prevention: Upgrade and filter sinks under the lock, then invoke callbacks outside the lock.
        let mut to_notify: Vec<Arc<HostLogFn>> = Vec::new();
        {
            let mut sinks = self.sinks.lock().unwrap_or_else(|e| e.into_inner());
            sinks.retain(|(sink_inst_id, weak)| {
                if let Some(sink) = weak.upgrade() {
                    let should_deliver = match (inst_id, *sink_inst_id) {
                        (Some(rec_id), Some(s_id)) => rec_id == s_id,
                        (Some(_), None) => true,
                        (None, _) => true,
                    };
                    if should_deliver {
                        to_notify.push(sink);
                    }
                    true
                } else {
                    false
                }
            });
        }

        let severity = level_str(level);
        for sink in to_notify {
            sink(severity, &message);
        }
    }

    fn flush(&self) {}
}

#[cfg(test)]
#[path = "logger_test.rs"]
mod logger_test;
