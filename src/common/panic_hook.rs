// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Panic hook facility to capture and write diagnostic bundles to disk on panic.
//!
//! The hook minimizes allocations during the crash path: `SystemSnapshot` is
//! pre-captured at `install_panic_hook` time, the report is formatted into a
//! stack-allocated `[u8; 16384]` buffer via `LimitWriter`, and `RwLock` reads
//! use `try_read()` with fallback to avoid deadlocks. If the snapshot is
//! missing (hook invoked without `install_panic_hook`), a minimal report is
//! emitted instead of panicking — a panic hook must never panic. Remaining heap
//! allocations (`var_os`, `PathBuf`) only occur when a writable `~/.cache/neural-amp-modeler-rs`
//! directory is found.
//!
//! Crash files are automatically pruned: when the total number of `crash-*.txt`
//! files exceeds `MAX_CRASH_FILES`, the oldest (by modification time) are removed.

use crate::common::diagnostics::NamLogger;
use crate::common::diagnostics::SystemSnapshot;
use crate::common::diagnostics::snapshot::{
    ACTIVE_MODEL_INFO, ACTIVE_MODEL_NAME, ACTIVE_SAMPLE_RATE,
};
use core::fmt::NumBuffer;
use core::fmt::Write as FmtWrite;
use std::cell::{Cell, UnsafeCell};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::time::SystemTime;

static SYSTEM_SNAPSHOT: OnceLock<SystemSnapshot> = OnceLock::new();
static SHUTDOWN_IN_PROGRESS: AtomicBool = AtomicBool::new(false);

thread_local! {
    static PANIC_HOOK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static PANIC_REPORT_SUPPRESSED: Cell<bool> = const { Cell::new(false) };
    static REALTIME_THREAD: Cell<bool> = const { Cell::new(false) };
}

/// RAII guard that suppresses writing crash report files on the current thread
/// while alive.
///
/// Intended for `catch_unwind` boundaries around third-party UI/windowing
/// teardown where contained panics should not produce spurious `crash-*.txt`
/// files on disk.
#[derive(Debug)]
pub struct PanicReportSuppressionGuard {
    prev: bool,
}

impl Drop for PanicReportSuppressionGuard {
    fn drop(&mut self) {
        PANIC_REPORT_SUPPRESSED.with(|c| c.set(self.prev));
    }
}

/// Suppresses writing crash report files (`crash-*.txt`) on the current thread
/// for the lifetime of the returned guard.
pub fn suppress_panic_report_on_current_thread() -> PanicReportSuppressionGuard {
    let prev = PANIC_REPORT_SUPPRESSED.with(|c| c.replace(true));
    PanicReportSuppressionGuard { prev }
}

/// Sets the global flag signaling that shutdown is in progress.
///
/// This bypasses the panic hook to avoid race conditions or deadlock
/// during host-initiated cleanup.
pub fn set_shutdown_in_progress() {
    SHUTDOWN_IN_PROGRESS.store(true, Ordering::Release);
}

/// Clears the global shutdown flag when a new plugin instance is initialized.
///
/// Ensures multi-instance DAW hosts can safely recycle instances (0 -> 1 -> 0 -> 1)
/// and retain active crash-reporting for subsequent sessions in the same process.
pub fn clear_shutdown_in_progress() {
    SHUTDOWN_IN_PROGRESS.store(false, Ordering::Release);
}

/// Checks if a shutdown (host-initiated or signal-initiated) is in progress.
pub fn is_shutdown_in_progress() -> bool {
    crate::common::spsc::SHUTDOWN.load(Ordering::Acquire)
        || SHUTDOWN_IN_PROGRESS.load(Ordering::Acquire)
}

struct LimitWriter<'a> {
    buf: &'a mut [u8],
    cursor: usize,
}

impl<'a> LimitWriter<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, cursor: 0 }
    }
}

impl FmtWrite for LimitWriter<'_> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let bytes = s.as_bytes();
        let remaining = self.buf.len().saturating_sub(self.cursor);
        let len = bytes.len().min(remaining);
        self.buf[self.cursor..self.cursor + len].copy_from_slice(&bytes[..len]);
        self.cursor += len;
        Ok(())
    }
}

/// Maximum number of crash report files retained in `~/.cache/neural-amp-modeler-rs/`.
const MAX_CRASH_FILES: usize = 10;

/// Upper bound of suffixed names tried when a crash report with the same second and component already exists.
const MAX_REPORT_COLLISIONS: u32 = 64;

/// Stack buffer size for zero-alloc crash report formatting (keeps hook frame well below 16 KiB).
const PANIC_REPORT_BUF_SIZE: usize = 4096;

/// Prunes old crash files from `~/.cache/neural-amp-modeler-rs/` if the total exceeds
/// [`MAX_CRASH_FILES`]. Crash files are identified by the `crash-*.txt` pattern
/// and sorted by modification time (oldest first, excluding `.tmp` files).
///
/// All I/O errors are silently swallowed — this runs inside the panic hook and
/// must never escalate into a new panic.
fn prune_old_crash_files(cache_dir: &std::path::Path) {
    let mut entries: Vec<(std::path::PathBuf, std::time::SystemTime)> =
        match std::fs::read_dir(cache_dir) {
            Ok(iter) => iter
                .filter_map(|e| e.ok())
                .filter(|e| {
                    e.path()
                        .file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| n.starts_with("crash-") && n.ends_with(".txt"))
                        .unwrap_or(false)
                })
                .filter_map(|e| {
                    let mtime = e.metadata().ok()?.modified().ok()?;
                    Some((e.path(), mtime))
                })
                .collect(),
            Err(_) => return,
        };

    if entries.len() <= MAX_CRASH_FILES {
        return;
    }

    entries.sort_by_key(|(_, mtime)| *mtime);
    let excess = entries.len() - MAX_CRASH_FILES;
    for (path, _) in entries.iter().take(excess) {
        let _ = std::fs::remove_file(path);
    }
}

fn format_panic_report_to_buf(
    buf: &mut [u8],
    component: &str,
    thread_name: &str,
    location: &str,
    payload_str: &str,
    system: Option<&SystemSnapshot>,
) -> usize {
    let mut w = LimitWriter::new(buf);

    let version = system
        .map(|s| s.version)
        .unwrap_or(env!("CARGO_PKG_VERSION"));

    let _ = write!(
        w,
        "================================================================\n\
         NeuralAmpModeler-rs CRASH REPORT\n\
         ================================================================\n\
         Version: {}\n\
         Component: {}\n\
         Thread: {}\n\
         Location: {}\n\
         Message: {}\n\n",
        version, component, thread_name, location, payload_str
    );

    let _ = writeln!(w, "──── Runtime State ─────────────────────────────");

    match ACTIVE_MODEL_NAME.try_read() {
        Ok(guard) => {
            if guard.is_empty() {
                let _ = writeln!(w, "model=none");
            } else {
                let _ = writeln!(w, "model={}", *guard);
            }
        }
        Err(_) => {
            let _ = writeln!(w, "model=<unavailable>");
        }
    }

    match ACTIVE_MODEL_INFO.try_read() {
        Ok(guard) => {
            if let Some(ref info) = *guard {
                let _ = writeln!(w, "model.arch={}", info.arch_label);
                let _ = writeln!(w, "model.topology={}", info.topology);
                let mut channels_buf = NumBuffer::new();
                let _ = writeln!(
                    w,
                    "model.channels={}",
                    info.channels.format_into(&mut channels_buf)
                );
                let mut rf_buf = NumBuffer::new();
                let _ = writeln!(
                    w,
                    "model.receptive_field={}",
                    info.receptive_field.format_into(&mut rf_buf)
                );
                let mut sr_buf = NumBuffer::new();
                let _ = writeln!(
                    w,
                    "model.sample_rate={}",
                    info.model_sample_rate.format_into(&mut sr_buf)
                );
                let _ = writeln!(w, "model.weights_layout={}", info.weights_layout);
                let _ = writeln!(w, "model.path_basename={}", info.path_basename);
            }
        }
        Err(_) => {
            let _ = writeln!(w, "model.info=<unavailable>");
        }
    }

    let rate = ACTIVE_SAMPLE_RATE.load(Ordering::Relaxed);
    if rate != 0 {
        let mut rate_buf = NumBuffer::new();
        let _ = writeln!(w, "audio.sr={}", rate.format_into(&mut rate_buf));
    }

    // Recent Log Trace (up to 30 lines, zero-alloc via try_lock)
    let _ = writeln!(w, "──── Recent Log Trace ─────────────────────────");
    if let Some(buffer) = NamLogger::log_buffer() {
        let count = buffer.try_render_trace_into(&mut w, 30);
        if count == 0 {
            let _ = writeln!(w, "<log buffer locked>");
        }
    } else {
        let _ = writeln!(w, "<log buffer not initialized>");
    }

    let unix_ts = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let _ = writeln!(w, "──── System Info ─────────────────────────────");
    if let Some(system) = system {
        let _ = writeln!(w, "arch={}", system.arch);
        let _ = writeln!(w, "os={} kernel={}", system.os, system.kernel);
        let host_lib = system
            .host_library_version
            .as_deref()
            .or_else(|| crate::common::diagnostics::system_info::host_library_version())
            .unwrap_or("N/A");
        let _ = write!(w, "host_library={}", host_lib);
        let _ = write!(w, "\nfeatures=");
        if system.features.is_empty() {
            let _ = write!(
                w,
                "{}",
                crate::common::diagnostics::system_info::baseline_isa_label()
            );
        } else {
            for (i, f) in system.features.iter().enumerate() {
                if i > 0 {
                    let _ = write!(w, ", ");
                }
                let _ = write!(w, "{}", f);
            }
        }
        let _ = writeln!(w);
    } else {
        let _ = writeln!(w, "arch=<unavailable>");
        let _ = writeln!(w, "os=<unavailable> kernel=<unavailable>");
        let _ = writeln!(w, "host_library=<unavailable>");
        let _ = writeln!(w, "features=<snapshot not initialized>");
    }
    let mut ts_buf = NumBuffer::new();
    let _ = writeln!(w, "timestamp_unix={}", unix_ts.format_into(&mut ts_buf));

    let _ = write!(
        w,
        "────────────────────────────────────────────────\n\
         Copy the block above when opening a support ticket.\n"
    );

    w.cursor
}

/// Formats a crash report using the pre-captured snapshot when present,
/// otherwise a minimal report. Never panics — safe to call from the hook.
fn write_panic_report(
    buf: &mut [u8],
    component: &str,
    thread_name: &str,
    location: &str,
    payload_str: &str,
) -> usize {
    format_panic_report_to_buf(
        buf,
        component,
        thread_name,
        location,
        payload_str,
        SYSTEM_SNAPSHOT.get(),
    )
}

/// Public entry point for heap-audit tests to exercise `format_panic_report_to_buf`
/// with the pre-captured `SystemSnapshot` without triggering a real panic.
///
/// Degrades to the minimal report when `install_panic_hook` was not called,
/// matching the installed hook's no-double-panic contract.
#[cfg(feature = "heap-audit")]
#[cfg_attr(docsrs, doc(cfg(feature = "heap-audit")))]
pub fn format_panic_report_for_audit_test(
    buf: &mut [u8],
    component: &str,
    thread_name: &str,
    location: &str,
    payload_str: &str,
) -> usize {
    write_panic_report(buf, component, thread_name, location, payload_str)
}

/// Resolves the production crash directory from explicit environment values.
///
/// On Windows, prefers `%LOCALAPPDATA%\neural-amp-modeler-rs\crashes`, then
/// `%USERPROFILE%\.cache\neural-amp-modeler-rs`, then `HOME`. On POSIX, uses
/// `$HOME/.cache/neural-amp-modeler-rs`.
fn production_crash_directory_for(
    is_windows: bool,
    local_app_data: Option<&std::ffi::OsStr>,
    user_profile: Option<&std::ffi::OsStr>,
    home: Option<&std::ffi::OsStr>,
) -> Option<PathBuf> {
    fn non_empty(opt: Option<&std::ffi::OsStr>) -> Option<&std::ffi::OsStr> {
        opt.filter(|v| !v.is_empty())
    }
    if is_windows {
        if let Some(dir) = non_empty(local_app_data) {
            return Some(
                PathBuf::from(dir)
                    .join("neural-amp-modeler-rs")
                    .join("crashes"),
            );
        }
        if let Some(dir) = non_empty(user_profile) {
            return Some(
                PathBuf::from(dir)
                    .join(".cache")
                    .join("neural-amp-modeler-rs"),
            );
        }
    }
    non_empty(home).map(|h| {
        PathBuf::from(h)
            .join(".cache")
            .join("neural-amp-modeler-rs")
    })
}

/// Returns the path to the directory used for crash reports:
/// 1. `NAM_CRASH_DIR` environment variable, if set and non-empty.
/// 2. Only when the library itself is compiled under `cfg(test)` (unit tests):
///    `CARGO_TARGET_TMPDIR` or `target/test_crashes`. The public `testing`
///    feature deliberately does **not** redirect this path: enabling test
///    utilities in a consumer build must not change where production crashes
///    are written. Integration tests request an isolated directory through
///    `NAM_CRASH_DIR` instead.
/// 3. In production:
///    - On Windows: `%LOCALAPPDATA%\neural-amp-modeler-rs\crashes`, then
///      `%USERPROFILE%\.cache\neural-amp-modeler-rs`, then `$HOME/.cache/neural-amp-modeler-rs`.
///    - On POSIX: `$HOME/.cache/neural-amp-modeler-rs`.
/// 4. `None` if neither is set.
pub fn crash_directory() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("NAM_CRASH_DIR").filter(|d| !d.is_empty()) {
        return Some(PathBuf::from(dir));
    }
    #[cfg(test)]
    {
        if let Some(tmp) = std::env::var_os("CARGO_TARGET_TMPDIR")
            .or_else(|| option_env!("CARGO_TARGET_TMPDIR").map(Into::into))
        {
            return Some(PathBuf::from(tmp));
        }
        Some(PathBuf::from("target/test_crashes"))
    }
    #[cfg(not(test))]
    production_crash_directory_for(
        cfg!(windows),
        std::env::var_os("LOCALAPPDATA").as_deref(),
        std::env::var_os("USERPROFILE").as_deref(),
        std::env::var_os("HOME").as_deref(),
    )
}

/// Installs a panic hook that writes a zero-alloc crash report to
/// `<crash_directory>/crash-<unix_ts>-<component>.txt`.
///
/// # Examples
///
/// Installation is a one-time, process-wide setup; the hook stays dormant and
/// only writes a report if a later panic occurs. `component` labels the report
/// so multiple hosts (or test binaries) sharing the crash directory remain
/// distinguishable.
///
/// ```
/// use neural_amp_modeler_rs::install_panic_hook;
///
/// install_panic_hook("my-host-application");
/// // From here on, an unexpected panic writes a crash report on unwind.
/// ```
pub fn install_panic_hook(component: &'static str) {
    SYSTEM_SNAPSHOT.get_or_init(SystemSnapshot::capture);

    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let realtime = REALTIME_THREAD.with(|c| c.get());

        if is_shutdown_in_progress() || PANIC_REPORT_SUPPRESSED.with(|c| c.get()) {
            if !realtime {
                prev_hook(info);
            }
            return;
        }

        if PANIC_HOOK_ACTIVE.replace(true) {
            if !realtime {
                prev_hook(info);
            }
            return;
        }

        let thread = std::thread::current();
        let thread_name = thread.name().unwrap_or("unknown");

        let payload_str = info.payload_as_str().unwrap_or("Box<dyn Any>");

        let mut location_buf = [0u8; 256];
        let location_str = {
            let mut lw = LimitWriter::new(&mut location_buf);
            if let Some(loc) = info.location() {
                let mut line_buf = NumBuffer::new();
                let mut col_buf = NumBuffer::new();
                let _ = write!(
                    lw,
                    "{}:{}:{}",
                    loc.file(),
                    loc.line().format_into(&mut line_buf),
                    loc.column().format_into(&mut col_buf)
                );
            } else {
                let _ = write!(lw, "unknown");
            }
            let len = lw.cursor;
            std::str::from_utf8(&location_buf[..len]).unwrap_or("<invalid utf-8>")
        };

        let mut report_buf = [0u8; PANIC_REPORT_BUF_SIZE];
        let written = write_panic_report(
            &mut report_buf,
            component,
            thread_name,
            location_str,
            payload_str,
        );

        let unix_ts = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        if realtime {
            if !defer_report(component, unix_ts, &report_buf[..written]) {
                DEFERRED_DROPPED.fetch_add(1, Ordering::Relaxed);
            }
            PANIC_HOOK_ACTIVE.set(false);
            return;
        }

        persist_panic_report(component, unix_ts, &report_buf[..written]);
        PANIC_HOOK_ACTIVE.set(false);
        prev_hook(info);
    }));
}

/// Writes one rendered report to `<crash_directory>/crash-<unix_ts>-<component>.txt`
/// through a temporary file and an atomic rename. Runs only off the RT thread.
fn persist_panic_report(component: &str, unix_ts: u64, report: &[u8]) {
    let Some(cache_dir) = crash_directory() else {
        return;
    };
    if std::fs::create_dir_all(&cache_dir).is_err() {
        return;
    }

    #[cfg(unix)]
    {
        use std::fs::Permissions;
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&cache_dir, Permissions::from_mode(0o700));
    }

    let mut ts_buf = NumBuffer::new();
    let ts_str = unix_ts.format_into(&mut ts_buf);

    let mut filename_buf = [0u8; 128];
    let filename = {
        let mut lw = LimitWriter::new(&mut filename_buf);
        let _ = write!(lw, "crash-{}-{}.txt", ts_str, component);
        let len = lw.cursor;
        std::str::from_utf8(&filename_buf[..len]).unwrap_or("crash-unknown.txt")
    };

    let mut tmp_buf = [0u8; 128];
    let tmp_filename = {
        let mut lw = LimitWriter::new(&mut tmp_buf);
        let _ = write!(lw, "crash-{}-{}.tmp", ts_str, component);
        let len = lw.cursor;
        std::str::from_utf8(&tmp_buf[..len]).unwrap_or("crash-unknown.tmp")
    };

    let mut file_path = cache_dir.join(filename);
    let mut collision = 1u32;
    while file_path.exists() && collision < MAX_REPORT_COLLISIONS {
        file_path = cache_dir.join(format!("crash-{ts_str}-{component}-{collision}.txt"));
        collision += 1;
    }
    let tmp_file_path = cache_dir.join(tmp_filename);

    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }

    if let Ok(mut file) = options.open(&tmp_file_path) {
        if file.write_all(report).is_ok() {
            let _ = file.sync_all();
            drop(file);
            let _ = std::fs::rename(&tmp_file_path, &file_path);
            prune_old_crash_files(&cache_dir);
        } else {
            let _ = std::fs::remove_file(&tmp_file_path);
        }
    }
}

/// Marks or unmarks the current thread as a real-time audio thread.
///
/// A panic raised on a marked thread renders its report into a pre-allocated
/// slot instead of touching the filesystem; [`flush_deferred_panic_reports`]
/// persists it off the RT path. Hosts call this from the audio-thread setup and
/// clear it when processing stops.
pub fn set_current_thread_realtime(realtime: bool) {
    REALTIME_THREAD.with(|c| c.set(realtime));
}

/// Number of deferred slots available for RT panic reports.
const DEFERRED_SLOTS: usize = 4;

/// Maximum component label retained in a deferred slot (bytes).
const DEFERRED_COMPONENT_CAP: usize = 32;

const SLOT_EMPTY: u8 = 0;
const SLOT_WRITING: u8 = 1;
const SLOT_READY: u8 = 2;
const SLOT_CONSUMING: u8 = 3;

struct DeferredPayload {
    unix_ts: u64,
    component_len: usize,
    component: [u8; DEFERRED_COMPONENT_CAP],
    report_len: usize,
    report: [u8; PANIC_REPORT_BUF_SIZE],
}

struct DeferredSlot {
    state: AtomicU8,
    data: UnsafeCell<DeferredPayload>,
}

// SAFETY: access to `data` is serialized by `state`. A producer owns `data` only
// after the `EMPTY -> WRITING` CAS and publishes it with `WRITING -> READY`
// (Release); a consumer owns it only after the `READY -> CONSUMING` CAS (Acquire)
// and returns it with `CONSUMING -> EMPTY` (Release). No transition lets two
// parties hold `data` simultaneously.
unsafe impl Sync for DeferredSlot {}

static DEFERRED: [DeferredSlot; DEFERRED_SLOTS] = [const {
    DeferredSlot {
        state: AtomicU8::new(SLOT_EMPTY),
        data: UnsafeCell::new(DeferredPayload {
            unix_ts: 0,
            component_len: 0,
            component: [0u8; DEFERRED_COMPONENT_CAP],
            report_len: 0,
            report: [0u8; PANIC_REPORT_BUF_SIZE],
        }),
    }
}; DEFERRED_SLOTS];

static DEFERRED_DROPPED: AtomicU64 = AtomicU64::new(0);

/// Copies a rendered report into a free deferred slot without allocating or
/// performing I/O. Returns `false` when every slot is occupied.
fn defer_report(component: &str, unix_ts: u64, report: &[u8]) -> bool {
    for slot in &DEFERRED {
        if slot
            .state
            .compare_exchange(
                SLOT_EMPTY,
                SLOT_WRITING,
                Ordering::AcqRel,
                Ordering::Relaxed,
            )
            .is_err()
        {
            continue;
        }
        // SAFETY: the `EMPTY -> WRITING` transition grants this call exclusive
        // access to `data` until it publishes `READY` below.
        let data = unsafe { &mut *slot.data.get() };
        let label = component.as_bytes();
        let label_len = label.len().min(DEFERRED_COMPONENT_CAP);
        data.component[..label_len].copy_from_slice(&label[..label_len]);
        data.component_len = label_len;
        let report_len = report.len().min(PANIC_REPORT_BUF_SIZE);
        data.report[..report_len].copy_from_slice(&report[..report_len]);
        data.report_len = report_len;
        data.unix_ts = unix_ts;
        slot.state.store(SLOT_READY, Ordering::Release);
        return true;
    }
    false
}

/// Persists every pending RT panic report and returns how many were written.
///
/// Must be called from a non-RT thread (for example the host main thread).
/// Slots that are being written concurrently are skipped and remain for the
/// next call.
pub fn flush_deferred_panic_reports() -> usize {
    let mut flushed = 0;
    for slot in &DEFERRED {
        if slot
            .state
            .compare_exchange(
                SLOT_READY,
                SLOT_CONSUMING,
                Ordering::Acquire,
                Ordering::Relaxed,
            )
            .is_err()
        {
            continue;
        }
        // SAFETY: the `READY -> CONSUMING` transition grants exclusive read access
        // to `data`; producers cannot re-enter `WRITING` until `EMPTY` is published.
        let data = unsafe { &*slot.data.get() };
        let component =
            core::str::from_utf8(&data.component[..data.component_len]).unwrap_or("unknown");
        persist_panic_report(component, data.unix_ts, &data.report[..data.report_len]);
        slot.state.store(SLOT_EMPTY, Ordering::Release);
        flushed += 1;
    }
    flushed
}

/// Number of RT panic reports discarded because every deferred slot was full.
pub fn deferred_panic_reports_dropped() -> u64 {
    DEFERRED_DROPPED.load(Ordering::Relaxed)
}

#[cfg(test)]
#[path = "panic_hook_test.rs"]
mod tests;
