// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::DiagnosticBundle;
use std::fs::File;
use std::io::Write;

#[test]
fn test_purge_old_reports_in_dir() {
    let mut temp_dir = std::env::temp_dir();
    let unique_id = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(12345);
    temp_dir.push(format!("nam_purge_test_{unique_id}"));

    std::fs::create_dir_all(&temp_dir).expect("Failed to create temporary directory for test");

    let crash_txt = temp_dir.join("crash-1000-host.txt");
    let crash_tmp = temp_dir.join("crash-1001-host.tmp");
    let non_crash_file = temp_dir.join("keep_me.txt");
    let regular_log = temp_dir.join("normal.log");

    File::create(&crash_txt)
        .and_then(|mut f| f.write_all(b"panic 1"))
        .expect("create crash_txt");
    File::create(&crash_tmp)
        .and_then(|mut f| f.write_all(b"panic tmp"))
        .expect("create crash_tmp");
    File::create(&non_crash_file)
        .and_then(|mut f| f.write_all(b"do not delete"))
        .expect("create non_crash_file");
    File::create(&regular_log)
        .and_then(|mut f| f.write_all(b"log data"))
        .expect("create regular_log");

    // With max_age_secs = 3600, newly created files should NOT be purged.
    let count_preserved = DiagnosticBundle::purge_old_reports_in_dir(&temp_dir, 3600)
        .expect("purge with high threshold failed");
    assert_eq!(count_preserved, 0, "Recent files must not be purged");
    assert!(crash_txt.exists());
    assert!(crash_tmp.exists());
    assert!(non_crash_file.exists());
    assert!(regular_log.exists());

    // Sleep briefly to ensure duration_since(modified) >= 0 (or elapsed duration).
    std::thread::sleep(std::time::Duration::from_millis(15));

    // With max_age_secs = 0, all crash files (txt and tmp) must be purged.
    let count_purged = DiagnosticBundle::purge_old_reports_in_dir(&temp_dir, 0)
        .expect("purge with zero threshold failed");
    assert_eq!(count_purged, 2, "Both crash files should have been purged");
    assert!(!crash_txt.exists(), "crash-1000-host.txt must be removed");
    assert!(!crash_tmp.exists(), "crash-1001-host.tmp must be removed");
    assert!(non_crash_file.exists(), "keep_me.txt must be retained");
    assert!(regular_log.exists(), "normal.log must be retained");

    // Purging a non-existent directory must return Ok(0) without error.
    let nonexistent = temp_dir.join("nonexistent_subfolder");
    let res = DiagnosticBundle::purge_old_reports_in_dir(&nonexistent, 0);
    assert_eq!(res.unwrap(), 0);

    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_purge_old_reports_default_cache_invocable() {
    // Calling purge_old_reports with a reasonable threshold must succeed without error.
    let res = DiagnosticBundle::purge_old_reports(86400 * 30);
    assert!(res.is_ok(), "purge_old_reports must execute cleanly");
}

#[test]
fn test_diagnostic_bundle_renders_model_memory_bytes() {
    let bundle = DiagnosticBundle::capture().with_model_memory_bytes(1024 * 256);
    let rendered = bundle.render();
    assert!(
        rendered.contains("model.memory_bytes=262144"),
        "Rendered output must contain model.memory_bytes: {rendered}"
    );
    assert!(
        rendered.contains("Model memory footprint: 262144 bytes (256.0 KiB)"),
        "Rendered output must contain friendly memory footprint: {rendered}"
    );
}

#[test]
fn test_diagnostic_bundle_honest_scheduler_and_windows_pii_redaction() {
    use crate::common::diagnostics::{AudioMetadata, ModelInfo, RuntimeSnapshot};
    use crate::common::spsc::RtStatusFlags;

    let rt_flags = RtStatusFlags::new();
    // Simulate a non-default policy value so non-Linux/macOS reports UNSUPPORTED
    // while default (-1) reports UNKNOWN; neither fabricates FIFO/TIME_CONSTRAINT.
    rt_flags
        .rt_policy
        .store(1, std::sync::atomic::Ordering::Relaxed);
    let mut snapshot = RuntimeSnapshot::capture(&rt_flags, &AudioMetadata::default());
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    assert_eq!(snapshot.rt.scheduler, "UNSUPPORTED");
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    assert_ne!(snapshot.rt.scheduler, "UNSUPPORTED");

    snapshot.model = Some(ModelInfo {
        arch_label: "WaveNet".to_string(),
        path_basename: r"\\?\C:\Users\Alice\Models\Amp.nam".to_string(),
        ..Default::default()
    });
    let mut bundle = DiagnosticBundle::capture();
    bundle.runtime = snapshot;
    let bundle = bundle.with_model_memory_bytes(512 * 1024);
    let rendered = bundle.render();

    assert!(
        rendered.contains("model=Amp.nam"),
        "Basename must be preserved without directory PII: {rendered}"
    );
    assert!(
        !rendered.contains("Users\\Alice"),
        "Windows user directory must not leak in redacted bundle: {rendered}"
    );
    assert!(
        rendered.contains("model.memory_bytes=524288"),
        "Memory footprint must be present: {rendered}"
    );
    if cfg!(not(any(target_os = "linux", target_os = "macos"))) {
        assert!(
            rendered.contains("rt.scheduler=UNSUPPORTED"),
            "Non-Linux/macOS must honestly report UNSUPPORTED scheduler: {rendered}"
        );
    }
}

#[test]
fn t14_bundle_with_instance_id_does_not_bleed_global_state() {
    use crate::common::diagnostics::{
        ACTIVE_MODEL_MEMORY_BYTES, ACTIVE_MODEL_NAME, ACTIVE_SAMPLE_RATE,
    };
    use std::sync::atomic::Ordering;

    let prev_name = ACTIVE_MODEL_NAME
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let prev_rate = ACTIVE_SAMPLE_RATE.load(Ordering::Relaxed);
    let prev_mem = ACTIVE_MODEL_MEMORY_BYTES.load(Ordering::Relaxed);

    if let Ok(mut name) = ACTIVE_MODEL_NAME.write() {
        *name = "other_instance_amp.nam".to_string();
    }
    ACTIVE_SAMPLE_RATE.store(96_000, Ordering::Relaxed);
    ACTIVE_MODEL_MEMORY_BYTES.store(123_456, Ordering::Relaxed);

    let bundle = DiagnosticBundle::capture().with_instance_id(42);
    let mem = bundle.model_memory_bytes();
    let rendered = bundle.render();

    if let Ok(mut name) = ACTIVE_MODEL_NAME.write() {
        *name = prev_name;
    }
    ACTIVE_SAMPLE_RATE.store(prev_rate, Ordering::Relaxed);
    ACTIVE_MODEL_MEMORY_BYTES.store(prev_mem, Ordering::Relaxed);

    assert_eq!(mem, None);
    assert!(rendered.contains("instance_id=42"), "{rendered}");
    assert!(
        !rendered.contains("other_instance_amp.nam"),
        "global model name bled into instance bundle: {rendered}"
    );
    assert!(
        !rendered.contains("sample_rate=96000"),
        "global sample rate bled into instance bundle: {rendered}"
    );
    assert!(
        !rendered.contains("model.memory_bytes=123456"),
        "global model memory bled into instance bundle: {rendered}"
    );
}
