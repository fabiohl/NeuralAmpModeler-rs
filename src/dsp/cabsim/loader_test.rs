// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::*;

struct TempTestFile(std::path::PathBuf);

impl TempTestFile {
    fn new(name: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "nam_rs_cab_{}_{}_{}",
            std::process::id(),
            seq,
            name
        ));
        Self(path)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempTestFile {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).ok();
    }
}

fn temp_wav_path(name: &str) -> (TempTestFile, std::path::PathBuf) {
    let guard = TempTestFile::new(name);
    let path = guard.path().to_path_buf();
    (guard, path)
}

/// Helper function to create a programmatically generated mock Cab IR WAV file for testing.
fn create_temp_cab_ir_wav(name: &str) -> std::path::PathBuf {
    static NEXT_TEMP_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = NEXT_TEMP_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut path = std::env::temp_dir();
    path.push(format!(
        "nam_rs_test_fat_cab_{}_{}_{}.wav",
        name,
        std::process::id(),
        seq
    ));

    // Generate some mock IR samples (exponential decay sine wave)
    let samples: Vec<f32> = (0..512)
        .map(|i| {
            let t = i as f32 / 48_000.0;
            (2.0 * std::f32::consts::PI * 1000.0 * t).sin() * (-100.0 * t).exp()
        })
        .collect();

    // Write PCM16 mono WAV (which is standard and supported by the CabSim loader)
    write_pcm16_wav(&path, &samples, 48_000).expect("failed to write mock IR WAV");
    path
}

/// Loads the mock Cab IR WAV and verifies all metadata.
#[test]
fn test_load_fat_cab_wav() {
    let path = create_temp_cab_ir_wav("fat_cab");
    let ir = CabSimLoadedIr::load_from_path(&path, 0, IrLevelPolicy::Preserved)
        .expect("failed to load mock Cab IR WAV");

    assert_eq!(ir.sample_rate, 48_000, "expected 48 kHz effective rate");
    assert_eq!(ir.original_rate, 48_000, "expected 48 kHz original rate");
    assert!(!ir.samples_l.is_empty(), "IR samples must not be empty");
    assert_eq!(ir.policy, IrLevelPolicy::Preserved);
    assert!(
        ir.samples_l.iter().any(|&s| s.abs() > 0.0),
        "IR must contain non-zero samples"
    );
    std::fs::remove_file(path).ok();
}

/// Loads with resampling to 44.1 kHz.
#[test]
fn test_load_with_resample() {
    let path = create_temp_cab_ir_wav("resample");
    let ir = CabSimLoadedIr::load_from_path(&path, 44_100, IrLevelPolicy::Preserved)
        .expect("failed to load with resample");
    assert_eq!(ir.sample_rate, 44_100, "effective rate should be target");
    assert_eq!(ir.original_rate, 48_000);
    assert!(!ir.samples_l.is_empty());
    std::fs::remove_file(path).ok();
}

/// Loads with legacy peak normalization enabled.
#[test]
fn test_load_with_peak_normalization() {
    let path = create_temp_cab_ir_wav("normalize");
    let ir = CabSimLoadedIr::load_from_path(&path, 0, IrLevelPolicy::PeakNormalized)
        .expect("failed to load with peak normalization");
    assert_eq!(ir.policy, IrLevelPolicy::PeakNormalized);
    assert!(!ir.samples_l.is_empty());

    let peak = ir.samples_l.iter().fold(0.0f32, |acc, &s| acc.max(s.abs()));
    assert!(
        (peak - 1.0).abs() < 1e-6,
        "normalized peak should be ~1.0, got {}",
        peak
    );
    std::fs::remove_file(path).ok();
}

/// Loading a non-existent file must return an error, never panic.
#[test]
fn test_load_nonexistent_file() {
    let result = CabSimLoadedIr::load_from_path(
        std::path::Path::new("tests/__nonexistent__.wav"),
        0,
        IrLevelPolicy::Preserved,
    );
    assert!(result.is_err(), "nonexistent file must error");
}

/// Loading an empty file must return an error.
#[test]
fn test_load_empty_file() {
    let (_dir, path) = temp_wav_path("nam_rs_test_empty.wav");
    std::fs::write(&path, []).expect("failed to write empty file");
    let result = CabSimLoadedIr::load_from_path(&path, 0, IrLevelPolicy::Preserved);
    assert!(result.is_err(), "empty file must error");
}

/// Loading a file too small to be a valid WAV header must error.
#[test]
fn test_load_too_small() {
    let (_dir, path) = temp_wav_path("nam_rs_test_small.wav");
    std::fs::write(&path, [0u8; 30]).expect("failed to write small file");
    let result = CabSimLoadedIr::load_from_path(&path, 0, IrLevelPolicy::Preserved);
    assert!(result.is_err(), "file too small must error");
}

/// PCM16 mono WAV round-trip via the testing wav writer.
#[test]
fn test_load_pcm16_wav() {
    let samples: Vec<f32> = (0..1024).map(|i| (i as f32 * 0.001).sin()).collect();
    let (_dir, path) = temp_wav_path("nam_rs_test_pcm16.wav");

    // Write PCM16 using the format
    write_pcm16_wav(&path, &samples, 48_000).expect("failed to write PCM16 WAV");

    let ir = CabSimLoadedIr::load_from_path(&path, 0, IrLevelPolicy::Preserved)
        .expect("failed to load PCM16 WAV");
    assert_eq!(ir.sample_rate, 48_000);
    assert!(!ir.samples_l.is_empty());
}

/// Float32 mono WAV via the testing wav writer.
#[test]
fn test_load_float32_wav() {
    let samples: Vec<f32> = (0..1024).map(|i| (i as f32 * 0.002).sin()).collect();
    let (_dir, path) = temp_wav_path("nam_rs_test_f32.wav");

    crate::testing::wav::write_wav_f32(&path, &samples, 48_000).expect("failed to write f32 WAV");

    let ir = CabSimLoadedIr::load_from_path(&path, 0, IrLevelPolicy::Preserved)
        .expect("failed to load f32 WAV");
    assert_eq!(ir.sample_rate, 48_000);
    assert!(!ir.samples_l.is_empty());
}

/// Creates a minimal 44-byte WAV header with the given sample rate (PCM16 mono).
fn make_wav_header(sample_rate: u32) -> Vec<u8> {
    let mut buf = vec![0u8; 44];
    buf[0..4].copy_from_slice(b"RIFF");
    buf[4..8].copy_from_slice(&36u32.to_le_bytes()); // file_size - 8
    buf[8..12].copy_from_slice(b"WAVE");
    buf[12..16].copy_from_slice(b"fmt ");
    buf[16..20].copy_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    buf[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
    buf[22..24].copy_from_slice(&1u16.to_le_bytes()); // mono
    buf[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    buf[28..32].copy_from_slice(&(sample_rate.saturating_mul(2)).to_le_bytes()); // byte_rate
    buf[32..34].copy_from_slice(&2u16.to_le_bytes()); // block_align
    buf[34..36].copy_from_slice(&16u16.to_le_bytes()); // bits_per_sample
    buf[36..40].copy_from_slice(b"data");
    buf[40..44].copy_from_slice(&0u32.to_le_bytes()); // 0 data size
    buf
}

/// Rejects sample rates outside [4_000, 384_000] with InvalidData.
#[test]
fn test_reject_ir_extreme_sample_rate() {
    // 1 Hz — below MIN_IR_SAMPLE_RATE
    let buf = make_wav_header(1);
    let (_dir_min, path_min) = temp_wav_path("nam_rs_test_rate_1.wav");
    std::fs::write(&path_min, &buf).unwrap();
    match CabSimLoadedIr::load_from_path(&path_min, 0, IrLevelPolicy::Preserved) {
        Err(CabSimPairError::Ir(err)) => {
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
            assert!(
                err.to_string().contains("out of range"),
                "expected 'out of range' in: {}",
                err
            );
        }
        Err(other) => panic!("expected CabSimPairError::Ir, got: {other}"),
        Ok(_) => panic!("should reject 1 Hz sample rate"),
    }

    // 384_001 Hz — above MAX_IR_SAMPLE_RATE
    let buf_over = make_wav_header(384_001);
    let (_dir_over, path_over) = temp_wav_path("nam_rs_test_rate_384001.wav");
    std::fs::write(&path_over, &buf_over).unwrap();
    match CabSimLoadedIr::load_from_path(&path_over, 0, IrLevelPolicy::Preserved) {
        Err(CabSimPairError::Ir(err)) => {
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
            assert!(
                err.to_string().contains("out of range"),
                "expected 'out of range' in: {}",
                err
            );
        }
        Err(other) => panic!("expected CabSimPairError::Ir, got: {other}"),
        Ok(_) => panic!("should reject 384_001 Hz sample rate"),
    }

    // u32::MAX — above MAX_IR_SAMPLE_RATE (also overflows 32-bit byte_rate)
    let buf = make_wav_header(u32::MAX);
    let (_dir_max, path_max) = temp_wav_path("nam_rs_test_rate_max.wav");
    std::fs::write(&path_max, &buf).unwrap();
    match CabSimLoadedIr::load_from_path(&path_max, 0, IrLevelPolicy::Preserved) {
        Err(CabSimPairError::Ir(err)) => {
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
            let msg = err.to_string();
            assert!(
                msg.contains("out of range") || msg.contains("Invalid sample rate"),
                "expected rate error in: {}",
                msg
            );
        }
        Err(other) => panic!("expected CabSimPairError::Ir, got: {other}"),
        Ok(_) => panic!("should reject u32::MAX sample rate"),
    }
}

/// Writes a raw float32 mono WAV with arbitrary samples for denormal testing.
fn write_f32_wav_raw(
    path: &std::path::Path,
    samples: &[f32],
    sample_rate: u32,
) -> std::io::Result<()> {
    let num_samples = samples.len() as u32;
    let data_size = num_samples * 4;
    let file_size: u32 = 36 + data_size;
    let byte_rate = sample_rate * 4;
    let mut buf = Vec::with_capacity(44 + data_size as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&file_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&4u16.to_le_bytes()); // block_align
    buf.extend_from_slice(&32u16.to_le_bytes()); // bits_per_sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_size.to_le_bytes());
    for &s in samples {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(path, &buf)
}

/// Subnormal (denormal) samples are flushed to zero during validation.
#[test]
fn test_flush_denormal_ir_samples() {
    let denormal = f32::from_bits(0x0000_0001); // smallest positive subnormal
    let neg_denormal = f32::from_bits(0x8000_0001); // smallest negative subnormal
    let samples = vec![0.5f32, denormal, -0.3f32, neg_denormal, denormal];
    let (_dir, path) = temp_wav_path("nam_rs_test_denormal.wav");
    write_f32_wav_raw(&path, &samples, 48_000).unwrap();

    let ir = CabSimLoadedIr::load_from_path(&path, 0, IrLevelPolicy::Preserved)
        .expect("loading WAV with denormals should succeed (flushed, not rejected)");
    assert_eq!(ir.samples_l[0], 0.5);
    assert_eq!(
        ir.samples_l[1], 0.0,
        "positive subnormal should be flushed to 0.0"
    );
    assert_eq!(ir.samples_l[2], -0.3);
    assert_eq!(
        ir.samples_l[3], 0.0,
        "negative subnormal should be flushed to 0.0"
    );
    assert_eq!(
        ir.samples_l[4], 0.0,
        "second positive subnormal should be flushed to 0.0"
    );
}

/// Writes a minimal PCM16 mono WAV file for testing.
fn write_pcm16_wav(
    path: &std::path::Path,
    samples: &[f32],
    sample_rate: u32,
) -> std::io::Result<()> {
    let num_samples = samples.len() as u32;
    let data_size = num_samples * 2;
    let file_size: u32 = 36 + data_size;
    let byte_rate = sample_rate * 2;
    let block_align: u16 = 2;
    let bits_per_sample: u16 = 16;

    let mut buf = Vec::with_capacity(44 + data_size as usize);

    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&file_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");

    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&bits_per_sample.to_le_bytes());

    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_size.to_le_bytes());

    for &s in samples {
        let clamped = s.clamp(-1.0, 0.999969);
        let raw = (clamped * 32767.0) as i16;
        buf.extend_from_slice(&raw.to_le_bytes());
    }

    std::fs::write(path, &buf)
}

/// Helper function to write WAVE_FORMAT_EXTENSIBLE (0xFFFE / 65534) mono WAV files for testing.
fn write_extensible_wav(
    path: &std::path::Path,
    samples_f32: &[f32],
    sample_rate: u32,
    subformat_pcm: bool,
    bits_per_sample: u16,
) -> std::io::Result<()> {
    let bytes_per_sample = (bits_per_sample / 8) as usize;
    let data_size = (samples_f32.len() * bytes_per_sample) as u32;
    let fmt_chunk_size = 40u32; // Standard WAVEFORMATEXTENSIBLE size
    let file_size: u32 = 12 + (8 + fmt_chunk_size) + (8 + data_size);
    let byte_rate = sample_rate * (bits_per_sample as u32 / 8);
    let block_align = bits_per_sample / 8;

    let mut buf = Vec::with_capacity(file_size as usize + 8);

    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(file_size - 8).to_le_bytes());
    buf.extend_from_slice(b"WAVE");

    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&fmt_chunk_size.to_le_bytes());
    buf.extend_from_slice(&65534u16.to_le_bytes()); // WAV_FORMAT_EXTENSIBLE
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&bits_per_sample.to_le_bytes());
    buf.extend_from_slice(&22u16.to_le_bytes()); // cbSize (extension size)
    buf.extend_from_slice(&bits_per_sample.to_le_bytes()); // wValidBitsPerSample
    buf.extend_from_slice(&0u32.to_le_bytes()); // dwChannelMask

    // SubFormat GUID: first 4 bytes (Data1 LE) carry subformat code (1 = PCM, 3 = IEEE Float),
    // followed by the 12-byte KSDATAFORMAT_SUBTYPE_* GUID tail.
    let subformat_code: u16 = if subformat_pcm { 1 } else { 3 };
    buf.extend_from_slice(&subformat_code.to_le_bytes());
    buf.extend_from_slice(&[
        0x00, 0x00, // upper 2 bytes of Data1 (u32 LE)
        0x00, 0x00, // Data2 = 0x0000
        0x10, 0x00, // Data3 = 0x0010
        0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71, // Data4
    ]);

    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_size.to_le_bytes());

    if subformat_pcm && bits_per_sample == 24 {
        for &s in samples_f32 {
            let clamped = s.clamp(-1.0, 0.999999);
            let raw = if clamped >= 0.0 {
                (clamped * 8_388_607.0) as i32
            } else {
                (clamped * 8_388_608.0) as i32
            };
            let b0 = (raw & 0xFF) as u8;
            let b1 = ((raw >> 8) & 0xFF) as u8;
            let b2 = ((raw >> 16) & 0xFF) as u8;
            buf.extend_from_slice(&[b0, b1, b2]);
        }
    } else if !subformat_pcm && bits_per_sample == 32 {
        for &s in samples_f32 {
            buf.extend_from_slice(&s.to_le_bytes());
        }
    }

    std::fs::write(path, &buf)
}

/// Tests loading a 24-bit PCM WAVE_FORMAT_EXTENSIBLE IR (format 65534).
#[test]
fn test_load_extensible_pcm24_wav() {
    let samples: Vec<f32> = (0..512).map(|i| (i as f32 * 0.005).sin()).collect();
    let (_dir, path) = temp_wav_path("nam_rs_test_ext_pcm24.wav");

    write_extensible_wav(&path, &samples, 48_000, true, 24)
        .expect("failed to write extensible PCM24 WAV");

    let ir = CabSimLoadedIr::load_from_path(&path, 0, IrLevelPolicy::Preserved)
        .expect("failed to load extensible PCM24 WAV");
    assert_eq!(ir.sample_rate, 48_000);
    assert_eq!(ir.samples_l.len(), 512);

    for (orig, read) in samples.iter().zip(ir.samples_l.iter()) {
        assert!(
            (orig - read).abs() < 1e-4,
            "sample mismatch: orig={}, read={}",
            orig,
            read
        );
    }
}

/// Tests loading a 32-bit Float WAVE_FORMAT_EXTENSIBLE IR (format 65534).
#[test]
fn test_load_extensible_float32_wav() {
    let samples: Vec<f32> = (0..512).map(|i| (i as f32 * 0.005).cos()).collect();
    let (_dir, path) = temp_wav_path("nam_rs_test_ext_float32.wav");

    write_extensible_wav(&path, &samples, 48_000, false, 32)
        .expect("failed to write extensible Float32 WAV");

    let ir = CabSimLoadedIr::load_from_path(&path, 0, IrLevelPolicy::Preserved)
        .expect("failed to load extensible Float32 WAV");
    assert_eq!(ir.sample_rate, 48_000);
    assert_eq!(ir.samples_l.len(), 512);

    for (orig, read) in samples.iter().zip(ir.samples_l.iter()) {
        assert!((orig - read).abs() < 1e-6);
    }
}

/// IR resampling preserves sample count proportional to rate ratio.
#[test]
#[ignore = "long: parse and verify all NAM fixtures"]
fn test_ir_resample_rate_ratio_consistency() {
    let rate_pairs: &[(u32, u32)] = &[
        (48000, 44100), // downsampling
        (44100, 48000), // upsampling — triggers chunking
        (44100, 96000), // aggressive upsampling — strong chunking
        (96000, 48000), // 2:1 downsampling
        (88200, 48000), // fractional downsampling
        (48000, 96000), // 2:1 upsampling
    ];

    for &(input_rate, output_rate) in rate_pairs {
        let ir_len = 1024;
        let samples: Vec<f32> = (0..ir_len)
            .map(|i| {
                let t = i as f32 / input_rate as f32;
                (std::f32::consts::TAU * 500.0 * t).sin() * (-8.0 * t).exp()
            })
            .collect();

        let resampled = ir_resample::resample(&samples, input_rate, output_rate)
            .unwrap_or_else(|_| panic!("resample {}→{} failed", input_rate, output_rate));

        assert!(
            !resampled.is_empty(),
            "resampled IR must not be empty ({}→{})",
            input_rate,
            output_rate
        );

        for (i, &s) in resampled.iter().enumerate() {
            assert!(
                s.is_finite(),
                "non-finite sample at index {i} for {}→{}",
                input_rate,
                output_rate
            );
        }

        let theoretical_min =
            (ir_len as f64 * output_rate as f64 / input_rate as f64).ceil() as usize;
        assert!(
            resampled.len() >= theoretical_min,
            "resampled length {} below theoretical min {theoretical_min} for {}→{}",
            resampled.len(),
            input_rate,
            output_rate,
        );
    }
}

/// Long IR stress-test: verify chunking loop processes all samples.
#[test]
fn test_ir_resample_long_ir_chunking() {
    let input_rate = 44100u32;
    let output_rate = 48000u32;
    let ir_len = 65536;

    let samples: Vec<f32> = (0..ir_len)
        .map(|i| {
            let t = i as f32 / input_rate as f32;
            (std::f32::consts::TAU * 300.0 * t).sin() * (-4.0 * t).exp()
        })
        .collect();

    let resampled = ir_resample::resample(&samples, input_rate, output_rate)
        .expect("long IR resample should succeed");

    assert!(
        !resampled.is_empty(),
        "long IR resample output must not be empty"
    );

    let theoretical_min = (ir_len as f64 * output_rate as f64 / input_rate as f64).ceil() as usize;
    assert!(
        resampled.len() >= theoretical_min,
        "long IR: resampled length {} below theoretical min {theoretical_min}",
        resampled.len(),
    );

    for (i, &s) in resampled.iter().enumerate() {
        assert!(s.is_finite(), "long IR: non-finite sample at index {i}");
    }
}

/// Regression: downsampling an IR longer than `MAX_RESAMP_BUF` overran the input buffer.
#[test]
fn test_ir_resample_long_ir_downsampling() {
    let rate_pairs: &[(u32, u32)] = &[(48000, 44100), (96000, 48000), (192000, 44100)];
    for &(input_rate, output_rate) in rate_pairs {
        // 0.5 s, a typical cab IR.
        let ir_len = input_rate as usize / 2;
        assert!(ir_len > crate::dsp::pipeline::MAX_RESAMP_BUF);
        let samples: Vec<f32> = (0..ir_len)
            .map(|i| {
                let t = i as f32 / input_rate as f32;
                (std::f32::consts::TAU * 300.0 * t).sin() * (-4.0 * t).exp()
            })
            .collect();

        let resampled = ir_resample::resample(&samples, input_rate, output_rate)
            .unwrap_or_else(|e| panic!("resample {input_rate}→{output_rate} failed: {e}"));

        let theoretical_min =
            (ir_len as f64 * output_rate as f64 / input_rate as f64).ceil() as usize;
        assert!(
            resampled.len() >= theoretical_min,
            "resampled length {} below theoretical min {theoretical_min} for {input_rate}→{output_rate}",
            resampled.len(),
        );
        for (i, &s) in resampled.iter().enumerate() {
            assert!(
                s.is_finite(),
                "non-finite sample at index {i} for {input_rate}→{output_rate}"
            );
        }
    }
}

/// Regression for the resampler flush (Finding F-1).
///
/// The flush must drain only the polyphase FIR delay line (`TAPS_PER_PHASE`
/// input samples per phase), not concatenate whole `MAX_RESAMP_BUF` zero blocks.
///
/// A synthetic 35.109-sample IR converted from 44.1 kHz to 48 kHz must land
/// near `35_109 × 48_000 / 44_100 ≈ 38_214` samples plus a short FIR tail
/// (measured: 38_284). The defective implementation appended
/// `128 × 8_192 = 1_048_576` near-silent samples, producing 1.083.685 samples.
#[test]
fn test_ir_resample_flush_avoids_zero_flood() {
    let input_rate = 44_100u32;
    let output_rate = 48_000u32;
    let ir_len = 35_109usize;

    let samples: Vec<f32> = (0..ir_len)
        .map(|i| {
            let t = i as f32 / input_rate as f32;
            (std::f32::consts::TAU * 440.0 * t).sin() * (-6.0 * t).exp()
        })
        .collect();

    let resampled = ir_resample::resample(&samples, input_rate, output_rate)
        .expect("IR resample should succeed");

    // Measured: 38_284 samples (38_214 ratio term + ~70-sample FIR tail).
    assert!(
        (38_200..=38_300).contains(&resampled.len()),
        "flush must yield ~38.2k samples, got {} (the 1_048_576-sample flood is a regression)",
        resampled.len()
    );
    assert!(
        resampled.len() < 1_083_685,
        "resampled length {} matches the zero-flood defect",
        resampled.len()
    );
    assert!(
        resampled.iter().all(|s| s.is_finite()),
        "resampled IR must contain only finite samples"
    );
}

/// Tests that loading a CabSim IR captures metadata and file size in `LogBuffer`.
#[test]
fn test_cab_sim_ir_log_buffer_observability() {
    let _ = crate::common::diagnostics::NamLogger::init(crate::common::diagnostics::LoggerConfig {
        level_filter: log::LevelFilter::Debug,
        emit_stderr: false,
        buffer_capacity: None,
    });

    let path = create_temp_cab_ir_wav("log_obs");
    let file_size = std::fs::metadata(&path).expect("metadata").len() as usize;

    let ir = CabSimLoadedIr::load_from_path(&path, 0, IrLevelPolicy::Preserved)
        .expect("failed to load IR WAV");
    assert_eq!(ir.sample_rate, 48_000);

    let buffer =
        crate::common::diagnostics::NamLogger::log_buffer().expect("LogBuffer should be available");
    let snapshot = buffer.snapshot();

    let has_loading = snapshot.iter().any(|r| {
        r.message.contains("[Loader] Loading policy-aware IR from")
            && r.message.contains(&format!("{} bytes", file_size))
    });
    let has_success = snapshot
        .iter()
        .any(|r| r.message.contains("[Loader] Policy IR loaded:") && r.message.contains("mono"));

    std::fs::remove_file(path).ok();

    assert!(
        has_loading,
        "LogBuffer must capture '[Loader] Loading policy-aware IR from' with file size in bytes"
    );
    assert!(
        has_success,
        "LogBuffer must capture '[Loader] Policy IR loaded:' with mono channel layout"
    );
}

fn write_stereo_f32_wav(
    path: &std::path::Path,
    interleaved: &[f32],
    sample_rate: u32,
) -> std::io::Result<()> {
    let channels: u16 = 2;
    let data_size = (interleaved.len() * 4) as u32;
    let byte_rate = sample_rate * u32::from(channels) * 4;
    let mut buf = Vec::with_capacity(44 + data_size as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_size).to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&3u16.to_le_bytes());
    buf.extend_from_slice(&channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&(channels * 4).to_le_bytes());
    buf.extend_from_slice(&32u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_size.to_le_bytes());
    for &s in interleaved {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(path, &buf)
}

#[test]
fn stereo_loaded_ir_preserves_linked_channel_difference() {
    let (_guard, path) = temp_wav_path("stereo_level_policy.wav");
    let mut interleaved = Vec::new();
    for n in 0..256 {
        let l = ((n as f32 + 1.0) * 0.01).sin() * 0.5;
        interleaved.push(l);
        interleaved.push(l * 0.5);
    }
    write_stereo_f32_wav(&path, &interleaved, 48_000).expect("write stereo wav");

    let ir = CabSimLoadedIr::load_from_path(&path, 48_000, IrLevelPolicy::LoudnessNormalized)
        .expect("load stereo policy IR");
    let right = ir.samples_r.as_ref().expect("stereo right channel");
    assert_eq!(ir.samples_l.len(), right.len());
    assert_eq!(ir.sample_rate, 48_000);
    assert!(ir.applied_gain_db.is_finite());

    let e_l: f64 = ir
        .samples_l
        .iter()
        .map(|&s| f64::from(s) * f64::from(s))
        .sum();
    let e_r: f64 = right.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    let delta_db = 10.0 * (e_l / e_r).log10();
    // Measured: 6.0206 dB preserved by the single linked scalar
    assert!((delta_db - 6.020_6).abs() < 0.01, "delta {delta_db} dB");
}

#[test]
fn mono_loaded_ir_matches_legacy_length_and_policy() {
    let (_guard, path) = temp_wav_path("mono_level_policy.wav");
    let samples: Vec<f32> = (0..64).map(|n| (n as f32 * 0.1).cos() * 0.25).collect();
    write_f32_wav_raw(&path, &samples, 48_000).expect("write mono wav");

    let ir = CabSimLoadedIr::load_from_path(&path, 0, IrLevelPolicy::Preserved)
        .expect("load mono policy IR");
    assert!(ir.samples_r.is_none());
    assert_eq!(ir.samples_l, samples);
    assert_eq!(ir.applied_gain_db, 0.0);
}

#[test]
fn legacy_nam_plugin_unit_impulse_dc_gain_matches_effective_rate() {
    let cases: &[(u32, u32)] = &[
        (44_100, 48_000),
        (96_000, 48_000),
        (48_000, 96_000),
        (48_000, 48_000),
    ];

    for &(src_rate, dst_rate) in cases {
        let mut samples = vec![0.0f32; 256];
        samples[0] = 1.0;
        let (_guard, path) = temp_wav_path(&format!("legacy_gain_{src_rate}_{dst_rate}.wav"));
        write_f32_wav_raw(&path, &samples, src_rate).expect("write impulse wav");

        let ir = CabSimLoadedIr::load_from_path(&path, dst_rate, IrLevelPolicy::LegacyNamPlugin)
            .expect("load legacy policy impulse IR");
        assert_eq!(ir.original_rate, src_rate);
        assert_eq!(ir.sample_rate, dst_rate);

        let dc_sum: f64 = ir.samples_l.iter().map(|&s| f64::from(s)).sum();
        let expected = 10_f64.powf(-18.0 / 20.0) * (48_000.0 / f64::from(dst_rate));
        let err = (dc_sum - expected).abs();
        // Measured: 44100->48000 err=3.380e-7, 96000->48000 err=3.874e-8,
        //           48000->96000 err=3.108e-9, 48000->48000 err=6.327e-9.
        assert!(
            err < 2e-3,
            "LegacyNamPlugin DC gain mismatch for {src_rate}->{dst_rate}: got {dc_sum:.8}, expected {expected:.8}, err={err:.3e}"
        );
    }
}
