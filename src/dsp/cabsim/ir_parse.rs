// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! WAV/IR parsing: RIFF chunk scanning, header validation, sample reading and validation.
//!
//! Extracted from `loader.rs` (E-RF4).

use log::debug;

use std::io;

/// Maximum IR file size to guard against malformed/malicious WAVs (1 GiB).
pub(crate) const MAX_IR_FILE_SIZE: u64 = 1_073_741_824;

/// Maximum IR length in samples to guard against OOM (~4s @ 48kHz).
pub(crate) const MAX_IR_LENGTH: usize = 192_000;

/// Minimum size for a valid WAV header (44 bytes: RIFF + fmt + data).
pub(crate) const WAV_HEADER_MIN: usize = 44;

// RIFF chunk IDs.
const RIFF_ID: [u8; 4] = *b"RIFF";
const WAVE_ID: [u8; 4] = *b"WAVE";
const FMT_ID: [u8; 4] = *b"fmt ";
const DATA_ID: [u8; 4] = *b"data";

/// Standard uncompressed integer PCM format code (`0x0001`).
pub(crate) const WAV_FORMAT_PCM: u16 = 1;
/// IEEE 754 32-bit floating-point audio format code (`0x0003`).
pub(crate) const WAV_FORMAT_IEEE_FLOAT: u16 = 3;
/// WaveFormatExtensible header indicator (`0xFFFE`).
pub(crate) const WAV_FORMAT_EXTENSIBLE: u16 = 65534; // 0xFFFE

/// Minimum IR sample rate to guard against catastrophic upsampling and OOM (4 kHz).
pub(crate) const MIN_IR_SAMPLE_RATE: u32 = 4_000;

/// Maximum IR sample rate for stability and reasonable mem usage (384 kHz).
pub(crate) const MAX_IR_SAMPLE_RATE: u32 = 384_000;

/// Safety cap on the number of RIFF chunks scanned by [`find_chunk`] (F-20).
///
/// Zero-sized junk chunks advance the scan by only 8 bytes each, so a hostile
/// file (up to [`MAX_IR_FILE_SIZE`]) could otherwise force ~134 M scan
/// iterations (DoS). Beyond this cap the scan aborts with `None`, bounding
/// parse time even for malformed streams with thousands of junk chunks.
pub(crate) const MAX_CHUNKS_SCANNED: usize = 1024;

/// Reads and validates the file, guarding against oversized inputs.
///
/// The path is pre-checked with `metadata` (following symlinks), then opened
/// non-blocking on Unix so a FIFO without a writer cannot stall the loader.
/// The descriptor's file type is checked again after opening, which closes the
/// window in which the path could be swapped for a special file. Only regular
/// files are accepted; devices on platforms without a verified open semantics
/// are not covered by this guarantee.
///
/// Uses a single file-open to avoid TOCTOU races between metadata check and read,
/// delegating the bounded read and post-read length validation to [`read_ir_reader`].
pub(crate) fn read_file(path: &std::path::Path) -> io::Result<Vec<u8>> {
    ensure_regular_file(&std::fs::metadata(path)?, path)?;
    let mut file = open_ir_file(path)?;
    let metadata = file.metadata()?;
    ensure_regular_file(&metadata, path)?;
    let file_size = metadata.len();

    if file_size == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("IR WAV file is empty: {}", path.display()),
        ));
    }

    if file_size > MAX_IR_FILE_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "IR WAV file too large ({} bytes, max {})",
                file_size, MAX_IR_FILE_SIZE
            ),
        ));
    }

    if file_size < WAV_HEADER_MIN as u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "IR WAV file too small ({} bytes, min {})",
                file_size, WAV_HEADER_MIN
            ),
        ));
    }

    read_ir_reader(&mut file, Some(file_size as usize))
}

fn ensure_regular_file(metadata: &std::fs::Metadata, path: &std::path::Path) -> io::Result<()> {
    if metadata.is_file() {
        return Ok(());
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        format!("IR WAV path is not a regular file: {}", path.display()),
    ))
}

#[cfg(unix)]
fn open_ir_file(path: &std::path::Path) -> io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)
}

#[cfg(not(unix))]
fn open_ir_file(path: &std::path::Path) -> io::Result<std::fs::File> {
    std::fs::File::open(path)
}

/// Reads and validates an IR WAV stream from any `io::Read` source,
/// bounding reading to `MAX_IR_FILE_SIZE` and guarding against overflow or truncation.
pub(crate) fn read_ir_reader<R: io::Read>(
    reader: &mut R,
    hint_size: Option<usize>,
) -> io::Result<Vec<u8>> {
    use std::io::Read;

    let initial_cap = hint_size.unwrap_or(4096).min(MAX_IR_FILE_SIZE as usize);
    let mut data = Vec::with_capacity(initial_cap);

    // Bounded read: take up to MAX_IR_FILE_SIZE + 1 to detect overflow safely.
    let mut limited = reader.take(MAX_IR_FILE_SIZE + 1);
    limited.read_to_end(&mut data)?;

    if data.len() > MAX_IR_FILE_SIZE as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "IR WAV file too large (exceeds max {} bytes)",
                MAX_IR_FILE_SIZE
            ),
        ));
    }

    if data.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "IR WAV file is empty",
        ));
    }

    if data.len() < WAV_HEADER_MIN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "IR WAV file too small ({} bytes, min {})",
                data.len(),
                WAV_HEADER_MIN
            ),
        ));
    }

    debug!("[Loader] IR file read: {} bytes", data.len());
    Ok(data)
}

/// Parses a WAV byte buffer, returning (samples, sample_rate).
///
/// Handles PCM16, PCM24, and IEEE float32 in mono.
/// Scans for `"fmt "` and `"data"` chunks rather than assuming fixed offsets.
/// Production loading goes through [`parse_wav_stereo`]; this mono-only entry
/// point exists for the parser conformance suite.
#[cfg(test)]
pub(crate) fn parse_wav(data: &[u8]) -> io::Result<(Vec<f32>, u32)> {
    let (left, right, rate) = parse_wav_inner(data, 1)?;
    debug_assert!(
        right.is_none(),
        "mono parser must not return a right channel"
    );
    Ok((left, rate))
}

/// Parses a WAV byte buffer accepting mono or stereo, returning
/// `(left, optional right, sample_rate)` deinterleaved per channel.
pub(crate) fn parse_wav_stereo(data: &[u8]) -> io::Result<(Vec<f32>, Option<Vec<f32>>, u32)> {
    parse_wav_inner(data, 2)
}

fn parse_wav_inner(
    data: &[u8],
    max_channels: u16,
) -> io::Result<(Vec<f32>, Option<Vec<f32>>, u32)> {
    if data.len() < WAV_HEADER_MIN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "IR WAV: header too small ({} bytes, min {})",
                data.len(),
                WAV_HEADER_MIN
            ),
        ));
    }

    if data.len() > MAX_IR_FILE_SIZE as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "IR WAV: file too large ({} bytes, max {})",
                data.len(),
                MAX_IR_FILE_SIZE
            ),
        ));
    }

    if data[0..4] != RIFF_ID || data[8..12] != WAVE_ID {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "IR WAV: invalid RIFF/WAVE header",
        ));
    }

    let end = riff_end(data)?;

    let (fmt_offset, fmt_size) = find_chunk(data, &FMT_ID, 12, end).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "IR WAV: 'fmt ' chunk not found or truncated",
        )
    })?;

    let fmt = crate::loader::wav::parse_fmt_chunk(&data[fmt_offset..end], fmt_size, max_channels)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("IR WAV: {e}")))?;

    let raw_audio_format = fmt.raw_format;
    let audio_format = fmt.audio_format;
    let num_channels = fmt.channels;
    let sample_rate = fmt.sample_rate;
    let bits_per_sample = fmt.bits_per_sample;

    if !(MIN_IR_SAMPLE_RATE..=MAX_IR_SAMPLE_RATE).contains(&sample_rate) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "IR WAV: sample rate {} out of range ({}-{})",
                sample_rate, MIN_IR_SAMPLE_RATE, MAX_IR_SAMPLE_RATE
            ),
        ));
    }

    let (data_start, data_size) = find_data_chunk(data, end)?;

    let bytes_per_sample = fmt.alignment as usize;

    // `find_chunk` guarantees the declared payload fits in the RIFF container
    // (`[12, end)`). A payload that is not a whole number of samples is a
    // malformed stream, not audio to be silently dropped.
    let payload_len = data_size as usize;
    if !payload_len.is_multiple_of(bytes_per_sample) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "IR WAV: 'data' chunk size {} is not a multiple of {} bytes per sample",
                payload_len, bytes_per_sample
            ),
        ));
    }
    let num_samples = payload_len / bytes_per_sample;
    let channels = num_channels as usize;
    if !(1..=2).contains(&channels) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("IR WAV: unsupported channel count {num_channels} (only mono/stereo)"),
        ));
    }
    if !num_samples.is_multiple_of(channels) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "IR WAV: {num_samples} interleaved samples are not a multiple of {channels} channels"
            ),
        ));
    }
    let num_frames = num_samples / channels;
    if num_frames > MAX_IR_LENGTH {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "IR WAV: too many samples ({} samples/channel, max is {})",
                num_frames, MAX_IR_LENGTH
            ),
        ));
    }

    let mut samples = match audio_format {
        WAV_FORMAT_PCM => match bits_per_sample {
            16 => read_pcm16(&data[data_start..end], data_size),
            24 => read_pcm24(&data[data_start..end], data_size),
            32 => read_pcm32(&data[data_start..end], data_size),
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "IR WAV: unsupported PCM bit depth {} (only 16, 24, and 32 supported)",
                        bits_per_sample
                    ),
                ));
            }
        },
        WAV_FORMAT_IEEE_FLOAT if bits_per_sample == 32 => {
            read_float32(&data[data_start..end], data_size)
        }
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "IR WAV: unsupported format (audio_format={}, bits={})",
                    audio_format, bits_per_sample
                ),
            ));
        }
    };

    let fmt_label = match (raw_audio_format, audio_format, bits_per_sample) {
        (WAV_FORMAT_EXTENSIBLE, WAV_FORMAT_PCM, 16) => "extensible-PCM16",
        (WAV_FORMAT_EXTENSIBLE, WAV_FORMAT_PCM, 24) => "extensible-PCM24",
        (WAV_FORMAT_EXTENSIBLE, WAV_FORMAT_PCM, 32) => "extensible-PCM32",
        (WAV_FORMAT_EXTENSIBLE, WAV_FORMAT_IEEE_FLOAT, 32) => "extensible-float32",
        (_, WAV_FORMAT_PCM, 16) => "PCM16",
        (_, WAV_FORMAT_PCM, 24) => "PCM24",
        (_, WAV_FORMAT_PCM, 32) => "PCM32",
        (_, WAV_FORMAT_IEEE_FLOAT, 32) => "float32",
        _ => "unknown",
    };
    debug!(
        "[Loader] IR WAV parsed: {} channels, {} Hz, fmt={}, {} samples",
        num_channels, sample_rate, fmt_label, num_samples
    );

    if samples.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "IR WAV: no audio samples found",
        ));
    }

    validate_samples(&mut samples)?;

    let (left, right) = if channels == 2 {
        let mut left = Vec::with_capacity(num_frames);
        let mut right = Vec::with_capacity(num_frames);
        for frame in samples.chunks_exact(2) {
            left.push(frame[0]);
            right.push(frame[1]);
        }
        (left, Some(right))
    } else {
        (samples, None)
    };

    Ok((left, right, sample_rate))
}

/// Computes and validates the exclusive end offset of the declared RIFF
/// container (`8 + riff_size`).
///
/// The container must include the 12-byte RIFF/WAVE header and must not extend
/// beyond the bytes actually present. Every chunk scan and payload read is
/// restricted to `[12, end)`, so physically present bytes outside the declared
/// container are never interpreted as audio.
fn riff_end(data: &[u8]) -> io::Result<usize> {
    let riff_size = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let end = 8usize.checked_add(riff_size).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "IR WAV: RIFF size overflows the address space",
        )
    })?;
    if end < 12 || end > data.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "IR WAV: invalid RIFF size (declared container end {end}, buffer {})",
                data.len()
            ),
        ));
    }
    Ok(end)
}

/// Locates a RIFF chunk by its 4-byte ID within `[start_offset, end)`.
///
/// Returns `Some((data_offset, data_size))` where `data_offset` points to the
/// chunk's payload, or `None` if not found, if the scan exceeded
/// [`MAX_CHUNKS_SCANNED`] iterations (junk-chunk DoS guard — F-20), if a chunk
/// header or payload crosses the declared container end, or if the matched
/// chunk declares a payload that does not fit in `[start_offset, end)`.
///
/// Every offset and size is combined with checked arithmetic: a malformed
/// header can never wrap around into a valid-looking offset.
///
/// # Odd-sized terminal payloads
///
/// A matched chunk whose declared payload fits inside `[.., end)` is returned
/// without inspecting its pad byte. For an odd-sized chunk that ends exactly at
/// `end`, this is the tolerance of decision D-03 (no byte outside the container
/// is read). For an odd-sized chunk followed by more container bytes, the pad
/// byte lies inside the container and is not interpreted, so a missing pad
/// before a following chunk is not detected here.
pub(crate) fn find_chunk(
    data: &[u8],
    chunk_id: &[u8; 4],
    start_offset: usize,
    end: usize,
) -> Option<(usize, u32)> {
    let end = end.min(data.len());
    let mut pos = start_offset;
    let mut scanned = 0usize;
    loop {
        if scanned >= MAX_CHUNKS_SCANNED || pos > end {
            return None;
        }
        let header_end = pos.checked_add(8)?;
        if header_end > end {
            return None;
        }
        scanned += 1;
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]);
        if id == chunk_id {
            let payload_end = header_end.checked_add(size as usize)?;
            if payload_end > end {
                return None;
            }
            return Some((header_end, size));
        }
        let padded_size = (size as usize).checked_add(1)? & !1;
        pos = header_end.checked_add(padded_size)?;
    }
}

/// Locates the `data` chunk in a WAV file within `[12, end)`, returning
/// `(offset, size_in_bytes)`.
pub(crate) fn find_data_chunk(data: &[u8], end: usize) -> io::Result<(usize, u32)> {
    find_chunk(data, &DATA_ID, 12, end).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "IR WAV: 'data' chunk not found or truncated",
        )
    })
}

/// Validates samples are finite and flushes denormals (subnormals) to zero.
///
/// Catches NaN/Inf from corrupt float32 WAVs, and sanitizes denormals that
/// would degrade performance in SIMD DSP paths downstream.
pub(crate) fn validate_samples(samples: &mut [f32]) -> io::Result<()> {
    for s in samples.iter_mut() {
        if !s.is_finite() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "IR WAV: samples contain NaN or Infinity",
            ));
        }
        if !s.is_normal() && *s != 0.0 {
            *s = 0.0;
        }
    }
    Ok(())
}

/// Reads PCM16 mono samples as f32 in [-1.0, 1.0).
pub(crate) fn read_pcm16(data: &[u8], data_size: u32) -> Vec<f32> {
    let num_samples = (data_size as usize) / 2;
    let available = data.len() / 2;
    let n = num_samples.min(available);
    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        let offset = i * 2;
        let raw = i16::from_le_bytes([data[offset], data[offset + 1]]);
        let f = if raw >= 0 {
            raw as f32 / 32767.0
        } else {
            raw as f32 / 32768.0
        };
        samples.push(f);
    }
    samples
}

/// Reads PCM24 mono samples as f32 in [-1.0, 1.0).
pub(crate) fn read_pcm24(data: &[u8], data_size: u32) -> Vec<f32> {
    let num_samples = (data_size as usize) / 3;
    let available = data.len() / 3;
    let n = num_samples.min(available);
    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        let offset = i * 3;
        let b0 = data[offset] as i32;
        let b1 = data[offset + 1] as i32;
        let b2 = data[offset + 2] as i32;
        let raw = (b2 << 16) | (b1 << 8) | b0;
        let raw = if raw & 0x0080_0000 != 0 {
            raw | 0xFF00_0000u32 as i32
        } else {
            raw
        };
        let f = if raw >= 0 {
            raw as f32 / 8_388_607.0
        } else {
            raw as f32 / 8_388_608.0
        };
        samples.push(f);
    }
    samples
}

/// Reads PCM32 mono samples as f32 in [-1.0, 1.0).
pub(crate) fn read_pcm32(data: &[u8], data_size: u32) -> Vec<f32> {
    let num_samples = (data_size as usize) / 4;
    let available = data.len() / 4;
    let n = num_samples.min(available);
    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        let offset = i * 4;
        let raw = i32::from_le_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
        ]);
        let f = raw as f32 / 2_147_483_648.0;
        samples.push(f);
    }
    samples
}

/// Reads IEEE float32 mono samples directly (no conversion).
pub(crate) fn read_float32(data: &[u8], data_size: u32) -> Vec<f32> {
    let num_samples = (data_size as usize) / 4;
    let available = data.len() / 4;
    let n = num_samples.min(available);
    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        let offset = i * 4;
        let f = f32::from_le_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
        ]);
        samples.push(f);
    }
    samples
}

#[cfg(test)]
#[path = "ir_parse_test.rs"]
mod ir_parse_test;
