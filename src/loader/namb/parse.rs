// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Main parser for `.namb` binary files.

use super::super::nam_json::{NamMetadata, NamModelData, WeightsLayout, is_a2_model};
use super::error::NambError;
use super::fallback::make_fallback_model_data;
use super::header::{FLAG_HAS_CRC32, NambHeader, check_crc, layout_name, v1_crc_is_missing};
use log::{debug, info};

/// Rejects layouts that cannot describe the parsed architecture.
///
/// The decoder trusts `layout_type` when interpreting the weight stream, so an
/// incoherent header would otherwise apply the wrong transposition and change
/// the audio silently. Only combinations proven invalid are rejected.
fn validate_layout_for_model(
    layout: WeightsLayout,
    model_data: &NamModelData,
) -> std::result::Result<(), NambError> {
    match layout {
        WeightsLayout::Original => Ok(()),
        WeightsLayout::GateMajorLstm => {
            if model_data.architecture == "LSTM" {
                Ok(())
            } else {
                Err(NambError::LayoutArchitectureMismatch {
                    layout: layout_name(layout),
                    architecture: model_data.architecture.clone(),
                })
            }
        }
        WeightsLayout::Interleaved4WaveNet => {
            if model_data.architecture != "WaveNet" {
                return Err(NambError::LayoutArchitectureMismatch {
                    layout: layout_name(layout),
                    architecture: model_data.architecture.clone(),
                });
            }
            if is_a2_model(model_data) {
                return Err(NambError::LayoutGeometryMismatch {
                    layout: layout_name(layout),
                    reason: "A2 topology (fast-path or scalar dynamic) is not representable",
                });
            }
            Ok(())
        }
    }
}

/// Loads a model in the `.namb` binary format, returning a typed [`NambError`].
///
/// Every failure is an inspectable [`NambError`] variant (see [`NambError`]
/// for the full list).
///
/// # Errors
///
/// Returns [`NambError::Truncated`] for files shorter than the header or with
/// a weight section not aligned to 4 bytes, [`NambError::InvalidMagic`] for a
/// bad signature, [`NambError::InvalidVersion`] for unsupported versions,
/// [`NambError::WeightsOffsetOutOfBounds`] / [`NambError::InvalidWeightsOffset`]
/// for invalid weight offsets, [`NambError::CrcMismatch`] /
/// [`NambError::CrcMissing`] / [`NambError::CrcMissingV1`] for CRC integrity
/// failures, [`NambError::WeightsTooLarge`] / [`NambError::NonFiniteWeight`] /
/// [`NambError::InvalidHeaderField`] for invalid weight/header data, and
/// [`NambError::MetadataNotUtf8`] / [`NambError::MetadataJson`] for a malformed
/// optional JSON metadata section.
pub fn parse_namb(data: &[u8]) -> std::result::Result<NamModelData, NambError> {
    if (data.len() as u64) > crate::loader::loaded_model_pair::MAX_MODEL_BYTES {
        return Err(NambError::WeightsTooLarge {
            got: data.len() / 4,
            max: super::MAX_FLOAT_COUNT,
        });
    }
    let header_size = std::mem::size_of::<NambHeader>();

    // 1. Reads the header (alignment-safe, validated magic + version)
    let header = NambHeader::from_slice(data)?;

    let hdr_version = header.version;
    let hdr_weights_offset = header.weights_offset as usize;
    let hdr_flags = header.flags;
    let file_size = data.len();
    info!(
        "[Loader] .namb header v{} — weights_offset={}, flags=0x{:02X}, file_size={}",
        hdr_version, hdr_weights_offset, hdr_flags, file_size
    );

    // 2. Validates the weights offset before touching any other section.
    let weights_offset = header.weights_offset as usize;
    if weights_offset > data.len() {
        return Err(NambError::WeightsOffsetOutOfBounds {
            offset: weights_offset,
            file_len: data.len(),
        });
    }
    if weights_offset < header_size {
        return Err(NambError::InvalidWeightsOffset {
            offset: weights_offset,
            header_size,
        });
    }

    // 3. Integrity Validation (CRC32), evaluated before the metadata JSON.
    // The CRC covers the JSON section in v2, so corrupting metadata must be
    // reported as an integrity failure, not as a parse failure. In v1 the CRC
    // covers only the weights section; JSON errors still surface after a valid
    // CRC because that section is not part of the checksum.
    let version = header.version;
    let crc32_header = header.crc32;

    if version >= 2 && (hdr_flags & 0xE0) != 0 {
        log::warn!(
            "[Loader] Invalid header flags rejected: field='flags', value=0x{:02X} (reserved bits 5-7 set, v{})",
            hdr_flags,
            version
        );
        return Err(NambError::InvalidHeaderField {
            field: "flags",
            value: hdr_flags as f32,
            reason: "reserved flag bits 5-7 must be zero in NAMB v2+",
        });
    }

    if version >= 2 && hdr_flags & FLAG_HAS_CRC32 == 0 {
        // Structured rejection diagnostic (CRC integrity policy).
        log::warn!(
            "[Loader] Invalid CRC rejected: field='crc32', value=0 (FLAG_HAS_CRC32 absent, v{}), offset_bytes={}",
            version,
            std::mem::offset_of!(NambHeader, crc32)
        );
        return Err(NambError::CrcMissing { version });
    }

    if version == 1 && v1_crc_is_missing(crc32_header) {
        // Structured rejection diagnostic (CRC integrity policy).
        log::warn!(
            "[Loader] Invalid CRC rejected: field='crc32', value=0 (v1 sentinel), offset_bytes={}",
            std::mem::offset_of!(NambHeader, crc32)
        );
        return Err(NambError::CrcMissingV1);
    }

    check_crc(data, version, weights_offset, crc32_header)?;
    debug!(
        "[Loader] .namb CRC32 validated (v{}, crc=0x{:08X})",
        version, crc32_header
    );

    // 4. Validates the declared layout. An unknown byte in v2 is rejected
    // instead of being silently interpreted as `Original`.
    let layout = header.try_get_layout()?;

    // 5. Reads the JSON metadata section (optional in .namb, but common)
    // If weights_offset > header_size, there is a JSON between them.
    let mut model_data = if weights_offset > header_size {
        let json_bytes = &data[header_size..weights_offset];
        // Truncate nulls if present (the NAMB buffer is usually padded)
        let actual_json = if let Some(pos) = json_bytes.iter().position(|&b| b == 0) {
            &json_bytes[..pos]
        } else {
            json_bytes
        };

        if !actual_json.is_empty() {
            debug!(
                "[Loader] .namb JSON metadata section: {} bytes",
                actual_json.len()
            );
            let json_str =
                std::str::from_utf8(actual_json).map_err(|_| NambError::MetadataNotUtf8 {
                    offset: header_size,
                    len: actual_json.len(),
                })?;
            crate::loader::nam_json::parse_nam_json(json_str).map_err(NambError::MetadataJson)?
        } else {
            debug!("[Loader] .namb has no JSON metadata — using fallback defaults");
            make_fallback_model_data()
        }
    } else {
        debug!("[Loader] .namb has no JSON metadata gap — using fallback defaults");
        make_fallback_model_data()
    };

    // 6. Cross-validates the layout against the embedded architecture and
    // geometry. These combinations are provably unrepresentable: the decoder
    // would apply an LSTM transposition to a non-LSTM graph, or interpret
    // heterogeneous A2 kernels as a uniform Interleaved-4 layout.
    validate_layout_for_model(layout, &model_data)?;
    model_data.weights_layout = layout;

    // 7. Reads the binary weights
    let weights_raw = &data[weights_offset..];
    if !weights_raw.len().is_multiple_of(4) {
        let expected_len = weights_offset + weights_raw.len() + (4 - weights_raw.len() % 4);
        return Err(NambError::Truncated {
            got: data.len(),
            need: expected_len,
        });
    }
    let float_count = weights_raw.len() / 4;
    // Defense-in-depth: cap to MAX_MODEL_BYTES / 4 (already protected by src/loader/build.rs, duplicated here)
    if float_count > super::MAX_FLOAT_COUNT {
        return Err(NambError::WeightsTooLarge {
            got: float_count,
            max: super::MAX_FLOAT_COUNT,
        });
    }
    let mut weights = Vec::with_capacity(float_count);

    for (i, chunk) in weights_raw.chunks_exact(4).enumerate() {
        let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !val.is_finite() {
            // Structured rejection diagnostic for off-RT triage. The byte
            // offset is the absolute file offset of the offending f32 slot
            // (weights section start + element index × 4).
            log::warn!(
                "[Loader] Invalid field rejected: field='weights[{}]', value={:?}, offset_bytes={}",
                i,
                val,
                weights_offset + i * 4
            );
            return Err(NambError::NonFiniteWeight {
                index: i,
                value: val,
            });
        }
        weights.push(val);
    }

    // Populates header metadata into the final NamModelData
    let sample_rate_header = header.sample_rate;
    let input_level_header = header.input_level_dbu;
    let output_level_header = header.output_level_dbu;

    debug!(
        "[Loader] .namb weights read: {} floats, sample_rate={:.0}, in_level={:.1}, out_level={:.1}",
        float_count, sample_rate_header, input_level_header, output_level_header
    );

    if !sample_rate_header.is_finite() {
        // Structured rejection diagnostic. `offset_of!` yields the byte
        // offset of the field within the packed header (also the absolute file
        // offset, since the header starts at file byte 0).
        log::warn!(
            "[Loader] Invalid field rejected: field='sample_rate', value={:?}, offset_bytes={}",
            sample_rate_header,
            std::mem::offset_of!(NambHeader, sample_rate)
        );
        return Err(NambError::InvalidHeaderField {
            field: "sample_rate",
            value: sample_rate_header,
            reason: "must be finite",
        });
    }
    if sample_rate_header <= 0.0 {
        return Err(NambError::InvalidHeaderField {
            field: "sample_rate",
            value: sample_rate_header,
            reason: "must be > 0.0",
        });
    }
    // Enforce u32 representability for sample_rate and finiteness for calibration dBu levels.
    if !crate::loader::sample_rate::rate_is_representable_u32(sample_rate_header) {
        log::warn!(
            "[Loader] Invalid field rejected: field='sample_rate', value={:?}, offset_bytes={}",
            sample_rate_header,
            std::mem::offset_of!(NambHeader, sample_rate)
        );
        return Err(NambError::InvalidHeaderField {
            field: "sample_rate",
            value: sample_rate_header,
            reason: "must be a positive integer representable as u32",
        });
    }
    if !input_level_header.is_finite() {
        log::warn!(
            "[Loader] Invalid field rejected: field='input_level_dbu', value={:?}, offset_bytes={}",
            input_level_header,
            std::mem::offset_of!(NambHeader, input_level_dbu)
        );
        return Err(NambError::InvalidHeaderField {
            field: "input_level_dbu",
            value: input_level_header,
            reason: "must be finite",
        });
    }
    // Reject non-finite output calibration levels before merging into metadata.
    if !output_level_header.is_finite() {
        log::warn!(
            "[Loader] Invalid field rejected: field='output_level_dbu', value={:?}, offset_bytes={}",
            output_level_header,
            std::mem::offset_of!(NambHeader, output_level_dbu)
        );
        return Err(NambError::InvalidHeaderField {
            field: "output_level_dbu",
            value: output_level_header,
            reason: "must be finite",
        });
    }
    let version_header = header.version;

    model_data.weights = weights;
    model_data.sample_rate = Some(sample_rate_header);

    // Updates metadata if it exists
    if let Some(ref mut metadata) = model_data.metadata {
        metadata.input_level_dbu = Some(input_level_header);
        metadata.output_level_dbu = Some(output_level_header);
    } else {
        model_data.metadata = Some(NamMetadata {
            date: None,
            name: None,
            modeled_by: None,
            gear_make: None,
            gear_model: None,
            gear_type: None,
            tone_type: None,
            training: None,
            input_level_dbu: Some(input_level_header),
            output_level_dbu: Some(output_level_header),
            loudness: Some(-18.0),
        });
    }

    // If the version is null (fallback), gets it from the header string
    if model_data.version.is_none() {
        let end_idx = header
            .version_str
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(32);
        let version_str = String::from_utf8_lossy(&header.version_str[..end_idx]).into_owned();
        model_data.version = Some(version_str);
    }

    let arch = model_data.architecture.as_str();
    info!(
        "[Loader] .namb v{} loaded (arch={}, {} weights, layout={:?})",
        version_header, arch, float_count, model_data.weights_layout
    );

    Ok(model_data)
}
