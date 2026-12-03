// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Typed errors for `.namb` binary file parsing.

/// Typed error for `.namb` file parsing.
///
/// Propagated directly via `?` into [`LoadError::Namb`](crate::loader::LoadError::Namb),
/// each variant corresponds to a specific integrity or format failure of the
/// binary file. Callers can inspect failures via
/// [`LoadError::code`](crate::loader::LoadError::code) or by matching
/// `LoadError::Namb(err)` with a wildcard fallback arm (`#[non_exhaustive]`).
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum NambError {
    /// Truncated file: insufficient bytes for the minimum header.
    #[error("file truncated: got {got} bytes, need at least {need}")]
    Truncated {
        /// Bytes available in the file.
        got: usize,
        /// Minimum bytes needed.
        need: usize,
    },

    /// Invalid magic number (not 0x4E414D42).
    #[error("invalid magic number: 0x{0:08X} (expected 0x4E414D42)")]
    InvalidMagic(u32),

    /// Unsupported `.namb` format version.
    #[error("unsupported .namb version: {0}")]
    InvalidVersion(u16),

    /// The `layout_type` byte is not one of the layouts defined for the
    /// declared format version. Treating an unknown layout as `Original`
    /// would silently mis-decode weights, so the file is rejected instead.
    #[error("unsupported weight layout type {layout_type} in NAMB v{version}")]
    UnsupportedLayout {
        /// Format version declaring the layout.
        version: u16,
        /// Raw `layout_type` byte read from the header.
        layout_type: u8,
    },

    /// The declared weight layout cannot describe the model architecture.
    ///
    /// For example, `GateMajorLstm` weights are only meaningful for an LSTM
    /// graph, and `Interleaved4WaveNet` only for a WaveNet graph.
    #[error("weight layout '{layout}' is incompatible with architecture '{architecture}'")]
    LayoutArchitectureMismatch {
        /// Layout name declared in the header.
        layout: &'static str,
        /// Architecture declared by the embedded model metadata.
        architecture: String,
    },

    /// The declared weight layout cannot describe this model geometry.
    #[error("weight layout '{layout}' is incompatible with this model geometry ({reason})")]
    LayoutGeometryMismatch {
        /// Layout name declared in the header.
        layout: &'static str,
        /// Geometry feature that the layout does not represent.
        reason: &'static str,
    },

    /// Weight section offset beyond file size.
    #[error("weights offset {offset} out of file bounds (file size: {file_len})")]
    WeightsOffsetOutOfBounds {
        /// Offset declared in the header.
        offset: usize,
        /// Total file size in bytes.
        file_len: usize,
    },

    /// Weight section offset smaller than the header size.
    #[error("invalid weights offset {offset} (smaller than header size {header_size})")]
    InvalidWeightsOffset {
        /// Offset declared in the header.
        offset: usize,
        /// Expected header size.
        header_size: usize,
    },

    /// CRC32 checksum of the weight section does not match.
    #[error("CRC32 mismatch: got 0x{got:08X}, expected 0x{expected:08X}")]
    CrcMismatch {
        /// CRC calculated from the data.
        got: u32,
        /// CRC declared in the header.
        expected: u32,
    },

    /// CRC32 missing in NAMB v2+ file (FLAG_HAS_CRC32 flag not set).
    #[error("CRC32 flag missing in NAMB v{version} file (FLAG_HAS_CRC32 not set)")]
    CrcMissing {
        /// NAMB file version.
        version: u16,
    },

    /// NAMB v1 file carries the `crc32 == 0` sentinel (no CRC32 recorded).
    ///
    /// The integrity policy requires a CRC32 for every NAMB file, including
    /// v1 — files written without a CRC32 are rejected rather than silently
    /// accepted. A genuine CRC32 equal to zero (probability 2⁻³²) would be
    /// indistinguishable from the sentinel; v1 producers must always record
    /// the real checksum.
    #[error(
        "NAMB v1 file has no CRC32 (crc32 == 0 sentinel) — \
         NAMB v1 files without CRC32 are not accepted by the integrity policy"
    )]
    CrcMissingV1,

    /// Number of floats in the weight section exceeds the maximum (defense-in-depth).
    #[error("weight section too large: {got} floats, maximum {max}")]
    WeightsTooLarge {
        /// Floating-point counts read from the file.
        got: usize,
        /// Maximum allowed number of floats (MAX_MODEL_BYTES/4).
        max: usize,
    },

    /// A weight value is non-finite (NaN, +Inf, or -Inf).
    #[error("weight at index {index} is not finite (value: {value:e})")]
    NonFiniteWeight {
        /// Index (0-based) of the non-finite float in the weights array.
        index: usize,
        /// The non-finite value.
        value: f32,
    },

    /// Header field contains an invalid value (non-finite, <= 0, etc.).
    #[error("invalid header field '{field}': {value:e} ({reason})")]
    InvalidHeaderField {
        /// Name of the header field.
        field: &'static str,
        /// The invalid value read.
        value: f32,
        /// Explanation of why the value is rejected.
        reason: &'static str,
    },

    /// The optional JSON metadata section between the header and the weights
    /// is not valid UTF-8.
    #[error("NAMB metadata section is not valid UTF-8 (offset {offset}, {len} bytes)")]
    MetadataNotUtf8 {
        /// Byte offset of the metadata section within the file.
        offset: usize,
        /// Length of the metadata section (excluding trailing null padding).
        len: usize,
    },

    /// The optional JSON metadata section between the header and the weights
    /// failed to parse as a `.nam` JSON model.
    #[error("NAMB metadata section is not valid .nam JSON: {0}")]
    MetadataJson(crate::loader::nam_json::JsonError),
}
