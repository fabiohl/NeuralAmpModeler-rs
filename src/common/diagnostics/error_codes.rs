// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Typed error codes for precise failure triage.
//!
//! Numeric code convention:
//! - **E1xxx**: Model loading (I/O, parse, build)
//! - **E2xxx**: Audio backend / processing (init, stream, resampler, RT)
//! - **E3xxx**: SPSC / inter-thread communication
//! - **E4xxx**: Runtime / CLI (parsing, commands)
//! - **E5xxx**: System / hardware (CPU features, memory)
//!
//! ### Range reservation
//!
//! The **E2xxx–E4xxx** ranges are **reserved for downstream integrations**
//! (e.g., plugin wrappers, standalone hosts, offline renderers). They are declared here so the range
//! allocation is a single source of truth, but this host-agnostic core crate
//! never constructs them: the core library does not own an audio backend, an
//! SPSC host loop, or a CLI, and must not assume one. Downstream crates emit
//! these codes through the same diagnostic engine when wiring the core into
//! their own host surfaces. Changes to this reservation must be synchronized
//! with `docs/architecture.md` (§6).
//!
//! The **exceptions** to this rule are the validation codes constructed by
//! the core crate itself:
//! [`InvalidCabsimPartitionSize`](NamErrorCode::InvalidCabsimPartitionSize)
//! (E2202, `ConvEngine::new` with `partition_size == 0`),
//! [`ResamplerBuildFailed`](NamErrorCode::ResamplerBuildFailed) (E2200, the
//! typed `NamResampler::new` / `new_linear` constructors when a
//! sample rate is outside `4_000..=384_000` Hz),
//! [`HostFormatContractViolation`](NamErrorCode::HostFormatContractViolation)
//! (E2304, the planar multichannel helpers and `PlanarRoute` when supplied
//! channel planes or frame blocks violate the declared geometry), and
//! [`InvalidSpscCapacity`](NamErrorCode::InvalidSpscCapacity) (E3103, the
//! `setup_spsc` constructor when `capacity == 0` or `capacity * 4` overflows).
//! All are pure parameter validation errors, not host/backend surfaces.

use std::fmt;

/// Structured error code for precise failure triage.
///
/// Each variant maps to exactly one failure scenario. The numeric code
/// (used in the support block) follows the convention:
/// - **E1xxx**: Model loading (I/O, parse, build)
/// - **E2xxx**: Audio backend / processing (init, stream, resampler, RT)
/// - **E3xxx**: SPSC / inter-thread communication
/// - **E4xxx**: Runtime / CLI (parsing, commands)
/// - **E5xxx**: System / hardware (CPU features, memory)
///
/// The **E2xxx–E4xxx** ranges are reserved for downstream integrations
/// (e.g., plugin wrappers, standalone hosts, offline renderers) and are never constructed by this
/// host-agnostic core crate, except [`ResamplerBuildFailed`](NamErrorCode::ResamplerBuildFailed)
/// (E2200), [`InvalidCabsimPartitionSize`](NamErrorCode::InvalidCabsimPartitionSize) (E2202),
/// [`HostFormatContractViolation`](NamErrorCode::HostFormatContractViolation) (E2304),
/// and [`InvalidSpscCapacity`](NamErrorCode::InvalidSpscCapacity) (E3103),
/// which are constructor-parameter validation errors. See the module documentation.
///
/// # Examples
///
/// `NamErrorCode` implements [`std::error::Error`], so it converts into a
/// boxed trait object through `?` without manual mapping — and
/// [`LoadError::code`](crate::loader::LoadError::code) bridges a structured
/// loader failure onto the same code space:
///
/// ```
/// use neural_amp_modeler_rs::prelude::*;
///
/// fn validate(sample_rate: u32) -> Result<(), Box<dyn std::error::Error>> {
///     if sample_rate == 0 {
///         return Err(NamErrorCode::NamJsonInvalidSampleRate.into());
///     }
///     Ok(())
/// }
///
/// assert!(validate(48_000).is_ok());
/// assert!(validate(0).is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum NamErrorCode {
    // E1xxx — Model Loading
    /// Model file not found on the filesystem.
    FileNotFound,
    /// I/O read error while accessing the model file.
    FileReadError,
    /// Unknown file extension (expected .nam or .namb).
    UnknownExtension,
    /// Failed to parse JSON in .nam format.
    NamJsonParseError,
    /// Model JSON envelope is invalid or missing required keys (version, architecture, config, weights).
    NamJsonInvalidEnvelope,
    /// JSON `weights` array exceeds float limit (MAX_WEIGHTS).
    NamJsonWeightsExceedLimit,
    /// JSON `metadata.training` field exceeds size limit (1 MiB).
    NamJsonTrainingTooLarge,
    /// JSON `metadata.training` field exceeds tree depth limit.
    NamJsonTrainingTooDeep,
    /// JSON `config.submodels` array exceeds the maximum count (8).
    NamJsonSubmodelsExceedLimit,
    /// JSON `config.submodels` exceeds container recursion depth limit.
    NamJsonSubmodelsTooDeep,
    /// JSON weight value is non-finite (NaN, +Inf, -Inf).
    NamJsonWeightNotFinite,
    /// JSON `sample_rate` field contains an invalid value (non-finite or <= 0).
    NamJsonInvalidSampleRate,
    /// JSON topology exceeds OOM safety limits (MAX_LAYERS or MAX_HIDDEN_SIZE).
    NamJsonUnsupportedTopology,
    /// JSON version string is not parseable as SemVer.
    NamJsonInvalidVersionFormat,
    /// JSON version is outside the supported range (min 0.5.0, max 0.7.x).
    NamJsonUnsupportedVersion,
    /// LSTM model has multi-channel I/O (NeuralAmpModeler-rs supports mono only).
    NamJsonUnsupportedMultiChannel,
    /// JSON activation name is not recognized by the NAMcore activation map.
    NamJsonUnknownActivation,
    /// JSON `condition_dsp` sample rate disagrees with its parent WaveNet.
    NamJsonSampleRateMismatch,
    /// JSON generic-value materialization exceeded the document-wide budget
    /// before the over-budget payload was fully allocated.
    NamJsonValueExceedsLimit,
    /// JSON generic-value materialization exceeded the structural depth limit.
    NamJsonValueTooDeep,
    /// Model metadata float is non-finite or outside the plausible range
    /// (`input_level_dbu`, `output_level_dbu`, `loudness`, `head_scale`).
    InvalidMetadata,
    /// NAMB non-finite weight detected in binary weight section.
    NambNonFiniteWeight,
    /// NAMB header field contains an invalid value (non-finite, <= 0, etc.).
    NambInvalidHeaderField,
    /// .namb CRC32 checksum does not match expected value.
    NambCrc32Mismatch,
    /// CRC32 integrity metadata missing (.namb v2+ flag absent, or v1 `crc32 == 0` sentinel).
    NambCrc32Missing,
    /// Invalid .namb magic signature.
    NambInvalidMagic,
    /// Unsupported .namb format version.
    NambUnsupportedVersion,
    /// Truncated .namb file (smaller than the minimum header).
    NambTruncated,
    /// Declared neural architecture is not supported (neither WaveNet nor LSTM).
    UnsupportedArchitecture,
    /// WaveNet/LSTM topology not detectable from the configuration.
    TopologyDetectionFailed,
    /// Weight count inconsistent with network geometry.
    WeightCountMismatch,
    /// Generic failure building the model via the dispatcher.
    ModelBuildFailed,
    /// Model file exceeds the maximum allowed size (256 MiB).
    ModelTooLarge,
    /// Model topology metadata is invalid or inconsistent (slimmable channel
    /// mismatch, non-divisor convolution `groups`, empty allowed list, etc.).
    InvalidModelTopology,
    /// Sequential configuration contains an empty models array.
    SequentialEmptyModels,
    /// Sequential child model is missing required envelope fields.
    SequentialIncompleteChild,
    /// Sequential adjacent model stages have mismatched channel counts.
    SequentialChannelMismatch,
    /// Sequential child models have conflicting sample rates.
    SequentialSampleRateMismatch,
    /// Sequential root model must not contain top-level weights.
    SequentialTopLevelWeightsNotEmpty,
    /// Sequential nesting depth exceeds maximum limit.
    SequentialRecursionDepthExceeded,
    /// Linear architecture requires equal channel counts or one input/output channel.
    LinearInvalidChannels,
    /// Linear weights count does not match channel configuration.
    LinearWeightCountMismatch,
    /// Sequential child budget is breached: per-level `config.models` count,
    /// total tree child count, or aggregate child weights exceeds the Rust
    /// DoS-hardening caps (C++ NAMcore applies no limit; declared robustness
    /// divergence).
    SequentialChildrenExceedLimit,
    /// Model feature topology is invalid or inconsistent (slimmable per-array
    /// channel mismatch, LSTM `input_size != in_channels`, non-divisor
    /// ConvNet `groups`, etc.).
    InvalidFeatureTopology,
    /// WAV audio file format is invalid or unsupported.
    WavInvalidFormat,
    /// WAV audio file is truncated, corrupt, or contains invalid chunks.
    WavInvalidFile,

    // E2xxx — Audio Backend / Processing
    // Reserved for downstream integrations (e.g., plugin wrappers, standalone hosts).
    // This host-agnostic core crate constructs only the three DSP validation
    // exceptions documented on `ResamplerBuildFailed` (E2200),
    // `InvalidCabsimPartitionSize` (E2202), and
    // `HostFormatContractViolation` (E2304).
    /// Failed to initialize the audio backend (context/core).
    AudioInitFailed,
    /// Failed to connect the audio stream.
    StreamError,
    /// Failed to build the NamResampler (native Polyphase Sinc).
    ///
    /// Constructed by the core crate's own `NamResampler::new` /
    /// `new_linear` constructors (E2200) when a sample rate is outside
    /// the supported `4_000..=384_000` Hz window; allocation failures surface
    /// separately as [`OutOfMemory`](Self::OutOfMemory). Downstream host
    /// integrations also emit this code for their own generic rebuild
    /// failures. See `docs/architecture.md` §6.
    ResamplerBuildFailed,
    /// SPSC resampler channel full (rebuild discarded).
    ResamplerChannelFull,
    /// Cab-sim partition size must be positive (`ConvEngine::new` invariant).
    ///
    /// Unlike most E2xxx codes (which are reserved for downstream
    /// integrations and never constructed by this core crate), this code is
    /// one of the three core-constructed E2xxx exceptions: it is a DSP
    /// constructor-parameter validation error returned by the core crate's
    /// own `ConvEngine::new` when a host passes `partition_size == 0`
    /// (transient host init, config reset, or incorrect public-API usage).
    /// The other two are [`ResamplerBuildFailed`](Self::ResamplerBuildFailed)
    /// (E2200) and
    /// [`HostFormatContractViolation`](Self::HostFormatContractViolation)
    /// (E2304). See `docs/architecture.md` §6.
    InvalidCabsimPartitionSize,
    /// Permission denied for real-time scheduling (no RT privileges).
    RtPriorityDenied,
    /// Failed to set CPU affinity on the DSP thread.
    CpuAffinityFailed,
    /// Audio processing exceeded the deadline budget.
    ProcessingOverload,
    /// Oversampling scratch buffer capacity exceeded.
    OsScratchCapacity,
    /// Failed to write CPU DMA latency PM QoS request.
    PmQosWriteFailed,
    /// Permission denied accessing `/dev/cpu_dma_latency`.
    PmQosAccessDenied,
    /// Hardware audio sink probe failed.
    HwSinkProbeFailed,
    /// Hardware audio sink probe timed out.
    HwSinkProbeTimeout,
    /// Hardware audio sink probe output was truncated.
    HwSinkProbeTruncated,
    /// Failed to query OS memory page size.
    PageSizeQueryFailed,
    /// Host log quiescence barrier stalled.
    HostLogQuiescenceStalled,
    /// Host callback quiescence barrier stalled.
    HostCallQuiescenceStalled,
    /// Failed to query real-time thread scheduling policy.
    RtGetSchedFailed,
    /// The audio host renegotiated a format diverging from the strict
    /// contract (e.g. non-planar, incorrect channel count).
    ///
    /// Constructed by the core crate's planar multichannel helpers and planar
    /// route when supplied channel planes or frame blocks violate the declared
    /// geometry, alongside downstream host emissions. See `docs/architecture.md`
    /// §6.
    HostFormatContractViolation,
    /// Non-finite audio input (NaN/Inf) contained and zeroed.
    NonFiniteInputContained,
    /// Requested CPU core index is out of bounds.
    CpuOutOfBounds,
    /// Audio sample rate mismatch between host and engine.
    RateMismatch,
    /// Failed to apply real-time thread scheduling policy.
    RtSchedFailed,
    /// The audio backend lost fatal connectivity (stream error or post-streaming
    /// disconnect) and the host is terminating observably — fail-fast.
    BackendFailure,

    // E3xxx — SPSC / Communication
    /// CLI→DSP parameter SPSC channel full.
    ParamChannelFull,
    /// Overflow detected in the Garbage Collection (GC) channel.
    GcOverflow,
    /// Corrupted GC overflow buffer slot (inconsistent type/pointer).
    GcCorrupted,
    /// Invalid SPSC channel capacity (must be greater than 0 and capacity * 4 must not overflow).
    InvalidSpscCapacity,
    /// Failed to apply slimmable channel slice.
    SlimmableSliceFailed,
    /// Failed to reset slimmable submodel state.
    SlimmableResetFailed,

    // E4xxx — Runtime / CLI
    // Reserved for downstream integrations (e.g., CLI tools, plugin wrappers):
    // this host-agnostic core crate never constructs these variants.
    /// Invalid gain value (not a valid f32 number).
    InvalidGainValue,
    /// Unknown CLI command.
    UnknownCommand,
    /// Failed to configure the Ctrl-C handler.
    CtrlCHandlerFailed,
    /// Failed to load a cab-sim impulse response (WAV file).
    IrLoadFailed,

    // E5xxx — System / Hardware
    /// Memory allocation failed (OOM) — layout overflow or allocator exhaustion.
    OutOfMemory,
    /// Reserved, discontinued: no runtime check emits this code. x86-64-v3 is a
    /// compile-time guarantee (`src/lib.rs`); a pre-v3 host fails with SIGILL.
    /// Kept so the `Exxxx` catalog stays in sync; the number is not reused.
    UnsupportedCpuArchitecture,
}

/// Convenience type alias for `NamErrorCode`.
pub type NamError = NamErrorCode;

impl NamErrorCode {
    /// Returns the numeric code in "Exxxx" format.
    pub fn code(self) -> &'static str {
        match self {
            Self::FileNotFound => "E1100",
            Self::FileReadError => "E1101",
            Self::UnknownExtension => "E1102",
            Self::NamJsonParseError => "E1200",
            Self::NamJsonWeightsExceedLimit => "E1206",
            Self::NamJsonTrainingTooLarge => "E1207",
            Self::NamJsonTrainingTooDeep => "E1208",
            Self::NamJsonSubmodelsExceedLimit => "E1209",
            Self::NamJsonSubmodelsTooDeep => "E1210",
            Self::NamJsonWeightNotFinite => "E1211",
            Self::NamJsonInvalidSampleRate => "E1214",
            Self::NamJsonUnsupportedTopology => "E1215",
            Self::NamJsonInvalidVersionFormat => "E1216",
            Self::NamJsonUnsupportedVersion => "E1217",
            Self::NamJsonUnsupportedMultiChannel => "E1218",
            Self::NamJsonUnknownActivation => "E1221",
            Self::NamJsonSampleRateMismatch => "E1315",
            Self::NamJsonValueExceedsLimit => "E1222",
            Self::NamJsonValueTooDeep => "E1223",
            Self::InvalidMetadata => "E1219",
            Self::NamJsonInvalidEnvelope => "E1220",
            Self::NambNonFiniteWeight => "E1212",
            Self::NambInvalidHeaderField => "E1213",
            Self::NambCrc32Mismatch => "E1201",
            Self::NambCrc32Missing => "E1205",
            Self::NambInvalidMagic => "E1202",
            Self::NambUnsupportedVersion => "E1203",
            Self::NambTruncated => "E1204",
            Self::UnsupportedArchitecture => "E1300",
            Self::TopologyDetectionFailed => "E1301",
            Self::WeightCountMismatch => "E1302",
            Self::ModelBuildFailed => "E1303",
            Self::ModelTooLarge => "E1304",
            Self::InvalidModelTopology => "E1305",
            Self::SequentialEmptyModels => "E1306",
            Self::SequentialIncompleteChild => "E1307",
            Self::SequentialChannelMismatch => "E1308",
            Self::SequentialSampleRateMismatch => "E1309",
            Self::SequentialTopLevelWeightsNotEmpty => "E1310",
            Self::SequentialRecursionDepthExceeded => "E1311",
            Self::LinearInvalidChannels => "E1312",
            Self::LinearWeightCountMismatch => "E1313",
            Self::SequentialChildrenExceedLimit => "E1314",
            Self::InvalidFeatureTopology => "E1316",
            Self::WavInvalidFormat => "E1400",
            Self::WavInvalidFile => "E1401",
            Self::AudioInitFailed => "E2100",
            Self::StreamError => "E2101",
            Self::ResamplerBuildFailed => "E2200",
            Self::ResamplerChannelFull => "E2201",
            Self::InvalidCabsimPartitionSize => "E2202",
            Self::RtPriorityDenied => "E2300",
            Self::CpuAffinityFailed => "E2301",
            Self::ProcessingOverload => "E2001",
            Self::OsScratchCapacity => "E2004",
            Self::PmQosWriteFailed => "E2111",
            Self::PmQosAccessDenied => "E2112",
            Self::HwSinkProbeFailed => "E2113",
            Self::HwSinkProbeTimeout => "E2114",
            Self::HwSinkProbeTruncated => "E2115",
            Self::PageSizeQueryFailed => "E2120",
            Self::HostLogQuiescenceStalled => "E2130",
            Self::HostCallQuiescenceStalled => "E2131",
            Self::RtGetSchedFailed => "E2303",
            Self::HostFormatContractViolation => "E2304",
            Self::NonFiniteInputContained => "E2305",
            Self::CpuOutOfBounds => "E2306",
            Self::RateMismatch => "E2307",
            Self::RtSchedFailed => "E2308",
            Self::BackendFailure => "E2302",
            Self::ParamChannelFull => "E3100",
            Self::GcOverflow => "E3101",
            Self::GcCorrupted => "E3102",
            Self::InvalidSpscCapacity => "E3103",
            Self::SlimmableSliceFailed => "E3104",
            Self::SlimmableResetFailed => "E3105",
            Self::InvalidGainValue => "E4100",
            Self::UnknownCommand => "E4101",
            Self::CtrlCHandlerFailed => "E4102",
            Self::IrLoadFailed => "E4103",
            Self::OutOfMemory => "E5000",
            Self::UnsupportedCpuArchitecture => "E5001",
        }
    }

    /// Returns a human-readable message for GUI display.
    pub fn message(self) -> &'static str {
        match self {
            Self::FileNotFound => "File not found",
            Self::FileReadError => "File read error",
            Self::UnknownExtension => "Unknown extension",
            Self::NamJsonParseError => "Invalid JSON format",
            Self::NamJsonInvalidEnvelope => {
                "Model JSON envelope is invalid or missing required keys (version, architecture, config, weights)"
            }
            Self::NamJsonWeightsExceedLimit => "JSON weights exceed limit",
            Self::NamJsonTrainingTooLarge => "Training metadata too large",
            Self::NamJsonTrainingTooDeep => "Training metadata too deeply nested",
            Self::NamJsonSubmodelsExceedLimit => "Submodels count exceeds limit (max 8)",
            Self::NamJsonSubmodelsTooDeep => "Container nesting too deep",
            Self::NamJsonWeightNotFinite => "JSON weight is non-finite (NaN/Inf)",
            Self::NamJsonInvalidSampleRate => {
                "JSON sample_rate is invalid (must be finite and > 0)"
            }
            Self::NamJsonUnsupportedTopology => {
                "JSON topology exceeds OOM safety limits (MAX_LAYERS or MAX_HIDDEN_SIZE)"
            }
            Self::NamJsonInvalidVersionFormat => "JSON version string is not parseable as SemVer",
            Self::NamJsonUnsupportedVersion => {
                "JSON version is outside the supported range (min 0.5.0, max 0.7.x)"
            }
            Self::NamJsonUnsupportedMultiChannel => {
                "LSTM model has multi-channel I/O (only mono supported)"
            }
            Self::NamJsonUnknownActivation => {
                "JSON activation type is not recognized (unknown ActivationType name)"
            }
            Self::NamJsonSampleRateMismatch => {
                "condition_dsp sample rate disagrees with the parent WaveNet model"
            }
            Self::NamJsonValueExceedsLimit => {
                "JSON payload exceeds the document-wide materialization budget"
            }
            Self::NamJsonValueTooDeep => "JSON payload is nested too deeply",
            Self::InvalidMetadata => {
                "Model metadata float is non-finite or outside the plausible range"
            }
            Self::NambNonFiniteWeight => "NAMB weight is non-finite (NaN/Inf)",
            Self::NambInvalidHeaderField => "NAMB header field is invalid",
            Self::NambCrc32Mismatch => "CRC32 checksum mismatch",
            Self::NambCrc32Missing => "CRC32 integrity metadata missing",
            Self::NambInvalidMagic => "Invalid signature",
            Self::NambUnsupportedVersion => "Unsupported version",
            Self::NambTruncated => "Corrupted/truncated file",
            Self::UnsupportedArchitecture => "Unsupported architecture",
            Self::TopologyDetectionFailed => "Topology detection failed",
            Self::WeightCountMismatch => "Weight count mismatch",
            Self::ModelBuildFailed => "Model build failed",
            Self::ModelTooLarge => "Model file too large",
            Self::InvalidModelTopology => "Invalid model topology",
            Self::SequentialEmptyModels => {
                "Sequential configuration contains an empty models array"
            }
            Self::SequentialIncompleteChild => {
                "Sequential child model is missing required envelope fields"
            }
            Self::SequentialChannelMismatch => {
                "Sequential adjacent model stages have mismatched channel counts"
            }
            Self::SequentialSampleRateMismatch => {
                "Sequential child models have conflicting sample rates"
            }
            Self::SequentialTopLevelWeightsNotEmpty => {
                "Sequential root model must not contain top-level weights"
            }
            Self::SequentialRecursionDepthExceeded => {
                "Sequential nesting depth exceeds maximum limit"
            }
            Self::LinearInvalidChannels => {
                "Linear architecture requires equal channel counts or one input/output channel"
            }
            Self::LinearWeightCountMismatch => {
                "Linear weights count does not match channel configuration"
            }
            Self::SequentialChildrenExceedLimit => {
                "Sequential child budget exceeded (models array / tree count / aggregate weights)"
            }
            Self::InvalidFeatureTopology => {
                "Model feature topology is invalid or inconsistent (slimmable per-array mismatch, LSTM input_size mismatch, non-divisor ConvNet groups)"
            }
            Self::WavInvalidFormat => "WAV file format is invalid or unsupported",
            Self::WavInvalidFile => "WAV file is truncated, corrupt, or contains invalid chunks",
            Self::AudioInitFailed => "Audio backend initialization failed",
            Self::StreamError => "Audio stream error",
            Self::ResamplerBuildFailed => "Resampler build failed",
            Self::ResamplerChannelFull => "Resampler channel full",
            Self::InvalidCabsimPartitionSize => {
                "Cab-sim partition size must be positive (ConvEngine::new invariant)"
            }
            Self::RtPriorityDenied => "Real-time priority denied",
            Self::CpuAffinityFailed => "CPU affinity setting failed",
            Self::ProcessingOverload => "Processing deadline exceeded",
            Self::OsScratchCapacity => "Oversampling scratch buffer capacity exceeded",
            Self::PmQosWriteFailed => "Failed to write CPU DMA latency PM QoS request",
            Self::PmQosAccessDenied => "Permission denied accessing /dev/cpu_dma_latency",
            Self::HwSinkProbeFailed => "Hardware audio sink probe failed",
            Self::HwSinkProbeTimeout => "Hardware audio sink probe timed out",
            Self::HwSinkProbeTruncated => "Hardware audio sink probe output was truncated",
            Self::PageSizeQueryFailed => "Failed to query OS memory page size",
            Self::HostLogQuiescenceStalled => "Host log quiescence barrier stalled",
            Self::HostCallQuiescenceStalled => "Host callback quiescence barrier stalled",
            Self::RtGetSchedFailed => "Failed to query real-time thread scheduling policy",
            Self::HostFormatContractViolation => {
                "Audio host format contract violation (expected planar float stereo)"
            }
            Self::NonFiniteInputContained => {
                "Non-finite audio input (NaN/Inf) contained and zeroed"
            }
            Self::CpuOutOfBounds => "Requested CPU core index is out of bounds",
            Self::RateMismatch => "Audio sample rate mismatch between host and engine",
            Self::RtSchedFailed => "Failed to apply real-time thread scheduling policy",
            Self::BackendFailure => "Audio backend failure",
            Self::ParamChannelFull => "Parameter channel full",
            Self::GcOverflow => "Garbage collection overflow",
            Self::GcCorrupted => "Garbage collection corruption",
            Self::InvalidSpscCapacity => {
                "Invalid SPSC channel capacity (must be greater than 0 and capacity * 4 must not overflow)"
            }
            Self::SlimmableSliceFailed => "Failed to apply slimmable channel slice",
            Self::SlimmableResetFailed => "Failed to reset slimmable submodel state",
            Self::InvalidGainValue => "Invalid gain value",
            Self::UnknownCommand => "Unknown command",
            Self::CtrlCHandlerFailed => "Ctrl-C handler setup failed",
            Self::IrLoadFailed => "Cab-sim IR load failed",
            Self::OutOfMemory => "Out of memory",
            Self::UnsupportedCpuArchitecture => {
                "Host CPU lacks required x86-64-v3 feature set (AVX2/FMA)"
            }
        }
    }

    /// Returns an actionable, en-US suggestion for resolving this error.
    ///
    /// Used as the default hint when a diagnostic is built from a code alone
    /// (for example [`crate::loader::LoadError::to_diagnostic`]).
    pub fn user_hint(self) -> &'static str {
        match self {
            Self::FileNotFound => {
                "Check that the model path exists and points to the expected file."
            }
            Self::FileReadError => {
                "Check the file permissions and make sure no other process holds the file."
            }
            Self::UnknownExtension => {
                "Use a .nam, .namb or .wav file; other extensions are not loaded."
            }
            Self::NamJsonParseError | Self::NamJsonInvalidEnvelope => {
                "Re-export the model from its trainer; the file is not a valid .nam JSON envelope."
            }
            Self::NamJsonWeightsExceedLimit
            | Self::NamJsonTrainingTooLarge
            | Self::NamJsonTrainingTooDeep
            | Self::NamJsonSubmodelsExceedLimit
            | Self::NamJsonSubmodelsTooDeep
            | Self::NamJsonValueExceedsLimit
            | Self::NamJsonValueTooDeep
            | Self::ModelTooLarge => {
                "The model exceeds an engine safety limit; use a smaller or simpler model."
            }
            Self::NamJsonWeightNotFinite | Self::NambNonFiniteWeight => {
                "The model contains NaN or infinite values; re-train or re-export it."
            }
            Self::NamJsonInvalidSampleRate
            | Self::NamJsonSampleRateMismatch
            | Self::SequentialSampleRateMismatch => {
                "Re-export the model with a single positive integer sample rate."
            }
            Self::NamJsonUnsupportedTopology
            | Self::NamJsonUnsupportedVersion
            | Self::NamJsonUnsupportedMultiChannel
            | Self::NamJsonUnknownActivation
            | Self::UnsupportedArchitecture
            | Self::TopologyDetectionFailed => {
                "Update the engine or re-export the model with an architecture this build supports."
            }
            Self::NamJsonInvalidVersionFormat => {
                "Re-export the model with a valid SemVer version string."
            }
            Self::InvalidMetadata => {
                "Model metadata has out-of-range values; correct the metadata and re-export."
            }
            Self::NambInvalidHeaderField | Self::NambInvalidMagic => {
                "The .namb header is invalid; re-export the file with a current exporter."
            }
            Self::NambCrc32Mismatch | Self::NambCrc32Missing | Self::NambTruncated => {
                "The .namb file is corrupted; obtain a fresh copy or re-export it."
            }
            Self::NambUnsupportedVersion => {
                "This .namb format version is not supported; re-export it with a supported version."
            }
            Self::WeightCountMismatch
            | Self::ModelBuildFailed
            | Self::InvalidModelTopology
            | Self::InvalidFeatureTopology
            | Self::SlimmableSliceFailed => {
                "The model layout is inconsistent; verify the architecture configuration and channel counts."
            }
            Self::SequentialEmptyModels
            | Self::SequentialIncompleteChild
            | Self::SequentialChannelMismatch
            | Self::SequentialTopLevelWeightsNotEmpty
            | Self::SequentialRecursionDepthExceeded
            | Self::SequentialChildrenExceedLimit => {
                "Check the container composition: child models, channel counts and sample rates must agree."
            }
            Self::LinearInvalidChannels | Self::LinearWeightCountMismatch => {
                "Check the linear model channel and weight dimensions in the exported file."
            }
            Self::WavInvalidFormat | Self::WavInvalidFile => {
                "Use a mono or stereo PCM16, PCM24 or float32 WAV impulse response."
            }
            Self::AudioInitFailed
            | Self::StreamError
            | Self::HostFormatContractViolation
            | Self::NonFiniteInputContained
            | Self::RateMismatch
            | Self::BackendFailure => {
                "Check the host audio backend configuration and restart the audio device."
            }
            Self::ResamplerBuildFailed
            | Self::PmQosWriteFailed
            | Self::PmQosAccessDenied
            | Self::PageSizeQueryFailed
            | Self::CpuOutOfBounds
            | Self::CtrlCHandlerFailed => {
                "Check the operating system configuration for this resource and retry."
            }
            Self::ResamplerChannelFull
            | Self::HostLogQuiescenceStalled
            | Self::HostCallQuiescenceStalled
            | Self::ParamChannelFull
            | Self::GcOverflow
            | Self::GcCorrupted
            | Self::SlimmableResetFailed => {
                "Retry the operation; if it persists, restart the host session."
            }
            Self::InvalidCabsimPartitionSize
            | Self::InvalidSpscCapacity
            | Self::InvalidGainValue
            | Self::UnknownCommand => {
                "The parameter value is outside the supported range; adjust it and retry."
            }
            Self::RtPriorityDenied
            | Self::CpuAffinityFailed
            | Self::RtGetSchedFailed
            | Self::RtSchedFailed => {
                "Grant real-time scheduling permissions to the audio process or run without RT priority."
            }
            Self::ProcessingOverload | Self::OsScratchCapacity => {
                "Lower the processing load: use a smaller model, disable oversampling or raise the buffer size."
            }
            Self::HwSinkProbeFailed | Self::HwSinkProbeTimeout | Self::HwSinkProbeTruncated => {
                "Check that the audio hardware is connected and not claimed by another application."
            }
            Self::IrLoadFailed => {
                "Check the impulse response file: mono or stereo WAV at a supported sample rate."
            }
            Self::OutOfMemory => "Close other applications or load a smaller model.",
            Self::UnsupportedCpuArchitecture => {
                "Use a CPU with the required instruction set (x86-64-v3: AVX2, FMA)."
            }
        }
    }

    /// Returns the human-readable mnemonic name (SCREAMING_SNAKE_CASE) of the code.
    pub fn mnemonic(self) -> &'static str {
        match self {
            Self::FileNotFound => "FILE_NOT_FOUND",
            Self::FileReadError => "FILE_READ_ERROR",
            Self::UnknownExtension => "UNKNOWN_EXTENSION",
            Self::NamJsonParseError => "NAM_JSON_PARSE_ERROR",
            Self::NamJsonInvalidEnvelope => "NAM_JSON_INVALID_ENVELOPE",
            Self::NamJsonWeightsExceedLimit => "NAM_JSON_WEIGHTS_EXCEED_LIMIT",
            Self::NamJsonTrainingTooLarge => "NAM_JSON_TRAINING_TOO_LARGE",
            Self::NamJsonTrainingTooDeep => "NAM_JSON_TRAINING_TOO_DEEP",
            Self::NamJsonSubmodelsExceedLimit => "NAM_JSON_SUBMODELS_EXCEED_LIMIT",
            Self::NamJsonSubmodelsTooDeep => "NAM_JSON_SUBMODELS_TOO_DEEP",
            Self::NamJsonWeightNotFinite => "NAM_JSON_WEIGHT_NOT_FINITE",
            Self::NamJsonInvalidSampleRate => "NAM_JSON_INVALID_SAMPLE_RATE",
            Self::NamJsonUnsupportedTopology => "NAM_JSON_UNSUPPORTED_TOPOLOGY",
            Self::NamJsonInvalidVersionFormat => "NAM_JSON_INVALID_VERSION_FORMAT",
            Self::NamJsonUnsupportedVersion => "NAM_JSON_UNSUPPORTED_VERSION",
            Self::NamJsonUnsupportedMultiChannel => "NAM_JSON_UNSUPPORTED_MULTI_CHANNEL",
            Self::NamJsonUnknownActivation => "NAM_JSON_UNKNOWN_ACTIVATION",
            Self::NamJsonSampleRateMismatch => "NAM_JSON_SAMPLE_RATE_MISMATCH",
            Self::NamJsonValueExceedsLimit => "NAM_JSON_VALUE_EXCEEDS_LIMIT",
            Self::NamJsonValueTooDeep => "NAM_JSON_VALUE_TOO_DEEP",
            Self::InvalidMetadata => "INVALID_METADATA",
            Self::NambNonFiniteWeight => "NAMB_NON_FINITE_WEIGHT",
            Self::NambInvalidHeaderField => "NAMB_INVALID_HEADER_FIELD",
            Self::NambCrc32Mismatch => "NAMB_CRC32_MISMATCH",
            Self::NambCrc32Missing => "NAMB_CRC32_MISSING",
            Self::NambInvalidMagic => "NAMB_INVALID_MAGIC",
            Self::NambUnsupportedVersion => "NAMB_UNSUPPORTED_VERSION",
            Self::NambTruncated => "NAMB_TRUNCATED",
            Self::UnsupportedArchitecture => "UNSUPPORTED_ARCHITECTURE",
            Self::TopologyDetectionFailed => "TOPOLOGY_DETECTION_FAILED",
            Self::WeightCountMismatch => "WEIGHT_COUNT_MISMATCH",
            Self::ModelBuildFailed => "MODEL_BUILD_FAILED",
            Self::ModelTooLarge => "MODEL_TOO_LARGE",
            Self::InvalidModelTopology => "INVALID_MODEL_TOPOLOGY",
            Self::SequentialEmptyModels => "SEQUENTIAL_EMPTY_MODELS",
            Self::SequentialIncompleteChild => "SEQUENTIAL_INCOMPLETE_CHILD",
            Self::SequentialChannelMismatch => "SEQUENTIAL_CHANNEL_MISMATCH",
            Self::SequentialSampleRateMismatch => "SEQUENTIAL_SAMPLE_RATE_MISMATCH",
            Self::SequentialTopLevelWeightsNotEmpty => "SEQUENTIAL_TOP_LEVEL_WEIGHTS_NOT_EMPTY",
            Self::SequentialRecursionDepthExceeded => "SEQUENTIAL_RECURSION_DEPTH_EXCEEDED",
            Self::LinearInvalidChannels => "LINEAR_INVALID_CHANNELS",
            Self::LinearWeightCountMismatch => "LINEAR_WEIGHT_COUNT_MISMATCH",
            Self::SequentialChildrenExceedLimit => "SEQUENTIAL_CHILDREN_EXCEED_LIMIT",
            Self::InvalidFeatureTopology => "INVALID_FEATURE_TOPOLOGY",
            Self::WavInvalidFormat => "WAV_INVALID_FORMAT",
            Self::WavInvalidFile => "WAV_INVALID_FILE",
            Self::AudioInitFailed => "AUDIO_INIT_FAILED",
            Self::StreamError => "STREAM_ERROR",
            Self::ResamplerBuildFailed => "RESAMPLER_BUILD_FAILED",
            Self::ResamplerChannelFull => "RESAMPLER_CHANNEL_FULL",
            Self::InvalidCabsimPartitionSize => "INVALID_CABSIM_PARTITION_SIZE",
            Self::RtPriorityDenied => "RT_PRIORITY_DENIED",
            Self::CpuAffinityFailed => "CPU_AFFINITY_FAILED",
            Self::ProcessingOverload => "PROCESSING_OVERLOAD",
            Self::OsScratchCapacity => "OS_SCRATCH_CAPACITY",
            Self::PmQosWriteFailed => "PM_QOS_WRITE_FAILED",
            Self::PmQosAccessDenied => "PM_QOS_ACCESS_DENIED",
            Self::HwSinkProbeFailed => "HW_SINK_PROBE_FAILED",
            Self::HwSinkProbeTimeout => "HW_SINK_PROBE_TIMEOUT",
            Self::HwSinkProbeTruncated => "HW_SINK_PROBE_TRUNCATED",
            Self::PageSizeQueryFailed => "PAGE_SIZE_QUERY_FAILED",
            Self::HostLogQuiescenceStalled => "HOST_LOG_QUIESCENCE_STALLED",
            Self::HostCallQuiescenceStalled => "HOST_CALL_QUIESCENCE_STALLED",
            Self::RtGetSchedFailed => "RT_GET_SCHED_FAILED",
            Self::HostFormatContractViolation => "HOST_FORMAT_CONTRACT_VIOLATION",
            Self::NonFiniteInputContained => "NON_FINITE_INPUT_CONTAINED",
            Self::CpuOutOfBounds => "CPU_OUT_OF_BOUNDS",
            Self::RateMismatch => "RATE_MISMATCH",
            Self::RtSchedFailed => "RT_SCHED_FAILED",
            Self::BackendFailure => "BACKEND_FAILURE",
            Self::ParamChannelFull => "PARAM_CHANNEL_FULL",
            Self::GcOverflow => "GC_OVERFLOW",
            Self::GcCorrupted => "GC_CORRUPTED",
            Self::InvalidSpscCapacity => "INVALID_SPSC_CAPACITY",
            Self::SlimmableSliceFailed => "SLIMMABLE_SLICE_FAILED",
            Self::SlimmableResetFailed => "SLIMMABLE_RESET_FAILED",
            Self::InvalidGainValue => "INVALID_GAIN_VALUE",
            Self::UnknownCommand => "UNKNOWN_COMMAND",
            Self::CtrlCHandlerFailed => "CTRL_C_HANDLER_FAILED",
            Self::IrLoadFailed => "IR_LOAD_FAILED",
            Self::OutOfMemory => "OUT_OF_MEMORY",
            Self::UnsupportedCpuArchitecture => "UNSUPPORTED_CPU_ARCHITECTURE",
        }
    }
}

impl std::error::Error for NamErrorCode {}

impl fmt::Display for NamErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{} {}] {}",
            self.code(),
            self.mnemonic(),
            self.message()
        )
    }
}
