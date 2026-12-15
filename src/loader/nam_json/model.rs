// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Data structures for the `.nam` format (JSON).
//!
//! Contains the structs that model the neural model file.

use serde::de::DeserializeSeed;
use serde::{Deserialize, Serialize};

use super::validation::{
    MAX_HEAD_CHANNELS, MAX_HEAD_KERNEL_SIZE, MAX_HEAD_OUT_CHANNELS, deserialize_bounded_value_opt,
    deserialize_bounded_value_present, deserialize_models, deserialize_sample_rate,
    deserialize_submodels, deserialize_training,
};

/// Slimmable configuration extracted from per-layer metadata.
///
/// Mirrors the C++ NAMCore `slimmable` key in `.nam` layer objects.
/// Supports `method = "slice_channels_uniform"` with a `.kwargs.allowed_channels`
/// array of valid channel breakpoints.
#[derive(Deserialize, Serialize, Debug, Clone, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub struct SlimmableConfig {
    /// The slimmable method — currently only `"slice_channels_uniform"` is supported.
    pub method: Option<String>,
    /// Keyword arguments for the slimmable method.
    pub kwargs: Option<SlimmableKwargs>,
}

/// Keyword arguments for a slimmable method.
#[derive(Deserialize, Serialize, Debug, Clone, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub struct SlimmableKwargs {
    /// Valid channel breakpoints (must be strictly descending, non-zero).
    pub allowed_channels: Option<Vec<usize>>,
}

/// Structure representing a date and time associated with the model's metadata.
#[derive(Deserialize, Serialize, Debug, Clone, PartialEq, Eq, Default)]
pub struct NamDate {
    /// Year.
    pub year: Option<i32>,
    /// Month.
    pub month: Option<i32>,
    /// Day.
    pub day: Option<i32>,
    /// Hour.
    pub hour: Option<i32>,
    /// Minute.
    pub minute: Option<i32>,
    /// Second.
    pub second: Option<i32>,
}

impl std::fmt::Display for NamDate {
    /// Formats the date as `YYYY-MM-DD`, `YYYY-MM` or `YYYY`, the longest prefix
    /// with no missing field. Writes nothing when the fields do not form such a prefix.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match (self.year, self.month, self.day) {
            (Some(y), Some(m), Some(d)) => write!(f, "{y:04}-{m:02}-{d:02}"),
            (Some(y), Some(m), None) => write!(f, "{y:04}-{m:02}"),
            (Some(y), None, None) => write!(f, "{y:04}"),
            _ => Ok(()),
        }
    }
}

/// Optional metadata contained at the end of the `.nam` format.
///
/// Construct with [`Self::default`] and assign the public fields directly.
/// Direct struct literals are not available outside this crate.
#[non_exhaustive]
#[derive(Deserialize, Serialize, Debug, Clone, Default)]
pub struct NamMetadata {
    /// Model authorship or export date.
    pub date: Option<NamDate>,
    /// The model name.
    pub name: Option<String>,
    /// Who made/trained the model.
    pub modeled_by: Option<String>,
    /// Manufacturer of the original equipment (e.g. Fender).
    pub gear_make: Option<String>,
    /// The model of the original equipment (e.g. Deluxe Reverb).
    pub gear_model: Option<String>,
    /// What type of equipment is this? Options: "amp", "pedal", "pedal_amp", "amp_cab", "amp_pedal_cab", "preamp", and "studio".
    pub gear_type: Option<String>,
    /// What style of equipment? Options: "clean", "overdrive", "crunch", "hi_gain", and "fuzz".
    pub tone_type: Option<String>,
    /// Optional documentation about Pydantic training configuration.
    #[serde(default, deserialize_with = "deserialize_training")]
    pub training: Option<serde_json::Value>,
    /// Expected input level for the model (dBu). Used in input gain staging.
    pub input_level_dbu: Option<f32>,
    /// Expected output level for the model (dBu). Used in output gain staging.
    pub output_level_dbu: Option<f32>,
    /// Overall recorded loudness.
    pub loudness: Option<f32>,
}

/// Helper struct for deserializing `NamLayerConfig` — mirrors the JSON shape
/// and captures all typed fields while also storing the raw JSON value for
/// complex nested checks (activation arrays, FiLM keys, etc.).
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
struct NamLayerConfigHelper {
    input_size: Option<usize>,
    condition_size: Option<usize>,
    head_size: Option<usize>,
    head_kernel_size: Option<usize>,
    head_dilation: Option<usize>,
    channels: Option<usize>,
    kernel_size: Option<usize>,
    kernel_sizes: Option<Vec<usize>>,
    dilations: Option<Vec<usize>>,
    activation: Option<serde_json::Value>,
    gated: Option<bool>,
    head_bias: Option<bool>,
    bottleneck: Option<usize>,
    slimmable: Option<SlimmableConfig>,
    head: Option<serde_json::Value>,
}

/// The structural configuration of a single layer of the network (whether WaveNet or LSTM).
#[derive(Debug, Clone, Default)]
pub struct NamLayerConfig {
    /// Optional: Input tensor size.
    pub input_size: Option<usize>,
    /// Optional: Conditioning tensor size (e.g. external parameters).
    pub condition_size: Option<usize>,
    /// Optional: Output tensor size (head size).
    pub head_size: Option<usize>,
    /// Optional: Head convolution kernel size (default 1).
    pub head_kernel_size: Option<usize>,
    /// Optional: Head convolution dilation (default 1).
    pub head_dilation: Option<usize>,
    /// Optional: Number of internal channels (e.g. 16 or 24).
    pub channels: Option<usize>,
    /// Optional: Convolutional kernel size.
    pub kernel_size: Option<usize>,
    /// Optional: Per-layer kernel sizes (A2 architecture — 23 elements).
    pub kernel_sizes: Option<Vec<usize>>,
    /// Optional: Array of dilation factors.
    pub dilations: Option<Vec<usize>>,
    /// Optional: Activation function (e.g. "Tanh" for A1, array of objects for A2 LeakyReLU).
    pub activation: Option<String>,
    /// Optional: Whether the architecture uses gating.
    pub gated: Option<bool>,
    /// Optional: Whether the processing head has bias.
    pub head_bias: Option<bool>,
    /// Optional: Bottleneck size (internal channel count for A2).
    pub bottleneck: Option<usize>,
    /// Optional: Slimmable configuration per layer ("method", "kwargs.allowed_channels").
    pub slimmable: Option<SlimmableConfig>,
    /// Raw JSON value for this layer, preserved for complex shape
    /// checks (activation arrays, FiLM keys, condition_dsp, etc.).
    /// `None` when the struct is constructed directly (not via JSON deserialization).
    pub layer_raw: Option<serde_json::Value>,
}

impl Serialize for NamLayerConfig {
    /// Serializes the layer preserving fields that only exist in the raw JSON.
    ///
    /// A2 topology (per-layer `activation` arrays, `head`, `gating_mode`,
    /// `head1x1`, `layer1x1`, `groups_*`) has no typed representation, so a
    /// derive-only serialization drops it and makes an encoded `.namb`
    /// metadata section unreadable. Raw keys are emitted first and typed
    /// fields overlay them when present; a `None` typed field never erases a
    /// preserved raw value.
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeMap;

        let mut map = serializer.serialize_map(None)?;

        // Typed values are authoritative, so raw keys that will be overlaid
        // below are skipped to keep every JSON member unique.
        let overlaid = [
            ("input_size", self.input_size.is_some()),
            ("condition_size", self.condition_size.is_some()),
            ("head_size", self.head_size.is_some()),
            ("head_kernel_size", self.head_kernel_size.is_some()),
            ("head_dilation", self.head_dilation.is_some()),
            ("channels", self.channels.is_some()),
            ("kernel_size", self.kernel_size.is_some()),
            ("kernel_sizes", self.kernel_sizes.is_some()),
            ("dilations", self.dilations.is_some()),
            ("activation", self.activation.is_some()),
            ("gated", self.gated.is_some()),
            ("head_bias", self.head_bias.is_some()),
            ("bottleneck", self.bottleneck.is_some()),
            ("slimmable", self.slimmable.is_some()),
        ];
        if let Some(serde_json::Value::Object(raw)) = &self.layer_raw {
            for (key, value) in raw {
                let will_overlay = overlaid
                    .iter()
                    .any(|(name, present)| *present && *name == key.as_str());
                if !will_overlay {
                    map.serialize_entry(key, value)?;
                }
            }
        }

        macro_rules! overlay {
            ($name:literal, $value:expr) => {
                if let Some(value) = $value.as_ref() {
                    map.serialize_entry($name, value)?;
                }
            };
        }

        overlay!("input_size", self.input_size);
        overlay!("condition_size", self.condition_size);
        overlay!("head_size", self.head_size);
        overlay!("head_kernel_size", self.head_kernel_size);
        overlay!("head_dilation", self.head_dilation);
        overlay!("channels", self.channels);
        overlay!("kernel_size", self.kernel_size);
        overlay!("kernel_sizes", self.kernel_sizes);
        overlay!("dilations", self.dilations);
        overlay!("activation", self.activation);
        overlay!("gated", self.gated);
        overlay!("head_bias", self.head_bias);
        overlay!("bottleneck", self.bottleneck);
        overlay!("slimmable", self.slimmable);

        map.end()
    }
}

impl NamLayerConfig {
    /// Parses the activation configuration from the preserved raw JSON.
    ///
    /// Extracts per-layer `activation`, `gating_mode`, and `secondary_activation`
    /// arrays for `num_layers` expected entries (23 for standard A2).
    /// When `layer_raw` is absent, returns the documented defaults: for
    /// `num_layers` entries, `LeakyReLU { negative_slope: A2_LEAKY_SLOPE }`,
    /// gating `Gated` + `Sigmoid` secondary when `self.gated == Some(true)`,
    /// otherwise `None` for both. When `layer_raw` is present but the
    /// `activation` array is missing, the defaults come from
    /// [`parse_layer_activations`](super::activation_parser::parse_layer_activations).
    ///
    /// This is the primary entry point for the dynamic A2 engine
    /// to obtain the heterogeneous activation configuration at model build time.
    ///
    /// # Errors
    ///
    /// Delegates to
    /// [`parse_layer_activations`](super::activation_parser::parse_layer_activations):
    /// [`NamErrorCode::OutOfMemory`](crate::common::diagnostics::NamErrorCode::OutOfMemory)
    /// when `num_layers` is too large to represent,
    /// [`NamErrorCode::InvalidModelTopology`](crate::common::diagnostics::NamErrorCode::InvalidModelTopology)
    /// when it exceeds the A2 per-layer-array ceiling (64), and
    /// [`NamErrorCode::NamJsonUnknownActivation`](crate::common::diagnostics::NamErrorCode::NamJsonUnknownActivation)
    /// for unknown or malformed activation specs.
    pub fn parse_activation_config(
        &self,
        num_layers: usize,
    ) -> Result<
        super::activation_parser::LayerActivationConfig,
        crate::common::diagnostics::NamErrorCode,
    > {
        super::activation_parser::validate_num_layers(num_layers)?;
        let raw = match self.layer_raw.as_ref() {
            Some(r) => r,
            None => {
                let (gating_modes, secondary_activations) = if self.gated == Some(true) {
                    (
                        vec![crate::models::a2::gating::GatingMode::Gated; num_layers],
                        vec![
                            Some(crate::models::a2::activations::ActivationType::Sigmoid);
                            num_layers
                        ],
                    )
                } else {
                    (
                        vec![crate::models::a2::gating::GatingMode::None; num_layers],
                        vec![None; num_layers],
                    )
                };
                return Ok(super::activation_parser::LayerActivationConfig {
                    activations: vec![
                        crate::models::a2::activations::ActivationType::LeakyReLU {
                            negative_slope: crate::models::a2::A2_LEAKY_SLOPE,
                        };
                        num_layers
                    ],
                    gating_modes,
                    secondary_activations,
                });
            }
        };
        let mut cfg = super::activation_parser::parse_layer_activations(raw, num_layers)?;
        if raw.get("gating_mode").is_none()
            && raw.get("gated").is_none()
            && self.gated == Some(true)
        {
            cfg.gating_modes
                .fill(crate::models::a2::gating::GatingMode::Gated);
            cfg.secondary_activations.fill(Some(
                crate::models::a2::activations::ActivationType::Sigmoid,
            ));
        }
        Ok(cfg)
    }
}

impl<'de> Deserialize<'de> for NamLayerConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        // A1: the raw layer payload is materialized under the document-wide
        // `Value` budget instead of an unbounded generic tree.
        let raw_value = super::validation::schema::BudgetedValueSeed::root()
            .deserialize(deserializer)
            .map_err(serde::de::Error::custom)?;
        let helper: NamLayerConfigHelper =
            serde::Deserialize::deserialize(&raw_value).map_err(serde::de::Error::custom)?;
        let activation = match helper.activation {
            Some(serde_json::Value::String(s)) => Some(s),
            Some(serde_json::Value::Array(_)) => None,
            Some(serde_json::Value::Object(_)) => None,
            Some(serde_json::Value::Null) | None => None,
            _ => {
                return Err(serde::de::Error::custom(
                    "unsupported activation format: expected a string, array, object, or null",
                ));
            }
        };

        // Prefer nested "head" (matches trainer export). Legacy .nam uses head_size + head_bias (implicit kernel 1).
        let (head_size, head_bias, head_kernel_size, head_dilation) = match helper.head {
            Some(serde_json::Value::Object(ref obj)) => {
                let out_ch = if let Some(v) = obj.get("out_channels") {
                    let ch_i = v.as_i64().ok_or_else(|| {
                        serde::de::Error::custom("head.out_channels must be an integer")
                    })?;
                    if ch_i < 0 {
                        return Err(serde::de::Error::custom("head.out_channels must be >= 0"));
                    }
                    Some(ch_i as usize)
                } else {
                    helper.head_size
                };

                let k = if let Some(v) = obj.get("kernel_size") {
                    let k_i = v.as_i64().ok_or_else(|| {
                        serde::de::Error::custom("head.kernel_size must be an integer")
                    })?;
                    if k_i < 1 {
                        return Err(serde::de::Error::custom("head.kernel_size must be >= 1"));
                    }
                    Some(k_i as usize)
                } else {
                    helper.head_kernel_size
                };

                let dil = if let Some(v) = obj.get("head_dilation") {
                    let d_i = v.as_i64().ok_or_else(|| {
                        serde::de::Error::custom("head_dilation must be an integer")
                    })?;
                    if d_i < 1 {
                        return Err(serde::de::Error::custom("head_dilation must be >= 1"));
                    }
                    Some(d_i as usize)
                } else {
                    helper.head_dilation
                };

                let bias = obj
                    .get("bias")
                    .and_then(|v| v.as_bool())
                    .or(helper.head_bias);

                (out_ch, bias, k, dil)
            }
            Some(serde_json::Value::Null) | None => (
                helper.head_size,
                helper.head_bias,
                helper.head_kernel_size,
                helper.head_dilation,
            ),
            Some(_) => {
                return Err(serde::de::Error::custom("'head' must be a JSON object"));
            }
        };

        Ok(NamLayerConfig {
            input_size: helper.input_size,
            condition_size: helper.condition_size,
            head_size,
            head_kernel_size,
            head_dilation,
            channels: helper.channels,
            kernel_size: helper.kernel_size,
            kernel_sizes: helper.kernel_sizes,
            dilations: helper.dilations,
            activation,
            gated: helper.gated,
            head_bias,
            bottleneck: helper.bottleneck,
            slimmable: helper.slimmable,
            layer_raw: Some(raw_value),
        })
    }
}

/// Implementation mode for Linear architecture convolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LinearImplementation {
    /// Auto-select based on receptive field size.
    #[default]
    Auto,
    /// Direct time-domain convolution (full receptive field dot product).
    Direct,
    /// FFT partitioned convolution (zero-latency hybrid: direct head + FFT tail).
    Fft,
}

impl LinearImplementation {}

impl std::str::FromStr for LinearImplementation {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let lower = s.to_lowercase();
        match lower.as_str() {
            "auto" => Ok(Self::Auto),
            "direct" => Ok(Self::Direct),
            "fft" | "partitioned_fft" | "partitioned-fft" => Ok(Self::Fft),
            "legacy" | "old" => Ok(Self::Auto),
            _ => Err(()),
        }
    }
}

/// Weight layout options supported in the `.namb` format.
#[derive(serde::Deserialize, serde::Serialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum WeightsLayout {
    /// Original layout (standard NAM): `[Gate][H][IH]` for LSTM, `[OUT][IN][K]` for Conv1D.
    #[default]
    Original = 0,
    /// Layout optimized for LSTM: `[Gate][IH][H]`.
    GateMajorLstm = 1,
    /// Layout optimized for WaveNet: Interleaved 4-Wide (`[OUT/4][K][IN][4]`).
    Interleaved4WaveNet = 2,
}

/// Configuration for the post-stack head sub-object (WaveNet / ConvNet).
///
/// Mirrors the `_Head` structure in NAMCore's `convnet.h:108-118`.
/// Contains a Conv1D + activation that processes the signal after the
/// stack of blocks, before the output.
#[derive(Serialize, Debug, Clone, PartialEq, Default)]
pub struct HeadConfig {
    /// Number of internal channels for the head Conv1D.
    pub channels: Option<usize>,
    /// Whether the head Conv1D has a bias term.
    pub bias: Option<bool>,
    /// Number of output channels. Defaults to 1 when absent. Multi-output
    /// heads (`out_channels > 1`, post-stack A1) are supported and reported
    /// via `num_output_channels()`.
    pub out_channels: Option<usize>,
    /// Activation specification (bare name string or tagged object, mirroring the
    /// C++ `ActivationConfig::from_json` contract).
    pub activation: Option<serde_json::Value>,
    /// Rust-only single-stage kernel size (legacy head format).
    ///
    /// Mutually exclusive with [`Self::kernel_sizes`]. When only this field is
    /// present the head keeps the historical NeuralAmpModeler-rs semantics:
    /// optional bias, convolution first and activation after, `head_scale`
    /// applied after the head. This format is not emitted by NAMCore.
    pub kernel_size: Option<usize>,
    /// Canonical NAMCore post-stack head kernel sizes (one per stage).
    ///
    /// Presence of this array selects the C++-compatible semantics
    /// (`NAM/wavenet/model.cpp:21-44,664-673,855-866`): one Conv1D per stage
    /// with an implicit bias, an intermediate width of [`Self::channels`] for
    /// every non-final stage, the activation applied **before** each
    /// convolution, and `head_scale` applied to the layer-array head outputs
    /// **before** entering the head. The weight stream order is therefore
    /// layer arrays → head stage weights/biases → `head_scale`.
    pub kernel_sizes: Option<Vec<usize>>,
}

impl HeadConfig {
    /// Returns whether this configuration uses the canonical NAMCore
    /// multi-stage post-stack head contract (`head.kernel_sizes` array).
    #[inline]
    pub fn is_canonical(&self) -> bool {
        self.kernel_sizes.is_some()
    }

    /// Resolves the kernel sizes of every head stage.
    ///
    /// Canonical configurations use [`Self::kernel_sizes`] verbatim; the
    /// legacy Rust-only format resolves to a single stage using
    /// [`Self::kernel_size`] (default `3`, matching the historical builder).
    pub fn resolved_kernel_sizes(&self) -> Vec<usize> {
        match self.kernel_sizes {
            Some(ref ks) => ks.clone(),
            None => vec![self.kernel_size.unwrap_or(3)],
        }
    }

    /// Receptive field of the post-stack head: `1 + Σ(kernel_i - 1)`.
    ///
    /// Matches `nam::wavenet::detail::Head::receptive_field()` in NAMCore. For
    /// a single stage this is the kernel size, preserving the legacy value.
    pub fn receptive_field(&self) -> usize {
        1 + self
            .resolved_kernel_sizes()
            .iter()
            .map(|k| k.saturating_sub(1))
            .sum::<usize>()
    }
}

/// The internal configuration of the architecture node in the JSON.
///
/// Construct with [`Self::new`], [`Self::default`], then assign the remaining
/// public fields directly. Direct struct literals are not available outside
/// this crate.
#[non_exhaustive]
#[derive(Deserialize, Serialize, Debug, Clone, Default)]
pub struct NamConfig {
    /// List of stacked layer configurations (present in WaveNet, ConvNet; absent in LSTM).
    #[serde(default)]
    pub layers: Vec<NamLayerConfig>,
    /// Number of input channels (WaveNet A2). Defaults to 1 when absent.
    #[serde(default)]
    pub in_channels: Option<usize>,
    /// Number of output channels. Defaults to 1 when absent. Multi-output
    /// geometries (`head_size > 1`, ConvNet `out_channels > 1`, LSTM
    /// multi-I/O) are supported and reported via `num_output_channels()`.
    #[serde(default)]
    pub out_channels: Option<usize>,
    /// Convolution groups (ConvNet). Defaults to 1 when absent.
    #[serde(default)]
    pub groups: Option<usize>,
    /// Input feature size (LSTM multi-I/O). Defaults to None when absent.
    #[serde(default)]
    pub input_size: Option<usize>,
    /// Post-stack head sub-object (WaveNet with head / ConvNet).
    /// `null` in JSON becomes `Some(Value::Null)` (head present but empty).
    /// Absent in JSON becomes `None`.
    /// Non-null values contain the head configuration object.
    #[serde(default, deserialize_with = "deserialize_bounded_value_present")]
    pub head: Option<serde_json::Value>,
    /// Fine scale over the network summation (WaveNet / ConvNet).
    pub head_scale: Option<f32>,
    /// Number of layers (for LSTMs in C++ it is the layer count, or explicit)
    pub num_layers: Option<usize>,
    /// Hidden size of the LSTM cell
    pub hidden_size: Option<usize>,
    /// Receptive field size (Linear architecture only).
    pub receptive_field: Option<usize>,
    /// Whether a bias scalar is included (Linear architecture only).
    pub bias: Option<bool>,
    /// Submodel entries for SlimmableContainer architecture.
    /// Each entry is `{"max_value": f32, "model": { ... full inner .nam JSON ... }}`.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_submodels"
    )]
    pub submodels: Option<Vec<serde_json::Value>>,
    /// Child model envelopes for the Sequential architecture (`config.models`).
    ///
    /// Each entry is a complete, self-contained `.nam` JSON object
    /// (`version`, `architecture`, `config`, `weights`); nested `Sequential`
    /// chains are allowed subject to the depth/child budgets validated by the
    /// topology scan (`topology/sequential.rs`). The count cap applied here
    /// bounds hostile per-level arrays before the topology scan runs.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_models"
    )]
    pub models: Option<Vec<serde_json::Value>>,
    /// Nested condition DSP sub-model (raw JSON).
    ///
    /// Self-contained `.nam` model with its own `version`, `architecture`,
    /// `config`, `weights`, and `sample_rate`. Parsed and built independently
    /// before the main model's layer arrays are processed. The sub-model's
    /// output channels serve as the condition input for the main model's layers
    /// (C++ `_process_condition()` mirror, wavenet/model.cpp:692-722).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_bounded_value_opt"
    )]
    pub condition_dsp: Option<serde_json::Value>,
    /// Linear convolution implementation mode ("Auto", "Direct", "Fft").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub implementation: Option<String>,
    /// ConvNet C++ flat format: scalar channel count (config root level).
    #[serde(default, rename = "channels")]
    pub conv_channels: Option<usize>,
    /// ConvNet C++ flat format: global dilations array (one per block).
    #[serde(default, rename = "dilations")]
    pub conv_dilations: Option<Vec<usize>>,
    /// ConvNet C++ flat format: global batchnorm flag.
    #[serde(default, rename = "batchnorm")]
    pub conv_batchnorm: Option<bool>,
    /// ConvNet C++ flat format: per-block activation specification at the
    /// config root level (bare name string or tagged object).
    #[serde(
        default,
        rename = "activation",
        deserialize_with = "deserialize_bounded_value_opt"
    )]
    pub conv_activation: Option<serde_json::Value>,
}

impl NamConfig {
    /// Creates a layer-only configuration with every other field at its default.
    pub fn new(layers: Vec<NamLayerConfig>) -> Self {
        Self {
            layers,
            ..Self::default()
        }
    }

    /// Extracts a typed `HeadConfig` from the raw `head` JSON value.
    ///
    /// Returns `None` if the head field is absent, `null`, or not an object.
    ///
    /// Fail-closed ceilings (F-RES2-02): `channels`, `out_channels` and
    /// `kernel_size` are capped at [`MAX_HEAD_CHANNELS`],
    /// [`MAX_HEAD_OUT_CHANNELS`] and [`MAX_HEAD_KERNEL_SIZE`] (aliases of the
    /// canonical layer ceilings) before any allocation or size multiplication
    /// downstream (`PostStackHead::from_config`, `Conv1dDyn`). Oversized values
    /// are rejected with `log::warn!` + typed `Err` by
    /// [`NamConfig::validate_head`] / the topology builders; `parse_head`
    /// itself stays infallible so existing callers keep their signature.
    pub fn parse_head(&self) -> Option<HeadConfig> {
        let val = self.head.as_ref()?;
        if val.is_null() || !val.is_object() {
            return None;
        }
        let channels = val
            .get("channels")
            .and_then(|v| v.as_u64())
            .and_then(|v| usize::try_from(v).ok());
        let bias = val.get("bias").and_then(|v| v.as_bool());
        let out_channels = val
            .get("out_channels")
            .and_then(|v| v.as_u64())
            .and_then(|v| usize::try_from(v).ok());
        let activation = val.get("activation").filter(|v| !v.is_null()).cloned();
        let kernel_size = val
            .get("kernel_size")
            .and_then(|v| v.as_u64())
            .and_then(|v| usize::try_from(v).ok());
        // Preserve malformed arrays as an empty vector so `validate_head`
        // rejects them fail-closed instead of silently dropping entries.
        let kernel_sizes = val.get("kernel_sizes").map(|raw| {
            raw.as_array()
                .map(|arr| {
                    arr.iter()
                        .map(|v| v.as_u64().and_then(|v| usize::try_from(v).ok()))
                        .collect::<Option<Vec<usize>>>()
                        .unwrap_or_default()
                })
                .unwrap_or_default()
        });
        Some(HeadConfig {
            channels,
            bias,
            out_channels,
            activation,
            kernel_size,
            kernel_sizes,
        })
    }

    /// Fail-closed validation of the post-stack `head` sub-object (F-RES2-02).
    ///
    /// Applies the canonical ceilings ([`MAX_HEAD_CHANNELS`],
    /// [`MAX_HEAD_OUT_CHANNELS`], [`MAX_HEAD_KERNEL_SIZE`]) to the parsed
    /// `head.channels` / `head.out_channels` / `head.kernel_size` **before**
    /// any downstream allocation or size multiplication. Consumed by the
    /// topology validators (`topology/wavenet.rs` and `topology/convnet.rs`).
    /// A missing field falls back to the `PostStackHead::from_config` default
    /// (`in_channels` / 1 / 3), which is always within the ceilings, so
    /// defaults never trip this check.
    ///
    /// Returns the parsed [`HeadConfig`] on success; on violation logs a
    /// hostile-rejection warning and returns a typed `serde_json::Error` so the
    /// caller fails closed without allocating.
    ///
    /// Note: `PostStackHead::from_config` enforces the same ceilings on its
    /// own path as defense-in-depth for direct callers.
    pub fn validate_head(
        &self,
        in_channels: usize,
    ) -> Result<Option<HeadConfig>, serde_json::Error> {
        let Some(raw_head) = self.head.as_ref() else {
            return Ok(None);
        };
        if raw_head.is_null() {
            return Ok(None);
        }
        if !raw_head.is_object() {
            return Err(serde::de::Error::custom(
                "head must be a JSON object (or null) — fail-closed topology rejection",
            ));
        }
        let Some(head) = self.parse_head() else {
            return Err(serde::de::Error::custom(
                "head could not be parsed — fail-closed topology rejection",
            ));
        };
        // Unspecified fields resolve to builder defaults that are known-small.
        let channels = head.channels.unwrap_or(in_channels);
        let out_channels = head.out_channels.unwrap_or(1);
        if head.kernel_size.is_some() && head.kernel_sizes.is_some() {
            log::warn!(
                "head declares both kernel_size and kernel_sizes — ambiguous post-stack head contract"
            );
            return Err(serde::de::Error::custom(
                "head declares both kernel_size and kernel_sizes — ambiguous post-stack head contract",
            ));
        }
        // Validate post-stack head channel widths against OOM/DoS limits.
        if channels > MAX_HEAD_CHANNELS {
            log::warn!(
                "head.channels ({channels}) exceeds maximum {MAX_HEAD_CHANNELS} — OOM/DoS protection (hostile JSON rejection)"
            );
            return Err(serde::de::Error::custom(format!(
                "head.channels ({channels}) exceeds maximum {MAX_HEAD_CHANNELS} — OOM/DoS protection (hostile JSON rejection)"
            )));
        }
        if out_channels > MAX_HEAD_OUT_CHANNELS {
            log::warn!(
                "head.out_channels ({out_channels}) exceeds maximum {MAX_HEAD_OUT_CHANNELS} — OOM/DoS protection (hostile JSON rejection)"
            );
            return Err(serde::de::Error::custom(format!(
                "head.out_channels ({out_channels}) exceeds maximum {MAX_HEAD_OUT_CHANNELS} — OOM/DoS protection (hostile JSON rejection)"
            )));
        }
        // Validate either multi-stage `kernel_sizes` or legacy scalar `kernel_size`.
        if let Some(ref kernels) = head.kernel_sizes {
            if kernels.is_empty() {
                return Err(serde::de::Error::custom(
                    "head.kernel_sizes must be non-empty (NAMCore requires at least one head stage)",
                ));
            }
            for &kernel in kernels {
                if kernel == 0 || kernel > MAX_HEAD_KERNEL_SIZE {
                    log::warn!(
                        "head.kernel_sizes entry ({kernel}) is outside 1..={MAX_HEAD_KERNEL_SIZE} — hostile JSON rejection"
                    );
                    return Err(serde::de::Error::custom(format!(
                        "head.kernel_sizes entry ({kernel}) is outside 1..={MAX_HEAD_KERNEL_SIZE} — hostile JSON rejection"
                    )));
                }
            }
        } else {
            let kernel_size = head.kernel_size.unwrap_or(3);
            if kernel_size == 0 || kernel_size > MAX_HEAD_KERNEL_SIZE {
                log::warn!(
                    "head.kernel_size ({kernel_size}) is outside 1..={MAX_HEAD_KERNEL_SIZE} — hostile JSON rejection"
                );
                return Err(serde::de::Error::custom(format!(
                    "head.kernel_size ({kernel_size}) is outside 1..={MAX_HEAD_KERNEL_SIZE} — hostile JSON rejection"
                )));
            }
        }
        Ok(Some(head))
    }
}

/// Root mapping structure for `.nam` files.
///
/// Construct with [`Self::new`] or [`Self::default`]. Direct struct literals
/// are not available outside this crate.
#[non_exhaustive]
#[derive(Serialize, Debug, Clone, Default)]
pub struct NamModelData {
    /// Version in the JSON header (e.g. "0.5.4")
    pub version: Option<String>,
    /// Declared architecture type ("WaveNet", "LSTM", "ConvNet", "Linear", "SlimmableContainer")
    pub architecture: String,
    /// Structural configuration of hyperparameters
    pub config: NamConfig,
    /// The huge Float32 tensors flattened in SoA format.
    pub weights: Vec<f32>,
    /// Original sample rate projected by the modeling (always ideal reference 48 kHz).
    pub sample_rate: Option<f32>,
    /// Extra physical-acoustic properties associated.
    pub metadata: Option<NamMetadata>,
    /// Weight layout (used only in the .namb v2+ binary format).
    #[serde(skip)]
    pub weights_layout: WeightsLayout,
}

impl<'de> Deserialize<'de> for NamModelData {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(NamModelDataVisitor)
    }
}

/// Builds an `InvalidEnvelope` error and records it in the typed side channel
/// so `parse_nam_json` can recover the precise variant instead of `Serde`.
fn envelope_error<E: serde::de::Error>(reason: &str) -> E {
    use super::validation::record_last_typed_parse_error;

    record_last_typed_parse_error(super::error::JsonError::InvalidEnvelope {
        reason: reason.to_string(),
    });
    E::custom(super::error::JsonError::InvalidEnvelope {
        reason: reason.to_string(),
    })
}

/// Converts an already-budgeted `Value` into a typed struct without charging
/// the same nodes against the document budget again (A1).
fn from_budgeted_value<T, E>(value: serde_json::Value) -> Result<T, E>
where
    T: serde::de::DeserializeOwned,
    E: serde::de::Error,
{
    let _suspended = super::validation::schema::suspend_json_budget();
    serde_json::from_value(value).map_err(E::custom)
}

/// Streams the root `weights` array directly into `Vec<f32>`; a non-array is
/// reported as an envelope violation (matching the previous two-phase parser),
/// while element-level errors keep their typed `JsonError` variants.
struct WeightsFieldVisitor;

impl<'de> serde::de::Visitor<'de> for WeightsFieldVisitor {
    type Value = Vec<f32>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("a JSON array of weights")
    }

    fn visit_seq<A>(self, seq: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        super::validation::schema::collect_weights(seq)
    }

    fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Err(envelope_error("field 'weights' must be a JSON array"))
    }
    fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Err(envelope_error("field 'weights' must be a JSON array"))
    }
    fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Err(envelope_error("field 'weights' must be a JSON array"))
    }
    fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Err(envelope_error("field 'weights' must be a JSON array"))
    }
    fn visit_str<E: serde::de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Err(envelope_error("field 'weights' must be a JSON array"))
    }
    fn visit_string<E: serde::de::Error>(self, _: String) -> Result<Self::Value, E> {
        Err(envelope_error("field 'weights' must be a JSON array"))
    }
    fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        Err(envelope_error("field 'weights' cannot be null"))
    }
    fn visit_map<A: serde::de::MapAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        Err(envelope_error("field 'weights' must be a JSON array"))
    }
}

struct WeightsSeed;

impl<'de> serde::de::DeserializeSeed<'de> for WeightsSeed {
    type Value = Vec<f32>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(WeightsFieldVisitor)
    }
}

struct SampleRateSeed;

impl<'de> serde::de::DeserializeSeed<'de> for SampleRateSeed {
    type Value = Option<f32>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserialize_sample_rate(deserializer)
    }
}

struct NamModelDataVisitor;

impl<'de> serde::de::Visitor<'de> for NamModelDataVisitor {
    type Value = NamModelData;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("a .nam model envelope object")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::MapAccess<'de>,
    {
        let mut version: Option<String> = None;
        let mut architecture: Option<String> = None;
        let mut config: Option<NamConfig> = None;
        let mut weights: Option<Vec<f32>> = None;
        let mut sample_rate: Option<f32> = None;
        let mut metadata: Option<NamMetadata> = None;

        while let Some(key) = map.next_key::<String>()? {
            match key.as_str() {
                "version" => {
                    let value =
                        map.next_value_seed(super::validation::schema::BudgetedValueSeed::root())?;
                    match value {
                        serde_json::Value::String(s) => version = Some(s),
                        serde_json::Value::Null => {
                            return Err(envelope_error("field 'version' cannot be null"));
                        }
                        _ => {
                            return Err(envelope_error("field 'version' must be a JSON string"));
                        }
                    }
                }
                "architecture" => {
                    let value =
                        map.next_value_seed(super::validation::schema::BudgetedValueSeed::root())?;
                    match value {
                        serde_json::Value::String(s) => architecture = Some(s),
                        serde_json::Value::Null => {
                            return Err(envelope_error("field 'architecture' cannot be null"));
                        }
                        _ => {
                            return Err(envelope_error(
                                "field 'architecture' must be a JSON string",
                            ));
                        }
                    }
                }
                "config" => {
                    let value =
                        map.next_value_seed(super::validation::schema::BudgetedValueSeed::root())?;
                    if !value.is_object() {
                        return Err(envelope_error("field 'config' must be a JSON object"));
                    }
                    config = Some(from_budgeted_value(value)?);
                }
                "weights" => {
                    weights = Some(map.next_value_seed(WeightsSeed)?);
                }
                "sample_rate" => {
                    sample_rate = map.next_value_seed(SampleRateSeed)?;
                }
                "metadata" => {
                    metadata = map.next_value::<Option<NamMetadata>>()?;
                }
                // Forward-compatible: unknown fields (including the serialized
                // `weights_layout` skip slot) are discarded without allocating.
                _ => {
                    map.next_value::<serde::de::IgnoredAny>()?;
                }
            }
        }

        let version = version.ok_or_else(|| envelope_error("missing required field 'version'"))?;
        let architecture =
            architecture.ok_or_else(|| envelope_error("missing required field 'architecture'"))?;
        let config = config.ok_or_else(|| envelope_error("missing required field 'config'"))?;
        let weights = weights.ok_or_else(|| envelope_error("missing required field 'weights'"))?;

        Ok(NamModelData {
            version: Some(version),
            architecture,
            config,
            weights,
            sample_rate,
            metadata,
            weights_layout: WeightsLayout::default(),
        })
    }

    fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Err(envelope_error("model envelope must be a JSON object"))
    }
    fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Err(envelope_error("model envelope must be a JSON object"))
    }
    fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Err(envelope_error("model envelope must be a JSON object"))
    }
    fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Err(envelope_error("model envelope must be a JSON object"))
    }
    fn visit_str<E: serde::de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Err(envelope_error("model envelope must be a JSON object"))
    }
    fn visit_string<E: serde::de::Error>(self, _: String) -> Result<Self::Value, E> {
        Err(envelope_error("model envelope must be a JSON object"))
    }
    fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        Err(envelope_error("model envelope must be a JSON object"))
    }
    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        Err(envelope_error("model envelope must be a JSON object"))
    }
}

impl NamModelData {
    /// Creates a model data root with every field populated.
    pub fn new(
        version: Option<String>,
        architecture: impl Into<String>,
        config: NamConfig,
        weights: Vec<f32>,
        sample_rate: Option<f32>,
        metadata: Option<NamMetadata>,
        weights_layout: WeightsLayout,
    ) -> Self {
        Self {
            version,
            architecture: architecture.into(),
            config,
            weights,
            sample_rate,
            metadata,
            weights_layout,
        }
    }

    /// Returns whether the model explicitly declares slimmability support in its architecture or metadata.
    pub fn is_slimmable_capable(&self) -> bool {
        if self.architecture == "SlimmableContainer" {
            return true;
        }
        if self.architecture == "WaveNet"
            && self.config.layers.iter().any(|l| l.slimmable.is_some())
        {
            return true;
        }
        if let Some(ref meta) = self.metadata
            && let Some(ref training) = meta.training
            && training
                .get("slimmable")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
        {
            return true;
        }
        false
    }
}

#[cfg(test)]
#[path = "model_test.rs"]
mod tests;
