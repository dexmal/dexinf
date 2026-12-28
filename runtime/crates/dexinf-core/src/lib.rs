//! Model-independent owned request/result types. No CUDA or Python dependency.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
pub mod target;

/// A rejected observation must not poison the owning native model session.
#[derive(Debug)]
pub struct RequestValidationError(pub String);
impl std::fmt::Display for RequestValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for RequestValidationError {}

/// The native call or its output contract failed. The owning session must retire.
/// All model adapters share this marker, including adapters added in the future.
#[derive(Debug)]
pub struct NativeExecutionFailure(pub String);
impl std::fmt::Display for NativeExecutionFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for NativeExecutionFailure {}

/// Classify rejected input without discarding the original error and its causes.
pub fn request_validation(error: anyhow::Error) -> anyhow::Error {
    if error.is::<RequestValidationError>() || error.is::<NativeExecutionFailure>() {
        return error;
    }
    let message = error.to_string();
    error.context(RequestValidationError(message))
}

/// Classify execution/postprocessing failures while preserving the cause chain.
pub fn native_execution(error: anyhow::Error) -> anyhow::Error {
    if error.is::<NativeExecutionFailure>() {
        return error;
    }
    let message = error.to_string();
    error.context(NativeExecutionFailure(message))
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EncodedImage {
    pub encoding: String,
    pub data: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct InferenceRequest {
    pub schema_version: u32,
    pub instruction: String,
    pub images: BTreeMap<String, EncodedImage>,
    // Preserve observation precision until the selected adapter normalizes state.
    pub state: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub obs_timestamp_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control_step: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub history_images: Option<BTreeMap<String, Vec<EncodedImage>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_cot: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_bundle_sha256: Option<String>,
}

impl InferenceRequest {
    pub fn has_session_options(&self) -> bool {
        self.session_id.is_some()
            || self.obs_timestamp_s.is_some()
            || self.control_step.is_some()
            || self.history_images.is_some()
            || self.enable_cot.is_some()
            || self.seed.is_some()
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ActionChunk {
    pub schema_version: u32,
    pub model_id: String,
    pub bundle_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_mode: Option<String>,
    pub actions: Vec<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalized: Option<Vec<Vec<f32>>>,
    pub shape: [usize; 2],
    pub timings: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cot: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TextGeometryCapabilities {
    pub input_text_slots: usize,
    pub physical_text_slots: usize,
    pub max_valid_text_tokens: usize,
    pub prefix_tokens: usize,
    pub oversize_behavior: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Capabilities {
    pub schema_version: u32,
    pub model_id: String,
    pub family: String,
    pub variant: String,
    pub cameras: Vec<String>,
    pub state_dim: usize,
    pub action_dim: usize,
    pub chunk_size: usize,
    pub batch_size: usize,
    pub bundle_sha256: String,
    pub candidate: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_geometry: Option<TextGeometryCapabilities>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution_mode: Option<String>,
}

/// A session belongs to its creating execution thread. Implementations are not
/// required to be Send/Sync; callers own inputs and outputs across calls.
pub trait ModelSession {
    fn capabilities(&self) -> &Capabilities;
    fn infer(&mut self, request: InferenceRequest) -> anyhow::Result<ActionChunk>;
}
