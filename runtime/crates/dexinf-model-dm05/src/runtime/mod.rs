use std::time::Duration;

#[cfg(feature = "native-runtime")]
mod native;

#[cfg(feature = "native-runtime")]
pub use native::{NativeExecutionFailure, NativeFastInferRuntime};

#[derive(Debug)]
pub struct PreparedInput {
    pub images_nchw_fp16: Vec<u16>,
    pub image_shape: [usize; 4],
    pub input_ids: Vec<i64>,
    pub attention_mask: Vec<i64>,
    pub token_type_ids: Vec<i64>,
    pub diffusion_noise: Vec<f32>,
    pub action_mask: [f32; 32],
}

#[derive(Debug)]
pub struct InferenceOutput {
    pub normalized_actions: Vec<f32>,
    pub action_shape: [usize; 3],
    pub prefix_bucket: usize,
    pub audit: InferenceAudit,
    pub timings: InferenceTimings,
}

#[derive(Debug)]
pub struct InferenceAudit {
    pub cuda_graph_nodes: usize,
    pub suffix_iterations: usize,
    pub suffix_layer_executions: usize,
    pub policy_call_index: u64,
    pub cumulative_suffix_iterations: u64,
}

#[derive(Debug)]
pub struct InferenceTimings {
    pub model: Duration,
    pub host_prepare: Duration,
    pub input_upload_gpu: Duration,
    pub vision_gpu: Duration,
    pub graph_gpu: Duration,
    pub output_copy_gpu: Duration,
}

pub trait FastInferRuntime {
    fn infer(&mut self, input: &PreparedInput) -> anyhow::Result<InferenceOutput>;
}
