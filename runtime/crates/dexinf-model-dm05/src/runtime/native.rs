use std::{
    ffi::{CStr, CString, c_char},
    ptr::NonNull,
    time::Duration,
};

use anyhow::{Context, ensure};

use super::{FastInferRuntime, InferenceAudit, InferenceOutput, InferenceTimings, PreparedInput};
use crate::{FastInferConfig, artifacts::RuntimeArtifacts};

const ABI_VERSION: u32 = 11;
const ERROR_CAPACITY: usize = 2048;

#[repr(C)]
struct NativeHandle {
    _private: [u8; 0],
}

#[repr(C)]
struct NativeConfig {
    abi_version: u32,
    cuda_device: i32,
    weight_pack_path: *const c_char,
    vision_engine_path: *const c_char,
    prefix_mlp_engine_paths: *const *const c_char,
    prefix_mlp_engine_count: usize,
    prefix_buckets: *const usize,
    prefix_bucket_count: usize,
    diffusion_steps: usize,
    sampling_mode: u32,
    snapflow_velocity_clip: f32,
    prefix_mlp_backend: u32,
    image_count: usize,
    chunk_size: usize,
    thor_fp8: u32,
    thor_fp8_weight_pack_path: *const c_char,
}

#[repr(C)]
struct NativeRequest {
    images: *const u16,
    images_len: usize,
    input_ids: *const i64,
    prefix_len: usize,
    attention_mask: *const i64,
    token_type_ids: *const i64,
    diffusion_noise: *const f32,
    diffusion_noise_len: usize,
    action_mask: *const f32,
    action_mask_len: usize,
}

#[repr(C)]
struct NativeResponse {
    actions: *mut f32,
    actions_capacity: usize,
    actions_len: usize,
    prefix_bucket: usize,
    cuda_graph_nodes: usize,
    suffix_iterations: usize,
    suffix_layer_executions: usize,
    policy_call_index: u64,
    cumulative_suffix_iterations: u64,
    model_latency_ms: f64,
    host_prepare_latency_ms: f64,
    input_upload_gpu_ms: f64,
    vision_gpu_ms: f64,
    graph_gpu_ms: f64,
    output_copy_gpu_ms: f64,
}

unsafe extern "C" {
    fn dm05_runtime_abi_version() -> u32;
    fn dm05_runtime_tensorrt_version() -> *const c_char;
    fn dm05_runtime_cuda_version() -> i32;
    fn dm05_runtime_create(
        config: *const NativeConfig,
        runtime: *mut *mut NativeHandle,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn dm05_runtime_infer(
        runtime: *mut NativeHandle,
        request: *const NativeRequest,
        response: *mut NativeResponse,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn dm05_runtime_destroy(runtime: *mut NativeHandle);
    fn dm05_runtime_device_name(runtime: *const NativeHandle) -> *const c_char;
    fn dm05_runtime_device_uuid(runtime: *const NativeHandle) -> *const c_char;
}

#[derive(Debug, Clone)]
pub struct NativeDeviceIdentity {
    pub name: String,
    pub uuid: String,
}

pub use dexinf_core::NativeExecutionFailure;

pub struct NativeFastInferRuntime {
    handle: NonNull<NativeHandle>,
    expected_suffix_iterations: usize,
    image_count: usize,
    chunk_size: usize,
}

// This handle is intentionally !Send/!Sync. Its owner creates, executes and
// destroys it on one execution thread; HTTP requests use owned channel values.

impl NativeFastInferRuntime {
    pub fn create(
        config: &FastInferConfig,
        artifacts: &RuntimeArtifacts,
        cuda_device: i32,
    ) -> anyhow::Result<Self> {
        let native_abi = unsafe { dm05_runtime_abi_version() };
        ensure!(
            native_abi == ABI_VERSION,
            "native runtime ABI mismatch: Rust {ABI_VERSION}, native {native_abi}"
        );

        let version = unsafe { CStr::from_ptr(dm05_runtime_tensorrt_version()) }.to_str()?;
        let cuda = unsafe { dm05_runtime_cuda_version() };
        artifacts
            .verify_native_versions(version, &format!("{}.{}", cuda / 1000, (cuda % 1000) / 10))?;

        let weight_pack = path_c_string(&artifacts.weight_pack_proc_path())?;
        let vision_engine = path_c_string(&artifacts.vision_engine_proc_path())?;
        let thor_weights = artifacts
            .thor_fp8_weight_pack_proc_path()
            .map(|path| path_c_string(&path))
            .transpose()?;
        let prefix_engine_paths = artifacts.prefix_engine_proc_paths();
        let prefix_engine_strings = prefix_engine_paths
            .iter()
            .map(|path| path_c_string(path))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let prefix_engine_pointers = prefix_engine_strings
            .iter()
            .map(|path| path.as_ptr())
            .collect::<Vec<_>>();
        let native_config = NativeConfig {
            abi_version: ABI_VERSION,
            cuda_device,
            weight_pack_path: weight_pack.as_ptr(),
            vision_engine_path: vision_engine.as_ptr(),
            prefix_mlp_engine_paths: prefix_engine_pointers.as_ptr(),
            prefix_mlp_engine_count: prefix_engine_pointers.len(),
            prefix_buckets: config.prefix_buckets.as_ptr(),
            prefix_bucket_count: config.prefix_buckets.len(),
            diffusion_steps: config.diffusion_steps,
            sampling_mode: artifacts.native_sampling_value(config.sampling_mode)?,
            snapflow_velocity_clip: config.snapflow_velocity_clip,
            prefix_mlp_backend: config.prefix_mlp_backend.native_value(),
            image_count: config.image_keys.len(),
            chunk_size: config.chunk_size,
            thor_fp8: u32::from(config.thor_fp8),
            thor_fp8_weight_pack_path: thor_weights
                .as_ref()
                .map_or(std::ptr::null(), |path| path.as_ptr()),
        };
        let mut handle = std::ptr::null_mut();
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let status = unsafe {
            dm05_runtime_create(&native_config, &mut handle, error.as_mut_ptr(), error.len())
        };
        native_result(status, &error).context("cannot create native DM05 runtime")?;
        let handle = NonNull::new(handle).context("native runtime returned a null handle")?;
        Ok(Self {
            handle,
            expected_suffix_iterations: config.diffusion_steps,
            image_count: config.image_keys.len(),
            chunk_size: config.chunk_size,
        })
    }

    pub fn device_identity(&self) -> anyhow::Result<NativeDeviceIdentity> {
        let name = unsafe { dm05_runtime_device_name(self.handle.as_ptr()) };
        let uuid = unsafe { dm05_runtime_device_uuid(self.handle.as_ptr()) };
        ensure!(
            !name.is_null() && !uuid.is_null(),
            "native runtime returned a null CUDA device identity"
        );
        Ok(NativeDeviceIdentity {
            name: unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned(),
            uuid: unsafe { CStr::from_ptr(uuid) }
                .to_string_lossy()
                .into_owned(),
        })
    }
}

impl FastInferRuntime for NativeFastInferRuntime {
    fn infer(&mut self, input: &PreparedInput) -> anyhow::Result<InferenceOutput> {
        let action_elements = self.chunk_size * 32;
        ensure!(
            input.image_shape == [self.image_count, 3, 448, 448],
            "native vision input differs from configured image count, got {:?}",
            input.image_shape
        );
        ensure!(
            input.images_nchw_fp16.len() == self.image_count * 3 * 448 * 448,
            "native vision input has the wrong element count"
        );
        ensure!(
            input.input_ids.len() == input.attention_mask.len()
                && input.input_ids.len() == input.token_type_ids.len(),
            "Prefix metadata tensor lengths differ"
        );
        ensure!(
            input.diffusion_noise.len() == action_elements,
            "diffusion noise must contain {action_elements} values"
        );

        let request = NativeRequest {
            images: input.images_nchw_fp16.as_ptr(),
            images_len: input.images_nchw_fp16.len(),
            input_ids: input.input_ids.as_ptr(),
            prefix_len: input.input_ids.len(),
            attention_mask: input.attention_mask.as_ptr(),
            token_type_ids: input.token_type_ids.as_ptr(),
            diffusion_noise: input.diffusion_noise.as_ptr(),
            diffusion_noise_len: input.diffusion_noise.len(),
            action_mask: input.action_mask.as_ptr(),
            action_mask_len: input.action_mask.len(),
        };
        let mut actions = vec![0.0f32; action_elements];
        let mut response = NativeResponse {
            actions: actions.as_mut_ptr(),
            actions_capacity: actions.len(),
            actions_len: 0,
            prefix_bucket: 0,
            cuda_graph_nodes: 0,
            suffix_iterations: 0,
            suffix_layer_executions: 0,
            policy_call_index: 0,
            cumulative_suffix_iterations: 0,
            model_latency_ms: 0.0,
            host_prepare_latency_ms: 0.0,
            input_upload_gpu_ms: 0.0,
            vision_gpu_ms: 0.0,
            graph_gpu_ms: 0.0,
            output_copy_gpu_ms: 0.0,
        };
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let status = unsafe {
            dm05_runtime_infer(
                self.handle.as_ptr(),
                &request,
                &mut response,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        native_result(status, &error).map_err(dexinf_core::native_execution)?;
        (|| -> anyhow::Result<()> {
            ensure!(
                response.actions_len == action_elements,
                "native runtime returned {} actions, expected {action_elements}",
                response.actions_len
            );
            ensure!(
                response.cuda_graph_nodes > 0,
                "native runtime returned an empty CUDA graph"
            );
            ensure!(
                response.suffix_iterations == self.expected_suffix_iterations,
                "native runtime replayed {} suffix iterations, expected {}",
                response.suffix_iterations,
                self.expected_suffix_iterations
            );
            ensure!(
                response.suffix_layer_executions == response.suffix_iterations * 34,
                "native runtime returned an inconsistent suffix layer count"
            );
            ensure!(
                response.policy_call_index > 0
                    && response.cumulative_suffix_iterations >= response.suffix_iterations as u64,
                "native runtime returned invalid policy-call audit counters"
            );
            ensure!(
                [
                    response.model_latency_ms,
                    response.host_prepare_latency_ms,
                    response.input_upload_gpu_ms,
                    response.vision_gpu_ms,
                    response.graph_gpu_ms,
                    response.output_copy_gpu_ms,
                ]
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0),
                "native runtime returned invalid timing values"
            );
            Ok(())
        })()
        .map_err(dexinf_core::native_execution)?;
        Ok(InferenceOutput {
            normalized_actions: actions,
            action_shape: [1, self.chunk_size, 32],
            prefix_bucket: response.prefix_bucket,
            audit: InferenceAudit {
                cuda_graph_nodes: response.cuda_graph_nodes,
                suffix_iterations: response.suffix_iterations,
                suffix_layer_executions: response.suffix_layer_executions,
                policy_call_index: response.policy_call_index,
                cumulative_suffix_iterations: response.cumulative_suffix_iterations,
            },
            timings: InferenceTimings {
                model: duration_ms(response.model_latency_ms),
                host_prepare: duration_ms(response.host_prepare_latency_ms),
                input_upload_gpu: duration_ms(response.input_upload_gpu_ms),
                vision_gpu: duration_ms(response.vision_gpu_ms),
                graph_gpu: duration_ms(response.graph_gpu_ms),
                output_copy_gpu: duration_ms(response.output_copy_gpu_ms),
            },
        })
    }
}

fn duration_ms(value: f64) -> Duration {
    Duration::from_secs_f64(value / 1000.0)
}

impl Drop for NativeFastInferRuntime {
    fn drop(&mut self) {
        unsafe { dm05_runtime_destroy(self.handle.as_ptr()) };
    }
}

fn path_c_string(path: &std::path::Path) -> anyhow::Result<CString> {
    CString::new(path.as_os_str().as_encoded_bytes())
        .with_context(|| format!("path contains an embedded NUL: {}", path.display()))
}

fn native_result(status: i32, error: &[c_char]) -> anyhow::Result<()> {
    if status == 0 {
        return Ok(());
    }
    let message = unsafe { CStr::from_ptr(error.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    anyhow::bail!(if message.is_empty() {
        format!("native runtime failed with status {status}")
    } else {
        message
    })
}
