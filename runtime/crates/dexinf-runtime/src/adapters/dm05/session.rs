use crate::bundle::Bundle;

use anyhow::ensure;
use dexinf_core::{ActionChunk, Capabilities, InferenceRequest, ModelSession};
use dm05_fastinfer::{
    artifacts::RuntimeArtifacts,
    preprocess::{IMAGE_ELEMENTS, NormStats, PromptBuilder, PromptMetadata},
    runtime::{FastInferRuntime, NativeFastInferRuntime, PreparedInput},
};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};
use std::{collections::BTreeMap, time::Instant};

/// Model-specific pipeline; only the owned observation/action API reaches core.
pub struct Dm05Session {
    runtime: NativeFastInferRuntime,
    artifacts: RuntimeArtifacts,
    capabilities: Capabilities,
    norm: NormStats,
    prompt: PromptBuilder,
    robot_prompt_label: String,
    images: Vec<u16>,
    fixed_noise: Option<Vec<f32>>,
    rng: StdRng,
}

impl Dm05Session {
    pub fn infer_preprocessed(
        &mut self,
        instruction: String,
        state: Vec<f32>,
        images_nchw_fp16: Vec<u16>,
        image_preprocess_ms: f64,
    ) -> anyhow::Result<ActionChunk> {
        let request = InferenceRequest {
            schema_version: 1,
            instruction,
            images: BTreeMap::new(),
            state: state.into_iter().map(f64::from).collect(),
            request_id: None,
            session_id: None,
            obs_timestamp_s: None,
            control_step: None,
            history_images: None,
            enable_cot: None,
            seed: None,
            expected_bundle_sha256: Some(self.capabilities.bundle_sha256.clone()),
        };
        self.infer_with_preprocessed(request, Some((images_nchw_fp16, image_preprocess_ms)))
    }

    fn infer_with_preprocessed(
        &mut self,
        request: InferenceRequest,
        preprocessed: Option<(Vec<u16>, f64)>,
    ) -> anyhow::Result<ActionChunk> {
        let start = Instant::now();
        let image_was_preprocessed = preprocessed.is_some();
        let (input, token_ms, image_ms) = (|| -> anyhow::Result<_> {
            ensure!(
                request
                    .expected_bundle_sha256
                    .as_ref()
                    .is_none_or(|expected| expected == &self.capabilities.bundle_sha256),
                "request bundle identity differs from loaded model"
            );
            ensure!(request.schema_version == 1, "unsupported request schema");
            ensure!(
                !request.instruction.trim().is_empty(),
                "instruction must not be empty"
            );
            ensure!(
                request.state.len() == self.capabilities.state_dim
                    && request.state.iter().all(|&v| (v as f32).is_finite()),
                "state must contain {} finite values",
                self.capabilities.state_dim
            );
            let token_start = Instant::now();
            let state: Vec<f32> = request.state.iter().map(|&value| value as f32).collect();
            let state = self.norm.normalize_state(&state)?;
            let tokenized = self.prompt.tokenize(
                &request.instruction,
                &state,
                PromptMetadata {
                    robot_type: Some(&self.robot_prompt_label),
                    control_mode: None,
                    speed: Some("0.5"),
                },
            )?;
            let token_ms = token_start.elapsed().as_secs_f64() * 1000.0;
            let image_ms = if let Some((images, measured_ms)) = preprocessed {
                ensure!(
                    request.images.is_empty()
                        && images.len() == self.capabilities.cameras.len() * IMAGE_ELEMENTS
                        && measured_ms.is_finite()
                        && measured_ms >= 0.0,
                    "invalid preprocessed camera input"
                );
                self.images = images;
                measured_ms
            } else {
                let image_start = Instant::now();
                super::prepare::decode_images(
                    &request.images,
                    &self.capabilities.cameras,
                    &mut self.images,
                )?;
                image_start.elapsed().as_secs_f64() * 1000.0
            };
            let noise = match &self.fixed_noise {
                Some(v) => v.clone(),
                None => (0..self.capabilities.chunk_size * 32)
                    .map(|_| StandardNormal.sample(&mut self.rng))
                    .collect(),
            };
            let mut mask = [0_f32; 32];
            mask[..self.capabilities.action_dim].fill(1.0);
            let input = PreparedInput {
                images_nchw_fp16: std::mem::take(&mut self.images),
                image_shape: [self.capabilities.cameras.len(), 3, 448, 448],
                input_ids: tokenized.input_ids,
                attention_mask: tokenized.attention_mask,
                token_type_ids: tokenized.token_type_ids,
                diffusion_noise: noise,
                action_mask: mask,
            };
            Ok((input, token_ms, image_ms))
        })()
        .map_err(dexinf_core::request_validation)?;
        let result = self.runtime.infer(&input);
        self.images = input.images_nchw_fp16;
        let output = result.map_err(dexinf_core::native_execution)?;
        let actions = (|| -> anyhow::Result<_> {
            let cropped = output
                .normalized_actions
                .chunks_exact(32)
                .flat_map(|row| row[..self.capabilities.action_dim].iter().copied())
                .collect::<Vec<_>>();
            let actions = self
                .norm
                .denormalize_action(&cropped, self.capabilities.action_dim)?;
            ensure!(
                actions.iter().all(|v| v.is_finite()),
                "native backend produced non-finite actions"
            );
            Ok(actions)
        })()
        .map_err(dexinf_core::native_execution)?;
        let mut timings = BTreeMap::new();
        for (name, duration) in [
            ("model_ms", output.timings.model),
            ("host_prepare_ms", output.timings.host_prepare),
            ("h2d_ms", output.timings.input_upload_gpu),
            ("vision_ms", output.timings.vision_gpu),
            ("graph_ms", output.timings.graph_gpu),
            ("d2h_ms", output.timings.output_copy_gpu),
        ] {
            timings.insert(name.into(), duration.as_secs_f64() * 1000.0);
        }
        timings.insert("tokenization_ms".into(), token_ms);
        timings.insert("image_preprocess_ms".into(), image_ms);
        // Preserve the original server_ms scope: the multipart path now
        // preprocesses before queue admission, so include that measured work.
        timings.insert(
            "server_ms".into(),
            start.elapsed().as_secs_f64() * 1000.0
                + if image_was_preprocessed {
                    image_ms
                } else {
                    0.0
                },
        );
        // Keep verified engine/weight snapshots alive until native destruction.
        let _ = self.artifacts.attestation();
        Ok(ActionChunk {
            schema_version: 1,
            model_id: self.capabilities.model_id.clone(),
            bundle_sha256: self.capabilities.bundle_sha256.clone(),
            execution_mode: self.capabilities.execution_mode.clone(),
            actions: actions
                .chunks_exact(self.capabilities.action_dim)
                .map(|row| row.to_vec())
                .collect(),
            shape: [self.capabilities.chunk_size, self.capabilities.action_dim],
            timings,
            request_id: request.request_id,
            cot: None,
            normalized: None,
            noise_sha256: None,
        })
    }

    /// Used only by the local diagnostic CLI; HTTP has no noise override field.
    pub fn set_diagnostic_noise(&mut self, bytes: &[u8]) -> anyhow::Result<String> {
        let (noise, sha256) = crate::diagnostic_noise(bytes, self.capabilities.chunk_size * 32)?;
        self.fixed_noise = Some(noise);
        Ok(sha256)
    }

    pub fn load(bundle: Bundle, device: i32) -> anyhow::Result<Self> {
        let config = bundle.dm05_config()?;
        let thor_fp8 = config.thor_fp8;
        let mut artifacts = RuntimeArtifacts::open(&config)?;
        let norm = NormStats::from_bytes(artifacts.norm_stats_bytes(), "bundle norm_stats")?;
        if config.is_robotwin2() {
            ensure!(
                norm.schema()
                    == dm05_fastinfer::preprocess::NormBoundsSchema::LegacyQuantile01And99
                    && norm.state.minimum.len() == 14
                    && norm.action.minimum.len() == 14,
                "RoboTwin2 requires fourteen-dimensional state/action q01/q99 statistics"
            );
        }
        let prompt = PromptBuilder::from_bytes(
            artifacts.tokenizer_bytes(),
            config.tokenizer_max_length,
            config.image_keys.clone(),
            config.add_state,
        )?;
        let fixed_noise = artifacts
            .diffusion_noise_bytes()
            .map(|bytes| crate::diagnostic_noise(bytes, config.chunk_size * 32).map(|v| v.0))
            .transpose()?;
        let runtime = NativeFastInferRuntime::create(&config, &artifacts, device)?;
        let identity = runtime.device_identity()?;
        artifacts.bind_native_runtime(identity.name, identity.uuid)?;
        artifacts.revalidate_after_native_load()?;
        let capabilities = Capabilities {
            schema_version: 1,
            model_id: bundle.string("/model_id")?.into(),
            family: "dm05".into(),
            variant: bundle.string("/variant")?.into(),
            cameras: config.image_keys.clone(),
            state_dim: if config.is_robotwin2() { 14 } else { 8 },
            action_dim: config.output_action_dim,
            chunk_size: config.chunk_size,
            batch_size: 1,
            bundle_sha256: bundle.sha256,
            candidate: bundle.candidate,
            text_geometry: None,
            execution_mode: thor_fp8.then(|| "thorFP8".into()),
        };
        Ok(Self {
            runtime,
            artifacts,
            capabilities,
            norm,
            prompt,
            robot_prompt_label: config.robot_prompt_label,
            images: vec![0; config.image_keys.len() * IMAGE_ELEMENTS],
            fixed_noise,
            rng: StdRng::seed_from_u64(config.inference_seed),
        })
    }
}

impl ModelSession for Dm05Session {
    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    fn infer(&mut self, request: InferenceRequest) -> anyhow::Result<ActionChunk> {
        self.infer_with_preprocessed(request, None)
    }
}
