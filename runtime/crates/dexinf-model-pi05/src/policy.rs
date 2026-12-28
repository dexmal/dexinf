//! PI0.5 LIBERO policy with native image, tokenizer, model and output handling.
use crate::{
    model::{Model, PrefixTrtConfig, SamplingMode, TrtConfig, VisionTrtConfig},
    tokenizer::Tokenizer,
};
use anyhow::{Context, ensure};
use dexinf_core::{
    ActionChunk, Capabilities, EncodedImage, InferenceRequest, ModelSession,
    TextGeometryCapabilities,
};
use rayon::prelude::*;
use std::{collections::BTreeMap, io::Cursor, time::Instant};

pub const CAMERAS: [&str; 2] = ["agentview_image", "robot0_eye_in_hand_image"];

pub use crate::config::{Assets, PrefixTrtAssets, TextGeometry, TrtAssets, VisionTrtAssets};

pub use dexinf_core::NativeExecutionFailure;

pub struct Policy {
    model: Model,
    tokenizer: Tokenizer,
    capabilities: Capabilities,
    image_lut: [f32; 256],
    action_q01: [f64; 7],
    action_range: [f64; 7],
    fixed_noise: Option<Vec<f32>>,
    request_noise_seed: Option<u64>,
    diagnostic_trace: Option<std::fs::File>,
    diagnostic_calls: u64,
    max_valid_text_tokens: usize,
    image_pool: rayon::ThreadPool,
}

fn stats<const N: usize>(
    value: &serde_json::Value,
    field: &str,
    quantile: &str,
) -> anyhow::Result<[f64; N]> {
    let array = value["norm_stats"][field][quantile]
        .as_array()
        .context("PI0.5 normalization array missing")?;
    ensure!(
        array.len() == N,
        "PI0.5 {field}/{quantile} dimension differs"
    );
    let mut values = [0.; N];
    for (out, input) in values.iter_mut().zip(array) {
        *out = input
            .as_f64()
            .context("PI0.5 normalization value is not numeric")?;
        ensure!(out.is_finite(), "PI0.5 nonfinite normalization value");
    }
    Ok(values)
}

impl Policy {
    pub fn load(assets: Assets, device: i32) -> anyhow::Result<Self> {
        let norm: serde_json::Value = serde_json::from_slice(&assets.norm_stats)?;
        let _state_q01 = stats::<8>(&norm, "state", "q01")?;
        let _state_q99 = stats::<8>(&norm, "state", "q99")?;
        let action_q01 = stats::<7>(&norm, "actions", "q01")?;
        let action_q99 = stats::<7>(&norm, "actions", "q99")?;
        let action_range = std::array::from_fn(|i| action_q99[i] - action_q01[i] + 1e-6);
        let tokenizer = Tokenizer::load(&assets.tokenizer).map_err(anyhow::Error::msg)?;
        let trt = assets.trt.as_ref().map(|value| TrtConfig {
            provider: &value.provider,
            vision: value.vision.as_ref().map(|vision| VisionTrtConfig {
                helper: &vision.helper,
                engine: &vision.engine,
                prefix_tokens: vision.prefix_tokens,
            }),
            prefix: value.prefix.as_ref().map(|prefix| PrefixTrtConfig {
                helper: &prefix.helper,
                engine_dir: &prefix.engine_dir,
                layer_mask: prefix.layer_mask,
                prefix_tokens: prefix.prefix_tokens,
            }),
        });
        let mut model = match assets.sampling {
            Some(mode) => Model::load_configured(
                &assets.vision,
                &assets.weights,
                &assets.weights_sha256,
                device,
                trt,
                mode,
            ),
            None => Model::load(
                &assets.vision,
                &assets.weights,
                &assets.weights_sha256,
                device,
                trt,
            ),
        }
        .map_err(anyhow::Error::msg)?;
        if let Some(scales) = assets.thor_scales {
            model
                .configure_thor_scales(&scales)
                .map_err(anyhow::Error::msg)?;
        }
        let inferred_physical_text_slots = match model.prefix_tokens() {
            544 => 32,
            712 | 968 => 200,
            value => anyhow::bail!("Unsupported PI0.5 native prefix geometry: {value}"),
        };
        let actual_geometry = TextGeometry {
            input_text_slots: Model::TOKEN_COUNT,
            physical_text_slots: inferred_physical_text_slots,
            max_valid_text_tokens: model.max_valid_text_tokens(),
            prefix_tokens: model.prefix_tokens(),
            oversize_behavior: "reject".into(),
        };
        if let Some(expected) = &assets.text_geometry {
            ensure!(
                expected.input_text_slots == actual_geometry.input_text_slots
                    && expected.physical_text_slots == actual_geometry.physical_text_slots
                    && expected.max_valid_text_tokens == actual_geometry.max_valid_text_tokens
                    && expected.prefix_tokens == actual_geometry.prefix_tokens
                    && expected.oversize_behavior == actual_geometry.oversize_behavior,
                "PI0.5 bundle/native text geometry differs"
            );
        } else {
            ensure!(
                actual_geometry.prefix_tokens != 544,
                "PI0.5 compact text geometry requires explicit bundle metadata"
            );
        }
        let image_lut = model.image_lut().map_err(anyhow::Error::msg)?;
        let capabilities = Capabilities {
            schema_version: 1,
            model_id: "pi05-libero".into(),
            family: "pi05".into(),
            variant: if assets.sampling == Some(SamplingMode::Snapflow1) {
                "snapflow1".into()
            } else {
                "base".into()
            },
            cameras: CAMERAS.iter().map(|s| s.to_string()).collect(),
            state_dim: 8,
            action_dim: 7,
            chunk_size: 10,
            batch_size: 1,
            bundle_sha256: assets.bundle_sha256,
            candidate: assets.candidate,
            execution_mode: None,
            text_geometry: Some(TextGeometryCapabilities {
                input_text_slots: actual_geometry.input_text_slots,
                physical_text_slots: actual_geometry.physical_text_slots,
                max_valid_text_tokens: actual_geometry.max_valid_text_tokens,
                prefix_tokens: actual_geometry.prefix_tokens,
                oversize_behavior: actual_geometry.oversize_behavior.clone(),
            }),
        };
        let diagnostic_trace = std::env::var_os("DEXINF_PI05_TRACE")
            .map(|path| {
                std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(path)
            })
            .transpose()?;
        let image_pool = build_image_pool()?;
        Ok(Self {
            model,
            tokenizer,
            capabilities,
            image_lut,
            action_q01,
            action_range,
            fixed_noise: None,
            request_noise_seed: crate::noise::configured_seed().map_err(anyhow::Error::msg)?,
            diagnostic_trace,
            diagnostic_calls: 0,
            max_valid_text_tokens: actual_geometry.max_valid_text_tokens,
            image_pool,
        })
    }

    pub fn set_diagnostic_noise(&mut self, bytes: &[u8]) -> anyhow::Result<String> {
        ensure!(
            self.request_noise_seed.is_none(),
            "Fixed and request-local noise are mutually exclusive"
        );
        use sha2::{Digest, Sha256};
        ensure!(
            bytes.len() == Model::ACTION_ELEMENTS * 4,
            "PI0.5 diagnostic noise requires 320 FP32 values"
        );
        let noise: Vec<_> = bytes
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        ensure!(
            noise.iter().all(|x| x.is_finite()),
            "Nonfinite PI0.5 diagnostic noise"
        );
        self.fixed_noise = Some(noise);
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }

    /// Finish capture on the owning thread before publishing service readiness.
    pub fn warmup(&mut self) -> anyhow::Result<()> {
        let (tokens, mask) = self
            .tokenizer
            .encode("open the drawer")
            .map_err(anyhow::Error::msg)?;
        ensure!(
            mask.iter().filter(|&&value| value != 0).count() <= self.max_valid_text_tokens,
            "PI0.5 instruction exceeds this bundle's maximum of {} valid text tokens",
            self.max_valid_text_tokens
        );
        let images = vec![self.image_lut[0]; Model::IMAGE_ELEMENTS];
        for _ in 0..3 {
            self.model
                .forward(&images, &tokens, &mask, &vec![0.; Model::ACTION_ELEMENTS])
                .map_err(NativeExecutionFailure)?;
        }
        Ok(())
    }

    pub fn prepare(
        &mut self,
        request: &InferenceRequest,
    ) -> anyhow::Result<(Vec<f32>, [i32; 200], [u8; 200])> {
        ensure!(request.schema_version == 1, "Unsupported request schema");
        ensure!(
            request
                .expected_bundle_sha256
                .as_ref()
                .is_none_or(|v| v == &self.capabilities.bundle_sha256),
            "Request bundle identity differs"
        );
        ensure!(
            !request.instruction.trim().is_empty(),
            "Instruction must not be empty"
        );
        ensure!(
            request.state.len() == 8 && request.state.iter().all(|&v| (v as f32).is_finite()),
            "PI0.5 state requires eight finite values"
        );
        ensure!(
            request.images.len() == 2
                && CAMERAS.iter().all(|key| request.images.contains_key(*key)),
            "PI0.5 requires agentview and wrist cameras"
        );
        let (tokens, mask) = self
            .tokenizer
            .encode(&request.instruction)
            .map_err(anyhow::Error::msg)?;
        ensure!(
            mask.iter().filter(|&&value| value != 0).count() <= self.max_valid_text_tokens,
            "PI0.5 instruction exceeds this bundle's maximum of {} valid text tokens",
            self.max_valid_text_tokens
        );
        let images = prepare_images(&self.image_pool, &request.images, &self.image_lut)?;
        Ok((images, tokens, mask))
    }

    pub fn denormalize(&self, normalized: &[f32]) -> anyhow::Result<Vec<Vec<f32>>> {
        ensure!(
            normalized.len() == 320 && normalized.iter().all(|v| v.is_finite()),
            "PI0.5 normalized actions differ"
        );
        let mut actions = Vec::with_capacity(10);
        for row in normalized.chunks_exact(32) {
            let values = (0..7)
                .map(|i| {
                    let half = (row[i] + 1.0f32) / 2.0f32;
                    ((half as f64) * self.action_range[i] + self.action_q01[i]) as f32
                })
                .collect::<Vec<_>>();
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "PI0.5 action normalization overflow"
            );
            actions.push(values);
        }
        Ok(actions)
    }
    pub fn image_lut(&self) -> &[f32; 256] {
        &self.image_lut
    }
}

impl ModelSession for Policy {
    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }
    fn infer(&mut self, request: InferenceRequest) -> anyhow::Result<ActionChunk> {
        let start = Instant::now();
        let (images, tokens, mask) = self
            .prepare(&request)
            .map_err(dexinf_core::request_validation)?;
        let prepare_ms = start.elapsed().as_secs_f64() * 1000.;
        let model_start = Instant::now();
        let noise = match (self.request_noise_seed, &self.fixed_noise) {
            (Some(seed), None) => {
                let id = request.request_id.as_deref().ok_or_else(|| {
                    dexinf_core::RequestValidationError(
                        "Request-local noise requires request_id".into(),
                    )
                })?;
                crate::noise::generate(id, seed).map_err(dexinf_core::RequestValidationError)?
            }
            (None, Some(values)) => values.clone(),
            (None, None) => self.model.sample_noise().map_err(NativeExecutionFailure)?,
            (Some(_), Some(_)) => anyhow::bail!("Conflicting PI0.5 noise configuration"),
        };
        let normalized = self
            .model
            .forward(&images, &tokens, &mask, &noise)
            .map_err(NativeExecutionFailure)?;
        let model_ms = model_start.elapsed().as_secs_f64() * 1000.;
        let actions = self
            .denormalize(&normalized)
            .map_err(dexinf_core::native_execution)?;
        let policy_ms = start.elapsed().as_secs_f64() * 1000.;
        let result = ActionChunk {
            schema_version: 1,
            model_id: self.capabilities.model_id.clone(),
            bundle_sha256: self.capabilities.bundle_sha256.clone(),
            execution_mode: None,
            shape: [10, 7],
            actions,
            timings: BTreeMap::from([
                ("preprocess_ms".into(), prepare_ms),
                ("model_ms".into(), model_ms),
                ("policy_ms".into(), policy_ms),
            ]),
            request_id: request.request_id.clone(),
            cot: None,
            normalized: None,
            noise_sha256: self
                .request_noise_seed
                .map(|_| crate::noise::fp32_hash(&noise)),
        };
        if let Some(trace) = &mut self.diagnostic_trace {
            use sha2::{Digest, Sha256};
            use std::io::Write;
            let fp32_hash = |values: &[f32]| {
                let mut hash = Sha256::new();
                for value in values {
                    hash.update(value.to_le_bytes());
                }
                format!("{:x}", hash.finalize())
            };
            let row = serde_json::json!({"call":self.diagnostic_calls,"bundle_sha256":self.capabilities.bundle_sha256,
                "noise_mode":if self.request_noise_seed.is_some(){"request_local"}else if self.fixed_noise.is_some(){"fixed"}else{"sampled"},
                "noise_protocol":self.request_noise_seed.map(|_|crate::noise::PROTOCOL),"noise_seed":self.request_noise_seed,
                "noise_sha256":fp32_hash(&noise),"normalized_sha256":fp32_hash(&normalized),
                "request_sha256":format!("{:x}",Sha256::digest(serde_json::to_vec(&request)?)),
                "normalized_actions":normalized,"result":result});
            // Optional diagnostic IO is outside Policy timers. Benchmarks must
            // leave DEXINF_PI05_TRACE unset; quality runs bind this trace.
            writeln!(trace, "{}", serde_json::to_string(&row)?)
                .map_err(anyhow::Error::from)
                .map_err(dexinf_core::native_execution)?;
            self.diagnostic_calls += 1;
        }
        Ok(result)
    }
}

fn build_image_pool() -> anyhow::Result<rayon::ThreadPool> {
    Ok(image_pool_builder().build()?)
}

fn image_pool_builder() -> rayon::ThreadPoolBuilder {
    rayon::ThreadPoolBuilder::new()
        .num_threads(CAMERAS.len())
        .thread_name(|index| format!("pi05-image-{index}"))
}

fn prepare_images(
    image_pool: &rayon::ThreadPool,
    encoded: &BTreeMap<String, EncodedImage>,
    image_lut: &[f32; 256],
) -> anyhow::Result<Vec<f32>> {
    let decoded = image_pool.install(|| {
        CAMERAS
            .par_iter()
            .map(|name| {
                encoded
                    .get(*name)
                    .context("PI0.5 required camera missing")
                    .and_then(decode_image)
            })
            .collect::<Vec<_>>()
    });
    let mut images = vec![image_lut[0]; Model::IMAGE_ELEMENTS];
    for (camera, result) in decoded.into_iter().enumerate() {
        let rgb = result?;
        for (pixel, values) in rgb.chunks_exact(3).enumerate() {
            for channel in 0..3 {
                images[camera * 3 * 224 * 224 + channel * 224 * 224 + pixel] =
                    image_lut[values[channel] as usize];
            }
        }
    }
    Ok(images)
}

fn decode_image(image: &EncodedImage) -> anyhow::Result<Vec<u8>> {
    let format = match image.encoding.as_str() {
        "png" => image::ImageFormat::Png,
        "jpeg" => image::ImageFormat::Jpeg,
        _ => anyhow::bail!("Image encoding must be png or jpeg"),
    };
    let bytes = base64::decode(&image.data).context("Invalid base64 image")?;
    ensure!(
        image::guess_format(&bytes)? == format,
        "Image encoding does not match bytes"
    );
    match format {
        image::ImageFormat::Png => ensure!(
            bytes.len() >= 33 && &bytes[12..16] == b"IHDR" && bytes[24] == 8 && bytes[25] == 2,
            "PI0.5 requires original PNG RGB8; no palette/alpha/grayscale conversion"
        ),
        image::ImageFormat::Jpeg => ensure!(
            jpeg_components(&bytes) == Some(3),
            "PI0.5 requires original JPEG RGB; no grayscale/CMYK conversion"
        ),
        _ => unreachable!(),
    }
    if format == image::ImageFormat::Jpeg {
        return crate::jpeg::decode(&bytes).map_err(anyhow::Error::msg);
    }
    let mut reader = image::ImageReader::with_format(Cursor::new(bytes), format);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(224);
    limits.max_image_height = Some(224);
    limits.max_alloc = Some(2 * 1024 * 1024);
    reader.limits(limits);
    let decoded = reader.decode().context("PI0.5 image decode failed")?;
    ensure!(
        decoded.width() == 224
            && decoded.height() == 224
            && decoded.color() == image::ColorType::Rgb8,
        "PI0.5 images must be 224x224 RGB uint8"
    );
    Ok(decoded
        .as_rgb8()
        .context("PI0.5 RGB decoder contract differs")?
        .as_raw()
        .clone())
}

fn jpeg_components(bytes: &[u8]) -> Option<u8> {
    if !bytes.starts_with(&[0xff, 0xd8]) {
        return None;
    }
    let mut at = 2;
    while at < bytes.len() {
        if bytes[at] != 0xff {
            return None;
        }
        while bytes.get(at) == Some(&0xff) {
            at += 1;
        }
        let marker = *bytes.get(at)?;
        at += 1;
        if marker == 0xda || marker == 0xd9 {
            return None;
        }
        if marker == 0x01 || (0xd0..=0xd8).contains(&marker) {
            continue;
        }
        let length = u16::from_be_bytes([*bytes.get(at)?, *bytes.get(at + 1)?]) as usize;
        if length < 2 || at.checked_add(length)? > bytes.len() {
            return None;
        }
        if (0xc0..=0xcf).contains(&marker) && ![0xc4, 0xc8, 0xcc].contains(&marker) {
            return if length >= 8 {
                bytes.get(at + 7).copied()
            } else {
                None
            };
        }
        at += length;
    }
    None
}

#[cfg(test)]
#[path = "policy_tests.rs"]
mod tests;
