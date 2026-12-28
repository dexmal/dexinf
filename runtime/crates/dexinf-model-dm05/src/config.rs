use std::{
    fs,
    net::SocketAddr,
    path::{Path, PathBuf},
};

use anyhow::{Context, ensure};
use serde::{Deserialize, Serialize};

pub const SUPPORTED_PREFIX_BUCKETS: [usize; 5] = [576, 704, 768, 896, 1024];

fn default_bind() -> SocketAddr {
    "0.0.0.0:7890".parse().expect("static socket address")
}

fn default_buckets() -> Vec<usize> {
    SUPPORTED_PREFIX_BUCKETS.to_vec()
}

fn default_diffusion_steps() -> usize {
    10
}

fn default_chunk_size() -> usize {
    10
}

fn default_sampling_mode() -> SamplingMode {
    SamplingMode::LegacyEuler
}

fn default_snapflow_velocity_clip() -> f32 {
    20.0
}

fn default_image_keys() -> Vec<String> {
    vec!["images_1".into(), "images_2".into()]
}

fn default_output_action_dim() -> usize {
    7
}

fn default_max_prefix_len() -> usize {
    1024
}

fn default_tokenizer_max_length() -> usize {
    576
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SamplingMode {
    #[default]
    LegacyEuler,
    Snapflow1,
}

impl SamplingMode {
    pub const fn native_value(self) -> u32 {
        match self {
            Self::LegacyEuler => 0,
            Self::Snapflow1 => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefixMlpBackend {
    Fp8TensorRt,
    #[default]
    Bf16,
}
impl PrefixMlpBackend {
    pub const fn native_value(self) -> u32 {
        match self {
            Self::Fp8TensorRt => 0,
            Self::Bf16 => 1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FastInferConfig {
    /// Bound by the adapter to the registered model, never supplied by a recipe.
    #[serde(skip)]
    pub robot_prompt_label: String,
    pub model_dir: PathBuf,
    pub weight_pack: PathBuf,
    pub vision_engine: PathBuf,
    #[serde(default)]
    pub prefix_mlp_engine_dir: PathBuf,
    #[serde(default)]
    pub prefix_mlp_backend: PrefixMlpBackend,
    #[serde(default, rename = "thorFP8")]
    pub thor_fp8: bool,
    #[serde(default)]
    pub thor_fp8_weight_pack: Option<PathBuf>,
    #[serde(default)]
    pub thor_fp8_weight_pack_sha256: Option<String>,
    #[serde(skip)]
    pub runtime_build_metadata: Option<serde_json::Value>,
    #[serde(default)]
    pub prefix_mlp_runtime_manifest: Option<PathBuf>,
    #[serde(default)]
    pub prefix_mlp_validation_report: Option<PathBuf>,
    #[serde(default)]
    pub diffusion_noise_bf16: Option<PathBuf>,

    // Runtime artifact identities are explicit deployment inputs.  They are
    // intentionally not inferred from mutable sidecars at process start.
    #[serde(default)]
    pub model_config_sha256: Option<String>,
    #[serde(default)]
    pub norm_stats_sha256: Option<String>,
    #[serde(default)]
    pub tokenizer_sha256: Option<String>,
    #[serde(default)]
    pub checkpoint_manifest_sha256: Option<String>,
    #[serde(skip)]
    pub checkpoint_manifest: Option<PathBuf>,
    #[serde(default)]
    pub source_model_sha256: Option<String>,
    #[serde(default)]
    pub weight_pack_sha256: Option<String>,
    #[serde(default)]
    pub weight_pack_sidecar_sha256: Option<String>,
    #[serde(default)]
    pub vision_engine_sha256: Option<String>,
    #[serde(default)]
    pub prefix_mlp_runtime_manifest_sha256: Option<String>,
    #[serde(default)]
    pub prefix_verification: Option<PathBuf>,
    #[serde(default)]
    pub prefix_verification_sha256: Option<String>,
    #[serde(default)]
    pub diffusion_noise_sha256: Option<String>,

    #[serde(default = "default_bind")]
    pub bind: SocketAddr,
    #[serde(default = "default_buckets")]
    pub prefix_buckets: Vec<usize>,
    #[serde(default = "default_diffusion_steps")]
    pub diffusion_steps: usize,
    #[serde(default = "default_chunk_size")]
    pub chunk_size: usize,
    #[serde(default = "default_sampling_mode")]
    pub sampling_mode: SamplingMode,
    #[serde(default = "default_snapflow_velocity_clip")]
    pub snapflow_velocity_clip: f32,
    #[serde(default = "default_image_keys")]
    pub image_keys: Vec<String>,
    #[serde(default = "default_output_action_dim")]
    pub output_action_dim: usize,
    #[serde(default = "default_max_prefix_len")]
    pub max_prefix_len: usize,
    #[serde(default = "default_tokenizer_max_length")]
    pub tokenizer_max_length: usize,
    #[serde(default)]
    pub add_state: bool,
    #[serde(default)]
    pub inference_seed: u64,
}

impl FastInferConfig {
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let source = fs::read_to_string(path)
            .with_context(|| format!("cannot read config {}", path.display()))?;
        let raw: toml::Value = toml::from_str(&source)
            .with_context(|| format!("invalid TOML in {}", path.display()))?;
        ensure!(
            raw.as_table()
                .is_some_and(|table| !table.keys().any(|key| key.starts_with("prefix_mlp_"))),
            "config contains removed Prefix MLP backend options"
        );
        toml::from_str(&source).with_context(|| format!("invalid TOML in {}", path.display()))
    }

    /// The compiled adapters have two complete observation/action contracts.
    pub fn is_robotwin2(&self) -> bool {
        self.image_keys.len() == 3 && self.chunk_size == 50
    }

    pub fn validate_geometry(&self) -> anyhow::Result<()> {
        ensure!(
            (self.image_keys.len() == 2 && self.chunk_size == 10 && self.output_action_dim == 7)
                || (self.is_robotwin2()
                    && self.output_action_dim == 14
                    && self.add_state
                    && self.tokenizer_max_length == 1024
                    && self.prefix_buckets.iter().all(|v| [896, 1024].contains(v))),
            "compiled geometry requires LIBERO 2 images/chunk10/output7 or RoboTwin2 3 images/chunk50/output14/state tokens/buckets896,1024"
        );
        Ok(())
    }

    pub fn validate_paths(&self) -> anyhow::Result<()> {
        ensure!(
            self.model_dir.is_dir(),
            "model_dir does not exist: {}",
            self.model_dir.display()
        );
        ensure!(
            self.weight_pack.is_file(),
            "weight_pack does not exist: {}",
            self.weight_pack.display()
        );
        ensure!(
            self.vision_engine.is_file(),
            "vision_engine does not exist: {}",
            self.vision_engine.display()
        );
        if self.prefix_mlp_backend == PrefixMlpBackend::Fp8TensorRt {
            ensure!(
                self.prefix_mlp_engine_dir.is_dir(),
                "prefix_mlp_engine_dir does not exist: {}",
                self.prefix_mlp_engine_dir.display()
            );
            if let Some(path) = &self.prefix_mlp_runtime_manifest {
                ensure!(
                    path.is_file(),
                    "prefix_mlp_runtime_manifest does not exist: {}",
                    path.display()
                );
            }
            if let Some(path) = &self.prefix_mlp_validation_report {
                ensure!(
                    path.is_file(),
                    "prefix_mlp_validation_report does not exist: {}",
                    path.display()
                );
            }
        } else {
            ensure!(
                self.prefix_mlp_engine_dir.as_os_str().is_empty()
                    && self.prefix_mlp_runtime_manifest.is_none()
                    && self.prefix_mlp_validation_report.is_none(),
                "BF16 Prefix MLP must not reference FP8 engine artifacts"
            );
        }
        if let Some(path) = &self.diffusion_noise_bf16 {
            ensure!(
                path.is_file(),
                "diffusion_noise_bf16 does not exist: {}",
                path.display()
            );
        }
        ensure!(
            self.thor_fp8 == self.thor_fp8_weight_pack.is_some()
                && self.thor_fp8 == self.thor_fp8_weight_pack_sha256.is_some(),
            "thorFP8 requires a hash-bound quantized weight pack, and disabled mode must not load one"
        );
        if self.thor_fp8 {
            ensure!(
                self.prefix_mlp_backend == PrefixMlpBackend::Bf16,
                "thorFP8 uses BF16 base weights without Prefix TRT engines"
            );
            ensure!(
                self.thor_fp8_weight_pack
                    .as_ref()
                    .is_some_and(|path| path.is_file()),
                "thorFP8 quantized weight pack does not exist"
            );
        }
        ensure!(
            self.diffusion_noise_bf16.is_some() == self.diffusion_noise_sha256.is_some(),
            "diffusion_noise_bf16 and diffusion_noise_sha256 must be configured together"
        );
        ensure!(
            !self.prefix_buckets.is_empty(),
            "prefix_buckets must not be empty"
        );
        match self.sampling_mode {
            SamplingMode::LegacyEuler => ensure!(
                self.diffusion_steps == 10,
                "legacy_euler requires diffusion_steps=10"
            ),
            SamplingMode::Snapflow1 => ensure!(
                self.diffusion_steps == 1,
                "snapflow1 requires diffusion_steps=1"
            ),
        }
        ensure!(
            self.snapflow_velocity_clip.is_finite() && self.snapflow_velocity_clip > 0.0,
            "snapflow_velocity_clip must be positive and finite"
        );
        if self.sampling_mode == SamplingMode::Snapflow1 {
            ensure!(
                self.snapflow_velocity_clip == 20.0,
                "the strict SnapFlow v2 contract requires snapflow_velocity_clip=20"
            );
        }
        self.validate_geometry()?;
        ensure!(
            self.tokenizer_max_length > 0 && self.tokenizer_max_length <= self.max_prefix_len,
            "tokenizer_max_length must be within 1..={}",
            self.max_prefix_len
        );

        let mut sorted = self.prefix_buckets.clone();
        sorted.sort_unstable();
        sorted.dedup();
        ensure!(
            sorted == self.prefix_buckets,
            "prefix_buckets must be strictly increasing and unique"
        );
        ensure!(
            self.prefix_buckets
                .iter()
                .all(|value| SUPPORTED_PREFIX_BUCKETS.contains(value)),
            "prefix_buckets must only contain compiled profiles {:?}",
            SUPPORTED_PREFIX_BUCKETS
        );
        ensure!(
            self.prefix_buckets
                .iter()
                .all(|&value| value <= self.max_prefix_len),
            "prefix_buckets must not exceed max_prefix_len {}",
            self.max_prefix_len
        );
        ensure!(
            self.prefix_buckets.last().copied().unwrap_or_default() >= self.tokenizer_max_length,
            "largest prefix bucket must cover tokenizer_max_length {}",
            self.tokenizer_max_length
        );

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{FastInferConfig, PrefixMlpBackend};

    #[test]
    fn direct_config_load_rejects_removed_prefix_backend_options() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("dm05.toml");
        std::fs::write(
            &path,
            "model_dir='model'\nweight_pack='weights'\nvision_engine='vision'\n",
        )
        .unwrap();
        assert_eq!(
            FastInferConfig::load(&path).unwrap().prefix_mlp_backend,
            PrefixMlpBackend::Bf16
        );
        std::fs::write(
            &path,
            "model_dir='model'\nweight_pack='weights'\nvision_engine='vision'\nprefix_mlp_backend='fp8_tensor_rt'\n",
        )
        .unwrap();
        assert!(
            FastInferConfig::load(&path)
                .unwrap_err()
                .to_string()
                .contains("removed Prefix MLP backend options")
        );
    }
}
