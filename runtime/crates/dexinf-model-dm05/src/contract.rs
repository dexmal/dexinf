use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Read,
    os::unix::fs::MetadataExt,
    path::{Component, Path},
};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::{FastInferConfig, config::SamplingMode};

const SNAPFLOW_SCHEMA_NAME: &str = "opendm.dm05.snapflow";
const SNAPFLOW_SCHEMA_VERSION: u32 = 2;
const SNAPFLOW_MANIFEST: &str = "dm05_checkpoint_manifest.json";
#[cfg(test)]
const SNAPFLOW_TARGET_TIME_INIT_SEED: u64 = 20_260_805;
const SNAPFLOW_VELOCITY_CLIP: f64 = 20.0;
#[cfg(test)]
const TEACHER_CHECKPOINT_ID: &str = "dm05_260703_libro";
#[cfg(test)]
const TEACHER_MODEL_SHA256: &str =
    "34b8c4157e85a403566ba3fbc31939cf065016836ddf0e6b069fd5463274f2f2";
#[cfg(test)]
const TEACHER_CONFIG_SHA256: &str =
    "3dff4526e9b7d693d3df557e928ccc7a77f21ca0187e35ff7e3a430c1cbd2690";
#[cfg(test)]
const TEACHER_NORM_STATS_SHA256: &str =
    "333db58b2411cf87bfc0fbd51048d7a1d7ba5a7e92104678a0d65430bf5d2012";

#[derive(Debug, Error)]
pub enum ContractError {
    #[error("cannot read {path}: {source}")]
    Read {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid checkpoint config {path}: {source}")]
    Json {
        path: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("cannot hash {path}: {source}")]
    Hash {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("fastinfer contract mismatch: {0}")]
    Mismatch(String),
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct RopeConfig {
    pub rope_type: String,
    pub rope_theta: f64,
    #[serde(default)]
    pub factor: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TransformerContract {
    #[serde(default)]
    pub hidden_activation: Option<String>,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rope_parameters: BTreeMap<String, RopeConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VisionContract {
    pub image_size: usize,
    pub hidden_size: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VlmContract {
    pub mm_tokens_per_image: usize,
    pub image_token_index: usize,
    pub text_config: TransformerContract,
    pub vision_config: VisionContract,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CheckpointContract {
    pub model_type: String,
    #[serde(default)]
    pub architectures: Vec<String>,
    pub action_dim: usize,
    pub chunk_size: usize,
    #[serde(default)]
    pub history: bool,
    pub action_config: TransformerContract,
    pub vlm_config: VlmContract,
    #[serde(default)]
    pub sampling_mode: Option<String>,
    #[serde(default)]
    pub snapflow_schema_version: Option<u32>,
    #[serde(default)]
    pub snapflow_target_time_embedding: bool,
    #[serde(default)]
    pub snapflow_target_time_init_seed: Option<u64>,
    #[serde(default)]
    pub snapflow_distillation: bool,
    #[serde(default)]
    pub snapflow_fm_fraction: Option<f64>,
    #[serde(default)]
    pub snapflow_shortcut_weight: Option<f64>,
    #[serde(default)]
    pub snapflow_time_sampler: Option<String>,
    #[serde(default)]
    pub snapflow_velocity_clip: Option<f64>,
    #[serde(default)]
    pub snapflow_provenance: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestFile {
    sha256: String,
    size: u64,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct DistillationContract {
    fm_fraction: f64,
    shortcut_weight: f64,
    target_time_init_seed: u64,
    time_sampler: String,
    velocity_clip: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct SnapflowProvenance {
    teacher_checkpoint_id: String,
    teacher_model_sha256: String,
    teacher_config_sha256: String,
    teacher_norm_stats_sha256: String,
    teacher_data_manifest_sha256: String,
    parent_checkpoint: String,
    distillation: DistillationContract,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct SnapflowManifest {
    schema_name: String,
    schema_version: u32,
    model_type: String,
    sampling_mode: String,
    snapflow_target_time_embedding: bool,
    runtime_effective_rope: BTreeMap<String, RopeConfig>,
    files: BTreeMap<String, ManifestFile>,
    provenance: SnapflowProvenance,
}

#[derive(Debug, Clone)]
pub struct VerifiedSnapflowManifest {
    pub sha256: String,
    pub model_sha256: String,
    pub config_sha256: String,
    pub public_package: bool,
}

impl CheckpointContract {
    pub fn load(model_dir: &Path) -> Result<Self, ContractError> {
        let path = model_dir.join("config.json");
        let bytes = fs::read(&path).map_err(|source| ContractError::Read {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_bytes(&bytes, &path.display().to_string())
    }

    pub fn from_bytes(bytes: &[u8], source_name: &str) -> Result<Self, ContractError> {
        serde_json::from_slice(bytes).map_err(|source| ContractError::Json {
            path: source_name.to_owned(),
            source,
        })
    }

    pub fn is_snapflow_v2(&self) -> bool {
        self.sampling_mode.as_deref() == Some("snapflow1")
    }

    pub fn validate_fastinfer(&self, config: &FastInferConfig) -> Result<(), ContractError> {
        match config.sampling_mode {
            SamplingMode::LegacyEuler => {
                self.require(
                    matches!(self.model_type.as_str(), "dexbotic_dm05" | "dm05"),
                    "legacy_euler model_type must be dexbotic_dm05 or dm05",
                )?;
                self.require(
                    self.sampling_mode.as_deref().unwrap_or("legacy_euler") == "legacy_euler",
                    "legacy checkpoint must not advertise SnapFlow sampling",
                )?;
                self.require(
                    self.snapflow_schema_version.is_none()
                        && !self.snapflow_target_time_embedding
                        && !self.snapflow_distillation,
                    "legacy checkpoint must not advertise SnapFlow v2 fields",
                )?;
            }
            SamplingMode::Snapflow1 => self.validate_snapflow_execution_config()?,
        }
        self.require(!self.history, "native adapter does not implement history")?;
        self.require(self.action_dim == 32, "action_dim must be 32")?;
        self.require(
            self.chunk_size == config.chunk_size,
            "checkpoint and runtime chunk_size differ",
        )?;
        self.require(
            config.validate_geometry().is_ok(),
            "unsupported observation/action geometry",
        )?;
        if config.prefix_mlp_backend == crate::PrefixMlpBackend::Bf16 {
            self.require(
                self.vlm_config.text_config.hidden_activation.as_deref()
                    == Some("gelu_pytorch_tanh"),
                "BF16 Prefix requires tanh-approximated GELU",
            )?;
        }
        self.validate_transformer(&self.action_config, 1024, 4096, "action")?;
        self.validate_transformer(&self.vlm_config.text_config, 2560, 10240, "language")?;
        self.require(
            self.vlm_config.mm_tokens_per_image == 256,
            "mm_tokens_per_image must be 256",
        )?;
        self.require(
            self.vlm_config.vision_config.image_size == 448,
            "vision image_size must be 448",
        )?;
        self.require(
            matches!(
                (config.sampling_mode, config.diffusion_steps),
                (SamplingMode::LegacyEuler, 10) | (SamplingMode::Snapflow1, 1)
            ),
            "sampling mode and diffusion_steps disagree",
        )?;
        self.require(
            config.output_action_dim == if config.is_robotwin2() { 14 } else { 7 },
            "output action dimension differs from the compiled adapter",
        )?;
        let minimum_prefix = config.image_keys.len() * (self.vlm_config.mm_tokens_per_image + 1);
        self.require(
            config
                .prefix_buckets
                .iter()
                .all(|&bucket| bucket >= minimum_prefix),
            &format!("all prefix buckets must be at least {minimum_prefix}"),
        )?;
        Ok(())
    }

    pub fn verify_snapflow_manifest(
        &self,
        model_dir: &Path,
    ) -> Result<VerifiedSnapflowManifest, ContractError> {
        if model_dir.join("manifest.json").exists() {
            return crate::model_package::verify_source(model_dir)
                .map_err(|error| ContractError::Mismatch(error.to_string()));
        }
        self.validate_snapflow_config()?;
        require_regular_file(&model_dir.join("_SUCCESS"), "SnapFlow _SUCCESS marker")?;
        let manifest_path = model_dir.join(SNAPFLOW_MANIFEST);
        require_regular_file(&manifest_path, "SnapFlow v2 manifest")?;
        let manifest_bytes = fs::read(&manifest_path).map_err(|source| ContractError::Read {
            path: manifest_path.display().to_string(),
            source,
        })?;
        let manifest: SnapflowManifest =
            serde_json::from_slice(&manifest_bytes).map_err(|source| ContractError::Json {
                path: manifest_path.display().to_string(),
                source,
            })?;
        self.validate_manifest_metadata(&manifest)?;

        for required in ["model.safetensors", "config.json", "norm_stats.json"] {
            self.require(
                manifest.files.contains_key(required),
                &format!("SnapFlow manifest is missing required file {required}"),
            )?;
        }
        for (name, expected) in &manifest.files {
            validate_plain_basename(name)?;
            validate_sha256(&expected.sha256, &format!("files.{name}.sha256"))?;
            let path = model_dir.join(name);
            require_regular_file(&path, &format!("manifest file {name}"))?;
            let metadata = fs::metadata(&path).map_err(|source| ContractError::Read {
                path: path.display().to_string(),
                source,
            })?;
            self.require(
                metadata.len() == expected.size,
                &format!(
                    "SnapFlow file size mismatch for {name}: expected {}, got {}",
                    expected.size,
                    metadata.len()
                ),
            )?;
            let actual = sha256_file(&path)?;
            self.require(
                actual == expected.sha256,
                &format!(
                    "SnapFlow file SHA256 mismatch for {name}: expected {}, got {actual}",
                    expected.sha256
                ),
            )?;
        }

        let config_path = model_dir.join("config.json");
        let config_bytes = fs::read(&config_path).map_err(|source| ContractError::Read {
            path: config_path.display().to_string(),
            source,
        })?;
        let disk_config: Value =
            serde_json::from_slice(&config_bytes).map_err(|source| ContractError::Json {
                path: config_path.display().to_string(),
                source,
            })?;
        let manifest_provenance = serde_json::to_value(&manifest.provenance)
            .map_err(|error| ContractError::Mismatch(error.to_string()))?;
        self.require(
            disk_config.get("snapflow_provenance") == Some(&manifest_provenance),
            "config snapflow_provenance does not match the v2 manifest",
        )?;

        Ok(VerifiedSnapflowManifest {
            public_package: false,
            sha256: hex::encode(Sha256::digest(&manifest_bytes)),
            model_sha256: manifest
                .files
                .get("model.safetensors")
                .expect("required above")
                .sha256
                .clone(),
            config_sha256: manifest
                .files
                .get("config.json")
                .expect("required above")
                .sha256
                .clone(),
        })
    }

    /// Verify a runtime-only SnapFlow deployment.  The original 13 GB
    /// safetensors file is not consumed by inference, so deployments may retain
    /// its manifest identity instead of the file itself.  Every runtime file is
    /// still content-verified and the caller must provide the externally pinned
    /// model digest/size from the deployment contract.
    pub fn verify_snapflow_deployment_manifest(
        &self,
        manifest_bytes: &[u8],
        config_bytes: &[u8],
        verified_files: &BTreeMap<String, (u64, String)>,
    ) -> Result<VerifiedSnapflowManifest, ContractError> {
        self.validate_snapflow_config()?;
        let manifest: SnapflowManifest =
            serde_json::from_slice(manifest_bytes).map_err(|source| ContractError::Json {
                path: SNAPFLOW_MANIFEST.to_owned(),
                source,
            })?;
        self.validate_manifest_metadata(&manifest)?;
        for required in ["model.safetensors", "config.json", "norm_stats.json"] {
            self.require(
                manifest.files.contains_key(required),
                &format!("SnapFlow manifest is missing required file {required}"),
            )?;
        }
        self.require(
            manifest.files.len() == verified_files.len(),
            "deployment file identities do not exactly match the SnapFlow manifest",
        )?;
        for (name, expected) in &manifest.files {
            validate_plain_basename(name)?;
            validate_sha256(&expected.sha256, &format!("files.{name}.sha256"))?;
            let (actual_size, actual_sha256) = verified_files.get(name).ok_or_else(|| {
                ContractError::Mismatch(format!(
                    "deployment is missing identity for manifest file {name}"
                ))
            })?;
            self.require(
                *actual_size == expected.size,
                &format!(
                    "SnapFlow deployment size mismatch for {name}: expected {}, got {actual_size}",
                    expected.size
                ),
            )?;
            self.require(
                actual_sha256 == &expected.sha256,
                &format!(
                    "SnapFlow deployment SHA256 mismatch for {name}: expected {}, got {actual_sha256}",
                    expected.sha256
                ),
            )?;
        }

        let disk_config: Value =
            serde_json::from_slice(config_bytes).map_err(|source| ContractError::Json {
                path: "config.json".to_owned(),
                source,
            })?;
        let manifest_provenance = serde_json::to_value(&manifest.provenance)
            .map_err(|error| ContractError::Mismatch(error.to_string()))?;
        self.require(
            disk_config.get("snapflow_provenance") == Some(&manifest_provenance),
            "config snapflow_provenance does not match the v2 manifest",
        )?;

        Ok(VerifiedSnapflowManifest {
            public_package: false,
            sha256: hex::encode(Sha256::digest(manifest_bytes)),
            model_sha256: manifest
                .files
                .get("model.safetensors")
                .expect("required above")
                .sha256
                .clone(),
            config_sha256: manifest
                .files
                .get("config.json")
                .expect("required above")
                .sha256
                .clone(),
        })
    }

    pub fn validate_snapflow_execution_config(&self) -> Result<(), ContractError> {
        self.require(
            self.model_type == "dm05" && self.architectures == ["DM05ForConditionalGeneration"],
            "unsupported SnapFlow model architecture",
        )?;
        self.require(
            self.is_snapflow_v2()
                && self.snapflow_schema_version == Some(2)
                && self.snapflow_target_time_embedding
                && self.snapflow_target_time_init_seed.is_some()
                && self.snapflow_velocity_clip == Some(SNAPFLOW_VELOCITY_CLIP),
            "SnapFlow execution requires schema2, target-time conditioning, init seed and clip20",
        )?;
        self.validate_runtime_rope(&self.action_config.rope_parameters, "action config")?;
        self.validate_runtime_rope(
            &self.vlm_config.text_config.rope_parameters,
            "language config",
        )?;
        Ok(())
    }

    fn validate_snapflow_config(&self) -> Result<(), ContractError> {
        self.require(
            self.model_type == "dm05",
            "SnapFlow v2 model_type must be dm05",
        )?;
        self.require(
            self.architectures == ["DM05ForConditionalGeneration"],
            "SnapFlow v2 architectures must be DM05ForConditionalGeneration",
        )?;
        self.require(
            self.sampling_mode.as_deref() == Some("snapflow1"),
            "SnapFlow v2 sampling_mode must be snapflow1",
        )?;
        self.require(
            self.snapflow_schema_version == Some(SNAPFLOW_SCHEMA_VERSION),
            "SnapFlow schema version must be 2",
        )?;
        self.require(
            self.snapflow_target_time_embedding && self.snapflow_distillation,
            "SnapFlow v2 requires target-time conditioning and distillation markers",
        )?;
        self.require(
            self.snapflow_target_time_init_seed.is_some(),
            "SnapFlow target-time init seed mismatch",
        )?;
        self.require(
            self.snapflow_fm_fraction == Some(0.5)
                && self.snapflow_shortcut_weight == Some(0.1)
                && self.snapflow_time_sampler.as_deref() == Some("beta_1p5_1")
                && self.snapflow_velocity_clip == Some(SNAPFLOW_VELOCITY_CLIP),
            "SnapFlow distillation scalar contract mismatch",
        )?;
        self.require(
            self.snapflow_provenance.is_some(),
            "SnapFlow v2 config is missing provenance",
        )?;
        self.validate_runtime_rope(&self.action_config.rope_parameters, "action config")?;
        self.validate_runtime_rope(
            &self.vlm_config.text_config.rope_parameters,
            "language config",
        )?;
        Ok(())
    }

    fn validate_manifest_metadata(&self, manifest: &SnapflowManifest) -> Result<(), ContractError> {
        self.require(
            manifest.schema_name == SNAPFLOW_SCHEMA_NAME
                && manifest.schema_version == SNAPFLOW_SCHEMA_VERSION,
            "SnapFlow manifest schema mismatch",
        )?;
        self.require(
            manifest.model_type == "dm05"
                && manifest.sampling_mode == "snapflow1"
                && manifest.snapflow_target_time_embedding,
            "SnapFlow manifest runtime contract mismatch",
        )?;
        self.validate_runtime_rope(&manifest.runtime_effective_rope, "manifest")?;
        self.validate_provenance(&manifest.provenance)?;
        let config_provenance: SnapflowProvenance = serde_json::from_value(
            self.snapflow_provenance
                .clone()
                .ok_or_else(|| ContractError::Mismatch("missing provenance".into()))?,
        )
        .map_err(|error| {
            ContractError::Mismatch(format!("invalid config snapflow_provenance: {error}"))
        })?;
        self.require(
            config_provenance == manifest.provenance,
            "config provenance does not match the SnapFlow manifest",
        )?;
        Ok(())
    }

    fn validate_provenance(&self, provenance: &SnapflowProvenance) -> Result<(), ContractError> {
        self.require(
            !provenance.teacher_checkpoint_id.trim().is_empty(),
            "SnapFlow teacher checkpoint identity missing",
        )?;
        validate_sha256(&provenance.teacher_model_sha256, "teacher model")?;
        validate_sha256(&provenance.teacher_config_sha256, "teacher config")?;
        validate_sha256(
            &provenance.teacher_norm_stats_sha256,
            "teacher normalization",
        )?;
        validate_sha256(
            &provenance.teacher_data_manifest_sha256,
            "teacher_data_manifest_sha256",
        )?;
        self.require(
            !provenance.parent_checkpoint.trim().is_empty(),
            "SnapFlow parent_checkpoint must not be empty",
        )?;
        let distillation = &provenance.distillation;
        self.require(
            distillation.fm_fraction == 0.5
                && distillation.shortcut_weight == 0.1
                && Some(distillation.target_time_init_seed) == self.snapflow_target_time_init_seed
                && distillation.time_sampler == "beta_1p5_1"
                && distillation.velocity_clip == SNAPFLOW_VELOCITY_CLIP,
            "SnapFlow manifest distillation contract mismatch",
        )?;
        Ok(())
    }

    fn validate_runtime_rope(
        &self,
        rope: &BTreeMap<String, RopeConfig>,
        label: &str,
    ) -> Result<(), ContractError> {
        let full = rope.get("full_attention").ok_or_else(|| {
            ContractError::Mismatch(format!("{label} is missing full_attention RoPE"))
        })?;
        self.require(
            full.rope_type == "linear"
                && full.factor == Some(8.0)
                && (full.rope_theta - 1_000_000.0).abs() < f64::EPSILON,
            &format!("{label} full-attention RoPE is not canonical"),
        )?;
        let sliding = rope.get("sliding_attention").ok_or_else(|| {
            ContractError::Mismatch(format!("{label} is missing sliding_attention RoPE"))
        })?;
        self.require(
            sliding.rope_type == "default"
                && sliding.factor.is_none()
                && (sliding.rope_theta - 10_000.0).abs() < f64::EPSILON,
            &format!("{label} sliding-attention RoPE is not canonical"),
        )?;
        self.require(
            rope.len() == 2,
            &format!("{label} has unexpected RoPE entries"),
        )
    }

    fn validate_transformer(
        &self,
        value: &TransformerContract,
        hidden_size: usize,
        intermediate_size: usize,
        label: &str,
    ) -> Result<(), ContractError> {
        self.require(
            value.hidden_size == hidden_size,
            &format!("{label} hidden_size must be {hidden_size}"),
        )?;
        self.require(
            value.intermediate_size == intermediate_size,
            &format!("{label} intermediate_size must be {intermediate_size}"),
        )?;
        self.require(
            value.num_hidden_layers == 34,
            &format!("{label} must have 34 layers"),
        )?;
        self.require(
            value.num_attention_heads == 8,
            &format!("{label} must have 8 query heads"),
        )?;
        self.require(
            value.num_key_value_heads == 4,
            &format!("{label} must have 4 KV heads"),
        )?;
        self.require(
            value.head_dim == 256,
            &format!("{label} head_dim must be 256"),
        )?;
        let full = value.rope_parameters.get("full_attention").ok_or_else(|| {
            ContractError::Mismatch(format!("{label} is missing full_attention RoPE"))
        })?;
        self.require(
            full.rope_type == "linear",
            &format!("{label} full-attention RoPE must be linear"),
        )?;
        self.require(
            full.factor == Some(8.0),
            &format!("{label} full-attention RoPE factor must be 8.0"),
        )?;
        self.require(
            (full.rope_theta - 1_000_000.0).abs() < f64::EPSILON,
            &format!("{label} full-attention rope_theta must be 1000000"),
        )?;
        Ok(())
    }

    fn require(&self, condition: bool, message: &str) -> Result<(), ContractError> {
        if condition {
            Ok(())
        } else {
            Err(ContractError::Mismatch(message.to_owned()))
        }
    }
}

pub(crate) fn validate_plain_basename(name: &str) -> Result<(), ContractError> {
    let path = Path::new(name);
    let mut components = path.components();
    let valid = !name.is_empty()
        && !name.contains('\\')
        && matches!(components.next(), Some(Component::Normal(_)))
        && components.next().is_none();
    if valid {
        Ok(())
    } else {
        Err(ContractError::Mismatch(format!(
            "manifest file names must be plain basenames: {name:?}"
        )))
    }
}

pub(crate) fn validate_sha256(value: &str, label: &str) -> Result<(), ContractError> {
    let valid = value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte));
    if valid {
        Ok(())
    } else {
        Err(ContractError::Mismatch(format!(
            "{label} must be a lowercase SHA256"
        )))
    }
}

fn require_regular_file(path: &Path, label: &str) -> Result<(), ContractError> {
    let metadata = fs::symlink_metadata(path).map_err(|source| ContractError::Read {
        path: path.display().to_string(),
        source,
    })?;
    if metadata.file_type().is_file() && !metadata.file_type().is_symlink() {
        Ok(())
    } else {
        Err(ContractError::Mismatch(format!(
            "{label} must be a regular non-symlink file: {}",
            path.display()
        )))
    }
}

pub(crate) fn sha256_file(path: &Path) -> Result<String, ContractError> {
    let before = fs::symlink_metadata(path).map_err(|source| ContractError::Read {
        path: path.display().to_string(),
        source,
    })?;
    if !before.file_type().is_file() || before.file_type().is_symlink() {
        return Err(ContractError::Mismatch(format!(
            "checkpoint file must be regular and non-symlink: {}",
            path.display()
        )));
    }
    let mut file = File::open(path).map_err(|source| ContractError::Hash {
        path: path.display().to_string(),
        source,
    })?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0_u8; 8 * 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(|source| ContractError::Hash {
                path: path.display().to_string(),
                source,
            })?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    let after = fs::symlink_metadata(path).map_err(|source| ContractError::Read {
        path: path.display().to_string(),
        source,
    })?;
    if before.dev() != after.dev()
        || before.ino() != after.ino()
        || before.len() != after.len()
        || before.mtime() != after.mtime()
        || before.mtime_nsec() != after.mtime_nsec()
        || after.file_type().is_symlink()
    {
        return Err(ContractError::Mismatch(format!(
            "checkpoint file changed while hashing: {}",
            path.display()
        )));
    }
    Ok(hex::encode(digest.finalize()))
}

#[cfg(test)]
mod tests {
    use std::{net::SocketAddr, path::PathBuf};

    use serde_json::{Value, json};
    use tempfile::TempDir;

    use super::*;

    fn canonical_rope() -> Value {
        json!({
            "full_attention": {
                "factor": 8.0,
                "rope_theta": 1_000_000.0,
                "rope_type": "linear"
            },
            "sliding_attention": {
                "rope_theta": 10_000.0,
                "rope_type": "default"
            }
        })
    }

    fn transformer(hidden: usize, intermediate: usize) -> Value {
        json!({
            "hidden_size": hidden,
            "intermediate_size": intermediate,
            "num_hidden_layers": 34,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "rope_parameters": canonical_rope()
        })
    }

    fn provenance() -> Value {
        json!({
            "teacher_checkpoint_id": TEACHER_CHECKPOINT_ID,
            "teacher_model_sha256": TEACHER_MODEL_SHA256,
            "teacher_config_sha256": TEACHER_CONFIG_SHA256,
            "teacher_norm_stats_sha256": TEACHER_NORM_STATS_SHA256,
            "teacher_data_manifest_sha256": "a".repeat(64),
            "parent_checkpoint": TEACHER_CHECKPOINT_ID,
            "distillation": {
                "fm_fraction": 0.5,
                "shortcut_weight": 0.1,
                "target_time_init_seed": SNAPFLOW_TARGET_TIME_INIT_SEED,
                "time_sampler": "beta_1p5_1",
                "velocity_clip": SNAPFLOW_VELOCITY_CLIP
            }
        })
    }

    fn snapflow_config() -> Value {
        json!({
            "model_type": "dm05",
            "architectures": ["DM05ForConditionalGeneration"],
            "action_dim": 32,
            "chunk_size": 10,
            "action_config": transformer(1024, 4096),
            "vlm_config": {
                "mm_tokens_per_image": 256,
                "image_token_index": 262144,
                "text_config": transformer(2560, 10240),
                "vision_config": {"image_size": 448, "hidden_size": 1152}
            },
            "sampling_mode": "snapflow1",
            "snapflow_schema_version": 2,
            "snapflow_target_time_embedding": true,
            "snapflow_target_time_init_seed": SNAPFLOW_TARGET_TIME_INIT_SEED,
            "snapflow_distillation": true,
            "snapflow_fm_fraction": 0.5,
            "snapflow_shortcut_weight": 0.1,
            "snapflow_time_sampler": "beta_1p5_1",
            "snapflow_velocity_clip": SNAPFLOW_VELOCITY_CLIP,
            "snapflow_provenance": provenance()
        })
    }

    fn runtime_config(mode: SamplingMode, steps: usize) -> FastInferConfig {
        FastInferConfig {
            robot_prompt_label: String::new(),
            model_dir: PathBuf::from("model"),
            weight_pack: PathBuf::from("weights"),
            vision_engine: PathBuf::from("vision"),
            prefix_mlp_engine_dir: PathBuf::from("prefix"),
            prefix_mlp_runtime_manifest: None,
            prefix_mlp_backend: crate::PrefixMlpBackend::Fp8TensorRt,
            thor_fp8: false,
            thor_fp8_weight_pack: None,
            thor_fp8_weight_pack_sha256: None,
            runtime_build_metadata: None,
            prefix_mlp_validation_report: None,
            diffusion_noise_bf16: None,
            model_config_sha256: None,
            norm_stats_sha256: None,
            tokenizer_sha256: None,
            checkpoint_manifest_sha256: None,
            checkpoint_manifest: None,
            source_model_sha256: None,
            weight_pack_sha256: None,
            weight_pack_sidecar_sha256: None,
            vision_engine_sha256: None,
            prefix_mlp_runtime_manifest_sha256: None,
            prefix_verification: None,
            prefix_verification_sha256: None,
            diffusion_noise_sha256: None,
            bind: "127.0.0.1:7890".parse::<SocketAddr>().unwrap(),
            prefix_buckets: vec![576],
            diffusion_steps: steps,
            chunk_size: 10,
            sampling_mode: mode,
            snapflow_velocity_clip: 20.0,
            image_keys: vec!["images_1".into(), "images_2".into()],
            output_action_dim: 7,
            max_prefix_len: 1024,
            tokenizer_max_length: 576,
            add_state: false,
            inference_seed: 0,
        }
    }

    fn write_json(path: &Path, value: &Value) {
        fs::write(path, serde_json::to_vec_pretty(value).unwrap()).unwrap();
    }

    fn synthetic_checkpoint() -> (TempDir, CheckpointContract) {
        let directory = TempDir::new().unwrap();
        let config = snapflow_config();
        write_json(&directory.path().join("config.json"), &config);
        fs::write(directory.path().join("model.safetensors"), b"student").unwrap();
        fs::write(directory.path().join("norm_stats.json"), b"{}\n").unwrap();
        fs::write(directory.path().join("_SUCCESS"), b"complete\n").unwrap();

        let mut files = serde_json::Map::new();
        for name in ["config.json", "model.safetensors", "norm_stats.json"] {
            let path = directory.path().join(name);
            files.insert(
                name.into(),
                json!({
                    "sha256": sha256_file(&path).unwrap(),
                    "size": fs::metadata(path).unwrap().len()
                }),
            );
        }
        let manifest = json!({
            "schema_name": SNAPFLOW_SCHEMA_NAME,
            "schema_version": SNAPFLOW_SCHEMA_VERSION,
            "model_type": "dm05",
            "sampling_mode": "snapflow1",
            "snapflow_target_time_embedding": true,
            "runtime_effective_rope": canonical_rope(),
            "files": files,
            "provenance": provenance()
        });
        write_json(&directory.path().join(SNAPFLOW_MANIFEST), &manifest);
        let contract = CheckpointContract::load(directory.path()).unwrap();
        (directory, contract)
    }

    #[test]
    fn strict_v2_manifest_and_one_step_contract_are_accepted() {
        let (directory, contract) = synthetic_checkpoint();
        contract
            .validate_fastinfer(&runtime_config(SamplingMode::Snapflow1, 1))
            .unwrap();
        let verified = contract.verify_snapflow_manifest(directory.path()).unwrap();
        assert_eq!(verified.sha256.len(), 64);
        assert_eq!(
            verified.model_sha256,
            sha256_file(&directory.path().join("model.safetensors")).unwrap()
        );
    }

    #[test]
    fn strict_v2_manifest_rejects_tampered_weights() {
        let (directory, contract) = synthetic_checkpoint();
        fs::write(directory.path().join("model.safetensors"), b"tampered").unwrap();
        let error = contract
            .verify_snapflow_manifest(directory.path())
            .unwrap_err()
            .to_string();
        assert!(error.contains("size mismatch") || error.contains("SHA256 mismatch"));
    }

    #[test]
    fn snapflow_checkpoint_cannot_run_legacy_or_multi_step() {
        let (_directory, contract) = synthetic_checkpoint();
        assert!(
            contract
                .validate_fastinfer(&runtime_config(SamplingMode::LegacyEuler, 10))
                .is_err()
        );
        assert!(
            contract
                .validate_fastinfer(&runtime_config(SamplingMode::Snapflow1, 10))
                .is_err()
        );
    }
    #[test]
    fn robotwin_base_requires_chunk50_no_history_and_linear8_rope() {
        let mut value = snapflow_config();
        value
            .as_object_mut()
            .unwrap()
            .retain(|key, _| !key.starts_with("snapflow_") && key != "sampling_mode");
        value["chunk_size"] = json!(50);
        let mut runtime = runtime_config(SamplingMode::LegacyEuler, 10);
        runtime.chunk_size = 50;
        runtime.image_keys = vec![
            "head_camera_rgb".into(),
            "left_camera_rgb".into(),
            "right_camera_rgb".into(),
        ];
        runtime.output_action_dim = 14;
        runtime.add_state = true;
        runtime.tokenizer_max_length = 1024;
        runtime.prefix_buckets = vec![896, 1024];
        let contract: CheckpointContract = serde_json::from_value(value.clone()).unwrap();
        contract.validate_fastinfer(&runtime).unwrap();
        for (pointer, replacement) in [
            ("/chunk_size", json!(10)),
            (
                "/action_config/rope_parameters/full_attention/factor",
                json!(1.0),
            ),
        ] {
            let mut invalid = value.clone();
            *invalid.pointer_mut(pointer).unwrap() = replacement;
            let contract: CheckpointContract = serde_json::from_value(invalid).unwrap();
            assert!(contract.validate_fastinfer(&runtime).is_err());
        }
        value["history"] = json!(true);
        let contract: CheckpointContract = serde_json::from_value(value).unwrap();
        assert!(
            contract
                .validate_fastinfer(&runtime)
                .unwrap_err()
                .to_string()
                .contains("history")
        );
        runtime.prefix_buckets.insert(0, 704);
        assert!(runtime.validate_geometry().is_err());
    }
}
