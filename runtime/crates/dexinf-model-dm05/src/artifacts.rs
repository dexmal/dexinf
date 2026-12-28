use std::{
    collections::BTreeMap,
    fs::{File, OpenOptions},
    os::unix::{
        fs::{FileExt, MetadataExt, OpenOptionsExt},
        io::{AsRawFd, FromRawFd},
    },
    path::{Path, PathBuf},
};

use anyhow::{Context, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    CheckpointContract, FastInferConfig, PrefixMlpBackend, SamplingMode,
    contract::VerifiedSnapflowManifest,
};

const PREFIX_LAYERS: usize = 34;
const CHECKPOINT_MANIFEST: &str = "dm05_checkpoint_manifest.json";
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ArtifactIdentity {
    pub name: String,
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
    pub device: u64,
    pub inode: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct RuntimeAttestationPayload {
    pub sampling_mode: SamplingMode,
    pub action_projection_precision: &'static str,
    pub diffusion_steps: usize,
    pub snapflow_velocity_clip: f32,
    pub cuda_device: i32,
    pub cuda_device_name: Option<String>,
    pub cuda_device_uuid: Option<String>,
    pub nvidia_visible_devices: Option<String>,
    pub prefix_buckets: Vec<usize>,
    pub tokenizer_max_length: usize,
    pub max_prefix_len: usize,
    pub image_keys: Vec<String>,
    pub add_state: bool,
    pub output_action_dim: usize,
    pub inference_seed: u64,
    pub executable: ArtifactIdentity,
    pub tensorrt_library: Option<ArtifactIdentity>,
    pub model_config: ArtifactIdentity,
    pub norm_stats: ArtifactIdentity,
    pub tokenizer: ArtifactIdentity,
    pub checkpoint_manifest: Option<ArtifactIdentity>,
    pub source_model_sha256: Option<String>,
    pub weight_pack: ArtifactIdentity,
    pub weight_pack_sidecar: Option<ArtifactIdentity>,
    pub vision_engine: ArtifactIdentity,
    pub prefix_mlp_backend: PrefixMlpBackend,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thor_fp8_weight_pack: Option<ArtifactIdentity>,
    pub prefix_mlp_runtime_manifest: Option<ArtifactIdentity>,
    pub prefix_mlp_validation_report: Option<ArtifactIdentity>,
    pub prefix_engine_bundle_sha256: String,
    pub prefix_engines: Vec<ArtifactIdentity>,
    pub diffusion_noise: Option<ArtifactIdentity>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RuntimeAttestation {
    pub attestation_sha256: String,
    #[serde(flatten)]
    pub payload: RuntimeAttestationPayload,
}

#[derive(Serialize)]
struct StableAttestation<'a> {
    sampling_mode: SamplingMode,
    action_projection_precision: &'a str,
    diffusion_steps: usize,
    snapflow_velocity_clip: f32,
    cuda_device: i32,
    cuda_device_name: &'a Option<String>,
    cuda_device_uuid: &'a Option<String>,
    nvidia_visible_devices: &'a Option<String>,
    prefix_buckets: &'a [usize],
    tokenizer_max_length: usize,
    max_prefix_len: usize,
    image_keys: &'a [String],
    add_state: bool,
    output_action_dim: usize,
    inference_seed: u64,
    executable_sha256: &'a str,
    tensorrt_library_sha256: Option<&'a str>,
    model_config_sha256: &'a str,
    norm_stats_sha256: &'a str,
    tokenizer_sha256: &'a str,
    checkpoint_manifest_sha256: Option<&'a str>,
    source_model_sha256: Option<&'a str>,
    weight_pack_sha256: &'a str,
    weight_pack_sidecar_sha256: Option<&'a str>,
    vision_engine_sha256: &'a str,
    prefix_mlp_backend: PrefixMlpBackend,
    #[serde(skip_serializing_if = "Option::is_none")]
    thor_fp8_weight_pack_sha256: Option<&'a str>,
    prefix_mlp_runtime_manifest_sha256: Option<&'a str>,
    prefix_mlp_validation_report_sha256: Option<&'a str>,
    prefix_engine_bundle_sha256: &'a str,
    diffusion_noise_sha256: Option<&'a str>,
}

#[derive(Debug)]
struct VerifiedFile {
    file: File,
    identity: ArtifactIdentity,
}

impl VerifiedFile {
    fn open_expected(path: &Path, expected_sha256: &str, name: &str) -> anyhow::Result<Self> {
        validate_sha256(expected_sha256, name)?;
        let (file, sha256) = sealed_snapshot(path, name)?;
        ensure!(
            sha256 == expected_sha256,
            "{name} SHA256 mismatch: expected {expected_sha256}, got {sha256}"
        );
        let metadata = file.metadata()?;
        Ok(Self {
            file,
            identity: ArtifactIdentity {
                name: name.to_owned(),
                path: path.display().to_string(),
                sha256,
                bytes: metadata.len(),
                device: metadata.dev(),
                inode: metadata.ino(),
            },
        })
    }

    fn open_unpinned(path: &Path, name: &str) -> anyhow::Result<Self> {
        let (file, sha256) = sealed_snapshot(path, name)?;
        let metadata = file.metadata()?;
        Ok(Self {
            file,
            identity: ArtifactIdentity {
                name: name.to_owned(),
                path: path.display().to_string(),
                sha256,
                bytes: metadata.len(),
                device: metadata.dev(),
                inode: metadata.ino(),
            },
        })
    }

    fn read_all(&self) -> anyhow::Result<Vec<u8>> {
        let length: usize = self
            .identity
            .bytes
            .try_into()
            .context("attested file is too large to read into memory")?;
        let mut bytes = vec![0_u8; length];
        read_exact_at(&self.file, &mut bytes)?;
        let sha256 = hex::encode(Sha256::digest(&bytes));
        ensure!(
            sha256 == self.identity.sha256,
            "{} content changed between attestation and parsing",
            self.identity.name
        );
        let metadata = self.file.metadata()?;
        ensure!(
            metadata.len() == self.identity.bytes
                && metadata.dev() == self.identity.device
                && metadata.ino() == self.identity.inode,
            "{} file identity changed between attestation and parsing",
            self.identity.name
        );
        Ok(bytes)
    }

    fn proc_path(&self) -> PathBuf {
        PathBuf::from(format!("/proc/self/fd/{}", self.file.as_raw_fd()))
    }

    fn revalidate(&self) -> anyhow::Result<()> {
        let metadata = self
            .file
            .metadata()
            .with_context(|| format!("cannot fstat {} after native load", self.identity.name))?;
        ensure!(
            metadata.is_file()
                && metadata.len() == self.identity.bytes
                && metadata.dev() == self.identity.device
                && metadata.ino() == self.identity.inode,
            "{} file identity changed while native runtime loaded it",
            self.identity.name
        );
        let seals = unsafe { libc::fcntl(self.file.as_raw_fd(), libc::F_GET_SEALS) };
        ensure!(seals >= 0, "cannot read seals for {}", self.identity.name);
        let required_seals =
            libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;
        ensure!(
            seals & required_seals == required_seals,
            "{} immutable memfd seals were removed",
            self.identity.name
        );
        let sha256 = hash_file(&self.file, metadata.len())?;
        ensure!(
            sha256 == self.identity.sha256,
            "{} content changed while native runtime loaded it",
            self.identity.name
        );
        Ok(())
    }
}

#[derive(Debug, Deserialize)]
struct PrefixManifest {
    format_version: u32,
    spec: String,
    contract: PrefixContract,
    engines: BTreeMap<String, PrefixEngineRecord>,
    provenance: PrefixProvenance,
    validation: PrefixValidationBinding,
}

#[derive(Debug, Deserialize)]
struct PrefixContract {
    batch_size: usize,
    hidden_size: usize,
    min_seq_len: usize,
    opt_seq_len: usize,
    max_seq_len: usize,
    layer_indices: Vec<usize>,
}

#[derive(Debug, Deserialize)]
struct PrefixEngineRecord {
    engine: String,
    bytes: u64,
    sha256: String,
    input_range: f64,
    down_range: f64,
}

#[derive(Debug, Deserialize)]
struct PrefixProvenance {
    teacher_checkpoint_id: String,
    teacher_model_sha256: String,
    teacher_config_sha256: String,
    acceptance_manifest_sha256: String,
    builder_git_commit: String,
    builder_sha256: String,
    adapter_sha256: String,
    compat_module_sha256: String,
    frozen_language_group_sha256: String,
    frozen_language_report_sha256: String,
}

#[derive(Debug, Deserialize)]
struct PrefixValidationBinding {
    report: String,
    sha256: String,
}

#[derive(Debug, Deserialize)]
struct PrefixValidationReport {
    format_version: u32,
    status: String,
    physical_gpu: i32,
    container_visible_gpu: i32,
    nvidia_visible_devices: String,
    gpu_uuid: String,
    gpu_name: String,
    gpu_capability: Vec<u32>,
    image_digest: String,
    teacher_safetensors_sha256: String,
    parity_tolerance: PrefixParityTolerance,
    reference_contract: PrefixReferenceContract,
    layers: Vec<PrefixValidationLayer>,
}

#[derive(Debug, Deserialize)]
struct PrefixReferenceContract {
    builder_sha256: String,
}

#[derive(Debug, Deserialize)]
struct PrefixParityTolerance {
    max_abs: f64,
    mean_abs: f64,
}

#[derive(Debug, Deserialize)]
struct PrefixValidationLayer {
    layer: usize,
    engine: String,
    sha256: String,
    executed_shapes: Vec<Vec<i64>>,
    nonzero_repeat: String,
    pytorch_fp8_qdq_parity: Vec<PrefixParityRecord>,
}

#[derive(Debug, Deserialize)]
struct PrefixParityRecord {
    shape: Vec<i64>,
    max_abs: f64,
    mean_abs: f64,
}

#[derive(Debug)]
struct PrefixValidationDevice {
    gpu_uuid: String,
    gpu_name: String,
}

#[derive(Debug, Deserialize)]
struct CheckpointManifestIndex {
    files: BTreeMap<String, CheckpointFileRecord>,
}

#[derive(Debug, Deserialize)]
struct CheckpointFileRecord {
    #[serde(alias = "size_bytes")]
    size: u64,
    sha256: String,
}

/// Content-verified, sealed memfd snapshots retained for the lifetime of the
/// service. Native code receives `/proc/self/fd/N` names, so neither path swaps
/// nor in-place source writes can alter deserialization or the weight mmap.
#[derive(Debug)]
pub struct RuntimeArtifacts {
    thor_fp8_weight_pack: Option<VerifiedFile>,
    weight_pack: VerifiedFile,
    vision_engine: VerifiedFile,
    prefix_engines: Vec<VerifiedFile>,
    model_config_bytes: Vec<u8>,
    norm_stats_bytes: Vec<u8>,
    tokenizer_bytes: Vec<u8>,
    diffusion_noise_bytes: Option<Vec<u8>>,
    contract: CheckpointContract,
    verified_checkpoint: Option<VerifiedSnapflowManifest>,
    public_student_fp32: bool,
    prefix_validation_device: PrefixValidationDevice,
    prefix_build_metadata: Option<serde_json::Value>,
    attestation: RuntimeAttestation,
}

fn native_sampling_for_verified_package(mode: SamplingMode, public: bool) -> anyhow::Result<u32> {
    if public {
        ensure!(
            mode == SamplingMode::Snapflow1,
            "a verified public student requires one-step sampling"
        );
        Ok(2) // DM05_SAMPLING_PUBLIC_SNAPFLOW1_FP32, ABI 10 only.
    } else {
        Ok(mode.native_value())
    }
}

impl RuntimeArtifacts {
    pub fn open(config: &FastInferConfig) -> anyhow::Result<Self> {
        config.validate_paths()?;
        let model_config = VerifiedFile::open_expected(
            &config.model_dir.join("config.json"),
            required_hash(&config.model_config_sha256, "model_config_sha256")?,
            "model_config",
        )?;
        let norm_stats = VerifiedFile::open_expected(
            &config.model_dir.join("norm_stats.json"),
            required_hash(&config.norm_stats_sha256, "norm_stats_sha256")?,
            "norm_stats",
        )?;
        let tokenizer = VerifiedFile::open_expected(
            &config.model_dir.join("tokenizer.json"),
            required_hash(&config.tokenizer_sha256, "tokenizer_sha256")?,
            "tokenizer",
        )?;
        let model_config_bytes = model_config.read_all()?;
        let norm_stats_bytes = norm_stats.read_all()?;
        let tokenizer_bytes = tokenizer.read_all()?;
        let contract = CheckpointContract::from_bytes(&model_config_bytes, "attested config.json")?;
        contract.validate_fastinfer(config)?;

        let weight_pack = VerifiedFile::open_expected(
            &config.weight_pack,
            required_hash(&config.weight_pack_sha256, "weight_pack_sha256")?,
            "weight_pack",
        )?;
        let vision_engine = VerifiedFile::open_expected(
            &config.vision_engine,
            required_hash(&config.vision_engine_sha256, "vision_engine_sha256")?,
            "vision_engine",
        )?;
        let thor_fp8_weight_pack = config
            .thor_fp8_weight_pack
            .as_ref()
            .map(|path| {
                VerifiedFile::open_expected(
                    path,
                    required_hash(
                        &config.thor_fp8_weight_pack_sha256,
                        "thor_fp8_weight_pack_sha256",
                    )?,
                    "thor_fp8_weight_pack",
                )
            })
            .transpose()?;
        let (
            prefix_manifest,
            prefix_engines,
            prefix_validation_report,
            prefix_validation_device,
            prefix_build_metadata,
        ) = if config.prefix_mlp_backend == PrefixMlpBackend::Fp8TensorRt {
            let prefix_manifest_path = config
                .prefix_mlp_runtime_manifest
                .as_deref()
                .context("prefix_mlp_runtime_manifest is required for serve/validate")?;
            ensure!(
                prefix_manifest_path.parent() == Some(config.prefix_mlp_engine_dir.as_path()),
                "prefix_mlp_runtime_manifest must be inside prefix_mlp_engine_dir"
            );
            let prefix_manifest = VerifiedFile::open_expected(
                prefix_manifest_path,
                required_hash(
                    &config.prefix_mlp_runtime_manifest_sha256,
                    "prefix_mlp_runtime_manifest_sha256",
                )?,
                "prefix_mlp_runtime_manifest",
            )?;
            let prefix_manifest_bytes = prefix_manifest.read_all()?;
            let prefix_version: serde_json::Value = serde_json::from_slice(&prefix_manifest_bytes)?;
            let (prefix_engines, prefix_validation_report, prefix_validation_device) =
                if prefix_version["format_version"] == 2 {
                    let (engines, device) =
                        open_prefix_v2(config, &prefix_manifest_bytes, &vision_engine.identity)?;
                    (engines, None, device)
                } else {
                    let (prefix_engines, validation_binding, prefix_provenance) =
                        open_prefix_engines(
                            &config.prefix_mlp_engine_dir,
                            &prefix_manifest.read_all()?,
                        )?;
                    validate_sha256(
                        &validation_binding.sha256,
                        "Prefix MLP validation report SHA256",
                    )?;
                    let validation_report_path = config
                        .prefix_mlp_validation_report
                        .as_deref()
                        .context("prefix_mlp_validation_report is required for serve/validate")?;
                    ensure!(
                        validation_report_path
                            .file_name()
                            .and_then(|name| name.to_str())
                            == Some(validation_binding.report.as_str()),
                        "prefix_mlp_validation_report filename differs from runtime manifest binding"
                    );
                    let prefix_validation_report = VerifiedFile::open_expected(
                        validation_report_path,
                        &validation_binding.sha256,
                        "prefix_mlp_validation_report",
                    )?;
                    let prefix_validation_device = validate_prefix_report(
                        &prefix_validation_report.read_all()?,
                        &prefix_engines,
                        &prefix_provenance,
                    )?;

                    (
                        prefix_engines,
                        Some(prefix_validation_report),
                        prefix_validation_device,
                    )
                };

            let metadata = (prefix_version["format_version"] == 2)
                .then(|| prefix_version["build_metadata"].clone());
            (
                Some(prefix_manifest),
                prefix_engines,
                prefix_validation_report,
                prefix_validation_device,
                metadata,
            )
        } else {
            let metadata = config.runtime_build_metadata.as_ref().context("BF16 execution requires source-bound vision build metadata from an ExecutionBundle")?;
            let device = PrefixValidationDevice {
                gpu_name: metadata["gpu_name"]
                    .as_str()
                    .context("missing vision target device")?
                    .to_owned(),
                gpu_uuid: "recorded at native load".into(),
            };
            (None, Vec::new(), None, device, Some(metadata.clone()))
        };

        let diffusion_noise = match (&config.diffusion_noise_bf16, &config.diffusion_noise_sha256) {
            (Some(path), Some(sha256)) => Some(VerifiedFile::open_expected(
                path,
                sha256,
                "diffusion_noise",
            )?),
            (None, None) => None,
            _ => anyhow::bail!(
                "diffusion_noise_bf16 and diffusion_noise_sha256 must be configured together"
            ),
        };
        let diffusion_noise_bytes = diffusion_noise
            .as_ref()
            .map(VerifiedFile::read_all)
            .transpose()?;

        let mut public_student_fp32 = false;
        let (checkpoint_manifest, verified_checkpoint, weight_pack_sidecar) =
            if contract.is_snapflow_v2() {
                let checkpoint_manifest = VerifiedFile::open_expected(
                    config
                        .checkpoint_manifest
                        .as_deref()
                        .unwrap_or(&config.model_dir.join(CHECKPOINT_MANIFEST)),
                    required_hash(
                        &config.checkpoint_manifest_sha256,
                        "checkpoint_manifest_sha256",
                    )?,
                    "checkpoint_manifest",
                )?;
                let manifest_bytes = checkpoint_manifest.read_all()?;
                let manifest_value = crate::model_package::parse_json(&manifest_bytes)?;
                let public_package = manifest_value["kind"] == "model_package";
                if !public_package {
                    let success = VerifiedFile::open_unpinned(
                        &config.model_dir.join("_SUCCESS"),
                        "checkpoint_success_marker",
                    )?;
                    ensure!(
                        success.identity.bytes > 0,
                        "SnapFlow _SUCCESS marker is empty"
                    );
                }
                let manifest_index: CheckpointManifestIndex =
                    serde_json::from_slice(&manifest_bytes)
                        .context("invalid attested checkpoint manifest index")?;
                let source_model_sha256 =
                    required_hash(&config.source_model_sha256, "source_model_sha256")?;
                let mut verified_files = BTreeMap::new();
                for (name, record) in manifest_index.files {
                    validate_plain_basename(&name)?;
                    validate_sha256(&record.sha256, &format!("checkpoint file {name}"))?;
                    if name == "model.safetensors" {
                        ensure!(
                            record.sha256 == source_model_sha256,
                            "source_model_sha256 disagrees with checkpoint manifest"
                        );
                        verified_files.insert(name, (record.size, source_model_sha256.to_owned()));
                        continue;
                    }
                    let identity = match name.as_str() {
                        "config.json" => model_config.identity.clone(),
                        "norm_stats.json" => norm_stats.identity.clone(),
                        "tokenizer.json" => tokenizer.identity.clone(),
                        _ => {
                            VerifiedFile::open_expected(
                                &config.model_dir.join(&name),
                                &record.sha256,
                                &format!("checkpoint_file_{name}"),
                            )?
                            .identity
                        }
                    };
                    verified_files.insert(name, (identity.bytes, identity.sha256));
                }
                let verified = if public_package {
                    crate::model_package::verify_deployment(
                        &manifest_bytes,
                        &model_config_bytes,
                        &verified_files,
                    )?
                } else {
                    contract.verify_snapflow_deployment_manifest(
                        &manifest_bytes,
                        &model_config_bytes,
                        &verified_files,
                    )?
                };
                ensure!(
                    verified.sha256 == checkpoint_manifest.identity.sha256,
                    "checkpoint manifest identity changed during verification"
                );
                ensure!(
                    verified.model_sha256 == source_model_sha256,
                    "source model identity changed during verification"
                );
                let sidecar_path = config.weight_pack.with_extension("json");
                let sidecar = VerifiedFile::open_expected(
                    &sidecar_path,
                    required_hash(
                        &config.weight_pack_sidecar_sha256,
                        "weight_pack_sidecar_sha256",
                    )?,
                    "weight_pack_sidecar",
                )?;
                let sidecar_bytes = sidecar.read_all()?;
                let sidecar_record: serde_json::Value = serde_json::from_slice(&sidecar_bytes)?;
                ensure!(
                    sidecar_record["prefix_mlp_backend"].as_str()
                        == if config.prefix_mlp_backend == PrefixMlpBackend::Bf16 {
                            Some("bf16")
                        } else {
                            None
                        },
                    "SnapFlow pack and configured Prefix MLP backend differ"
                );
                crate::weights::verify_sealed_pack_sidecar(
                    &weight_pack.file,
                    &sidecar_bytes,
                    &verified,
                    config.prefix_mlp_backend == PrefixMlpBackend::Bf16,
                )?;
                // This marker is set only after actual package, packed schema,
                // raw-weight identity and sidecar verification all succeed.
                public_student_fp32 = public_package;
                (Some(checkpoint_manifest), Some(verified), Some(sidecar))
            } else {
                ensure!(
                    config.checkpoint_manifest_sha256.is_none(),
                    "base deployment cannot advertise a SnapFlow checkpoint manifest"
                );
                if let Some(source_hash) = &config.source_model_sha256 {
                    validate_sha256(source_hash, "source_model_sha256")?;
                    let sidecar = VerifiedFile::open_expected(
                        &config.weight_pack.with_extension("json"),
                        required_hash(
                            &config.weight_pack_sidecar_sha256,
                            "weight_pack_sidecar_sha256",
                        )?,
                        "weight_pack_sidecar",
                    )?;
                    crate::weights::verify_sealed_base_pack_sidecar(
                        &weight_pack.file,
                        &sidecar.read_all()?,
                        source_hash,
                        &model_config.identity.sha256,
                        config.prefix_mlp_backend == PrefixMlpBackend::Bf16,
                    )?;
                    (None, None, Some(sidecar))
                } else {
                    ensure!(
                        config.weight_pack_sidecar_sha256.is_none(),
                        "source identity is required with a base pack sidecar"
                    );
                    ensure!(
                        config.prefix_mlp_backend == PrefixMlpBackend::Fp8TensorRt,
                        "BF16 packed weights require a source-bound sidecar"
                    );
                    crate::weights::verify_sealed_runtime_schema(&weight_pack.file, false)?;
                    (None, None, None)
                }
            };

        let executable = executable_identity()?;
        let prefix_engine_bundle_sha256 = prefix_bundle_sha256(&prefix_engines);
        let payload = RuntimeAttestationPayload {
            sampling_mode: config.sampling_mode,
            action_projection_precision: if public_student_fp32 {
                "public_linear_fp32_and_sample_fp32"
            } else {
                "bf16"
            },
            diffusion_steps: config.diffusion_steps,
            snapflow_velocity_clip: config.snapflow_velocity_clip,
            cuda_device: 0,
            cuda_device_name: None,
            cuda_device_uuid: None,
            nvidia_visible_devices: std::env::var("NVIDIA_VISIBLE_DEVICES").ok(),
            prefix_buckets: config.prefix_buckets.clone(),
            tokenizer_max_length: config.tokenizer_max_length,
            max_prefix_len: config.max_prefix_len,
            image_keys: config.image_keys.clone(),
            add_state: config.add_state,
            output_action_dim: config.output_action_dim,
            inference_seed: config.inference_seed,
            executable,
            tensorrt_library: None,
            model_config: model_config.identity.clone(),
            norm_stats: norm_stats.identity.clone(),
            tokenizer: tokenizer.identity.clone(),
            checkpoint_manifest: checkpoint_manifest
                .as_ref()
                .map(|file| file.identity.clone()),
            source_model_sha256: config.source_model_sha256.clone(),
            weight_pack: weight_pack.identity.clone(),
            weight_pack_sidecar: weight_pack_sidecar
                .as_ref()
                .map(|file| file.identity.clone()),
            vision_engine: vision_engine.identity.clone(),
            prefix_mlp_backend: config.prefix_mlp_backend,
            thor_fp8_weight_pack: thor_fp8_weight_pack
                .as_ref()
                .map(|file| file.identity.clone()),
            prefix_mlp_runtime_manifest: prefix_manifest.as_ref().map(|file| file.identity.clone()),
            prefix_mlp_validation_report: prefix_validation_report
                .as_ref()
                .map(|file| file.identity.clone()),
            prefix_engine_bundle_sha256,
            prefix_engines: prefix_engines
                .iter()
                .map(|file| file.identity.clone())
                .collect(),
            diffusion_noise: diffusion_noise.as_ref().map(|file| file.identity.clone()),
        };
        let attestation_sha256 = stable_attestation_sha256(&payload)?;
        let attestation = RuntimeAttestation {
            attestation_sha256,
            payload,
        };

        Ok(Self {
            thor_fp8_weight_pack,
            weight_pack,
            vision_engine,
            prefix_engines,
            model_config_bytes,
            norm_stats_bytes,
            tokenizer_bytes,
            diffusion_noise_bytes,
            contract,
            verified_checkpoint,
            public_student_fp32,
            prefix_validation_device,
            prefix_build_metadata,
            attestation,
        })
    }

    pub fn native_sampling_value(&self, mode: SamplingMode) -> anyhow::Result<u32> {
        ensure!(
            mode == self.attestation.payload.sampling_mode,
            "sampling changed after artifact verification"
        );
        native_sampling_for_verified_package(mode, self.public_student_fp32)
    }

    pub fn verify_native_versions(&self, tensorrt: &str, cuda: &str) -> anyhow::Result<()> {
        if let Some(recorded) = &self.prefix_build_metadata {
            ensure!(
                recorded["tensorrt"] == tensorrt && recorded["cuda"] == cuda,
                "native TensorRT/CUDA versions differ from engine build: actual {tensorrt}/{cuda}"
            );
        }
        Ok(())
    }

    pub fn bind_native_runtime(&mut self, name: String, uuid: String) -> anyhow::Result<()> {
        ensure!(!name.trim().is_empty(), "CUDA device name is empty");
        ensure!(
            uuid.starts_with("GPU-") && uuid.len() == 40,
            "CUDA device UUID has an invalid format: {uuid}"
        );
        ensure!(
            name == self.prefix_validation_device.gpu_name,
            "native CUDA device differs from Prefix validation device: got {name} {uuid}, expected {} {}",
            self.prefix_validation_device.gpu_name,
            self.prefix_validation_device.gpu_uuid
        );
        self.attestation.payload.cuda_device_name = Some(name);
        self.attestation.payload.cuda_device_uuid = Some(uuid);
        self.attestation.payload.tensorrt_library =
            Some(mapped_library_identity("libnvinfer.so.10")?);
        self.attestation.attestation_sha256 = stable_attestation_sha256(&self.attestation.payload)?;
        Ok(())
    }

    pub fn model_config_bytes(&self) -> &[u8] {
        &self.model_config_bytes
    }

    pub fn norm_stats_bytes(&self) -> &[u8] {
        &self.norm_stats_bytes
    }

    pub fn tokenizer_bytes(&self) -> &[u8] {
        &self.tokenizer_bytes
    }

    pub fn diffusion_noise_bytes(&self) -> Option<&[u8]> {
        self.diffusion_noise_bytes.as_deref()
    }

    pub fn contract(&self) -> &CheckpointContract {
        &self.contract
    }

    pub fn verified_checkpoint(&self) -> Option<&VerifiedSnapflowManifest> {
        self.verified_checkpoint.as_ref()
    }

    pub fn weight_pack_proc_path(&self) -> PathBuf {
        self.weight_pack.proc_path()
    }
    pub fn thor_fp8_weight_pack_proc_path(&self) -> Option<PathBuf> {
        self.thor_fp8_weight_pack
            .as_ref()
            .map(VerifiedFile::proc_path)
    }

    pub fn vision_engine_proc_path(&self) -> PathBuf {
        self.vision_engine.proc_path()
    }

    pub fn prefix_engine_proc_paths(&self) -> Vec<PathBuf> {
        self.prefix_engines
            .iter()
            .map(VerifiedFile::proc_path)
            .collect()
    }

    pub fn attestation(&self) -> &RuntimeAttestation {
        &self.attestation
    }

    /// Called immediately after TensorRT deserialization and the weight mmap.
    /// This binds validation to the exact retained FDs before readiness.
    pub fn revalidate_after_native_load(&self) -> anyhow::Result<()> {
        self.weight_pack.revalidate()?;
        if let Some(pack) = &self.thor_fp8_weight_pack {
            pack.revalidate()?;
        }
        self.vision_engine.revalidate()?;
        for engine in &self.prefix_engines {
            engine.revalidate()?;
        }
        Ok(())
    }
}

fn stable_attestation_sha256(payload: &RuntimeAttestationPayload) -> anyhow::Result<String> {
    let stable_attestation = StableAttestation {
        sampling_mode: payload.sampling_mode,
        action_projection_precision: payload.action_projection_precision,
        diffusion_steps: payload.diffusion_steps,
        snapflow_velocity_clip: payload.snapflow_velocity_clip,
        cuda_device: payload.cuda_device,
        cuda_device_name: &payload.cuda_device_name,
        cuda_device_uuid: &payload.cuda_device_uuid,
        nvidia_visible_devices: &payload.nvidia_visible_devices,
        prefix_buckets: &payload.prefix_buckets,
        tokenizer_max_length: payload.tokenizer_max_length,
        max_prefix_len: payload.max_prefix_len,
        image_keys: &payload.image_keys,
        add_state: payload.add_state,
        output_action_dim: payload.output_action_dim,
        inference_seed: payload.inference_seed,
        executable_sha256: &payload.executable.sha256,
        tensorrt_library_sha256: payload
            .tensorrt_library
            .as_ref()
            .map(|value| value.sha256.as_str()),
        model_config_sha256: &payload.model_config.sha256,
        norm_stats_sha256: &payload.norm_stats.sha256,
        tokenizer_sha256: &payload.tokenizer.sha256,
        checkpoint_manifest_sha256: payload
            .checkpoint_manifest
            .as_ref()
            .map(|value| value.sha256.as_str()),
        source_model_sha256: payload.source_model_sha256.as_deref(),
        weight_pack_sha256: &payload.weight_pack.sha256,
        weight_pack_sidecar_sha256: payload
            .weight_pack_sidecar
            .as_ref()
            .map(|value| value.sha256.as_str()),
        vision_engine_sha256: &payload.vision_engine.sha256,
        prefix_mlp_backend: payload.prefix_mlp_backend,
        thor_fp8_weight_pack_sha256: payload
            .thor_fp8_weight_pack
            .as_ref()
            .map(|file| file.sha256.as_str()),
        prefix_mlp_runtime_manifest_sha256: payload
            .prefix_mlp_runtime_manifest
            .as_ref()
            .map(|file| file.sha256.as_str()),
        prefix_mlp_validation_report_sha256: payload
            .prefix_mlp_validation_report
            .as_ref()
            .map(|file| file.sha256.as_str()),
        prefix_engine_bundle_sha256: &payload.prefix_engine_bundle_sha256,
        diffusion_noise_sha256: payload
            .diffusion_noise
            .as_ref()
            .map(|value| value.sha256.as_str()),
    };
    Ok(hex::encode(Sha256::digest(
        serde_json::to_vec(&stable_attestation)
            .context("cannot serialize stable runtime attestation")?,
    )))
}

/// OpenDM v2 bundles remain byte-identical to the offline builder output. The
/// separately indexed verification record comes from loading the actual model;
/// copying identity fields from the engine manifest is not a verification step.
fn open_prefix_v2(
    config: &FastInferConfig,
    bytes: &[u8],
    vision: &ArtifactIdentity,
) -> anyhow::Result<(Vec<VerifiedFile>, PrefixValidationDevice)> {
    use serde_json::{Value, json};
    let manifest: Value = serde_json::from_slice(bytes)?;
    ensure!(
        manifest["format_version"] == 2 && manifest["spec"] == "fp8_e4m3_per_tensor_max",
        "unsupported OpenDM Prefix MLP manifest"
    );
    let profile: PrefixContract = serde_json::from_value(manifest["contract"].clone())?;
    ensure!(
        profile.batch_size == 1
            && profile.hidden_size == 2560
            && profile.min_seq_len <= profile.opt_seq_len
            && profile.opt_seq_len <= profile.max_seq_len
            && profile.layer_indices == (0..PREFIX_LAYERS).collect::<Vec<_>>()
            && config
                .prefix_buckets
                .iter()
                .all(|&n| n >= profile.min_seq_len && n <= profile.max_seq_len),
        "OpenDM Prefix MLP profiles do not cover the configured native buckets"
    );
    let model = &manifest["model_contract"];
    ensure!(
        model["model_type"] == "gemma3_text"
            && model["activation"] == "gelu_pytorch_tanh"
            && model["bias"] == false
            && model["hidden_size"] == 2560
            && model["intermediate_size"] == 10240
            && model["layer_count"] == 34,
        "OpenDM Prefix MLP model geometry/activation differs from the native implementation"
    );
    ensure!(
        model["weights"]
            .as_object()
            .is_some_and(|v| v.len() == PREFIX_LAYERS),
        "OpenDM Prefix MLP must bind all layer weights"
    );
    for layer in 0..PREFIX_LAYERS {
        let weights = &model["weights"][layer.to_string()];
        ensure!(
            weights.as_object().is_some_and(|v| v.len() == 3),
            "incomplete Prefix weights at layer {layer}"
        );
        for (name, shape) in [
            ("gate_proj", json!([10240, 2560])),
            ("up_proj", json!([10240, 2560])),
            ("down_proj", json!([2560, 10240])),
        ] {
            let record = &weights[name];
            ensure!(
                record["shape"] == shape && record["dtype"] == "torch.bfloat16",
                "invalid Prefix weight {layer}/{name}"
            );
            validate_sha256(
                record["sha256"]
                    .as_str()
                    .context("missing Prefix weight hash")?,
                name,
            )?;
        }
    }
    let verification = VerifiedFile::open_expected(
        config
            .prefix_verification
            .as_deref()
            .context("OpenDM v2 requires an offline loaded-model verification record")?,
        required_hash(
            &config.prefix_verification_sha256,
            "prefix_verification_sha256",
        )?,
        "prefix_verification",
    )?;
    let proof: Value = serde_json::from_slice(&verification.read_all()?)?;
    ensure!(
        proof["verification"] == "loaded_model_target_and_file_hashes"
            && proof["source_model_sha256"].as_str()
                == Some(required_hash(
                    &config.source_model_sha256,
                    "source_model_sha256"
                )?)
            && proof["vision_engine_sha256"] == vision.sha256
            && proof["manifest_sha256"] == hex::encode(Sha256::digest(bytes))
            && proof["model_contract"] == *model
            && proof["prefix_source_sha256"] == manifest["prefix_source_sha256"],
        "OpenDM Prefix verification is not bound to the source model, vision, and exact engine manifest"
    );
    validate_sha256(
        manifest["prefix_source_sha256"]
            .as_str()
            .context("missing Prefix source hash")?,
        "prefix_source_sha256",
    )?;
    let metadata = &manifest["build_metadata"];
    for field in [
        "tensorrt",
        "cuda",
        "gpu_name",
        "compute_capability",
        "gpu_multiprocessors",
    ] {
        ensure!(
            proof["build_metadata"][field] == metadata[field],
            "offline verification and engine target metadata differ at {field}"
        );
    }
    let target = dexinf_core::target::lookup("nvidia/rtx4090d")?;
    ensure!(
        metadata["compute_capability"] == json!(target.compute_capability)
            && metadata["gpu_name"].as_str() == target.gpu_name.as_deref()
            && metadata["gpu_multiprocessors"].as_u64()
                == target.gpu_multiprocessors.map(u64::from),
        "OpenDM Prefix build target differs from the supported RTX4090D target"
    );
    for key in ["tensorrt", "cuda"] {
        ensure!(
            metadata[key].as_str().is_some_and(|v| !v.is_empty()),
            "missing build metadata {key}"
        );
    }
    let calibration_record = &manifest["calibration"];
    let filename = calibration_record["file"]
        .as_str()
        .context("missing calibration filename")?;
    validate_plain_basename(filename)?;
    let calibration = VerifiedFile::open_expected(
        &config.prefix_mlp_engine_dir.join(filename),
        calibration_record["sha256"]
            .as_str()
            .context("missing calibration SHA256")?,
        "prefix_calibration",
    )?;
    ensure!(
        Some(calibration.identity.bytes) == calibration_record["bytes"].as_u64(),
        "calibration size mismatch"
    );
    let calibration: Value = serde_json::from_slice(&calibration.read_all()?)?;
    ensure!(
        calibration["format_version"] == 2
            && calibration["spec"] == manifest["spec"]
            && calibration["model_contract"] == *model
            && calibration["prefix_source_sha256"] == manifest["prefix_source_sha256"]
            && calibration["vision_engine"]["sha256"] == vision.sha256
            && calibration["vision_engine"]["bytes"].as_u64() == Some(vision.bytes)
            && calibration["batch_size"] == 1
            && calibration["num_images"].as_u64() == Some(config.image_keys.len() as u64)
            && calibration["effective_config"]["chunk_size"].as_u64()
                == Some(config.chunk_size as u64)
            && calibration["effective_config"]["action_dim"] == 32
            && calibration["effective_config"]["diffusion_steps"].as_u64()
                == Some(config.diffusion_steps as u64)
            && calibration["effective_config"]["history"] == false,
        "calibration source, vision, or execution semantics differ; cross-student reuse requires fresh verification"
    );
    let records: BTreeMap<String, PrefixEngineRecord> =
        serde_json::from_value(manifest["engines"].clone())?;
    ensure!(
        records.len() == PREFIX_LAYERS,
        "OpenDM Prefix MLP must contain exactly 34 engines"
    );
    let mut engines = Vec::with_capacity(PREFIX_LAYERS);
    let mut names = std::collections::BTreeSet::new();
    for layer in 0..PREFIX_LAYERS {
        let record = records
            .get(&layer.to_string())
            .context("missing Prefix engine layer")?;
        validate_plain_basename(&record.engine)?;
        ensure!(
            names.insert(record.engine.clone())
                && record.bytes > 0
                && record.input_range.is_finite()
                && record.input_range > 0.0
                && record.down_range.is_finite()
                && record.down_range > 0.0,
            "invalid Prefix engine record at layer {layer}"
        );
        let engine = VerifiedFile::open_expected(
            &config.prefix_mlp_engine_dir.join(&record.engine),
            &record.sha256,
            &format!("prefix_engine_layer_{layer}"),
        )?;
        ensure!(
            engine.identity.bytes == record.bytes,
            "Prefix engine byte size mismatch at layer {layer}"
        );
        engines.push(engine);
    }
    Ok((
        engines,
        PrefixValidationDevice {
            gpu_name: metadata["gpu_name"].as_str().unwrap().into(),
            gpu_uuid: "recorded at native load".into(),
        },
    ))
}

fn open_prefix_engines(
    directory: &Path,
    bytes: &[u8],
) -> anyhow::Result<(Vec<VerifiedFile>, PrefixValidationBinding, PrefixProvenance)> {
    let manifest: PrefixManifest =
        serde_json::from_slice(bytes).context("invalid Prefix MLP runtime manifest")?;
    ensure!(
        manifest.format_version == 1,
        "unsupported Prefix manifest version"
    );
    ensure!(
        manifest.spec == "fp8_max",
        "unsupported Prefix MLP quantization spec"
    );
    ensure!(
        manifest.contract.batch_size == 1
            && manifest.contract.hidden_size == 2560
            && manifest.contract.min_seq_len == 576
            && manifest.contract.opt_seq_len == 768
            && manifest.contract.max_seq_len == 1024,
        "Prefix MLP runtime manifest has an incompatible TensorRT profile"
    );
    ensure!(
        manifest.contract.layer_indices == (0..PREFIX_LAYERS).collect::<Vec<_>>(),
        "Prefix MLP runtime manifest must list layers 0..33 exactly"
    );
    ensure!(
        !manifest.provenance.teacher_checkpoint_id.is_empty(),
        "Prefix source checkpoint is missing"
    );
    for (name, value) in [
        ("teacher_model", &manifest.provenance.teacher_model_sha256),
        ("teacher_config", &manifest.provenance.teacher_config_sha256),
        (
            "acceptance",
            &manifest.provenance.acceptance_manifest_sha256,
        ),
        ("builder", &manifest.provenance.builder_sha256),
        ("adapter", &manifest.provenance.adapter_sha256),
        ("compat_module", &manifest.provenance.compat_module_sha256),
        (
            "frozen_language",
            &manifest.provenance.frozen_language_group_sha256,
        ),
        (
            "frozen_language_report",
            &manifest.provenance.frozen_language_report_sha256,
        ),
    ] {
        validate_sha256(value, name)?;
    }
    ensure!(
        !manifest.provenance.builder_git_commit.is_empty(),
        "Prefix builder revision is missing"
    );
    ensure!(
        manifest.engines.len() == PREFIX_LAYERS,
        "Prefix MLP runtime manifest must contain exactly 34 engines"
    );
    let mut engines = Vec::with_capacity(PREFIX_LAYERS);
    for layer in 0..PREFIX_LAYERS {
        let record = manifest
            .engines
            .get(&layer.to_string())
            .with_context(|| format!("Prefix MLP runtime manifest is missing layer {layer}"))?;
        let expected_name = format!("prefix_mlp_core_layer{layer}_fp16.engine");
        ensure!(
            record.engine == expected_name,
            "Prefix engine filename mismatch at layer {layer}"
        );
        ensure!(
            record.input_range.is_finite()
                && record.input_range > 0.0
                && record.down_range.is_finite()
                && record.down_range > 0.0,
            "Prefix calibration range is invalid at layer {layer}"
        );
        let engine = VerifiedFile::open_expected(
            &directory.join(&record.engine),
            &record.sha256,
            &format!("prefix_engine_layer_{layer}"),
        )?;
        ensure!(
            engine.identity.bytes == record.bytes,
            "Prefix engine byte size mismatch at layer {layer}"
        );
        engines.push(engine);
    }
    Ok((engines, manifest.validation, manifest.provenance))
}

fn validate_prefix_report(
    bytes: &[u8],
    engines: &[VerifiedFile],
    provenance: &PrefixProvenance,
) -> anyhow::Result<PrefixValidationDevice> {
    let report: PrefixValidationReport =
        serde_json::from_slice(bytes).context("invalid Prefix MLP validation report")?;
    ensure!(
        report.format_version == 1 && report.status == "passed",
        "Prefix MLP validation did not pass"
    );
    ensure!(
        report.physical_gpu >= 0
            && report.container_visible_gpu == 0
            && report.nvidia_visible_devices == report.physical_gpu.to_string()
            && report.gpu_uuid.starts_with("GPU-")
            && report.gpu_uuid.len() == 40
            && !report.gpu_name.trim().is_empty()
            && report.gpu_capability == [8, 9]
            && report.image_digest.starts_with("sha256:"),
        "Prefix validation GPU/image provenance is invalid"
    );
    ensure!(
        report.teacher_safetensors_sha256 == provenance.teacher_model_sha256,
        "Prefix validation used the wrong teacher safetensors"
    );
    ensure!(
        report.reference_contract.builder_sha256 == provenance.builder_sha256,
        "Prefix validation reference is not bound to the pinned MR34 builder"
    );
    ensure!(
        report.parity_tolerance.max_abs.is_finite()
            && report.parity_tolerance.max_abs <= 1.0
            && report.parity_tolerance.mean_abs.is_finite()
            && report.parity_tolerance.mean_abs <= 0.05,
        "Prefix validation tolerances are looser than the runtime contract"
    );
    ensure!(
        report.layers.len() == PREFIX_LAYERS,
        "Prefix validation report must cover exactly 34 layers"
    );
    let execution_shapes = [576_i64, 704, 768, 896, 1024]
        .into_iter()
        .map(|length| vec![1, length, 2560])
        .collect::<Vec<_>>();
    for (layer, (record, engine)) in report.layers.iter().zip(engines).enumerate() {
        ensure!(
            record.layer == layer,
            "Prefix validation layer ordering mismatch"
        );
        ensure!(
            record.engine == format!("prefix_mlp_core_layer{layer}_fp16.engine")
                && record.sha256 == engine.identity.sha256,
            "Prefix validation engine identity mismatch at layer {layer}"
        );
        ensure!(
            record.executed_shapes == execution_shapes,
            "Prefix validation did not execute all five runtime shapes at layer {layer}"
        );
        ensure!(
            record.nonzero_repeat == "bitwise_exact",
            "Prefix validation is not repeat-exact at layer {layer}"
        );
        ensure!(
            record.pytorch_fp8_qdq_parity.len() == execution_shapes.len(),
            "Prefix validation parity record count mismatch at layer {layer}"
        );
        for (parity, expected_shape) in record.pytorch_fp8_qdq_parity.iter().zip(&execution_shapes)
        {
            ensure!(
                &parity.shape == expected_shape
                    && parity.max_abs.is_finite()
                    && parity.max_abs <= report.parity_tolerance.max_abs
                    && parity.mean_abs.is_finite()
                    && parity.mean_abs <= report.parity_tolerance.mean_abs,
                "Prefix PyTorch/TRT parity record failed at layer {layer} shape {expected_shape:?}"
            );
        }
    }
    Ok(PrefixValidationDevice {
        gpu_uuid: report.gpu_uuid,
        gpu_name: report.gpu_name,
    })
}

fn prefix_bundle_sha256(engines: &[VerifiedFile]) -> String {
    let mut digest = Sha256::new();
    for engine in engines {
        digest.update(engine.identity.name.as_bytes());
        digest.update([0]);
        digest.update(engine.identity.bytes.to_le_bytes());
        digest.update(engine.identity.sha256.as_bytes());
    }
    hex::encode(digest.finalize())
}

fn executable_identity() -> anyhow::Result<ArtifactIdentity> {
    let file = File::open("/proc/self/exe").context("cannot open running executable")?;
    let metadata = file.metadata().context("cannot fstat running executable")?;
    let sha256 = hash_file(&file, metadata.len())?;
    let path = std::env::current_exe()
        .map(|path| path.display().to_string())
        .unwrap_or_else(|_| "/proc/self/exe".to_owned());
    Ok(ArtifactIdentity {
        name: "executable".to_owned(),
        path,
        sha256,
        bytes: metadata.len(),
        device: metadata.dev(),
        inode: metadata.ino(),
    })
}

fn mapped_library_identity(library_name: &str) -> anyhow::Result<ArtifactIdentity> {
    let maps = std::fs::read_to_string("/proc/self/maps").context("cannot read process maps")?;
    let line = maps
        .lines()
        .find(|line| {
            line.split_whitespace().last().is_some_and(|path| {
                Path::new(path)
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| {
                        name == library_name
                            || name
                                .strip_prefix(library_name)
                                .is_some_and(|suffix| suffix.starts_with('.'))
                    })
            })
        })
        .with_context(|| format!("mapped library {library_name} was not found"))?;
    let mut fields = line.split_whitespace();
    let _range = fields.next().context("mapped library range is missing")?;
    let _permissions = fields
        .next()
        .context("mapped library permissions are missing")?;
    let _offset = fields.next().context("mapped library offset is missing")?;
    let mapped_device = fields.next().context("mapped library device is missing")?;
    let mapped_inode = fields
        .next()
        .context("mapped library inode is missing")?
        .parse::<u64>()
        .context("mapped library inode is invalid")?;
    let mapped_path = fields.next().context("mapped library path is missing")?;
    ensure!(
        fields.next().is_none(),
        "mapped library path contains unsupported whitespace"
    );
    ensure!(
        Path::new(mapped_path).is_absolute(),
        "mapped library path is not absolute"
    );
    let (mapped_major, mapped_minor) = mapped_device
        .split_once(':')
        .context("mapped library device is invalid")?;
    let mapped_major =
        u32::from_str_radix(mapped_major, 16).context("mapped library major device is invalid")?;
    let mapped_minor =
        u32::from_str_radix(mapped_minor, 16).context("mapped library minor device is invalid")?;
    let resolved_path = std::fs::canonicalize(mapped_path)
        .with_context(|| format!("cannot resolve mapped library path {mapped_path}"))?;
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&resolved_path)
        .with_context(|| {
            format!(
                "cannot open resolved mapped library path {}",
                resolved_path.display()
            )
        })?;
    let metadata = file.metadata()?;
    ensure!(
        metadata.is_file(),
        "mapped {library_name} is not a regular file"
    );
    if libc::major(metadata.dev()) != mapped_major
        || libc::minor(metadata.dev()) != mapped_minor
        || metadata.ino() != mapped_inode
    {
        // Overlayfs can report its overlay mount's st_dev through fstat while
        // an mmap uses the lower backing object's device and inode. Compare a
        // fresh mapping of this retained FD with the loaded object's identity.
        ensure_mapped_file_identity(&file, (mapped_major, mapped_minor, mapped_inode))
            .with_context(|| {
                format!(
                    "resolved {library_name} identity does not match the object recorded in /proc/self/maps"
                )
            })?;
    }
    Ok(ArtifactIdentity {
        name: "tensorrt_library".to_owned(),
        path: resolved_path.display().to_string(),
        sha256: hash_file(&file, metadata.len())?,
        bytes: metadata.len(),
        device: metadata.dev(),
        inode: metadata.ino(),
    })
}

fn mapping_identity_at(maps: &str, address: usize) -> anyhow::Result<(u32, u32, u64)> {
    let line = maps
        .lines()
        .find(|line| {
            let Some((start, end)) = line
                .split_whitespace()
                .next()
                .and_then(|range| range.split_once('-'))
            else {
                return false;
            };
            match (
                usize::from_str_radix(start, 16),
                usize::from_str_radix(end, 16),
            ) {
                (Ok(start), Ok(end)) => start <= address && address < end,
                _ => false,
            }
        })
        .context("retained file mapping address was not found in /proc/self/maps")?;
    let mut fields = line.split_whitespace().skip(3);
    let (major, minor) = fields
        .next()
        .and_then(|device| device.split_once(':'))
        .context("retained file mapping device is missing")?;
    let inode = fields
        .next()
        .context("retained file mapping inode is missing")?
        .parse::<u64>()
        .context("retained file mapping inode is invalid")?;
    ensure!(inode != 0, "retained file mapping has no file inode");
    Ok((
        u32::from_str_radix(major, 16).context("retained file mapping major is invalid")?,
        u32::from_str_radix(minor, 16).context("retained file mapping minor is invalid")?,
        inode,
    ))
}

fn ensure_mapped_file_identity(file: &File, expected: (u32, u32, u64)) -> anyhow::Result<()> {
    ensure!(file.metadata()?.len() > 0, "cannot map an empty library");
    // This read-only map is used only for its address, never dereferenced.
    // Mmap's Drop unmaps it on both successful validation and error returns.
    let mapping = unsafe { memmap2::MmapOptions::new().len(1).map(file) }
        .context("cannot map retained library file for backing identity verification")?;
    let maps = std::fs::read_to_string("/proc/self/maps").context("cannot read process maps")?;
    let actual = mapping_identity_at(&maps, mapping.as_ptr() as usize)?;
    ensure!(
        actual == expected,
        "retained library mapping backing identity {actual:?} differs from loaded {expected:?}"
    );
    Ok(())
}

fn required_hash<'a>(value: &'a Option<String>, name: &str) -> anyhow::Result<&'a str> {
    let value = value
        .as_deref()
        .with_context(|| format!("{name} is required for serve/validate"))?;
    validate_sha256(value, name)?;
    Ok(value)
}

fn validate_sha256(value: &str, name: &str) -> anyhow::Result<()> {
    ensure!(
        value.len() == 64
            && value
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
        "{name} must be a lowercase SHA256 digest"
    );
    Ok(())
}

fn validate_plain_basename(name: &str) -> anyhow::Result<()> {
    let path = Path::new(name);
    ensure!(
        !name.is_empty()
            && path.file_name().is_some_and(|candidate| candidate == name)
            && !name.contains('/')
            && !name.contains('\\'),
        "checkpoint manifest contains invalid filename {name:?}"
    );
    Ok(())
}

fn hash_file(file: &File, length: u64) -> anyhow::Result<String> {
    let mut digest = Sha256::new();
    let mut offset = 0_u64;
    let mut buffer = vec![0_u8; 8 * 1024 * 1024];
    while offset < length {
        let remaining: usize = (length - offset)
            .min(buffer.len() as u64)
            .try_into()
            .expect("bounded by buffer length");
        let count = file
            .read_at(&mut buffer[..remaining], offset)
            .context("cannot read attested file")?;
        ensure!(count > 0, "attested file was truncated while hashing");
        digest.update(&buffer[..count]);
        offset += count as u64;
    }
    ensure!(
        file.metadata()?.len() == length,
        "attested file size changed while hashing"
    );
    Ok(hex::encode(digest.finalize()))
}

fn sealed_snapshot(path: &Path, name: &str) -> anyhow::Result<(File, String)> {
    let source = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .with_context(|| format!("cannot open source {name} {}", path.display()))?;
    let before = source
        .metadata()
        .with_context(|| format!("cannot fstat source {name} {}", path.display()))?;
    ensure!(before.is_file(), "source {name} is not a regular file");
    let memfd_name = std::ffi::CString::new(format!("dm05-{name}"))?;
    let descriptor = unsafe {
        libc::memfd_create(
            memfd_name.as_ptr(),
            libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
        )
    };
    ensure!(
        descriptor >= 0,
        "cannot create immutable memfd for {name}: {}",
        std::io::Error::last_os_error()
    );
    // SAFETY: memfd_create returned a new owned descriptor.
    let snapshot = unsafe { File::from_raw_fd(descriptor) };
    let length: libc::off_t = before
        .len()
        .try_into()
        .context("artifact size does not fit off_t")?;
    ensure!(
        unsafe { libc::ftruncate(snapshot.as_raw_fd(), length) } == 0,
        "cannot size immutable memfd for {name}: {}",
        std::io::Error::last_os_error()
    );

    let mut digest = Sha256::new();
    let mut offset = 0_u64;
    let mut buffer = vec![0_u8; 8 * 1024 * 1024];
    while offset < before.len() {
        let wanted: usize = (before.len() - offset)
            .min(buffer.len() as u64)
            .try_into()
            .expect("bounded by buffer length");
        let count = source
            .read_at(&mut buffer[..wanted], offset)
            .with_context(|| format!("cannot read source {name}"))?;
        ensure!(count > 0, "source {name} was truncated while snapshotting");
        digest.update(&buffer[..count]);
        write_all_at(&snapshot, &buffer[..count], offset)?;
        offset += count as u64;
    }
    let after = source.metadata()?;
    ensure!(
        before.len() == after.len() && before.dev() == after.dev() && before.ino() == after.ino(),
        "source {name} identity changed while snapshotting"
    );
    let required_seals =
        libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;
    ensure!(
        unsafe { libc::fcntl(snapshot.as_raw_fd(), libc::F_ADD_SEALS, required_seals) } == 0,
        "cannot seal immutable memfd for {name}: {}",
        std::io::Error::last_os_error()
    );
    Ok((snapshot, hex::encode(digest.finalize())))
}

fn write_all_at(file: &File, bytes: &[u8], start: u64) -> anyhow::Result<()> {
    let mut written = 0_usize;
    while written < bytes.len() {
        let count = file
            .write_at(&bytes[written..], start + written as u64)
            .context("cannot populate immutable memfd")?;
        ensure!(count > 0, "short write while populating immutable memfd");
        written += count;
    }
    Ok(())
}

fn read_exact_at(file: &File, output: &mut [u8]) -> anyhow::Result<()> {
    let mut offset = 0_usize;
    while offset < output.len() {
        let count = file
            .read_at(&mut output[offset..], offset as u64)
            .context("cannot read attested file")?;
        ensure!(count > 0, "attested file was truncated while reading");
        offset += count;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::TempDir;

    use super::*;

    #[test]
    fn retained_fd_is_not_redirected_by_path_swap() {
        let directory = TempDir::new().unwrap();
        let path = directory.path().join("artifact.bin");
        fs::write(&path, b"accepted").unwrap();
        let expected = hex::encode(Sha256::digest(b"accepted"));
        let artifact = VerifiedFile::open_expected(&path, &expected, "test").unwrap();
        let old = directory.path().join("old.bin");
        fs::rename(&path, &old).unwrap();
        fs::write(&path, b"replacement").unwrap();
        assert_eq!(fs::read(artifact.proc_path()).unwrap(), b"accepted");
        artifact.revalidate().unwrap();
    }

    #[test]
    fn sealed_snapshot_is_not_changed_by_in_place_source_tamper() {
        let directory = TempDir::new().unwrap();
        let path = directory.path().join("artifact.bin");
        fs::write(&path, b"accepted").unwrap();
        let expected = hex::encode(Sha256::digest(b"accepted"));
        let artifact = VerifiedFile::open_expected(&path, &expected, "test").unwrap();
        fs::write(&path, b"tampered").unwrap();
        assert_eq!(fs::read(artifact.proc_path()).unwrap(), b"accepted");
        artifact.revalidate().unwrap();
    }
    #[test]
    fn opendm_v2_checks_source_vision_and_execution_before_engine_use() {
        use serde_json::json;
        let d = TempDir::new().unwrap();
        let hash = |b: &[u8]| hex::encode(Sha256::digest(b));
        let mut weights = serde_json::Map::new();
        let mut engines = serde_json::Map::new();
        for i in 0..34 {
            weights.insert(i.to_string(), json!({
                "gate_proj":{"shape":[10240,2560],"dtype":"torch.bfloat16","sha256":hash(b"gate")},
                "up_proj":{"shape":[10240,2560],"dtype":"torch.bfloat16","sha256":hash(b"up")},
                "down_proj":{"shape":[2560,10240],"dtype":"torch.bfloat16","sha256":hash(b"down")}}));
            let name = format!("layer_{i:02}.engine");
            fs::write(d.path().join(&name), b"engine").unwrap();
            engines.insert(i.to_string(),json!({"engine":name,"bytes":6,"sha256":hash(b"engine"),"input_range":1.0,"down_range":2.0}));
        }
        let model = json!({"model_type":"gemma3_text","activation":"gelu_pytorch_tanh","bias":false,
            "hidden_size":2560,"intermediate_size":10240,"layer_count":34,"weights":weights,"sha256":hash(b"model")});
        let calibration = json!({"format_version":2,"spec":"fp8_e4m3_per_tensor_max","model_contract":model,
            "prefix_source_sha256":hash(b"prefix"),"vision_engine":{"sha256":hash(b"vision"),"bytes":6},
            "batch_size":1,"num_images":2,"effective_config":{"chunk_size":10,"action_dim":32,"diffusion_steps":10,"history":false}});
        let cal = serde_json::to_vec(&calibration).unwrap();
        fs::write(d.path().join("calibration.json"), &cal).unwrap();
        let metadata = json!({"tensorrt":"10.8.0.43","cuda":"12.8","compute_capability":[8,9],"gpu_name":"NVIDIA GeForce RTX 4090 D","gpu_multiprocessors":114});
        let manifest = json!({"format_version":2,"spec":"fp8_e4m3_per_tensor_max","model_contract":model,
            "prefix_source_sha256":hash(b"prefix"),"build_metadata":metadata,"engines":engines,
            "contract":{"batch_size":1,"hidden_size":2560,"min_seq_len":576,"opt_seq_len":576,"max_seq_len":1024,"layer_indices":(0..34).collect::<Vec<_>>()},
            "calibration":{"file":"calibration.json","bytes":cal.len(),"sha256":hash(&cal)}});
        let bytes = serde_json::to_vec(&manifest).unwrap();
        let proof=serde_json::to_vec(&json!({"verification":"loaded_model_target_and_file_hashes","source_model_sha256":hash(b"source"),
            "vision_engine_sha256":hash(b"vision"),"manifest_sha256":hash(&bytes),"prefix_source_sha256":hash(b"prefix"),
            "model_contract":model,"build_metadata":{ "tensorrt":"10.8.0.43", "cuda":"12.8", "compute_capability":[8,9], "gpu_name":"NVIDIA GeForce RTX 4090 D", "gpu_multiprocessors":114, "torch":"different-from-engine-builder"}})).unwrap();
        fs::write(d.path().join("proof.json"), &proof).unwrap();
        fs::write(d.path().join("vision.engine"), b"vision").unwrap();
        let vision = VerifiedFile::open_expected(
            &d.path().join("vision.engine"),
            &hash(b"vision"),
            "vision",
        )
        .unwrap();
        let mut config:FastInferConfig=serde_json::from_value(json!({"model_dir":d.path(),"weight_pack":d.path().join("pack"),
            "vision_engine":d.path().join("vision.engine"),"prefix_mlp_engine_dir":d.path(),
            "prefix_verification":d.path().join("proof.json"),"prefix_verification_sha256":hash(&proof),"source_model_sha256":hash(b"source")})).unwrap();
        let (loaded, _) = open_prefix_v2(&config, &bytes, &vision.identity).unwrap();
        assert_eq!(loaded.len(), 34);
        config.source_model_sha256 = Some(hash(b"wrong source"));
        assert!(
            open_prefix_v2(&config, &bytes, &vision.identity)
                .unwrap_err()
                .to_string()
                .contains("source model")
        );
        config.source_model_sha256 = Some(hash(b"source"));
        config.diffusion_steps = 1;
        assert!(
            open_prefix_v2(&config, &bytes, &vision.identity)
                .unwrap_err()
                .to_string()
                .contains("execution semantics")
        );
        config.diffusion_steps = 10;
        config.chunk_size = 50;
        assert!(
            open_prefix_v2(&config, &bytes, &vision.identity)
                .unwrap_err()
                .to_string()
                .contains("execution semantics")
        );
        config.chunk_size = 10;
        config.image_keys.push("right_camera_rgb".into());
        assert!(
            open_prefix_v2(&config, &bytes, &vision.identity)
                .unwrap_err()
                .to_string()
                .contains("execution semantics")
        );
        config.image_keys.pop();
        let mut wrong_vision = vision.identity.clone();
        wrong_vision.sha256 = hash(b"wrong vision");
        assert!(open_prefix_v2(&config, &bytes, &wrong_vision).is_err());
        fs::write(d.path().join("layer_00.engine"), b"broken").unwrap();
        assert!(
            open_prefix_v2(&config, &bytes, &vision.identity)
                .unwrap_err()
                .to_string()
                .contains("SHA256 mismatch")
        );
    }
}

#[cfg(test)]
mod public_projection_tests {
    use super::*;
    #[test]
    fn public_precision_requires_verified_student_and_keeps_historical_modes() {
        assert_eq!(
            native_sampling_for_verified_package(SamplingMode::Snapflow1, true).unwrap(),
            2
        );
        assert_eq!(
            native_sampling_for_verified_package(SamplingMode::Snapflow1, false).unwrap(),
            1
        );
        assert_eq!(
            native_sampling_for_verified_package(SamplingMode::LegacyEuler, false).unwrap(),
            0
        );
        assert!(native_sampling_for_verified_package(SamplingMode::LegacyEuler, true).is_err());
        // There is deliberately no user-facing sampling mode that forces FP32.
        assert!(serde_json::from_str::<SamplingMode>("\"public_snapflow1_fp32\"").is_err());
    }
}
