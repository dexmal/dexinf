use std::{
    fs::{self, File, OpenOptions},
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    os::unix::{
        fs::{FileExt, MetadataExt, OpenOptionsExt},
        io::AsRawFd,
    },
    path::{Path, PathBuf},
};

use anyhow::{Context, ensure};
use half::bf16;
use memmap2::MmapOptions;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{CheckpointContract, contract::VerifiedSnapflowManifest};

const MAGIC: &[u8; 8] = b"DM05WGT\0";
const FORMAT_VERSION: u32 = 1;
const FIXED_HEADER_BYTES: usize = 24;
const MAX_INDEX_BYTES: usize = 16 * 1024 * 1024;
const DATA_ALIGNMENT: u64 = 4096;
const TENSOR_ALIGNMENT: u64 = 256;
const CONVERT_ROWS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PackedDtype {
    Bf16 = 1,
}

#[derive(Debug, Clone)]
pub struct PackedTensor {
    pub name: String,
    pub dtype: PackedDtype,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Debug)]
pub struct PackedWeights {
    pub tensors: Vec<PackedTensor>,
    pub file_bytes: u64,
}

#[derive(Debug, Clone)]
enum Transform {
    Direct { source: String },
    Transpose2d { source: String },
    ConcatTranspose2d { sources: Vec<String> },
}

#[derive(Debug, Clone)]
struct TensorPlan {
    name: String,
    shape: Vec<usize>,
    transform: Transform,
    offset: u64,
    bytes: u64,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SidecarManifest {
    format: String,
    version: u32,
    sampling_mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prefix_mlp_backend: Option<String>,
    source_model: String,
    source_config_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_checkpoint_manifest_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_model_sha256: Option<String>,
    pack_sha256: String,
    pack_bytes: u64,
    tensors: Vec<SidecarTensor>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SidecarTensor {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    offset: u64,
    bytes: u64,
    transform: String,
    sources: Vec<String>,
    sha256: String,
}

pub fn pack_checkpoint(model_dir: &Path, output: &Path, force: bool) -> anyhow::Result<()> {
    let source_path = model_dir.join("model.safetensors");
    ensure!(
        source_path.is_file(),
        "checkpoint weights do not exist: {}",
        source_path.display()
    );
    if output.exists() && !force {
        anyhow::bail!(
            "weight pack already exists: {}; pass --force to replace it",
            output.display()
        );
    }

    let config_path = model_dir.join("config.json");
    let config_bytes =
        fs::read(&config_path).with_context(|| format!("cannot read {}", config_path.display()))?;
    let source_config_sha256 = hex::encode(Sha256::digest(&config_bytes));
    let contract =
        CheckpointContract::from_bytes(&config_bytes, &config_path.display().to_string())?;
    let verified_manifest = if contract.is_snapflow_v2() {
        let verified = contract.verify_snapflow_manifest(model_dir)?;
        ensure!(
            verified.config_sha256 == source_config_sha256,
            "config changed while the SnapFlow checkpoint was being verified"
        );
        Some(verified)
    } else {
        None
    };
    let source_file = File::open(&source_path)
        .with_context(|| format!("cannot open {}", source_path.display()))?;
    // The source file remains open and immutable for the entire lifetime of the map.
    let source_map = unsafe { MmapOptions::new().map(&source_file) }
        .with_context(|| format!("cannot mmap {}", source_path.display()))?;
    let mapped_sha256 = hex::encode(Sha256::digest(&source_map[..]));
    if let Some(verified) = &verified_manifest {
        ensure!(
            mapped_sha256 == verified.model_sha256,
            "model.safetensors changed between manifest verification and the exact mmap used for packing"
        );
    }
    let tensors = SafeTensors::deserialize(&source_map)
        .with_context(|| format!("invalid safetensors file {}", source_path.display()))?;

    ensure!(
        contract.vlm_config.text_config.hidden_activation.as_deref() == Some("gelu_pytorch_tanh"),
        "BF16 Prefix requires tanh-approximated GELU"
    );
    for layer in 0..34 {
        for projection in ["gate_proj", "up_proj", "down_proj"] {
            ensure!(
                tensors
                    .tensor(&format!(
                        "model.vlm.model.language_model.layers.{layer}.mlp.{projection}.bias"
                    ))
                    .is_err(),
                "BF16 Prefix MLP must be bias-free"
            );
        }
    }
    if contract.is_snapflow_v2() {
        verify_target_time_source(
            &tensors,
            verified_manifest.as_ref().is_some_and(|v| v.public_package),
        )?;
    }
    let mut plans = build_plans(&contract, true);
    validate_plans(&tensors, &mut plans)?;
    assign_offsets(&mut plans)?;
    let index = encode_index(&plans)?;
    let data_start = align_up((FIXED_HEADER_BYTES + index.len()) as u64, DATA_ALIGNMENT);
    ensure!(
        plans.first().is_none_or(|plan| plan.offset == data_start),
        "internal weight-pack offset mismatch"
    );

    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("cannot create {}", parent.display()))?;
    }
    let temporary = temporary_path(output);
    if temporary.exists() {
        fs::remove_file(&temporary)
            .with_context(|| format!("cannot remove stale {}", temporary.display()))?;
    }
    let file = OpenOptions::new()
        .create_new(true)
        .read(true)
        .write(true)
        .open(&temporary)
        .with_context(|| format!("cannot create {}", temporary.display()))?;
    let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, file);
    write_header(&mut writer, plans.len(), index.len())?;
    writer.write_all(&index)?;
    write_zero_padding(&mut writer, data_start)?;

    let mut records = Vec::with_capacity(plans.len());
    for (index, plan) in plans.iter().enumerate() {
        writer.seek(SeekFrom::Start(plan.offset))?;
        let digest = write_plan(&mut writer, &tensors, plan)
            .with_context(|| format!("failed to pack tensor {}", plan.name))?;
        records.push(sidecar_record(plan, digest, &tensors)?);
        if (index + 1).is_multiple_of(25) || index + 1 == plans.len() {
            tracing::info!(
                current = index + 1,
                total = plans.len(),
                last_tensor = %plan.name,
                "packed runtime weights"
            );
        }
    }
    writer.flush()?;
    let file = writer.into_inner().map_err(|error| error.into_error())?;
    file.sync_all()?;
    drop(file);

    ensure!(
        mapped_sha256 == hex::encode(Sha256::digest(&source_map[..])),
        "source model changed while packing; refusing to publish the weight pack"
    );
    let pack_bytes = fs::metadata(&temporary)?.len();
    let pack_sha256 = sha256_file(&temporary)?;
    fs::rename(&temporary, output).with_context(|| {
        format!(
            "cannot install completed weight pack {} -> {}",
            temporary.display(),
            output.display()
        )
    })?;

    let manifest = SidecarManifest {
        format: "dm05-fastinfer-runtime-weights".into(),
        version: FORMAT_VERSION,
        sampling_mode: if contract.is_snapflow_v2() {
            "snapflow1".into()
        } else {
            "legacy_euler".into()
        },
        prefix_mlp_backend: Some("bf16".into()),
        source_model: source_path.display().to_string(),
        source_config_sha256,
        source_checkpoint_manifest_sha256: verified_manifest
            .as_ref()
            .map(|value| value.sha256.clone()),
        source_model_sha256: Some(mapped_sha256),
        pack_sha256,
        pack_bytes,
        tensors: records,
    };
    let manifest_path = output.with_extension("json");
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).context("cannot serialize weight-pack manifest")?,
    )
    .with_context(|| format!("cannot write {}", manifest_path.display()))?;
    Ok(())
}

pub fn inspect_pack(path: &Path) -> anyhow::Result<PackedWeights> {
    require_regular_non_symlink(path, "runtime weight pack")?;
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .with_context(|| format!("cannot open {}", path.display()))?;
    inspect_pack_file(&file)
}

fn inspect_pack_file(file: &File) -> anyhow::Result<PackedWeights> {
    let metadata = file
        .metadata()
        .context("cannot fstat runtime weight pack")?;
    ensure!(
        metadata.len() >= FIXED_HEADER_BYTES as u64,
        "weight pack is truncated"
    );
    let mut header = [0_u8; FIXED_HEADER_BYTES];
    read_exact_file_at(file, &mut header, 0)?;
    ensure!(&header[..8] == MAGIC, "invalid weight-pack magic");
    let version = u32::from_le_bytes(header[8..12].try_into().expect("four bytes"));
    ensure!(
        version == FORMAT_VERSION,
        "unsupported weight-pack version {version}"
    );
    let count = u32::from_le_bytes(header[12..16].try_into().expect("four bytes")) as usize;
    let index_bytes = u64::from_le_bytes(header[16..24].try_into().expect("eight bytes"));
    let index_bytes: usize = index_bytes
        .try_into()
        .context("weight-pack index does not fit this platform")?;
    ensure!(
        index_bytes <= MAX_INDEX_BYTES
            && (FIXED_HEADER_BYTES as u64 + index_bytes as u64) <= metadata.len(),
        "weight-pack index is truncated or exceeds the 16 MiB parser bound"
    );
    let mut index = vec![0_u8; index_bytes];
    read_exact_file_at(file, &mut index, FIXED_HEADER_BYTES as u64)?;
    let tensors = decode_index(&index, count)?;
    for tensor in &tensors {
        let end = tensor
            .offset
            .checked_add(tensor.bytes)
            .context("weight tensor offset overflow")?;
        ensure!(
            end <= metadata.len(),
            "weight tensor {} extends past end of file",
            tensor.name
        );
    }
    Ok(PackedWeights {
        tensors,
        file_bytes: metadata.len(),
    })
}

fn read_exact_file_at(file: &File, output: &mut [u8], start: u64) -> anyhow::Result<()> {
    let mut offset = 0_usize;
    while offset < output.len() {
        let count = file
            .read_at(&mut output[offset..], start + offset as u64)
            .context("cannot read runtime weight-pack metadata")?;
        ensure!(count > 0, "runtime weight-pack metadata was truncated");
        offset += count;
    }
    Ok(())
}

/// Validate the complete native-runtime tensor ABI, not only the four
/// SnapFlow additions.  Native kernels use compile-time dimensions, so a
/// wrong-but-well-formed shape must be rejected before any GPU allocation.
pub fn verify_runtime_schema(path: &Path, snapflow_v2: bool) -> anyhow::Result<()> {
    let packed = inspect_pack(path)?;
    verify_runtime_schema_record(&packed, snapflow_v2)
}

pub(crate) fn verify_sealed_runtime_schema(file: &File, snapflow_v2: bool) -> anyhow::Result<()> {
    verify_sealed_file(file)?;
    let packed = inspect_pack_file(file)?;
    verify_sealed_file(file)?;
    verify_runtime_schema_record(&packed, snapflow_v2)
}

fn verify_runtime_schema_record(packed: &PackedWeights, snapflow_v2: bool) -> anyhow::Result<()> {
    verify_runtime_schema_record_for_backend(packed, snapflow_v2, false)
}

fn verify_runtime_schema_record_for_backend(
    packed: &PackedWeights,
    snapflow_v2: bool,
    prefix_bf16: bool,
) -> anyhow::Result<()> {
    let expected = expected_runtime_schema(snapflow_v2, prefix_bf16);
    ensure!(
        packed.tensors.len() == expected.len(),
        "runtime pack tensor count mismatch: expected {}, got {}",
        expected.len(),
        packed.tensors.len()
    );
    let mut seen = std::collections::BTreeSet::new();
    for tensor in &packed.tensors {
        ensure!(
            seen.insert(tensor.name.as_str()),
            "runtime pack contains duplicate tensor {}",
            tensor.name
        );
        let expected_shape = expected
            .get(&tensor.name)
            .with_context(|| format!("runtime pack contains unexpected tensor {}", tensor.name))?;
        ensure!(
            &tensor.shape == expected_shape,
            "runtime tensor {} has shape {:?}, expected {:?}",
            tensor.name,
            tensor.shape,
            expected_shape
        );
        let expected_bytes = expected_shape.iter().try_fold(2_u64, |bytes, &dimension| {
            bytes
                .checked_mul(u64::try_from(dimension).expect("usize fits u64"))
                .context("runtime tensor byte count overflow")
        })?;
        ensure!(
            tensor.bytes == expected_bytes,
            "runtime tensor {} has {} bytes, expected {expected_bytes}",
            tensor.name,
            tensor.bytes
        );
    }
    Ok(())
}

fn expected_runtime_schema(
    snapflow_v2: bool,
    prefix_bf16: bool,
) -> std::collections::BTreeMap<String, Vec<usize>> {
    let mut expected = std::collections::BTreeMap::new();
    expected.insert(
        "language.embed_tokens.weight".to_owned(),
        vec![262_208, 2560],
    );
    for layer in 0..34 {
        let prefix = format!("language.layers.{layer}");
        for (suffix, shape) in [
            ("attn.qkv.weight", vec![2560, 4096]),
            ("attn.o.weight", vec![2048, 2560]),
            ("attn.q_norm.weight", vec![256]),
            ("attn.k_norm.weight", vec![256]),
            ("input_norm.weight", vec![2560]),
            ("post_attention_norm.weight", vec![2560]),
            ("pre_feedforward_norm.weight", vec![2560]),
            ("post_feedforward_norm.weight", vec![2560]),
        ] {
            expected.insert(format!("{prefix}.{suffix}"), shape);
        }
    }
    if prefix_bf16 {
        for layer in 0..34 {
            for (projection, shape) in [
                ("gate", vec![2560, 10240]),
                ("up", vec![2560, 10240]),
                ("down", vec![10240, 2560]),
            ] {
                expected.insert(
                    format!("language.layers.{layer}.mlp.{projection}.weight"),
                    shape,
                );
            }
        }
    }
    for (name, shape) in [
        ("action.input.weight", vec![32, 1024]),
        ("action.output.weight", vec![1024, 32]),
        ("time.mlp_in.weight", vec![1024, 1024]),
        ("time.mlp_out.weight", vec![1024, 1024]),
        ("action.input.bias", vec![1024]),
        ("action.output.bias", vec![32]),
        ("time.mlp_in.bias", vec![1024]),
        ("time.mlp_out.bias", vec![1024]),
    ] {
        expected.insert(name.to_owned(), shape);
    }
    if snapflow_v2 {
        for (name, shape) in [
            ("target_time.mlp_in.weight", vec![1024, 1024]),
            ("target_time.mlp_out.weight", vec![1024, 1024]),
            ("target_time.mlp_in.bias", vec![1024]),
            ("target_time.mlp_out.bias", vec![1024]),
        ] {
            expected.insert(name.to_owned(), shape);
        }
    }
    for layer in 0..34 {
        let prefix = format!("action.layers.{layer}");
        for (suffix, shape) in [
            ("attn.qkv.weight", vec![1024, 4096]),
            ("attn.o.weight", vec![2048, 1024]),
            ("attn.q_norm.weight", vec![256]),
            ("attn.k_norm.weight", vec![256]),
            ("post_attention_norm.weight", vec![1024]),
            ("post_feedforward_norm.weight", vec![1024]),
            ("mlp.gate.weight", vec![1024, 4096]),
            ("mlp.up.weight", vec![1024, 4096]),
            ("mlp.down.weight", vec![4096, 1024]),
        ] {
            expected.insert(format!("{prefix}.{suffix}"), shape);
        }
        for modulation in ["input", "mlp"] {
            expected.insert(
                format!("action.modulation.{modulation}.{layer}.weight"),
                vec![1024, 3072],
            );
            expected.insert(
                format!("action.modulation.{modulation}.{layer}.bias"),
                vec![3072],
            );
        }
    }
    expected.insert(
        "action.modulation.final.weight".to_owned(),
        vec![1024, 3072],
    );
    expected.insert("action.modulation.final.bias".to_owned(), vec![3072]);
    expected
}

/// Bind a strict SnapFlow v2 runtime pack to the checkpoint that produced it.
///
/// The checkpoint manifest and runtime pack are both content-verified at
/// startup. The sidecar provenance is mandatory, its metadata must agree with
/// the pack index, and the four v2-only target-time tensors must be present.
pub fn verify_pack_sidecar(
    pack_path: &Path,
    checkpoint: &VerifiedSnapflowManifest,
) -> anyhow::Result<()> {
    require_regular_non_symlink(pack_path, "SnapFlow runtime weight pack")?;
    let pack_file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(pack_path)
        .with_context(|| format!("cannot open {}", pack_path.display()))?;
    let pack_identity = pack_file.metadata()?;
    let sidecar_path = pack_path.with_extension("json");
    require_regular_non_symlink(&sidecar_path, "SnapFlow runtime weight-pack sidecar")?;
    let mut sidecar_file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&sidecar_path)
        .with_context(|| format!("cannot open {}", sidecar_path.display()))?;
    let mut bytes = Vec::new();
    sidecar_file
        .read_to_end(&mut bytes)
        .with_context(|| format!("cannot read {}", sidecar_path.display()))?;
    let actual_pack_sha256 = sha256_file_handle(&pack_file)?;
    let packed = inspect_pack_file(&pack_file)?;
    let sidecar: SidecarManifest = serde_json::from_slice(&bytes)?;
    let prefix_bf16 = sidecar.prefix_mlp_backend.as_deref() == Some("bf16");
    verify_runtime_schema_record_for_backend(&packed, true, prefix_bf16)?;
    if checkpoint.public_package {
        verify_trained_target_time_pack(&pack_file, &packed)?;
    }
    verify_pack_sidecar_record(
        &bytes,
        checkpoint,
        &actual_pack_sha256,
        &packed,
        prefix_bf16,
    )?;
    let after = fs::symlink_metadata(pack_path)?;
    ensure!(
        after.file_type().is_file()
            && !after.file_type().is_symlink()
            && after.dev() == pack_identity.dev()
            && after.ino() == pack_identity.ino()
            && after.len() == pack_identity.len(),
        "SnapFlow runtime weight-pack path changed during verification"
    );
    Ok(())
}

/// Verify the exact sealed pack object retained by `RuntimeArtifacts`.
pub(crate) fn verify_sealed_pack_sidecar(
    pack_file: &File,
    bytes: &[u8],
    checkpoint: &VerifiedSnapflowManifest,
    prefix_bf16: bool,
) -> anyhow::Result<()> {
    verify_sealed_file(pack_file)?;
    let actual_pack_sha256 = sha256_file_handle(pack_file)?;
    let packed = inspect_pack_file(pack_file)?;
    verify_snapflow_schema(bytes, &packed)?;
    verify_sealed_file(pack_file)?;
    verify_runtime_schema_record_for_backend(&packed, true, prefix_bf16)?;
    if checkpoint.public_package {
        verify_trained_target_time_pack(pack_file, &packed)?;
    }
    verify_pack_sidecar_record(bytes, checkpoint, &actual_pack_sha256, &packed, prefix_bf16)
}

pub(crate) fn verify_sealed_base_pack_sidecar(
    file: &File,
    bytes: &[u8],
    source_model_sha256: &str,
    source_config_sha256: &str,
    prefix_bf16: bool,
) -> anyhow::Result<()> {
    verify_sealed_file(file)?;
    let pack = inspect_pack_file(file)?;
    verify_runtime_schema_record_for_backend(&pack, false, prefix_bf16)?;
    let sidecar: SidecarManifest = serde_json::from_slice(bytes)?;
    ensure!(
        sidecar.format == "dm05-fastinfer-runtime-weights"
            && sidecar.version == FORMAT_VERSION
            && sidecar.sampling_mode == "legacy_euler"
            && sidecar.source_checkpoint_manifest_sha256.is_none(),
        "base source requires a base weight pack"
    );
    ensure!(
        sidecar.prefix_mlp_backend.as_deref() == if prefix_bf16 { Some("bf16") } else { None },
        "base weight pack Prefix MLP backend mismatch"
    );
    ensure!(
        sidecar.source_model_sha256.as_deref() == Some(source_model_sha256)
            && sidecar.source_config_sha256 == source_config_sha256,
        "base weight pack source/config identity mismatch"
    );
    ensure!(
        sidecar.pack_sha256 == sha256_file_handle(file)? && sidecar.pack_bytes == pack.file_bytes,
        "base weight pack bytes differ from its source-bound sidecar"
    );
    ensure!(
        sidecar.tensors.len() == pack.tensors.len(),
        "base weight pack sidecar tensor count mismatch"
    );
    for (actual, recorded) in pack.tensors.iter().zip(&sidecar.tensors) {
        ensure!(
            actual.name == recorded.name
                && actual.shape == recorded.shape
                && recorded.dtype == "BF16"
                && actual.offset == recorded.offset
                && actual.bytes == recorded.bytes
                && !recorded.sources.is_empty(),
            "base weight pack sidecar tensor mismatch at {}",
            actual.name
        );
        validate_sidecar_sha256(&recorded.sha256, "packed tensor SHA256")?;
    }
    Ok(())
}

fn verify_snapflow_schema(bytes: &[u8], packed: &PackedWeights) -> anyhow::Result<()> {
    let sidecar: SidecarManifest =
        serde_json::from_slice(bytes).context("invalid attested weight-pack sidecar")?;
    let prefix_bf16 = match sidecar.prefix_mlp_backend.as_deref() {
        None => false,
        Some("bf16") => true,
        Some(_) => anyhow::bail!("unsupported SnapFlow weight-pack Prefix backend"),
    };
    verify_runtime_schema_record_for_backend(packed, true, prefix_bf16)
}

fn verify_pack_sidecar_record(
    bytes: &[u8],
    checkpoint: &VerifiedSnapflowManifest,
    actual_pack_sha256: &str,
    packed: &PackedWeights,
    prefix_bf16: bool,
) -> anyhow::Result<()> {
    let sidecar: SidecarManifest =
        serde_json::from_slice(bytes).context("invalid attested weight-pack sidecar")?;

    ensure!(
        sidecar.format == "dm05-fastinfer-runtime-weights",
        "weight-pack sidecar format mismatch"
    );
    ensure!(
        sidecar.version == FORMAT_VERSION,
        "weight-pack sidecar version mismatch: expected {FORMAT_VERSION}, got {}",
        sidecar.version
    );
    ensure!(
        sidecar.sampling_mode == "snapflow1",
        "SnapFlow checkpoint requires a snapflow1 weight pack, got {}",
        sidecar.sampling_mode
    );
    ensure!(
        sidecar.prefix_mlp_backend.as_deref() == if prefix_bf16 { Some("bf16") } else { None },
        "SnapFlow weight pack Prefix MLP backend mismatch"
    );
    ensure!(
        sidecar.source_checkpoint_manifest_sha256.as_deref() == Some(&checkpoint.sha256),
        "weight pack is not bound to the verified SnapFlow checkpoint manifest"
    );
    ensure!(
        sidecar.source_model_sha256.as_deref() == Some(&checkpoint.model_sha256),
        "weight pack is not bound to the verified SnapFlow model"
    );
    ensure!(
        sidecar.source_config_sha256 == checkpoint.config_sha256,
        "weight pack is not bound to the verified SnapFlow config"
    );
    ensure!(
        !sidecar.source_model.trim().is_empty(),
        "weight-pack sidecar source_model is empty"
    );
    validate_sidecar_sha256(&sidecar.source_config_sha256, "source_config_sha256")?;
    validate_sidecar_sha256(&sidecar.pack_sha256, "pack_sha256")?;

    ensure!(
        actual_pack_sha256 == sidecar.pack_sha256,
        "weight-pack SHA256 mismatch: expected {}, got {actual_pack_sha256}",
        sidecar.pack_sha256
    );
    ensure!(
        packed.file_bytes == sidecar.pack_bytes,
        "weight-pack sidecar size mismatch: expected {}, got {}",
        sidecar.pack_bytes,
        packed.file_bytes
    );
    ensure!(
        packed.tensors.len() == sidecar.tensors.len(),
        "weight-pack sidecar tensor count mismatch: pack={}, sidecar={}",
        packed.tensors.len(),
        sidecar.tensors.len()
    );
    for (packed_tensor, record) in packed.tensors.iter().zip(&sidecar.tensors) {
        ensure!(
            packed_tensor.name == record.name
                && record.dtype == "BF16"
                && packed_tensor.shape == record.shape
                && packed_tensor.offset == record.offset
                && packed_tensor.bytes == record.bytes,
            "weight-pack sidecar tensor metadata mismatch for {}",
            packed_tensor.name
        );
        ensure!(
            !record.sources.is_empty(),
            "weight-pack sidecar tensor {} has no source",
            record.name
        );
        ensure!(
            matches!(
                record.transform.as_str(),
                "f32_to_bf16"
                    | "copy_bf16"
                    | "transpose_f32_to_bf16"
                    | "transpose_bf16"
                    | "concat_transpose_f32_to_bf16"
                    | "concat_transpose_bf16"
                    | "concat_transpose_mixed_to_bf16"
            ),
            "weight-pack sidecar tensor {} has unsupported transform {}",
            record.name,
            record.transform
        );
        validate_sidecar_sha256(&record.sha256, &format!("{}.sha256", record.name))?;
    }

    for (name, expected_shape) in [
        ("target_time.mlp_in.weight", &[1024, 1024][..]),
        ("target_time.mlp_in.bias", &[1024][..]),
        ("target_time.mlp_out.weight", &[1024, 1024][..]),
        ("target_time.mlp_out.bias", &[1024][..]),
    ] {
        let tensor = packed
            .tensors
            .iter()
            .find(|tensor| tensor.name == name)
            .with_context(|| format!("SnapFlow weight pack is missing {name}"))?;
        ensure!(
            tensor.shape == expected_shape,
            "SnapFlow weight {name} has shape {:?}, expected {expected_shape:?}",
            tensor.shape
        );
    }
    Ok(())
}

#[cfg(test)]
fn verify_test_pack_sidecar(
    pack_path: &Path,
    checkpoint: &VerifiedSnapflowManifest,
) -> anyhow::Result<()> {
    let bytes = fs::read(pack_path.with_extension("json"))?;
    let actual_pack_sha256 = sha256_file(pack_path)?;
    let packed = inspect_pack(pack_path)?;
    verify_pack_sidecar_record(&bytes, checkpoint, &actual_pack_sha256, &packed, false)
}

fn verify_target_time_source(tensors: &SafeTensors<'_>, trained: bool) -> anyhow::Result<()> {
    let mut names: Vec<_> = tensors
        .names()
        .into_iter()
        .filter(|name| name.starts_with("model.target_time_mlp."))
        .collect();
    names.sort();
    ensure!(
        names == crate::model_package::TARGET_KEYS,
        "student must contain exactly four target-time parameters"
    );
    let mut output_nonzero = false;
    for name in crate::model_package::TARGET_KEYS {
        let tensor = tensors.tensor(name)?;
        let shape = if name.ends_with(".weight") {
            vec![1024, 1024]
        } else {
            vec![1024]
        };
        ensure!(
            tensor.shape() == shape,
            "target-time weight shape mismatch for {name}"
        );
        let values = match tensor.dtype() {
            Dtype::BF16 => tensor
                .data()
                .chunks_exact(2)
                .map(|v| bf16::from_bits(u16::from_le_bytes([v[0], v[1]])).to_f32())
                .collect::<Vec<_>>(),
            Dtype::F32 => tensor
                .data()
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect(),
            _ => anyhow::bail!("target-time weights must use BF16 or F32"),
        };
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "target-time weights must be finite"
        );
        if name.contains(".out_proj.") {
            output_nonzero |= values.iter().any(|v| bf16::from_f32(*v).to_f32() != 0.0);
        }
    }
    ensure!(
        !trained || output_nonzero,
        "trained target-time output must be nonzero after BF16 packing"
    );
    Ok(())
}

fn verify_trained_target_time_pack(file: &File, packed: &PackedWeights) -> anyhow::Result<()> {
    let mut output_nonzero = false;
    for name in [
        "target_time.mlp_in.weight",
        "target_time.mlp_in.bias",
        "target_time.mlp_out.weight",
        "target_time.mlp_out.bias",
    ] {
        let tensor = packed
            .tensors
            .iter()
            .find(|t| t.name == name)
            .context("missing target-time weight")?;
        let mut bytes = vec![0; tensor.bytes as usize];
        read_exact_file_at(file, &mut bytes, tensor.offset)?;
        for bits in bytes.chunks_exact(2) {
            let value = bf16::from_bits(u16::from_le_bytes([bits[0], bits[1]])).to_f32();
            ensure!(
                value.is_finite(),
                "loaded target-time weights must be finite"
            );
            if name.starts_with("target_time.mlp_out.") {
                output_nonzero |= value != 0.0;
            }
        }
    }
    ensure!(
        output_nonzero,
        "loaded trained target-time output must be nonzero"
    );
    Ok(())
}

fn build_plans(contract: &CheckpointContract, prefix_bf16: bool) -> Vec<TensorPlan> {
    let mut plans = Vec::new();
    direct(
        &mut plans,
        "language.embed_tokens.weight",
        "model.vlm.model.language_model.embed_tokens.weight",
    );
    for layer in 0..contract.vlm_config.text_config.num_hidden_layers {
        let source = format!("model.vlm.model.language_model.layers.{layer}");
        let target = format!("language.layers.{layer}");
        if prefix_bf16 {
            for projection in ["gate", "up", "down"] {
                transpose(
                    &mut plans,
                    format!("{target}.mlp.{projection}.weight"),
                    format!("{source}.mlp.{projection}_proj.weight"),
                );
            }
        }
        concat_transpose(
            &mut plans,
            format!("{target}.attn.qkv.weight"),
            vec![
                format!("{source}.self_attn.q_proj.weight"),
                format!("{source}.self_attn.k_proj.weight"),
                format!("{source}.self_attn.v_proj.weight"),
            ],
        );
        transpose(
            &mut plans,
            format!("{target}.attn.o.weight"),
            format!("{source}.self_attn.o_proj.weight"),
        );
        direct_named(
            &mut plans,
            format!("{target}.attn.q_norm.weight"),
            format!("{source}.self_attn.q_norm.weight"),
        );
        direct_named(
            &mut plans,
            format!("{target}.attn.k_norm.weight"),
            format!("{source}.self_attn.k_norm.weight"),
        );
        for (target_suffix, source_suffix) in [
            ("input_norm.weight", "input_layernorm.weight"),
            (
                "post_attention_norm.weight",
                "post_attention_layernorm.weight",
            ),
            (
                "pre_feedforward_norm.weight",
                "pre_feedforward_layernorm.weight",
            ),
            (
                "post_feedforward_norm.weight",
                "post_feedforward_layernorm.weight",
            ),
        ] {
            direct_named(
                &mut plans,
                format!("{target}.{target_suffix}"),
                format!("{source}.{source_suffix}"),
            );
        }
    }

    for (target, source) in [
        ("action.input.weight", "model.action_in_proj.weight"),
        ("action.output.weight", "model.action_out_proj.weight"),
        ("time.mlp_in.weight", "model.time_mlp_in.weight"),
        ("time.mlp_out.weight", "model.time_mlp_out.weight"),
    ] {
        transpose(&mut plans, target.to_owned(), source.to_owned());
    }
    for (target, source) in [
        ("action.input.bias", "model.action_in_proj.bias"),
        ("action.output.bias", "model.action_out_proj.bias"),
        ("time.mlp_in.bias", "model.time_mlp_in.bias"),
        ("time.mlp_out.bias", "model.time_mlp_out.bias"),
    ] {
        direct(&mut plans, target, source);
    }
    append_target_time_plans(&mut plans, contract.is_snapflow_v2());

    for layer in 0..contract.action_config.num_hidden_layers {
        let source = format!("model.action_expert.layers.{layer}");
        let target = format!("action.layers.{layer}");
        concat_transpose(
            &mut plans,
            format!("{target}.attn.qkv.weight"),
            vec![
                format!("{source}.self_attn.q_proj.weight"),
                format!("{source}.self_attn.k_proj.weight"),
                format!("{source}.self_attn.v_proj.weight"),
            ],
        );
        transpose(
            &mut plans,
            format!("{target}.attn.o.weight"),
            format!("{source}.self_attn.o_proj.weight"),
        );
        direct_named(
            &mut plans,
            format!("{target}.attn.q_norm.weight"),
            format!("{source}.self_attn.q_norm.weight"),
        );
        direct_named(
            &mut plans,
            format!("{target}.attn.k_norm.weight"),
            format!("{source}.self_attn.k_norm.weight"),
        );
        direct_named(
            &mut plans,
            format!("{target}.post_attention_norm.weight"),
            format!("{source}.post_attention_layernorm.weight"),
        );
        direct_named(
            &mut plans,
            format!("{target}.post_feedforward_norm.weight"),
            format!("{source}.post_feedforward_layernorm.weight"),
        );
        for projection in ["gate", "up", "down"] {
            transpose(
                &mut plans,
                format!("{target}.mlp.{projection}.weight"),
                format!("{source}.mlp.{projection}_proj.weight"),
            );
        }
        for modulation in ["input", "mlp"] {
            let source_module = if modulation == "input" {
                "input_time_modulators"
            } else {
                "mlp_time_modulators"
            };
            transpose(
                &mut plans,
                format!("action.modulation.{modulation}.{layer}.weight"),
                format!("model.action_expert.{source_module}.{layer}.weight"),
            );
            direct_named(
                &mut plans,
                format!("action.modulation.{modulation}.{layer}.bias"),
                format!("model.action_expert.{source_module}.{layer}.bias"),
            );
        }
    }
    transpose(
        &mut plans,
        "action.modulation.final.weight".to_owned(),
        "model.action_expert.final_time_modulator.weight".to_owned(),
    );
    direct(
        &mut plans,
        "action.modulation.final.bias",
        "model.action_expert.final_time_modulator.bias",
    );
    plans
}

fn append_target_time_plans(plans: &mut Vec<TensorPlan>, snapflow_v2: bool) {
    if !snapflow_v2 {
        return;
    }
    for (target, source) in [
        (
            "target_time.mlp_in.weight",
            "model.target_time_mlp.in_proj.weight",
        ),
        (
            "target_time.mlp_out.weight",
            "model.target_time_mlp.out_proj.weight",
        ),
    ] {
        transpose(plans, target.to_owned(), source.to_owned());
    }
    for (target, source) in [
        (
            "target_time.mlp_in.bias",
            "model.target_time_mlp.in_proj.bias",
        ),
        (
            "target_time.mlp_out.bias",
            "model.target_time_mlp.out_proj.bias",
        ),
    ] {
        direct(plans, target, source);
    }
}

fn direct(plans: &mut Vec<TensorPlan>, name: &str, source: &str) {
    direct_named(plans, name.to_owned(), source.to_owned());
}

fn direct_named(plans: &mut Vec<TensorPlan>, name: String, source: String) {
    plans.push(TensorPlan {
        name,
        shape: Vec::new(),
        transform: Transform::Direct { source },
        offset: 0,
        bytes: 0,
    });
}

fn transpose(plans: &mut Vec<TensorPlan>, name: String, source: String) {
    plans.push(TensorPlan {
        name,
        shape: Vec::new(),
        transform: Transform::Transpose2d { source },
        offset: 0,
        bytes: 0,
    });
}

fn concat_transpose(plans: &mut Vec<TensorPlan>, name: String, sources: Vec<String>) {
    plans.push(TensorPlan {
        name,
        shape: Vec::new(),
        transform: Transform::ConcatTranspose2d { sources },
        offset: 0,
        bytes: 0,
    });
}

fn validate_plans(tensors: &SafeTensors<'_>, plans: &mut [TensorPlan]) -> anyhow::Result<()> {
    for plan in plans {
        plan.shape = match &plan.transform {
            Transform::Direct { source } => checked_tensor(tensors, source)?.shape().to_vec(),
            Transform::Transpose2d { source } => {
                let tensor = checked_tensor(tensors, source)?;
                ensure!(
                    tensor.shape().len() == 2,
                    "transpose source {source} must be rank 2"
                );
                vec![tensor.shape()[1], tensor.shape()[0]]
            }
            Transform::ConcatTranspose2d { sources } => {
                ensure!(!sources.is_empty(), "concat source list must not be empty");
                let mut input = None;
                let mut output = 0_usize;
                for source in sources {
                    let tensor = checked_tensor(tensors, source)?;
                    ensure!(
                        tensor.shape().len() == 2,
                        "concat source {source} must be rank 2"
                    );
                    let current_input = tensor.shape()[1];
                    if let Some(expected) = input {
                        ensure!(
                            expected == current_input,
                            "concat input dimension mismatch for {source}: expected {expected}, got {current_input}"
                        );
                    } else {
                        input = Some(current_input);
                    }
                    output = output
                        .checked_add(tensor.shape()[0])
                        .context("concat output dimension overflow")?;
                }
                vec![input.expect("non-empty concat sources"), output]
            }
        };
        let elements = plan.shape.iter().try_fold(1_usize, |value, &dim| {
            value
                .checked_mul(dim)
                .context("tensor element count overflow")
        })?;
        plan.bytes = u64::try_from(elements.checked_mul(2).context("tensor byte overflow")?)?;
    }
    Ok(())
}

fn checked_tensor<'a>(tensors: &SafeTensors<'a>, name: &str) -> anyhow::Result<TensorView<'a>> {
    let tensor = tensors
        .tensor(name)
        .with_context(|| format!("checkpoint is missing required tensor {name}"))?;
    ensure!(
        matches!(tensor.dtype(), Dtype::F32 | Dtype::BF16),
        "required tensor {name} must be F32 or BF16, got {:?}",
        tensor.dtype()
    );
    Ok(tensor)
}

fn assign_offsets(plans: &mut [TensorPlan]) -> anyhow::Result<()> {
    let index_len = encode_index(plans)?.len();
    let mut offset = align_up((FIXED_HEADER_BYTES + index_len) as u64, DATA_ALIGNMENT);
    for plan in plans {
        offset = align_up(offset, TENSOR_ALIGNMENT);
        plan.offset = offset;
        offset = offset
            .checked_add(plan.bytes)
            .context("weight-pack file offset overflow")?;
    }
    Ok(())
}

fn write_plan(
    writer: &mut (impl Write + Seek),
    tensors: &SafeTensors<'_>,
    plan: &TensorPlan,
) -> anyhow::Result<String> {
    let mut digest = Sha256::new();
    match &plan.transform {
        Transform::Direct { source } => {
            let tensor = checked_tensor(tensors, source)?;
            write_direct(writer, &mut digest, tensor)?;
        }
        Transform::Transpose2d { source } => {
            let tensor = checked_tensor(tensors, source)?;
            write_transpose(writer, &mut digest, &[tensor])?;
        }
        Transform::ConcatTranspose2d { sources } => {
            let views = sources
                .iter()
                .map(|source| checked_tensor(tensors, source))
                .collect::<anyhow::Result<Vec<_>>>()?;
            write_transpose(writer, &mut digest, &views)?;
        }
    }
    Ok(hex::encode(digest.finalize()))
}

fn write_direct(
    writer: &mut impl Write,
    digest: &mut Sha256,
    tensor: TensorView<'_>,
) -> anyhow::Result<()> {
    let source = tensor.data();
    match tensor.dtype() {
        Dtype::BF16 => {
            ensure!(
                source.len().is_multiple_of(2),
                "BF16 source has invalid byte length"
            );
            writer.write_all(source)?;
            digest.update(source);
        }
        Dtype::F32 => {
            ensure!(
                source.len().is_multiple_of(4),
                "F32 source has invalid byte length"
            );
            for chunk in source.chunks(4 * 1024 * 1024) {
                let mut output = vec![0_u8; chunk.len() / 2];
                output
                    .par_chunks_exact_mut(2)
                    .zip(chunk.par_chunks_exact(4))
                    .for_each(|(target, value)| {
                        let value = f32::from_le_bytes(value.try_into().expect("four-byte F32"));
                        target.copy_from_slice(&bf16::from_f32(value).to_bits().to_le_bytes());
                    });
                writer.write_all(&output)?;
                digest.update(&output);
            }
        }
        dtype => anyhow::bail!("unsupported direct source dtype {dtype:?}"),
    }
    Ok(())
}

fn write_transpose(
    writer: &mut impl Write,
    digest: &mut Sha256,
    sources: &[TensorView<'_>],
) -> anyhow::Result<()> {
    ensure!(!sources.is_empty(), "transpose source list is empty");
    let input = sources[0].shape()[1];
    let output = sources
        .iter()
        .map(|tensor| tensor.shape()[0])
        .sum::<usize>();
    for row_start in (0..input).step_by(CONVERT_ROWS) {
        let row_count = CONVERT_ROWS.min(input - row_start);
        let mut converted = vec![0_u16; row_count * output];
        converted
            .par_chunks_mut(output)
            .enumerate()
            .for_each(|(local_row, target)| {
                let input_index = row_start + local_row;
                let mut output_offset = 0;
                for tensor in sources {
                    let source_rows = tensor.shape()[0];
                    let source_cols = tensor.shape()[1];
                    for source_row in 0..source_rows {
                        target[output_offset + source_row] =
                            source_bf16_bits(tensor, source_row * source_cols + input_index);
                    }
                    output_offset += source_rows;
                }
            });
        let mut bytes = vec![0_u8; converted.len() * 2];
        bytes
            .chunks_exact_mut(2)
            .zip(converted)
            .for_each(|(target, value)| target.copy_from_slice(&value.to_le_bytes()));
        writer.write_all(&bytes)?;
        digest.update(&bytes);
    }
    Ok(())
}

fn source_bf16_bits(tensor: &TensorView<'_>, element: usize) -> u16 {
    let bytes = tensor.data();
    match tensor.dtype() {
        Dtype::BF16 => {
            let index = element * 2;
            u16::from_le_bytes(bytes[index..index + 2].try_into().expect("two-byte BF16"))
        }
        Dtype::F32 => {
            let index = element * 4;
            let value =
                f32::from_le_bytes(bytes[index..index + 4].try_into().expect("four-byte F32"));
            bf16::from_f32(value).to_bits()
        }
        dtype => unreachable!("validated source dtype {dtype:?}"),
    }
}

fn encode_index(plans: &[TensorPlan]) -> anyhow::Result<Vec<u8>> {
    let mut output = Vec::new();
    for plan in plans {
        let name = plan.name.as_bytes();
        let name_len: u16 = name
            .len()
            .try_into()
            .with_context(|| format!("tensor name is too long: {}", plan.name))?;
        let rank: u8 = plan
            .shape
            .len()
            .try_into()
            .with_context(|| format!("tensor rank is too large: {}", plan.name))?;
        output.extend_from_slice(&name_len.to_le_bytes());
        output.push(PackedDtype::Bf16 as u8);
        output.push(rank);
        output.extend_from_slice(&0_u32.to_le_bytes());
        output.extend_from_slice(&plan.offset.to_le_bytes());
        output.extend_from_slice(&plan.bytes.to_le_bytes());
        for &dimension in &plan.shape {
            output.extend_from_slice(&u64::try_from(dimension)?.to_le_bytes());
        }
        output.extend_from_slice(name);
        let padded = align_up(output.len() as u64, 8) as usize;
        output.resize(padded, 0);
    }
    Ok(output)
}

fn decode_index(bytes: &[u8], count: usize) -> anyhow::Result<Vec<PackedTensor>> {
    let mut cursor = 0_usize;
    let mut tensors = Vec::with_capacity(count);
    for _ in 0..count {
        ensure!(cursor + 24 <= bytes.len(), "weight-pack entry is truncated");
        let start = cursor;
        let name_len = u16::from_le_bytes(bytes[cursor..cursor + 2].try_into().unwrap()) as usize;
        cursor += 2;
        let dtype = match bytes[cursor] {
            1 => PackedDtype::Bf16,
            value => anyhow::bail!("unsupported packed dtype {value}"),
        };
        cursor += 1;
        let rank = bytes[cursor] as usize;
        cursor += 1;
        cursor += 4;
        let offset = u64::from_le_bytes(bytes[cursor..cursor + 8].try_into().unwrap());
        cursor += 8;
        let tensor_bytes = u64::from_le_bytes(bytes[cursor..cursor + 8].try_into().unwrap());
        cursor += 8;
        ensure!(
            cursor + rank * 8 + name_len <= bytes.len(),
            "weight-pack tensor metadata is truncated"
        );
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            let dimension = u64::from_le_bytes(bytes[cursor..cursor + 8].try_into().unwrap());
            cursor += 8;
            shape.push(
                dimension
                    .try_into()
                    .context("tensor dimension is too large")?,
            );
        }
        let name = std::str::from_utf8(&bytes[cursor..cursor + name_len])
            .context("tensor name is not UTF-8")?
            .to_owned();
        cursor += name_len;
        cursor = align_up((cursor - start) as u64, 8) as usize + start;
        tensors.push(PackedTensor {
            name,
            dtype,
            shape,
            offset,
            bytes: tensor_bytes,
        });
    }
    ensure!(
        cursor == bytes.len(),
        "weight-pack index has trailing bytes"
    );
    Ok(tensors)
}

fn write_header(writer: &mut impl Write, count: usize, index_bytes: usize) -> anyhow::Result<()> {
    writer.write_all(MAGIC)?;
    writer.write_all(&FORMAT_VERSION.to_le_bytes())?;
    writer.write_all(&u32::try_from(count)?.to_le_bytes())?;
    writer.write_all(&u64::try_from(index_bytes)?.to_le_bytes())?;
    Ok(())
}

fn write_zero_padding(writer: &mut (impl Write + Seek), target: u64) -> anyhow::Result<()> {
    let current = writer.stream_position()?;
    ensure!(current <= target, "weight-pack header exceeds data offset");
    let mut remaining = target - current;
    let zeros = [0_u8; 4096];
    while remaining > 0 {
        let count = remaining.min(zeros.len() as u64) as usize;
        writer.write_all(&zeros[..count])?;
        remaining -= count as u64;
    }
    Ok(())
}

fn sidecar_record(
    plan: &TensorPlan,
    sha256: String,
    tensors: &SafeTensors<'_>,
) -> anyhow::Result<SidecarTensor> {
    let (transform, sources) = match &plan.transform {
        Transform::Direct { source } => (
            match checked_tensor(tensors, source)?.dtype() {
                Dtype::F32 => "f32_to_bf16",
                Dtype::BF16 => "copy_bf16",
                _ => unreachable!("checked_tensor accepts only F32/BF16"),
            },
            vec![source.clone()],
        ),
        Transform::Transpose2d { source } => (
            match checked_tensor(tensors, source)?.dtype() {
                Dtype::F32 => "transpose_f32_to_bf16",
                Dtype::BF16 => "transpose_bf16",
                _ => unreachable!("checked_tensor accepts only F32/BF16"),
            },
            vec![source.clone()],
        ),
        Transform::ConcatTranspose2d { sources } => {
            let dtypes = sources
                .iter()
                .map(|source| checked_tensor(tensors, source).map(|tensor| tensor.dtype()))
                .collect::<anyhow::Result<Vec<_>>>()?;
            let transform = if dtypes.iter().all(|dtype| *dtype == Dtype::F32) {
                "concat_transpose_f32_to_bf16"
            } else if dtypes.iter().all(|dtype| *dtype == Dtype::BF16) {
                "concat_transpose_bf16"
            } else {
                "concat_transpose_mixed_to_bf16"
            };
            (transform, sources.clone())
        }
    };
    Ok(SidecarTensor {
        name: plan.name.clone(),
        dtype: "BF16".into(),
        shape: plan.shape.clone(),
        offset: plan.offset,
        bytes: plan.bytes,
        transform: transform.into(),
        sources,
        sha256,
    })
}

fn require_regular_non_symlink(path: &Path, label: &str) -> anyhow::Result<()> {
    let metadata =
        fs::symlink_metadata(path).with_context(|| format!("cannot inspect {}", path.display()))?;
    ensure!(
        metadata.file_type().is_file() && !metadata.file_type().is_symlink(),
        "{label} must be a regular non-symlink file: {}",
        path.display()
    );
    Ok(())
}

fn validate_sidecar_sha256(value: &str, label: &str) -> anyhow::Result<()> {
    ensure!(
        value.len() == 64
            && value
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
        "weight-pack sidecar {label} must be a lowercase SHA256"
    );
    Ok(())
}

fn sha256_file(path: &Path) -> anyhow::Result<String> {
    let before =
        fs::symlink_metadata(path).with_context(|| format!("cannot inspect {}", path.display()))?;
    ensure!(
        before.file_type().is_file() && !before.file_type().is_symlink(),
        "hashed file must be a regular non-symlink file: {}",
        path.display()
    );
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .with_context(|| format!("cannot open {}", path.display()))?;
    let opened = file.metadata()?;
    ensure!(
        opened.dev() == before.dev()
            && opened.ino() == before.ino()
            && opened.len() == before.len(),
        "hashed file identity changed while opening: {}",
        path.display()
    );
    let mut digest = Sha256::new();
    let mut buffer = vec![0_u8; 8 * 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .with_context(|| format!("cannot hash {}", path.display()))?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    let after =
        fs::symlink_metadata(path).with_context(|| format!("cannot inspect {}", path.display()))?;
    ensure!(
        before.dev() == after.dev()
            && before.ino() == after.ino()
            && before.len() == after.len()
            && before.mtime() == after.mtime()
            && before.mtime_nsec() == after.mtime_nsec()
            && !after.file_type().is_symlink(),
        "hashed file changed while reading: {}",
        path.display()
    );
    Ok(hex::encode(digest.finalize()))
}

fn verify_sealed_file(file: &File) -> anyhow::Result<()> {
    let metadata = file
        .metadata()
        .context("cannot fstat sealed runtime pack")?;
    ensure!(
        metadata.file_type().is_file(),
        "sealed runtime pack descriptor is not a regular file"
    );
    let seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
    ensure!(
        seals >= 0,
        "runtime pack is not a seal-capable memfd: {}",
        std::io::Error::last_os_error()
    );
    let required = libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;
    ensure!(
        seals & required == required,
        "runtime pack memfd is missing immutable seals"
    );
    Ok(())
}

fn sha256_file_handle(file: &File) -> anyhow::Result<String> {
    let before = file.metadata().context("cannot fstat runtime pack")?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0_u8; 8 * 1024 * 1024];
    let mut offset = 0_u64;
    while offset < before.len() {
        let wanted = (before.len() - offset).min(buffer.len() as u64) as usize;
        let count = file
            .read_at(&mut buffer[..wanted], offset)
            .context("cannot hash sealed runtime pack")?;
        ensure!(count > 0, "sealed runtime pack was truncated while hashing");
        digest.update(&buffer[..count]);
        offset += count as u64;
    }
    let after = file.metadata()?;
    ensure!(
        before.dev() == after.dev()
            && before.ino() == after.ino()
            && before.len() == after.len()
            && before.mtime() == after.mtime()
            && before.mtime_nsec() == after.mtime_nsec(),
        "sealed runtime pack identity changed while hashing"
    );
    Ok(hex::encode(digest.finalize()))
}

fn temporary_path(output: &Path) -> PathBuf {
    let mut name = output
        .file_name()
        .map(|value| value.to_os_string())
        .unwrap_or_else(|| "weights.dm05w".into());
    name.push(".tmp");
    output.with_file_name(name)
}

const fn align_up(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment) * alignment
}

#[cfg(test)]
mod tests {
    use std::{
        ffi::CString,
        io::Cursor,
        os::{
            fd::{AsRawFd, FromRawFd},
            unix::{fs::FileExt, fs::symlink},
        },
    };

    use tempfile::TempDir;

    use super::*;

    #[test]
    fn bf16_prefix_pack_requires_all_102_matrices_and_cannot_substitute_fp8_pack() {
        fn pack(prefix_bf16: bool) -> PackedWeights {
            let tensors = expected_runtime_schema(false, prefix_bf16)
                .into_iter()
                .map(|(name, shape)| {
                    let bytes = shape.iter().product::<usize>() as u64 * 2;
                    PackedTensor {
                        name,
                        dtype: PackedDtype::Bf16,
                        shape,
                        offset: 0,
                        bytes,
                    }
                })
                .collect();
            PackedWeights {
                tensors,
                file_bytes: 0,
            }
        }
        let fp8 = pack(false);
        let mut bf16 = pack(true);
        assert_eq!(bf16.tensors.len(), fp8.tensors.len() + 102);
        verify_runtime_schema_record_for_backend(&bf16, false, true).unwrap();
        verify_runtime_schema_record_for_backend(&fp8, false, false).unwrap();
        assert!(verify_runtime_schema_record_for_backend(&fp8, false, true).is_err());
        assert!(verify_runtime_schema_record_for_backend(&bf16, false, false).is_err());
        let gate = bf16
            .tensors
            .iter_mut()
            .find(|t| t.name == "language.layers.0.mlp.gate.weight")
            .unwrap();
        assert_eq!(gate.shape, vec![2560, 10240]);
        gate.shape.reverse();
        assert!(verify_runtime_schema_record_for_backend(&bf16, false, true).is_err());
    }

    #[test]
    fn sealed_file_gate_rejects_paths_and_unsealed_files() {
        let directory = TempDir::new().unwrap();
        let path = directory.path().join("artifact.bin");
        fs::write(&path, b"sealed-snapshot").unwrap();
        let link = directory.path().join("artifact.link");
        symlink(&path, &link).unwrap();
        assert!(sha256_file(&link).is_err());
        assert!(verify_sealed_file(&File::open(&path).unwrap()).is_err());

        let unsealed = test_memfd(b"sealed-snapshot", false);
        assert!(verify_sealed_file(&unsealed).is_err());

        let sealed = test_memfd(b"sealed-snapshot", true);
        verify_sealed_file(&sealed).unwrap();
        assert_eq!(
            sha256_file_handle(&sealed).unwrap(),
            hex::encode(Sha256::digest(b"sealed-snapshot"))
        );

        let pack_path = directory.path().join("small.dm05w");
        let plans = write_snapflow_test_pack(&pack_path);
        let sealed_pack = test_memfd(&fs::read(pack_path).unwrap(), true);
        let inspected = inspect_pack_file(&sealed_pack).unwrap();
        assert_eq!(inspected.tensors.len(), plans.len());
    }

    fn test_memfd(payload: &[u8], sealed: bool) -> File {
        let name = CString::new("dm05-test-pack").unwrap();
        let descriptor = unsafe {
            libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING)
        };
        assert!(descriptor >= 0);
        let file = unsafe { File::from_raw_fd(descriptor) };
        file.set_len(payload.len() as u64).unwrap();
        assert_eq!(file.write_at(payload, 0).unwrap(), payload.len());
        if sealed {
            let required =
                libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;
            assert_eq!(
                unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, required) },
                0
            );
        }
        file
    }

    fn write_snapflow_test_pack(path: &Path) -> Vec<TensorPlan> {
        let mut plans = [
            ("target_time.mlp_in.weight", vec![1024, 1024]),
            ("target_time.mlp_in.bias", vec![1024]),
            ("target_time.mlp_out.weight", vec![1024, 1024]),
            ("target_time.mlp_out.bias", vec![1024]),
        ]
        .into_iter()
        .map(|(name, shape)| TensorPlan {
            name: name.into(),
            bytes: (shape.iter().product::<usize>() * 2) as u64,
            shape,
            transform: Transform::Direct {
                source: format!("model.{name}"),
            },
            offset: 0,
        })
        .collect::<Vec<_>>();
        assign_offsets(&mut plans).unwrap();
        let index = encode_index(&plans).unwrap();
        let mut file = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(path)
            .unwrap();
        write_header(&mut file, plans.len(), index.len()).unwrap();
        file.write_all(&index).unwrap();
        let end = plans.last().map(|plan| plan.offset + plan.bytes).unwrap();
        file.set_len(end).unwrap();
        file.sync_all().unwrap();
        plans
    }

    fn write_snapflow_test_sidecar(
        pack_path: &Path,
        plans: &[TensorPlan],
        checkpoint: &VerifiedSnapflowManifest,
        sampling_mode: &str,
        source_model_sha256: &str,
    ) {
        let sidecar = SidecarManifest {
            format: "dm05-fastinfer-runtime-weights".into(),
            version: FORMAT_VERSION,
            sampling_mode: sampling_mode.into(),
            prefix_mlp_backend: None,
            source_model: "model.safetensors".into(),
            source_config_sha256: "a".repeat(64),
            source_checkpoint_manifest_sha256: Some(checkpoint.sha256.clone()),
            source_model_sha256: Some(source_model_sha256.into()),
            pack_sha256: sha256_file(pack_path).unwrap(),
            pack_bytes: fs::metadata(pack_path).unwrap().len(),
            tensors: plans
                .iter()
                .map(|plan| SidecarTensor {
                    name: plan.name.clone(),
                    dtype: "BF16".into(),
                    shape: plan.shape.clone(),
                    offset: plan.offset,
                    bytes: plan.bytes,
                    transform: "copy_bf16".into(),
                    sources: vec![format!("model.{}", plan.name)],
                    sha256: "c".repeat(64),
                })
                .collect(),
        };
        fs::write(
            pack_path.with_extension("json"),
            serde_json::to_vec_pretty(&sidecar).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn index_round_trip() {
        let mut plans = vec![TensorPlan {
            name: "language.layers.0.attn.qkv.weight".into(),
            shape: vec![2560, 4096],
            transform: Transform::Direct {
                source: "source".into(),
            },
            offset: 4096,
            bytes: 2560 * 4096 * 2,
        }];
        let bytes = encode_index(&plans).unwrap();
        let decoded = decode_index(&bytes, 1).unwrap();
        assert_eq!(decoded[0].name, plans[0].name);
        assert_eq!(decoded[0].shape, plans[0].shape);
        assert_eq!(decoded[0].offset, plans[0].offset);
        assert_eq!(decoded[0].bytes, plans[0].bytes);

        plans[0].offset = 8192;
        assert_ne!(encode_index(&plans).unwrap(), bytes);
    }

    #[test]
    fn exporter_accepts_f32_and_bf16_sources_without_changing_bf16_values() {
        let bf16_bytes = [0x80, 0x3f, 0x00, 0xc0];
        let bf16_tensor = TensorView::new(Dtype::BF16, vec![2], &bf16_bytes).unwrap();
        let mut bf16_output = Cursor::new(Vec::new());
        let mut digest = Sha256::new();
        write_direct(&mut bf16_output, &mut digest, bf16_tensor).unwrap();
        assert_eq!(bf16_output.into_inner(), bf16_bytes);

        let f32_bytes = [1.0_f32, -2.0_f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        let f32_tensor = TensorView::new(Dtype::F32, vec![2], &f32_bytes).unwrap();
        let mut f32_output = Cursor::new(Vec::new());
        let mut digest = Sha256::new();
        write_direct(&mut f32_output, &mut digest, f32_tensor).unwrap();
        assert_eq!(f32_output.into_inner(), bf16_bytes);
    }

    #[test]
    fn exporter_transposes_bf16_sources_exactly() {
        let values = [1.0_f32, 2.0, 3.0, 4.0].map(|value| bf16::from_f32(value).to_bits());
        let bytes = values
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        let tensor = TensorView::new(Dtype::BF16, vec![2, 2], &bytes).unwrap();
        let mut output = Cursor::new(Vec::new());
        let mut digest = Sha256::new();
        write_transpose(&mut output, &mut digest, &[tensor]).unwrap();
        let expected = [values[0], values[2], values[1], values[3]]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        assert_eq!(output.into_inner(), expected);
    }

    #[test]
    fn snapflow_export_adds_exactly_four_target_time_tensors() {
        let mut legacy = Vec::new();
        append_target_time_plans(&mut legacy, false);
        assert!(legacy.is_empty());

        let mut snapflow = Vec::new();
        append_target_time_plans(&mut snapflow, true);
        assert_eq!(snapflow.len(), 4);
        assert_eq!(
            snapflow
                .iter()
                .map(|plan| plan.name.as_str())
                .collect::<Vec<_>>(),
            vec![
                "target_time.mlp_in.weight",
                "target_time.mlp_out.weight",
                "target_time.mlp_in.bias",
                "target_time.mlp_out.bias",
            ]
        );
    }

    #[test]
    fn strict_snapflow_sidecar_binding_rejects_wrong_sampling_mode() {
        let directory = TempDir::new().unwrap();
        let pack_path = directory.path().join("student.dm05w");
        let plans = write_snapflow_test_pack(&pack_path);
        let checkpoint = VerifiedSnapflowManifest {
            public_package: false,
            sha256: "d".repeat(64),
            model_sha256: "e".repeat(64),
            config_sha256: "a".repeat(64),
        };
        write_snapflow_test_sidecar(
            &pack_path,
            &plans,
            &checkpoint,
            "snapflow1",
            &checkpoint.model_sha256,
        );
        verify_test_pack_sidecar(&pack_path, &checkpoint).unwrap();

        write_snapflow_test_sidecar(
            &pack_path,
            &plans,
            &checkpoint,
            "legacy_euler",
            &checkpoint.model_sha256,
        );
        let error = verify_test_pack_sidecar(&pack_path, &checkpoint)
            .unwrap_err()
            .to_string();
        assert!(error.contains("requires a snapflow1 weight pack"));
    }

    #[test]
    fn strict_snapflow_sidecar_binding_rejects_tampered_model_hash() {
        let directory = TempDir::new().unwrap();
        let pack_path = directory.path().join("student.dm05w");
        let plans = write_snapflow_test_pack(&pack_path);
        let checkpoint = VerifiedSnapflowManifest {
            public_package: false,
            sha256: "d".repeat(64),
            model_sha256: "e".repeat(64),
            config_sha256: "a".repeat(64),
        };
        write_snapflow_test_sidecar(
            &pack_path,
            &plans,
            &checkpoint,
            "snapflow1",
            &"f".repeat(64),
        );
        let error = verify_test_pack_sidecar(&pack_path, &checkpoint)
            .unwrap_err()
            .to_string();
        assert!(error.contains("not bound to the verified SnapFlow model"));
    }

    #[test]
    fn strict_snapflow_sidecar_binding_rejects_same_size_payload_tamper() {
        let directory = TempDir::new().unwrap();
        let pack_path = directory.path().join("student.dm05w");
        let plans = write_snapflow_test_pack(&pack_path);
        let checkpoint = VerifiedSnapflowManifest {
            public_package: false,
            sha256: "d".repeat(64),
            model_sha256: "e".repeat(64),
            config_sha256: "a".repeat(64),
        };
        write_snapflow_test_sidecar(
            &pack_path,
            &plans,
            &checkpoint,
            "snapflow1",
            &checkpoint.model_sha256,
        );
        verify_test_pack_sidecar(&pack_path, &checkpoint).unwrap();
        let original_bytes = fs::metadata(&pack_path).unwrap().len();

        let mut file = OpenOptions::new().write(true).open(&pack_path).unwrap();
        file.seek(SeekFrom::Start(plans[0].offset)).unwrap();
        file.write_all(&[1]).unwrap();
        file.sync_all().unwrap();
        assert_eq!(fs::metadata(&pack_path).unwrap().len(), original_bytes);

        let error = verify_test_pack_sidecar(&pack_path, &checkpoint)
            .unwrap_err()
            .to_string();
        assert!(error.contains("weight-pack SHA256 mismatch"));
    }
    #[test]
    fn public_student_rejects_zero_and_nonfinite_loaded_target_time_weights() {
        let d = TempDir::new().unwrap();
        let path = d.path().join("target.dm05w");
        write_snapflow_test_pack(&path);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let pack = inspect_pack_file(&file).unwrap();
        let output = pack
            .tensors
            .iter()
            .find(|t| t.name == "target_time.mlp_out.bias")
            .unwrap();
        let zero = vec![0_u8; 1024 * 1024 * 2];
        for tensor in &pack.tensors {
            file.write_all_at(&zero[..tensor.bytes as usize], tensor.offset)
                .unwrap();
        }
        assert!(
            verify_trained_target_time_pack(&file, &pack)
                .unwrap_err()
                .to_string()
                .contains("nonzero")
        );
        file.write_all_at(&bf16::from_f32(0.1).to_bits().to_le_bytes(), output.offset)
            .unwrap();
        verify_trained_target_time_pack(&file, &pack).unwrap();
        file.write_all_at(&bf16::NAN.to_bits().to_le_bytes(), output.offset)
            .unwrap();
        assert!(
            verify_trained_target_time_pack(&file, &pack)
                .unwrap_err()
                .to_string()
                .contains("finite")
        );
    }
    #[test]
    fn public_student_pack_reads_all_four_actual_source_target_time_tensors() {
        fn source(output: f32, missing: bool) -> Vec<u8> {
            let weight = vec![0_u8; 1024 * 1024 * 2];
            let bias = vec![0_u8; 1024 * 2];
            let mut trained = bias.clone();
            trained[..2].copy_from_slice(&bf16::from_f32(output).to_bits().to_le_bytes());
            let values = crate::model_package::TARGET_KEYS
                .iter()
                .enumerate()
                .filter(|(i, _)| !missing || *i != 0)
                .map(|(i, name)| {
                    let (shape, bytes) = if name.ends_with("weight") {
                        (vec![1024, 1024], weight.as_slice())
                    } else {
                        (
                            vec![1024],
                            if i == 2 {
                                trained.as_slice()
                            } else {
                                bias.as_slice()
                            },
                        )
                    };
                    (*name, TensorView::new(Dtype::BF16, shape, bytes).unwrap())
                });
            safetensors::tensor::serialize(values, None).unwrap()
        }
        for (output, missing, valid) in [
            (0.0, false, false),
            (0.5, false, true),
            (f32::NAN, false, false),
            (0.5, true, false),
        ] {
            let bytes = source(output, missing);
            let tensors = SafeTensors::deserialize(&bytes).unwrap();
            assert_eq!(verify_target_time_source(&tensors, true).is_ok(), valid);
        }
    }
}
