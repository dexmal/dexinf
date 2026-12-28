use std::{fs, path::Path};

use anyhow::{Context, ensure};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::preprocess::{NormStats, PromptBuilder, PromptMetadata, preprocess_image};

#[derive(Debug, Deserialize)]
struct GoldenManifest {
    version: usize,
    oracle: OracleInfo,
    request: GoldenRequest,
    tensors: GoldenTensors,
}

#[derive(Debug, Deserialize)]
struct OracleInfo {
    tokenizer_sha256: String,
    norm_stats_sha256: String,
}

#[derive(Debug, Deserialize)]
struct GoldenRequest {
    prompt: String,
    state: Vec<f32>,
    robot_type: Option<String>,
    control_mode: Option<String>,
    speed: Option<String>,
    image_keys: Vec<String>,
    #[serde(default = "default_add_state")]
    add_state: bool,
    #[serde(default = "default_max_length")]
    max_length: usize,
    image_files: Vec<String>,
    #[serde(default)]
    resized_image_files: Vec<String>,
}

fn default_add_state() -> bool {
    true
}

fn default_max_length() -> usize {
    576
}

#[derive(Debug, Deserialize)]
struct GoldenTensors {
    input_ids: TensorFile,
    attention_mask: TensorFile,
    token_type_ids: TensorFile,
    pixel_values: TensorFile,
    normalized_state: TensorFile,
}

#[derive(Debug, Deserialize)]
struct TensorFile {
    file: String,
    dtype: String,
    shape: Vec<usize>,
    sha256: String,
}

#[derive(Debug)]
pub struct GoldenReport {
    pub prefix_len: usize,
    pub image_values: usize,
    pub max_state_abs_diff: f32,
    pub max_pixel_abs_diff: f32,
}

pub fn verify_python_golden(
    golden_dir: &Path,
    model_dir: &Path,
    norm_stats_path: &Path,
) -> anyhow::Result<GoldenReport> {
    let manifest_path = golden_dir.join("manifest.json");
    let manifest: GoldenManifest = serde_json::from_slice(
        &fs::read(&manifest_path)
            .with_context(|| format!("cannot read {}", manifest_path.display()))?,
    )
    .with_context(|| format!("invalid golden manifest {}", manifest_path.display()))?;
    ensure!(
        manifest.version == 1,
        "unsupported golden version {}",
        manifest.version
    );

    let tokenizer_path = model_dir.join("tokenizer.json");
    ensure_sha256(&tokenizer_path, &manifest.oracle.tokenizer_sha256)?;
    ensure_sha256(norm_stats_path, &manifest.oracle.norm_stats_sha256)?;
    validate_tensor_file(golden_dir, &manifest.tensors.input_ids, "<i8")?;
    validate_tensor_file(golden_dir, &manifest.tensors.attention_mask, "<i8")?;
    validate_tensor_file(golden_dir, &manifest.tensors.token_type_ids, "<i8")?;
    validate_tensor_file(golden_dir, &manifest.tensors.pixel_values, "<f4")?;
    validate_tensor_file(golden_dir, &manifest.tensors.normalized_state, "<f4")?;

    let stats = NormStats::load(norm_stats_path)?;
    let normalized_state = stats.normalize_state(&manifest.request.state)?;
    let expected_state = read_f32(golden_dir, &manifest.tensors.normalized_state)?;
    let max_state_abs_diff = max_abs_diff(&normalized_state, &expected_state)?;
    ensure!(
        max_state_abs_diff <= 2.0e-6,
        "normalized state differs from Python: max abs diff {max_state_abs_diff}"
    );

    let builder = PromptBuilder::load(
        &tokenizer_path,
        manifest.request.max_length,
        manifest.request.image_keys.clone(),
        manifest.request.add_state,
    )?;
    let prompt = builder.tokenize(
        &manifest.request.prompt,
        &normalized_state,
        PromptMetadata {
            robot_type: manifest.request.robot_type.as_deref(),
            control_mode: manifest.request.control_mode.as_deref(),
            speed: manifest.request.speed.as_deref(),
        },
    )?;
    ensure_eq_i64(
        "input_ids",
        &prompt.input_ids,
        &read_i64(golden_dir, &manifest.tensors.input_ids)?,
    )?;
    ensure_eq_i64(
        "attention_mask",
        &prompt.attention_mask,
        &read_i64(golden_dir, &manifest.tensors.attention_mask)?,
    )?;
    ensure_eq_i64(
        "token_type_ids",
        &prompt.token_type_ids,
        &read_i64(golden_dir, &manifest.tensors.token_type_ids)?,
    )?;

    ensure!(
        manifest.request.image_files.len() == manifest.request.image_keys.len(),
        "golden image file/key counts differ"
    );
    let mut actual_pixels = Vec::new();
    for image_file in &manifest.request.image_files {
        let path = golden_dir.join(image_file);
        let encoded = fs::read(&path)
            .with_context(|| format!("cannot read golden image {}", path.display()))?;
        actual_pixels.extend(preprocess_image(&encoded)?.values);
    }
    let expected_pixels = read_f32(golden_dir, &manifest.tensors.pixel_values)?;
    let pixel_diff = diff_stats(&actual_pixels, &expected_pixels)?;
    let max_pixel_abs_diff = pixel_diff.max_abs_diff;
    ensure!(
        max_pixel_abs_diff <= 1.0e-6,
        "pixel preprocessing differs from Python: max abs diff {} at index {} (Rust {}, Python {}), RMSE {}, values over 1/255: {}/{}; Python resized images: {:?}",
        pixel_diff.max_abs_diff,
        pixel_diff.max_index,
        pixel_diff.actual_at_max,
        pixel_diff.expected_at_max,
        pixel_diff.rmse,
        pixel_diff.over_one_u8,
        actual_pixels.len(),
        manifest.request.resized_image_files,
    );

    Ok(GoldenReport {
        prefix_len: prompt.input_ids.len(),
        image_values: actual_pixels.len(),
        max_state_abs_diff,
        max_pixel_abs_diff,
    })
}

fn validate_tensor_file(dir: &Path, tensor: &TensorFile, dtype: &str) -> anyhow::Result<()> {
    ensure!(
        tensor.dtype == dtype,
        "{} has dtype {}, expected {dtype}",
        tensor.file,
        tensor.dtype
    );
    ensure!(
        !tensor.shape.is_empty(),
        "{} has an empty shape",
        tensor.file
    );
    ensure_sha256(&dir.join(&tensor.file), &tensor.sha256)
}

fn ensure_sha256(path: &Path, expected: &str) -> anyhow::Result<()> {
    let value = fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    let actual = hex::encode(Sha256::digest(&value));
    ensure!(
        actual == expected,
        "SHA-256 mismatch for {}: expected {expected}, got {actual}",
        path.display()
    );
    Ok(())
}

fn read_i64(dir: &Path, tensor: &TensorFile) -> anyhow::Result<Vec<i64>> {
    let bytes = fs::read(dir.join(&tensor.file))?;
    ensure!(
        bytes.len().is_multiple_of(8),
        "{} byte length is not divisible by 8",
        tensor.file
    );
    Ok(bytes
        .chunks_exact(8)
        .map(|chunk| i64::from_le_bytes(chunk.try_into().expect("eight-byte chunk")))
        .collect())
}

fn read_f32(dir: &Path, tensor: &TensorFile) -> anyhow::Result<Vec<f32>> {
    let bytes = fs::read(dir.join(&tensor.file))?;
    ensure!(
        bytes.len().is_multiple_of(4),
        "{} byte length is not divisible by 4",
        tensor.file
    );
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("four-byte chunk")))
        .collect())
}

fn ensure_eq_i64(label: &str, actual: &[i64], expected: &[i64]) -> anyhow::Result<()> {
    ensure!(
        actual.len() == expected.len(),
        "{label} length differs: Rust {}, Python {}",
        actual.len(),
        expected.len()
    );
    if let Some((index, (&left, &right))) = actual
        .iter()
        .zip(expected)
        .enumerate()
        .find(|(_, (left, right))| left != right)
    {
        anyhow::bail!("{label} differs at index {index}: Rust {left}, Python {right}");
    }
    Ok(())
}

fn max_abs_diff(actual: &[f32], expected: &[f32]) -> anyhow::Result<f32> {
    ensure!(
        actual.len() == expected.len(),
        "tensor lengths differ: Rust {}, Python {}",
        actual.len(),
        expected.len()
    );
    Ok(actual
        .iter()
        .zip(expected)
        .map(|(&left, &right)| (left - right).abs())
        .fold(0.0_f32, f32::max))
}

#[derive(Debug)]
struct DiffStats {
    max_abs_diff: f32,
    max_index: usize,
    actual_at_max: f32,
    expected_at_max: f32,
    rmse: f64,
    over_one_u8: usize,
}

fn diff_stats(actual: &[f32], expected: &[f32]) -> anyhow::Result<DiffStats> {
    ensure!(
        actual.len() == expected.len(),
        "tensor lengths differ: Rust {}, Python {}",
        actual.len(),
        expected.len()
    );
    let mut max_abs_diff = 0.0_f32;
    let mut max_index = 0;
    let mut squared_error = 0.0_f64;
    let mut over_one_u8 = 0;
    for (index, (&left, &right)) in actual.iter().zip(expected).enumerate() {
        let difference = (left - right).abs();
        if difference > max_abs_diff {
            max_abs_diff = difference;
            max_index = index;
        }
        squared_error += f64::from(difference).powi(2);
        over_one_u8 += usize::from(difference > (2.0 / 255.0 + f32::EPSILON));
    }
    Ok(DiffStats {
        max_abs_diff,
        max_index,
        actual_at_max: actual[max_index],
        expected_at_max: expected[max_index],
        rmse: (squared_error / actual.len() as f64).sqrt(),
        over_one_u8,
    })
}
