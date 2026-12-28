//! DM05 model, plan and artifact semantics.
use crate::bundle::{Bundle, valid_sha};
use anyhow::{Context, ensure};
use dm05_fastinfer::FastInferConfig;
use serde_json::Value;
use std::path::PathBuf;

pub fn config(bundle: &Bundle) -> anyhow::Result<FastInferConfig> {
    let thor_fp8 = bundle.string("/plan")? == "thor_fp8";
    if thor_fp8 && !bundle.candidate {
        bundle.verify_mode_parity("thorFP8")?;
    }
    ensure!(
        !thor_fp8 || bundle.string("/target/name")? == "nvidia/thor",
        "thorFP8 requires a Thor bundle"
    );
    ensure!(
        bundle.string("/family")? == "dm05",
        "this binary only contains the DM05 adapter"
    );
    ensure!(
        matches!(bundle.string("/plan")?, "bf16_mixed" | "thor_fp8"),
        "unsupported native execution plan; no Python fallback is used"
    );
    let target = validate_target(bundle)?;
    // Retiring the Thor overlay must not change non-Thor BF16 configuration loading.
    ensure!(
        bundle.string("/target/name")? != "nvidia/thor"
            || bundle.manifest.pointer("/runtime/dm05/thorFP8").is_none(),
        "legacy Thor overlay is unsupported; rebuild with --plan thor_fp8 --target nvidia/thor"
    );
    // Public students require a separately validated target-time-aware adapter.
    ensure!(
        !matches!(
            bundle.string("/model_id")?,
            "dm05flash-libero" | "dm05flash-robotwin2"
        ),
        "public DM05 model adapter is not yet implemented in this native backend; historical LIBERO execution is not public-model validation"
    );
    let name = bundle.string("/runtime/dm05/config")?;
    let raw = bundle.read_file(name)?;
    let source = std::str::from_utf8(&raw)?;
    let raw_config: toml::Value = toml::from_str(source)?;
    ensure!(
        raw_config
            .as_table()
            .is_some_and(|table| !table.keys().any(|key| key.starts_with("prefix_mlp_"))),
        "runtime config contains removed Prefix MLP backend options"
    );
    let mut config: FastInferConfig = toml::from_str(source)?;
    config.robot_prompt_label = dm05_fastinfer::preprocess::model_robot_prompt_label(
        bundle.string("/model_id")?,
        &bundle.manifest["definition"],
    )?;
    ensure!(
        config.thor_fp8 == thor_fp8,
        "runtime config and bundle plan thorFP8 mode differ"
    );
    ensure!(
        thor_fp8 || config.thor_fp8_weight_pack.is_none(),
        "BF16 execution must not consume Thor quantized weights"
    );
    let file_path = |path: &mut PathBuf| -> anyhow::Result<String> {
        let name = path.to_str().context("non-UTF8 bundle role")?.to_owned();
        *path = bundle.file(&name)?;
        Ok(bundle.files[&name].sha256.clone())
    };
    let model_dir = config
        .model_dir
        .to_str()
        .context("invalid model_dir")?
        .to_owned();
    config.model_dir = bundle.resolve(&model_dir)?;
    for (filename, hash) in [
        ("config.json", &mut config.model_config_sha256),
        ("norm_stats.json", &mut config.norm_stats_sha256),
        ("tokenizer.json", &mut config.tokenizer_sha256),
    ] {
        let path = format!("{model_dir}/{filename}");
        bundle.file(&path)?;
        *hash = Some(bundle.files[&path].sha256.clone());
    }
    if let Some(source_hash) = bundle
        .manifest
        .pointer("/source/files/model.safetensors/sha256")
        .and_then(Value::as_str)
    {
        ensure!(valid_sha(source_hash), "invalid source weight SHA256");
        config.source_model_sha256 = Some(source_hash.to_owned());
    }
    config.weight_pack_sha256 = Some(file_path(&mut config.weight_pack)?);
    config.vision_engine_sha256 = Some(file_path(&mut config.vision_engine)?);
    if thor_fp8 {
        let path = config
            .thor_fp8_weight_pack
            .as_mut()
            .context("thorFP8 weight pack missing")?;
        config.thor_fp8_weight_pack_sha256 = Some(file_path(path)?);
        let proof_path = bundle.string("/runtime/dm05/weights_verification")?;
        let proof = crate::strict_json::from_slice(&bundle.read_file(proof_path)?)?;
        ensure!(
            proof["format"] == "dm05_thor_fp8"
                && proof["version"] == 1
                && proof["weight_profile_id"] == "dm05-thor-quantized-weights-v1"
                && proof["suffix_length"].as_u64() == Some(config.chunk_size as u64)
                && proof["cuda_capability"] == serde_json::json!([11, 0])
                && proof["source_model_sha256"].as_str() == config.source_model_sha256.as_deref()
                && proof["source_config_sha256"].as_str() == config.model_config_sha256.as_deref()
                && proof["pack_sha256"].as_str() == config.thor_fp8_weight_pack_sha256.as_deref()
                && proof["pack_bytes"].as_u64() == Some(std::fs::metadata(path)?.len()),
            "thorFP8 weight proof does not bind the selected source, profile and pack"
        );
    }
    let proof_path = bundle.string("/runtime/dm05/vision_verification")?;
    let proof = crate::strict_json::from_slice(&bundle.read_file(proof_path)?)?;
    let metadata = &proof["build_metadata"];
    ensure!(
        proof["schema"] == "dexinfer.vision.v1"
            && proof["source_model_sha256"].as_str()
                == Some(bundle.string("/source/model_sha256")?)
            && proof["num_images"].as_u64() == Some(config.image_keys.len() as u64)
            && proof["sha256"].as_str() == config.vision_engine_sha256.as_deref()
            && proof["size_bytes"].as_u64()
                == Some(std::fs::metadata(&config.vision_engine)?.len()),
        "BF16 vision proof is not bound to the source identity, image count and engine bytes"
    );
    ensure!(
        metadata["gpu_name"].as_str() == target.gpu_name.as_deref()
            && metadata["compute_capability"] == serde_json::json!(target.compute_capability)
            && metadata["gpu_multiprocessors"].as_u64()
                == target.gpu_multiprocessors.map(u64::from),
        "BF16 vision build target differs from the supported native target"
    );
    for field in ["tensorrt", "cuda"] {
        ensure!(
            metadata[field].as_str().is_some_and(|v| !v.is_empty()),
            "vision build metadata missing {field}"
        );
    }
    if let Some(expected) = bundle.manifest.pointer("/target/expected_metadata") {
        for field in [
            "tensorrt",
            "cuda",
            "gpu_name",
            "compute_capability",
            "gpu_multiprocessors",
        ] {
            if let Some(value) = expected.get(field) {
                ensure!(
                    metadata[field] == *value,
                    "vision build and bundle target differ at {field}"
                );
            }
        }
    }
    config.runtime_build_metadata = Some(metadata.clone());
    if bundle.string("/model_id")? == "dm05-libero" {
        ensure!(
            config.image_keys == ["agentview_image", "robot0_eye_in_hand_image"]
                && config.output_action_dim == 7
                && config.chunk_size == 10
                && !config.add_state,
            "public LIBERO requires its exact observation contract"
        );
    }
    if bundle.string("/model_id")? == "dm05-robotwin2" {
        ensure!(
            config.image_keys == ["head_camera_rgb", "left_camera_rgb", "right_camera_rgb"]
                && config.chunk_size == 50
                && config.output_action_dim == 14
                && config.add_state
                && config.tokenizer_max_length == 1024
                && config
                    .prefix_buckets
                    .iter()
                    .all(|v| [896, 1024].contains(v)),
            "public RoboTwin2 requires its exact three-camera, state-token and absolute-qpos contract"
        );
    }
    if let Some(path) = &mut config.diffusion_noise_bf16 {
        config.diffusion_noise_sha256 = Some(file_path(path)?);
    }
    if config.sampling_mode == dm05_fastinfer::SamplingMode::Snapflow1 {
        if let Some(role) = bundle.manifest.pointer("/runtime/dm05/checkpoint_manifest") {
            let relative = role.as_str().context("invalid checkpoint_manifest role")?;
            ensure!(
                relative == format!("{model_dir}/manifest.json"),
                "public student manifest must retain its original model-relative filename"
            );
            let manifest = crate::strict_json::from_slice(&bundle.read_file(relative)?)?;
            ensure!(
                manifest["kind"] == "model_package"
                    && manifest["variant"] == "snapflow1"
                    && manifest["model_id"].as_str() == Some(bundle.string("/model_id")?),
                "student package identity differs from execution bundle"
            );
            for (name, record) in manifest["files"]
                .as_object()
                .context("missing student files")?
            {
                if name == "model.safetensors" {
                    ensure!(
                        record["sha256"].as_str() == config.source_model_sha256.as_deref()
                            && record["size_bytes"]
                                == bundle.manifest["source"]["files"]["model.safetensors"]["size_bytes"],
                        "student weight identity differs from source"
                    );
                    continue;
                }
                let file = format!("{model_dir}/{name}");
                bundle.file(&file)?;
                ensure!(
                    record["sha256"] == bundle.files[&file].sha256
                        && record["size_bytes"].as_u64() == Some(bundle.files[&file].size_bytes),
                    "student metadata differs from package at {name}"
                );
            }
            config.checkpoint_manifest = Some(bundle.file(relative)?);
            config.checkpoint_manifest_sha256 = Some(bundle.files[relative].sha256.clone());
        } else {
            ensure!(
                !matches!(
                    bundle.string("/model_id")?,
                    "dm05-libero" | "dm05-robotwin2"
                ),
                "public student requires its model_package manifest role"
            );
            let checkpoint = format!("{model_dir}/dm05_checkpoint_manifest.json");
            bundle.file(&checkpoint)?;
            config.checkpoint_manifest_sha256 = Some(bundle.files[&checkpoint].sha256.clone());
            bundle.file(&format!("{model_dir}/_SUCCESS"))?;
        }
    }
    if config.source_model_sha256.is_some()
        || config.sampling_mode == dm05_fastinfer::SamplingMode::Snapflow1
    {
        let relative = config
            .weight_pack
            .strip_prefix(&bundle.root)?
            .with_extension("json");
        let name = relative.to_str().context("invalid sidecar path")?;
        bundle.file(name)?;
        config.weight_pack_sidecar_sha256 = Some(bundle.files[name].sha256.clone());
    }
    ensure!(
        bundle.string("/variant")?
            == match config.sampling_mode {
                dm05_fastinfer::SamplingMode::LegacyEuler => "base",
                dm05_fastinfer::SamplingMode::Snapflow1 => "snapflow1",
            },
        "bundle variant and DM05 sampling disagree"
    );
    config.validate_paths()?;
    Ok(config)
}

pub(crate) fn validate_target(
    bundle: &Bundle,
) -> anyhow::Result<&'static dexinf_core::target::Target> {
    ensure!(
        matches!(
            bundle.string("/target/name")?,
            "nvidia/rtx4090d" | "nvidia/thor"
        ),
        "this binary only contains the historical SM89 target; rebuild and validate other targets"
    );
    let target = dexinf_core::target::lookup(bundle.string("/target/name")?)?;
    // Historical DM05 manifests omit flat CC. Every supplied flat/nested
    // declaration must nevertheless match the selected physical product.
    target.require_declared_compute_capabilities(&bundle.manifest["target"])?;
    Ok(target)
}
