//! Verify the PI0.5 artifact contract without creating a native model.
use crate::bundle::Bundle;
use anyhow::{Context, ensure};
use dexinf_model_pi05::config::{
    Assets, PrefixTrtAssets, SamplingMode, TextGeometry, TrtAssets, VisionTrtAssets,
};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, path::Path};

pub fn validate(bundle: &Bundle) -> anyhow::Result<Assets> {
    ensure!(
        bundle.string("/family")? == "pi05" && bundle.string("/model_id")? == "pi05-libero",
        "Only the pinned PI0.5 LIBERO adapter is supported"
    );
    let sampling = bundle
        .manifest
        .pointer("/runtime/pi05/sampling")
        .map(|value| -> anyhow::Result<SamplingMode> {
            let value = value
                .as_object()
                .context("PI0.5 sampling must be an object")?;
            let keys = value.keys().map(String::as_str).collect::<BTreeSet<_>>();
            ensure!(
                keys == BTreeSet::from([
                    "schema_version",
                    "mode",
                    "diffusion_steps",
                    "current_time",
                    "target_time",
                    "velocity_clip",
                    "internal_action_dim",
                    "update",
                ]) && value["schema_version"] == 1
                    && value["internal_action_dim"] == 32
                    && value["current_time"] == 1.0,
                "PI0.5 sampling schema differs"
            );
            Ok(
                match value["mode"]
                    .as_str()
                    .context("PI0.5 sampling mode missing")?
                {
                    "legacy_euler_t10" => {
                        ensure!(
                            value["diffusion_steps"] == 10
                                && value["target_time"].is_null()
                                && value["velocity_clip"].is_null()
                                && value["update"] == "fp32_separate_mul_add",
                            "PI0.5 legacy T10 sampling differs"
                        );
                        SamplingMode::LegacyEulerT10
                    }
                    "raw_euler_n1" => {
                        ensure!(
                            value["diffusion_steps"] == 1
                                && value["target_time"].is_null()
                                && value["velocity_clip"].is_null()
                                && value["update"] == "fp32_separate_mul_add",
                            "PI0.5 raw N1 sampling differs"
                        );
                        SamplingMode::RawEulerN1
                    }
                    "raw_euler_steps" => {
                        let steps = value["diffusion_steps"]
                            .as_u64()
                            .context("PI0.5 raw Euler steps must be an integer")?;
                        ensure!(
                            (1..=10).contains(&steps)
                                && value["target_time"].is_null()
                                && value["velocity_clip"].is_null()
                                && value["update"] == "fp32_separate_mul_add",
                            "PI0.5 raw Euler steps sampling differs"
                        );
                        SamplingMode::RawEulerSteps(steps as u32)
                    }
                    "snapflow1" => {
                        ensure!(
                            value["diffusion_steps"] == 1
                                && value["target_time"] == 0.0
                                && value["velocity_clip"] == 20.0
                                && value["update"] == "fp32_clamp_then_subtract",
                            "PI0.5 SnapFlow sampling differs"
                        );
                        SamplingMode::Snapflow1
                    }
                    _ => anyhow::bail!("Unsupported PI0.5 sampling mode"),
                },
            )
        })
        .transpose()?;
    ensure!(
        matches!(
            (bundle.string("/variant")?, sampling),
            (
                "base",
                None | Some(
                    SamplingMode::LegacyEulerT10
                        | SamplingMode::RawEulerN1
                        | SamplingMode::RawEulerSteps(_)
                )
            ) | ("snapflow1", Some(SamplingMode::Snapflow1))
        ),
        "PI0.5 variant/sampling contract differs"
    );
    let execution_plan = bundle.string("/plan")?;
    ensure!(
        matches!(
            execution_plan,
            "thor_fp8_device_kv_full_graph"
                | "bf16_device_kv_full_graph"
                | "bf16_device_kv_full_graph_vision_fp16_trt"
                | "bf16_device_kv_full_graph_prefix_fp8_trt"
                | "bf16_device_kv_full_graph_vision_fp16_trt_prefix_fp8_trt"
        ),
        "Unsupported PI0.5 execution plan"
    );
    let target_name = bundle.string("/target/name")?;
    let target_compute_capability = bundle.string("/target/compute_capability")?;
    let expected_cuda_target = verify_native_target(bundle)?.cuda_arch.as_str();
    let role = |key: &str| -> anyhow::Result<std::path::PathBuf> {
        bundle.file(bundle.string(&format!("/runtime/pi05/{key}"))?)
    };
    let weights_key = bundle.string("/runtime/pi05/weights")?;
    let weights_sha256 = bundle
        .files
        .get(weights_key)
        .context("PI0.5 weights missing from bundle")?
        .sha256
        .clone();
    let mut accelerator_effective_sha256 = bundle
        .string("/source/effective_weight_sha256")?
        .to_string();
    let mut calibration_weights_sha256 = weights_sha256.clone();
    if sampling == Some(SamplingMode::Snapflow1) {
        const STUDENT_SOURCE_SHA256: &str =
            "65a8865299389925c1af21924c6b1aa48911ac9f3a006994825c696fba21330b";
        const CHECKPOINT_MANIFEST_SHA256: &str =
            "a113e2a4e18038e6d272f822fc5919bdbdcab74921542c64ff41749c0b2ed297";
        const CHECKPOINT_CANONICAL_SHA256: &str =
            "c73df03cc822bcf1154a5b8a19e8df15e6871281fe59b5a20d149c3f03eb540f";
        const STUDENT_WEIGHTS_SHA256: &str =
            "9d100ea3d4908d8bb476a5665f7570ffac5ffd28b42d350b7ca7406650312462";
        const STUDENT_EFFECTIVE_SHA256: &str =
            "cc27a850c986c3dfbb26864fee70f87334181f80bae8368629bc3ade67d98699";
        const PREFIX_INVENTORY_SHA256: &str =
            "07ea9aefef0d80e45c8573c577b93e492a406dc1ae33c42590a678b94809e2f0";
        const PREFIX_EXPANSIONS_SHA256: &str =
            "ac51002394c0b1d884ab5dcbfefa8bc04314cd3479802f24cd9b70e57a2cc318";
        const BASE_WEIGHTS_SHA256: &str =
            "edbff781e4e9a2cdbac3298b50edefe091531840be228fdb1f8672aed29dd029";
        const BASE_EFFECTIVE_SHA256: &str =
            "0b82fd6244e6c8ec0ce55fb9e8d5d0e0842d4f634b3c124e22347015f1960e6f";
        let candidate: serde_json::Value = crate::strict_json::from_slice(
            &bundle.read_file("provenance/candidate-manifest.json")?,
        )?;
        let checkpoint_role = bundle.string("/runtime/pi05/checkpoint_manifest")?;
        let verification_role = bundle.string("/runtime/pi05/student_verification")?;
        let checkpoint_bytes = bundle.read_file(checkpoint_role)?;
        let checkpoint: serde_json::Value = crate::strict_json::from_slice(&checkpoint_bytes)?;
        let verification: serde_json::Value =
            crate::strict_json::from_slice(&bundle.read_file(verification_role)?)?;
        let proof = verification["frozen_prefix_proof"]
            .as_object()
            .context("PI0.5 student prefix proof missing")?;
        let proof_keys = proof.keys().map(String::as_str).collect::<BTreeSet<_>>();
        ensure!(
            proof_keys
                == BTreeSet::from([
                    "schema_version",
                    "scope",
                    "tensor_count",
                    "tensor_inventory_sha256",
                    "tensors",
                    "exact_byte_tensor_count",
                    "exact_bf16_to_fp32_tensor_count",
                    "exact_bf16_to_fp32_names_sha256",
                    "base_weights_sha256",
                    "base_effective_weight_sha256",
                ]),
            "PI0.5 student prefix proof fields differ"
        );
        let proof_tensors = proof["tensors"]
            .as_array()
            .context("PI0.5 student prefix tensor proof missing")?;
        let valid_sha = |value: &serde_json::Value| {
            value.as_str().is_some_and(|text| {
                text.len() == 64 && text.bytes().all(|byte| byte.is_ascii_hexdigit())
            })
        };
        let checkpoint_canonical_sha256 = hex::encode(Sha256::digest(&checkpoint_bytes));
        ensure!(
            candidate["model_variant"] == "snapflow1"
                && candidate["sampling"] == bundle.manifest["runtime"]["pi05"]["sampling"]
                && candidate["checkpoint_manifest"] == checkpoint
                && candidate["source_model_sha256"] == bundle.manifest["source"]["model_sha256"]
                && candidate["effective_weight_sha256"]
                    == bundle.manifest["source"]["effective_weight_sha256"]
                && candidate["files"]["model/weights.safetensors"]["sha256"] == weights_sha256
                && weights_sha256 == STUDENT_WEIGHTS_SHA256
                && candidate["effective_weight_sha256"] == STUDENT_EFFECTIVE_SHA256
                && verification["source_weights_record"]["sha256"] == STUDENT_SOURCE_SHA256
                && verification["checkpoint_manifest_record"]["sha256"]
                    == CHECKPOINT_MANIFEST_SHA256
                && verification["checkpoint_manifest_record"]["size_bytes"] == 5245
                && checkpoint_canonical_sha256 == CHECKPOINT_CANONICAL_SHA256
                && verification
                    .as_object()
                    .is_some_and(|value| value.len() == 7)
                && verification["schema_version"] == 1
                && verification["sampling"] == candidate["sampling"]
                && verification["source_weights_record"] == candidate["source_weights_record"]
                && verification["checkpoint_manifest_record"]
                    == candidate["checkpoint_manifest_record"]
                && verification["target_time"] == candidate["target_time"]
                && verification["dtype_counts"] == candidate["dtype_counts"]
                && verification["frozen_prefix_proof"] == candidate["frozen_prefix_proof"]
                && verification["frozen_prefix_proof"]
                    == bundle.manifest["source"]["frozen_prefix_proof"]
                && checkpoint["schema_version"] == 1
                && checkpoint["family"] == "pi05"
                && checkpoint["kind"] == "snapflow_student"
                && checkpoint["sampling"] == "snapflow1"
                && checkpoint["optimizer_step"] == 30000
                && checkpoint["weights_sha256"] == verification["source_weights_record"]["sha256"]
                && checkpoint["definition"]["internal_action_dim"] == 32
                && checkpoint["definition"]["chunk_size"] == 10
                && checkpoint["recipe"]["velocity_clip"] == 20.0
                && proof["schema_version"] == 1
                && proof["scope"] == "pi05-snapflow-frozen-prefix-full-tensor-identity"
                && proof["tensor_count"] == 603
                && proof["exact_byte_tensor_count"] == 563
                && proof["exact_bf16_to_fp32_tensor_count"] == 40
                && proof_tensors.len() == 603
                && proof["tensor_inventory_sha256"] == PREFIX_INVENTORY_SHA256
                && proof["exact_bf16_to_fp32_names_sha256"] == PREFIX_EXPANSIONS_SHA256
                && proof["base_weights_sha256"] == BASE_WEIGHTS_SHA256
                && proof["base_effective_weight_sha256"] == BASE_EFFECTIVE_SHA256,
            "PI0.5 student checkpoint/prefix proof differs"
        );
        let mut names = BTreeSet::new();
        let mut exact = 0_usize;
        let mut expanded = 0_usize;
        for tensor in proof_tensors {
            let tensor = tensor
                .as_object()
                .context("PI0.5 prefix proof tensor must be an object")?;
            let tensor_keys = tensor.keys().map(String::as_str).collect::<BTreeSet<_>>();
            ensure!(
                tensor_keys
                    == BTreeSet::from([
                        "name",
                        "student_dtype",
                        "base_dtype",
                        "shape",
                        "comparison",
                        "semantic_sha256",
                    ]),
                "PI0.5 prefix proof tensor fields differ"
            );
            let name = tensor["name"]
                .as_str()
                .context("PI0.5 prefix proof tensor name missing")?;
            ensure!(
                name.starts_with("paligemma_with_expert.paligemma.")
                    && names.insert(name)
                    && tensor["shape"]
                        .as_array()
                        .is_some_and(|shape| !shape.is_empty())
                    && valid_sha(&tensor["semantic_sha256"]),
                "PI0.5 prefix proof tensor differs"
            );
            match tensor["comparison"].as_str() {
                Some("identical_bytes") => {
                    ensure!(
                        tensor["student_dtype"] == tensor["base_dtype"]
                            && matches!(tensor["student_dtype"].as_str(), Some("BF16" | "F32")),
                        "PI0.5 prefix byte proof dtype differs"
                    );
                    exact += 1;
                }
                Some("exact_bf16_to_fp32_expansion") => {
                    ensure!(
                        tensor["student_dtype"] == "F32" && tensor["base_dtype"] == "BF16",
                        "PI0.5 prefix expansion proof dtype differs"
                    );
                    expanded += 1;
                }
                _ => anyhow::bail!("PI0.5 prefix proof comparison differs"),
            }
        }
        ensure!(
            (exact, expanded) == (563, 40),
            "PI0.5 prefix proof comparison counts differ"
        );
        let tensor_inventory_sha256 =
            hex::encode(Sha256::digest(serde_json::to_vec(proof_tensors)?));
        ensure!(
            tensor_inventory_sha256 == PREFIX_INVENTORY_SHA256,
            "PI0.5 prefix proof inventory digest differs"
        );
        accelerator_effective_sha256 = proof["base_effective_weight_sha256"]
            .as_str()
            .unwrap()
            .to_string();
        calibration_weights_sha256 = proof["base_weights_sha256"].as_str().unwrap().to_string();
    }
    let norm_key = bundle.string("/runtime/pi05/norm_stats")?;
    let text_geometry = bundle
        .manifest
        .pointer("/runtime/pi05/text_geometry")
        .map(|value| -> anyhow::Result<_> {
            let value = value
                .as_object()
                .context("PI0.5 text geometry must be an object")?;
            ensure!(
                value.len() == 5,
                "PI0.5 text geometry contains unknown fields"
            );
            let number = |key: &str| -> anyhow::Result<usize> {
                Ok(value
                    .get(key)
                    .and_then(|item| item.as_u64())
                    .with_context(|| format!("PI0.5 text geometry missing {key}"))?
                    as usize)
            };
            let result = TextGeometry {
                input_text_slots: number("input_text_slots")?,
                physical_text_slots: number("physical_text_slots")?,
                max_valid_text_tokens: number("max_valid_text_tokens")?,
                prefix_tokens: number("prefix_tokens")?,
                oversize_behavior: value
                    .get("oversize_behavior")
                    .and_then(|item| item.as_str())
                    .context("PI0.5 text geometry missing oversize_behavior")?
                    .to_string(),
            };
            ensure!(
                result.input_text_slots == 200
                    && result.oversize_behavior == "reject"
                    && matches!(
                        (
                            result.prefix_tokens,
                            result.physical_text_slots,
                            result.max_valid_text_tokens
                        ),
                        (544, 32, 32) | (712 | 968, 200, 200)
                    ),
                "Unsupported PI0.5 text geometry"
            );
            Ok(result)
        })
        .transpose()?;
    let thor = super::thor::validate(bundle)?;
    let trt = if let Some(value) = bundle.manifest.pointer("/runtime/pi05/accelerators") {
        let accelerators = value
            .as_object()
            .context("PI0.5 accelerators must be an object")?;
        ensure!(
            !accelerators.is_empty()
                && accelerators
                    .keys()
                    .all(|key| matches!(key.as_str(), "vision_trt" | "prefix_trt")),
            "PI0.5 accelerator contract differs"
        );
        let mut provider = None;
        let mut provider_sha256 = None;
        for entry in accelerators.values() {
            let name = entry["provider"]
                .as_str()
                .context("PI0.5 TRT provider role missing")?;
            let path = bundle.file(name)?;
            let record = bundle
                .files
                .get(name)
                .context("PI0.5 TRT provider is not indexed")?;
            ensure!(
                provider.as_ref().is_none_or(|value| value == &path),
                "PI0.5 accelerators require different TRT providers"
            );
            provider = Some(path);
            provider_sha256 = Some(record.sha256.clone());
        }
        let vision = accelerators
            .get("vision_trt")
            .map(|entry| -> anyhow::Result<_> {
                let role = |key: &str| -> anyhow::Result<std::path::PathBuf> {
                    let name = entry[key]
                        .as_str()
                        .context("PI0.5 vision TRT role missing")?;
                    bundle.file(name)
                };
                let prefix_tokens = entry["prefix_tokens"]
                    .as_u64()
                    .context("PI0.5 vision TRT geometry missing")?
                    as usize;
                ensure!(
                    matches!(prefix_tokens, 544 | 712 | 968),
                    "Unsupported PI0.5 TRT geometry"
                );
                let provenance_name = entry["provenance"]
                    .as_str()
                    .context("PI0.5 vision TRT provenance missing")?;
                let provenance: serde_json::Value =
                    crate::strict_json::from_slice(&bundle.read_file(provenance_name)?)?;
                let helper_name = entry["helper"]
                    .as_str()
                    .context("PI0.5 vision TRT helper missing")?;
                let engine_name = entry["engine"]
                    .as_str()
                    .context("PI0.5 vision TRT engine missing")?;
                let helper = role("helper")?;
                let engine = role("engine")?;
                let helper_record = bundle
                    .files
                    .get(helper_name)
                    .context("PI0.5 vision TRT helper is not indexed")?;
                let engine_record = bundle
                    .files
                    .get(engine_name)
                    .context("PI0.5 vision TRT engine is not indexed")?;
                let vision_name = bundle.string("/runtime/pi05/vision")?;
                let vision_record = bundle
                    .files
                    .get(vision_name)
                    .context("PI0.5 vision asset is not indexed")?;
                ensure!(
                    provenance["schema_version"] == 1
                        && provenance["kind"] == "pi05-vision-trt-provenance"
                        && provenance["quality_claim"] == false
                        && provenance["precision"] == "fp16"
                        && provenance["prefix_tokens"].as_u64() == Some(prefix_tokens as u64)
                        && provenance["source_model_sha256"].as_str()
                            == Some(bundle.string("/source/model_sha256")?)
                        && provenance["effective_weight_sha256"].as_str()
                            == Some(accelerator_effective_sha256.as_str())
                        && provenance["vision_sha256"].as_str()
                            == Some(vision_record.sha256.as_str())
                        && provenance["target"]["compute_capability"] == target_compute_capability
                        && (expected_cuda_target != "sm_90"
                            || provenance["target"]["name"] == target_name)
                        && provenance["helper"]["library"]["sha256"].as_str()
                            == Some(helper_record.sha256.as_str())
                        && provenance["tensorrt_provider"]["sha256"].as_str()
                            == provider_sha256.as_deref()
                        && provenance["engine"]["sha256"].as_str()
                            == Some(engine_record.sha256.as_str()),
                    "PI0.5 vision TRT provenance differs"
                );
                Ok(VisionTrtAssets {
                    helper,
                    engine,
                    prefix_tokens,
                })
            })
            .transpose()?;
        let prefix = accelerators
            .get("prefix_trt")
            .map(|entry| -> anyhow::Result<_> {
                let helper = bundle.file(
                    entry["helper"]
                        .as_str()
                        .context("PI0.5 prefix TRT helper missing")?,
                )?;
                let helper_name = entry["helper"].as_str().unwrap();
                let helper_record = bundle
                    .files
                    .get(helper_name)
                    .context("PI0.5 prefix TRT helper is not indexed")?;
                let provenance_name = entry["provenance"]
                    .as_str()
                    .context("PI0.5 prefix TRT provenance missing")?;
                let provenance: serde_json::Value =
                    crate::strict_json::from_slice(&bundle.read_file(provenance_name)?)?;
                let prefix_tokens = entry["prefix_tokens"]
                    .as_u64()
                    .context("PI0.5 prefix TRT geometry missing")?
                    as usize;
                let layer_mask = entry["layer_mask"]
                    .as_u64()
                    .context("PI0.5 prefix TRT layer mask missing")?;
                ensure!(
                    matches!(prefix_tokens, 544 | 712 | 968)
                        && layer_mask != 0
                        && layer_mask <= 0x1ffff,
                    "Unsupported PI0.5 prefix TRT geometry/mask"
                );
                let engines = entry["engines"]
                    .as_array()
                    .context("PI0.5 prefix TRT engines missing")?;
                ensure!(
                    engines.len() == layer_mask.count_ones() as usize,
                    "PI0.5 prefix TRT engine count differs from layer mask"
                );
                let mut engine_dir = None;
                ensure!(
                    provenance["schema_version"] == 1
                        && provenance["kind"] == "pi05-prefix-trt-provenance"
                        && provenance["quality_claim"] == false
                        && provenance["precision"] == "fp8_e4m3"
                        && provenance["prefix_tokens"].as_u64() == Some(prefix_tokens as u64)
                        && provenance["layer_mask"].as_u64() == Some(layer_mask)
                        && provenance["source_model_sha256"].as_str()
                            == Some(bundle.string("/source/model_sha256")?)
                        && provenance["effective_weight_sha256"].as_str()
                            == Some(accelerator_effective_sha256.as_str())
                        && provenance["target"]["compute_capability"] == target_compute_capability
                        && (expected_cuda_target != "sm_90"
                            || provenance["target"]["name"] == target_name)
                        && provenance["helper"]["library"]["sha256"].as_str()
                            == Some(helper_record.sha256.as_str())
                        && provenance["tensorrt_provider"]["sha256"].as_str()
                            == provider_sha256.as_deref(),
                    "PI0.5 prefix TRT provenance differs"
                );
                // Prefix FP8 ranges depend on the vision frontend that
                // produced the calibration activations. Bind the copied
                // calibration report and require its exact helper/engine
                // contract to match the configured frontend.
                let calibration_name = "evidence/prefix-trt-calibration.bin";
                let calibration_record = bundle
                    .files
                    .get(calibration_name)
                    .context("PI0.5 prefix TRT calibration is not indexed")?;
                ensure!(
                    provenance["calibration"]["sha256"].as_str()
                        == Some(calibration_record.sha256.as_str()),
                    "PI0.5 prefix TRT calibration provenance differs"
                );
                let calibration: serde_json::Value =
                    crate::strict_json::from_slice(&bundle.read_file(calibration_name)?)?;
                let calibration_assets = calibration["assets"]
                    .as_object()
                    .context("PI0.5 prefix TRT calibration assets missing")?;
                let calibration_native = calibration_assets
                    .get("library_sha256")
                    .and_then(|value| value.as_str())
                    .context("PI0.5 prefix TRT calibration native identity missing")?;
                let vision_name = bundle.string("/runtime/pi05/vision")?;
                let vision_record = bundle
                    .files
                    .get(vision_name)
                    .context("PI0.5 vision asset is not indexed")?;
                ensure!(
                    calibration_native.len() == 64
                        && calibration_native
                            .bytes()
                            .all(|byte| byte.is_ascii_hexdigit())
                        && calibration_assets["vision_sha256"].as_str()
                            == Some(vision_record.sha256.as_str())
                        && calibration_assets["weights_sha256"].as_str()
                            == Some(calibration_weights_sha256.as_str())
                        && calibration["effective_vision_precision"]
                            == provenance["effective_vision_precision"],
                    "PI0.5 prefix TRT calibration asset identity differs"
                );
                match calibration["effective_vision_precision"].as_str() {
                    Some("fp16_tensorrt") => {
                        let vision_entry = accelerators
                            .get("vision_trt")
                            .context("PI0.5 prefix calibration requires TensorRT vision")?;
                        let vision_helper_name = vision_entry["helper"]
                            .as_str()
                            .context("PI0.5 vision TRT helper missing")?;
                        let vision_engine_name = vision_entry["engine"]
                            .as_str()
                            .context("PI0.5 vision TRT engine missing")?;
                        let vision_helper_record = bundle
                            .files
                            .get(vision_helper_name)
                            .context("PI0.5 vision TRT helper is not indexed")?;
                        let vision_engine_record = bundle
                            .files
                            .get(vision_engine_name)
                            .context("PI0.5 vision TRT engine is not indexed")?;
                        ensure!(
                            calibration_assets["vision_backend"] == "fp16_tensorrt_batch2"
                                && calibration_assets["vision_trt_helper_sha256"].as_str()
                                    == Some(vision_helper_record.sha256.as_str())
                                && calibration_assets["vision_trt_engine_sha256"].as_str()
                                    == Some(vision_engine_record.sha256.as_str()),
                            "PI0.5 prefix calibration used different TensorRT vision assets"
                        );
                    }
                    Some("frozen_torchscript_mixed_fp32_bf16") => ensure!(
                        !accelerators.contains_key("vision_trt")
                            && calibration_assets["vision_backend"] == "bf16_torchscript"
                            && calibration_assets["vision_trt_helper"].is_null()
                            && calibration_assets["vision_trt_helper_sha256"].is_null()
                            && calibration_assets["vision_trt_engine"].is_null()
                            && calibration_assets["vision_trt_engine_sha256"].is_null(),
                        "PI0.5 prefix calibration used a different TorchScript vision frontend"
                    ),
                    _ => anyhow::bail!("Unsupported PI0.5 prefix calibration vision precision"),
                }
                for layer in 0..17 {
                    if layer_mask & (1 << layer) == 0 {
                        continue;
                    }
                    let expected = format!("layer_{layer:02}.engine");
                    let name = engines
                        .iter()
                        .find_map(|item| {
                            item.as_str().filter(|path| {
                                Path::new(path).file_name().and_then(|v| v.to_str())
                                    == Some(&expected)
                            })
                        })
                        .with_context(|| {
                            format!("PI0.5 prefix TRT engine role missing: {expected}")
                        })?;
                    let path = bundle.file(name)?;
                    let engine_record = bundle
                        .files
                        .get(name)
                        .context("PI0.5 prefix TRT engine is not indexed")?;
                    ensure!(
                        provenance["engines"][&expected]["sha256"].as_str()
                            == Some(engine_record.sha256.as_str()),
                        "PI0.5 prefix TRT engine provenance differs: {expected}"
                    );
                    let parent = path
                        .parent()
                        .context("PI0.5 prefix TRT engine has no directory")?;
                    ensure!(
                        engine_dir.as_ref().is_none_or(|value| value == parent),
                        "PI0.5 prefix TRT engines span directories"
                    );
                    engine_dir = Some(parent.to_path_buf());
                }
                Ok(PrefixTrtAssets {
                    helper,
                    engine_dir: engine_dir.unwrap(),
                    layer_mask: layer_mask as u32,
                    prefix_tokens,
                })
            })
            .transpose()?;
        Some(TrtAssets {
            provider: provider.unwrap(),
            vision,
            prefix,
        })
    } else {
        None
    };
    let expected_plan = match trt
        .as_ref()
        .map(|value| (value.vision.is_some(), value.prefix.is_some()))
    {
        None | Some((false, false)) => "bf16_device_kv_full_graph",
        Some((true, false)) => "bf16_device_kv_full_graph_vision_fp16_trt",
        Some((false, true)) => "bf16_device_kv_full_graph_prefix_fp8_trt",
        Some((true, true)) => "bf16_device_kv_full_graph_vision_fp16_trt_prefix_fp8_trt",
    };
    ensure!(
        execution_plan
            == if thor.is_some() {
                super::thor::PLAN
            } else {
                expected_plan
            },
        "PI0.5 plan/accelerator metadata differs"
    );
    let (trt, thor_scales) = match thor {
        Some((assets, scales)) => (Some(assets), Some(scales)),
        None => (trt, None),
    };
    let assets = dexinf_model_pi05::config::Assets {
        vision: role("vision")?,
        weights: role("weights")?,
        weights_sha256,
        tokenizer: role("tokenizer")?,
        norm_stats: bundle.read_file(norm_key)?,
        bundle_sha256: bundle.sha256.clone(),
        candidate: bundle.candidate,
        trt,
        thor_scales,
        text_geometry,
        sampling,
    };
    Ok(assets)
}

fn verify_native_target(bundle: &Bundle) -> anyhow::Result<&'static dexinf_core::target::Target> {
    let target_name = bundle.string("/target/name")?;
    let target_compute_capability = bundle.string("/target/compute_capability")?;
    let target = validate_target(bundle)?;
    let expected_cuda_target = target.cuda_arch.as_str();
    let stage_build: serde_json::Value =
        crate::strict_json::from_slice(&bundle.read_file("provenance/stage-build.json")?)?;
    ensure!(
        stage_build["target"] == expected_cuda_target
            && stage_build["scope"]
                == format!(
                    "pi05-native-{}-build-provenance",
                    expected_cuda_target.replace('_', "")
                ),
        "PI0.5 stage build and bundle CUDA targets differ"
    );
    verify_declared_build_target(&stage_build, target, "stage")?;
    if matches!(expected_cuda_target, "sm_90" | "sm_110") {
        ensure!(
            stage_build["target_contract"]["name"] == target_name
                && stage_build["target_contract"]["compute_capability"]
                    == target_compute_capability,
            "PI0.5 stage build and Hopper bundle products differ"
        );
    }
    let model_build: serde_json::Value =
        crate::strict_json::from_slice(&bundle.read_file("provenance/model-build.json")?)?;
    verify_declared_build_target(&model_build, target, "model")?;
    if matches!(expected_cuda_target, "sm_90" | "sm_110") {
        let expected_product_definition =
            format!("-DPI05_CUDA_PRODUCT=\"{}\"", target.runtime_name_fragment);
        let model_command = model_build["command"]
            .as_array()
            .context("PI0.5 Hopper model build command missing")?;
        ensure!(
            model_build["target"] == expected_cuda_target
                && model_build["target_contract"]["name"] == target_name
                && model_build["target_contract"]["compute_capability"]
                    == target_compute_capability
                && model_command.iter().any(|arg| {
                    arg.as_str()
                        == Some(
                            format!("-DPI05_CUDA_ARCH_MAJOR={}", target.compute_capability[0])
                                .as_str(),
                        )
                })
                && model_command.iter().any(|arg| {
                    arg.as_str()
                        == Some(
                            format!("-DPI05_CUDA_ARCH_MINOR={}", target.compute_capability[1])
                                .as_str(),
                        )
                })
                && model_command
                    .iter()
                    .any(|arg| { arg.as_str() == Some(expected_product_definition.as_str()) }),
            "PI0.5 model build and Hopper bundle targets differ"
        );
    } else if !model_build["target"].is_null() {
        ensure!(
            model_build["target"] == expected_cuda_target,
            "PI0.5 model build and bundle CUDA targets differ"
        );
    }
    if expected_cuda_target == "sm_110" {
        let libraries = stage_build["libraries"]
            .as_object()
            .context("PI0.5 Thor stage libraries missing")?;
        let model_libraries = model_build["stage_library_sha256"]
            .as_object()
            .context("PI0.5 Thor model stage binding missing")?;
        ensure!(
            libraries.len() == 16 && model_libraries.len() == 16,
            "PI0.5 Thor native stage inventory differs"
        );
        for (name, record) in libraries {
            let key = format!("runtime/lib/{name}");
            let file = bundle
                .files
                .get(&key)
                .context("PI0.5 Thor stage is not inventoried")?;
            ensure!(
                record["sha256"] == file.sha256
                    && record["size_bytes"] == file.size_bytes
                    && model_libraries
                        .get(name)
                        .and_then(serde_json::Value::as_str)
                        == Some(file.sha256.as_str()),
                "PI0.5 Thor model/stage bytes differ: {name}"
            );
        }
        ensure!(
            model_build["stage_build_manifest_sha256"]
                == bundle.files["provenance/stage-build.json"].sha256
                && model_build["library_sha256"]
                    == bundle
                        .files
                        .get("runtime/lib/libpi05-model-libtorch.so")
                        .context("PI0.5 Thor model library not inventoried")?
                        .sha256
                && model_build["prefix_geometry"]["prefix_tokens"] == 968,
            "PI0.5 Thor model build binding differs"
        );
    }
    Ok(target)
}

fn verify_declared_build_target(
    record: &serde_json::Value,
    target: &dexinf_core::target::Target,
    label: &str,
) -> anyhow::Result<()> {
    let record = record
        .as_object()
        .with_context(|| format!("PI0.5 {label} build receipt must be an object"))?;
    // SM89 receipts may predate these fields. Omission is compatible, but an
    // explicit product/CC/compiler declaration must not contradict the bundle.
    if let Some(contract) = record
        .get("target_contract")
        .filter(|value| !value.is_null())
    {
        let contract = contract
            .as_object()
            .with_context(|| format!("PI0.5 {label} target contract must be an object"))?;
        for (key, expected) in [
            ("name", serde_json::json!(target.name)),
            (
                "compute_capability",
                serde_json::json!(target.compute_capability_string()),
            ),
            ("major", serde_json::json!(target.compute_capability[0])),
            ("minor", serde_json::json!(target.compute_capability[1])),
        ] {
            if let Some(actual) = contract.get(key) {
                ensure!(
                    *actual == expected,
                    "PI0.5 {label} build and bundle product provenance differ at {key}"
                );
            }
        }
    }
    if let Some(command) = record.get("command").filter(|value| !value.is_null()) {
        let command = command
            .as_array()
            .with_context(|| format!("PI0.5 {label} compiler command must be a string array"))?;
        let definitions = [
            (
                "PI05_CUDA_ARCH_MAJOR",
                target.compute_capability[0].to_string(),
            ),
            (
                "PI05_CUDA_ARCH_MINOR",
                target.compute_capability[1].to_string(),
            ),
            (
                "PI05_CUDA_PRODUCT",
                format!("\"{}\"", target.runtime_name_fragment),
            ),
        ];
        for argument in command {
            let argument = argument.as_str().with_context(|| {
                format!("PI0.5 {label} compiler command must be a string array")
            })?;
            for (key, expected) in &definitions {
                if let Some(actual) = argument.strip_prefix(&format!("-D{key}=")) {
                    ensure!(
                        actual == expected,
                        "PI0.5 {label} compiler target/product differs at {key}"
                    );
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_target(
    bundle: &Bundle,
) -> anyhow::Result<&'static dexinf_core::target::Target> {
    let target = supported_target(
        bundle.string("/target/name")?,
        bundle.string("/target/compute_capability")?,
    )?;
    target.require_declared_compute_capabilities(&bundle.manifest["target"])?;
    Ok(target)
}

fn supported_target(
    name: &str,
    compute_capability: &str,
) -> anyhow::Result<&'static dexinf_core::target::Target> {
    // Product support is an adapter policy; catalog membership alone grants nothing.
    ensure!(
        matches!(
            name,
            "nvidia/rtx4090d" | "nvidia/h100" | "nvidia/h200" | "nvidia/thor"
        ),
        "PI0.5 bundle has an unsupported CUDA target"
    );
    let target = dexinf_core::target::lookup(name)?;
    target.require_compute_capability(compute_capability)?;
    ensure!(
        matches!(target.cuda_arch.as_str(), "sm_89" | "sm_90" | "sm_110"),
        "PI0.5 native code target is unsupported"
    );
    Ok(target)
}

#[cfg(test)]
mod target_tests {
    use super::*;
    use crate::bundle::{FileRecord, sha256_file};
    use serde_json::json;

    fn target_bundle(product: &str, cc: &str, arch: &str) -> (tempfile::TempDir, Bundle) {
        let directory = tempfile::tempdir().unwrap();
        let target = supported_target(product, cc).unwrap();
        let target_contract = json!({"name":product,"compute_capability":cc});
        let stage = json!({"target":arch,"scope":format!("pi05-native-{}-build-provenance", arch.replace('_', "")),"target_contract":target_contract});
        let model = json!({"target":arch,"target_contract":target_contract,"command":[
            "-DPI05_CUDA_ARCH_MAJOR=9", "-DPI05_CUDA_ARCH_MINOR=0",
            format!("-DPI05_CUDA_PRODUCT=\"{}\"",target.runtime_name_fragment)]});
        let mut bundle = Bundle {
            root: directory.path().into(),
            manifest: json!({"target":target_contract}),
            sha256: "not-used".into(),
            files: Default::default(),
            candidate: true,
        };
        for (name, value) in [
            ("provenance/stage-build.json", stage),
            ("provenance/model-build.json", model),
        ] {
            write_record(&mut bundle, name, value);
        }
        (directory, bundle)
    }
    fn write_record(bundle: &mut Bundle, name: &str, value: serde_json::Value) {
        let path = bundle.root.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let bytes = serde_json::to_vec(&value).unwrap();
        std::fs::write(&path, &bytes).unwrap();
        bundle.files.insert(
            name.into(),
            FileRecord {
                sha256: sha256_file(&path).unwrap(),
                size_bytes: bytes.len() as u64,
            },
        );
    }

    #[test]
    fn historical_hopper_requires_product_bound_stage_and_model_commands() {
        for product in ["nvidia/h100", "nvidia/h200"] {
            let (_directory, mut bundle) = target_bundle(product, "9.0", "sm_90");
            assert!(verify_native_target(&bundle).is_ok());
            let name = "provenance/model-build.json";
            let original: serde_json::Value =
                crate::strict_json::from_slice(&bundle.read_file(name).unwrap()).unwrap();
            let mut altered = original.clone();
            altered["command"] = json!(["-DPI05_CUDA_ARCH_MAJOR=9", "-DPI05_CUDA_ARCH_MINOR=0"]);
            write_record(&mut bundle, name, altered);
            assert!(verify_native_target(&bundle).is_err());
            let mut contradictory = original.clone();
            contradictory["command"]
                .as_array_mut()
                .unwrap()
                .push(json!("-DPI05_CUDA_ARCH_MAJOR=11"));
            write_record(&mut bundle, name, contradictory);
            assert!(verify_native_target(&bundle).is_err());
            write_record(&mut bundle, name, original);
            let name = "provenance/stage-build.json";
            let mut altered =
                crate::strict_json::from_slice(&bundle.read_file(name).unwrap()).unwrap();
            altered["target_contract"]["name"] = "nvidia/rtx4090d".into();
            write_record(&mut bundle, name, altered);
            assert!(verify_native_target(&bundle).is_err());
        }
    }

    #[test]
    fn legacy_sm89_model_receipt_keeps_its_explicit_compatibility_exception() {
        let (_directory, mut bundle) = target_bundle("nvidia/rtx4090d", "8.9", "sm_89");
        write_record(
            &mut bundle,
            "provenance/model-build.json",
            json!({"command":[]}),
        );
        assert!(verify_native_target(&bundle).is_ok());
        write_record(
            &mut bundle,
            "provenance/model-build.json",
            json!({"target":"sm_90"}),
        );
        assert!(verify_native_target(&bundle).is_err());
    }

    #[test]
    fn sm89_receipt_tampering_matches_shared_python_cases() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../tests/fixtures/pi05_build_target_contract.json"
        )))
        .unwrap();
        assert_eq!(fixture["schema_version"], 1);
        let (_directory, mut bundle) = target_bundle("nvidia/rtx4090d", "8.9", "sm_89");
        bundle.manifest["target"] = fixture["target"].clone();
        for case in fixture["cases"].as_array().unwrap() {
            // Rebind the inventory hash so failures prove semantic rejection,
            // rather than merely detecting that a receipt's bytes changed.
            write_record(
                &mut bundle,
                "provenance/stage-build.json",
                case["stage"].clone(),
            );
            write_record(
                &mut bundle,
                "provenance/model-build.json",
                case["model"].clone(),
            );
            let result = verify_native_target(&bundle);
            assert_eq!(
                result.is_ok(),
                case["accepted"].as_bool().unwrap(),
                "{}: {result:?}",
                case["name"]
            );
        }
    }

    #[test]
    fn known_product_is_not_automatically_an_adapter_target() {
        assert!(supported_target("nvidia/rtx4090d", "8.9").is_ok());
        for name in ["nvidia/h100", "nvidia/h200"] {
            assert_eq!(supported_target(name, "9.0").unwrap().cuda_arch, "sm_90");
            assert!(supported_target(name, "8.9").is_err());
        }
        assert!(supported_target("nvidia/rtx4090", "8.9").is_err());
        assert!(supported_target("nvidia/thor", "11.0").is_ok());
        assert!(supported_target("nvidia/thor", "8.9").is_err());
        assert!(supported_target("nvidia/rtx4090d", "11.0").is_err());
    }
}
