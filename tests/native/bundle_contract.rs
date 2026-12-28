use dexinf_runtime::bundle::Bundle;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::fs;
use tempfile::TempDir;

fn hash(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}
fn fixture() -> TempDir {
    let d = TempDir::new().unwrap();
    fs::create_dir_all(d.path().join("runtime/bin")).unwrap();
    fs::write(d.path().join("runtime/bin/server"), b"server").unwrap();
    fs::write(d.path().join("runtime/bin/infer"), b"infer").unwrap();
    let value = json!({"schema_version":1,"kind":"execution_bundle","model_id":"historical-dm05","family":"dm05","variant":"base","plan":"bf16_mixed","source":{"model_sha256":hash(b"source")},"target":{"name":"nvidia/rtx4090d"},"runtime":{"server":"runtime/bin/server","infer":"runtime/bin/infer"},"files":{"runtime/bin/server":{"sha256":hash(b"server"),"size_bytes":6},"runtime/bin/infer":{"sha256":hash(b"infer"),"size_bytes":5}}});
    fs::write(
        d.path().join("manifest.json"),
        serde_json::to_vec_pretty(&value).unwrap(),
    )
    .unwrap();
    d
}
fn attest(d: &TempDir) {
    let id = hash(&fs::read(d.path().join("manifest.json")).unwrap());
    let parity=serde_json::to_vec(&json!({"schema_version":1,"kind":"fixed_input_parity","bundle_sha256":id,"status":"passed","source":{"model_sha256":hash(b"source")},"coverage":{"cases":1,"stages":["normalized_actions"],"request_sha256":hash(b"request"),"noise_sha256":hash(b"noise")}})).unwrap();
    fs::create_dir(d.path().join("validation")).unwrap();
    fs::write(d.path().join("validation/parity.json"), &parity).unwrap();
    fs::write(d.path().join("validation/status.json"),serde_json::to_vec(&json!({"bundle_sha256":id,"fixed_input":{"status":"passed","record":"validation/parity.json","record_sha256":hash(&parity)}})).unwrap()).unwrap();
}

#[test]
fn manifest_identity_hashes_original_bytes() {
    let d = fixture();
    let b = Bundle::open(d.path(), true).unwrap();
    assert_eq!(
        b.sha256,
        hash(&fs::read(d.path().join("manifest.json")).unwrap())
    );
}
#[test]
fn candidate_still_rejects_payload_tamper() {
    let d = fixture();
    fs::write(d.path().join("runtime/bin/server"), b"SERVER").unwrap();
    assert!(
        Bundle::open(d.path(), true)
            .unwrap_err()
            .to_string()
            .contains("SHA256")
    );
}
#[test]
fn default_requires_matching_parity() {
    let d = fixture();
    assert!(Bundle::open(d.path(), false).is_err());
    attest(&d);
    assert!(Bundle::open(d.path(), false).is_ok());
}
#[test]
fn parity_record_tamper_is_rejected() {
    let d = fixture();
    attest(&d);
    fs::write(d.path().join("validation/parity.json"), b"{}").unwrap();
    assert!(
        Bundle::open(d.path(), false)
            .unwrap_err()
            .to_string()
            .contains("SHA256")
    );
}
#[test]
fn another_bundle_cannot_reuse_validation() {
    let d = fixture();
    attest(&d);
    let path = d.path().join("manifest.json");
    let raw = fs::read_to_string(&path).unwrap();
    fs::write(path, format!("{raw}\n")).unwrap();
    assert!(
        Bundle::open(d.path(), false)
            .unwrap_err()
            .to_string()
            .contains("different bundle")
    );
}
#[test]
fn nested_duplicate_keys_are_rejected() {
    assert!(dexinf_runtime::strict_json::from_slice(br#"{"source":{"id":1,"id":2}}"#).is_err());
}
#[test]
fn path_escape_is_rejected() {
    let d = fixture();
    let b = Bundle::open(d.path(), true).unwrap();
    assert!(b.resolve("../outside").is_err());
    assert!(b.resolve("/etc/passwd").is_err());
}
#[test]
fn symlink_swap_is_rejected() {
    let d = fixture();
    let b = Bundle::open(d.path(), true).unwrap();
    let p = d.path().join("runtime/bin/server");
    fs::remove_file(&p).unwrap();
    std::os::unix::fs::symlink("infer", p).unwrap();
    assert!(b.read_file("runtime/bin/server").is_err());
}
#[test]
fn unsupported_plan_fails_before_gpu_allocation() {
    let d = fixture();
    let mut b = Bundle::open(d.path(), true).unwrap();
    b.manifest["plan"] = "int8_unavailable".into();
    assert!(
        b.dm05_config()
            .unwrap_err()
            .to_string()
            .contains("unsupported native execution plan")
    );
}
#[test]
fn public_student_cannot_claim_base_adapter_support() {
    let d = fixture();
    let mut b = Bundle::open(d.path(), true).unwrap();
    b.manifest["model_id"] = "dm05flash-robotwin2".into();
    assert!(
        b.dm05_config()
            .unwrap_err()
            .to_string()
            .contains("public DM05")
    );
}

#[test]
fn parity_rejects_empty_or_wrong_source_and_coverage() {
    for (pointer, value) in [
        ("/source/model_sha256", json!(hash(b"wrong source"))),
        ("/coverage/cases", json!(0)),
        ("/coverage/stages", json!(["preprocess"])),
        ("/coverage/noise_sha256", json!("")),
        ("/kind", json!("unrelated")),
    ] {
        let d = fixture();
        attest(&d);
        let record = d.path().join("validation/parity.json");
        let mut parity: serde_json::Value =
            serde_json::from_slice(&fs::read(&record).unwrap()).unwrap();
        *parity.pointer_mut(pointer).unwrap() = value;
        let raw = serde_json::to_vec(&parity).unwrap();
        fs::write(record, &raw).unwrap();
        let status_path = d.path().join("validation/status.json");
        let mut status: serde_json::Value =
            serde_json::from_slice(&fs::read(&status_path).unwrap()).unwrap();
        status["fixed_input"]["record_sha256"] = json!(hash(&raw));
        fs::write(status_path, serde_json::to_vec(&status).unwrap()).unwrap();
        assert!(Bundle::open(d.path(), false).is_err(), "accepted {pointer}");
    }
}

fn bf16_fixture() -> TempDir {
    let d = fixture();
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(d.path().join("manifest.json")).unwrap()).unwrap();
    manifest["plan"] = json!("bf16_mixed");
    manifest["model_id"] = json!("dm05-libero");
    manifest["source"]["files"] =
        json!({"model.safetensors":{"sha256":hash(b"source-weights"),"size_bytes":14}});
    manifest["runtime"]["dm05"] =
        json!({"config":"runtime/dm05.toml","vision_verification":"components/vision.engine.json"});
    let config=b"model_dir='runtime/model'\nweight_pack='runtime/weights.dm05w'\nvision_engine='components/vision.engine'\nimage_keys=['agentview_image','robot0_eye_in_hand_image']\n";
    let proof=serde_json::to_vec(&json!({"schema":"dexinfer.vision.v1","source_model_sha256":hash(b"source"),"num_images":2,
        "sha256":hash(b"vision"),"size_bytes":6,"build_metadata":{"tensorrt":"10.8.0.43","cuda":"12.8",
        "gpu_name":"NVIDIA GeForce RTX 4090 D","compute_capability":[8,9],"gpu_multiprocessors":114}})).unwrap();
    for (name, bytes) in [
        ("runtime/dm05.toml", config.as_slice()),
        ("runtime/model/config.json", b"{}"),
        ("runtime/model/norm_stats.json", b"{}"),
        ("runtime/model/tokenizer.json", b"{}"),
        ("runtime/weights.dm05w", b"pack"),
        ("runtime/weights.json", b"{}"),
        ("components/vision.engine", b"vision"),
        ("components/vision.engine.json", proof.as_slice()),
    ] {
        let path = d.path().join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
        manifest["files"][name] = json!({"sha256":hash(bytes),"size_bytes":bytes.len()});
    }
    fs::write(
        d.path().join("manifest.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    d
}
#[test]
fn bf16_bundle_does_not_require_fp8_engines_and_binds_vision_source() {
    let d = bf16_fixture();
    let mut bundle = Bundle::open(d.path(), true).unwrap();
    let config = bundle.dm05_config().unwrap();
    assert_eq!(
        config.prefix_mlp_backend,
        dm05_fastinfer::PrefixMlpBackend::Bf16
    );
    assert!(config.prefix_mlp_engine_dir.as_os_str().is_empty());
    assert!(config.prefix_mlp_runtime_manifest.is_none());
    bundle.manifest["source"]["model_sha256"] = json!(hash(b"wrong source"));
    assert!(
        bundle
            .dm05_config()
            .unwrap_err()
            .to_string()
            .contains("vision proof")
    );
}
#[test]
fn non_thor_bf16_ignores_unused_thor_overlay() {
    let d = bf16_fixture();
    let expected = Bundle::open(d.path(), true).unwrap().dm05_config().unwrap();
    let path = d.path().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    // These unused roles must neither be read nor require Thor parity on 4090D.
    manifest["runtime"]["dm05"]["thorFP8"] = json!({
        "config": "unused-thor.toml",
        "weights_verification": "unused-thor-weights.json",
        "vision_verification": "unused-thor-vision.json"
    });
    fs::write(path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    attest(&d);

    let actual = Bundle::open(d.path(), false)
        .unwrap()
        .dm05_config()
        .unwrap();
    assert!(!actual.thor_fp8);
    assert!(actual.thor_fp8_weight_pack.is_none());
    assert_eq!(actual.weight_pack, expected.weight_pack);
    assert_eq!(actual.vision_engine, expected.vision_engine);
    assert_eq!(actual.image_keys, expected.image_keys);
    assert_eq!(actual.chunk_size, expected.chunk_size);
    assert_eq!(actual.output_action_dim, expected.output_action_dim);
    assert_eq!(
        actual.runtime_build_metadata,
        expected.runtime_build_metadata
    );
    assert_eq!(actual.prefix_mlp_backend, expected.prefix_mlp_backend);
}

#[test]
fn removed_prefix_fp8_plan_is_rejected() {
    let d = bf16_fixture();
    let mut bundle = Bundle::open(d.path(), true).unwrap();
    bundle.manifest["plan"] = json!("prefix_fp8");
    assert!(
        bundle
            .dm05_config()
            .unwrap_err()
            .to_string()
            .contains("unsupported native execution plan")
    );
}
#[test]
fn removed_prefix_mlp_config_options_are_rejected() {
    let d = bf16_fixture();
    replace_bundle_file(
        &d,
        "runtime/dm05.toml",
        b"model_dir='runtime/model'\nweight_pack='runtime/weights.dm05w'\nvision_engine='components/vision.engine'\nprefix_mlp_backend='fp8_tensor_rt'\nimage_keys=['agentview_image','robot0_eye_in_hand_image']\n",
    );
    let bundle = Bundle::open(d.path(), true).unwrap();
    assert!(
        bundle
            .dm05_config()
            .unwrap_err()
            .to_string()
            .contains("removed Prefix MLP backend options")
    );
}

fn replace_bundle_file(d: &TempDir, name: &str, bytes: &[u8]) {
    let manifest_path = d.path().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    fs::write(d.path().join(name), bytes).unwrap();
    manifest["files"][name] = json!({"sha256":hash(bytes),"size_bytes":bytes.len()});
    fs::write(manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
}

fn thor_fixture(quantized: bool) -> TempDir {
    let d = bf16_fixture();
    let proof_path = "components/vision.engine.json";
    let mut vision: serde_json::Value =
        serde_json::from_slice(&fs::read(d.path().join(proof_path)).unwrap()).unwrap();
    vision["build_metadata"] = json!({"gpu_name":"NVIDIA Thor", "compute_capability":[11,0],
        "gpu_multiprocessors":20,"cuda":"13.0","tensorrt":"10.13.3.9"});
    replace_bundle_file(&d, proof_path, &serde_json::to_vec(&vision).unwrap());
    if quantized {
        fs::write(d.path().join("runtime/thorFP8.dm05w"), b"quant").unwrap();
        replace_bundle_file(&d, "runtime/thorFP8.dm05w", b"quant");
        let proof = json!({"format":"dm05_thor_fp8","version":1,
            "weight_profile_id":"dm05-thor-quantized-weights-v1","suffix_length":10,
            "cuda_capability":[11,0],"source_model_sha256":hash(b"source-weights"),
            "source_config_sha256":hash(b"{}"),"pack_sha256":hash(b"quant"),"pack_bytes":5});
        replace_bundle_file(
            &d,
            "runtime/thorFP8.json",
            &serde_json::to_vec(&proof).unwrap(),
        );
        let mut config = fs::read_to_string(d.path().join("runtime/dm05.toml")).unwrap();
        config.push_str("thorFP8=true\nthor_fp8_weight_pack='runtime/thorFP8.dm05w'\n");
        replace_bundle_file(&d, "runtime/dm05.toml", config.as_bytes());
    }
    let path = d.path().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    // Thor builds use the same version-two, single-executable contract as other models.
    manifest["schema_version"] = json!(2);
    for role in ["server", "infer"] {
        let name = manifest["runtime"][role].as_str().unwrap().to_owned();
        manifest["files"].as_object_mut().unwrap().remove(&name);
        manifest["runtime"].as_object_mut().unwrap().remove(role);
        fs::remove_file(d.path().join(name)).unwrap();
    }
    fs::write(d.path().join("runtime/bin/dexinf"), b"dexinf").unwrap();
    manifest["runtime"]["executable"] = json!("runtime/bin/dexinf");
    manifest["files"]["runtime/bin/dexinf"] = json!({"sha256":hash(b"dexinf"),"size_bytes":6});
    manifest["target"] = json!({"name":"nvidia/thor"});
    if quantized {
        manifest["plan"] = json!("thor_fp8");
        manifest["runtime"]["dm05"]["weights_verification"] = json!("runtime/thorFP8.json");
    }
    fs::write(path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    d
}

#[test]
fn thor_plan_automatically_selects_bf16_or_quantized_execution() {
    for quantized in [false, true] {
        let d = thor_fixture(quantized);
        let bundle = Bundle::open(d.path(), true).unwrap();
        let config = bundle.dm05_config().unwrap();
        assert_eq!(bundle.manifest["schema_version"], 2);
        assert_eq!(
            fs::read_dir(d.path().join("runtime/bin")).unwrap().count(),
            1
        );
        assert_eq!(config.chunk_size, 10);
        assert_eq!(config.thor_fp8, quantized);
        assert_eq!(config.thor_fp8_weight_pack.is_some(), quantized);
        assert_eq!(config.robot_prompt_label, "franka");
        assert_eq!(
            config.prefix_mlp_backend,
            dm05_fastinfer::PrefixMlpBackend::Bf16
        );
    }
}

#[test]
fn libero_precision_plans_preserve_fixed_prompt_tokens_and_masks() {
    use dm05_fastinfer::preprocess::{PromptBuilder, PromptMetadata};

    // A case-sensitive fixture tokenizer makes a Franka/franka regression visible
    // without a GPU or downloading checkpoint weights.
    let tokenizer = serde_json::to_vec(&json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [{"id":262144,"content":"<image_soft_token>",
            "single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
        "normalizer": null, "pre_tokenizer": {"type":"WhitespaceSplit"},
        "post_processor": null, "decoder": null,
        "model": {"type":"WordLevel", "unk_token":"[UNK]",
            "vocab":{"[UNK]":0,"franka":1,"Franka":2,"<image_soft_token>":262144}}
    }))
    .unwrap();
    let mut outputs = Vec::new();
    for quantized in [false, true] {
        let d = thor_fixture(quantized);
        let bundle = Bundle::open(d.path(), true).unwrap();
        let config = bundle.dm05_config().unwrap();
        let builder = PromptBuilder::from_bytes(
            &tokenizer,
            config.tokenizer_max_length,
            config.image_keys,
            config.add_state,
        )
        .unwrap();
        let output = builder
            .tokenize(
                "pick up the cup",
                &[0.0; 8],
                PromptMetadata {
                    robot_type: Some(&config.robot_prompt_label),
                    control_mode: None,
                    speed: Some("0.5"),
                },
            )
            .unwrap();
        assert!(output.rendered_text.contains("\nRobot: franka\n"));
        assert!(output.input_ids.contains(&1));
        assert!(!output.input_ids.contains(&2));
        assert_eq!(output.token_type_ids.iter().sum::<i64>(), 512);
        outputs.push(output);
    }
    assert_eq!(outputs[0].rendered_text, outputs[1].rendered_text);
    assert_eq!(outputs[0].input_ids, outputs[1].input_ids);
    assert_eq!(outputs[0].attention_mask, outputs[1].attention_mask);
    assert_eq!(outputs[0].token_type_ids, outputs[1].token_type_ids);
}

#[test]
fn dm05_bundle_rejects_unregistered_prompt_contracts_in_both_plans() {
    for quantized in [false, true] {
        let d = thor_fixture(quantized);
        let mut bundle = Bundle::open(d.path(), true).unwrap();
        // Missing metadata in older bundles inherits the registered lowercase label.
        assert_eq!(bundle.dm05_config().unwrap().robot_prompt_label, "franka");
        bundle.manifest["definition"] =
            json!({"model_id":"dm05-libero","robot_prompt_label":"franka"});
        assert_eq!(bundle.dm05_config().unwrap().robot_prompt_label, "franka");
        for override_label in [json!("Franka"), json!(""), json!(null), json!(123)] {
            bundle.manifest["definition"]["robot_prompt_label"] = override_label;
            assert!(
                bundle
                    .dm05_config()
                    .unwrap_err()
                    .to_string()
                    .contains("robot_prompt_label")
            );
        }
        bundle.manifest["definition"] = json!({"model_id":"dm05-robotwin2"});
        assert!(
            bundle
                .dm05_config()
                .unwrap_err()
                .to_string()
                .contains("model identity")
        );
        bundle.manifest["model_id"] = json!("unregistered-thor-checkpoint");
        assert!(
            bundle
                .dm05_config()
                .unwrap_err()
                .to_string()
                .contains("no registered DM05 prompt contract")
        );
    }
}

#[test]
fn thor_quantized_plan_rejects_wrong_target_or_bf16_config() {
    let d = thor_fixture(true);
    let mut bundle = Bundle::open(d.path(), true).unwrap();
    bundle.manifest["target"]["name"] = json!("nvidia/rtx4090d");
    assert!(
        bundle
            .dm05_config()
            .unwrap_err()
            .to_string()
            .contains("requires a Thor bundle")
    );
    let d = thor_fixture(false);
    let mut bundle = Bundle::open(d.path(), true).unwrap();
    bundle.manifest["plan"] = json!("thor_fp8");
    assert!(
        bundle
            .dm05_config()
            .unwrap_err()
            .to_string()
            .contains("bundle plan thorFP8 mode differ")
    );
}

#[test]
fn legacy_thor_overlay_requires_rebuilding_for_either_plan() {
    for quantized in [false, true] {
        let d = thor_fixture(quantized);
        let mut bundle = Bundle::open(d.path(), true).unwrap();
        let overlay = bundle.manifest["runtime"]["dm05"].clone();
        bundle.manifest["runtime"]["dm05"]["thorFP8"] = overlay;
        assert!(
            bundle
                .dm05_config()
                .unwrap_err()
                .to_string()
                .contains("rebuild with --plan thor_fp8")
        );
    }
}

#[test]
fn thor_plan_still_requires_quantized_execution_parity() {
    let d = thor_fixture(true);
    attest(&d);
    let status_path = d.path().join("validation/status.json");
    let mut status: serde_json::Value =
        serde_json::from_slice(&fs::read(&status_path).unwrap()).unwrap();
    let bundle = Bundle::open(d.path(), false).unwrap();
    assert!(
        bundle
            .dm05_config()
            .unwrap_err()
            .to_string()
            .contains("fixed-input parity has not passed")
    );
    status["thorFP8"] = status["fixed_input"].clone();
    fs::write(&status_path, serde_json::to_vec(&status).unwrap()).unwrap();
    let bundle = Bundle::open(d.path(), false).unwrap();
    assert!(
        bundle
            .dm05_config()
            .unwrap_err()
            .to_string()
            .contains("parity record does not cover thorFP8")
    );
    let path = d.path().join("validation/parity.json");
    let mut parity: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    parity["execution_mode"] = json!("thorFP8");
    let bytes = serde_json::to_vec(&parity).unwrap();
    fs::write(path, &bytes).unwrap();
    status["fixed_input"]["record_sha256"] = json!(hash(&bytes));
    status["thorFP8"]["record_sha256"] = json!(hash(&bytes));
    fs::write(status_path, serde_json::to_vec(&status).unwrap()).unwrap();
    assert!(
        Bundle::open(d.path(), false)
            .unwrap()
            .dm05_config()
            .unwrap()
            .thor_fp8
    );
}

#[test]
fn thor_quantized_proof_is_checked_when_plan_selects_it() {
    let d = thor_fixture(true);
    let path = "runtime/thorFP8.json";
    let mut proof: serde_json::Value =
        serde_json::from_slice(&fs::read(d.path().join(path)).unwrap()).unwrap();
    proof["source_config_sha256"] = json!(hash(b"another model config"));
    replace_bundle_file(&d, path, &serde_json::to_vec(&proof).unwrap());
    assert!(
        Bundle::open(d.path(), true)
            .unwrap()
            .dm05_config()
            .unwrap_err()
            .to_string()
            .contains("weight proof does not bind")
    );
}
fn robotwin_fixture() -> TempDir {
    let d = bf16_fixture();
    let manifest_path = d.path().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    manifest["model_id"] = json!("dm05-robotwin2");
    fs::write(manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    let config = b"model_dir='runtime/model'\nweight_pack='runtime/weights.dm05w'\nvision_engine='components/vision.engine'\nimage_keys=['head_camera_rgb','left_camera_rgb','right_camera_rgb']\nchunk_size=50\noutput_action_dim=14\nadd_state=true\ntokenizer_max_length=1024\nprefix_buckets=[896,1024]\n";
    replace_bundle_file(&d, "runtime/dm05.toml", config);
    let mut proof: serde_json::Value =
        serde_json::from_slice(&fs::read(d.path().join("components/vision.engine.json")).unwrap())
            .unwrap();
    proof["num_images"] = json!(3);
    replace_bundle_file(
        &d,
        "components/vision.engine.json",
        &serde_json::to_vec(&proof).unwrap(),
    );
    d
}
#[test]
fn robotwin_requires_matching_three_camera_vision_and_complete_geometry() {
    let d = robotwin_fixture();
    let bundle = Bundle::open(d.path(), true).unwrap();
    let config = bundle.dm05_config().unwrap();
    assert!(config.is_robotwin2());
    assert_eq!(config.robot_prompt_label, "Aloha RoboTwin2");
    config.validate_paths().unwrap();
    for bad in [
        "chunk_size=10",
        "output_action_dim=7",
        "add_state=false",
        "prefix_buckets=[704,896,1024]",
    ] {
        let d = robotwin_fixture();
        let path = d.path().join("runtime/dm05.toml");
        let original = fs::read_to_string(path).unwrap();
        let key = bad.split('=').next().unwrap();
        let changed = original
            .lines()
            .map(|line| {
                if line.starts_with(&format!("{key}=")) {
                    bad
                } else {
                    line
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        replace_bundle_file(&d, "runtime/dm05.toml", changed.as_bytes());
        assert!(
            Bundle::open(d.path(), true).unwrap().dm05_config().is_err(),
            "accepted {bad}"
        );
    }
    let mut proof: serde_json::Value =
        serde_json::from_slice(&fs::read(d.path().join("components/vision.engine.json")).unwrap())
            .unwrap();
    proof["num_images"] = json!(2);
    replace_bundle_file(
        &d,
        "components/vision.engine.json",
        &serde_json::to_vec(&proof).unwrap(),
    );
    assert!(
        Bundle::open(d.path(), true)
            .unwrap()
            .dm05_config()
            .unwrap_err()
            .to_string()
            .contains("vision proof")
    );
}

#[test]
fn thor_robotwin_quantized_pack_must_bind_chunk50() {
    let d = thor_fixture(true);
    let manifest_path = d.path().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    manifest["model_id"] = json!("dm05-robotwin2");
    fs::write(manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    let config = b"model_dir='runtime/model'\nweight_pack='runtime/weights.dm05w'\nvision_engine='components/vision.engine'\nimage_keys=['head_camera_rgb','left_camera_rgb','right_camera_rgb']\nchunk_size=50\noutput_action_dim=14\nadd_state=true\ntokenizer_max_length=1024\nprefix_buckets=[896,1024]\nthorFP8=true\nthor_fp8_weight_pack='runtime/thorFP8.dm05w'\n";
    replace_bundle_file(&d, "runtime/dm05.toml", config);
    let path = "components/vision.engine.json";
    let mut vision: serde_json::Value =
        serde_json::from_slice(&fs::read(d.path().join(path)).unwrap()).unwrap();
    vision["num_images"] = json!(3);
    replace_bundle_file(&d, path, &serde_json::to_vec(&vision).unwrap());
    assert!(
        Bundle::open(d.path(), true)
            .unwrap()
            .dm05_config()
            .unwrap_err()
            .to_string()
            .contains("weight proof does not bind")
    );
    let path = "runtime/thorFP8.json";
    let mut proof: serde_json::Value =
        serde_json::from_slice(&fs::read(d.path().join(path)).unwrap()).unwrap();
    proof["suffix_length"] = json!(50);
    replace_bundle_file(&d, path, &serde_json::to_vec(&proof).unwrap());
    let config = Bundle::open(d.path(), true).unwrap().dm05_config().unwrap();
    assert!(config.is_robotwin2() && config.thor_fp8);
    config.validate_paths().unwrap();
}

#[test]
fn public_student_cannot_use_historical_manifest_fallback() {
    let d = robotwin_fixture();
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(d.path().join("manifest.json")).unwrap()).unwrap();
    manifest["variant"] = json!("snapflow1");
    fs::write(
        d.path().join("manifest.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    let config = fs::read_to_string(d.path().join("runtime/dm05.toml")).unwrap()
        + "\nsampling_mode='snapflow1'\ndiffusion_steps=1\n";
    replace_bundle_file(&d, "runtime/dm05.toml", config.as_bytes());
    assert!(
        Bundle::open(d.path(), true)
            .unwrap()
            .dm05_config()
            .unwrap_err()
            .to_string()
            .contains("model_package manifest role")
    );
}
