//! dexinf public student packages. Historical T0 manifests use a separate verifier.
use crate::contract::{
    CheckpointContract, VerifiedSnapflowManifest, sha256_file, validate_plain_basename,
    validate_sha256,
};
use anyhow::{Context, ensure};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path};

pub(crate) use strict_json::from_slice as parse_json;

pub const TARGET_KEYS: [&str; 4] = [
    "model.target_time_mlp.in_proj.bias",
    "model.target_time_mlp.in_proj.weight",
    "model.target_time_mlp.out_proj.bias",
    "model.target_time_mlp.out_proj.weight",
];

/// Files may come from sealed deployment snapshots. The original safetensors
/// identity is supplied by the outer bundle and must also bind the packed weights.
pub fn verify_deployment(
    bytes: &[u8],
    config_bytes: &[u8],
    verified_files: &BTreeMap<String, (u64, String)>,
) -> anyhow::Result<VerifiedSnapflowManifest> {
    let manifest = strict_json::from_slice(bytes)?;
    let config = strict_json::from_slice(config_bytes)?;
    let contract = CheckpointContract::from_bytes(config_bytes, "student config")?;
    contract.validate_snapflow_execution_config()?;
    ensure!(
        manifest["schema_version"] == 1
            && manifest["kind"] == "model_package"
            && manifest["family"] == "dm05"
            && manifest["variant"] == "snapflow1",
        "unsupported public student model_package schema"
    );
    let definition = &manifest["definition"];
    let id = manifest["model_id"]
        .as_str()
        .context("missing student model_id")?;
    ensure!(
        matches!(id, "dm05-libero" | "dm05-robotwin2")
            && definition["model_id"] == id
            && manifest["parent_model_id"] == id
            && definition["family"] == "dm05",
        "student parent/definition model identity mismatch"
    );
    let robo = id == "dm05-robotwin2";
    crate::preprocess::model_robot_prompt_label(id, definition)?;
    let cameras = if robo {
        json!(["head_camera_rgb", "left_camera_rgb", "right_camera_rgb"])
    } else {
        json!(["agentview_image", "robot0_eye_in_hand_image"])
    };
    let labels = if robo {
        json!(["Head", "Left wrist", "Right wrist"])
    } else {
        json!(["Head", "Left wrist"])
    };
    ensure!(
        definition["cameras"] == cameras
            && definition["image_prompts"] == labels
            && definition["chunk_size"] == if robo { 50 } else { 10 }
            && definition["state_dim"] == if robo { 14 } else { 8 }
            && definition["action_dim"] == if robo { 14 } else { 7 }
            && definition["add_state"] == robo
            && definition["sampling"] == json!({"method":"snapflow1","steps":1})
            && config["chunk_size"] == definition["chunk_size"]
            && !contract.history,
        "student package observation/action/sampling contract mismatch"
    );
    let mut expected_effective = config.clone();
    let object = expected_effective
        .as_object_mut()
        .context("student config is not an object")?;
    object.insert(
        "dexinfer".into(),
        [
            "model_id",
            "family",
            "cameras",
            "image_prompts",
            "state_dim",
            "action_dim",
            "chunk_size",
            "add_state",
            "sampling",
        ]
        .iter()
        .map(|key| (key.to_string(), definition[*key].clone()))
        .collect::<serde_json::Map<_, _>>()
        .into(),
    );
    ensure!(
        manifest["effective_config"] == expected_effective,
        "student effective_config differs from original config and definition"
    );
    validate_sha256(
        manifest["source"]["model_sha256"]
            .as_str()
            .context("missing teacher model digest")?,
        "teacher model digest",
    )?;
    let distill = &manifest["distillation"];
    let recipe = &distill["recipe"];
    validate_sha256(
        distill["data_manifest_digest"]
            .as_str()
            .context("missing training data digest")?,
        "training data",
    )?;
    ensure!(
        distill["method"] == "snapflow"
            && distill["step"].as_u64().is_some_and(|v| v > 0)
            && distill["target_time_keys"] == json!(TARGET_KEYS)
            && recipe["method"] == "snapflow"
            && recipe["precision_policy"] == "bf16_mixed"
            && recipe["target_time_init_seed"] == config["snapflow_target_time_init_seed"]
            && recipe["velocity_clip"] == config["snapflow_velocity_clip"]
            && recipe["fm_fraction"]
                .as_f64()
                .is_some_and(|v| (0.0..=1.0).contains(&v))
            && recipe["shortcut_weight"].as_f64().is_some_and(|v| v > 0.0)
            && recipe["time_sampler"] == "beta_1p5_1",
        "student training/target-time recipe contract mismatch"
    );
    let files = manifest["files"]
        .as_object()
        .context("missing package file inventory")?;
    ensure!(
        files.len() == verified_files.len(),
        "student deployment inventory differs from package"
    );
    for name in [
        "model.safetensors",
        "config.json",
        "norm_stats.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "processor_config.json",
        "chat_template.jinja",
    ] {
        ensure!(
            files.contains_key(name),
            "student package is missing {name}"
        );
    }
    for (name, record) in files {
        validate_plain_basename(name)?;
        let hash = record["sha256"]
            .as_str()
            .context("missing package file SHA256")?;
        validate_sha256(hash, name)?;
        let size = record["size_bytes"]
            .as_u64()
            .filter(|v| *v > 0)
            .context("invalid package file size")?;
        ensure!(
            verified_files.get(name) == Some(&(size, hash.to_owned())),
            "student package file identity mismatch for {name}"
        );
    }
    ensure!(
        files["config.json"]["sha256"] == hex::encode(Sha256::digest(config_bytes)),
        "student config bytes differ from package inventory"
    );
    // Training preserves observation metadata; never silently inherit unrelated norms/tokenizers.
    for name in [
        "model.safetensors",
        "config.json",
        "norm_stats.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "processor_config.json",
        "chat_template.jinja",
    ] {
        let teacher = &manifest["source"]["files"][name];
        validate_sha256(
            teacher["sha256"]
                .as_str()
                .context("missing teacher file identity")?,
            name,
        )?;
        ensure!(
            teacher["size_bytes"].as_u64().is_some_and(|v| v > 0),
            "missing teacher file size"
        );
        if name != "model.safetensors" && name != "config.json" {
            ensure!(
                teacher == &files[name],
                "student observation metadata differs from teacher at {name}"
            );
        }
    }
    Ok(VerifiedSnapflowManifest {
        sha256: hex::encode(Sha256::digest(bytes)),
        model_sha256: files["model.safetensors"]["sha256"]
            .as_str()
            .unwrap()
            .into(),
        config_sha256: files["config.json"]["sha256"].as_str().unwrap().into(),
        public_package: true,
    })
}

pub fn verify_source(model_dir: &Path) -> anyhow::Result<VerifiedSnapflowManifest> {
    ensure!(
        !model_dir.join("dm05_checkpoint_manifest.json").exists(),
        "ambiguous public/historical student manifests"
    );
    ensure!(
        fs::symlink_metadata(model_dir.join("manifest.json"))?
            .file_type()
            .is_file(),
        "student manifest must be a regular non-symlink file"
    );
    let bytes = fs::read(model_dir.join("manifest.json"))?;
    let manifest = strict_json::from_slice(&bytes)?;
    let mut verified = BTreeMap::new();
    for name in manifest["files"]
        .as_object()
        .context("missing package files")?
        .keys()
    {
        validate_plain_basename(name)?;
        let path = model_dir.join(name);
        let metadata = fs::symlink_metadata(&path)?;
        ensure!(
            metadata.file_type().is_file(),
            "package files must be regular non-symlink files"
        );
        verified.insert(name.clone(), (metadata.len(), sha256_file(&path)?));
    }
    verify_deployment(&bytes, &fs::read(model_dir.join("config.json"))?, &verified)
}

mod strict_json {
    use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
    use serde_json::{Map, Number, Value};
    use std::fmt;

    struct Unique(Value);
    impl<'de> Deserialize<'de> for Unique {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            struct V;
            impl<'de> Visitor<'de> for V {
                type Value = Unique;
                fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                    f.write_str("JSON with unique object keys")
                }
                fn visit_bool<E: de::Error>(self, v: bool) -> Result<Unique, E> {
                    Ok(Unique(v.into()))
                }
                fn visit_i64<E: de::Error>(self, v: i64) -> Result<Unique, E> {
                    Ok(Unique(v.into()))
                }
                fn visit_u64<E: de::Error>(self, v: u64) -> Result<Unique, E> {
                    Ok(Unique(v.into()))
                }
                fn visit_f64<E: de::Error>(self, v: f64) -> Result<Unique, E> {
                    Number::from_f64(v)
                        .map(|v| Unique(Value::Number(v)))
                        .ok_or_else(|| E::custom("non-finite JSON number"))
                }
                fn visit_str<E: de::Error>(self, v: &str) -> Result<Unique, E> {
                    Ok(Unique(v.into()))
                }
                fn visit_string<E: de::Error>(self, v: String) -> Result<Unique, E> {
                    Ok(Unique(v.into()))
                }
                fn visit_unit<E: de::Error>(self) -> Result<Unique, E> {
                    Ok(Unique(Value::Null))
                }
                fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Unique, A::Error> {
                    let mut values = Vec::new();
                    while let Some(Unique(value)) = seq.next_element()? {
                        values.push(value);
                    }
                    Ok(Unique(Value::Array(values)))
                }
                fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Unique, A::Error> {
                    let mut values = Map::new();
                    while let Some(key) = map.next_key::<String>()? {
                        if values.contains_key(&key) {
                            return Err(de::Error::custom(format!("duplicate JSON key: {key}")));
                        }
                        values.insert(key, map.next_value::<Unique>()?.0);
                    }
                    Ok(Unique(Value::Object(values)))
                }
            }
            d.deserialize_any(V)
        }
    }
    pub fn from_slice(bytes: &[u8]) -> anyhow::Result<Value> {
        Ok(serde_json::from_slice::<Unique>(bytes)?.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    fn fixture() -> (Value, Vec<u8>, BTreeMap<String, (u64, String)>) {
        let bytes = include_bytes!("../tests/fixtures/public_snapflow_config.json").to_vec();
        let mut config: Value = serde_json::from_slice(&bytes).unwrap();
        let definition = json!({"model_id":"dm05-robotwin2","family":"dm05","cameras":["head_camera_rgb","left_camera_rgb","right_camera_rgb"],"image_prompts":["Head","Left wrist","Right wrist"],"state_dim":14,"action_dim":14,"chunk_size":50,"add_state":true,"sampling":{"method":"snapflow1","steps":1}});
        config["dexinfer"] = definition.clone();
        let mut records = serde_json::Map::new();
        for name in [
            "model.safetensors",
            "config.json",
            "norm_stats.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "processor_config.json",
            "chat_template.jinja",
        ] {
            let contents = if name == "config.json" {
                bytes.as_slice()
            } else {
                name.as_bytes()
            };
            records.insert(
                name.into(),
                json!({"sha256":hex::encode(Sha256::digest(contents)),"size_bytes":contents.len()}),
            );
        }
        let files: Value = records.into();
        let manifest = json!({"schema_version":1,"kind":"model_package","family":"dm05","variant":"snapflow1","model_id":"dm05-robotwin2","parent_model_id":"dm05-robotwin2","definition":definition,"effective_config":config,"files":files,
            "source":{"model_sha256":"a".repeat(64),"files":files},
            "distillation":{"method":"snapflow","step":20,"data_manifest_digest":"b".repeat(64),"target_time_keys":TARGET_KEYS,"recipe":{"method":"snapflow","precision_policy":"bf16_mixed","target_time_init_seed":20260805,"velocity_clip":20.0,"fm_fraction":0.5,"shortcut_weight":0.1,"time_sampler":"beta_1p5_1"}}});
        let verified = files
            .as_object()
            .unwrap()
            .iter()
            .map(|(name, r)| {
                (
                    name.clone(),
                    (
                        r["size_bytes"].as_u64().unwrap(),
                        r["sha256"].as_str().unwrap().into(),
                    ),
                )
            })
            .collect();
        (manifest, bytes, verified)
    }
    #[test]
    fn public_student_uses_package_provenance_without_historical_t0_markers() {
        let (manifest, config, files) = fixture();
        let verified =
            verify_deployment(&serde_json::to_vec(&manifest).unwrap(), &config, &files).unwrap();
        assert!(verified.public_package);
        assert_eq!(verified.model_sha256, files["model.safetensors"].1);
        assert!(
            !std::str::from_utf8(&config)
                .unwrap()
                .contains("snapflow_provenance")
        );
    }
    #[test]
    fn public_student_accepts_shortcut_only_training_recipe() {
        let (mut manifest, config, files) = fixture();
        manifest["distillation"]["recipe"]["fm_fraction"] = json!(0.0);
        verify_deployment(&serde_json::to_vec(&manifest).unwrap(), &config, &files).unwrap();
        manifest["distillation"]["recipe"]["fm_fraction"] = json!(-0.1);
        assert!(
            verify_deployment(&serde_json::to_vec(&manifest).unwrap(), &config, &files).is_err()
        );
        manifest["distillation"]["recipe"]["fm_fraction"] = json!(1.1);
        assert!(
            verify_deployment(&serde_json::to_vec(&manifest).unwrap(), &config, &files).is_err()
        );
    }
    #[test]
    fn public_student_rejects_incomplete_recipe_geometry_and_file_bindings() {
        for (pointer, value) in [
            ("/kind", json!("execution_bundle")),
            ("/variant", json!("base")),
            ("/parent_model_id", json!("dm05-libero")),
            ("/definition/chunk_size", json!(10)),
            ("/definition/add_state", json!(false)),
            ("/distillation/step", json!(0)),
            ("/distillation/target_time_keys", json!([])),
            ("/distillation/recipe/velocity_clip", json!(1.0)),
            ("/source/model_sha256", json!("")),
            ("/files/config.json/sha256", json!("f".repeat(64))),
            (
                "/effective_config/snapflow_target_time_embedding",
                json!(false),
            ),
        ] {
            let (mut manifest, config, files) = fixture();
            *manifest.pointer_mut(pointer).unwrap() = value;
            assert!(
                verify_deployment(&serde_json::to_vec(&manifest).unwrap(), &config, &files)
                    .is_err(),
                "accepted {pointer}"
            );
        }
        let (manifest, mut config, files) = fixture();
        config.push(b' ');
        assert!(
            verify_deployment(&serde_json::to_vec(&manifest).unwrap(), &config, &files).is_err()
        );
        assert!(parse_json(br#"{"kind":"model_package","kind":"other"}"#).is_err());
    }
    #[test]
    fn public_libero_student_retains_two_camera_chunk10_contract() {
        let (mut manifest, config, mut files) = fixture();
        let definition = json!({"model_id":"dm05-libero","family":"dm05","cameras":["agentview_image","robot0_eye_in_hand_image"],"image_prompts":["Head","Left wrist"],"state_dim":8,"action_dim":7,"chunk_size":10,"add_state":false,"sampling":{"method":"snapflow1","steps":1}});
        manifest["model_id"] = json!("dm05-libero");
        manifest["parent_model_id"] = json!("dm05-libero");
        manifest["definition"] = definition.clone();
        let mut config: Value = serde_json::from_slice(&config).unwrap();
        config["chunk_size"] = json!(10);
        let raw = serde_json::to_vec(&config).unwrap();
        let sha = hex::encode(Sha256::digest(&raw));
        manifest["files"]["config.json"] = json!({"sha256":sha,"size_bytes":raw.len()});
        files.insert("config.json".into(), (raw.len() as u64, sha));
        config["dexinfer"] = definition;
        manifest["effective_config"] = config;
        verify_deployment(&serde_json::to_vec(&manifest).unwrap(), &raw, &files).unwrap();
        manifest["definition"]["robot_prompt_label"] = json!("franka");
        verify_deployment(&serde_json::to_vec(&manifest).unwrap(), &raw, &files).unwrap();
        manifest["definition"]["robot_prompt_label"] = json!("Franka");
        assert!(
            verify_deployment(&serde_json::to_vec(&manifest).unwrap(), &raw, &files)
                .unwrap_err()
                .to_string()
                .contains("robot_prompt_label")
        );
    }
}
