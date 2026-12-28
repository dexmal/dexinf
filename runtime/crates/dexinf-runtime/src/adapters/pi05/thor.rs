//! Thor-specific precision and calibration bindings. No CUDA is loaded here.
use crate::bundle::Bundle;
use anyhow::{Context, ensure};
use dexinf_model_pi05::config::{TrtAssets, VisionTrtAssets};
use serde_json::Value;
use std::collections::BTreeSet;

pub const PLAN: &str = "thor_fp8_device_kv_full_graph";
pub type Scales = [[f32; 2]; 17];

pub fn validate(bundle: &Bundle) -> anyhow::Result<Option<(TrtAssets, Scales)>> {
    let stage: Value =
        crate::strict_json::from_slice(&bundle.read_file("provenance/stage-build.json")?)?;
    if bundle.string("/target/name")? == "nvidia/thor" {
        ensure!(
            bundle.string("/variant")? == "base"
                && bundle
                    .manifest
                    .pointer("/runtime/pi05/text_geometry/prefix_tokens")
                    == Some(&Value::from(968))
                && stage["geometry"]["prefix_tokens"] == 968,
            "PI0.5 Thor execution requires base 968-token geometry"
        );
    }
    let config = bundle.manifest.pointer("/runtime/pi05/thor");
    if bundle.string("/plan")? != PLAN {
        ensure!(
            config.is_none() && stage["precision"].as_str().unwrap_or("bf16") == "bf16",
            "PI0.5 plan/native precision differs"
        );
        return Ok(None);
    }
    ensure!(
        bundle.string("/target/name")? == "nvidia/thor"
            && bundle.string("/variant")? == "base"
            && stage["precision"] == "thor_fp8"
            && bundle
                .manifest
                .pointer("/runtime/pi05/text_geometry/prefix_tokens")
                == Some(&Value::from(968))
            && bundle
                .manifest
                .pointer("/runtime/pi05/accelerators")
                .is_none(),
        "PI0.5 Thor execution contract differs"
    );
    let config = config
        .and_then(Value::as_object)
        .context("PI0.5 Thor assets missing")?;
    ensure!(
        config.keys().map(String::as_str).collect::<BTreeSet<_>>()
            == BTreeSet::from([
                "helper",
                "provider",
                "engine",
                "vision_build",
                "calibration",
                "helper_build"
            ]),
        "PI0.5 Thor asset roles differ"
    );
    let key = |name: &str| -> anyhow::Result<&str> {
        config[name]
            .as_str()
            .context("PI0.5 Thor asset role must be a string")
    };
    for value in config.values() {
        bundle.file(
            value
                .as_str()
                .context("PI0.5 Thor asset role must be a string")?,
        )?;
    }
    let digest = |name: &str| -> anyhow::Result<&str> {
        Ok(&bundle
            .files
            .get(name)
            .context("PI0.5 Thor asset not inventoried")?
            .sha256)
    };
    let read = |name: &str| -> anyhow::Result<Value> {
        crate::strict_json::from_slice(&bundle.read_file(key(name)?)?)
    };
    let vision = read("vision_build")?;
    ensure!(
        vision["scope"] == "pi05-thor-tensorrt-vision-build"
            && vision["target"] == "sm_110"
            && vision["precision"] == "fp8"
            && vision["fp8_scope"] == "mlp-only"
            && vision["quantized_linears"]
                .as_array()
                .is_some_and(|v| v.len() == 54)
            && vision["source_vision_sha256"] == digest(bundle.string("/runtime/pi05/vision")?)?
            && vision["engine_sha256"] == digest(key("engine")?)?
            && vision["input_shape"] == serde_json::json!([2, 3, 224, 224])
            && vision["output_shape"] == serde_json::json!([2, 256, 2048]),
        "PI0.5 Thor vision identity differs"
    );
    let calibration = read("calibration")?;
    ensure!(
        calibration["scope"] == "pi05-thor-nvfp4-calibration"
            && calibration["effective_weight_sha256"]
                == bundle.string("/source/effective_weight_sha256")?
            && calibration["vision_sha256"] == digest(key("engine")?)?
            && calibration["global_scales"]
                .as_object()
                .is_some_and(|v| v.len() == 1 && v.contains_key("968")),
        "PI0.5 Thor calibration identity differs"
    );
    let scales: Scales = serde_json::from_value(calibration["global_scales"]["968"].clone())?;
    ensure!(
        scales.iter().flatten().all(|v| v.is_finite() && *v > 0.0),
        "PI0.5 Thor calibration requires positive finite 17x2 ranges"
    );
    let helper = read("helper_build")?;
    ensure!(
        helper["scope"] == "pi05-thor-vision-runtime-build"
            && helper["library_sha256"] == digest(key("helper")?)?
            && helper["provider_sha256"] == digest(key("provider")?)?,
        "PI0.5 Thor TensorRT helper/provider identity differs"
    );
    Ok(Some((
        TrtAssets {
            provider: bundle.file(key("provider")?)?,
            vision: Some(VisionTrtAssets {
                helper: bundle.file(key("helper")?)?,
                engine: bundle.file(key("engine")?)?,
                prefix_tokens: 968,
            }),
            prefix: None,
        },
        scales,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::{FileRecord, sha256_file};
    use serde_json::json;

    fn write(bundle: &mut Bundle, name: &str, value: Value) {
        let path = bundle.root.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        bundle.files.insert(
            name.into(),
            FileRecord {
                sha256: sha256_file(&path).unwrap(),
                size_bytes: path.metadata().unwrap().len(),
            },
        );
    }
    fn fixture() -> (tempfile::TempDir, Bundle) {
        let temp = tempfile::tempdir().unwrap();
        let mut bundle = Bundle {
            root: temp.path().into(),
            sha256: "fixture".into(),
            files: Default::default(),
            candidate: true,
            manifest: json!({
                "plan": PLAN, "variant":"base", "target":{"name":"nvidia/thor"},
                "source":{"effective_weight_sha256":"effective"},
                "runtime":{"pi05":{"vision":"vision", "text_geometry":{"prefix_tokens":968},
                    "thor":{"helper":"helper", "provider":"provider", "engine":"engine",
                        "vision_build":"vision-build", "helper_build":"helper-build", "calibration":"calibration"}}}}),
        };
        for name in ["vision", "helper", "provider", "engine"] {
            write(&mut bundle, name, json!(name));
        }
        write(
            &mut bundle,
            "provenance/stage-build.json",
            json!({"precision":"thor_fp8", "geometry":{"prefix_tokens":968}}),
        );
        let vision = json!({"scope":"pi05-thor-tensorrt-vision-build", "target":"sm_110",
            "precision":"fp8", "fp8_scope":"mlp-only", "quantized_linears":vec!["linear";54],
            "source_vision_sha256":bundle.files["vision"].sha256,
            "engine_sha256":bundle.files["engine"].sha256,
            "input_shape":[2,3,224,224], "output_shape":[2,256,2048]});
        write(&mut bundle, "vision-build", vision);
        let helper = json!({"scope":"pi05-thor-vision-runtime-build",
            "library_sha256":bundle.files["helper"].sha256,
            "provider_sha256":bundle.files["provider"].sha256});
        write(&mut bundle, "helper-build", helper);
        let calibration = json!({"scope":"pi05-thor-nvfp4-calibration",
            "effective_weight_sha256":"effective", "vision_sha256":bundle.files["engine"].sha256,
            "global_scales":{"968":vec![[1.0,2.0];17]}});
        write(&mut bundle, "calibration", calibration);
        (temp, bundle)
    }
    #[test]
    fn calibrated_thor_assets_load_without_cuda() {
        let (_temp, bundle) = fixture();
        let (trt, scales) = validate(&bundle).unwrap().unwrap();
        assert_eq!(trt.vision.unwrap().prefix_tokens, 968);
        assert_eq!(scales, [[1.0, 2.0]; 17]);
    }
    #[test]
    fn calibration_and_provider_tampering_are_rejected() {
        for (role, field, value) in [
            ("calibration", "effective_weight_sha256", json!("wrong")),
            ("calibration", "vision_sha256", json!("wrong")),
            (
                "calibration",
                "global_scales",
                json!({"968":vec![[0.0,2.0];17]}),
            ),
            (
                "calibration",
                "global_scales",
                json!({"968":vec![[1.0,2.0];16]}),
            ),
            (
                "calibration",
                "global_scales",
                json!({"522":vec![[1.0,2.0];17]}),
            ),
            ("vision-build", "precision", json!("fp16")),
            ("vision-build", "source_vision_sha256", json!("wrong")),
            ("helper-build", "provider_sha256", json!("wrong")),
        ] {
            let (_temp, mut bundle) = fixture();
            let mut report: Value =
                serde_json::from_slice(&bundle.read_file(role).unwrap()).unwrap();
            report[field] = value;
            write(&mut bundle, role, report);
            assert!(validate(&bundle).is_err(), "{role}/{field}");
        }
    }
    #[test]
    fn mixed_bundle_cannot_omit_assets_or_claim_bf16() {
        let (_temp, mut bundle) = fixture();
        bundle.manifest["plan"] = json!("bf16_device_kv_full_graph");
        assert!(validate(&bundle).is_err());
        bundle.manifest["plan"] = json!(PLAN);
        bundle.manifest["runtime"]["pi05"]
            .as_object_mut()
            .unwrap()
            .remove("thor");
        assert!(validate(&bundle).is_err());
    }
}
