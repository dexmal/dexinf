//! DM1 TCP policy with native, in-process CUDA inference.
mod contract;
#[cfg(feature = "dm1")]
mod flash;
#[cfg(feature = "dm1")]
mod geometry;
#[cfg(feature = "dm1")]
mod hardware;
#[cfg(feature = "dm1")]
mod history;
#[cfg(feature = "dm1")]
mod input;
#[cfg(feature = "dm1")]
mod native;
mod parity;
#[cfg(feature = "dm1")]
mod prompt;
#[cfg(feature = "dm1")]
mod response;
#[cfg(feature = "dm1")]
mod session;
#[cfg(feature = "dm1")]
mod weights;

use crate::{
    robotwin_wire::Field,
    transport::{MultipartAdapter, MultipartWork, WorkRequest},
};
use anyhow::{Result, ensure};
use dexinf_core::{ActionChunk, Capabilities};

#[cfg(feature = "dm1")]
pub(crate) fn flash_metadata(robot: crate::dm1_wire::Robot) -> serde_json::Value {
    geometry::metadata(robot)
}

pub const ADAPTER: super::Adapter = super::Adapter {
    family: "dm1",
    metadata: contract::metadata,
    parity: parity::verify,
    #[cfg(feature = "dm1")]
    load: Some(session::load),
    #[cfg(not(feature = "dm1"))]
    load: None,
    multipart: Some(MultipartAdapter { prepare, respond }),
};

fn prepare(fields: Vec<Field>, _: &Capabilities) -> Result<MultipartWork> {
    let mut ids = fields.iter().filter(|f| f.name == "session_id");
    let session_id = ids
        .next()
        .map(|f| std::str::from_utf8(&f.bytes).map(str::to_owned))
        .transpose()?;
    ensure!(ids.next().is_none(), "duplicate session_id");
    Ok(MultipartWork {
        batched: false,
        requests: vec![WorkRequest::Multipart { fields, session_id }],
    })
}

fn respond(mut out: Vec<ActionChunk>, batched: bool, _: &Capabilities) -> Result<Vec<u8>> {
    ensure!(!batched && out.len() == 1, "expected one DM1 action chunk");
    Ok(serde_json::to_vec(&out.remove(0))?)
}

#[cfg(test)]
mod tests {
    use crate::{adapters::find, bundle::Bundle};
    use serde_json::{Value, json};
    use sha2::{Digest, Sha256};
    use std::{fs, os::unix::fs::symlink, path::Path};
    use tempfile::TempDir;

    fn hash(bytes: &[u8]) -> String {
        hex::encode(Sha256::digest(bytes))
    }

    fn write_json(path: &Path, value: Value) -> String {
        let raw = serde_json::to_vec(&value).unwrap();
        fs::write(path, &raw).unwrap();
        hash(&raw)
    }

    fn parity_bundle(cases: u64, stages: &[&str]) -> TempDir {
        let directory = TempDir::new().unwrap();
        let root = directory.path();
        fs::create_dir_all(root.join("runtime/bin")).unwrap();
        fs::write(root.join("runtime/bin/dexinf"), b"binary").unwrap();
        let source = hash(b"model");
        let library = super::contract::LIBRARY;
        fs::create_dir_all(root.join("runtime/lib")).unwrap();
        fs::write(root.join(library), b"native").unwrap();
        let target = "nvidia/rtx4090";
        let cameras = json!(["head_camera_rgb", "left_camera_rgb", "right_camera_rgb"]);
        let catalog: Value = serde_json::from_str(super::parity::CATALOG).unwrap();
        let route = &catalog["routes"][target]["1"]["cot"];
        let engine = &catalog["engines"][route["variant"].as_str().unwrap()];
        let manifest = write_json(
            &root.join("manifest.json"),
            json!({
                "schema_version": 2, "kind": "execution_bundle", "family": "dm1",
                "model_id": "dm1-120k", "variant": "piperx", "plan": "dm1/w8a16_graph",
                "source": {"model_sha256": source},
                "target":{"name":target},"runtime_config":{"tp_size":1},
                "contract":{"cameras":cameras,"enable_cot":true,"uses_state":false},
                "runtime": {"executable": "runtime/bin/dexinf","library":library},
                "files": {"runtime/bin/dexinf": {"sha256": hash(b"binary"), "size_bytes": 6},
                          (library):{"sha256":hash(b"native"),"size_bytes":6}},
            }),
        );
        let validation = root.join("validation");
        fs::create_dir(&validation).unwrap();
        let mut requests = Vec::new();
        let mut samples = Vec::new();
        for case in ["joint-slow", "eef-slow"] {
            for frame in (80..150).step_by(5) {
                requests.push(json!({
                    "case":case,"frame":frame,"control_step":6*frame,
                    "history_frames": (frame-80..frame).step_by(5).collect::<Vec<_>>(),
                    "prompt_tokens":2488,"tokens":2,"video_sha":hash(case.as_bytes()),
                    "token_sha256":hash(b"tokens"),"normalized_sha256":hash(b"normalized"),
                    "actions_sha256":hash(b"actions"),
                }));
                samples.push(json!({"case":case,"frame":frame,"seed":42+frame,"sha256":hash(&[frame as u8])}));
            }
        }
        let request = write_json(
            &validation.join("requests.json"),
            json!({"requests":requests,"instruction":"pick up the blue block","cameras":cameras,
                "enable_cot":true,"state":vec![0;14]}),
        );
        let noise = write_json(&validation.join("noise.json"), json!({"noise":samples}));
        let hardware = json!({"host_sha256":hash(b"host"),"gpu_uuid_sha256":[hash(b"gpu")],"routing_sha256":hash(b"route")});
        let record = write_json(
            &validation.join("fixed-input.json"),
            json!({
                "schema_version": 1, "kind": "fixed_input_parity", "status": "passed",
                "bundle_sha256": manifest, "source": {"model_sha256": source},
                "quality_claim":false,
                "evidence":{"comparison":"native_vs_original_engine","backend":"native",
                    "hardware":hardware,"direct_hardware":hardware,
                    "engine_sha":hash(b"native"),"engine_profile":{"mode":"cot","tp":1},
                    "target":target,"direct_engine_sha":engine["engine_sha"],
                    "direct_profile":{"engine_revision":engine["engine_revision"],
                        "transport":engine["transport"],"profile_sha256":route["profile_sha256"]},
                    "trial":1,"http_sha256":hash(b"http"),"direct_sha256":hash(b"ref")},
                "coverage": {
                    "cases": cases, "stages": stages, "request_sha256": request, "noise_sha256": noise,
                },
            }),
        );
        write_json(
            &validation.join("status.json"),
            json!({
                "bundle_sha256": manifest,
                "fixed_input": {
                    "status": "passed", "record": "validation/fixed-input.json", "record_sha256": record,
                },
            }),
        );
        directory
    }

    #[test]
    fn dm1_parity_coverage() {
        let all = ["normalized_actions", "cot_tokens", "actions"];
        assert!(Bundle::open(parity_bundle(28, &all).path(), false).is_ok());
        for (cases, stages, error) in [
            (27, all.as_slice(), "exactly 28"),
            (
                28,
                ["normalized_actions", "cot_tokens"].as_slice(),
                "actions",
            ),
            (28, ["normalized_actions"].as_slice(), "cot_tokens"),
            (28, ["cot_tokens"].as_slice(), "normalized_actions"),
        ] {
            let bundle = parity_bundle(cases, stages);
            let actual = Bundle::open(bundle.path(), false).unwrap_err().to_string();
            assert!(actual.contains(error), "{actual}");
            assert!(Bundle::open(bundle.path(), true).is_ok());
        }
    }

    #[test]
    fn dm1_parity_rejects_rehashed_placeholders_and_mismatched_evidence() {
        for field in [
            "evidence",
            "engine_sha",
            "direct_engine_sha",
            "direct_profile",
            "target",
            "engine_profile",
            "hardware",
            "direct_hardware",
            "requests",
            "noise",
        ] {
            let bundle = parity_bundle(28, &["normalized_actions", "cot_tokens", "actions"]);
            let validation = bundle.path().join("validation");
            let path = validation.join("fixed-input.json");
            let mut record: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
            match field {
                "evidence" => {
                    record.as_object_mut().unwrap().remove(field);
                }
                "requests" | "noise" => {
                    let file = validation.join(format!("{field}.json"));
                    let mut sidecar: Value =
                        serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
                    sidecar[field][0] = json!(0);
                    let key = if field == "requests" {
                        "request_sha256"
                    } else {
                        "noise_sha256"
                    };
                    record["coverage"][key] = json!(write_json(&file, sidecar));
                }
                _ => record["evidence"][field] = json!(hash(b"unrelated")),
            }
            let mut status: Value =
                serde_json::from_slice(&fs::read(validation.join("status.json")).unwrap()).unwrap();
            status["fixed_input"]["record_sha256"] = json!(write_json(&path, record));
            write_json(&validation.join("status.json"), status);
            assert!(Bundle::open(bundle.path(), false).is_err(), "{field}");
            assert!(Bundle::open(bundle.path(), true).is_ok());
        }
    }

    #[test]
    fn dm1_parity_files() {
        for name in ["requests.json", "noise.json"] {
            let bundle = parity_bundle(28, &["normalized_actions", "cot_tokens", "actions"]);
            let root = bundle.path();
            let path = root.join("validation").join(name);
            let original = fs::read(&path).unwrap();
            fs::write(&path, b"{}").unwrap();
            let actual = Bundle::open(root, false).unwrap_err().to_string();
            assert!(
                actual.contains(&format!("SHA256 mismatch: validation/{name}")),
                "{actual}"
            );
            fs::remove_file(&path).unwrap();
            assert!(Bundle::open(root, false).is_err());
            let outside = TempDir::new().unwrap();
            let target = outside.path().join(name);
            fs::write(&target, original).unwrap();
            symlink(target, path).unwrap();
            let actual = Bundle::open(root, false).unwrap_err();
            assert!(
                format!("{actual:#}").contains("bundle symlink is not allowed"),
                "{actual:#}"
            );
            assert!(Bundle::open(root, true).is_ok());
        }
    }

    #[test]
    fn dm1_registration_in_default_and_feature_builds() {
        let adapter = find("dm1").unwrap();
        assert!(adapter.multipart.is_some());
        assert_eq!(adapter.load.is_some(), cfg!(feature = "dm1"));
    }
}
