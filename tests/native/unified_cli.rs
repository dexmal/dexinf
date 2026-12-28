use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, path::Path, process::Command};

fn hash(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn candidate_bundle(root: &Path, executable: &[u8]) {
    fs::create_dir_all(root.join("runtime/bin")).unwrap();
    fs::write(root.join("runtime/bin/dexinf"), executable).unwrap();
    let manifest = json!({
        "schema_version": 2, "kind": "execution_bundle", "model_id": "dm05-libero",
        "family": "dm05", "variant": "base", "plan": "bf16_mixed",
        "runtime": {"executable": "runtime/bin/dexinf"},
        "files": {"runtime/bin/dexinf": {"sha256": hash(executable), "size_bytes": executable.len()}}
    });
    fs::write(
        root.join("manifest.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
}

#[test]
fn one_binary_exposes_serving_and_local_tools() {
    for subcommand in [
        "serve",
        "infer",
        "pack-weights",
        "verify-golden",
        "inspect-weights",
        "validate",
    ] {
        let result = Command::new(env!("CARGO_BIN_EXE_dexinf"))
            .args([subcommand, "--help"])
            .output()
            .unwrap();
        assert!(result.status.success(), "{subcommand}: {:?}", result.stderr);
        assert!(String::from_utf8_lossy(&result.stdout).contains(&format!("dexinf {subcommand}")));
    }
    let invalid = Command::new(env!("CARGO_BIN_EXE_dexinf"))
        .args(["serve", "--bundle", ".", "--port", "0"])
        .output()
        .unwrap();
    assert!(!invalid.status.success());
}

#[test]
fn serving_and_inference_reject_the_removed_thor_mode_switch() {
    for subcommand in ["serve", "infer"] {
        let result = Command::new(env!("CARGO_BIN_EXE_dexinf"))
            .args([subcommand, "--thor-fp8"])
            .output()
            .unwrap();
        assert!(!result.status.success());
        assert!(
            String::from_utf8_lossy(&result.stderr).contains("unexpected argument '--thor-fp8'")
        );
    }
}

#[test]
fn candidate_mode_still_checks_current_executable_identity() {
    let temp = tempfile::tempdir().unwrap();
    candidate_bundle(temp.path(), b"another binary");
    let result = Command::new(env!("CARGO_BIN_EXE_dexinf"))
        .arg("serve")
        .arg("--bundle")
        .arg(temp.path())
        .arg("--candidate")
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("running executable differs"));
}

#[test]
fn candidate_flag_does_not_turn_a_missing_parity_record_into_a_release() {
    let temp = tempfile::tempdir().unwrap();
    candidate_bundle(
        temp.path(),
        &fs::read(env!("CARGO_BIN_EXE_dexinf")).unwrap(),
    );
    let result = Command::new(env!("CARGO_BIN_EXE_dexinf"))
        .arg("serve")
        .arg("--bundle")
        .arg(temp.path())
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("validation/status.json"));
}

#[test]
fn version_two_rejects_multiple_executable_roles() {
    let temp = tempfile::tempdir().unwrap();
    candidate_bundle(temp.path(), b"test binary");
    let path = temp.path().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    manifest["runtime"]["server"] = "runtime/bin/dexinf".into();
    fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    let error = dexinf_runtime::bundle::Bundle::open(temp.path(), true).unwrap_err();
    assert!(error.to_string().contains("one runtime executable"));
}

#[test]
fn pi05_service_metadata_uses_the_single_inventoried_executable() {
    let temp = tempfile::tempdir().unwrap();
    candidate_bundle(temp.path(), b"single executable");
    let path = temp.path().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    manifest["family"] = "pi05".into();
    manifest["source"] = json!({"model_sha256": "a".repeat(64)});
    manifest["runtime"]["pi05"] = json!({
        "native_library_manifest": "provenance/native.json",
        "sampling": {"mode": "snapflow1", "diffusion_steps": 1}
    });
    fs::create_dir_all(temp.path().join("provenance")).unwrap();
    for name in ["provenance/native.json", "provenance/model-build.json"] {
        let bytes = br#"{"torch_version":"fixture","cuda_version":"fixture","cxx11_abi":true}"#;
        fs::write(temp.path().join(name), bytes).unwrap();
        manifest["files"][name] = json!({"sha256":hash(bytes), "size_bytes":bytes.len()});
    }
    fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    let bundle = dexinf_runtime::bundle::Bundle::open(temp.path(), true).unwrap();
    let metadata = dexinf_runtime::metadata::service_metadata(&bundle, 2, Some(42)).unwrap();
    assert_eq!(metadata["server_sha256"], hash(b"single executable"));
    assert_eq!(metadata["sampling_steps"], 1);
    assert_eq!(metadata["device_index"], 2);
    assert_eq!(metadata["noise_mode"], "request_local");
    assert_eq!(metadata["noise_seed"], 42);
}

#[test]
fn archived_bundles_are_readable_but_require_rebuilding_to_execute() {
    let temp = tempfile::tempdir().unwrap();
    candidate_bundle(temp.path(), b"archived binary");
    let path = temp.path().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    manifest["schema_version"] = 1.into();
    manifest["runtime"] = json!({"server":"runtime/bin/dexinf", "infer":"runtime/bin/dexinf"});
    fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    let bundle = dexinf_runtime::bundle::Bundle::open(temp.path(), true).unwrap();
    assert!(
        bundle
            .verify_executable()
            .unwrap_err()
            .to_string()
            .contains("legacy bundle")
    );
}

#[cfg(not(feature = "http-runtime"))]
#[test]
fn serving_reports_missing_http_transport_without_a_python_launcher() {
    let temp = tempfile::tempdir().unwrap();
    candidate_bundle(
        temp.path(),
        &fs::read(env!("CARGO_BIN_EXE_dexinf")).unwrap(),
    );
    let result = Command::new(env!("CARGO_BIN_EXE_dexinf"))
        .arg("serve")
        .arg("--bundle")
        .arg(temp.path())
        .arg("--candidate")
        .env("PATH", "/nonexistent")
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("built without HTTP serving support"));
}

#[cfg(all(feature = "http-runtime", not(feature = "native-runtime")))]
#[test]
fn http_only_serving_reaches_the_adapter_compilation_check() {
    let temp = tempfile::tempdir().unwrap();
    candidate_bundle(
        temp.path(),
        &fs::read(env!("CARGO_BIN_EXE_dexinf")).unwrap(),
    );
    let result = Command::new(env!("CARGO_BIN_EXE_dexinf"))
        .args(["serve", "--bundle"])
        .arg(temp.path())
        .arg("--candidate")
        .env("PATH", "/nonexistent")
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("Model family dm05 is not compiled"));
}

#[cfg(not(feature = "native-runtime"))]
#[test]
fn local_inference_reaches_the_adapter_compilation_check() {
    let temp = tempfile::tempdir().unwrap();
    candidate_bundle(
        temp.path(),
        &fs::read(env!("CARGO_BIN_EXE_dexinf")).unwrap(),
    );
    let request = temp.path().join("request.json");
    fs::write(
        &request,
        br#"{"instruction":"test","images":{},"state":[]}"#,
    )
    .unwrap();
    let out = temp.path().join("output.json");
    let result = Command::new(env!("CARGO_BIN_EXE_dexinf"))
        .args(["infer", "--bundle"])
        .arg(temp.path())
        .arg("--candidate")
        .arg("--request")
        .arg(request)
        .arg("--out")
        .arg(&out)
        .env("PATH", "/nonexistent")
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("Model family dm05 is not compiled"));
    assert!(!out.exists());
}
