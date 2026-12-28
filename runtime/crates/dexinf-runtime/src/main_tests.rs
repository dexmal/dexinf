//! Exercise the parsed public commands with a registered CPU adapter. These
//! tests deliberately need none of the existing model-family Cargo features.
use super::*;
use dexinf_core::{ActionChunk, Capabilities, ModelSession};
use dexinf_runtime::{
    adapters::{Adapter, LoadedModel},
    bundle::{Bundle, sha256_file},
    device::DeviceSelector,
    factory::RuntimeSession,
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, ffi::OsString, fs};

struct CpuSession {
    capabilities: Capabilities,
    device: i32,
}
impl ModelSession for CpuSession {
    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }
    fn infer(&mut self, request: InferenceRequest) -> anyhow::Result<ActionChunk> {
        Ok(ActionChunk {
            execution_mode: None,
            schema_version: 1,
            model_id: self.capabilities.model_id.clone(),
            bundle_sha256: self.capabilities.bundle_sha256.clone(),
            actions: vec![vec![request.state[0] as f32 + self.device as f32]],
            shape: [1, 1],
            timings: BTreeMap::new(),
            request_id: request.request_id,
            cot: None,
            normalized: None,
            noise_sha256: None,
        })
    }
}
impl RuntimeSession for CpuSession {
    fn set_diagnostic_noise(&mut self, _: &[u8], _: bool) -> anyhow::Result<String> {
        anyhow::bail!("CPU fixture does not accept diagnostic noise")
    }
}
fn load_cpu(bundle: Bundle, device: DeviceSelector, _: usize) -> anyhow::Result<LoadedModel> {
    Ok(LoadedModel {
        session: Box::new(CpuSession {
            capabilities: Capabilities {
                execution_mode: None,
                schema_version: 1,
                model_id: bundle.string("/model_id")?.into(),
                family: bundle.string("/family")?.into(),
                variant: "base".into(),
                cameras: vec![],
                state_dim: 1,
                action_dim: 1,
                chunk_size: 1,
                batch_size: 1,
                bundle_sha256: bundle.sha256,
                candidate: bundle.candidate,
                text_geometry: None,
            },
            device: device.cuda_ordinal(),
        }),
        metadata: json!({}),
    })
}
fn stop_at_worker(_: Bundle, device: DeviceSelector, _: usize) -> anyhow::Result<LoadedModel> {
    anyhow::bail!(
        "CPU startup sentinel: {} on {}",
        device,
        std::thread::current().name().unwrap_or("unnamed")
    )
}
fn metadata(_: &Bundle, _: DeviceSelector, _: Option<u64>) -> anyhow::Result<Value> {
    Ok(json!({}))
}
fn parity(_: &Bundle, _: &Value) -> anyhow::Result<()> {
    Ok(())
}
static ADAPTERS: &[Adapter] = &[
    Adapter {
        family: "cli-test-family",
        metadata,
        parity,
        load: Some(load_cpu),
        multipart: None,
    },
    Adapter {
        family: "cli-startup-family",
        metadata,
        parity,
        load: Some(stop_at_worker),
        multipart: None,
    },
    Adapter {
        family: "cli-disabled-family",
        metadata,
        parity,
        load: None,
        multipart: None,
    },
];

fn fixture(family: &str) -> tempfile::TempDir {
    let temp = tempfile::tempdir().unwrap();
    fs::create_dir_all(temp.path().join("runtime/bin")).unwrap();
    let executable = temp.path().join("runtime/bin/dexinf");
    fs::copy(std::env::current_exe().unwrap(), &executable).unwrap();
    let manifest = json!({
        "schema_version": 2, "kind": "execution_bundle",
        "model_id": "cli-test-model", "family": family,
        "variant": "base", "plan": "cpu-test",
        "runtime": {"executable": "runtime/bin/dexinf"},
        "files": {"runtime/bin/dexinf": {
            "sha256": sha256_file(&executable).unwrap(),
            "size_bytes": fs::metadata(&executable).unwrap().len()
        }}
    });
    fs::write(
        temp.path().join("manifest.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    fs::write(
        temp.path().join("request.json"),
        br#"{"instruction":"move","images":{},"state":[3],"request_id":"cli-request"}"#,
    )
    .unwrap();
    temp
}
fn command(temp: &tempfile::TempDir, name: &str) -> Command {
    let mut args: Vec<OsString> = ["dexinf", name, "--bundle"]
        .into_iter()
        .map(OsString::from)
        .collect();
    args.push(temp.path().into());
    args.extend(["--candidate", "--device", "cuda:7"].map(OsString::from));
    if name == "infer" {
        args.push("--request".into());
        args.push(temp.path().join("request.json").into());
        args.push("--out".into());
        args.push(temp.path().join("output.json").into());
    }
    Cli::try_parse_from(args).unwrap().command
}

#[test]
fn public_infer_dispatches_a_new_family_without_existing_family_features() {
    let temp = fixture("cli-test-family");
    let bundle = Bundle::open(temp.path(), true).unwrap();
    run(command(&temp, "infer"), ADAPTERS).unwrap();
    let output: Value =
        serde_json::from_slice(&fs::read(temp.path().join("output.json")).unwrap()).unwrap();
    assert_eq!(output["actions"], json!([[10.0]]));
    assert_eq!(output["request_id"], "cli-request");
    assert_eq!(output["bundle_sha256"], bundle.sha256);

    let request_path = temp.path().join("request.json");
    let mut request: Value = serde_json::from_slice(&fs::read(&request_path).unwrap()).unwrap();
    request["session_id"] = json!("episode-1");
    fs::write(request_path, serde_json::to_vec(&request).unwrap()).unwrap();
    let error = run(command(&temp, "infer"), ADAPTERS).unwrap_err();
    assert!(
        error.is::<dexinf_core::RequestValidationError>(),
        "{error:#}"
    );
}

#[test]
fn public_infer_rejects_unknown_and_uncompiled_adapters() {
    for (family, expected) in [
        ("cli-unknown-family", "is not registered"),
        ("cli-disabled-family", "is not compiled"),
    ] {
        let temp = fixture(family);
        let error = run(command(&temp, "infer"), ADAPTERS).unwrap_err();
        assert!(error.to_string().contains(expected), "{error:#}");
        assert!(!temp.path().join("output.json").exists());
    }
}

#[test]
fn public_command_checks_executable_identity_before_adapter_dispatch() {
    let temp = fixture("cli-test-family");
    let executable = temp.path().join("runtime/bin/dexinf");
    fs::write(&executable, b"another executable").unwrap();
    let manifest_path = temp.path().join("manifest.json");
    let mut manifest: Value = serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    manifest["files"]["runtime/bin/dexinf"] = json!({
        "sha256": sha256_file(&executable).unwrap(),
        "size_bytes": fs::metadata(&executable).unwrap().len()
    });
    fs::write(manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    for name in ["infer", "serve"] {
        let error = run(command(&temp, name), ADAPTERS).unwrap_err();
        assert!(
            error.to_string().contains("running executable differs"),
            "{error:#}"
        );
    }
    assert!(!temp.path().join("output.json").exists());
}

#[cfg(feature = "http-runtime")]
#[test]
fn public_serve_dispatches_a_new_family_with_only_the_http_feature() {
    let temp = fixture("cli-startup-family");
    // The sentinel fails before listener creation, after the real CLI has
    // selected the registration and the service owner thread calls its loader.
    let error = run(command(&temp, "serve"), ADAPTERS).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("CPU startup sentinel: cuda:7 on dexinf-model"),
        "{error:#}"
    );
}

#[test]
fn local_request_resolves_history_images_and_preserves_state_precision() {
    let temp = tempfile::tempdir().unwrap();
    let request = temp.path().join("request.json");
    fs::write(temp.path().join("view.jpg"), [0xff, 0xd8]).unwrap();
    let json = json!({
        "images": {"head":{"path":"view.jpg"}},
        "history_images":{"head":[{"path":"view.jpg"}]},
        "instruction":"move", "state":[1.00000000003],
        "obs_timestamp_s":12.25, "control_step":8, "seed":42,
        "enable_cot":true, "session_id":"episode"
    });
    fs::write(&request, serde_json::to_vec(&json).unwrap()).unwrap();
    let input = read_local_request(&request).unwrap();
    let images = input.history_images.unwrap();
    assert_eq!(input.images["head"].data, images["head"][0].data);
    assert_eq!(images["head"][0].encoding, "jpeg");
    assert_eq!(input.state[0], 1.00000000003);
    assert_eq!(input.obs_timestamp_s, Some(12.25));
    assert_eq!(input.control_step, Some(8));
    assert_eq!(input.seed, Some(42));
    assert_eq!(input.enable_cot, Some(true));
    assert_eq!(input.session_id.as_deref(), Some("episode"));
}
