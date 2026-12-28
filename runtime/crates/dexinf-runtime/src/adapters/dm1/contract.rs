use crate::{bundle::Bundle, device::DeviceSelector};
use anyhow::{Context, Result, ensure};
use dexinf_core::target::{self, Target};
use serde::Deserialize;
use serde_json::{Value, json};
#[cfg(feature = "dm1")]
use sha2::{Digest, Sha256};
use std::path::PathBuf;
#[cfg(feature = "dm1")]
use std::{
    fs::{File, OpenOptions},
    io::{Read, Seek, Write},
    os::unix::fs::{MetadataExt, OpenOptionsExt},
};

const EXECUTABLE: &str = "runtime/bin/dexinf";
const CONFIG: &str = "runtime_config.json";
pub(super) const LIBRARY: &str = "runtime/lib/libdexinf_dm1.so";
const WEIGHTS_SIZE: u64 = 21_598_151_696;
const WEIGHTS_HEADER_SIZE: u64 = 113_416;
const WEIGHTS_HEADER_SHA256: &str =
    "6f2e957f27558675854fdd0db68e13fce29ab6fd7ac7af1765a1dddfab5a4576";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Config {
    pub(super) checkpoint_dir: PathBuf,
    config_sha256: String,
    norm_stats_sha256: String,
    model_safetensors_header_sha256: String,
    model_safetensors_size_bytes: u64,
    model_safetensors_sha256: String,
    pub infer_preset: String,
    pub tp_size: usize,
    pub num_replicas: usize,
    speculative_cot: bool,
    pub(super) speculative_cot_k: u8,
}

#[cfg(feature = "dm1")]
impl Config {
    pub(super) fn verify_weights(&self) -> Result<File> {
        let path = self.checkpoint_dir.join("model.safetensors");
        let mut file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(&path)
            .with_context(|| format!("cannot open DM1 weights: {}", path.display()))?;
        let before = file.metadata()?;
        ensure!(before.is_file(), "DM1 weights must be a regular file");
        ensure!(before.len() == WEIGHTS_SIZE, "DM1 weights size mismatch");

        let mut length = [0; 8];
        file.read_exact(&mut length)?;
        ensure!(
            u64::from_le_bytes(length) == WEIGHTS_HEADER_SIZE,
            "DM1 safetensors header length mismatch"
        );
        let mut header = vec![0; WEIGHTS_HEADER_SIZE as usize];
        file.read_exact(&mut header)?;
        ensure!(
            hex::encode(Sha256::digest(&header)) == WEIGHTS_HEADER_SHA256,
            "DM1 safetensors header SHA256 mismatch"
        );

        // Keep an immutable copy of exactly the bytes hashed. Mapping the
        // original descriptor would still allow concurrent writes and SIGBUS.
        let mut snapshot = super::weights::snapshot()?;
        snapshot.write_all(&length)?;
        snapshot.write_all(&header)?;
        let mut hash = Sha256::new();
        hash.update(length);
        hash.update(&header);
        let mut total = length.len() as u64 + WEIGHTS_HEADER_SIZE;
        let mut buffer = vec![0; 1024 * 1024];
        loop {
            let count = file.read(&mut buffer)?;
            if count == 0 {
                break;
            }
            total += count as u64;
            ensure!(
                total <= WEIGHTS_SIZE,
                "DM1 weights grew during verification"
            );
            snapshot
                .write_all(&buffer[..count])
                .context("staging DM1 weights in host memory")?;
            hash.update(&buffer[..count]);
        }
        let after = file.metadata()?;
        ensure!(
            total == WEIGHTS_SIZE
                && after.len() == before.len()
                && after.mtime() == before.mtime()
                && after.mtime_nsec() == before.mtime_nsec()
                && after.ctime() == before.ctime()
                && after.ctime_nsec() == before.ctime_nsec(),
            "DM1 weights changed during verification"
        );
        ensure!(
            hex::encode(hash.finalize()) == self.model_safetensors_sha256,
            "DM1 safetensors SHA256 mismatch"
        );
        super::weights::seal(&snapshot)?;
        snapshot.rewind()?;
        Ok(snapshot)
    }
}

fn validate_topology(cot: bool, cfg: &Config, target: &str) -> Result<()> {
    ensure!(
        matches!(cfg.tp_size, 1 | 2 | 4 | 8) && cfg.num_replicas == 1,
        "DM1 requires one TP1, TP2, TP4 or TP8 replica"
    );
    let mode = if cot { "cot" } else { "nocot" };
    let k = match (cot, target, cfg.tp_size) {
        (false, _, _) => 0,
        (true, "nvidia/h100", 1) => 4,
        (true, "nvidia/h100", 2) | (true, "nvidia/pro6000", 2 | 8) => 6,
        (true, _, _) => 8,
    };
    ensure!(
        cfg.infer_preset == format!("piperx_{mode}_tp{}", cfg.tp_size)
            && cfg.speculative_cot == cot
            && cfg.speculative_cot_k == k,
        "DM1 preset or speculative width differs from target, TP or CoT mode"
    );
    Ok(())
}

fn validate_target(bundle: &Bundle) -> Result<&'static Target> {
    let target = target::lookup(bundle.string("/target/name")?)?;
    ensure!(
        matches!(
            target.name.as_str(),
            "nvidia/rtx4090" | "nvidia/pro6000" | "nvidia/h100"
        ),
        "unsupported DM1 deployment target {}",
        target.name
    );
    ensure!(
        bundle.manifest["target"]["cuda_arch"] == target.cuda_arch,
        "DM1 target {} requires {}",
        target.name,
        target.cuda_arch
    );
    target.require_compute_capability(bundle.string("/target/compute_capability")?)?;
    target.require_declared_compute_capabilities(&bundle.manifest["target"])?;
    Ok(target)
}

pub(super) fn read(bundle: &Bundle) -> Result<(Config, &'static Target, Value)> {
    let catalog: Value = serde_json::from_str(super::parity::CATALOG)?;
    let model_id = bundle.string("/model_id")?;
    let checkpoint = &catalog["checkpoints"][model_id];
    ensure!(checkpoint.is_object(), "unknown DM1 model ID: {model_id}");
    read_with_checkpoint(bundle, model_id, checkpoint)
}

fn read_with_checkpoint(
    bundle: &Bundle,
    model_id: &str,
    checkpoint: &Value,
) -> Result<(Config, &'static Target, Value)> {
    let m = &bundle.manifest;
    ensure!(
        m["family"] == "dm1"
            && m["kind"] == "execution_bundle"
            && m["schema_version"] == 2
            && m["model_id"] == model_id
            && m["variant"] == "piperx_history16"
            && m["plan"] == "dm1/w8a16_graph",
        "invalid DM1 bundle"
    );
    let target = validate_target(bundle)?;
    ensure!(
        m["runtime"] == json!({"executable": EXECUTABLE, "config": CONFIG, "library": LIBRARY}),
        "incorrect DM1 native runtime manifest"
    );
    let assets = [
        EXECUTABLE,
        LIBRARY,
        CONFIG,
        "config.json",
        "norm_stats.json",
        "tokenizer.json",
    ];
    ensure!(
        bundle.files.len() == assets.len()
            && assets.iter().all(|name| bundle.files.contains_key(*name)),
        "incorrect DM1 native bundle inventory"
    );
    let files = ["config.json", "norm_stats.json", "tokenizer.json"];
    ensure!(
        ["metadata", "hf_metadata", "dm1_flash_metadata"]
            .into_iter()
            .any(|key| {
                files
                    .iter()
                    .all(|&name| checkpoint[key][name] == bundle.files[name].sha256)
            }),
        "unexpected DM1 checkpoint digest set for config.json, norm_stats.json, or tokenizer.json"
    );
    for name in files {
        bundle.verify_file(name)?;
    }
    for name in [EXECUTABLE, LIBRARY] {
        bundle.verify_file(name)?;
    }
    let cfg = crate::strict_json::from_slice(&bundle.read_file(CONFIG)?)?;
    ensure!(
        cfg == m["runtime_config"],
        "runtime_config.json differs from manifest"
    );
    let contract = &m["contract"];
    ensure!(
        contract["cameras"] == json!(["head_camera_rgb", "left_camera_rgb", "right_camera_rgb"])
            && contract["image_resolution"] == json!([640, 480])
            && contract["state_dim"] == 14
            && contract["uses_state"] == false
            && contract["action_dim"] == 64
            && contract["chunk_size"] == 50
            && contract["history_frames"] == 16
            && contract["history_hz"].as_f64() == Some(1.0),
        "incorrect DM1 observation/action contract"
    );
    let cot = contract["enable_cot"]
        .as_bool()
        .context("missing enable_cot")?;
    let parsed: Config = serde_json::from_value(cfg)?;
    validate_topology(cot, &parsed, &target.name)?;
    ensure!(
        parsed.checkpoint_dir.is_absolute() && parsed.checkpoint_dir.is_dir(),
        "missing absolute DM1 checkpoint directory"
    );
    ensure!(
        parsed.checkpoint_dir.canonicalize()? == parsed.checkpoint_dir,
        "DM1 checkpoint directory must be canonical"
    );
    ensure!(
        parsed.checkpoint_dir.to_str() == m["source"]["checkpoint_dir"].as_str(),
        "checkpoint_dir differs from source"
    );
    for (digest, name) in [
        (&parsed.config_sha256, "config.json"),
        (&parsed.norm_stats_sha256, "norm_stats.json"),
    ] {
        ensure!(
            bundle
                .files
                .get(name)
                .is_some_and(|record| &record.sha256 == digest)
                && m["source"]["files"][name]["sha256"] == digest.as_str(),
            "incorrect checkpoint binding for {name}"
        );
    }
    ensure!(
        m["source"]["files"]["tokenizer.json"]["sha256"] == bundle.files["tokenizer.json"].sha256,
        "incorrect checkpoint binding for tokenizer.json"
    );
    let weights = &m["source"]["external_weights"];
    let expected_sha = &checkpoint["weights_sha256"];
    ensure!(
        expected_sha == &parsed.model_safetensors_sha256
            && parsed.model_safetensors_header_sha256 == WEIGHTS_HEADER_SHA256
            && parsed.model_safetensors_size_bytes == WEIGHTS_SIZE
            && &weights["sha256"] == expected_sha
            && weights["header_sha256"] == WEIGHTS_HEADER_SHA256
            && weights["header_size_bytes"] == WEIGHTS_HEADER_SIZE
            && weights["size_bytes"] == WEIGHTS_SIZE,
        "incorrect checkpoint weight binding"
    );
    let mode = if cot { "cot" } else { "nocot" };
    let profile = json!({"target": target.name, "mode": mode, "tp": parsed.tp_size});
    Ok((parsed, target, profile))
}

pub(super) fn metadata(bundle: &Bundle, device: DeviceSelector, _: Option<u64>) -> Result<Value> {
    let (cfg, _, profile) = read(bundle)?;
    Ok(describe(bundle, device, &cfg, &profile))
}
pub(super) fn describe(
    bundle: &Bundle,
    device: DeviceSelector,
    cfg: &Config,
    profile: &Value,
) -> Value {
    json!({"infer_preset": cfg.infer_preset, "tp_size": cfg.tp_size, "num_replicas": cfg.num_replicas,
        "speculative_cot_k": cfg.speculative_cot_k,
        "model_safetensors_sha256": cfg.model_safetensors_sha256,
        "backend": "native",
        "target": profile["target"],
        "engine_sha": bundle.files[LIBRARY].sha256,
        "engine_profile": {"mode": profile["mode"], "tp": profile["tp"]},
        "history_frames":16, "history_hz":1.0, "image_resolution":[640,480], "uses_state":false,
        "multipart_encodings":["rgb","jpeg"], "multipart_diagnostics": true,
        "enable_cot": bundle.manifest["contract"]["enable_cot"], "device":device.to_string()})
}

#[cfg(feature = "dm1")]
pub(super) fn first_gpu(
    visible: Option<&str>,
    device: DeviceSelector,
    cfg: &Config,
    index: usize,
) -> Result<usize> {
    ensure!(index < cfg.num_replicas, "replica index out of bounds");
    let first = device.cuda_ordinal() as usize;
    if let Some(visible) = visible {
        let ids: Vec<_> = visible.split(',').map(str::trim).collect();
        let all = ids
            .get(first..first + cfg.tp_size * cfg.num_replicas)
            .context("too few visible CUDA devices for preset")?;
        ensure!(
            all.iter().all(|id| !id.is_empty() && *id != "-1")
                && all.iter().collect::<std::collections::BTreeSet<_>>().len() == all.len(),
            "invalid or overlapping visible CUDA devices"
        );
    }
    Ok(first + index * cfg.tp_size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    const MODEL_ID: &str = "dm1-3view-midtrain-ecot10-6000";
    const WEIGHTS_SHA256: &str = "50308caf259a0daad51c87037279b4915ab5099d3d8410747f6a2d73c6fbdd3c";
    const RTX4090: &str = "nvidia/rtx4090";
    const PRO6000: &str = "nvidia/pro6000";
    const H100: &str = "nvidia/h100";

    fn config(tp: usize, cot: bool, k: u8) -> Value {
        let mode = if cot { "cot" } else { "nocot" };
        json!({
            "checkpoint_dir": "/c",
            "config_sha256": "a".repeat(64),
            "norm_stats_sha256": "a".repeat(64),
            "model_safetensors_sha256": WEIGHTS_SHA256,
            "model_safetensors_header_sha256": WEIGHTS_HEADER_SHA256,
            "model_safetensors_size_bytes": WEIGHTS_SIZE,
            "infer_preset": format!("piperx_{mode}_tp{tp}"),
            "tp_size": tp,
            "num_replicas": 1,
            "speculative_cot": cot,
            "speculative_cot_k": k
        })
    }

    #[test]
    fn modes_bind_target_tp_replica_and_width() {
        for target in [RTX4090, PRO6000, H100] {
            for tp in [1_usize, 2, 4, 8] {
                let width = match target {
                    H100 => [4, 6, 8, 8],
                    PRO6000 => [8, 6, 8, 6],
                    _ => [8, 8, 8, 8],
                }[tp.ilog2() as usize];
                for (cot, k) in [(false, 0), (true, width)] {
                    let mut cfg: Config = serde_json::from_value(config(tp, cot, k)).unwrap();
                    validate_topology(cot, &cfg, target).unwrap();
                    assert!(validate_topology(!cot, &cfg, target).is_err());
                    cfg.speculative_cot_k = if k == 4 { 8 } else { 4 };
                    assert!(validate_topology(cot, &cfg, target).is_err());
                    cfg.speculative_cot_k = k;
                    cfg.num_replicas = 2;
                    assert!(validate_topology(cot, &cfg, target).is_err());
                    cfg.num_replicas = 1;
                    cfg.speculative_cot = !cot;
                    assert!(validate_topology(cot, &cfg, target).is_err());
                    cfg.speculative_cot = cot;
                    cfg.infer_preset.push_str("_invalid");
                    assert!(validate_topology(cot, &cfg, target).is_err());
                }
            }
        }
        let cfg: Config = serde_json::from_value(config(3, true, 8)).unwrap();
        assert!(validate_topology(true, &cfg, RTX4090).is_err());
    }

    fn write(bundle: &mut Bundle, name: &str, bytes: &[u8]) {
        let path = bundle.root.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, bytes).unwrap();
        bundle.files.insert(
            name.to_owned(),
            crate::bundle::FileRecord {
                sha256: crate::bundle::sha256_file(&path).unwrap(),
                size_bytes: bytes.len() as u64,
            },
        );
    }

    fn set_config(bundle: &mut Bundle, cfg: Value) {
        write(bundle, CONFIG, &serde_json::to_vec(&cfg).unwrap());
        bundle.manifest["runtime_config"] = cfg;
    }

    fn fixture_checkpoint() -> Value {
        // SHA-256 of the synthetic metadata files containing only "{}".
        let digest = "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a";
        json!({
            "metadata": {"config.json":digest,"norm_stats.json":digest,"tokenizer.json":digest},
            "weights_sha256": WEIGHTS_SHA256,
        })
    }

    fn fixture(dir: &Path) -> Bundle {
        let mut bundle = Bundle {
            root: dir.to_owned(),
            manifest: json!({
                "family":"dm1", "kind":"execution_bundle", "schema_version":2,
                "model_id":MODEL_ID, "variant":"piperx_history16", "plan":"dm1/w8a16_graph",
                "runtime":{"executable":EXECUTABLE,"config":CONFIG,"library":LIBRARY},
                "target":{"name":RTX4090,"cuda_arch":"sm_89","compute_capability":"8.9"},
                "contract":{
                    "cameras":["head_camera_rgb","left_camera_rgb","right_camera_rgb"],
                    "image_resolution":[640,480],"state_dim":14,"uses_state":false,"action_dim":64,
                    "chunk_size":50,"history_frames":16,"history_hz":1.0,"enable_cot":true
                },
                "source":{
                    "checkpoint_dir":dir,
                    "external_weights":{
                        "sha256": WEIGHTS_SHA256, "size_bytes": WEIGHTS_SIZE,
                        "header_sha256": WEIGHTS_HEADER_SHA256, "header_size_bytes": WEIGHTS_HEADER_SIZE,
                    },
                }
            }),
            sha256: String::new(),
            files: Default::default(),
            candidate: true,
        };
        write(&mut bundle, EXECUTABLE, b"runtime executable");
        write(&mut bundle, LIBRARY, b"native library");
        write(&mut bundle, "tokenizer.json", b"{}");
        bundle.manifest["source"]["files"]["tokenizer.json"]["sha256"] =
            json!(bundle.files["tokenizer.json"].sha256);
        let mut cfg = config(4, true, 8);
        cfg["checkpoint_dir"] = json!(dir);
        for (key, file) in [
            ("config_sha256", "config.json"),
            ("norm_stats_sha256", "norm_stats.json"),
        ] {
            write(&mut bundle, file, b"{}");
            let digest = &bundle.files[file].sha256;
            cfg[key] = json!(digest);
            bundle.manifest["source"]["files"][file]["sha256"] = json!(digest);
        }
        set_config(&mut bundle, cfg);
        bundle
    }

    #[test]
    fn target_requires_matching_product_arch_and_capability() {
        let directory = tempfile::tempdir().unwrap();
        let mut bundle = fixture(directory.path());
        for (name, arch, cc) in [
            (RTX4090, "sm_89", "8.9"),
            (PRO6000, "sm_120", "12.0"),
            (H100, "sm_90", "9.0"),
        ] {
            bundle.manifest["target"] = json!({
                "name": name, "cuda_arch": arch, "compute_capability": cc,
            });
            assert_eq!(
                read_with_checkpoint(&bundle, MODEL_ID, &fixture_checkpoint())
                    .unwrap()
                    .1
                    .name,
                name
            );
        }
        bundle.manifest["target"]["cuda_arch"] = json!("sm_89");
        assert!(read_with_checkpoint(&bundle, MODEL_ID, &fixture_checkpoint()).is_err());
        bundle.manifest["target"]["cuda_arch"] = json!("sm_90");
        bundle.manifest["target"]["compute_capability"] = json!("8.9");
        assert!(read_with_checkpoint(&bundle, MODEL_ID, &fixture_checkpoint()).is_err());
        bundle.manifest["target"] = json!({
            "name": "nvidia/h200", "cuda_arch": "sm_90", "compute_capability": "9.0",
        });
        assert!(read_with_checkpoint(&bundle, MODEL_ID, &fixture_checkpoint()).is_err());
    }

    #[test]
    fn replacing_metadata_and_rehashing_the_manifest_is_rejected() {
        for (file, key) in [
            ("config.json", Some("config_sha256")),
            ("norm_stats.json", Some("norm_stats_sha256")),
            ("tokenizer.json", None),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let mut bundle = fixture(dir.path());
            write(&mut bundle, file, br#"{"changed":true}"#);
            let digest = json!(bundle.files[file].sha256);
            bundle.manifest["source"]["files"][file]["sha256"] = digest.clone();
            if let Some(key) = key {
                let mut cfg = bundle.manifest["runtime_config"].clone();
                cfg[key] = digest;
                set_config(&mut bundle, cfg);
            }
            let err = read_with_checkpoint(&bundle, MODEL_ID, &fixture_checkpoint())
                .err()
                .unwrap();
            assert!(err.to_string().contains(file));
        }
    }

    #[test]
    fn public_and_original_checkpoint_metadata_cannot_be_mixed() {
        let dir = tempfile::tempdir().unwrap();
        let mut bundle = fixture(dir.path());
        let mut checkpoint = fixture_checkpoint();
        checkpoint["hf_metadata"] = checkpoint["metadata"].clone();
        let mut cfg = bundle.manifest["runtime_config"].clone();

        for (file, key, bytes) in [
            (
                "config.json",
                "config_sha256",
                br#"{"public":true}"#.as_slice(),
            ),
            (
                "norm_stats.json",
                "norm_stats_sha256",
                br#"{"public":true}"#.as_slice(),
            ),
        ] {
            write(&mut bundle, file, bytes);
            let digest = json!(bundle.files[file].sha256);
            checkpoint["hf_metadata"][file] = digest.clone();
            bundle.manifest["source"]["files"][file]["sha256"] = digest.clone();
            cfg[key] = digest;
        }
        set_config(&mut bundle, cfg.clone());
        assert!(read_with_checkpoint(&bundle, MODEL_ID, &checkpoint).is_ok());

        checkpoint["dm1_flash_metadata"] = checkpoint["hf_metadata"].take();
        assert!(read_with_checkpoint(&bundle, MODEL_ID, &checkpoint).is_ok());

        let file = "norm_stats.json";
        write(&mut bundle, file, b"{}");
        let digest = json!(bundle.files[file].sha256);
        bundle.manifest["source"]["files"][file]["sha256"] = digest.clone();
        cfg["norm_stats_sha256"] = digest;
        set_config(&mut bundle, cfg);
        assert!(read_with_checkpoint(&bundle, MODEL_ID, &checkpoint).is_err());
    }

    #[test]
    fn only_the_bound_checkpoint_and_native_runtime_are_accepted() {
        let directory = tempfile::tempdir().unwrap();
        let mut bundle = fixture(directory.path());
        let device = DeviceSelector::cuda(0).unwrap();
        let (cfg, _, profile) =
            read_with_checkpoint(&bundle, MODEL_ID, &fixture_checkpoint()).unwrap();
        let info = describe(&bundle, device, &cfg, &profile);
        assert_eq!(info["uses_state"], false);
        assert!(metadata(&bundle, device, None).is_err());
        assert_eq!(info["backend"], "native");
        assert_eq!(info["model_safetensors_sha256"], WEIGHTS_SHA256);
        assert_eq!(info["target"], RTX4090);
        assert_eq!(info["engine_profile"], json!({"mode":"cot","tp":4}));
        assert_eq!(info["engine_sha"], bundle.files[LIBRARY].sha256);
        write(&mut bundle, "runtime/lib/unused.so", b"extra library");
        assert!(read_with_checkpoint(&bundle, MODEL_ID, &fixture_checkpoint()).is_err());
        bundle.files.remove("runtime/lib/unused.so");
        let native = bundle.manifest["runtime"].clone();
        bundle.manifest["runtime"]["worker"] = json!("worker_entry.py");
        assert!(read_with_checkpoint(&bundle, MODEL_ID, &fixture_checkpoint()).is_err());
        bundle.manifest["runtime"] = native;
        for (pointer, wrong) in [
            ("/schema_version", json!(1)),
            ("/source/files/tokenizer.json/sha256", json!("bad")),
            ("/model_id", json!("unregistered")),
            ("/variant", json!("other")),
            ("/plan", json!("dm1/other")),
            ("/runtime/library", json!("libdexinf_dm1.so")),
            ("/source/external_weights/sha256", json!("b".repeat(64))),
            (
                "/source/external_weights/header_sha256",
                json!("b".repeat(64)),
            ),
            ("/source/external_weights/header_size_bytes", json!(32)),
            ("/source/external_weights/size_bytes", json!(100)),
            ("/contract/enable_cot", json!(false)),
            ("/contract/uses_state", json!(true)),
            ("/contract/uses_state", Value::Null),
        ] {
            let field = bundle.manifest.pointer_mut(pointer).unwrap();
            let original = std::mem::replace(field, wrong);
            assert!(
                read_with_checkpoint(&bundle, MODEL_ID, &fixture_checkpoint()).is_err(),
                "{pointer}"
            );
            *bundle.manifest.pointer_mut(pointer).unwrap() = original;
        }
        let cfg = bundle.manifest["runtime_config"].clone();
        for (name, wrong) in [
            ("calibration_path", json!("/a")),
            ("calibration_sha256", json!("b".repeat(64))),
            ("engine_source_root", json!("/tmp")),
            ("python_executable", json!("/usr/bin/python3")),
            ("model_safetensors_sha256", json!("b".repeat(64))),
            ("model_safetensors_header_sha256", json!("b".repeat(64))),
            ("model_safetensors_size_bytes", json!(100)),
            ("speculative_cot_k", Value::Null),
        ] {
            let mut altered = cfg.clone();
            altered[name] = wrong;
            set_config(&mut bundle, altered);
            assert!(
                read_with_checkpoint(&bundle, MODEL_ID, &fixture_checkpoint()).is_err(),
                "{name}"
            );
        }
        set_config(&mut bundle, cfg);
        read_with_checkpoint(&bundle, MODEL_ID, &fixture_checkpoint()).unwrap();
        for name in [EXECUTABLE, CONFIG, LIBRARY] {
            let record = bundle.files.remove(name).unwrap();
            assert!(
                read_with_checkpoint(&bundle, MODEL_ID, &fixture_checkpoint()).is_err(),
                "{name}"
            );
            bundle.files.insert(name.to_owned(), record);
        }
        let library = bundle.root.join(LIBRARY);
        std::fs::write(&library, b"unique library").unwrap();
        assert!(read_with_checkpoint(&bundle, MODEL_ID, &fixture_checkpoint()).is_err());
        std::fs::remove_file(&library).unwrap();
        std::os::unix::fs::symlink(bundle.root.join(EXECUTABLE), library).unwrap();
        assert!(read_with_checkpoint(&bundle, MODEL_ID, &fixture_checkpoint()).is_err());
    }

    #[test]
    #[cfg(feature = "dm1")]
    fn partition_selected_visible_devices_without_escaping_parent_mask() {
        let cfg: Config = serde_json::from_value(config(4, true, 8)).unwrap();
        let dev = DeviceSelector::cuda(1).unwrap();
        let mask = Some("X,7,4,5,6,GPU-a,2,1,0");
        assert_eq!(first_gpu(mask, dev, &cfg, 0).unwrap(), 1);
        assert_eq!(first_gpu(None, dev, &cfg, 0).unwrap(), 1);
        assert!(first_gpu(mask, dev, &cfg, 1).is_err());
        assert!(first_gpu(Some("1,2,3,4"), dev, &cfg, 0).is_err());
        assert!(first_gpu(Some("X,0,1,2,2"), dev, &cfg, 0).is_err());
    }
}
