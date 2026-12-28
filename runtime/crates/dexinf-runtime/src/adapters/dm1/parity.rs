//! DM1 fixed-input evidence. The benchmark and both loaders share the pinned route catalog.
use super::contract::LIBRARY;
use crate::bundle::{Bundle, valid_sha};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub(super) const CATALOG: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../dexinf/models/dm1/reference.json"
));

fn sha(value: &Value) -> bool {
    value.as_str().is_some_and(valid_sha)
}

pub(super) fn check_hardware(http: &Value, direct: &Value, tp: usize) -> Result<()> {
    for hardware in [http, direct] {
        let devices = hardware["gpu_uuid_sha256"]
            .as_array()
            .context("missing ordered DM1 GPU identities")?;
        ensure!(
            hardware.as_object().is_some_and(|o| o.len() == 3)
                && sha(&hardware["host_sha256"])
                && sha(&hardware["routing_sha256"])
                && devices.len() == tp
                && devices
                    .iter()
                    .enumerate()
                    .all(|(i, v)| sha(v) && !devices[..i].contains(v)),
            "missing or invalid DM1 hardware evidence"
        );
    }
    ensure!(
        http["host_sha256"] == direct["host_sha256"]
            && http["gpu_uuid_sha256"] == direct["gpu_uuid_sha256"],
        "DM1 reference and HTTP replay require the same host and ordered GPUs"
    );
    Ok(())
}

fn sidecar(bundle: &Bundle, path: &str, digest: &Value) -> Result<Value> {
    let file = bundle.resolve(path)?;
    ensure!(file.is_file(), "DM1 parity file must be regular: {path}");
    let raw = std::fs::read(file)?;
    ensure!(
        hex::encode(Sha256::digest(&raw)).as_str() == digest.as_str().unwrap_or_default(),
        "DM1 parity SHA256 mismatch: {path}"
    );
    crate::strict_json::from_slice(&raw)
}

pub(super) fn verify(bundle: &Bundle, record: &Value) -> Result<()> {
    let coverage = &record["coverage"];
    ensure!(
        coverage["cases"].as_u64() == Some(28),
        "DM1 parity coverage requires exactly 28 cases"
    );
    let stages = coverage["stages"]
        .as_array()
        .context("missing DM1 parity stages")?;
    for name in ["cot_tokens", "actions"] {
        ensure!(
            stages.iter().any(|stage| stage == name),
            "DM1 parity coverage requires {name}"
        );
    }
    let target = bundle.string("/target/name")?;
    let cot = bundle.manifest["contract"]["enable_cot"]
        .as_bool()
        .context("missing CoT mode")?;
    let mode = if cot { "cot" } else { "nocot" };
    let tp = bundle.manifest["runtime_config"]["tp_size"]
        .as_u64()
        .context("missing TP degree")?;
    let catalog: Value = serde_json::from_str(CATALOG)?;
    let route = &catalog["routes"][target][tp.to_string()][mode];
    let variant = route["variant"]
        .as_str()
        .context("unknown DM1 reference route")?;
    let engine = &catalog["engines"][variant];
    let evidence = &record["evidence"];
    let library = bundle
        .files
        .get(LIBRARY)
        .context("missing DM1 runtime library")?;
    ensure!(
        record["quality_claim"] == false
            && evidence["comparison"] == "native_vs_original_engine"
            && evidence["backend"] == "native"
            && evidence["target"] == target
            && evidence["engine_sha"] == library.sha256
            && evidence["engine_profile"] == json!({"mode":mode,"tp":tp})
            && evidence["direct_engine_sha"] == engine["engine_sha"]
            && evidence["direct_profile"]
                == json!({
                    "engine_revision":engine["engine_revision"],
                    "transport":engine["transport"],
                    "profile_sha256":route["profile_sha256"],
                })
            && evidence["trial"].as_u64().is_some_and(|n| n > 0)
            && sha(&evidence["direct_sha256"])
            && sha(&evidence["http_sha256"])
            && evidence["direct_sha256"] != evidence["http_sha256"],
        "expected independent DM1 parity evidence for this library and route"
    );

    check_hardware(
        &evidence["hardware"],
        &evidence["direct_hardware"],
        tp.try_into()?,
    )?;
    let inputs = sidecar(
        bundle,
        "validation/requests.json",
        &coverage["request_sha256"],
    )?;
    let seeds = sidecar(bundle, "validation/noise.json", &coverage["noise_sha256"])?;
    let requests = inputs["requests"]
        .as_array()
        .context("missing DM1 requests")?;
    let noise = seeds["noise"].as_array().context("missing DM1 noise")?;
    ensure!(
        inputs["instruction"] == "pick up the blue block"
            && inputs["enable_cot"] == cot
            && inputs["cameras"] == bundle.manifest["contract"]["cameras"]
            && inputs["state"]
                .as_array()
                .is_some_and(|s| s.len() == 14 && s.iter().all(|v| v.as_f64() == Some(0.0)))
            && requests.len() == 28
            && noise.len() == 28,
        "invalid DM1 parity inputs"
    );
    let empty_tokens = hex::encode(Sha256::digest([]));
    for (i, (row, sample)) in requests.iter().zip(noise).enumerate() {
        let case = if i < 14 { "joint-slow" } else { "eef-slow" };
        let frame = 80 + 5 * (i % 14);
        let history = (frame - 80..frame).step_by(5).collect::<Vec<_>>();
        ensure!(
            row["case"] == case
                && row["frame"] == frame
                && sample["case"] == case
                && sample["frame"] == frame
                && sample["seed"] == 42 + frame
                && sha(&sample["sha256"])
                && sample["sha256"] == noise[i % 14]["sha256"]
                && row["control_step"] == 6 * frame
                && row["history_frames"] == json!(history)
                && row["prompt_tokens"].as_u64().is_some_and(|n| n > 0)
                && row["tokens"].as_u64().is_some_and(|n| (n > 0) == cot)
                && (row["token_sha256"] == empty_tokens) != cot
                && [
                    "video_sha",
                    "normalized_sha256",
                    "actions_sha256",
                    "token_sha256"
                ]
                .iter()
                .all(|k| sha(&row[*k]))
                && row["video_sha"] == requests[14 * (i / 14)]["video_sha"],
            "invalid DM1 parity evidence at {case}/{frame}"
        );
    }
    Ok(())
}
