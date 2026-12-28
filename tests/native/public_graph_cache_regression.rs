//! Standalone diagnostic binary: one real session, exact-noise graph-cache checks.
use anyhow::{Context, ensure};
use dexinf_core::{ActionChunk, EncodedImage, InferenceRequest, ModelSession};
use dexinf_runtime::{bundle::Bundle, session::Dm05Session};
use dm05_fastinfer::{
    artifacts::RuntimeArtifacts,
    preprocess::{NormStats, PromptBuilder, PromptMetadata},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

fn read_request(path: &Path) -> anyhow::Result<InferenceRequest> {
    let mut value = dexinf_runtime::strict_json::from_slice(&std::fs::read(path)?)?;
    let mut images = BTreeMap::new();
    for (name, entry) in value["images"]
        .as_object()
        .context("named images required")?
    {
        let image = if let Some(file) = entry.get("path").and_then(|v| v.as_str()) {
            let file = PathBuf::from(file);
            let file = if file.is_absolute() {
                file
            } else {
                path.parent().unwrap().join(file)
            };
            let bytes = std::fs::read(file)?;
            let encoding = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
                "png"
            } else if bytes.starts_with(&[0xff, 0xd8]) {
                "jpeg"
            } else {
                anyhow::bail!("PNG/JPEG required")
            };
            EncodedImage {
                encoding: encoding.into(),
                data: base64::encode(bytes),
            }
        } else {
            serde_json::from_value(entry.clone())?
        };
        images.insert(name.clone(), image);
    }
    value["images"] = serde_json::to_value(images)?;
    if value.get("schema_version").is_none() {
        value["schema_version"] = 1.into();
    }
    Ok(serde_json::from_value(value)?)
}
fn action_bits(chunk: &ActionChunk) -> Vec<u32> {
    chunk
        .actions
        .iter()
        .flatten()
        .map(|value| value.to_bits())
        .collect()
}
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(
        args.len() == 7,
        "usage: harness BUNDLE NOISE OUT REQUEST880 REQUEST896 REQUEST907"
    );
    let bundle_path = Path::new(&args[1]);
    let bundle = Bundle::open(bundle_path, true)?;
    let bundle_sha = bundle.sha256.clone();
    let config = bundle.dm05_config()?;
    ensure!(
        config.is_robotwin2(),
        "regression requires public RoboTwin2 profile"
    );
    let artifacts = RuntimeArtifacts::open(&config)?;
    let norm = NormStats::from_bytes(artifacts.norm_stats_bytes(), "regression norm")?;
    let prompt = PromptBuilder::from_bytes(
        artifacts.tokenizer_bytes(),
        config.tokenizer_max_length,
        config.image_keys.clone(),
        config.add_state,
    )?;
    let length = |request: &InferenceRequest| -> anyhow::Result<usize> {
        let state = norm.normalize_state(&request.state)?;
        Ok(prompt
            .tokenize(
                &request.instruction,
                &state,
                PromptMetadata {
                    robot_type: Some("Aloha RoboTwin2"),
                    control_mode: None,
                    speed: Some("0.5"),
                },
            )?
            .input_ids
            .len())
    };
    let mut requests = Vec::new();
    let mut lengths = BTreeSet::new();
    for name in &args[4..7] {
        let request = read_request(Path::new(name))?;
        let len = length(&request)?;
        ensure!(
            lengths.insert(len),
            "real fixtures must have distinct lengths"
        );
        requests.push((request, len));
    }
    ensure!(
        lengths == BTreeSet::from([880, 896, 907]),
        "real prefix length changed"
    );
    for extra in 1..256 {
        let mut request = requests[0].0.clone();
        request.instruction.push_str(&" red".repeat(extra));
        let len = length(&request)?;
        if len <= config.max_prefix_len && lengths.insert(len) {
            requests.push((request, len));
        }
        if requests.len() == 66 {
            break;
        }
    }
    ensure!(
        requests.len() == 66,
        "need 66 real tokenizer lengths for LRU eviction"
    );
    let noise = std::fs::read(&args[2])?;
    let mut session = Dm05Session::load(bundle, 0)?;
    let noise_sha = session.set_diagnostic_noise(&noise)?;
    let mut records = Vec::new();
    let mut baselines = Vec::new();
    let mut call = |session: &mut Dm05Session,
                    index: usize,
                    label: &str,
                    request: InferenceRequest,
                    len: usize|
     -> anyhow::Result<ActionChunk> {
        let response = session.infer(request)?;
        ensure!(
            response.bundle_sha256 == bundle_sha && response.shape == [50, 14],
            "identity or shape differs"
        );
        ensure!(
            response.actions.iter().flatten().all(|v| v.is_finite()),
            "nonfinite output"
        );
        records.push(serde_json::json!({"index": index, "phase":label, "prefix_length":len,"response":response}));
        Ok(response)
    };
    for (index, (request, len)) in requests.iter().enumerate() {
        let cold = call(&mut session, index, "first", request.clone(), *len)?;
        let warm = call(&mut session, index, "immediate_hit", request.clone(), *len)?;
        ensure!(
            action_bits(&cold) == action_bits(&warm),
            "cold/hit output differs at length {len}"
        );
        baselines.push(action_bits(&cold));
    }
    for index in [0, 1, 2, 65, 0] {
        let (request, len) = &requests[index];
        let response = call(
            &mut session,
            index,
            "revisit_after_eviction",
            request.clone(),
            *len,
        )?;
        ensure!(
            action_bits(&response) == baselines[index],
            "revisited length {len} differs"
        );
    }
    let mut changed = requests[0].0.clone();
    let cameras: Vec<_> = changed.images.keys().cloned().collect();
    let first = changed.images[&cameras[0]].clone();
    let second = changed.images[&cameras[1]].clone();
    ensure!(
        first.data != second.data,
        "image-content control is vacuous"
    );
    changed.images.insert(cameras[0].clone(), second);
    changed.images.insert(cameras[1].clone(), first);
    ensure!(
        length(&changed)? == requests[0].1,
        "image-only change affected prefix length"
    );
    let changed_first = call(
        &mut session,
        0,
        "same_length_changed_images",
        changed.clone(),
        requests[0].1,
    )?;
    ensure!(
        action_bits(&changed_first) != baselines[0],
        "changed-image action control is vacuous"
    );
    let _ = call(
        &mut session,
        2,
        "other_bucket_between_changed_images",
        requests[2].0.clone(),
        requests[2].1,
    )?;
    let changed_again = call(
        &mut session,
        0,
        "changed_images_revisit",
        changed,
        requests[0].1,
    )?;
    ensure!(
        action_bits(&changed_first) == action_bits(&changed_again),
        "same-length changed content did not replay consistently"
    );
    let final_original = call(
        &mut session,
        0,
        "restore_original_images",
        requests[0].0.clone(),
        requests[0].1,
    )?;
    ensure!(
        action_bits(&final_original) == baselines[0],
        "restored image input retained stale state"
    );
    std::fs::write(
        &args[3],
        serde_json::to_vec_pretty(
            &serde_json::json!({"schema_version":1,"kind":"real_session_public_graph_cache_regression","passed":true,"bundle_sha256":bundle_sha,"diagnostic_noise_sha256":noise_sha,"lengths":requests.iter().map(|r|r.1).collect::<Vec<_>>(),"calls":records,"scope":"cache/input freshness only; no Python numerical parity or quality claim","timing_scope":"cold Model/graph times include warmup/capture/validation; logical NFE remains one"}),
        )?,
    )?;
    Ok(())
}
