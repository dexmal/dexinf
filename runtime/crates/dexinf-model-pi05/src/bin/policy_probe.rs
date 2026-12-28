//! Diagnostic complete Policy against an independently verified candidate bundle.
use dexinf_core::{InferenceRequest, ModelSession};
use dexinf_model_pi05::policy::{Assets, Policy};
use std::{fs, path::PathBuf};
fn run() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    anyhow::ensure!(
        args.len() >= 4,
        "usage: policy-probe bundle noise.f32 requests.json..."
    );
    let root = PathBuf::from(&args[1]);
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(root.join("manifest.json"))?)?;
    let mut policy = Policy::load(
        Assets {
            vision: root.join("vision/pi05-vision.ts"),
            weights: root.join("model/weights.safetensors"),
            weights_sha256: manifest["files"]["model/weights.safetensors"]["sha256"]
                .as_str()
                .unwrap()
                .into(),
            tokenizer: root.join("model/paligemma_tokenizer.model"),
            norm_stats: fs::read(root.join("model/norm_stats.json"))?,
            bundle_sha256: manifest["content_sha256"].as_str().unwrap().into(),
            candidate: true,
            trt: None,
            thor_scales: None,
            text_geometry: None,
            sampling: None,
        },
        0,
    )?;
    policy.set_diagnostic_noise(&fs::read(&args[2])?)?;
    policy.warmup()?;
    fs::write(
        format!("{}.image-lut.f32", args[3]),
        policy
            .image_lut()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    for (index, path) in args[3..].iter().enumerate() {
        let request: InferenceRequest = serde_json::from_slice(&fs::read(path)?)?;
        let (images, tokens, mask) = policy.prepare(&request)?;
        let prefix = PathBuf::from(format!("{path}.native"));
        fs::write(
            prefix.with_extension("images.f32"),
            images
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        fs::write(
            prefix.with_extension("tokens.i32"),
            tokens
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        fs::write(prefix.with_extension("mask.u8"), mask)?;
        let output = policy.infer(request)?;
        println!("{}", serde_json::json!({"case":index,"result":output}));
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e:#}");
        std::process::exit(1);
    }
}
