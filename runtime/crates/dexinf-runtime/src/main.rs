use clap::{Parser, Subcommand};
use dexinf_core::{EncodedImage, InferenceRequest};
use std::{
    net::IpAddr,
    path::{Path, PathBuf},
};

#[derive(Parser)]
#[command(name = "dexinf", version, about = "Native VLA inference runtime")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    /// Serve the native model replicas configured by the bundle.
    Serve {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long, default_value = "cuda:0")]
        device: String,
        #[arg(long, default_value = "127.0.0.1")]
        host: IpAddr,
        #[arg(long, default_value_t = 8000, value_parser = clap::value_parser!(u16).range(1..))]
        port: u16,
        /// Allow a candidate; artifact, target and executable checks remain mandatory.
        #[arg(long)]
        candidate: bool,
    },
    /// Validate DM05 checkpoint and engine assets without allocating GPU memory.
    Validate {
        #[arg(long)]
        config: PathBuf,
    },
    /// Compare Rust preprocessing against saved Python reference tensors.
    VerifyGolden {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        golden_dir: PathBuf,
        #[arg(long)]
        norm_stats: PathBuf,
    },
    /// Validate and summarize a DM05 weight pack.
    InspectWeights {
        #[arg(long)]
        pack: PathBuf,
    },
    Infer {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        request: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "cuda:0")]
        device: String,
        #[arg(long)]
        candidate: bool,
        /// Override noise for this local diagnostic invocation only.
        #[arg(long, conflicts_with = "noise_fp32")]
        noise_bf16: Option<PathBuf>,
        /// PI0.5 local diagnostic noise: exactly 320 little-endian FP32 values.
        #[arg(long, conflicts_with = "noise_bf16")]
        noise_fp32: Option<PathBuf>,
    },
    PackWeights {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        force: bool,
    },
}
fn main() -> anyhow::Result<()> {
    run(Cli::parse().command, dexinf_runtime::adapters::ADAPTERS)
}

fn run(
    command: Command,
    adapters: &'static [dexinf_runtime::adapters::Adapter],
) -> anyhow::Result<()> {
    match command {
        Command::Serve {
            bundle,
            device,
            host,
            port,
            candidate,
        } => {
            let device = device.parse::<dexinf_runtime::device::DeviceSelector>()?;
            let bundle = dexinf_runtime::bundle::Bundle::open(&bundle, candidate)?;
            bundle.verify_executable()?;
            let adapter = dexinf_runtime::adapters::find_in(adapters, bundle.string("/family")?)?;
            #[cfg(feature = "http-runtime")]
            {
                dexinf_runtime::server::serve_registered(
                    adapter,
                    bundle,
                    device,
                    (host, port).into(),
                )
            }
            #[cfg(not(feature = "http-runtime"))]
            {
                let _ = (adapter, bundle, device, host, port);
                anyhow::bail!("built without HTTP serving support; enable http-runtime")
            }
        }
        Command::Validate { config } => {
            let config = dm05_fastinfer::FastInferConfig::load(&config)?;
            let artifacts = dm05_fastinfer::artifacts::RuntimeArtifacts::open(&config)?;
            println!(
                "DM05 assets valid: {}",
                artifacts.attestation().attestation_sha256
            );
            Ok(())
        }
        Command::VerifyGolden {
            model,
            golden_dir,
            norm_stats,
        } => {
            let report =
                dm05_fastinfer::golden::verify_python_golden(&golden_dir, &model, &norm_stats)?;
            println!(
                "golden parity passed: prefix_len={}, image_values={}, max_state_abs_diff={}, max_pixel_abs_diff={}",
                report.prefix_len,
                report.image_values,
                report.max_state_abs_diff,
                report.max_pixel_abs_diff
            );
            Ok(())
        }
        Command::InspectWeights { pack } => {
            let packed = dm05_fastinfer::weights::inspect_pack(&pack)?;
            println!(
                "weight pack valid: tensors={}, bytes={}",
                packed.tensors.len(),
                packed.file_bytes
            );
            Ok(())
        }
        Command::PackWeights { model, out, force } => {
            dm05_fastinfer::weights::pack_checkpoint(&model, &out, force)
        }
        Command::Infer {
            bundle,
            request,
            out,
            device,
            candidate,
            noise_bf16,
            noise_fp32,
        } => {
            let device = device.parse::<dexinf_runtime::device::DeviceSelector>()?;
            let bundle = dexinf_runtime::bundle::Bundle::open(&bundle, candidate)?;
            bundle.verify_executable()?;
            let input = read_local_request(&request)?;
            use dexinf_core::ModelSession;
            let adapter = dexinf_runtime::adapters::find_in(adapters, bundle.string("/family")?)?;
            let mut session = dexinf_runtime::factory::load_registered(adapter, bundle, device)?;
            let fp32 = noise_fp32.is_some();
            let noise_sha256 = noise_bf16
                .or(noise_fp32)
                .as_ref()
                .map(|path| -> anyhow::Result<String> {
                    session.set_diagnostic_noise(&std::fs::read(path)?, fp32)
                })
                .transpose()?;
            let mut output = serde_json::to_value(session.infer(input)?)?;
            if let Some(sha256) = noise_sha256 {
                output["diagnostic_noise_sha256"] = serde_json::Value::String(sha256);
            }
            std::fs::write(out, serde_json::to_vec_pretty(&output)?)?;
            Ok(())
        }
    }
}

#[cfg(test)]
#[path = "main_tests.rs"]
mod tests;

fn read_local_request(path: &Path) -> anyhow::Result<InferenceRequest> {
    let mut value = dexinf_runtime::strict_json::from_slice(&std::fs::read(path)?)?;
    let directory = path.parent().unwrap_or(Path::new("."));
    let images = value["images"]
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("images must be a named object"))?;
    for image in images.values_mut() {
        resolve_local_image(image, directory)?;
    }
    if let Some(histories) = value.get_mut("history_images").filter(|v| !v.is_null()) {
        let cameras = histories
            .as_object_mut()
            .ok_or_else(|| anyhow::anyhow!("history_images must be a named object"))?;
        for frames in cameras.values_mut() {
            let frames = frames
                .as_array_mut()
                .ok_or_else(|| anyhow::anyhow!("each camera history must be an array"))?;
            for image in frames {
                resolve_local_image(image, directory)?;
            }
        }
    }
    if value.get("schema_version").is_none() {
        value["schema_version"] = 1.into();
    }
    Ok(serde_json::from_value(value)?)
}

fn resolve_local_image(image: &mut serde_json::Value, directory: &Path) -> anyhow::Result<()> {
    if let Some(file) = image.get("path").and_then(serde_json::Value::as_str) {
        let path = directory.join(file);
        let bytes = std::fs::read(&path)?;
        let encoding = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            "png"
        } else if bytes.starts_with(&[0xff, 0xd8]) {
            "jpeg"
        } else {
            anyhow::bail!("image must be PNG or JPEG: {}", path.display())
        };
        *image = serde_json::to_value(EncodedImage {
            encoding: encoding.into(),
            data: base64::encode(bytes),
        })?;
    }
    Ok(())
}
