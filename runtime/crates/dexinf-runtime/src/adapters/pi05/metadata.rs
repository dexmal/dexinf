use crate::{bundle::Bundle, device::DeviceSelector};

pub fn metadata(
    bundle: &Bundle,
    device: DeviceSelector,
    noise_seed: Option<u64>,
) -> anyhow::Result<serde_json::Value> {
    let device = device.cuda_ordinal();
    Ok({
        let library_key = bundle.string("/runtime/pi05/native_library_manifest")?;
        let build: serde_json::Value =
            crate::strict_json::from_slice(&bundle.read_file("provenance/model-build.json")?)?;
        let accelerators = bundle.manifest.pointer("/runtime/pi05/accelerators");
        let thor = bundle.manifest.pointer("/runtime/pi05/thor").is_some();
        let vision_backend = if thor {
            "tensorrt_mlp_fp8_batch2"
        } else if accelerators
            .and_then(|value| value.get("vision_trt"))
            .is_some()
        {
            "tensorrt_fp16_batch2"
        } else {
            "torchscript_native_precision"
        };
        let prefix_mlp_backend = if thor {
            "native_nvfp4"
        } else if accelerators
            .and_then(|value| value.get("prefix_trt"))
            .is_some()
        {
            "tensorrt_fp8_e4m3_bf16_io"
        } else {
            "native_cuda_bf16"
        };
        let sampling = bundle.manifest.pointer("/runtime/pi05/sampling");
        let steps = sampling
            .and_then(|v| v["diffusion_steps"].as_u64())
            .unwrap_or(10);
        let mode = sampling
            .and_then(|v| v["mode"].as_str())
            .unwrap_or("legacy_euler_t10");
        serde_json::json!({"runtime":"pi05-rust-libtorch", "sampling_steps":steps, "sampling_mode":mode,
            "noise_mode":if noise_seed.is_some(){"request_local"}else{"sampled"},
            "noise_protocol":noise_seed.map(|_|"pi05-request-id-sha256-boxmuller-f32-v1"),"noise_seed":noise_seed,
            "source_model_sha256":bundle.string("/source/model_sha256")?, "plan":bundle.string("/plan")?,
            "target":bundle.manifest["target"], "device_index":device,
            "numerical_library_manifest_sha256":bundle.files[library_key].sha256,
            "server_sha256":bundle.files[bundle.string("/runtime/executable")?].sha256,
            "runtime_versions":{"torch":build["torch_version"],"cuda":build["cuda_version"],"cxx11_abi":build["cxx11_abi"]},
            "precision":{"weights":if mode=="snapflow1"{"mixed_bf16_fp32"}else{"bf16"},"vision":vision_backend,"prefix_mlp":prefix_mlp_backend,
                "expert_mlp":if thor {"native_w8a8"} else {"native_bf16"},
                "noise":"fp32","euler":if mode=="snapflow1"{"fp32-clamp-then-subtract"}else{"fp32-separate-mul-add"},"denoising_steps":steps},
            "timing_contract":{"policy_ms":"base64/image decode, tokenizer, model, action denormalization; excludes HTTP and optional trace IO",
                "model_ms":"configured noise generation, prepared CPU input H2D, vision/prefix/configured sampling graph, normalized action D2H; response noise hash outside timer"}})
    })
}
