"""Build Pi05 two-camera TensorRT vision with Thor MLP-only FP8 Q/DQ.

The eager reconstruction follows the Pi05 performance branch. FP8 scope
matches Thor DM05: MLP linears only; attention and projector stay FP16.
"""

from __future__ import annotations
import argparse
from dexinf.artifacts import hash_file as sha256
import json
import re
from pathlib import Path
import numpy as np


def eager_vision(torch, vision: Path, device: str):
    """Rebuild the pinned eager class and assign the frozen tensor objects."""
    from transformers import SiglipVisionConfig, SiglipVisionModel

    config = SiglipVisionConfig(
        hidden_size=1152,
        intermediate_size=4304,
        num_hidden_layers=27,
        num_attention_heads=16,
        num_channels=3,
        image_size=224,
        patch_size=14,
        hidden_act="gelu_pytorch_tanh",
        layer_norm_eps=1e-6,
        attention_dropout=0.0,
    )
    config._attn_implementation = "sdpa"
    config.vision_use_head = False

    class Projector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1152, 2048, bias=True)

        def forward(self, value):
            return self.linear(value)

    class Vision(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tower = SiglipVisionModel(config)
            self.projector = Projector()

        def forward(self, image):
            # The pinned exporter explicitly cast the FP32 patch+position sum
            # to the first encoder norm's dtype. Transformers 5 removed that
            # cast, so retain it here rather than changing frozen arithmetic.
            body = self.tower.vision_model
            hidden = body.embeddings(image)
            hidden = hidden.to(dtype=body.encoder.layers[0].layer_norm1.weight.dtype)
            hidden = body.encoder(inputs_embeds=hidden).last_hidden_state
            return self.projector(body.post_layernorm(hidden))

    scripted = torch.jit.load(str(vision), map_location="cpu").eval()
    model = Vision().eval()
    state = scripted.state_dict()
    position_ids = state.pop("tower.vision_model.embeddings.position_ids")
    if not torch.equal(position_ids, model.tower.vision_model.embeddings.position_ids):
        raise ValueError("Frozen PI0.5 vision position IDs differ")
    model.load_state_dict(state, strict=True, assign=True)
    del scripted
    return model.to(device)


def build(args):
    import onnx
    import tensorrt as trt
    import torch
    from onnx import helper, numpy_helper, TensorProto

    args.out.mkdir(parents=True, exist_ok=True)
    engine_path = args.out / "pi05-vision.engine"
    if engine_path.exists():
        raise FileExistsError(engine_path)
    model = eager_vision(torch, args.vision, "cuda:0").half()
    maxima = {}
    hooks = []
    for name, module in model.named_modules():
        if re.search(r"\.layers\.\d+\.mlp\.fc[12]$", name):

            def observe(module, values, name=name):
                value = float(values[0].detach().float().abs().amax())
                maxima[name] = max(maxima.get(name, 0.0), value)

            hooks.append(module.register_forward_pre_hook(observe))
    archive = np.load(args.calibration, allow_pickle=False)
    calibration = archive["pixel_values"]
    if (
        calibration.ndim != 4
        or calibration.shape[1] != 3
        or not np.isfinite(calibration).all()
        or calibration.min() < -1.01
        or calibration.max() > 1.01
    ):
        raise ValueError("Calibration must contain normalized NCHW RGB images in [-1,1]")
    with torch.inference_mode():
        for start in range(0, len(calibration), 2):
            value = torch.as_tensor(calibration[start : start + 2].copy(), device="cuda").float()
            value = torch.nn.functional.interpolate(
                value, (224, 224), mode="bilinear", align_corners=False, antialias=True
            )
            model(value.half())
    for hook in hooks:
        hook.remove()
    if len(maxima) != 54 or any(not np.isfinite(v) or v <= 0 for v in maxima.values()):
        raise ValueError("Pi05 vision calibration did not observe all 54 MLP projections")
    print("calibration complete", flush=True)
    source = args.out / "vision-fp16.onnx"
    with torch.inference_mode():
        example = torch.zeros((2, 3, 224, 224), device="cuda", dtype=torch.float16)
        torch.onnx.export(
            model,
            example,
            str(source),
            input_names=["image"],
            output_names=["features"],
            opset_version=19,
            do_constant_folding=True,
            dynamo=False,
            external_data=True,
        )
    del model, example
    torch.cuda.empty_cache()
    graph = onnx.load(str(source))
    initializers = {value.name: value for value in graph.graph.initializer}
    nodes, quantized = [], []
    for node in graph.graph.node:
        match = re.search(r"/layers\.(\d+)/mlp/fc([12])/MatMul", node.name)
        if args.precision == "fp8" and node.op_type == "MatMul" and match:
            layer, fc = match.groups()
            name = f"tower.vision_model.encoder.layers.{layer}.mlp.fc{fc}"
            if node.input[1] not in initializers:
                raise ValueError(f"Pi05 MLP weight is not constant: {node.name}")
            weight = numpy_helper.to_array(initializers[node.input[1]])
            scales = (
                max(maxima[name] / 448.0, 1.0e-8),
                max(float(np.abs(weight).max()) / 448.0, 1.0e-8),
            )
            for which, scale in enumerate(scales):
                stem = f"pi05_fp8_l{layer}_fc{fc}_{which}"
                graph.graph.initializer.extend(
                    [
                        numpy_helper.from_array(np.array(scale, np.float16), stem + "_scale"),
                        helper.make_tensor(
                            stem + "_zero", TensorProto.FLOAT8E4M3FN, [], b"\0", raw=True
                        ),
                    ]
                )
                nodes.extend(
                    [
                        helper.make_node(
                            "QuantizeLinear",
                            [node.input[which], stem + "_scale", stem + "_zero"],
                            [stem + "_q"],
                            name=stem + "_quantize",
                        ),
                        helper.make_node(
                            "DequantizeLinear",
                            [stem + "_q", stem + "_scale", stem + "_zero"],
                            [stem + "_dq"],
                            name=stem + "_dequantize",
                        ),
                    ]
                )
                node.input[which] = stem + "_dq"
            quantized.append({"layer": int(layer), "fc": int(fc), "scales": list(scales)})
        nodes.append(node)
    if args.precision == "fp8" and len(quantized) != 54:
        raise ValueError(f"Expected 54 vision MLP Q/DQ pairs, found {len(quantized)}")
    del graph.graph.node[:]
    graph.graph.node.extend(nodes)
    onnx.checker.check_model(graph)
    onnx_path = args.out / f"vision-{args.precision}-qdq.onnx"
    onnx.save(graph, str(onnx_path))
    del graph
    print(f"exported {onnx_path}", flush=True)
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.builder_optimization_level = 5
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("Pi05 Thor TensorRT vision build failed")
    engine_path.write_bytes(engine)
    report = {
        "schema_version": 1,
        "scope": "pi05-thor-tensorrt-vision-build",
        "source_vision_sha256": sha256(args.vision),
        "engine_sha256": sha256(engine_path),
        "onnx_sha256": sha256(onnx_path),
        "calibration_sha256": sha256(args.calibration),
        "calibration_images": len(calibration),
        "calibration_resize": "bilinear-antialias-224-align_corners_false",
        "calibration_maxima": maxima,
        "input_shape": [2, 3, 224, 224],
        "output_shape": [2, 256, 2048],
        "precision": args.precision,
        "fp8_scope": "mlp-only" if quantized else None,
        "quantized_linears": quantized,
        "tensorrt_version": trt.__version__,
        "torch_version": torch.__version__,
        "target": "sm_110",
        "quality_validated": False,
        "script_sha256": sha256(__file__),
    }
    runtime = trt.Runtime(logger)
    loaded = runtime.deserialize_cuda_engine(engine)
    inspector = loaded.create_engine_inspector()
    (args.out / "layers.json").write_text(
        inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    )
    (args.out / "build.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("engine_sha256", "precision")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vision", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--precision", choices=("fp8", "fp16"), default="fp8")
    build(parser.parse_args())
