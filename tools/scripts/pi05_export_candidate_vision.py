"""Export pinned OpenPI vision directly from a verified inference candidate.

This path needs the pinned OpenPI source and patched Transformers, but neither
Orbax/JAX nor a second full checkpoint conversion. The ordinary candidate
verifier still enforces all inference-weight and semantic-asset hashes.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from dexinf.models import get_definition
from dexinf.models.pi05.transforms import Pi05LiberoTransforms
from dexinf.models.pi05.tokenizer import Pi05Tokenizer
from dexinf.models.pi05.upstream import verify_upstream
from dexinf.models.pi05.building.export_vision import synthetic_observation
from dexinf.models.pi05.building.inference_weights import verify_candidate
from dexinf.models.pi05.building.conversion import PATCH_FILES, file_record


def export(model: Path, openpi: Path, out: Path, *, device: str) -> dict:
    import torch
    import transformers
    from safetensors import safe_open

    if out.exists():
        raise FileExistsError(out)
    manifest = verify_candidate(model)
    upstream = verify_upstream(openpi, get_definition("pi05-libero"))
    if transformers.__version__ != "4.53.2":
        raise ValueError("Vision export requires isolated patched Transformers 4.53.2")
    installed = Path(transformers.__file__).resolve().parent
    patches = {}
    for name in PATCH_FILES:
        source = openpi / "src/openpi/models_pytorch/transformers_replace" / name
        actual = installed / name
        patches[name] = file_record(source)
        if file_record(actual) != patches[name]:
            raise ValueError(f"OpenPI Transformers patch differs: {name}")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    # Import this pure-PyTorch upstream module without importing JAX's model
    # configuration package. Geometry is the existing candidate's fixed ABI.
    module_path = openpi / "src/openpi/models_pytorch/gemma_pytorch.py"
    spec = importlib.util.spec_from_file_location("pi05_pinned_gemma", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    prefix = SimpleNamespace(
        width=2048, mlp_dim=16384, num_heads=8, head_dim=256, depth=18, num_kv_heads=1
    )
    expert = SimpleNamespace(
        width=1024, mlp_dim=4096, num_heads=8, head_dim=256, depth=18, num_kv_heads=1
    )
    with torch.device("meta"):
        backbone = module.PaliGemmaWithExpertModel(
            prefix, expert, use_adarms=[False, True], precision="bfloat16"
        )

    class Vision(torch.nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.tower = backbone.paligemma.model.vision_tower
            self.projector = backbone.paligemma.model.multi_modal_projector

        def forward(self, image):
            return self.projector(self.tower(image).last_hidden_state)

    vision = Vision(backbone).eval()
    del backbone
    expected = vision.state_dict()
    loaded = {}
    with safe_open(model / "weights.safetensors", framework="pt", device="cpu") as reader:
        for key, parameter in expected.items():
            relative = (
                key.replace("tower.", "vision_tower.", 1)
                if key.startswith("tower.")
                else (key.replace("projector.", "multi_modal_projector.", 1))
            )
            tensor = reader.get_tensor("paligemma_with_expert.paligemma.model." + relative)
            if tensor.shape != parameter.shape:
                raise ValueError(f"Vision weight geometry differs: {key}")
            loaded[key] = tensor.to(parameter.dtype)
    vision.load_state_dict(loaded, strict=True, assign=True)
    # This upstream buffer is nonpersistent and hence absent from safetensors.
    embeddings = vision.tower.vision_model.embeddings
    embeddings.position_ids = torch.arange(embeddings.num_positions).expand((1, -1))
    vision = vision.to(device).eval()
    frontend = Pi05LiberoTransforms(
        model / "norm_stats.json", Pi05Tokenizer(model / "paligemma_tokenizer.model")
    )
    transformed = frontend.input(synthetic_observation())
    images, _, _, _, _ = frontend.model_inputs(transformed, device=device)
    with torch.inference_mode():
        expected_outputs = [vision(image) for image in images]
        traced = torch.jit.trace(vision, images[0], check_trace=False).eval()
        observed = [traced(image) for image in images]
    differences = [
        int(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)).item())
        for a, b in zip(expected_outputs, observed, strict=True)
    ]
    if differences != [0, 0, 0]:
        raise ValueError(f"Saved vision differs from pinned eager vision: {differences}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pi05-vision-", dir=out.parent) as name:
        staging = Path(name)
        traced.save(str(staging / "pi05-vision.ts"))
        np.savez_compressed(
            staging / "vision-fixture.npz",
            **{f"image_{i}": value.cpu().numpy() for i, value in enumerate(images)},
            **{
                f"output_{i}": value.contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
                for i, value in enumerate(expected_outputs)
            },
        )
        report = {
            "scope": "pi05-torchscript-vision-export-fixed-input-diagnostic",
            "source_model_sha256": manifest["source_model_sha256"],
            "effective_weight_sha256": manifest["effective_weight_sha256"],
            "upstream_source_sha256": upstream,
            "transformers_patch_files": patches,
            "vision_sha256": file_record(staging / "pi05-vision.ts")["sha256"],
            "fixture_sha256": file_record(staging / "vision-fixture.npz")["sha256"],
            "observation_fixture": "deterministic-synthetic-v1",
            "image_shapes": [list(image.shape) for image in images],
            "output_shapes": [list(value.shape) for value in expected_outputs],
            "bitwise_mismatches": differences,
            "not_native_runtime": True,
            "torch_version": torch.__version__,
            "cuda": torch.version.cuda,
            "exporter": "pinned-openpi-vision-from-verified-candidate",
        }
        (staging / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        os.rename(staging, out)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("model", "openpi", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    print(json.dumps(export(args.model, args.openpi, args.out, device=args.device)))
