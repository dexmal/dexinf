"""Export a self-contained TorchScript PI0.5 vision boundary for diagnosis.

This is a PyTorch artifact, not the final native/TensorRT vision backend.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from dexinf.models.pi05.transforms import Pi05LiberoTransforms
from dexinf.models.pi05.tokenizer import Pi05Tokenizer
from dexinf.models.pi05.upstream import PALIGEMMA_TOKENIZER_SHA256
from dexinf.models.pi05.vision_artifact import verify_archive_payload_identity
from dexinf.models.pi05.building.verify_conversion import verify_conversion
from dexinf.artifacts import hash_file as sha256


def synthetic_observation() -> dict:
    """Deterministic valid LIBERO input for an artifact-build parity check."""
    pixels = np.arange(224 * 224 * 3, dtype=np.uint32).reshape(224, 224, 3)
    base = (pixels % 256).astype(np.uint8)
    wrist = ((pixels * 17 + 31) % 256).astype(np.uint8)
    return {
        "observation/image": base,
        "observation/wrist_image": wrist,
        "observation/state": np.zeros(8, dtype=np.float32),
        "prompt": "pick up the object",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("raw", "converted", "openpi", "tokenizer-model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--observation",
        type=Path,
        help="Real LIBERO .npz fixture; omit for a deterministic synthetic build fixture",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--reference-vision", type=Path)
    parser.add_argument("--reference-vision-sha256")
    args = parser.parse_args()
    if bool(args.reference_vision) != bool(args.reference_vision_sha256):
        parser.error("Reference vision path and SHA-256 must be supplied together")

    import torch
    from openpi.policies import policy_config
    from openpi.training import config as training_config
    from openpi.models import model as model_types

    conversion = verify_conversion(args.raw, args.converted, args.openpi)
    if sha256(args.tokenizer_model) != PALIGEMMA_TOKENIZER_SHA256:
        raise ValueError("PI0.5 vision export tokenizer differs from pinned PaliGemma")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    setting = training_config.get_config("pi05_libero")
    setting = dataclasses.replace(
        setting, model=dataclasses.replace(setting.model, pytorch_compile_mode=None)
    )
    policy = policy_config.create_trained_policy(
        setting, args.converted, pytorch_device=args.device
    )
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.observation is None:
        observation = synthetic_observation()
    else:
        with np.load(args.observation, allow_pickle=False) as archive:
            observation = {
                "observation/image": archive["base_image"].copy(),
                "observation/wrist_image": archive["wrist_image"].copy(),
                "observation/state": archive["state"].copy(),
                "prompt": str(archive["prompt"]),
            }
    front = Pi05LiberoTransforms(
        args.converted / "assets/physical-intelligence/libero/norm_stats.json",
        Pi05Tokenizer(args.tokenizer_model),
    )
    transformed = front.input(observation)
    batched = {
        "state": torch.from_numpy(transformed["state"]).to(args.device)[None],
        "image": {
            key: torch.from_numpy(value.copy()).to(args.device)[None]
            for key, value in transformed["image"].items()
        },
        "image_mask": {
            key: torch.as_tensor(bool(value), device=args.device)[None]
            for key, value in transformed["image_mask"].items()
        },
        "tokenized_prompt": torch.from_numpy(transformed["tokenized_prompt"]).to(args.device)[None],
        "tokenized_prompt_mask": torch.from_numpy(transformed["tokenized_prompt_mask"]).to(
            args.device
        )[None],
    }
    model_input = model_types.Observation.from_dict(batched)
    with torch.inference_mode():
        images, _, _, _, _ = policy._model._preprocess_observation(model_input, train=False)

    class Vision(torch.nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.tower = backbone.vision_tower
            self.projector = backbone.multi_modal_projector

        def forward(self, image):
            return self.projector(self.tower(image).last_hidden_state)

    vision = Vision(policy._model.paligemma_with_expert.paligemma.model).eval()
    with torch.inference_mode():
        original = [vision(image) for image in images]
        traced = torch.jit.trace(vision, images[0], check_trace=False).eval()
        replay = [traced(image) for image in images]
    differences = [
        int(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)).item())
        for a, b in zip(original, replay, strict=True)
    ]
    if any(differences):
        raise ValueError(f"PI0.5 TorchScript vision differs: {differences}")
    args.out.mkdir(parents=True, exist_ok=True)
    artifact = args.out / "pi05-vision.ts"
    traced.save(str(artifact))
    reuse = None
    if args.reference_vision is not None:
        # Copy first, then authenticate and load the immutable local bytes. The
        # engine's actual source artifact stays unchanged, including its hash.
        reference = args.out / "plan-source-vision.ts"
        shutil.copyfile(args.reference_vision, reference)
        if sha256(reference) != args.reference_vision_sha256:
            raise ValueError("TRT plan source vision changed before export")
        reuse = verify_archive_payload_identity(artifact, reference)
        adopted = torch.jit.load(str(reference), map_location=args.device).eval()
        with torch.inference_mode():
            adopted_outputs = [adopted(image) for image in images]
        adopted_differences = [
            int(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)).item())
            for a, b in zip(original, adopted_outputs, strict=True)
        ]
        if any(adopted_differences):
            raise ValueError(
                f"TRT source vision differs from fresh eager outputs: {adopted_differences}"
            )
        reuse.update(
            source_path=str(args.reference_vision),
            fresh_eager_to_fresh_ts_bitwise_mismatches=differences,
            fresh_eager_to_adopted_ts_bitwise_mismatches=adopted_differences,
        )
        reference.replace(artifact)
        if sha256(artifact) != args.reference_vision_sha256:
            raise ValueError("Adopted vision artifact changed")
    np.savez_compressed(
        args.out / "vision-fixture.npz",
        **{f"image_{i}": image.detach().cpu().numpy() for i, image in enumerate(images)},
        **{
            f"output_{i}": value.contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
            for i, value in enumerate(original)
        },
    )
    report = {
        "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "scope": "pi05-torchscript-vision-export-fixed-input-diagnostic",
        "source_model_sha256": conversion["source_model_sha256"],
        "observation_fixture": (
            "deterministic-synthetic-v1" if args.observation is None else sha256(args.observation)
        ),
        "vision_sha256": sha256(artifact),
        "fixture_sha256": sha256(args.out / "vision-fixture.npz"),
        "image_shapes": [list(image.shape) for image in images],
        "output_shapes": [list(value.shape) for value in original],
        "bitwise_mismatches": differences,
        "not_native_runtime": True,
    }
    if reuse is not None:
        report["plan_source_vision_reuse"] = reuse
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
