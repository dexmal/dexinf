"""Prepare held-out observations with a separately identified native reference.

This creates a NEW validation corpus. It never overwrites an existing parity
oracle. Outputs are from the accepted frozen native bundle, not a JAX oracle;
all candidate comparisons must retain that distinction.
"""

from __future__ import annotations

import argparse
import ctypes as C
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from tools.diagnostics.pi05_prefix_fp8_collect import Weight, digest, load_manifest, observation


def main(args):
    import torch
    from safetensors import safe_open
    from dexinf.artifacts import load_bundle
    from dexinf.models.pi05.tokenizer import Pi05Tokenizer
    from dexinf.models.pi05.transforms import Pi05LiberoTransforms

    if args.out.exists():
        raise FileExistsError(args.out)
    bundle_sha = digest(args.bundle / "manifest.json")
    if bundle_sha != args.expected_bundle_sha256:
        raise ValueError("Frozen reference bundle identity differs")
    load_bundle(args.bundle, require_parity=False)
    if args.library.resolve(strict=True) != (
        args.bundle / "runtime/lib/libpi05-model-libtorch.so"
    ).resolve(strict=True):
        raise ValueError("Reference library must belong to the frozen bundle")
    _, samples = load_manifest(args.input_manifest, "validation", bundle_sha)
    lib = C.CDLL(str(args.library.resolve(strict=True)))
    lib.pi05_model_last_error.restype = C.c_char_p
    lib.pi05_model_create.argtypes = [
        C.c_char_p,
        C.c_int,
        C.POINTER(Weight),
        C.c_size_t,
        C.POINTER(C.c_void_p),
    ]
    lib.pi05_model_forward.argtypes = [
        C.c_void_p,
        C.c_void_p,
        C.c_size_t,
        C.c_void_p,
        C.c_void_p,
        C.c_size_t,
        C.c_void_p,
        C.c_size_t,
        C.c_void_p,
        C.c_size_t,
    ]
    lib.pi05_model_destroy.argtypes = [C.c_void_p]
    tensors, names, shapes = [], [], []
    with safe_open(
        str(args.bundle / "model/weights.safetensors"), framework="pt", device="cpu"
    ) as weights:
        for name in weights.keys():
            value = weights.get_tensor(name)
            if value.dtype != torch.bfloat16 or not value.is_contiguous():
                raise ValueError("Reference weights differ from native BF16 contract")
            tensors.append(value)
            names.append(name.encode())
            shapes.append((C.c_int64 * value.ndim)(*value.shape))
    descriptors = (Weight * len(tensors))(
        *[
            Weight(name, value.data_ptr(), value.numel(), shape, value.ndim)
            for name, value, shape in zip(names, tensors, shapes)
        ]
    )

    def check(code):
        if code:
            raise RuntimeError(lib.pi05_model_last_error().decode())

    frontend = Pi05LiberoTransforms(
        args.bundle / "model/norm_stats.json",
        Pi05Tokenizer(args.bundle / "model/paligemma_tokenizer.model"),
    )
    handle = C.c_void_p()
    check(
        lib.pi05_model_create(
            str(args.bundle / "vision/pi05-vision.ts").encode(),
            0,
            descriptors,
            len(tensors),
            C.byref(handle),
        )
    )
    records = []
    args.out.mkdir(parents=True)
    try:
        for index, (source, identity) in enumerate(samples):
            images, image_masks, tokens, mask, _ = frontend.model_inputs(
                frontend.input(observation(source)), device="cuda:0"
            )
            if [bool(x.item()) for x in image_masks] != [True, True, False]:
                raise ValueError("Reference image mask differs")
            image_cpu = np.stack([x.cpu().numpy()[0] for x in images]).astype("<f4")
            token_cpu = tokens.cpu().numpy().astype("<i4")
            mask_cpu = mask.cpu().numpy().astype("u1")
            seed = int.from_bytes(
                sha256(("pi05-fp8-validation-v1:" + identity["semantic_sha256"]).encode()).digest()[
                    :16
                ],
                "little",
            )
            noise = np.random.default_rng(seed).standard_normal(320).astype("<f4")
            output = np.empty(320, dtype="<f4")
            check(
                lib.pi05_model_forward(
                    handle,
                    image_cpu.ctypes.data,
                    image_cpu.size,
                    token_cpu.ctypes.data,
                    mask_cpu.ctypes.data,
                    token_cpu.size,
                    noise.ctypes.data,
                    noise.size,
                    output.ctypes.data,
                    output.size,
                )
            )
            if not np.isfinite(output).all():
                raise ValueError("Nonfinite frozen reference output")
            label = f"heldout-{index:02d}"
            case = args.out / label
            case.mkdir()
            for name, value in (
                ("images.f32", image_cpu),
                ("tokens.i32", token_cpu),
                ("mask.u8", mask_cpu),
                ("noise.f32", noise),
                ("expected.f32", output),
            ):
                value.tofile(case / name)
            records.append(
                {
                    "label": label,
                    "source": str(source),
                    "semantic_sha256": identity["semantic_sha256"],
                    "valid_text_tokens": int(mask_cpu.sum()),
                    "files": {p.name: digest(p) for p in sorted(case.iterdir())},
                }
            )
    finally:
        check(lib.pi05_model_destroy(handle))
    report = {
        "timestamp_utc8": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "scope": "new-heldout-native-reference-replay-not-jax-oracle",
        "bundle_manifest_sha256": bundle_sha,
        "library_sha256": digest(args.library),
        "weights_sha256": digest(args.bundle / "model/weights.safetensors"),
        "vision_sha256": digest(args.bundle / "vision/pi05-vision.ts"),
        "cohort_manifest_sha256": digest(args.input_manifest),
        "script_sha256": digest(Path(__file__)),
        "noise": "distinct deterministic NumPy PCG64 standard normal per semantic ID",
        "cases": records,
        "quality_claim": False,
        "existing_oracles_modified": False,
    }
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"cases": len(records), "out": str(args.out)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "library", "input-manifest", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-bundle-sha256", required=True)
    main(parser.parse_args())
