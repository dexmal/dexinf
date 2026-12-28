"""Prepare an existing fixed-noise replay for native model ABI comparisons.

No oracle outputs are regenerated. The source replay's normalized outputs are
copied alongside inputs produced by the frozen bundle's Python frontend.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import numpy as np


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def run(args):
    from dexinf.models.pi05.reference import upstream_observation
    from dexinf.models.pi05.tokenizer import Pi05Tokenizer
    from dexinf.models.pi05.transforms import Pi05LiberoTransforms

    protocol = json.loads((args.replay / "protocol.json").read_text())
    if digest(args.bundle / "manifest.json") != protocol["bundle_sha256"]:
        raise ValueError("Replay bundle differs")
    records = {c["label"]: c for c in protocol["cases"]}
    frontend = Pi05LiberoTransforms(
        args.bundle / "model/norm_stats.json",
        Pi05Tokenizer(args.bundle / "model/paligemma_tokenizer.model"),
    )
    args.out.mkdir(exist_ok=False, parents=True)
    cases = []
    for label in protocol["order"]:
        source = args.replay / "cases" / label
        original = records[label]
        if (
            digest(source / "request.json") != original["request_sha256"]
            or digest(source / "noise.f32") != original["noise_sha256"]
        ):
            raise ValueError(f"Replay request/noise differs: {label}")
        request = json.loads((source / "request.json").read_text())
        images, image_masks, tokens, mask, _ = frontend.model_inputs(
            frontend.input(upstream_observation(request)), device="cuda:0"
        )
        if [bool(x.item()) for x in image_masks] != [True, True, False]:
            raise ValueError("Image mask differs")
        out = args.out / label
        out.mkdir()
        np.stack([x.cpu().numpy()[0] for x in images]).astype("<f4").tofile(out / "images.f32")
        tokens.cpu().numpy().astype("<i4").tofile(out / "tokens.i32")
        mask.cpu().numpy().astype("u1").tofile(out / "mask.u8")
        shutil.copyfile(source / "noise.f32", out / "noise.f32")
        shutil.copyfile(source / "expected.normalized.f32", out / "expected.f32")
        cases.append(
            {
                "label": label,
                "request_sha256": original["request_sha256"],
                "files": {p.name: digest(p) for p in sorted(out.iterdir())},
                "valid_text_tokens": int(mask.sum().item()),
            }
        )
    report = {
        "timestamp_utc8": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "scope": "prepared-input-expansion-of-existing-fixed-noise-replay",
        "protocol_sha256": digest(args.replay / "protocol.json"),
        "bundle_manifest_sha256": digest(args.bundle / "manifest.json"),
        "script_sha256": digest(Path(__file__)),
        "cases": cases,
        "quality_claim": False,
        "oracle_recomputed": False,
    }
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"cases": len(cases), "out": str(args.out)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "replay", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
