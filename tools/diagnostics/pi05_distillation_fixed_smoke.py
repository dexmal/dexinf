#!/usr/bin/env python3
"""Record two identical SDK calls and require request-local bitwise stability."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from dexinf.client import Client
from dexinf.models.pi05.reference import decode_image
from dexinf.models.pi05.distillation_inference import paired_noise, validate_paired_noise_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--expected-identity", required=True)
    parser.add_argument("--noise-seed", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    request = json.loads(args.request.read_text())
    request_id = request["request_id"]
    images = {name: decode_image(value) for name, value in request["images"].items()}
    _, expected_noise = paired_noise(request_id, args.noise_seed)
    with Client(args.endpoint, timeout=180) as client:
        model = client.model()
        if model.get("bundle_sha256") != args.expected_identity:
            raise ValueError("service identity differs from independent preflight")
        results = [
            client.infer(
                instruction=request["instruction"],
                images=images,
                state=request["state"],
                request_id=request_id,
            )
            for _ in range(2)
        ]
    for result in results:
        validate_paired_noise_hash(result.noise_sha256, expected_noise)
    first = np.asarray(results[0].actions, dtype="<f4")
    second = np.asarray(results[1].actions, dtype="<f4")
    if first.tobytes() != second.tobytes():
        raise ValueError("fixed request actions are not bitwise stable")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "status": "passed",
                "request_file_sha256": hashlib.sha256(args.request.read_bytes()).hexdigest(),
                "request_id": request_id,
                "expected_identity": args.expected_identity,
                "noise_sha256": expected_noise,
                "actions_sha256": hashlib.sha256(first.tobytes()).hexdigest(),
                "shape": list(first.shape),
                "calls": 2,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
