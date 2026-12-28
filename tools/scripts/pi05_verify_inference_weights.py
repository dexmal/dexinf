"""Independently recheck a PI0.5 weight candidate before native loading."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dexinf.models.pi05.building.inference_weights import verify_candidate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    result = verify_candidate(args.candidate)
    print(
        json.dumps(
            {
                "model_id": result["model_id"],
                "effective_weight_sha256": result["effective_weight_sha256"],
                "runnable": result["runnable"],
            }
        )
    )
