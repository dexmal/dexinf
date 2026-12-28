"""Compatibility CLI for dexinf's packaged PI0.5 openpi reference server."""

from __future__ import annotations

import argparse
from pathlib import Path

from dexinf.models.pi05.reference import (  # noqa: F401 - historical imports
    CAMERAS,
    Reference,
    decode_image,
    reference_identity,
    serve,
    upstream_observation,
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18005)
    parser.add_argument("--fixed-noise", type=Path)
    args = parser.parse_args()
    serve(Reference(args.checkpoint, fixed_noise=args.fixed_noise), args.host, args.port)
