#!/usr/bin/env python3
"""Build a PI0.5 bundle from verified prebuilt assets and a fresh Rust binary."""

import argparse
import json
from pathlib import Path

from dexinf.models.pi05.build_from_assets import build_from_assets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--runtime-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cargo", default="cargo")
    parser.add_argument("--cargo-offline", action="store_true")
    parser.add_argument("--scratch-parent", type=Path)
    parser.add_argument("--provider-lib-dir", type=Path, action="append", default=[])
    parser.add_argument("--nvrtc-lib-dir", type=Path)
    parser.add_argument("--bundle-providers", action="store_true")
    parser.add_argument("--provider-license-dir", type=Path)
    args = parser.parse_args()
    result = build_from_assets(
        args.inputs,
        args.runtime_source,
        args.out,
        cargo=args.cargo,
        offline=args.cargo_offline,
        scratch_parent=args.scratch_parent,
        provider_lib_dirs=args.provider_lib_dir,
        nvrtc_lib_dir=args.nvrtc_lib_dir,
        bundle_providers=args.bundle_providers,
        provider_license_dir=args.provider_license_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
