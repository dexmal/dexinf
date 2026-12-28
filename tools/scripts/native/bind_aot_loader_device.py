#!/usr/bin/env python3
"""Apply the AOT generator's current-device loader binding to existing bundles.

Only the Triton loader's `int dev = 0;` line changes; cubin bytes, kernel
signatures and launch code are untouched. Without --write, report unbound
loaders and exit nonzero if any remain.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from dexinf.build.native_build.aot import bind_loader_to_current_device, is_triton_loader

GENERATED = Path(__file__).resolve().parents[3] / "runtime/kernels/dm05/generated"


def triton_loaders(roots: list[Path]) -> list[Path]:
    return sorted(
        path for root in roots for path in root.rglob("*.c") if is_triton_loader(path.read_bytes())
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="*", type=Path, default=[GENERATED])
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    unbound = []
    loaders = triton_loaders(args.roots)
    if not loaders:
        raise SystemExit(f"no Triton AOT loaders under {', '.join(map(str, args.roots))}")
    for path in loaders:
        source = path.read_bytes()
        bound = bind_loader_to_current_device(source)
        if bound != source:
            unbound.append(path)
            if args.write:
                path.write_bytes(bound)
    action = "rebound" if args.write else "unbound"
    print(f"{len(loaders)} Triton AOT loaders, {len(unbound)} {action}")
    for path in unbound:
        print(f"  {path}")
    if unbound and not args.write:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
