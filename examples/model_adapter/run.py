#!/usr/bin/env python3
"""Register the toy family locally, then invoke the real dexinf CLI."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Running this file directly places its directory, rather than the repository
# root, first on sys.path.  Add the root only for this source-tree example.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dexinf import cli
from dexinf.models.registry import BUILTINS
from examples.model_adapter.toy_adapter import ADAPTER, create_source


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["create-source"]:
        parser = argparse.ArgumentParser(prog=f"{Path(__file__).name} create-source")
        parser.add_argument("create-source")
        parser.add_argument("--out", required=True, type=Path)
        args = parser.parse_args(argv)
        print(create_source(args.out))
        return 0

    # This mutation lasts only for this process.  Production built-ins remain
    # explicit and unchanged.
    BUILTINS[ADAPTER.family] = ADAPTER
    return cli.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
