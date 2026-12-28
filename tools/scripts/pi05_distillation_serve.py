#!/usr/bin/env python3
"""Serve a frozen PI0.5 distillation evaluation arm over the existing SDK API."""

import argparse
import signal

from dexinf.models.pi05.distillation_inference import ARMS, DistillationReference
from dexinf.models.pi05.reference import serve


def main():
    # Docker PID 1 needs an explicit TERM handler; the evaluator stops this
    # dedicated service only after all policy requests have completed.
    def stop(_signum, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--arm", required=True, choices=sorted(ARMS))
    parser.add_argument("--noise-seed", required=True, type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    args = parser.parse_args()
    reference = DistillationReference(
        args.checkpoint, arm=args.arm, noise_seed=args.noise_seed, device=args.device
    )
    serve(reference, args.host, args.port)


if __name__ == "__main__":
    main()
