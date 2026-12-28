"""Start pinned OpenPI's server with an explicit converted-model precision mode."""

from __future__ import annotations

import dataclasses
import logging
import os
import runpy
import socket
import sys


def main() -> None:
    import torch
    from openpi.policies import policy_config
    from openpi.training import config

    eager = os.environ.get("PI05_PYTORCH_EAGER") == "1"
    precision = os.environ.get("PI05_PYTORCH_PRECISION_MODE", "upstream")
    if precision not in ("upstream", "strict") or (precision == "strict" and not eager):
        raise ValueError("PI0.5 strict precision requires a converted PyTorch policy")
    original_get_config = config.get_config
    original_create = policy_config.create_trained_policy
    original_resolve = socket.gethostbyname

    def get_config(name: str):
        value = original_get_config(name)
        if eager and name == "pi05_libero":
            value = dataclasses.replace(
                value, model=dataclasses.replace(value.model, pytorch_compile_mode=None)
            )
        return value

    def create(*args, **kwargs):
        policy = original_create(*args, **kwargs)
        if eager:
            if precision == "strict":
                torch.set_float32_matmul_precision("highest")
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            logging.warning(
                "PI0.5 converted server arithmetic: requested=%s actual=%s "
                "cuda_allow_tf32=%s cudnn_allow_tf32=%s",
                precision,
                torch.get_float32_matmul_precision(),
                torch.backends.cuda.matmul.allow_tf32,
                torch.backends.cudnn.allow_tf32,
            )
            if precision == "strict" and (
                torch.get_float32_matmul_precision() != "highest"
                or torch.backends.cuda.matmul.allow_tf32
            ):
                raise ValueError("PI0.5 converted server strict precision differs")
        return policy

    config.get_config = get_config
    policy_config.create_trained_policy = create
    socket.gethostbyname = lambda host: (
        "127.0.0.1" if host == socket.gethostname() else original_resolve(host)
    )
    sys.argv = ["scripts/serve_policy.py", *sys.argv[1:]]
    runpy.run_path("scripts/serve_policy.py", run_name="__main__")


if __name__ == "__main__":
    main()
