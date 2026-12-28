#!/usr/bin/env python3
"""Rebuild the exact b704 DM05 FlexAttention cubins from Transformers APIs.

This reproduces the historical b704 kernel against an explicitly supplied
golden-data directory and pinned toolchain. Debug paths affect cubin hashes;
--check verifies the committed assets and does not rebuild them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers.integrations.flex_attention import flex_attention_forward
from transformers.models.gemma3.configuration_gemma3 import Gemma3TextConfig
from transformers.models.gemma3.modeling_gemma3 import (
    create_causal_mask,
    create_sliding_window_causal_mask,
    token_type_ids_mask_function,
)


SEQ = 704
HEAD_DIM = 256
Q_HEADS = 8
KV_HEADS = 4
ROOT = None
CACHE = Path(os.environ.get("TORCHINDUCTOR_CACHE_DIR", "/tmp/dm05_flex_cache"))
OUTPUT = None
EXPECTED_SHA = {
    "sliding": "e8224c3e9f8fd0b945e49256ce567b80f1c36936a82f6ce9615adc0838c6e6e4",
    "full": "821d66c66814de524c939fa6ff56c19dc4154e7774fb9179e7cffc0ae5cd3dec",
}
DEPLOYED_SHA = {
    "sliding": "e35af0ebb1679de4ec74065f52eaa0e50e3c630621200b8e39e0b16f2cd4921e",
    "full": "7f5cb05b7bbd91900c5eec1d45704ec2ce67c25661029f934e4cbfffeb770e3e",
}
KERNEL_OPTIONS = {
    "BLOCK_M": 16,
    "BLOCK_N": 32,
    "num_stages": 1,
    "num_warps": 4,
    "ROWS_GUARANTEED_SAFE": False,
}


def read_bf16(path: Path, shape: tuple[int, ...]) -> torch.Tensor:
    array = np.fromfile(path, dtype="<u2")
    wanted = int(np.prod(shape))
    if array.size != wanted:
        raise RuntimeError(f"{path}: got {array.size}, expected {wanted}")
    return torch.from_numpy(array.copy()).view(torch.bfloat16).reshape(shape)


def read_i64(path: Path, shape: tuple[int, ...]) -> torch.Tensor:
    array = np.fromfile(path, dtype="<i8")
    wanted = int(np.prod(shape))
    if array.size != wanted:
        raise RuntimeError(f"{path}: got {array.size}, expected {wanted}")
    return torch.from_numpy(array.copy()).reshape(shape)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument(
        "--asset-dir",
        type=Path,
        default=repo_root / "runtime/kernels/dm05/generated/sm89/flex_b704",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the deployed cubin assets and exit without compiling",
    )
    args = parser.parse_args()
    if not args.check and (args.data_root is None or args.output_dir is None):
        parser.error("rebuilding requires --data-root and --output-dir")
    return args


def check_deployed_assets(asset_dir: Path) -> None:
    expected_sizes = {"sliding": 99_376, "full": 98_736}
    for variant in ("sliding", "full"):
        path = asset_dir / f"{variant}.cubin"
        actual_size = path.stat().st_size
        actual_sha = sha256(path)
        if actual_size != expected_sizes[variant] or actual_sha != DEPLOYED_SHA[variant]:
            raise RuntimeError(
                f"deployed {variant} cubin mismatch: size={actual_size}, sha256={actual_sha}"
            )
    print("b704 generated FlexAttention cubins verified")


def make_masks(token_types: torch.Tensor, attention_mask: torch.Tensor):
    config = Gemma3TextConfig(
        hidden_size=2560,
        intermediate_size=10240,
        num_hidden_layers=34,
        num_attention_heads=Q_HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        sliding_window=4096,
        max_position_embeddings=131072,
    )
    config._attn_implementation = "flex_attention"
    inputs_embeds = torch.empty((1, SEQ, 2560), dtype=torch.bfloat16, device="cuda")
    cache_position = torch.arange(SEQ, dtype=torch.int64, device="cuda")
    position_ids = cache_position.unsqueeze(0)
    is_image = token_types == 1
    previous_is_image = F.pad(is_image, (1, 0), value=False)[:, :-1]
    image_group_ids = torch.where(
        is_image,
        (is_image & ~previous_is_image).int().cumsum(dim=1).to(torch.int64) - 1,
        torch.full_like(token_types, -1),
    )
    image_mask = token_type_ids_mask_function(token_types, image_group_ids)
    arguments = {
        "config": config,
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "cache_position": cache_position,
        "past_key_values": None,
        "position_ids": position_ids,
        "or_mask_function": image_mask,
    }
    full = create_causal_mask(**arguments)
    sliding = create_sliding_window_causal_mask(**arguments)
    if full.__class__.__name__ != "BlockMask":
        raise RuntimeError(f"full mask is {type(full)}, expected BlockMask")
    if sliding.__class__.__name__ != "BlockMask":
        raise RuntimeError(f"sliding mask is {type(sliding)}, expected BlockMask")
    return full, sliding


def valid_metadata(mask) -> dict[str, list[int]]:
    return {
        "partial_count": mask.kv_num_blocks.cpu().flatten().tolist(),
        "partial_index": mask.kv_indices.cpu().flatten().tolist(),
        "full_count": mask.full_kv_num_blocks.cpu().flatten().tolist(),
        "full_index": mask.full_kv_indices.cpu().flatten().tolist(),
    }


def run_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask,
) -> torch.Tensor:
    output, _ = flex_attention_forward(
        module,
        query,
        key,
        value,
        mask,
        scaling=0.0625,
        dropout=0.0,
        sliding_window=4096,
        kernel_options=KERNEL_OPTIONS,
    )
    torch.cuda.synchronize()
    return output


def compare(name: str, actual: torch.Tensor, expected: torch.Tensor) -> dict:
    mismatch = actual.view(torch.uint16) != expected.view(torch.uint16)
    difference = (actual.float() - expected.float()).abs()
    result = {
        "mismatch": int(mismatch.sum()),
        "elements": actual.numel(),
        "max": float(difference.max()),
        "mean": float(difference.mean()),
        "output_sha256": hashlib.sha256(
            actual.cpu().view(torch.uint16).numpy().tobytes()
        ).hexdigest(),
    }
    print(f"{name}.parity={json.dumps(result, sort_keys=True)}")
    return result


def find_cubins() -> dict[str, dict]:
    candidates: dict[str, list[dict]] = {"full": [], "sliding": []}
    for metadata_path in sorted(CACHE.glob("triton/*/*/triton_tem_fused_flex_attention_0.json")):
        metadata = json.loads(metadata_path.read_text())
        cubin = metadata_path.with_suffix(".cubin")
        source = metadata_path.with_suffix(".source")
        ptx = metadata_path.with_suffix(".ptx")
        if not (cubin.is_file() and source.is_file() and ptx.is_file()):
            continue
        source_text = source.read_text(errors="replace")
        ptx_text = ptx.read_text(errors="replace")
        variant = (
            "sliding"
            if re.search(r"arith\.constant (?:dense<)?4096(?:>)? : i64", source_text)
            else "full"
        )
        parameter_count = len(
            re.findall(
                r"^\s*\.param \.u64 \.ptr \.global",
                ptx_text,
                flags=re.MULTILINE,
            )
        )
        checks = {
            "arch": metadata.get("arch"),
            "target_arch": metadata.get("target", {}).get("arch"),
            "num_warps": metadata.get("num_warps"),
            "num_stages": metadata.get("num_stages"),
            "shared": metadata.get("shared"),
            "global_scratch_size": metadata.get("global_scratch_size"),
            "profile_scratch_size": metadata.get("profile_scratch_size"),
            "parameter_count": parameter_count,
        }
        expected_checks = {
            "arch": "sm89",
            "target_arch": 89,
            "num_warps": 4,
            "num_stages": 1,
            "shared": 25600,
            "global_scratch_size": 0,
            "profile_scratch_size": 0,
            "parameter_count": 16,
        }
        if checks != expected_checks:
            raise RuntimeError(f"unexpected cubin metadata for {metadata_path}: {checks}")
        candidates[variant].append(
            {
                "cubin": cubin,
                "metadata": metadata_path,
                "source": source,
                "sha256": sha256(cubin),
                "checks": checks,
            }
        )

    selected: dict[str, dict] = {}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for variant, items in candidates.items():
        unique = {item["sha256"]: item for item in items}
        if not unique:
            raise RuntimeError(f"no {variant} Flex cubin found under {CACHE}")
        target = EXPECTED_SHA[variant]
        item = unique.get(target)
        if item is None:
            if len(unique) != 1:
                raise RuntimeError(f"ambiguous {variant} cubins: {sorted(unique)}")
            item = next(iter(unique.values()))
        destination = OUTPUT / f"prefix_flex_{variant}_b704_sm89.cubin"
        shutil.copy2(item["cubin"], destination)
        selected[variant] = {
            "source_path": str(item["cubin"]),
            "output_path": str(destination),
            "sha256": item["sha256"],
            "expected_sha256": target,
            "sha256_exact": item["sha256"] == target,
            "metadata": item["checks"],
        }
    return selected


def main() -> None:
    global ROOT, CACHE, OUTPUT
    args = parse_args()
    ROOT = args.data_root
    CACHE = args.cache_dir
    OUTPUT = args.output_dir
    if args.check:
        check_deployed_assets(args.asset_dir)
        return
    if CACHE.exists() and any(CACHE.iterdir()) and os.environ.get("DM05_FLEX_REUSE_CACHE") != "1":
        raise RuntimeError(f"refusing non-empty cache: {CACHE}")
    CACHE.mkdir(parents=True, exist_ok=True)
    golden = ROOT / "goldens/student19k_fp8_pack_oracle_b704_diag_v2_cache"
    rust = ROOT / "rust_prefix_rms_exact_stage_v1"
    python = ROOT / "results/python_prefix_stage_replay_v1"
    query = read_bf16(rust / "prefix_layer_0_query.bf16", (1, Q_HEADS, SEQ, HEAD_DIM)).cuda()
    key = read_bf16(rust / "prefix_layer_0_key.bf16", (1, KV_HEADS, SEQ, HEAD_DIM)).cuda()
    value = read_bf16(rust / "prefix_layer_0_value.bf16", (1, KV_HEADS, SEQ, HEAD_DIM)).cuda()
    expected = read_bf16(
        python / "prefix_layer_0_attention.bf16",
        (1, SEQ, Q_HEADS, HEAD_DIM),
    ).cuda()
    token_types = read_i64(golden / "token_type_ids.i64", (1, SEQ)).cuda()
    attention_mask = read_i64(golden / "attention_mask.i64", (1, SEQ)).cuda()

    full_mask, sliding_mask = make_masks(token_types, attention_mask)
    metadata = {
        "full": valid_metadata(full_mask),
        "sliding": valid_metadata(sliding_mask),
    }
    print(f"block_metadata={json.dumps(metadata, sort_keys=True)}")
    for full_tensor, sliding_tensor in zip(
        (
            full_mask.kv_num_blocks,
            full_mask.kv_indices,
            full_mask.full_kv_num_blocks,
            full_mask.full_kv_indices,
        ),
        (
            sliding_mask.kv_num_blocks,
            sliding_mask.kv_indices,
            sliding_mask.full_kv_num_blocks,
            sliding_mask.full_kv_indices,
        ),
    ):
        if not torch.equal(full_tensor, sliding_tensor):
            raise RuntimeError("b704 full/sliding sparse metadata differs")

    module = torch.nn.Module().eval()
    # Match the causal-mask mapping construction order in dm05_infer_arch.py.
    full_output = run_attention(module, query, key, value, full_mask)
    sliding_output = run_attention(module, query, key, value, sliding_mask)
    parity = {
        "full": compare("full", full_output, expected),
        "sliding": compare("sliding", sliding_output, expected),
    }
    if parity["full"]["mismatch"] or parity["sliding"]["mismatch"]:
        raise RuntimeError("compiled Transformers Flex output failed oracle parity")

    cubins = find_cubins()
    manifest = {
        "schema": "dm05-flex-vendor-generator-v1",
        "bucket": SEQ,
        "image": "sha256:dd50d9c5b10590df274c4d190f323f5fd59038dea54b6d2c726da716b8701ef0",
        "torch": torch.__version__,
        "triton": __import__("triton").__version__,
        "cache": str(CACHE),
        "kernel_options": KERNEL_OPTIONS,
        "metadata": metadata,
        "parity": parity,
        "cubins": cubins,
    }
    manifest_path = OUTPUT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"manifest={manifest_path}")
    print(json.dumps(cubins, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
