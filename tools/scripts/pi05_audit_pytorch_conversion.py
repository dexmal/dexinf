"""Audit the official PI0.5 converter's actual load-state mapping.

Run in the isolated openpi environment. The converter is intercepted before it
writes another large checkpoint; the saved BF16 file is checked tensor by tensor.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path


class AuditComplete(Exception):
    """The converter reached its load-state boundary and the audit finished."""


UNUSED_EXPERT_HEAD = "paligemma_with_expert.gemma_expert.lm_head.weight"
PALIGEMMA_HEAD = "paligemma_with_expert.paligemma.lm_head.weight"
PALIGEMMA_EMBED = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"


def mapping_coverage(expected: dict, supplied: dict, aliases: dict[str, str]) -> dict:
    missing = sorted(set(expected) - set(supplied))
    unexpected = sorted(set(supplied) - set(expected))
    mismatched = sorted(
        key
        for key in set(expected) & set(supplied)
        if tuple(expected[key].shape) != tuple(supplied[key].shape)
    )
    tolerated_aliases = sorted(key for key in missing if aliases.get(key) in supplied)
    known_unused = sorted(set(missing) & {UNUSED_EXPERT_HEAD})
    unresolved = sorted(set(missing) - set(tolerated_aliases) - set(known_unused))
    return {
        "expected_count": len(expected),
        "supplied_count": len(supplied),
        "missing": missing,
        "tied_aliases": tolerated_aliases,
        "known_unmapped_unused": known_unused,
        "unresolved_missing": unresolved,
        "unexpected": unexpected,
        "shape_mismatch": mismatched,
    }


def audit(raw: Path, saved: Path, upstream: Path, out: Path) -> dict:
    import torch
    from safetensors import safe_open
    from openpi.training import config as training_config
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

    converter_path = upstream / "examples/convert_jax_model_to_pytorch.py"
    spec = importlib.util.spec_from_file_location("openpi_pi05_converter_audit", converter_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import pinned openpi converter")
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    original = PI0Pytorch.load_state_dict
    report = {}

    def intercept(self, supplied, strict=True, *args, **kwargs):
        expected = self.state_dict()
        storage_owner = {}
        aliases = {}
        for key, value in expected.items():
            storage_key = (
                value.untyped_storage().data_ptr(),
                value.storage_offset(),
                tuple(value.shape),
                tuple(value.stride()),
            )
            owner = storage_owner.setdefault(storage_key, key)
            if owner != key:
                aliases[key] = owner
        coverage = mapping_coverage(expected, supplied, aliases)
        saved_path = saved / "model.safetensors"
        saved_keys = set()
        value_mismatch = []
        dtype_mismatch = []
        tied_value_mismatch = False
        if not coverage["shape_mismatch"]:
            with safe_open(saved_path, framework="pt", device="cpu") as reader:
                saved_keys = set(reader.keys())
                for key in sorted(set(supplied) & saved_keys):
                    stored = reader.get_tensor(key)
                    converted = supplied[key].to(stored.dtype).contiguous()
                    if stored.dtype != torch.bfloat16:
                        dtype_mismatch.append(key)
                    if not torch.equal(stored, converted):
                        value_mismatch.append(key)
                if PALIGEMMA_HEAD in saved_keys and PALIGEMMA_EMBED in supplied:
                    tied_value_mismatch = not torch.equal(
                        reader.get_tensor(PALIGEMMA_HEAD),
                        supplied[PALIGEMMA_EMBED].to(torch.bfloat16),
                    )
                else:
                    tied_value_mismatch = True
        supplied_not_saved = sorted(set(supplied) - saved_keys)
        saved_not_supplied = sorted(saved_keys - set(supplied))
        complete_for_inference = (
            not coverage["unresolved_missing"]
            and not coverage["unexpected"]
            and not coverage["shape_mismatch"]
            and not dtype_mismatch
            and not value_mismatch
            and not tied_value_mismatch
            and supplied_not_saved == [PALIGEMMA_EMBED]
            and saved_not_supplied == sorted((PALIGEMMA_HEAD, UNUSED_EXPERT_HEAD))
        )
        report.update(
            {
                "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
                "source_converter": str(converter_path),
                "checkpoint": str(raw),
                "saved_weights": str(saved_path),
                "requested_strict": strict,
                "coverage": coverage,
                "saved_tensor_count": len(saved_keys),
                "supplied_not_saved": supplied_not_saved,
                "saved_not_supplied": saved_not_supplied,
                "saved_dtype_not_bfloat16": dtype_mismatch,
                "saved_value_mismatch": value_mismatch,
                "tied_value_mismatch": tied_value_mismatch,
                "complete_for_inference_mapping": complete_for_inference,
            }
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
        raise AuditComplete

    PI0Pytorch.load_state_dict = intercept
    try:
        config = training_config.get_config("pi05_libero").model
        try:
            converter.convert_pi0_checkpoint(str(raw), "bfloat16", str(saved), config)
        except AuditComplete:
            pass
        else:
            raise RuntimeError("PI0.5 converter did not reach its load-state boundary")
    finally:
        PI0Pytorch.load_state_dict = original
    if not report["complete_for_inference_mapping"]:
        raise RuntimeError(f"PI0.5 conversion mapping audit failed; inspect {out}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--saved", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.raw, args.saved, args.upstream, args.out)
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "coverage",
                    "saved_tensor_count",
                    "supplied_not_saved",
                    "saved_not_supplied",
                    "saved_dtype_not_bfloat16",
                    "saved_value_mismatch",
                    "tied_value_mismatch",
                    "complete_for_inference_mapping",
                )
            },
            indent=2,
        )
    )
