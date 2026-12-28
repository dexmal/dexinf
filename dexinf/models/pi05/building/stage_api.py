"""Validate the frozen PI0.5 stage ABI v1 and generate additive declarations."""

from __future__ import annotations

import argparse
import hashlib
import re

from dexinf.models.pi05.building.native import STAGES, SOURCE


# The 20261024 SM89 build-input kit records these exact header bytes.
# Keep v1 immutable; additions belong in stage_api_extensions.h. Changing an
# existing declaration requires a new ABI version and matching native assets.
STAGE_ABI_V1_SHA256 = "69f8e483211b4d223d090ab2de55bae4b7c352e7551ae68b5275681e3e71569c"
DECLARATION = r"((?:int|void)\s+(pi05_\w+)\s*\([^{}]*?\))"

# Canonical declarations already recorded by native asset inventories. Source
# formatting may change, but each exported signature must still match its tokens.
EXTENSION_DECLARATIONS = """int pi05_action_projection_has_persistent_workspace();
int pi05_snapflow_update_device(
    void* handle, const void* noise, const void* velocity, void* output,
    void* stream, char* error, size_t error_capacity);
int pi05_policy_graph_create(
    void* conditioning, void* prefix, void* transfer, void* expert,
    void** result, char* error, size_t capacity);
int pi05_policy_graph_run(
    void* handle, void* stream, char* error, size_t capacity);
void pi05_policy_graph_destroy(void* handle);
int pi05_expert_attention_run_tensorcore_device(
    void* handle, const void* query, const void* suffix_key,
    const void* suffix_value, void* output, void* scales, void* stream,
    char* error, size_t capacity);
int pi05_expert_attention_bind_prefix_device(
    void* handle, const void* key, const void* value, const void* mask);
int pi05_expert_attention_output_run_projection_device(
    void* handle, const void* context, const void* scales, void* projection,
    void* stream, char* error, size_t capacity);
int pi05_expert_mlp_run_residual_adarms_device(
    void* handle, const void* residual, const void* projection, const void* residual_gate,
    const void* modulation, void* hidden, void* mlp, void* gate, void* final_output,
    void* stream, char* error, size_t capacity);
int pi05_expert_qkv_run_adarms_device(
    void* handle, const void* input, const void* modulation, void* query, void* key,
    void* value, void* gate, void* stream, char* error, size_t capacity);
int pi05_expert_qkv_run_residual_adarms_device(
    void* handle, const void* residual, const void* projection, const void* residual_gate,
    const void* modulation, void* hidden, void* query, void* key, void* value,
    void* gate, void* stream, char* error, size_t capacity);
int pi05_prefix_attention_is_fa2();
int pi05_prefix_attention_output_no_copy_enabled(void* handle);
int pi05_libero_suffix_layout_generate(
    const std::uint8_t* prefix_mask, std::int32_t* suffix_positions,
    float* suffix_attention_mask, char* error, std::size_t error_capacity);
int pi05_prefix_mlp_no_copy_enabled(void* handle);
int pi05_prefix_mlp_set_norm(
    void* handle, const float* weight, char* error, size_t capacity);
int pi05_prefix_mlp_run_norm_device(
    void* handle, const void* input, void* output, void* stream, char* error, size_t capacity);
int pi05_prefix_mlp_quantization_scales(
    void* handle, float* scales, int set, char* error, size_t capacity);
int pi05_prefix_qkv_run_rope_device(
    void* handle, const void* input, const void* cosine, const void* sine,
    void* rotated_query, void* cache_key, void* cache_value, void* stream,
    char* error, std::size_t error_capacity);
int pi05_prefix_qkv_no_copy_enabled(void* handle);"""


def _declaration_tokens(declaration: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+|::|&&|[^\s]", declaration))


def _new_declaration(declaration: str) -> str:
    text = " ".join(_declaration_tokens(declaration))
    for before, after in (
        (" :: ", "::"),
        (" *", "*"),
        (" &", "&"),
        (" ( ", "("),
        ("( )", "()"),
        (" )", ")"),
        (" ,", ","),
    ):
        text = text.replace(before, after)
    return text


def render_headers() -> dict[str, str]:
    baseline = (SOURCE / "stage_api.h").read_bytes()
    if hashlib.sha256(baseline).hexdigest() != STAGE_ABI_V1_SHA256:
        raise ValueError("PI0.5 stage ABI v1 header differs from the frozen SM89 contract")
    baseline = baseline.decode("utf-8")
    declarations = {}
    for filename in sorted({row[1] for row in STAGES}):
        source = (SOURCE / filename).read_text()
        for match in re.finditer(r'extern "C"\s+' + DECLARATION + r"\s*\{", source):
            name = match.group(2)
            if name in declarations:
                raise ValueError(f"Duplicate PI0.5 stage declaration: {name}")
            declarations[name] = match.group(1)
    if not declarations:
        raise ValueError("No PI0.5 native stage declarations found")
    for match in re.finditer(DECLARATION + ";", baseline):
        name = match.group(2)
        declaration = declarations.pop(name, "")
        if _declaration_tokens(declaration) != _declaration_tokens(match.group(1)):
            raise ValueError(f"PI0.5 stage ABI v1 declaration missing or changed: {name}")
    extension_declarations = []
    for match in re.finditer(DECLARATION + ";", EXTENSION_DECLARATIONS):
        name = match.group(2)
        declaration = declarations.pop(name, "")
        if _declaration_tokens(declaration) != _declaration_tokens(match.group(1)):
            raise ValueError(f"PI0.5 stage extension declaration missing or changed: {name}")
        extension_declarations.append(match.group(1) + ";")
    extension_declarations.extend(
        _new_declaration(declarations[name]) + ";" for name in sorted(declarations)
    )
    extensions = (
        "// Generated by tools/scripts/pi05_generate_stage_api.py; do not edit.\n"
        '#pragma once\n#include "stage_api.h"\n'
        "// Additive interfaces for newly built native stages; absent from historical kits.\n"
        'extern "C" {\n' + "\n".join(extension_declarations) + "\n}\n"
    )
    return {"stage_api.h": baseline, "stage_api_extensions.h": extensions}


def render() -> str:
    """Return the validated, byte-stable v1 header."""
    return render_headers()["stage_api.h"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, content in render_headers().items():
        output = SOURCE / name
        if args.check:
            if not output.is_file() or output.read_bytes() != content.encode("utf-8"):
                raise SystemExit(f"PI0.5 generated stage declarations differ: {name}")
        else:
            output.write_text(content)


if __name__ == "__main__":
    main()
