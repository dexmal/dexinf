"""Opt-in observation of a small set of actual student execution boundaries.

Hooks retain tensors from the real forward calls. They do not reimplement a
layer, alter an attention backend, pad inputs, or inject replacement values.
"""

from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

from dexinf.artifacts import file_record, write_json
from tools.scripts.export_opendm_reference import export_tensor


@contextmanager
def capture_layer_boundaries(adapter):
    import torch
    from opendm.model.dm05 import dm05_arch
    from transformers.models.gemma3 import modeling_gemma3

    language = adapter.model.model.vlm.model.language_model
    expert = adapter.model.model.action_expert
    prefix = language.layers[0]
    suffix = expert.layers[0]
    selected = sorted({0, min(1, len(expert.layers) - 1), len(expert.layers) - 1})
    values = {}
    active = {"prefix": False, "suffix": False}
    projections = {"prefix": {}, "suffix": {}}

    def save(name, value):
        if name in values:
            raise ValueError(f"Boundary {name} executed more than once")
        if not isinstance(value, torch.Tensor) or not torch.isfinite(value).all():
            raise ValueError(f"Boundary {name} must contain finite actual tensors")
        values[name] = value.detach().cpu().contiguous().clone()

    with ExitStack() as stack:

        def output(module, name):
            handle = module.register_forward_hook(
                lambda _module, _inputs, result: save(name, result)
            )
            stack.callback(handle.remove)

        def input_(module, name):
            def observe(_module, args, kwargs):
                save(name, args[0] if args else kwargs["hidden_states"])

            handle = module.register_forward_pre_hook(observe, with_kwargs=True)
            stack.callback(handle.remove)

        input_(prefix, "prefix_layer_0_input")
        output(prefix.input_layernorm, "prefix_layer_0_prenorm")
        input_(prefix.pre_feedforward_layernorm, "prefix_layer_0_post_attention_residual")
        output(prefix.pre_feedforward_layernorm, "prefix_layer_0_mlp_input")
        output(prefix, "prefix_layer_0_hidden_output")
        for kind, layer in (("prefix", prefix), ("suffix", suffix)):
            for letter in ("q", "k", "v"):

                def projected(_module, _inputs, result, *, kind=kind, letter=letter, layer=layer):
                    projections[kind][letter] = result.detach()
                    if letter == "v":
                        if set(projections[kind]) != {"q", "k", "v"}:
                            raise ValueError("Unexpected Q/K/V execution order")
                        save(
                            f"{kind}_layer_0_qkv",
                            torch.cat([projections[kind][key] for key in "qkv"], dim=-1),
                        )
                        heads = result.shape[-1] // layer.self_attn.head_dim
                        save(
                            f"{kind}_layer_0_value",
                            result.reshape(
                                *result.shape[:-1], heads, layer.self_attn.head_dim
                            ).transpose(1, 2),
                        )

                handle = getattr(layer.self_attn, letter + "_proj").register_forward_hook(projected)
                stack.callback(handle.remove)
            input_(layer.self_attn.o_proj, f"{kind}_layer_0_attention")
            output(layer.self_attn.o_proj, f"{kind}_layer_0_attention_projection")
            output(layer.mlp, f"{kind}_layer_0_mlp_output")

        input_(suffix.self_attn.q_proj, "suffix_layer_0_prenorm")
        input_(suffix.mlp, "suffix_layer_0_mlp_input")
        input_(suffix.mlp.down_proj, "suffix_layer_0_mlp_hidden")

        original_attention = prefix.self_attn.forward

        def prefix_attention(*args, **kwargs):
            active["prefix"] = True
            try:
                return original_attention(*args, **kwargs)
            finally:
                active["prefix"] = False

        stack.enter_context(patch.object(prefix.self_attn, "forward", prefix_attention))
        for module, kind in ((modeling_gemma3, "prefix"), (dm05_arch, "suffix")):
            original_rope = module.apply_rotary_pos_emb

            def rotary(*args, _original=original_rope, _kind=kind, **kwargs):
                result = _original(*args, **kwargs)
                if active[_kind]:
                    save(f"{_kind}_layer_0_query", result[0])
                    save(f"{_kind}_layer_0_key", result[1])
                return result

            stack.enter_context(patch.object(module, "apply_rotary_pos_emb", rotary))

        original_layer = expert._compute_suffix_layer

        def suffix_layer(index, hidden, *args, **kwargs):
            active["suffix"] = index == 0
            if index == 0:
                save("suffix_layer_-1", hidden)
            try:
                result = original_layer(index, hidden, *args, **kwargs)
            finally:
                active["suffix"] = False
            if index in selected:
                save(f"suffix_layer_{index}", result)
            return result

        stack.enter_context(patch.object(expert, "_compute_suffix_layer", suffix_layer))
        original_adaptive = expert._adaptive_rmsnorm

        def adaptive(norm, hidden, condition, modulator):
            if norm is suffix.pre_feedforward_layernorm:
                save("suffix_layer_0_post_attention_residual", hidden)
            result = original_adaptive(norm, hidden, condition, modulator)
            if norm is expert.norm:
                save("suffix_final_hidden", result[0])
            return result

        stack.enter_context(patch.object(expert, "_adaptive_rmsnorm", adaptive))
        original_condition = adapter.prepare_condition

        def condition(*args, **kwargs):
            result = original_condition(*args, **kwargs)
            for index in selected:
                save(f"prefix_key_{index}", result["keys"][index])
                save(f"prefix_value_{index}", result["values"][index])
            return result

        stack.enter_context(patch.object(adapter, "prepare_condition", condition))

        def expert_input(_module, _args, kwargs):
            save("adarms_cond", kwargs["adarms_cond"])

        handle = expert.register_forward_pre_hook(expert_input, with_kwargs=True)
        stack.callback(handle.remove)
        yield values
    required = {
        "prefix_layer_0_input",
        "prefix_layer_0_hidden_output",
        "prefix_key_0",
        "suffix_layer_-1",
        "suffix_layer_0",
        "suffix_final_hidden",
    }
    if not required.issubset(values):
        raise ValueError(f"Student boundary capture incomplete: {sorted(required - values.keys())}")


def export_boundaries(directory, captured):
    """Store original dtype values with shapes and content hashes."""
    import torch

    directory.mkdir()
    records = {}
    for name, value in captured.items():
        suffix = ".bf16" if value.dtype == torch.bfloat16 else ".npy"
        filename = name + suffix
        records[name] = {"file": filename, **export_tensor(directory / filename, value)}
    record = {
        "schema_version": 1,
        "kind": "snapflow_observed_layer_boundaries",
        "scope": "Actual first prefix/suffix layer and selected KV/suffix boundaries; no replacement computation",
        "script": file_record(Path(__file__)),
        "tensors": records,
    }
    write_json(directory / "boundaries.json", record)
    return {
        "file": "boundaries/boundaries.json",
        **file_record(directory / "boundaries.json"),
    }
