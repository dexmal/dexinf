"""PI0.5 native stage inventory and supported CUDA target metadata."""

from __future__ import annotations

STAGES = (
    (
        "libpi05-action-projection.so",
        "action_projection.cu",
        "pi05_action_projection_create",
        "cublas",
    ),
    ("libpi05-adarms-explicit.so", "adarms.cu", "pi05_adarms_create", "cublas"),
    ("libpi05-conditioning-lt-final.so", "conditioning.cu", "pi05_conditioning_create", "cublasLt"),
    (
        "libpi05-expert-attention-output.so",
        "expert_attention_output.cu",
        "pi05_expert_attention_output_run_device",
        "cublas",
    ),
    (
        "libpi05-expert-attention.so",
        "expert_attention.cu",
        "pi05_expert_attention_run_device",
        "cublas",
    ),
    ("libpi05-expert-mlp.so", "expert_mlp.cu", "pi05_expert_mlp_run_device", "cublas"),
    ("libpi05-expert-qkv.so", "expert_qkv.cu", "pi05_expert_qkv_run_device", "cublas"),
    ("libpi05-expert-rope-generated.so", "expert_rope.cu", "pi05_expert_rope_run_device", "none"),
    (
        "libpi05-prefix-attention-output.so",
        "prefix_attention_output.cu",
        "pi05_prefix_attention_output_run_device",
        "cublas",
    ),
    (
        "libpi05-prefix-attention.so",
        "prefix_attention.cu",
        "pi05_prefix_attention_run_device",
        "cublas",
    ),
    ("libpi05-prefix-layout.so", "prefix_layout.cc", "pi05_libero_prefix_layout_generate", "none"),
    ("libpi05-prefix-mlp.so", "prefix_mlp.cu", "pi05_prefix_mlp_run_device", "cublasLt"),
    ("libpi05-prefix-norm.so", "prefix_norm.cu", "pi05_prefix_norm_run_device", "none"),
    ("libpi05-prefix-qkv.so", "prefix_qkv.cu", "pi05_prefix_qkv_run_device", "cublas"),
    ("libpi05-prefix-rope.so", "prefix_rope.cu", "pi05_prefix_rope_run_device", "none"),
    ("libpi05-text-embedding.so", "text_embedding.cu", "pi05_text_embedding_create", "none"),
)
EXTRA_REQUIRED_SYMBOLS = {
    "libpi05-action-projection.so": ("pi05_action_projection_run_device",),
    "libpi05-conditioning-lt-final.so": (
        "pi05_conditioning_time_embedding",
        "pi05_conditioning_run_device",
    ),
    "libpi05-expert-attention.so": ("pi05_expert_attention_prefix_tokens",),
    "libpi05-prefix-attention-output.so": ("pi05_prefix_attention_output_prefix_tokens",),
    "libpi05-prefix-attention.so": ("pi05_prefix_attention_prefix_tokens",),
    "libpi05-prefix-layout.so": ("pi05_libero_prefix_layout_prefix_tokens",),
    "libpi05-prefix-mlp.so": ("pi05_prefix_mlp_prefix_tokens",),
    "libpi05-prefix-norm.so": ("pi05_prefix_norm_prefix_tokens",),
    "libpi05-prefix-qkv.so": ("pi05_prefix_qkv_prefix_tokens",),
    "libpi05-prefix-rope.so": ("pi05_prefix_rope_prefix_tokens",),
}
GEOMETRY_SOURCES = {
    "expert_attention.cu",
    "prefix_attention_output.cu",
    "prefix_attention.cu",
    "prefix_layout.cc",
    "prefix_mlp.cu",
    "prefix_norm.cu",
    "prefix_qkv.cu",
    "prefix_rope.cu",
}
from dexinf.targets import target_identity

# Legacy stage-manifest views retain their wire spelling and product choices.
CUDA_TARGETS = {
    arch: target_identity(product).stage_contract()
    for arch, product in (
        ("sm_89", "nvidia/rtx4090d"),
        ("sm_90", "nvidia/h100"),
        ("sm_110", "nvidia/thor"),
    )
}
HOPPER_PRODUCTS = {
    product: target_identity("nvidia/" + product).stage_contract() for product in ("h100", "h200")
}


def validate_cuda_target(value: str) -> str:
    if value not in CUDA_TARGETS:
        raise ValueError(f"Unsupported PI0.5 CUDA target: {value}")
    return value


def cuda_target_contract(target: str, gpu_product: str | None = None) -> dict:
    target = validate_cuda_target(target)
    if target != "sm_90":
        if gpu_product is not None:
            raise ValueError("GPU product selection is supported only for PI0.5 SM90")
        return CUDA_TARGETS[target]
    product = gpu_product or "h100"
    if product not in HOPPER_PRODUCTS:
        raise ValueError(f"Unsupported PI0.5 Hopper GPU product: {product}")
    return HOPPER_PRODUCTS[product]


def validate_target_contract(target: str, contract: object) -> dict:
    target = validate_cuda_target(target)
    # Historical SM89 stage manifests predate the explicit product contract.
    if target == "sm_89" and contract is None:
        return CUDA_TARGETS[target]
    allowed = [CUDA_TARGETS[target]] if target != "sm_90" else list(HOPPER_PRODUCTS.values())
    if contract not in allowed:
        raise ValueError("PI0.5 CUDA target product contract differs")
    return contract


def cuda_product_token(contract: dict) -> str:
    """Return the CUDA runtime-name fragment bound to a product contract."""
    return target_identity(contract["name"]).runtime_name_fragment


def native_scope(target: str) -> str:
    return f"pi05-native-{validate_cuda_target(target).replace('_', '')}-build-provenance"


NATIVE_FILES = tuple(stage[0] for stage in STAGES)
