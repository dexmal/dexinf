"""Build a native DM1 PiperX bundle for the selected tensor-parallel group."""

from dexinf.artifacts import ArtifactError
from dexinf.models.registry import Capability, ModelAdapter, Recipe

from .checkpoint import CHECKPOINTS
from .source import FAMILY, FLASH_MODEL_TYPE, MODEL_TYPE, VARIANT

DEFAULT_TARGET = "nvidia/rtx4090"
TARGETS = (DEFAULT_TARGET, "nvidia/pro6000", "nvidia/h100")
PLAN = "dm1/w8a16_graph"
ADAPTER = ModelAdapter(
    family=FAMILY,
    default_target=DEFAULT_TARGET,
    raw_model_types=(MODEL_TYPE, FLASH_MODEL_TYPE),
    source_formats=("local-safetensors", "model_package"),
    handlers={
        "definitions": "dexinf.models.dm1.source:definitions",
        "resolve": "dexinf.models.dm1.source:resolve",
        "write_package": "dexinf.models.dm1.source:write_package",
        "register_build_arguments": "dexinf.models.dm1.adapter:register_build_arguments",
        "build_selection": "dexinf.models.dm1.adapter:build_selection",
        "build": "dexinf.models.dm1.bundle:build",
        "validate_bundle": "dexinf.models.dm1.bundle:validate_bundle",
        "validate_parity": "dexinf.models.dm1.parity:validate_parity",
    },
    recipes=(Recipe(PLAN, "w8a16_graph", "DM1 W8A16, CUDA Graph and optional speculative CoT"),),
    capabilities=tuple(
        Capability(
            op,
            PLAN,
            TARGETS,
            model_ids=tuple(CHECKPOINTS),
            variants=(VARIANT,),
            artifact_kind="execution_bundle",
            runtime_kind="native",
        )
        for op in ("build", "optimize", "inspect-bundle")
    ),
    build_options=("dm1_tp", "dm1_mode", "dm1_runtime", "dm1_library", "runtime_source"),
)


def register_build_arguments(command):
    command.add_argument(
        "--dm1-tp", type=int, choices=(1, 2, 4, 8), help="DM1 tensor parallel degree (default: 1)"
    )
    command.add_argument(
        "--dm1-mode", choices=("cot", "nocot"), help="DM1 generation mode (default: cot)"
    )
    command.add_argument("--dm1-runtime", help="Native dexinf executable built with --features dm1")
    command.add_argument("--dm1-library", help="Native libdexinf_dm1.so shared library")


def build_selection(request):
    return {"model_id": request.source.model_id, "variant": request.source.variant}


def topology(target, tp, mode):
    if target not in TARGETS or type(tp) is not int or tp not in (1, 2, 4, 8):
        raise ArtifactError("DM1 requires a supported target and TP degree 1, 2, 4 or 8")
    if mode not in ("cot", "nocot"):
        raise ArtifactError("Expected DM1 mode cot or nocot")
    width = {
        ("nvidia/h100", 1): 4,
        ("nvidia/h100", 2): 6,
        ("nvidia/pro6000", 2): 6,
        ("nvidia/pro6000", 8): 6,
    }.get((target, tp), 8)
    return {
        "infer_preset": f"piperx_{mode}_tp{tp}",
        "tp_size": tp,
        "num_replicas": 1,
        "speculative_cot": mode == "cot",
        "speculative_cot_k": width if mode == "cot" else 0,
    }
