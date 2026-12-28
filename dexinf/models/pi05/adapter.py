"""PI0.5 capabilities distinguish Python candidates and deployable execution bundles."""

from dexinf.models.registry import Capability, ModelAdapter, Recipe

OPTION_DEFAULTS = {
    "openpi_source": None,
    "pi05_auto_build": False,
    "pi05_runtime": None,
    "pi05_sampling_mode": "legacy_euler_t10",
    "pi05_sampling_steps": None,
    "pi05_student_checkpoint": None,
    "pi05_prefix_tokens": 968,
    "pi05_vision_trt_plan": None,
    "pi05_prefix_trt_plan": None,
    "pi05_sentencepiece_source": None,
    "pi05_libjpeg_source": None,
    "pi05_cargo": "cargo",
    "pi05_cargo_offline": False,
    "pi05_build_device": "cuda:0",
    "pi05_scratch_dir": None,
    "pi05_builder_image": None,
    "pi05_lerobot_source": None,
    "pi05_nvcc": "nvcc",
    "pi05_cxx": "g++",
    "pi05_flashrt_root": None,
    "pi05_calibration_images": None,
}
ADAPTER = ModelAdapter(
    family="pi05",
    definitions_package="dexinf.models.pi05",
    exclusive_markers=("dexinfer-source-manifest.json",),
    raw_markers=("dexinfer-source-manifest.json",),
    source_formats=("pinned-orbax", "model_package"),
    handlers={
        "build_selection": "dexinf.models.pi05.adapter:build_selection",
        "register_build_arguments": "dexinf.models.pi05.adapter:register_build_arguments",
        "resolve": "dexinf.models.pi05.source:resolve_source",
        "write_package": "dexinf.models.pi05.source:write_package",
        "build": "dexinf.models.pi05.build:build_request",
        "validate_bundle": "dexinf.models.pi05.manifest:validate_bundle",
    },
    recipes=(
        Recipe(
            "pi05/bf16_mixed",
            "bf16_mixed",
            "PI0.5 native pipeline; explicit TRT assets retain their own precision identity",
        ),
        Recipe("pi05/thor_fp8", "thor_fp8", "PI0.5 mixed-precision Thor Rust execution bundle"),
    ),
    capabilities=(
        Capability(
            "optimize",
            "pi05/bf16_mixed",
            ("nvidia/rtx4090d",),
            ("pi05-libero",),
            artifact_kind="execution_bundle",
            runtime_kind="native",
            sampling_modes=("legacy_euler_t10", "raw_euler_n1", "raw_euler_steps", "snapflow1"),
        ),
        Capability(
            "optimize",
            "pi05/bf16_mixed",
            ("nvidia/thor",),
            ("pi05-libero",),
            artifact_kind="execution_bundle",
            runtime_kind="native",
            sampling_modes=("legacy_euler_t10", "raw_euler_n1", "raw_euler_steps"),
        ),
        Capability(
            "optimize",
            "pi05/thor_fp8",
            ("nvidia/thor",),
            ("pi05-libero",),
            artifact_kind="execution_bundle",
            runtime_kind="native",
            sampling_modes=("legacy_euler_t10", "raw_euler_n1", "raw_euler_steps"),
        ),
        Capability(
            "inspect-bundle",
            "pi05/bf16_mixed",
            ("nvidia/rtx4090d", "nvidia/h100", "nvidia/h200", "nvidia/thor"),
            ("pi05-libero",),
            artifact_kind="execution_bundle",
            runtime_kind="native",
        ),
        Capability(
            "build-native-stages",
            "pi05/bf16_mixed",
            ("nvidia/rtx4090d", "nvidia/h100", "nvidia/h200", "nvidia/thor"),
            ("pi05-libero",),
            artifact_kind="pi05-native-stages",
            runtime_kind=None,
        ),
    ),
    option_defaults=OPTION_DEFAULTS,
    build_options=tuple(OPTION_DEFAULTS) + ("runtime_source",),
    accepts_build_device=True,
    device_option="pi05_build_device",
)


def register_build_arguments(command):
    command.add_argument("--openpi-source", help="PI0.5: pinned upstream source checkout")
    command.add_argument(
        "--pi05-auto-build",
        action="store_true",
        default=None,
        help="PI0.5: build conversion, vision and native stages from raw Orbax",
    )
    command.add_argument(
        "--pi05-runtime",
        choices=("rust", "python"),
        default=None,
        help="PI0.5: require the target's Rust or Python candidate runtime",
    )
    command.add_argument(
        "--pi05-sampling-mode",
        choices=("legacy_euler_t10", "raw_euler_n1", "raw_euler_steps", "snapflow1"),
        default=None,
        help="Rust PI0.5 sampler; legacy mode preserves the original 10-step path",
    )
    command.add_argument(
        "--pi05-sampling-steps", type=int, help="Rust PI0.5 raw_euler_steps count (1 through 10)"
    )
    command.add_argument(
        "--pi05-student-checkpoint",
        help="PI0.5 snapflow1: frozen exported student checkpoint directory",
    )
    command.add_argument(
        "--pi05-prefix-tokens",
        type=int,
        choices=(968, 712, 544),
        default=None,
        help="Rust PI0.5 prefix geometry; 544 explicitly limits valid text to 32 tokens",
    )
    command.add_argument(
        "--pi05-vision-trt-plan", help="Rust PI0.5: verified prebuilt vision TRT asset plan"
    )
    command.add_argument(
        "--pi05-prefix-trt-plan", help="Rust PI0.5: verified calibrated prefix MLP TRT asset plan"
    )
    command.add_argument(
        "--pi05-sentencepiece-source", help="Rust PI0.5: clean pinned SentencePiece source"
    )
    command.add_argument(
        "--pi05-libjpeg-source", help="Rust PI0.5: clean pinned libjpeg-turbo source"
    )
    command.add_argument("--pi05-cargo", default=None, help="Rust PI0.5: Cargo executable")
    command.add_argument(
        "--pi05-cargo-offline",
        action="store_true",
        default=None,
        help="Rust PI0.5: require cached Cargo dependencies",
    )
    command.add_argument(
        "--pi05-build-device", default=None, help="PI0.5 automatic vision export GPU"
    )
    command.add_argument(
        "--pi05-scratch-dir",
        help="PI0.5 automatic conversion scratch; may use a different filesystem from --out",
    )
    command.add_argument(
        "--pi05-builder-image", help="PI0.5 automatic native build in a pinned CUDA Docker image ID"
    )
    command.add_argument(
        "--pi05-lerobot-source", help="PI0.5 automatic build: pinned LeRobot source checkout"
    )
    command.add_argument("--pi05-nvcc", default=None)
    command.add_argument("--pi05-cxx", default=None)
    command.add_argument("--pi05-flashrt-root", help="PI0.5 Thor: FlashRT FA2/CUTLASS source")
    command.add_argument(
        "--pi05-calibration-images", help="PI0.5 Thor: normalized NCHW camera-pair NPZ"
    )


def build_selection(request):
    source = request.source
    mode = request.options.get("pi05_sampling_mode") or "legacy_euler_t10"
    return {
        "model_id": getattr(source, "model_id", source.definition.get("model_id")),
        "variant": "snapflow1" if mode == "snapflow1" else "base",
        "sampling_mode": mode,
    }
