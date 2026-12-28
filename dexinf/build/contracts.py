"""Lightweight build requests, execution context and receipts."""

from __future__ import annotations
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from dexinf.targets import cuda_device


class BuildError(RuntimeError):
    """A real build command failed; inspect its retained log."""


@dataclass(frozen=True)
class BuildContext:
    python_executable: str | None = None
    device: str | None = None
    dry_run: bool = False

    def __post_init__(self):
        cuda_device(self.device)


@dataclass(frozen=True)
class BuildRequest:
    source: object
    family: str
    operation: str
    recipe: str
    target: dict
    out: str | Path
    options: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.operation not in {"build", "optimize"}:
            raise ValueError(
                "BuildRequest supports build/optimize; use the declared entry point for other operations"
            )


@dataclass
class BuildResult:
    status: str
    output_dir: str
    plan: str
    target: dict
    source_identity: dict
    components: dict = field(default_factory=dict)
    pending: list[str] = field(default_factory=list)
    requirements: list[str] = field(default_factory=list)
    commands: list[dict] = field(default_factory=list)
    opendm_revision: str | None = None
    created_at: str = field(
        default_factory=lambda: datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(
            timespec="seconds"
        )
    )
    family: str | None = None
    recipe_id: str | None = None
    artifact_kind: str | None = None
    runtime_kind: str | None = None
    provenance: dict = field(default_factory=dict)

    def to_dict(self):
        result = asdict(self)
        if self.opendm_revision is None:
            result.pop("opendm_revision")
        return result
