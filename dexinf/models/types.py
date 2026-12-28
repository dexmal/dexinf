"""Lightweight resolved source contract; no training or runtime imports."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ResolvedModel:
    path: Path
    definition: dict
    identity: dict
    effective_config: dict
    variant: str = "base"

    @property
    def model_id(self) -> str:
        return self.definition["model_id"]
