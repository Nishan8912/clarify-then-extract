from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Measurement:
    experiment: str
    polymer_type: str
    particle_size: float
    unit: str


@dataclass(frozen=True)
class Paper:
    paper_id: str
    title: str
    text: str
    measurements: tuple[Measurement, ...]


@dataclass(frozen=True)
class Task:
    task_id: str
    request: str
    paper_ids: tuple[str, ...]
    hidden_experiment: str
    hidden_unit: str
    hidden_granularity: str = "one row per paper"

    @property
    def hidden_answers(self) -> dict[str, str]:
        return {
            "experiment": self.hidden_experiment,
            "unit": self.hidden_unit,
            "granularity": self.hidden_granularity,
        }


@dataclass
class AgentResult:
    task_id: str
    questions: list[str] = field(default_factory=list)
    user_answers: list[str] = field(default_factory=list)
    extraction: list[dict[str, Any]] = field(default_factory=list)
    clarified: bool = False
    backend: str = "offline"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

