from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Measurement:
    experiment: str
    particle_size: float | None
    unit: str | None


@dataclass(frozen=True)
class Paper:
    paper_id: str
    title: str
    text: str
    polymer_type: str
    sampling_site: str
    measurements: tuple[Measurement, ...]


@dataclass(frozen=True)
class Task:
    task_id: str
    paper_ids: tuple[str, ...]
    request: str
    hidden: dict[str, Any]
    gap: bool

    @property
    def hidden_answers(self) -> dict[str, Any]:
        return self.hidden


@dataclass
class AgentResult:
    task_id: str
    condition: str
    seed: int
    questions: list[str] = field(default_factory=list)
    user_answers: list[str] = field(default_factory=list)
    question_classifications: list[dict[str, str]] = field(default_factory=list)
    inferred_spec: dict[str, Any] = field(default_factory=dict)
    raw_extraction: list[dict[str, Any]] = field(default_factory=list)
    extraction: list[dict[str, Any]] = field(default_factory=list)
    backend: str = "offline"
    pipeline: str = "spec"
    temperature: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

