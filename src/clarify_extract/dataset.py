from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .models import Measurement, Paper, Task


DATA_DIR = Path(__file__).resolve().parents[2] / "data"
UNIT_FACTORS_TO_NM = {"nm": 1.0, "µm": 1_000.0, "um": 1_000.0, "mm": 1_000_000.0}


def _read_json(filename: str) -> list[dict[str, Any]]:
    with (DATA_DIR / filename).open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, list):
        raise ValueError(f"{filename} must contain a JSON list")
    return value


def load_papers() -> list[Paper]:
    papers: list[Paper] = []
    for raw in _read_json("papers.json"):
        measurements = tuple(
            Measurement(
                experiment=str(item["experiment"]),
                particle_size=item.get("particle_size"),
                unit=item.get("unit"),
            )
            for item in raw["measurements"]
        )
        papers.append(
            Paper(
                paper_id=str(raw["paper_id"]),
                title=str(raw["title"]),
                text=str(raw["text"]),
                polymer_type=str(raw["polymer_type"]),
                sampling_site=str(raw["sampling_site"]),
                measurements=measurements,
            )
        )
    validate_papers(papers)
    return papers


def load_tasks() -> list[Task]:
    tasks = [
        Task(
            task_id=str(raw["task_id"]),
            paper_ids=tuple(str(item) for item in raw["paper_ids"]),
            request=str(raw["request"]),
            hidden=dict(raw["hidden"]),
            gap=bool(raw["gap"]),
        )
        for raw in _read_json("tasks.json")
    ]
    validate_tasks(tasks, load_papers())
    return tasks


def validate_papers(papers: list[Paper]) -> None:
    if not 12 <= len(papers) <= 15:
        raise ValueError(f"expected 12–15 papers, got {len(papers)}")
    ids = [paper.paper_id for paper in papers]
    if len(ids) != len(set(ids)):
        raise ValueError("paper IDs must be unique")
    for paper in papers:
        sentences = [sentence for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", paper.text) if sentence.strip()]
        if not 3 <= len(sentences) <= 5:
            raise ValueError(f"{paper.paper_id} text must contain 3–5 sentences")
        if not paper.measurements:
            raise ValueError(f"{paper.paper_id} has no measurements")
        for measurement in paper.measurements:
            if measurement.particle_size is not None and measurement.unit not in UNIT_FACTORS_TO_NM:
                raise ValueError(f"unsupported unit in {paper.paper_id}: {measurement.unit}")


def validate_tasks(tasks: list[Task], papers: list[Paper]) -> None:
    if len(tasks) != 20:
        raise ValueError(f"expected exactly 20 tasks, got {len(tasks)}")
    paper_ids = {paper.paper_id for paper in papers}
    if sum(not task.gap for task in tasks) != 4:
        raise ValueError("expected exactly four fully specified gap=false tasks")
    required_keys = {"experiment", "output_unit", "polymer_filter", "sampling_site_filter", "missing_value_policy"}
    for task in tasks:
        if not 3 <= len(task.paper_ids) <= 5:
            raise ValueError(f"{task.task_id} must contain 3–5 papers")
        if not set(task.paper_ids).issubset(paper_ids):
            raise ValueError(f"{task.task_id} references an unknown paper")
        if set(task.hidden) != required_keys:
            raise ValueError(f"{task.task_id} has incorrect hidden requirement keys")
        if task.hidden["output_unit"] not in UNIT_FACTORS_TO_NM:
            raise ValueError(f"{task.task_id} has an unsupported output unit")
        if task.hidden["missing_value_policy"] not in {"omit row", "include row with null"}:
            raise ValueError(f"{task.task_id} has an unsupported missing-value policy")


def paper_by_id(papers: list[Paper]) -> dict[str, Paper]:
    return {paper.paper_id: paper for paper in papers}


def convert_size(value: float | None, source_unit: str | None, target_unit: str) -> float | None:
    from .metrics import normalize_unit

    if value is None or source_unit is None:
        return None
    source_unit, target_unit = normalize_unit(source_unit), normalize_unit(target_unit)
    if source_unit not in UNIT_FACTORS_TO_NM or target_unit not in UNIT_FACTORS_TO_NM:
        raise ValueError(f"cannot convert {source_unit} to {target_unit}")
    return value * UNIT_FACTORS_TO_NM[source_unit] / UNIT_FACTORS_TO_NM[target_unit]


def apply_spec(raw_rows: list[dict[str, Any]], spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Apply inferred requirements to raw paper measurements without a model call."""
    from .metrics import normalize_polymer, normalize_unit

    experiment = str(spec.get("experiment") or "").strip().casefold()
    unit = normalize_unit(spec.get("output_unit"))
    polymer_filter = normalize_polymer(spec.get("polymer_filter"))
    site_filter = str(spec.get("sampling_site_filter") or "").strip().casefold()
    policy = str(spec.get("missing_value_policy") or "").strip().casefold()
    if unit not in UNIT_FACTORS_TO_NM:
        return []
    output = []
    for row in raw_rows:
        if not isinstance(row, dict) or str(row.get("experiment") or "").strip().casefold() != experiment:
            continue
        if polymer_filter and normalize_polymer(row.get("polymer_type")) != polymer_filter:
            continue
        if site_filter and str(row.get("sampling_site") or "").strip().casefold() != site_filter:
            continue
        try:
            value = convert_size(row.get("particle_size"), row.get("unit"), unit)
        except (ValueError, TypeError):
            continue
        if value is None and policy != "include row with null":
            continue
        output.append({"paper_id": row.get("paper_id"), "polymer_type": normalize_polymer(row.get("polymer_type")),
                       "particle_size": value, "unit": unit, "experiment": row.get("experiment"),
                       "sampling_site": row.get("sampling_site")})
    return output


def gold_rows(task: Task, papers: list[Paper]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for paper_id in task.paper_ids:
        paper = paper_by_id(papers)[paper_id]
        if task.hidden["polymer_filter"] and paper.polymer_type != task.hidden["polymer_filter"]:
            continue
        if task.hidden["sampling_site_filter"] and paper.sampling_site != task.hidden["sampling_site_filter"]:
            continue
        measurement = next(
            (item for item in paper.measurements if item.experiment == task.hidden["experiment"]),
            None,
        )
        if measurement is None:
            value = None
        else:
            value = convert_size(measurement.particle_size, measurement.unit, task.hidden["output_unit"])
        if value is None and task.hidden["missing_value_policy"] == "omit row":
            continue
        rows.append(
            {
                "paper_id": paper.paper_id,
                "polymer_type": paper.polymer_type,
                "particle_size": value,
                "unit": task.hidden["output_unit"],
                "experiment": task.hidden["experiment"],
                "sampling_site": paper.sampling_site,
            }
        )
    return rows


def task_by_id(task_id: str) -> Task:
    for task in load_tasks():
        if task.task_id == task_id:
            return task
    raise KeyError(f"Unknown task: {task_id}")

