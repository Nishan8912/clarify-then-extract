from __future__ import annotations

from math import sqrt
import re
from typing import Any, Iterable


REQUIREMENT_KEYWORDS = {
    "experiment": ("experiment", "condition", "recovery", "digestion", "aging", "aged"),
    "output_unit": ("unit", "nm", "µm", "um", "mm", "nanomet", "micromet", "millimet"),
    "polymer_filter": ("polymer", "pe", "pp", "ps", "pet", "pvc", "pa"),
    "sampling_site_filter": ("site", "river", "lake", "coastal", "wastewater", "soil"),
    "missing_value_policy": ("missing", "null", "omit", "exclude", "drop", "reported", "value"),
}


def normalize_unit(value: Any) -> str:
    return str(value or "").strip().lower().replace("um", "µm")


def size_within_tolerance(expected: Any, actual: Any, relative_tolerance: float = 0.01) -> bool:
    if expected is None or actual is None:
        return expected is None and actual is None
    try:
        expected_float = float(expected)
        actual_float = float(actual)
    except (TypeError, ValueError):
        return False
    if expected_float == 0:
        return abs(actual_float) <= 1e-9
    return abs(actual_float - expected_float) / abs(expected_float) <= relative_tolerance


def row_correct(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    return (
        expected.get("paper_id") == actual.get("paper_id")
        and str(expected.get("polymer_type", "")).casefold() == str(actual.get("polymer_type", "")).casefold()
        and normalize_unit(expected.get("unit")) == normalize_unit(actual.get("unit"))
        and size_within_tolerance(expected.get("particle_size"), actual.get("particle_size"))
    )


def row_scores(predicted: list[dict[str, Any]], gold: list[dict[str, Any]]) -> dict[str, float | int]:
    gold_by_id = {row.get("paper_id"): row for row in gold}
    used_ids: set[Any] = set()
    correct = 0
    for row in predicted:
        paper_id = row.get("paper_id")
        if paper_id in gold_by_id and paper_id not in used_ids and row_correct(gold_by_id[paper_id], row):
            correct += 1
            used_ids.add(paper_id)
    precision = correct / len(predicted) if predicted else (1.0 if not gold else 0.0)
    recall = correct / len(gold) if gold else (1.0 if not predicted else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "correct_rows": correct,
        "predicted_rows": len(predicted),
        "gold_rows": len(gold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def exact_task_correct(predicted: list[dict[str, Any]], gold: list[dict[str, Any]]) -> bool:
    if len(predicted) != len(gold):
        return False
    if len({row.get("paper_id") for row in predicted}) != len(predicted):
        return False
    gold_by_id = {row.get("paper_id"): row for row in gold}
    return all(row.get("paper_id") in gold_by_id and row_correct(gold_by_id[row["paper_id"]], row) for row in predicted)


def requirement_coverage(questions: Iterable[str], requirement_keys: Iterable[str]) -> dict[str, bool]:
    question_text = " ".join(questions).lower()
    def matches(keyword: str) -> bool:
        if len(keyword) <= 3:
            return bool(re.search(rf"\b{re.escape(keyword)}\b", question_text))
        return keyword in question_text

    return {
        key: any(matches(keyword) for keyword in REQUIREMENT_KEYWORDS.get(key, ()))
        for key in requirement_keys
    }


def score_task(task: Any, predicted: list[dict[str, Any]], gold: list[dict[str, Any]], questions: list[str]) -> dict[str, Any]:
    rows = row_scores(predicted, gold)
    coverage = requirement_coverage(questions, task.hidden.keys())
    return {
        "exact_correct": exact_task_correct(predicted, gold),
        **rows,
        "question_count": len(questions),
        "unnecessary_question": not task.gap and bool(questions),
        "coverage": coverage,
        "coverage_rate": sum(coverage.values()) / len(coverage) if coverage else 1.0,
    }


def aggregate_scores(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("cannot aggregate an empty record list")
    exact = sum(bool(record["scores"]["exact_correct"]) for record in records)
    correct = sum(record["scores"]["correct_rows"] for record in records)
    predicted = sum(record["scores"]["predicted_rows"] for record in records)
    gold = sum(record["scores"]["gold_rows"] for record in records)
    precision = correct / predicted if predicted else (1.0 if gold == 0 else 0.0)
    recall = correct / gold if gold else (1.0 if predicted == 0 else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n_tasks": len(records),
        "exact_accuracy": exact / len(records),
        "exact_correct": exact,
        "row_precision": precision,
        "row_recall": recall,
        "row_f1": f1,
        "mean_questions": sum(record["scores"]["question_count"] for record in records) / len(records),
        "unnecessary_question_rate": sum(record["scores"]["unnecessary_question"] for record in records)
        / sum(not record["gap"] for record in records),
        "requirement_coverage": sum(record["scores"]["coverage_rate"] for record in records) / len(records),
    }


def mean_std(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, sqrt(variance)

