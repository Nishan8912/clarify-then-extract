from __future__ import annotations

from math import sqrt
import re
from typing import Any, Iterable

SPEC_KEYS = ("experiment", "output_unit", "polymer_filter", "sampling_site_filter", "missing_value_policy")
POLYMER_NAMES = {"polyethylene": "PE", "polypropylene": "PP", "polystyrene": "PS",
                 "polyethylene terephthalate": "PET", "polyester": "PET",
                 "polyvinyl chloride": "PVC", "polyamide": "PA", "nylon": "PA"}
UNIT_NAMES = {"micrometer": "µm", "micrometers": "µm", "micrometre": "µm", "micrometres": "µm",
              "um": "µm", "μm": "µm", "µm": "µm", "nanometer": "nm", "nanometers": "nm",
              "nanometre": "nm", "nanometres": "nm", "millimeter": "mm", "millimeters": "mm",
              "millimetre": "mm", "millimetres": "mm", "nm": "nm", "mm": "mm"}
FACTORS = {"nm": 1.0, "µm": 1000.0, "mm": 1000000.0}

# An independent, conservative audit of whether a question mentions a request
# for a requirement. This is a diagnostic, not a human judgment of intent.
QUESTION_PATTERNS = {
    "experiment": (r"\b(?:which|what)\b.{0,40}\b(?:experiment|condition)\b.{0,50}\b(?:should i|should we|do you want|would you|to use|use for)\b",
                   r"\b(?:should i|should we|do you want|would you|please choose|prefer)\b.{0,50}\b(?:experiment|condition|aging|recovery)\b"),
    "output_unit": (r"\bwhich\s+(?:output\s+)?units?\s*\?",
                    r"\b(?:which|what)\s+(?:output\s+)?units?\b.{0,50}\b(?:should i|should we|do you|would you|to use|to report)\b",
                    r"\b(?:should i|should we|do you want|would you|please choose|prefer)\b.{0,60}\b(?:units?|nm|um|µm|μm|mm|nanomet\w*|micromet\w*|millimet\w*)\b",
                    r"\b(?:report|convert|express)\b.{0,35}\b(?:sizes? )?in\b.{0,10}\b(?:nm|um|µm|μm|mm|nanomet\w*|micromet\w*|millimet\w*)\b"),
    "polymer_filter": (r"\b(?:which|what)\b.{0,40}\bpolymers?\b.{0,50}\b(?:include|exclude|restrict|filter|only|all|choose|select|use)\b",
                       r"\b(?:include|exclude|restrict|filter|only|all)\b.{0,50}\bpolymers?\b"),
    "sampling_site_filter": (r"\b(?:which|what)\b.{0,40}\b(?:sampling )?sites?\b.{0,50}\b(?:include|exclude|restrict|filter|only|all|choose|select|use)\b",
                             r"\b(?:include|exclude|restrict|filter|only|all)\b.{0,50}\b(?:sampling )?sites?\b"),
    "missing_value_policy": (r"\b(?:should i|should we|do you want|would you|how should|how to|policy)\b.{0,100}\b(?:missing|null|unreported|unavailable)\b",
                             r"\b(?:missing|null|unreported|unavailable)\b.{0,70}\b(?:should i|should we|do you want|would you|omit|include|keep|handle|policy|exclude|drop)\b"),
}


def question_mentions_requirement(question: str, key: str) -> bool:
    if key not in QUESTION_PATTERNS:
        return False
    text = question.casefold()
    return any(re.search(pattern, text) for pattern in QUESTION_PATTERNS[key])


def leak_count(classifications: list[dict[str, str]]) -> int:
    return sum((key := item.get("model_requirement_key", item["requirement_key"])) != "none"
               and not question_mentions_requirement(item["question"], key)
               for item in classifications)


def normalize_polymer(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().casefold()
    if "polyethylene terephthalate" in text or "polyester" in text:
        return "PET"
    if "polyvinyl chloride" in text:
        return "PVC"
    return POLYMER_NAMES.get(text, text.upper())


def normalize_unit(value: Any) -> str:
    return UNIT_NAMES.get(str(value or "").strip().casefold(), str(value or "").strip().casefold())


def size_within_tolerance(expected: Any, actual: Any, relative_tolerance: float = 0.01) -> bool:
    if expected is None or actual is None:
        return expected is None and actual is None
    try:
        expected, actual = float(expected), float(actual)
    except (TypeError, ValueError):
        return False
    return abs(actual - expected) <= relative_tolerance * abs(expected) if expected else abs(actual) <= 1e-9


def value_row_correct(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    if expected.get("paper_id") != actual.get("paper_id") or normalize_polymer(expected.get("polymer_type")) != normalize_polymer(actual.get("polymer_type")):
        return False
    x, y = expected.get("particle_size"), actual.get("particle_size")
    if x is None or y is None:
        return x is None and y is None
    ex_unit, ac_unit = normalize_unit(expected.get("unit")), normalize_unit(actual.get("unit"))
    if ex_unit not in FACTORS or ac_unit not in FACTORS:
        return False
    try:
        return size_within_tolerance(float(x) * FACTORS[ex_unit], float(y) * FACTORS[ac_unit])
    except (TypeError, ValueError):
        return False


def row_correct(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    return (value_row_correct(expected, actual)
            and normalize_unit(expected.get("unit")) == normalize_unit(actual.get("unit"))
            and str(expected.get("experiment") or "").strip().casefold() == str(actual.get("experiment") or "").strip().casefold())


def row_scores(predicted: list[dict[str, Any]], gold: list[dict[str, Any]], compliance: bool = True) -> dict[str, float | int]:
    match = row_correct if compliance else value_row_correct
    # Maximum bipartite matching avoids counting duplicate predictions twice.
    edges = [[j for j, expected in enumerate(gold) if match(expected, row)] for row in predicted]
    matched: dict[int, int] = {}
    def assign(i: int, seen: set[int]) -> bool:
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in matched or assign(matched[j], seen):
                matched[j] = i
                return True
        return False
    correct = sum(assign(i, set()) for i in range(len(predicted)))
    precision = correct / len(predicted) if predicted else (1.0 if not gold else 0.0)
    recall = correct / len(gold) if gold else (1.0 if not predicted else 0.0)
    return {"correct_rows": correct, "predicted_rows": len(predicted), "gold_rows": len(gold),
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def exact_task_correct(predicted: list[dict[str, Any]], gold: list[dict[str, Any]]) -> bool:
    return len(predicted) == len(gold) and row_scores(predicted, gold)["correct_rows"] == len(gold)


def spec_scores(inferred: dict[str, Any], hidden: dict[str, Any]) -> dict[str, Any]:
    fields = {}
    for key in SPEC_KEYS:
        x, y = inferred.get(key), hidden.get(key)
        if key == "output_unit":
            fields[key] = normalize_unit(x) == normalize_unit(y)
        elif key == "polymer_filter":
            fields[key] = normalize_polymer(x) == normalize_polymer(y)
        else:
            fields[key] = (str(x or "").strip().casefold() == str(y or "").strip().casefold())
    return {"fields": fields, "overall": all(fields.values()), "field_mean": sum(fields.values()) / len(fields)}


def requirement_coverage(questions: Iterable[str], requirement_keys: Iterable[str], classifications: list[dict[str, str]] | None = None) -> dict[str, bool]:
    if classifications is not None:
        keys = {item["requirement_key"] for item in classifications}
        return {key: key in keys for key in requirement_keys}
    import re
    patterns = {"experiment": r"experiment|condition|aging|recovery", "output_unit": r"unit|nanomet|micromet|millimet|\bnm\b|\bum\b|\bµm\b|\bmm\b",
                "polymer_filter": r"polymer|\b(?:pe|pp|ps|pet|pvc|pa)\b", "sampling_site_filter": r"site|river|lake|soil|wastewater|coastal",
                "missing_value_policy": r"missing|null|omit|exclude|drop"}
    text = " ".join(questions).casefold()
    return {key: bool(re.search(patterns[key], text)) for key in requirement_keys}


def score_task(task: Any, predicted: list[dict[str, Any]], gold: list[dict[str, Any]],
               questions: list[str], inferred_spec: dict[str, Any] | None = None,
               classifications: list[dict[str, str]] | None = None) -> dict[str, Any]:
    value = row_scores(predicted, gold, compliance=False)
    compliance = row_scores(predicted, gold, compliance=True)
    coverage = requirement_coverage(questions, task.hidden.keys(), classifications)
    leaks = leak_count(classifications or [])
    return {"exact_correct": exact_task_correct(predicted, gold), "value": value, "compliance": compliance,
            "spec": spec_scores(inferred_spec or {}, task.hidden), "question_count": len(questions),
            "leak_count": leaks,
            "unnecessary_question": not task.gap and bool(questions), "coverage": coverage,
            "coverage_rate": sum(coverage.values()) / len(coverage)}


def aggregate_scores(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("empty records")
    def micro(metric: str) -> float:
        correct = sum(r["scores"][metric]["correct_rows"] for r in records)
        predicted = sum(r["scores"][metric]["predicted_rows"] for r in records)
        gold = sum(r["scores"][metric]["gold_rows"] for r in records)
        p = correct / predicted if predicted else (1.0 if gold == 0 else 0.0)
        recall = correct / gold if gold else (1.0 if predicted == 0 else 0.0)
        return 2 * p * recall / (p + recall) if p + recall else 0.0
    n = len(records)
    return {"n_tasks": n, "exact_accuracy": sum(r["scores"]["exact_correct"] for r in records) / n,
            "value_f1": micro("value"), "compliance_f1": micro("compliance"),
            "spec_accuracy": sum(r["scores"]["spec"]["overall"] for r in records) / n,
            "spec_field_accuracy": {key: sum(r["scores"]["spec"]["fields"][key] for r in records) / n for key in SPEC_KEYS},
            "mean_questions": sum(r["scores"]["question_count"] for r in records) / n,
            "leak_rate": sum(r["scores"]["leak_count"] for r in records)
            / max(1, sum(r["scores"]["question_count"] for r in records)),
            "unnecessary_question_rate": sum(r["scores"]["unnecessary_question"] for r in records) / max(1, sum(not r["gap"] for r in records)),
            "requirement_coverage": sum(r["scores"]["coverage_rate"] for r in records) / n}


def mean_std(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    return mean, sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else 0.0
