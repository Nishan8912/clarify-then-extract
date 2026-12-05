from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .dataset import make_papers, make_tasks, task_by_id
from .graph import ClarifyExtractAgent


def _expected(task, papers) -> list[dict[str, Any]]:
    rows = []
    for paper in papers:
        measurement = next(m for m in paper.measurements if m.experiment == task.hidden_experiment)
        rows.append(
            {
                "paper_id": paper.paper_id,
                "polymer_type": measurement.polymer_type,
                "particle_size": measurement.particle_size,
                "unit": task.hidden_unit,
                "experiment": task.hidden_experiment,
            }
        )
    return rows


def _correct(actual, expected) -> bool:
    if len(actual) != len(expected):
        return False
    wanted = {row["paper_id"]: row for row in expected}
    for row in actual:
        if row.get("paper_id") not in wanted:
            return False
        reference = wanted[row["paper_id"]]
        for key in ("polymer_type", "unit", "experiment"):
            if str(row.get(key, "")).lower() != str(reference[key]).lower():
                return False
        try:
            if abs(float(row.get("particle_size")) - float(reference["particle_size"])) > 1e-9:
                return False
        except (TypeError, ValueError):
            return False
    return True


def evaluate(backend: str, model: str | None, output: Path) -> dict[str, Any]:
    from .ollama_client import OllamaClient

    client = OllamaClient(model=model) if model else None
    agent = ClarifyExtractAgent(backend=backend, client=client)
    papers = make_papers()
    paper_by_id = {paper.paper_id: paper for paper in papers}
    rows = []
    baseline_correct = 0
    clarified_correct = 0
    for task in make_tasks():
        selected = [paper_by_id[paper_id] for paper_id in task.paper_ids]
        expected = _expected(task, selected)
        baseline = agent.run(task, selected, with_clarification=False)
        clarified = agent.run(task, selected, with_clarification=True)
        baseline_ok = _correct(baseline.extraction, expected)
        clarified_ok = _correct(clarified.extraction, expected)
        baseline_correct += baseline_ok
        clarified_correct += clarified_ok
        rows.append(
            {
                "task_id": task.task_id,
                "baseline_correct": baseline_ok,
                "clarified_correct": clarified_ok,
                "questions": clarified.questions,
                "baseline": baseline.extraction,
                "clarified": clarified.extraction,
                "expected": expected,
            }
        )
    report = {
        "backend": backend,
        "model": model,
        "n_tasks": len(rows),
        "baseline_exact_accuracy": baseline_correct / len(rows),
        "clarified_exact_accuracy": clarified_correct / len(rows),
        "baseline_correct": baseline_correct,
        "clarified_correct": clarified_correct,
        "tasks": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Clarify-then-extract scientific paper agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="run one fixture task")
    run_parser.add_argument("--task", default="T01")
    run_parser.add_argument("--backend", choices=("offline", "ollama"), default="offline")
    run_parser.add_argument("--model")

    eval_parser = subparsers.add_parser("evaluate", help="run the 20-task comparison")
    eval_parser.add_argument("--backend", choices=("offline", "ollama"), default="offline")
    eval_parser.add_argument("--model")
    eval_parser.add_argument("--output", type=Path, default=Path("results/evaluation.json"))

    args = parser.parse_args()
    if args.command == "run":
        task = task_by_id(args.task)
        papers = make_papers()
        from .ollama_client import OllamaClient

        client = OllamaClient(model=args.model) if args.model else None
        agent = ClarifyExtractAgent(backend=args.backend, client=client)
        result = agent.run(task, papers, with_clarification=True)
        print(json.dumps(result.as_dict(), indent=2, ensure_ascii=False))
        return

    report = evaluate(args.backend, args.model, args.output)
    print(
        f"{report['n_tasks']} tasks | "
        f"baseline={report['baseline_correct']}/{report['n_tasks']} "
        f"({report['baseline_exact_accuracy']:.1%}) | "
        f"clarified={report['clarified_correct']}/{report['n_tasks']} "
        f"({report['clarified_exact_accuracy']:.1%})"
    )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

