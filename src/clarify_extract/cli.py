from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .dataset import gold_rows, load_papers, load_tasks, paper_by_id, task_by_id
from .graph import CONDITIONS, ClarifyExtractAgent
from .metrics import aggregate_scores, mean_std, score_task


SUMMARY_METRICS = (
    ("exact_accuracy", "exact acc"),
    ("row_f1", "row F1"),
    ("mean_questions", "mean questions"),
    ("unnecessary_question_rate", "unnecessary-question rate"),
    ("requirement_coverage", "coverage"),
)


def evaluate(
    backend: str,
    model: str | None,
    conditions: list[str],
    seeds: int,
    output: Path,
) -> dict[str, Any]:
    from .ollama_client import OllamaClient

    if seeds < 1:
        raise ValueError("--seeds must be at least 1")
    if any(condition not in CONDITIONS for condition in conditions):
        raise ValueError(f"conditions must be drawn from {CONDITIONS}")
    client = OllamaClient(model=model) if model else None
    agent = ClarifyExtractAgent(backend=backend, client=client)
    papers = load_papers()
    tasks = load_tasks()
    by_id = paper_by_id(papers)
    condition_reports: dict[str, Any] = {}

    for condition in conditions:
        all_records: list[dict[str, Any]] = []
        seed_reports: list[dict[str, Any]] = []
        for seed in range(seeds):
            seed_records: list[dict[str, Any]] = []
            for task in tasks:
                selected = [by_id[paper_id] for paper_id in task.paper_ids]
                result = agent.run(task, selected, condition=condition, seed=seed)
                gold = gold_rows(task, selected)
                scores = score_task(task, result.extraction, gold, result.questions)
                seed_records.append(
                    {
                        "task_id": task.task_id,
                        "request": task.request,
                        "gap": task.gap,
                        "condition": condition,
                        "seed": seed,
                        "questions": result.questions,
                        "user_answers": result.user_answers,
                        "extraction": result.extraction,
                        "gold": gold,
                        "scores": scores,
                    }
                )
            seed_summary = aggregate_scores(seed_records)
            seed_reports.append({"seed": seed, "summary": seed_summary, "records": seed_records})
            all_records.extend(seed_records)

        summary: dict[str, float | int] = {"n_seeds": seeds, "n_tasks_per_seed": len(tasks)}
        for metric, _label in SUMMARY_METRICS:
            values = [report["summary"][metric] for report in seed_reports]
            mean, std = mean_std(values)
            summary[f"{metric}_mean"] = mean
            summary[f"{metric}_std"] = std
        condition_reports[condition] = {"summary": summary, "seeds": seed_reports}

    report = {
        "backend": backend,
        "model": model,
        "conditions": condition_reports,
        "n_tasks": len(tasks),
        "n_seeds": seeds,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def _format_mean_std(summary: dict[str, Any], metric: str) -> str:
    return f"{summary[f'{metric}_mean']:.3f} ± {summary[f'{metric}_std']:.3f}"


def summarize(paths: list[Path]) -> str:
    lines = [
        "| model | condition | exact acc | row F1 | mean questions | unnecessary-question rate | coverage |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        model = report.get("model") or path.stem
        for condition, details in report["conditions"].items():
            summary = details["summary"]
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(model),
                        condition,
                        _format_mean_std(summary, "exact_accuracy"),
                        _format_mean_std(summary, "row_f1"),
                        _format_mean_std(summary, "mean_questions"),
                        _format_mean_std(summary, "unnecessary_question_rate"),
                        _format_mean_std(summary, "requirement_coverage"),
                    ]
                )
                + " |"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clarify-then-extract scientific paper experiment")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="run one task")
    run_parser.add_argument("--task", default="T01")
    run_parser.add_argument("--backend", choices=("offline", "ollama"), default="offline")
    run_parser.add_argument("--model")
    run_parser.add_argument("--condition", choices=CONDITIONS, default="rule")
    run_parser.add_argument("--seed", type=int, default=0)

    eval_parser = subparsers.add_parser("evaluate", help="run the multi-condition evaluation")
    eval_parser.add_argument("--backend", choices=("offline", "ollama"), default="offline")
    eval_parser.add_argument("--model")
    eval_parser.add_argument("--condition", choices=(*CONDITIONS, "all"), default="all")
    eval_parser.add_argument("--seeds", type=int, default=1)
    eval_parser.add_argument("--output", type=Path, default=Path("results/evaluation.json"))

    summary_parser = subparsers.add_parser("summarize", help="print a Markdown summary table")
    summary_parser.add_argument("results", nargs="+", type=Path)

    args = parser.parse_args()
    if args.command == "run":
        task = task_by_id(args.task)
        papers = load_papers()
        from .ollama_client import OllamaClient

        client = OllamaClient(model=args.model) if args.model else None
        agent = ClarifyExtractAgent(backend=args.backend, client=client)
        selected = [paper_by_id(papers)[paper_id] for paper_id in task.paper_ids]
        result = agent.run(task, selected, condition=args.condition, seed=args.seed)
        print(json.dumps(result.as_dict(), indent=2, ensure_ascii=False))
        return
    if args.command == "summarize":
        print(summarize(args.results))
        return

    conditions = list(CONDITIONS) if args.condition == "all" else [args.condition]
    report = evaluate(args.backend, args.model, conditions, args.seeds, args.output)
    print(f"Wrote {args.output} ({report['n_tasks']} tasks × {report['n_seeds']} seed(s))")
    print(summarize([args.output]))


if __name__ == "__main__":
    main()

