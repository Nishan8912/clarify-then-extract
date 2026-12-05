from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .dataset import gold_rows, load_papers, load_tasks, paper_by_id, task_by_id
from .graph import CONDITIONS, PIPELINES, SPEC_KEYS, ClarifyExtractAgent
from .metrics import aggregate_scores, mean_std, score_task


SUMMARY_METRICS = (
    ("spec_accuracy", "spec accuracy"),
    ("value_f1", "value F1"),
    ("compliance_f1", "compliance F1"),
    ("exact_accuracy", "exact acc"),
    ("mean_questions", "mean questions"),
    ("unnecessary_question_rate", "unnecessary-question rate"),
    ("requirement_coverage", "coverage"),
    ("leak_rate", "leak rate"),
)


def evaluate(
    backend: str,
    model: str | None,
    conditions: list[str],
    seeds: int,
    output: Path,
    pipeline: str = "spec",
) -> dict[str, Any]:
    from .ollama_client import OllamaClient

    if seeds < 1:
        raise ValueError("--seeds must be at least 1")
    if any(condition not in CONDITIONS for condition in conditions):
        raise ValueError(f"conditions must be drawn from {CONDITIONS}")
    if pipeline not in PIPELINES:
        raise ValueError(f"pipeline must be one of {PIPELINES}")
    temperature = 0.7 if seeds > 1 else 0.0
    checkpoint = output.with_suffix(".partial.json")
    metadata = {"backend": backend, "model": model, "pipeline": pipeline, "temperature": temperature,
                "seeds": seeds, "conditions": conditions}
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved["metadata"] != metadata:
            raise ValueError(f"checkpoint settings differ: {checkpoint}")
        completed = {tuple(key.split("/")): value for key, value in saved["records"].items()}
    else:
        completed = {}
    client = OllamaClient(model=model) if model else None
    agent = ClarifyExtractAgent(backend=backend, client=client)
    for (_condition, seed_text, task_id), record in completed.items():
        if pipeline == "spec" and "raw_extraction" in record:
            agent.raw_cache[(task_id, int(seed_text), temperature)] = record["raw_extraction"]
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
                key = (condition, str(seed), task.task_id)
                if key in completed:
                    seed_records.append(completed[key])
                    continue
                selected = [by_id[paper_id] for paper_id in task.paper_ids]
                result = agent.run(task, selected, condition=condition, seed=seed, pipeline=pipeline, temperature=temperature)
                gold = gold_rows(task, selected)
                scores = score_task(task, result.extraction, gold, result.questions,
                                    result.inferred_spec, result.question_classifications)
                record = {
                        "task_id": task.task_id,
                        "request": task.request,
                        "gap": task.gap,
                        "condition": condition,
                        "seed": seed,
                        "questions": result.questions,
                        "user_answers": result.user_answers,
                        "question_classifications": result.question_classifications,
                        "inferred_spec": result.inferred_spec,
                        "raw_extraction": result.raw_extraction,
                        "extraction": result.extraction,
                        "gold": gold,
                        "scores": scores,
                    }
                seed_records.append(record)
                completed[key] = record
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                pending = checkpoint.with_suffix(".tmp")
                pending.write_text(json.dumps({"metadata": metadata,
                                               "records": {"/".join(k): v for k, v in completed.items()}},
                                              ensure_ascii=False), encoding="utf-8")
                pending.replace(checkpoint)
                if task == tasks[-1]:
                    print(f"Completed {model or backend} {condition} seed={seed}", flush=True)
            seed_summary = aggregate_scores(seed_records)
            seed_reports.append({"seed": seed, "summary": seed_summary, "records": seed_records})
            all_records.extend(seed_records)

        summary: dict[str, float | int] = {"n_seeds": seeds, "n_tasks_per_seed": len(tasks)}
        for metric, _label in SUMMARY_METRICS:
            values = [report["summary"][metric] for report in seed_reports]
            mean, std = mean_std(values)
            summary[f"{metric}_mean"] = mean
            summary[f"{metric}_std"] = std
        summary["spec_field_accuracy"] = {}
        for key in SPEC_KEYS:
            values = [report["summary"]["spec_field_accuracy"][key] for report in seed_reports]
            mean, std = mean_std(values)
            summary["spec_field_accuracy"][key] = {"mean": mean, "std": std}
        condition_reports[condition] = {"summary": summary, "seeds": seed_reports}

    report = {
        "backend": backend,
        "model": model,
        "conditions": condition_reports,
        "n_tasks": len(tasks),
        "n_seeds": seeds,
        "pipeline": pipeline,
        "temperature": temperature,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    checkpoint.unlink(missing_ok=True)
    return report


def _format_mean_std(summary: dict[str, Any], metric: str) -> str:
    return f"{summary[f'{metric}_mean']:.3f} ± {summary[f'{metric}_std']:.3f}"


def summarize(paths: list[Path]) -> str:
    lines = [
        "| model | condition | spec acc | experiment | unit | polymer | site | missing | value F1 | compliance F1 | exact acc | mean questions | unnecessary-question rate | coverage | leak rate |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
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
                        _format_mean_std(summary, "spec_accuracy"),
                        *(f"{summary['spec_field_accuracy'][key]['mean']:.3f} ± {summary['spec_field_accuracy'][key]['std']:.3f}" for key in SPEC_KEYS),
                        _format_mean_std(summary, "value_f1"),
                        _format_mean_std(summary, "compliance_f1"),
                        _format_mean_std(summary, "exact_accuracy"),
                        _format_mean_std(summary, "mean_questions"),
                        _format_mean_std(summary, "unnecessary_question_rate"),
                        _format_mean_std(summary, "requirement_coverage"),
                        _format_mean_std(summary, "leak_rate"),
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
    run_parser.add_argument("--pipeline", choices=PIPELINES, default="spec")

    eval_parser = subparsers.add_parser("evaluate", help="run the multi-condition evaluation")
    eval_parser.add_argument("--backend", choices=("offline", "ollama"), default="offline")
    eval_parser.add_argument("--model")
    eval_parser.add_argument("--condition", choices=(*CONDITIONS, "all"), default="all")
    eval_parser.add_argument("--seeds", type=int, default=1)
    eval_parser.add_argument("--output", type=Path, default=Path("results/evaluation.json"))
    eval_parser.add_argument("--pipeline", choices=PIPELINES, default="spec")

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
        result = agent.run(task, selected, condition=args.condition, seed=args.seed, pipeline=args.pipeline)
        print(json.dumps(result.as_dict(), indent=2, ensure_ascii=False))
        return
    if args.command == "summarize":
        print(summarize(args.results))
        return

    conditions = list(CONDITIONS) if args.condition == "all" else [args.condition]
    report = evaluate(args.backend, args.model, conditions, args.seeds, args.output, args.pipeline)
    print(f"Wrote {args.output} ({report['n_tasks']} tasks × {report['n_seeds']} seed(s))")
    print(summarize([args.output]))


if __name__ == "__main__":
    main()

