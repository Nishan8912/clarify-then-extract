"""Sample logged clarification exchanges for manual review."""

import argparse
import csv
import json
import random
from pathlib import Path


def sample(paths: list[Path], output: Path, count: int = 30, seed: int = 0) -> int:
    pairs = []
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        for condition, details in report["conditions"].items():
            for run in details["seeds"]:
                for record in run["records"]:
                    for item in record.get("question_classifications", []):
                        pairs.append({"model": report.get("model"), "condition": condition,
                                      "seed": run["seed"], "task_id": record["task_id"],
                                      "question": item["question"],
                                      "model_requirement_key": item.get("model_requirement_key", item["requirement_key"]),
                                      "requirement_key": item["requirement_key"],
                                      "answer": item["answer"], "manual_ok": ""})
    selected = random.Random(seed).sample(pairs, min(count, len(pairs)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("model", "condition", "seed", "task_id", "question", "model_requirement_key", "requirement_key", "answer", "manual_ok"), lineterminator="\n")
        writer.writeheader()
        writer.writerows(selected)
    return len(selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/question-answer-sample.csv"))
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(f"Wrote {sample(args.results, args.output, args.count, args.seed)} pairs to {args.output}")
