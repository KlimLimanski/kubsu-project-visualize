"""Prepare the fixed experiment worksheet and calculate its strict scores."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ("P0", "P1", "P2")
SEED = 341
FIELDS = (
    "run_id", "block", "case_id", "repeat", "prompt_version", "step",
    "message", "expected_action", "expected", "status", "actual_action",
    "semantic_ok", "png_received", "math_ok", "change_ok", "preservation_ok",
    "dialog_id", "model_uri", "run_date", "previous_response_id", "response_id",
    "response_file", "code_file", "figure_file", "error_type", "comment",
)


def schedule():
    cases = json.loads((ROOT / "tests/scenarios.json").read_text(encoding="utf-8"))
    groups = [
        (case, repeat, prompt)
        for case in cases
        for repeat in (1, 2)
        for prompt in PROMPTS
    ]
    Random(SEED).shuffle(groups)
    return [
        {
            "run_id": f"{number:02d}",
            "block": case[0],
            "case_id": case,
            "repeat": str(repeat),
            "prompt_version": prompt,
            "step": str(step),
            "message": scenario["message"],
            "expected_action": scenario["action"],
            "expected": scenario["expected"],
        }
        for number, (case, repeat, prompt) in enumerate(groups, start=1)
        for step, scenario in enumerate(cases[case], start=1)
    ]


def prepare(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(schedule())


def successes(row):
    completed = row["status"] == "completed"
    semantic = completed and row["semantic_ok"] == "1"
    png = completed and row["png_received"] == "1"
    graph = png and row["math_ok"] == "1"
    clarification = semantic and row["actual_action"] == "clarify" and not png
    full = clarification if row["expected_action"] == "clarify" else semantic and graph
    return semantic, png, graph, clarification, full


def summarize(rows):
    by_prompt = defaultdict(lambda: defaultdict(list))
    scenarios = defaultdict(list)
    for row in rows:
        prompt_scores = by_prompt[row["prompt_version"]]
        semantic, png, graph, clarification, full = successes(row)
        if row["block"] == "A":
            prompt_scores["S"].append(semantic if row["expected_action"] == "plot" else clarification)
            prompt_scores["E"].append(full)
            if row["expected_action"] == "plot":
                prompt_scores["A"].append(png)
                prompt_scores["G"].append(graph)
            else:
                prompt_scores["C"].append(clarification)
        else:
            passed = full
            if row["step"] != "1":
                passed = full and row["change_ok"] == row["preservation_ok"] == "1"
                prompt_scores["I"].append(passed)
            scenarios[(row["prompt_version"], row["run_id"])].append(passed)
    for (prompt, _), steps in scenarios.items():
        by_prompt[prompt]["Q"].append(all(steps))
    return {
        version: {metric: (sum(scores), len(scores)) for metric, scores in metrics.items()}
        for version, metrics in by_prompt.items()
    }


def read_scores(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError("В CSV отсутствуют обязательные столбцы.")
        rows = list(reader)
    planned = {(row["run_id"], row["step"]): row for row in schedule()}
    for row in rows:
        expected = planned.pop((row["run_id"], row["step"]), None)
        if expected is None or any(row[field] != expected[field] for field in expected):
            raise ValueError(f"Строка {row['run_id']}/{row['step']} отличается от плана.")
        if row["status"] not in {"completed", "failed", "blocked"}:
            raise ValueError(f"Заполните статус для {row['run_id']}/{row['step']}.")
        if row["status"] == "completed":
            fields = ["semantic_ok", "png_received"]
            if row["expected_action"] == "plot":
                fields.append("math_ok")
            if row["block"] == "B" and row["step"] != "1":
                fields.extend(("change_ok", "preservation_ok"))
            if any(row[field] not in {"0", "1"} for field in fields) or row["actual_action"] not in {
                "plot", "clarify", "refuse", "other",
            }:
                raise ValueError(f"Заполните оценки 0/1 и actual_action для {row['run_id']}/{row['step']}.")
    if planned:
        raise ValueError("В CSV отсутствуют запланированные попытки.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "summarize"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args.path)
            print(f"Таблица эксперимента сохранена в {args.path}")
        else:
            results = summarize(read_scores(args.path))
            metrics = ("S", "A", "G", "C", "E", "I", "Q")
            print("| Промпт | " + " | ".join(metrics) + " |")
            print("|---|" + "---:|" * len(metrics))
            for version in PROMPTS:
                cells = [f"{n}/{total} ({n / total:.1%})" for n, total in (results[version][m] for m in metrics)]
                print(f"| {version} | " + " | ".join(cells) + " |")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
