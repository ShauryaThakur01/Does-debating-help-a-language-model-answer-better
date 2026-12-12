"""Evaluate a complete saved run offline. CSV rates and accuracy differences use fractions."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from datasets_loader import verify_sample
from metrics import paired_bootstrap, ratio, transition_flags, transition_rates
from strategies import ADAPTIVE, DEBATES, call_plan, plurality_twin, validate_records
from utils import SCHEMA_VERSION, atomic_text, locked_directory, read_json, read_records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--bootstrap-iterations", type=int, default=10000, help="Paired question resamples per contrast")
    parser.add_argument("--bootstrap-seed", type=int, default=2024)
    return parser


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No data for {path.name}")
    with atomic_text(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "N/A" if value is None else value for key, value in row.items()})


def question_rows(records: list[dict], methods: list[str]) -> list[dict]:
    rows = []
    for record in records:
        for name in methods:
            result = record["methods"][name]
            row = {
                "dataset": record["dataset"], "question_id": record["question_id"], "method": name,
                "question": record["question"], "ground_truth": record["ground_truth"],
                "final_answer": result["answer"], "correct": result["correct"], "invalid": result["invalid"],
                "voting_rule": result["voting_rule"],
                "ballot_answers": json.dumps([record["calls"][cid]["answer"] for cid in result["ballot_ids"]]),
                "ballot_rankings": json.dumps([record["calls"][cid]["ranking"] for cid in result["ballot_ids"]]),
                "ballot_confidences": json.dumps([record["calls"][cid]["confidence"]
                                                  for cid in result["ballot_ids"]]),
                "call_ids": json.dumps(result["call_ids"]), "tie_seed": record["tie_seed"],
            }
            for key in ("num_calls", "input_tokens", "output_tokens", "total_tokens", "attributed_seconds",
                        "corrected_vs_single", "degraded_vs_single", "corrected_vs_voting3", "degraded_vs_voting3"):
                row[key] = result[key]
            rows.append(row)
    return rows


def agent_rows(records: list[dict]) -> list[dict]:
    rows = []
    for record in records:
        for method in DEBATES:
            for agent in range(1, 4):
                initial = record["calls"][f"initial_{agent}"]
                revised = record["calls"][f"{method}_{agent}"]
                corrected, degraded = transition_flags(initial["correct"], revised["correct"])
                rows.append({
                    "dataset": record["dataset"], "question_id": record["question_id"], "method": method,
                    "agent": agent, "ground_truth": record["ground_truth"],
                    "initial_answer": initial["answer"], "revised_answer": revised["answer"],
                    "initial_correct": initial["correct"], "revised_correct": revised["correct"],
                    "initial_invalid": initial["invalid"], "revised_invalid": revised["invalid"],
                    "wrong_to_correct": corrected, "correct_to_wrong": degraded,
                })
    return rows


def comparison_rows(records: list[dict], methods: list[str], iterations: int, seed: int) -> list[dict]:
    scores = {
        method: {r["question_id"]: r["methods"][method]["correct"] for r in records}
        for method in methods
    }
    contrasts = [(name, "single_agent") for name in methods if name != "single_agent"]
    contrasts.extend((name, ref) for name in DEBATES for ref in ("voting_3", "voting_6") if ref in methods)
    # Same ballots, different counting rule: isolates the effect of the voting method.
    contrasts.extend((name, plurality_twin(name)) for name in methods if name.endswith(ADAPTIVE))
    rows = []
    for name, reference in contrasts:
        delta, low, high = paired_bootstrap(scores[name], scores[reference], iterations, seed)
        rows.append({
            "dataset": records[0]["dataset"], "method": name, "reference": reference,
            "n_questions": len(records), "accuracy_difference": delta, "ci_95_low": low, "ci_95_high": high,
            "bootstrap_iterations": iterations, "bootstrap_seed": seed, "interval": "paired percentile",
        })
    return rows


def summarize(records: list[dict], methods: list[str], agents: list[dict],
              comparisons: list[dict], wall_seconds: float) -> list[dict]:
    n = len(records)
    differences = {(r["method"], r["reference"]): r["accuracy_difference"] for r in comparisons}
    rows = []
    for name in methods:
        results = [r["methods"][name] for r in records]
        outcomes = [r["correct"] for r in results]
        correct = sum(outcomes)
        inputs = sum(r["input_tokens"] for r in results)
        outputs = sum(r["output_tokens"] for r in results)
        latency = math.fsum(r["attributed_seconds"] for r in results)
        calls = sum(r["num_calls"] for r in results)
        invalid_calls = sum(record["calls"][cid]["invalid"] for record in records
                            for cid in record["methods"][name]["call_ids"])
        row = {
            "method": name, "dataset": records[0]["dataset"],
            "voting_rule": records[0]["methods"][name]["voting_rule"], "n_questions": n, "n_correct": correct,
            "accuracy": correct / n, "accuracy_percent": 100 * correct / n,
            "avg_input_tokens": inputs / n, "avg_output_tokens": outputs / n,
            "avg_total_tokens": (inputs + outputs) / n, "avg_time_per_question_seconds": latency / n,
            "total_attributed_seconds": latency, "total_input_tokens": inputs, "total_output_tokens": outputs,
            "total_tokens": inputs + outputs, "num_calls": calls, "calls_per_question": calls / n,
            "invalid_rate": sum(r["invalid"] for r in results) / n, "invalid_generation_rate": invalid_calls / calls,
            "tokens_per_correct_answer": ratio(inputs + outputs, correct),
            "accuracy_difference_vs_single": differences.get((name, "single_agent")),
            "accuracy_difference_vs_voting3": differences.get((name, "voting_3")),
            "accuracy_difference_vs_voting6": differences.get((name, "voting_6")),
            "accuracy_difference_vs_plurality": differences.get((name, plurality_twin(name)))
            if name.endswith(ADAPTIVE) else None,
            "total_experiment_wall_seconds": wall_seconds,
        }
        for suffix, ref, applies in (("single", "single_agent", name != "single_agent"),
                                     ("voting3", "voting_3", name in DEBATES)):
            before = [r["methods"][ref]["correct"] for r in records]
            rates = transition_rates(before, outcomes)
            for key, value in rates.items():
                row[f"{key}_vs_{suffix}"] = value if applies else None
        method_agents = [r for r in agents if r["method"] == name]
        for agent in (None, 1, 2, 3):
            selected = method_agents if agent is None else [r for r in method_agents if r["agent"] == agent]
            rates = transition_rates([r["initial_correct"] for r in selected], [r["revised_correct"] for r in selected])
            prefix = "pooled_agents" if agent is None else f"agent_{agent}"
            for key, value in rates.items():
                row[f"{prefix}_{key}"] = value if selected else None
        rows.append(row)
    return rows


def evaluate(root: Path, iterations: int, seed: int) -> None:
    if iterations < 1 or seed < 0:
        raise ValueError("Bootstrap iterations must be positive and the bootstrap seed nonnegative")
    with locked_directory(root):
        config = read_json(root / "config.json")
        if config["schema_version"] != SCHEMA_VERSION or config["status"] != "complete":
            raise ValueError("Evaluation requires a complete run in the supported schema. Resume an interrupted run first.")
        examples = verify_sample(read_json(root / "dataset_sample.json"), config)
        by_id = read_records(root / "generations.jsonl", config["run_id"])
        validate_records(examples, by_id, config)
        if set(by_id) != set(config["selected_question_ids"]):
            raise ValueError("Completed records do not cover the saved sample")
        records = [by_id[example.problem.question_id] for example in examples]
        methods = list(call_plan(config["settings"]["voting_6"]))
        comparisons = comparison_rows(records, methods, iterations, seed)
        agents = agent_rows(records)
        summary = summarize(records, methods, agents, comparisons, config["total_experiment_wall_seconds"])
        write_csv(root / "summary.csv", summary)
        write_csv(root / "question_results.csv", question_rows(records, methods))
        write_csv(root / "answer_transitions.csv", agents)
        write_csv(root / "statistical_comparisons.csv", comparisons)
        from plotting import make_plots

        make_plots(root, summary)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        evaluate(args.run_dir, args.bootstrap_iterations, args.bootstrap_seed)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
