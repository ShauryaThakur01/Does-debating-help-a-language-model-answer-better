"""Deterministic selection and portable, content-checked benchmark snapshots."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from metrics import normalize_label, normalize_number
from prompts import Problem
from utils import digest, read_json


DATASETS = {
    "gsm8k": ("openai/gsm8k", "main"),
    "arc": ("allenai/ai2_arc", "ARC-Challenge"),
}
SPLIT = "test"


@dataclass(frozen=True)
class Example:
    problem: Problem
    ground_truth: str

    def fields(self) -> dict[str, Any]:
        p = self.problem
        return {
            "dataset": p.dataset, "question_id": p.question_id, "question": p.question,
            "choices": [list(choice) for choice in p.choices], "ground_truth": self.ground_truth,
        }


def parse_example(dataset: str, index: int, row: dict) -> Example:
    if dataset == "gsm8k":
        _, marker, tail = row["answer"].rpartition("####")
        gold = normalize_number(tail) if marker else None
        problem = Problem(dataset, f"gsm8k:test:{index}", row["question"])
    else:
        choices = tuple((str(label).strip().upper(), text) for label, text in
                        zip(row["choices"]["label"], row["choices"]["text"], strict=True))
        problem = Problem(dataset, str(row["id"]), row["question"], choices)
        gold = normalize_label(str(row["answerKey"]), problem.labels)
    if gold is None:
        raise ValueError(f"Unusable reference answer for {problem.question_id}")
    return Example(problem, gold)


def select_sample(dataset: str, count: int, seed: int) -> dict[str, Any]:
    from datasets import load_dataset

    repo, subset = DATASETS[dataset]
    split = load_dataset(repo, subset, split=SPLIT)
    if not 1 <= count <= len(split):
        raise ValueError(f"--num-questions must be between 1 and {len(split)} for {dataset}")
    indices = random.Random(seed).sample(range(len(split)), count)
    return {
        "dataset": dataset, "repository": repo, "configuration": subset, "split": SPLIT,
        "selection_seed": seed, "source_indices": indices,
        "questions": [parse_example(dataset, idx, split[idx]).fields() for idx in indices],
    }


def unpack_sample(snapshot: dict, dataset: str, count: int) -> list[Example]:
    repo, subset = DATASETS[dataset]
    if (snapshot["dataset"], snapshot["repository"], snapshot["configuration"], snapshot["split"]) != (
        dataset, repo, subset, SPLIT
    ):
        raise ValueError("The snapshot does not match the requested benchmark and split")
    rows = snapshot["questions"]
    indices = snapshot["source_indices"]
    if len(rows) != count or len(indices) != count or len(set(indices)) != count:
        raise ValueError("The snapshot has the wrong number of questions or duplicate source indices")
    examples = []
    seen = set()
    for row in rows:
        p = Problem(dataset, row["question_id"], row["question"], tuple(tuple(c) for c in row["choices"]))
        if (row["dataset"] != dataset or not isinstance(p.question_id, str) or not p.question_id
                or p.question_id in seen or not isinstance(p.question, str) or not p.question.strip()):
            raise ValueError("Invalid or duplicate question in snapshot")
        seen.add(p.question_id)
        if any(not isinstance(text, str) or not text.strip() or not isinstance(label, str)
               or not label or label != label.strip().upper() for label, text in p.choices):
            raise ValueError(f"Invalid choice in {p.question_id}")
        if len(p.labels) != len(set(p.labels)) or bool(p.choices) != (dataset == "arc"):
            raise ValueError(f"Invalid choice labels in {p.question_id}")
        gold = row["ground_truth"]
        if not isinstance(gold, str):
            raise ValueError(f"Invalid reference in {p.question_id}")
        canonical = normalize_number(gold) if dataset == "gsm8k" else normalize_label(gold, p.labels)
        if canonical is None or canonical != gold:
            raise ValueError(f"Noncanonical reference in {p.question_id}")
        examples.append(Example(p, gold))
    return examples


def verify_sample(snapshot: dict, config: dict) -> list[Example]:
    settings = config["settings"]
    if digest(snapshot) != config["sample_sha256"]:
        raise ValueError("Dataset snapshot differs from the original run")
    examples = unpack_sample(snapshot, settings["dataset"], settings["num_questions"])
    if [ex.problem.question_id for ex in examples] != config["selected_question_ids"]:
        raise ValueError("Selected question IDs differ from the original run")
    return examples


def load_or_select(path: Path | None, dataset: str, count: int, seed: int) -> dict:
    return read_json(path) if path is not None else select_sample(dataset, count, seed)
