"""Generate shared calls once, then score each condition using its full call budget."""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Iterable
from typing import Any, Protocol

from datasets_loader import Example
from metrics import attributed_cost, extract_answer, is_correct, transition_flags
from prompts import Message, Problem, REVISION_INSTRUCTIONS, initial_messages, revision_messages
from utils import derived_seed


DEBATES = tuple(REVISION_INSTRUCTIONS)


class Generator(Protocol):
    def generate(self, messages: list[Message], seed: int) -> dict[str, Any]: ...


def plurality(answers: Iterable[str | None], seed: int) -> str | None:
    counts = Counter(answer for answer in answers if answer is not None)
    if not counts:
        return None
    largest = max(counts.values())
    tied = sorted(answer for answer, count in counts.items() if count == largest)
    return random.Random(seed).choice(tied)


def call_plan(voting_6: bool) -> dict[str, tuple[list[str], list[str]]]:
    """Map condition to (all attributed calls, calls whose answers enter the vote)."""
    first = [f"initial_{i}" for i in range(1, 4)]
    plan = {"single_agent": (first[:1], first[:1]), "voting_3": (first, first)}
    if voting_6:
        six = first + [f"initial_{i}" for i in range(4, 7)]
        plan["voting_6"] = (six, six)
    for strategy in DEBATES:
        revised = [f"{strategy}_{i}" for i in range(1, 4)]
        plan[strategy] = (first + revised, revised)
    return plan


def stage_seed(base: int, problem: Problem, stage: str, agent: int) -> int:
    # Distinct initial seeds by construction. Both debate variants share revision seeds.
    return (derived_seed(base, problem.dataset, problem.question_id, stage) + agent) % (2**32)


def generate_calls(backend: Generator, problem: Problem, seed: int, voting_6: bool) -> dict[str, dict]:
    calls = {}
    for agent in range(1, (6 if voting_6 else 3) + 1):
        calls[f"initial_{agent}"] = backend.generate(
            initial_messages(problem), stage_seed(seed, problem, "initial", agent)
        )
    initial_texts = tuple(calls[f"initial_{agent}"]["text"] for agent in range(1, 4))
    # Balance which revision instruction runs first without changing either history.
    order = DEBATES if derived_seed(seed, problem.question_id, "order") % 2 == 0 else DEBATES[::-1]
    for strategy in order:
        for agent in range(1, 4):
            messages = revision_messages(problem, initial_texts, agent - 1, strategy)
            calls[f"{strategy}_{agent}"] = backend.generate(
                messages, stage_seed(seed, problem, "revision", agent)
            )
    return calls


def score_calls(example: Example, calls: dict[str, dict], seed: int, voting_6: bool) -> tuple[dict, dict, int]:
    problem = example.problem
    plan = call_plan(voting_6)
    if set(calls) != {cid for ids, _ in plan.values() for cid in ids}:
        raise ValueError(f"{problem.question_id}: unexpected or incomplete set of calls")
    scored = {}
    for cid, call in calls.items():
        stage = "initial" if cid.startswith("initial_") else "revision"
        agent = int(cid.rsplit("_", 1)[1])
        if call["seed"] != stage_seed(seed, problem, stage, agent):
            raise ValueError(f"{cid}: generation seed differs from the protocol")
        if any(type(call[key]) is not int or call[key] < 0 for key in ("input_tokens", "output_tokens")):
            raise ValueError(f"{cid}: invalid token count")
        if not math.isfinite(call["inference_seconds"]) or call["inference_seconds"] < 0:
            raise ValueError(f"{cid}: invalid latency")
        answer = extract_answer(call["text"], problem.dataset, problem.labels)
        scored[cid] = {
            **call, "agent": agent, "stage": stage, "answer": answer, "invalid": answer is None,
            "correct": is_correct(answer, example.ground_truth),
        }
    tie_seed = derived_seed(seed, problem.dataset, problem.question_id, "tie")
    methods = {}
    for name, (ids, ballots) in plan.items():
        answer = plurality((scored[cid]["answer"] for cid in ballots), tie_seed)
        methods[name] = {
            "call_ids": ids, "ballot_ids": ballots, "answer": answer, "invalid": answer is None,
            "correct": is_correct(answer, example.ground_truth),
            **attributed_cost(scored[cid] for cid in ids),
        }
    for name, result in methods.items():
        for suffix, reference, applies in (
            ("single", "single_agent", name != "single_agent"),
            ("voting3", "voting_3", name in DEBATES),
        ):
            corrected, degraded = (
                transition_flags(methods[reference]["correct"], result["correct"])
                if applies else (None, None)
            )
            result[f"corrected_vs_{suffix}"] = corrected
            result[f"degraded_vs_{suffix}"] = degraded
    return scored, methods, tie_seed


def make_record(example: Example, calls: dict[str, dict], config: dict) -> dict:
    settings = config["settings"]
    scored, methods, tie_seed = score_calls(example, calls, settings["seed"], settings["voting_6"])
    return {
        **example.fields(), "run_id": config["run_id"], "model": settings["model"],
        "sampling": settings["decoding"], "tie_seed": tie_seed,
        "calls": scored, "methods": methods,
    }


def validate_records(examples: list[Example], records: dict[str, dict], config: dict) -> None:
    selected = {ex.problem.question_id: ex for ex in examples}
    for qid, record in records.items():
        if qid not in selected:
            raise ValueError(f"Checkpoint contains an unselected question: {qid}")
        try:
            expected = make_record(selected[qid], record["calls"], config)
            if any(record[key] != value for key, value in expected.items()):
                raise ValueError("metadata, answers, or attributed costs differ")
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"Invalid record for {qid}: {exc}") from exc
