"""Generate shared calls once, then score each condition using its full call budget."""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Iterable
from typing import Any, Protocol

from datasets_loader import Example
from metrics import (attributed_cost, extract_answer, extract_confidence, extract_ranking, is_correct,
                     transition_flags)
from prompts import Message, Problem, REVISION_INSTRUCTIONS, initial_messages, revision_messages
from utils import derived_seed


DEBATES = tuple(REVISION_INSTRUCTIONS)
ADAPTIVE = "_adaptive"
DEFAULT_CONFIDENCE = 50  # Weight for a valid answer whose CONFIDENCE line is missing or malformed.


class Generator(Protocol):
    def generate(self, messages: list[Message], seed: int) -> dict[str, Any]: ...


def plurality(answers: Iterable[str | None], seed: int) -> str | None:
    counts = Counter(answer for answer in answers if answer is not None)
    if not counts:
        return None
    largest = max(counts.values())
    tied = sorted(answer for answer, count in counts.items() if count == largest)
    return random.Random(seed).choice(tied)


def confidence_weighted(answers: Iterable[str | None], confidences: Iterable[int | None], seed: int) -> str | None:
    """Each valid answer counts with its agent's stated confidence (0-100) instead of 1.

    A simple linear form of confidence-informed self-consistency (Taubenfeld et al., ACL 2025).
    If every valid answer has confidence 0, fall back to plurality.
    """
    totals: Counter[str] = Counter()
    valid = []
    for answer, confidence in zip(answers, confidences, strict=True):
        if answer is None:
            continue
        valid.append(answer)
        totals[answer] += DEFAULT_CONFIDENCE if confidence is None else confidence
    if not valid:
        return None
    largest = max(totals.values())
    if largest == 0:
        return plurality(valid, seed)
    tied = sorted(answer for answer, total in totals.items() if total == largest)
    return random.Random(seed).choice(tied)


def ranked_pairs(ballots: Iterable[Iterable[str]], candidates: Iterable[str], seed: int) -> str | None:
    """Tideman's Ranked Pairs over (possibly partial) rankings; it always elects a Condorcet winner if one exists.

    Options missing from a ballot count as tied below every ranked option on that ballot.
    Equal pairwise majorities are ordered by a seeded random tie-break ranking of the options.
    """
    ballots = [tuple(ballot) for ballot in ballots if ballot]
    if not ballots:
        return None
    options = sorted(set(candidates).union(*ballots))
    tie_order = options[:]
    random.Random(seed).shuffle(tie_order)
    tie_rank = {option: i for i, option in enumerate(tie_order)}

    prefer = Counter()  # prefer[x, y]: number of ballots ranking x above y
    for ballot in ballots:
        position = {option: i for i, option in enumerate(ballot)}
        for x in options:
            for y in options:
                if x != y and position.get(x, len(ballot)) < position.get(y, len(ballot)):
                    prefer[x, y] += 1

    majorities = [(x, y) for x in options for y in options if x != y and prefer[x, y] > prefer[y, x]]
    majorities.sort(key=lambda p: (-prefer[p], prefer[p[1], p[0]], tie_rank[p[0]], tie_rank[p[1]]))
    locked: dict[str, set[str]] = {option: set() for option in options}

    def reaches(start: str, goal: str) -> bool:
        stack, seen = [start], set()
        while stack:
            node = stack.pop()
            if node == goal:
                return True
            if node not in seen:
                seen.add(node)
                stack.extend(locked[node])
        return False

    for x, y in majorities:
        if not reaches(y, x):  # Lock x over y unless that would close a cycle.
            locked[x].add(y)
    beaten = set().union(*locked.values())
    sources = [option for option in options if option not in beaten]
    return min(sources, key=tie_rank.__getitem__)


def select_rule(problem: Problem) -> str:
    """Voting-method selector: choose the rule from the answer format of the question."""
    return "ranked_pairs" if problem.choices else "confidence_weighted"


def adaptive_vote(problem: Problem, ballot_calls: list[dict], seed: int) -> tuple[str, str | None]:
    rule = select_rule(problem)
    if rule == "ranked_pairs":
        # The agent's FINAL_ANSWER is always its top choice; the RANKING line orders the rest.
        ballots = [[call["answer"], *(o for o in call["ranking"] if o != call["answer"])]
                   for call in ballot_calls if call["answer"] is not None]
        return rule, ranked_pairs(ballots, problem.labels, seed)
    answers = [call["answer"] for call in ballot_calls]
    return rule, confidence_weighted(answers, [call["confidence"] for call in ballot_calls], seed)


def plurality_twin(name: str) -> str:
    return name.removesuffix(ADAPTIVE)


def call_plan(voting_6: bool) -> dict[str, tuple[list[str], list[str]]]:
    """Map condition to (all attributed calls, calls whose answers enter the vote).

    Every condition with more than one ballot also gets an adaptive twin. The twin uses the same
    calls and ballots, so plurality and adaptive voting differ only in how the ballots are counted.
    """
    first = [f"initial_{i}" for i in range(1, 4)]
    plan = {"single_agent": (first[:1], first[:1]), "voting_3": (first, first)}
    if voting_6:
        six = first + [f"initial_{i}" for i in range(4, 7)]
        plan["voting_6"] = (six, six)
    for strategy in DEBATES:
        revised = [f"{strategy}_{i}" for i in range(1, 4)]
        plan[strategy] = (first + revised, revised)
    plan.update({name + ADAPTIVE: entry for name, entry in list(plan.items()) if len(entry[1]) > 1})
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
            "ranking": extract_ranking(call["text"], problem.labels) if problem.choices else [],
            "confidence": None if problem.choices else extract_confidence(call["text"]),
        }
    tie_seed = derived_seed(seed, problem.dataset, problem.question_id, "tie")
    methods = {}
    for name, (ids, ballots) in plan.items():
        if name.endswith(ADAPTIVE):
            rule, answer = adaptive_vote(problem, [scored[cid] for cid in ballots], tie_seed)
        else:
            rule, answer = "plurality", plurality((scored[cid]["answer"] for cid in ballots), tie_seed)
        methods[name] = {
            "call_ids": ids, "ballot_ids": ballots, "voting_rule": rule, "answer": answer, "invalid": answer is None,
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
