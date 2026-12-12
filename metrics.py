"""Strict final-answer parsing, attributed costs, and paired question-level statistics."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal
from typing import Any

_NUMBER = re.compile(r"[+-]?(?:(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]*)?|\.[0-9]+)")
_MARKER = re.compile(r"\bFINAL_ANSWER(?:\*\*)?[ \t]*:", re.IGNORECASE)
_FINAL_LINE = re.compile(r"FINAL_ANSWER[ \t]*:[ \t]*(.+)", re.IGNORECASE)


def normalize_number(value: str) -> str | None:
    value = value.strip().replace("\N{MINUS SIGN}", "-")
    if not _NUMBER.fullmatch(value):
        return None
    number = Decimal(value.replace(",", ""))
    if number.is_zero():
        return "0"
    # Decimal.normalize() can round long coefficients in the current context.
    rendered = format(number, "f")
    return rendered.rstrip("0").rstrip(".") if "." in rendered else rendered


def normalize_label(value: str, valid_labels: Iterable[str]) -> str | None:
    label = value.strip().upper()
    return label if label and label in {item.strip().upper() for item in valid_labels} else None


def extract_answer(response: str, dataset: str, labels: Sequence[str] = ()) -> str | None:
    """Require one marked answer on the last nonblank line. Allow common bold markup."""
    if dataset not in {"gsm8k", "arc"}:
        raise ValueError(f"Unknown dataset {dataset!r}")
    if len(_MARKER.findall(response)) != 1:
        return None
    line = response.rstrip().splitlines()[-1].strip()
    # Accept bold around a whole line, marker, or answer, never inside a number.
    line = re.sub(r"^\*\*([^*]+)\*\*$", r"\1", line)
    line = re.sub(r"^\*\*(FINAL_ANSWER(?:[ \t]*:)?)\*\*", r"\1", line, flags=re.IGNORECASE)
    match = _FINAL_LINE.fullmatch(line)
    if match is None:
        return None
    value = re.sub(r"^\*\*([^*]+)\*\*$", r"\1", match[1].strip())
    return normalize_number(value) if dataset == "gsm8k" else normalize_label(value, labels)


_RANKING_LINE = re.compile(r"^[ \t*]*RANKING[ \t*]*:[ \t*]*(.*?)[ \t*]*$", re.IGNORECASE | re.MULTILINE)
_CONFIDENCE_LINE = re.compile(r"^[ \t*]*CONFIDENCE[ \t*]*:[ \t*]*(.*?)[ \t*]*$", re.IGNORECASE | re.MULTILINE)
_CONFIDENCE_VALUE = re.compile(r"([0-9]+(?:\.[0-9]+)?)[ \t]*%?")


def extract_ranking(response: str, labels: Sequence[str]) -> list[str]:
    """Read one line like 'RANKING: B > A > D > C'. Return [] if it is missing, repeated or malformed.

    A partial ranking is allowed: options the agent left out count as tied below the ranked ones.
    """
    lines = _RANKING_LINE.findall(response)
    if len(lines) != 1:
        return []
    tokens = [token for token in re.split(r"[\s>,;]+", lines[0]) if token]
    ranking = [normalize_label(token, labels) for token in tokens]
    if not ranking or None in ranking or len(set(ranking)) != len(ranking):
        return []
    return ranking


def extract_confidence(response: str) -> int | None:
    """Read one line like 'CONFIDENCE: 85' (0-100, an optional % sign). Return None if missing or invalid."""
    lines = _CONFIDENCE_LINE.findall(response)
    if len(lines) != 1:
        return None
    match = _CONFIDENCE_VALUE.fullmatch(lines[0])
    if match is None:
        return None
    value = Decimal(match[1])
    return int(value.to_integral_value()) if value <= 100 else None


def is_correct(answer: str | None, ground_truth: str) -> bool:
    """Inputs have already been normalized by the dataset-specific parser."""
    return answer is not None and answer == ground_truth


def ratio(numerator: int | float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def attributed_cost(calls: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    calls = list(calls)
    input_tokens = sum(call["input_tokens"] for call in calls)
    output_tokens = sum(call["output_tokens"] for call in calls)
    return {
        "num_calls": len(calls),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "attributed_seconds": math.fsum(call["inference_seconds"] for call in calls),
    }


def transition_flags(before: bool, after: bool) -> tuple[bool, bool]:
    return (not before and after, before and not after)


def transition_rates(before: Sequence[bool], after: Sequence[bool]) -> dict[str, Any]:
    """Condition correction on initially wrong cases and degradation on initially right cases."""
    transitions = [transition_flags(a, b) for a, b in zip(before, after, strict=True)]
    initially_correct = sum(before)
    initially_wrong = len(before) - initially_correct
    corrected = sum(item[0] for item in transitions)
    degraded = sum(item[1] for item in transitions)
    return {
        "initially_wrong": initially_wrong,
        "initially_correct": initially_correct,
        "wrong_to_correct": corrected,
        "correct_to_wrong": degraded,
        "correction_rate": ratio(corrected, initially_wrong),
        "degradation_rate": ratio(degraded, initially_correct),
    }


def paired_bootstrap(
    method: Mapping[str, bool],
    reference: Mapping[str, bool],
    iterations: int,
    seed: int,
) -> tuple[float, float, float]:
    """Percentile 95% CI for method minus reference accuracy, resampling paired IDs."""
    import numpy as np

    if not method or method.keys() != reference.keys():
        raise ValueError("Paired comparisons require the same nonempty set of question IDs")
    if iterations < 1:
        raise ValueError("Bootstrap iterations must be positive")
    ids = sorted(method)
    deltas = np.array([int(method[qid]) - int(reference[qid]) for qid in ids], dtype=np.int8)
    rng = np.random.default_rng(seed)
    means = np.empty(iterations, dtype=np.float64)
    # Each index represents one whole question, including both method outcomes.
    batch = max(1, min(1024, 1_000_000 // len(ids)))
    for start in range(0, iterations, batch):
        stop = min(start + batch, iterations)
        indices = rng.integers(len(ids), size=(stop - start, len(ids)))
        means[start:stop] = deltas[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(deltas.mean()), float(low), float(high)
