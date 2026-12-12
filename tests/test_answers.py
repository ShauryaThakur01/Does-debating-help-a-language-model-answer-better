"""Answer parsing and benchmark-label tests with synthetic questions only."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets_loader import parse_example
from metrics import (extract_answer, extract_confidence, extract_ranking, is_correct, normalize_label,
                     normalize_number)
from prompts import Problem, output_instruction


@pytest.mark.parametrize(("text", "expected"), [
    ("Reasoning.\nRANKING: B > A > D > C\nFINAL_ANSWER: B", ["B", "A", "D", "C"]),
    ("**RANKING:** b>a\nFINAL_ANSWER: B", ["B", "A"]),          # partial ranking, bold, lower case
    ("RANKING: B, A, D, C", ["B", "A", "D", "C"]),
    ("No ranking here.\nFINAL_ANSWER: B", []),
    ("RANKING: B > E > A", []),                                 # unknown label
    ("RANKING: B > B > A", []),                                 # repeated label
    ("RANKING: B (most likely) > A", []),
    ("RANKING: B > A\nRANKING: A > B", []),                     # ambiguous
])
def test_ranking_line(text, expected):
    assert extract_ranking(text, ["A", "B", "C", "D"]) == expected


@pytest.mark.parametrize(("text", "expected"), [
    ("CONFIDENCE: 85\nFINAL_ANSWER: 3", 85), ("**CONFIDENCE:** 70%", 70), ("confidence: 0", 0),
    ("CONFIDENCE: 100", 100), ("CONFIDENCE: 62.6", 63), ("CONFIDENCE: 101", None),
    ("CONFIDENCE: high", None), ("CONFIDENCE: -5", None), ("FINAL_ANSWER: 3", None),
    ("CONFIDENCE: 80\nCONFIDENCE: 90", None),
])
def test_confidence_line(text, expected):
    assert extract_confidence(text) == expected


def test_ballot_line_keeps_final_answer_parsing():
    assert extract_answer("Work.\nCONFIDENCE: 90\nFINAL_ANSWER: 42", "gsm8k") == "42"
    assert extract_answer("Work.\nRANKING: C > A > B\nFINAL_ANSWER: C", "arc", ["A", "B", "C"]) == "C"
    assert "CONFIDENCE:" in output_instruction(Problem("gsm8k", "q", "How many?"))
    mc = output_instruction(Problem("arc", "q", "Which?", (("A", "x"), ("B", "y"))))
    assert "RANKING:" in mc and mc.rstrip().endswith("A, B.")


@pytest.mark.parametrize(("raw", "expected"), [
    ("42", "42"), ("00042.000", "42"), (" -1,234.50 ", "-1234.5"),
    ("+.0050", "0.005"), ("−0.000", "0"), ("1,000,000", "1000000"),
    ("123456789012345678901234567890.00100", "123456789012345678901234567890.001"),
    ("1,00", None), ("1,2,345", None), ("1.2.3", None), ("NaN", None), ("1/2", None),
    ("1e3", None), ("", None), ("22 dollars", None), ("__import__('os')", None),
])
def test_numeric_normalization(raw, expected):
    assert normalize_number(raw) == expected


def test_match_uses_only_marked_final_answer():
    example = parse_example("gsm8k", 7, {"question": "Synthetic arithmetic?", "answer": "work #### -2,001.50"})
    assert example.ground_truth == "-2001.5"
    right = extract_answer("I considered 40.\n**FINAL_ANSWER:** -2001.500\n", "gsm8k")
    wrong = extract_answer("I considered -2001.5.\nfinal_answer: 40", "gsm8k")
    assert is_correct(right, example.ground_truth)
    assert not is_correct(wrong, example.ground_truth)
    assert not is_correct(None, example.ground_truth)


@pytest.mark.parametrize("raw", [
    "", "It is 42.", "FINAL_ANSWER: ", "FINAL_ANSWER: 1 or 2", "FINAL_ANSWER: 1\nFINAL_ANSWER: 2",
    "FINAL_ANSWER: 1\nMore discussion.", "FINAL_ANSWER: 42,000,12", "FINAL_ANSWER: 4 + 2",
    "FINAL_ANSWER: 6 FINAL_ANSWER: 7", "Answer: 2\nFINAL_ANSWER: unknown", "FINAL_ANSWER: 1**2**",
])
def test_invalid_outputs(raw):
    assert extract_answer(raw, "gsm8k") is None


@pytest.mark.parametrize(("labels", "key", "good", "bad"), [
    (["D", "B", "A"], "b", " b ", "2"),
    (["3", "1", "2"], "1", "1", "A"),
])
def test_arc_uses_source_labels_and_order(labels, key, good, bad):
    row = {"id": "test-item", "question": "Which option?", "answerKey": key,
           "choices": {"label": labels, "text": ["first", "second", "third"]}}
    ex = parse_example("arc", 0, row)
    assert ex.problem.labels == tuple(labels)
    assert normalize_label(good, labels) == key.upper()
    assert is_correct(extract_answer(f"Explanation.\nFINAL_ANSWER: {good}", "arc", labels), ex.ground_truth)
    assert extract_answer(f"FINAL_ANSWER: {bad}", "arc", labels) is None
    assert extract_answer("FINAL_ANSWER: B or A", "arc", labels) is None
    assert not is_correct(normalize_label(labels[0], labels), ex.ground_truth)


def test_nonexistent_reference_is_rejected():
    row = {"id": "x", "question": "Which?", "answerKey": "A", "choices": {"label": ["1"], "text": ["blue"]}}
    with pytest.raises(ValueError, match="reference"):
        parse_example("arc", 0, row)
    with pytest.raises(ValueError, match="reference"):
        parse_example("gsm8k", 0, {"question": "How many?", "answer": "Only reasoning: 42"})
