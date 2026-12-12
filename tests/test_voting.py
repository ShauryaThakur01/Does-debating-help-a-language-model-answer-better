"""Voting and shared-call protocol tests, without a model backend."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets_loader import Example
from prompts import Problem, REVISION_INSTRUCTIONS, initial_messages, output_instruction
from strategies import (DEBATES, confidence_weighted, generate_calls, plurality, ranked_pairs, score_calls,
                        select_rule)


def test_ranked_pairs_elects_the_condorcet_winner_plurality_misses():
    # 4: U>B>P, 3: P>B>U, 2: B>P>U. Plurality picks U, but B beats U 5-4 and P 6-3.
    ballots = 4 * [["U", "B", "P"]] + 3 * [["P", "B", "U"]] + 2 * [["B", "P", "U"]]
    assert plurality([b[0] for b in ballots], 0) == "U"
    assert {ranked_pairs(ballots, "UBP", seed) for seed in range(16)} == {"B"}


def test_ranked_pairs_with_top_choices_only_matches_plurality():
    tops = [["C"], ["A"], ["C"], ["B"]]
    assert ranked_pairs(tops, "ABCD", 3) == plurality(["C", "A", "C", "B"], 3) == "C"


def test_ranked_pairs_breaks_a_condorcet_cycle_repeatably():
    cycle = [["A", "B", "C"], ["B", "C", "A"], ["C", "A", "B"]]
    winners = {ranked_pairs(cycle, "ABC", seed) for seed in range(32)}
    assert winners == {"A", "B", "C"}  # Every pair is 2-1, so only the seeded tie-break decides.
    assert all(ranked_pairs(cycle, "ABC", s) == ranked_pairs(cycle[::-1], "ABC", s) for s in range(32))


def test_ranked_pairs_without_ballots():
    assert ranked_pairs([], "ABCD", 1) is None
    assert ranked_pairs([[], []], "ABCD", 1) is None


def test_confidence_weighted_vote():
    # One confident agent outweighs two unsure agents: 95 > 30 + 30.
    assert confidence_weighted(["7", "8", "8"], [95, 30, 30], 1) == "7"
    assert plurality(["7", "8", "8"], 1) == "8"
    # Missing confidence weighs 50; invalid answers are ignored.
    assert confidence_weighted(["7", "8", None], [None, 40, 100], 1) == "7"
    assert confidence_weighted([None, None], [90, 90], 1) is None
    # All-zero confidence falls back to plurality.
    assert confidence_weighted(["1", "2", "2"], [0, 0, 0], 1) == "2"


def test_selector_uses_answer_format():
    assert select_rule(Problem("arc", "q", "Which?", (("A", "x"), ("B", "y")))) == "ranked_pairs"
    assert select_rule(Problem("gsm8k", "q", "How many?")) == "confidence_weighted"


class ScriptedGenerator:
    """Returns fixed texts in request order."""

    def __init__(self, texts):
        self.texts = iter(texts)

    def generate(self, messages, seed):
        return {"text": next(self.texts), "seed": seed, "input_tokens": 1, "output_tokens": 1,
                "inference_seconds": 0.1}


def test_adaptive_methods_on_multiple_choice():
    problem = Problem("arc", "mc-1", "Which?", tuple((key, key.lower()) for key in "ABCD"))
    # Tops split A/C/D (a plurality tie); everyone ranks B second, so B wins every pairwise contest.
    initial = ["RANKING: A > B > C > D\nFINAL_ANSWER: A", "RANKING: C > B > A > D\nFINAL_ANSWER: C",
               "**RANKING:** D > B > A > C\nFINAL_ANSWER: D"]
    revised = ["RANKING: B > A > C > D\nFINAL_ANSWER: B"] * 3
    calls = generate_calls(ScriptedGenerator(initial + revised * 2), problem, 5, False)
    scored, methods, _ = score_calls(Example(problem, "B"), calls, 5, False)
    assert scored["initial_3"]["ranking"] == ["D", "B", "A", "C"]
    assert methods["voting_3"]["answer"] in {"A", "C", "D"}
    assert methods["voting_3_adaptive"]["answer"] == "B"
    assert methods["voting_3_adaptive"]["voting_rule"] == "ranked_pairs"
    assert methods["voting_3_adaptive"]["num_calls"] == methods["voting_3"]["num_calls"]
    assert all(methods[f"{d}_adaptive"]["answer"] == "B" for d in DEBATES)


def test_adaptive_methods_on_numeric_answers():
    problem = Problem("gsm8k", "num-1", "How many?")
    initial = ["CONFIDENCE: 95\nFINAL_ANSWER: 12", "CONFIDENCE: 20\nFINAL_ANSWER: 10",
               "CONFIDENCE: 25%\nFINAL_ANSWER: 10"]
    calls = generate_calls(ScriptedGenerator(initial + initial * 2), problem, 5, False)
    scored, methods, _ = score_calls(Example(problem, "12"), calls, 5, False)
    assert [scored[f"initial_{i}"]["confidence"] for i in range(1, 4)] == [95, 20, 25]
    assert methods["voting_3"]["answer"] == "10" and not methods["voting_3"]["correct"]
    assert methods["voting_3_adaptive"]["answer"] == "12" and methods["voting_3_adaptive"]["correct"]
    assert methods["voting_3_adaptive"]["voting_rule"] == "confidence_weighted"


def test_seeded_ties_are_order_independent():
    tied = ["7", "8", "7", "8", None]
    answer = plurality(tied, 42)
    assert answer in {"7", "8"}
    assert plurality(reversed(tied), 42) == answer
    assert {plurality(tied, seed) for seed in range(32)} == {"7", "8"}


def test_plurality_and_invalid_ballots():
    assert plurality(["1", "1", "2", "3", None], 3) == "1"
    assert plurality([None, "A", None], 5) == "A"
    assert plurality([None, None, None], 5) is None


class RecordingGenerator:
    def __init__(self):
        self.requests = []

    def generate(self, messages, seed):
        self.requests.append((messages, seed))
        index = len(self.requests)
        return {
            "text": f"  Unique explanation #{index}.\n\nFINAL_ANSWER: {index}\n",
            "seed": seed, "input_tokens": index * 10, "output_tokens": index,
            "inference_seconds": index / 4,
        }


@pytest.mark.parametrize("six", [True, False])
def test_shared_initials_and_isolated_histories(six):
    backend = RecordingGenerator()
    problem = Problem("gsm8k", "synthetic-1", "How many pairs?")
    example = Example(problem, "1000022")
    calls = generate_calls(backend, problem, 42, six)
    initial_count = 6 if six else 3
    assert len(backend.requests) == len(calls) == initial_count + 6
    assert all(messages == initial_messages(problem) for messages, _ in backend.requests[:initial_count])
    assert len({seed for _, seed in backend.requests[:initial_count]}) == initial_count
    assert all(example.ground_truth not in m["content"] for messages, _ in backend.requests for m in messages)

    variants = {}
    for method in DEBATES:
        for agent in range(1, 4):
            cid = f"{method}_{agent}"
            # The output marker identifies the exact request issued to the mock.
            index = int(calls[cid]["text"].split("FINAL_ANSWER: ")[1])
            messages, seed = backend.requests[index - 1]
            assert [m["role"] for m in messages] == ["user", "assistant", "user"]
            assert messages[0] == initial_messages(problem)[0]
            assert messages[1]["content"] == calls[f"initial_{agent}"]["text"]
            peers = "\n\n".join(f"Participant {i}'s initial response:\n{calls[f'initial_{i}']['text']}"
                                for i in range(1, 4) if i != agent)
            assert messages[2]["content"] == (
                f"{peers}\n\n{REVISION_INSTRUCTIONS[method]}\n\n{output_instruction(problem)}"
            )
            neutral_text = messages[2]["content"].replace(REVISION_INSTRUCTIONS[method], "<instruction>")
            variants[method, agent] = (neutral_text, seed)
    for agent in range(1, 4):
        assert variants[DEBATES[0], agent] == variants[DEBATES[1], agent]

    scored, methods, tie_seed = score_calls(example, calls, 42, six)
    first = ["initial_1", "initial_2", "initial_3"]
    assert methods["single_agent"]["call_ids"] == first[:1]
    assert methods["single_agent"]["answer"] == scored["initial_1"]["answer"]
    assert methods["voting_3"]["call_ids"] == first
    assert methods["voting_3"]["answer"] == plurality(["1", "2", "3"], tie_seed)
    assert ("voting_6" in methods) == six
    if six:
        assert methods["voting_6"]["call_ids"] == [f"initial_{i}" for i in range(1, 7)]
    for method in DEBATES:
        assert methods[method]["call_ids"] == first + [f"{method}_{i}" for i in range(1, 4)]
        assert methods[method]["num_calls"] == 6
        assert methods[method]["ballot_ids"] == [f"{method}_{i}" for i in range(1, 4)]


def test_all_invalid_group_is_incorrect():
    p = Problem("gsm8k", "item", "How many?")
    calls = generate_calls(RecordingGenerator(), p, 12, True)
    for call in calls.values():
        call["text"] = "Could be two things."
    scored, methods, _ = score_calls(Example(p, "2"), calls, 12, True)
    assert all(call["invalid"] and not call["correct"] for call in scored.values())
    assert all(m["answer"] is None and m["invalid"] and not m["correct"] for m in methods.values())
