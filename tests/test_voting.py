"""Voting and shared-call protocol tests, without a model backend."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets_loader import Example
from prompts import Problem, REVISION_INSTRUCTIONS, initial_messages, output_instruction
from strategies import DEBATES, generate_calls, plurality, score_calls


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
