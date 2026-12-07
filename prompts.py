"""The only strategy-dependent prompt text is the revision instruction."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Problem:
    dataset: str
    question_id: str
    question: str
    choices: tuple[tuple[str, str], ...] = ()

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(label for label, _ in self.choices)


Message = dict[str, str]

REVISION_INSTRUCTIONS = {
    "debate_standard": (
        "Consider the other participants' answers and reasoning. Decide whether to "
        "keep or revise your answer and briefly explain your conclusion."
    ),
    "debate_critical": (
        "Critically check each participant's reasoning, including your own. Look for "
        "logical or mathematical errors, verify relevant calculations or factual claims, "
        "and briefly explain why keeping or revising your answer is justified."
    ),
}


def output_instruction(problem: Problem) -> str:
    if problem.dataset == "gsm8k":
        answer_type = "one signed or unsigned number in ordinary decimal notation, without units"
    else:
        answer_type = "exactly one of these choice labels: " + ", ".join(problem.labels)
    return (
        "Give a short explanation, then end with a separate line of the form "
        f"FINAL_ANSWER: <answer>. Replace <answer> with {answer_type}."
    )


def initial_messages(problem: Problem) -> list[Message]:
    question = problem.question
    if problem.choices:
        question += "\n\nChoices:\n" + "\n".join(f"{key}. {text}" for key, text in problem.choices)
    return [{"role": "user", "content": f"{question}\n\n{output_instruction(problem)}"}]


def revision_messages(
    problem: Problem, initial_texts: Sequence[str], agent: int, strategy: str
) -> list[Message]:
    if len(initial_texts) != 3 or agent not in range(3):
        raise ValueError("A revision needs exactly three initial responses and a valid agent index")
    peers = "\n\n".join(
        f"Participant {i + 1}'s initial response:\n{text}"
        for i, text in enumerate(initial_texts) if i != agent
    )
    return [
        *initial_messages(problem),
        {"role": "assistant", "content": initial_texts[agent]},
        {"role": "user", "content": f"{peers}\n\n{REVISION_INSTRUCTIONS[strategy]}\n\n{output_instruction(problem)}"},
    ]
