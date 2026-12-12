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
    # The extra line feeds the adaptive vote: a full ranking for multiple choice, a confidence otherwise.
    # FINAL_ANSWER stays on the last line, so plurality voting reads exactly what it read before.
    if problem.choices:
        labels = ", ".join(problem.labels)
        answer_type = "exactly one of these choice labels: " + labels
        ballot_line = (
            "Then write a separate line of the form RANKING: <labels>, listing every choice label "
            f"({labels}) from most to least likely to be correct, separated by >."
        )
    else:
        answer_type = "one signed or unsigned number in ordinary decimal notation, without units"
        ballot_line = (
            "Then write a separate line of the form CONFIDENCE: <c>, where <c> is a whole number "
            "from 0 to 100 saying how sure you are that your answer is correct."
        )
    return (
        f"Give a short explanation. {ballot_line} End with a separate line of the form "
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
