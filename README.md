# Does debating help a language model answer better?

This project tests whether three language-model agents can answer reasoning questions more accurately by reading and revising one another’s work. We compare debate with a single answer and with a vote among independent answers. We also measure how often debate fixes a mistake, how often it overturns a correct answer, and how much extra time and text it uses.

## What we test

We use held-out questions from two benchmarks. **GSM8K** contains grade-school math word problems with numerical answers. **ARC-Challenge** contains multiple-choice science questions. The runner draws a repeatable sample from each benchmark’s test split using a random seed. Every method in a run gets the same questions. The reference answers are used after generation to score the results.

A run loads one local language model, such as Qwen or Gemma. In this experiment, an **agent** is one participant with its own initial response and conversation history. Each initial response comes from a separate call to the same model with a different sampling seed.

## How the methods work

```mermaid
flowchart TD
    Q["One test question"] --> I["Six independently generated answers"]
    I -->|"First answer"| S["Single agent"]
    I -->|"First three answers"| T["Shared starting answers"]
    I -->|"All six answers"| V6["Vote among six answers"]
    T --> V3["Vote among three answers"]
    T --> D1["Standard debate<br/>Three agents revise once, then vote"]
    T --> D2["Critical debate<br/>Three agents check for errors, revise once, then vote"]
```

| Method | How it chooses an answer | Model calls counted per question |
|---|---|---:|
| Single agent | Uses the first response. | 1 |
| Voting‑3 | Picks the most frequent valid answer among the first three independent responses. | 3 |
| Voting‑6 | Picks the most frequent valid answer among all six independent responses. | 6 |
| Standard debate | Each of three agents reads the other two initial responses, considers their reasoning, and revises once. The three revised answers are put to a vote. | 6 |
| Critical debate | Starts from the same three responses. Each agent explicitly checks for errors, revises once, and explains why it kept or changed its answer. The three revised answers are put to a vote. | 6 |
| Adaptive twins (`voting_3_adaptive`, `voting_6_adaptive`, `debate_standard_adaptive`, `debate_critical_adaptive`) | Same calls and ballots as the method they are named after, counted with the voting rule the selector picks (below). | same as twin |

### Adaptive voting

Plurality counts only each agent's top answer. The adaptive twins also use a second line that every response gives just before `FINAL_ANSWER`. A rule-based selector picks the voting method from the answer format of the question:

- **Multiple choice (ARC): Ranked Pairs.** Each agent adds `RANKING: B > A > D > C`. Its `FINAL_ANSWER` is always its top choice. Ranked Pairs compares every pair of options by how many agents prefer one over the other, then locks the strongest majorities first while skipping any that would create a cycle. If one option beats every other option head-to-head (a Condorcet winner), it always wins, even when plurality would pick something else because similar options split the vote ([Zhao et al., 2024](https://arxiv.org/abs/2410.15168)). A missing or malformed ranking leaves only the top choice on that ballot.
- **Numeric answers (GSM8K): confidence-weighted voting.** Each agent adds `CONFIDENCE: 0–100`. Each valid answer counts with its agent's confidence instead of 1, so one confident agent can outweigh two unsure agents who agree. This is a simple linear form of confidence-informed self-consistency ([Taubenfeld et al., 2025](https://aclanthology.org/2025.findings-acl.1030)). A missing confidence counts as 50. If every valid answer has confidence 0, the vote falls back to plurality.

Both rules ignore invalid answers and break exact ties with the same seeded random choice as plurality. The adaptive twins make no extra model calls, so `statistical_comparisons.csv` compares each twin directly with its plurality method on the same ballots. Runs made before this change (schema version 1) have no ranking or confidence lines and cannot be evaluated with this version.

During debate, each agent sees its own initial response and both peers’ initial answers and reasoning. Each strategy runs its own revision round. Voting ignores invalid answers and uses a repeatable random choice to break ties. If every answer is invalid, the group’s answer counts as incorrect.

The runner generates each shared response once. When reporting the cost of a method, it counts every call that method would need on its own. Each debate method includes three initial calls and three revision calls.

## What we expect to learn

- **Does voting help?** Voting may improve on the single answer when independent responses make different mistakes.
- **Does revision help?** Comparing debate with Voting‑3 shows what changes when the same three starting answers go through a revision round. Revisions may catch mistakes or cause agents to adopt a peer’s wrong answer.
- **Is debate worth the extra work?** Comparing debate with Voting‑6 tests two ways of spending six calls. Debate prompts include peer reasoning, so the methods can use different amounts of text even with the same call count.
- **Does asking agents to check for errors help?** Comparing critical and standard debate shows how the revision instructions affect accuracy, corrections, and newly introduced mistakes.

These are hypotheses. The direction and size of each effect come from the recorded experiment.

## How we measure results

| Metric | What it tells you |
|---|---|
| **Accuracy** | The share of test questions the method answered correctly. Missing or invalid final answers count as wrong. |
| **Correction rate** | Among questions the reference method got wrong, the share this method got right. |
| **Degradation rate** | Among questions the reference method got right, the share this method got wrong. |
| **Invalid answer rate** | The share of final answers that were missing, malformed, or ambiguous. The summary also reports the invalid rate for individual model calls. |
| **Token use** | How many pieces of text the model read and generated, reported as totals and averages per question. Tokens per correct answer shows how much text the method used for each correct result it produced. |
| **Inference time** | Model generation time, including all calls counted for the method. Setup and model loading are tracked separately in the overall run time. |
| **Accuracy difference and 95% confidence interval** | How far one method is ahead or behind, with an estimate of uncertainty. The calculation repeatedly resamples questions and keeps both methods’ answers paired on each question. An interval that includes zero leaves the direction uncertain. |

The single agent is the main reference for correction and degradation. Debate is also compared with Voting‑3, and the evaluation tracks how often each debate agent’s own answer goes from wrong to right or right to wrong. Rates with no eligible questions show up as `N/A`.

For example, if Voting‑3 misses 20 questions and debate gets 5 of those right, debate’s correction rate against Voting‑3 is 25%. Its overall accuracy also depends on how many of Voting‑3’s correct answers it loses.

## Where to start

- [Run guide](llm-debate-study/RUN_GUIDE.md) covers setup, local checkpoints, and a five-question pilot.
- [Experiment runner](llm-debate-study/run_experiment.py) generates answers and saves them in `generations.jsonl`.
- [Evaluation script](llm-debate-study/evaluate.py) reads the saved answers and produces `summary.csv`, question-level results, agent transitions, paired comparisons, and plots.

Start with `summary.csv` for the overall comparison. Use `question_results.csv` and `answer_transitions.csv` to see which answers changed, then look up the same question ID in `generations.jsonl` to read the agents’ reasoning.
