# Running and evaluating the LLM debate study

Run **one experiment per model and dataset**. A single invocation of `run_experiment.py` generates the independent answers, runs both debate strategies, and records the votes. Then run `evaluate.py` on that output directory to create the tables and plots. Evaluation reads the saved answers and requires no model inference.

## 1. Set up the Python environment

The project targets **Python 3.11 on Linux**. On a Windows machine, use a WSL2 Linux terminal for the commands below. The checkpoint writer uses Linux directory locking through `fcntl`. From WSL, your project is at the following path.

```bash
cd /mnt/c/Users/shaur/Desktop/TDDE13_Project/llm-debate-study
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On native Linux, change the first command to the location of your checkout. In each new terminal, return to the project directory and activate the environment. You can check whether this Python environment can see your GPU before starting a long run.

```bash
python -c "import torch; print('PyTorch', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU count:', torch.cuda.device_count())"
python run_experiment.py --help
python evaluate.py --help
```

## 2. Point the runner at your downloaded Qwen or Gemma

Set each variable to the **directory containing that checkpoint's `config.json`**. These paths are examples. Substitute the actual directories on your machine, and keep the quotes if a path contains spaces.

```bash
QWEN_DIR="/mnt/c/Users/shaur/models/Qwen3-4B-Instruct-2507"
GEMMA_DIR="/mnt/c/Users/shaur/models/gemma-2-2b-it"
```

| What you downloaded | What to pass to `--model` |
|---|---|
| A Transformers model directory | The directory with `config.json`, tokenizer files, a chat template, and model weights. For sharded weights, keep the index and all shards together. |
| A Hugging Face Hub cache snapshot | The specific `models--…/snapshots/<commit>` directory containing `config.json`. Keep the cache's linked weight files accessible. A Windows cache can be reached from WSL under `/mnt/c/Users/shaur/.cache/huggingface/hub/` if you used the default location. |
| A Hub model ID | A value such as `Qwen/Qwen3-4B-Instruct-2507`. Transformers resolves the ID and can fetch missing files. An explicit local path gives you control over which downloaded copy is used. |
| An Ollama model tag or a standalone GGUF file | This backend requires a Transformers-format checkpoint. Obtain that distribution of the instruction-tuned model to use it here. |

For **Gemma**, choose an instruction-tuned checkpoint supported by Transformers' `AutoModelForCausalLM` with a tokenizer chat template. The directory named above illustrates a text-only Gemma 2 IT checkpoint. Check the format of your particular download, especially if it is a multimodal variant that requires a different model loader.

### What happens when the experiment starts

1. The runner selects the dataset sample or reads an existing sample file. It saves the selected questions and reference answers to the run directory.
2. `model_backend.py` loads **one model instance** with `AutoModelForCausalLM.from_pretrained` and its matching tokenizer with `AutoTokenizer.from_pretrained`. All agents use that instance. Their messages are constructed separately for each generation.
3. With CUDA available, the backend uses `device_map="auto"` and selects BF16 when supported by the visible GPUs, otherwise FP16. With CPU fallback it uses FP32 and logs a warning about speed.
4. For each request, the tokenizer applies the checkpoint's chat template and adds the assistant generation prompt. The model samples under `torch.inference_mode()`. The runner counts prompt and output token IDs separately and times the generation call with CUDA synchronization where applicable.

The default model is `Qwen/Qwen3-4B-Instruct-2507`. The default sampling settings are temperature `0.7`, top-p `0.9`, top-k `50`, and `512` maximum new tokens **per call**, including revisions. The corresponding options are `--temperature`, `--top-p`, `--top-k`, and `--max-new-tokens`.

## 3. Run a five-question pilot

Start with your local Qwen checkpoint. Keep the two shell variables defined when running subsequent examples.

```bash
QWEN_PILOT="runs/qwen_gsm8k_5"
python run_experiment.py \
  --dataset gsm8k --num-questions 5 --seed 42 \
  --model "$QWEN_DIR" --output-dir "$QWEN_PILOT"
python evaluate.py --run-dir "$QWEN_PILOT"
```

A local model covers the weights and tokenizer. The first run may still download the **dataset** from Hugging Face. GSM8K uses `openai/gsm8k`, configuration `main`, test split. ARC uses `allenai/ai2_arc`, configuration `ARC-Challenge`, test split. For an offline generation run, install the dependencies in advance and use a complete local checkpoint plus a previously saved `dataset_sample.json` as shown below.

To run **Gemma on the exact same five questions**, reuse the Qwen pilot's sample and write to a separate directory. Keep the same seed and decoding settings for the comparison.

```bash
GEMMA_PILOT="runs/gemma_gsm8k_5"
python run_experiment.py \
  --dataset gsm8k --num-questions 5 --seed 42 \
  --model "$GEMMA_DIR" \
  --sample-file "$QWEN_PILOT/dataset_sample.json" \
  --output-dir "$GEMMA_PILOT"
python evaluate.py --run-dir "$GEMMA_PILOT"
```

With `--sample-file`, `--dataset` and `--num-questions` must match the saved sample. The file fixes the questions and their order. The run seed still controls generation and vote tie-breaking. Each model produces its own initial responses and revisions.

## 4. How generation, voting, and debate work

For each question, the runner first asks the model to solve it independently six times, using the same prompt and distinct reproducible seeds. Call these initial responses I1 through I6. Only I1 through I3 participate in debate.

| Condition | How the final answer is chosen | Calls attributed per question |
|---|---|---:|
| `single_agent` | Use I1's extracted answer. | 1 |
| `voting_3` | Vote on I1, I2, and I3. | 3 |
| `voting_6` | Vote on I1 through I6. | 6 |
| `debate_standard` | Each of agents 1–3 revises once after reading the two peers. Vote on the three revised answers. | 6 |
| `debate_critical` | Start again from I1–I3. Each agent critically checks the reasoning and revises once. Vote on these three revisions. | 6 |

**What an agent sees.** Agent 2, for example, gets the original question as a user message, its own exact I2 response as the assistant message, then I1 and I3 in full with the revision instruction. Standard debate asks it to consider the peers' reasoning and explain its conclusion. Critical debate asks it to identify logical or mathematical errors, verify relevant calculations or claims, and justify keeping or changing its answer. Both variants use the same per-agent revision seeds and decoding settings. Every revision uses only those initial messages and its strategy instruction. Plurality voting determines the group answer after one round, and the reference answer enters during scoring.

**What counts as a vote.** The parser reads a single marked final answer on the last nonblank line, such as `FINAL_ANSWER: 42` or `FINAL_ANSWER: B`. For GSM8K it normalizes numeric equivalents such as `1,200.0` and `1200`. For ARC it checks the actual labels on that question, including numeric labels when present. A missing, malformed, or ambiguous final answer is invalid. The most frequent valid answer wins. A tie is resolved using a reproducible question-specific seed shared across methods. If all ballots are invalid, the group output is invalid and scores as incorrect.

**How many generations actually run.** The six independent answers, three standard revisions, and three critical revisions add up to **12 distinct generations per question**. A complete five-question pilot therefore records 60 distinct generations. The method budgets in the table add up to 22 calls per question because initial answers are credited to every method that uses them. To omit the six-sample voting baseline, add `--no-voting-6` when starting a new run. The remaining four conditions require nine distinct calls per question.

## 5. Run the full experiments or resume an interruption

```bash
python run_experiment.py \
  --dataset gsm8k --num-questions 100 --seed 42 \
  --model "$QWEN_DIR" --output-dir runs/qwen_gsm8k_100
python evaluate.py --run-dir runs/qwen_gsm8k_100

python run_experiment.py \
  --dataset arc --num-questions 60 --seed 42 \
  --model "$QWEN_DIR" --output-dir runs/qwen_arc_60
python evaluate.py --run-dir runs/qwen_arc_60
```

For a full Gemma comparison, repeat each generation command with `--model "$GEMMA_DIR"`, a new output directory, and `--sample-file` pointing to the matching full Qwen run's `dataset_sample.json`. Use the pilot to check loading, output parsing, and resource requirements. If you develop or tune prompts, use separate development questions and freeze the prompts before evaluating the test split.

To **resume**, repeat the original generation command and append `--resume`, as in this Qwen pilot example.

```bash
python run_experiment.py \
  --dataset gsm8k --num-questions 5 --seed 42 \
  --model "$QWEN_DIR" --output-dir "$QWEN_PILOT" --resume
```

The runner commits a question only after every required call finishes. Resume validates the configuration, saved sample, and committed records, skips complete questions, and restarts any unfinished question. Use the same model path and settings. Changed settings belong in a new run directory. Evaluation requires a complete run.

## 6. Inspect individual answers

Each line of `generations.jsonl` contains one whole question. The following example prints the **first recorded question**, the three participating agents' original reasoning and revisions, and each method's final decision. Independent samples 4–6 are also available as `initial_4` through `initial_6` when six-sample voting is enabled.

```bash
python - "$QWEN_PILOT" <<'PY'
import json
import sys
from pathlib import Path

with (Path(sys.argv[1]) / "generations.jsonl").open(encoding="utf-8") as stream:
    record = json.loads(next(stream))

print(record["question_id"], record["question"])
for label, text in record["choices"]:
    print(label, text)
print("Reference answer:", record["ground_truth"])
for agent in range(1, 4):
    for stage in ("initial", "debate_standard", "debate_critical"):
        call_id = f"{stage}_{agent}"
        call = record["calls"][call_id]
        print(f"\n{call_id} | parsed={call['answer']} | correct={call['correct']}")
        print(call["text"])
print()
for method, result in record["methods"].items():
    print(method, result["ballot_ids"], "=>", result["answer"], "correct:", result["correct"])
PY
```

## 7. Evaluate and interpret the results

You can repeat evaluation with a different bootstrap seed or number of resamples. This rewrites the evaluation tables and plots in the run directory from the same recorded generations. The defaults are shown below.

```bash
python evaluate.py --run-dir "$QWEN_PILOT" \
  --bootstrap-iterations 10000 --bootstrap-seed 2024
```

| File in the run directory | What to use it for |
|---|---|
| `config.json` | Check the model, decoding parameters, selected IDs, session metadata, completion status, and experiment wall time. |
| `dataset_sample.json` | Inspect or reuse the exact questions, choices, and normalized ground truth. |
| `generations.jsonl` | Read model text, seeds, parsed answers, actual token counts, per-call latency, votes, and attributed costs. |
| `summary.csv` | Compare methods across all selected questions. There is one row per method. |
| `question_results.csv` | Compare answers on the same question ID across methods, including ballots and group correction/degradation flags. |
| `answer_transitions.csv` | Follow each debate agent from its initial answer to its revision, including wrong-to-correct and correct-to-wrong flags. |
| `statistical_comparisons.csv` | Read paired accuracy differences and their 95% bootstrap intervals for each method/reference comparison. |

### Does debate improve accuracy?

Start with `n_questions`, `n_correct`, `accuracy_percent`, and `invalid_rate` in `summary.csv`. Every selected question stays in the denominator. An invalid final answer counts as incorrect. The group-level `invalid_rate` measures invalid final decisions. The separate `invalid_generation_rate` counts invalid individual calls attributed to the method, including initial calls reused by debate.

Read each debate row against three baselines.

- **Against `single_agent`**, the difference measures the gain or loss over one independent answer.
- **Against `voting_3`**, both methods start with exactly the same three responses. The difference measures what the revision round changed at the group level.
- **Against `voting_6`**, both methods have six attributed calls. The comparison asks whether spending the extra three calls on revisions helped more than spending them on independent samples.

In `statistical_comparisons.csv`, the sign is **method accuracy minus reference accuracy**. A difference of `0.05` means five percentage points. The bootstrap resamples question IDs and keeps the two outcomes for each question paired. An interval wholly above zero favors the method. An interval wholly below zero favors the reference. An interval including zero leaves the direction uncertain. Treat a five-question pilot as an operational check. A narrow or zero-width pilot interval can arise simply because all five observed differences agree.

The CSV provides each strategy's comparisons against the baselines. To ask **whether critical debate outperformed standard debate directly**, use the same paired bootstrap on the recorded outcomes for those two methods. This example prints the difference in percentage points.

```bash
python - "$QWEN_PILOT" <<'PY'
import csv
import sys
from pathlib import Path
from metrics import paired_bootstrap

scores = {"debate_critical": {}, "debate_standard": {}}
with (Path(sys.argv[1]) / "question_results.csv").open(encoding="utf-8", newline="") as stream:
    for row in csv.DictReader(stream):
        if row["method"] in scores:
            scores[row["method"]][row["question_id"]] = row["correct"] == "True"

delta, low, high = paired_bootstrap(scores["debate_critical"], scores["debate_standard"],
                                    iterations=10000, seed=2024)
print(f"Critical minus standard: {100*delta:+.1f} pp (95% CI {100*low:+.1f} to {100*high:+.1f} pp)")
PY
```

### Which answers improved or got worse?

| Metric in `summary.csv` | Interpretation |
|---|---|
| `correction_rate_vs_single` | Among questions the single agent missed, the fraction this method answered correctly. |
| `degradation_rate_vs_single` | Among questions the single agent got right, the fraction this method missed. |
| `correction_rate_vs_voting3` / `degradation_rate_vs_voting3` | The same two conditional rates for a debate strategy, using the original three-way vote as the reference. |
| `agent_1_correction_rate`, `agent_1_degradation_rate`, etc. | How often that individual agent moved from wrong to correct or correct to wrong among its eligible initial responses. The `pooled_agents_` columns combine the three agents. |

For voting methods, a correction means the **group decision** was correct where I1 was wrong. I1 itself never revised. For debate, use `answer_transitions.csv` to distinguish an individual's revision from a change in the group vote. To inspect a harmful debate outcome, filter `question_results.csv` for a debate method with `degraded_vs_voting3=True`, then find that question ID in the transition file and the raw generation log. CSVs use `N/A` for an inapplicable metric or a zero denominator.

### Was the accuracy change worth the cost?

Compare `calls_per_question`, `avg_input_tokens`, `avg_output_tokens`, `avg_total_tokens`, and `avg_time_per_question_seconds` alongside accuracy. These are **full attributed costs**. Each debate method includes its three initial calls plus its own three revisions. Debate prompts include peer reasoning, so six-sample voting and debate can consume substantially different numbers of tokens.

- `tokens_per_correct_answer` divides total attributed tokens by the number of correct group outputs. Lower values mean fewer tokens spent per correct answer on this sample.
- `total_attributed_seconds` sums generation latency for one method. `total_experiment_wall_seconds` measures the entire run, including setup and gaps between resumed sessions. The wall time is repeated in each row. Adding method totals double-counts the shared calls.
- `accuracy_comparison.png` shows accuracy by call budget. `average_tokens.png` splits input and output consumption. `average_inference_time.png` shows measured latency. `accuracy_vs_tokens.png` places accuracy against mean tokens per question. `correction_degradation.png` shows group changes against the single-agent and voting-3 references.

For a Qwen/Gemma comparison, report the model identifier, sample, and hardware alongside the results. Token counts are specific to each model's tokenizer. The bootstrap intervals in each run compare methods **within that model**. A cross-model interval requires pairing the same method's Qwen and Gemma outcomes by question ID across the two runs.

## Troubleshooting

| Symptom | What to check |
|---|---|
| Model files cannot be found, or a local run tries to resolve a Hub ID | Check that the quoted path exists inside the Linux environment and points to the directory containing `config.json`. In WSL use `/mnt/c/…` for files on the Windows C drive. |
| Missing chat template or unrecognized architecture | Check the checkpoint format, instruction-tuned variant, tokenizer files, and compatibility with `AutoModelForCausalLM`. The backend disables custom remote model code. |
| CPU warning or unexpectedly long generation | Check CUDA visibility in the same activated environment. The methods issue calls sequentially, and CPU fallback can be slow. |
| Out of memory | Free GPU or system memory and resume with the original settings. To use a smaller model or different token budget, start a new run directory. |
| Prompt exceeds the model context window | The full peer responses plus the requested output allowance must fit. Use a larger-context checkpoint or lower `--max-new-tokens` for a new run. The runner preserves complete peer responses. |
| High invalid rate | Inspect raw text and output-token counts for missing final markers, ambiguous answers, invalid ARC labels, or responses reaching the generation limit. Use development data for any resulting prompt or decoding changes. |
| Evaluation reports an incomplete run or corrupt record | Resume an interrupted run first. A corrupt committed JSONL record requires restoring an intact backup or starting a fresh run. The evaluator checks the selected IDs and record integrity. |
