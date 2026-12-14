# Running and evaluating the LLM debate study

Run **one experiment per model and dataset**. A single invocation of `run_experiment.py` generates the independent answers, runs both debate strategies, and records the votes. Then run `evaluate.py` on that output directory to create the tables and plots.

For **Qwen3.8-27B**, start with [Download and run Qwen3.8-27B](#download-and-run-qwen38-27b). For Gemma, start with section 1.

## Download and run Qwen3.8-27B

These Bash commands use your Linux project and cache under `/nobackup/ehath390`. Start in the directory containing `run_experiment.py`. If your checkout has an extra `llm-debate-study` folder, enter it before creating the environment.

### A. Prepare a separate Python environment

The Gemma environment uses Transformers 4.x. Qwen3.8-27B uses the `qwen3_5` architecture. Transformers 5.8.0 maps it to a text-only model through the project's existing `AutoModelForCausalLM` loader. The command below substitutes this version for the Qwen install only. [Qwen checkpoint configuration](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json) · [Transformers model mapping](https://github.com/huggingface/transformers/blob/v5.8.0/src/transformers/models/auto/modeling_auto.py#L736)

Run this setup once on a machine with internet access. The checkpoint is about **55.6 GB on disk**. Allow extra space for Python packages, temporary downloads and results. Check your storage quota as well as free space. [Checkpoint files](https://huggingface.co/Qwen/Qwen3.8-27B/tree/main)

```bash
cd /nobackup/ehath390/tdde13_project
if [ -f llm-debate-study/run_experiment.py ]; then cd llm-debate-study; fi
export HF_HOME=/nobackup/ehath390/hf_cache
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TMPDIR="$HF_HOME/tmp"
export PIP_CACHE_DIR="$HF_HOME/pip"
mkdir -p "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TMPDIR" "$PIP_CACHE_DIR"
df -h "$HF_HOME"

python3.11 -m venv .venv-qwen38
source .venv-qwen38/bin/activate
sed 's/^transformers.*/transformers==5.8.0/' requirements.txt > .venv-qwen38/requirements.txt
python -m pip install -r .venv-qwen38/requirements.txt
python -m pip check
```

### B. Download the model once and turn off thinking

Run this block in the same terminal. It downloads the public checkpoint into your Hugging Face cache. If the transfer stops, repeat the block to reuse cached files. [Hugging Face download guide](https://huggingface.co/docs/huggingface_hub/en/guides/download)

Qwen enables thinking by default. For the main study we want all 512 output tokens available for the explanation and final answer. The block creates a local directory with links to the original weights and its own copy of the chat template. It sets `enable_thinking=False` for every initial answer and revision, then checks the result against the official template. Keep the cached snapshot available because the links depend on it. [Qwen chat template](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/chat_template.jinja)

```bash
python - <<'PY'
import os
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer

snapshot = Path(snapshot_download(repo_id="Qwen/Qwen3.8-27B"))
model = Path(os.environ["HF_HOME"]) / "Qwen3.8-27B-no-thinking" / snapshot.name
model.mkdir(parents=True, exist_ok=True)
for source in snapshot.iterdir():
    if source.suffix not in {".json", ".safetensors"}:
        continue
    target = model / source.name
    if not target.exists():
        target.symlink_to(source)

template = (snapshot / "chat_template.jinja").read_text(encoding="utf-8")
(model / "chat_template.jinja").write_text(
    "{%- set enable_thinking = false -%}" + template, encoding="utf-8"
)
original = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
local = AutoTokenizer.from_pretrained(model, local_files_only=True)
messages = [{"role": "user", "content": "What is 2 + 2?"}]
expected = original.apply_chat_template(
    messages, add_generation_prompt=True, enable_thinking=False, return_dict=True
)
actual = local.apply_chat_template(messages, add_generation_prompt=True, return_dict=True)
assert actual["input_ids"] == expected["input_ids"], "Check the local chat template"
print("Architecture:", AutoConfig.from_pretrained(model).model_type)
print("Use this model directory:", model)
Path(".venv-qwen38/model-path").write_text(str(model) + "\n", encoding="utf-8")
PY
```

Expect `qwen3_5` and a path ending in the downloaded revision ID. The check only loads the tokenizer and configuration. The first experiment loads the weights.

### C. Start a GPU session and run the pilots

In **each new terminal or GPU job**, return to the same project folder and run this block. The saved model path selects the same checkpoint revision each time. The commands below use the samples already saved by your Gemma runs, so they also work on a compute node without internet access.

```bash
cd /nobackup/ehath390/tdde13_project
if [ -f llm-debate-study/run_experiment.py ]; then cd llm-debate-study; fi
source .venv-qwen38/bin/activate
export HF_HOME=/nobackup/ehath390/hf_cache
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
QWEN_MODEL="$(cat .venv-qwen38/model-path)"
nvidia-smi --query-gpu=name,memory.free,memory.total --format=csv
python - <<'PY'
import torch, transformers
print("PyTorch", torch.__version__, "Transformers", transformers.__version__)
assert torch.cuda.is_available(), "Request a GPU and check the CUDA-enabled PyTorch installation"
print(torch.cuda.get_device_name(0), "BF16 supported:", torch.cuda.is_bf16_supported())
PY
```

Check that the intended GPU is visible and has enough free memory for the weights plus inference. If the CUDA check fails, fix the GPU allocation or PyTorch installation before continuing. Start with GSM8K. The first load can take time because the runner also reads the checkpoint files to calculate a checksum for resume.

```bash
python run_experiment.py --dataset gsm8k --num-questions 5 --seed 42 \
  --model "$QWEN_MODEL" --sample-file runs/gemma_gsm8k_5/dataset_sample.json \
  --output-dir runs/qwen38_27b_gsm8k_5
python evaluate.py --run-dir runs/qwen38_27b_gsm8k_5

python run_experiment.py --dataset arc --num-questions 5 --seed 42 \
  --model "$QWEN_MODEL" --sample-file runs/gemma_arc_5/dataset_sample.json \
  --output-dir runs/qwen38_27b_arc_5
python evaluate.py --run-dir runs/qwen38_27b_arc_5
```

Each pilot runs all five methods. Check for five completed questions in `config.json` and five method rows in `summary.csv`. Review `invalid_generation_rate` and look for missing `FINAL_ANSWER` lines in `generations.jsonl`. See section 7 for the remaining metrics.

### D. Run the larger comparisons

Use the same GPU session setup from step C. These commands reuse the 100 GSM8K and 60 ARC questions selected for Gemma. A saved sample is sufficient even if the corresponding Gemma experiment was interrupted.

```bash
python run_experiment.py --dataset gsm8k --num-questions 100 --seed 42 \
  --model "$QWEN_MODEL" --sample-file runs/gemma_gsm8k_100/dataset_sample.json \
  --output-dir runs/qwen38_27b_gsm8k_100
python evaluate.py --run-dir runs/qwen38_27b_gsm8k_100

python run_experiment.py --dataset arc --num-questions 60 --seed 42 \
  --model "$QWEN_MODEL" --sample-file runs/gemma_arc_60/dataset_sample.json \
  --output-dir runs/qwen38_27b_arc_60
python evaluate.py --run-dir runs/qwen38_27b_arc_60
```

To resume, repeat the interrupted `run_experiment.py` command with `--resume` appended. Keep the same model path, seed, sample and output directory. If a sample file is missing on the GPU machine, copy it there for a paired comparison. For a fresh selection, omit `--sample-file` and allow dataset access. To switch back to the Gemma environment, run `deactivate` and then `source .venv/bin/activate`.

## 1. Set up the Python environment

The project targets **Python 3.11 on Linux**. On native Linux, export the Hugging Face cache variables in every terminal before downloading or loading models and datasets. The cache will be stored under `/nobackup/ehath390/hf_cache`, while the virtual environment remains in the project:

```bash
cd /nobackup/ehath390/tdde13_project
mkdir -p /nobackup/ehath390/hf_cache/{hub,datasets,transformers,torch,tmp}

export HF_HOME=/nobackup/ehath390/hf_cache
export HF_HUB_CACHE=/nobackup/ehath390/hf_cache/hub
export HUGGINGFACE_HUB_CACHE=/nobackup/ehath390/hf_cache/hub
export HF_DATASETS_CACHE=/nobackup/ehath390/hf_cache/datasets
export TRANSFORMERS_CACHE=/nobackup/ehath390/hf_cache/transformers
export TORCH_HOME=/nobackup/ehath390/hf_cache/torch
export XDG_CACHE_HOME=/nobackup/ehath390/hf_cache
export TMPDIR=/nobackup/ehath390/hf_cache/tmp

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

A separate vLLM cache is not needed because this project uses Transformers through `model_backend.py`. To make these exports persist, add the `export` lines to `~/.bashrc` or the project's shell setup.

You can check whether the environment can see your GPU and whether it is using the intended cache:

```bash
python -c "import os, torch; print('PyTorch', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU count:', torch.cuda.device_count()); print('HF_HOME:', os.environ.get('HF_HOME'))"
python run_experiment.py --help
python evaluate.py --help
```



For native Linux outside this checkout, change the `cd` command to the project location. The checkpoint writer uses Linux directory locking through `fcntl`.

## 2. Point the runner at your downloaded Gemma checkpoint

Set this variable to the **directory containing the checkpoint's `config.json`**, or use a Hugging Face model ID. This is the Gemma checkpoint used by your existing Gemma GSM8K pilot; change it if your checkpoint is stored elsewhere.

```bash
GEMMA_MODEL="/nobackup/ehath390/hf_cache/hub/models--google--gemma-3-4b-it/snapshots/093f9f388b31de276ce2de164bdc2081324b9767"
```

Pass a Transformers model directory containing `config.json`, tokenizer files, a chat template, and model weights. For sharded weights, keep the index and all shards together. A Hub model ID can also be used if the model is accessible to Transformers. An Ollama model tag or standalone GGUF file is not supported by this backend.

Choose an instruction-tuned Gemma checkpoint supported by Transformers' `AutoModelForCausalLM` with a tokenizer chat template. The example above is a Gemma 3 4B IT snapshot. Check the format of your particular download, especially if it is a multimodal variant that requires a different model loader.

### What happens when the experiment starts

1. The runner selects the dataset sample or reads an existing sample file. It saves the selected questions and reference answers to the run directory.
2. `model_backend.py` loads **one model instance** with `AutoModelForCausalLM.from_pretrained` and its matching tokenizer with `AutoTokenizer.from_pretrained`. All agents use that instance. Their messages are constructed separately for each generation.
3. With CUDA available, the backend uses `device_map="auto"` and selects BF16 when supported by the visible GPUs, otherwise FP16. With CPU fallback it uses FP32 and logs a warning about speed.
4. For each request, the tokenizer applies the checkpoint's chat template and adds the assistant generation prompt. The model samples under `torch.inference_mode()`. The runner counts prompt and output token IDs separately and times the generation call with CUDA synchronization where applicable.

The default sampling settings are temperature `0.7`, top-p `0.9`, top-k `50`, and `512` maximum new tokens **per call**, including revisions. The corresponding options are `--temperature`, `--top-p`, `--top-k`, and `--max-new-tokens`.

## 3. Run the five-question pilots

Run one five-question Gemma pilot for each dataset. Each run selects and saves its own sample.

```bash
GEMMA_GSM8K_PILOT="runs/gemma_gsm8k_5"
GEMMA_ARC_PILOT="runs/gemma_arc_5"

# Gemma: GSM8K pilot
python run_experiment.py --dataset gsm8k --num-questions 5 --seed 42 \
  --model "$GEMMA_MODEL" --output-dir "$GEMMA_GSM8K_PILOT"
python evaluate.py --run-dir "$GEMMA_GSM8K_PILOT"

# Gemma: ARC-Challenge pilot
python run_experiment.py --dataset arc --num-questions 5 --seed 42 \
  --model "$GEMMA_MODEL" --output-dir "$GEMMA_ARC_PILOT"
python evaluate.py --run-dir "$GEMMA_ARC_PILOT"
```

A local model covers the weights and tokenizer. The first run may still download the **dataset** from Hugging Face. GSM8K uses `openai/gsm8k`, configuration `main`, test split. ARC uses `allenai/ai2_arc`, configuration `ARC-Challenge`, test split. For an offline generation run, install the dependencies in advance and use a complete local checkpoint plus the saved `dataset_sample.json`.

The runner saves each selected dataset sample and its order in that run's `dataset_sample.json`. The run seed controls sample selection, generation, and vote tie-breaking.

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

The full run uses 100 GSM8K questions and 60 ARC-Challenge questions. These commands create one Gemma run directory per dataset.

```bash
GEMMA_GSM8K_FULL="runs/gemma_gsm8k_100"
GEMMA_ARC_FULL="runs/gemma_arc_60"

# Gemma: full GSM8K run
python run_experiment.py --dataset gsm8k --num-questions 100 --seed 42 \
  --model "$GEMMA_MODEL" --output-dir "$GEMMA_GSM8K_FULL"
python evaluate.py --run-dir "$GEMMA_GSM8K_FULL"

# Gemma: full ARC-Challenge run
python run_experiment.py --dataset arc --num-questions 60 --seed 42 \
  --model "$GEMMA_MODEL" --output-dir "$GEMMA_ARC_FULL"
python evaluate.py --run-dir "$GEMMA_ARC_FULL"
```

Use the pilot to check loading, output parsing, and resource requirements. If you develop or tune prompts, use separate development questions and freeze the prompts before evaluating the test split.

If a generation run is **interrupted**, repeat its original `run_experiment.py` command with `--resume` appended. For example:

```bash
python run_experiment.py --dataset gsm8k --num-questions 100 --seed 42 \
  --model "$GEMMA_MODEL" --output-dir "$GEMMA_GSM8K_FULL" --resume
python evaluate.py --run-dir "$GEMMA_GSM8K_FULL"
```

Use `--resume` only with the same model, dataset, sample, and generation settings as the original run; add it to the generation command, never to `evaluate.py`. The runner validates the saved configuration, skips questions already fully committed, and restarts an unfinished question. Evaluation requires a complete run. If settings have changed or you want a fresh run, choose a new output directory.

## 6. Inspect individual answers

Each line of `generations.jsonl` contains one whole question. The following example prints the **first recorded question**, the three participating agents' original reasoning and revisions, and each method's final decision. Independent samples 4–6 are also available as `initial_4` through `initial_6` when six-sample voting is enabled.

```bash
python - "$GEMMA_GSM8K_PILOT" <<'PY'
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
python evaluate.py --run-dir "$GEMMA_GSM8K_PILOT" \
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
python - "$GEMMA_GSM8K_PILOT" <<'PY'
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

Report the model identifier, dataset sample, thinking setting and hardware alongside the results. Bootstrap intervals compare methods within one run. For timing comparisons across models, use the same GPU and record the software versions.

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
