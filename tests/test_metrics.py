"""Synthetic cost, transition, paired-statistic and checkpoint regression cases."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets_loader import Example, verify_sample
from evaluate import agent_rows, comparison_rows, question_rows, summarize
from metrics import paired_bootstrap, transition_rates
from prompts import Problem
from strategies import DEBATES, call_plan, make_record, stage_seed, validate_records
from utils import append_record, digest, read_records


def test_conditional_transitions():
    rates = transition_rates([True, True, True, False, False], [False, True, True, False, True])
    assert rates["correct_to_wrong"] == rates["wrong_to_correct"] == 1
    assert rates["correction_rate"] == 1 / 2
    assert rates["degradation_rate"] == 1 / 3
    assert transition_rates([True], [False])["correction_rate"] is None
    assert transition_rates([False], [True])["degradation_rate"] is None
    assert transition_rates([False], [False])["correction_rate"] == 0
    assert transition_rates([], [])["degradation_rate"] is None


def test_bootstrap_resamples_matched_ids():
    # Reversed insertion order deliberately separates IDs from list positions.
    method = {"a": True, "b": False, "c": True}
    same = {"c": True, "b": False, "a": True}
    assert paired_bootstrap(method, same, 300, 11) == (0, 0, 0)
    other = {"b": True, "a": False, "c": False}
    result = paired_bootstrap(method, other, 1000, 10)
    assert result == paired_bootstrap(method, other, 1000, 10)
    assert result[0] == pytest.approx(1 / 3)
    assert -1 <= result[1] < result[0] < result[2] <= 1
    assert paired_bootstrap({"a": False}, {"a": True}, 100, 1) == (-1, -1, -1)
    with pytest.raises(ValueError, match="IDs"):
        paired_bootstrap({"a": True}, {"b": False}, 20, 1)


def synthetic_record(qid, initial_answers, standard_answers, critical_answers):
    p = Problem("gsm8k", qid, f"Synthetic question {qid}?")
    example = Example(p, "2")
    config = {"run_id": "test-run", "settings": {"seed": 17, "voting_6": True, "model": "fixture",
                                                 "decoding": {"max_new_tokens": 12}}}
    calls = {}
    for stage, answers in (("initial", initial_answers), (DEBATES[0], standard_answers),
                           (DEBATES[1], critical_answers)):
        initial = stage == "initial"
        for i, answer in enumerate(answers, 1):
            calls[f"{stage}_{i}"] = {
                "seed": stage_seed(17, p, "initial" if initial else "revision", i),
                "text": "No final answer." if answer is None else f"Reasoning.\nFINAL_ANSWER: {answer}",
                "input_tokens": (10 if initial else 100) + i,
                "output_tokens": 2 if initial else 3,
                "inference_seconds": i / 2 if initial else i,
            }
    return example, config, make_record(example, calls, config)


def test_cost_attribution_and_group_and_agent_metrics():
    _, _, a = synthetic_record("a", ["1", "2", "2", "2", "2", "2"], ["2"] * 3, [None] * 3)
    _, _, b = synthetic_record("b", ["2", "1", "1", "1", "1", "1"], ["2"] * 3, [None] * 3)
    records = [a, b]
    methods = list(call_plan(True))
    transitions = agent_rows(records)
    comparisons = comparison_rows(records, methods, 100, 9)
    summary = {r["method"]: r for r in summarize(records, methods, transitions, comparisons, 99.0)}
    # 5 conditions plus 4 adaptive twins (every condition with more than one ballot).
    assert len(question_rows(records, methods)) == 18
    # 8 against single agent, 4 debate-vs-voting, 4 adaptive-vs-plurality twin.
    assert len(comparisons) == 16
    assert len(transitions) == 12
    assert set(summary) == set(methods)
    assert len(a["calls"]) == 12
    assert sum(m["num_calls"] for m in a["methods"].values()) == 22 + 3 + 6 + 6 + 6
    # No CONFIDENCE lines in these fixtures: every vote weighs the same, so adaptive equals plurality.
    for name in ("voting_3", "voting_6", *DEBATES):
        assert summary[f"{name}_adaptive"]["accuracy"] == summary[name]["accuracy"]
        assert summary[f"{name}_adaptive"]["voting_rule"] == "confidence_weighted"
        assert summary[f"{name}_adaptive"]["accuracy_difference_vs_plurality"] == 0
    assert summary["voting_3"]["voting_rule"] == "plurality"
    assert summary["single_agent"]["num_calls"] == 2
    assert summary["single_agent"]["correction_rate_vs_single"] is None
    assert summary["voting_3"]["avg_input_tokens"] == 36
    assert summary["voting_6"]["avg_input_tokens"] == 81
    assert summary["voting_3"]["avg_output_tokens"] == 6
    assert summary["voting_6"]["avg_output_tokens"] == 12
    assert summary["voting_3"]["correction_rate_vs_single"] == 1
    assert summary["voting_3"]["degradation_rate_vs_single"] == 1
    assert summary["voting_3"]["correction_rate_vs_voting3"] is None

    standard, critical = (summary[method] for method in DEBATES)
    for row in (standard, critical):
        assert row["avg_input_tokens"] == 36 + 306
        assert row["avg_output_tokens"] == 6 + 9
        assert row["avg_total_tokens"] == 357
        assert row["total_tokens"] == 714
        assert row["avg_time_per_question_seconds"] == 3 + 6
        assert row["total_attributed_seconds"] == 18
        assert row["num_calls"] == 12
        assert row["total_experiment_wall_seconds"] == 99.0
    assert standard["accuracy"] == 1
    assert standard["tokens_per_correct_answer"] == 357
    assert standard["accuracy_difference_vs_voting6"] == 0.5
    assert standard["correction_rate_vs_voting3"] == 1
    assert standard["degradation_rate_vs_voting3"] == 0
    assert standard["pooled_agents_wrong_to_correct"] == 3
    assert standard["agent_1_correction_rate"] == 1
    assert critical["invalid_rate"] == 1
    assert critical["invalid_generation_rate"] == 0.5
    assert critical["tokens_per_correct_answer"] is None
    assert critical["degradation_rate_vs_voting3"] == 1
    assert critical["pooled_agents_correct_to_wrong"] == 3


def test_checkpoint_only_repairs_uncommitted_tail(tmp_path):
    example, config, record = synthetic_record("one", ["2"] * 6, ["2"] * 3, ["2"] * 3)
    log = tmp_path / "generations.jsonl"
    append_record(log, record)
    original = log.read_bytes()
    with log.open("ab") as stream:
        stream.write(b'{"question_id":')
    with pytest.raises(ValueError, match="unfinished"):
        read_records(log, config["run_id"])
    restored = read_records(log, config["run_id"], repair_tail=True)
    assert log.read_bytes() == original
    validate_records([example], restored, config)
    append_record(log, record)
    with pytest.raises(ValueError, match="duplicate"):
        read_records(log, config["run_id"], repair_tail=True)
    log.write_bytes(original.replace(b"Synthetic question", b"Corrupted question"))
    with pytest.raises(ValueError, match="checksum"):
        read_records(log, config["run_id"], repair_tail=True)


def test_sample_identity_and_order_are_validated():
    example, _, _ = synthetic_record("one", ["2"] * 6, ["2"] * 3, ["2"] * 3)
    snapshot = {"dataset": "gsm8k", "repository": "openai/gsm8k", "configuration": "main",
                "split": "test", "selection_seed": 17, "source_indices": [0], "questions": [example.fields()]}
    config = {"settings": {"dataset": "gsm8k", "num_questions": 1},
              "selected_question_ids": ["one"], "sample_sha256": digest(snapshot)}
    assert verify_sample(snapshot, config) == [example]
    with pytest.raises(ValueError, match="IDs"):
        verify_sample(snapshot, {**config, "selected_question_ids": ["other"]})
    snapshot["questions"][0]["ground_truth"] = "0"
    with pytest.raises(ValueError, match="differs"):
        verify_sample(snapshot, config)


def test_interrupted_run_resumes_without_repeating_committed_calls(tmp_path, monkeypatch):
    import csv
    import types

    import run_experiment
    from evaluate import evaluate
    from utils import read_json, write_json

    samples = [Example(Problem("gsm8k", str(i), f"Synthetic item {i}?"), "2") for i in range(2)]
    source = tmp_path / "source.json"
    write_json(source, {
        "dataset": "gsm8k", "repository": "openai/gsm8k", "configuration": "main", "split": "test",
        "selection_seed": 42, "source_indices": [0, 1], "questions": [ex.fields() for ex in samples],
    })
    requests = []
    model_loads = []

    class StubBackend:
        def __init__(self, model_id, revision, decoding):
            model_loads.append(revision)
            self.metadata = {"resolved_revision": "synthetic-commit"}

        def generate(self, messages, seed):
            requests.append(messages[0]["content"])
            if len(requests) == 13:
                raise RuntimeError("simulated interruption")
            return {"text": "Short explanation.\nFINAL_ANSWER: 2", "seed": seed,
                    "input_tokens": 12, "output_tokens": 5, "inference_seconds": 0.1}

    # Importing or constructing a real model is unnecessary for orchestration tests.
    monkeypatch.setitem(sys.modules, "model_backend", types.SimpleNamespace(ModelBackend=StubBackend))
    monkeypatch.setattr(run_experiment, "version", lambda _: "test-version")
    root = tmp_path / "pilot"
    args = run_experiment.build_parser().parse_args([
        "--dataset", "gsm8k", "--num-questions", "2", "--sample-file", str(source),
        "--model", "test-fixture", "--output-dir", str(root),
    ])
    with pytest.raises(RuntimeError, match="simulated interruption"):
        run_experiment.run(args)
    config = read_json(root / "config.json")
    assert config["status"] == "interrupted" and config["completed_questions"] == 1
    assert list(read_records(root / "generations.jsonl", config["run_id"])) == ["0"]
    args.resume = True
    args.temperature = 0.1
    with pytest.raises(ValueError, match="settings"):
        run_experiment.run(args)
    args.temperature = 0.7
    args.sample_file = None
    source.unlink()  # Resumption must use the saved sample.
    run_experiment.run(args)
    run_experiment.run(args)
    assert model_loads == [None, "synthetic-commit"]
    assert len(requests) == 25
    assert sum("Synthetic item 0?" in message for message in requests) == 12
    config = read_json(root / "config.json")
    assert config["status"] == "complete" and config["completed_questions"] == 2
    assert list(read_records(root / "generations.jsonl", config["run_id"])) == ["0", "1"]

    evaluate(root, 100, 4)
    for filename, count in (("summary.csv", 9), ("question_results.csv", 18),
                            ("answer_transitions.csv", 12), ("statistical_comparisons.csv", 16)):
        with (root / filename).open(encoding="utf-8", newline="") as stream:
            assert len(list(csv.DictReader(stream))) == count
    for filename in ("accuracy_comparison", "average_tokens", "average_inference_time",
                     "accuracy_vs_tokens", "correction_degradation"):
        assert (root / f"{filename}.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
