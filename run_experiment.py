"""Run a paired reasoning experiment. One durable JSONL record represents one question."""

from __future__ import annotations

import argparse
import logging
import math
import os
import platform
import sys
import time
import uuid
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from datasets_loader import DATASETS, Example, load_or_select, unpack_sample, verify_sample
from prompts import REVISION_INSTRUCTIONS
from strategies import call_plan, generate_calls, make_record, validate_records
from utils import (LOG, SCHEMA_VERSION, append_record, digest, locked_directory, read_json,
                   read_records, utc_now, write_json)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--num-questions", type=int, help="Defaults to 100 for GSM8K and 60 for ARC")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507", help="Hub ID or local checkpoint")
    parser.add_argument("--model-revision", help="Optional Hub revision, resolved to a commit on load")
    parser.add_argument("--seed", type=int, default=42, help="Subset selection, generations and tied votes")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Same output budget for every call")
    parser.add_argument("--voting-6", action=argparse.BooleanOptionalAction, default=True,
                        help="Include the six-independent-sample comparison")
    parser.add_argument("--sample-file", type=Path, help="Use an existing dataset_sample.json in its saved order")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Validate and continue the original output directory")
    return parser


def get_settings(args: argparse.Namespace) -> dict:
    count = args.num_questions if args.num_questions is not None else {"gsm8k": 100, "arc": 60}[args.dataset]
    if count < 1 or args.max_new_tokens < 1:
        raise ValueError("Question count and output-token limit must be positive")
    if not math.isfinite(args.temperature) or args.temperature <= 0 or not 0 < args.top_p <= 1 or args.top_k < 0:
        raise ValueError("Sampling requires finite temperature > 0, 0 < top-p <= 1, and top-k >= 0")
    return {
        "dataset": args.dataset, "num_questions": count, "seed": args.seed, "model": args.model,
        "model_revision": args.model_revision, "voting_6": args.voting_6,
        "num_agents": 3, "revision_rounds": 1, "methods": list(call_plan(args.voting_6)),
        "revision_instructions": dict(REVISION_INSTRUCTIONS),
        "prompt_source_sha256": digest(Path(__file__).with_name("prompts.py").read_text(encoding="utf-8")),
        "decoding": {"do_sample": True, "num_beams": 1, "num_return_sequences": 1,
                     "temperature": args.temperature, "top_p": args.top_p,
                     "top_k": args.top_k, "max_new_tokens": args.max_new_tokens},
    }


def prepare_run(args: argparse.Namespace, settings: dict, started_at: str) -> tuple[dict, list[Example]]:
    root = args.output_dir
    config_path, sample_path = root / "config.json", root / "dataset_sample.json"
    if config_path.exists():
        if not args.resume:
            raise ValueError("A run already exists here. Use --resume or a new output directory.")
        config = read_json(config_path)
        if config["schema_version"] != SCHEMA_VERSION or config["settings"] != settings:
            raise ValueError("Saved protocol or arguments differ. Resume with the original settings.")
        if sample_path.exists():
            snapshot = read_json(sample_path)
            if args.sample_file and digest(read_json(args.sample_file)) != config["sample_sha256"]:
                raise ValueError("--sample-file differs from the original sample")
        else:
            # A crash can separate the atomic config and sample writes during initialization.
            source = args.sample_file or (Path(config["sample_source"]) if config["sample_source"] else None)
            snapshot = load_or_select(source, settings["dataset"], settings["num_questions"], settings["seed"])
        examples = verify_sample(snapshot, config)
        if not sample_path.exists():
            write_json(sample_path, snapshot)
        return config, examples

    if any(not entry.name.startswith(".debate-tmp-") for entry in root.iterdir()):
        raise ValueError("Output directory contains files but no run configuration. Use a new directory.")
    snapshot = load_or_select(args.sample_file, settings["dataset"], settings["num_questions"], settings["seed"])
    examples = unpack_sample(snapshot, settings["dataset"], settings["num_questions"])
    config = {
        "schema_version": SCHEMA_VERSION, "run_id": str(uuid.uuid4()), "settings": settings,
        "sample_sha256": digest(snapshot), "selected_question_ids": [ex.problem.question_id for ex in examples],
        "sample_source": str(args.sample_file.resolve()) if args.sample_file else None,
        "started_at": started_at, "completed_at": None, "status": "initialized",
        "completed_questions": 0, "total_experiment_wall_seconds": None, "sessions": [],
        "wall_time_definition": "Elapsed time from initial setup through final checkpoint, including resume gaps.",
        "inference_time_definition": "Synchronized model.generate latency, excluding tokenization and loading.",
        "invalid_rate_definition": "Fraction of questions with an invalid final method prediction.",
        "null_definition": "Metric is inapplicable or its denominator is zero.",
    }
    write_json(config_path, config)
    write_json(sample_path, snapshot)
    return config, examples


def run(args: argparse.Namespace) -> None:
    start_clock, started_at = time.perf_counter(), utc_now()
    settings = get_settings(args)
    root = args.output_dir
    root.mkdir(exist_ok=True, parents=True)
    with locked_directory(root):
        config, examples = prepare_run(args, settings, started_at)
        path = root / "generations.jsonl"
        records = read_records(path, config["run_id"], repair_tail=args.resume and config["status"] != "complete")
        validate_records(examples, records, config)
        if len(records) < config["completed_questions"]:
            raise ValueError("Previously committed questions are missing from generations.jsonl")
        if config["status"] == "complete":
            if len(records) != len(examples):
                raise ValueError("Completed run is missing selected questions")
            LOG.info("All %d questions are already complete.", len(records))
            return

        pending = [ex for ex in examples if ex.problem.question_id not in records]
        completed = len(records)
        del records
        previous_elapsed = max(0.0, (datetime.fromisoformat(started_at) -
                                     datetime.fromisoformat(config["started_at"])).total_seconds())
        session = {
            "started_at": started_at, "finished_at": None, "resumed": args.resume,
            "python": sys.version, "platform": platform.platform(), "pid": os.getpid(),
            "packages": {name: version(name) for name in
                         ("torch", "transformers", "accelerate", "datasets", "numpy", "safetensors")},
        }
        config["sessions"].append(session)

        def checkpoint(status: str) -> None:
            config.update(status=status, completed_questions=completed,
                          total_experiment_wall_seconds=previous_elapsed + time.perf_counter() - start_clock)
            write_json(root / "config.json", config)

        checkpoint("running")
        try:
            if pending:
                from model_backend import ModelBackend
                from tqdm import tqdm

                revision = config.get("resolved_model_revision") or settings["model_revision"]
                backend = ModelBackend(settings["model"], revision, settings["decoding"])
                session["backend"] = backend.metadata
                identity = {key: backend.metadata.get(key) for key in
                            ("resolved_revision", "local_checkpoint_sha256", "chat_template_sha256", "dtype")}
                if "model_identity" in config and identity != config["model_identity"]:
                    raise ValueError("Checkpoint, chat template, or inference dtype differs from the original run")
                config["model_identity"] = identity
                config["resolved_model_revision"] = backend.metadata["resolved_revision"]
                checkpoint("running")
                for example in tqdm(pending, initial=completed, total=len(examples), unit="question"):
                    raw = generate_calls(backend, example.problem, settings["seed"], settings["voting_6"])
                    record = make_record(example, raw, config)
                    record["session_started_at"] = started_at
                    append_record(path, record)
                    completed += 1
                    checkpoint("running")
        except (Exception, KeyboardInterrupt):
            session["finished_at"] = utc_now()
            checkpoint("interrupted")
            raise
        config["completed_at"] = session["finished_at"] = utc_now()
        checkpoint("complete")
        LOG.info("Saved %d completed questions to %s", completed, root)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        run(args)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Experiment failed: {exc}\n")


if __name__ == "__main__":
    main()
