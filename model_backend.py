"""One local causal language model shared by stateless generation requests."""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from prompts import Message
from utils import digest


LOG = logging.getLogger("llm_debate")


def local_checkpoint_digest(model_id: str) -> str | None:
    """Local model paths have no immutable Hub revision. Hash weights and inference assets."""
    root = Path(model_id)
    if not root.is_dir():
        return None
    files = sorted(path for path in root.iterdir()
                   if path.is_file() and (path.suffix in {".safetensors", ".bin", ".model", ".tiktoken"}
                                          or path.name in {"config.json", "generation_config.json",
                                                           "tokenizer.json", "tokenizer_config.json",
                                                           "special_tokens_map.json", "added_tokens.json",
                                                           "merges.txt", "vocab.txt", "vocab.json"}
                                          or path.name.endswith(".index.json")))
    manifest = []
    for path in files:
        with path.open("rb") as stream:
            manifest.append((path.name, hashlib.file_digest(stream, "sha256").hexdigest()))
    return digest(manifest)


def raise_if_oom(error: Exception, stage: str) -> None:
    if isinstance(error, (torch.OutOfMemoryError, MemoryError)) or any(
        phrase in str(error).lower() for phrase in
        ("out of memory", "can't allocate memory", "cannot allocate memory")
    ):
        raise RuntimeError(
            f"Insufficient memory during {stage}. Completed questions are checkpointed. "
            "Free memory before resuming with the same settings, or start a new run "
            "with a smaller model or token limit."
        ) from error


class ModelBackend:
    def __init__(self, model_id: str, revision: str | None, decoding: dict[str, Any]):
        self.decoding = dict(decoding)
        if torch.cuda.is_available():
            supports_bf16 = torch.cuda.is_bf16_supported() and all(
                torch.cuda.get_device_capability(i)[0] >= 8 for i in range(torch.cuda.device_count())
            )
            dtype = torch.bfloat16 if supports_bf16 else torch.float16
            placement = "auto"
        else:
            LOG.warning("CUDA is unavailable. CPU inference with float32 can be very slow.")
            dtype = torch.float32
            placement = {"": "cpu"}
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, revision=revision, torch_dtype=dtype, device_map=placement,
                trust_remote_code=False,
            )
            self.model.eval()
            commit = getattr(self.model.config, "_commit_hash", None)
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_id, revision=commit or revision, trust_remote_code=False
            )
        except (RuntimeError, MemoryError) as exc:
            raise_if_oom(exc, "model loading")
            raise
        if not self.tokenizer.chat_template:
            raise ValueError(f"{model_id} has no tokenizer chat template. Choose a chat checkpoint.")

        device_map = getattr(self.model, "hf_device_map", {})
        self.cuda_devices = set()
        for location in device_map.values():
            if location == "disk":
                continue
            device = torch.device("cuda", location) if isinstance(location, int) else torch.device(location)
            if device.type == "cuda":
                self.cuda_devices.add(device.index if device.index is not None else torch.cuda.current_device())
        embedding = self.model.get_input_embeddings()
        execution_device = getattr(getattr(embedding, "_hf_hook", None), "execution_device", None)
        self.input_device = execution_device if execution_device is not None else embedding.weight.device
        self.metadata = {
            "model_id": model_id, "resolved_revision": commit or revision,
            "local_checkpoint_sha256": local_checkpoint_digest(model_id),
            "chat_template_sha256": digest(self.tokenizer.chat_template),
            "dtype": str(dtype), "device_map": {k: str(v) for k, v in device_map.items()},
            "cuda_devices": [torch.cuda.get_device_name(i) for i in sorted(self.cuda_devices)],
            "torch_version": str(torch.__version__), "transformers_version": transformers.__version__,
            "checkpoint_generation_config": self.model.generation_config.to_dict(),
        }

    def synchronize(self) -> None:
        for index in self.cuda_devices:
            torch.cuda.synchronize(index)

    @torch.inference_mode()
    def generate(self, messages: list[Message], seed: int) -> dict[str, Any]:
        try:
            inputs = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True,
                return_tensors="pt", return_dict=True,
            ).to(self.input_device)
            input_length = inputs["input_ids"].shape[-1]
            limit = getattr(self.model.config, "max_position_embeddings", None)
            if limit and input_length + self.decoding["max_new_tokens"] > limit:
                raise ValueError(
                    f"Prompt ({input_length} tokens) and requested generation exceed "
                    f"the {limit}-token context. Peer responses cannot be silently truncated."
                )
            kwargs = dict(self.decoding, return_dict_in_generate=False)
            if self.model.generation_config.pad_token_id is None:
                pad = self.tokenizer.pad_token_id
                if pad is None:
                    pad = self.tokenizer.eos_token_id
                if pad is not None:
                    kwargs["pad_token_id"] = pad
            set_seed(seed)
            self.synchronize()
            start = time.perf_counter()
            output = self.model.generate(**inputs, **kwargs)
            self.synchronize()
            latency = time.perf_counter() - start
            generated = output[0, input_length:].tolist()
            return {
                "seed": seed, "text": self.tokenizer.decode(
                    generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
                ),
                "input_tokens": input_length, "output_tokens": len(generated),
                "inference_seconds": latency,
            }
        except (RuntimeError, MemoryError) as exc:
            raise_if_oom(exc, "generation")
            raise
