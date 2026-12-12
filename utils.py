"""Linux run-directory locking and durable UTF-8 checkpoint I/O."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO


SCHEMA_VERSION = 2  # 2: RANKING/CONFIDENCE ballot lines and adaptive-vote methods
LOG = logging.getLogger("llm_debate")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(json_bytes(value)).hexdigest()


def derived_seed(*parts: str | int) -> int:
    return int(digest(parts)[:16], 16) % (2**32)


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def sync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def locked_directory(directory: Path) -> Iterator[None]:
    import fcntl

    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is using {directory}") from exc
        yield
    finally:
        os.close(fd)


@contextmanager
def atomic_text(path: Path) -> Iterator[TextIO]:
    """Replace the target only after all bytes and the new directory entry are durable."""
    fd, name = tempfile.mkstemp(prefix=".debate-tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        sync_directory(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)


def write_json(path: Path, value: Any) -> None:
    with atomic_text(path) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def append_record(path: Path, record: dict[str, Any]) -> None:
    line = json_bytes({**record, "record_sha256": digest(record)}) + b"\n"
    with path.open("ab") as stream:
        stream.write(line)
        stream.flush()
        os.fsync(stream.fileno())
    sync_directory(path.parent)


def read_records(path: Path, run_id: str, *, repair_tail: bool = False) -> dict[str, dict]:
    """The newline is the commit boundary. Never skip a corrupt committed record."""
    records: dict[str, dict] = {}
    if not path.exists():
        return records
    with path.open("r+b" if repair_tail else "rb") as stream:
        line_number = 0
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            line_number += 1
            if not line.endswith(b"\n"):
                if not repair_tail:
                    raise ValueError(f"{path}:{line_number}: unfinished record. Resume the run first.")
                LOG.warning("Discarding %d uncommitted trailing bytes from %s", len(line), path)
                stream.truncate(offset)
                stream.flush()
                os.fsync(stream.fileno())
                break
            try:
                record = json.loads(line)
                checksum = record.pop("record_sha256")
                if digest(record) != checksum or record["run_id"] != run_id:
                    raise ValueError("record checksum or run ID mismatch")
                qid = record["question_id"]
                if not isinstance(qid, str) or qid in records:
                    raise ValueError("missing, invalid, or duplicate question ID")
                records[qid] = record
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise ValueError(f"{path}:{line_number}: corrupt committed record ({exc})") from exc
    return records
