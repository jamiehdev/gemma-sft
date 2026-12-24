from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

WORD_RE = re.compile(r"\S+")
NORMALISE_WORD_RE = re.compile(r"[a-z0-9]+")
NON_ASCII_RE = re.compile(r"[^\x09\x0a\x0d\x20-\x7e]")

FEW_SHOT_STOP_SEQUENCES = ["\n---", "\nNotes:"]
SEPARATOR = "\n\n---\n\n"

VERIFIED_MLX_MODEL = "mlx-community/gemma-3-12b-pt-4bit-text"
VERIFIED_OLMO_MODEL = "allenai/OLMo-2-0325-32B"


def count_words(text: str) -> int:
    return len(WORD_RE.findall(text))


def normalise_words(text: str) -> list[str]:
    return NORMALISE_WORD_RE.findall(text.lower())


def canonical_id(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: id must be a non-blank string, got {value!r}")
    return value.strip()


def record_text(record: dict[str, Any], where: str) -> str:
    value = record.get("text") if "text" in record else record.get("post", "")
    if not isinstance(value, str):
        # bad JSONL data, reported through the CLIs' ValueError input-error path
        raise ValueError(f"{where}: text must be a string, got {type(value).__name__}")  # noqa: TRY004
    return value


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise TypeError(f"{path}:{line_number}: expected JSON object")
            records.append(value)
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")


def find_non_ascii(text: str) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    for match in NON_ASCII_RE.finditer(text):
        char = match.group(0)
        hits.append((match.start(), f"U+{ord(char):04X}"))
    return hits


def build_few_shot_prompt(exemplars: list[dict[str, Any]], target_notes: str) -> str:
    if not exemplars:
        raise ValueError("A few-shot prompt requires at least one exemplar")
    blocks: list[str] = []
    for exemplar in exemplars:
        notes = str(exemplar.get("notes", "")).strip()
        post = str(exemplar.get("post", "")).strip()
        if not notes or not post:
            raise ValueError(f"Exemplar {exemplar.get('id', '<unknown>')} is missing notes or post")
        blocks.append(f"Notes: {notes}\n\nPost:\n{post}")
    target = target_notes.strip()
    if not target:
        raise ValueError("Target notes must not be empty")
    blocks.append(f"Notes: {target}\n\nPost:\n")
    return SEPARATOR.join(blocks)


def build_zero_shot_prompt(target_notes: str) -> str:
    target = target_notes.strip()
    if not target:
        raise ValueError("Target notes must not be empty")
    return f"Notes:\n{target}\n\nPost:\n"
