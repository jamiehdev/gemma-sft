from __future__ import annotations

import json
import math
import os
import re
import zlib
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

IGNORE_INDEX = -100
REQUIRED_FIELDS = ("id", "prompt_text", "completion_text", "date", "word_count")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
# optional terminal stop delimiter kept in completion_text so the model learns to emit it
COMPLETION_STOP_DELIMITERS = ("\n---\n", "\n---")
# mirrors scripts/common.py:build_zero_shot_prompt (the train image does not ship scripts/)
ZERO_SHOT_PROMPT_RE = re.compile(r"\ANotes:\n(?P<notes>.+)\n\nPost:\n\Z", re.DOTALL)
RUN_NAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
# names the directory of hf-xet's own cache; without it, that is HF_HOME/xet
HF_XET_CACHE_ENV = "HF_XET_CACHE"


def count_words(text: str) -> int:
    return len(text.split())


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def completion_prose(completion_text: str) -> str:
    """Return the post body without the optional trailing stop delimiter."""
    for delimiter in COMPLETION_STOP_DELIMITERS:
        if completion_text.endswith(delimiter):
            return completion_text.removesuffix(delimiter)
    return completion_text


def is_canonical_zero_shot_prompt(prompt_text: str) -> bool:
    match = ZERO_SHOT_PROMPT_RE.match(prompt_text)
    if match is None:
        return False
    notes = match.group("notes")
    return bool(notes.strip()) and notes == notes.strip()


def validate_run_name(run_name: str) -> str:
    """Reject run names that cannot name exactly one adapter directory on the volume."""
    if not isinstance(run_name, str) or RUN_NAME_RE.match(run_name) is None:
        raise ValueError(
            f"run name must be 1-128 characters of letters, digits, '.', '_' or '-' "
            f"and start with a letter or digit, got {run_name!r}"
        )
    return run_name


class GpuUnavailableError(RuntimeError):
    """This machine cannot run the model on a GPU: PyTorch is missing or sees no CUDA device."""


def ensure_cuda_gpu_available() -> None:
    """Raise unless PyTorch is installed and sees a CUDA GPU; called before any model is downloaded."""
    try:
        import torch
    except ImportError as exc:
        raise GpuUnavailableError(
            "PyTorch is not installed: install the train dependencies with `uv sync --group train`"
        ) from exc
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise GpuUnavailableError(
            "no CUDA GPU is available to PyTorch: this command needs an NVIDIA GPU with working CUDA drivers"
        )


def use_hf_cache(hf_cache_dir: str, *, xet_cache_dir: str) -> None:
    """Keep what Hugging Face downloads in hf_cache_dir, and the cache of hf-xet in xet_cache_dir.

    This is for a download cache on a Modal volume, and it runs before Transformers is imported.
    hf-xet keeps its own cache in HF_HOME/xet unless HF_XET_CACHE names another place, and it
    holds a log file open there for as long as the process lives. Modal refuses to reload a
    volume while a file under its mount is open, so xet_cache_dir is a directory off the volume.
    An HF_XET_CACHE that is set already, as the GPU image sets it, stays.
    """
    os.environ["HF_HOME"] = hf_cache_dir
    os.environ.setdefault(HF_XET_CACHE_ENV, xet_cache_dir)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc.msg}") from exc
            if not isinstance(parsed, dict):
                raise TypeError(f"{path}:{line_no}: expected JSON object")
            rows.append(parsed)
    return rows


def parse_iso_date(raw: Any, row_id: str, split_name: str) -> tuple[date | None, str | None]:
    if not isinstance(raw, str) or not ISO_DATE_RE.match(raw):
        return None, f"{split_name}[{row_id}]: date must be YYYY-MM-DD, got {raw!r}"
    try:
        return date.fromisoformat(raw), None
    except ValueError:
        return None, f"{split_name}[{row_id}]: invalid calendar date {raw!r}"


def validate_split_rows(
    rows: list[dict[str, Any]],
    *,
    split_name: str,
    max_date: date,
    min_words: int,
    max_words: int,
) -> list[str]:
    errors: list[str] = []
    if not rows:
        return [f"{split_name}: split is empty"]

    seen_ids: set[str] = set()
    for idx, row in enumerate(rows):
        row_id_raw = row.get("id")
        row_id = str(row_id_raw) if row_id_raw is not None else f"<row {idx}>"

        missing = [field for field in REQUIRED_FIELDS if field not in row]
        if missing:
            errors.append(f"{split_name}[{row_id}]: missing required fields: {', '.join(missing)}")
            continue

        if not isinstance(row["id"], str) or not row["id"].strip():
            errors.append(f"{split_name}[{row_id}]: id must be a non-empty string")
        elif row["id"] in seen_ids:
            errors.append(f"{split_name}[{row_id}]: duplicate id in split")
        else:
            seen_ids.add(row["id"])

        for text_field in ("prompt_text", "completion_text"):
            val = row[text_field]
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{split_name}[{row_id}]: {text_field} must be a non-empty string")

        prompt_text = row["prompt_text"]
        completion_text = row["completion_text"]
        if isinstance(prompt_text, str) and prompt_text.strip() and not is_canonical_zero_shot_prompt(prompt_text):
            errors.append(
                f"{split_name}[{row_id}]: prompt_text must be exactly 'Notes:\\n<notes>\\n\\nPost:\\n' "
                "with non-empty, stripped notes (the adapter inference prompt)"
            )
        if isinstance(completion_text, str) and completion_text[:1].isspace():
            errors.append(
                f"{split_name}[{row_id}]: completion_text must not start with whitespace "
                "(prevents SentencePiece token merging across the prompt boundary)"
            )

        parsed_date, date_err = parse_iso_date(row["date"], row_id=row_id, split_name=split_name)
        if date_err is not None:
            errors.append(date_err)
        elif parsed_date is not None and parsed_date > max_date:
            errors.append(
                f"{split_name}[{row_id}]: date {parsed_date.isoformat()} exceeds cutoff {max_date.isoformat()}"
            )

        word_count = row["word_count"]
        if isinstance(word_count, bool) or not isinstance(word_count, int):
            errors.append(f"{split_name}[{row_id}]: word_count must be an integer, got {word_count!r}")
        else:
            if not (min_words <= word_count <= max_words):
                errors.append(
                    f"{split_name}[{row_id}]: word_count {word_count} outside [{min_words}, {max_words}]"
                )
            if isinstance(completion_text, str):
                actual_words = count_words(completion_prose(completion_text))
                if actual_words != word_count:
                    errors.append(
                        f"{split_name}[{row_id}]: word_count {word_count} does not match "
                        f"completion_text word count {actual_words}"
                    )

    return errors


def validate_train_val_disjoint(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
) -> list[str]:
    errors: list[str] = []
    train_ids = {str(row["id"]) for row in train_rows if isinstance(row.get("id"), str)}
    val_ids = {str(row["id"]) for row in val_rows if isinstance(row.get("id"), str)}
    overlapping_ids = sorted(train_ids & val_ids)
    if overlapping_ids:
        errors.append(f"train/val id overlap: {', '.join(overlapping_ids)}")

    train_texts = {
        normalize_text(completion_prose(row["completion_text"])): str(row.get("id", "<unknown>"))
        for row in train_rows
        if isinstance(row.get("completion_text"), str) and row["completion_text"].strip()
    }
    for row in val_rows:
        val_text = row.get("completion_text")
        if not isinstance(val_text, str) or not val_text.strip():
            continue
        norm = normalize_text(completion_prose(val_text))
        if norm in train_texts:
            errors.append(
                f"train/val completion_text overlap: train[{train_texts[norm]}] == val[{row.get('id', '<unknown>')}]"
            )
    return errors


def validate_dataset(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    *,
    max_date: date,
    min_words: int,
    max_words: int,
) -> list[str]:
    errors = validate_split_rows(
        train_rows,
        split_name="train",
        max_date=max_date,
        min_words=min_words,
        max_words=max_words,
    )
    errors.extend(
        validate_split_rows(
            val_rows,
            split_name="val",
            max_date=max_date,
            min_words=min_words,
            max_words=max_words,
        )
    )
    errors.extend(validate_train_val_disjoint(train_rows, val_rows))
    return errors


def default_whitespace_encode(text: str) -> list[int]:
    tokens = text.split()
    return [(zlib.crc32(tok.encode("utf-8")) & 0x7FFFFFFF) + 2 for tok in tokens]


def build_completion_only_example(
    prompt_text: str,
    completion_text: str,
    encode_fn: Callable[[str], list[int]],
    eos_token_id: int | None,
    *,
    bos_token_id: int | None = None,
    max_seq_len: int | None = None,
) -> dict[str, list[int]]:
    raw_prompt_ids = list(encode_fn(prompt_text))
    completion_ids = list(encode_fn(completion_text))
    if not completion_ids:
        raise ValueError("completion_text encoded to zero tokens")
    # inference encodes the prompt alone, so the label boundary is only correct when
    # tokenizing prompt and completion separately reproduces the joined tokenization
    if raw_prompt_ids + completion_ids != list(encode_fn(prompt_text + completion_text)):
        raise ValueError("prompt/completion boundary merges tokens; separate and joined encodings differ")

    prompt_ids = raw_prompt_ids
    if bos_token_id is not None and (not prompt_ids or prompt_ids[0] != bos_token_id):
        prompt_ids = [bos_token_id, *prompt_ids]
    if not prompt_ids:
        raise ValueError("prompt_text encoded to zero tokens")

    if eos_token_id is not None and completion_ids[-1] != eos_token_id:
        completion_ids.append(eos_token_id)

    input_ids = prompt_ids + completion_ids
    labels = ([IGNORE_INDEX] * len(prompt_ids)) + completion_ids
    attention_mask = [1] * len(input_ids)

    if max_seq_len is not None and len(input_ids) > max_seq_len:
        raise ValueError(
            f"sequence length {len(input_ids)} exceeds max_seq_len {max_seq_len}; "
            "refusing to truncate completion labels"
        )

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


def build_split_examples(
    rows: list[dict[str, Any]],
    encode_fn: Callable[[str], list[int]],
    *,
    split_name: str,
    eos_token_id: int | None,
    bos_token_id: int | None,
    max_seq_len: int,
) -> list[dict[str, list[int]]]:
    examples: list[dict[str, list[int]]] = []
    for row in rows:
        try:
            example = build_completion_only_example(
                row["prompt_text"],
                row["completion_text"],
                encode_fn,
                eos_token_id=eos_token_id,
                bos_token_id=bos_token_id,
                max_seq_len=max_seq_len,
            )
        except ValueError as exc:
            raise ValueError(f"{split_name}[{row['id']}]: {exc}") from exc
        examples.append(example)
    return examples


def _percentile(sorted_values: list[int], q: float) -> int | float:
    if not sorted_values:
        return 0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return sorted_values[low]
    weight = pos - low
    return round(sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight, 2)


def summarize_token_lengths(examples: list[dict[str, list[int]]]) -> dict[str, int | float]:
    if not examples:
        return {
            "count": 0,
            "prompt_min": 0,
            "prompt_median": 0,
            "prompt_p95": 0,
            "prompt_max": 0,
            "completion_min": 0,
            "completion_median": 0,
            "completion_p95": 0,
            "completion_max": 0,
            "total_min": 0,
            "total_median": 0,
            "total_p95": 0,
            "total_max": 0,
            "total_supervised_tokens": 0,
        }

    prompt_lens: list[int] = []
    completion_lens: list[int] = []
    total_lens: list[int] = []
    for ex in examples:
        labels = ex["labels"]
        prompt_len = sum(1 for tok in labels if tok == IGNORE_INDEX)
        comp_len = len(labels) - prompt_len
        prompt_lens.append(prompt_len)
        completion_lens.append(comp_len)
        total_lens.append(len(ex["input_ids"]))

    prompt_lens.sort()
    completion_lens.sort()
    total_lens.sort()

    return {
        "count": len(examples),
        "prompt_min": prompt_lens[0],
        "prompt_median": _percentile(prompt_lens, 0.50),
        "prompt_p95": _percentile(prompt_lens, 0.95),
        "prompt_max": prompt_lens[-1],
        "completion_min": completion_lens[0],
        "completion_median": _percentile(completion_lens, 0.50),
        "completion_p95": _percentile(completion_lens, 0.95),
        "completion_max": completion_lens[-1],
        "total_min": total_lens[0],
        "total_median": _percentile(total_lens, 0.50),
        "total_p95": _percentile(total_lens, 0.95),
        "total_max": total_lens[-1],
        "total_supervised_tokens": sum(completion_lens),
    }
