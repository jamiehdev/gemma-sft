"""Gemma 3 generation with Transformers: the code every GPU runner shares, and the direct GPU command."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import stat
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from scripts.common import (
    FEW_SHOT_STOP_SEQUENCES,
    build_few_shot_prompt,
    build_zero_shot_prompt,
    count_words,
    read_jsonl,
)
from scripts.generate import (
    append_jsonl_record,
    check_exemplars,
    filter_prompts,
    trim_at_stop_sequence,
)
from scripts.validate import validate_text
from train import adapter_lock, sft_utils

DEFAULT_MODEL_ID = "unsloth/gemma-3-12b-pt"
SPLIT_CHOICES = ("all", "dev", "holdout")
STOP_SEQUENCES = tuple(FEW_SHOT_STOP_SEQUENCES)
# per-prompt seed stride: attempts stay below it so seeds never collide across prompts
SEED_STRIDE = 100
# numpy/torch seeding (transformers.set_seed) accepts [0, 2**32 - 1]
MAX_SEED = 2**32 - 1
ADAPTER_CONFIG_FILE = "adapter_config.json"
ADAPTER_REQUIRED_FILES = (ADAPTER_CONFIG_FILE, "adapter_model.safetensors")
# where PEFT records, in adapter_config.json, the base model an adapter was trained on
ADAPTER_BASE_MODEL_KEY = "base_model_name_or_path"
SINGLE_POST_ID = "single"

GenerateFn = Callable[[str, int], dict[str, Any]]


class AdapterBaseChangedError(RuntimeError):
    """The adapter directory was replaced, while its base model loaded, by an adapter of another base model."""


@dataclass(frozen=True)
class GenerationConfig:
    attempts: int = 8
    min_paragraphs: int = 3
    max_paragraphs: int = 3
    min_words: int = 180
    max_words: int = 275
    temperature: float = 0.9
    top_p: float = 0.95
    min_p: float = 0.02
    max_new_tokens: int = 420
    seed: int = 42

    def __post_init__(self) -> None:
        errors: list[str] = []
        if not 1 <= self.attempts < SEED_STRIDE:
            errors.append(f"attempts must be in [1, {SEED_STRIDE - 1}], got {self.attempts}")
        if self.min_paragraphs < 1 or self.min_paragraphs > self.max_paragraphs:
            errors.append(
                f"paragraph range [{self.min_paragraphs}, {self.max_paragraphs}] must satisfy 1 <= min <= max"
            )
        if self.min_words < 1 or self.min_words > self.max_words:
            errors.append(f"word range [{self.min_words}, {self.max_words}] must satisfy 1 <= min <= max")
        for name, value in (("temperature", self.temperature), ("top_p", self.top_p), ("min_p", self.min_p)):
            if not math.isfinite(value):
                errors.append(f"{name} must be finite, got {value}")
        if self.temperature <= 0:
            errors.append(f"temperature must be > 0 for sampling, got {self.temperature}")
        if not 0 < self.top_p <= 1:
            errors.append(f"top_p must be in (0, 1], got {self.top_p}")
        if not 0 <= self.min_p < 1:
            errors.append(f"min_p must be in [0, 1), got {self.min_p}")
        if self.max_new_tokens < 1:
            errors.append(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")
        if not 0 <= self.seed <= MAX_SEED:
            errors.append(f"seed must be in [0, {MAX_SEED}], got {self.seed}")
        if errors:
            raise ValueError("Invalid generation config:\n" + "\n".join(errors))


@dataclass(frozen=True)
class PlanRequest:
    """What to generate from. An adapter is named by its run (Modal) or its local directory (direct runs).

    `notes` and `notes_file` are None when not given. Either one, even empty, asks for a single
    post: an empty value is a mistake to report, not a request for the batch.
    """

    prompts_jsonl: Path = Path("prompts/notes.jsonl")
    split: str = "dev"
    limit: int | None = None
    output_jsonl: str = ""
    notes: str | None = None
    notes_file: str | None = None
    zero_shot: bool = False
    adapter_run: str = ""
    adapter_dir: str = ""
    exemplars_jsonl: str = ""


@dataclass(frozen=True)
class InferPlan:
    run_mode: str
    prompt_rows: list[dict[str, Any]]
    prompt_texts: list[str]
    exemplars: list[dict[str, Any]]
    zero_shot: bool


def _is_nonempty_file(path: Path) -> bool:
    try:
        status = path.stat()
    except OSError:
        return False
    return stat.S_ISREG(status.st_mode) and status.st_size > 0


def read_adapter_config(adapter_dir: Path) -> dict[str, Any] | None:
    """The adapter's adapter_config.json, or None unless the file holds a JSON object."""
    try:
        config = json.loads((adapter_dir / ADAPTER_CONFIG_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # missing, unreadable, not UTF-8 or not JSON
        return None
    return config if isinstance(config, dict) else None


def is_complete_adapter(adapter_dir: Path) -> bool:
    """Whether the directory holds an adapter that can be loaded, as far as that shows without loading it.

    Every required file must be a regular file with content: an interrupted save or transfer
    leaves a file of zero bytes. The config must be the JSON object PEFT reads.
    """
    return (
        all(_is_nonempty_file(adapter_dir / filename) for filename in ADAPTER_REQUIRED_FILES)
        and read_adapter_config(adapter_dir) is not None
    )


def read_adapter_base_model(adapter_dir: Path) -> str | None:
    """The base model the adapter's config says it was trained on, or None when it names none."""
    config = read_adapter_config(adapter_dir)
    if config is None:
        return None
    recorded = config.get(ADAPTER_BASE_MODEL_KEY)
    return recorded if isinstance(recorded, str) and recorded.strip() else None


def resolve_model_id(explicit_model_id: str | None, adapter_dir: Path | None) -> str:
    """The base model to load: the one asked for, else the one the adapter was trained on, else the default.

    PEFT merges an adapter into any base model it is handed, so an adapter without an explicit
    model id gets the base that its own config records. `explicit_model_id` is None when no
    model id was given. One that was given is used as it is, and must not be blank.
    """
    if explicit_model_id is not None:
        model_id = explicit_model_id.strip()
        if not model_id:
            raise ValueError("--model-id must not be empty")
        return model_id
    recorded_model_id = read_adapter_base_model(adapter_dir) if adapter_dir is not None else None
    return recorded_model_id or DEFAULT_MODEL_ID


def resolve_local_adapter_dir(adapter_dir: str) -> Path:
    """The local directory of a complete adapter, checked before the ~24 GB base model is loaded."""
    adapter_path = Path(adapter_dir)
    if not is_complete_adapter(adapter_path):
        raise FileNotFoundError(f"No complete adapter ({', '.join(ADAPTER_REQUIRED_FILES)}) in {adapter_path}")
    return adapter_path


def check_prompt_mode(exemplars: list[dict[str, Any]], *, zero_shot: bool, adapter_run: str) -> None:
    """Enforce the prompt policy shared by CLI planning and the deployed GemmaWriter methods.

    Zero-shot and adapter runs take no exemplars; Base few-shot needs at least one
    exemplar with a non-empty id, notes and post.
    """
    if zero_shot or adapter_run:
        if exemplars:
            raise ValueError("Zero-shot and adapter runs take no exemplars")
        return
    exemplar_errors = check_exemplars(exemplars)
    if exemplar_errors:
        raise ValueError("Invalid exemplars:\n" + "\n".join(exemplar_errors))


def validate_prompt_rows(prompt_rows: list[dict[str, Any]]) -> None:
    """Require a unique non-empty string id and non-blank string notes on every prompt row."""
    errors: list[str] = []
    seen_ids: set[str] = set()
    for idx, row in enumerate(prompt_rows):
        row_id = row.get("id")
        if not isinstance(row_id, str) or not row_id.strip():
            errors.append(f"prompt row {idx}: id must be a non-empty string, got {row_id!r}")
        elif row_id in seen_ids:
            errors.append(f"prompt {row_id!r}: duplicate id")
        else:
            seen_ids.add(row_id)
        notes = row.get("notes")
        if not isinstance(notes, str) or not notes.strip():
            errors.append(f"prompt row {idx} ({row_id!r}): notes must be a non-empty string, got {notes!r}")
    if errors:
        raise ValueError("Invalid prompt rows:\n" + "\n".join(errors))


def build_prompt_text(notes: str, exemplars: list[dict[str, Any]]) -> str:
    if exemplars:
        return build_few_shot_prompt(exemplars, notes)
    return build_zero_shot_prompt(notes)


def attempt_seed(base_seed: int, prompt_idx: int, attempt_idx: int) -> int:
    # wrap into the legal seed range; offsets below 2**32 stay distinct, so seeds never collide
    return (base_seed + prompt_idx * SEED_STRIDE + attempt_idx) % (MAX_SEED + 1)


def classify_finish(
    stop_hit: str | None,
    generation_tokens: int,
    max_new_tokens: int,
    *,
    eos_hit: bool = False,
) -> str:
    if stop_hit is not None:
        return "stop"
    # EOS on the last permitted token is still a natural end, not a budget cut
    if eos_hit or generation_tokens < max_new_tokens:
        return "eos"
    return "length"


def validate_candidate(text: str, config: GenerationConfig) -> dict[str, Any]:
    return validate_text(
        text,
        min_words=config.min_words,
        max_words=config.max_words,
        min_paragraphs=config.min_paragraphs,
        max_paragraphs=config.max_paragraphs,
    )


def run_attempts(
    prompt_text: str,
    *,
    prompt_idx: int,
    config: GenerationConfig,
    generate_fn: GenerateFn,
) -> list[dict[str, Any]]:
    attempts_log: list[dict[str, Any]] = []
    for attempt_idx in range(config.attempts):
        seed = attempt_seed(config.seed, prompt_idx, attempt_idx)
        result = generate_fn(prompt_text, seed)
        trimmed, stop_hit = trim_at_stop_sequence(result["raw_text"], list(STOP_SEQUENCES))
        text = trimmed.strip()
        finish_reason = classify_finish(
            stop_hit,
            result["generation_tokens"],
            config.max_new_tokens,
            eos_hit=result.get("eos_hit", False),
        )
        validation = validate_candidate(text, config)
        if finish_reason == "length":
            validation = {
                **validation,
                "valid": False,
                "errors": [
                    *validation["errors"],
                    f"truncated at max_new_tokens={config.max_new_tokens} without a stop sequence or EOS",
                ],
            }
        attempts_log.append(
            {
                "attempt": attempt_idx + 1,
                "seed": seed,
                "text": text,
                "stop_hit": stop_hit,
                "finish_reason": finish_reason,
                "prompt_tokens": result["prompt_tokens"],
                "generation_tokens": result["generation_tokens"],
                "elapsed_s": result["elapsed_s"],
                "validation": validation,
            }
        )
        if validation["valid"]:
            break
    return attempts_log


def build_result_row(
    prompt_row: dict[str, Any],
    *,
    model_id: str,
    adapter_run: str,
    zero_shot: bool,
    config: GenerationConfig,
    attempts_log: list[dict[str, Any]],
    elapsed_s: float,
) -> dict[str, Any]:
    selected = next((entry for entry in attempts_log if entry["validation"]["valid"]), None)
    selected_text = selected["text"] if selected is not None else ""
    return {
        "id": prompt_row["id"],
        "split": prompt_row.get("split"),
        "canary": prompt_row.get("canary", False),
        "topic": prompt_row.get("topic"),
        "model": model_id,
        "adapter_run": adapter_run or None,
        "zero_shot": zero_shot,
        "status": "ok" if selected is not None else "failed",
        "failure_reason": None if selected is not None else f"no valid candidate in {config.attempts} attempts",
        "valid": selected is not None,
        "text": selected_text,
        "selected_text": selected_text,
        "selected_attempt": selected["attempt"] if selected is not None else None,
        "attempts_used": len(attempts_log),
        "elapsed_s": round(elapsed_s, 3),
        "generation_config": asdict(config),
        "attempts": attempts_log,
    }


def generate_row(
    prompt_row: dict[str, Any],
    *,
    prompt_idx: int,
    exemplars: list[dict[str, Any]],
    model_id: str,
    adapter_run: str,
    config: GenerationConfig,
    generate_fn: GenerateFn,
) -> dict[str, Any]:
    started = time.perf_counter()
    prompt_text = build_prompt_text(prompt_row["notes"], exemplars)
    attempts_log = run_attempts(prompt_text, prompt_idx=prompt_idx, config=config, generate_fn=generate_fn)
    return build_result_row(
        prompt_row,
        model_id=model_id,
        adapter_run=adapter_run,
        zero_shot=not exemplars,
        config=config,
        attempts_log=attempts_log,
        elapsed_s=time.perf_counter() - started,
    )


def read_single_post_notes(request: PlanRequest) -> str | None:
    """The notes of a single-post request, or None when the request names neither source and is a batch.

    A source that was named and holds no notes is refused here, before any output file is
    touched: falling back to the batch would replace the output file of earlier posts.
    """
    if request.notes is not None and request.notes_file is not None:
        raise ValueError("Pass only one of --notes or --notes-file")
    if request.notes is not None:
        source = "--notes"
        notes_text = request.notes
    elif request.notes_file is not None:
        if not request.notes_file.strip():
            raise ValueError("--notes-file must name a file, got an empty path")
        notes_path = Path(request.notes_file)
        if not notes_path.is_file():
            raise ValueError(f"--notes-file {request.notes_file!r} is not a file")
        source = f"--notes-file {request.notes_file!r}"
        notes_text = notes_path.read_text(encoding="utf-8")
    else:
        return None
    if not notes_text.strip():
        raise ValueError(f"{source} holds no notes")
    return notes_text.strip()


def build_plan(request: PlanRequest) -> InferPlan:
    single_post_notes = read_single_post_notes(request)
    if request.split not in SPLIT_CHOICES:
        raise ValueError(f"Unsupported split {request.split!r}; expected one of {SPLIT_CHOICES}")
    if request.limit is not None and request.limit < 1:
        raise ValueError(f"--limit must be >= 1, got {request.limit}")

    if request.adapter_run:
        sft_utils.validate_run_name(request.adapter_run)

    # an adapter is trained on the zero-shot prompt, so naming one selects it
    use_zero_shot = request.zero_shot or bool(request.adapter_run or request.adapter_dir)
    if use_zero_shot and request.exemplars_jsonl:
        raise ValueError(
            "--exemplars-jsonl is only used for few-shot Base runs; drop it, or drop --zero-shot and the adapter"
        )
    if not use_zero_shot and not request.exemplars_jsonl:
        raise ValueError("Base few-shot needs --exemplars-jsonl; pass --zero-shot or an adapter otherwise")
    exemplars = read_jsonl(Path(request.exemplars_jsonl)) if request.exemplars_jsonl else []
    check_prompt_mode(exemplars, zero_shot=use_zero_shot, adapter_run=request.adapter_run)

    if single_post_notes is not None:
        prompt_rows = [{"id": SINGLE_POST_ID, "notes": single_post_notes}]
        run_mode = "single"
    else:
        if not request.output_jsonl:
            raise ValueError("--output-jsonl is required in batch mode")
        prompt_rows = filter_prompts(
            read_jsonl(request.prompts_jsonl), split=request.split, canary_only=False, limit=request.limit
        )
        if not prompt_rows:
            raise ValueError(f"No prompts in {request.prompts_jsonl} matched split={request.split!r}")
        run_mode = "batch"

    validate_prompt_rows(prompt_rows)
    prompt_texts = [build_prompt_text(row["notes"], exemplars) for row in prompt_rows]
    return InferPlan(
        run_mode=run_mode,
        prompt_rows=prompt_rows,
        prompt_texts=prompt_texts,
        exemplars=exemplars,
        zero_shot=use_zero_shot,
    )


def run_dry_run(
    plan: InferPlan,
    *,
    config: GenerationConfig,
    model_id: str | None,
    adapter_run: str,
    output_jsonl: str,
) -> dict[str, Any]:
    """The summary of a plan. `model_id` is None when only the machine that holds the adapter can name its base."""
    prompt_words = [count_words(text) for text in plan.prompt_texts]
    last_prompt_idx = len(plan.prompt_texts) - 1
    summary: dict[str, Any] = {
        "mode": "dry-run",
        "run_mode": plan.run_mode,
        "model_id": model_id,
        "adapter_run": adapter_run or None,
        "zero_shot": plan.zero_shot,
        "exemplars": len(plan.exemplars),
        "prompts": len(plan.prompt_rows),
        "prompt_ids": [str(row["id"]) for row in plan.prompt_rows],
        "generation_config": asdict(config),
        "stop_sequences": list(STOP_SEQUENCES),
        "seed_range": [
            attempt_seed(config.seed, 0, 0),
            attempt_seed(config.seed, last_prompt_idx, config.attempts - 1),
        ],
        "min_prompt_words": min(prompt_words),
        "max_prompt_words": max(prompt_words),
        "sample_prompt_chars": len(plan.prompt_texts[0]),
    }
    if plan.run_mode == "batch":
        summary["output_jsonl"] = output_jsonl
    return summary


def load_model_and_tokenizer(
    model_id: str,
    adapter_dir: Path | None = None,
    *,
    lock_adapter: bool = True,
    model_id_from_adapter: bool = False,
) -> tuple[Any, Any]:
    """Load the base model in bf16 on the GPU, with the adapter in adapter_dir merged in when one is given.

    PEFT reads the adapter's config and its weights one after the other. A local adapter directory
    can be replaced by a training run or a download between the two, so both reads happen under
    the directory's lock, which a publication also holds. `lock_adapter=False` is for a directory
    that is never written again, such as one execution's adapter on the Modal volume.

    `model_id` is the base that `resolve_model_id` chose. Merging into a base other than the one
    the adapter's config records is allowed when that base was asked for, since one model has
    several names, and is never silent: the warning is about the adapter files that are merged,
    read under the same lock.

    `model_id_from_adapter` says that nobody asked for `model_id`: it is what the adapter directory
    recorded before the base model loaded. The directory can be replaced during that load, which
    takes minutes and holds no lock. If the adapter that is there afterwards was trained on
    another base, nothing is merged, and the load raises AdapterBaseChangedError.
    """
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch
    from transformers import AutoTokenizer, Gemma3ForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = Gemma3ForConditionalGeneration.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    if adapter_dir is not None:
        from peft import PeftModel

        # the lock is held for the adapter's files alone, not for the base model load above or the merge below
        with adapter_lock.exclusive(adapter_dir) if lock_adapter else contextlib.nullcontext():
            if model_id_from_adapter:
                adapter_model_id = resolve_model_id(None, adapter_dir)
                if adapter_model_id != model_id:
                    raise AdapterBaseChangedError(
                        f"the adapter in {adapter_dir} was replaced while its base model {model_id!r} loaded, "
                        f"and the adapter there now was trained on {adapter_model_id!r}. Nothing was merged "
                        "or generated: run the command again to load that base model, or pass --model-id "
                        "to choose one"
                    )
            else:
                recorded_model_id = read_adapter_base_model(adapter_dir)
                if recorded_model_id is not None and recorded_model_id != model_id:
                    print(
                        f"WARNING: merging the adapter in {adapter_dir}, trained on {recorded_model_id!r}, "
                        f"into the base model {model_id!r}",
                        file=sys.stderr,
                        flush=True,
                    )
            adapted_model = PeftModel.from_pretrained(model, str(adapter_dir))
        model = adapted_model.merge_and_unload()
    model.eval()
    return model, tokenizer


def hf_generate(model: Any, tokenizer: Any, prompt_text: str, seed: int, config: GenerationConfig) -> dict[str, Any]:
    import torch
    from transformers import set_seed

    set_seed(seed)
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    prompt_tokens = int(inputs["input_ids"].shape[1])
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            do_sample=True,
            temperature=config.temperature,
            top_p=config.top_p,
            min_p=config.min_p,
            max_new_tokens=config.max_new_tokens,
            stop_strings=list(STOP_SEQUENCES),
            tokenizer=tokenizer,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_ids = output[0, prompt_tokens:]
    configured_eos = model.generation_config.eos_token_id
    eos_ids = {tokenizer.eos_token_id, *(configured_eos if isinstance(configured_eos, list) else [configured_eos])}
    return {
        "raw_text": tokenizer.decode(new_ids, skip_special_tokens=True),
        "prompt_tokens": prompt_tokens,
        "generation_tokens": int(new_ids.shape[0]),
        "eos_hit": int(new_ids[-1]) in eos_ids,
        "elapsed_s": round(time.perf_counter() - started, 3),
    }


def write_result_rows(
    plan: InferPlan,
    rows: Iterable[dict[str, Any]],
    *,
    config: GenerationConfig,
    output_jsonl: str,
) -> None:
    """Write each generated row as it arrives: one post is printed, and a batch starts its output file empty."""
    if plan.run_mode == "single":
        (row,) = rows
        if output_jsonl:
            append_jsonl_record(Path(output_jsonl), row)
        print(json.dumps({key: value for key, value in row.items() if key != "attempts"}, indent=2))
        print(row["selected_text"] or f"No valid draft: {row['failure_reason']}")
        return

    output_path = Path(output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("", encoding="utf-8")
    valid_count = 0
    for written, row in enumerate(rows, start=1):
        append_jsonl_record(output_path, row)
        valid_count += int(row["valid"])
        print(
            f"[{written}/{len(plan.prompt_rows)}] {row['id']} status={row['status']} "
            f"attempts={row['attempts_used']}/{config.attempts} elapsed_s={row['elapsed_s']}",
            flush=True,
        )
    print(f"Wrote {len(plan.prompt_rows)} rows to {output_path} ({valid_count} valid)", flush=True)


def run_local_inference(
    plan: InferPlan,
    *,
    config: GenerationConfig,
    model_id: str,
    model_id_from_adapter: bool,
    adapter_dir: Path | None,
    output_jsonl: str,
) -> None:
    """Generate the plan's rows on this machine's CUDA GPU; without one, fail before any model is downloaded.

    `model_id_from_adapter` says that `model_id` was not asked for, as `load_model_and_tokenizer` reads it.
    """
    sft_utils.ensure_cuda_gpu_available()
    model, tokenizer = load_model_and_tokenizer(model_id, adapter_dir, model_id_from_adapter=model_id_from_adapter)
    # rows name their adapter in adapter_run: its directory here, its run name on Modal
    adapter_run = str(adapter_dir) if adapter_dir is not None else ""

    def generate_fn(prompt_text: str, seed: int) -> dict[str, Any]:
        return hf_generate(model, tokenizer, prompt_text, seed, config)

    rows = (
        generate_row(
            prompt_row,
            prompt_idx=prompt_idx,
            exemplars=plan.exemplars,
            model_id=model_id,
            adapter_run=adapter_run,
            config=config,
            generate_fn=generate_fn,
        )
        for prompt_idx, prompt_row in enumerate(plan.prompt_rows)
    )
    write_result_rows(plan, rows, config=config, output_jsonl=output_jsonl)


def add_generation_arguments(parser: argparse.ArgumentParser) -> None:
    """The arguments every GPU generation command takes."""
    parser.add_argument("--prompts-jsonl", type=Path, default=Path("prompts/notes.jsonl"))
    parser.add_argument("--split", choices=SPLIT_CHOICES, default="dev")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-jsonl", type=str, default="")
    # None tells a source that was not given from one given empty, which is refused
    parser.add_argument("--notes", type=str, default=None)
    parser.add_argument("--notes-file", type=str, default=None)
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help=f"Base model. Default: the one an adapter's config records, else {DEFAULT_MODEL_ID}.",
    )
    parser.add_argument("--zero-shot", action="store_true")
    parser.add_argument("--exemplars-jsonl", type=str, default="")
    parser.add_argument("--attempts", type=int, default=8)
    parser.add_argument("--min-paragraphs", type=int, default=3)
    parser.add_argument("--max-paragraphs", type=int, default=3)
    parser.add_argument("--min-words", type=int, default=180)
    parser.add_argument("--max-words", type=int, default=275)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--min-p", type=float, default=0.02)
    parser.add_argument("--max-new-tokens", type=int, default=420)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")


def plan_from_args(
    args: argparse.Namespace,
    *,
    adapter_run: str = "",
    adapter_dir: str = "",
) -> tuple[GenerationConfig, InferPlan]:
    """The generation config and plan that parsed arguments describe; a bad request raises ValueError or OSError."""
    config = GenerationConfig(
        attempts=args.attempts,
        min_paragraphs=args.min_paragraphs,
        max_paragraphs=args.max_paragraphs,
        min_words=args.min_words,
        max_words=args.max_words,
        temperature=args.temperature,
        top_p=args.top_p,
        min_p=args.min_p,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    plan = build_plan(
        PlanRequest(
            prompts_jsonl=args.prompts_jsonl,
            split=args.split,
            limit=args.limit,
            output_jsonl=args.output_jsonl,
            notes=args.notes,
            notes_file=args.notes_file,
            zero_shot=args.zero_shot,
            adapter_run=adapter_run,
            adapter_dir=adapter_dir,
            exemplars_jsonl=args.exemplars_jsonl,
        )
    )
    return config, plan


def cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gemma-3-12B-pt generation on this machine's CUDA GPU.")
    parser.add_argument(
        "--adapter-dir",
        type=str,
        default="",
        help="Local PEFT adapter directory, as training leaves in <output_dir>/peft; selects the zero-shot prompt.",
    )
    add_generation_arguments(parser)
    args = parser.parse_args(argv)

    try:
        config, plan = plan_from_args(args, adapter_dir=args.adapter_dir)
        adapter_dir = resolve_local_adapter_dir(args.adapter_dir) if args.adapter_dir else None
        model_id = resolve_model_id(args.model_id, adapter_dir)
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        summary = run_dry_run(
            plan,
            config=config,
            model_id=model_id,
            adapter_run=args.adapter_dir,
            output_jsonl=args.output_jsonl,
        )
        print(json.dumps(summary, indent=2))
        return 0

    try:
        run_local_inference(
            plan,
            config=config,
            model_id=model_id,
            model_id_from_adapter=args.model_id is None,
            adapter_dir=adapter_dir,
            output_jsonl=args.output_jsonl,
        )
    except (sft_utils.GpuUnavailableError, AdapterBaseChangedError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
