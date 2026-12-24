# no `from __future__ import annotations`: modal.parameter() needs real (not string) class annotations
import argparse
import json
import math
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import modal

try:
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
    from train import modal_train_gemma12b as train_app
    from train import sft_utils
except ImportError:
    # `python train/modal_infer.py` puts train/ (not the project root) on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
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
    from train import modal_train_gemma12b as train_app
    from train import sft_utils

APP_NAME = "gemma3-12b-pt-infer"
VOLUME_NAME = train_app.VOLUME_NAME
VOLUME_MOUNT_PATH = train_app.VOLUME_MOUNT_PATH
HF_CACHE_PATH = f"{VOLUME_MOUNT_PATH}/hf_cache"
DEFAULT_MODEL_ID = "unsloth/gemma-3-12b-pt"
# Gemma-3-12B BF16 weights are ~24 GB, so 24 GB cards (A10G, L4) cannot hold them plus a KV cache
SUPPORTED_GPUS = ("L40S", "A100-40GB", "A100-80GB", "H100")
DEFAULT_GPU = "L40S"
SPLIT_CHOICES = ("all", "dev", "holdout")
STOP_SEQUENCES = tuple(FEW_SHOT_STOP_SEQUENCES)
# per-prompt seed stride: attempts stay below it so seeds never collide across prompts
SEED_STRIDE = 100
# numpy/torch seeding (transformers.set_seed) accepts [0, 2**32 - 1]
MAX_SEED = 2**32 - 1
ADAPTER_CONFIG_FILE = "adapter_config.json"
ADAPTER_REQUIRED_FILES = (ADAPTER_CONFIG_FILE, "adapter_model.safetensors")
SINGLE_POST_ID = "single"
IDLE_SCALEDOWN_SECONDS = 60
CALL_TIMEOUT_SECONDS = 60 * 60 * 3

# same locked uv_sync layer and `train` source as the training app, so Modal reuses its cached image layers
image = train_app.image.add_local_python_source("scripts")
app = modal.App(APP_NAME)
volume = train_app.volume

GenerateFn = Callable[[str, int], dict[str, Any]]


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
    prompts_jsonl: Path = Path("prompts/notes.jsonl")
    split: str = "dev"
    limit: int | None = None
    output_jsonl: str = ""
    notes: str = ""
    notes_file: str = ""
    zero_shot: bool = False
    adapter_run: str = ""
    exemplars_jsonl: str = ""


@dataclass(frozen=True)
class InferPlan:
    run_mode: str
    prompt_rows: list[dict[str, Any]]
    prompt_texts: list[str]
    exemplars: list[dict[str, Any]]
    zero_shot: bool


def validate_gpu(gpu: str) -> None:
    if gpu not in SUPPORTED_GPUS:
        raise ValueError(f"Unsupported gpu {gpu!r}; expected one of {SUPPORTED_GPUS}")


def adapter_pointer_path(adapter_run: str, mount_path: str = VOLUME_MOUNT_PATH) -> Path:
    """The file training publishes last: it names the adapter directory of the run's newest execution."""
    return Path(mount_path) / train_app.latest_pointer_path(adapter_run)


def adapter_dir_candidates(adapter_run: str, mount_path: str = VOLUME_MOUNT_PATH) -> tuple[Path, Path]:
    """Where adapters trained before per-execution directories were saved, searched when no pointer exists."""
    run_dir = Path(mount_path) / train_app.ADAPTERS_DIR / adapter_run
    return run_dir / "peft", run_dir


def _is_complete_adapter(adapter_dir: Path) -> bool:
    return all((adapter_dir / filename).is_file() for filename in ADAPTER_REQUIRED_FILES)


def resolve_adapter_dir(adapter_run: str, mount_path: str = VOLUME_MOUNT_PATH) -> Path:
    """Find the adapter a run name selects: the execution its LATEST pointer names, else a legacy directory.

    The pointer must hold runs/<adapter_run>/<run_id>/adapter, so it can never lead outside that
    run's executions. A pointer that exists is final: a bad one is an error, not a reason to fall back.
    """
    sft_utils.validate_run_name(adapter_run)
    pointer_path = adapter_pointer_path(adapter_run, mount_path)
    if pointer_path.is_file():
        remote_adapter_dir = pointer_path.read_text(encoding="utf-8").strip()
        if not train_app.is_execution_adapter_dir(remote_adapter_dir, adapter_run):
            expected_shape = f"{train_app.RUNS_DIR}/{adapter_run}/<run_id>/{train_app.EXECUTION_ADAPTER_SUBDIR}"
            raise ValueError(f"{pointer_path} must name {expected_shape}, got {remote_adapter_dir!r}")
        adapter_dir = Path(mount_path) / remote_adapter_dir
        if not _is_complete_adapter(adapter_dir):
            raise FileNotFoundError(
                f"No complete adapter ({', '.join(ADAPTER_REQUIRED_FILES)}) for run {adapter_run!r} "
                f"in {adapter_dir}, named by {pointer_path}"
            )
        return adapter_dir
    candidates = adapter_dir_candidates(adapter_run, mount_path)
    for candidate in candidates:
        if _is_complete_adapter(candidate):
            return candidate
    searched = ", ".join(str(candidate) for candidate in (pointer_path, *candidates))
    raise FileNotFoundError(
        f"No complete adapter ({', '.join(ADAPTER_REQUIRED_FILES)}) for run {adapter_run!r} in: {searched}"
    )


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


def build_plan(request: PlanRequest) -> InferPlan:
    if request.notes and request.notes_file:
        raise ValueError("Pass only one of --notes or --notes-file")
    if request.split not in SPLIT_CHOICES:
        raise ValueError(f"Unsupported split {request.split!r}; expected one of {SPLIT_CHOICES}")
    if request.limit is not None and request.limit < 1:
        raise ValueError(f"--limit must be >= 1, got {request.limit}")

    if request.adapter_run:
        sft_utils.validate_run_name(request.adapter_run)

    use_zero_shot = request.zero_shot or bool(request.adapter_run)
    if use_zero_shot and request.exemplars_jsonl:
        raise ValueError("--exemplars-jsonl is only used for few-shot Base runs; drop it or --zero-shot/--adapter-run")
    if not use_zero_shot and not request.exemplars_jsonl:
        raise ValueError("Base few-shot needs --exemplars-jsonl; pass --zero-shot or --adapter-run otherwise")
    exemplars = read_jsonl(Path(request.exemplars_jsonl)) if request.exemplars_jsonl else []
    check_prompt_mode(exemplars, zero_shot=use_zero_shot, adapter_run=request.adapter_run)

    if request.notes or request.notes_file:
        notes_text = request.notes or Path(request.notes_file).read_text(encoding="utf-8")
        prompt_rows = [{"id": SINGLE_POST_ID, "notes": notes_text.strip()}]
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
    model_id: str,
    adapter_run: str,
    gpu: str,
    output_jsonl: str,
) -> dict[str, Any]:
    prompt_words = [count_words(text) for text in plan.prompt_texts]
    last_prompt_idx = len(plan.prompt_texts) - 1
    summary: dict[str, Any] = {
        "mode": "dry-run",
        "run_mode": plan.run_mode,
        "app_name": APP_NAME,
        "volume_name": VOLUME_NAME,
        "hf_cache": HF_CACHE_PATH,
        "model_id": model_id,
        "adapter_run": adapter_run or None,
        "adapter_pointer_path": str(adapter_pointer_path(adapter_run)) if adapter_run else None,
        "adapter_dir_candidates": (
            [str(path) for path in adapter_dir_candidates(adapter_run)] if adapter_run else []
        ),
        "gpu": gpu,
        "scaledown_window": IDLE_SCALEDOWN_SECONDS,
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


def load_model_and_tokenizer(model_id: str, adapter_run: str) -> tuple[Any, Any]:
    # fail on a missing or incomplete adapter before the cold ~24 GB base model load
    adapter_dir = resolve_adapter_dir(adapter_run) if adapter_run else None

    import os

    os.environ["HF_HOME"] = HF_CACHE_PATH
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

        model = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
    model.eval()
    # persist any first-time base weight download so later containers read it from the volume
    volume.commit()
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


@app.cls(
    image=image,
    gpu=DEFAULT_GPU,
    timeout=CALL_TIMEOUT_SECONDS,
    scaledown_window=IDLE_SCALEDOWN_SECONDS,
    volumes={VOLUME_MOUNT_PATH: volume},
)
class GemmaWriter:
    model_id: str = modal.parameter(default=DEFAULT_MODEL_ID)
    adapter_run: str = modal.parameter(default="")

    @modal.enter()
    def load(self) -> None:
        self.model, self.tokenizer = load_model_and_tokenizer(self.model_id, self.adapter_run)

    def _check_request(self, prompt_rows: list[dict[str, Any]], exemplars: list[dict[str, Any]]) -> None:
        validate_prompt_rows(prompt_rows)
        # deployed callers select zero-shot by sending no exemplars
        check_prompt_mode(exemplars, zero_shot=not exemplars, adapter_run=self.adapter_run)

    def _row(
        self,
        prompt_row: dict[str, Any],
        prompt_idx: int,
        exemplars: list[dict[str, Any]],
        config: GenerationConfig,
    ) -> dict[str, Any]:
        return generate_row(
            prompt_row,
            prompt_idx=prompt_idx,
            exemplars=exemplars,
            model_id=self.model_id,
            adapter_run=self.adapter_run,
            config=config,
            generate_fn=lambda prompt_text, seed: hf_generate(self.model, self.tokenizer, prompt_text, seed, config),
        )

    @modal.method()
    def generate_post(
        self,
        notes: str,
        exemplars: list[dict[str, Any]] | None = None,
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        prompt_row = {"id": SINGLE_POST_ID, "notes": notes}
        selected_exemplars = exemplars or []
        self._check_request([prompt_row], selected_exemplars)
        return self._row(prompt_row, 0, selected_exemplars, GenerationConfig(**(config or {})))

    @modal.method()
    def generate_batch(
        self,
        prompt_rows: list[dict[str, Any]],
        exemplars: list[dict[str, Any]],
        config: dict[str, Any],
    ) -> Iterator[dict[str, Any]]:
        self._check_request(prompt_rows, exemplars)
        generation_config = GenerationConfig(**config)
        for prompt_idx, prompt_row in enumerate(prompt_rows):
            yield self._row(prompt_row, prompt_idx, exemplars, generation_config)


@app.local_entrypoint()
def modal_main(
    prompts_jsonl: str = "prompts/notes.jsonl",
    split: str = "dev",
    limit: int | None = None,
    output_jsonl: str = "",
    notes: str = "",
    notes_file: str = "",
    model_id: str = DEFAULT_MODEL_ID,
    adapter_run: str = "",
    zero_shot: bool = False,
    exemplars_jsonl: str = "",
    gpu: str = DEFAULT_GPU,
    attempts: int = 8,
    min_paragraphs: int = 3,
    max_paragraphs: int = 3,
    min_words: int = 180,
    max_words: int = 275,
    temperature: float = 0.9,
    top_p: float = 0.95,
    min_p: float = 0.02,
    max_new_tokens: int = 420,
    seed: int = 42,
    dry_run: bool = False,
) -> None:
    validate_gpu(gpu)
    config = GenerationConfig(
        attempts=attempts,
        min_paragraphs=min_paragraphs,
        max_paragraphs=max_paragraphs,
        min_words=min_words,
        max_words=max_words,
        temperature=temperature,
        top_p=top_p,
        min_p=min_p,
        max_new_tokens=max_new_tokens,
        seed=seed,
    )
    plan = build_plan(
        PlanRequest(
            prompts_jsonl=Path(prompts_jsonl),
            split=split,
            limit=limit,
            output_jsonl=output_jsonl,
            notes=notes,
            notes_file=notes_file,
            zero_shot=zero_shot,
            adapter_run=adapter_run,
            exemplars_jsonl=exemplars_jsonl,
        )
    )
    if dry_run:
        summary = run_dry_run(
            plan, config=config, model_id=model_id, adapter_run=adapter_run, gpu=gpu, output_jsonl=output_jsonl
        )
        print(json.dumps(summary, indent=2))
        return

    writer = GemmaWriter.with_options(gpu=gpu)(model_id=model_id, adapter_run=adapter_run)
    if plan.run_mode == "single":
        row = writer.generate_post.remote(plan.prompt_rows[0]["notes"], plan.exemplars, asdict(config))
        if output_jsonl:
            append_jsonl_record(Path(output_jsonl), row)
        print(json.dumps({key: value for key, value in row.items() if key != "attempts"}, indent=2))
        print(row["selected_text"] or f"No valid draft: {row['failure_reason']}")
        return

    output_path = Path(output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("", encoding="utf-8")
    valid_count = 0
    for written, row in enumerate(
        writer.generate_batch.remote_gen(plan.prompt_rows, plan.exemplars, asdict(config)), start=1
    ):
        append_jsonl_record(output_path, row)
        valid_count += int(row["valid"])
        print(
            f"[{written}/{len(plan.prompt_rows)}] {row['id']} status={row['status']} "
            f"attempts={row['attempts_used']}/{config.attempts} elapsed_s={row['elapsed_s']}",
            flush=True,
        )
    print(f"Wrote {len(plan.prompt_rows)} rows to {output_path} ({valid_count} valid)", flush=True)


def cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gemma-3-12B-pt Modal inference/eval runner (local --dry-run; live runs use `modal run`)."
    )
    parser.add_argument("--prompts-jsonl", type=Path, default=Path("prompts/notes.jsonl"))
    parser.add_argument("--split", choices=SPLIT_CHOICES, default="dev")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-jsonl", type=str, default="")
    parser.add_argument("--notes", type=str, default="")
    parser.add_argument("--notes-file", type=str, default="")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--adapter-run", type=str, default="")
    parser.add_argument("--zero-shot", action="store_true")
    parser.add_argument("--exemplars-jsonl", type=str, default="")
    parser.add_argument("--gpu", choices=SUPPORTED_GPUS, default=DEFAULT_GPU)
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
    args = parser.parse_args(argv)

    if not args.dry_run:
        parser.error("Use `modal run train/modal_infer.py ...` for live GPU inference.")

    try:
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
                adapter_run=args.adapter_run,
                exemplars_jsonl=args.exemplars_jsonl,
            )
        )
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    summary = run_dry_run(
        plan,
        config=config,
        model_id=args.model_id,
        adapter_run=args.adapter_run,
        gpu=args.gpu,
        output_jsonl=args.output_jsonl,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
