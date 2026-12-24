from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

try:
    from scripts.common import (
        FEW_SHOT_STOP_SEQUENCES,
        VERIFIED_MLX_MODEL,
        VERIFIED_OLMO_MODEL,
        build_few_shot_prompt,
        build_zero_shot_prompt,
        count_words,
        read_jsonl,
    )
    from scripts.validate import validate_text
except ImportError:
    from common import (
        FEW_SHOT_STOP_SEQUENCES,
        VERIFIED_MLX_MODEL,
        VERIFIED_OLMO_MODEL,
        build_few_shot_prompt,
        build_zero_shot_prompt,
        count_words,
        read_jsonl,
    )
    from validate import validate_text

DEFAULT_MLX_CACHE_LIMIT_BYTES = 512 * 1024 * 1024


def server_commands() -> dict[str, str]:
    return {
        "local_mlx_gemma3_12b_pt_q4": (
            f"uvx --from mlx-lm mlx_lm.server --model {VERIFIED_MLX_MODEL} --port 8080 "
            f"--prompt-cache-size 1 --prompt-cache-bytes {DEFAULT_MLX_CACHE_LIMIT_BYTES}"
        ),
        "remote_modal_olmo2_32b_bf16": (
            f"vllm serve {VERIFIED_OLMO_MODEL} --dtype bfloat16 --host 127.0.0.1 --port 8000 "
            "--max-model-len 8192"
        ),
    }


def trim_at_stop_sequence(text: str, stop_sequences: list[str]) -> tuple[str, str | None]:
    earliest_idx: int | None = None
    matched_stop: str | None = None
    for stop in stop_sequences:
        if not stop:
            continue
        idx = text.find(stop)
        if idx != -1 and (earliest_idx is None or idx < earliest_idx):
            earliest_idx = idx
            matched_stop = stop
    if earliest_idx is not None:
        return text[:earliest_idx], matched_stop
    return text, None


def append_jsonl_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=True) + "\n")
        handle.flush()


def load_completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    rows = read_jsonl(path)
    return {str(row["id"]) for row in rows if row.get("id") is not None}


def load_mlx_engine(
    model_id: str,
    cache_limit_bytes: int = DEFAULT_MLX_CACHE_LIMIT_BYTES,
    adapter_path: str | None = None,
) -> tuple[Any, Any, Any, Any, Any]:
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(cache_limit_bytes)
    if adapter_path is not None:
        model, tokenizer = mlx_lm.load(model_id, adapter_path=adapter_path)
    else:
        model, tokenizer = mlx_lm.load(model_id)
    return model, tokenizer, mx, mlx_lm.stream_generate, make_sampler


def generate_mlx_local(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    min_p: float,
    stop_sequences: list[str],
    mx_module: Any,
    stream_generate_fn: Any,
    make_sampler_fn: Any,
) -> dict[str, Any]:
    sampler = make_sampler_fn(temp=temperature, top_p=top_p, min_p=min_p)
    started = time.perf_counter()
    accumulated = ""
    matched_stop: str | None = None
    finish_reason: str | None = None
    prompt_tokens = 0
    generation_tokens = 0
    generation_tps = 0.0
    peak_memory_gb = 0.0
    stream = stream_generate_fn(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        sampler=sampler,
    )
    try:
        for chunk in stream:
            accumulated += str(chunk.text)
            prompt_tokens = int(getattr(chunk, "prompt_tokens", prompt_tokens))
            generation_tokens = int(getattr(chunk, "generation_tokens", generation_tokens))
            generation_tps = float(getattr(chunk, "generation_tps", generation_tps))
            peak_memory_gb = float(getattr(chunk, "peak_memory", peak_memory_gb))
            if getattr(chunk, "finish_reason", None) is not None:
                finish_reason = str(chunk.finish_reason)
            trimmed, matched_stop = trim_at_stop_sequence(accumulated, stop_sequences)
            if matched_stop is not None:
                accumulated = trimmed
                finish_reason = "stop"
                break
    finally:
        close_fn = getattr(stream, "close", None)
        if callable(close_fn):
            close_fn()
        if hasattr(mx_module, "clear_cache"):
            mx_module.clear_cache()
    elapsed_s = round(time.perf_counter() - started, 3)
    return {
        "text": accumulated.strip(),
        "elapsed_s": elapsed_s,
        "stop_hit": matched_stop,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "generation_tokens": generation_tokens,
        "generation_tps": round(generation_tps, 2),
        "peak_memory_gb": round(peak_memory_gb, 3),
    }


EXEMPLAR_REQUIRED_FIELDS = ("id", "notes", "post")


def check_exemplars(exemplars: list[dict[str, Any]]) -> list[str]:
    """Require at least one exemplar, each with a non-empty string id, notes and post."""
    if not exemplars:
        return ["few-shot generation needs at least one exemplar"]
    errors: list[str] = []
    for position, exemplar in enumerate(exemplars, start=1):
        for field_name in EXEMPLAR_REQUIRED_FIELDS:
            value = exemplar.get(field_name)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"exemplar {position}: {field_name} must be a non-empty string")
    return errors


def call_completions(
    endpoint: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    timeout: int = 240,
    meta: dict[str, Any] | None = None,
) -> str:
    """Return the completion text; a `meta` dict receives the server's finish_reason."""
    url = endpoint.rstrip("/") + "/v1/completions"
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stop": FEW_SHOT_STOP_SEQUENCES,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"completions HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"completions connection error: {exc.reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError(f"completions timed out after {timeout}s") from exc

    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError("completions response returned no choices")
    if meta is not None:
        finish_reason = choices[0].get("finish_reason")
        meta["finish_reason"] = finish_reason.strip().lower() if isinstance(finish_reason, str) else None
    return str(choices[0].get("text", "")).strip()


def filter_prompts(
    prompts: list[dict[str, Any]],
    split: str,
    canary_only: bool,
    limit: int | None,
) -> list[dict[str, Any]]:
    selected = prompts
    if split != "all":
        selected = [row for row in selected if row.get("split") == split]
    if canary_only:
        selected = [row for row in selected if row.get("canary") is True]
    if limit is not None:
        selected = selected[:limit]
    return selected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate posts from notes with a local MLX model or an OpenAI-compatible /v1/completions server."
    )
    parser.add_argument("--print-server-cmd", action="store_true", help="Print verified server launch commands.")
    parser.add_argument("--prompts", type=Path, default=Path("prompts/notes.jsonl"))
    parser.add_argument(
        "--exemplars",
        type=Path,
        default=None,
        help="Few-shot exemplars JSONL; required unless --zero-shot.",
    )
    parser.add_argument("--split", choices=("all", "dev", "holdout"), default="dev")
    parser.add_argument("--canary-only", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--endpoint", type=str, default="http://127.0.0.1:8080")
    parser.add_argument("--base-url", type=str, default=None, help="Alias for --endpoint.")
    parser.add_argument(
        "--mlx-model",
        type=str,
        default=None,
        help="Run locally in-process with mlx_lm (stream_generate + early stop + clear_cache).",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default=None,
        help="Optional MLX LoRA adapter directory to pass to mlx_lm.load(..., adapter_path=...).",
    )
    parser.add_argument("--model", type=str, default=VERIFIED_MLX_MODEL)
    parser.add_argument("--timeout", type=int, default=240, help="HTTP request timeout in seconds.")
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument(
        "--all-attempts",
        action="store_true",
        help="Run all attempts per prompt instead of stopping at the first valid candidate.",
    )
    parser.add_argument("--max-tokens", type=int, default=420)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--min-words", type=int, default=180)
    parser.add_argument("--max-words", type=int, default=275)
    parser.add_argument("--warn-words", type=int, default=265)
    parser.add_argument("--paragraphs", type=int, default=3)
    parser.add_argument("--min-paragraphs", type=int, default=None)
    parser.add_argument("--max-paragraphs", type=int, default=None)
    parser.add_argument(
        "--zero-shot",
        action="store_true",
        help="Generate directly from 'Notes:\\n<notes>\\n\\nPost:\\n' with 0 exemplars (matches SFT format).",
    )
    parser.add_argument("--resume", action="store_true", help="Skip prompt IDs already written to --out.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path, default=None, help="Output JSONL path for live run results.")
    args = parser.parse_args(argv)

    if args.attempts < 1:
        parser.error("--attempts must be at least 1.")
    if args.adapter_path is not None and args.mlx_model is None:
        parser.error("--adapter-path needs --mlx-model: the HTTP completions backend cannot load a local adapter.")

    if args.print_server_cmd:
        for name, cmd in server_commands().items():
            print(f"{name}:\n  {cmd}")
        return 0

    exemplars: list[dict[str, Any]] = []
    if not args.zero_shot:
        if args.exemplars is None:
            parser.error("--exemplars is required unless --zero-shot is set.")
        exemplars = read_jsonl(args.exemplars)
        exemplar_errors = check_exemplars(exemplars)
        if exemplar_errors:
            for err in exemplar_errors:
                print(f"ERROR: {err}", file=sys.stderr)
            return 2

    all_prompts = read_jsonl(args.prompts)
    prompts = filter_prompts(all_prompts, split=args.split, canary_only=args.canary_only, limit=args.limit)
    if not prompts:
        print("ERROR: no prompts matched filter.", file=sys.stderr)
        return 2

    if args.zero_shot:
        built_prompts = [
            (row, build_zero_shot_prompt(str(row.get("notes", ""))))
            for row in prompts
        ]
    else:
        built_prompts = [
            (row, build_few_shot_prompt(exemplars, str(row.get("notes", ""))))
            for row in prompts
        ]

    endpoint = args.base_url if args.base_url is not None else args.endpoint
    effective_model = args.mlx_model if args.mlx_model is not None else args.model

    if args.dry_run:
        prompt_words = [count_words(text) for _, text in built_prompts]
        dry_run_payload: dict[str, Any] = {
            "mode": "dry-run",
            "backend": "mlx-local" if args.mlx_model is not None else "http-completions",
            "model": effective_model,
            "adapter_path": args.adapter_path,
            "endpoint": None if args.mlx_model is not None else endpoint,
            "zero_shot": args.zero_shot,
            "exemplars": len(exemplars),
            "prompts": len(built_prompts),
            "split": args.split,
            "canary_only": args.canary_only,
            "stop_sequences": FEW_SHOT_STOP_SEQUENCES,
            "min_paragraphs": args.min_paragraphs,
            "max_paragraphs": args.max_paragraphs,
            "paragraphs": args.paragraphs,
            "all_attempts": args.all_attempts,
            "resume": args.resume,
            "timeout": args.timeout,
            "min_prompt_words": min(prompt_words),
            "max_prompt_words": max(prompt_words),
            "sample_id": built_prompts[0][0]["id"],
            "sample_prompt_chars": len(built_prompts[0][1]),
        }
        print(json.dumps(dry_run_payload, indent=2))
        return 0

    if args.out is None:
        parser.error("--out is required in live mode.")

    completed_ids: set[str] = set()
    if args.resume:
        completed_ids = load_completed_ids(args.out)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("", encoding="utf-8")

    pending_prompts = [(row, text) for row, text in built_prompts if str(row["id"]) not in completed_ids]
    if completed_ids:
        print(f"Resuming {args.out}: skipping {len(built_prompts) - len(pending_prompts)} completed prompts")

    mlx_engine: tuple[Any, Any, Any, Any, Any] | None = None
    if pending_prompts and args.mlx_model is not None:
        load_started = time.perf_counter()
        mlx_engine = load_mlx_engine(args.mlx_model, adapter_path=args.adapter_path)
        load_elapsed = round(time.perf_counter() - load_started, 2)
        adapter_note = f" with adapter {args.adapter_path}" if args.adapter_path is not None else ""
        print(f"Loaded MLX model {args.mlx_model}{adapter_note} in {load_elapsed}s", flush=True)

    written_count = 0
    valid_count = 0
    for row, prompt_text in pending_prompts:
        attempts_log: list[dict[str, Any]] = []
        first_valid: dict[str, Any] | None = None
        for attempt_idx in range(1, args.attempts + 1):
            attempt_started = time.perf_counter()
            gen_meta: dict[str, Any] = {}
            try:
                if mlx_engine is not None:
                    mlx_model_obj, tokenizer, mx_module, stream_generate_fn, make_sampler_fn = mlx_engine
                    gen_result = generate_mlx_local(
                        model=mlx_model_obj,
                        tokenizer=tokenizer,
                        prompt=prompt_text,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        min_p=args.min_p,
                        stop_sequences=FEW_SHOT_STOP_SEQUENCES,
                        mx_module=mx_module,
                        stream_generate_fn=stream_generate_fn,
                        make_sampler_fn=make_sampler_fn,
                    )
                    candidate_text = gen_result["text"]
                    gen_meta = {
                        "elapsed_s": gen_result["elapsed_s"],
                        "stop_hit": gen_result["stop_hit"],
                        "finish_reason": gen_result["finish_reason"],
                        "prompt_tokens": gen_result["prompt_tokens"],
                        "generation_tokens": gen_result["generation_tokens"],
                        "generation_tps": gen_result["generation_tps"],
                        "peak_memory_gb": gen_result["peak_memory_gb"],
                    }
                else:
                    response_meta: dict[str, Any] = {}
                    raw_text = call_completions(
                        endpoint=endpoint,
                        model=effective_model,
                        prompt=prompt_text,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        timeout=args.timeout,
                        meta=response_meta,
                    )
                    trimmed, matched_stop = trim_at_stop_sequence(raw_text, FEW_SHOT_STOP_SEQUENCES)
                    candidate_text = trimmed.strip()
                    gen_meta = {
                        "elapsed_s": round(time.perf_counter() - attempt_started, 3),
                        "stop_hit": matched_stop,
                        # as in generate_mlx_local, a draft cut at a stop sequence is complete
                        "finish_reason": "stop" if matched_stop is not None else response_meta.get("finish_reason"),
                    }
            except (RuntimeError, TimeoutError, OSError, ValueError) as exc:
                err_msg = str(exc)
                entry = {
                    "attempt": attempt_idx,
                    "text": "",
                    "error": err_msg,
                    "elapsed_s": round(time.perf_counter() - attempt_started, 3),
                    "validation": {
                        "valid": False,
                        "words": 0,
                        "paragraphs": 0,
                        "errors": [f"generation error: {err_msg}"],
                        "warnings": [],
                    },
                }
                attempts_log.append(entry)
                continue

            validation = validate_text(
                candidate_text,
                min_words=args.min_words,
                max_words=args.max_words,
                warn_words=args.warn_words,
                paragraphs=args.paragraphs,
                min_paragraphs=args.min_paragraphs,
                max_paragraphs=args.max_paragraphs,
            )
            if gen_meta.get("finish_reason") == "length":
                validation = {
                    **validation,
                    "valid": False,
                    "errors": [
                        *validation["errors"],
                        f"truncated at max_tokens={args.max_tokens} without a stop sequence or EOS",
                    ],
                }
            entry = {
                "attempt": attempt_idx,
                "text": candidate_text,
                "validation": validation,
                **gen_meta,
            }
            attempts_log.append(entry)
            if first_valid is None and validation["valid"]:
                first_valid = entry
                if not args.all_attempts:
                    break

        status = "valid" if first_valid is not None else "failed"
        if status == "valid":
            valid_count += 1
        record = {
            "id": row["id"],
            "split": row.get("split"),
            "canary": row.get("canary", False),
            "topic": row.get("topic"),
            "model": effective_model,
            "adapter_path": args.adapter_path,
            "status": status,
            "failure_reason": None if first_valid is not None else f"no valid candidate in {args.attempts} attempts",
            "text": first_valid["text"] if first_valid is not None else "",
            "selected_attempt": first_valid["attempt"] if first_valid is not None else None,
            "attempts_used": len(attempts_log),
            "attempts": attempts_log,
        }
        append_jsonl_record(args.out, record)
        written_count += 1
        print(
            f"[{written_count}/{len(pending_prompts)}] {row['id']} status={status} "
            f"attempts={len(attempts_log)}/{args.attempts}",
            flush=True,
        )

    print(
        f"Wrote {written_count} new rows to {args.out} "
        f"({valid_count} valid, {written_count - valid_count} failed, "
        f"{len(built_prompts) - len(pending_prompts)} skipped)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
