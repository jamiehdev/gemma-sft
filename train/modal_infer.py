# no `from __future__ import annotations`: modal.parameter() needs real (not string) class annotations
"""Modal runner for train/infer.py: generates on a Modal GPU with an adapter from the training volume."""

import argparse
import gc
import json
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import modal

try:
    from train import infer, sft_utils, train_config
    from train import modal_app as train_app
except ImportError:
    # `python train/modal_infer.py` puts train/ (not the project root) on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from train import infer, sft_utils, train_config
    from train import modal_app as train_app

APP_NAME = "gemma3-12b-pt-infer"
HF_CACHE_PATH = f"{train_app.VOLUME_MOUNT_PATH}/hf_cache"
# Gemma-3-12B BF16 weights are ~24 GB, so 24 GB cards (A10G, L4) cannot hold them plus a KV cache
SUPPORTED_GPUS = ("L40S", "A100-40GB", "A100-80GB", "H100")
DEFAULT_GPU = "L40S"
IDLE_SCALEDOWN_SECONDS = 60
CALL_TIMEOUT_SECONDS = 60 * 60 * 3

# same locked uv_sync layer and `train` source as the training app, so Modal reuses its cached image layers
infer_image = train_app.image.add_local_python_source("scripts")
app = modal.App(APP_NAME)


def validate_gpu(gpu: str) -> None:
    if gpu not in SUPPORTED_GPUS:
        raise ValueError(f"Unsupported gpu {gpu!r}; expected one of {SUPPORTED_GPUS}")


def adapter_runs_dir(adapter_run: str, mount_path: str = train_app.VOLUME_MOUNT_PATH) -> Path:
    """The directory that holds one directory per training execution of the run name."""
    return Path(mount_path) / train_app.RUNS_DIR / adapter_run


def adapter_dir_candidates(adapter_run: str, mount_path: str = train_app.VOLUME_MOUNT_PATH) -> tuple[Path, Path]:
    """Where adapters trained before per-execution directories were saved, searched when no execution finished."""
    run_dir = Path(mount_path) / train_app.ADAPTERS_DIR / adapter_run
    return run_dir / "peft", run_dir


def resolve_adapter_dir(adapter_run: str, mount_path: str = train_app.VOLUME_MOUNT_PATH) -> Path:
    """Find the adapter a run name selects: that of its newest complete execution, else a legacy directory.

    Executions are tried newest first by run id, which orders them by launch time. One that
    training's own test of a complete execution refuses is skipped: it is still training, or
    it crashed. The choice reads only the executions' own directories, which are never
    rewritten, so an older execution that commits after a newer one cannot change it.

    The first executions, whose run ids have the start to the second, take their place in the
    same order and pass the same test as their files were saved, without post limits in their
    config. No other execution is read that way.
    """
    sft_utils.validate_run_name(adapter_run)
    mount = Path(mount_path)
    incomplete_run_ids: list[str] = []
    for run_id in train_app.execution_run_ids(mount, adapter_run):
        summary = train_app.completed_execution_summary(
            mount,
            adapter_run,
            run_id,
            earlier_format=train_config.is_second_resolution_run_id(run_id, adapter_run),
        )
        if summary is not None:
            # the summary of a complete execution names that execution's own adapter directory
            return mount / summary["remote_adapter_dir"]
        incomplete_run_ids.append(run_id)
    candidates = adapter_dir_candidates(adapter_run, mount_path)
    for candidate in candidates:
        if infer.is_complete_adapter(candidate):
            return candidate
    runs_dir = adapter_runs_dir(adapter_run, mount_path)
    if incomplete_run_ids:
        executions = (
            f"none of the {len(incomplete_run_ids)} execution(s) in {runs_dir} is complete "
            f"(newest: {incomplete_run_ids[0]})"
        )
    else:
        executions = f"no execution in {runs_dir}"
    required_files = ", ".join(infer.ADAPTER_REQUIRED_FILES)
    legacy_dirs = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        f"No complete adapter for run {adapter_run!r}: {executions}, "
        f"and no adapter ({required_files}) in: {legacy_dirs}"
    )


def writer_model_id(model_id: str | None, adapter_run: str) -> str:
    """The `model_id` parameter of the GemmaWriter for a request; `model_id` is None when none was given.

    An adapter run without a model id gets "": the adapter is on the volume, so the container
    that loads it reads the base model from its config.
    """
    if model_id is None and adapter_run:
        return ""
    return infer.resolve_model_id(model_id, None)


def dry_run_summary(
    plan: infer.InferPlan,
    *,
    config: infer.GenerationConfig,
    model_id: str | None,
    adapter_run: str,
    gpu: str,
    output_jsonl: str,
) -> dict[str, Any]:
    """The summary of a plan, with where it would run and find its adapter on Modal.

    Its model id is null for an adapter run without one: the base model is then the one that
    the adapter's config on the volume records, which this machine cannot read.
    """
    summary = infer.run_dry_run(
        plan,
        config=config,
        model_id=writer_model_id(model_id, adapter_run) or None,
        adapter_run=adapter_run,
        output_jsonl=output_jsonl,
    )
    return {
        **summary,
        "app_name": APP_NAME,
        "volume_name": train_app.VOLUME_NAME,
        "hf_cache": HF_CACHE_PATH,
        "adapter_runs_dir": str(adapter_runs_dir(adapter_run)) if adapter_run else None,
        "adapter_dir_candidates": (
            [str(path) for path in adapter_dir_candidates(adapter_run)] if adapter_run else []
        ),
        "gpu": gpu,
        "scaledown_window": IDLE_SCALEDOWN_SECONDS,
    }


@dataclass(frozen=True)
class LoadedModel:
    """What a container holds in GPU memory, and the selection that it was loaded for."""

    model: Any
    tokenizer: Any
    model_id: str
    adapter_dir: Path | None


@app.cls(
    image=infer_image,
    gpu=DEFAULT_GPU,
    timeout=CALL_TIMEOUT_SECONDS,
    scaledown_window=IDLE_SCALEDOWN_SECONDS,
    volumes={train_app.VOLUME_MOUNT_PATH: train_app.volume},
)
class GemmaWriter:
    # "" takes the base model that the adapter's config records, and the default without an adapter
    model_id: str = modal.parameter(default="")
    adapter_run: str = modal.parameter(default="")
    # Modal makes the instance without calling __init__, so the start value is the class's
    _loaded: LoadedModel | None = None

    @modal.enter()
    def load(self) -> None:
        # a cold container pays the model load before its first request, not during it
        self._ensure_latest_adapter_loaded()

    def _ensure_latest_adapter_loaded(self) -> LoadedModel:
        """Load what the parameters select as the volume stands now, unless this container already holds it.

        A run name selects its newest complete execution, and a newer one can commit at any time
        after a container started. Every request therefore asks here first and uses the model it
        gets back from start to end. A container handles one request at a time, so no request
        sees the model replaced under it.
        """
        adapter_dir = None
        if self.adapter_run:
            # executions that committed after this container last read the volume are not visible until now
            train_app.volume.reload()
            # fail on a missing or incomplete adapter before the cold ~24 GB base model load
            adapter_dir = resolve_adapter_dir(self.adapter_run)
        model_id = infer.resolve_model_id(self.model_id or None, adapter_dir)
        loaded = self._loaded
        if loaded is not None and (loaded.model_id, loaded.adapter_dir) == (model_id, adapter_dir):
            return loaded
        if loaded is not None:
            # the GPU holds one merged model: let go of the old one before the new base model is loaded
            del loaded
            self._loaded = None
            gc.collect()
            # a container that loaded a model has imported torch
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
        # base weights download to the volume; hf-xet's open log file stays off it, or the next reload fails
        sft_utils.use_hf_cache(HF_CACHE_PATH, xet_cache_dir=train_app.XET_CACHE_PATH)
        # the adapter of an execution is never rewritten, so its load needs no lock against a publication
        model, tokenizer = infer.load_model_and_tokenizer(model_id, adapter_dir, lock_adapter=False)
        self._loaded = LoadedModel(model=model, tokenizer=tokenizer, model_id=model_id, adapter_dir=adapter_dir)
        # persist any first-time base weight download so later containers read it from the volume
        train_app.volume.commit()
        return self._loaded

    def _check_request(self, prompt_rows: list[dict[str, Any]], exemplars: list[dict[str, Any]]) -> None:
        infer.validate_prompt_rows(prompt_rows)
        # deployed callers select zero-shot by sending no exemplars
        infer.check_prompt_mode(exemplars, zero_shot=not exemplars, adapter_run=self.adapter_run)

    def _row(
        self,
        loaded: LoadedModel,
        prompt_row: dict[str, Any],
        prompt_idx: int,
        exemplars: list[dict[str, Any]],
        config: infer.GenerationConfig,
    ) -> dict[str, Any]:
        return infer.generate_row(
            prompt_row,
            prompt_idx=prompt_idx,
            exemplars=exemplars,
            model_id=loaded.model_id,
            adapter_run=self.adapter_run,
            config=config,
            generate_fn=lambda prompt_text, seed: infer.hf_generate(
                loaded.model, loaded.tokenizer, prompt_text, seed, config
            ),
        )

    @modal.method()
    def generate_post(
        self,
        notes: str,
        exemplars: list[dict[str, Any]] | None = None,
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        prompt_row = {"id": infer.SINGLE_POST_ID, "notes": notes}
        selected_exemplars = exemplars or []
        self._check_request([prompt_row], selected_exemplars)
        generation_config = infer.GenerationConfig(**(config or {}))
        loaded = self._ensure_latest_adapter_loaded()
        return self._row(loaded, prompt_row, 0, selected_exemplars, generation_config)

    @modal.method()
    def generate_batch(
        self,
        prompt_rows: list[dict[str, Any]],
        exemplars: list[dict[str, Any]],
        config: dict[str, Any],
    ) -> Iterator[dict[str, Any]]:
        self._check_request(prompt_rows, exemplars)
        generation_config = infer.GenerationConfig(**config)
        # one model for the whole batch: an execution that commits meanwhile is for the next request
        loaded = self._ensure_latest_adapter_loaded()
        for prompt_idx, prompt_row in enumerate(prompt_rows):
            yield self._row(loaded, prompt_row, prompt_idx, exemplars, generation_config)


@app.local_entrypoint()
def modal_main(
    prompts_jsonl: str = "prompts/notes.jsonl",
    split: str = "dev",
    limit: int | None = None,
    output_jsonl: str = "",
    notes: str | None = None,
    notes_file: str | None = None,
    model_id: str | None = None,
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
    config = infer.GenerationConfig(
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
    plan = infer.build_plan(
        infer.PlanRequest(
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
        summary = dry_run_summary(
            plan, config=config, model_id=model_id, adapter_run=adapter_run, gpu=gpu, output_jsonl=output_jsonl
        )
        print(json.dumps(summary, indent=2))
        return

    writer = GemmaWriter.with_options(gpu=gpu)(
        model_id=writer_model_id(model_id, adapter_run), adapter_run=adapter_run
    )
    if plan.run_mode == "single":
        rows = [writer.generate_post.remote(plan.prompt_rows[0]["notes"], plan.exemplars, asdict(config))]
    else:
        rows = writer.generate_batch.remote_gen(plan.prompt_rows, plan.exemplars, asdict(config))
    infer.write_result_rows(plan, rows, config=config, output_jsonl=output_jsonl)


def cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gemma-3-12B-pt Modal inference/eval runner (local --dry-run; live runs use `modal run`)."
    )
    infer.add_generation_arguments(parser)
    parser.add_argument("--adapter-run", type=str, default="")
    parser.add_argument("--gpu", choices=SUPPORTED_GPUS, default=DEFAULT_GPU)
    args = parser.parse_args(argv)

    if not args.dry_run:
        parser.error("Use `modal run train/modal_infer.py ...` for live GPU inference.")

    try:
        config, plan = infer.plan_from_args(args, adapter_run=args.adapter_run)
        summary = dry_run_summary(
            plan,
            config=config,
            model_id=args.model_id,
            adapter_run=args.adapter_run,
            gpu=args.gpu,
            output_jsonl=args.output_jsonl,
        )
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
