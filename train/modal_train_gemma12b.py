from __future__ import annotations

import argparse
import ctypes
import errno
import json
import os
import re
import shutil
import sys
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import modal

try:
    from train import adapter_lock, run_metrics, sft_utils, train_config
except ImportError:
    import adapter_lock
    import run_metrics
    import sft_utils
    import train_config

APP_NAME = "gemma3-12b-pt-sft"
VOLUME_NAME = "gemma3-12b-sft-vol"
VOLUME_MOUNT_PATH = "/vol"
ADAPTER_ARTIFACT_FILES = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "metrics.json",
    train_config.RESOLVED_CONFIG_FILENAME,
    run_metrics.METRICS_FILENAME,
)
SUPPORTED_GPUS = ("A100-80GB", "H100")
DEFAULT_GPU = SUPPORTED_GPUS[0]
# volume layout, relative to the mount:
# - runs/<run_name>/<run_id>/{checkpoints,adapter}: written by that one execution and never again
# - adapters/<run_name>/LATEST: one line naming the adapter directory inference loads for the run name
RUNS_DIR = "runs"
ADAPTERS_DIR = "adapters"
EXECUTION_ADAPTER_SUBDIR = "adapter"
LATEST_POINTER_FILENAME = "LATEST"
# one directory name on the volume: no separator, no "." or "..", no hidden name
_PATH_SEGMENT = r"[A-Za-z0-9][A-Za-z0-9._-]*"
# from <sys/stdio.h> on macOS and <linux/fs.h>, <fcntl.h> on Linux
_DARWIN_RENAME_SWAP = 0x00000002
_LINUX_RENAME_EXCHANGE = 1 << 1
_LINUX_AT_FDCWD = -100

# the GPU image installs exactly what uv.lock resolves for the `train` dependency group, so it runs
# the Transformers release that the local --dry-run TrainingArguments check ran against
# - the project directory is absolute: uv_sync reads pyproject.toml and uv.lock from there at build
#   time, and a relative path would resolve against the caller's working directory
# - uv sync installs default groups (`dev`) besides the named one; --no-default-groups keeps the
#   test and lint tools out of the image
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(
        str(train_config.PROJECT_ROOT),
        groups=["train"],
        frozen=True,
        extra_options="--no-default-groups",
    )
    .add_local_python_source("train")
)

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def execution_dir(run_name: str, run_id: str) -> str:
    """Volume-relative directory that one execution alone writes: runs/<run_name>/<run_id>."""
    sft_utils.validate_run_name(run_name)
    if not isinstance(run_id, str) or re.fullmatch(_PATH_SEGMENT, run_id) is None:
        raise ValueError(
            f"run id must be letters, digits, '.', '_' or '-' and start with a letter or digit, got {run_id!r}"
        )
    return f"{RUNS_DIR}/{run_name}/{run_id}"


def execution_adapter_dir(run_name: str, run_id: str) -> str:
    """Volume-relative directory of the adapter one execution saved."""
    return f"{execution_dir(run_name, run_id)}/{EXECUTION_ADAPTER_SUBDIR}"


def is_execution_adapter_dir(remote_dir: str, run_name: str) -> bool:
    """Whether remote_dir is runs/<run_name>/<run_id>/adapter, the only shape a LATEST pointer holds."""
    pattern = rf"{RUNS_DIR}/{re.escape(run_name)}/{_PATH_SEGMENT}/{EXECUTION_ADAPTER_SUBDIR}"
    return re.fullmatch(pattern, remote_dir) is not None


def latest_pointer_path(run_name: str) -> str:
    """Volume-relative file that names the adapter directory inference loads for a run name."""
    return f"{ADAPTERS_DIR}/{run_name}/{LATEST_POINTER_FILENAME}"


def create_execution_dir(mount_path: Path, run_name: str, run_id: str) -> Path:
    """Create the directory of one execution, refusing a run id that already has one."""
    run_dir = mount_path / execution_dir(run_name, run_id)
    try:
        run_dir.mkdir(parents=True)
    except FileExistsError as exc:
        raise FileExistsError(
            f"{run_dir} already exists: run id {run_id!r} names an earlier execution, and its files are never rewritten"
        ) from exc
    return run_dir


def _holds(record: Any, expected: Mapping[str, Any]) -> bool:
    return isinstance(record, dict) and all(record.get(key) == value for key, value in expected.items())


def recover_completed_execution(
    mount_path: Path, config: train_config.TrainConfig, identity: train_config.RunIdentity
) -> dict[str, Any] | None:
    """The summary this execution saved when it finished, or None unless its files prove that it did.

    Modal delivers an input again, run id included, when a worker is lost before the result
    reaches the caller; by then the first delivery may have saved and published its adapter. All
    five adapter files must be there, and the resolved config, every metrics row up to the summary
    row and the summary itself must carry this run id, config hash and data hash. Nothing is
    written: the execution's files stay as saved, and so does LATEST, which may name a later run.
    """
    remote_adapter_dir = execution_adapter_dir(identity.run_name, identity.run_id)
    adapter_dir = mount_path / remote_adapter_dir
    for filename in ADAPTER_ARTIFACT_FILES:
        path = adapter_dir / filename
        if not path.is_file() or path.stat().st_size == 0:
            return None
    try:
        resolved_config = (adapter_dir / train_config.RESOLVED_CONFIG_FILENAME).read_text(encoding="utf-8")
        metrics_text = (adapter_dir / run_metrics.METRICS_FILENAME).read_text(encoding="utf-8")
        metric_rows = [json.loads(line) for line in metrics_text.splitlines()]
        summary = json.loads((adapter_dir / "metrics.json").read_text(encoding="utf-8"))
    except ValueError:
        # not UTF-8, or not JSON
        return None
    provenance = asdict(identity)
    expected_summary = {
        **provenance,
        "adapter_dir": str(adapter_dir),
        "remote_adapter_dir": remote_adapter_dir,
        "config": train_config.config_to_dict(config),
    }
    # metric_rows has a last row: the file is not empty, and a blank line is not JSON
    finished_by_this_run = (
        resolved_config == train_config.render_resolved_config(config, identity)
        and all(_holds(row, provenance) for row in metric_rows)
        and _holds(metric_rows[-1], {"event": run_metrics.SUMMARY_EVENT})
        and _holds(summary, expected_summary)
    )
    return summary if finished_by_this_run else None


def publish_adapter(vol: Any, mount_path: Path, run_name: str, run_id: str) -> str:
    """Commit a finished execution, then point its run name at the adapter; returns the adapter directory.

    The pointer moves only after the adapter is committed, and in one rename, so LATEST always
    names a complete adapter and publishing never writes inside an execution directory.
    """
    remote_adapter_dir = execution_adapter_dir(run_name, run_id)
    adapter_dir = mount_path / remote_adapter_dir
    missing = [filename for filename in ADAPTER_ARTIFACT_FILES if not (adapter_dir / filename).is_file()]
    if missing:
        raise FileNotFoundError(f"{adapter_dir} is not a complete adapter, missing: {', '.join(missing)}")
    vol.commit()

    pointer_path = mount_path / latest_pointer_path(run_name)
    pointer_path.parent.mkdir(parents=True, exist_ok=True)
    staged_pointer_path = pointer_path.with_name(f".{LATEST_POINTER_FILENAME}.{uuid.uuid4().hex}")
    try:
        staged_pointer_path.write_text(f"{remote_adapter_dir}\n", encoding="utf-8")
        os.replace(staged_pointer_path, pointer_path)
    finally:
        staged_pointer_path.unlink(missing_ok=True)
    vol.commit()
    return remote_adapter_dir


def gemma3_text_lora_regex(target_modules: Sequence[str]) -> str:
    """Regex that restricts LoRA to the named projections of text-backbone layers.

    It never matches vision_tower or projector modules, and it supports both
    Transformers 4.50-4.51 (language_model.model.layers.*) and
    Transformers >=4.52 / 5.x (model.language_model.layers.*).
    """
    modules_by_parent: dict[str, list[str]] = {}
    for module in target_modules:
        modules_by_parent.setdefault(train_config.TEXT_PROJECTION_PARENTS[module], []).append(module)
    alternatives = "|".join(rf"{parent}\.({'|'.join(modules)})" for parent, modules in modules_by_parent.items())
    return rf"^(?:model\.language_model|language_model\.model)\.layers\.\d+\.({alternatives})$"


def _collate_completion_only(
    features: list[dict[str, list[int]]],
    pad_token_id: int,
) -> dict[str, Any]:
    import torch

    max_len = max(len(feat["input_ids"]) for feat in features)
    input_ids_batch: list[list[int]] = []
    labels_batch: list[list[int]] = []
    attention_batch: list[list[int]] = []

    for feat in features:
        pad_len = max_len - len(feat["input_ids"])
        input_ids_batch.append(feat["input_ids"] + ([pad_token_id] * pad_len))
        labels_batch.append(feat["labels"] + ([sft_utils.IGNORE_INDEX] * pad_len))
        attention_batch.append(feat["attention_mask"] + ([0] * pad_len))

    return {
        "input_ids": torch.tensor(input_ids_batch, dtype=torch.long),
        "labels": torch.tensor(labels_batch, dtype=torch.long),
        "attention_mask": torch.tensor(attention_batch, dtype=torch.long),
    }


def build_training_arguments(config: train_config.TrainConfig, output_dir: str) -> Any:
    from transformers import TrainingArguments

    training = config.training
    return TrainingArguments(
        output_dir=output_dir,
        bf16=True,
        learning_rate=training.learning_rate,
        lr_scheduler_type=training.lr_scheduler_type,
        # fraction of total steps; Transformers 5 takes it as a fractional warmup_steps
        warmup_steps=training.warmup_ratio,
        weight_decay=training.weight_decay,
        num_train_epochs=training.epochs,
        per_device_train_batch_size=training.batch_size,
        per_device_eval_batch_size=training.batch_size,
        gradient_accumulation_steps=training.grad_accum,
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        # every run has a validation split, so each epoch logs an eval loss
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=training.logging_steps,
        # the default filter logs a NaN or infinite step loss as the average of earlier ones, which
        # hides the step where a run diverged; unfiltered, metrics.jsonl records it as null
        logging_nan_inf_filter=False,
        # no tracker: the loss rows go to metrics.jsonl beside the adapter
        report_to="none",
        remove_unused_columns=False,
        seed=config.run.seed,
    )


def build_dataset_examples(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    encode_fn: Callable[[str], list[int]],
    *,
    eos_token_id: int,
    bos_token_id: int | None,
    max_seq_len: int,
) -> tuple[list[dict[str, list[int]]], list[dict[str, list[int]]]]:
    validation_errors = sft_utils.validate_dataset(train_rows, val_rows)
    if validation_errors:
        raise ValueError("Dataset validation failed:\n" + "\n".join(validation_errors))
    train_examples, val_examples = (
        sft_utils.build_split_examples(
            rows,
            encode_fn,
            split_name=split_name,
            eos_token_id=eos_token_id,
            bos_token_id=bos_token_id,
            max_seq_len=max_seq_len,
        )
        for split_name, rows in (("train", train_rows), ("val", val_rows))
    )
    return train_examples, val_examples


def _run_training(
    *,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    config_dict: dict[str, Any],
    run_id: str,
) -> dict[str, Any]:
    config = train_config.validate_train_config(config_dict)
    # the hashes come from the config and rows this function received, not from what the caller reports
    identity = train_config.identify_run(config, train_rows, val_rows, run_id=run_id)
    mount_path = Path(VOLUME_MOUNT_PATH)
    # an input delivered again after its execution finished gets the summary that execution saved
    completed = recover_completed_execution(mount_path, config, identity)
    if completed is not None:
        return completed
    # checkpoints, live metrics and the adapter all go under this execution's own directory, so
    # overlapping runs of one run name never share a file; a reused run id fails before the model loads
    run_dir = create_execution_dir(mount_path, config.run.name, run_id)
    os.environ["HF_HOME"] = f"{VOLUME_MOUNT_PATH}/hf_cache"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoTokenizer,
        Gemma3ForConditionalGeneration,
        Trainer,
        set_seed,
    )

    set_seed(config.run.seed)
    tokenizer = AutoTokenizer.from_pretrained(config.model.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    def encode_fn(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    train_examples, val_examples = build_dataset_examples(
        train_rows,
        val_rows,
        encode_fn,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
        max_seq_len=config.data.max_seq_len,
    )

    class _ListDataset(torch.utils.data.Dataset):
        def __init__(self, items: list[dict[str, list[int]]]) -> None:
            self._items = items

        def __len__(self) -> int:
            return len(self._items)

        def __getitem__(self, index: int) -> dict[str, list[int]]:
            return self._items[index]

    model = Gemma3ForConditionalGeneration.from_pretrained(
        config.model.base_model,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_regex = gemma3_text_lora_regex(config.lora.target_modules)
    lora_config = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=lora_regex,
    )
    model = get_peft_model(model, lora_config)
    trainable_names = [name for name, param in model.named_parameters() if param.requires_grad]
    if not trainable_names:
        raise RuntimeError(f"No trainable LoRA parameters matched regex {lora_regex!r}")
    vision_trainable = [name for name in trainable_names if "vision_tower" in name]
    if vision_trainable:
        raise RuntimeError(f"LoRA unexpectedly attached to vision_tower: {vision_trainable[:3]}")
    model.print_trainable_parameters()

    remote_adapter_dir = execution_adapter_dir(config.run.name, run_id)
    adapter_dir = mount_path / remote_adapter_dir
    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir()

    training_args = build_training_arguments(config, str(checkpoints_dir))

    # rows are written beside the checkpoints while training and copied beside the adapter only
    # once it is saved, so the adapter directory holds nothing but a finished run's files
    live_metrics_path = checkpoints_dir / run_metrics.METRICS_FILENAME
    metrics_writer = run_metrics.MetricsJsonlWriter(live_metrics_path)
    metrics_callback = run_metrics.make_metrics_callback(metrics_writer, identity)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=_ListDataset(train_examples),
        eval_dataset=_ListDataset(val_examples),
        data_collator=lambda batch: _collate_completion_only(batch, tokenizer.pad_token_id),
        callbacks=[metrics_callback],
    )
    train_result = trainer.train()
    # the callback has recorded every step and epoch; the last pass scores the restored best
    # adapter (the one saved below) and goes into the summary row, not a second eval row
    trainer.remove_callback(metrics_callback)
    eval_metrics = trainer.evaluate()
    metrics_writer.write(
        run_metrics.build_metric_row(
            identity,
            run_metrics.LogPoint.now(trainer.state.global_step, trainer.state.epoch),
            run_metrics.SUMMARY_EVENT,
            train_loss=train_result.training_loss,
            eval_loss=eval_metrics["eval_loss"],
        )
    )

    model.save_pretrained(str(adapter_dir))
    (adapter_dir / train_config.RESOLVED_CONFIG_FILENAME).write_text(
        train_config.render_resolved_config(config, identity),
        encoding="utf-8",
    )
    shutil.copyfile(live_metrics_path, adapter_dir / run_metrics.METRICS_FILENAME)
    summary = run_metrics.write_summary(
        adapter_dir / "metrics.json",
        {
            **asdict(identity),
            "adapter_dir": str(adapter_dir),
            "remote_adapter_dir": remote_adapter_dir,
            "target_modules_regex": lora_regex,
            "config": train_config.config_to_dict(config),
            "train_metrics": train_result.metrics,
            "eval_metrics": eval_metrics,
            "train_token_stats": sft_utils.summarize_token_lengths(train_examples),
            "val_token_stats": sft_utils.summarize_token_lengths(val_examples),
        },
    )
    publish_adapter(volume, mount_path, config.run.name, run_id)
    return summary


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=60 * 60 * 4,
    volumes={VOLUME_MOUNT_PATH: volume},
)
def train_a100_80gb(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    config_dict: dict[str, Any],
    run_id: str,
) -> dict[str, Any]:
    # a redelivered input can reach a container that mounted the volume before the first delivery committed
    volume.reload()
    return _run_training(
        train_rows=train_rows,
        val_rows=val_rows,
        config_dict=config_dict,
        run_id=run_id,
    )


@app.function(
    image=image,
    gpu="H100",
    timeout=60 * 60 * 4,
    volumes={VOLUME_MOUNT_PATH: volume},
)
def train_h100(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    config_dict: dict[str, Any],
    run_id: str,
) -> dict[str, Any]:
    # a redelivered input can reach a container that mounted the volume before the first delivery committed
    volume.reload()
    return _run_training(
        train_rows=train_rows,
        val_rows=val_rows,
        config_dict=config_dict,
        run_id=run_id,
    )


@dataclass(frozen=True)
class PreparedRun:
    """One validated run: what the GPU function receives, and the summary a dry run prints."""

    config: train_config.TrainConfig
    identity: train_config.RunIdentity
    train_rows: list[dict[str, Any]]
    val_rows: list[dict[str, Any]]
    local_adapter_dir: Path
    summary: dict[str, Any]


def _check_completion_only_masking(
    split_name: str,
    rows: list[dict[str, Any]],
    examples: list[dict[str, list[int]]],
    encode_fn: Callable[[str], list[int]],
    *,
    eos_token_id: int,
    bos_token_id: int | None,
) -> None:
    for row, example in zip(rows, examples, strict=True):
        prompt_len = len(encode_fn(row["prompt_text"])) + (bos_token_id is not None)
        if any(label != sft_utils.IGNORE_INDEX for label in example["labels"][:prompt_len]):
            raise AssertionError(f"{split_name}[{row['id']}]: prompt token was not masked")
        if example["labels"][prompt_len:] != example["input_ids"][prompt_len:]:
            raise AssertionError(f"{split_name}[{row['id']}]: completion labels do not match input_ids")
        if example["labels"][-1] != eos_token_id:
            raise AssertionError(f"{split_name}[{row['id']}]: EOS token missing from labels")


def prepare_run(config_path: Path, *, gpu: str, tokenizer_id: str | None = None) -> PreparedRun:
    """Load one run config and check all a live run needs, so a bad run fails before GPU dispatch.

    The config is validated before any dataset is read. `tokenizer_id` names a locally cached
    tokenizer for real boundary and length checks; without it a whitespace stand-in is used.
    """
    config = train_config.load_train_config(config_path)
    if gpu not in SUPPORTED_GPUS:
        raise ValueError(f"Unsupported gpu {gpu!r}; expected one of {SUPPORTED_GPUS}")

    if tokenizer_id is None:
        encode_fn = sft_utils.default_whitespace_encode
        eos_token_id = 1
        bos_token_id = None
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, local_files_only=True)
        eos_token_id = tokenizer.eos_token_id
        bos_token_id = tokenizer.bos_token_id

        def encode_fn(text: str) -> list[int]:
            return tokenizer.encode(text, add_special_tokens=False)

    train_rows = sft_utils.load_jsonl(train_config.project_path(config.data.train_path))
    val_rows = sft_utils.load_jsonl(train_config.project_path(config.data.val_path))
    train_examples, val_examples = build_dataset_examples(
        train_rows,
        val_rows,
        encode_fn,
        eos_token_id=eos_token_id,
        bos_token_id=bos_token_id,
        max_seq_len=config.data.max_seq_len,
    )
    for split_name, rows, examples in (
        ("train", train_rows, train_examples),
        ("val", val_rows, val_examples),
    ):
        _check_completion_only_masking(
            split_name,
            rows,
            examples,
            encode_fn,
            eos_token_id=eos_token_id,
            bos_token_id=bos_token_id,
        )

    # construct the real TrainingArguments so a keyword the pinned Transformers rejects fails here, not on the GPU
    with tempfile.TemporaryDirectory() as scratch_dir:
        build_training_arguments(config, scratch_dir)

    identity = train_config.identify_run(config, train_rows, val_rows)
    local_adapter_dir = train_config.project_path(config.run.output_dir) / "peft"
    summary = {
        "mode": "dry-run",
        "app_name": APP_NAME,
        "volume_name": VOLUME_NAME,
        **asdict(identity),
        "gpu": gpu,
        "adapter_output_path": f"{VOLUME_MOUNT_PATH}/{execution_adapter_dir(config.run.name, identity.run_id)}",
        "adapter_pointer_path": f"{VOLUME_MOUNT_PATH}/{latest_pointer_path(config.run.name)}",
        "local_adapter_dir": str(local_adapter_dir),
        "target_modules_regex": gemma3_text_lora_regex(config.lora.target_modules),
        "config": train_config.config_to_dict(config),
        "tokenizer": tokenizer_id or "whitespace",
        "masking_checks_passed": True,
        "training_arguments_checked": True,
        "train_token_stats": sft_utils.summarize_token_lengths(train_examples),
        "val_token_stats": sft_utils.summarize_token_lengths(val_examples),
    }
    return PreparedRun(
        config=config,
        identity=identity,
        train_rows=train_rows,
        val_rows=val_rows,
        local_adapter_dir=local_adapter_dir,
        summary=summary,
    )


def _copy_other_entries(source_dir: Path, destination_dir: Path, adapter_filenames: tuple[str, ...]) -> None:
    """Copy what lives beside the adapter files (a converted mlx/ adapter), leaving source_dir untouched."""
    for entry in source_dir.iterdir():
        if entry.name in adapter_filenames:
            continue
        if entry.is_dir() and not entry.is_symlink():
            shutil.copytree(entry, destination_dir / entry.name, symlinks=True)
        else:
            shutil.copy2(entry, destination_dir / entry.name, follow_symlinks=False)


def _exchange_paths(first_path: Path, second_path: Path) -> None:
    """Swap what two paths name in one rename system call; each may be a file, a symlink or a directory."""
    libc = ctypes.CDLL(None, use_errno=True)
    first_bytes = os.fsencode(first_path)
    second_bytes = os.fsencode(second_path)
    if sys.platform == "darwin":
        status = libc.renamex_np(first_bytes, second_bytes, ctypes.c_uint(_DARWIN_RENAME_SWAP))
    elif sys.platform.startswith("linux"):
        status = libc.renameat2(
            ctypes.c_int(_LINUX_AT_FDCWD),
            first_bytes,
            ctypes.c_int(_LINUX_AT_FDCWD),
            second_bytes,
            ctypes.c_uint(_LINUX_RENAME_EXCHANGE),
        )
    else:
        raise OSError(errno.ENOTSUP, f"no atomic exchange of two paths on {sys.platform}", str(second_path))
    if status != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number), str(first_path), None, str(second_path))


def _exchange_directories(first_dir: Path, second_dir: Path) -> None:
    """Swap two directories in one rename system call, so neither path is ever absent or half-moved.

    This is the one step that publishes a downloaded adapter over an existing directory.
    """
    _exchange_paths(first_dir, second_dir)


def _restore_other_entries(previous_dir: Path, published_dir: Path, adapter_filenames: tuple[str, ...]) -> None:
    """Move what lives beside the previous adapter into published_dir, in place of the copies made earlier.

    The copies keep those entries present across the exchange, but they are as old as the copy:
    a conversion written afterwards exists only in previous_dir. Each entry changes places with
    its copy in one system call, so none is ever absent, and an entry with no copy is moved in.
    """
    for entry in sorted(previous_dir.iterdir()):
        if entry.name in adapter_filenames:
            continue
        published_entry = published_dir / entry.name
        if os.path.lexists(published_entry):
            _exchange_paths(entry, published_entry)
        else:
            os.rename(entry, published_entry)


def download_adapter_from_volume(
    vol: Any,
    remote_adapter_dir: str,
    local_dir: Path,
    filenames: tuple[str, ...] = ADAPTER_ARTIFACT_FILES,
) -> list[str]:
    """Download one committed adapter directory and publish it at local_dir in a single step.

    `remote_adapter_dir` is the volume-relative directory a training run returned. No run writes
    there after its commit, so the separate read_file requests cannot see two runs' files. The
    resolved config and the metrics rows travel with the adapter weights.

    An existing local_dir is exchanged with the staged copy in one system call: it is never
    absent and never holds a mix of two adapters. Whatever else lived in it (a converted mlx/
    adapter) is copied into the staged copy first, then moved over from the previous directory,
    so a conversion written while the download ran is kept. A failure up to the exchange leaves
    local_dir exactly as it was; if an entry cannot be moved over afterwards, the previous
    directory stays beside local_dir with every entry that was not moved.

    The copy, the exchange and the moves run under the directory's lock, which the MLX conversion
    also holds: neither starts while the other is under way.

    Runs on the unmounted local client, so it only uses read_file: Volume.reload()
    is container-only, and the remote function's commit already made the files visible.
    """
    if re.fullmatch(rf"{_PATH_SEGMENT}(?:/{_PATH_SEGMENT})*", remote_adapter_dir) is None:
        raise ValueError(
            f"remote adapter dir must be a relative volume path of plain names, got {remote_adapter_dir!r}"
        )
    # resolved, so the staging sibling shares the target's filesystem and "." has a name
    target_dir = local_dir.resolve()
    stage_dir = target_dir.with_name(f".{target_dir.name}.download-{uuid.uuid4().hex}")
    stage_dir.mkdir(parents=True)
    restoring_other_entries = False
    try:
        for filename in filenames:
            with (stage_dir / filename).open("wb") as handle:
                for chunk in vol.read_file(f"{remote_adapter_dir}/{filename}"):
                    handle.write(chunk)
        with adapter_lock.exclusive(target_dir):
            if target_dir.is_dir():
                _copy_other_entries(target_dir, stage_dir, filenames)
                _exchange_directories(stage_dir, target_dir)
                # stage_dir is the previous directory from here on
                restoring_other_entries = True
                _restore_other_entries(stage_dir, target_dir, filenames)
                restoring_other_entries = False
            else:
                os.rename(stage_dir, target_dir)
    finally:
        # the unpublished download or the previous adapter, never entries that were not moved over
        if not restoring_other_entries:
            shutil.rmtree(stage_dir, ignore_errors=True)
    return [str(local_dir / filename) for filename in filenames]


def download_run_adapter(
    vol: Any,
    result: Mapping[str, Any],
    identity: train_config.RunIdentity,
    local_dir: Path,
) -> list[str]:
    """Download the adapter of the execution just dispatched, from the directory its result names.

    The result must name the dispatched run id and that execution's own adapter directory, so
    the download can never come from another run's files or a path outside runs/.
    """
    expected_dir = execution_adapter_dir(identity.run_name, identity.run_id)
    if result.get("run_id") != identity.run_id or result.get("remote_adapter_dir") != expected_dir:
        raise RuntimeError(
            f"training returned run id {result.get('run_id')!r} with adapter dir "
            f"{result.get('remote_adapter_dir')!r}, expected {identity.run_id!r} with {expected_dir!r}"
        )
    return download_adapter_from_volume(vol, expected_dir, local_dir)


@app.local_entrypoint()
def modal_main(
    config: str,
    dry_run: bool = False,
    gpu: str = DEFAULT_GPU,
    tokenizer_id: str = "",
) -> None:
    # preparing the run validates the config, dataset and TrainingArguments, so a live run fails here before dispatch
    prepared = prepare_run(Path(config), gpu=gpu, tokenizer_id=tokenizer_id or None)
    if dry_run:
        print(json.dumps(prepared.summary, indent=2))
        return

    remote_fn = train_a100_80gb if gpu == "A100-80GB" else train_h100
    metrics = remote_fn.remote(
        train_rows=prepared.train_rows,
        val_rows=prepared.val_rows,
        config_dict=train_config.config_to_dict(prepared.config),
        run_id=prepared.identity.run_id,
    )
    downloaded = download_run_adapter(volume, metrics, prepared.identity, prepared.local_adapter_dir)
    metrics["local_adapter_dir"] = str(prepared.local_adapter_dir)
    metrics["downloaded_files"] = downloaded
    print(json.dumps(metrics, indent=2))


def cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gemma-3-12B-pt completion-only LoRA SFT runner (local --dry-run)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Run config TOML: the single source of the model, data paths, seed and hyperparameters.",
    )
    parser.add_argument("--gpu", choices=SUPPORTED_GPUS, default=DEFAULT_GPU)
    parser.add_argument(
        "--tokenizer-id",
        type=str,
        default=None,
        help="Locally cached tokenizer for real boundary and length checks (default: whitespace stand-in).",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if not args.dry_run:
        parser.error("Use `modal run train/modal_train_gemma12b.py --config ...` for live GPU training.")

    try:
        prepared = prepare_run(args.config, gpu=args.gpu, tokenizer_id=args.tokenizer_id)
    except train_config.ConfigError as exc:
        parser.error(str(exc))
    print(json.dumps(prepared.summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
