"""Completion-only LoRA fine-tuning of Gemma 3: the training code every runner shares, and the direct GPU command."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import errno
import json
import os
import shutil
import stat
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

try:
    from train import adapter_lock, run_metrics, sft_utils, train_config
except ImportError:
    import adapter_lock
    import run_metrics
    import sft_utils
    import train_config

ADAPTER_ARTIFACT_FILES = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "metrics.json",
    train_config.RESOLVED_CONFIG_FILENAME,
    run_metrics.METRICS_FILENAME,
)
# a direct run's layout, relative to the config's output_dir:
# - runs/<run_id>/{checkpoints,adapter}: written by that one run and never again
# - peft: the adapter of the last finished run, replaced in one step
LOCAL_RUNS_SUBDIR = "runs"
LOCAL_ADAPTER_SUBDIR = "peft"
RUN_CHECKPOINTS_SUBDIR = "checkpoints"
RUN_ADAPTER_SUBDIR = "adapter"
# from <sys/stdio.h> on macOS and <linux/fs.h>, <fcntl.h> on Linux
_DARWIN_RENAME_SWAP = 0x00000002
_LINUX_RENAME_EXCHANGE = 1 << 1
_LINUX_AT_FDCWD = -100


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


def build_training_arguments(config: train_config.TrainConfig, output_dir: str, *, use_cpu: bool = False) -> Any:
    """The TrainingArguments of a run: bf16 on a GPU, and float32 on the CPU only when `use_cpu` asks for it."""
    from transformers import TrainingArguments

    training = config.training
    # the checkpointed blocks are recomputed without re-entering autograd
    activation_checkpointing_kwargs = {"use_reentrant": False} if training.activation_checkpointing else None
    return TrainingArguments(
        output_dir=output_dir,
        bf16=not use_cpu,
        use_cpu=use_cpu,
        learning_rate=training.learning_rate,
        lr_scheduler_type=training.lr_scheduler_type,
        # fraction of total steps; Transformers 5 takes it as a fractional warmup_steps
        warmup_steps=training.warmup_ratio,
        weight_decay=training.weight_decay,
        num_train_epochs=training.epochs,
        per_device_train_batch_size=training.batch_size,
        per_device_eval_batch_size=training.eval_batch_size,
        gradient_accumulation_steps=training.grad_accum,
        activation_checkpointing=training.activation_checkpointing,
        activation_checkpointing_kwargs=activation_checkpointing_kwargs,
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


def completion_only_trainer_class() -> type:
    """The Trainer of a run: its training loss projects only the positions that predict a completion token.

    The stock loss runs lm_head on every position of a batch and upcasts those logits to float32, though
    the positions before a prompt or padding token have no label. The loss and its gradients are the same
    when lm_head runs on the labelled positions alone, without the logits of the others.

    An evaluation step asks for the model outputs too, and takes the stock loss.
    """
    import torch
    from transformers import Trainer
    from transformers.trainer_utils import unwrap_peft_model

    class CompletionOnlyTrainer(Trainer):
        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            labels = inputs.get("labels")
            causal_lm = unwrap_peft_model(self.accelerator.unwrap_model(model))
            has_separate_lm_head = hasattr(causal_lm, "model") and hasattr(causal_lm, "lm_head")
            if return_outputs or labels is None or not has_separate_lm_head:
                return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
            # the hidden state of a position predicts the token after it
            shift_labels = labels[:, 1:]
            active_mask = shift_labels != sft_utils.IGNORE_INDEX
            active_labels = shift_labels[active_mask]
            if active_labels.numel() == 0:
                return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
            # Accelerate puts its bf16 autocast around the forward of the model the Trainer was given, and
            # this goes past that forward: the LoRA layers and lm_head need the same autocast here
            with self.accelerator.autocast():
                hidden_states = causal_lm.model(**inputs, return_dict=True).last_hidden_state
                active_hidden = hidden_states[:, :-1, :][active_mask.to(hidden_states.device)]
                active_logits = causal_lm.lm_head(active_hidden).float()
            active_labels = active_labels.to(active_logits.device)
            # as the stock loss: the mean of this batch, or its share of the tokens the optimizer step accumulates
            if num_items_in_batch is None:
                return torch.nn.functional.cross_entropy(active_logits, active_labels)
            loss = torch.nn.functional.cross_entropy(active_logits, active_labels, reduction="sum")
            if torch.is_tensor(num_items_in_batch):
                num_items_in_batch = num_items_in_batch.to(loss.device)
            return loss / num_items_in_batch

    return CompletionOnlyTrainer


def build_dataset_examples(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    encode_fn: Callable[[str], list[int]],
    *,
    data: train_config.DataConfig,
    eos_token_id: int,
    bos_token_id: int | None,
) -> tuple[list[dict[str, list[int]]], list[dict[str, list[int]]]]:
    validation_errors = sft_utils.validate_dataset(
        train_rows,
        val_rows,
        max_date=date.fromisoformat(data.max_date),
        min_words=data.min_words,
        max_words=data.max_words,
    )
    if validation_errors:
        raise ValueError("Dataset validation failed:\n" + "\n".join(validation_errors))
    train_examples, val_examples = (
        sft_utils.build_split_examples(
            rows,
            encode_fn,
            split_name=split_name,
            eos_token_id=eos_token_id,
            bos_token_id=bos_token_id,
            max_seq_len=data.max_seq_len,
        )
        for split_name, rows in (("train", train_rows), ("val", val_rows))
    )
    return train_examples, val_examples


@dataclass(frozen=True)
class RunInputs:
    """What one training run is made of: the validated config, its identity and the rows of both splits."""

    config: train_config.TrainConfig
    identity: train_config.RunIdentity
    train_rows: list[dict[str, Any]]
    val_rows: list[dict[str, Any]]


@dataclass(frozen=True)
class CpuModel:
    """A small model and its tokenizer, trained in float32 on the CPU in place of the base model on a GPU."""

    model: Any
    tokenizer: Any


def run_training(
    inputs: RunInputs,
    *,
    checkpoints_dir: Path,
    adapter_dir: Path,
    extra_summary: Mapping[str, Any] | None = None,
    cpu_model: CpuModel | None = None,
) -> dict[str, Any]:
    """Train one LoRA adapter and save its five files in adapter_dir; returns the summary in metrics.json.

    Checkpoints and the live metrics rows go to checkpoints_dir, which this call creates and
    which must not exist yet. `extra_summary` adds a runner's own fields to the summary.

    The base model and its tokenizer are downloaded and trained in bf16 on a CUDA GPU, and the
    call fails before any download when there is none. Tests pass a `cpu_model` instead, which
    goes through the same steps without a GPU or a download.
    """
    config = inputs.config
    identity = inputs.identity
    use_cpu = cpu_model is not None
    if not use_cpu:
        sft_utils.ensure_cuda_gpu_available()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch
    from peft import LoraConfig, get_peft_model
    from peft.helpers import disable_input_dtype_casting
    from transformers import (
        AutoTokenizer,
        Gemma3ForConditionalGeneration,
        set_seed,
    )

    set_seed(config.run.seed)
    if cpu_model is None:
        tokenizer = AutoTokenizer.from_pretrained(config.model.base_model)
    else:
        tokenizer = cpu_model.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    def encode_fn(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    train_examples, val_examples = build_dataset_examples(
        inputs.train_rows,
        inputs.val_rows,
        encode_fn,
        data=config.data,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
    )

    class _ListDataset(torch.utils.data.Dataset):
        def __init__(self, items: list[dict[str, list[int]]]) -> None:
            self._items = items

        def __len__(self) -> int:
            return len(self._items)

        def __getitem__(self, index: int) -> dict[str, list[int]]:
            return self._items[index]

    if cpu_model is None:
        model = Gemma3ForConditionalGeneration.from_pretrained(
            config.model.base_model,
            dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="sdpa",
        )
    else:
        model = cpu_model.model
    model.config.use_cache = False
    # Gemma 3's language model reads use_cache from its own text config, where it defaults to True:
    # left on, every forward without activation checkpointing builds a key/value cache nothing reads
    text_config = getattr(model.config, "text_config", None)
    if text_config is not None:
        text_config.use_cache = False
    if config.training.activation_checkpointing:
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

    # a run id that already trained here fails now, before any step runs
    checkpoints_dir.mkdir(parents=True)

    training_args = build_training_arguments(config, str(checkpoints_dir), use_cpu=use_cpu)

    # rows are written beside the checkpoints while training and copied beside the adapter only
    # once it is saved, so the adapter directory holds nothing but a finished run's files
    live_metrics_path = checkpoints_dir / run_metrics.METRICS_FILENAME
    metrics_writer = run_metrics.MetricsJsonlWriter(live_metrics_path)
    metrics_callback = run_metrics.make_metrics_callback(metrics_writer, identity)

    trainer_class = completion_only_trainer_class()
    trainer = trainer_class(
        model=model,
        args=training_args,
        train_dataset=_ListDataset(train_examples),
        eval_dataset=_ListDataset(val_examples),
        data_collator=lambda batch: _collate_completion_only(batch, tokenizer.pad_token_id),
        callbacks=[metrics_callback],
    )
    # PEFT casts each LoRA layer's bf16 input to its float32 weights, and bf16 autocast then runs the
    # layer in bf16 anyway: skipping the cast drops a copy per layer and changes no value, and the
    # weights and the optimizer state stay float32; without autocast the cast is what aligns the dtypes
    lora_input_casting = disable_input_dtype_casting(model) if training_args.bf16 else contextlib.nullcontext()
    with lora_input_casting:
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
    return run_metrics.write_summary(
        adapter_dir / "metrics.json",
        {
            **asdict(identity),
            "adapter_dir": str(adapter_dir),
            **(extra_summary or {}),
            "target_modules_regex": lora_regex,
            "config": train_config.config_to_dict(config),
            "train_metrics": train_result.metrics,
            "eval_metrics": eval_metrics,
            "train_token_stats": sft_utils.summarize_token_lengths(train_examples),
            "val_token_stats": sft_utils.summarize_token_lengths(val_examples),
        },
    )


@dataclass(frozen=True)
class PreparedRun:
    """One validated run: what training receives, and the summary a dry run prints."""

    inputs: RunInputs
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


def prepare_run(config_path: Path, *, tokenizer_id: str | None = None) -> PreparedRun:
    """Load one run config and check all a live run needs, so a bad run fails before any GPU work.

    The config is validated before any dataset is read. `tokenizer_id` names a locally cached
    tokenizer for real boundary and length checks; without it a whitespace stand-in is used.
    """
    config = train_config.load_train_config(config_path)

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
        data=config.data,
        eos_token_id=eos_token_id,
        bos_token_id=bos_token_id,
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
    # - on the CPU: Transformers refuses bf16 where it finds no GPU, and this check also runs on machines without one
    with tempfile.TemporaryDirectory() as scratch_dir:
        build_training_arguments(config, scratch_dir, use_cpu=True)

    identity = train_config.identify_run(config, train_rows, val_rows)
    local_adapter_dir = train_config.project_path(config.run.output_dir) / LOCAL_ADAPTER_SUBDIR
    summary = {
        "mode": "dry-run",
        **asdict(identity),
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
        inputs=RunInputs(config=config, identity=identity, train_rows=train_rows, val_rows=val_rows),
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

    This is the one step that publishes a staged adapter over an existing directory.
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


def publish_local_adapter(
    local_dir: Path,
    write_adapter_files: Callable[[Path], None],
    filenames: tuple[str, ...] = ADAPTER_ARTIFACT_FILES,
) -> list[str]:
    """Stage one adapter beside local_dir and publish it there in a single step.

    `write_adapter_files` fills the empty staging directory with `filenames`: a direct run copies
    them from its run directory, and the Modal runner downloads them.

    An existing local_dir is exchanged with the staged copy in one system call: it is never
    absent and never holds a mix of two adapters. Whatever else lived in it (a converted mlx/
    adapter) is copied into the staged copy first, then moved over from the previous directory,
    so a conversion written while the adapter was staged is kept. A failure up to the exchange
    leaves local_dir exactly as it was; if an entry cannot be moved over afterwards, the previous
    directory stays in a holder beside local_dir with every entry that was not moved.

    The staged copy sits in a holder only this user can enter, and takes the mode of the directory
    it replaces before the exchange: a private local_dir stays private, and the copies of its other
    entries are never easier to reach than the originals. A new local_dir gets the mode the process
    umask gives any new directory.

    The copy, the exchange and the moves run under the directory's lock, which the MLX conversion
    and a local adapter load also hold: none starts while another is under way.
    """
    # resolved, so the holder shares the target's filesystem and "." has a name
    target_dir = local_dir.resolve()
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    # mkdtemp creates the holder with mode 0700
    holder_dir = Path(tempfile.mkdtemp(prefix=f".{target_dir.name}.staged-", dir=target_dir.parent))
    stage_dir = holder_dir / target_dir.name
    restoring_other_entries = False
    try:
        stage_dir.mkdir()
        write_adapter_files(stage_dir)
        with adapter_lock.exclusive(target_dir):
            if target_dir.is_dir():
                _copy_other_entries(target_dir, stage_dir, filenames)
                stage_dir.chmod(stat.S_IMODE(target_dir.stat().st_mode))
                _exchange_directories(stage_dir, target_dir)
                # stage_dir is the previous directory from here on
                restoring_other_entries = True
                _restore_other_entries(stage_dir, target_dir, filenames)
                restoring_other_entries = False
            else:
                os.rename(stage_dir, target_dir)
    finally:
        # the unpublished staged adapter or the previous adapter, never entries that were not moved over
        if not restoring_other_entries:
            shutil.rmtree(holder_dir, ignore_errors=True)
    return [str(local_dir / filename) for filename in filenames]


def local_run_dir(inputs: RunInputs) -> Path:
    """The directory one direct run alone writes: <output_dir>/runs/<run_id>."""
    return train_config.project_path(inputs.config.run.output_dir) / LOCAL_RUNS_SUBDIR / inputs.identity.run_id


def publish_run_adapter(run_adapter_dir: Path, local_dir: Path) -> list[str]:
    """Publish the adapter a finished direct run saved in its own directory at local_dir."""

    def copy_saved_adapter(stage_dir: Path) -> None:
        for filename in ADAPTER_ARTIFACT_FILES:
            shutil.copyfile(run_adapter_dir / filename, stage_dir / filename)

    return publish_local_adapter(local_dir, copy_saved_adapter)


def run_local_training(prepared: PreparedRun, *, cpu_model: CpuModel | None = None) -> dict[str, Any]:
    """Train a prepared run on this machine and publish its adapter at <output_dir>/peft.

    The checkpoints, the live metrics rows and the saved adapter stay in the run's own directory.
    The adapter there is copied to <output_dir>/peft only when the run has finished, so a failed
    or interrupted run leaves the last published adapter as it was. `cpu_model` is passed to
    `run_training`.
    """
    run_dir = local_run_dir(prepared.inputs)
    adapter_dir = run_dir / RUN_ADAPTER_SUBDIR
    summary = run_training(
        prepared.inputs,
        checkpoints_dir=run_dir / RUN_CHECKPOINTS_SUBDIR,
        adapter_dir=adapter_dir,
        cpu_model=cpu_model,
    )
    return {
        **summary,
        "local_adapter_dir": str(prepared.local_adapter_dir),
        "published_files": publish_run_adapter(adapter_dir, prepared.local_adapter_dir),
    }


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    """The arguments every training command takes."""
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Run config TOML: the single source of the model, data, seed and hyperparameters.",
    )
    parser.add_argument(
        "--tokenizer-id",
        type=str,
        default=None,
        help="Locally cached tokenizer for real boundary and length checks (default: whitespace stand-in).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check the config, the dataset and the training arguments, then stop.",
    )


def cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gemma-3-12B-pt completion-only LoRA SFT on this machine's CUDA GPU."
    )
    add_run_arguments(parser)
    args = parser.parse_args(argv)

    try:
        if not args.dry_run:
            # a machine that cannot train learns so before its dataset is read
            sft_utils.ensure_cuda_gpu_available()
        prepared = prepare_run(args.config, tokenizer_id=args.tokenizer_id)
    except train_config.ConfigError as exc:
        parser.error(str(exc))
    except sft_utils.GpuUnavailableError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.dry_run:
        print(json.dumps({**prepared.summary, "local_run_dir": str(local_run_dir(prepared.inputs))}, indent=2))
        return 0

    print(json.dumps(run_local_training(prepared), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
