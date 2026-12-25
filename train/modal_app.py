"""Modal runner for train/sft.py: trains on a Modal GPU, keeps runs on a volume and downloads the adapter."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import modal

try:
    from train import run_metrics, sft, sft_utils, train_config
except ImportError:
    import run_metrics
    import sft
    import sft_utils
    import train_config

APP_NAME = "gemma3-12b-pt-sft"
VOLUME_NAME = "gemma3-12b-sft-vol"
VOLUME_MOUNT_PATH = "/vol"
SUPPORTED_GPUS = ("A100-80GB", "H100")
DEFAULT_GPU = SUPPORTED_GPUS[0]
# volume layout, relative to the mount:
# - runs/<run_name>/<run_id>/{checkpoints,adapter}: written by that one execution and never again
#   Modal also commits a mounted volume on its own, in the background and when a container stops, so
#   an execution that never finished can stay here for good; only a complete one is ever used
# - adapters/<run_name>[/peft]: adapters saved before executions had their own directories; no run writes there
# - hf_cache: the Hugging Face download cache that training and inference share
#   hf-xet's own cache is not there but on each container's disk: it holds a log file open, and
#   Volume.reload() refuses while a file under the mount is open
# no file says which execution of a run name is the newest: run ids sort by launch time, and
# inference takes the greatest one whose execution is complete, so executions share no file
# - the first executions have run ids with the start to the second, and configs without the post
#   limits; inference still finds and loads them, and training writes none like them
RUNS_DIR = "runs"
ADAPTERS_DIR = "adapters"
EXECUTION_ADAPTER_SUBDIR = "adapter"
XET_CACHE_PATH = "/tmp/hf_xet_cache"
# - the Xet cache is set in the image, so it is off the volume whatever starts hf-xet first
# - so is the Hugging Face cache: Transformers reads HF_HOME once, when it is first imported, and a
#   container that imported it before `use_volume_hf_cache` would download the model to its own disk
# - PyTorch reads the allocator setting when CUDA starts: expandable segments grow one reservation
#   instead of adding fixed blocks, so batches of differing length fragment less GPU memory
IMAGE_ENV = {
    "HF_HOME": f"{VOLUME_MOUNT_PATH}/hf_cache",
    sft_utils.HF_XET_CACHE_ENV: XET_CACHE_PATH,
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}
# one directory name on the volume: no separator, no "." or "..", no hidden name
_PATH_SEGMENT = r"[A-Za-z0-9][A-Za-z0-9._-]*"
_IDENTITY_FIELDS = tuple(field.name for field in fields(train_config.RunIdentity))

# the GPU image installs exactly what uv.lock resolves for the `train` dependency group, so it runs
# the Transformers release that the local --dry-run TrainingArguments check ran against
# - the project directory is absolute: uv_sync reads pyproject.toml and uv.lock from there at build
#   time, and a relative path would resolve against the caller's working directory
# - uv sync installs default groups (`dev`) besides the named one; --no-default-groups keeps the
#   test and lint tools out of the image
# - the environment is set after the install, so a changed variable leaves the installed layer cached
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(
        str(train_config.PROJECT_ROOT),
        groups=["train"],
        frozen=True,
        extra_options="--no-default-groups",
    )
    .env(IMAGE_ENV)
    .add_local_python_source("train")
)

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def validate_gpu(gpu: str) -> None:
    if gpu not in SUPPORTED_GPUS:
        raise ValueError(f"Unsupported gpu {gpu!r}; expected one of {SUPPORTED_GPUS}")


def execution_dir(run_name: str, run_id: str) -> str:
    """Volume-relative directory that one execution alone writes: runs/<run_name>/<run_id>.

    The run id must be one `train_config.make_run_id` mints for this run name. Inference orders
    a run name's executions by run id, and any other name would sort by something other than
    its launch time.
    """
    sft_utils.validate_run_name(run_name)
    if not train_config.is_run_id(run_id, run_name):
        raise ValueError(
            f"run id must be {run_name}-<UTC start, YYYYMMDDTHHMMSSffffffZ>-<8 hex digits>-<8 hex digits>, "
            f"got {run_id!r}"
        )
    return f"{RUNS_DIR}/{run_name}/{run_id}"


def execution_adapter_dir(run_name: str, run_id: str) -> str:
    """Volume-relative directory of the adapter one execution saved."""
    return f"{execution_dir(run_name, run_id)}/{EXECUTION_ADAPTER_SUBDIR}"


def earlier_execution_adapter_dir(run_name: str, run_id: str) -> str:
    """Volume-relative adapter directory of an execution whose run id has its start to the second.

    Only for reading what such an execution saved: `execution_dir` names where a run writes,
    and refuses this run id.
    """
    sft_utils.validate_run_name(run_name)
    if not train_config.is_second_resolution_run_id(run_id, run_name):
        raise ValueError(
            f"run id must be {run_name}-<UTC start, YYYYMMDDTHHMMSSZ>-<8 hex digits>-<8 hex digits>, got {run_id!r}"
        )
    return f"{RUNS_DIR}/{run_name}/{run_id}/{EXECUTION_ADAPTER_SUBDIR}"


def execution_run_ids(mount_path: Path, run_name: str) -> list[str]:
    """Run ids of the executions of a run name that have a directory on the volume, newest first.

    The order is launch order (`train_config.run_id_launch_order`), across run ids with the
    start to the microsecond and the first ones, with the start to the second. An entry under
    any other name is not an execution and is left out.
    """
    sft_utils.validate_run_name(run_name)
    run_name_dir = mount_path / RUNS_DIR / run_name
    if not run_name_dir.is_dir():
        return []
    launch_orders = {
        entry.name: train_config.run_id_launch_order(entry.name, run_name) for entry in run_name_dir.iterdir()
    }
    return sorted(
        (run_id for run_id, launch_order in launch_orders.items() if launch_order is not None),
        key=launch_orders.__getitem__,
        reverse=True,
    )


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


def completed_execution_summary(
    mount_path: Path, run_name: str, run_id: str, *, earlier_format: bool = False
) -> dict[str, Any] | None:
    """The summary a finished execution saved, or None unless runs/<run_name>/<run_id> holds a whole one.

    This is the one test of a complete execution. A redelivered training input and inference
    choosing the adapter of a run name both ask here, so neither accepts an execution the other
    refuses. All five adapter files must be there and not empty. metrics.json, which training
    writes last, must name this run name, run id and adapter directory. The files written before
    it must be the ones its run saved: the resolved config as rendered from its config and
    hashes, and metrics rows that all carry its identity and end with the summary row. A config
    saved before [training] had `eval_batch_size` or `activation_checkpointing` is accepted
    without the key. Nothing is written here.

    `earlier_format` applies the same test to one of the first executions instead: its run id
    has the start to the second, and its config has no post limits in [data]. Such a run id is
    refused without it, and any other run id is refused with it, so a config without the limits
    is accepted only where the first executions saved one. Only inference passes it: training
    neither commits nor recovers such an execution.
    """
    if earlier_format:
        remote_adapter_dir = earlier_execution_adapter_dir(run_name, run_id)
    else:
        remote_adapter_dir = execution_adapter_dir(run_name, run_id)
    adapter_dir = mount_path / remote_adapter_dir
    for filename in sft.ADAPTER_ARTIFACT_FILES:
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
    named = {"run_name": run_name, "run_id": run_id, "remote_adapter_dir": remote_adapter_dir}
    if not _holds(summary, named) or not isinstance(summary.get("config"), dict):
        return None
    provenance = {name: summary.get(name) for name in _IDENTITY_FIELDS}
    identity = train_config.RunIdentity(**provenance)
    try:
        if earlier_format:
            saved_resolved_config = train_config.render_earlier_resolved_config(summary["config"], identity)
        else:
            saved_resolved_config = train_config.render_saved_resolved_config(summary["config"], identity)
    except train_config.ConfigError:
        return None
    # metric_rows has a last row: the file is not empty, and a blank line is not JSON
    saved_by_its_run = (
        # a valid config has a [run] table with a name
        summary["config"]["run"]["name"] == run_name
        and resolved_config == saved_resolved_config
        and all(_holds(row, provenance) for row in metric_rows)
        and _holds(metric_rows[-1], {"event": run_metrics.SUMMARY_EVENT})
    )
    return summary if saved_by_its_run else None


def recover_completed_execution(
    mount_path: Path, config: train_config.TrainConfig, identity: train_config.RunIdentity
) -> dict[str, Any] | None:
    """The summary this execution saved when it finished, or None unless its files prove that it did.

    Modal delivers an input again, run id included, when a worker is lost before the result
    reaches the caller; by then the first delivery may have saved and committed its execution.
    The execution must be complete, by the test inference applies too, and its summary must
    carry this input's config, config hash and data hash: a complete execution of another
    config or dataset under this run id is not this one. Nothing is written here.
    """
    summary = completed_execution_summary(mount_path, identity.run_name, identity.run_id)
    expected_summary = {
        **asdict(identity),
        "adapter_dir": str(mount_path / execution_adapter_dir(identity.run_name, identity.run_id)),
        "config": train_config.config_to_dict(config),
    }
    return summary if _holds(summary, expected_summary) else None


def commit_execution(vol: Any, mount_path: Path, run_name: str, run_id: str) -> None:
    """Commit a finished execution, so a run that returns has saved what a redelivered input and inference look for.

    Every file of the execution is inside runs/<run_name>/<run_id>, so the commit cannot undo
    or reorder another execution's: inference chooses by run id, whichever execution committed
    last. An execution that `completed_execution_summary` refuses is refused here too.

    This commit is not what keeps an unfinished execution off the volume. Modal commits a
    mounted volume on its own, in the background while a function runs and when its container
    stops, so the files of an execution that was interrupted can be on the volume for good.
    The test of a complete execution is what keeps such a directory out of use: inference
    passes over it, and `_run_training` fails an input delivered again with its run id.
    """
    if completed_execution_summary(mount_path, run_name, run_id) is None:
        raise FileNotFoundError(
            f"{mount_path / execution_dir(run_name, run_id)} is not a complete execution: its adapter "
            f"directory must hold {', '.join(sft.ADAPTER_ARTIFACT_FILES)} as one finished run saved them"
        )
    vol.commit()


def use_volume_hf_cache() -> None:
    """Keep Hugging Face downloads on the volume; this runs before Transformers or PEFT is imported."""
    sft_utils.use_hf_cache(f"{VOLUME_MOUNT_PATH}/hf_cache", xet_cache_dir=XET_CACHE_PATH)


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
        # the execution is committed, or this container would not see it: nothing is written or committed again
        return completed
    # checkpoints, live metrics and the adapter all go under this execution's own directory, so
    # overlapping runs of one run name never share a file; a reused run id fails before the model loads
    try:
        run_dir = create_execution_dir(mount_path, config.run.name, run_id)
    except FileExistsError as exc:
        if completed_execution_summary(mount_path, config.run.name, run_id) is not None:
            # a whole execution, of another config or dataset
            raise
        # an earlier delivery was interrupted after Modal had committed some of its files on its own
        raise FileExistsError(
            f"{exc}. It is not a complete execution: an earlier delivery of this run id stopped before it "
            "finished, and its files stayed on the volume. They are not reused, rewritten or selected by "
            "inference; launch the run again to train under a new run id"
        ) from exc
    use_volume_hf_cache()
    remote_adapter_dir = execution_adapter_dir(config.run.name, run_id)
    summary = sft.run_training(
        sft.RunInputs(config=config, identity=identity, train_rows=train_rows, val_rows=val_rows),
        checkpoints_dir=run_dir / "checkpoints",
        adapter_dir=mount_path / remote_adapter_dir,
        extra_summary={"remote_adapter_dir": remote_adapter_dir},
    )
    commit_execution(volume, mount_path, config.run.name, run_id)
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


def download_adapter_from_volume(
    vol: Any,
    remote_adapter_dir: str,
    local_dir: Path,
    filenames: tuple[str, ...] = sft.ADAPTER_ARTIFACT_FILES,
) -> list[str]:
    """Download one committed adapter directory and publish it at local_dir in a single step.

    `remote_adapter_dir` is the volume-relative directory a training run returned. No run writes
    there after its commit, so the separate read_file requests cannot see two runs' files. The
    resolved config and the metrics rows travel with the adapter weights.

    The files are staged and published by `sft.publish_local_adapter`, as a direct run's are: an
    existing local_dir is never absent and never holds a mix of two adapters, and whatever else
    lived in it (a converted mlx/ adapter) is kept.

    Runs on the unmounted local client, so it only uses read_file: Volume.reload()
    is container-only, and the remote function's commit already made the files visible.
    """
    if re.fullmatch(rf"{_PATH_SEGMENT}(?:/{_PATH_SEGMENT})*", remote_adapter_dir) is None:
        raise ValueError(
            f"remote adapter dir must be a relative volume path of plain names, got {remote_adapter_dir!r}"
        )

    def download(stage_dir: Path) -> None:
        for filename in filenames:
            with (stage_dir / filename).open("wb") as handle:
                for chunk in vol.read_file(f"{remote_adapter_dir}/{filename}"):
                    handle.write(chunk)

    return sft.publish_local_adapter(local_dir, download, filenames)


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


def dry_run_summary(prepared: sft.PreparedRun, gpu: str) -> dict[str, Any]:
    """The summary of a prepared run, with where it would train and save on Modal."""
    identity = prepared.inputs.identity
    return {
        **prepared.summary,
        "app_name": APP_NAME,
        "volume_name": VOLUME_NAME,
        "gpu": gpu,
        "adapter_output_path": (
            f"{VOLUME_MOUNT_PATH}/{execution_adapter_dir(identity.run_name, identity.run_id)}"
        ),
    }


@app.local_entrypoint()
def modal_main(
    config: str,
    dry_run: bool = False,
    gpu: str = DEFAULT_GPU,
    tokenizer_id: str = "",
) -> None:
    validate_gpu(gpu)
    # preparing the run validates the config, dataset and TrainingArguments, so a live run fails here before dispatch
    prepared = sft.prepare_run(Path(config), tokenizer_id=tokenizer_id or None)
    if dry_run:
        print(json.dumps(dry_run_summary(prepared, gpu), indent=2))
        return

    inputs = prepared.inputs
    remote_fn = train_a100_80gb if gpu == "A100-80GB" else train_h100
    metrics = remote_fn.remote(
        train_rows=inputs.train_rows,
        val_rows=inputs.val_rows,
        config_dict=train_config.config_to_dict(inputs.config),
        run_id=inputs.identity.run_id,
    )
    downloaded = download_run_adapter(volume, metrics, inputs.identity, prepared.local_adapter_dir)
    metrics["local_adapter_dir"] = str(prepared.local_adapter_dir)
    metrics["downloaded_files"] = downloaded
    print(json.dumps(metrics, indent=2))


def cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Modal runner for Gemma-3-12B-pt LoRA SFT (local --dry-run; live runs use `modal run`)."
    )
    sft.add_run_arguments(parser)
    parser.add_argument("--gpu", choices=SUPPORTED_GPUS, default=DEFAULT_GPU)
    args = parser.parse_args(argv)

    if not args.dry_run:
        parser.error("Use `modal run train/modal_app.py --config ...` for live GPU training.")

    try:
        prepared = sft.prepare_run(args.config, tokenizer_id=args.tokenizer_id)
    except train_config.ConfigError as exc:
        parser.error(str(exc))
    print(json.dumps(dry_run_summary(prepared, args.gpu), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
