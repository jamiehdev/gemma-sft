from __future__ import annotations

import ast
import functools
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import tomllib
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from scripts import generate
from scripts.common import build_zero_shot_prompt
from train import run_metrics, sft, sft_utils, train_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "gemma3_12b_lora.toml"
# the limits the default run config sets in [data]
DATA_LIMITS: dict[str, Any] = {"max_date": date(2021, 12, 31), "min_words": 180, "max_words": 275}
GEMMA3_TOKENIZER_ID = "mlx-community/gemma-3-12b-pt-4bit-text"
CANONICAL_PROMPT = build_zero_shot_prompt("- ship fix")
RUN_1_EARLIER_ID = "run-1-20260303T040506000000Z-abcdef01-8c9d0e1f"
RUN_1_ID = "run-1-20260304T050607123456Z-abcdef01-0a1b2c3d"
# launched one microsecond after RUN_1_ID, so it is the newer execution of the two
RUN_1_RERUN_ID = "run-1-20260304T050607123457Z-abcdef01-4e5f6a7b"
RUN_1_ADAPTER_DIR = f"runs/run-1/{RUN_1_ID}/adapter"
# a run id as the first executions got one, with the start to the second: here the second of RUN_1_ID
RUN_1_FIRST_FORMAT_ID = "run-1-20260304T050607Z-abcdef01-0a1b2c3d"
RUN_1_FIRST_FORMAT_ADAPTER_DIR = f"runs/run-1/{RUN_1_FIRST_FORMAT_ID}/adapter"
FIRST_FORMAT_CONFIG_HASH = "c0d870548d237ea8a16441992d61ea043b24a74a0d1a798b4362dd64fc997783"
FIRST_FORMAT_DATA_HASH = "d" * 64
# resolved_config.toml to the byte as one of the first executions saved it: [data] has no post limits
FIRST_FORMAT_RESOLVED_CONFIG = f"""\
# Resolved config of training run {RUN_1_FIRST_FORMAT_ID}
# config_hash = {FIRST_FORMAT_CONFIG_HASH}
# data_hash = {FIRST_FORMAT_DATA_HASH}

[run]
name = "run-1"
seed = 42
output_dir = "adapters/gemma3-12b-sft"

[model]
base_model = "unsloth/gemma-3-12b-pt"

[data]
train_path = "data/sft_train.jsonl"
val_path = "data/sft_val.jsonl"
max_seq_len = 2048

[lora]
r = 16
alpha = 32
dropout = 0.05
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

[training]
epochs = 2
learning_rate = 0.0002
batch_size = 1
grad_accum = 8
warmup_ratio = 0.05
weight_decay = 0.01
lr_scheduler_type = "cosine"
logging_steps = 1
"""
# run by `python -c` with a config path and a scratch directory: a machine whose PyTorch finds neither CUDA nor MPS
CPU_ONLY_DRY_RUN_SCRIPT = """
import functools
import sys
from pathlib import Path

import pytest
import torch

torch.cuda.is_available = lambda: False
# PyTorch caches this function and reads the cache wrapper's attributes when it is imported
torch.backends.mps.is_available = functools.cache(lambda: False)

from train import sft

config_path = Path(sys.argv[1])
prepared = sft.prepare_run(config_path)
# a live run still asks for bf16 on a GPU, which Transformers refuses here
with pytest.raises(ValueError, match="bf16/gpu"):
    sft.build_training_arguments(prepared.inputs.config, sys.argv[2])
raise SystemExit(sft.cli_main(["--config", str(config_path), "--dry-run"]))
"""
# run by `python -c` with the mount of a volume and a directory on the container's own disk: prints the
# files under each that the process holds open once Hugging Face has started its Xet session
XET_SESSION_OPEN_FILES_SCRIPT = """
import fcntl
import json
import os
import sys
from pathlib import Path

from train import sft_utils

directories = {"volume": Path(sys.argv[1]).resolve(), "container disk": Path(sys.argv[2]).resolve()}
sft_utils.use_hf_cache(
    str(directories["volume"] / "hf_cache"),
    xet_cache_dir=str(directories["container disk"] / "hf_xet_cache"),
)

from huggingface_hub.utils._xet import get_xet_session

# what the first Xet download of a process does before it asks the Hub for a file
session = get_xet_session()
linux_descriptors = Path("/proc/self/fd")
open_files = []
for descriptor in os.listdir(linux_descriptors if linux_descriptors.is_dir() else "/dev/fd"):
    try:
        if linux_descriptors.is_dir():
            open_file = os.readlink(linux_descriptors / descriptor)
        else:
            open_file = fcntl.fcntl(int(descriptor), fcntl.F_GETPATH, bytes(1024)).rstrip(b"\\0").decode()
    except OSError:
        # not a file, or the descriptor that listed the directory, closed by now
        continue
    open_files.append(Path(open_file))
open_under = {
    name: sorted(str(open_file) for open_file in open_files if open_file.is_relative_to(directory))
    for name, directory in directories.items()
}
print(json.dumps(open_under))
"""


@pytest.fixture
def train_app() -> ModuleType:
    pytest.importorskip("modal")
    from train import modal_app

    return modal_app


@pytest.fixture(params=["train.sft", "train.modal_app"])
def training_cli_main(request: pytest.FixtureRequest) -> Callable[[list[str]], int]:
    """The command line of each training runner."""
    if request.param == "train.sft":
        return sft.cli_main
    return request.getfixturevalue("train_app").cli_main


@pytest.fixture
def peft_to_mlx() -> ModuleType:
    pytest.importorskip("mlx.core")
    from train import peft_to_mlx

    return peft_to_mlx


def _cached_gemma3_tokenizer() -> Any:
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(GEMMA3_TOKENIZER_ID, local_files_only=True)
    except OSError:
        pytest.skip("cached gemma-3 tokenizer unavailable")


def _make_words(count: int, prefix: str = "word") -> str:
    return " ".join(f"{prefix}{idx}" for idx in range(count))


def _make_row(
    row_id: str,
    *,
    date_str: str = "2021-06-15",
    word_count: int = 200,
    prefix: str = "tok",
    prompt_text: str = CANONICAL_PROMPT,
) -> dict[str, Any]:
    completion = _make_words(word_count, prefix=prefix)
    return {
        "id": row_id,
        "prompt_text": prompt_text,
        "completion_text": completion,
        "date": date_str,
        "word_count": word_count,
    }


def _write_run_config(tmp_path: Path, config: train_config.TrainConfig) -> Path:
    config_path = tmp_path / "run.toml"
    config_path.write_text(train_config.dumps_toml(config), encoding="utf-8")
    return config_path


def _one_row_dataset_config(tmp_path: Path) -> train_config.TrainConfig:
    """The default run config pointed at a one-row train and val split under tmp_path."""
    train_path = tmp_path / "sft_train.jsonl"
    val_path = tmp_path / "sft_val.jsonl"
    train_path.write_text(
        json.dumps(_make_row("tr-1", date_str="2021-10-01", word_count=190, prefix="trainw")) + "\n",
        encoding="utf-8",
    )
    val_path.write_text(
        json.dumps(_make_row("va-1", date_str="2021-11-01", word_count=210, prefix="valw")) + "\n",
        encoding="utf-8",
    )
    config = train_config.load_train_config(DEFAULT_CONFIG_PATH)
    return replace(
        config,
        run=replace(config.run, name="smoke-dry", output_dir=str(tmp_path / "adapters" / "smoke-dry")),
        data=replace(config.data, train_path=str(train_path), val_path=str(val_path)),
    )


def test_validate_dataset_accepts_valid_pre_2022_disjoint_splits() -> None:
    train_rows = [_make_row("tr-1", date_str="2021-12-31", word_count=180, prefix="alpha")]
    val_rows = [_make_row("va-1", date_str="2020-01-02", word_count=275, prefix="beta")]
    assert sft_utils.validate_dataset(train_rows, val_rows, **DATA_LIMITS) == []


def test_validate_dataset_rejects_date_after_cutoff() -> None:
    train_rows = [_make_row("tr-late", date_str="2022-01-01", word_count=200, prefix="alpha")]
    val_rows = [_make_row("va-1", date_str="2021-05-01", word_count=200, prefix="beta")]
    errors = sft_utils.validate_dataset(train_rows, val_rows, **DATA_LIMITS)
    assert any("2022-01-01" in err and "2021-12-31" in err for err in errors)


def test_validate_dataset_rejects_word_count_out_of_range() -> None:
    train_rows = [_make_row("tr-short", word_count=179, prefix="alpha")]
    val_rows = [_make_row("va-long", word_count=276, prefix="beta")]
    errors = sft_utils.validate_dataset(train_rows, val_rows, **DATA_LIMITS)
    assert any("179" in err for err in errors)
    assert any("276" in err for err in errors)


def test_validate_dataset_rejects_train_val_id_and_text_overlap() -> None:
    train_rows = [_make_row("dup-id", word_count=200, prefix="same")]
    val_rows = [_make_row("dup-id", word_count=200, prefix="same")]
    errors = sft_utils.validate_dataset(train_rows, val_rows, **DATA_LIMITS)
    assert any("id overlap" in err for err in errors)
    assert any("completion_text overlap" in err for err in errors)


def test_completion_only_masking_and_token_summary() -> None:
    vocab = {
        "hello": 10,
        "prompt": 11,
        "draft": 12,
        "body": 13,
        "text": 14,
    }
    bos_id = 2
    eos_id = 1

    def encode_fn(text: str) -> list[int]:
        return [vocab[tok] for tok in text.split()]

    example = sft_utils.build_completion_only_example(
        "hello prompt\n",
        "draft body text",
        encode_fn,
        eos_token_id=eos_id,
        bos_token_id=bos_id,
        max_seq_len=32,
    )
    assert example["input_ids"] == [2, 10, 11, 12, 13, 14, 1]
    assert example["labels"] == [-100, -100, -100, 12, 13, 14, 1]
    assert example["attention_mask"] == [1] * 7

    stats = sft_utils.summarize_token_lengths([example])
    assert stats["count"] == 1
    assert stats["prompt_min"] == 3
    assert stats["completion_min"] == 4
    assert stats["total_max"] == 7
    assert stats["total_supervised_tokens"] == 4


def test_completion_only_masking_refuses_silent_truncation() -> None:
    with pytest.raises(ValueError, match="max_seq_len"):
        sft_utils.build_completion_only_example(
            "a b c\n",
            "d e f",
            sft_utils.default_whitespace_encode,
            eos_token_id=1,
            max_seq_len=5,
        )


def test_peft_to_mlx_conversion_and_forward_equivalence(tmp_path: Path, peft_to_mlx: ModuleType) -> None:
    np = pytest.importorskip("numpy")
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    LoRALinear = pytest.importorskip("mlx_lm.tuner.lora").LoRALinear
    load_adapters = pytest.importorskip("mlx_lm.tuner.utils").load_adapters
    rng = np.random.default_rng(123)
    in_dim = 16
    out_dim = 12
    rank = 4
    alpha = 8.0
    expected_scale = alpha / rank

    a_peft_np = rng.normal(scale=0.1, size=(rank, in_dim)).astype(np.float32)
    b_peft_np = rng.normal(scale=0.1, size=(out_dim, rank)).astype(np.float32)
    base_weight_np = rng.normal(scale=0.1, size=(out_dim, in_dim)).astype(np.float32)
    x_np = rng.normal(size=(2, 3, in_dim)).astype(np.float32)

    peft_dir = tmp_path / "peft"
    mlx_dir = tmp_path / "mlx"
    peft_dir.mkdir()

    peft_config = {
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj"],
        "peft_type": "LORA",
    }
    (peft_dir / "adapter_config.json").write_text(json.dumps(peft_config), encoding="utf-8")
    mx.save_safetensors(
        str(peft_dir / "adapter_model.safetensors"),
        {
            "base_model.model.language_model.model.layers.0.self_attn.q_proj.lora_A.weight": mx.array(a_peft_np),
            "base_model.model.language_model.model.layers.0.self_attn.q_proj.lora_B.weight": mx.array(b_peft_np),
        },
    )

    mlx_config = peft_to_mlx.convert_peft_dir_to_mlx(peft_dir, mlx_dir, num_layers=1)
    assert mlx_config == {
        "fine_tune_type": "lora",
        "num_layers": 1,
        "lora_parameters": {
            "rank": rank,
            "dropout": 0.05,
            "scale": expected_scale,
            "keys": ["self_attn.q_proj"],
        },
    }

    converted = mx.load(str(mlx_dir / "adapters.safetensors"))
    a_mlx_key = "language_model.model.layers.0.self_attn.q_proj.lora_a"
    b_mlx_key = "language_model.model.layers.0.self_attn.q_proj.lora_b"
    assert set(converted.keys()) == {a_mlx_key, b_mlx_key}
    assert tuple(converted[a_mlx_key].shape) == (in_dim, rank)
    assert tuple(converted[b_mlx_key].shape) == (rank, out_dim)

    base_linear = nn.Linear(in_dim, out_dim, bias=False)
    base_linear.weight = mx.array(base_weight_np)
    lora_linear = LoRALinear.from_base(base_linear, r=rank, dropout=0.0, scale=expected_scale)
    lora_linear.lora_a = converted[a_mlx_key]
    lora_linear.lora_b = converted[b_mlx_key]

    mlx_out = np.asarray(lora_linear(mx.array(x_np)))
    peft_out = (x_np @ base_weight_np.T) + ((x_np @ a_peft_np.T) @ b_peft_np.T) * expected_scale
    assert np.max(np.abs(mlx_out - peft_out)) < 1e-5

    # Verify mlx_lm.tuner.utils.load_adapters accepts the exact saved layout.
    class _FakeAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(in_dim, out_dim, bias=False)

    class _FakeBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _FakeAttn()

    class _FakeInner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = [_FakeBlock()]

    class _FakeLangModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _FakeInner()

    class _FakeGemma3(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = _FakeLangModel()

        @property
        def layers(self) -> list[_FakeBlock]:
            return self.language_model.model.layers

    fake_model = _FakeGemma3()
    load_adapters(fake_model, str(mlx_dir))
    assert isinstance(fake_model.language_model.model.layers[0].self_attn.q_proj, LoRALinear)


def test_peft_to_mlx_rejects_vision_tower_keys(peft_to_mlx: ModuleType) -> None:
    with pytest.raises(ValueError, match="Unsupported or non-text"):
        peft_to_mlx.convert_peft_key_to_mlx(
            "base_model.model.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.lora_A.weight"
        )


def test_sft_dry_run_cli(tmp_path: Path) -> None:
    pytest.importorskip("transformers")
    config = _one_row_dataset_config(tmp_path)
    config = replace(config, training=replace(config.training, epochs=3, learning_rate=1e-5))
    config_path = _write_run_config(tmp_path, config)

    proc = subprocess.run(
        [sys.executable, "-m", "train.sft", "--config", str(config_path), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
        # paths in the config never depend on the working directory
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)},
    )
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "dry-run"
    assert payload["masking_checks_passed"] is True
    assert payload["training_arguments_checked"] is True
    assert payload["train_token_stats"]["count"] == 1
    assert payload["val_token_stats"]["count"] == 1
    # the TOML file is the only source of the run's values, and the summary identifies exactly that run
    assert payload["config"] == train_config.config_to_dict(config)
    assert payload["config_hash"] == train_config.compute_config_hash(config)
    assert payload["run_id"].startswith("smoke-dry-")
    # a direct run keeps its own files apart from the adapter it publishes, and names no Modal resource
    output_dir = tmp_path / "adapters" / "smoke-dry"
    assert payload["local_run_dir"] == str(output_dir / "runs" / payload["run_id"])
    assert payload["local_adapter_dir"] == str(output_dir / "peft")
    assert not {"app_name", "volume_name", "gpu", "adapter_output_path"} & payload.keys()
    # a dry run writes nothing
    assert not output_dir.exists()


def test_dry_run_passes_on_a_machine_whose_pytorch_finds_no_gpu(tmp_path: Path) -> None:
    pytest.importorskip("transformers")
    pytest.importorskip("torch")
    # with PyTorch installed, TrainingArguments sets up its device through accelerate
    pytest.importorskip("accelerate")
    config_path = _write_run_config(tmp_path, _one_row_dataset_config(tmp_path))

    proc = subprocess.run(
        [sys.executable, "-c", CPU_ONLY_DRY_RUN_SCRIPT, str(config_path), str(tmp_path / "scratch")],
        capture_output=True,
        text=True,
        # the assertion below reports what the script wrote when it fails
        check=False,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)},
    )

    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "dry-run"
    assert payload["training_arguments_checked"] is True
    assert not (tmp_path / "adapters").exists()


@pytest.mark.parametrize("module", ["train.sft", "train.infer"])
def test_direct_gpu_modules_import_without_modal(module: str) -> None:
    # a None module entry makes `import modal` raise
    code = "\n".join(["import sys", "sys.modules['modal'] = None", f"import {module}"])
    subprocess.run([sys.executable, "-c", code], check=True, cwd=PROJECT_ROOT)


def test_live_sft_cli_stops_without_a_cuda_gpu_before_it_reads_or_writes_anything(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], gpu_problem: str
) -> None:
    config_path = _write_run_config(tmp_path, _one_row_dataset_config(tmp_path))
    before = _tree(tmp_path)

    assert sft.cli_main(["--config", str(config_path)]) == 1

    captured = capsys.readouterr()
    assert captured.err.startswith(f"ERROR: {gpu_problem}")
    assert captured.out == ""
    assert _tree(tmp_path) == before


def test_training_without_a_cpu_model_requires_a_cuda_gpu(tmp_path: Path, gpu_problem: str) -> None:
    config = _one_row_dataset_config(tmp_path)
    train_rows = sft_utils.load_jsonl(Path(config.data.train_path))
    val_rows = sft_utils.load_jsonl(Path(config.data.val_path))
    inputs = sft.RunInputs(
        config=config,
        identity=train_config.identify_run(config, train_rows, val_rows),
        train_rows=train_rows,
        val_rows=val_rows,
    )
    run_dir = tmp_path / "run"

    with pytest.raises(sft_utils.GpuUnavailableError, match=gpu_problem):
        sft.run_training(inputs, checkpoints_dir=run_dir / "checkpoints", adapter_dir=run_dir / "adapter")

    assert not run_dir.exists()


@pytest.mark.parametrize(
    ("limits", "rejected"),
    [
        ({"min_words": 191}, "train[tr-1]: word_count 190 outside [191, 275]"),
        ({"max_words": 209}, "val[va-1]: word_count 210 outside [180, 209]"),
        ({"max_date": "2021-10-31"}, "val[va-1]: date 2021-11-01 exceeds cutoff 2021-10-31"),
        ({"min_words": 190, "max_words": 210, "max_date": "2021-11-01"}, None),
    ],
)
def test_prepare_run_checks_the_dataset_against_the_limits_of_its_config(
    tmp_path: Path, limits: dict[str, Any], rejected: str | None
) -> None:
    config = _one_row_dataset_config(tmp_path)
    config_path = _write_run_config(tmp_path, replace(config, data=replace(config.data, **limits)))
    if rejected is None:
        # an accepted dataset goes on to the TrainingArguments check; a rejected one never reaches it
        pytest.importorskip("transformers")
        assert sft.prepare_run(config_path).summary["config"]["data"] == {**asdict(config.data), **limits}
        return
    with pytest.raises(ValueError, match="Dataset validation failed") as excinfo:
        sft.prepare_run(config_path)
    assert rejected in str(excinfo.value)


def test_modal_train_dry_run_cli(tmp_path: Path, train_app: ModuleType) -> None:
    pytest.importorskip("transformers")
    config = _one_row_dataset_config(tmp_path)
    config = replace(config, training=replace(config.training, epochs=3, learning_rate=1e-5))
    config_path = _write_run_config(tmp_path, config)

    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "train" / "modal_app.py"),
            "--config",
            str(config_path),
            "--gpu",
            "A100-80GB",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
        # paths in the config never depend on the working directory
        cwd=tmp_path,
    )
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "dry-run"
    assert payload["app_name"] == "gemma3-12b-pt-sft"
    assert payload["volume_name"] == "gemma3-12b-sft-vol"
    assert payload["masking_checks_passed"] is True
    assert payload["training_arguments_checked"] is True
    assert payload["train_token_stats"]["count"] == 1
    assert payload["val_token_stats"]["count"] == 1
    # the TOML file is the only source of the run's values, and the summary identifies exactly that run
    assert payload["config"] == train_config.config_to_dict(config)
    assert payload["run_name"] == "smoke-dry"
    assert payload["seed"] == config.run.seed
    assert payload["config_hash"] == train_config.compute_config_hash(config)
    assert payload["data_hash"] == train_config.compute_data_hash(
        sft_utils.load_jsonl(Path(config.data.train_path)), sft_utils.load_jsonl(Path(config.data.val_path))
    )
    assert payload["run_id"].startswith("smoke-dry-")
    # the adapter is saved where only this run id writes
    assert payload["adapter_output_path"] == f"/vol/runs/smoke-dry/{payload['run_id']}/adapter"
    assert payload["local_adapter_dir"] == str(tmp_path / "adapters" / "smoke-dry" / "peft")


@pytest.mark.parametrize(
    ("section", "bad_line", "named"),
    [
        ("training", 'optimizer = "adamw"', "unknown key(s): training.optimizer"),
        ("training", "lr = 2e-4", "unknown key(s): training.lr"),
        ("lora", None, "missing required key(s): lora.r"),
        ("data", "min_words = 300", "data.min_words: must be <= data.max_words, got 300 > 275"),
        ("data", "max_date = 2021-02-30", "is not valid TOML"),
        ("data", 'max_date = "2021-02-30"', "data.max_date: must be a real calendar date, got '2021-02-30'"),
        ("data", "max_date = 2021-12-31T00:00:00", "data.max_date: must be a YYYY-MM-DD date, got datetime"),
        ("data", "max_date = true", "data.max_date: must be a YYYY-MM-DD date, got bool True"),
        ("data", "max_words", "missing required key(s): data.max_words"),
        ("data", "max_date", "missing required key(s): data.max_date"),
    ],
)
def test_dry_run_cli_rejects_config_with_unknown_or_missing_key(
    tmp_path: Path,
    training_cli_main: Callable[[list[str]], int],
    capsys: pytest.CaptureFixture[str],
    section: str,
    bad_line: str | None,
    named: str,
) -> None:
    config_lines = train_config.dumps_toml(_one_row_dataset_config(tmp_path)).splitlines()
    if bad_line is None:
        config_lines.remove("r = 16")
    else:
        # a line that sets a key replaces the valid one, a bare key name removes it, and any other line is added
        bad_key = bad_line.split(" = ")[0]
        config_lines = [line for line in config_lines if line.split(" = ")[0] != bad_key]
        if bad_line != bad_key:
            config_lines.insert(config_lines.index(f"[{section}]") + 1, bad_line)
    config_path = tmp_path / "bad.toml"
    config_path.write_text("\n".join(config_lines) + "\n", encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        training_cli_main(["--config", str(config_path), "--dry-run"])

    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert named in captured.err
    assert captured.out == ""


def test_load_mlx_engine_passes_adapter_path_only_when_given(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    class _FakeMx:
        @staticmethod
        def set_cache_limit(_limit: int) -> None:
            return None

    class _FakeMlxLm:
        stream_generate = object()

        @staticmethod
        def load(*args: Any, **kwargs: Any) -> tuple[str, str]:
            calls.append((args, kwargs))
            return ("model", "tokenizer")

    class _FakeSampleUtils:
        @staticmethod
        def make_sampler(*_args: Any, **_kwargs: Any) -> None:
            return None

    # the parent package too, so the import resolves where mlx is not installed
    monkeypatch.setitem(sys.modules, "mlx", ModuleType("mlx"))
    monkeypatch.setitem(sys.modules, "mlx.core", _FakeMx())
    monkeypatch.setitem(sys.modules, "mlx_lm", _FakeMlxLm())
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", _FakeSampleUtils())

    generate.load_mlx_engine("mlx-community/gemma-3-12b-pt-4bit-text")
    generate.load_mlx_engine("mlx-community/gemma-3-12b-pt-4bit-text", adapter_path="/tmp/adapter")

    assert calls == [
        (("mlx-community/gemma-3-12b-pt-4bit-text",), {}),
        (("mlx-community/gemma-3-12b-pt-4bit-text",), {"adapter_path": "/tmp/adapter"}),
    ]


def test_gemma3_regex_and_peft_to_mlx_support_both_transformers_layouts(peft_to_mlx: ModuleType) -> None:
    target_modules = train_config.load_train_config(DEFAULT_CONFIG_PATH).lora.target_modules
    pattern = re.compile(sft.gemma3_text_lora_regex(target_modules))
    assert pattern.match("language_model.model.layers.0.self_attn.q_proj") is not None
    assert pattern.match("model.language_model.layers.47.mlp.down_proj") is not None
    assert pattern.match("model.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj") is None
    assert pattern.match("model.multi_modal_projector.mm_input_projection_weight") is None
    for module, parent in train_config.TEXT_PROJECTION_PARENTS.items():
        assert pattern.match(f"model.language_model.layers.3.{parent}.{module}") is not None

    # only the projections the config names are adapted
    attention_only = re.compile(sft.gemma3_text_lora_regex(("q_proj", "v_proj")))
    assert attention_only.match("model.language_model.layers.3.self_attn.v_proj") is not None
    assert attention_only.match("model.language_model.layers.3.self_attn.k_proj") is None
    assert attention_only.match("model.language_model.layers.3.mlp.down_proj") is None
    assert attention_only.match("model.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj") is None

    mlx_key, ab, layer_idx = peft_to_mlx.convert_peft_key_to_mlx(
        "base_model.model.model.language_model.layers.3.mlp.gate_proj.lora_A.weight"
    )
    assert mlx_key == "language_model.model.layers.3.mlp.gate_proj.lora_a"
    assert ab == "A"
    assert layer_idx == 3


class _UnmountedVolume:
    """Local-client stand-in: read_file works, reload is container-only, a read can fail mid-stream."""

    def __init__(self, files: dict[str, list[bytes]], interrupted: str | None = None) -> None:
        self.files = files
        self.interrupted = interrupted

    def reload(self) -> None:
        raise AssertionError("Volume.reload() only works inside a container that mounts the volume")

    def read_file(self, remote_path: str) -> Any:
        chunks = self.files[remote_path]
        yield chunks[0]
        if Path(remote_path).name == self.interrupted:
            raise OSError("download interrupted")
        yield from chunks[1:]


class _CommittingVolume:
    """Container-side stand-in: commit() publishes the mounted files, and read_file serves the last commit."""

    def __init__(self, mount_path: Path) -> None:
        self.mount_path = mount_path
        self.commits: list[dict[str, bytes]] = []

    def commit(self) -> None:
        self.commits.append(
            {
                path.relative_to(self.mount_path).as_posix(): path.read_bytes()
                for path in self.mount_path.rglob("*")
                if path.is_file()
            }
        )

    def read_file(self, remote_path: str) -> Any:
        yield self.commits[-1][remote_path]


def _remote_adapter(remote_dir: str) -> dict[str, list[bytes]]:
    return {f"{remote_dir}/{name}": [b"new-", name.encode()] for name in sft.ADAPTER_ARTIFACT_FILES}


@pytest.fixture(params=["direct run", "modal download"])
def publish_new_adapter(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Callable[[Path], list[str]]:
    """Each way a new adapter reaches a local directory; every published file holds b"new-" and its name."""
    if request.param == "direct run":
        # what a finished direct run saved in its own directory, outside the directory under test
        run_adapter_dir = tmp_path_factory.mktemp("run") / "adapter"
        run_adapter_dir.mkdir()
        for name in sft.ADAPTER_ARTIFACT_FILES:
            (run_adapter_dir / name).write_bytes(b"new-" + name.encode())
        return lambda dest: sft.publish_run_adapter(run_adapter_dir, dest)
    train_app = request.getfixturevalue("train_app")
    volume = _UnmountedVolume(_remote_adapter(RUN_1_ADAPTER_DIR))
    return lambda dest: train_app.download_adapter_from_volume(volume, RUN_1_ADAPTER_DIR, dest)


def _existing_local_adapter(dest: Path) -> None:
    """An earlier adapter, with a converted MLX adapter, a note and a symlink beside the adapter files."""
    converted = dest / "mlx" / "adapters.safetensors"
    converted.parent.mkdir(parents=True)
    converted.write_bytes(b"converted")
    (dest / "notes.txt").write_bytes(b"kept")
    (dest / "current-mlx").symlink_to("mlx")
    for name in sft.ADAPTER_ARTIFACT_FILES:
        (dest / name).write_bytes(b"old")


def _tree(directory: Path) -> dict[str, bytes | str]:
    """Every file's bytes and every symlink's target under a directory, by relative path."""
    entries: dict[str, bytes | str] = {}
    for root, dirnames, filenames in os.walk(directory):
        for name in (*dirnames, *filenames):
            path = Path(root) / name
            relative = path.relative_to(directory).as_posix()
            if path.is_symlink():
                entries[relative] = f"symlink to {os.readlink(path)}"
            elif path.is_file():
                entries[relative] = path.read_bytes()
    return entries


def test_download_adapter_from_volume_writes_all_artifacts_without_reload(
    tmp_path: Path, train_app: ModuleType
) -> None:
    files = {
        f"{RUN_1_ADAPTER_DIR}/adapter_model.safetensors": [b"abc", b"def"],
        f"{RUN_1_ADAPTER_DIR}/adapter_config.json": [b'{"r": 16}'],
        f"{RUN_1_ADAPTER_DIR}/metrics.json": [b'{"loss": 1.0}'],
        f"{RUN_1_ADAPTER_DIR}/resolved_config.toml": [b"[run]\n", b'name = "run-1"\n'],
        f"{RUN_1_ADAPTER_DIR}/metrics.jsonl": [b'{"event": "train"}\n', b'{"event": "eval"}\n'],
    }
    dest = tmp_path / "downloaded"
    paths = train_app.download_adapter_from_volume(_UnmountedVolume(files), RUN_1_ADAPTER_DIR, dest)
    assert paths == [str(dest / name) for name in sft.ADAPTER_ARTIFACT_FILES]
    assert (dest / "adapter_model.safetensors").read_bytes() == b"abcdef"
    assert (dest / "adapter_config.json").read_bytes() == b'{"r": 16}'
    assert (dest / "metrics.json").read_bytes() == b'{"loss": 1.0}'
    assert (dest / "resolved_config.toml").read_bytes() == b'[run]\nname = "run-1"\n'
    assert (dest / "metrics.jsonl").read_bytes() == b'{"event": "train"}\n{"event": "eval"}\n'
    assert sorted(path.name for path in dest.iterdir()) == sorted(sft.ADAPTER_ARTIFACT_FILES)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["downloaded"]


@pytest.mark.parametrize(
    "interrupted",
    ["adapter_model.safetensors", "adapter_config.json", "metrics.json", "resolved_config.toml", "metrics.jsonl"],
)
def test_interrupted_adapter_download_keeps_previous_adapter_intact(
    tmp_path: Path, train_app: ModuleType, interrupted: str
) -> None:
    dest = tmp_path / "peft"
    dest.mkdir()
    for name in sft.ADAPTER_ARTIFACT_FILES:
        (dest / name).write_bytes(b"old")

    volume = _UnmountedVolume(_remote_adapter(RUN_1_ADAPTER_DIR), interrupted=interrupted)
    with pytest.raises(OSError, match="interrupted"):
        train_app.download_adapter_from_volume(volume, RUN_1_ADAPTER_DIR, dest)

    assert {name: (dest / name).read_bytes() for name in sft.ADAPTER_ARTIFACT_FILES} == dict.fromkeys(
        sft.ADAPTER_ARTIFACT_FILES, b"old"
    )
    assert sorted(path.name for path in tmp_path.iterdir()) == ["peft"]


@pytest.mark.parametrize(
    "remote_dir",
    [
        "",
        "/vol/runs/run-1/run-1-a/adapter",
        "../run-1",
        "runs/../adapters/run-1",
        "runs/run-1/./adapter",
        "runs//run-1",
        "runs/run-1/",
        "runs\\run-1",
        "runs/.hidden/adapter",
        "runs/run-1\n",
    ],
)
def test_download_rejects_a_remote_dir_that_is_not_a_plain_relative_path(
    tmp_path: Path, train_app: ModuleType, remote_dir: str
) -> None:
    # nothing is on the volume: a read would raise KeyError, not the expected ValueError
    with pytest.raises(ValueError, match="remote adapter dir"):
        train_app.download_adapter_from_volume(_UnmountedVolume({}), remote_dir, tmp_path / "peft")
    assert list(tmp_path.iterdir()) == []


def test_first_adapter_publication_writes_the_adapter_files_and_nothing_else(
    tmp_path: Path, publish_new_adapter: Callable[[Path], list[str]]
) -> None:
    dest = tmp_path / "adapters" / "run-1" / "peft"

    paths = publish_new_adapter(dest)

    assert paths == [str(dest / name) for name in sft.ADAPTER_ARTIFACT_FILES]
    assert _tree(tmp_path) == {
        f"adapters/run-1/peft/{name}": b"new-" + name.encode() for name in sft.ADAPTER_ARTIFACT_FILES
    }


def test_failed_first_adapter_publication_leaves_nothing_behind(
    tmp_path: Path, publish_new_adapter: Callable[[Path], list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(_src: Any, _dst: Any) -> None:
        raise OSError("publish interrupted")

    # the new adapter is staged in full, then the one move that publishes the new directory fails
    with monkeypatch.context() as patched:
        patched.setattr(os, "rename", interrupted)
        with pytest.raises(OSError, match="publish interrupted"):
            publish_new_adapter(tmp_path / "peft")

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("failing_step", ["copy a directory", "copy a file", "exchange the directories"])
def test_failed_adapter_replacement_leaves_the_previous_directory_untouched(
    tmp_path: Path,
    publish_new_adapter: Callable[[Path], list[str]],
    monkeypatch: pytest.MonkeyPatch,
    failing_step: str,
) -> None:
    dest = tmp_path / "peft"
    _existing_local_adapter(dest)
    before = _tree(dest)

    def interrupted(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("publish interrupted")

    # the new adapter is staged in full, then one step of the replacement fails
    with monkeypatch.context() as patched:
        if failing_step == "copy a directory":
            patched.setattr(shutil, "copytree", interrupted)
        elif failing_step == "copy a file":
            patched.setattr(shutil, "copy2", interrupted)
        else:
            patched.setattr(sft, "_exchange_directories", interrupted)
        with pytest.raises(OSError, match="publish interrupted"):
            publish_new_adapter(dest)

    # the old adapter, mlx/ and everything else are exactly as they were
    assert _tree(dest) == before
    assert sorted(path.name for path in tmp_path.iterdir()) == ["peft"]


def test_adapter_republication_replaces_the_set_and_keeps_other_files(
    tmp_path: Path, publish_new_adapter: Callable[[Path], list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "peft"
    _existing_local_adapter(dest)
    other_entries = {
        relative: content
        for relative, content in _tree(dest).items()
        if relative not in sft.ADAPTER_ARTIFACT_FILES
    }
    real_moves = {"rename": os.rename, "replace": os.replace}
    complete_after_move: list[bool] = []

    def watched(move_name: str) -> Any:
        def move(src: Any, dst: Any) -> None:
            real_moves[move_name](src, dst)
            complete_after_move.append(
                all((dest / name).is_file() for name in (*sft.ADAPTER_ARTIFACT_FILES, "mlx/adapters.safetensors"))
            )

        return move

    with monkeypatch.context() as patched:
        for move_name in real_moves:
            patched.setattr(os, move_name, watched(move_name))
        publish_new_adapter(dest)

    assert _tree(dest) == {
        **other_entries,
        **{name: b"new-" + name.encode() for name in sft.ADAPTER_ARTIFACT_FILES},
    }
    assert other_entries["mlx/adapters.safetensors"] == b"converted"
    # no move ever leaves the directory missing or without its adapter and mlx/ files
    assert False not in complete_after_move
    assert sorted(path.name for path in tmp_path.iterdir()) == ["peft"]


@contextmanager
def _umask(mask: int) -> Iterator[None]:
    previous_mask = os.umask(mask)
    try:
        yield
    finally:
        os.umask(previous_mask)


def _access_of_others(directory: Path, root: Path) -> int:
    """The group and other permission bits granted by every directory from `directory` up to, not including, root."""
    access = stat.S_IRWXG | stat.S_IRWXO
    for ancestor in (directory, *directory.parents):
        if ancestor == root:
            break
        access &= ancestor.stat().st_mode
    return access


@pytest.mark.parametrize(
    ("mode", "symlinked"),
    [(0o700, False), (0o750, False), (0o700, True)],
)
def test_adapter_republication_gives_others_no_more_access_than_the_directory_had(
    tmp_path: Path,
    publish_new_adapter: Callable[[Path], list[str]],
    monkeypatch: pytest.MonkeyPatch,
    mode: int,
    symlinked: bool,
) -> None:
    dest = tmp_path / "peft"
    target = tmp_path / "private-target" if symlinked else dest
    target.mkdir()
    if symlinked:
        dest.symlink_to(target, target_is_directory=True)
    _existing_local_adapter(dest)
    target.chmod(mode)
    publish = sft._exchange_directories
    staged_access: list[int] = []

    def watched_exchange(staged: Path, published: Path) -> None:
        # the staged directory holds a copy of notes.txt by now
        staged_access.append(_access_of_others(staged, tmp_path.resolve()))
        publish(staged, published)

    monkeypatch.setattr(sft, "_exchange_directories", watched_exchange)
    with _umask(0o022):
        publish_new_adapter(dest)

    assert stat.S_IMODE(target.stat().st_mode) == mode
    assert dest.is_symlink() == symlinked
    [access_before_exchange] = staged_access
    assert access_before_exchange & ~mode == 0
    assert (dest / "notes.txt").read_bytes() == b"kept"
    assert (dest / "adapter_model.safetensors").read_bytes() == b"new-adapter_model.safetensors"


@pytest.mark.parametrize(("mask", "mode"), [(0o022, 0o755), (0o077, 0o700)])
def test_first_adapter_publication_gives_the_directory_the_mode_of_the_process_umask(
    tmp_path: Path, publish_new_adapter: Callable[[Path], list[str]], mask: int, mode: int
) -> None:
    dest = tmp_path / "peft"

    with _umask(mask):
        publish_new_adapter(dest)

    assert stat.S_IMODE(dest.stat().st_mode) == mode


def test_exchange_directories_swaps_both_paths_and_fails_without_moving_either(tmp_path: Path) -> None:
    staged, published = tmp_path / "staged", tmp_path / "published"
    (staged / "mlx").mkdir(parents=True)
    (staged / "mlx" / "adapters.safetensors").write_bytes(b"new")
    published.mkdir()
    (published / "adapter_config.json").write_bytes(b"old")

    sft._exchange_directories(staged, published)

    assert _tree(published) == {"mlx/adapters.safetensors": b"new"}
    assert _tree(staged) == {"adapter_config.json": b"old"}

    with pytest.raises(FileNotFoundError):
        sft._exchange_directories(tmp_path / "absent", published)
    assert _tree(published) == {"mlx/adapters.safetensors": b"new"}
    assert sorted(path.name for path in tmp_path.iterdir()) == ["published", "staged"]


def _local_peft_adapter(dest: Path) -> None:
    """An earlier adapter whose weights and config the MLX converter accepts."""
    mx = pytest.importorskip("mlx.core")
    dest.mkdir()
    for name in sft.ADAPTER_ARTIFACT_FILES:
        (dest / name).write_bytes(b"old")
    key = "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_"
    mx.save_safetensors(
        str(dest / "adapter_model.safetensors"),
        {key + "A.weight": mx.ones((2, 4)), key + "B.weight": mx.ones((4, 2))},
    )
    (dest / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4}), encoding="utf-8")


@pytest.mark.parametrize("already_converted", [False, True])
def test_conversion_finished_during_a_republication_stays_beside_the_new_adapter(
    tmp_path: Path,
    publish_new_adapter: Callable[[Path], list[str]],
    peft_to_mlx: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    already_converted: bool,
) -> None:
    dest = tmp_path / "peft"
    _local_peft_adapter(dest)
    if already_converted:
        (dest / "mlx").mkdir()
        (dest / "mlx" / "adapters.safetensors").write_bytes(b"old")
    publish = sft._exchange_directories
    conversions: list[dict[str, bytes | str]] = []

    def convert_then_publish(staged: Path, published: Path) -> None:
        # what lived beside the adapter is already copied; the conversion finishes before the exchange
        peft_to_mlx.convert_peft_dir_to_mlx(dest, dest / "mlx")
        conversions.append(_tree(dest / "mlx"))
        publish(staged, published)

    monkeypatch.setattr(sft, "_exchange_directories", convert_then_publish)
    publish_new_adapter(dest)

    [conversion] = conversions
    assert sorted(conversion) == ["adapter_config.json", "adapters.safetensors"]
    assert conversion["adapters.safetensors"] != b"old"
    assert _tree(dest) == {
        **{f"mlx/{name}": content for name, content in conversion.items()},
        **{name: b"new-" + name.encode() for name in sft.ADAPTER_ARTIFACT_FILES},
    }
    assert sorted(path.name for path in tmp_path.iterdir()) == ["peft"]


def test_republication_waits_for_a_conversion_that_is_writing_inside_the_adapter_directory(
    tmp_path: Path,
    publish_new_adapter: Callable[[Path], list[str]],
    peft_to_mlx: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dest = tmp_path / "peft"
    _local_peft_adapter(dest)
    save_weights = peft_to_mlx.mx.save_safetensors
    finished_mid_conversion: list[bool] = []

    with ThreadPoolExecutor(max_workers=1) as executor:
        publications = []

        def save_while_a_new_adapter_arrives(path: str, weights: Any) -> None:
            # the conversion has read the adapter and written none of its two files yet
            publication = executor.submit(publish_new_adapter, dest)
            publications.append(publication)
            finished, _ = wait([publication], timeout=0.2)
            finished_mid_conversion.append(bool(finished))
            save_weights(path, weights)

        monkeypatch.setattr(peft_to_mlx.mx, "save_safetensors", save_while_a_new_adapter_arrives)
        peft_to_mlx.convert_peft_dir_to_mlx(dest, dest / "mlx")
        [publication] = publications
        publication.result()

    assert finished_mid_conversion == [False]
    assert sorted(_tree(dest / "mlx")) == ["adapter_config.json", "adapters.safetensors"]
    assert {name: (dest / name).read_bytes() for name in sft.ADAPTER_ARTIFACT_FILES} == {
        name: b"new-" + name.encode() for name in sft.ADAPTER_ARTIFACT_FILES
    }
    assert sorted(path.name for path in tmp_path.iterdir()) == ["peft"]


def test_entry_that_cannot_be_moved_beside_the_new_adapter_is_not_deleted(
    tmp_path: Path, publish_new_adapter: Callable[[Path], list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "peft"
    _existing_local_adapter(dest)
    publish = sft._exchange_directories

    def write_then_publish(staged: Path, published: Path) -> None:
        # a second conversion appears after the copy of what lives beside the adapter
        (dest / "mlx-8bit").mkdir()
        (dest / "mlx-8bit" / "adapters.safetensors").write_bytes(b"written during the publication")
        publish(staged, published)

    def interrupted(_src: Any, _dst: Any) -> None:
        raise OSError("move interrupted")

    with monkeypatch.context() as patched:
        patched.setattr(sft, "_exchange_directories", write_then_publish)
        patched.setattr(os, "rename", interrupted)
        with pytest.raises(OSError, match="move interrupted"):
            publish_new_adapter(dest)

    [holder] = [path for path in tmp_path.iterdir() if path != dest]
    previous = holder / "peft"
    assert (previous / "mlx-8bit" / "adapters.safetensors").read_bytes() == b"written during the publication"
    assert (dest / "mlx" / "adapters.safetensors").read_bytes() == b"converted"


def test_execution_directory_is_never_reused(tmp_path: Path, train_app: ModuleType) -> None:
    run_dir = train_app.create_execution_dir(tmp_path, "run-1", RUN_1_ID)
    assert run_dir == tmp_path / "runs" / "run-1" / RUN_1_ID
    (run_dir / "checkpoints").mkdir()

    with pytest.raises(FileExistsError, match="names an earlier execution"):
        train_app.create_execution_dir(tmp_path, "run-1", RUN_1_ID)

    assert (run_dir / "checkpoints").is_dir()
    assert train_app.create_execution_dir(tmp_path, "run-1", RUN_1_RERUN_ID) == run_dir.with_name(RUN_1_RERUN_ID)


@pytest.mark.parametrize(
    "run_id",
    [
        "",
        ".",
        "..",
        "../other-run",
        "run-1/other",
        "run-1\\other",
        ".hidden",
        "run-1\n",
        f"../run-1/{RUN_1_ID}",
        f"{RUN_1_ID}/adapter",
        f"{RUN_1_ID}\n",
        # one plain name, but not one that sorts among this run name's executions by launch time
        "exec-1",
        # the first executions had such a run id; inference reads theirs, and no run writes under one
        RUN_1_FIRST_FORMAT_ID,
        "run-2-20260304T050607123456Z-abcdef01-0a1b2c3d",
    ],
)
def test_execution_directory_rejects_a_run_id_that_is_not_one_minted_for_its_run_name(
    tmp_path: Path, train_app: ModuleType, run_id: str
) -> None:
    with pytest.raises(ValueError, match="run id"):
        train_app.create_execution_dir(tmp_path, "run-1", run_id)
    assert list(tmp_path.iterdir()) == []


def _save_finished_adapter(
    adapter_dir: Path,
    remote_adapter_dir: str,
    config: train_config.TrainConfig,
    identity: train_config.RunIdentity,
) -> dict[str, Any]:
    """The five files a finished training run saves in its adapter directory; returns the summary it returns."""
    adapter_dir.mkdir()
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter_dir / "adapter_config.json").write_text('{"r": 16, "lora_alpha": 32}', encoding="utf-8")
    (adapter_dir / "resolved_config.toml").write_text(
        train_config.render_resolved_config(config, identity), encoding="utf-8"
    )
    rows = run_metrics.MetricsJsonlWriter(adapter_dir / "metrics.jsonl")
    step_1 = run_metrics.LogPoint(step=1, epoch=0.5, timestamp_utc="2026-03-04T05:06:07.000+00:00")
    step_2 = run_metrics.LogPoint(step=2, epoch=1.0, timestamp_utc="2026-03-04T05:07:08.000+00:00")
    rows.write(run_metrics.build_metric_row(identity, step_1, run_metrics.TRAIN_EVENT, train_loss=1.5))
    rows.write(
        run_metrics.build_metric_row(identity, step_2, run_metrics.SUMMARY_EVENT, train_loss=1.3, eval_loss=1.4)
    )
    return run_metrics.write_summary(
        adapter_dir / "metrics.json",
        {
            **asdict(identity),
            "adapter_dir": str(adapter_dir),
            "remote_adapter_dir": remote_adapter_dir,
            "config": train_config.config_to_dict(config),
            "train_metrics": {"train_loss": 1.3, "train_runtime": 12.5},
            "eval_metrics": {"eval_loss": 1.4},
        },
    )


def _start_execution(train_app: ModuleType, mount_path: Path, identity: train_config.RunIdentity) -> None:
    """What a run that is still training has on the volume: its own directory, with checkpoints and no adapter."""
    run_dir = train_app.create_execution_dir(mount_path, identity.run_name, identity.run_id)
    (run_dir / "checkpoints").mkdir()


def _save_and_commit(
    train_app: ModuleType,
    volume: _CommittingVolume,
    config: train_config.TrainConfig,
    identity: train_config.RunIdentity,
) -> dict[str, Any]:
    """The end of a started execution: it saves its adapter and commits; returns the summary it returned."""
    mount_path = volume.mount_path
    remote_adapter_dir = train_app.execution_adapter_dir(identity.run_name, identity.run_id)
    summary = _save_finished_adapter(mount_path / remote_adapter_dir, remote_adapter_dir, config, identity)
    train_app.commit_execution(volume, mount_path, identity.run_name, identity.run_id)
    return summary


def _finish_execution(
    train_app: ModuleType,
    volume: _CommittingVolume,
    config: train_config.TrainConfig,
    identity: train_config.RunIdentity,
) -> dict[str, Any]:
    """What a finished training run leaves on the volume, committed; returns the summary it returned."""
    _start_execution(train_app, volume.mount_path, identity)
    return _save_and_commit(train_app, volume, config, identity)


def _file_versions(directory: Path) -> dict[str, tuple[int, int]]:
    """Inode and modification time of every file under a directory: both change when a file is written again."""
    versions: dict[str, tuple[int, int]] = {}
    for path in directory.rglob("*"):
        if path.is_file():
            status = path.stat()
            versions[path.relative_to(directory).as_posix()] = (status.st_ino, status.st_mtime_ns)
    return versions


class _Delivery:
    """One training input as Modal delivers it, and delivers it again unchanged when its result was lost."""

    def __init__(self, run_id: str, run_name: str = "run-1") -> None:
        config = train_config.load_train_config(DEFAULT_CONFIG_PATH)
        # a run id starts with the name of its run
        self.config = replace(config, run=replace(config.run, name=run_name))
        self.train_rows = [_make_row("tr-1", prefix="trainw")]
        self.val_rows = [_make_row("va-1", prefix="valw")]
        self.run_id = run_id

    @property
    def identity(self) -> train_config.RunIdentity:
        return train_config.identify_run(self.config, self.train_rows, self.val_rows, run_id=self.run_id)

    @property
    def inputs(self) -> dict[str, Any]:
        return {
            "train_rows": self.train_rows,
            "val_rows": self.val_rows,
            "config_dict": train_config.config_to_dict(self.config),
            "run_id": self.run_id,
        }


def _mount(train_app: ModuleType, monkeypatch: pytest.MonkeyPatch, volume: Any, mount_path: Path) -> None:
    monkeypatch.setattr(train_app, "VOLUME_MOUNT_PATH", str(mount_path))
    monkeypatch.setattr(train_app, "volume", volume)
    # a run that reaches training points the Hugging Face caches at its container; these restore them after the test
    monkeypatch.setenv("HF_HOME", str(mount_path / "hf_cache"))
    # delenv alone records nothing to restore for a variable that is not set
    monkeypatch.setenv("HF_XET_CACHE", "")
    monkeypatch.delenv("HF_XET_CACHE")


def _save_without_training(
    inputs: sft.RunInputs, *, checkpoints_dir: Path, adapter_dir: Path, extra_summary: dict[str, Any]
) -> dict[str, Any]:
    """Stands in for `sft.run_training`: leaves what a finished run leaves, without a model."""
    checkpoints_dir.mkdir()
    return _save_finished_adapter(adapter_dir, extra_summary["remote_adapter_dir"], inputs.config, inputs.identity)


def _train_again(*_args: Any, **_kwargs: Any) -> None:
    raise AssertionError("a redelivered input must not train again")


def _inference_adapter_dir(modal_infer: ModuleType, mount_path: Path, run_name: str = "run-1") -> str:
    """Volume-relative adapter directory that inference loads for a run name."""
    adapter_dir = modal_infer.resolve_adapter_dir(run_name, str(mount_path))
    return adapter_dir.relative_to(mount_path).as_posix()


def _save_legacy_adapter(mount_path: Path) -> None:
    """An adapter saved before executions had their own directories."""
    legacy_dir = mount_path / "adapters" / "run-1"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "adapter_config.json").write_text('{"r": 16, "lora_alpha": 32}', encoding="utf-8")
    (legacy_dir / "adapter_model.safetensors").write_bytes(b"legacy")


def _save_first_format_execution(
    mount_path: Path,
    *,
    run_id: str = RUN_1_FIRST_FORMAT_ID,
    resolved_config: str = FIRST_FORMAT_RESOLVED_CONFIG,
) -> None:
    """What one of the first executions left on the volume when it finished.

    The files are those of the release that had run ids to the second: the same five, with a
    config that has no post limits. `run_id` and `resolved_config` save the same execution
    under another run id, or as trained with another config.
    """
    remote_adapter_dir = f"runs/run-1/{run_id}/adapter"
    adapter_dir = mount_path / remote_adapter_dir
    (adapter_dir.parent / "checkpoints").mkdir(parents=True)
    adapter_dir.mkdir()
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter_dir / "adapter_config.json").write_text('{"r": 16, "lora_alpha": 32}', encoding="utf-8")
    resolved_config = resolved_config.replace(RUN_1_FIRST_FORMAT_ID, run_id)
    (adapter_dir / "resolved_config.toml").write_text(resolved_config, encoding="utf-8")
    identity = {
        "run_id": run_id,
        "run_name": "run-1",
        "config_hash": FIRST_FORMAT_CONFIG_HASH,
        "data_hash": FIRST_FORMAT_DATA_HASH,
        "seed": 42,
    }
    train_row = {
        **identity,
        "step": 1,
        "epoch": 0.5,
        "event": "train",
        "train_loss": 1.5,
        "eval_loss": None,
        "learning_rate": 0.0002,
        "grad_norm": 0.7,
        "timestamp_utc": "2026-03-04T05:06:37.000+00:00",
    }
    summary_row = {
        **identity,
        "step": 2,
        "epoch": 1.0,
        "event": "summary",
        "train_loss": 1.3,
        "eval_loss": 1.4,
        "learning_rate": None,
        "grad_norm": None,
        "timestamp_utc": "2026-03-04T05:07:08.000+00:00",
    }
    (adapter_dir / "metrics.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in (train_row, summary_row)), encoding="utf-8"
    )
    summary = {
        **identity,
        "adapter_dir": str(adapter_dir),
        "remote_adapter_dir": remote_adapter_dir,
        "target_modules_regex": r".*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
        # the saved config held exactly the keys of the resolved config
        "config": tomllib.loads(resolved_config),
        "train_metrics": {"train_loss": 1.3, "train_runtime": 12.5},
        "eval_metrics": {"eval_loss": 1.4},
    }
    (adapter_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def _damage(path: Path, damaged: Callable[[bytes], bytes | None]) -> None:
    """Leave a saved file as `damaged` makes it, or remove it when that gives None."""
    content = damaged(path.read_bytes())
    if content is None:
        path.unlink()
    else:
        path.write_bytes(content)


def test_training_execution_writes_only_its_own_directory_and_commits_once(
    tmp_path: Path, train_app: ModuleType, modal_infer: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    mount_path = tmp_path / "vol"
    volume = _CommittingVolume(mount_path)
    earlier = _Delivery(RUN_1_EARLIER_ID)
    _finish_execution(train_app, volume, earlier.config, earlier.identity)
    files_before = _tree(mount_path)
    versions_before = _file_versions(mount_path)
    delivery = _Delivery(RUN_1_ID)

    _mount(train_app, monkeypatch, volume, mount_path)
    monkeypatch.setattr(sft, "run_training", _save_without_training)
    summary = train_app._run_training(**delivery.inputs)

    assert len(volume.commits) == 2
    files_after = _tree(mount_path)
    written = files_after.keys() - files_before.keys()
    assert written == {f"{RUN_1_ADAPTER_DIR}/{name}" for name in sft.ADAPTER_ARTIFACT_FILES}
    # nothing the earlier execution saved, and nothing the run name's executions share, was written
    versions_after = _file_versions(mount_path)
    assert {path: versions_after[path] for path in versions_before} == versions_before
    # the one commit holds the whole execution, and the caller gets the summary it saved
    last_commit = volume.commits[-1]
    assert {path: last_commit[path] for path in written} == {path: files_after[path] for path in written}
    assert summary == json.loads(last_commit[f"{RUN_1_ADAPTER_DIR}/metrics.json"])
    assert summary["remote_adapter_dir"] == RUN_1_ADAPTER_DIR
    assert _inference_adapter_dir(modal_infer, mount_path) == RUN_1_ADAPTER_DIR


def test_training_container_downloads_to_the_volume_and_keeps_the_xet_cache_off_it(
    no_hf_cache_named: None, tmp_path: Path, train_app: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    deployed_mount_path = Path(train_app.VOLUME_MOUNT_PATH)
    mount_path = tmp_path / "vol"
    delivery = _Delivery(RUN_1_ID)
    caches_while_training: list[dict[str, str | None]] = []

    def save_and_report_caches(inputs: sft.RunInputs, **directories: Any) -> dict[str, Any]:
        caches_while_training.append({name: os.environ.get(name) for name in ("HF_HOME", "HF_XET_CACHE")})
        return _save_without_training(inputs, **directories)

    _mount(train_app, monkeypatch, _CommittingVolume(mount_path), mount_path)
    # a container starts with no download cache named
    monkeypatch.delenv("HF_HOME")
    monkeypatch.setattr(sft, "run_training", save_and_report_caches)
    train_app._run_training(**delivery.inputs)

    [caches] = caches_while_training
    # downloaded weights stay on the volume for the next container
    assert caches["HF_HOME"] == str(mount_path / "hf_cache")
    # hf-xet holds a log file open in its cache, and a volume with an open file cannot be reloaded
    assert caches["HF_XET_CACHE"] is not None
    xet_cache_dir = Path(caches["HF_XET_CACHE"])
    assert xet_cache_dir.is_absolute()
    assert not xet_cache_dir.is_relative_to(mount_path)
    assert not xet_cache_dir.is_relative_to(deployed_mount_path)


class _WorkerLost(BaseException):
    """Ends a delivery the way a lost worker does: nothing after the step under way runs."""


class _WorkerLosingVolume(_CommittingVolume):
    """A volume whose worker is lost as soon as the next commit has landed, once `lose_worker` is set."""

    lose_worker = False

    def commit(self) -> None:
        super().commit()
        if self.lose_worker:
            self.lose_worker = False
            raise _WorkerLost


@pytest.mark.parametrize(
    ("finished_before", "finished_since", "newest_run_id"),
    [
        pytest.param([], [], RUN_1_ID, id="first run"),
        pytest.param([RUN_1_EARLIER_ID], [], RUN_1_ID, id="rerun"),
        pytest.param([], [RUN_1_EARLIER_ID], RUN_1_ID, id="older execution committed since"),
        pytest.param([RUN_1_RERUN_ID], [], RUN_1_RERUN_ID, id="newer execution committed before"),
        pytest.param([], [RUN_1_RERUN_ID], RUN_1_RERUN_ID, id="newer execution committed since"),
        pytest.param([RUN_1_EARLIER_ID], [RUN_1_RERUN_ID], RUN_1_RERUN_ID, id="rerun, newer execution committed since"),
    ],
)
def test_redelivery_after_a_worker_lost_once_its_commit_landed_returns_the_saved_summary_and_changes_nothing(
    tmp_path: Path,
    train_app: ModuleType,
    modal_infer: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    finished_before: list[str],
    finished_since: list[str],
    newest_run_id: str,
) -> None:
    mount_path = tmp_path / "vol"
    volume = _WorkerLosingVolume(mount_path)
    delivery = _Delivery(RUN_1_ID)

    def finish_other_executions(run_ids: list[str]) -> None:
        for run_id in run_ids:
            other = _Delivery(run_id)
            _finish_execution(train_app, volume, other.config, other.identity)

    finish_other_executions(finished_before)
    commits_before = len(volume.commits)
    _mount(train_app, monkeypatch, volume, mount_path)
    # the worker is lost once the execution's commit has landed and before its result reaches the caller
    monkeypatch.setattr(sft, "run_training", _save_without_training)
    volume.lose_worker = True
    with pytest.raises(_WorkerLost):
        train_app._run_training(**delivery.inputs)
    [only_commit] = volume.commits[commits_before:]
    summary = json.loads(only_commit[f"{RUN_1_ADAPTER_DIR}/metrics.json"])
    finish_other_executions(finished_since)
    saved = _tree(mount_path)
    versions = _file_versions(mount_path)
    commits = len(volume.commits)

    monkeypatch.setattr(sft, "run_training", _train_again)
    redelivered = train_app._run_training(**delivery.inputs)

    assert redelivered == summary
    assert redelivered["remote_adapter_dir"] == RUN_1_ADAPTER_DIR
    assert _tree(mount_path) == saved
    assert _file_versions(mount_path) == versions
    assert len(volume.commits) == commits
    # the newest execution is selected, whichever committed last and whichever was delivered again
    newest_adapter_dir = train_app.execution_adapter_dir("run-1", newest_run_id)
    assert _inference_adapter_dir(modal_infer, mount_path) == newest_adapter_dir


@pytest.mark.parametrize("newer_commits_first", [False, True])
def test_overlapping_executions_of_one_run_name_never_move_inference_back_to_the_older_one(
    tmp_path: Path,
    train_app: ModuleType,
    modal_infer: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    newer_commits_first: bool,
) -> None:
    mount_path = tmp_path / "vol"
    volume = _CommittingVolume(mount_path)
    older = _Delivery(RUN_1_ID)
    newer = _Delivery(RUN_1_RERUN_ID)
    newer_adapter_dir = train_app.execution_adapter_dir("run-1", RUN_1_RERUN_ID)
    # both are training before either has saved an adapter
    _start_execution(train_app, mount_path, older.identity)
    _start_execution(train_app, mount_path, newer.identity)
    with pytest.raises(FileNotFoundError, match="none of the 2 execution"):
        modal_infer.resolve_adapter_dir("run-1", str(mount_path))

    first, second = (newer, older) if newer_commits_first else (older, newer)
    summaries = {first.run_id: _save_and_commit(train_app, volume, first.config, first.identity)}
    # the other execution is still training, so the only complete one is selected
    assert _inference_adapter_dir(modal_infer, mount_path) == summaries[first.run_id]["remote_adapter_dir"]
    versions_after_first_commit = _file_versions(mount_path)
    summaries[second.run_id] = _save_and_commit(train_app, volume, second.config, second.identity)
    assert _inference_adapter_dir(modal_infer, mount_path) == newer_adapter_dir
    # the second commit rewrote nothing of the first execution
    versions = _file_versions(mount_path)
    assert {path: versions[path] for path in versions_after_first_commit} == versions_after_first_commit

    # both inputs are delivered again, the older one last
    saved = _tree(mount_path)
    _mount(train_app, monkeypatch, volume, mount_path)
    monkeypatch.setattr(sft, "run_training", _train_again)
    for delivery in (newer, older):
        assert train_app._run_training(**delivery.inputs) == summaries[delivery.run_id]
        assert _inference_adapter_dir(modal_infer, mount_path) == newer_adapter_dir
    assert _tree(mount_path) == saved
    assert _file_versions(mount_path) == versions
    assert len(volume.commits) == 2
    # every file on the volume is inside one of the two executions' own directories
    execution_dirs = {f"runs/run-1/{RUN_1_ID}", f"runs/run-1/{RUN_1_RERUN_ID}"}
    assert {"/".join(path.split("/")[:3]) for path in saved} == execution_dirs

    # the older launch still downloads its own adapter
    dest = tmp_path / "peft"
    paths = train_app.download_run_adapter(volume, summaries[RUN_1_ID], older.identity, dest)
    assert paths == [str(dest / name) for name in sft.ADAPTER_ARTIFACT_FILES]
    assert _tree(dest) == {name: saved[f"{RUN_1_ADAPTER_DIR}/{name}"] for name in sft.ADAPTER_ARTIFACT_FILES}


def test_inference_prefers_a_complete_execution_to_a_legacy_adapter_directory(
    tmp_path: Path, train_app: ModuleType, modal_infer: ModuleType
) -> None:
    mount_path = tmp_path / "vol"
    volume = _CommittingVolume(mount_path)
    _save_legacy_adapter(mount_path)
    assert _inference_adapter_dir(modal_infer, mount_path) == "adapters/run-1"

    # an execution that has not finished does not hide it
    delivery = _Delivery(RUN_1_ID)
    _start_execution(train_app, mount_path, delivery.identity)
    assert _inference_adapter_dir(modal_infer, mount_path) == "adapters/run-1"

    _save_and_commit(train_app, volume, delivery.config, delivery.identity)
    assert _inference_adapter_dir(modal_infer, mount_path) == RUN_1_ADAPTER_DIR


def test_inference_selects_only_complete_executions_of_its_own_run_name(
    tmp_path: Path, train_app: ModuleType, modal_infer: ModuleType
) -> None:
    mount_path = tmp_path / "vol"
    volume = _CommittingVolume(mount_path)
    delivery = _Delivery(RUN_1_ID)
    _finish_execution(train_app, volume, delivery.config, delivery.identity)
    run_dir = mount_path / "runs" / "run-1" / RUN_1_ID
    # whole copies of the execution under names that sort after its run id
    for copy_name in (
        # not run ids of this run name
        "zz-copy",
        "run-2-20270101T000000000000Z-abcdef01-0a1b2c3d",
        # run ids of this run name, but every file names the execution it was copied from
        "run-1-20270101T000000000000Z-abcdef01-0a1b2c3d",
        "run-1-20270101T000000Z-abcdef01-0a1b2c3d",
    ):
        shutil.copytree(run_dir, run_dir.with_name(copy_name))
    # another run name's execution, launched later
    other = _Delivery("run-2-20270101T000000000000Z-abcdef01-0a1b2c3d", run_name="run-2")
    other_adapter_dir = _finish_execution(train_app, volume, other.config, other.identity)["remote_adapter_dir"]

    assert _inference_adapter_dir(modal_infer, mount_path) == RUN_1_ADAPTER_DIR
    assert _inference_adapter_dir(modal_infer, mount_path, "run-2") == other_adapter_dir


# Function.local() warns that the volume is not mounted; this test stands in for the mount
@pytest.mark.filterwarnings("ignore:The .* function is executing locally:UserWarning")
@pytest.mark.parametrize("gpu_function", ["train_a100_80gb", "train_h100"])
def test_redelivery_to_a_container_mounted_before_the_commit_finds_the_finished_execution(
    tmp_path: Path, train_app: ModuleType, monkeypatch: pytest.MonkeyPatch, gpu_function: str
) -> None:
    mount_path = tmp_path / "vol"
    delivery = _Delivery(RUN_1_ID)
    summary = _finish_execution(train_app, _CommittingVolume(mount_path), delivery.config, delivery.identity)
    committed_path = tmp_path / "committed"
    mount_path.rename(committed_path)
    mount_path.mkdir()

    class _StaleMount:
        """A container that mounted the volume before the first delivery committed."""

        def reload(self) -> None:
            shutil.copytree(committed_path, mount_path, dirs_exist_ok=True)

    _mount(train_app, monkeypatch, _StaleMount(), mount_path)
    assert getattr(train_app, gpu_function).local(**delivery.inputs) == summary
    assert _tree(mount_path) == _tree(committed_path)


def _missing(_saved: bytes) -> None:
    return None


def _empty(_saved: bytes) -> bytes:
    return b""


def _first_half(saved: bytes) -> bytes:
    return saved[: len(saved) // 2]


def _first_line(saved: bytes) -> bytes:
    return saved.splitlines(keepends=True)[0]


def _saved_by_the_older_execution(saved: bytes) -> bytes:
    return saved.replace(RUN_1_RERUN_ID.encode(), RUN_1_ID.encode())


@pytest.mark.parametrize(
    ("filename", "damaged"),
    [
        ("adapter_model.safetensors", _missing),
        ("adapter_config.json", _missing),
        ("metrics.json", _missing),
        ("resolved_config.toml", _missing),
        ("metrics.jsonl", _missing),
        ("adapter_model.safetensors", _empty),
        ("metrics.json", _first_half),
        ("resolved_config.toml", _first_half),
        # every row is this run's, but the summary row that ends a finished run is not there
        ("metrics.jsonl", _first_line),
        # a whole file, but one that names another execution
        ("metrics.json", _saved_by_the_older_execution),
        ("resolved_config.toml", _saved_by_the_older_execution),
        ("metrics.jsonl", _saved_by_the_older_execution),
    ],
)
def test_newer_execution_that_did_not_finish_is_skipped_by_inference_never_committed_and_refused_on_redelivery(
    tmp_path: Path,
    train_app: ModuleType,
    modal_infer: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    damaged: Any,
) -> None:
    mount_path = tmp_path / "vol"
    volume = _CommittingVolume(mount_path)
    finished = _Delivery(RUN_1_ID)
    _finish_execution(train_app, volume, finished.config, finished.identity)
    # the newer execution crashed, or is still saving: one file is not as a finished run leaves it
    newer = _Delivery(RUN_1_RERUN_ID)
    _start_execution(train_app, mount_path, newer.identity)
    newer_adapter_dir = train_app.execution_adapter_dir("run-1", RUN_1_RERUN_ID)
    _save_finished_adapter(mount_path / newer_adapter_dir, newer_adapter_dir, newer.config, newer.identity)
    _damage(mount_path / newer_adapter_dir / filename, damaged)
    saved = _tree(mount_path)

    assert _inference_adapter_dir(modal_infer, mount_path) == RUN_1_ADAPTER_DIR
    # training refuses the same execution: it is not committed as finished, and its input is not answered from it
    with pytest.raises(FileNotFoundError, match="not a complete execution"):
        train_app.commit_execution(volume, mount_path, "run-1", RUN_1_RERUN_ID)
    _mount(train_app, monkeypatch, volume, mount_path)
    monkeypatch.setattr(sft, "run_training", _train_again)
    with pytest.raises(FileExistsError, match="It is not a complete execution"):
        train_app._run_training(**newer.inputs)

    assert _tree(mount_path) == saved
    assert len(volume.commits) == 1


def _mount_what_the_volume_holds(volume: _CommittingVolume, mount_path: Path) -> None:
    """The mount of a container that starts now: the files of the last commit, and nothing a lost worker had unsaved."""
    for remote_path, content in volume.commits[-1].items():
        path = mount_path / remote_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


# the adapter files that an interrupted execution had not saved yet; None is before it saved any
UNSAVED_WHEN_INTERRUPTED: dict[str, set[str] | None] = {
    "while training": None,
    "while saving its adapter": set(sft.ADAPTER_ARTIFACT_FILES) - {"adapter_model.safetensors"},
    "before its summary": {"metrics.json"},
}


@pytest.mark.parametrize("interrupted", UNSAVED_WHEN_INTERRUPTED)
def test_execution_that_modal_committed_before_it_finished_is_never_selected_and_fails_its_redelivery(
    tmp_path: Path,
    train_app: ModuleType,
    modal_infer: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    interrupted: str,
) -> None:
    first_mount = tmp_path / "first-container"
    volume = _CommittingVolume(first_mount)
    finished = _Delivery(RUN_1_ID)
    _finish_execution(train_app, volume, finished.config, finished.identity)
    newer = _Delivery(RUN_1_RERUN_ID)
    _start_execution(train_app, first_mount, newer.identity)
    newer_run_dir = f"runs/run-1/{RUN_1_RERUN_ID}"
    (first_mount / newer_run_dir / "checkpoints" / "trainer_state.json").write_text("{}", encoding="utf-8")
    unsaved = UNSAVED_WHEN_INTERRUPTED[interrupted]
    if unsaved is not None:
        newer_adapter_dir = train_app.execution_adapter_dir("run-1", RUN_1_RERUN_ID)
        _save_finished_adapter(first_mount / newer_adapter_dir, newer_adapter_dir, newer.config, newer.identity)
        for name in unsaved:
            (first_mount / newer_adapter_dir / name).unlink()
    # Modal commits the mounted volume on its own, in the background or as the container stops;
    # the worker is lost after that, and the input is delivered again to a new container
    volume.commit()
    mount_path = tmp_path / "next-container"
    _mount_what_the_volume_holds(volume, mount_path)
    durable = _tree(mount_path)
    assert f"{newer_run_dir}/checkpoints/trainer_state.json" in durable

    # the directory counts as an execution of the run name, and nothing takes it for a finished one
    assert train_app.execution_run_ids(mount_path, "run-1") == [RUN_1_RERUN_ID, RUN_1_ID]
    assert train_app.completed_execution_summary(mount_path, "run-1", RUN_1_RERUN_ID) is None
    assert _inference_adapter_dir(modal_infer, mount_path) == RUN_1_ADAPTER_DIR
    next_volume = _CommittingVolume(mount_path)
    _mount(train_app, monkeypatch, next_volume, mount_path)
    monkeypatch.setattr(sft, "run_training", _train_again)
    with pytest.raises(FileExistsError, match="It is not a complete execution: an earlier delivery of this run id"):
        train_app._run_training(**newer.inputs)

    assert _tree(mount_path) == durable
    assert next_volume.commits == []
    assert _inference_adapter_dir(modal_infer, mount_path) == RUN_1_ADAPTER_DIR


class _ContainerMount:
    """A container's mount of the volume: it shows what was committed when the container last reloaded it."""

    def __init__(self, committed_path: Path, mount_path: Path) -> None:
        self.committed_path = committed_path
        self.mount_path = mount_path
        # a container starts with what the volume holds then
        self.reload()

    def reload(self) -> None:
        shutil.copytree(self.committed_path, self.mount_path, dirs_exist_ok=True)

    def commit(self) -> None:
        # a writer commits the base weights it downloaded, and these tests download none
        return None


def _serve_from(
    modal_infer: ModuleType, monkeypatch: pytest.MonkeyPatch, mount: _ContainerMount
) -> tuple[list[dict[str, str]], list[str]]:
    """Give GemmaWriter the container's mount and no model stack.

    Returns two lists that fill as a writer works: the base model and adapter directory of
    each model load, and the adapter directory behind each generated draft. The directories
    are relative to the mount.
    """
    loads: list[dict[str, str]] = []
    served: list[str] = []

    def load_adapter(model_id: str, adapter_dir: Path, **_options: Any) -> tuple[str, None]:
        remote_adapter_dir = adapter_dir.relative_to(mount.mount_path).as_posix()
        loads.append({"model_id": model_id, "adapter_dir": remote_adapter_dir})
        # the model is known by the adapter that was merged into it
        return remote_adapter_dir, None

    def generate(model: str, *_arguments: Any) -> dict[str, Any]:
        served.append(model)
        return {"raw_text": "draft", "prompt_tokens": 2, "generation_tokens": 1, "elapsed_s": 0.0}

    monkeypatch.setattr(modal_infer.train_app, "volume", mount)
    monkeypatch.setattr(
        modal_infer,
        "resolve_adapter_dir",
        functools.partial(modal_infer.resolve_adapter_dir, mount_path=str(mount.mount_path)),
    )
    monkeypatch.setattr(modal_infer.infer, "load_model_and_tokenizer", load_adapter)
    monkeypatch.setattr(modal_infer.infer, "hf_generate", generate)
    return loads, served


TWO_PROMPT_ROWS = [{"id": "one", "notes": "park"}, {"id": "two", "notes": "hike"}]
# what happens once the first execution is committed and the container has mounted the volume:
# "start" is the container's start, "request" a call to it, and "commit" a newer execution finishing
WRITER_TIMELINES = {
    "newer execution commits between two requests": ("start", "request", "commit", "request"),
    "newer execution commits between the start and the first request": ("start", "commit", "request"),
    "newer execution commits between the mount and the start": ("commit", "start", "request"),
    "newer execution commits before two requests": ("start", "commit", "request", "request"),
    "no newer execution": ("start", "request", "request"),
}


@pytest.mark.parametrize("method", ["generate_post", "generate_batch"])
@pytest.mark.parametrize("timeline", WRITER_TIMELINES.values(), ids=WRITER_TIMELINES.keys())
def test_every_writer_request_is_served_by_the_newest_execution_that_is_complete_when_it_arrives(
    tmp_path: Path,
    train_app: ModuleType,
    modal_infer: ModuleType,
    start_writer: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
    timeline: tuple[str, ...],
    method: str,
) -> None:
    committed_path = tmp_path / "volume"
    trainer_volume = _CommittingVolume(committed_path)
    first = _Delivery(RUN_1_ID)
    _finish_execution(train_app, trainer_volume, first.config, first.identity)
    loads, served = _serve_from(modal_infer, monkeypatch, _ContainerMount(committed_path, tmp_path / "container"))
    call = start_writer("run-1")
    newest_adapter_dir = RUN_1_ADAPTER_DIR
    expected_loads: list[dict[str, str]] = []

    for step in timeline:
        if step == "commit":
            newer = _Delivery(RUN_1_RERUN_ID)
            _finish_execution(train_app, trainer_volume, newer.config, newer.identity)
            newest_adapter_dir = train_app.execution_adapter_dir("run-1", RUN_1_RERUN_ID)
            continue
        served.clear()
        if step == "start":
            call("load")
        elif method == "generate_post":
            call("generate_post", "park", [], {"attempts": 1})
            assert served == [newest_adapter_dir]
        else:
            list(call("generate_batch", TWO_PROMPT_ROWS, [], {"attempts": 1}))
            assert served == [newest_adapter_dir, newest_adapter_dir]
        # the model is loaded again only when a newer execution has become the one to serve
        newest_load = {"model_id": modal_infer.infer.DEFAULT_MODEL_ID, "adapter_dir": newest_adapter_dir}
        if expected_loads[-1:] != [newest_load]:
            expected_loads.append(newest_load)
        assert loads == expected_loads


def test_writer_batch_keeps_its_model_when_a_newer_execution_commits_during_it(
    tmp_path: Path,
    train_app: ModuleType,
    modal_infer: ModuleType,
    start_writer: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    committed_path = tmp_path / "volume"
    trainer_volume = _CommittingVolume(committed_path)
    first = _Delivery(RUN_1_ID)
    _finish_execution(train_app, trainer_volume, first.config, first.identity)
    _loads, served = _serve_from(modal_infer, monkeypatch, _ContainerMount(committed_path, tmp_path / "container"))
    call = start_writer("run-1")
    call("load")

    rows = call("generate_batch", TWO_PROMPT_ROWS, [], {"attempts": 1})
    first_row = next(rows)
    newer = _Delivery(RUN_1_RERUN_ID)
    _finish_execution(train_app, trainer_volume, newer.config, newer.identity)
    remaining_rows = list(rows)

    assert [row["id"] for row in (first_row, *remaining_rows)] == ["one", "two"]
    assert served == [RUN_1_ADAPTER_DIR, RUN_1_ADAPTER_DIR]
    # the request after the batch gets the execution that finished during it
    call("generate_post", "park", [], {"attempts": 1})
    assert served[-1] == train_app.execution_adapter_dir("run-1", RUN_1_RERUN_ID)


@pytest.mark.parametrize("method", ["generate_post", "generate_batch"])
def test_warm_writer_loads_and_reports_the_base_model_that_a_newer_execution_was_trained_on(
    tmp_path: Path,
    train_app: ModuleType,
    modal_infer: ModuleType,
    start_writer: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
    method: str,
) -> None:
    committed_path = tmp_path / "volume"
    trainer_volume = _CommittingVolume(committed_path)
    first = _Delivery(RUN_1_ID)
    _finish_execution(train_app, trainer_volume, first.config, first.identity)
    loads, _served = _serve_from(modal_infer, monkeypatch, _ContainerMount(committed_path, tmp_path / "container"))
    # no model id: the base model is the adapter's to name
    call = start_writer("run-1", "")
    call("load")
    newer = _Delivery(RUN_1_RERUN_ID)
    _start_execution(train_app, committed_path, newer.identity)
    newer_adapter_dir = train_app.execution_adapter_dir("run-1", RUN_1_RERUN_ID)
    _save_finished_adapter(committed_path / newer_adapter_dir, newer_adapter_dir, newer.config, newer.identity)
    # PEFT records the base model a run trained on in the config of its adapter
    other_base_model = {"peft_type": "LORA", "base_model_name_or_path": "google/gemma-3-12b-pt"}
    (committed_path / newer_adapter_dir / "adapter_config.json").write_text(
        json.dumps(other_base_model), encoding="utf-8"
    )
    train_app.commit_execution(trainer_volume, committed_path, "run-1", RUN_1_RERUN_ID)

    if method == "generate_post":
        rows = [call("generate_post", "park", [], {"attempts": 1})]
    else:
        rows = list(call("generate_batch", TWO_PROMPT_ROWS, [], {"attempts": 1}))

    assert loads == [
        {"model_id": modal_infer.infer.DEFAULT_MODEL_ID, "adapter_dir": RUN_1_ADAPTER_DIR},
        {"model_id": "google/gemma-3-12b-pt", "adapter_dir": newer_adapter_dir},
    ]
    assert {row["model"] for row in rows} == {"google/gemma-3-12b-pt"}


def test_inference_selects_a_first_format_execution_and_prefers_it_to_a_legacy_adapter_directory(
    tmp_path: Path, modal_infer: ModuleType
) -> None:
    mount_path = tmp_path / "vol"
    _save_first_format_execution(mount_path)
    saved = _tree(mount_path)
    versions = _file_versions(mount_path)

    assert _inference_adapter_dir(modal_infer, mount_path) == RUN_1_FIRST_FORMAT_ADAPTER_DIR
    # reading it wrote nothing
    assert _tree(mount_path) == saved
    assert _file_versions(mount_path) == versions

    _save_legacy_adapter(mount_path)
    assert _inference_adapter_dir(modal_infer, mount_path) == RUN_1_FIRST_FORMAT_ADAPTER_DIR


def test_inference_orders_a_first_format_execution_by_its_launch_among_the_other_executions(
    tmp_path: Path, train_app: ModuleType, modal_infer: ModuleType
) -> None:
    mount_path = tmp_path / "vol"
    volume = _CommittingVolume(mount_path)
    earlier = _Delivery(RUN_1_EARLIER_ID)
    _finish_execution(train_app, volume, earlier.config, earlier.identity)
    # launched the day after
    _save_first_format_execution(mount_path)
    assert _inference_adapter_dir(modal_infer, mount_path) == RUN_1_FIRST_FORMAT_ADAPTER_DIR

    # launched later within the same second; as text its run id sorts before the one to the second
    later = _Delivery(RUN_1_ID)
    _finish_execution(train_app, volume, later.config, later.identity)
    assert RUN_1_ID < RUN_1_FIRST_FORMAT_ID

    assert train_app.execution_run_ids(mount_path, "run-1") == [RUN_1_ID, RUN_1_FIRST_FORMAT_ID, RUN_1_EARLIER_ID]
    assert _inference_adapter_dir(modal_infer, mount_path) == RUN_1_ADAPTER_DIR


def _with_another_sequence_length(saved: bytes) -> bytes:
    return saved.replace(b"max_seq_len = 2048", b"max_seq_len = 1024")


def _saved_by_another_first_format_execution(saved: bytes) -> bytes:
    return saved.replace(RUN_1_FIRST_FORMAT_ID.encode(), b"run-1-20260304T050608Z-abcdef01-0a1b2c3d")


@pytest.mark.parametrize(
    ("filename", "damaged"),
    [
        ("adapter_model.safetensors", _missing),
        ("adapter_config.json", _missing),
        ("metrics.json", _missing),
        ("resolved_config.toml", _missing),
        ("metrics.jsonl", _missing),
        ("adapter_model.safetensors", _empty),
        ("metrics.json", _first_half),
        ("resolved_config.toml", _first_half),
        ("metrics.jsonl", _first_line),
        # a whole file, but not of the config the summary says the run trained
        ("resolved_config.toml", _with_another_sequence_length),
        # a whole file, but one that names another execution
        ("metrics.json", _saved_by_another_first_format_execution),
        ("resolved_config.toml", _saved_by_another_first_format_execution),
        ("metrics.jsonl", _saved_by_another_first_format_execution),
    ],
)
def test_first_format_execution_that_is_not_as_a_finished_run_left_it_is_skipped_by_inference(
    tmp_path: Path, train_app: ModuleType, modal_infer: ModuleType, filename: str, damaged: Any
) -> None:
    mount_path = tmp_path / "vol"
    _save_first_format_execution(mount_path)
    _damage(mount_path / RUN_1_FIRST_FORMAT_ADAPTER_DIR / filename, damaged)
    saved = _tree(mount_path)

    with pytest.raises(FileNotFoundError, match=r"none of the 1 execution\(s\) .* is complete"):
        modal_infer.resolve_adapter_dir("run-1", str(mount_path))
    assert _tree(mount_path) == saved

    earlier = _Delivery(RUN_1_EARLIER_ID)
    _finish_execution(train_app, _CommittingVolume(mount_path), earlier.config, earlier.identity)
    assert _inference_adapter_dir(modal_infer, mount_path) == f"runs/run-1/{RUN_1_EARLIER_ID}/adapter"


@pytest.mark.parametrize(
    ("saved_line", "invalid_lines"),
    [
        ("max_seq_len = 2048", "max_seq_len = 0"),
        ("max_seq_len = 2048", "max_seq_len = 2048\nmax_posts = 10"),
        # the posts of that time had no more than 275 words
        ("max_seq_len = 2048", "max_seq_len = 2048\nmin_words = 300"),
        ('base_model = "unsloth/gemma-3-12b-pt"', 'base_model = ""'),
        # a valid config, of another run name
        ('name = "run-1"', 'name = "run-2"'),
    ],
)
def test_first_format_execution_is_complete_only_with_a_config_valid_but_for_the_absent_post_limits(
    tmp_path: Path, modal_infer: ModuleType, saved_line: str, invalid_lines: str
) -> None:
    mount_path = tmp_path / "vol"
    assert saved_line in FIRST_FORMAT_RESOLVED_CONFIG
    # the summary and the resolved config agree on the config, as a run saves them
    _save_first_format_execution(
        mount_path, resolved_config=FIRST_FORMAT_RESOLVED_CONFIG.replace(saved_line, invalid_lines)
    )

    with pytest.raises(FileNotFoundError, match=r"none of the 1 execution\(s\) .* is complete"):
        modal_infer.resolve_adapter_dir("run-1", str(mount_path))


def test_training_writes_no_first_format_execution_and_neither_recovers_nor_commits_one(
    tmp_path: Path, train_app: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    mount_path = tmp_path / "vol"
    mount_path.mkdir()
    volume = _CommittingVolume(mount_path)
    _mount(train_app, monkeypatch, volume, mount_path)
    monkeypatch.setattr(sft, "run_training", _train_again)
    delivery = _Delivery(RUN_1_FIRST_FORMAT_ID)

    # an input with such a run id is refused before anything is written or a model is loaded
    with pytest.raises(ValueError, match="run id"):
        train_app._run_training(**delivery.inputs)
    assert _tree(mount_path) == {}

    # and it is refused the same when a whole execution with that run id is on the volume
    _save_first_format_execution(mount_path)
    saved = _tree(mount_path)
    with pytest.raises(ValueError, match="run id"):
        train_app._run_training(**delivery.inputs)
    with pytest.raises(ValueError, match="run id"):
        train_app.commit_execution(volume, mount_path, "run-1", RUN_1_FIRST_FORMAT_ID)
    with pytest.raises(ValueError, match="run id"):
        train_app.completed_execution_summary(mount_path, "run-1", RUN_1_FIRST_FORMAT_ID)

    assert _tree(mount_path) == saved
    assert volume.commits == []


def test_execution_with_a_run_id_to_the_microsecond_is_complete_only_with_the_post_limits_in_its_config(
    tmp_path: Path, train_app: ModuleType, modal_infer: ModuleType
) -> None:
    mount_path = tmp_path / "vol"
    volume = _CommittingVolume(mount_path)
    finished = _Delivery(RUN_1_ID)
    _finish_execution(train_app, volume, finished.config, finished.identity)
    # the files of a first-format execution, every one naming a newer run id of the present shape
    _save_first_format_execution(mount_path, run_id=RUN_1_RERUN_ID)
    saved = _tree(mount_path)

    assert _inference_adapter_dir(modal_infer, mount_path) == RUN_1_ADAPTER_DIR
    assert train_app.completed_execution_summary(mount_path, "run-1", RUN_1_RERUN_ID) is None
    # the reading of a first-format execution is not to be had for this run id
    with pytest.raises(ValueError, match="run id"):
        train_app.completed_execution_summary(mount_path, "run-1", RUN_1_RERUN_ID, earlier_format=True)
    with pytest.raises(FileNotFoundError, match="not a complete execution"):
        train_app.commit_execution(volume, mount_path, "run-1", RUN_1_RERUN_ID)

    assert _tree(mount_path) == saved
    assert len(volume.commits) == 1


@pytest.mark.parametrize(
    "absent_keys",
    [
        ("eval_batch_size",),
        # saved after [training] had `eval_batch_size`, and before it had `activation_checkpointing`
        ("activation_checkpointing",),
        # saved before it had either
        ("eval_batch_size", "activation_checkpointing"),
    ],
)
def test_execution_saved_before_a_training_key_is_complete_with_the_key_in_neither_saved_config(
    tmp_path: Path, train_app: ModuleType, modal_infer: ModuleType, absent_keys: tuple[str, ...]
) -> None:
    mount_path = tmp_path / "vol"
    volume = _CommittingVolume(mount_path)
    older = _Delivery(RUN_1_ID)
    _finish_execution(train_app, volume, older.config, older.identity)
    newer = _Delivery(RUN_1_RERUN_ID)
    _finish_execution(train_app, volume, newer.config, newer.identity)
    newer_adapter_dir = train_app.execution_adapter_dir("run-1", RUN_1_RERUN_ID)
    resolved_config_path = mount_path / newer_adapter_dir / "resolved_config.toml"
    summary_path = mount_path / newer_adapter_dir / "metrics.json"

    # the resolved config has no such lines, and the summary says the run was configured with the keys
    resolved_lines = resolved_config_path.read_text(encoding="utf-8").splitlines(keepends=True)
    key_prefixes = tuple(f"{key} = " for key in absent_keys)
    kept_lines = [line for line in resolved_lines if not line.startswith(key_prefixes)]
    assert len(resolved_lines) - len(kept_lines) == len(absent_keys)
    resolved_config_path.write_text("".join(kept_lines), encoding="utf-8")
    assert _inference_adapter_dir(modal_infer, mount_path) == RUN_1_ADAPTER_DIR

    # neither file has the keys, as a run from before them saved both
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for key in absent_keys:
        del summary["config"]["training"][key]
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    assert _inference_adapter_dir(modal_infer, mount_path) == newer_adapter_dir


@pytest.mark.parametrize("changed", ["config", "data"])
def test_training_input_refuses_the_run_id_of_an_execution_with_another_config_or_dataset(
    tmp_path: Path, train_app: ModuleType, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    mount_path = tmp_path / "vol"
    volume = _CommittingVolume(mount_path)
    first = _Delivery(RUN_1_ID)
    _finish_execution(train_app, volume, first.config, first.identity)
    saved = _tree(mount_path)
    versions = _file_versions(mount_path)

    other = _Delivery(RUN_1_ID)
    if changed == "config":
        other.config = replace(other.config, run=replace(other.config.run, seed=other.config.run.seed + 1))
        assert other.identity.config_hash != first.identity.config_hash
    else:
        other.train_rows = [_make_row("tr-2", prefix="trainw")]
        assert other.identity.data_hash != first.identity.data_hash

    _mount(train_app, monkeypatch, volume, mount_path)
    # the execution is whole, so the refusal says nothing of an interrupted one
    with pytest.raises(FileExistsError, match="names an earlier execution, and its files are never rewritten$"):
        train_app._run_training(**other.inputs)

    assert _tree(mount_path) == saved
    assert _file_versions(mount_path) == versions


@pytest.mark.parametrize(
    "result",
    [
        # another execution of the same run name
        {"run_id": RUN_1_RERUN_ID, "remote_adapter_dir": f"runs/run-1/{RUN_1_RERUN_ID}/adapter"},
        # a directory every run of the name shares
        {"run_id": RUN_1_ID, "remote_adapter_dir": "adapters/run-1"},
        {"run_id": RUN_1_ID, "remote_adapter_dir": f"runs/run-1/{RUN_1_ID}/adapter/../../{RUN_1_RERUN_ID}/adapter"},
        {"run_id": RUN_1_ID},
    ],
)
def test_download_refuses_a_result_that_is_not_the_dispatched_execution(
    tmp_path: Path, train_app: ModuleType, result: dict[str, str]
) -> None:
    identity = train_config.RunIdentity(
        run_id=RUN_1_ID, run_name="run-1", config_hash="c" * 64, data_hash="d" * 64, seed=7
    )
    # nothing is on the volume: a read would raise KeyError, not the expected RuntimeError
    with pytest.raises(RuntimeError, match="expected"):
        train_app.download_run_adapter(_UnmountedVolume({}), result, identity, tmp_path / "peft")
    assert list(tmp_path.iterdir()) == []


def test_xet_session_holds_its_log_file_open_off_the_volume_that_holds_the_hugging_face_cache(tmp_path: Path) -> None:
    pytest.importorskip("hf_xet")
    mount_path = tmp_path / "vol"
    container_disk = tmp_path / "container"
    mount_path.mkdir()
    container_disk.mkdir()
    inherited = {name: value for name, value in os.environ.items() if name not in {"HF_HOME", "HF_XET_CACHE"}}

    proc = subprocess.run(
        [sys.executable, "-c", XET_SESSION_OPEN_FILES_SCRIPT, str(mount_path), str(container_disk)],
        capture_output=True,
        text=True,
        # the assertion below reports what the script wrote when it fails
        check=False,
        cwd=tmp_path,
        # offline, starting the session sends nothing
        env={**inherited, "PYTHONPATH": str(PROJECT_ROOT), "HF_HUB_OFFLINE": "1"},
    )

    assert proc.returncode == 0, proc.stderr
    open_under = json.loads(proc.stdout)
    # the session opened its log file, which it keeps open for as long as the process lives
    assert [Path(open_file).suffix for open_file in open_under["container disk"]] == [".log"]
    # Modal refuses to reload a volume while a file under its mount is open
    assert open_under["volume"] == []


def test_gpu_image_and_modal_extra_install_the_same_locked_transformers_release() -> None:
    transformers_pin = "transformers==5.27.1"
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((PROJECT_ROOT / "uv.lock").read_text(encoding="utf-8"))
    # parsed, not imported: importing the module already needs the extra under test
    tree = ast.parse((PROJECT_ROOT / "train" / "modal_app.py").read_text(encoding="utf-8"))
    image_installs = [
        call
        for call in ast.walk(tree)
        if isinstance(call, ast.Call) and getattr(call.func, "attr", "") in {"uv_sync", "pip_install", "uv_pip_install"}
    ]

    # the GPU image installs the train group from uv.lock and nothing else
    assert [call.func.attr for call in image_installs] == ["uv_sync"]
    image_options = {keyword.arg: ast.literal_eval(keyword.value) for keyword in image_installs[0].keywords}
    assert image_options["groups"] == ["train"]
    assert image_options["frozen"] is True
    # uv sync adds the default `dev` group to the named one, so the image switches default groups off
    assert image_options["extra_options"] == "--no-default-groups"

    assert transformers_pin in pyproject["dependency-groups"]["train"]
    # the local entrypoint builds TrainingArguments before dispatch, so the extra must bring the same release
    assert transformers_pin in pyproject["project"]["optional-dependencies"]["modal"]
    locked_versions = [package["version"] for package in lock["package"] if package["name"] == "transformers"]
    assert locked_versions == ["5.27.1"]
    (project_entry,) = [package for package in lock["package"] if package["name"] == pyproject["project"]["name"]]
    locked_train_group = {dependency["name"] for dependency in project_entry["dev-dependencies"]["train"]}
    assert locked_train_group == {
        "torch",
        "transformers",
        "peft",
        "accelerate",
        "safetensors",
        "sentencepiece",
        "protobuf",
    }


def test_gpu_image_sets_the_cuda_allocator_on_top_of_the_locked_install(train_app: ModuleType) -> None:
    # PyTorch reads the variable when CUDA starts, so it is in the image, not set by the function
    assert train_app.IMAGE_ENV["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"

    tree = ast.parse((PROJECT_ROOT / "train" / "modal_app.py").read_text(encoding="utf-8"))
    (env_call,) = [
        call for call in ast.walk(tree) if isinstance(call, ast.Call) and getattr(call.func, "attr", "") == "env"
    ]
    (image_env,) = env_call.args
    assert ast.unparse(image_env) == "IMAGE_ENV"
    # a changed variable rebuilds the layers after it: the install is the layer below, and stays cached
    assert env_call.func.value.func.attr == "uv_sync"


def test_build_training_arguments_constructs_with_installed_transformers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("transformers")
    # Transformers refuses bf16 where PyTorch finds no GPU; a run's arguments are built here whatever this machine has
    monkeypatch.setattr("transformers.training_args.is_torch_bf16_gpu_available", lambda: True)
    default_config = train_config.load_train_config(DEFAULT_CONFIG_PATH)
    config = replace(
        default_config,
        run=replace(default_config.run, seed=1234),
        training=replace(
            default_config.training,
            epochs=3,
            learning_rate=1e-5,
            batch_size=2,
            grad_accum=4,
            warmup_ratio=0.1,
            weight_decay=0.2,
            lr_scheduler_type="linear",
            logging_steps=5,
        ),
    )
    args = sft.build_training_arguments(config, str(tmp_path))
    assert args.get_warmup_steps(200) == 20
    assert args.learning_rate == 1e-5
    assert args.num_train_epochs == 3
    assert args.per_device_train_batch_size == 2
    assert args.gradient_accumulation_steps == 4
    assert args.weight_decay == 0.2
    assert args.lr_scheduler_type == "linear"
    assert args.logging_steps == 5
    assert args.seed == 1234
    # a diverged step reaches the metrics callback as NaN or infinity, not as an average of earlier losses
    assert args.logging_nan_inf_filter is False
    # eval loss is logged every epoch, and no external tracker is attached
    assert args.eval_strategy == "epoch"
    assert args.report_to == []
    # a run trains in bf16 on its GPU unless the caller asks for the CPU
    assert (args.bf16, args.use_cpu) == (True, False)
    cpu_args = sft.build_training_arguments(config, str(tmp_path), use_cpu=True)
    assert (cpu_args.bf16, cpu_args.use_cpu) == (False, True)
    # nothing else differs but the memory pinning Transformers itself turns off on the CPU
    differing = {key for key, value in cpu_args.to_dict().items() if value != args.to_dict()[key]}
    assert differing == {"bf16", "use_cpu", "dataloader_pin_memory"}


@pytest.mark.parametrize(("batch_size", "eval_batch_size"), [(8, 1), (1, 4)])
def test_training_arguments_evaluate_in_batches_of_eval_batch_size_whatever_the_training_batch_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, batch_size: int, eval_batch_size: int
) -> None:
    pytest.importorskip("transformers")
    monkeypatch.setattr("transformers.training_args.is_torch_bf16_gpu_available", lambda: True)
    default_config = train_config.load_train_config(DEFAULT_CONFIG_PATH)
    training = replace(default_config.training, batch_size=batch_size, eval_batch_size=eval_batch_size)

    args = sft.build_training_arguments(replace(default_config, training=training), str(tmp_path))

    assert args.per_device_train_batch_size == batch_size
    assert args.per_device_eval_batch_size == eval_batch_size


@pytest.mark.parametrize(
    ("activation_checkpointing", "checkpointing_kwargs"),
    [(True, {"use_reentrant": False}), (False, None)],
)
def test_training_arguments_checkpoint_activations_only_when_the_config_says_so(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    activation_checkpointing: bool,
    checkpointing_kwargs: dict[str, Any] | None,
) -> None:
    pytest.importorskip("transformers")
    monkeypatch.setattr("transformers.training_args.is_torch_bf16_gpu_available", lambda: True)
    default_config = train_config.load_train_config(DEFAULT_CONFIG_PATH)
    training = replace(default_config.training, activation_checkpointing=activation_checkpointing)

    args = sft.build_training_arguments(replace(default_config, training=training), str(tmp_path))

    assert args.activation_checkpointing is activation_checkpointing
    assert args.activation_checkpointing_kwargs == checkpointing_kwargs


@pytest.mark.parametrize(
    ("scheduler", "learning_rate"),
    [
        ("cosine_with_min_lr", 2e-4),
        ("cosine_warmup_with_min_lr", 2e-4),
        ("warmup_stable_decay", 2e-4),
        ("polynomial", 2e-4),
        ("polynomial", 1e-7),
    ],
)
def test_prepare_run_rejects_a_scheduler_trainer_would_fail_to_build_on_the_gpu(
    tmp_path: Path, scheduler: str, learning_rate: float
) -> None:
    default_config = train_config.load_train_config(DEFAULT_CONFIG_PATH)
    config = replace(
        default_config,
        data=replace(
            default_config.data,
            train_path=str(tmp_path / "missing-train.jsonl"),
            val_path=str(tmp_path / "missing-val.jsonl"),
        ),
        training=replace(default_config.training, lr_scheduler_type=scheduler, learning_rate=learning_rate),
    )
    # the config is rejected for its scheduler before any dataset is read
    with pytest.raises(ValueError, match=r"training\.lr_scheduler_type: must be one of"):
        sft.prepare_run(_write_run_config(tmp_path, config))


@pytest.mark.parametrize("learning_rate", [2e-4, 1e-7, 1e-8])
def test_trainer_builds_every_supported_scheduler_at_any_learning_rate(tmp_path: Path, learning_rate: float) -> None:
    # runs where the train dependency group is installed: TrainingArguments needs accelerate beside torch
    torch = pytest.importorskip("torch")
    pytest.importorskip("accelerate")
    get_scheduler = pytest.importorskip("transformers").get_scheduler

    default_config = train_config.load_train_config(DEFAULT_CONFIG_PATH)
    total_steps = 160
    for scheduler in train_config.SUPPORTED_LR_SCHEDULERS:
        config = replace(
            default_config,
            training=replace(default_config.training, lr_scheduler_type=scheduler, learning_rate=learning_rate),
        )
        # on the CPU, so the schedulers are built on a machine without a GPU too
        args = sft.build_training_arguments(config, str(tmp_path), use_cpu=True)
        optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=args.learning_rate)
        # the call Trainer.create_scheduler makes
        lr_scheduler = get_scheduler(
            args.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=args.get_warmup_steps(total_steps),
            num_training_steps=total_steps,
            scheduler_specific_kwargs=args.lr_scheduler_kwargs,
        )
        # warmup_ratio is honoured: the schedule starts below the configured rate
        assert 0 <= lr_scheduler.get_last_lr()[0] < learning_rate


@pytest.mark.parametrize("name", ["", ".", "..", "december/lr-2e4", "a\\b", "a\x00b", " run", "-run", "r" * 129])
def test_run_name_validation_rejects_names_inference_cannot_resolve(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match="run name"):
        sft_utils.validate_run_name(name)
    # the config is rejected for its name before any dataset is read
    default_config = train_config.load_train_config(DEFAULT_CONFIG_PATH)
    config = replace(
        default_config,
        run=replace(default_config.run, name=name),
        data=replace(
            default_config.data,
            train_path=str(tmp_path / "missing-train.jsonl"),
            val_path=str(tmp_path / "missing-val.jsonl"),
        ),
    )
    with pytest.raises(ValueError, match="run name"):
        sft.prepare_run(_write_run_config(tmp_path, config))


@pytest.mark.parametrize("name", ["baseline-01", "gemma3-12b-sft", "lr2e-4_r16.v2", "r" * 128])
def test_run_name_validation_accepts_plain_names(name: str) -> None:
    assert sft_utils.validate_run_name(name) == name


@pytest.mark.parametrize("leading", ["\n", " ", "\t"])
def test_validate_split_rows_rejects_leading_whitespace_boundary_merge(leading: str) -> None:
    row = _make_row("tr-nl", word_count=190, prefix="word")
    row["completion_text"] = leading + row["completion_text"]
    errors = sft_utils.validate_split_rows([row], split_name="train", **DATA_LIMITS)
    assert any("must not start with whitespace" in err for err in errors)


@pytest.mark.parametrize("notes", ["- ship fix", "line one\nline two", "a\n\nPost:\nb"])
def test_validate_split_rows_accepts_inference_zero_shot_prompt(notes: str) -> None:
    row = _make_row("tr-ok", word_count=190, prompt_text=build_zero_shot_prompt(notes))
    assert sft_utils.validate_split_rows([row], split_name="train", **DATA_LIMITS) == []


@pytest.mark.parametrize(
    "prompt_text",
    [
        "Draft an engineering post from these notes:\n- ship fix",
        f"{CANONICAL_PROMPT.rstrip()} ",
        f"{CANONICAL_PROMPT.rstrip()}\t",
        CANONICAL_PROMPT.rstrip(),
        f"{CANONICAL_PROMPT}\n",
        "Notes: - ship fix\n\nPost:\n",
        "Notes:\n - ship fix\n\nPost:\n",
        "Notes:\n- ship fix \n\nPost:\n",
        "Notes:\n \n\nPost:\n",
        "Notes:\n- ship fix\nPost:\n",
    ],
)
def test_validate_split_rows_rejects_non_canonical_prompts(prompt_text: str) -> None:
    row = _make_row("tr-bad-prompt", word_count=190, prompt_text=prompt_text)
    errors = sft_utils.validate_split_rows([row], split_name="train", **DATA_LIMITS)
    assert any("prompt_text must be exactly" in err for err in errors)


@pytest.mark.parametrize("train_suffix", ["", "\n---", "\n---\n"])
@pytest.mark.parametrize("val_suffix", ["", "\n---", "\n---\n"])
@pytest.mark.parametrize("same_prose", [True, False])
def test_train_val_disjointness_ignores_optional_stop_delimiter(
    train_suffix: str, val_suffix: str, same_prose: bool
) -> None:
    train_row = _make_row("tr-1", word_count=200, prefix="same")
    val_row = _make_row("va-1", word_count=200, prefix="same" if same_prose else "other")
    train_row["completion_text"] += train_suffix
    val_row["completion_text"] += val_suffix
    errors = sft_utils.validate_dataset([train_row], [val_row], **DATA_LIMITS)
    assert any("completion_text overlap" in err for err in errors) is same_prose
    assert all("completion_text overlap" in err for err in errors)


def test_completion_only_example_rejects_cross_boundary_token_merge() -> None:
    vocab = {"ab": 1, "a": 2, "b": 3}

    def greedy_encode(text: str) -> list[int]:
        ids: list[int] = []
        idx = 0
        while idx < len(text):
            piece = text[idx : idx + 2] if text[idx : idx + 2] in vocab else text[idx]
            ids.append(vocab[piece])
            idx += len(piece)
        return ids

    with pytest.raises(ValueError, match="boundary merges tokens"):
        sft_utils.build_completion_only_example("a", "b", greedy_encode, eos_token_id=None)
    example = sft_utils.build_completion_only_example("b", "a", greedy_encode, eos_token_id=None)
    assert example["labels"] == [sft_utils.IGNORE_INDEX, 2]


def test_real_gemma3_tokenizer_rejects_trailing_space_prompt_boundary() -> None:
    tokenizer = _cached_gemma3_tokenizer()

    def encode_fn(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    row = _make_row("tr-1")
    with pytest.raises(ValueError, match="boundary merges tokens"):
        sft_utils.build_completion_only_example(
            row["prompt_text"].rstrip() + " ",
            row["completion_text"],
            encode_fn,
            eos_token_id=tokenizer.eos_token_id,
            bos_token_id=tokenizer.bos_token_id,
        )


def test_dry_run_with_real_tokenizer_accepts_supplied_dataset(tmp_path: Path) -> None:
    _cached_gemma3_tokenizer()
    summary = sft.prepare_run(
        _write_run_config(tmp_path, _one_row_dataset_config(tmp_path)),
        tokenizer_id=GEMMA3_TOKENIZER_ID,
    ).summary
    assert summary["tokenizer"] == GEMMA3_TOKENIZER_ID
    assert summary["masking_checks_passed"] is True
    assert summary["train_token_stats"]["count"] == 1


class _PeftFixture:
    """Real 4-bit mlx-lm Gemma-shaped model with only q_proj, for adapter placement checks."""

    in_dim = 64
    out_dim = 32

    def __init__(self) -> None:
        self.mx = pytest.importorskip("mlx.core")
        self.nn = pytest.importorskip("mlx.nn")
        self.load_adapters = pytest.importorskip("mlx_lm.tuner.utils").load_adapters
        self.LoRALinear = pytest.importorskip("mlx_lm.tuner.lora").LoRALinear

    def model(self, num_layers: int) -> Any:
        nn = self.nn
        in_dim, out_dim = self.in_dim, self.out_dim

        class Attention(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.q_proj = nn.Linear(in_dim, out_dim, bias=False).to_quantized(group_size=32, bits=4)

        class Block(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = Attention()

        class Backbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = [Block() for _ in range(num_layers)]

        class LanguageModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = Backbone()

        class Gemma(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.language_model = LanguageModel()

            @property
            def layers(self) -> list[Block]:
                return self.language_model.model.layers

        return Gemma().eval()

    def weights(self, layers: list[int], rank: int = 4) -> dict[str, Any]:
        weights: dict[str, Any] = {}
        for layer in layers:
            key = f"base_model.model.model.language_model.layers.{layer}.self_attn.q_proj.lora_"
            weights[key + "A.weight"] = self.mx.random.normal((rank, self.in_dim))
            weights[key + "B.weight"] = self.mx.random.normal((self.out_dim, rank))
        return weights


@pytest.mark.parametrize(
    ("adapted_layers", "model_layers"),
    [([0], 1), ([0], 2), ([0], 3), ([1], 3), ([0, 2], 3), ([2], 3), ([0, 1, 2], 3)],
)
def test_peft_to_mlx_places_every_adapted_layer_on_the_same_mlx_layer(
    tmp_path: Path, peft_to_mlx: ModuleType, adapted_layers: list[int], model_layers: int
) -> None:
    fixture = _PeftFixture()
    mx = fixture.mx
    rank, alpha = 4, 8.0
    mx.random.seed(7)
    weights = fixture.weights(adapted_layers, rank=rank)
    converted, config = peft_to_mlx.convert_peft_state_dict(
        weights, {"r": rank, "lora_alpha": alpha}, num_layers=model_layers
    )
    mx.save_safetensors(str(tmp_path / "adapters.safetensors"), converted)
    (tmp_path / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    model = fixture.load_adapters(fixture.model(model_layers), str(tmp_path)).eval()

    x = mx.random.normal((2, fixture.in_dim))
    for layer_idx, block in enumerate(model.layers):
        projection = block.self_attn.q_proj
        key = f"base_model.model.model.language_model.layers.{layer_idx}.self_attn.q_proj.lora_"
        if layer_idx in adapted_layers:
            expected_delta = (alpha / rank) * ((x @ weights[key + "A.weight"].T) @ weights[key + "B.weight"].T)
        else:
            expected_delta = mx.zeros((2, fixture.out_dim))
        base = projection.linear(x) if isinstance(projection, fixture.LoRALinear) else projection(x)
        assert mx.allclose(projection(x) - base, expected_delta, rtol=1e-4, atol=1e-4).item(), layer_idx


def test_peft_to_mlx_without_layer_count_adapts_only_the_targeted_layer(
    tmp_path: Path, peft_to_mlx: ModuleType
) -> None:
    fixture = _PeftFixture()
    mx = fixture.mx
    rank, alpha = 4, 8.0
    mx.random.seed(11)
    weights = fixture.weights([0], rank=rank)
    peft_dir = tmp_path / "peft"
    mlx_dir = tmp_path / "mlx"
    peft_dir.mkdir()
    (peft_dir / "adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": alpha}), encoding="utf-8")
    mx.save_safetensors(str(peft_dir / "adapter_model.safetensors"), weights)

    peft_to_mlx.convert_peft_dir_to_mlx(peft_dir, mlx_dir)

    written_config = json.loads((mlx_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert written_config["num_layers"] == -1
    model = fixture.load_adapters(fixture.model(2), str(mlx_dir)).eval()
    adapted_projection = model.layers[0].self_attn.q_proj
    unadapted_projection = model.layers[1].self_attn.q_proj
    assert isinstance(adapted_projection, fixture.LoRALinear)
    assert isinstance(unadapted_projection, fixture.LoRALinear)

    x = mx.random.normal((2, fixture.in_dim))
    key = "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_"
    expected_delta = (alpha / rank) * ((x @ weights[key + "A.weight"].T) @ weights[key + "B.weight"].T)
    adapted_delta = adapted_projection(x) - adapted_projection.linear(x)
    assert mx.allclose(adapted_delta, expected_delta, rtol=1e-4, atol=1e-4).item()
    assert mx.array_equal(unadapted_projection(x), unadapted_projection.linear(x)).item()


@pytest.mark.parametrize(("adapted_layers", "model_layers"), [([0, 3], 3), ([0], 0), ([0], -1)])
def test_peft_to_mlx_rejects_layer_count_not_above_adapted_layers(
    peft_to_mlx: ModuleType, adapted_layers: list[int], model_layers: int
) -> None:
    weights = _PeftFixture().weights(adapted_layers)
    with pytest.raises(ValueError, match="max adapted layer index"):
        peft_to_mlx.convert_peft_state_dict(weights, {"r": 4, "lora_alpha": 8}, num_layers=model_layers)


def test_peft_to_mlx_layer_count_runs_from_lowest_adapted_layer(peft_to_mlx: ModuleType) -> None:
    weights = _PeftFixture().weights([40])
    _, config = peft_to_mlx.convert_peft_state_dict(weights, {"r": 4, "lora_alpha": 8}, num_layers=48)
    assert config["num_layers"] == 8


@pytest.mark.parametrize("missing", ["A", "B"])
def test_peft_to_mlx_rejects_unpaired_lora_factor(peft_to_mlx: ModuleType, missing: str) -> None:
    weights = _PeftFixture().weights([0, 1])
    del weights[f"base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_{missing}.weight"]
    with pytest.raises(ValueError, match=f"layers.1.self_attn.q_proj \\(missing lora_{missing}\\)"):
        peft_to_mlx.convert_peft_state_dict(weights, {"r": 4, "lora_alpha": 8}, num_layers=2)


@pytest.mark.parametrize("projection", ["self_attn.q_projector", "self_attn.qkv_proj", "mlp.fc1", "self_attn.gate_proj"])
def test_peft_to_mlx_rejects_unknown_projection(peft_to_mlx: ModuleType, projection: str) -> None:
    weights = {
        key.replace("self_attn.q_proj", projection): value for key, value in _PeftFixture().weights([0]).items()
    }
    with pytest.raises(ValueError, match="Unsupported or non-text"):
        peft_to_mlx.convert_peft_state_dict(weights, {"r": 4, "lora_alpha": 8}, num_layers=1)


def test_validate_split_rows_ignores_trailing_stop_delimiter_in_word_count() -> None:
    post = _make_words(190, prefix="word")
    completion = f"{post}\n---\n"
    passing_row = _make_row("tr-delim-ok", word_count=sft_utils.count_words(post))
    passing_row["completion_text"] = completion
    assert sft_utils.validate_split_rows([passing_row], split_name="train", **DATA_LIMITS) == []

    failing_row = _make_row("tr-delim-bad", word_count=sft_utils.count_words(post) + 2)
    failing_row["completion_text"] = completion
    errors = sft_utils.validate_split_rows([failing_row], split_name="train", **DATA_LIMITS)
    assert any("does not match" in err for err in errors)


def test_real_gemma3_tokenizer_bos_eos_and_boundary_masking() -> None:
    tokenizer = _cached_gemma3_tokenizer()

    def encode_fn(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    prompt = "Notes:\n- ship fix\n- keep it simple\n\nPost:\n"
    completion = "I shipped the fix today and kept it simple.\n---\n"
    example = sft_utils.build_completion_only_example(
        prompt,
        completion,
        encode_fn,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
        max_seq_len=512,
    )
    assert example["input_ids"][0] == tokenizer.bos_token_id
    assert example["input_ids"].count(tokenizer.bos_token_id) == 1
    assert example["input_ids"][-1] == tokenizer.eos_token_id
    assert example["labels"][-1] == tokenizer.eos_token_id

    prompt_no_special = encode_fn(prompt)
    comp_no_special = encode_fn(completion)
    full_no_special = encode_fn(prompt + completion)
    assert prompt_no_special + comp_no_special == full_no_special
    masked_len = sum(1 for tok in example["labels"] if tok == sft_utils.IGNORE_INDEX)
    assert masked_len == len(prompt_no_special) + 1


TINY_GEMMA3_SPECIAL_TOKENS = ("<pad>", "<eos>", "<bos>", "<unk>")


def _tiny_gemma3(rows: list[dict[str, Any]]) -> sft.CpuModel:
    """A randomly initialised Gemma 3 with two small text layers, and a tokenizer of the rows' own words.

    Both are built in memory, so nothing is downloaded. Every call returns the same weights.
    """
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")

    words = sorted({word for row in rows for word in (row["prompt_text"] + row["completion_text"]).split()})
    vocab = {token: token_id for token_id, token in enumerate([*TINY_GEMMA3_SPECIAL_TOKENS, *words])}
    word_tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    word_tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=word_tokenizer,
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
        unk_token="<unk>",
    )
    gemma3_config = transformers.Gemma3Config(
        text_config={
            "vocab_size": len(vocab),
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "pad_token_id": vocab["<pad>"],
            "eos_token_id": vocab["<eos>"],
            "bos_token_id": vocab["<bos>"],
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 28,
            "patch_size": 14,
        },
        mm_tokens_per_image=4,
    )
    torch.manual_seed(0)
    return sft.CpuModel(model=transformers.Gemma3ForConditionalGeneration(gemma3_config), tokenizer=tokenizer)


def test_cpu_training_of_a_tiny_gemma3_publishes_an_adapter_that_peft_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    pytest.importorskip("accelerate")
    config = _one_row_dataset_config(tmp_path)
    # no warmup: the first of the two steps already moves the adapter, so each epoch's checkpoint differs from the base
    config = replace(
        config,
        training=replace(config.training, epochs=2, logging_steps=1, learning_rate=1e-2, warmup_ratio=0.0),
    )
    prepared = sft.prepare_run(_write_run_config(tmp_path, config))
    rows = [*prepared.inputs.train_rows, *prepared.inputs.val_rows]
    cpu_model = _tiny_gemma3(rows)
    # the model under lm_head: a training step calls it itself, and an evaluation step through the full forward
    model_under_lm_head = cpu_model.model.model
    forward = model_under_lm_head.forward
    model_batches: list[dict[str, list[list[int]]]] = []

    @functools.wraps(forward)
    def recording_forward(*args: Any, **batch: Any) -> Any:
        model_batches.append({"input_ids": batch["input_ids"].tolist(), "labels": batch["labels"].tolist()})
        return forward(*args, **batch)

    monkeypatch.setattr(model_under_lm_head, "forward", recording_forward)

    summary = sft.run_local_training(prepared, cpu_model=cpu_model)

    # the batches the model was trained and evaluated on carry a loss for the completion alone: the BOS
    # and every prompt token are masked, and each completion token is its own label
    prompt_length = 1 + len(cpu_model.tokenizer.encode(CANONICAL_PROMPT, add_special_tokens=False))
    # two training steps and two evaluations while training, then the evaluation of the saved adapter
    assert len(model_batches) == 5
    for batch in model_batches:
        [input_ids] = batch["input_ids"]
        [labels] = batch["labels"]
        assert labels[:prompt_length] == [sft_utils.IGNORE_INDEX] * prompt_length
        assert labels[prompt_length:] == input_ids[prompt_length:]

    from peft import PeftModel
    from safetensors.torch import load_file

    output_dir = tmp_path / "adapters" / "smoke-dry"
    adapter_dir = output_dir / "peft"
    run_dir = output_dir / "runs" / prepared.inputs.identity.run_id
    # the published directory holds the five adapter files and nothing else
    assert sorted(path.name for path in adapter_dir.iterdir()) == sorted(sft.ADAPTER_ARTIFACT_FILES)
    assert sorted(path.name for path in output_dir.iterdir()) == ["peft", "runs"]
    assert summary["published_files"] == [str(adapter_dir / name) for name in sft.ADAPTER_ARTIFACT_FILES]
    # each is the file the run saved in its own directory
    for name in sft.ADAPTER_ARTIFACT_FILES:
        assert (adapter_dir / name).read_bytes() == (run_dir / "adapter" / name).read_bytes()

    # the saved config reruns the same job
    assert train_config.load_train_config(adapter_dir / "resolved_config.toml") == config
    saved_summary = json.loads((adapter_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved_summary["run_id"] == prepared.inputs.identity.run_id
    assert saved_summary["config"] == train_config.config_to_dict(config)
    # one step and one eval per epoch, then the summary row of the saved adapter
    metric_rows = [
        json.loads(line) for line in (adapter_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["event"] for row in metric_rows] == ["train", "eval", "train", "eval", "summary"]
    assert all(row["run_id"] == prepared.inputs.identity.run_id for row in metric_rows)
    assert metric_rows[-1]["eval_loss"] == saved_summary["eval_metrics"]["eval_loss"]
    assert all(math.isfinite(row[f"{row['event']}_loss"]) for row in metric_rows[:-1])

    # LoRA is on every targeted projection of both text layers, and nowhere in the vision tower
    adapter_weights = load_file(adapter_dir / "adapter_model.safetensors")
    adapted_modules = {name.split(".lora_")[0] for name in adapter_weights}
    assert len(adapted_modules) == 2 * len(config.lora.target_modules)
    assert all(re.search(r"language_model.*\.layers\.[01]\.", name) for name in adapted_modules)

    # PEFT loads the adapter onto the same base, and training moved its output away from the base's
    base = _tiny_gemma3(rows)
    inputs = base.tokenizer(rows[0]["prompt_text"], return_tensors="pt")
    with torch.inference_mode():
        base_logits = base.model(**inputs).logits
        adapted_logits = PeftModel.from_pretrained(base.model, str(adapter_dir))(**inputs).logits
    assert adapted_logits.shape == (1, inputs["input_ids"].shape[1], len(base.tokenizer))
    assert torch.isfinite(adapted_logits).all()
    assert not torch.equal(adapted_logits, base_logits)


def test_training_without_activation_checkpointing_builds_no_key_value_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    pytest.importorskip("accelerate")
    config = _one_row_dataset_config(tmp_path)
    # checkpointing turns the cache off by itself while training, so only a run without it shows the setting
    config = replace(config, training=replace(config.training, epochs=1, activation_checkpointing=False))
    prepared = sft.prepare_run(_write_run_config(tmp_path, config))
    cpu_model = _tiny_gemma3([*prepared.inputs.train_rows, *prepared.inputs.val_rows])
    text_config = cpu_model.model.config.text_config
    # Gemma 3's language model reads its own config, which asks for a cache
    assert text_config.use_cache is True
    # the model under lm_head: a training step calls it itself, and an evaluation step through the full forward
    model_under_lm_head = cpu_model.model.model
    forward = model_under_lm_head.forward
    key_value_caches: list[Any] = []

    @functools.wraps(forward)
    def recording_forward(*args: Any, **batch: Any) -> Any:
        output = forward(*args, **batch)
        key_value_caches.append(output.cache)
        return output

    monkeypatch.setattr(model_under_lm_head, "forward", recording_forward)

    sft.run_local_training(prepared, cpu_model=cpu_model)

    # one training step and one evaluation while training, then the evaluation of the saved adapter
    assert key_value_caches == [None, None, None]
    assert text_config.use_cache is False


def test_disable_input_dtype_casting_under_bf16_autocast_changes_no_loss_or_lora_gradient(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")

    from peft.helpers import disable_input_dtype_casting
    from peft.tuners.tuners_utils import BaseTunerLayer

    config = _one_row_dataset_config(tmp_path)
    prepared = sft.prepare_run(_write_run_config(tmp_path, config))
    [row] = prepared.inputs.train_rows
    tiny = _tiny_gemma3([row])
    # a GPU run's dtypes: PEFT keeps the adapter of a bf16 base in float32
    model = peft.get_peft_model(
        tiny.model.to(torch.bfloat16),
        peft.LoraConfig(
            r=config.lora.r,
            lora_alpha=config.lora.alpha,
            lora_dropout=0.0,
            target_modules=sft.gemma3_text_lora_regex(config.lora.target_modules),
            # PEFT starts lora_B at zero, which zeroes the adapter's output and every lora_A gradient
            init_lora_weights=False,
        ),
    )
    lora_layers = [module for module in model.modules() if isinstance(module, BaseTunerLayer)]
    lora_weights = {name: weight for name, weight in model.named_parameters() if weight.requires_grad}
    assert lora_layers
    assert {weight.dtype for weight in lora_weights.values()} == {torch.float32}
    batch = tiny.tokenizer(f"{row['prompt_text']} {row['completion_text']}", return_tensors="pt")

    def loss_and_lora_gradients() -> tuple[Any, dict[str, Any]]:
        model.zero_grad()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = model(**batch, labels=batch["input_ids"]).loss
        loss.backward()
        return loss.detach(), {name: weight.grad.clone() for name, weight in lora_weights.items()}

    cast_loss, cast_gradients = loss_and_lora_gradients()
    with disable_input_dtype_casting(model):
        assert not any(layer.cast_input_dtype_enabled for layer in lora_layers)
        uncast_loss, uncast_gradients = loss_and_lora_gradients()

    # bf16 to float32 and back loses nothing, so the loss and each gradient are the same to the bit
    assert torch.isfinite(uncast_loss)
    assert torch.equal(uncast_loss, cast_loss)
    for name, cast_gradient in cast_gradients.items():
        assert cast_gradient.any(), name
        assert uncast_gradients[name].dtype == torch.float32
        assert torch.equal(uncast_gradients[name], cast_gradient), name
    assert {weight.dtype for weight in lora_weights.values()} == {torch.float32}

    # only autocast makes the uncast input fit the float32 weights, and a forward that fails restores the casting
    with pytest.raises(RuntimeError, match="dtype"), disable_input_dtype_casting(model):
        model(**batch)
    assert all(layer.cast_input_dtype_enabled for layer in lora_layers)


@pytest.mark.parametrize("bf16", [True, False])
def test_training_applies_disable_input_dtype_casting_only_under_bf16_autocast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bf16: bool
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    pytest.importorskip("accelerate")

    from peft.tuners.tuners_utils import BaseTunerLayer
    from safetensors.torch import load_file

    config = _one_row_dataset_config(tmp_path)
    config = replace(config, training=replace(config.training, epochs=1))
    prepared = sft.prepare_run(_write_run_config(tmp_path, config))
    cpu_model = _tiny_gemma3([*prepared.inputs.train_rows, *prepared.inputs.val_rows])
    if bf16:
        # a GPU run without the GPU: a bf16 base, and the bf16 autocast that Accelerate also runs on the CPU
        cpu_model.model.to(torch.bfloat16)
        build_training_arguments = sft.build_training_arguments

        def build_bf16_training_arguments(*args: Any, **kwargs: Any) -> Any:
            return replace(build_training_arguments(*args, **kwargs), bf16=True)

        monkeypatch.setattr(sft, "build_training_arguments", build_bf16_training_arguments)

    def lora_input_casting() -> set[bool]:
        return {
            module.cast_input_dtype_enabled
            for module in cpu_model.model.modules()
            if isinstance(module, BaseTunerLayer)
        }

    # the model under lm_head: a training step calls it itself, and an evaluation step through the full forward
    model_under_lm_head = cpu_model.model.model
    forward = model_under_lm_head.forward
    casting_in_forwards: list[set[bool]] = []

    @functools.wraps(forward)
    def recording_forward(*args: Any, **batch: Any) -> Any:
        casting_in_forwards.append(lora_input_casting())
        return forward(*args, **batch)

    monkeypatch.setattr(model_under_lm_head, "forward", recording_forward)

    summary = sft.run_local_training(prepared, cpu_model=cpu_model)

    # one training step and one evaluation while training, then the evaluation of the saved adapter
    assert casting_in_forwards == [{not bf16}] * 3
    assert lora_input_casting() == {True}
    assert math.isfinite(summary["eval_metrics"]["eval_loss"])
    # the adapter is trained and saved in float32 whatever the base's dtype
    lora_weights = [weight for weight in cpu_model.model.parameters() if weight.requires_grad]
    assert {weight.dtype for weight in lora_weights} == {torch.float32}
    saved_weights = load_file(tmp_path / "adapters" / "smoke-dry" / "peft" / "adapter_model.safetensors")
    assert {weight.dtype for weight in saved_weights.values()} == {torch.float32}


def _completion_only_trainer_and_batch(tmp_path: Path, *, bf16: bool) -> tuple[Any, dict[str, Any]]:
    """The Trainer of a run on a tiny LoRA Gemma 3, and one padded batch of a short and a long example.

    The model is prepared as the training loop prepares it. With `bf16` it has a GPU run's dtypes:
    a bf16 base under float32 LoRA weights, and bf16 autocast around its forward.
    """
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    pytest.importorskip("accelerate")

    config = _one_row_dataset_config(tmp_path)
    prepared = sft.prepare_run(_write_run_config(tmp_path, config))
    tiny = _tiny_gemma3([*prepared.inputs.train_rows, *prepared.inputs.val_rows])
    if bf16:
        tiny.model.to(torch.bfloat16)
    model = peft.get_peft_model(
        tiny.model,
        peft.LoraConfig(
            r=config.lora.r,
            lora_alpha=config.lora.alpha,
            lora_dropout=0.0,
            target_modules=sft.gemma3_text_lora_regex(config.lora.target_modules),
            # PEFT starts lora_B at zero, which zeroes the adapter's output and every lora_A gradient
            init_lora_weights=False,
        ),
    )
    train_examples, val_examples = sft.build_dataset_examples(
        prepared.inputs.train_rows,
        prepared.inputs.val_rows,
        lambda text: tiny.tokenizer.encode(text, add_special_tokens=False),
        data=config.data,
        eos_token_id=tiny.tokenizer.eos_token_id,
        bos_token_id=tiny.tokenizer.bos_token_id,
    )
    batch = sft._collate_completion_only([*train_examples, *val_examples], tiny.tokenizer.pad_token_id)
    training_args = transformers.TrainingArguments(
        output_dir=str(tmp_path / "checkpoints"), use_cpu=True, bf16=bf16, report_to="none"
    )
    trainer = sft.completion_only_trainer_class()(model=model, args=training_args)
    trainer.accelerator.prepare_model(model)
    return trainer, batch


@pytest.mark.parametrize("accumulated_batches", [None, 2])
@pytest.mark.parametrize("bf16", [False, True])
def test_masked_lm_head_loss_projects_only_completion_positions_and_is_the_stock_loss(
    tmp_path: Path, bf16: bool, accumulated_batches: int | None
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    from peft.helpers import disable_input_dtype_casting

    trainer, batch = _completion_only_trainer_and_batch(tmp_path, bf16=bf16)
    model = trainer.model
    lora_weights = {name: weight for name, weight in model.named_parameters() if weight.requires_grad}
    batch_size, sequence_length = batch["labels"].shape
    completion_positions = int((batch["labels"][:, 1:] != sft_utils.IGNORE_INDEX).sum())
    # the Trainer counts the completion tokens of every batch an optimizer step accumulates
    num_items_in_batch = None
    if accumulated_batches is not None:
        num_items_in_batch = torch.tensor(accumulated_batches * completion_positions)
    lm_head = model.get_base_model().lm_head
    lm_head_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def record_shapes(module: Any, positional: tuple[Any, ...], logits: Any) -> None:
        [hidden_states] = positional
        lm_head_shapes.append((tuple(hidden_states.shape), tuple(logits.shape)))

    lm_head.register_forward_hook(record_shapes)

    def loss_and_lora_gradients(compute_loss: Callable[..., Any]) -> tuple[Any, dict[str, Any]]:
        model.zero_grad()
        loss = compute_loss(model, dict(batch), num_items_in_batch=num_items_in_batch)
        loss.backward()
        return loss.detach(), {name: weight.grad.clone() for name, weight in lora_weights.items()}

    # a bf16 run trains with the LoRA input cast off, which only autocast makes fit the float32 LoRA weights
    with disable_input_dtype_casting(model, active=bf16):
        stock_loss, stock_gradients = loss_and_lora_gradients(
            functools.partial(transformers.Trainer.compute_loss, trainer)
        )
        masked_loss, masked_gradients = loss_and_lora_gradients(trainer.compute_loss)

    # the stock loss projects every position, and the masked one neither a prompt nor a padding position
    assert 0 < completion_positions < batch_size * sequence_length
    assert lm_head_shapes == [
        ((batch_size, sequence_length, lm_head.in_features), (batch_size, sequence_length, lm_head.out_features)),
        ((completion_positions, lm_head.in_features), (completion_positions, lm_head.out_features)),
    ]
    assert masked_loss.dtype == torch.float32
    # the same sums in another order: float32 rounding is all that may differ
    torch.testing.assert_close(masked_loss, stock_loss, rtol=1e-5, atol=0)
    for name, stock_gradient in stock_gradients.items():
        assert stock_gradient.any(), name
        assert masked_gradients[name].dtype == torch.float32
        torch.testing.assert_close(masked_gradients[name], stock_gradient, rtol=1e-5, atol=1e-7, msg=name)


def test_masked_lm_head_loss_leaves_evaluation_and_a_batch_without_labels_to_the_stock_loss(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    trainer, batch = _completion_only_trainer_and_batch(tmp_path, bf16=False)
    model = trainer.model
    stock_compute_loss = functools.partial(transformers.Trainer.compute_loss, trainer)
    batch_size, sequence_length = batch["labels"].shape

    # an evaluation step takes the logits of every position with the loss
    with torch.no_grad():
        loss, outputs = trainer.compute_loss(model, dict(batch), return_outputs=True)
        stock_loss, stock_outputs = stock_compute_loss(model, dict(batch), return_outputs=True)
    assert outputs.logits.shape == (batch_size, sequence_length, len(model.get_base_model().lm_head.weight))
    assert torch.equal(outputs.logits, stock_outputs.logits)
    assert torch.equal(loss, stock_loss)

    # a batch without one completion token adds nothing to the step its neighbours' tokens are counted in
    unlabelled = {**batch, "labels": torch.full_like(batch["labels"], sft_utils.IGNORE_INDEX)}
    tokens_of_other_batches = torch.tensor(7)
    model.zero_grad()
    loss = trainer.compute_loss(model, dict(unlabelled), num_items_in_batch=tokens_of_other_batches)
    loss.backward()
    assert torch.equal(loss, stock_compute_loss(model, dict(unlabelled), num_items_in_batch=tokens_of_other_batches))
    assert loss.item() == 0.0
    assert not any(weight.grad.any() for weight in model.parameters() if weight.requires_grad)
    # and alone it has no mean, as in the stock loss
    assert torch.isnan(trainer.compute_loss(model, dict(unlabelled)))
    assert torch.isnan(stock_compute_loss(model, dict(unlabelled)))
