from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import asdict, replace
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from scripts import generate
from scripts.common import build_zero_shot_prompt
from train import run_metrics, sft_utils, train_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "gemma3_12b_lora.toml"
GEMMA3_TOKENIZER_ID = "mlx-community/gemma-3-12b-pt-4bit-text"
CANONICAL_PROMPT = build_zero_shot_prompt("- ship fix")
RUN_1_ID = "run-1-20260304T050607Z-abcdef01-0a1b2c3d"
RUN_1_RERUN_ID = "run-1-20260304T050607Z-abcdef01-4e5f6a7b"
RUN_1_ADAPTER_DIR = f"runs/run-1/{RUN_1_ID}/adapter"


@pytest.fixture
def train_app() -> ModuleType:
    pytest.importorskip("modal")
    from train import modal_train_gemma12b

    return modal_train_gemma12b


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
    assert sft_utils.validate_dataset(train_rows, val_rows) == []


def test_validate_dataset_rejects_date_after_cutoff() -> None:
    train_rows = [_make_row("tr-late", date_str="2022-01-01", word_count=200, prefix="alpha")]
    val_rows = [_make_row("va-1", date_str="2021-05-01", word_count=200, prefix="beta")]
    errors = sft_utils.validate_dataset(train_rows, val_rows)
    assert any("2022-01-01" in err and "2021-12-31" in err for err in errors)


def test_validate_dataset_rejects_word_count_out_of_range() -> None:
    train_rows = [_make_row("tr-short", word_count=179, prefix="alpha")]
    val_rows = [_make_row("va-long", word_count=276, prefix="beta")]
    errors = sft_utils.validate_dataset(train_rows, val_rows)
    assert any("179" in err for err in errors)
    assert any("276" in err for err in errors)


def test_validate_dataset_rejects_train_val_id_and_text_overlap() -> None:
    train_rows = [_make_row("dup-id", word_count=200, prefix="same")]
    val_rows = [_make_row("dup-id", word_count=200, prefix="same")]
    errors = sft_utils.validate_dataset(train_rows, val_rows)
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


def test_modal_train_dry_run_cli(tmp_path: Path, train_app: ModuleType) -> None:
    config = _one_row_dataset_config(tmp_path)
    config = replace(config, training=replace(config.training, epochs=3, learning_rate=1e-5))
    config_path = _write_run_config(tmp_path, config)

    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "train" / "modal_train_gemma12b.py"),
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
    # the adapter is saved where only this run id writes; the run name only gets a pointer to it
    assert payload["adapter_output_path"] == f"/vol/runs/smoke-dry/{payload['run_id']}/adapter"
    assert payload["adapter_pointer_path"] == "/vol/adapters/smoke-dry/LATEST"
    assert payload["local_adapter_dir"] == str(tmp_path / "adapters" / "smoke-dry" / "peft")


@pytest.mark.parametrize(
    ("section", "bad_line", "named"),
    [
        ("training", 'optimizer = "adamw"', "unknown key(s): training.optimizer"),
        ("training", "lr = 2e-4", "unknown key(s): training.lr"),
        ("lora", None, "missing required key(s): lora.r"),
    ],
)
def test_dry_run_cli_rejects_config_with_unknown_or_missing_key(
    tmp_path: Path,
    train_app: ModuleType,
    capsys: pytest.CaptureFixture[str],
    section: str,
    bad_line: str | None,
    named: str,
) -> None:
    config_text = train_config.dumps_toml(_one_row_dataset_config(tmp_path))
    if bad_line is None:
        config_text = config_text.replace("r = 16\n", "", 1)
    else:
        config_text = config_text.replace(f"[{section}]\n", f"[{section}]\n{bad_line}\n", 1)
    config_path = tmp_path / "bad.toml"
    config_path.write_text(config_text, encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        train_app.cli_main(["--config", str(config_path), "--dry-run"])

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

    monkeypatch.setitem(sys.modules, "mlx.core", _FakeMx())
    monkeypatch.setitem(sys.modules, "mlx_lm", _FakeMlxLm())
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", _FakeSampleUtils())

    generate.load_mlx_engine("mlx-community/gemma-3-12b-pt-4bit-text")
    generate.load_mlx_engine("mlx-community/gemma-3-12b-pt-4bit-text", adapter_path="/tmp/adapter")

    assert calls == [
        (("mlx-community/gemma-3-12b-pt-4bit-text",), {}),
        (("mlx-community/gemma-3-12b-pt-4bit-text",), {"adapter_path": "/tmp/adapter"}),
    ]


def test_gemma3_regex_and_peft_to_mlx_support_both_transformers_layouts(
    train_app: ModuleType, peft_to_mlx: ModuleType
) -> None:
    target_modules = train_config.load_train_config(DEFAULT_CONFIG_PATH).lora.target_modules
    pattern = re.compile(train_app.gemma3_text_lora_regex(target_modules))
    assert pattern.match("language_model.model.layers.0.self_attn.q_proj") is not None
    assert pattern.match("model.language_model.layers.47.mlp.down_proj") is not None
    assert pattern.match("model.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj") is None
    assert pattern.match("model.multi_modal_projector.mm_input_projection_weight") is None
    for module, parent in train_config.TEXT_PROJECTION_PARENTS.items():
        assert pattern.match(f"model.language_model.layers.3.{parent}.{module}") is not None

    # only the projections the config names are adapted
    attention_only = re.compile(train_app.gemma3_text_lora_regex(("q_proj", "v_proj")))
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


def _remote_adapter(train_app: ModuleType, remote_dir: str) -> dict[str, list[bytes]]:
    return {f"{remote_dir}/{name}": [b"new-", name.encode()] for name in train_app.ADAPTER_ARTIFACT_FILES}


def _existing_local_adapter(dest: Path, train_app: ModuleType) -> None:
    """An earlier download, with a converted MLX adapter, a note and a symlink beside the adapter files."""
    converted = dest / "mlx" / "adapters.safetensors"
    converted.parent.mkdir(parents=True)
    converted.write_bytes(b"converted")
    (dest / "notes.txt").write_bytes(b"kept")
    (dest / "current-mlx").symlink_to("mlx")
    for name in train_app.ADAPTER_ARTIFACT_FILES:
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


def _save_execution_adapter(
    train_app: ModuleType, mount_path: Path, run_name: str, run_id: str, marker: bytes
) -> dict[str, bytes]:
    """What training leaves on the volume before it publishes: a checkpoints directory and the adapter files."""
    run_dir = train_app.create_execution_dir(mount_path, run_name, run_id)
    (run_dir / "checkpoints").mkdir()
    adapter_dir = mount_path / train_app.execution_adapter_dir(run_name, run_id)
    adapter_dir.mkdir()
    contents = {name: marker + name.encode() for name in train_app.ADAPTER_ARTIFACT_FILES}
    for name, content in contents.items():
        (adapter_dir / name).write_bytes(content)
    return contents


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
    assert paths == [str(dest / name) for name in train_app.ADAPTER_ARTIFACT_FILES]
    assert (dest / "adapter_model.safetensors").read_bytes() == b"abcdef"
    assert (dest / "adapter_config.json").read_bytes() == b'{"r": 16}'
    assert (dest / "metrics.json").read_bytes() == b'{"loss": 1.0}'
    assert (dest / "resolved_config.toml").read_bytes() == b'[run]\nname = "run-1"\n'
    assert (dest / "metrics.jsonl").read_bytes() == b'{"event": "train"}\n{"event": "eval"}\n'
    assert sorted(path.name for path in dest.iterdir()) == sorted(train_app.ADAPTER_ARTIFACT_FILES)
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
    for name in train_app.ADAPTER_ARTIFACT_FILES:
        (dest / name).write_bytes(b"old")

    volume = _UnmountedVolume(_remote_adapter(train_app, RUN_1_ADAPTER_DIR), interrupted=interrupted)
    with pytest.raises(OSError, match="interrupted"):
        train_app.download_adapter_from_volume(volume, RUN_1_ADAPTER_DIR, dest)

    assert {name: (dest / name).read_bytes() for name in train_app.ADAPTER_ARTIFACT_FILES} == dict.fromkeys(
        train_app.ADAPTER_ARTIFACT_FILES, b"old"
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


def test_failed_first_adapter_publication_leaves_nothing_behind(
    tmp_path: Path, train_app: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(_src: Any, _dst: Any) -> None:
        raise OSError("publish interrupted")

    # every download completes, then the one move that publishes the new directory fails
    volume = _UnmountedVolume(_remote_adapter(train_app, RUN_1_ADAPTER_DIR))
    with monkeypatch.context() as patched:
        patched.setattr(os, "rename", interrupted)
        with pytest.raises(OSError, match="publish interrupted"):
            train_app.download_adapter_from_volume(volume, RUN_1_ADAPTER_DIR, tmp_path / "peft")

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("failing_step", ["copy a directory", "copy a file", "exchange the directories"])
def test_failed_adapter_replacement_leaves_the_previous_directory_untouched(
    tmp_path: Path, train_app: ModuleType, monkeypatch: pytest.MonkeyPatch, failing_step: str
) -> None:
    dest = tmp_path / "peft"
    _existing_local_adapter(dest, train_app)
    before = _tree(dest)

    def interrupted(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("publish interrupted")

    # every download completes, then one step of the replacement fails
    volume = _UnmountedVolume(_remote_adapter(train_app, RUN_1_ADAPTER_DIR))
    with monkeypatch.context() as patched:
        if failing_step == "copy a directory":
            patched.setattr(shutil, "copytree", interrupted)
        elif failing_step == "copy a file":
            patched.setattr(shutil, "copy2", interrupted)
        else:
            patched.setattr(train_app, "_exchange_directories", interrupted)
        with pytest.raises(OSError, match="publish interrupted"):
            train_app.download_adapter_from_volume(volume, RUN_1_ADAPTER_DIR, dest)

    # the old adapter, mlx/ and everything else are exactly as they were
    assert _tree(dest) == before
    assert sorted(path.name for path in tmp_path.iterdir()) == ["peft"]


def test_adapter_redownload_replaces_the_set_and_keeps_other_files(
    tmp_path: Path, train_app: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "peft"
    _existing_local_adapter(dest, train_app)
    other_entries = {
        relative: content
        for relative, content in _tree(dest).items()
        if relative not in train_app.ADAPTER_ARTIFACT_FILES
    }
    real_moves = {"rename": os.rename, "replace": os.replace}
    complete_after_move: list[bool] = []

    def watched(move_name: str) -> Any:
        def move(src: Any, dst: Any) -> None:
            real_moves[move_name](src, dst)
            complete_after_move.append(
                all((dest / name).is_file() for name in (*train_app.ADAPTER_ARTIFACT_FILES, "mlx/adapters.safetensors"))
            )

        return move

    volume = _UnmountedVolume(_remote_adapter(train_app, RUN_1_ADAPTER_DIR))
    with monkeypatch.context() as patched:
        for move_name in real_moves:
            patched.setattr(os, move_name, watched(move_name))
        train_app.download_adapter_from_volume(volume, RUN_1_ADAPTER_DIR, dest)

    assert _tree(dest) == {
        **other_entries,
        **{name: b"new-" + name.encode() for name in train_app.ADAPTER_ARTIFACT_FILES},
    }
    assert other_entries["mlx/adapters.safetensors"] == b"converted"
    # no move ever leaves the directory missing or without its adapter and mlx/ files
    assert False not in complete_after_move
    assert sorted(path.name for path in tmp_path.iterdir()) == ["peft"]


def test_exchange_directories_swaps_both_paths_and_fails_without_moving_either(
    tmp_path: Path, train_app: ModuleType
) -> None:
    staged, published = tmp_path / "staged", tmp_path / "published"
    (staged / "mlx").mkdir(parents=True)
    (staged / "mlx" / "adapters.safetensors").write_bytes(b"new")
    published.mkdir()
    (published / "adapter_config.json").write_bytes(b"old")

    train_app._exchange_directories(staged, published)

    assert _tree(published) == {"mlx/adapters.safetensors": b"new"}
    assert _tree(staged) == {"adapter_config.json": b"old"}

    with pytest.raises(FileNotFoundError):
        train_app._exchange_directories(tmp_path / "absent", published)
    assert _tree(published) == {"mlx/adapters.safetensors": b"new"}
    assert sorted(path.name for path in tmp_path.iterdir()) == ["published", "staged"]


def _local_peft_adapter(dest: Path, train_app: ModuleType) -> None:
    """An earlier download whose weights and config the MLX converter accepts."""
    mx = pytest.importorskip("mlx.core")
    dest.mkdir()
    for name in train_app.ADAPTER_ARTIFACT_FILES:
        (dest / name).write_bytes(b"old")
    key = "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_"
    mx.save_safetensors(
        str(dest / "adapter_model.safetensors"),
        {key + "A.weight": mx.ones((2, 4)), key + "B.weight": mx.ones((4, 2))},
    )
    (dest / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4}), encoding="utf-8")


@pytest.mark.parametrize("already_converted", [False, True])
def test_conversion_finished_during_a_redownload_stays_beside_the_new_adapter(
    tmp_path: Path,
    train_app: ModuleType,
    peft_to_mlx: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    already_converted: bool,
) -> None:
    dest = tmp_path / "peft"
    _local_peft_adapter(dest, train_app)
    if already_converted:
        (dest / "mlx").mkdir()
        (dest / "mlx" / "adapters.safetensors").write_bytes(b"old")
    publish = train_app._exchange_directories
    conversions: list[dict[str, bytes | str]] = []

    def convert_then_publish(staged: Path, published: Path) -> None:
        # what lived beside the adapter is already copied; the conversion finishes before the exchange
        peft_to_mlx.convert_peft_dir_to_mlx(dest, dest / "mlx")
        conversions.append(_tree(dest / "mlx"))
        publish(staged, published)

    monkeypatch.setattr(train_app, "_exchange_directories", convert_then_publish)
    volume = _UnmountedVolume(_remote_adapter(train_app, RUN_1_ADAPTER_DIR))
    train_app.download_adapter_from_volume(volume, RUN_1_ADAPTER_DIR, dest)

    [conversion] = conversions
    assert sorted(conversion) == ["adapter_config.json", "adapters.safetensors"]
    assert conversion["adapters.safetensors"] != b"old"
    assert _tree(dest) == {
        **{f"mlx/{name}": content for name, content in conversion.items()},
        **{name: b"new-" + name.encode() for name in train_app.ADAPTER_ARTIFACT_FILES},
    }
    assert sorted(path.name for path in tmp_path.iterdir()) == ["peft"]


def test_redownload_waits_for_a_conversion_that_is_writing_inside_the_adapter_directory(
    tmp_path: Path, train_app: ModuleType, peft_to_mlx: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "peft"
    _local_peft_adapter(dest, train_app)
    volume = _UnmountedVolume(_remote_adapter(train_app, RUN_1_ADAPTER_DIR))
    save_weights = peft_to_mlx.mx.save_safetensors
    finished_mid_conversion: list[bool] = []

    with ThreadPoolExecutor(max_workers=1) as executor:
        downloads = []

        def save_while_a_download_arrives(path: str, weights: Any) -> None:
            # the conversion has read the adapter and written none of its two files yet
            download = executor.submit(train_app.download_adapter_from_volume, volume, RUN_1_ADAPTER_DIR, dest)
            downloads.append(download)
            finished, _ = wait([download], timeout=0.2)
            finished_mid_conversion.append(bool(finished))
            save_weights(path, weights)

        monkeypatch.setattr(peft_to_mlx.mx, "save_safetensors", save_while_a_download_arrives)
        peft_to_mlx.convert_peft_dir_to_mlx(dest, dest / "mlx")
        [download] = downloads
        download.result()

    assert finished_mid_conversion == [False]
    assert sorted(_tree(dest / "mlx")) == ["adapter_config.json", "adapters.safetensors"]
    assert {name: (dest / name).read_bytes() for name in train_app.ADAPTER_ARTIFACT_FILES} == {
        name: b"new-" + name.encode() for name in train_app.ADAPTER_ARTIFACT_FILES
    }
    assert sorted(path.name for path in tmp_path.iterdir()) == ["peft"]


def test_entry_that_cannot_be_moved_beside_the_new_adapter_is_not_deleted(
    tmp_path: Path, train_app: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "peft"
    _existing_local_adapter(dest, train_app)
    publish = train_app._exchange_directories

    def write_then_publish(staged: Path, published: Path) -> None:
        # a second conversion appears after the copy of what lives beside the adapter
        (dest / "mlx-8bit").mkdir()
        (dest / "mlx-8bit" / "adapters.safetensors").write_bytes(b"written during the download")
        publish(staged, published)

    def interrupted(_src: Any, _dst: Any) -> None:
        raise OSError("move interrupted")

    volume = _UnmountedVolume(_remote_adapter(train_app, RUN_1_ADAPTER_DIR))
    with monkeypatch.context() as patched:
        patched.setattr(train_app, "_exchange_directories", write_then_publish)
        patched.setattr(os, "rename", interrupted)
        with pytest.raises(OSError, match="move interrupted"):
            train_app.download_adapter_from_volume(volume, RUN_1_ADAPTER_DIR, dest)

    [previous] = [path for path in tmp_path.iterdir() if path != dest]
    assert (previous / "mlx-8bit" / "adapters.safetensors").read_bytes() == b"written during the download"
    assert (dest / "mlx" / "adapters.safetensors").read_bytes() == b"converted"


def test_overlapping_runs_of_one_name_keep_their_own_files_and_publish_only_committed_adapters(
    tmp_path: Path, train_app: ModuleType
) -> None:
    mount_path = tmp_path / "vol"
    volume = _CommittingVolume(mount_path)
    # two launches of one config in the same second: both are training before either publishes
    first_files = _save_execution_adapter(train_app, mount_path, "run-1", RUN_1_ID, b"first-")
    rerun_files = _save_execution_adapter(train_app, mount_path, "run-1", RUN_1_RERUN_ID, b"rerun-")

    first_dir = train_app.publish_adapter(volume, mount_path, "run-1", RUN_1_ID)
    rerun_dir = train_app.publish_adapter(volume, mount_path, "run-1", RUN_1_RERUN_ID)

    assert first_dir == RUN_1_ADAPTER_DIR
    assert rerun_dir == f"runs/run-1/{RUN_1_RERUN_ID}/adapter"
    assert (mount_path / "runs" / "run-1" / RUN_1_ID / "checkpoints").is_dir()
    assert (mount_path / "runs" / "run-1" / RUN_1_RERUN_ID / "checkpoints").is_dir()
    # each adapter is committed before the pointer names it, and the pointer is never half-written
    pointer = "adapters/run-1/LATEST"
    assert [commit.get(pointer) for commit in volume.commits] == [
        None,
        f"{first_dir}\n".encode(),
        f"{first_dir}\n".encode(),
        f"{rerun_dir}\n".encode(),
    ]
    assert {name: volume.commits[0][f"{first_dir}/{name}"] for name in first_files} == first_files
    assert {name: volume.commits[2][f"{rerun_dir}/{name}"] for name in rerun_files} == rerun_files
    assert sorted(path.name for path in (mount_path / "adapters" / "run-1").iterdir()) == ["LATEST"]
    # the rerun rewrote nothing of the first execution
    assert {name: volume.commits[-1][f"{first_dir}/{name}"] for name in first_files} == first_files

    # the first launch downloads its own adapter although the run name now points at the rerun
    first_identity = train_config.RunIdentity(
        run_id=RUN_1_ID, run_name="run-1", config_hash="c" * 64, data_hash="d" * 64, seed=7
    )
    dest = tmp_path / "peft"
    result = {"run_id": RUN_1_ID, "remote_adapter_dir": first_dir}
    paths = train_app.download_run_adapter(volume, result, first_identity, dest)
    assert paths == [str(dest / name) for name in train_app.ADAPTER_ARTIFACT_FILES]
    assert _tree(dest) == first_files


def test_execution_directory_is_never_reused(tmp_path: Path, train_app: ModuleType) -> None:
    run_dir = train_app.create_execution_dir(tmp_path, "run-1", RUN_1_ID)
    assert run_dir == tmp_path / "runs" / "run-1" / RUN_1_ID
    (run_dir / "checkpoints").mkdir()

    with pytest.raises(FileExistsError, match="names an earlier execution"):
        train_app.create_execution_dir(tmp_path, "run-1", RUN_1_ID)

    assert (run_dir / "checkpoints").is_dir()
    assert train_app.create_execution_dir(tmp_path, "run-1", RUN_1_RERUN_ID) == run_dir.with_name(RUN_1_RERUN_ID)


@pytest.mark.parametrize("run_id", ["", ".", "..", "../other-run", "run-1/other", "run-1\\other", ".hidden", "run-1\n"])
def test_execution_directory_rejects_a_run_id_that_is_not_one_plain_name(
    tmp_path: Path, train_app: ModuleType, run_id: str
) -> None:
    with pytest.raises(ValueError, match="run id"):
        train_app.create_execution_dir(tmp_path, "run-1", run_id)
    assert list(tmp_path.iterdir()) == []


def _finish_execution(
    train_app: ModuleType,
    volume: _CommittingVolume,
    config: train_config.TrainConfig,
    identity: train_config.RunIdentity,
) -> dict[str, Any]:
    """What a finished training run leaves on the volume, committed and published; returns the summary it returned."""
    mount_path = volume.mount_path
    train_app.create_execution_dir(mount_path, identity.run_name, identity.run_id)
    remote_adapter_dir = train_app.execution_adapter_dir(identity.run_name, identity.run_id)
    adapter_dir = mount_path / remote_adapter_dir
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
    summary = run_metrics.write_summary(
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
    train_app.publish_adapter(volume, mount_path, identity.run_name, identity.run_id)
    return summary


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

    def __init__(self, run_id: str) -> None:
        self.config = train_config.load_train_config(DEFAULT_CONFIG_PATH)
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


@pytest.mark.parametrize("superseded_by_rerun", [False, True])
def test_redelivered_training_input_returns_the_saved_summary_and_writes_nothing(
    tmp_path: Path, train_app: ModuleType, monkeypatch: pytest.MonkeyPatch, superseded_by_rerun: bool
) -> None:
    mount_path = tmp_path / "vol"
    volume = _CommittingVolume(mount_path)
    delivery = _Delivery(RUN_1_ID)
    summary = _finish_execution(train_app, volume, delivery.config, delivery.identity)
    latest_adapter_dir = summary["remote_adapter_dir"]
    if superseded_by_rerun:
        rerun = _Delivery(RUN_1_RERUN_ID)
        latest_adapter_dir = _finish_execution(train_app, volume, rerun.config, rerun.identity)["remote_adapter_dir"]
    saved = _tree(mount_path)
    versions = _file_versions(mount_path)
    commits = len(volume.commits)

    _mount(train_app, monkeypatch, volume, mount_path)
    redelivered = train_app._run_training(**delivery.inputs)

    assert redelivered == summary
    assert redelivered["run_id"] == RUN_1_ID
    assert _tree(mount_path) == saved
    assert _file_versions(mount_path) == versions
    assert len(volume.commits) == commits
    pointer_path = mount_path / train_app.latest_pointer_path(delivery.identity.run_name)
    assert pointer_path.read_text(encoding="utf-8") == f"{latest_adapter_dir}\n"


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
    ],
)
def test_redelivered_training_input_refuses_an_execution_that_did_not_finish(
    tmp_path: Path,
    train_app: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    damaged: Any,
) -> None:
    mount_path = tmp_path / "vol"
    volume = _CommittingVolume(mount_path)
    delivery = _Delivery(RUN_1_ID)
    summary = _finish_execution(train_app, volume, delivery.config, delivery.identity)
    damaged_path = mount_path / summary["remote_adapter_dir"] / filename
    content = damaged(damaged_path.read_bytes())
    if content is None:
        damaged_path.unlink()
    else:
        damaged_path.write_bytes(content)
    saved = _tree(mount_path)

    _mount(train_app, monkeypatch, volume, mount_path)
    with pytest.raises(FileExistsError, match="names an earlier execution"):
        train_app._run_training(**delivery.inputs)

    assert _tree(mount_path) == saved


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
    with pytest.raises(FileExistsError, match="names an earlier execution"):
        train_app._run_training(**other.inputs)

    assert _tree(mount_path) == saved
    assert _file_versions(mount_path) == versions


@pytest.mark.parametrize("missing", ["adapter_model.safetensors", "metrics.json", "metrics.jsonl"])
def test_incomplete_adapter_is_neither_committed_nor_published(
    tmp_path: Path, train_app: ModuleType, missing: str
) -> None:
    mount_path = tmp_path / "vol"
    volume = _CommittingVolume(mount_path)
    _save_execution_adapter(train_app, mount_path, "run-1", RUN_1_ID, b"first-")
    train_app.publish_adapter(volume, mount_path, "run-1", RUN_1_ID)
    _save_execution_adapter(train_app, mount_path, "run-1", RUN_1_RERUN_ID, b"rerun-")
    (mount_path / "runs" / "run-1" / RUN_1_RERUN_ID / "adapter" / missing).unlink()

    with pytest.raises(FileNotFoundError, match=missing):
        train_app.publish_adapter(volume, mount_path, "run-1", RUN_1_RERUN_ID)

    assert len(volume.commits) == 2
    # the run name still selects the last complete adapter
    assert (mount_path / "adapters" / "run-1" / "LATEST").read_text(encoding="utf-8") == f"{RUN_1_ADAPTER_DIR}\n"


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


def test_gpu_image_and_modal_extra_install_the_same_locked_transformers_release() -> None:
    transformers_pin = "transformers==5.27.1"
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((PROJECT_ROOT / "uv.lock").read_text(encoding="utf-8"))
    # parsed, not imported: importing the module already needs the extra under test
    tree = ast.parse((PROJECT_ROOT / "train" / "modal_train_gemma12b.py").read_text(encoding="utf-8"))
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


def test_build_training_arguments_constructs_with_installed_transformers(
    tmp_path: Path, train_app: ModuleType
) -> None:
    pytest.importorskip("transformers")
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
    args = train_app.build_training_arguments(config, str(tmp_path))
    assert args.get_warmup_steps(200) == 20
    assert args.learning_rate == 1e-5
    assert args.num_train_epochs == 3
    assert args.per_device_train_batch_size == 2
    assert args.per_device_eval_batch_size == 2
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
    tmp_path: Path, train_app: ModuleType, scheduler: str, learning_rate: float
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
        train_app.prepare_run(_write_run_config(tmp_path, config), gpu="A100-80GB")


@pytest.mark.parametrize("learning_rate", [2e-4, 1e-7, 1e-8])
def test_trainer_builds_every_supported_scheduler_at_any_learning_rate(
    tmp_path: Path, train_app: ModuleType, learning_rate: float
) -> None:
    # runs where the train dependency group is installed: TrainingArguments needs accelerate beside torch
    torch = pytest.importorskip("torch")
    pytest.importorskip("accelerate")
    from transformers import get_scheduler

    default_config = train_config.load_train_config(DEFAULT_CONFIG_PATH)
    total_steps = 160
    for scheduler in train_config.SUPPORTED_LR_SCHEDULERS:
        config = replace(
            default_config,
            training=replace(default_config.training, lr_scheduler_type=scheduler, learning_rate=learning_rate),
        )
        args = train_app.build_training_arguments(config, str(tmp_path))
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
def test_run_name_validation_rejects_names_inference_cannot_resolve(
    tmp_path: Path, train_app: ModuleType, name: str
) -> None:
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
        train_app.prepare_run(_write_run_config(tmp_path, config), gpu="A100-80GB")


@pytest.mark.parametrize("name", ["baseline-01", "gemma3-12b-sft", "lr2e-4_r16.v2", "r" * 128])
def test_run_name_validation_accepts_plain_names(name: str) -> None:
    assert sft_utils.validate_run_name(name) == name


@pytest.mark.parametrize("leading", ["\n", " ", "\t"])
def test_validate_split_rows_rejects_leading_whitespace_boundary_merge(leading: str) -> None:
    row = _make_row("tr-nl", word_count=190, prefix="word")
    row["completion_text"] = leading + row["completion_text"]
    errors = sft_utils.validate_split_rows([row], split_name="train")
    assert any("must not start with whitespace" in err for err in errors)


@pytest.mark.parametrize("notes", ["- ship fix", "line one\nline two", "a\n\nPost:\nb"])
def test_validate_split_rows_accepts_inference_zero_shot_prompt(notes: str) -> None:
    row = _make_row("tr-ok", word_count=190, prompt_text=build_zero_shot_prompt(notes))
    assert sft_utils.validate_split_rows([row], split_name="train") == []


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
    errors = sft_utils.validate_split_rows([row], split_name="train")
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
    errors = sft_utils.validate_dataset([train_row], [val_row])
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


def test_dry_run_with_real_tokenizer_accepts_supplied_dataset(tmp_path: Path, train_app: ModuleType) -> None:
    _cached_gemma3_tokenizer()
    summary = train_app.prepare_run(
        _write_run_config(tmp_path, _one_row_dataset_config(tmp_path)),
        gpu="A100-80GB",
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
    assert sft_utils.validate_split_rows([passing_row], split_name="train") == []

    failing_row = _make_row("tr-delim-bad", word_count=sft_utils.count_words(post) + 2)
    failing_row["completion_text"] = completion
    errors = sft_utils.validate_split_rows([failing_row], split_name="train")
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
