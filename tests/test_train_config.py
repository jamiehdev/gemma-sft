from __future__ import annotations

import copy
import math
import re
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from train import sft_utils, train_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "gemma3_12b_lora.toml"


def _raw_config() -> dict[str, Any]:
    return {
        "run": {"name": "unit-run", "seed": 7, "output_dir": "adapters/unit-run"},
        "model": {"base_model": "org/base-model"},
        "data": {"train_path": "data/train.jsonl", "val_path": "data/val.jsonl", "max_seq_len": 512},
        "lora": {"r": 8, "alpha": 16, "dropout": 0.1, "target_modules": ["q_proj", "down_proj"]},
        "training": {
            "epochs": 3,
            "learning_rate": 1e-5,
            "batch_size": 2,
            "grad_accum": 4,
            "warmup_ratio": 0.0,
            "weight_decay": 0.0,
            "lr_scheduler_type": "linear",
            "logging_steps": 5,
        },
    }


def _raw_config_with(section: str, key: str, value: Any) -> dict[str, Any]:
    raw = _raw_config()
    raw[section][key] = value
    return raw


def _row(row_id: str, text: str) -> dict[str, Any]:
    return {"id": row_id, "prompt_text": "Notes:\n- a\n\nPost:\n", "completion_text": text}


def test_default_run_config_resolves_paths_against_project_root_from_any_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    config = train_config.load_train_config(DEFAULT_CONFIG_PATH)
    assert train_config.project_path(config.data.train_path) == PROJECT_ROOT / "data" / "sft_train.jsonl"
    assert train_config.project_path(config.data.val_path) == PROJECT_ROOT / "data" / "sft_val.jsonl"
    assert train_config.project_path(config.run.output_dir).is_relative_to(PROJECT_ROOT)


@pytest.mark.parametrize(
    ("written", "canonical", "location"),
    [
        ("data/train.jsonl", "data/train.jsonl", "{root}/data/train.jsonl"),
        ("./data/../data/train.jsonl", "data/train.jsonl", "{root}/data/train.jsonl"),
        ("{root}/data/train.jsonl", "data/train.jsonl", "{root}/data/train.jsonl"),
        ("../elsewhere/train.jsonl", "{parent}/elsewhere/train.jsonl", "{parent}/elsewhere/train.jsonl"),
        ("/srv/sets/train.jsonl", "/srv/sets/train.jsonl", "/srv/sets/train.jsonl"),
    ],
)
def test_config_paths_have_one_canonical_form_per_location(
    tmp_path: Path, written: str, canonical: str, location: str
) -> None:
    root = tmp_path / "project"
    root.mkdir()
    placeholders = {"root": root.as_posix(), "parent": tmp_path.as_posix()}
    raw = _raw_config_with("data", "train_path", written.format(**placeholders))
    # the config file lives outside the project: its own directory never anchors a path
    config_path = tmp_path / "run.toml"
    config_path.write_text(train_config.dumps_toml(train_config.validate_train_config(raw)), encoding="utf-8")

    config = train_config.load_train_config(config_path, project_root=root)

    assert config.data.train_path == canonical.format(**placeholders)
    assert train_config.project_path(config.data.train_path, root) == Path(location.format(**placeholders))


@pytest.mark.parametrize(
    ("mutate", "named"),
    [
        (lambda raw: raw.update(extras={"note": "x"}), "unknown section(s): [extras]"),
        (lambda raw: raw.update(seed=3), "unknown section(s): [seed]"),
        (lambda raw: raw["training"].update(lr=1e-4), "unknown key(s): training.lr"),
        (lambda raw: raw["lora"].update(rank=4), "unknown key(s): lora.rank"),
        (lambda raw: raw.pop("lora"), "missing required section(s): [lora]"),
        (lambda raw: raw["training"].pop("epochs"), "missing required key(s): training.epochs"),
        (lambda raw: raw["run"].pop("seed"), "missing required key(s): run.seed"),
        (lambda raw: raw["model"].pop("base_model"), "missing required key(s): model.base_model"),
        (lambda raw: raw.update(data="data/train.jsonl"), "[data] must be a table"),
    ],
)
def test_config_rejects_unknown_and_missing_sections_and_keys(mutate: Any, named: str) -> None:
    raw = _raw_config()
    mutate(raw)
    with pytest.raises(train_config.ConfigError) as excinfo:
        train_config.validate_train_config(raw)
    assert named in str(excinfo.value)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("run", "name", "december/lr-2e4"),
        ("run", "name", ""),
        ("run", "name", 7),
        ("run", "seed", -1),
        ("run", "seed", 2**32),
        ("run", "seed", True),
        ("run", "seed", 7.0),
        ("run", "output_dir", ""),
        ("run", "output_dir", "adapters/\x00"),
        ("model", "base_model", "  "),
        ("model", "base_model", ["org/base-model"]),
        ("data", "train_path", 3),
        ("data", "val_path", ""),
        ("data", "max_seq_len", 0),
        ("data", "max_seq_len", 512.0),
        ("lora", "r", 0),
        ("lora", "r", True),
        ("lora", "r", "8"),
        ("lora", "alpha", 0),
        ("lora", "alpha", -16),
        ("lora", "dropout", -0.1),
        ("lora", "dropout", 1.0),
        ("lora", "dropout", False),
        ("lora", "dropout", math.nan),
        ("lora", "target_modules", []),
        ("lora", "target_modules", "q_proj"),
        ("lora", "target_modules", ["q_proj", 3]),
        ("lora", "target_modules", ["q_proj", "q_proj"]),
        ("lora", "target_modules", ["q_proj", "vision_proj"]),
        ("training", "epochs", 0),
        ("training", "epochs", True),
        ("training", "learning_rate", 0.0),
        ("training", "learning_rate", -1e-4),
        ("training", "learning_rate", math.inf),
        ("training", "learning_rate", math.nan),
        ("training", "learning_rate", True),
        ("training", "learning_rate", "2e-4"),
        ("training", "learning_rate", 10**400),
        ("training", "batch_size", 0),
        ("training", "grad_accum", 0),
        ("training", "warmup_ratio", -0.01),
        ("training", "warmup_ratio", 1.0),
        ("training", "weight_decay", -0.01),
        ("training", "weight_decay", -math.inf),
        ("training", "lr_scheduler_type", ""),
        ("training", "lr_scheduler_type", 1),
        ("training", "logging_steps", 0),
        ("training", "logging_steps", 1.5),
    ],
)
def test_config_rejects_wrong_types_and_out_of_range_values(section: str, key: str, value: Any) -> None:
    with pytest.raises(train_config.ConfigError) as excinfo:
        train_config.validate_train_config(_raw_config_with(section, key, value))
    assert f"{section}.{key}: " in str(excinfo.value)


@pytest.mark.parametrize(
    "scheduler",
    [
        # need lr_scheduler_kwargs the config has no key for
        "cosine_with_min_lr",
        "cosine_warmup_with_min_lr",
        "warmup_stable_decay",
        "reduce_lr_on_plateau",
        "greedy",
        "cosine_with_restarts",
        "inverse_sqrt",
        # fixed lr_end of 1e-7: Transformers rejects a learning rate at or below it
        "polynomial",
        # ignores training.warmup_ratio
        "constant",
        "Cosine",
        "not-a-scheduler",
    ],
)
@pytest.mark.parametrize("learning_rate", [2e-4, 1e-7])
def test_config_rejects_schedulers_its_training_keys_cannot_configure(
    tmp_path: Path, scheduler: str, learning_rate: float
) -> None:
    raw = _raw_config_with("training", "lr_scheduler_type", scheduler)
    raw["training"]["learning_rate"] = learning_rate
    rejection = (
        f"training.lr_scheduler_type: must be one of ['linear', 'cosine', 'constant_with_warmup'], got {scheduler!r}"
    )
    with pytest.raises(train_config.ConfigError) as excinfo:
        train_config.validate_train_config(raw)
    assert rejection in str(excinfo.value)

    # the same config written as a run file is rejected on load
    valid_text = train_config.dumps_toml(train_config.validate_train_config(_raw_config()))
    config_path = tmp_path / "run.toml"
    config_path.write_text(
        valid_text.replace('lr_scheduler_type = "linear"', f'lr_scheduler_type = "{scheduler}"').replace(
            "learning_rate = 1e-05", f"learning_rate = {learning_rate!r}"
        ),
        encoding="utf-8",
    )
    with pytest.raises(train_config.ConfigError) as excinfo:
        train_config.load_train_config(config_path)
    assert rejection in str(excinfo.value)


def test_config_reports_every_problem_at_once() -> None:
    raw = _raw_config()
    raw["lora"]["r"] = 0
    raw["training"]["mystery"] = 1
    del raw["data"]["val_path"]
    with pytest.raises(train_config.ConfigError) as excinfo:
        train_config.validate_train_config(raw, source="run.toml")
    message = str(excinfo.value)
    assert message.startswith("run.toml is invalid:")
    assert "lora.r: must be > 0, got 0" in message
    assert "unknown key(s): training.mystery" in message
    assert "missing required key(s): data.val_path" in message


def test_config_accepts_boundary_values_and_integer_spelled_floats() -> None:
    raw = _raw_config()
    raw["run"]["seed"] = 2**32 - 1
    raw["lora"]["dropout"] = 0
    raw["training"]["weight_decay"] = 0
    raw["training"]["learning_rate"] = 1
    config = train_config.validate_train_config(raw)
    assert config.run.seed == 2**32 - 1
    assert (config.lora.dropout, config.training.weight_decay, config.training.learning_rate) == (0.0, 0.0, 1.0)
    # `weight_decay = 0` and `weight_decay = 0.0` describe the same run
    raw["training"]["weight_decay"] = 0.0
    assert train_config.compute_config_hash(config) == train_config.compute_config_hash(
        train_config.validate_train_config(raw)
    )


def test_malformed_toml_is_a_config_error_naming_the_file(tmp_path: Path) -> None:
    config_path = tmp_path / "broken.toml"
    config_path.write_text("[run\nname = 'x'\n", encoding="utf-8")
    with pytest.raises(train_config.ConfigError, match="broken.toml is not valid TOML"):
        train_config.load_train_config(config_path)


def test_config_hash_changes_with_any_value_and_not_with_key_order() -> None:
    base = train_config.validate_train_config(_raw_config())
    base_hash = train_config.compute_config_hash(base)
    assert len(base_hash) == 64

    reordered = {
        section: dict(reversed(list(values.items()))) for section, values in reversed(list(_raw_config().items()))
    }
    assert train_config.compute_config_hash(train_config.validate_train_config(reordered)) == base_hash

    changed_hashes = set()
    for section, key, value in [
        ("run", "seed", 8),
        ("model", "base_model", "org/other-model"),
        ("data", "val_path", "data/other.jsonl"),
        ("lora", "target_modules", ["q_proj"]),
        ("training", "learning_rate", 2e-5),
        ("training", "lr_scheduler_type", "cosine"),
    ]:
        changed = train_config.validate_train_config(_raw_config_with(section, key, value))
        changed_hashes.add(train_config.compute_config_hash(changed))
    assert base_hash not in changed_hashes
    assert len(changed_hashes) == 6


def test_data_hash_covers_row_content_order_and_split_membership() -> None:
    first, second, held_out = _row("a", "one"), _row("b", "two"), _row("c", "three")
    base_hash = train_config.compute_data_hash([first, second], [held_out])
    assert len(base_hash) == 64

    same_rows_other_key_order = [dict(reversed(list(first.items()))), copy.deepcopy(second)]
    assert train_config.compute_data_hash(same_rows_other_key_order, [held_out]) == base_hash

    variants = [
        train_config.compute_data_hash([second, first], [held_out]),
        train_config.compute_data_hash([first], [second, held_out]),
        train_config.compute_data_hash([first, second, held_out], []),
        train_config.compute_data_hash([first, _row("b", "two!")], [held_out]),
        train_config.compute_data_hash([first, second], [_row("c", "three!")]),
    ]
    assert base_hash not in variants
    assert len(set(variants)) == len(variants)


def test_resolved_config_round_trips_through_tomllib_and_the_strict_loader(tmp_path: Path) -> None:
    raw = _raw_config()
    raw["model"]["base_model"] = 'org/"quoted"\\model-é'
    raw["data"]["train_path"] = "/srv/data sets/träin \U0001f600.jsonl"
    raw["training"]["learning_rate"] = 1e-05
    raw["training"]["weight_decay"] = 1e22
    raw["training"]["warmup_ratio"] = 0.05
    config = train_config.validate_train_config(raw)
    identity = train_config.identify_run(config, [_row("a", "one")], [_row("b", "two")], run_id="unit-run-1")

    resolved_text = train_config.render_resolved_config(config, identity)

    assert tomllib.loads(resolved_text) == train_config.config_to_dict(config)
    assert identity.config_hash in resolved_text
    assert identity.data_hash in resolved_text
    # the saved copy reruns the same job: it loads strictly and hashes to the recorded config_hash
    resolved_path = tmp_path / train_config.RESOLVED_CONFIG_FILENAME
    resolved_path.write_text(resolved_text, encoding="utf-8")
    reloaded = train_config.load_train_config(resolved_path)
    assert reloaded == config
    assert train_config.compute_config_hash(reloaded) == identity.config_hash


def test_run_identity_is_derived_from_the_config_and_rows_in_hand() -> None:
    config = train_config.validate_train_config(_raw_config())
    train_rows, val_rows = [_row("a", "one")], [_row("b", "two")]

    minted = train_config.identify_run(config, train_rows, val_rows)
    # the GPU function rebuilds the config from plain data and keeps the dispatched run id
    remote_config = train_config.validate_train_config(train_config.config_to_dict(config))
    remote = train_config.identify_run(remote_config, train_rows, val_rows, run_id=minted.run_id)

    assert remote == minted
    assert minted.run_name == "unit-run"
    assert minted.seed == 7
    assert minted.config_hash == train_config.compute_config_hash(config)
    assert minted.data_hash == train_config.compute_data_hash(train_rows, val_rows)
    assert minted.run_id.startswith("unit-run-")
    assert f"-{minted.config_hash[:8]}-" in minted.run_id


def test_run_id_names_the_run_its_utc_start_and_its_config() -> None:
    started_at = datetime(2026, 3, 4, 5, 6, 7, tzinfo=UTC)
    run_id = train_config.make_run_id("unit-run", "abcdef0123456789", started_at)
    assert re.fullmatch(r"unit-run-20260304T050607Z-abcdef01-[0-9a-f]{8}", run_id) is not None
    # one plain directory name, so it can key the run's storage
    assert sft_utils.validate_run_name(run_id) == run_id


def test_launches_of_one_config_in_the_same_second_get_distinct_run_ids() -> None:
    started_at = datetime(2026, 3, 4, 5, 6, 7, tzinfo=UTC)
    run_ids = {train_config.make_run_id("unit-run", "abcdef0123456789", started_at) for _ in range(64)}
    assert len(run_ids) == 64

    config = train_config.validate_train_config(_raw_config())
    train_rows, val_rows = [_row("a", "one")], [_row("b", "two")]
    first = train_config.identify_run(config, train_rows, val_rows)
    second = train_config.identify_run(config, train_rows, val_rows)
    # a rerun is the same config and data, and still a different execution
    assert (first.config_hash, first.data_hash) == (second.config_hash, second.data_hash)
    assert first.run_id != second.run_id
