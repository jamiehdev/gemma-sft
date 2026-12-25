from __future__ import annotations

import copy
import math
import re
import tomllib
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta, timezone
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
        "data": {
            "train_path": "data/train.jsonl",
            "val_path": "data/val.jsonl",
            "max_seq_len": 512,
            "min_words": 150,
            "max_words": 300,
            "max_date": "2021-12-31",
        },
        "lora": {"r": 8, "alpha": 16, "dropout": 0.1, "target_modules": ["q_proj", "down_proj"]},
        "training": {
            "epochs": 3,
            "learning_rate": 1e-5,
            "batch_size": 2,
            "grad_accum": 4,
            "eval_batch_size": 1,
            "activation_checkpointing": False,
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
        (
            lambda raw: raw["training"].pop("activation_checkpointing"),
            "missing required key(s): training.activation_checkpointing",
        ),
        (lambda raw: raw["run"].pop("seed"), "missing required key(s): run.seed"),
        (lambda raw: raw["model"].pop("base_model"), "missing required key(s): model.base_model"),
        (lambda raw: raw["data"].pop("min_words"), "missing required key(s): data.min_words"),
        (lambda raw: raw["data"].pop("max_words"), "missing required key(s): data.max_words"),
        (lambda raw: raw["data"].pop("max_date"), "missing required key(s): data.max_date"),
        (lambda raw: raw["data"].update(min_date="2019-01-01"), "unknown key(s): data.min_date"),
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
        ("data", "min_words", 0),
        ("data", "min_words", True),
        ("data", "min_words", 150.0),
        ("data", "min_words", "150"),
        # above the max_words of 300
        ("data", "min_words", 301),
        ("data", "max_words", 0),
        ("data", "max_words", -300),
        ("data", "max_words", False),
        ("data", "max_date", ""),
        ("data", "max_date", "2021-02-30"),
        ("data", "max_date", "2021-13-01"),
        ("data", "max_date", "2021-1-5"),
        ("data", "max_date", "20211231"),
        ("data", "max_date", "31-12-2021"),
        ("data", "max_date", " 2021-12-31"),
        ("data", "max_date", "2021-12-31T00:00:00"),
        ("data", "max_date", datetime(2021, 12, 31, tzinfo=UTC)),
        ("data", "max_date", True),
        ("data", "max_date", 20211231),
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
        ("training", "eval_batch_size", 0),
        ("training", "eval_batch_size", 1.5),
        ("training", "activation_checkpointing", 1),
        ("training", "activation_checkpointing", 0),
        ("training", "activation_checkpointing", "false"),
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


def test_word_limits_may_be_equal_and_are_compared_only_when_each_is_valid() -> None:
    raw = _raw_config()
    raw["data"].update(min_words=200, max_words=200)
    config = train_config.validate_train_config(raw)
    assert (config.data.min_words, config.data.max_words) == (200, 200)

    raw["data"].update(min_words=201)
    with pytest.raises(train_config.ConfigError) as excinfo:
        train_config.validate_train_config(raw)
    assert "data.min_words: must be <= data.max_words, got 201 > 200" in str(excinfo.value)

    raw["data"].update(max_words=0)
    with pytest.raises(train_config.ConfigError) as excinfo:
        train_config.validate_train_config(raw)
    assert "data.max_words: must be > 0, got 0" in str(excinfo.value)
    assert "data.min_words" not in str(excinfo.value)


def test_default_run_config_with_its_smaller_gpu_settings_is_the_same_run_in_smaller_batches(tmp_path: Path) -> None:
    default_config = train_config.load_train_config(DEFAULT_CONFIG_PATH)
    smaller_gpu_text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    # the settings the default config's own comment gives for a smaller GPU
    for setting_line in ("batch_size = 1", "grad_accum = 8", "activation_checkpointing = true"):
        key = setting_line.partition(" = ")[0]
        smaller_gpu_text, replaced_lines = re.subn(rf"(?m)^{key} = .*$", setting_line, smaller_gpu_text)
        assert replaced_lines == 1
    config_path = tmp_path / "smaller_gpu.toml"
    config_path.write_text(smaller_gpu_text, encoding="utf-8")

    config = train_config.load_train_config(config_path)

    assert config == replace(
        default_config,
        training=replace(default_config.training, batch_size=1, grad_accum=8, activation_checkpointing=True),
    )
    default_examples_per_step = default_config.training.batch_size * default_config.training.grad_accum
    assert config.training.batch_size * config.training.grad_accum == default_examples_per_step


@pytest.mark.parametrize("max_date_line", ['max_date = "2020-02-29"', "max_date = 2020-02-29"])
def test_max_date_written_as_a_string_or_a_toml_date_is_the_same_config(tmp_path: Path, max_date_line: str) -> None:
    expected = train_config.validate_train_config(_raw_config_with("data", "max_date", "2020-02-29"))
    config_path = tmp_path / "run.toml"
    config_path.write_text(
        train_config.dumps_toml(expected).replace('max_date = "2020-02-29"', max_date_line), encoding="utf-8"
    )

    config = train_config.load_train_config(config_path)

    assert config.data.max_date == "2020-02-29"
    assert config == expected
    assert config == train_config.validate_train_config(_raw_config_with("data", "max_date", date(2020, 2, 29)))


@pytest.mark.parametrize(
    ("max_date_line", "named"),
    [
        ("max_date = 2021-12-31T00:00:00", "data.max_date: must be a YYYY-MM-DD date, got datetime"),
        ("max_date = 2021-12-31T00:00:00Z", "data.max_date: must be a YYYY-MM-DD date, got datetime"),
        ("max_date = 2021-02-30", "run.toml is not valid TOML"),
        ('max_date = "2021-02-30"', "data.max_date: must be a real calendar date, got '2021-02-30'"),
        ("max_date = true", "data.max_date: must be a YYYY-MM-DD date, got bool True"),
        ('max_date = ""', "data.max_date: must be a YYYY-MM-DD date, got str ''"),
    ],
)
def test_run_file_with_an_invalid_max_date_is_rejected(tmp_path: Path, max_date_line: str, named: str) -> None:
    valid_text = train_config.dumps_toml(train_config.validate_train_config(_raw_config()))
    config_path = tmp_path / "run.toml"
    config_path.write_text(valid_text.replace('max_date = "2021-12-31"', max_date_line), encoding="utf-8")
    with pytest.raises(train_config.ConfigError) as excinfo:
        train_config.load_train_config(config_path)
    assert named in str(excinfo.value)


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
        ("data", "min_words", 151),
        ("data", "max_words", 299),
        ("data", "max_date", "2021-12-30"),
        ("lora", "target_modules", ["q_proj"]),
        ("training", "learning_rate", 2e-5),
        ("training", "lr_scheduler_type", "cosine"),
    ]:
        changed = train_config.validate_train_config(_raw_config_with(section, key, value))
        changed_hashes.add(train_config.compute_config_hash(changed))
    assert base_hash not in changed_hashes
    assert len(changed_hashes) == 9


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


@pytest.mark.parametrize(("activation_checkpointing", "saved_line"), [(True, "true"), (False, "false")])
def test_activation_checkpointing_is_saved_as_a_toml_boolean_and_changes_the_config_hash(
    tmp_path: Path, activation_checkpointing: bool, saved_line: str
) -> None:
    config = train_config.validate_train_config(
        _raw_config_with("training", "activation_checkpointing", activation_checkpointing)
    )
    other = train_config.validate_train_config(
        _raw_config_with("training", "activation_checkpointing", not activation_checkpointing)
    )
    config_path = tmp_path / "run.toml"
    config_path.write_text(train_config.dumps_toml(config), encoding="utf-8")

    assert f"activation_checkpointing = {saved_line}" in config_path.read_text(encoding="utf-8").splitlines()
    reloaded = train_config.load_train_config(config_path)
    assert reloaded.training.activation_checkpointing is activation_checkpointing
    assert train_config.compute_config_hash(reloaded) == train_config.compute_config_hash(config)
    # a run with checkpointing and one without are different runs
    assert train_config.compute_config_hash(other) != train_config.compute_config_hash(config)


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
    # 07:06:07.000089 at UTC+2
    started_at = datetime(2026, 3, 4, 7, 6, 7, 89, tzinfo=timezone(timedelta(hours=2)))
    run_id = train_config.make_run_id("unit-run", "abcdef0123456789", started_at)
    assert re.fullmatch(r"unit-run-20260304T050607000089Z-abcdef01-[0-9a-f]{8}", run_id) is not None
    # one plain directory name, so it can key the run's storage
    assert sft_utils.validate_run_name(run_id) == run_id
    assert train_config.is_run_id(run_id, "unit-run")
    # a run id belongs to one run name, and "." in a run name is no wildcard
    assert not train_config.is_run_id(run_id, "unit")
    assert not train_config.is_run_id(run_id, "unit.run")


def test_run_ids_of_one_run_name_sort_by_launch_time_to_the_microsecond() -> None:
    first_launch = datetime(2026, 3, 4, 5, 6, 7, 999_999, tzinfo=UTC)
    # two launches are read off clocks in other zones: the order is that of the instants, not of the readings
    launches = [
        first_launch.astimezone(timezone(timedelta(hours=9))),
        first_launch + timedelta(microseconds=1),
        (first_launch + timedelta(microseconds=2)).astimezone(timezone(timedelta(hours=-8))),
        first_launch + timedelta(seconds=1),
        first_launch + timedelta(days=300),
    ]
    # each later launch has a config hash that sorts before the earlier one's
    config_hashes = ["ffffffff", "dddddddd", "bbbbbbbb", "99999999", "00000000"]

    run_ids = [
        train_config.make_run_id("unit-run", config_hash, started_at)
        for config_hash, started_at in zip(config_hashes, launches, strict=True)
    ]

    assert sorted(run_ids) == run_ids
    assert len(set(run_ids)) == len(run_ids)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "unit-run",
        # to the second only: it would sort after every launch of that second
        "unit-run-20260304T050607Z-abcdef01-0a1b2c3d",
        "unit-run-20260304T050607000089-abcdef01-0a1b2c3d",
        "unit-run-20260304T050607000089Z-abcdef01",
        "unit-run-20260304T050607000089Z-ABCDEF01-0a1b2c3d",
        "unit-run-20260304T050607000089Z-abcdef01-0a1b2c3d\n",
        "unit-run-20260304T05060700008\u0669Z-abcdef01-0a1b2c3d",
        "unit-run-20260304T050607000089Z-abcdef01-0a1b2c3d/adapter",
        "../unit-run-20260304T050607000089Z-abcdef01-0a1b2c3d",
        "other-run-20260304T050607000089Z-abcdef01-0a1b2c3d",
        None,
        20260304,
    ],
)
def test_only_the_shape_make_run_id_mints_is_a_run_id(value: Any) -> None:
    assert not train_config.is_run_id(value, "unit-run")


def test_run_id_with_its_start_to_the_second_is_read_and_is_not_one_a_run_gets() -> None:
    to_the_second = "unit-run-20260304T120000Z-abcdef01-0a1b2c3d"
    assert train_config.is_second_resolution_run_id(to_the_second, "unit-run")
    assert not train_config.is_run_id(to_the_second, "unit-run")

    minted = train_config.make_run_id("unit-run", "abcdef0123456789", datetime(2026, 3, 4, 12, tzinfo=UTC))
    assert train_config.is_run_id(minted, "unit-run")
    assert not train_config.is_second_resolution_run_id(minted, "unit-run")


def test_launch_order_counts_a_start_to_the_second_as_the_first_microsecond_of_that_second() -> None:
    in_launch_order = [
        "unit-run-20260304T115959999999Z-ffffffff-ffffffff",
        "unit-run-20260304T120000Z-99999999-99999999",
        "unit-run-20260304T120000000001Z-00000000-00000000",
        "unit-run-20260304T120000999999Z-00000000-00000000",
        "unit-run-20260304T120001Z-00000000-00000000",
        "unit-run-20260304T120001000001Z-00000000-00000000",
    ]

    def launch_order(run_id: str) -> tuple[str, str, str]:
        order = train_config.run_id_launch_order(run_id, "unit-run")
        assert order is not None
        return order

    # as text, a start to the second sorts after every later microsecond of its own second
    in_text_order = sorted(in_launch_order)
    assert in_text_order != in_launch_order
    assert sorted(in_text_order, key=launch_order) == in_launch_order
    assert len({launch_order(run_id) for run_id in in_launch_order}) == len(in_launch_order)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "unit-run",
        # to the minute, and to the millisecond
        "unit-run-20260304T0506Z-abcdef01-0a1b2c3d",
        "unit-run-20260304T050607000Z-abcdef01-0a1b2c3d",
        "unit-run-20260304T050607-abcdef01-0a1b2c3d",
        "unit-run-20260304T050607Z-abcdef01",
        "unit-run-20260304T050607Z-ABCDEF01-0a1b2c3d",
        "unit-run-20260304T050607Z-abcdef01-0a1b2c3d\n",
        "unit-run-20260304T05060\u0667Z-abcdef01-0a1b2c3d",
        "unit-run-20260304T050607Z-abcdef01-0a1b2c3d/adapter",
        "../unit-run-20260304T050607Z-abcdef01-0a1b2c3d",
        "other-run-20260304T050607Z-abcdef01-0a1b2c3d",
        None,
        20260304,
    ],
)
def test_what_is_not_a_run_id_of_the_run_name_has_no_launch_order(value: Any) -> None:
    assert train_config.run_id_launch_order(value, "unit-run") is None
    assert not train_config.is_second_resolution_run_id(value, "unit-run")


def _identity(run_id: str) -> train_config.RunIdentity:
    return train_config.RunIdentity(
        run_id=run_id, run_name="unit-run", config_hash="c" * 64, data_hash="d" * 64, seed=7
    )


def _raw_config_without_post_limits() -> dict[str, Any]:
    raw = _raw_config()
    for key in train_config.EARLIER_DATA_LIMITS:
        del raw["data"][key]
    return raw


def test_earlier_resolved_config_has_no_post_limits_and_no_config_that_trains_may_lack_them() -> None:
    saved_config = _raw_config_without_post_limits()
    identity = _identity("unit-run-20260304T050607Z-abcdef01-0a1b2c3d")

    rendered = train_config.render_earlier_resolved_config(saved_config, identity)

    assert tomllib.loads(rendered) == saved_config
    # but for the limits, it is the file a run saves now
    with_limits = copy.deepcopy(saved_config)
    with_limits["data"].update(train_config.EARLIER_DATA_LIMITS)
    saved_now = train_config.render_resolved_config(train_config.validate_train_config(with_limits), identity)
    limit_lines = [f"{key} = " for key in train_config.EARLIER_DATA_LIMITS]
    assert rendered.splitlines() == [line for line in saved_now.splitlines() if not line.startswith(tuple(limit_lines))]
    # reading the saved config left it as it was, and the loader of a config that trains still refuses it
    assert saved_config == _raw_config_without_post_limits()
    with pytest.raises(train_config.ConfigError, match="min_words"):
        train_config.validate_train_config(saved_config)


def test_earlier_resolved_config_keeps_the_post_limits_a_saved_config_has() -> None:
    identity = _identity("unit-run-20260304T050607Z-abcdef01-0a1b2c3d")
    config = train_config.validate_train_config(_raw_config())

    rendered = train_config.render_earlier_resolved_config(_raw_config(), identity)

    assert rendered == train_config.render_resolved_config(config, identity)


def _without_data_table(raw: dict[str, Any]) -> None:
    del raw["data"]


def _with_data_that_is_no_table(raw: dict[str, Any]) -> None:
    raw["data"] = "data/train.jsonl"


def _with_unknown_data_key(raw: dict[str, Any]) -> None:
    raw["data"]["max_posts"] = 10


def _with_invalid_sequence_length(raw: dict[str, Any]) -> None:
    raw["data"]["max_seq_len"] = 0


def _with_more_words_than_the_earlier_maximum(raw: dict[str, Any]) -> None:
    raw["data"]["min_words"] = train_config.EARLIER_DATA_LIMITS["max_words"] + 1


def _with_invalid_cutoff_date(raw: dict[str, Any]) -> None:
    raw["data"]["max_date"] = "2021-13-01"


def _without_base_model(raw: dict[str, Any]) -> None:
    del raw["model"]["base_model"]


@pytest.mark.parametrize(
    "mutate",
    [
        _without_data_table,
        _with_data_that_is_no_table,
        _with_unknown_data_key,
        _with_invalid_sequence_length,
        _with_more_words_than_the_earlier_maximum,
        _with_invalid_cutoff_date,
        _without_base_model,
    ],
)
def test_earlier_resolved_config_refuses_a_saved_config_that_is_invalid_in_any_other_way(mutate: Any) -> None:
    saved_config = _raw_config_without_post_limits()
    mutate(saved_config)
    with pytest.raises(train_config.ConfigError):
        train_config.render_earlier_resolved_config(
            saved_config, _identity("unit-run-20260304T050607Z-abcdef01-0a1b2c3d")
        )


def _raw_config_without_eval_batch_size() -> dict[str, Any]:
    raw = _raw_config()
    del raw["training"]["eval_batch_size"]
    return raw


def test_saved_resolved_config_lacks_the_eval_batch_size_its_run_saved_none_of_and_no_config_that_trains_may() -> None:
    saved_config = _raw_config_without_eval_batch_size()
    identity = _identity("unit-run-20260304T050607123456Z-abcdef01-0a1b2c3d")

    rendered = train_config.render_saved_resolved_config(saved_config, identity)

    assert tomllib.loads(rendered) == saved_config
    # but for the key, it is the file a run saves now
    saved_now = train_config.render_resolved_config(train_config.validate_train_config(_raw_config()), identity)
    assert train_config.render_saved_resolved_config(_raw_config(), identity) == saved_now
    assert rendered.splitlines() == [line for line in saved_now.splitlines() if not line.startswith("eval_batch_size")]
    # reading the saved config left it as it was, and the loader of a config that trains still refuses it
    assert saved_config == _raw_config_without_eval_batch_size()
    with pytest.raises(train_config.ConfigError, match=r"missing required key\(s\): training\.eval_batch_size"):
        train_config.validate_train_config(saved_config)


def _raw_config_without_training_keys(*keys: str) -> dict[str, Any]:
    raw = _raw_config()
    for key in keys:
        del raw["training"][key]
    return raw


@pytest.mark.parametrize(
    "absent_keys",
    [
        # saved after [training] had `eval_batch_size`, and before it had `activation_checkpointing`
        ("activation_checkpointing",),
        # saved before it had either
        ("eval_batch_size", "activation_checkpointing"),
    ],
)
def test_saved_resolved_config_lacks_the_activation_checkpointing_its_run_saved_none_of_and_no_config_that_trains_may(
    absent_keys: tuple[str, ...],
) -> None:
    saved_config = _raw_config_without_training_keys(*absent_keys)
    identity = _identity("unit-run-20260304T050607123456Z-abcdef01-0a1b2c3d")

    rendered = train_config.render_saved_resolved_config(saved_config, identity)

    assert tomllib.loads(rendered) == saved_config
    # but for the keys, it is the file a run saves now
    saved_now = train_config.render_resolved_config(train_config.validate_train_config(_raw_config()), identity)
    assert rendered.splitlines() == [line for line in saved_now.splitlines() if not line.startswith(absent_keys)]
    # reading the saved config left it as it was, and the loader of a config that trains still refuses it
    assert saved_config == _raw_config_without_training_keys(*absent_keys)
    with pytest.raises(
        train_config.ConfigError, match=r"missing required key\(s\): .*training\.activation_checkpointing"
    ):
        train_config.validate_train_config(saved_config)


def test_earlier_resolved_config_also_lacks_the_training_keys_its_run_saved_none_of() -> None:
    saved_config = _raw_config_without_post_limits()
    for key in ("eval_batch_size", "activation_checkpointing"):
        del saved_config["training"][key]
    identity = _identity("unit-run-20260304T050607Z-abcdef01-0a1b2c3d")

    rendered = train_config.render_earlier_resolved_config(saved_config, identity)

    assert tomllib.loads(rendered) == saved_config


def _with_activation_checkpointing_that_is_no_boolean(raw: dict[str, Any]) -> None:
    raw["training"]["activation_checkpointing"] = 1


def _with_invalid_batch_size(raw: dict[str, Any]) -> None:
    raw["training"]["batch_size"] = 0


def _without_batch_size(raw: dict[str, Any]) -> None:
    del raw["training"]["batch_size"]


def _without_post_limits(raw: dict[str, Any]) -> None:
    for key in train_config.EARLIER_DATA_LIMITS:
        del raw["data"][key]


@pytest.mark.parametrize(
    "mutate",
    [
        _with_invalid_batch_size,
        _without_batch_size,
        _without_post_limits,
        _with_unknown_data_key,
        _without_base_model,
        _with_activation_checkpointing_that_is_no_boolean,
    ],
)
def test_saved_resolved_config_refuses_a_saved_config_that_is_invalid_but_for_the_absent_eval_batch_size(
    mutate: Any,
) -> None:
    saved_config = _raw_config_without_eval_batch_size()
    mutate(saved_config)
    with pytest.raises(train_config.ConfigError):
        train_config.render_saved_resolved_config(
            saved_config, _identity("unit-run-20260304T050607123456Z-abcdef01-0a1b2c3d")
        )


def test_launches_of_one_config_in_the_same_microsecond_get_distinct_run_ids() -> None:
    started_at = datetime(2026, 3, 4, 5, 6, 7, 89, tzinfo=UTC)
    run_ids = {train_config.make_run_id("unit-run", "abcdef0123456789", started_at) for _ in range(64)}
    assert len(run_ids) == 64

    config = train_config.validate_train_config(_raw_config())
    train_rows, val_rows = [_row("a", "one")], [_row("b", "two")]
    first = train_config.identify_run(config, train_rows, val_rows)
    second = train_config.identify_run(config, train_rows, val_rows)
    # a rerun is the same config and data, and still a different execution
    assert (first.config_hash, first.data_hash) == (second.config_hash, second.data_hash)
    assert first.run_id != second.run_id
