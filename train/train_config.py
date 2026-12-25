"""One TOML file per training run: strict loader, canonical form, hashes and run identity."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import tomllib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, get_type_hints

try:
    from train import sft_utils
except ImportError:
    import sft_utils

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESOLVED_CONFIG_FILENAME = "resolved_config.toml"
# numpy/torch seeding (transformers.set_seed) accepts [0, 2**32 - 1]
MAX_SEED = 2**32 - 1
# Gemma-3 text-backbone projections LoRA may target, keyed to the decoder-block submodule that owns each
TEXT_PROJECTION_PARENTS = {
    "q_proj": "self_attn",
    "k_proj": "self_attn",
    "v_proj": "self_attn",
    "o_proj": "self_attn",
    "gate_proj": "mlp",
    "up_proj": "mlp",
    "down_proj": "mlp",
}
# the Transformers schedules that the [training] keys configure in full: Trainer builds each from
# the learning rate, the warmup steps and the total steps alone, at any learning rate
# - the others need lr_scheduler_kwargs this schema has no key for (min_lr, num_decay_steps,
#   num_cycles, timescale, plateau and greedy settings), ignore warmup_ratio (constant), or hide a
#   floor (polynomial's lr_end of 1e-7 rejects a learning rate at or below it)
# - several of those fail inside Trainer only after the GPU has loaded the model
SUPPORTED_LR_SCHEDULERS = ("linear", "cosine", "constant_with_warmup")
# the post limits every dataset was built to before [data] had keys for them
# - `render_earlier_resolved_config` reads the configs saved then with these; no config that trains gets them
EARLIER_DATA_LIMITS: Mapping[str, Any] = {"min_words": 180, "max_words": 275, "max_date": "2021-12-31"}


class ConfigError(ValueError):
    """The run config is not a valid, complete training run description."""


@dataclass(frozen=True)
class RunConfig:
    name: str
    seed: int
    # the adapter is downloaded to <output_dir>/peft
    output_dir: str


@dataclass(frozen=True)
class ModelConfig:
    base_model: str


@dataclass(frozen=True)
class DataConfig:
    train_path: str
    val_path: str
    max_seq_len: int
    # every post in both splits has min_words to max_words words and a date no later than max_date
    min_words: int
    max_words: int
    # YYYY-MM-DD
    max_date: str


@dataclass(frozen=True)
class LoraConfig:
    r: int
    alpha: int
    dropout: float
    target_modules: tuple[str, ...]


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int
    learning_rate: float
    # batch_size * grad_accum examples make one optimizer step
    batch_size: int
    grad_accum: int
    # the Trainer averages each evaluation batch over its tokens and then the batches over their rows
    eval_batch_size: int
    # recompute each layer's activations in the backward pass instead of keeping them: less memory, slower steps
    activation_checkpointing: bool
    # fraction of total optimizer steps
    warmup_ratio: float
    weight_decay: float
    lr_scheduler_type: str
    logging_steps: int


@dataclass(frozen=True)
class TrainConfig:
    """The schema: each field is a required TOML section and each section field a required key."""

    run: RunConfig
    model: ModelConfig
    data: DataConfig
    lora: LoraConfig
    training: TrainingConfig


@dataclass(frozen=True)
class RunIdentity:
    """Provenance stamped on every metrics row of one training run."""

    run_id: str
    run_name: str
    config_hash: str
    data_hash: str
    seed: int


def _describe(value: Any) -> str:
    return f"{type(value).__name__} {value!r}"


def _coerce_str(value: Any) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"must be a string, got {_describe(value)}")
    return value


def _coerce_int(value: Any) -> int:
    # bool is an int subclass, and `epochs = true` is never a count
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"must be an integer, got {_describe(value)}")
    return value


def _coerce_bool(value: Any) -> bool:
    # only TOML's true and false: 1 and "true" are not booleans
    if not isinstance(value, bool):
        raise ConfigError(f"must be true or false, got {_describe(value)}")
    return value


def _coerce_float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"must be a number, got {_describe(value)}")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ConfigError(f"must be a finite number, got {value!r}")
    return number


def _coerce_str_tuple(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ConfigError(f"must be an array of strings, got {_describe(value)}")
    return tuple(_coerce_str(item) for item in value)


def _coerce_iso_date(value: Any) -> str:
    # TOML has a date type, so `max_date = 2021-12-31` arrives as a date and the quoted form as a string
    # - a timestamp arrives as a datetime, which is a date subclass and never a calendar day
    if isinstance(value, date) and not isinstance(value, datetime):
        return value.isoformat()
    if not isinstance(value, str) or sft_utils.ISO_DATE_RE.fullmatch(value) is None:
        raise ConfigError(f"must be a YYYY-MM-DD date, got {_describe(value)}")
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError as exc:
        raise ConfigError(f"must be a real calendar date, got {value!r}") from exc


_COERCERS: dict[Any, Callable[[Any], Any]] = {
    str: _coerce_str,
    int: _coerce_int,
    float: _coerce_float,
    bool: _coerce_bool,
    tuple[str, ...]: _coerce_str_tuple,
}
# keys read by their own coercer, not the one for their annotation; keyed by (section, key)
_KEY_COERCERS: dict[tuple[str, str], Callable[[Any], Any]] = {
    ("data", "max_date"): _coerce_iso_date,
}


def _require(requirement: str, holds: Callable[[Any], bool]) -> Callable[[Any], str | None]:
    def problem(value: Any) -> str | None:
        return None if holds(value) else f"{requirement}, got {value!r}"

    return problem


def _run_name_problem(name: str) -> str | None:
    try:
        sft_utils.validate_run_name(name)
    except ValueError as exc:
        return str(exc)
    return None


def _target_modules_problem(modules: tuple[str, ...]) -> str | None:
    if not modules:
        return "must name at least one module, got an empty array"
    unsupported = sorted(set(modules) - TEXT_PROJECTION_PARENTS.keys())
    if unsupported:
        return f"must be a subset of {list(TEXT_PROJECTION_PARENTS)}, got unsupported {unsupported}"
    if len(set(modules)) != len(modules):
        return f"must not repeat a module, got {list(modules)}"
    return None


def _is_plain_text(value: str) -> bool:
    return bool(value.strip()) and not any(ord(char) < 0x20 or ord(char) == 0x7F for char in value)


_PLAIN_TEXT = _require("must be a non-empty string without control characters", _is_plain_text)
_POSITIVE = _require("must be > 0", lambda value: value > 0)
_NON_NEGATIVE = _require("must be >= 0", lambda value: value >= 0)
_UNIT_FRACTION = _require("must be in [0, 1)", lambda value: 0 <= value < 1)
_SUPPORTED_LR_SCHEDULER = _require(
    f"must be one of {list(SUPPORTED_LR_SCHEDULERS)}",
    lambda value: value in SUPPORTED_LR_SCHEDULERS,
)
# each returns the problem with a type-correct value, or None; keyed by (section, key)
_VALUE_PROBLEMS: dict[tuple[str, str], Callable[[Any], str | None]] = {
    ("run", "name"): _run_name_problem,
    ("run", "seed"): _require(f"must be in [0, {MAX_SEED}]", lambda value: 0 <= value <= MAX_SEED),
    ("run", "output_dir"): _PLAIN_TEXT,
    ("model", "base_model"): _PLAIN_TEXT,
    ("data", "train_path"): _PLAIN_TEXT,
    ("data", "val_path"): _PLAIN_TEXT,
    ("data", "max_seq_len"): _POSITIVE,
    ("data", "min_words"): _POSITIVE,
    ("data", "max_words"): _POSITIVE,
    ("lora", "r"): _POSITIVE,
    ("lora", "alpha"): _POSITIVE,
    ("lora", "dropout"): _UNIT_FRACTION,
    ("lora", "target_modules"): _target_modules_problem,
    ("training", "epochs"): _POSITIVE,
    ("training", "learning_rate"): _POSITIVE,
    ("training", "batch_size"): _POSITIVE,
    ("training", "grad_accum"): _POSITIVE,
    ("training", "eval_batch_size"): _POSITIVE,
    ("training", "warmup_ratio"): _UNIT_FRACTION,
    ("training", "weight_decay"): _NON_NEGATIVE,
    ("training", "lr_scheduler_type"): _SUPPORTED_LR_SCHEDULER,
    ("training", "logging_steps"): _POSITIVE,
}


def _word_range_problem(data: Mapping[str, Any]) -> str | None:
    if data["min_words"] > data["max_words"]:
        return f"data.min_words: must be <= data.max_words, got {data['min_words']} > {data['max_words']}"
    return None


# each returns the problem between the keys of a section whose values are all valid alone, or None
_SECTION_PROBLEMS: dict[str, Callable[[Mapping[str, Any]], str | None]] = {
    "data": _word_range_problem,
}


def _name_errors(label: str, present: Iterable[str], expected: Iterable[str], show: Callable[[str], str]) -> list[str]:
    present_names = list(present)
    expected_names = list(expected)
    errors: list[str] = []
    unknown = [show(name) for name in present_names if name not in expected_names]
    if unknown:
        errors.append(f"unknown {label}(s): {', '.join(unknown)}")
    missing = [show(name) for name in expected_names if name not in present_names]
    if missing:
        errors.append(f"missing required {label}(s): {', '.join(missing)}")
    return errors


def _validate_section(section_name: str, section_type: type, table: Any, errors: list[str]) -> Any:
    if not isinstance(table, Mapping):
        errors.append(f"[{section_name}] must be a table, got {_describe(table)}")
        return None
    key_types = get_type_hints(section_type)
    error_count = len(errors)
    errors.extend(_name_errors("key", table.keys(), key_types.keys(), lambda key: f"{section_name}.{key}"))
    values: dict[str, Any] = {}
    for key, key_type in key_types.items():
        if key not in table:
            continue
        coerce = _KEY_COERCERS.get((section_name, key), _COERCERS[key_type])
        try:
            value = coerce(table[key])
        except ConfigError as exc:
            errors.append(f"{section_name}.{key}: {exc}")
            continue
        check = _VALUE_PROBLEMS.get((section_name, key))
        problem = check(value) if check is not None else None
        if problem is not None:
            errors.append(f"{section_name}.{key}: {problem}")
            continue
        values[key] = value
    if len(errors) > error_count:
        return None
    check_section = _SECTION_PROBLEMS.get(section_name)
    section_problem = check_section(values) if check_section is not None else None
    if section_problem is not None:
        errors.append(section_problem)
        return None
    return section_type(**values)


def validate_train_config(raw: Mapping[str, Any], *, source: str = "train config") -> TrainConfig:
    """Build a TrainConfig from TOML-shaped data, rejecting anything the schema does not spell out.

    Unknown or missing sections and keys, wrong types, non-finite numbers and out-of-range
    values are all reported together in one ConfigError. Paths are kept as given, and
    `data.max_date` becomes its YYYY-MM-DD string.
    """
    section_types = get_type_hints(TrainConfig)
    errors = _name_errors("section", raw.keys(), section_types.keys(), lambda name: f"[{name}]")
    sections: dict[str, Any] = {}
    for section_name, section_type in section_types.items():
        if section_name in raw:
            sections[section_name] = _validate_section(section_name, section_type, raw[section_name], errors)
    if errors:
        raise ConfigError(f"{source} is invalid:\n" + "\n".join(f"  - {error}" for error in errors))
    return TrainConfig(**sections)


def _canonical_path(value: str, project_root: Path) -> str:
    absolute = Path(os.path.normpath(project_root / value))
    if absolute.is_relative_to(project_root):
        return absolute.relative_to(project_root).as_posix()
    return absolute.as_posix()


def load_train_config(config_path: Path, *, project_root: Path = PROJECT_ROOT) -> TrainConfig:
    """Load and validate one run config, with its paths in canonical form.

    Relative `data.train_path`, `data.val_path` and `run.output_dir` resolve against the
    project root, never the working directory or the config file's directory. The canonical
    form stays relative to the project root (POSIX separators) for paths inside it, so the
    config hash does not depend on where the project is checked out; paths outside it are
    absolute. `project_path` turns a canonical path into a usable one.
    """
    with config_path.open("rb") as handle:
        try:
            raw = tomllib.load(handle)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"{config_path} is not valid TOML: {exc}") from exc
    config = validate_train_config(raw, source=str(config_path))
    return replace(
        config,
        run=replace(config.run, output_dir=_canonical_path(config.run.output_dir, project_root)),
        data=replace(
            config.data,
            train_path=_canonical_path(config.data.train_path, project_root),
            val_path=_canonical_path(config.data.val_path, project_root),
        ),
    )


def project_path(canonical_path: str, project_root: Path = PROJECT_ROOT) -> Path:
    """Absolute location of a config path: relative ones are under the project root."""
    return project_root / canonical_path


def config_to_dict(config: TrainConfig) -> dict[str, dict[str, Any]]:
    """TOML-shaped plain data; `validate_train_config` turns it back into the same config."""
    return {
        section_name: {key: list(value) if isinstance(value, tuple) else value for key, value in section.items()}
        for section_name, section in asdict(config).items()
    }


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def compute_config_hash(config: TrainConfig) -> str:
    """SHA-256 of the canonical JSON of the resolved config."""
    return hashlib.sha256(canonical_json(config_to_dict(config)).encode("utf-8")).hexdigest()


def compute_data_hash(train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]]) -> str:
    """SHA-256 over both splits' rows in order, each as canonical JSON.

    Hashing the parsed rows (not the file bytes) lets the GPU function recompute the hash from
    exactly the rows it trains on, and ignores JSONL whitespace and key order.
    """
    digest = hashlib.sha256()
    for split_name, rows in (("train", train_rows), ("val", val_rows)):
        # the split name and row count keep a row from moving between splits unnoticed
        digest.update(f"{split_name}:{len(rows)}\n".encode())
        for row in rows:
            digest.update(canonical_json(row).encode("utf-8"))
            digest.update(b"\n")
    return digest.hexdigest()


def make_run_id(run_name: str, config_hash: str, started_at: datetime) -> str:
    """Name one execution: reruns of the same config share the hashes but never the run id.

    The UTC start follows the run name in fixed-width digits down to the microsecond, so the
    run ids of one run name sort as text in the order their runs were launched. The random
    suffix keeps two launches of one config in the same microsecond apart, so the run id can
    key storage that only one execution writes.
    """
    return f"{run_name}-{started_at.astimezone(UTC):%Y%m%dT%H%M%S%fZ}-{config_hash[:8]}-{secrets.token_hex(4)}"


def _match_run_id(value: Any, run_name: str) -> re.Match[str] | None:
    """Match a run id of run_name, whether its start has microseconds or, as the first run ids, none."""
    if not isinstance(value, str):
        return None
    pattern = (
        rf"{re.escape(run_name)}-(?P<second>[0-9]{{8}}T[0-9]{{6}})(?P<microsecond>[0-9]{{6}})?Z"
        r"-(?P<suffix>[0-9a-f]{8}-[0-9a-f]{8})"
    )
    return re.fullmatch(pattern, value)


def is_run_id(value: Any, run_name: str) -> bool:
    """Whether value has the shape `make_run_id` gives a run of run_name.

    Such a run id is one plain directory name, and it sorts among the run ids of its run name
    by its launch time.
    """
    match = _match_run_id(value, run_name)
    return match is not None and match["microsecond"] is not None


def is_second_resolution_run_id(value: Any, run_name: str) -> bool:
    """Whether value is a run id of run_name as the first run ids were minted, with the start to the second.

    No run gets such a run id now. It is recognised so that the adapters saved under one can
    still be found and loaded.
    """
    match = _match_run_id(value, run_name)
    return match is not None and match["microsecond"] is None


def run_id_launch_order(value: Any, run_name: str) -> tuple[str, str, str] | None:
    """Sort key that puts the run ids of run_name in launch order, or None when value is not one.

    It reads both shapes of run id. A start given to the second counts as the first microsecond
    of that second, so it sorts after every start in the second before and before any later
    microsecond of its own.
    """
    match = _match_run_id(value, run_name)
    if match is None:
        return None
    return match["second"], match["microsecond"] or "000000", match["suffix"]


def identify_run(
    config: TrainConfig,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    run_id: str | None = None,
) -> RunIdentity:
    """Derive the identity from the config and rows in hand; mint a run id when none is given."""
    config_hash = compute_config_hash(config)
    return RunIdentity(
        run_id=run_id or make_run_id(config.run.name, config_hash, datetime.now(UTC)),
        run_name=config.run.name,
        config_hash=config_hash,
        data_hash=compute_data_hash(train_rows, val_rows),
        seed=config.run.seed,
    )


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        # validated strings hold no control characters, so JSON escaping (quote, backslash) is valid TOML
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    # ints and finite floats: Python's repr is valid TOML
    return repr(value)


def _dumps_sections(sections: Mapping[str, Mapping[str, Any]]) -> str:
    lines: list[str] = []
    for section_name, section in sections.items():
        lines.append(f"[{section_name}]")
        lines.extend(f"{key} = {_toml_value(value)}" for key, value in section.items())
        lines.append("")
    return "\n".join(lines)


def dumps_toml(config: TrainConfig) -> str:
    return _dumps_sections(config_to_dict(config))


def _render_resolved_sections(sections: Mapping[str, Mapping[str, Any]], identity: RunIdentity) -> str:
    header = (
        f"# Resolved config of training run {identity.run_id}\n"
        f"# config_hash = {identity.config_hash}\n"
        f"# data_hash = {identity.data_hash}\n"
        "\n"
    )
    return header + _dumps_sections(sections)


def render_resolved_config(config: TrainConfig, identity: RunIdentity) -> str:
    """The resolved config saved beside the adapter; it loads through the same strict loader."""
    return _render_resolved_sections(config_to_dict(config), identity)


def _earlier_training_keys(saved_config: Mapping[str, Any]) -> Mapping[str, Any]:
    """What a run trained with before [training] had `eval_batch_size` and `activation_checkpointing`.

    It evaluated in batches of its `batch_size`, and it checkpointed activations.
    """
    earlier: dict[str, Any] = {"activation_checkpointing": True}
    training = saved_config.get("training")
    if isinstance(training, Mapping) and "batch_size" in training:
        earlier["eval_batch_size"] = training["batch_size"]
    return earlier


def _render_saved_config(
    saved_config: Mapping[str, Any], identity: RunIdentity, stand_ins: Mapping[str, Mapping[str, Any]]
) -> str:
    """Render exactly the keys saved_config holds, validated with stand_ins for the keys its sections lack."""
    completed_config = dict(saved_config)
    absent_keys: list[tuple[str, str]] = []
    for section_name, section_stand_ins in stand_ins.items():
        section = saved_config.get(section_name)
        if not isinstance(section, Mapping):
            continue
        absent = {key: value for key, value in section_stand_ins.items() if key not in section}
        completed_config[section_name] = {**section, **absent}
        absent_keys.extend((section_name, key) for key in absent)
    sections = config_to_dict(validate_train_config(completed_config, source="saved config"))
    for section_name, key in absent_keys:
        del sections[section_name][key]
    return _render_resolved_sections(sections, identity)


def render_saved_resolved_config(saved_config: Mapping[str, Any], identity: RunIdentity) -> str:
    """The resolved config a finished run saved, from the config in its summary.

    A run that finished before [training] had `eval_batch_size` evaluated in batches of its
    `batch_size`, and one that finished before it had `activation_checkpointing` checkpointed
    activations. Those stand in for the keys saved_config lacks. Raises ConfigError unless
    saved_config is a valid config then; every key it has is validated as it is. The rendering
    holds exactly the keys saved_config holds. This only reads what a run left, to load its
    adapter: a config that trains goes through `validate_train_config` unchanged and must set
    the keys itself.
    """
    return _render_saved_config(saved_config, identity, {"training": _earlier_training_keys(saved_config)})


def render_earlier_resolved_config(saved_config: Mapping[str, Any], identity: RunIdentity) -> str:
    """The resolved config a run saved before [data] had the post limits, from the config in its summary.

    It is read as `render_saved_resolved_config` reads one, and the limits of that time
    (`EARLIER_DATA_LIMITS`) also stand in for those it lacks. No config that trains may lack
    them either.
    """
    stand_ins = {"data": EARLIER_DATA_LIMITS, "training": _earlier_training_keys(saved_config)}
    return _render_saved_config(saved_config, identity, stand_ins)
