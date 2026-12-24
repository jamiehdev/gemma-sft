"""Per-run loss metrics as JSONL rows saved beside the adapter, queryable with DuckDB's read_json_auto."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    from train.train_config import RunIdentity
except ImportError:
    from train_config import RunIdentity

METRICS_FILENAME = "metrics.jsonl"
TRAIN_EVENT = "train"
EVAL_EVENT = "eval"
SUMMARY_EVENT = "summary"


@dataclass(frozen=True)
class LogPoint:
    """Where in the run, and when, a row was recorded."""

    step: int
    epoch: float | None
    timestamp_utc: str

    @classmethod
    def now(cls, step: int, epoch: float | None) -> LogPoint:
        return cls(step=step, epoch=epoch, timestamp_utc=datetime.now(UTC).isoformat(timespec="milliseconds"))


def _finite_or_none(value: float | None) -> float | None:
    # JSON has no NaN/Infinity, so a diverged loss is stored as null: a train row without a train_loss
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def null_non_finite(value: Any) -> Any:
    """Copy JSON-shaped data with every NaN or infinite float replaced by None, at any depth.

    Trainer reports a diverged run's losses as NaN or infinity, and strict JSON has neither.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {key: null_non_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [null_non_finite(item) for item in value]
    return value


def write_summary(path: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Write a run's metrics.json as strict JSON and return exactly what was written.

    A diverged loss is null here as it is in metrics.jsonl, and the file never holds a bare NaN.
    """
    summary = null_non_finite(payload)
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def build_metric_row(
    identity: RunIdentity,
    point: LogPoint,
    event: str,
    *,
    train_loss: float | None = None,
    eval_loss: float | None = None,
    learning_rate: float | None = None,
    grad_norm: float | None = None,
) -> dict[str, Any]:
    """One metrics.jsonl row; every row carries the same columns, with null for what the event lacks."""
    return {
        **asdict(identity),
        "step": point.step,
        "epoch": point.epoch,
        "event": event,
        "train_loss": _finite_or_none(train_loss),
        "eval_loss": _finite_or_none(eval_loss),
        "learning_rate": _finite_or_none(learning_rate),
        "grad_norm": _finite_or_none(grad_norm),
        "timestamp_utc": point.timestamp_utc,
    }


def log_event_row(identity: RunIdentity, point: LogPoint, logs: Mapping[str, Any]) -> dict[str, Any] | None:
    """Turn one Trainer log dict into a row: a training-step loss or an evaluation loss, else None."""
    if "loss" in logs:
        return build_metric_row(
            identity,
            point,
            TRAIN_EVENT,
            train_loss=logs["loss"],
            learning_rate=logs.get("learning_rate"),
            grad_norm=logs.get("grad_norm"),
        )
    if "eval_loss" in logs:
        return build_metric_row(identity, point, EVAL_EVENT, eval_loss=logs["eval_loss"])
    return None


class MetricsJsonlWriter:
    """Appends one JSON object per line, starting the file empty so it holds a single run."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.write_text("", encoding="utf-8")

    def write(self, row: Mapping[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")


def make_metrics_callback(writer: MetricsJsonlWriter, identity: RunIdentity) -> Any:
    """Trainer callback that records every train-loss and eval-loss log event as it happens."""
    # imported here so the row helpers above stay usable without Transformers
    from transformers import TrainerCallback

    class MetricsJsonlCallback(TrainerCallback):
        def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any) -> None:
            row = log_event_row(identity, LogPoint.now(state.global_step, state.epoch), logs or {})
            if row is not None:
                writer.write(row)

    return MetricsJsonlCallback()
