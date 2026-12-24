from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import pytest

from train import run_metrics
from train.train_config import RunIdentity

IDENTITY = RunIdentity(
    run_id="unit-run-20260304T050607Z-abcdef01",
    run_name="unit-run",
    config_hash="c" * 64,
    data_hash="d" * 64,
    seed=7,
)
ROW_COLUMNS = [
    "run_id",
    "run_name",
    "config_hash",
    "data_hash",
    "seed",
    "step",
    "epoch",
    "event",
    "train_loss",
    "eval_loss",
    "learning_rate",
    "grad_norm",
    "timestamp_utc",
]
# the log dicts a two-epoch Trainer run emits, with the step and epoch the Trainer state holds at each
TRAINER_LOG_EVENTS: list[tuple[int, float, dict[str, Any]]] = [
    (1, 0.5, {"loss": 2.5, "grad_norm": 1.25, "learning_rate": 2e-4, "epoch": 0.5}),
    (2, 1.0, {"loss": 2.0, "grad_norm": 1.0, "learning_rate": 1.5e-4, "epoch": 1.0}),
    (2, 1.0, {"eval_loss": 2.25, "eval_runtime": 3.1, "eval_samples_per_second": 16.0, "epoch": 1.0}),
    (3, 1.5, {"loss": 1.5, "grad_norm": 0.75, "learning_rate": 1e-4, "epoch": 1.5}),
    (4, 2.0, {"loss": 1.0, "grad_norm": 0.5, "learning_rate": 0.0, "epoch": 2.0}),
    (4, 2.0, {"eval_loss": 1.75, "eval_runtime": 3.0, "eval_samples_per_second": 16.5, "epoch": 2.0}),
    (4, 2.0, {"train_runtime": 60.0, "train_loss": 1.75, "epoch": 2.0}),
]


def _read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _record_trainer_run(metrics_path: Path) -> None:
    """Drive the real callback through a run's log events, then write the summary row as training does."""
    writer = run_metrics.MetricsJsonlWriter(metrics_path)
    callback = run_metrics.make_metrics_callback(writer, IDENTITY)
    for step, epoch, logs in TRAINER_LOG_EVENTS:
        state = SimpleNamespace(global_step=step, epoch=epoch)
        callback.on_log(args=None, state=state, control=None, logs=logs)
    writer.write(
        run_metrics.build_metric_row(
            IDENTITY,
            run_metrics.LogPoint.now(4, 2.0),
            run_metrics.SUMMARY_EVENT,
            train_loss=1.75,
            eval_loss=1.75,
        )
    )


def test_log_events_become_rows_with_run_identity_and_every_column() -> None:
    point = run_metrics.LogPoint(step=2, epoch=1.0, timestamp_utc="2026-03-04T05:06:07.000+00:00")

    train_row = run_metrics.log_event_row(IDENTITY, point, {"loss": 2.0, "grad_norm": 1.0, "learning_rate": 1.5e-4})
    eval_row = run_metrics.log_event_row(IDENTITY, point, {"eval_loss": 2.25, "eval_runtime": 3.1})

    assert train_row == {
        "run_id": IDENTITY.run_id,
        "run_name": "unit-run",
        "config_hash": "c" * 64,
        "data_hash": "d" * 64,
        "seed": 7,
        "step": 2,
        "epoch": 1.0,
        "event": "train",
        "train_loss": 2.0,
        "eval_loss": None,
        "learning_rate": 1.5e-4,
        "grad_norm": 1.0,
        "timestamp_utc": "2026-03-04T05:06:07.000+00:00",
    }
    assert eval_row == {
        **train_row,
        "event": "eval",
        "train_loss": None,
        "eval_loss": 2.25,
        "learning_rate": None,
        "grad_norm": None,
    }
    assert list(train_row) == ROW_COLUMNS
    # Trainer's end-of-training log is not a loss event: the summary row is written from the final results
    assert run_metrics.log_event_row(IDENTITY, point, {"train_runtime": 60.0, "train_loss": 1.75}) is None


@pytest.mark.parametrize("diverged", [math.nan, math.inf, -math.inf])
def test_diverged_loss_is_stored_as_null_so_the_file_stays_valid_json(tmp_path: Path, diverged: float) -> None:
    metrics_path = tmp_path / run_metrics.METRICS_FILENAME
    writer = run_metrics.MetricsJsonlWriter(metrics_path)
    point = run_metrics.LogPoint.now(3, 1.5)

    writer.write(run_metrics.log_event_row(IDENTITY, point, {"loss": diverged, "grad_norm": diverged}))

    (row,) = _read_rows(metrics_path)
    assert row["event"] == "train"
    assert row["train_loss"] is None
    assert row["grad_norm"] is None


def test_summary_file_stores_non_finite_metrics_as_null_and_stays_strict_json(tmp_path: Path) -> None:
    summary_path = tmp_path / "metrics.json"
    payload = {
        "run_id": IDENTITY.run_id,
        "seed": 7,
        "train_metrics": {"train_loss": math.nan, "train_runtime": 60.0, "epoch": 2.0},
        "eval_metrics": {"eval_loss": math.inf, "eval_runtime": 3.0},
        "val_token_stats": {"count": 2, "lengths": [512, -math.inf, 1.5]},
    }

    written = run_metrics.write_summary(summary_path, payload)

    def reject_constant(name: str) -> None:
        raise AssertionError(f"metrics.json holds {name}, which strict JSON parsers reject")

    stored = json.loads(summary_path.read_text(encoding="utf-8"), parse_constant=reject_constant)
    assert stored == {
        "run_id": IDENTITY.run_id,
        "seed": 7,
        "train_metrics": {"train_loss": None, "train_runtime": 60.0, "epoch": 2.0},
        "eval_metrics": {"eval_loss": None, "eval_runtime": 3.0},
        "val_token_stats": {"count": 2, "lengths": [512, None, 1.5]},
    }
    # the training function returns what it wrote, so the launcher prints the same nulls
    assert written == stored


def test_callback_writes_one_jsonl_row_per_loss_event_of_a_run(tmp_path: Path) -> None:
    pytest.importorskip("transformers")
    metrics_path = tmp_path / run_metrics.METRICS_FILENAME
    metrics_path.write_text('{"run_id": "stale-earlier-run"}\n', encoding="utf-8")

    _record_trainer_run(metrics_path)

    rows = _read_rows(metrics_path)
    assert [list(row) for row in rows] == [ROW_COLUMNS] * 7
    assert [(row["event"], row["step"]) for row in rows] == [
        ("train", 1),
        ("train", 2),
        ("eval", 2),
        ("train", 3),
        ("train", 4),
        ("eval", 4),
        ("summary", 4),
    ]
    assert {(row["run_id"], row["config_hash"], row["data_hash"], row["seed"]) for row in rows} == {
        (IDENTITY.run_id, "c" * 64, "d" * 64, 7)
    }
    assert rows[-1]["train_loss"] == 1.75
    assert rows[-1]["eval_loss"] == 1.75
    assert all(row["timestamp_utc"].endswith("+00:00") for row in rows)


def test_duckdb_reads_train_and_eval_loss_rows_from_metrics_jsonl(tmp_path: Path) -> None:
    pytest.importorskip("transformers")
    metrics_path = tmp_path / run_metrics.METRICS_FILENAME
    _record_trainer_run(metrics_path)

    with duckdb.connect() as connection:
        train_rows = connection.execute(
            "SELECT step, epoch, train_loss, learning_rate, grad_norm FROM read_json_auto(?) "
            "WHERE event = 'train' ORDER BY step",
            [str(metrics_path)],
        ).fetchall()
        eval_rows = connection.execute(
            "SELECT epoch, eval_loss, train_loss FROM read_json_auto(?) WHERE event = 'eval' ORDER BY step",
            [str(metrics_path)],
        ).fetchall()
        runs = connection.execute(
            "SELECT run_id, config_hash, data_hash, seed, count(*), min(train_loss) "
            "FROM read_json_auto(?) GROUP BY ALL",
            [str(metrics_path)],
        ).fetchall()

    assert train_rows == [
        (1, 0.5, 2.5, 2e-4, 1.25),
        (2, 1.0, 2.0, 1.5e-4, 1.0),
        (3, 1.5, 1.5, 1e-4, 0.75),
        (4, 2.0, 1.0, 0.0, 0.5),
    ]
    assert eval_rows == [(1.0, 2.25, None), (2.0, 1.75, None)]
    assert runs == [(IDENTITY.run_id, "c" * 64, "d" * 64, 7, 7, 1.0)]
