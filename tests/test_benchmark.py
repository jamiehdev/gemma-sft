from __future__ import annotations

import fcntl
import functools
import importlib
import itertools
import json
import math
import os
import subprocess
import sys
import threading
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from train import benchmark, sft, train_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "gemma3_12b_lora.toml"
# what one second of the dearest container costs: an H100, eight cores and 64 GiB
H100_WORST_CASE_USD_PER_SECOND = 0.001192 + 8 * 0.0000131 + 64 * 0.00000222
BENCH_RUN_NAME = "hc-test"
# 24 train rows are six optimizer steps over two epochs at eight examples a step
TRAIN_ROW_COUNT = 24
TOTAL_OPTIMIZER_STEPS = 6


def _report(median_step_s: float | None = None, **measured: Any) -> dict[str, Any]:
    return {"median_step_s": median_step_s, "profile_steps": None, "step_losses": [], "eval_losses": [], **measured}


def _ledger_row(attempt_id: str, status: str, charged_usd: float, **fields: Any) -> dict[str, Any]:
    return {"attempt_id": attempt_id, "status": status, "charged_usd": charged_usd, **fields}


def _read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class _Clock:
    """A clock that a test moves by hand."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_worst_case_is_the_startup_and_the_timeout_at_the_dearest_rate() -> None:
    assert benchmark.worst_case_seconds(600) == 900
    assert benchmark.worst_case_cost_usd("H100", 600) == pytest.approx(900 * H100_WORST_CASE_USD_PER_SECOND)
    assert benchmark.worst_case_cost_usd("A100-80GB", 1800) == pytest.approx(2100 * 0.00099388)
    assert benchmark.worst_case_cost_usd("T4", 600) == pytest.approx(900 * 0.00039688)
    with pytest.raises(ValueError, match="Unsupported gpu"):
        benchmark.worst_case_cost_usd("H200", 600)


def test_estimated_cost_is_the_gpu_seconds_plus_the_cpu_and_memory_used() -> None:
    cost = benchmark.estimate_cost_usd("A10", billed_s=100.0, cpu_core_s=300.0, peak_memory_gib=20.0)
    idle_cost = benchmark.estimate_cost_usd("A10", billed_s=100.0, cpu_core_s=0.0, peak_memory_gib=0.0)

    assert cost == pytest.approx(100 * 0.000275 + 300 * 0.0000131 + 20 * 100 * 0.00000222)
    # the two cores and 16 GiB that a benchmark container reserves are billed whether it uses them or not
    assert idle_cost == pytest.approx(100 * 0.000275 + 200 * 0.0000131 + 16 * 100 * 0.00000222)


@pytest.mark.parametrize(
    ("device_name", "gpu", "is_of_tier"),
    [
        ("NVIDIA H100 80GB HBM3", "H100", True),
        ("NVIDIA H200", "H100", False),
        ("NVIDIA A100-SXM4-80GB", "A100-80GB", True),
        ("NVIDIA A100-SXM4-40GB", "A100-80GB", False),
        ("NVIDIA A10G", "A10", True),
        ("NVIDIA A100-SXM4-40GB", "A10", False),
        ("NVIDIA L40S", "L4", False),
        ("Tesla T4", "T4", True),
    ],
)
def test_a_device_is_told_from_the_tiers_with_a_similar_name(device_name: str, gpu: str, is_of_tier: bool) -> None:
    assert benchmark.is_device_of_tier(device_name, gpu) is is_of_tier


def test_the_environment_names_one_gpu_tier_and_bounded_timeouts() -> None:
    assert benchmark.gpu_from_environment({}) == "A100-80GB"
    assert benchmark.gpu_from_environment({"GEMMA_SFT_BENCH_GPU": "L40S"}) == "L40S"
    assert benchmark.timeout_from_environment("short", {}) == 600
    assert benchmark.timeout_from_environment("full", {}) == 1800
    assert benchmark.timeout_from_environment("full", {"GEMMA_SFT_BENCH_FULL_TIMEOUT_S": "2700"}) == 2700
    with pytest.raises(ValueError, match="Unsupported gpu"):
        benchmark.gpu_from_environment({"GEMMA_SFT_BENCH_GPU": "H100,A100-80GB"})
    # four hours, as the training functions allow, is never a benchmark timeout
    for refused in ("14400", "0", "-600", "ten minutes"):
        with pytest.raises(ValueError, match="GEMMA_SFT_BENCH_SHORT_TIMEOUT_S"):
            benchmark.timeout_from_environment("short", {"GEMMA_SFT_BENCH_SHORT_TIMEOUT_S": refused})


def test_the_reserve_is_the_worst_case_of_the_full_runs_still_to_come() -> None:
    def reserve(mode: str, reserved_full_runs: int) -> float:
        return benchmark.reserved_for_full_runs_usd(
            mode, reserved_full_runs=reserved_full_runs, reserve_gpu="H100", full_timeout_s=1800
        )

    one_full_run = 2100 * H100_WORST_CASE_USD_PER_SECOND

    assert reserve("short", 1) == pytest.approx(one_full_run)
    assert reserve("short", 2) == pytest.approx(2 * one_full_run)
    # a full launch is one of the reserved runs, and its own worst case is counted apart
    assert reserve("full", 1) == 0
    assert reserve("full", 2) == pytest.approx(one_full_run)
    assert reserve("full", 0) == 0
    with pytest.raises(ValueError, match="reserved full runs"):
        reserve("short", -1)


def test_budget_check_refuses_a_launch_that_could_pass_the_cap() -> None:
    rows = [_ledger_row("a", "ok", 9.0), _ledger_row("b", "failed", 2.0)]

    fits = benchmark.check_budget(rows, worst_case_usd=1.0, reserved_usd=3.0)
    over = benchmark.check_budget(rows, worst_case_usd=1.01, reserved_usd=3.0)
    lower_cap = benchmark.check_budget(rows, worst_case_usd=1.0, reserved_usd=3.0, budget_usd=14.99)

    assert fits.committed_usd == pytest.approx(15.0)
    assert fits.allowed
    assert not over.allowed
    assert not lower_cap.allowed


def test_spent_counts_each_attempt_once_at_its_latest_charge() -> None:
    rows = [
        _ledger_row("finished", "launched", 0.90),
        _ledger_row("finished", "ok", 0.21),
        # its end was never written, so it stays charged in full
        _ledger_row("lost", "launched", 0.90),
        _ledger_row("refused", "rejected", 0.0),
        _ledger_row("crashed", "launched", 0.90),
        _ledger_row("crashed", "failed", 0.35),
    ]

    assert benchmark.spent_usd(rows) == pytest.approx(0.21 + 0.90 + 0.35)
    assert benchmark.spent_usd([]) == 0


@pytest.mark.parametrize(
    "bad_line",
    [
        "{not json",
        json.dumps({"attempt_id": "a", "status": "ok"}),
        json.dumps({"attempt_id": "a", "status": "ok", "charged_usd": -1.0}),
        json.dumps({"attempt_id": "a", "status": "ok", "charged_usd": None}),
        json.dumps({"attempt_id": "a", "status": "done", "charged_usd": 1.0}),
        json.dumps([1.0]),
    ],
)
def test_a_ledger_with_an_unreadable_row_is_never_budgeted_on(tmp_path: Path, bad_line: str) -> None:
    ledger = tmp_path / "hill_climb_log.jsonl"
    ledger.write_text(json.dumps(_ledger_row("a", "ok", 1.0)) + "\n" + bad_line + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="hill_climb_log.jsonl:2"):
        benchmark.read_ledger(ledger)
    assert benchmark.read_ledger(tmp_path / "no-ledger-yet.jsonl") == []


def test_a_finished_attempt_is_logged_at_what_it_cost(tmp_path: Path) -> None:
    ledger = tmp_path / "runs" / "hill_climb_log.jsonl"
    clock = _Clock()

    with benchmark.logged_attempt(
        ledger, {"attempt_id": "a", "run_name": "hc"}, gpu="H100", worst_case_usd=1.26, clock=clock
    ) as outcome:
        # the launch is on record, at its worst case, before the run has ended
        assert benchmark.spent_usd(benchmark.read_ledger(ledger)) == pytest.approx(1.26)
        clock.now += 250.0
        outcome.succeed(0.31, {"measurement": {"median_step_s": 1.5, "step_losses": [2.0, math.nan]}})

    launched, finished = _read_rows(ledger)
    assert (launched["status"], launched["charged_usd"]) == ("launched", 1.26)
    assert (finished["status"], finished["charged_usd"], finished["error"]) == ("ok", 0.31, None)
    assert finished["wall_s"] == 250.0
    assert finished["run_name"] == "hc"
    # a loss that is not a number is null in the file, which stays strict JSON
    assert finished["measurement"] == {"median_step_s": 1.5, "step_losses": [2.0, None]}
    assert benchmark.spent_usd(benchmark.read_ledger(ledger)) == pytest.approx(0.31)


@pytest.mark.parametrize(
    ("wall_s", "charged_usd"),
    [
        (100.0, 100.0 * H100_WORST_CASE_USD_PER_SECOND),
        # the wait for a GPU is not billed, so the charge stops at the worst case
        (5000.0, 1.26),
    ],
)
def test_a_failure_the_container_reports_is_charged_by_the_time_it_took(
    tmp_path: Path, wall_s: float, charged_usd: float
) -> None:
    ledger = tmp_path / "hill_climb_log.jsonl"
    clock = _Clock()
    out_of_memory = {"measurement": {"peak_allocated_bytes": 79_000_000_000}}

    with benchmark.logged_attempt(
        ledger, {"attempt_id": "oom"}, gpu="H100", worst_case_usd=1.26, clock=clock
    ) as outcome:
        clock.now += wall_s
        outcome.fail("OutOfMemoryError: CUDA out of memory", out_of_memory)

    launched, failed = _read_rows(ledger)
    assert launched["status"] == "launched"
    assert (failed["status"], failed["error"]) == ("failed", "OutOfMemoryError: CUDA out of memory")
    assert failed["charged_usd"] == pytest.approx(charged_usd)
    assert failed["measurement"] == out_of_memory["measurement"]


@pytest.mark.parametrize("error", [KeyboardInterrupt(), ConnectionError("connection lost"), TimeoutError("no reply")])
def test_an_attempt_the_container_never_reported_on_stays_charged_in_full(
    tmp_path: Path, error: BaseException
) -> None:
    ledger = tmp_path / "hill_climb_log.jsonl"
    clock = _Clock()

    with (
        pytest.raises(type(error)),
        benchmark.logged_attempt(ledger, {"attempt_id": "a"}, gpu="H100", worst_case_usd=1.26, clock=clock),
    ):
        clock.now += 0.1
        raise error
    with benchmark.logged_attempt(ledger, {"attempt_id": "silent"}, gpu="H100", worst_case_usd=1.26, clock=clock):
        clock.now += 0.1

    _, interrupted, _, silent = _read_rows(ledger)
    # a tenth of a second here says nothing of a container that may run on until its timeout
    assert (interrupted["status"], interrupted["charged_usd"]) == ("unknown", 1.26)
    assert interrupted["error"] == f"{type(error).__name__}: {error}"
    assert (silent["status"], silent["charged_usd"]) == ("unknown", 1.26)
    assert benchmark.spent_usd(benchmark.read_ledger(ledger)) == pytest.approx(2.52)


def test_an_interrupt_after_the_container_reported_keeps_the_report(tmp_path: Path) -> None:
    ledger = tmp_path / "hill_climb_log.jsonl"

    with (
        pytest.raises(KeyboardInterrupt),
        benchmark.logged_attempt(ledger, {"attempt_id": "a"}, gpu="H100", worst_case_usd=1.26) as outcome,
    ):
        outcome.succeed(0.31, {"measurement": {"median_step_s": 1.5}})
        raise KeyboardInterrupt

    _, finished = _read_rows(ledger)
    assert (finished["status"], finished["charged_usd"]) == ("ok", 0.31)


def test_the_ledger_waits_for_the_process_that_holds_its_lock(tmp_path: Path) -> None:
    ledger = tmp_path / "hill_climb_log.jsonl"
    append = threading.Thread(target=benchmark.append_ledger_row, args=(ledger, _ledger_row("a", "ok", 1.0)))

    with (tmp_path / "hill_climb_log.jsonl.lock").open("a", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        append.start()
        append.join(timeout=0.2)
        assert append.is_alive()
        assert not ledger.exists()
    append.join(timeout=10)

    assert len(benchmark.read_ledger(ledger)) == 1


def test_attempts_that_start_together_cannot_share_the_last_of_the_budget(tmp_path: Path) -> None:
    ledger = tmp_path / "hill_climb_log.jsonl"
    # every one was planned on an empty ledger, and only one fits
    planned = benchmark.check_budget([], worst_case_usd=1.0, reserved_usd=0.0, budget_usd=1.5)
    attempts = 8
    ready = threading.Barrier(attempts)
    refused: list[str] = []

    def attempt(attempt_id: str) -> None:
        ready.wait(timeout=10)
        try:
            with benchmark.logged_attempt(
                ledger, {"attempt_id": attempt_id}, gpu="H100", worst_case_usd=1.0, budget=planned
            ) as outcome:
                outcome.succeed(1.0, {})
        except benchmark.BudgetExceededError:
            refused.append(attempt_id)

    threads = [threading.Thread(target=attempt, args=(f"attempt-{index}",)) for index in range(attempts)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    statuses = [row["status"] for row in _read_rows(ledger)]
    assert (statuses.count("launched"), statuses.count("ok")) == (1, 1)
    assert statuses.count("rejected") == len(refused) == attempts - 1


def test_optimizer_steps_of_a_run_count_a_short_last_step_of_each_epoch() -> None:
    training = train_config.load_train_config(DEFAULT_CONFIG_PATH).training

    def steps(row_count: int, batch_size: int, grad_accum: int, epochs: int = 2) -> int:
        split = replace(training, batch_size=batch_size, grad_accum=grad_accum, epochs=epochs)
        return benchmark.total_optimizer_steps(row_count, split)

    assert steps(634, 1, 8) == 160
    assert steps(634, 8, 1) == 160
    assert steps(634, 4, 2) == 160
    assert steps(640, 1, 8, epochs=3) == 240
    assert steps(641, 2, 4) == 162


def test_profile_steps_are_a_range_inside_the_run() -> None:
    assert benchmark.parse_profile_steps("", last_step=30) is None
    assert benchmark.parse_profile_steps("10:14", last_step=30) == (10, 14)
    assert benchmark.parse_profile_steps("30:30", last_step=30) == (30, 30)
    for refused in ("14:10", "0:3", "10:31", "10", "10-14", "a:b", "10:14:2"):
        with pytest.raises(ValueError, match="profile steps"):
            benchmark.parse_profile_steps(refused, last_step=30)


def test_step_statistics_leave_out_the_warm_up_and_the_profiled_steps() -> None:
    step_times = [9.0, 8.0, 7.0, 6.0, 5.0, 1.0, 1.2, 4.0, 4.4, 1.1]

    timed = benchmark.step_time_stats(step_times)
    profiled = benchmark.step_time_stats(step_times, profile_steps=(8, 9))
    too_short = benchmark.step_time_stats(step_times[:5])

    assert (timed["warmup_steps"], timed["timed_steps"]) == (5, 5)
    assert timed["median_step_s"] == pytest.approx(1.2)
    assert timed["mean_step_s"] == pytest.approx((1.0 + 1.2 + 4.0 + 4.4 + 1.1) / 5)
    assert profiled["timed_steps"] == 3
    assert profiled["median_step_s"] == pytest.approx(1.1)
    assert (too_short["timed_steps"], too_short["median_step_s"], too_short["mean_step_s"]) == (0, None, None)


def test_measured_phases_add_up_to_the_container_time() -> None:
    clock = _Clock()
    measurement = benchmark.Measurement(container_start_s=12.0, clock=clock)

    def spend(name: str, seconds: float) -> None:
        with measurement.span(name):
            clock.now += seconds

    spend("volume_reload", 2.0)
    clock.now += 3.0
    with measurement.span("model_load"):
        # a load that calls another load is one load
        spend("model_load", 40.0)
    spend("lora_attach", 1.0)
    with measurement.span("train"):
        clock.now += 100.0
        spend("evaluate", 20.0)
        clock.now += 100.0
        spend("evaluate", 20.0)
    spend("evaluate", 20.0)
    clock.now += 7.0
    report = measurement.report()

    phases = {
        "container_start_s": 12.0,
        "volume_reload_s": 2.0,
        "prep_s": 3.0,
        "model_load_s": 40.0,
        "lora_attach_s": 1.0,
        "train_s": 200.0,
        "eval_s": 60.0,
        "save_and_commit_s": 7.0,
    }
    assert {name: report[name] for name in phases} == phases
    assert report["total_container_s"] == sum(phases.values())
    assert report["eval_times_s"] == [20.0, 20.0, 20.0]


def test_a_run_that_never_trained_has_its_time_before_training() -> None:
    clock = _Clock()
    measurement = benchmark.Measurement(clock=clock)
    with measurement.span("model_load"):
        clock.now += 30.0
    clock.now += 5.0

    report = measurement.report()

    assert (report["model_load_s"], report["prep_s"], report["train_s"]) == (30.0, 5.0, 0.0)
    assert (report["eval_s"], report["save_and_commit_s"]) == (0.0, 0.0)
    assert report["total_container_s"] == 35.0
    assert (report["peak_allocated_bytes"], report["overall_peak_reserved_bytes"]) == (None, None)


def test_estimated_cost_of_a_report_is_priced_on_its_own_gpu() -> None:
    report = {"total_container_s": 200.0, "process_cpu_s": 500.0, "peak_rss_bytes": 20 * 2**30}

    priced = benchmark.with_estimated_cost(report, "L40S")

    assert priced["gpu"] == "L40S"
    assert priced["estimated_cost_usd"] == pytest.approx(200 * 0.000553 + 500 * 0.0000131 + 20 * 200 * 0.00000222)


def test_a_candidate_is_faster_only_beyond_the_noise_of_repeat_runs() -> None:
    baselines = [_report(1.00), _report(1.04)]

    faster = benchmark.compare_step_times([_report(0.80), _report(0.82)], baselines)
    within_noise = benchmark.compare_step_times([_report(0.97)], baselines)
    noisy_candidate = benchmark.compare_step_times([_report(0.60), _report(1.00)], baselines)

    assert faster["noise"] == pytest.approx(0.04 / 1.02)
    assert faster["speedup"] == pytest.approx(1.02 / 0.81)
    assert faster["faster_beyond_noise"]
    assert not within_noise["faster_beyond_noise"]
    # a candidate whose own runs lie far apart has not shown what it gains
    assert not noisy_candidate["faster_beyond_noise"]


def test_step_times_do_not_compare_without_repeat_runs_or_with_profiled_ones() -> None:
    with pytest.raises(ValueError, match="two or more baseline runs"):
        benchmark.compare_step_times([_report(0.8)], [_report(1.0)])
    with pytest.raises(ValueError, match="candidate run was profiled"):
        benchmark.compare_step_times([_report(0.8, profile_steps=[10, 14])], [_report(1.0), _report(1.0)])
    with pytest.raises(ValueError, match="baseline run was profiled or has no timed steps"):
        benchmark.compare_step_times([_report(0.8)], [_report(1.0), _report(None)])


def _curve(
    step_losses: Sequence[float | None],
    eval_losses: Sequence[float | None],
    *,
    logged_steps: list[int] | None = None,
    eval_points: list[tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """The measurement of a run that logged every step and evaluated at its end, unless told otherwise."""
    steps = logged_steps or list(range(1, len(step_losses) + 1))
    points = eval_points or [(steps[-1], benchmark.EVAL_FINAL_RESTORED_BEST)] * len(eval_losses)
    return _report(
        1.0,
        logged_steps=steps,
        step_losses=step_losses,
        eval_steps=[step for step, _ in points],
        eval_phases=[phase for _, phase in points],
        eval_losses=eval_losses,
    )


def _losses(
    step_losses: Sequence[float | None], eval_losses: Sequence[float | None], **points: Any
) -> benchmark.LossCurve:
    return benchmark.loss_curve("hc-run", _curve(step_losses, eval_losses, **points))


def test_a_loss_curve_within_the_spread_of_baseline_repeats_is_accepted() -> None:
    baselines = [_losses([3.000, 2.500, 2.000], [2.100]), _losses([3.000, 2.504, 1.998], [2.102])]

    close = benchmark.compare_loss_curves(_losses([3.000, 2.497, 2.006], [2.104]), baselines)
    off_at_one_step = benchmark.compare_loss_curves(_losses([3.000, 2.500, 2.020], [2.100]), baselines)
    off_at_evaluation = benchmark.compare_loss_curves(_losses([3.000, 2.500, 2.000], [2.110]), baselines)

    assert close["baseline_spread"]["step_loss_max_abs"] == pytest.approx(0.004)
    assert close["baseline_spread"]["eval_loss_max_abs"] == pytest.approx(0.002)
    assert close["allowed"]["step_loss_max_abs"] == pytest.approx(0.012)
    assert close["candidate_spread"]["step_loss_max_abs"] == pytest.approx(0.008)
    assert close["within_baseline_spread"]
    assert not off_at_one_step["within_baseline_spread"]
    assert not off_at_evaluation["within_baseline_spread"]


DURING_TRAIN = benchmark.EVAL_DURING_TRAIN
FINAL = benchmark.EVAL_FINAL_RESTORED_BEST


def test_a_loss_curve_is_compared_over_the_points_both_runs_have() -> None:
    full_run = _losses(
        [3.0, 2.5, 2.0, 1.5], [2.1, 1.9, 1.9], eval_points=[(2, DURING_TRAIN), (4, DURING_TRAIN), (4, FINAL)]
    )
    full_baselines = [full_run, full_run]

    # the last evaluation is of the adapter as it was at the stop, which the full runs never evaluated so
    short_run = benchmark.compare_loss_curves(
        _losses([3.0, 2.5], [2.1, 1.0], eval_points=[(2, DURING_TRAIN), (2, FINAL)]), full_baselines
    )

    assert (short_run["steps_compared"], short_run["evaluations_compared"]) == (2, 1)
    assert short_run["candidate_spread"]["eval_loss_max_abs"] == 0
    # baselines that repeat exactly still allow the floor
    assert short_run["allowed"]["step_loss_max_abs"] == pytest.approx(1e-3)
    assert short_run["within_baseline_spread"]
    with pytest.raises(ValueError, match="two or more baseline runs"):
        benchmark.compare_loss_curves(full_run, full_baselines[:1])


@pytest.mark.parametrize(
    ("step_losses", "eval_losses", "points"),
    [
        # as many losses as the baselines have, logged or evaluated at other steps
        ([3.0, 2.5, 2.0], [2.1], {"logged_steps": [2, 4, 6]}),
        ([3.0, 2.5], [2.1], {"logged_steps": [1, 3]}),
        ([3.0, 2.5, 2.0], [2.1], {"eval_points": [(2, FINAL)]}),
        # the same step in another phase scored another adapter
        ([3.0, 2.5, 2.0], [2.1], {"eval_points": [(3, DURING_TRAIN)]}),
    ],
)
def test_losses_of_different_points_are_never_compared(
    step_losses: list[float | None], eval_losses: list[float | None], points: dict[str, Any]
) -> None:
    baseline = _losses([3.0, 2.5, 2.0], [2.1])

    with pytest.raises(ValueError, match="their loss curves do not compare"):
        benchmark.compare_loss_curves(_losses(step_losses, eval_losses, **points), [baseline, baseline])


@pytest.mark.parametrize("bad_loss", [None, math.nan, math.inf])
def test_a_run_with_a_loss_that_is_no_number_has_no_loss_curve(bad_loss: float | None) -> None:
    for step_losses, eval_losses in (([3.0, bad_loss], [2.1]), ([3.0, 2.5], [bad_loss])):
        with pytest.raises(ValueError, match="missing or not finite"):
            _losses(step_losses, eval_losses)


def test_a_run_from_before_evaluations_had_steps_is_not_compared() -> None:
    measurement = _curve([3.0, 2.5], [2.1])
    del measurement["eval_steps"]

    with pytest.raises(ValueError, match="has no eval_steps on record"):
        benchmark.loss_curve("hc-old", measurement)


def _finished_row(run_name: str, median_step_s: float, step_losses: Sequence[float | None]) -> dict[str, Any]:
    row = _limit_row(run_name, step_losses, [2.0], max_steps=len(step_losses))
    return {**row, "measurement": {**row["measurement"], "median_step_s": median_step_s, "total_container_s": 300.0}}


def test_ledger_commands_summarise_the_spend_and_compare_named_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger = tmp_path / "hill_climb_log.jsonl"
    rows = [
        _finished_row("hc-base-1", 1.00, [3.0, 2.5]),
        _finished_row("hc-base-2", 1.02, [3.0, 2.502]),
        _finished_row("hc-fast", 0.70, [3.0, 2.501]),
        _ledger_row("hc-oom-id", "failed", 0.10, run_name="hc-oom"),
    ]
    for row in rows:
        benchmark.append_ledger_row(ledger, row)

    assert benchmark.cli_main(["--log-path", str(ledger), "summary"]) == 0
    summary = json.loads(capsys.readouterr().out)
    compare_arguments = ["compare", "--baseline", "hc-base-1", "hc-base-2", "--candidate", "hc-fast"]
    assert benchmark.cli_main(["--log-path", str(ledger), *compare_arguments]) == 0
    comparison = json.loads(capsys.readouterr().out)

    assert summary["spent_usd"] == pytest.approx(0.85)
    assert summary["remaining_usd"] == pytest.approx(14.15)
    assert [attempt["status"] for attempt in summary["attempts"]] == ["ok", "ok", "ok", "failed"]
    assert comparison["step_times"]["faster_beyond_noise"] is True
    assert comparison["loss_curves"]["hc-fast"]["within_baseline_spread"] is True
    # a run that did not finish has no measurement to compare
    with pytest.raises(SystemExit):
        benchmark.cli_main(
            ["--log-path", str(ledger), "compare", "--baseline", "hc-base-1", "hc-oom", "--candidate", "hc-fast"]
        )
    assert "0 finished runs named 'hc-oom'" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("changed", "baselines", "message"),
    [
        ({}, ["hc-base-1", "hc-base-1"], "a run is named twice"),
        ({}, ["hc-base-1", "hc-fast"], "a run is named twice"),
        ({"hc-base-2": {"code": {"commit": "c2"}}}, ["hc-base-1", "hc-base-2"], "their code differ"),
        ({"hc-fast": {"gpu": "H100"}}, ["hc-base-1", "hc-base-2"], "their gpu differ"),
        ({"hc-fast": {"data_hash": "data-2"}}, ["hc-base-1", "hc-base-2"], "their data_hash differ"),
        (
            {"hc-fast": {"measurement": {**_curve([3.0, 2.5], [2.0]), "device_name": "NVIDIA H200"}}},
            ["hc-base-1", "hc-base-2"],
            "asked for a A100-80GB and ran on a NVIDIA H200",
        ),
        (
            {"hc-base-1": {"measurement": _curve([3.0, None], [2.0])}},
            ["hc-base-1", "hc-base-2"],
            "missing or not finite",
        ),
    ],
)
def test_runs_that_say_nothing_of_each_other_are_not_compared(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    changed: dict[str, dict[str, Any]],
    baselines: list[str],
    message: str,
) -> None:
    rows = [_finished_row(run_name, 1.0, [3.0, 2.5]) for run_name in ("hc-base-1", "hc-base-2", "hc-fast")]
    ledger = _write_ledger(
        tmp_path / "hill_climb_log.jsonl", [{**row, **changed.get(row["run_name"], {})} for row in rows]
    )

    with pytest.raises(SystemExit) as refused:
        benchmark.cli_main(
            ["--log-path", str(ledger), "compare", "--baseline", *baselines, "--candidate", "hc-fast"]
        )

    assert refused.value.code == 2
    assert message in capsys.readouterr().err


LIMIT_RUN_NAMES = ("hc-base-d0-1", "hc-base-d0-2", "hc-base-d0-ctrl")
# the first repeat run of the limits below
BASELINE_STEP_LOSSES = [3.000, 2.500, 2.000]
BASELINE_EVAL_LOSSES = [2.100]


def _limit_row(
    run_name: str, step_losses: Sequence[float | None], eval_losses: Sequence[float | None], **fields: Any
) -> dict[str, Any]:
    """The finished ledger row of a short run with this loss curve, as a launch writes it."""
    row = {
        "run_name": run_name,
        "mode": "short",
        "gpu": "A100-80GB",
        "data_hash": "data-1",
        "max_steps": len(BASELINE_STEP_LOSSES),
        "control_within_step_reverse": False,
        "config": {
            "run": {"name": run_name, "seed": 42, "output_dir": f"adapters/{run_name}"},
            "lora": {"r": 16, "dropout": 0.0},
        },
        "code": {"commit": "c1", "uncommitted_sha256": None},
        "measurement": _curve(step_losses, eval_losses),
        **fields,
    }
    return _ledger_row(f"{run_name}-id", "ok", 0.25, **row)


def _limit_rows() -> list[dict[str, Any]]:
    """Two repeat runs that differ at one step, and a control that differs from both at another and when evaluated."""
    first_repeat, second_repeat, control = LIMIT_RUN_NAMES
    return [
        _limit_row(first_repeat, BASELINE_STEP_LOSSES, BASELINE_EVAL_LOSSES),
        _limit_row(second_repeat, [3.000, 2.501, 2.000], [2.100]),
        _limit_row(control, [3.000, 2.500, 2.004], [2.102], control_within_step_reverse=True),
    ]


def _write_ledger(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    for row in rows:
        benchmark.append_ledger_row(path, row)
    return path


def _freeze_arguments(ledger: Path, limits: Path, run_names: Sequence[str] = LIMIT_RUN_NAMES) -> list[str]:
    return ["freeze-limits", "--log-path", str(ledger), "--run-names", *run_names, "--output", str(limits)]


def _check_arguments(ledger: Path, limits: Path, run_name: str) -> list[str]:
    return ["check-candidate", "--limits", str(limits), "--log-path", str(ledger), "--run-name", run_name]


def test_limits_are_frozen_once_from_the_repeat_runs_and_the_control(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger = _write_ledger(tmp_path / "hill_climb_log.jsonl", _limit_rows())
    limits_path = tmp_path / "gpu_baseline_limits.json"

    assert benchmark.cli_main(_freeze_arguments(ledger, limits_path)) == 0
    printed = json.loads(capsys.readouterr().out)
    frozen_text = limits_path.read_text(encoding="utf-8")
    limits = json.loads(frozen_text)

    assert printed == limits
    # the control is 0.004 from both repeats at the last step, and 0.001 more from the second at the one before
    assert limits["spread"]["step_loss_max_abs"] == pytest.approx(0.004)
    assert limits["spread"]["step_loss_mean_abs"] == pytest.approx(0.005 / 3)
    assert limits["spread"]["eval_loss_max_abs"] == pytest.approx(0.002)
    assert limits["allowed"]["step_loss_max_abs"] == pytest.approx(0.012)
    assert limits["allowed"]["step_loss_mean_abs"] == pytest.approx(0.005)
    assert limits["allowed"]["eval_loss_max_abs"] == pytest.approx(0.006)
    assert (limits["gpu"], limits["data_hash"], limits["max_steps"]) == ("A100-80GB", "data-1", 3)
    assert [
        (run["run_name"], run["control_within_step_reverse"], run["step_losses"]) for run in limits["reference_runs"]
    ] == [
        ("hc-base-d0-1", False, [3.000, 2.500, 2.000]),
        ("hc-base-d0-2", False, [3.000, 2.501, 2.000]),
        ("hc-base-d0-ctrl", True, [3.000, 2.500, 2.004]),
    ]
    # a second freeze, of runs that would allow more, replaces nothing
    wider = [
        _limit_row("hc-wide-1", [3.0, 2.5, 2.0], [2.1]),
        _limit_row("hc-wide-2", [3.0, 2.5, 3.0], [2.1]),
        _limit_row("hc-wide-ctrl", [3.0, 2.5, 4.0], [2.1], control_within_step_reverse=True),
    ]
    _write_ledger(ledger, wider)
    with pytest.raises(SystemExit):
        benchmark.cli_main(_freeze_arguments(ledger, limits_path, [row["run_name"] for row in wider]))
    assert "never replaced" in capsys.readouterr().err
    assert limits_path.read_text(encoding="utf-8") == frozen_text


@pytest.mark.parametrize(
    ("run_name", "step_losses", "eval_losses", "exit_code", "step_loss_max_abs"),
    [
        # 0.008 from the repeats at the last step, where 0.012 is allowed
        ("hc-within", [3.000, 2.503, 2.008], [2.104], 0, 0.008),
        ("hc-off-at-one-step", [3.000, 2.500, 2.020], [2.100], 1, 0.020),
        # 0.010 from the repeats at the evaluation, where 0.006 is allowed
        ("hc-off-at-evaluation", [3.000, 2.500, 2.000], [2.110], 1, 0.004),
    ],
)
def test_a_candidate_passes_only_within_the_frozen_limits(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    run_name: str,
    step_losses: list[float | None],
    eval_losses: list[float | None],
    exit_code: int,
    step_loss_max_abs: float,
) -> None:
    ledger = _write_ledger(tmp_path / "hill_climb_log.jsonl", _limit_rows())
    limits_path = tmp_path / "gpu_baseline_limits.json"
    benchmark.cli_main(_freeze_arguments(ledger, limits_path))
    frozen_text = limits_path.read_text(encoding="utf-8")
    capsys.readouterr()
    # a candidate changes the config and the code, and neither is what it is checked on
    candidate = _limit_row(
        run_name,
        step_losses,
        eval_losses,
        config={"run": {"name": run_name}, "lora": {"r": 8}},
        code={"commit": "c2", "uncommitted_sha256": None},
    )
    _write_ledger(ledger, [candidate])

    assert benchmark.cli_main(_check_arguments(ledger, limits_path, run_name)) == exit_code
    check = json.loads(capsys.readouterr().out)

    assert check["within_limits"] is (exit_code == 0)
    assert (check["steps_compared"], check["evaluations_compared"]) == (3, 1)
    assert check["reference_runs"] == list(LIMIT_RUN_NAMES)
    assert check["allowed"] == json.loads(frozen_text)["allowed"]
    assert check["candidate_spread"]["step_loss_max_abs"] == pytest.approx(step_loss_max_abs)
    assert limits_path.read_text(encoding="utf-8") == frozen_text


@pytest.mark.parametrize(
    ("changed_rows", "run_names", "message"),
    [
        ({}, LIMIT_RUN_NAMES[1:], "two or more repeat runs of the baseline"),
        ({}, LIMIT_RUN_NAMES[:2], "limits take a control run"),
        ({}, ("hc-base-d0-1", "hc-base-d0-1", "hc-base-d0-ctrl"), "a run is named twice"),
        ({"hc-base-d0-2": {"status": "failed"}}, LIMIT_RUN_NAMES, "0 finished runs named 'hc-base-d0-2'"),
        ({"hc-base-d0-2": {"gpu": "H100"}}, LIMIT_RUN_NAMES, "their gpu differ"),
        ({"hc-base-d0-ctrl": {"data_hash": "data-2"}}, LIMIT_RUN_NAMES, "their data_hash differ"),
        (
            {"hc-base-d0-2": {"config": {"run": {"name": "hc-base-d0-2", "seed": 42}, "lora": {"dropout": 0.05}}}},
            LIMIT_RUN_NAMES,
            "their config differ",
        ),
        ({"hc-base-d0-2": {"code": {"commit": "c2"}}}, LIMIT_RUN_NAMES, "their code differ"),
        ({"hc-base-d0-1": {"code": None}}, LIMIT_RUN_NAMES, "has no code version on record"),
        (
            {"hc-base-d0-ctrl": {"measurement": {**_curve([3.0, 2.5, 2.0], [2.1]), "device_name": "NVIDIA A100 80GB"}}},
            LIMIT_RUN_NAMES,
            "their device_name differ",
        ),
        (
            {"hc-base-d0-ctrl": {"measurement": _curve([3.0, 2.5], [])}},
            LIMIT_RUN_NAMES,
            "their loss curves do not compare",
        ),
        (
            {"hc-base-d0-2": {"measurement": _curve([3.0, None, 2.0], [2.1])}},
            LIMIT_RUN_NAMES,
            "a loss that is missing or not finite",
        ),
    ],
)
def test_limits_are_not_frozen_from_runs_that_do_not_measure_the_baseline(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    changed_rows: dict[str, dict[str, Any]],
    run_names: Sequence[str],
    message: str,
) -> None:
    rows = [{**row, **changed_rows.get(row["run_name"], {})} for row in _limit_rows()]
    ledger = _write_ledger(tmp_path / "hill_climb_log.jsonl", rows)
    limits_path = tmp_path / "gpu_baseline_limits.json"

    with pytest.raises(SystemExit) as refused:
        benchmark.cli_main(_freeze_arguments(ledger, limits_path, run_names))

    assert refused.value.code == 2
    assert message in capsys.readouterr().err
    assert not limits_path.exists()


def test_a_candidate_is_not_checked_on_other_runs_or_on_edited_limits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    candidates = [
        _limit_row("hc-other-gpu", BASELINE_STEP_LOSSES, BASELINE_EVAL_LOSSES, gpu="H100"),
        _limit_row("hc-fewer-evaluations", BASELINE_STEP_LOSSES, []),
        _limit_row("hc-diverged", [3.000, None, 2.000], BASELINE_EVAL_LOSSES),
        _limit_row("hc-same", BASELINE_STEP_LOSSES, BASELINE_EVAL_LOSSES),
    ]
    ledger = _write_ledger(tmp_path / "hill_climb_log.jsonl", [*_limit_rows(), *candidates])
    limits_path = tmp_path / "gpu_baseline_limits.json"
    benchmark.cli_main(_freeze_arguments(ledger, limits_path))
    refusals = [
        (limits_path, "hc-other-gpu", "its gpu is 'H100', theirs is 'A100-80GB'"),
        (limits_path, "hc-fewer-evaluations", "their loss curves do not compare"),
        (limits_path, "hc-diverged", "a loss that is missing or not finite"),
        (limits_path, LIMIT_RUN_NAMES[0], "a run is named twice"),
        (limits_path, "hc-never-ran", "0 finished runs named 'hc-never-ran'"),
        (tmp_path / "never_frozen.json", "hc-same", "holds no limits"),
    ]

    for path, run_name, message in refusals:
        capsys.readouterr()
        with pytest.raises(SystemExit) as refused:
            benchmark.cli_main(_check_arguments(ledger, path, run_name))
        assert refused.value.code == 2
        assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "edited",
    [
        {"gpu": "H100"},
        {"data_hash": "data-2"},
        {"max_steps": 30},
        {"code": {"commit": "c2", "uncommitted_sha256": None}},
        {"config": {}},
        {"allowed": dict.fromkeys(benchmark.LOSS_MEASURES, 1.0)},
    ],
)
def test_edited_limits_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], edited: dict[str, Any]
) -> None:
    candidate = _limit_row("hc-same", BASELINE_STEP_LOSSES, BASELINE_EVAL_LOSSES)
    ledger = _write_ledger(tmp_path / "hill_climb_log.jsonl", [*_limit_rows(), candidate])
    limits_path = tmp_path / "gpu_baseline_limits.json"
    limits = benchmark.freeze_loss_limits(_limit_rows())
    limits_path.write_text(json.dumps(limits), encoding="utf-8")
    assert benchmark.cli_main(_check_arguments(ledger, limits_path, "hc-same")) == 0
    limits_path.write_text(json.dumps({**limits, **edited}), encoding="utf-8")
    capsys.readouterr()

    with pytest.raises(SystemExit) as refused:
        benchmark.cli_main(_check_arguments(ledger, limits_path, "hc-same"))

    [edited_key] = edited
    assert refused.value.code == 2
    assert f"the rule of this code: {edited_key} differ" in capsys.readouterr().err


def test_limits_whose_every_part_agrees_are_refused_when_the_ledger_disagrees(tmp_path: Path) -> None:
    rows = _limit_rows()
    limits_path = tmp_path / "gpu_baseline_limits.json"
    # the control's curve moved far off, and the spread and the tolerances that follow from it moved along
    forged_control = {**rows[-1], "measurement": _curve([3.0, 2.5, 4.0], [2.1])}
    forged = benchmark.freeze_loss_limits([*rows[:-1], forged_control])
    limits_path.write_text(json.dumps(forged), encoding="utf-8")

    with pytest.raises(ValueError, match="allowed, reference_runs, spread differ"):
        benchmark.read_limits(limits_path, rows)
    with pytest.raises(ValueError, match="the ledger has no finished attempt hc-base-d0-ctrl-id"):
        benchmark.read_limits(limits_path, rows[:-1])


def test_a_reversal_that_would_batch_a_short_step_differently_is_refused() -> None:
    # 21 examples at two a batch and four batches a step leave a last step of five: other pairs when reversed
    with pytest.raises(ValueError, match="last optimizer step of an epoch has 5 examples"):
        benchmark.validate_within_step_reverse(21, batch_size=2, grad_accum=4)


@pytest.mark.parametrize(("batch_size", "grad_accum"), [(1, 8), (2, 4), (4, 2), (8, 1)])
@pytest.mark.parametrize("example_count", [24, 20])
def test_a_reversed_dataloader_gives_every_step_its_own_batches_last_example_first(
    batch_size: int, grad_accum: int, example_count: int
) -> None:
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader, RandomSampler

    def shuffled_dataloader() -> Any:
        examples = list(range(100, 100 + example_count))
        sampler = RandomSampler(examples, generator=torch.Generator().manual_seed(7))
        return DataLoader(examples, batch_size=batch_size, sampler=sampler)

    def steps_of_an_epoch(dataloader: Any) -> list[list[list[int]]]:
        """The batches of every optimizer step, as the Trainer takes them: `grad_accum` batches a step."""
        return [
            [batch.tolist() for batch in step_batches] for step_batches in itertools.batched(dataloader, grad_accum)
        ]

    baseline, control = shuffled_dataloader(), shuffled_dataloader()
    benchmark.reverse_within_steps(control, grad_accum)

    baseline_epochs = [steps_of_an_epoch(baseline) for _ in range(3)]
    control_epochs = [steps_of_an_epoch(control) for _ in range(3)]

    assert control_epochs == [
        [[batch[::-1] for batch in reversed(step_batches)] for step_batches in steps] for steps in baseline_epochs
    ]
    # every epoch is shuffled anew and ends on a short step when 8 does not divide the examples
    assert baseline_epochs[0] != baseline_epochs[1]
    assert sum(len(batch) for batch in baseline_epochs[0][-1]) == (example_count % 8 or 8)
    assert len(control) == len(baseline)


def test_a_reversed_dataloader_needs_an_index_sampler_and_whole_batches() -> None:
    pytest.importorskip("torch")
    from torch.utils.data import DataLoader, IterableDataset

    class Stream(IterableDataset):
        def __iter__(self) -> Iterator[int]:
            return iter(range(24))

    with pytest.raises(ValueError, match="no index sampler"):
        benchmark.reverse_within_steps(DataLoader(Stream(), batch_size=1), 8)
    with pytest.raises(ValueError, match="no index sampler"):
        benchmark.reverse_within_steps(DataLoader(list(range(24)), batch_sampler=[[0, 1], [2, 3]]), 8)
    with pytest.raises(ValueError, match="last optimizer step of an epoch has 5 examples"):
        benchmark.reverse_within_steps(DataLoader(list(range(21)), batch_size=2, shuffle=True), 4)


@pytest.fixture
def modal_benchmark() -> ModuleType:
    pytest.importorskip("modal")
    from train import modal_benchmark

    return modal_benchmark


def _post_row(row_id: str) -> dict[str, Any]:
    return {
        "id": row_id,
        "prompt_text": "Notes:\n- ship fix\n\nPost:\n",
        "completion_text": " ".join(f"{row_id}w{index}" for index in range(200)),
        "date": "2021-06-15",
        "word_count": 200,
    }


def _write_bench_config(tmp_path: Path, **lora: Any) -> Path:
    """The default run config with these LoRA keys, pointed at `TRAIN_ROW_COUNT` train rows under tmp_path."""
    splits = {"train": TRAIN_ROW_COUNT, "val": 2}
    for split_name, row_count in splits.items():
        rows = [_post_row(f"{split_name}-{index}") for index in range(row_count)]
        (tmp_path / f"{split_name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    config = train_config.load_train_config(DEFAULT_CONFIG_PATH)
    config = replace(
        config,
        data=replace(config.data, train_path=str(tmp_path / "train.jsonl"), val_path=str(tmp_path / "val.jsonl")),
        lora=replace(config.lora, **lora),
    )
    config_path = tmp_path / "run.toml"
    config_path.write_text(train_config.dumps_toml(config), encoding="utf-8")
    return config_path


@pytest.fixture
def bench_config_path(tmp_path: Path) -> Path:
    return _write_bench_config(tmp_path)


def _bench_arguments(config_path: Path, ledger: Path, *extra: str) -> list[str]:
    max_steps = [] if "--mode" in extra else ["--max-steps", str(TOTAL_OPTIMIZER_STEPS)]
    return ["--config", str(config_path), "--run-name", BENCH_RUN_NAME, "--log-path", str(ledger), *max_steps, *extra]


@pytest.mark.parametrize("module_name", ["train.benchmark", "train.modal_benchmark"])
def test_importing_the_benchmark_leaves_the_hugging_face_cache_to_be_named(module_name: str) -> None:
    if module_name == "train.modal_benchmark":
        pytest.importorskip("modal")
    # Transformers reads HF_HOME when it is first imported, and a container names the cache after this import
    script = (
        f"import sys, {module_name}; "
        "print([name for name in ('transformers', 'peft', 'huggingface_hub') if name in sys.modules])"
    )

    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True, cwd=PROJECT_ROOT)

    assert proc.stdout.strip() == "[]"


def test_benchmark_app_asks_modal_for_the_one_named_gpu_tier(tmp_path: Path) -> None:
    pytest.importorskip("modal")
    # what `modal run train/modal_benchmark.py` finds in the file, from a process of its own:
    # the tier is read when the module is imported
    script = """
import json
from modal.cli.import_refs import import_and_filter, parse_import_ref

ref = parse_import_ref("train/modal_benchmark.py")
runnable, commands, _ = import_and_filter(ref, base_cmd="modal run", accept_local_entrypoint=True)
functions = {}
for command in commands:
    if hasattr(command.runnable, "info") and callable(command.runnable.info):
        info = command.runnable.info()
        functions[command.names[0]] = {
            "gpus": info.gpus,
            "timeout": info.timeout,
            "max_retries": info.max_retries,
            "volumes": {path: mount.name for path, mount in info.volumes.items()},
        }
print(json.dumps({"entrypoint": runnable.info.function_name, "functions": functions}))
"""
    environment = {
        **os.environ,
        "GEMMA_SFT_BENCH_GPU": "H100",
        "GEMMA_SFT_BENCH_FULL_TIMEOUT_S": "2400",
        "PYTHONPATH": str(PROJECT_ROOT),
        # no credentials: nothing here may reach Modal
        "MODAL_TOKEN_ID": "",
        "MODAL_TOKEN_SECRET": "",
    }

    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True, cwd=PROJECT_ROOT, env=environment
    )
    found = json.loads(proc.stdout.splitlines()[-1])

    volumes = {"/vol": "gemma3-12b-sft-vol"}
    assert found["entrypoint"] == "modal_main"
    # - no function of train/modal_app.py, whose two tiers are an A100-80GB and an H100, is part of the app
    # - without the "!", Modal may give an H100 request an H200
    assert found["functions"] == {
        "bench_short": {"gpus": [["H100!", 1]], "timeout": 600, "max_retries": 0, "volumes": volumes},
        "bench_full": {"gpus": [["H100!", 1]], "timeout": 2400, "max_retries": 0, "volumes": volumes},
    }


def test_benchmark_functions_run_in_the_training_image_with_both_timeouts_set(modal_benchmark: ModuleType) -> None:
    from train import modal_app

    for mode, timeout_s in (("short", 600), ("full", 1800)):
        options = modal_benchmark.function_options(mode)

        assert options["image"] is modal_app.image
        assert options["volumes"] == {"/vol": modal_app.volume}
        assert (options["timeout"], options["startup_timeout"], options["retries"]) == (timeout_s, 300, 0)
        # each a reservation and a hard limit; the limits are the cores and MiB that the worst case prices
        assert options["cpu"] == (2.0, 8.0)
        assert options["memory"] == (16 * 1024, 64 * 1024)
        assert options["gpu"] == modal_benchmark.GPU
        assert benchmark.worst_case_seconds(options["timeout"]) == options["startup_timeout"] + options["timeout"]


def test_benchmark_dry_run_prices_the_launch_and_writes_nothing(
    tmp_path: Path, bench_config_path: Path, modal_benchmark: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("transformers")
    ledger = tmp_path / "hill_climb_log.jsonl"
    benchmark.append_ledger_row(ledger, _ledger_row("earlier", "ok", 2.5))
    ledger_before = ledger.read_text(encoding="utf-8")

    assert modal_benchmark.cli_main(["--dry-run", *_bench_arguments(bench_config_path, ledger)]) == 0
    plan = json.loads(capsys.readouterr().out)

    gpu = modal_benchmark.GPU
    assert plan["mode"] == "short"
    assert plan["app_name"] == "gemma3-12b-sft-bench"
    assert (plan["run_name"], plan["gpu"], plan["timeout_s"]) == (BENCH_RUN_NAME, gpu, 600)
    assert (plan["max_steps"], plan["total_optimizer_steps"]) == (TOTAL_OPTIMIZER_STEPS, TOTAL_OPTIMIZER_STEPS)
    assert plan["attempt_id"] == plan["run_id"]
    assert train_config.is_run_id(plan["run_id"], BENCH_RUN_NAME)
    # the run trains as the config says, under the benchmark's own name
    assert plan["config"]["run"] == {"name": BENCH_RUN_NAME, "seed": 42, "output_dir": f"adapters/{BENCH_RUN_NAME}"}
    assert (
        plan["config"]["training"]
        == train_config.config_to_dict(train_config.load_train_config(DEFAULT_CONFIG_PATH))["training"]
    )
    assert plan["budget"]["already_spent_usd"] == 2.5
    assert plan["budget"]["worst_case_cost_usd"] == pytest.approx(benchmark.worst_case_cost_usd(gpu, 600))
    assert plan["budget"]["reserved_for_full_runs_usd"] == pytest.approx(2100 * H100_WORST_CASE_USD_PER_SECOND)
    assert plan["launch_allowed"] is True
    assert ledger.read_text(encoding="utf-8") == ledger_before


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ((), "Use `GEMMA_SFT_BENCH_GPU=<gpu> modal run"),
        (("--dry-run", "--max-steps", "5"), "more than the 5 warm-up steps"),
        (("--dry-run", "--max-steps", "7"), "no more than the 6 optimizer steps"),
        (("--dry-run", "--mode", "full", "--max-steps", "6"), "--max-steps is for short runs"),
        (("--dry-run", "--download"), "--download is for full runs"),
        (("--dry-run", "--mode", "full", "--control-within-step-reverse"), "is for short runs: a full run trains as"),
        # the default config has LoRA dropout, whose masks would fall on other examples
        (("--dry-run", "--control-within-step-reverse"), "needs a config with LoRA dropout 0.0, got 0.05"),
        (("--dry-run", "--profile-steps", "4:9"), "profile steps must be within 1 to 6"),
        (("--dry-run", "--budget-usd", "15.01"), "never raised"),
        (("--dry-run", "--reserved-full-runs", "-1"), "reserved full runs must be >= 0"),
        (("--dry-run", "--run-name", "gemma3-12b-sft"), "must differ from the config's own run name"),
        (("--dry-run", "--run-name", "../escape"), "run name must be"),
        (("--dry-run", "--gpu", "H100"), "unrecognized arguments: --gpu H100"),
    ],
)
def test_benchmark_cli_refuses_what_it_cannot_run(
    tmp_path: Path,
    bench_config_path: Path,
    modal_benchmark: ModuleType,
    capsys: pytest.CaptureFixture[str],
    extra: tuple[str, ...],
    message: str,
) -> None:
    pytest.importorskip("transformers")
    ledger = tmp_path / "hill_climb_log.jsonl"
    arguments = ["--config", str(bench_config_path), "--run-name", BENCH_RUN_NAME, "--log-path", str(ledger)]
    if "--max-steps" not in extra and "--mode" not in extra:
        arguments += ["--max-steps", str(TOTAL_OPTIMIZER_STEPS)]

    with pytest.raises(SystemExit):
        modal_benchmark.cli_main([*arguments, *extra])

    assert message in capsys.readouterr().err
    assert not ledger.exists()


class _Dispatch:
    """Stands in for the remote function: returns one result, or raises one error."""

    def __init__(self, result: dict[str, Any] | BaseException) -> None:
        self.result = result
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(request)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def _container_result(status: str, error: str | None, **measured: Any) -> dict[str, Any]:
    measurement = {
        "total_container_s": 200.0,
        "process_cpu_s": 300.0,
        "peak_rss_bytes": 20 * 2**30,
        "median_step_s": 1.5,
        **measured,
    }
    summary = None
    if status == "ok":
        summary = {"train_metrics": {"train_loss": 2.5}, "eval_metrics": {"eval_loss": 2.1}, "remote_adapter_dir": "x"}
    return {"status": status, "error": error, "measurement": measurement, "summary": summary}


def _plan(modal_benchmark: ModuleType, config_path: Path, ledger: Path, *extra: str) -> Any:
    arguments = modal_benchmark.build_parser().parse_args(_bench_arguments(config_path, ledger, *extra))
    return modal_benchmark.plan_benchmark(arguments)


def test_a_launch_that_succeeds_is_logged_at_its_estimated_cost(
    tmp_path: Path, bench_config_path: Path, modal_benchmark: ModuleType
) -> None:
    pytest.importorskip("transformers")
    ledger = tmp_path / "hill_climb_log.jsonl"
    plan = _plan(modal_benchmark, bench_config_path, ledger)
    dispatch = _Dispatch(_container_result("ok", None))

    result = modal_benchmark.launch(plan, log_path=ledger, dispatch=dispatch)

    launched, finished = _read_rows(ledger)
    estimated_cost_usd = benchmark.estimate_cost_usd(
        modal_benchmark.GPU, billed_s=200.0, cpu_core_s=300.0, peak_memory_gib=20.0
    )
    [request] = dispatch.requests
    assert (request["run_id"], request["mode"], request["max_steps"]) == (plan.identity.run_id, "short", 6)
    assert len(request["train_rows"]) == TRAIN_ROW_COUNT
    assert (launched["status"], launched["attempt_id"]) == ("launched", plan.identity.run_id)
    assert launched["charged_usd"] == pytest.approx(plan.budget.worst_case_cost_usd)
    assert (finished["status"], finished["attempt_id"]) == ("ok", plan.identity.run_id)
    assert finished["charged_usd"] == pytest.approx(estimated_cost_usd)
    assert finished["measurement"]["estimated_cost_usd"] == pytest.approx(estimated_cost_usd)
    assert finished["eval_metrics"] == {"eval_loss": 2.1}
    assert set(finished["code"]) == {"commit", "uncommitted_sha256"}
    assert result["status"] == "ok"
    assert benchmark.spent_usd(benchmark.read_ledger(ledger)) == pytest.approx(estimated_cost_usd)


def test_the_ledger_rows_of_launches_freeze_into_limits_that_know_the_control(
    tmp_path: Path, modal_benchmark: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("transformers")
    ledger = tmp_path / "hill_climb_log.jsonl"
    limits_path = tmp_path / "gpu_baseline_limits.json"
    config_path = _write_bench_config(tmp_path, dropout=0.0)
    launches = {
        "hc-base-d0-1": ((), 2.000),
        "hc-base-d0-2": ((), 2.001),
        "hc-base-d0-ctrl": (("--control-within-step-reverse",), 2.002),
        "hc-candidate": ((), 2.004),
    }
    requests: dict[str, dict[str, Any]] = {}

    for run_name, (extra, last_step_loss) in launches.items():
        step_losses = [3.0, 2.8, 2.6, 2.4, 2.2, last_step_loss]
        dispatch = _Dispatch(_container_result("ok", None, **_curve(step_losses, [2.1, 2.1])))
        plan = _plan(modal_benchmark, config_path, ledger, "--run-name", run_name, *extra)
        modal_benchmark.launch(plan, log_path=ledger, dispatch=dispatch)
        [requests[run_name]] = dispatch.requests
    control_flags = {
        (row["run_name"], row["status"]): row["control_within_step_reverse"] for row in _read_rows(ledger)
    }
    froze = benchmark.cli_main(_freeze_arguments(ledger, limits_path))
    capsys.readouterr()
    checked = benchmark.cli_main(_check_arguments(ledger, limits_path, "hc-candidate"))
    check = json.loads(capsys.readouterr().out)
    limits = json.loads(limits_path.read_text(encoding="utf-8"))

    # the container is told, and both rows of the attempt say so
    assert {run_name: request["control_within_step_reverse"] for run_name, request in requests.items()} == {
        "hc-base-d0-1": False,
        "hc-base-d0-2": False,
        "hc-base-d0-ctrl": True,
        "hc-candidate": False,
    }
    assert all(is_control == (run_name == "hc-base-d0-ctrl") for (run_name, _), is_control in control_flags.items())
    assert len(control_flags) == 2 * len(launches)
    assert (froze, checked) == (0, 0)
    assert [run["control_within_step_reverse"] for run in limits["reference_runs"]] == [False, False, True]
    assert limits["config"]["lora"]["dropout"] == 0.0
    assert limits["config"]["run"] == {"seed": 42}
    assert limits["allowed"]["step_loss_max_abs"] == pytest.approx(0.006)
    assert check["candidate_spread"]["step_loss_max_abs"] == pytest.approx(0.004)
    assert check["within_limits"] is True


def test_a_launch_the_container_reports_as_failed_is_logged_with_what_it_measured(
    tmp_path: Path, bench_config_path: Path, modal_benchmark: ModuleType
) -> None:
    pytest.importorskip("transformers")
    ledger = tmp_path / "hill_climb_log.jsonl"
    plan = _plan(modal_benchmark, bench_config_path, ledger)
    out_of_memory = _container_result(
        "failed", "OutOfMemoryError: CUDA out of memory", peak_allocated_bytes=79_000_000_000
    )

    result = modal_benchmark.launch(plan, log_path=ledger, dispatch=_Dispatch(out_of_memory))

    launched, failed = _read_rows(ledger)
    assert launched["status"] == "launched"
    assert (failed["status"], failed["error"]) == ("failed", "OutOfMemoryError: CUDA out of memory")
    assert failed["measurement"]["peak_allocated_bytes"] == 79_000_000_000
    assert 0 <= failed["charged_usd"] <= plan.budget.worst_case_cost_usd
    assert (result["status"], result["error"]) == ("failed", "OutOfMemoryError: CUDA out of memory")


def test_a_launch_that_raises_is_logged_before_the_error_goes_on(
    tmp_path: Path, bench_config_path: Path, modal_benchmark: ModuleType
) -> None:
    pytest.importorskip("transformers")
    ledger = tmp_path / "hill_climb_log.jsonl"
    plan = _plan(modal_benchmark, bench_config_path, ledger)

    with pytest.raises(KeyboardInterrupt):
        modal_benchmark.launch(plan, log_path=ledger, dispatch=_Dispatch(KeyboardInterrupt()))

    launched, interrupted = _read_rows(ledger)
    assert launched["status"] == "launched"
    assert (interrupted["status"], interrupted["error"]) == ("unknown", "KeyboardInterrupt: ")
    assert interrupted["charged_usd"] == plan.budget.worst_case_cost_usd


def test_a_launch_is_budgeted_on_what_was_launched_since_it_was_planned(
    tmp_path: Path, bench_config_path: Path, modal_benchmark: ModuleType
) -> None:
    pytest.importorskip("transformers")
    ledger = tmp_path / "hill_climb_log.jsonl"
    # room for one launch, and both are planned before either starts
    budget = ("--reserved-full-runs", "0", "--budget-usd", "1.5")
    first, second = (
        _plan(modal_benchmark, bench_config_path, ledger, "--run-name", run_name, *budget)
        for run_name in ("hc-first", "hc-second")
    )
    never_dispatched = _Dispatch(_container_result("ok", None))

    def run_first_while_second_launches(request: dict[str, Any]) -> dict[str, Any]:
        # the ledger is free while a run is under way, or this would wait for ever
        with pytest.raises(benchmark.BudgetExceededError):
            modal_benchmark.launch(second, log_path=ledger, dispatch=never_dispatched)
        return _container_result("ok", None)

    modal_benchmark.launch(first, log_path=ledger, dispatch=run_first_while_second_launches)

    assert never_dispatched.requests == []
    rows = _read_rows(ledger)
    assert [(row["run_name"], row["status"]) for row in rows] == [
        ("hc-first", "launched"),
        ("hc-second", "rejected"),
        ("hc-first", "ok"),
    ]
    assert rows[1]["budget"]["already_spent_usd"] == pytest.approx(first.budget.worst_case_cost_usd)


def test_a_launch_over_the_budget_is_refused_and_logged_without_a_dispatch(
    tmp_path: Path, bench_config_path: Path, modal_benchmark: ModuleType
) -> None:
    pytest.importorskip("transformers")
    ledger = tmp_path / "hill_climb_log.jsonl"
    full_run_reserve = 2100 * H100_WORST_CASE_USD_PER_SECOND
    # one cent more than what leaves room for this launch beside the reserve
    spent = 15.0 - full_run_reserve - benchmark.worst_case_cost_usd(modal_benchmark.GPU, 600) + 0.01
    benchmark.append_ledger_row(ledger, _ledger_row("earlier", "ok", spent))
    dispatch = _Dispatch(_container_result("ok", None))
    plan = _plan(modal_benchmark, bench_config_path, ledger)

    with pytest.raises(benchmark.BudgetExceededError, match=r"over the \$15.00 budget"):
        modal_benchmark.launch(plan, log_path=ledger, dispatch=dispatch)

    _, rejected = _read_rows(ledger)
    assert dispatch.requests == []
    assert (rejected["status"], rejected["charged_usd"]) == ("rejected", 0.0)
    assert rejected["budget"]["allowed"] is False
    assert benchmark.spent_usd(benchmark.read_ledger(ledger)) == pytest.approx(spent)
    # without the reserve the same launch fits: the full run it was kept for is this ledger's to give up
    assert _plan(modal_benchmark, bench_config_path, ledger, "--reserved-full-runs", "0").budget.allowed


@pytest.fixture
def equivalence() -> ModuleType:
    """The tiny CPU Gemma 3 and dataset of the equivalence test; skips without the training packages."""
    pytest.importorskip("torch")
    return importlib.import_module("test_training_equivalence")


def _tiny_inputs(equivalence: ModuleType, run_name: str = "equivalence") -> sft.RunInputs:
    config = equivalence.live_equivalence_config()
    config = replace(config, run=replace(config.run, name=run_name))
    rows, validation = equivalence.train_rows(), equivalence.val_rows()
    return sft.RunInputs(
        config=config,
        identity=train_config.identify_run(config, rows, validation),
        train_rows=rows,
        val_rows=validation,
    )


def _measured_tiny_run(
    equivalence: ModuleType,
    work_dir: Path,
    *,
    max_steps: int | None = None,
    profile_steps: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Train the tiny Gemma 3 through `sft.run_training`, measured; the report, with the summary under `summary`."""
    measurement = benchmark.Measurement()
    with benchmark.measuring(measurement, max_steps=max_steps, profile_steps=profile_steps):
        summary = sft.run_training(
            _tiny_inputs(equivalence),
            checkpoints_dir=work_dir / "checkpoints",
            adapter_dir=work_dir / "adapter",
            cpu_model=equivalence.build_tiny_gemma3(),
        )
    return {**measurement.report(profile_steps=profile_steps), "summary": summary}


def test_a_measured_run_reports_every_step_and_leaves_the_training_classes_as_they_were(
    equivalence: ModuleType, tmp_path: Path
) -> None:
    import peft
    import transformers

    patched = (
        (transformers.Trainer, "__init__"),
        (transformers.Trainer, "train"),
        (transformers.Trainer, "evaluate"),
        (transformers.PreTrainedModel, "from_pretrained"),
        (peft.PeftModel, "__init__"),
    )
    before = [owner.__dict__[name] for owner, name in patched]

    report = _measured_tiny_run(equivalence, tmp_path)

    assert [owner.__dict__[name] for owner, name in patched] == before
    assert len(report["per_step_times_s"]) == equivalence.OPTIMIZER_STEPS
    assert report["logged_steps"] == [1, 2, 3, 4]
    assert len(report["step_losses"]) == len(report["grad_norms"]) == equivalence.OPTIMIZER_STEPS
    assert all(math.isfinite(grad_norm) and grad_norm > 0 for grad_norm in report["grad_norms"])
    # two epoch evaluations while training, then the evaluation of the saved adapter
    assert len(report["eval_losses"]) == len(report["eval_times_s"]) == equivalence.EVALUATION_PASSES
    assert report["eval_losses"][-1] == report["summary"]["eval_metrics"]["eval_loss"]
    assert list(zip(report["eval_steps"], report["eval_phases"], strict=True)) == [
        (2, DURING_TRAIN),
        (4, DURING_TRAIN),
        (4, FINAL),
    ]
    phases = ("prep_s", "model_load_s", "lora_attach_s", "train_s", "eval_s", "save_and_commit_s")
    assert all(report[phase] >= 0 for phase in phases)
    assert report["lora_attach_s"] > 0
    assert report["train_s"] >= sum(report["per_step_times_s"])
    # the model was handed over already built, and the CPU has no memory peaks to read
    assert report["model_load_s"] == 0
    assert sum(report[phase] for phase in phases) == pytest.approx(report["total_container_s"])
    assert (report["peak_allocated_bytes"], report["peak_reserved_bytes"]) == (None, None)
    assert report["process_cpu_s"] > 0
    assert report["peak_rss_bytes"] > 2**20


@pytest.mark.parametrize(("max_steps", "evaluations"), [(1, 2), (3, 3)])
def test_stopping_at_a_step_keeps_the_schedule_of_the_whole_run(
    equivalence: ModuleType, tmp_path: Path, max_steps: int, evaluations: int
) -> None:
    whole = _measured_tiny_run(equivalence, tmp_path / "whole")

    stopped = _measured_tiny_run(equivalence, tmp_path / "stopped", max_steps=max_steps)

    # warm-up to the second step, then a cosine over the four steps of two epochs
    assert whole["learning_rates"] == pytest.approx([0.0, 1e-3, 7.5e-4, 2.5e-4])
    assert stopped["logged_steps"] == list(range(1, max_steps + 1))
    assert len(stopped["per_step_times_s"]) == max_steps
    assert stopped["learning_rates"] == whole["learning_rates"][:max_steps]
    assert stopped["step_losses"] == pytest.approx(whole["step_losses"][:max_steps], abs=1e-6)
    assert stopped["grad_norms"] == pytest.approx(whole["grad_norms"][:max_steps], abs=1e-6)
    # the epoch it stopped in is evaluated and saved, and the saved adapter is evaluated once more
    assert len(stopped["eval_losses"]) == evaluations
    assert all((tmp_path / "stopped" / "adapter" / filename).is_file() for filename in sft.ADAPTER_ARTIFACT_FILES)
    assert stopped["summary"]["train_metrics"]["train_loss"] > 0


def _reversed_within_steps(examples: Sequence[Any], step_size: int) -> tuple[Any, ...]:
    return tuple(example for step in itertools.batched(examples, step_size) for example in reversed(step))


@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_a_within_step_reversed_control_is_the_baseline_training_in_another_order(
    equivalence: ModuleType, tmp_path: Path, batch_size: int
) -> None:
    import transformers

    config = equivalence.live_equivalence_config()
    baseline = equivalence.load_baseline()
    get_train_dataloader = transformers.Trainer.__dict__["get_train_dataloader"]

    with benchmark.measuring(benchmark.Measurement(), control_within_step_reverse=True):
        # the baseline's eight examples per optimizer step, `batch_size` at a time
        control = equivalence._micro_batch_trace(
            config, tmp_path, batch_size, eval_batch_size=config.training.eval_batch_size
        )

    comparison = equivalence.compare_traces(control, baseline.trace, baseline.tolerances)
    assert transformers.Trainer.__dict__["get_train_dataloader"] is get_train_dataloader
    assert len(control.step_losses) == equivalence.OPTIMIZER_STEPS
    # both epochs: every optimizer step has the baseline's eight examples, last one first
    assert control.train_example_order == _reversed_within_steps(
        baseline.trace.train_example_order, equivalence.EFFECTIVE_BATCH_SIZE
    )
    assert control.step_example_fingerprints == baseline.trace.step_example_fingerprints
    # the order is all that tells the two apart: the step losses, the evaluation losses, the LoRA gradients
    # and the saved adapter are the baseline's within the tolerances its fixture froze
    assert set(comparison.mismatches) == {"train_example_order"}, comparison.describe()


def test_a_stop_needs_a_step_to_stop_at() -> None:
    with pytest.raises(ValueError, match="max_steps must be >= 1"):
        benchmark.StopAtStepCallback(0)


def test_profiled_steps_are_summarised_and_left_out_of_the_step_times(equivalence: ModuleType, tmp_path: Path) -> None:
    report = _measured_tiny_run(equivalence, tmp_path, profile_steps=(2, 3))

    profile = report["profile"]
    assert profile["steps"] == [2, 3]
    assert report["profile_steps"] == [2, 3]
    assert profile["operations"]
    assert all(operation["calls"] > 0 for operation in profile["operations"])
    assert any(operation["self_cpu_time"] > 0 for operation in profile["operations"])
    assert "Self CPU" in profile["table"]
    assert len(report["per_step_times_s"]) == equivalence.OPTIMIZER_STEPS
    with pytest.raises(ValueError, match="candidate run was profiled"):
        benchmark.compare_step_times([report], [_report(1.0), _report(1.0)])


class _FakeCuda:
    """Stands in for torch.cuda: one peak, which a reset sets to zero."""

    def __init__(self, peak_bytes: int) -> None:
        self.peak_bytes = peak_bytes

    def get_device_name(self) -> str:
        return "NVIDIA A100-SXM4-80GB"

    def max_memory_allocated(self) -> int:
        return self.peak_bytes

    def max_memory_reserved(self) -> int:
        return self.peak_bytes + 1

    def reset_peak_memory_stats(self) -> None:
        self.peak_bytes = 0

    def synchronize(self) -> None:
        pass


def _fail_at_second_training_step(monkeypatch: pytest.MonkeyPatch, cuda: _FakeCuda | None = None) -> None:
    import transformers

    training_step = transformers.Trainer.training_step

    def out_of_memory_at_second_step(trainer: Any, *args: Any, **kwargs: Any) -> Any:
        if trainer.state.global_step == 1:
            if cuda is not None:
                cuda.peak_bytes = 79_000
            raise MemoryError("CUDA out of memory")
        return training_step(trainer, *args, **kwargs)

    monkeypatch.setattr(transformers.Trainer, "training_step", out_of_memory_at_second_step)


def test_a_run_that_runs_out_of_memory_in_training_has_the_peaks_of_its_load_and_its_training(
    equivalence: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cuda = _FakeCuda(peak_bytes=24_000)
    monkeypatch.setattr(benchmark, "_training_cuda", lambda args: cuda)
    _fail_at_second_training_step(monkeypatch, cuda)
    measurement = benchmark.Measurement()

    with pytest.raises(MemoryError), benchmark.measuring(measurement):
        sft.run_training(
            _tiny_inputs(equivalence),
            checkpoints_dir=tmp_path / "checkpoints",
            adapter_dir=tmp_path / "adapter",
            cpu_model=equivalence.build_tiny_gemma3(),
        )

    report = measurement.report()
    assert (report["load_peak_allocated_bytes"], report["load_peak_reserved_bytes"]) == (24_000, 24_001)
    assert (report["peak_allocated_bytes"], report["peak_reserved_bytes"]) == (79_000, 79_001)
    assert report["device_name"] == "NVIDIA A100-SXM4-80GB"


def test_a_run_that_runs_out_of_memory_while_loading_has_the_peaks_of_its_load_alone(
    equivalence: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(benchmark, "_initialised_cuda", lambda: _FakeCuda(peak_bytes=79_000))
    measurement = benchmark.Measurement()

    with pytest.raises(MemoryError), benchmark.measuring(measurement):
        raise MemoryError("CUDA out of memory")

    report = measurement.report()
    assert (report["load_peak_allocated_bytes"], report["load_peak_reserved_bytes"]) == (79_000, 79_001)
    assert (report["peak_allocated_bytes"], report["peak_reserved_bytes"]) == (None, None)


def test_a_run_that_fails_while_it_is_profiled_leaves_no_profiler_running(
    equivalence: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    _fail_at_second_training_step(monkeypatch)

    with pytest.raises(MemoryError):
        _measured_tiny_run(equivalence, tmp_path, profile_steps=(2, 3))

    assert not torch.autograd._profiler_enabled()


def test_a_run_on_the_cpu_of_a_gpu_machine_reads_nothing_from_the_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    measurement = benchmark.Measurement()
    callback = benchmark.MeasurementCallback(measurement)

    callback.on_train_begin(SimpleNamespace(device=torch.device("cpu")), None, None)
    callback.finish()

    assert measurement.device_name is None
    assert set(measurement.memory.values()) == {None}


def test_a_model_load_inside_a_measured_block_is_timed(equivalence: ModuleType, tmp_path: Path) -> None:
    import transformers

    equivalence.build_tiny_gemma3().model.save_pretrained(tmp_path / "tiny")
    measurement = benchmark.Measurement()

    with benchmark.measuring(measurement):
        transformers.Gemma3ForConditionalGeneration.from_pretrained(tmp_path / "tiny")

    report = measurement.report()
    assert report["model_load_s"] > 0
    assert report["prep_s"] + report["model_load_s"] == pytest.approx(report["total_container_s"])


class _Volume:
    """Stands in for the Modal volume of a container: counts its reloads and commits."""

    def __init__(self) -> None:
        self.reloads = 0
        self.commits = 0

    def reload(self) -> None:
        self.reloads += 1

    def commit(self) -> None:
        self.commits += 1


@pytest.fixture
def container(
    equivalence: ModuleType, modal_benchmark: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[_Volume]:
    """Make this process a benchmark container: a volume under tmp_path, and the tiny Gemma 3 as the model."""
    pytest.importorskip("psutil")
    from train import modal_app

    volume = _Volume()
    monkeypatch.setattr(modal_app, "volume", volume)
    monkeypatch.setattr(modal_app, "VOLUME_MOUNT_PATH", str(tmp_path / "vol"))
    monkeypatch.setattr(modal_benchmark, "SCRATCH_DIR", tmp_path / "scratch")
    monkeypatch.setattr(
        sft, "run_training", functools.partial(sft.run_training, cpu_model=equivalence.build_tiny_gemma3())
    )
    # training on Modal points the Hugging Face caches at the volume; these restore them after the test
    for name in ("HF_HOME", "HF_XET_CACHE"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    yield volume


def _container_request(
    equivalence: ModuleType, mode: str, max_steps: int | None, *, control_within_step_reverse: bool = False
) -> dict[str, Any]:
    inputs = _tiny_inputs(equivalence, run_name=BENCH_RUN_NAME)
    return {
        "run_name": BENCH_RUN_NAME,
        "run_id": inputs.identity.run_id,
        "mode": mode,
        "max_steps": max_steps,
        "profile_steps": None,
        "control_within_step_reverse": control_within_step_reverse,
        "config_dict": train_config.config_to_dict(inputs.config),
        "train_rows": inputs.train_rows,
        "val_rows": inputs.val_rows,
    }


def test_a_short_run_in_the_container_never_puts_an_adapter_where_inference_looks(
    equivalence: ModuleType,
    modal_benchmark: ModuleType,
    container: _Volume,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_training = sft.run_training
    adapter_dirs: list[Path] = []
    files_on_volume: list[Path] = []

    def run_and_look(*args: Any, **kwargs: Any) -> dict[str, Any]:
        summary = run_training(*args, **kwargs)
        # looked at before anything could be cleaned up: the whole adapter is saved by now
        assert all((kwargs["adapter_dir"] / filename).is_file() for filename in sft.ADAPTER_ARTIFACT_FILES)
        adapter_dirs.append(kwargs["adapter_dir"])
        files_on_volume.extend(path for path in (tmp_path / "vol").rglob("*") if path.is_file())
        return summary

    monkeypatch.setattr(sft, "run_training", run_and_look)

    result = modal_benchmark.measured_run(_container_request(equivalence, "short", 3))

    measurement = result["measurement"]
    assert (result["status"], result["error"]) == ("ok", None)
    assert result["summary"]["train_metrics"]["train_loss"] > 0
    assert measurement["logged_steps"] == [1, 2, 3]
    assert measurement["container_start_s"] > 0
    assert (container.reloads, container.commits) == (1, 0)
    assert files_on_volume == []
    assert not (tmp_path / "vol" / "runs").exists()
    # the container's own disk is given back too
    [adapter_dir] = adapter_dirs
    assert not adapter_dir.exists()
    json.dumps(result, allow_nan=False)


def test_the_container_names_the_volume_cache_before_it_starts_measuring(
    equivalence: ModuleType,
    modal_benchmark: ModuleType,
    container: _Volume,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    measuring = benchmark.measuring
    caches: list[str | None] = []

    def measuring_with_cache_noted(*args: Any, **kwargs: Any) -> Any:
        caches.append(os.environ.get("HF_HOME"))
        return measuring(*args, **kwargs)

    # `measuring` is what first imports Transformers there
    monkeypatch.setattr(benchmark, "measuring", measuring_with_cache_noted)

    modal_benchmark.measured_run(_container_request(equivalence, "short", 1))

    assert caches == [str(tmp_path / "vol" / "hf_cache")]


def test_a_control_run_in_the_container_trains_every_step_on_its_examples_in_reverse(
    equivalence: ModuleType, modal_benchmark: ModuleType, container: _Volume
) -> None:
    steps = 3
    examples_per_step = equivalence.EFFECTIVE_BATCH_SIZE
    recorder = equivalence.TraceRecorder()

    with equivalence.recording(recorder):
        result = modal_benchmark.measured_run(
            _container_request(equivalence, "short", steps, control_within_step_reverse=True)
        )

    baseline_order = equivalence.load_baseline().trace.train_example_order
    assert (result["status"], result["error"]) == ("ok", None)
    # two steps of the first epoch and one of the second
    assert tuple(recorder.train_example_order) == _reversed_within_steps(
        baseline_order[: steps * examples_per_step], examples_per_step
    )


def test_a_full_run_in_the_container_keeps_its_adapter_on_the_volume(
    equivalence: ModuleType, modal_benchmark: ModuleType, container: _Volume, tmp_path: Path
) -> None:
    request = _container_request(equivalence, "full", None)
    adapter_dir = tmp_path / "vol" / "runs" / BENCH_RUN_NAME / request["run_id"] / "adapter"

    result = modal_benchmark.measured_run(request)
    delivered_again = modal_benchmark.measured_run(request)

    assert (result["status"], result["error"]) == ("ok", None)
    assert result["measurement"]["logged_steps"] == [1, 2, 3, 4]
    assert container.commits == 1
    assert all((adapter_dir / filename).is_file() for filename in sft.ADAPTER_ARTIFACT_FILES)
    assert delivered_again["status"] == "failed"
    assert "no optimizer step ran" in delivered_again["error"]


def test_a_run_that_fails_in_the_container_returns_what_it_measured(
    equivalence: ModuleType, modal_benchmark: ModuleType, container: _Volume, monkeypatch: pytest.MonkeyPatch
) -> None:
    def out_of_memory(*args: Any, **kwargs: Any) -> None:
        raise MemoryError("CUDA out of memory")

    monkeypatch.setattr(sft, "run_training", out_of_memory)

    result = modal_benchmark.measured_run(_container_request(equivalence, "short", 3))

    assert (result["status"], result["error"]) == ("failed", "MemoryError: CUDA out of memory")
    assert result["summary"] is None
    assert result["measurement"]["total_container_s"] > 0
    assert result["measurement"]["train_s"] == 0
