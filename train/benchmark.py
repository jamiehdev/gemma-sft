"""Measurement, cost and budget of training runs for a performance hill climb; nothing here imports Modal.

Three parts:
- what one run did: training that runs inside `measuring` has its phases and optimizer steps timed, its
  GPU memory peaks read and its logged losses kept, all from outside the training code
- what runs cost: Modal's prices, the worst case of one attempt, and a ledger in runs/hill_climb_log.jsonl
  that gets a row for every launch, failed ones included. A launch starts only when its estimate fits in
  what is left of the budget. That is a guard on estimates, not a cap on the bill: see `BUDGET_NOTE`
- what runs say: the noise between repeat runs, and whether a candidate is faster or trains differently
  by more than that noise. The loss-curve limits of the baseline are frozen once, from its repeat runs
  and a control run that trains the same in another order, and every candidate is checked against them

Transformers reads HF_HOME once, when it is imported, and a container names its cache after this module
is imported. So nothing here imports Transformers, PEFT or huggingface_hub before `measuring` runs.

    python -m train.benchmark summary
    python -m train.benchmark compare --baseline hc-base-1 hc-base-2 --candidate hc-fused-1
    python -m train.benchmark freeze-limits --run-names hc-base-d0-1 hc-base-d0-2 hc-base-d0-ctrl
    python -m train.benchmark check-candidate --run-name hc-fused-1
"""

from __future__ import annotations

import argparse
import fcntl
import functools
import hashlib
import itertools
import json
import math
import re
import resource
import statistics
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    from train import run_metrics, train_config
except ImportError:
    import run_metrics
    import train_config

# per second, read from https://modal.com/pricing on 2026-12-25
GPU_USD_PER_SECOND: Mapping[str, float] = {
    "H100": 0.001192,
    "A100-80GB": 0.000747,
    "A100-40GB": 0.000608,
    "L40S": 0.000553,
    "A10": 0.000275,
    "L4": 0.000206,
    "T4": 0.000150,
}
# per physical core, and per GiB, of whichever is more of what a container reserves and what it uses
CPU_USD_PER_CORE_SECOND = 0.0000131
MEMORY_USD_PER_GIB_SECOND = 0.00000222
# a benchmark container reserves the first of each pair and Modal holds it to the second, so an attempt
# is billed for no less than the reservation and is budgeted at the limit for all of its time
RESERVED_CPU_CORES = 2.0
CPU_CORES_LIMIT = 8.0
RESERVED_MEMORY_GIB = 16
MEMORY_GIB_LIMIT = 64

DEFAULT_GPU = "A100-80GB"
GPU_ENV = "GEMMA_SFT_BENCH_GPU"
SHORT_MODE = "short"
FULL_MODE = "full"
MODES = (SHORT_MODE, FULL_MODE)
DEFAULT_TIMEOUT_S: Mapping[str, int] = {SHORT_MODE: 600, FULL_MODE: 1800}
TIMEOUT_ENV: Mapping[str, str] = {
    SHORT_MODE: "GEMMA_SFT_BENCH_SHORT_TIMEOUT_S",
    FULL_MODE: "GEMMA_SFT_BENCH_FULL_TIMEOUT_S",
}
# Modal may run an H100 request on an H200 at the H100's price; the "!" asks for the H100 itself
MODAL_GPU_REQUESTS: Mapping[str, str] = {"H100": "H100!"}
# no benchmark function may run longer, whatever the environment asks for
MAX_TIMEOUT_S = 3600
# a container is billed while it starts: the image, the imports and the volume mount
STARTUP_TIMEOUT_S = 300
DEFAULT_SHORT_STEPS = 30
# the first optimizer steps pay for CUDA start-up and allocator growth, and are left out of the step statistics
WARMUP_STEPS = 5

DEFAULT_BUDGET_USD = 15.00
DEFAULT_RESERVED_FULL_RUNS = 1
# the dearest tier a run can ask for, so the reserve holds whichever tier the full run goes to
DEFAULT_RESERVE_GPU = max(GPU_USD_PER_SECOND, key=GPU_USD_PER_SECOND.__getitem__)
LEDGER_PATH = train_config.PROJECT_ROOT / "runs" / "hill_climb_log.jsonl"
LIMITS_PATH = train_config.PROJECT_ROOT / "runs" / "gpu_baseline_limits.json"
STATUS_REJECTED = "rejected"
STATUS_LAUNCHED = "launched"
STATUS_OK = "ok"
STATUS_FAILED = "failed"
# the caller stopped waiting before the container reported back: the run may still be going, and billing
STATUS_UNKNOWN = "unknown"
STATUSES = (STATUS_REJECTED, STATUS_LAUNCHED, STATUS_OK, STATUS_FAILED, STATUS_UNKNOWN)
BUDGET_NOTE = (
    "The budget is a guard on this ledger's estimates for a single attempt per launch, not a cap on the bill: "
    "Modal can start a crashed container again whatever `retries` says, and a timeout can overrun a little. "
    "Set a spend limit on the Modal workspace to cap what is billed."
)

# when an evaluation ran: as part of training, or afterwards on the restored best adapter
EVAL_DURING_TRAIN = "during_train"
EVAL_FINAL_RESTORED_BEST = "final_restored_best"

# a candidate's losses may differ from the baseline's by this many times what baseline repeats differ by
LOSS_SPREAD_MULTIPLIER = 3.0
# and by at least this much, for baselines that repeat exactly
LOSS_SPREAD_FLOOR = 1e-3
# a candidate is faster only by more than this many times the spread of the repeat runs' step times
TIMING_NOISE_MULTIPLIER = 2.0
# what a run must share with the runs of frozen limits for its loss curve to compare with theirs
LIMIT_KEYS = ("gpu", "data_hash", "max_steps")
# what a candidate must share with a baseline for its step times to compare too: the very device model,
# because one tier can be two of them, such as the SXM4 and the PCIe A100
COMPARED_FACTS = ("gpu", "device_name", "data_hash")
# what makes runs repeats of one another: everything but their names
REPEAT_FACTS = (*COMPARED_FACTS, "max_steps", "config", "code")
# the keys of a config's run section that name a run, and say nothing of how it trains
RUN_NAMING_KEYS = ("name", "output_dir")

PROFILE_ROW_LIMIT = 25


class BudgetExceededError(RuntimeError):
    """A launch whose worst case does not fit in what is left of the budget."""


def validate_gpu(gpu: str) -> str:
    if gpu not in GPU_USD_PER_SECOND:
        raise ValueError(f"Unsupported gpu {gpu!r}; expected one of {sorted(GPU_USD_PER_SECOND)}")
    return gpu


def modal_gpu_request(gpu: str) -> str:
    """What to ask Modal for to get this tier and no other."""
    return MODAL_GPU_REQUESTS.get(validate_gpu(gpu), gpu)


def is_device_of_tier(device_name: str, gpu: str) -> bool:
    """Whether the name CUDA gives a device, such as `NVIDIA A100-SXM4-80GB`, is of this tier.

    Modal's A10 calls itself an A10G.
    """
    return all(re.search(rf"\b{re.escape(part)}G?\b", device_name) for part in validate_gpu(gpu).split("-"))


def validate_mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {list(MODES)}")
    return mode


def gpu_from_environment(environ: Mapping[str, str]) -> str:
    """The one GPU tier this process benchmarks on: GEMMA_SFT_BENCH_GPU, or the default."""
    return validate_gpu(environ.get(GPU_ENV, DEFAULT_GPU))


def timeout_from_environment(mode: str, environ: Mapping[str, str]) -> int:
    """Seconds a benchmark function of this mode may run: its default, or the environment's, never over the cap."""
    variable = TIMEOUT_ENV[validate_mode(mode)]
    raw = environ.get(variable)
    if raw is None:
        return DEFAULT_TIMEOUT_S[mode]
    if not raw.isdecimal() or not 1 <= int(raw) <= MAX_TIMEOUT_S:
        raise ValueError(f"{variable} must be a whole number of seconds from 1 to {MAX_TIMEOUT_S}, got {raw!r}")
    return int(raw)


def worst_case_usd_per_second(gpu: str) -> float:
    return (
        GPU_USD_PER_SECOND[validate_gpu(gpu)]
        + CPU_CORES_LIMIT * CPU_USD_PER_CORE_SECOND
        + MEMORY_GIB_LIMIT * MEMORY_USD_PER_GIB_SECOND
    )


def worst_case_seconds(timeout_s: int, startup_timeout_s: int = STARTUP_TIMEOUT_S) -> int:
    """The longest a single attempt should be billed for: both its phases have a timeout.

    It is an estimate. Modal can start a crashed container again, and a timeout can overrun a little.
    """
    return startup_timeout_s + timeout_s


def worst_case_cost_usd(gpu: str, timeout_s: int, startup_timeout_s: int = STARTUP_TIMEOUT_S) -> float:
    return worst_case_seconds(timeout_s, startup_timeout_s) * worst_case_usd_per_second(gpu)


def estimate_cost_usd(gpu: str, *, billed_s: float, cpu_core_s: float, peak_memory_gib: float) -> float:
    """What a finished run cost, estimated from what its container measured.

    The CPU time counts every CPU second as a whole physical core, and the memory is the peak for the
    whole time, so both err on the dear side. Neither is billed for less than the container reserves.
    """
    cpu_core_seconds = max(cpu_core_s, RESERVED_CPU_CORES * billed_s)
    memory_gib_seconds = max(peak_memory_gib, RESERVED_MEMORY_GIB) * billed_s
    return (
        billed_s * GPU_USD_PER_SECOND[validate_gpu(gpu)]
        + cpu_core_seconds * CPU_USD_PER_CORE_SECOND
        + memory_gib_seconds * MEMORY_USD_PER_GIB_SECOND
    )


def reserved_for_full_runs_usd(mode: str, *, reserved_full_runs: int, reserve_gpu: str, full_timeout_s: int) -> float:
    """The worst case of the full runs still to come; a full launch is one of them itself."""
    if reserved_full_runs < 0:
        raise ValueError(f"reserved full runs must be >= 0, got {reserved_full_runs}")
    still_to_come = reserved_full_runs - (validate_mode(mode) == FULL_MODE)
    return max(still_to_come, 0) * worst_case_cost_usd(reserve_gpu, full_timeout_s)


@contextmanager
def _ledger_lock(path: Path) -> Iterator[None]:
    """Hold the ledger's lock, waiting while another process or thread holds it.

    The lock is flock on `<ledger>.lock`, which stays behind. It is held for a read or an append, and
    for the two together when a launch is budgeted, but never while a run is under way.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(f"{path.name}.lock").open("a", encoding="utf-8") as lock_file:
        # closing the file releases the lock
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        yield


def read_ledger(path: Path) -> list[dict[str, Any]]:
    """Every row of the ledger, oldest first; a ledger that does not exist yet has none.

    A row that cannot be read fails the call: a launch is never budgeted on a ledger with a gap in it.
    """
    if not path.exists():
        return []
    with _ledger_lock(path):
        return _read_locked_ledger(path)


def _read_locked_ledger(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: not JSON: {exc.msg}") from exc
        charged = row.get("charged_usd") if isinstance(row, dict) else None
        well_formed = (
            isinstance(row, dict)
            and isinstance(row.get("attempt_id"), str)
            and row.get("status") in STATUSES
            and isinstance(charged, (int, float))
            and not isinstance(charged, bool)
            and math.isfinite(charged)
            and charged >= 0
        )
        if not well_formed:
            raise ValueError(f"{path}:{line_number}: a ledger row needs an attempt_id, a status and a charged_usd")
        rows.append(row)
    return rows


def append_ledger_row(path: Path, row: Mapping[str, Any]) -> None:
    with _ledger_lock(path):
        _append_to_locked_ledger(path, row)


def _append_to_locked_ledger(path: Path, row: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(run_metrics.null_non_finite(row), allow_nan=False) + "\n")


def latest_rows(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The last row of every attempt, in the order the attempts started."""
    latest: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        latest[row["attempt_id"]] = row
    return list(latest.values())


def spent_usd(rows: Sequence[Mapping[str, Any]]) -> float:
    """What the attempts are estimated to have cost: each one's last row, its worst case until it reports back."""
    return sum(row["charged_usd"] for row in latest_rows(rows))


@dataclass(frozen=True)
class BudgetCheck:
    budget_usd: float
    already_spent_usd: float
    reserved_for_full_runs_usd: float
    worst_case_cost_usd: float

    @property
    def committed_usd(self) -> float:
        return self.already_spent_usd + self.reserved_for_full_runs_usd + self.worst_case_cost_usd

    @property
    def allowed(self) -> bool:
        return self.committed_usd <= self.budget_usd

    def refusal(self) -> str:
        return (
            f"${self.already_spent_usd:.2f} spent + ${self.reserved_for_full_runs_usd:.2f} reserved for full runs "
            f"+ ${self.worst_case_cost_usd:.2f} worst case of this launch is over the ${self.budget_usd:.2f} budget"
        )

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "committed_usd": self.committed_usd, "allowed": self.allowed}


def check_budget(
    rows: Sequence[Mapping[str, Any]],
    *,
    worst_case_usd: float,
    reserved_usd: float,
    budget_usd: float = DEFAULT_BUDGET_USD,
) -> BudgetCheck:
    """Whether one more launch fits: what is spent, what full runs are owed and its own worst case, within the budget."""
    return BudgetCheck(
        budget_usd=budget_usd,
        already_spent_usd=spent_usd(rows),
        reserved_for_full_runs_usd=reserved_usd,
        worst_case_cost_usd=worst_case_usd,
    )


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def code_version(project_root: Path = train_config.PROJECT_ROOT) -> dict[str, Any]:
    """The commit a run's code is at, and a hash of its uncommitted changes to tracked files, or None without any."""

    def git(*arguments: str) -> str:
        return subprocess.run(["git", *arguments], cwd=project_root, check=True, capture_output=True, text=True).stdout

    uncommitted = git("diff", "HEAD")
    return {
        "commit": git("rev-parse", "HEAD").strip(),
        "uncommitted_sha256": hashlib.sha256(uncommitted.encode("utf-8")).hexdigest() if uncommitted else None,
    }


@dataclass
class AttemptOutcome:
    """What the body of `logged_attempt` heard from the container before it ended; unknown until it reports."""

    status: str = STATUS_UNKNOWN
    charged_usd: float | None = None
    error: str | None = "the attempt ended without reporting a result"
    details: Mapping[str, Any] | None = None

    def succeed(self, charged_usd: float, details: Mapping[str, Any]) -> None:
        self.status = STATUS_OK
        self.charged_usd = charged_usd
        self.error = None
        self.details = details

    def fail(self, error: str, details: Mapping[str, Any] | None = None) -> None:
        self.status = STATUS_FAILED
        self.charged_usd = None
        self.error = error
        self.details = details


@contextmanager
def logged_attempt(
    path: Path,
    attempt: Mapping[str, Any],
    *,
    gpu: str,
    worst_case_usd: float,
    budget: BudgetCheck | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> Iterator[AttemptOutcome]:
    """Give one launch its ledger rows: one before it starts, and one when it ends, however it ends.

    A launch with a `budget` is checked against the ledger as it is now, not as it was when the launch was
    planned. The check and the first row are one step under the ledger's lock, so two launches cannot both
    take the same money. One that does not fit gets a rejected row, and the body never runs.

    The first row charges the worst case. The second charges less only when the container has reported
    back: what it reported for a success, and for a failure the time the body took at the worst-case rate,
    because the caller waited at least as long as the container was billed. Anything else, an interrupt or
    a lost connection say, tells nothing of the container, which may still be running. That launch is
    `unknown` and stays charged at its worst case, whatever time the caller waited.
    """
    with _ledger_lock(path):
        if budget is not None:
            budget = replace(budget, already_spent_usd=spent_usd(_read_locked_ledger(path)))
            attempt = {**attempt, "budget": budget.to_dict()}
            if not budget.allowed:
                error = budget.refusal()
                rejected = {"status": STATUS_REJECTED, "timestamp_utc": utc_now(), "charged_usd": 0.0, "error": error}
                _append_to_locked_ledger(path, {**attempt, **rejected})
                raise BudgetExceededError(error)
        launched = {"status": STATUS_LAUNCHED, "timestamp_utc": utc_now(), "charged_usd": worst_case_usd}
        _append_to_locked_ledger(path, {**attempt, **launched})
    outcome = AttemptOutcome()
    started = clock()
    try:
        yield outcome
    except BaseException as exc:
        if outcome.status == STATUS_UNKNOWN:
            outcome.error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        wall_s = clock() - started
        charged_usd = worst_case_usd
        if outcome.status == STATUS_OK and outcome.charged_usd is not None:
            charged_usd = outcome.charged_usd
        elif outcome.status == STATUS_FAILED:
            charged_usd = min(worst_case_usd, wall_s * worst_case_usd_per_second(gpu))
        append_ledger_row(
            path,
            {
                **attempt,
                **(outcome.details or {}),
                "status": outcome.status,
                "timestamp_utc": utc_now(),
                "charged_usd": charged_usd,
                "wall_s": wall_s,
                "error": outcome.error,
            },
        )


def total_optimizer_steps(train_row_count: int, training: train_config.TrainingConfig) -> int:
    """Optimizer steps of a whole run, as the Trainer counts them: the last step of an epoch may be short."""
    batches_per_epoch = math.ceil(train_row_count / training.batch_size)
    return training.epochs * math.ceil(batches_per_epoch / training.grad_accum)


def parse_profile_steps(text: str, *, last_step: int) -> tuple[int, int] | None:
    """`FIRST:LAST` as the optimizer steps to profile, both included; an empty text profiles nothing."""
    if not text:
        return None
    first_text, separator, last_text = text.partition(":")
    if not separator or not first_text.isdecimal() or not last_text.isdecimal():
        raise ValueError(f"profile steps must be FIRST:LAST, such as 10:14, got {text!r}")
    first, last = int(first_text), int(last_text)
    if not 1 <= first <= last <= last_step:
        raise ValueError(f"profile steps must be within 1 to {last_step} with FIRST <= LAST, got {text!r}")
    return first, last


@dataclass(frozen=True)
class Span:
    name: str
    start: float
    end: float

    @property
    def seconds(self) -> float:
        return self.end - self.start


class Measurement:
    """What one run's container measured: timed spans, optimizer step times, memory peaks and logged losses."""

    def __init__(self, *, container_start_s: float = 0.0, clock: Callable[[], float] = time.perf_counter) -> None:
        self.clock = clock
        self.container_start_s = container_start_s
        self.started_at = clock()
        self.spans: list[Span] = []
        self._open_spans: dict[str, int] = {}
        self.per_step_times_s: list[float] = []
        self.checkpoint_save_times_s: list[float] = []
        self.logged_steps: list[int] = []
        self.step_losses: list[float | None] = []
        self.grad_norms: list[float | None] = []
        self.learning_rates: list[float | None] = []
        # one entry of each per evaluation: the optimizer step it ran at, the phase of the run, and its loss
        self.eval_steps: list[int] = []
        self.eval_phases: list[str] = []
        self.eval_losses: list[float | None] = []
        self.device_name: str | None = None
        # a run that failed before training has the peaks of its load alone, one that failed later has both
        self.memory: dict[str, int | None] = {
            "load_peak_allocated_bytes": None,
            "load_peak_reserved_bytes": None,
            "peak_allocated_bytes": None,
            "peak_reserved_bytes": None,
        }
        self.profile: dict[str, Any] | None = None

    @contextmanager
    def span(self, name: str) -> Iterator[None]:
        """Time the block under `name`; a block inside another of the same name is part of the outer one."""
        depth = self._open_spans.get(name, 0)
        self._open_spans[name] = depth + 1
        start = self.clock()
        try:
            yield
        finally:
            self._open_spans[name] = depth
            if depth == 0:
                self.spans.append(Span(name=name, start=start, end=self.clock()))

    def _seconds(self, name: str) -> float:
        return sum(span.seconds for span in self.spans if span.name == name)

    def report(
        self, *, warmup_steps: int = WARMUP_STEPS, profile_steps: tuple[int, int] | None = None
    ) -> dict[str, Any]:
        """Every measurement of the run so far, as JSON-shaped data.

        The phases add up to `total_container_s`. `train_s` is the Trainer's training without its
        evaluations, `eval_s` is every evaluation, and `prep_s` and `save_and_commit_s` are whatever
        else ran before training began and after it ended. A run that never reached training has all
        of its time in `prep_s`, the model load and the LoRA attachment.
        """
        finished_at = self.clock()
        train_spans = [span for span in self.spans if span.name == "train"]
        train_start = train_spans[0].start if train_spans else finished_at
        train_end = train_spans[-1].end if train_spans else finished_at
        evaluations = [span for span in self.spans if span.name == "evaluate"]
        eval_in_train_s = sum(span.seconds for span in evaluations if train_start <= span.start < train_end)
        eval_after_train_s = sum(span.seconds for span in evaluations if span.start >= train_end)
        before_train = {name: self._seconds(name) for name in ("volume_reload", "model_load", "lora_attach")}
        usage = _process_usage()
        return {
            "container_start_s": self.container_start_s,
            "volume_reload_s": before_train["volume_reload"],
            "prep_s": train_start - self.started_at - sum(before_train.values()),
            "model_load_s": before_train["model_load"],
            "lora_attach_s": before_train["lora_attach"],
            "train_s": train_end - train_start - eval_in_train_s,
            "eval_s": eval_in_train_s + eval_after_train_s,
            "save_and_commit_s": finished_at - train_end - eval_after_train_s,
            "total_container_s": self.container_start_s + finished_at - self.started_at,
            "eval_times_s": [span.seconds for span in evaluations],
            "checkpoint_save_s": sum(self.checkpoint_save_times_s),
            "per_step_times_s": list(self.per_step_times_s),
            **step_time_stats(self.per_step_times_s, warmup_steps=warmup_steps, profile_steps=profile_steps),
            "device_name": self.device_name,
            **self.memory,
            **_overall_memory_peaks(self.memory),
            "logged_steps": list(self.logged_steps),
            "step_losses": list(self.step_losses),
            "grad_norms": list(self.grad_norms),
            "learning_rates": list(self.learning_rates),
            "eval_steps": list(self.eval_steps),
            "eval_phases": list(self.eval_phases),
            "eval_losses": list(self.eval_losses),
            "profile_steps": list(profile_steps) if profile_steps else None,
            "profile": self.profile,
            **usage,
        }


def _process_usage() -> dict[str, float]:
    """CPU seconds and peak resident memory of this process and the children it has waited for."""
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    # ru_maxrss is in bytes on macOS and in KiB on Linux
    rss_unit = 1 if sys.platform == "darwin" else 1024
    return {
        "process_cpu_s": own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime,
        "peak_rss_bytes": max(own.ru_maxrss, children.ru_maxrss) * rss_unit,
    }


def _overall_memory_peaks(memory: Mapping[str, int | None]) -> dict[str, int | None]:
    """The GPU memory peaks of the whole run, the model load included; None where no GPU was measured."""
    overall: dict[str, int | None] = {}
    for kind in ("allocated", "reserved"):
        peaks = [memory[f"load_peak_{kind}_bytes"], memory[f"peak_{kind}_bytes"]]
        measured = [peak for peak in peaks if peak is not None]
        overall[f"overall_peak_{kind}_bytes"] = max(measured) if measured else None
    return overall


def step_time_stats(
    per_step_times_s: Sequence[float],
    *,
    warmup_steps: int = WARMUP_STEPS,
    profile_steps: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Median and mean seconds per optimizer step after the warm-up steps, without the profiled steps."""
    first_profiled, last_profiled = profile_steps or (0, 0)
    timed = [
        seconds
        for step, seconds in enumerate(per_step_times_s, start=1)
        if step > warmup_steps and not first_profiled <= step <= last_profiled
    ]
    return {
        "warmup_steps": warmup_steps,
        "timed_steps": len(timed),
        "median_step_s": statistics.median(timed) if timed else None,
        "mean_step_s": statistics.fmean(timed) if timed else None,
    }


def with_estimated_cost(report: Mapping[str, Any], gpu: str) -> dict[str, Any]:
    """A report with what its run cost on this GPU tier, from the container's own time, CPU and memory."""
    return {
        **report,
        "gpu": gpu,
        "estimated_cost_usd": estimate_cost_usd(
            gpu,
            billed_s=report["total_container_s"],
            cpu_core_s=report["process_cpu_s"],
            peak_memory_gib=report["peak_rss_bytes"] / 2**30,
        ),
    }


def _training_cuda(args: Any) -> Any:
    """torch.cuda when the Trainer with these arguments trains on a GPU, else None.

    A Trainer can train on the CPU of a machine that has a GPU, and then the GPU says nothing of the run.
    """
    if args.device.type != "cuda":
        return None
    import torch

    return torch.cuda


def _initialised_cuda() -> Any:
    """torch.cuda when this process has put something on a GPU, else None."""
    import torch

    return torch.cuda if torch.cuda.is_initialized() else None


def _trainer_callback_class(callback_class: type) -> Any:
    """One of the callback classes below as a TrainerCallback, which has a method for every Trainer event."""
    from transformers import TrainerCallback

    return type(callback_class.__name__, (callback_class, TrainerCallback), {})


class StopAtStepCallback:
    """Ends training once `max_steps` optimizer steps have run.

    The Trainer is never told: its schedule is still that of the whole run, so the steps that do run
    get the learning rates the full run gives them.
    """

    def __init__(self, max_steps: int) -> None:
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        self.max_steps = max_steps

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if state.global_step >= self.max_steps:
            control.should_training_stop = True


class MeasurementCallback:
    """Times every optimizer step, reads the GPU memory peaks and keeps the logged losses."""

    def __init__(self, measurement: Measurement) -> None:
        self.measurement = measurement
        self._cuda: Any = None
        self._training_began = False
        self._eval_phase = EVAL_DURING_TRAIN
        self._step_started = 0.0
        self._last_event = 0.0

    def _now(self) -> float:
        # pending GPU work belongs to the step that queued it
        if self._cuda is not None:
            self._cuda.synchronize()
        return self.measurement.clock()

    def _read_memory_peaks(self, prefix: str) -> None:
        if self._cuda is None:
            return
        self.measurement.device_name = self._cuda.get_device_name()
        self.measurement.memory[f"{prefix}_allocated_bytes"] = self._cuda.max_memory_allocated()
        self.measurement.memory[f"{prefix}_reserved_bytes"] = self._cuda.max_memory_reserved()

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self._cuda = _training_cuda(args)
        self._last_event = self._now()
        self._read_memory_peaks("load_peak")
        if self._cuda is not None:
            self._cuda.reset_peak_memory_stats()
        self._training_began = True

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self._step_started = self._now()

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self._last_event = self._now()
        self.measurement.per_step_times_s.append(self._last_event - self._step_started)

    def on_evaluate(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self._last_event = self._now()

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        # a checkpoint is saved straight after the step or the evaluation before it
        saved_at = self._now()
        self.measurement.checkpoint_save_times_s.append(saved_at - self._last_event)
        self._last_event = saved_at

    def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any) -> None:
        logs = logs or {}
        if "loss" in logs:
            self.measurement.logged_steps.append(state.global_step)
            self.measurement.step_losses.append(logs["loss"])
            self.measurement.grad_norms.append(logs.get("grad_norm"))
            self.measurement.learning_rates.append(logs.get("learning_rate"))
        if "eval_loss" in logs:
            self.measurement.eval_steps.append(state.global_step)
            self.measurement.eval_phases.append(self._eval_phase)
            self.measurement.eval_losses.append(logs["eval_loss"])

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        # the Trainer has loaded the best adapter back by now, and later evaluations score that one
        self._eval_phase = EVAL_FINAL_RESTORED_BEST

    def finish(self) -> None:
        """Read the last memory peaks, however the run ended: a run that ran out of memory has them too."""
        if self._training_began:
            self._read_memory_peaks("peak")
            return
        # no Trainer has named its device, so what the load put on a GPU is all there is to go by
        self._cuda = _initialised_cuda()
        self._read_memory_peaks("load_peak")


class ProfilerCallback:
    """Profiles optimizer steps `first_step` to `last_step` with the PyTorch profiler and keeps a summary.

    Profiling slows the steps it covers, so a run that is timed has none of this.
    """

    def __init__(self, measurement: Measurement, first_step: int, last_step: int) -> None:
        self.measurement = measurement
        self.first_step = first_step
        self.last_step = last_step
        self._on_cuda = False
        self._profiler: Any = None

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if state.global_step + 1 != self.first_step:
            return
        from torch.profiler import ProfilerActivity, profile

        activities = [ProfilerActivity.CPU]
        self._on_cuda = _training_cuda(args) is not None
        if self._on_cuda:
            activities.append(ProfilerActivity.CUDA)
        self._profiler = profile(activities=activities)
        self._profiler.start()

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if state.global_step >= self.last_step:
            self._finish()

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self._finish()

    def stop(self) -> Any:
        """Stop the profiler and return it, or None when none is running.

        A run that fails while it is profiled is stopped here alone: it did not run the steps a summary names.
        """
        profiler, self._profiler = self._profiler, None
        if profiler is not None:
            profiler.stop()
        return profiler

    def _finish(self) -> None:
        profiler = self.stop()
        if profiler is None:
            return
        averages = profiler.key_averages()
        sort_key = "self_cuda_time_total" if self._on_cuda else "self_cpu_time_total"
        by_self_time = sorted(
            averages, key=lambda event: (event.self_device_time_total, event.self_cpu_time_total), reverse=True
        )
        self.measurement.profile = {
            "steps": [self.first_step, self.last_step],
            "time_unit": "microseconds",
            "operations": [
                {
                    "name": event.key,
                    "calls": event.count,
                    "self_cpu_time": event.self_cpu_time_total,
                    "cpu_time": event.cpu_time_total,
                    "self_device_time": event.self_device_time_total,
                    "device_time": event.device_time_total,
                }
                for event in by_self_time[:PROFILE_ROW_LIMIT]
            ],
            "table": averages.table(sort_by=sort_key, row_limit=PROFILE_ROW_LIMIT),
        }


def validate_within_step_reverse(example_count: int, *, batch_size: int, grad_accum: int) -> None:
    """Refuse a reversal that would not keep the micro-batches of an epoch's short last step.

    Five examples in batches of two are (a, b), (c, d), (e); reversed they would be (e, d), (c, b), (a).
    Those are other batches, and a loss that is a mean per batch weighs their examples differently.
    A short step of one short batch is that batch reversed, and is kept.
    """
    short_last_step = example_count % (batch_size * grad_accum)
    if short_last_step > batch_size and short_last_step % batch_size:
        raise ValueError(
            f"the last optimizer step of an epoch has {short_last_step} examples, not a whole number of "
            f"batches of {batch_size}: reversed, it would not train on the same batches"
        )


class WithinStepReversedSampler:
    """A sampler's own indices, with the `step_size` examples of every optimizer step in reverse order.

    The indices are drawn from the base sampler as a DataLoader draws them, once an epoch, so every
    optimizer step of every epoch has the examples it has without this, last one first. The short last
    step of an epoch is reversed too. Whatever else the base sampler has, `set_epoch` included, is its own.
    """

    def __init__(self, sampler: Any, step_size: int) -> None:
        self.sampler = sampler
        self.step_size = step_size

    def __iter__(self) -> Iterator[int]:
        for step_indices in itertools.batched(self.sampler, self.step_size):
            yield from reversed(step_indices)

    def __len__(self) -> int:
        return len(self.sampler)

    def __getattr__(self, name: str) -> Any:
        if name == "sampler":
            # not set yet, as when the object is copied: asking the base sampler would never end
            raise AttributeError(name)
        return getattr(self.sampler, name)


def reverse_within_steps(dataloader: Any, grad_accum: int) -> None:
    """Make a training DataLoader give every optimizer step its own examples in reverse order.

    The DataLoader keeps its batch sampler, with the batch size and the collator it had. Only the index
    sampler under it is wrapped, so `batch_size * grad_accum` indices at a time come out last one first.
    That is where the indices come from in a DataLoader built with a `sampler`, and in the one accelerate
    rebuilds from it around the same batch sampler. A DataLoader that takes its batches whole from a
    batch sampler, or its examples from an iterable dataset, has no such indices and fails here.
    """
    batch_sampler = dataloader.batch_sampler
    sampler = getattr(batch_sampler, "sampler", None)
    if not hasattr(sampler, "__len__"):
        raise ValueError("the training DataLoader has no index sampler under its batches: no order to reverse")
    validate_within_step_reverse(len(sampler), batch_size=batch_sampler.batch_size, grad_accum=grad_accum)
    batch_sampler.sampler = WithinStepReversedSampler(sampler, batch_sampler.batch_size * grad_accum)


def _reversing_within_steps(get_train_dataloader: Callable[[Any], Any]) -> Callable[[Any], Any]:
    @functools.wraps(get_train_dataloader)
    def get_reversed_train_dataloader(trainer: Any) -> Any:
        dataloader = get_train_dataloader(trainer)
        reverse_within_steps(dataloader, trainer.args.gradient_accumulation_steps)
        return dataloader

    return get_reversed_train_dataloader


@contextmanager
def _replaced(owner: Any, name: str, replacement: Any) -> Iterator[None]:
    original = owner.__dict__[name]
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        setattr(owner, name, original)


def _timed(measurement: Measurement, span_name: str, function: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(function)
    def timed(*args: Any, **kwargs: Any) -> Any:
        with measurement.span(span_name):
            return function(*args, **kwargs)

    return timed


@contextmanager
def measuring(
    measurement: Measurement,
    *,
    max_steps: int | None = None,
    profile_steps: tuple[int, int] | None = None,
    control_within_step_reverse: bool = False,
) -> Iterator[None]:
    """Measure the training that runs inside the block, without a change to the training code.

    Every Trainer built inside has its optimizer steps, its training and its evaluations timed. So are
    every model load (`PreTrainedModel.from_pretrained`) and every LoRA attachment (a new `PeftModel`).
    The classes are patched for the block alone.

    `max_steps` ends training after that many optimizer steps, on the schedule of the whole run. The
    epoch it stops in is still evaluated and saved, and the saved adapter is evaluated once more, as a
    whole run does at the end. `profile_steps` profiles those optimizer steps, both included.

    However the block ends, the GPU memory peaks are read and a running profiler is stopped.

    `control_within_step_reverse` makes the run a control: every optimizer step trains on its own
    examples in reverse order (`reverse_within_steps`). That is the same training but for the order its
    sums are taken in, so what it differs by from a plain run is rounding, and no change to the training.
    """
    import peft
    import transformers

    measurer = _trainer_callback_class(MeasurementCallback)(measurement)
    callbacks: list[Any] = [measurer]
    if max_steps is not None:
        callbacks.append(_trainer_callback_class(StopAtStepCallback)(max_steps))
    profiler = None
    if profile_steps is not None:
        profiler = _trainer_callback_class(ProfilerCallback)(measurement, *profile_steps)
        callbacks.append(profiler)
    trainer_class = transformers.Trainer
    trainer_init = trainer_class.__init__
    from_pretrained = transformers.PreTrainedModel.__dict__["from_pretrained"].__func__

    @functools.wraps(trainer_init)
    def init_with_callbacks(trainer: Any, *args: Any, **kwargs: Any) -> None:
        trainer_init(trainer, *args, **kwargs)
        for callback in callbacks:
            trainer.add_callback(callback)

    replacements = [
        (trainer_class, "__init__", init_with_callbacks),
        (trainer_class, "train", _timed(measurement, "train", trainer_class.train)),
        (trainer_class, "evaluate", _timed(measurement, "evaluate", trainer_class.evaluate)),
        (
            transformers.PreTrainedModel,
            "from_pretrained",
            classmethod(_timed(measurement, "model_load", from_pretrained)),
        ),
        (peft.PeftModel, "__init__", _timed(measurement, "lora_attach", peft.PeftModel.__init__)),
    ]
    if control_within_step_reverse:
        reversing = _reversing_within_steps(trainer_class.get_train_dataloader)
        replacements.append((trainer_class, "get_train_dataloader", reversing))
    with ExitStack() as patches:
        for owner, name, replacement in replacements:
            patches.enter_context(_replaced(owner, name, replacement))
        try:
            yield
        finally:
            measurer.finish()
            if profiler is not None:
                profiler.stop()


def repeat_run_noise(values: Sequence[float]) -> dict[str, Any]:
    """How far repeat measurements of one thing lie apart, as a fraction of their mean."""
    if not values:
        raise ValueError("no measurements to compare")
    mean = statistics.fmean(values)
    return {
        "runs": len(values),
        "mean": mean,
        "min": min(values),
        "max": max(values),
        "relative_spread": (max(values) - min(values)) / mean,
    }


def _timed_medians(reports: Sequence[Mapping[str, Any]], side: str) -> list[float]:
    medians: list[float] = []
    for report in reports:
        if report.get("profile_steps") is not None or report.get("median_step_s") is None:
            raise ValueError(f"a {side} run was profiled or has no timed steps: its step times do not compare")
        medians.append(report["median_step_s"])
    return medians


def compare_step_times(
    candidates: Sequence[Mapping[str, Any]], baselines: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Whether the candidate's optimizer steps are faster than the baseline's by more than the repeat-run noise.

    Each side is the reports of its repeat runs, and the baseline needs two or more: one run says
    nothing of the noise. The noise is the larger relative spread of the two sides' median step times.
    """
    if len(baselines) < 2:
        raise ValueError("the noise between runs takes two or more baseline runs to measure")
    baseline_noise = repeat_run_noise(_timed_medians(baselines, "baseline"))
    candidate_noise = repeat_run_noise(_timed_medians(candidates, "candidate"))
    noise = max(baseline_noise["relative_spread"], candidate_noise["relative_spread"])
    speedup = baseline_noise["mean"] / candidate_noise["mean"]
    return {
        "baseline_median_step_s": baseline_noise,
        "candidate_median_step_s": candidate_noise,
        "speedup": speedup,
        "noise": noise,
        "faster_beyond_noise": speedup - 1 > TIMING_NOISE_MULTIPLIER * noise,
    }


# the measured lists a loss curve is made of: two for the logged steps, three for the evaluations
STEP_KEYS = ("logged_steps", "step_losses")
EVAL_KEYS = ("eval_steps", "eval_phases", "eval_losses")
# the optimizer step of an evaluation, its phase, and how many evaluations of both came before it
EvalPoint = tuple[int, str, int]


@dataclass(frozen=True)
class LossCurve:
    """The losses one run logged, by where in the run each was taken."""

    run_name: str
    step_losses: Mapping[int, float]
    eval_losses: Mapping[EvalPoint, float]

    @property
    def last_step(self) -> int:
        return max([*self.step_losses, *(step for step, _, _ in self.eval_losses)])

    def describe_points(self) -> str:
        evaluations = ", ".join(f"{phase} at {step}" for step, phase, _ in self.eval_losses) or "none"
        return f"{self.run_name!r} logged steps {list(self.step_losses)} and evaluations {evaluations}"


def loss_curve(run_name: str, logged: Mapping[str, Any]) -> LossCurve:
    """The loss curve in a run's measurement, refused unless every loss is a finite one of a known point.

    A run measured before evaluations had their steps recorded is refused too: nothing says which of its
    evaluations would compare with which.
    """
    for keys in (STEP_KEYS, EVAL_KEYS):
        missing = [key for key in keys if not isinstance(logged.get(key), list)]
        if missing:
            raise ValueError(f"{run_name!r} has no {', '.join(missing)} on record: run it again to compare it")
        if len({len(logged[key]) for key in keys}) != 1:
            raise ValueError(f"{run_name!r} does not have one of each of {', '.join(keys)} per point")
    if not all(_is_finite(loss) for loss in (*logged["step_losses"], *logged["eval_losses"])):
        raise ValueError(f"{run_name!r} has a loss that is missing or not finite")
    step_losses = dict(zip(logged["logged_steps"], logged["step_losses"], strict=True))
    if not step_losses or len(step_losses) != len(logged["logged_steps"]):
        raise ValueError(f"{run_name!r} logged no step, or one step twice")
    earlier: Counter[tuple[int, str]] = Counter()
    eval_losses: dict[EvalPoint, float] = {}
    for step, phase, loss in zip(*(logged[key] for key in EVAL_KEYS), strict=True):
        eval_losses[step, phase, earlier[step, phase]] = loss
        earlier[step, phase] += 1
    return LossCurve(run_name=run_name, step_losses=step_losses, eval_losses=eval_losses)


def _points_differ(curve: LossCurve, reference: LossCurve) -> ValueError:
    return ValueError(
        f"{curve.describe_points()}, {reference.describe_points()}: their loss curves do not compare"
    )


def loss_curve_spread(curve: LossCurve, reference: LossCurve) -> dict[str, Any]:
    """The largest differences between two runs' losses, each taken at the same point of both runs.

    A run that stopped earlier compares with the start of the longer one. Up to where it stopped, both must
    have logged the same steps and evaluated at the same points. Where it stopped, it evaluated once for
    the stop and once at the end, and only an evaluation the longer run has too is compared.
    """
    last_shared_step = min(curve.last_step, reference.last_step)
    same_length = curve.last_step == reference.last_step

    def points_to_match(run: LossCurve) -> tuple[set[int], set[EvalPoint]]:
        return (
            {step for step in run.step_losses if step <= last_shared_step},
            {point for point in run.eval_losses if same_length or point[0] < last_shared_step},
        )

    steps, evaluations = points_to_match(curve)
    if not steps or (steps, evaluations) != points_to_match(reference):
        raise _points_differ(curve, reference)
    shared_evaluations = curve.eval_losses.keys() & reference.eval_losses.keys()
    step_differences = [abs(curve.step_losses[step] - reference.step_losses[step]) for step in steps]
    eval_differences = [abs(curve.eval_losses[point] - reference.eval_losses[point]) for point in shared_evaluations]
    return {
        "steps_compared": len(step_differences),
        "evaluations_compared": len(eval_differences),
        "step_loss_max_abs": max(step_differences),
        "step_loss_mean_abs": statistics.fmean(step_differences),
        "eval_loss_max_abs": max(eval_differences, default=0.0),
    }


def _is_finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


LOSS_MEASURES = ("step_loss_max_abs", "step_loss_mean_abs", "eval_loss_max_abs")


def _largest_spread(pairs: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    return {measure: max(pair[measure] for pair in pairs) for measure in LOSS_MEASURES}


def _spread_between(curves: Sequence[LossCurve]) -> dict[str, float]:
    """The largest difference between any two of the runs, per measure."""
    pairs = itertools.combinations(curves, 2)
    return _largest_spread([loss_curve_spread(later, earlier) for earlier, later in pairs])


def allowed_loss_spread(spread: Mapping[str, float]) -> dict[str, float]:
    """What a candidate may differ by, from what runs of the same training differ by."""
    return {measure: max(LOSS_SPREAD_MULTIPLIER * spread[measure], LOSS_SPREAD_FLOOR) for measure in LOSS_MEASURES}


def compare_loss_curves(candidate: LossCurve, baselines: Sequence[LossCurve]) -> dict[str, Any]:
    """Whether a candidate's loss curve lies within what repeat runs of the baseline differ by.

    GPU runs in bf16 do not repeat exactly, so the baseline's own spread is the yardstick: the
    largest difference between any two of its runs, per measure. The candidate may differ from every
    baseline run by `LOSS_SPREAD_MULTIPLIER` times that, and by `LOSS_SPREAD_FLOOR` at least.
    """
    if len(baselines) < 2:
        raise ValueError("the spread between runs takes two or more baseline runs to measure")
    candidate_pairs = [loss_curve_spread(candidate, baseline) for baseline in baselines]
    baseline_spread = _spread_between(baselines)
    candidate_spread = _largest_spread(candidate_pairs)
    allowed = allowed_loss_spread(baseline_spread)
    return {
        "steps_compared": min(pair["steps_compared"] for pair in candidate_pairs),
        "evaluations_compared": min(pair["evaluations_compared"] for pair in candidate_pairs),
        "baseline_spread": baseline_spread,
        "candidate_spread": candidate_spread,
        "allowed": allowed,
        "within_baseline_spread": all(candidate_spread[measure] <= allowed[measure] for measure in LOSS_MEASURES),
    }


def _facts_of(row: Mapping[str, Any]) -> dict[str, Any]:
    """What a finished run trained, with which code and on which device: `REPEAT_FACTS`, without its names."""
    config = row["config"]
    unnamed_run = {key: value for key, value in config["run"].items() if key not in RUN_NAMING_KEYS}
    return {
        "gpu": row["gpu"],
        "device_name": row["measurement"].get("device_name"),
        "data_hash": row["data_hash"],
        "max_steps": row["max_steps"],
        "config": {**config, "run": unnamed_run},
        "code": row.get("code"),
    }


def _require_same_facts(row: Mapping[str, Any], reference: Mapping[str, Any], keys: Sequence[str]) -> None:
    facts, expected = _facts_of(row), _facts_of(reference)
    differing = [key for key in keys if facts[key] != expected[key]]
    if differing:
        raise ValueError(
            f"{row['run_name']!r} does not compare with {reference['run_name']!r}: their {', '.join(differing)} differ"
        )


def _require_distinct(rows: Sequence[Mapping[str, Any]]) -> None:
    for key in ("run_name", "attempt_id"):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError("a run is named twice: it would count as its own repeat")


def _require_repeats(rows: Sequence[Mapping[str, Any]]) -> None:
    """Refuse baseline runs that are not one training by one version of the code on one device model."""
    for row in rows:
        if not row.get("code"):
            raise ValueError(f"{row['run_name']!r} has no code version on record")
        _require_same_facts(row, rows[0], REPEAT_FACTS)


def _curve_of(row: Mapping[str, Any]) -> LossCurve:
    """The loss curve of a finished ledger row, refused when the run was not on the GPU tier it was priced at."""
    device_name = row["measurement"].get("device_name")
    if device_name is not None and not is_device_of_tier(device_name, row["gpu"]):
        raise ValueError(f"{row['run_name']!r} asked for a {row['gpu']} and ran on a {device_name}")
    return loss_curve(row["run_name"], row["measurement"])


def compare_runs(candidates: Sequence[Mapping[str, Any]], baselines: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The step times and loss curves of finished candidate rows against those of finished baseline rows."""
    _require_distinct([*baselines, *candidates])
    baseline_curves = [_curve_of(row) for row in baselines]
    candidate_curves = [_curve_of(row) for row in candidates]
    _require_repeats(baselines)
    for row in candidates:
        _require_same_facts(row, baselines[0], COMPARED_FACTS)
    return {
        "step_times": compare_step_times(
            [row["measurement"] for row in candidates], [row["measurement"] for row in baselines]
        ),
        "loss_curves": {curve.run_name: compare_loss_curves(curve, baseline_curves) for curve in candidate_curves},
    }


def _reference_run(row: Mapping[str, Any]) -> dict[str, Any]:
    """What frozen limits keep of one of their runs: which ledger attempt it was, and its loss curve."""
    return {
        "run_name": row["run_name"],
        "attempt_id": row["attempt_id"],
        "control_within_step_reverse": bool(row.get("control_within_step_reverse")),
        **{key: row["measurement"][key] for key in (*STEP_KEYS, *EVAL_KEYS)},
    }


def _require_same_points(curve: LossCurve, reference: LossCurve) -> None:
    """Refuse two loss curves that are not of the same steps and evaluations: a shorter one would hide differences."""
    same_steps = curve.step_losses.keys() == reference.step_losses.keys()
    if not same_steps or curve.eval_losses.keys() != reference.eval_losses.keys():
        raise _points_differ(curve, reference)


def freeze_loss_limits(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The loss-curve limits of one training, from the finished ledger rows of its repeat runs and its control.

    The rows are two or more plain runs of the baseline and one or more control runs, launched with
    `--control-within-step-reverse`; all trained the same config on the same data, steps and device model,
    with the same code. The spread is the largest difference between any two of them, per measure: what a
    run of the same training differs by when nothing changed, and when only the order of its sums did. A
    candidate may differ from each of them by `LOSS_SPREAD_MULTIPLIER` times that, and by
    `LOSS_SPREAD_FLOOR` at least. The result names the ledger attempts it is from, and everything in it but
    the time follows from their rows: `read_limits` checks that it still does.
    """
    _require_distinct(rows)
    controls = [row for row in rows if row.get("control_within_step_reverse")]
    if len(rows) - len(controls) < 2:
        raise ValueError("limits take two or more repeat runs of the baseline, beside the control run")
    if not controls:
        raise ValueError("limits take a control run, one launched with --control-within-step-reverse")
    curves = [_curve_of(row) for row in rows]
    _require_repeats(rows)
    for curve in curves[1:]:
        _require_same_points(curve, curves[0])
    spread = _spread_between(curves)
    return {
        "frozen_at_utc": utc_now(),
        **_facts_of(rows[0]),
        "spread_multiplier": LOSS_SPREAD_MULTIPLIER,
        "spread_floor": LOSS_SPREAD_FLOOR,
        "spread": spread,
        "allowed": allowed_loss_spread(spread),
        "reference_runs": [_reference_run(row) for row in rows],
    }


def write_limits(path: Path, limits: Mapping[str, Any]) -> None:
    """Write limits to a file that does not exist yet: they are frozen once, and never replaced."""
    text = json.dumps(limits, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(text)
    except FileExistsError as exc:
        raise ValueError(f"{path} already holds frozen limits: they are never replaced") from exc


def read_limits(path: Path, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Frozen limits, refused unless they are what freezing the ledger's rows of their reference runs gives.

    The limits are frozen again from those rows and must come out the same but for the time. So a file
    whose tolerances, loss curves, GPU, data, steps, config or code were edited fails here, as does one
    that was frozen under another rule.
    """
    if not path.exists():
        raise ValueError(f"{path} holds no limits: freeze them first")
    limits = json.loads(path.read_text(encoding="utf-8"))
    finished = {row["attempt_id"]: row for row in latest_rows(rows) if row["status"] == STATUS_OK}
    attempt_ids = [run["attempt_id"] for run in limits["reference_runs"]]
    absent = [attempt_id for attempt_id in attempt_ids if attempt_id not in finished]
    if absent:
        raise ValueError(f"{path}: the ledger has no finished attempt {', '.join(absent)} that the limits are from")
    refrozen = freeze_loss_limits([finished[attempt_id] for attempt_id in attempt_ids])
    refrozen["frozen_at_utc"] = limits.get("frozen_at_utc")
    differing = sorted(key for key in {*limits, *refrozen} if limits.get(key) != refrozen.get(key))
    if differing:
        raise ValueError(
            f"{path}: the limits are not what their runs in the ledger give under the rule of this code: "
            f"{', '.join(differing)} differ"
        )
    return limits


def check_candidate(limits: Mapping[str, Any], row: Mapping[str, Any]) -> dict[str, Any]:
    """Whether a finished run's loss curve differs from every reference run of frozen limits by no more than they allow.

    The run must be of the same data, steps and GPU tier as the reference runs, and have logged the
    same steps and evaluations; its config and its code are what a candidate changes. The limits must
    come from `read_limits`, or straight from `freeze_loss_limits`: they are taken as they are here.
    """
    for key in LIMIT_KEYS:
        if row[key] != limits[key]:
            raise ValueError(
                f"{row['run_name']!r} does not compare with the limits: its {key} is {row[key]!r}, "
                f"theirs is {limits[key]!r}"
            )
    _require_distinct([*limits["reference_runs"], row])
    candidate = _curve_of(row)
    references = [loss_curve(run["run_name"], run) for run in limits["reference_runs"]]
    _require_same_points(candidate, references[0])
    candidate_spread = _largest_spread([loss_curve_spread(candidate, reference) for reference in references])
    allowed = limits["allowed"]
    return {
        "run_name": row["run_name"],
        "attempt_id": row["attempt_id"],
        "reference_runs": [reference.run_name for reference in references],
        "steps_compared": len(candidate.step_losses),
        "evaluations_compared": len(candidate.eval_losses),
        "candidate_spread": candidate_spread,
        "allowed": allowed,
        "within_limits": all(candidate_spread[measure] <= allowed[measure] for measure in LOSS_MEASURES),
    }


def ledger_summary(rows: Sequence[Mapping[str, Any]], budget_usd: float = DEFAULT_BUDGET_USD) -> dict[str, Any]:
    """What the ledger's attempts are estimated to have cost, and one line of each."""
    attempts = latest_rows(rows)
    spent = spent_usd(rows)
    return {
        "budget_usd": budget_usd,
        "spent_usd": spent,
        "remaining_usd": budget_usd - spent,
        "budget_note": BUDGET_NOTE,
        "attempts": [
            {
                "attempt_id": row["attempt_id"],
                "run_name": row.get("run_name"),
                "status": row["status"],
                "mode": row.get("mode"),
                "gpu": row.get("gpu"),
                "charged_usd": row["charged_usd"],
                "median_step_s": (row.get("measurement") or {}).get("median_step_s"),
                "total_container_s": (row.get("measurement") or {}).get("total_container_s"),
            }
            for row in attempts
        ],
    }


def _finished_rows(rows: Sequence[Mapping[str, Any]], run_names: Sequence[str]) -> list[Mapping[str, Any]]:
    """The last rows of the named runs, which must each have finished exactly once."""
    named: list[Mapping[str, Any]] = []
    for run_name in run_names:
        finished = [row for row in latest_rows(rows) if row.get("run_name") == run_name and row["status"] == STATUS_OK]
        if len(finished) != 1:
            raise ValueError(f"the ledger holds {len(finished)} finished runs named {run_name!r}, not one")
        named.append(finished[0])
    return named


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"Read the hill-climb ledger: what runs are estimated to have cost, and how they compare. {BUDGET_NOTE}"
    )
    parser.add_argument("--log-path", type=Path, default=LEDGER_PATH)
    # the ledger can be named after the command too; left out there, it is the one named before it
    ledger = argparse.ArgumentParser(add_help=False)
    ledger.add_argument("--log-path", type=Path, default=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command", required=True)
    summary = commands.add_parser(
        "summary", parents=[ledger], help="What the attempts cost by estimate, and what is left of the budget."
    )
    summary.add_argument("--budget-usd", type=float, default=DEFAULT_BUDGET_USD)
    compare = commands.add_parser(
        "compare", parents=[ledger], help="Step times and loss curves of candidate runs against baseline runs."
    )
    compare.add_argument("--baseline", nargs="+", required=True, metavar="RUN_NAME")
    compare.add_argument("--candidate", nargs="+", required=True, metavar="RUN_NAME")
    freeze = commands.add_parser(
        "freeze-limits",
        parents=[ledger],
        help="Freeze the loss-curve limits of the baseline, from its repeat runs and its control run.",
    )
    freeze.add_argument("--run-names", nargs="+", required=True, metavar="RUN_NAME")
    freeze.add_argument("--output", type=Path, default=LIMITS_PATH)
    check = commands.add_parser(
        "check-candidate",
        parents=[ledger],
        help="Check one run's loss curve against the frozen limits; exits 1 when it lies outside them.",
    )
    check.add_argument("--limits", type=Path, default=LIMITS_PATH)
    check.add_argument("--run-name", required=True)
    return parser


def _run_command(args: argparse.Namespace) -> dict[str, Any]:
    rows = read_ledger(args.log_path)
    if args.command == "summary":
        return ledger_summary(rows, args.budget_usd)
    if args.command == "compare":
        return compare_runs(_finished_rows(rows, args.candidate), _finished_rows(rows, args.baseline))
    if args.command == "freeze-limits":
        limits = freeze_loss_limits(_finished_rows(rows, args.run_names))
        write_limits(args.output, limits)
        return limits
    [candidate] = _finished_rows(rows, [args.run_name])
    return check_candidate(read_limits(args.limits, rows), candidate)


def cli_main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        result = _run_command(args)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(run_metrics.null_non_finite(result), indent=2))
    # a candidate outside the limits is an answer, not an error: it is printed, and the exit code says so
    return 0 if result.get("within_limits", True) else 1


if __name__ == "__main__":
    raise SystemExit(cli_main())
