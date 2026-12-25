r"""Modal runner of the performance hill climb: one measured training run on one GPU tier, within a budget.

The run is trained by train/sft.py in the image and with the volume of train/modal_app.py, with
train/benchmark.py measuring from outside. A `short` run stops after 30 optimizer steps of the whole run's
schedule and leaves nothing on the volume; a `full` run trains to the end and keeps its adapter there, as a
training run does. Every launch gets its rows in runs/hill_climb_log.jsonl, and none starts unless the
estimated worst case of a single attempt fits in what is left of the budget. That guards the estimates and
does not cap the bill: Modal can start a crashed container again, and a timeout can overrun a little. Only
a spend limit on the Modal workspace caps what is billed.

The commands run from the project directory in an environment with the `modal` extra. The GPU tier is not
an argument. GEMMA_SFT_BENCH_GPU names it before the app is built, so the app asks Modal for that one tier
and no other.

This checks and prices a launch on the three train rows in examples/, which a fresh checkout has. Those
rows are two optimizer steps, enough for a full run only:

    mkdir -p runs
    sed 's|"data/sft_|"examples/sft_|' configs/gemma3_12b_lora.toml > runs/bench_examples.toml
    python -m train.modal_benchmark --dry-run --mode full \
        --config runs/bench_examples.toml --run-name hc-example

The other runs train on your own data/sft_train.jsonl and data/sft_val.jsonl. A short run needs more
optimizer steps than the 5 of its warm-up. At two epochs and 8 examples a step that is 17 train rows with
`--max-steps 6`, and 113 for the default 30 steps:

    GEMMA_SFT_BENCH_GPU=A100-80GB modal run train/modal_benchmark.py \
        --config configs/gemma3_12b_lora.toml --run-name hc-base-1
    GEMMA_SFT_BENCH_GPU=H100 modal run train/modal_benchmark.py \
        --config configs/gemma3_12b_lora.toml --run-name hc-winner --mode full --download

A control run, and the baseline runs its limits are frozen with, need a config without LoRA dropout:

    sed 's|^dropout = .*|dropout = 0.0|' configs/gemma3_12b_lora.toml > runs/bench_dropout0.toml
    GEMMA_SFT_BENCH_GPU=A100-80GB modal run train/modal_benchmark.py \
        --config runs/bench_dropout0.toml --run-name hc-base-d0-ctrl --control-within-step-reverse
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import modal

try:
    from train import benchmark, modal_app, run_metrics, sft, sft_utils, train_config
except ImportError:
    import benchmark
    import modal_app
    import run_metrics
    import sft
    import sft_utils
    import train_config

APP_NAME = "gemma3-12b-sft-bench"
# on the container's own disk: nothing a short run writes is ever where inference looks for an adapter
SCRATCH_DIR = Path("/tmp/gemma-sft-bench-scratch")
MIB_PER_GIB = 1024
# read once, when the app is built: the tier and the timeouts the two functions below are registered with
GPU = benchmark.gpu_from_environment(os.environ)
TIMEOUT_S = {mode: benchmark.timeout_from_environment(mode, os.environ) for mode in benchmark.MODES}

# its own app: `modal run` of this file creates these two functions and none of train/modal_app.py's
app = modal.App(APP_NAME)


def function_options(mode: str) -> dict[str, Any]:
    """How the benchmark function of a mode is registered.

    - the image and the volume are train/modal_app.py's own objects, so a benchmark runs in what training runs in
    - one GPU tier, the one GEMMA_SFT_BENCH_GPU names
    - each pair is what a container reserves and the hard limit Modal holds it to, so the worst case is
      priced at what a container can really use; a number alone would leave the limit to Modal
    - both timeouts are set, so `benchmark.worst_case_seconds` estimates the longest one attempt is billed for
    - no retries: Modal does not run a failed input again, though it can still move one off a crashed container
    """
    return {
        "image": modal_app.image,
        "gpu": benchmark.modal_gpu_request(GPU),
        "cpu": (benchmark.RESERVED_CPU_CORES, benchmark.CPU_CORES_LIMIT),
        "memory": (benchmark.RESERVED_MEMORY_GIB * MIB_PER_GIB, benchmark.MEMORY_GIB_LIMIT * MIB_PER_GIB),
        "timeout": TIMEOUT_S[mode],
        "startup_timeout": benchmark.STARTUP_TIMEOUT_S,
        "retries": 0,
        "volumes": {modal_app.VOLUME_MOUNT_PATH: modal_app.volume},
    }


def _seconds_since_process_start() -> float:
    # the training image has psutil, as a dependency of accelerate
    import psutil

    return time.time() - psutil.Process().create_time()


def _train(request: Mapping[str, Any]) -> dict[str, Any]:
    """Train what the request asks for and return its summary.

    A run that stops early saves a whole adapter too, and inference takes the newest whole one of a run
    name. So only a full run goes through the body of the training functions, which publishes on the volume.
    """
    training_input = {key: request[key] for key in ("train_rows", "val_rows", "config_dict", "run_id")}
    if request["max_steps"] is None:
        return modal_app._run_training(**training_input)
    config = train_config.validate_train_config(request["config_dict"])
    inputs = sft.RunInputs(
        config=config,
        identity=train_config.identify_run(
            config, request["train_rows"], request["val_rows"], run_id=request["run_id"]
        ),
        train_rows=request["train_rows"],
        val_rows=request["val_rows"],
    )
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SCRATCH_DIR, prefix=f"{request['run_id']}-") as scratch:
        return sft.run_training(
            inputs,
            checkpoints_dir=Path(scratch) / "checkpoints",
            adapter_dir=Path(scratch) / modal_app.EXECUTION_ADAPTER_SUBDIR,
            extra_summary={},
        )


def measured_run(request: Mapping[str, Any]) -> dict[str, Any]:
    """One delivery of a benchmark input: a training run, measured.

    A run that fails raises nothing. What it measured before it failed, an out-of-memory candidate's
    memory peaks included, comes back beside the error, so the caller's ledger row has both.
    """
    measurement = benchmark.Measurement(container_start_s=_seconds_since_process_start())
    # before `measuring`, which imports Transformers and PEFT
    modal_app.use_volume_hf_cache()
    profile_steps = tuple(request["profile_steps"]) if request["profile_steps"] else None
    summary = None
    error = None
    try:
        with measurement.span("volume_reload"):
            modal_app.volume.reload()
        with benchmark.measuring(
            measurement,
            max_steps=request["max_steps"],
            profile_steps=profile_steps,
            control_within_step_reverse=request["control_within_step_reverse"],
        ):
            summary = _train(request)
    # whatever stopped the run is the result of the attempt, not a reason to lose its measurements
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    if error is None and not measurement.per_step_times_s:
        error = "no optimizer step ran: an earlier delivery of this input had already finished the run"
    return {
        "status": benchmark.STATUS_OK if error is None else benchmark.STATUS_FAILED,
        "error": error,
        "measurement": run_metrics.null_non_finite(measurement.report(profile_steps=profile_steps)),
        "summary": summary,
    }


@app.function(**function_options(benchmark.SHORT_MODE))
def bench_short(request: dict[str, Any]) -> dict[str, Any]:
    return measured_run(request)


@app.function(**function_options(benchmark.FULL_MODE))
def bench_full(request: dict[str, Any]) -> dict[str, Any]:
    return measured_run(request)


BENCH_FUNCTIONS = {benchmark.SHORT_MODE: bench_short, benchmark.FULL_MODE: bench_full}


@dataclass(frozen=True)
class BenchPlan:
    """One benchmark launch, checked and priced before anything starts."""

    # what every ledger row of the attempt carries
    attempt: dict[str, Any]
    # what the container receives
    request: dict[str, Any]
    budget: benchmark.BudgetCheck
    identity: train_config.RunIdentity
    local_adapter_dir: Path


def _budget_usd(text: str) -> float:
    budget_usd = float(text)
    if not 0 < budget_usd <= benchmark.DEFAULT_BUDGET_USD:
        raise argparse.ArgumentTypeError(
            f"the budget can be lowered from ${benchmark.DEFAULT_BUDGET_USD:.2f}, never raised; got {text}"
        )
    return budget_usd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="modal run train/modal_benchmark.py",
        description=(
            f"One measured training run on Modal, on the GPU tier that {benchmark.GPU_ENV} names. "
            f"{benchmark.BUDGET_NOTE}"
        ),
    )
    sft.add_run_arguments(parser)
    parser.add_argument(
        "--run-name",
        required=True,
        help="Names the benchmark run on the volume and in the ledger; never the config's own run name.",
    )
    parser.add_argument("--mode", choices=benchmark.MODES, default=benchmark.SHORT_MODE)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help=f"Optimizer steps of a short run (default: {benchmark.DEFAULT_SHORT_STEPS}).",
    )
    parser.add_argument(
        "--profile-steps",
        default="",
        metavar="FIRST:LAST",
        help="Profile these optimizer steps, such as 10:14. A profiled run's step times compare with no other run's.",
    )
    parser.add_argument(
        "--control-within-step-reverse",
        action="store_true",
        help=(
            "A short control run: every optimizer step trains on its own examples in reverse order, "
            "which is the same training but for rounding. Its config must have no LoRA dropout."
        ),
    )
    parser.add_argument(
        "--budget-usd",
        type=_budget_usd,
        default=benchmark.DEFAULT_BUDGET_USD,
        help="What the ledger's estimates may add up to; it does not limit what Modal bills.",
    )
    parser.add_argument(
        "--reserved-full-runs",
        type=int,
        default=benchmark.DEFAULT_RESERVED_FULL_RUNS,
        help="Full runs still to come, this one included when it is one; their worst case is kept back.",
    )
    parser.add_argument(
        "--reserve-gpu",
        choices=sorted(benchmark.GPU_USD_PER_SECOND),
        default=benchmark.DEFAULT_RESERVE_GPU,
        help="The tier the full runs still to come are priced at.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="After a full run, download its adapter to adapters/<run-name>/peft.",
    )
    parser.add_argument("--log-path", type=Path, default=benchmark.LEDGER_PATH)
    return parser


def _short_run_steps(args: argparse.Namespace, total_steps: int) -> int | None:
    """Optimizer steps the run stops after, or None for a full run."""
    if args.mode == benchmark.FULL_MODE:
        if args.max_steps is not None:
            raise ValueError("--max-steps is for short runs: a full run trains every step")
        return None
    max_steps = benchmark.DEFAULT_SHORT_STEPS if args.max_steps is None else args.max_steps
    if not benchmark.WARMUP_STEPS < max_steps <= total_steps:
        raise ValueError(
            f"a short run needs more than the {benchmark.WARMUP_STEPS} warm-up steps and no more than the "
            f"{total_steps} optimizer steps of the whole run, got --max-steps {max_steps}"
        )
    return max_steps


def _check_control_run(config: train_config.TrainConfig, train_row_count: int) -> None:
    """Refuse a control run that would not be the same training as a plain run of the config."""
    if config.lora.dropout != 0:
        raise ValueError(
            f"--control-within-step-reverse needs a config with LoRA dropout 0.0, got {config.lora.dropout}: "
            "in another order, the dropout masks of a step fall on other examples"
        )
    benchmark.validate_within_step_reverse(
        train_row_count, batch_size=config.training.batch_size, grad_accum=config.training.grad_accum
    )


def plan_benchmark(args: argparse.Namespace) -> BenchPlan:
    """Check and price one launch: the config and dataset, the steps to run, and the budget with the ledger so far.

    The run is the config's, under the benchmark's run name: it trains as the config says, and its files
    on the volume and its downloaded adapter are apart from those of the config's own run name.
    """
    run_name = sft_utils.validate_run_name(args.run_name)
    if args.download and args.mode != benchmark.FULL_MODE:
        raise ValueError("--download is for full runs: a short run keeps no adapter")
    if args.control_within_step_reverse and args.mode != benchmark.SHORT_MODE:
        raise ValueError("--control-within-step-reverse is for short runs: a full run trains as the config says")
    prepared = sft.prepare_run(args.config, tokenizer_id=args.tokenizer_id)
    inputs = prepared.inputs
    if run_name == inputs.config.run.name:
        raise ValueError(f"--run-name must differ from the config's own run name {run_name!r}")
    config = replace(inputs.config, run=replace(inputs.config.run, name=run_name, output_dir=f"adapters/{run_name}"))
    if args.control_within_step_reverse:
        _check_control_run(config, len(inputs.train_rows))
    identity = train_config.identify_run(config, inputs.train_rows, inputs.val_rows)
    total_steps = benchmark.total_optimizer_steps(len(inputs.train_rows), config.training)
    max_steps = _short_run_steps(args, total_steps)
    profile_steps = benchmark.parse_profile_steps(args.profile_steps, last_step=max_steps or total_steps)

    timeout_s = TIMEOUT_S[args.mode]
    budget = benchmark.check_budget(
        benchmark.read_ledger(args.log_path),
        worst_case_usd=benchmark.worst_case_cost_usd(GPU, timeout_s),
        reserved_usd=benchmark.reserved_for_full_runs_usd(
            args.mode,
            reserved_full_runs=args.reserved_full_runs,
            reserve_gpu=args.reserve_gpu,
            full_timeout_s=TIMEOUT_S[benchmark.FULL_MODE],
        ),
        budget_usd=args.budget_usd,
    )
    config_dict = train_config.config_to_dict(config)
    run = {
        "run_name": run_name,
        "run_id": identity.run_id,
        "mode": args.mode,
        "max_steps": max_steps,
        "profile_steps": list(profile_steps) if profile_steps else None,
        "control_within_step_reverse": args.control_within_step_reverse,
    }
    return BenchPlan(
        attempt={
            "attempt_id": identity.run_id,
            **run,
            "gpu": GPU,
            "timeout_s": timeout_s,
            "startup_timeout_s": benchmark.STARTUP_TIMEOUT_S,
            "total_optimizer_steps": total_steps,
            "config_path": str(args.config),
            "config_hash": identity.config_hash,
            "data_hash": identity.data_hash,
            "config": config_dict,
            "code": benchmark.code_version(),
            "budget": budget.to_dict(),
        },
        request={**run, "config_dict": config_dict, "train_rows": inputs.train_rows, "val_rows": inputs.val_rows},
        budget=budget,
        identity=identity,
        local_adapter_dir=train_config.project_path(config.run.output_dir) / sft.LOCAL_ADAPTER_SUBDIR,
    )


def dry_run_summary(plan: BenchPlan) -> dict[str, Any]:
    """What a launch of the plan would run, where, and whether the budget allows it."""
    return {
        "mode": "dry-run",
        "app_name": APP_NAME,
        "volume_name": modal_app.VOLUME_NAME,
        **plan.attempt,
        "launch_allowed": plan.budget.allowed,
        "budget_note": benchmark.BUDGET_NOTE,
    }


def launch(
    plan: BenchPlan,
    *,
    log_path: Path,
    dispatch: Callable[[dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    """Run one planned launch through `dispatch` and return its result; the ledger gets every outcome.

    The budget is checked again here, on the ledger as it is now. A launch over it is refused before
    `dispatch` is called, and that is a row too. A run the container reports as failed is charged by the
    time it took. One whose container never reported, because `dispatch` raised, stays charged in full.
    """
    with benchmark.logged_attempt(
        log_path, plan.attempt, gpu=GPU, worst_case_usd=plan.budget.worst_case_cost_usd, budget=plan.budget
    ) as outcome:
        result = dispatch(plan.request)
        measurement = benchmark.with_estimated_cost(result["measurement"], GPU)
        summary = result["summary"] or {}
        details = {
            "measurement": measurement,
            "train_metrics": summary.get("train_metrics"),
            "eval_metrics": summary.get("eval_metrics"),
            "remote_adapter_dir": summary.get("remote_adapter_dir"),
        }
        if result["status"] == benchmark.STATUS_OK:
            outcome.succeed(measurement["estimated_cost_usd"], details)
        else:
            outcome.fail(result["error"], details)
    return {**plan.attempt, **details, "status": result["status"], "error": result["error"], "summary": summary}


@app.local_entrypoint()
def modal_main(*arglist: str) -> None:
    parser = build_parser()
    args = parser.parse_args(arglist)
    plan = plan_benchmark(args)
    if args.dry_run:
        print(json.dumps(dry_run_summary(plan), indent=2))
        return

    result = launch(plan, log_path=args.log_path, dispatch=BENCH_FUNCTIONS[args.mode].remote)
    summary = result.pop("summary")
    if args.download and result["status"] == benchmark.STATUS_OK:
        result["downloaded_files"] = modal_app.download_run_adapter(
            modal_app.volume, summary, plan.identity, plan.local_adapter_dir
        )
        result["local_adapter_dir"] = str(plan.local_adapter_dir)
    print(json.dumps(result, indent=2))
    if result["status"] != benchmark.STATUS_OK:
        raise SystemExit(f"benchmark run {plan.identity.run_id} failed: {result['error']}")


def cli_main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.dry_run:
        parser.error(f"Use `{benchmark.GPU_ENV}=<gpu> modal run train/modal_benchmark.py ...` for a live run.")

    try:
        plan = plan_benchmark(args)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(dry_run_summary(plan), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
