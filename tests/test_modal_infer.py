from __future__ import annotations

import itertools
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("modal")

from scripts.common import build_few_shot_prompt, build_zero_shot_prompt
from train import modal_infer

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _paragraph(prefix: str, words: int) -> str:
    return " ".join(f"{prefix}{idx}" for idx in range(words)) + "."


def _valid_post() -> str:
    return "\n\n".join(_paragraph(prefix, 70) for prefix in ("alpha", "beta", "gamma"))


def _fake_generate(
    outputs: list[str],
    calls: list[tuple[str, int]],
    *,
    generation_tokens: int | None = None,
    eos_hit: bool = False,
) -> modal_infer.GenerateFn:
    def generate(prompt_text: str, seed: int) -> dict[str, Any]:
        calls.append((prompt_text, seed))
        raw_text = outputs[len(calls) - 1]
        return {
            "raw_text": raw_text,
            "prompt_tokens": 12,
            "generation_tokens": len(raw_text.split()) if generation_tokens is None else generation_tokens,
            "eos_hit": eos_hit,
            "elapsed_s": 0.5,
        }

    return generate


def test_run_attempts_trims_stops_seeds_deterministically_and_exits_on_first_valid() -> None:
    config = modal_infer.GenerationConfig(attempts=4, seed=7, max_new_tokens=420)
    calls: list[tuple[str, int]] = []
    outputs = [
        "too short to pass\n---\nNotes: next",
        "\n" + _valid_post() + "\n\nNotes: leaked next prompt",
        _valid_post(),
    ]

    attempts_log = modal_infer.run_attempts(
        "Notes:\nx\n\nPost:\n",
        prompt_idx=2,
        config=config,
        generate_fn=_fake_generate(outputs, calls),
    )

    assert [seed for _, seed in calls] == [207, 208]
    assert [entry["attempt"] for entry in attempts_log] == [1, 2]
    first, second = attempts_log
    assert first["text"] == "too short to pass"
    assert first["stop_hit"] == "\n---"
    assert first["validation"]["valid"] is False
    assert second["text"] == _valid_post()
    assert second["stop_hit"] == "\nNotes:"
    assert second["finish_reason"] == "stop"
    assert second["validation"]["valid"] is True


def test_run_attempts_records_length_and_eos_finishes() -> None:
    config = modal_infer.GenerationConfig(attempts=2, max_new_tokens=3)
    calls: list[tuple[str, int]] = []

    attempts_log = modal_infer.run_attempts(
        "prompt",
        prompt_idx=0,
        config=config,
        generate_fn=_fake_generate(["one two three", "one"], calls),
    )

    assert [entry["finish_reason"] for entry in attempts_log] == ["length", "eos"]
    assert all(not entry["validation"]["valid"] for entry in attempts_log)


def test_run_attempts_rejects_budget_truncated_draft_and_keeps_retrying() -> None:
    config = modal_infer.GenerationConfig(attempts=3, max_new_tokens=420)
    calls: list[tuple[str, int]] = []
    # both drafts pass word and paragraph checks; only the second ended on its own
    attempts_log = modal_infer.run_attempts(
        "prompt",
        prompt_idx=0,
        config=config,
        generate_fn=_fake_generate(
            [_valid_post(), _valid_post() + "\n---"], calls, generation_tokens=config.max_new_tokens
        ),
    )

    first, second = attempts_log
    assert first["finish_reason"] == "length"
    assert first["validation"]["valid"] is False
    assert any("max_new_tokens" in err for err in first["validation"]["errors"])
    assert second["finish_reason"] == "stop"
    assert second["validation"]["valid"] is True
    assert len(calls) == 2


def test_run_attempts_accepts_eos_on_last_permitted_token() -> None:
    config = modal_infer.GenerationConfig(attempts=2, max_new_tokens=420)
    attempts_log = modal_infer.run_attempts(
        "prompt",
        prompt_idx=0,
        config=config,
        generate_fn=_fake_generate([_valid_post()], [], generation_tokens=config.max_new_tokens, eos_hit=True),
    )

    assert [entry["finish_reason"] for entry in attempts_log] == ["eos"]
    assert attempts_log[0]["validation"]["valid"] is True


def test_truncated_only_row_fails() -> None:
    config = modal_infer.GenerationConfig(attempts=2, max_new_tokens=420)
    row = modal_infer.generate_row(
        {"id": "dev-01", "notes": "file recovery"},
        prompt_idx=0,
        exemplars=[],
        model_id=modal_infer.DEFAULT_MODEL_ID,
        adapter_run="",
        config=config,
        generate_fn=_fake_generate([_valid_post(), _valid_post()], [], generation_tokens=420),
    )

    assert row["valid"] is False
    assert row["status"] == "failed"
    assert row["text"] == ""


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"attempts": 100}, "attempts"),
        ({"min_words": 300}, "word range"),
        ({"min_paragraphs": 4}, "paragraph range"),
        ({"top_p": 1.5}, "top_p"),
        ({"min_p": 1.0}, "min_p"),
        ({"temperature": 0.0}, "temperature"),
        ({"seed": -1}, "seed"),
        ({"seed": 2**32}, "seed"),
        *(
            ({field: float(value)}, f"{field} must be finite")
            for field, value in itertools.product(("temperature", "top_p", "min_p"), ("nan", "inf", "-inf"))
        ),
    ],
)
def test_generation_config_rejects_invalid_settings(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        modal_infer.GenerationConfig(**overrides)


@pytest.mark.parametrize("base_seed", [0, 42, 2**32 - 500, 2**32 - 101, 2**32 - 1])
def test_attempt_seeds_stay_legal_and_distinct_across_the_plan(base_seed: int) -> None:
    config = modal_infer.GenerationConfig(seed=base_seed, attempts=modal_infer.SEED_STRIDE - 1)
    prompts = 12
    seeds = [
        modal_infer.attempt_seed(config.seed, prompt_idx, attempt_idx)
        for prompt_idx in range(prompts)
        for attempt_idx in range(config.attempts)
    ]
    assert all(0 <= seed <= modal_infer.MAX_SEED for seed in seeds)
    assert len(set(seeds)) == len(seeds)
    assert modal_infer.attempt_seed(42, 2, 1) == 42 + 2 * modal_infer.SEED_STRIDE + 1


def test_result_rows_report_selected_and_failed_drafts() -> None:
    config = modal_infer.GenerationConfig(attempts=2)
    valid_row = modal_infer.generate_row(
        {"id": "dev-01", "split": "dev", "canary": True, "topic": "backups", "notes": "kept dumps"},
        prompt_idx=0,
        exemplars=[],
        model_id=modal_infer.DEFAULT_MODEL_ID,
        adapter_run="run-a",
        config=config,
        generate_fn=_fake_generate(["short", _valid_post()], []),
    )
    failed_row = modal_infer.generate_row(
        {"id": "dev-02", "split": "dev", "notes": "lubed switches"},
        prompt_idx=1,
        exemplars=[],
        model_id=modal_infer.DEFAULT_MODEL_ID,
        adapter_run="run-a",
        config=config,
        generate_fn=_fake_generate(["short", "still short"], []),
    )

    assert valid_row["valid"] is True
    assert valid_row["status"] == "ok"
    assert valid_row["selected_attempt"] == 2
    assert valid_row["selected_text"] == valid_row["text"] == _valid_post()
    assert valid_row["adapter_run"] == "run-a"
    assert valid_row["zero_shot"] is True
    assert failed_row["valid"] is False
    assert failed_row["status"] == "failed"
    assert failed_row["text"] == ""
    assert failed_row["selected_attempt"] is None
    assert failed_row["failure_reason"] == "no valid candidate in 2 attempts"
    assert failed_row["attempts_used"] == 2


def test_build_prompt_text_matches_zero_shot_and_few_shot_builders() -> None:
    exemplars = [{"id": "ex-1", "notes": "ex notes", "post": "ex post"}]

    assert modal_infer.build_prompt_text("my notes", []) == build_zero_shot_prompt("my notes")
    assert modal_infer.build_prompt_text("my notes", exemplars) == build_few_shot_prompt(exemplars, "my notes")


def _write_prompts(path: Path) -> Path:
    rows = [
        {"id": "dev-01", "split": "dev", "notes": "first notes"},
        {"id": "dev-02", "split": "dev", "notes": "second notes"},
        {"id": "ho-01", "split": "holdout", "notes": "holdout notes"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_build_plan_adapter_implies_zero_shot_and_filters_split(tmp_path: Path) -> None:
    prompts = _write_prompts(tmp_path / "prompts.jsonl")

    plan = modal_infer.build_plan(
        modal_infer.PlanRequest(prompts_jsonl=prompts, limit=1, output_jsonl="out.jsonl", adapter_run="run-a")
    )

    assert plan.run_mode == "batch"
    assert plan.zero_shot is True
    assert [row["id"] for row in plan.prompt_rows] == ["dev-01"]
    assert plan.prompt_texts == [build_zero_shot_prompt("first notes")]


def test_build_plan_few_shot_requires_an_exemplars_file(tmp_path: Path) -> None:
    prompts = _write_prompts(tmp_path / "prompts.jsonl")
    exemplars_path = tmp_path / "exemplars.jsonl"
    exemplar = {"id": "ex-1", "notes": "n", "post": "p"}
    exemplars_path.write_text(json.dumps(exemplar) + "\n", encoding="utf-8")
    base_request = modal_infer.PlanRequest(prompts_jsonl=prompts, output_jsonl="out.jsonl")

    with pytest.raises(ValueError, match="needs --exemplars-jsonl"):
        modal_infer.build_plan(base_request)
    with pytest.raises(ValueError, match="only used for few-shot"):
        modal_infer.build_plan(
            modal_infer.PlanRequest(
                prompts_jsonl=prompts,
                output_jsonl="out.jsonl",
                zero_shot=True,
                exemplars_jsonl=str(exemplars_path),
            )
        )


def test_build_plan_single_and_batch_input_errors(tmp_path: Path) -> None:
    notes_file = tmp_path / "notes.txt"
    notes_file.write_text("  file notes \n", encoding="utf-8")

    plan = modal_infer.build_plan(modal_infer.PlanRequest(notes_file=str(notes_file), zero_shot=True))

    assert plan.run_mode == "single"
    assert plan.prompt_rows == [{"id": modal_infer.SINGLE_POST_ID, "notes": "file notes"}]
    with pytest.raises(ValueError, match="only one of --notes"):
        modal_infer.build_plan(modal_infer.PlanRequest(notes="x", notes_file=str(notes_file), zero_shot=True))
    with pytest.raises(ValueError, match="--output-jsonl is required"):
        modal_infer.build_plan(modal_infer.PlanRequest(zero_shot=True))


def _write_adapter(directory: Path, filenames: tuple[str, ...] = modal_infer.ADAPTER_REQUIRED_FILES) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for filename in filenames:
        (directory / filename).write_text("{}", encoding="utf-8")


def test_resolve_adapter_dir_prefers_peft_subdir_then_run_dir(tmp_path: Path) -> None:
    run_dir = tmp_path / "adapters" / "run-a"
    _write_adapter(run_dir)

    assert modal_infer.resolve_adapter_dir("run-a", str(tmp_path)) == run_dir

    _write_adapter(run_dir / "peft")
    assert modal_infer.resolve_adapter_dir("run-a", str(tmp_path)) == run_dir / "peft"

    with pytest.raises(FileNotFoundError, match="run-b"):
        modal_infer.resolve_adapter_dir("run-b", str(tmp_path))
    with pytest.raises(ValueError, match="run name"):
        modal_infer.resolve_adapter_dir("../escape", str(tmp_path))


class _MountedVolume:
    def commit(self) -> None:
        return None


def _train_execution(mount_path: Path, run_name: str, run_id: str) -> Path:
    """Save and publish one execution's adapter the way training does; returns its directory."""
    train_app = modal_infer.train_app
    train_app.create_execution_dir(mount_path, run_name, run_id)
    adapter_dir = mount_path / train_app.execution_adapter_dir(run_name, run_id)
    _write_adapter(adapter_dir, train_app.ADAPTER_ARTIFACT_FILES)
    train_app.publish_adapter(_MountedVolume(), mount_path, run_name, run_id)
    return adapter_dir


def test_resolve_adapter_dir_follows_the_pointer_training_publishes(tmp_path: Path) -> None:
    legacy_dir = tmp_path / "adapters" / "run-a"
    _write_adapter(legacy_dir)
    assert modal_infer.resolve_adapter_dir("run-a", str(tmp_path)) == legacy_dir

    first_dir = _train_execution(tmp_path, "run-a", "run-a-20260304T050607Z-abcdef01-0a1b2c3d")
    assert first_dir == tmp_path / "runs" / "run-a" / "run-a-20260304T050607Z-abcdef01-0a1b2c3d" / "adapter"
    # a published execution wins over an adapter saved straight into the run-name directory
    assert modal_infer.resolve_adapter_dir("run-a", str(tmp_path)) == first_dir

    rerun_dir = _train_execution(tmp_path, "run-a", "run-a-20260304T050607Z-abcdef01-4e5f6a7b")
    assert modal_infer.resolve_adapter_dir("run-a", str(tmp_path)) == rerun_dir
    # another run name's executions are never selected
    _train_execution(tmp_path, "run-b", "run-b-20260304T050607Z-abcdef01-0a1b2c3d")
    assert modal_infer.resolve_adapter_dir("run-a", str(tmp_path)) == rerun_dir


@pytest.mark.parametrize(
    "pointer",
    [
        "",
        "\n",
        "adapters/run-a",
        "runs/run-a",
        "runs/run-a/exec-1",
        "runs/run-a/exec-1/adapter/extra",
        "runs/run-a/exec-1/checkpoints",
        "runs/run-b/exec-1/adapter",
        "runs/run-a/../run-b/exec-1/adapter",
        "runs/run-a/exec-1/adapter/../../../run-b/exec-1/adapter",
        "runs/run-a/../../adapters/run-a",
        "runs/run-a/./adapter",
        "runs/run-a/.hidden/adapter",
        "runs/run-a//adapter",
        "runs\\run-a\\exec-1\\adapter",
        "/runs/run-a/exec-1/adapter",
        "{mount}/runs/run-a/exec-1/adapter",
        "runs/run-a/exec-1/adapter\nruns/run-b/exec-1/adapter",
    ],
)
def test_resolve_adapter_dir_rejects_a_pointer_outside_the_runs_executions(tmp_path: Path, pointer: str) -> None:
    # complete adapters sit wherever a followed pointer or a fallback could land
    for adapter_dir in (
        tmp_path / "adapters" / "run-a",
        tmp_path / "runs" / "run-a" / "exec-1" / "adapter",
        tmp_path / "runs" / "run-b" / "exec-1" / "adapter",
    ):
        _write_adapter(adapter_dir)
    pointer_path = tmp_path / "adapters" / "run-a" / "LATEST"
    pointer_path.write_text(pointer.format(mount=tmp_path), encoding="utf-8")

    with pytest.raises(ValueError, match="LATEST must name runs/run-a/<run_id>/adapter"):
        modal_infer.resolve_adapter_dir("run-a", str(tmp_path))


@pytest.mark.parametrize("present", [(), (modal_infer.ADAPTER_CONFIG_FILE,), ("adapter_model.safetensors",)])
def test_resolve_adapter_dir_does_not_fall_back_when_the_pointed_adapter_is_incomplete(
    tmp_path: Path, present: tuple[str, ...]
) -> None:
    _write_adapter(tmp_path / "adapters" / "run-a")
    _write_adapter(tmp_path / "runs" / "run-a" / "exec-1" / "adapter", present)
    (tmp_path / "adapters" / "run-a" / "LATEST").write_text("runs/run-a/exec-1/adapter\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="No complete adapter"):
        modal_infer.resolve_adapter_dir("run-a", str(tmp_path))


@pytest.mark.parametrize("present", [(modal_infer.ADAPTER_CONFIG_FILE,), ("adapter_model.safetensors",)])
def test_resolve_adapter_dir_rejects_incomplete_adapter(tmp_path: Path, present: tuple[str, ...]) -> None:
    _write_adapter(tmp_path / "adapters" / "run-a", present)
    with pytest.raises(FileNotFoundError, match="No complete adapter"):
        modal_infer.resolve_adapter_dir("run-a", str(tmp_path))


def test_load_model_resolves_adapter_before_importing_model_stack(monkeypatch: pytest.MonkeyPatch) -> None:
    # a None module entry makes `import torch` raise, so reaching the model load fails differently
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(FileNotFoundError, match="missing-run"):
        modal_infer.load_model_and_tokenizer(modal_infer.DEFAULT_MODEL_ID, "missing-run")


@pytest.mark.parametrize("name", [".", "..", "december/lr-2e4", "a\\b", "-run", "run\x00"])
def test_build_plan_rejects_adapter_runs_training_rejects(name: str) -> None:
    with pytest.raises(ValueError, match="run name"):
        modal_infer.build_plan(modal_infer.PlanRequest(notes="release", adapter_run=name))


def _exemplars(count: int) -> list[dict[str, Any]]:
    return [{"id": f"ex-{idx}", "notes": "seed", "post": "draft"} for idx in range(count)]


def _write_exemplars(path: Path, exemplars: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in exemplars), encoding="utf-8")
    return path


MALFORMED_EXEMPLARS = [
    ({"notes": "seed", "post": "draft"}, "id"),
    ({"id": 7, "notes": "seed", "post": "draft"}, "id"),
    ({"id": " ", "notes": "seed", "post": "draft"}, "id"),
    ({"id": "ex-0", "post": "draft"}, "notes"),
    ({"id": "ex-0", "notes": "", "post": "draft"}, "notes"),
    ({"id": "ex-0", "notes": "seed"}, "post"),
    ({"id": "ex-0", "notes": "seed", "post": None}, "post"),
    ({"id": "ex-0", "notes": "seed", "post": "\n"}, "post"),
]


@pytest.mark.parametrize(
    ("zero_shot", "adapter_run", "count", "allowed"),
    [
        (False, "", 1, True),
        (False, "", 2, True),
        (False, "", 0, False),
        (True, "", 0, False),
        (True, "", 1, False),
        (False, "run-a", 0, False),
        (False, "run-a", 1, False),
    ],
)
def test_build_plan_prompt_mode_policy_with_exemplar_file(
    tmp_path: Path, zero_shot: bool, adapter_run: str, count: int, allowed: bool
) -> None:
    exemplars_path = _write_exemplars(tmp_path / "ex.jsonl", _exemplars(count))
    request = modal_infer.PlanRequest(
        notes="hike", zero_shot=zero_shot, adapter_run=adapter_run, exemplars_jsonl=str(exemplars_path)
    )
    if not allowed:
        with pytest.raises(ValueError):
            modal_infer.build_plan(request)
        return
    plan = modal_infer.build_plan(request)
    exemplars = modal_infer.read_jsonl(exemplars_path)
    assert plan.zero_shot is False
    assert plan.prompt_texts == [build_few_shot_prompt(exemplars, "hike")]


@pytest.mark.parametrize(("malformed", "field_name"), MALFORMED_EXEMPLARS)
def test_build_plan_rejects_malformed_exemplars(tmp_path: Path, malformed: dict[str, Any], field_name: str) -> None:
    exemplars_path = _write_exemplars(tmp_path / "ex.jsonl", [*_exemplars(1), malformed])
    request = modal_infer.PlanRequest(notes="hike", exemplars_jsonl=str(exemplars_path))
    with pytest.raises(ValueError, match=f"exemplar 2: {field_name} must be a non-empty string"):
        modal_infer.build_plan(request)


def _writer_method(method: str, adapter_run: str) -> Any:
    from modal._utils.async_utils import synchronizer

    cls = modal_infer.GemmaWriter._get_user_cls()
    writer = cls()
    writer.model_id = modal_infer.DEFAULT_MODEL_ID
    writer.adapter_run = adapter_run
    writer.model = writer.tokenizer = None
    raw = synchronizer._translate_in(getattr(cls, method)).raw_f
    if method == "generate_post":
        return lambda rows, exemplars: raw(writer, rows[0]["notes"], exemplars, {"attempts": 1})
    return lambda rows, exemplars: list(raw(writer, rows, exemplars, {"attempts": 1}))


@pytest.mark.parametrize("method", ["generate_post", "generate_batch"])
@pytest.mark.parametrize(
    ("adapter_run", "exemplars", "allowed"),
    [
        ("", _exemplars(0), True),
        ("", _exemplars(1), True),
        *(("", [malformed], False) for malformed, _field_name in MALFORMED_EXEMPLARS),
        ("run-a", _exemplars(0), True),
        ("run-a", _exemplars(1), False),
    ],
)
def test_deployed_methods_enforce_the_cli_prompt_mode_policy(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    adapter_run: str,
    exemplars: list[dict[str, Any]],
    allowed: bool,
) -> None:
    prompts: list[str] = []

    def fake_hf_generate(_model: Any, _tokenizer: Any, prompt_text: str, _seed: int, _config: Any) -> dict[str, Any]:
        prompts.append(prompt_text)
        return {"raw_text": "small", "prompt_tokens": 5, "generation_tokens": 1, "elapsed_s": 0}

    monkeypatch.setattr(modal_infer, "hf_generate", fake_hf_generate)
    call = _writer_method(method, adapter_run)
    rows = [{"id": "dev-01", "notes": "hike"}]
    if not allowed:
        with pytest.raises(ValueError):
            call(rows, exemplars)
        assert prompts == []
        return
    call(rows, exemplars)
    assert prompts == [modal_infer.build_prompt_text("hike", exemplars)]


@pytest.mark.parametrize(
    "rows",
    [
        [{"id": "dev-01", "notes": "a"}, {"id": "dev-01", "notes": "b"}],
        [{"id": "", "notes": "a"}],
        [{"id": 7, "notes": "a"}],
        [{"notes": "a"}],
        [{"id": "dev-01", "notes": None}],
        [{"id": "dev-01", "notes": []}],
        [{"id": "dev-01", "notes": {}}],
        [{"id": "dev-01", "notes": 3}],
        [{"id": "dev-01", "notes": "   "}],
    ],
)
def test_prompt_rows_require_unique_ids_and_text_notes(tmp_path: Path, rows: list[dict[str, Any]]) -> None:
    prompts_path = tmp_path / "prompts.jsonl"
    prompts_path.write_text("".join(json.dumps({**row, "split": "dev"}) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid prompt rows"):
        modal_infer.build_plan(
            modal_infer.PlanRequest(prompts_jsonl=prompts_path, output_jsonl="out.jsonl", zero_shot=True)
        )
    with pytest.raises(ValueError, match="Invalid prompt rows"):
        _writer_method("generate_batch", "")(rows, [])


def test_modal_infer_dry_run_cli_does_not_write_output(tmp_path: Path) -> None:
    output_path = tmp_path / "dry.jsonl"

    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "train" / "modal_infer.py"),
            "--prompts-jsonl",
            str(PROJECT_ROOT / "prompts" / "notes.jsonl"),
            "--split",
            "dev",
            "--limit",
            "5",
            "--output-jsonl",
            str(output_path),
            "--zero-shot",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    payload = json.loads(proc.stdout)
    first_notes = next(
        row["notes"]
        for row in modal_infer.read_jsonl(PROJECT_ROOT / "prompts" / "notes.jsonl")
        if row["split"] == "dev"
    )
    # a dry run reports prompt sizes only, never the notes themselves
    assert payload["sample_prompt_chars"] == len(build_zero_shot_prompt(first_notes))
    assert first_notes not in proc.stdout
    assert payload["mode"] == "dry-run"
    assert payload["run_mode"] == "batch"
    assert payload["app_name"] == "gemma3-12b-pt-infer"
    assert payload["volume_name"] == "gemma3-12b-sft-vol"
    assert payload["prompts"] == 5
    assert payload["zero_shot"] is True
    assert payload["seed_range"] == [42, 42 + 4 * 100 + 7]
    assert not output_path.exists()
