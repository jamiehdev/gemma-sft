from __future__ import annotations

import contextlib
import functools
import itertools
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from scripts.common import build_few_shot_prompt, build_zero_shot_prompt
from train import infer, sft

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
) -> infer.GenerateFn:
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
    config = infer.GenerationConfig(attempts=4, seed=7, max_new_tokens=420)
    calls: list[tuple[str, int]] = []
    outputs = [
        "too short to pass\n---\nNotes: next",
        "\n" + _valid_post() + "\n\nNotes: leaked next prompt",
        _valid_post(),
    ]

    attempts_log = infer.run_attempts(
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
    config = infer.GenerationConfig(attempts=2, max_new_tokens=3)
    calls: list[tuple[str, int]] = []

    attempts_log = infer.run_attempts(
        "prompt",
        prompt_idx=0,
        config=config,
        generate_fn=_fake_generate(["one two three", "one"], calls),
    )

    assert [entry["finish_reason"] for entry in attempts_log] == ["length", "eos"]
    assert all(not entry["validation"]["valid"] for entry in attempts_log)


def test_run_attempts_rejects_budget_truncated_draft_and_keeps_retrying() -> None:
    config = infer.GenerationConfig(attempts=3, max_new_tokens=420)
    calls: list[tuple[str, int]] = []
    # both drafts pass word and paragraph checks; only the second ended on its own
    attempts_log = infer.run_attempts(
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
    config = infer.GenerationConfig(attempts=2, max_new_tokens=420)
    attempts_log = infer.run_attempts(
        "prompt",
        prompt_idx=0,
        config=config,
        generate_fn=_fake_generate([_valid_post()], [], generation_tokens=config.max_new_tokens, eos_hit=True),
    )

    assert [entry["finish_reason"] for entry in attempts_log] == ["eos"]
    assert attempts_log[0]["validation"]["valid"] is True


def test_truncated_only_row_fails() -> None:
    config = infer.GenerationConfig(attempts=2, max_new_tokens=420)
    row = infer.generate_row(
        {"id": "dev-01", "notes": "file recovery"},
        prompt_idx=0,
        exemplars=[],
        model_id=infer.DEFAULT_MODEL_ID,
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
        infer.GenerationConfig(**overrides)


@pytest.mark.parametrize("base_seed", [0, 42, 2**32 - 500, 2**32 - 101, 2**32 - 1])
def test_attempt_seeds_stay_legal_and_distinct_across_the_plan(base_seed: int) -> None:
    config = infer.GenerationConfig(seed=base_seed, attempts=infer.SEED_STRIDE - 1)
    prompts = 12
    seeds = [
        infer.attempt_seed(config.seed, prompt_idx, attempt_idx)
        for prompt_idx in range(prompts)
        for attempt_idx in range(config.attempts)
    ]
    assert all(0 <= seed <= infer.MAX_SEED for seed in seeds)
    assert len(set(seeds)) == len(seeds)
    assert infer.attempt_seed(42, 2, 1) == 42 + 2 * infer.SEED_STRIDE + 1


def test_result_rows_report_selected_and_failed_drafts() -> None:
    config = infer.GenerationConfig(attempts=2)
    valid_row = infer.generate_row(
        {"id": "dev-01", "split": "dev", "canary": True, "topic": "backups", "notes": "kept dumps"},
        prompt_idx=0,
        exemplars=[],
        model_id=infer.DEFAULT_MODEL_ID,
        adapter_run="run-a",
        config=config,
        generate_fn=_fake_generate(["short", _valid_post()], []),
    )
    failed_row = infer.generate_row(
        {"id": "dev-02", "split": "dev", "notes": "lubed switches"},
        prompt_idx=1,
        exemplars=[],
        model_id=infer.DEFAULT_MODEL_ID,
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

    assert infer.build_prompt_text("my notes", []) == build_zero_shot_prompt("my notes")
    assert infer.build_prompt_text("my notes", exemplars) == build_few_shot_prompt(exemplars, "my notes")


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

    plan = infer.build_plan(
        infer.PlanRequest(prompts_jsonl=prompts, limit=1, output_jsonl="out.jsonl", adapter_run="run-a")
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
    base_request = infer.PlanRequest(prompts_jsonl=prompts, output_jsonl="out.jsonl")

    with pytest.raises(ValueError, match="needs --exemplars-jsonl"):
        infer.build_plan(base_request)
    with pytest.raises(ValueError, match="only used for few-shot"):
        infer.build_plan(
            infer.PlanRequest(
                prompts_jsonl=prompts,
                output_jsonl="out.jsonl",
                zero_shot=True,
                exemplars_jsonl=str(exemplars_path),
            )
        )


def test_build_plan_single_and_batch_input_errors(tmp_path: Path) -> None:
    notes_file = tmp_path / "notes.txt"
    notes_file.write_text("  file notes \n", encoding="utf-8")

    plan = infer.build_plan(infer.PlanRequest(notes_file=str(notes_file), zero_shot=True))

    assert plan.run_mode == "single"
    assert plan.prompt_rows == [{"id": infer.SINGLE_POST_ID, "notes": "file notes"}]
    with pytest.raises(ValueError, match="only one of --notes"):
        infer.build_plan(infer.PlanRequest(notes="x", notes_file=str(notes_file), zero_shot=True))
    with pytest.raises(ValueError, match="--output-jsonl is required"):
        infer.build_plan(infer.PlanRequest(zero_shot=True))


def _write_adapter(directory: Path, filenames: tuple[str, ...] = infer.ADAPTER_REQUIRED_FILES) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for filename in filenames:
        (directory / filename).write_text("{}", encoding="utf-8")


def test_resolve_adapter_dir_prefers_peft_subdir_then_run_dir(tmp_path: Path, modal_infer: ModuleType) -> None:
    run_dir = tmp_path / "adapters" / "run-a"
    _write_adapter(run_dir)

    assert modal_infer.resolve_adapter_dir("run-a", str(tmp_path)) == run_dir

    _write_adapter(run_dir / "peft")
    assert modal_infer.resolve_adapter_dir("run-a", str(tmp_path)) == run_dir / "peft"

    with pytest.raises(FileNotFoundError, match="run-b"):
        modal_infer.resolve_adapter_dir("run-b", str(tmp_path))
    with pytest.raises(ValueError, match="run name"):
        modal_infer.resolve_adapter_dir("../escape", str(tmp_path))


def test_resolve_adapter_dir_says_whether_the_run_name_has_executions_that_never_finished(
    tmp_path: Path, modal_infer: ModuleType
) -> None:
    runs_dir = tmp_path / "runs" / "run-a"
    runs_dir_pattern = re.escape(str(runs_dir))
    with pytest.raises(FileNotFoundError, match=rf"run 'run-a': no execution in {runs_dir_pattern},"):
        modal_infer.resolve_adapter_dir("run-a", str(tmp_path))

    # two executions that crashed while training, and one that saved its weights and nothing after them
    older_run_id = "run-a-20260304T050607000000Z-abcdef01-0a1b2c3d"
    newest_run_id = "run-a-20260304T050607000001Z-abcdef01-4e5f6a7b"
    (runs_dir / older_run_id / "checkpoints").mkdir(parents=True)
    _write_adapter(runs_dir / newest_run_id / "adapter")
    (runs_dir / "run-a-20260303T040506000000Z-abcdef01-8c9d0e1f" / "checkpoints").mkdir(parents=True)

    unfinished = rf"none of the 3 execution\(s\) in {runs_dir_pattern} is complete \(newest: {newest_run_id}\)"
    with pytest.raises(FileNotFoundError, match=unfinished):
        modal_infer.resolve_adapter_dir("run-a", str(tmp_path))


@pytest.mark.parametrize("present", [(infer.ADAPTER_CONFIG_FILE,), ("adapter_model.safetensors",)])
def test_resolve_adapter_dir_rejects_incomplete_adapter(
    tmp_path: Path, modal_infer: ModuleType, present: tuple[str, ...]
) -> None:
    _write_adapter(tmp_path / "adapters" / "run-a", present)
    with pytest.raises(FileNotFoundError, match="No complete adapter"):
        modal_infer.resolve_adapter_dir("run-a", str(tmp_path))


# what a save or a transfer can leave of each required adapter file; None is no file
ADAPTER_CONFIG_STATES: dict[str, bytes | None] = {
    "missing": None,
    "empty": b"",
    "cut short": b'{"peft_type": "LO',
    "not an object": b"[]",
    "saved": b'{"peft_type": "LORA", "r": 16}',
}
ADAPTER_WEIGHTS_STATES: dict[str, bytes | None] = {"missing": None, "empty": b"", "saved": b"weights"}
ADAPTER_FILE_STATES = list(itertools.product(ADAPTER_CONFIG_STATES, ADAPTER_WEIGHTS_STATES))


def _put_adapter_files(directory: Path, config_state: str, weights_state: str) -> None:
    directory.mkdir(parents=True)
    contents = {
        infer.ADAPTER_CONFIG_FILE: ADAPTER_CONFIG_STATES[config_state],
        "adapter_model.safetensors": ADAPTER_WEIGHTS_STATES[weights_state],
    }
    for filename, content in contents.items():
        if content is not None:
            (directory / filename).write_bytes(content)


@pytest.mark.parametrize(("config_state", "weights_state"), ADAPTER_FILE_STATES)
def test_local_adapter_passes_the_check_before_the_model_load_only_with_both_files_saved_whole(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], config_state: str, weights_state: str
) -> None:
    adapter_dir = tmp_path / "peft"
    _put_adapter_files(adapter_dir, config_state, weights_state)

    exit_code = infer.cli_main(["--notes", "hike", "--adapter-dir", str(adapter_dir), "--dry-run"])

    complete = config_state == weights_state == "saved"
    assert exit_code == (0 if complete else 2)
    assert ("No complete adapter" in capsys.readouterr().err) == (not complete)


@pytest.mark.parametrize(("config_state", "weights_state"), ADAPTER_FILE_STATES)
def test_legacy_peft_directory_is_selected_only_when_whole_and_never_hides_the_adapter_beside_it(
    tmp_path: Path, modal_infer: ModuleType, config_state: str, weights_state: str
) -> None:
    run_dir = tmp_path / "adapters" / "run-a"
    _put_adapter_files(run_dir / "peft", config_state, weights_state)
    complete = config_state == weights_state == "saved"

    if complete:
        assert modal_infer.resolve_adapter_dir("run-a", str(tmp_path)) == run_dir / "peft"
    else:
        with pytest.raises(FileNotFoundError, match="No complete adapter"):
            modal_infer.resolve_adapter_dir("run-a", str(tmp_path))

    _write_adapter(run_dir)
    assert modal_infer.resolve_adapter_dir("run-a", str(tmp_path)) == (run_dir / "peft" if complete else run_dir)


class _MountedVolume:
    """Container-side stand-in: reload() brings in what was committed after the container mounted the volume."""

    def __init__(self, committed_since_mount: Callable[[], None] = lambda: None) -> None:
        self.committed_since_mount = committed_since_mount

    def reload(self) -> None:
        self.committed_since_mount()

    def commit(self) -> None:
        return None


def _mount_writer_volume(
    modal_infer: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    mount_path: Path,
    volume: _MountedVolume | None = None,
) -> list[dict[str, Any]]:
    """Give GemmaWriter containers a volume at `mount_path` and no model stack.

    Returns the list that every model load is added to, as its base model and adapter directory.
    """
    loads: list[dict[str, Any]] = []

    def load_nothing(model_id: str, adapter_dir: Path | None, **_options: Any) -> tuple[None, None]:
        loads.append({"model_id": model_id, "adapter_dir": adapter_dir})
        return None, None

    monkeypatch.setattr(modal_infer.train_app, "volume", volume or _MountedVolume())
    monkeypatch.setattr(
        modal_infer,
        "resolve_adapter_dir",
        functools.partial(modal_infer.resolve_adapter_dir, mount_path=str(mount_path)),
    )
    monkeypatch.setattr(infer, "load_model_and_tokenizer", load_nothing)
    return loads


def test_writer_resolves_its_adapter_before_importing_the_model_stack(
    modal_infer: ModuleType, start_writer: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(modal_infer.train_app, "volume", _MountedVolume())
    # a None module entry makes `import torch` raise, so reaching the model load fails differently
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(FileNotFoundError, match="missing-run"):
        start_writer("missing-run")("load")


def test_writer_loads_an_adapter_committed_after_its_container_mounted_the_volume(
    tmp_path: Path, modal_infer: ModuleType, start_writer: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter_dir = tmp_path / "adapters" / "run-a"
    volume = _MountedVolume(lambda: _write_adapter(adapter_dir))
    loads = _mount_writer_volume(modal_infer, monkeypatch, tmp_path, volume)

    start_writer("run-a")("load")

    assert loads == [{"model_id": infer.DEFAULT_MODEL_ID, "adapter_dir": adapter_dir}]


def test_writer_downloads_to_the_volume_and_keeps_the_xet_cache_off_it(
    no_hf_cache_named: None,
    modal_infer: ModuleType,
    start_writer: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mount_path = Path(modal_infer.train_app.VOLUME_MOUNT_PATH)
    _stub_model_stack(monkeypatch)
    monkeypatch.setattr(modal_infer.train_app, "volume", _MountedVolume())
    caches_while_loading: list[dict[str, str | None]] = []

    def load_tokenizer_and_report_caches(_model_id: str) -> SimpleNamespace:
        caches_while_loading.append({name: os.environ.get(name) for name in ("HF_HOME", "HF_XET_CACHE")})
        return SimpleNamespace(pad_token_id=0)

    monkeypatch.setattr(sys.modules["transformers"].AutoTokenizer, "from_pretrained", load_tokenizer_and_report_caches)

    start_writer("")("load")

    [caches] = caches_while_loading
    # downloaded weights stay on the volume for the next container
    assert caches["HF_HOME"] is not None
    assert Path(caches["HF_HOME"]).is_relative_to(mount_path)
    # hf-xet holds a log file open in its cache, and the writer reloads the volume before each request
    assert caches["HF_XET_CACHE"] is not None
    xet_cache_dir = Path(caches["HF_XET_CACHE"])
    assert xet_cache_dir.is_absolute()
    assert not xet_cache_dir.is_relative_to(mount_path)


@pytest.mark.parametrize("name", [".", "..", "december/lr-2e4", "a\\b", "-run", "run\x00"])
def test_build_plan_rejects_adapter_runs_training_rejects(name: str) -> None:
    with pytest.raises(ValueError, match="run name"):
        infer.build_plan(infer.PlanRequest(notes="release", adapter_run=name))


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
    request = infer.PlanRequest(
        notes="hike", zero_shot=zero_shot, adapter_run=adapter_run, exemplars_jsonl=str(exemplars_path)
    )
    if not allowed:
        with pytest.raises(ValueError):
            infer.build_plan(request)
        return
    plan = infer.build_plan(request)
    exemplars = infer.read_jsonl(exemplars_path)
    assert plan.zero_shot is False
    assert plan.prompt_texts == [build_few_shot_prompt(exemplars, "hike")]


@pytest.mark.parametrize(("malformed", "field_name"), MALFORMED_EXEMPLARS)
def test_build_plan_rejects_malformed_exemplars(tmp_path: Path, malformed: dict[str, Any], field_name: str) -> None:
    exemplars_path = _write_exemplars(tmp_path / "ex.jsonl", [*_exemplars(1), malformed])
    request = infer.PlanRequest(notes="hike", exemplars_jsonl=str(exemplars_path))
    with pytest.raises(ValueError, match=f"exemplar 2: {field_name} must be a non-empty string"):
        infer.build_plan(request)


def _request(call: Callable[..., Any], method: str, rows: list[dict[str, Any]], exemplars: list[dict[str, Any]]) -> Any:
    """Send prompt rows to a started writer by either of its request methods; returns the generated rows."""
    if method == "generate_post":
        return [call(method, rows[0]["notes"], exemplars, {"attempts": 1})]
    return list(call(method, rows, exemplars, {"attempts": 1}))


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
    tmp_path: Path,
    modal_infer: ModuleType,
    start_writer: Callable[..., Any],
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

    monkeypatch.setattr(infer, "hf_generate", fake_hf_generate)
    _write_adapter(tmp_path / "adapters" / "run-a")
    loads = _mount_writer_volume(modal_infer, monkeypatch, tmp_path)
    call = start_writer(adapter_run)
    rows = [{"id": "dev-01", "notes": "hike"}]
    if not allowed:
        with pytest.raises(ValueError):
            _request(call, method, rows, exemplars)
        assert prompts == []
        # a refused request costs no model load
        assert loads == []
        return
    _request(call, method, rows, exemplars)
    assert prompts == [infer.build_prompt_text("hike", exemplars)]


INVALID_PROMPT_ROWS = [
    [{"id": "dev-01", "notes": "a"}, {"id": "dev-01", "notes": "b"}],
    [{"id": "", "notes": "a"}],
    [{"id": 7, "notes": "a"}],
    [{"notes": "a"}],
    [{"id": "dev-01", "notes": None}],
    [{"id": "dev-01", "notes": []}],
    [{"id": "dev-01", "notes": {}}],
    [{"id": "dev-01", "notes": 3}],
    [{"id": "dev-01", "notes": "   "}],
]


@pytest.mark.parametrize("rows", INVALID_PROMPT_ROWS)
def test_prompt_rows_require_unique_ids_and_text_notes(tmp_path: Path, rows: list[dict[str, Any]]) -> None:
    prompts_path = tmp_path / "prompts.jsonl"
    prompts_path.write_text("".join(json.dumps({**row, "split": "dev"}) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid prompt rows"):
        infer.build_plan(
            infer.PlanRequest(prompts_jsonl=prompts_path, output_jsonl="out.jsonl", zero_shot=True)
        )


@pytest.mark.parametrize("rows", INVALID_PROMPT_ROWS)
def test_deployed_batch_rejects_invalid_prompt_rows(
    start_writer: Callable[..., Any], rows: list[dict[str, Any]]
) -> None:
    with pytest.raises(ValueError, match="Invalid prompt rows"):
        _request(start_writer(""), "generate_batch", rows, [])


def _batch_arguments(output_path: Path) -> list[str]:
    return [
        "--prompts-jsonl",
        str(PROJECT_ROOT / "prompts" / "notes.jsonl"),
        "--split",
        "dev",
        "--limit",
        "5",
        "--output-jsonl",
        str(output_path),
    ]


def test_infer_dry_run_cli_does_not_write_output(tmp_path: Path) -> None:
    output_path = tmp_path / "dry.jsonl"
    adapter_dir = tmp_path / "peft"
    _write_adapter(adapter_dir)

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "train.infer",
            "--adapter-dir",
            str(adapter_dir),
            *_batch_arguments(output_path),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)},
    )

    payload = json.loads(proc.stdout)
    assert payload["mode"] == "dry-run"
    assert payload["run_mode"] == "batch"
    assert payload["prompts"] == 5
    # naming an adapter selects the zero-shot prompt it was trained on
    assert payload["zero_shot"] is True
    assert payload["adapter_run"] == str(adapter_dir)
    assert payload["seed_range"] == [42, 42 + 4 * 100 + 7]
    # a direct run names no Modal resource
    assert not {"app_name", "volume_name", "hf_cache", "gpu", "adapter_runs_dir"} & payload.keys()
    assert not output_path.exists()


@pytest.mark.parametrize(
    ("extra_arguments", "named"),
    [
        (["--adapter-dir", "no-such-adapter"], "No complete adapter"),
        (["--adapter-dir", "incomplete"], "No complete adapter"),
        (["--adapter-dir", "complete", "--exemplars-jsonl", "ex.jsonl"], "--exemplars-jsonl is only used"),
        ([], "Base few-shot needs --exemplars-jsonl"),
    ],
)
def test_infer_cli_rejects_a_bad_request_before_it_needs_a_gpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    extra_arguments: list[str],
    named: str,
) -> None:
    _write_adapter(tmp_path / "complete")
    _write_adapter(tmp_path / "incomplete", (infer.ADAPTER_CONFIG_FILE,))
    monkeypatch.chdir(tmp_path)

    # a live run: a bad request is reported the same with or without --dry-run
    assert infer.cli_main(["--notes", "hike", *extra_arguments]) == 2

    captured = capsys.readouterr()
    assert captured.err.startswith("ERROR: ")
    assert named in captured.err
    assert captured.out == ""


def test_live_infer_cli_stops_without_a_cuda_gpu_before_it_loads_or_writes_anything(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], gpu_problem: str
) -> None:
    output_path = tmp_path / "out.jsonl"
    adapter_dir = tmp_path / "peft"
    _write_adapter(adapter_dir)

    assert infer.cli_main(["--adapter-dir", str(adapter_dir), *_batch_arguments(output_path)]) == 1

    captured = capsys.readouterr()
    assert captured.err.startswith(f"ERROR: {gpu_problem}")
    assert captured.out == ""
    assert not output_path.exists()


class _LoadedModel:
    """Stand-in for a base model, and for the PEFT model that wraps it."""

    def merge_and_unload(self) -> _LoadedModel:
        return self

    def eval(self) -> None:
        return None


def _saved_run_adapter(run_adapter_dir: Path, content: bytes) -> Path:
    """What a finished run saved in its own directory: every adapter file holds `content`."""
    run_adapter_dir.mkdir(parents=True)
    for name in sft.ADAPTER_ARTIFACT_FILES:
        (run_adapter_dir / name).write_bytes(content)
    return run_adapter_dir


def test_local_adapter_load_reads_one_adapter_while_another_is_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter_dir = tmp_path / "adapters" / "run-a" / "peft"
    old_run_adapter = _saved_run_adapter(tmp_path / "runs" / "old" / "adapter", b"old")
    new_run_adapter = _saved_run_adapter(tmp_path / "runs" / "new" / "adapter", b"new")
    sft.publish_run_adapter(old_run_adapter, adapter_dir)
    reads: list[dict[str, bytes | bool]] = []
    publications: list[Future[list[str]]] = []

    with ThreadPoolExecutor(max_workers=1) as executor:

        class _TwoReadPeftModel:
            """Reads the adapter's config, then its weights, as PeftModel.from_pretrained does."""

            @staticmethod
            def from_pretrained(model: _LoadedModel, loaded_dir: str) -> _LoadedModel:
                config = (Path(loaded_dir) / infer.ADAPTER_CONFIG_FILE).read_bytes()
                # another run finishes and publishes its adapter between the two reads
                publication = executor.submit(sft.publish_run_adapter, new_run_adapter, adapter_dir)
                publications.append(publication)
                published, _ = wait([publication], timeout=0.2)
                weights = (Path(loaded_dir) / "adapter_model.safetensors").read_bytes()
                reads.append({"config": config, "weights": weights, "published between": bool(published)})
                return model

        model_stack = {
            "torch": SimpleNamespace(bfloat16="bfloat16"),
            "transformers": SimpleNamespace(
                AutoTokenizer=SimpleNamespace(from_pretrained=lambda _model_id: SimpleNamespace(pad_token_id=0)),
                Gemma3ForConditionalGeneration=SimpleNamespace(
                    from_pretrained=lambda _model_id, **_options: _LoadedModel()
                ),
            ),
            "peft": SimpleNamespace(PeftModel=_TwoReadPeftModel),
        }
        for name, module in model_stack.items():
            monkeypatch.setitem(sys.modules, name, module)
        infer.load_model_and_tokenizer("base-model", adapter_dir)
        [publication] = publications
        publication.result()

    assert reads == [{"config": b"old", "weights": b"old", "published between": False}]
    # the publication went through once the load had read both files
    assert (adapter_dir / infer.ADAPTER_CONFIG_FILE).read_bytes() == b"new"
    assert (adapter_dir / "adapter_model.safetensors").read_bytes() == b"new"


def test_modal_infer_dry_run_cli_does_not_write_output(tmp_path: Path, modal_infer: ModuleType) -> None:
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
        for row in infer.read_jsonl(PROJECT_ROOT / "prompts" / "notes.jsonl")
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


def _short_draft(*_arguments: Any) -> dict[str, Any]:
    """Stands in for `infer.hf_generate`: one short draft, whatever the model and prompt."""
    return {"raw_text": "A post.", "prompt_tokens": 8, "generation_tokens": 4, "elapsed_s": 0.0}


def _stub_remote_writer(modal_infer: ModuleType, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, str]]:
    """Stand in for the deployed GemmaWriter, answering its remote calls on this machine.

    Returns the list that the parameters of every writer the entrypoint starts are added to.
    """
    started: list[dict[str, str]] = []

    def start(model_id: str, adapter_run: str) -> SimpleNamespace:
        started.append({"model_id": model_id, "adapter_run": adapter_run})

        def row(prompt_row: dict[str, Any]) -> dict[str, Any]:
            return infer.build_result_row(
                prompt_row,
                model_id=model_id,
                adapter_run=adapter_run,
                zero_shot=True,
                config=infer.GenerationConfig(),
                attempts_log=[],
                elapsed_s=0.0,
            )

        def generate_post(notes: str, _exemplars: Any, _config: Any) -> dict[str, Any]:
            return row({"id": infer.SINGLE_POST_ID, "notes": notes})

        def generate_batch(prompt_rows: list[dict[str, Any]], _exemplars: Any, _config: Any) -> Any:
            return map(row, prompt_rows)

        return SimpleNamespace(
            generate_post=SimpleNamespace(remote=generate_post),
            generate_batch=SimpleNamespace(remote_gen=generate_batch),
        )

    monkeypatch.setattr(modal_infer, "GemmaWriter", SimpleNamespace(with_options=lambda **_options: start))
    return started


def _modal_run(modal_infer: ModuleType, monkeypatch: pytest.MonkeyPatch, arguments: list[str]) -> None:
    """Call the entrypoint as `modal run train/modal_infer.py <arguments>` does, without starting an app.

    The options are parsed by the command that Modal's CLI builds from the entrypoint's
    signature. What the entrypoint raises is raised here.
    """
    from modal.cli import run as modal_cli

    monkeypatch.setattr(modal_cli, "run_app", lambda *_arguments, **_options: contextlib.nullcontext())
    command = modal_cli._get_click_command_for_local_entrypoint(modal_infer.app, modal_infer.modal_main)
    # what `modal run` holds for its own options when none is given
    modal_run_options = {
        "detach": False,
        "show_progress": None,
        "show_timestamps": False,
        "name": None,
        "env": None,
        "interactive": False,
        "result_path": None,
    }
    try:
        command.main(arguments, obj=modal_run_options, standalone_mode=False)
    except modal_cli._CliUserExecutionError as wrapped:
        assert wrapped.__cause__ is not None
        raise wrapped.__cause__ from None


@pytest.fixture(params=["python -m train.infer", "modal run train/modal_infer.py"])
def run_generation_command(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Callable[[list[str]], bool]:
    """Each command that generates posts and writes them, with no GPU, model or Modal app behind it.

    The value runs the command with the arguments it is given, and says whether it accepted them.
    """
    if request.param == "python -m train.infer":
        monkeypatch.setattr(infer.sft_utils, "ensure_cuda_gpu_available", lambda: None)
        monkeypatch.setattr(infer, "load_model_and_tokenizer", lambda *_arguments, **_options: (None, None))
        monkeypatch.setattr(infer, "hf_generate", _short_draft)
        return lambda arguments: infer.cli_main(arguments) == 0

    modal_infer = request.getfixturevalue("modal_infer")
    _stub_remote_writer(modal_infer, monkeypatch)

    def run_entrypoint(arguments: list[str]) -> bool:
        try:
            _modal_run(modal_infer, monkeypatch, arguments)
        except ValueError:
            return False
        return True

    return run_entrypoint


NOTES_ARGUMENTS = {
    "no --notes": [],
    "empty --notes": ["--notes", ""],
    "blank --notes": ["--notes", " \n"],
    "--notes": ["--notes", "A single note."],
}
NOTES_FILES = (
    "no --notes-file",
    "empty path",
    "file with notes",
    "empty file",
    "blank file",
    "missing file",
    "directory",
)


def _notes_file_arguments(tmp_path: Path, notes_file: str) -> list[str]:
    if notes_file == "no --notes-file":
        return []
    if notes_file == "empty path":
        return ["--notes-file", ""]
    path = tmp_path / "notes-source"
    if notes_file == "file with notes":
        path.write_text("A single note.\n", encoding="utf-8")
    elif notes_file == "empty file":
        path.touch()
    elif notes_file == "blank file":
        path.write_text(" \n", encoding="utf-8")
    elif notes_file == "directory":
        path.mkdir()
    return ["--notes-file", str(path)]


@pytest.mark.parametrize("notes", NOTES_ARGUMENTS)
@pytest.mark.parametrize("notes_file", NOTES_FILES)
def test_only_a_request_that_names_no_notes_source_runs_the_batch_and_a_refused_one_keeps_the_output_file(
    tmp_path: Path, run_generation_command: Callable[[list[str]], bool], notes: str, notes_file: str
) -> None:
    prompts_path = tmp_path / "prompts.jsonl"
    batch_note = {"id": "batch-note", "split": "dev", "notes": "A batch note."}
    prompts_path.write_text(json.dumps(batch_note) + "\n", encoding="utf-8")
    output_path = tmp_path / "posts.jsonl"
    earlier_posts = json.dumps({"id": "earlier-post", "text": "Written before."}) + "\n"
    output_path.write_text(earlier_posts, encoding="utf-8")

    accepted = run_generation_command(
        [
            "--zero-shot",
            "--attempts",
            "1",
            "--prompts-jsonl",
            str(prompts_path),
            "--output-jsonl",
            str(output_path),
            *NOTES_ARGUMENTS[notes],
            *_notes_file_arguments(tmp_path, notes_file),
        ]
    )

    written = output_path.read_text(encoding="utf-8")
    written_ids = [json.loads(line)["id"] for line in written.splitlines()]
    sources = (notes, notes_file)
    if sources == ("no --notes", "no --notes-file"):
        # a batch starts its output file again
        assert (accepted, written_ids) == (True, ["batch-note"])
    elif sources in {("--notes", "no --notes-file"), ("no --notes", "file with notes")}:
        assert (accepted, written_ids) == (True, ["earlier-post", infer.SINGLE_POST_ID])
    else:
        assert (accepted, written) == (False, earlier_posts)


OTHER_BASE_MODEL = "google/gemma-3-12b-pt"


def _config_recording(base_model: Any) -> dict[str, Any]:
    """An adapter config as PEFT saves one, which names the base model the adapter was trained on."""
    return {"peft_type": "LORA", "base_model_name_or_path": base_model}


ADAPTER_OF_OTHER_BASE = _config_recording(OTHER_BASE_MODEL)
# (the adapter's config, or None for no adapter; the model id asked for, or None; the base model to load)
BASE_MODEL_CASES = [
    pytest.param(ADAPTER_OF_OTHER_BASE, None, OTHER_BASE_MODEL, id="adapter trained on another base"),
    pytest.param(_config_recording(infer.DEFAULT_MODEL_ID), None, infer.DEFAULT_MODEL_ID, id="adapter of the default"),
    pytest.param({"peft_type": "LORA"}, None, infer.DEFAULT_MODEL_ID, id="adapter that records no base"),
    pytest.param(_config_recording(None), None, infer.DEFAULT_MODEL_ID, id="adapter that records a null base"),
    pytest.param(_config_recording(" "), None, infer.DEFAULT_MODEL_ID, id="adapter that records a blank base"),
    pytest.param(ADAPTER_OF_OTHER_BASE, OTHER_BASE_MODEL, OTHER_BASE_MODEL, id="the adapter's base asked for"),
    pytest.param(ADAPTER_OF_OTHER_BASE, infer.DEFAULT_MODEL_ID, infer.DEFAULT_MODEL_ID, id="another base asked for"),
    pytest.param(None, None, infer.DEFAULT_MODEL_ID, id="no adapter"),
    pytest.param(None, OTHER_BASE_MODEL, OTHER_BASE_MODEL, id="no adapter, base asked"),
]


def _write_adapter_with_config(directory: Path, adapter_config: dict[str, Any]) -> Path:
    _write_adapter(directory)
    (directory / infer.ADAPTER_CONFIG_FILE).write_text(json.dumps(adapter_config), encoding="utf-8")
    return directory


def _stub_model_stack(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Stand in for torch, Transformers and PEFT; returns the list of what is asked of the Hub, in order."""
    requested: list[tuple[str, str]] = []

    def load_tokenizer(model_id: str) -> SimpleNamespace:
        requested.append(("tokenizer", model_id))
        return SimpleNamespace(pad_token_id=0)

    def load_base_model(model_id: str, **_options: Any) -> _LoadedModel:
        requested.append(("base model", model_id))
        return _LoadedModel()

    model_stack = {
        "torch": SimpleNamespace(bfloat16="bfloat16"),
        "transformers": SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer),
            Gemma3ForConditionalGeneration=SimpleNamespace(from_pretrained=load_base_model),
        ),
        "peft": SimpleNamespace(PeftModel=SimpleNamespace(from_pretrained=lambda model, _adapter_dir: model)),
    }
    for name, module in model_stack.items():
        monkeypatch.setitem(sys.modules, name, module)
    return requested


@pytest.mark.parametrize("dry_run", [False, True], ids=["live", "dry run"])
@pytest.mark.parametrize(("adapter_config", "asked_model_id", "expected_model_id"), BASE_MODEL_CASES)
def test_infer_cli_loads_and_reports_the_base_model_of_its_adapter_unless_another_is_asked_for(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    adapter_config: dict[str, Any] | None,
    asked_model_id: str | None,
    expected_model_id: str,
    dry_run: bool,
) -> None:
    requested = _stub_model_stack(monkeypatch)
    monkeypatch.setattr(infer.sft_utils, "ensure_cuda_gpu_available", lambda: None)
    monkeypatch.setattr(infer, "hf_generate", _short_draft)
    output_path = tmp_path / "post.jsonl"
    arguments = ["--zero-shot", "--notes", "hike", "--attempts", "1", "--output-jsonl", str(output_path)]
    if adapter_config is not None:
        adapter_dir = _write_adapter_with_config(tmp_path / "peft", adapter_config)
        arguments += ["--adapter-dir", str(adapter_dir)]
    if asked_model_id is not None:
        arguments += ["--model-id", asked_model_id]
    if dry_run:
        arguments.append("--dry-run")

    assert infer.cli_main(arguments) == 0

    captured = capsys.readouterr()
    if dry_run:
        assert json.loads(captured.out)["model_id"] == expected_model_id
        assert requested == []
        return
    assert requested == [("tokenizer", expected_model_id), ("base model", expected_model_id)]
    assert json.loads(output_path.read_text(encoding="utf-8"))["model"] == expected_model_id
    # merging into a base other than the adapter's own is said, with both names
    trained_on = (adapter_config or {}).get("base_model_name_or_path")
    if trained_on == OTHER_BASE_MODEL and expected_model_id != OTHER_BASE_MODEL:
        assert f"WARNING: merging the adapter in {tmp_path / 'peft'}, trained on {OTHER_BASE_MODEL!r}" in captured.err
        assert repr(expected_model_id) in captured.err
    else:
        assert captured.err == ""


@pytest.mark.parametrize("asked_model_id", [None, infer.DEFAULT_MODEL_ID], ids=["base of the adapter", "base asked"])
def test_infer_cli_merges_an_adapter_published_while_its_base_model_loaded_only_into_a_base_asked_for(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    asked_model_id: str | None,
) -> None:
    requested = _stub_model_stack(monkeypatch)
    monkeypatch.setattr(infer.sft_utils, "ensure_cuda_gpu_available", lambda: None)
    monkeypatch.setattr(infer, "hf_generate", _short_draft)
    adapter_dir = _write_adapter_with_config(tmp_path / "peft", _config_recording(infer.DEFAULT_MODEL_ID))
    output_path = tmp_path / "post.jsonl"
    base_model_loader = sys.modules["transformers"].Gemma3ForConditionalGeneration
    load_base_model = base_model_loader.from_pretrained
    merged_adapters: list[str | None] = []

    def load_base_model_while_another_run_publishes(model_id: str, **options: Any) -> _LoadedModel:
        model = load_base_model(model_id, **options)
        # a run that trained on another base model publishes its adapter before the load takes the lock
        _write_adapter_with_config(adapter_dir, ADAPTER_OF_OTHER_BASE)
        return model

    def merge_adapter(model: _LoadedModel, loaded_dir: str) -> _LoadedModel:
        merged_adapters.append(infer.read_adapter_base_model(Path(loaded_dir)))
        return model

    monkeypatch.setattr(base_model_loader, "from_pretrained", load_base_model_while_another_run_publishes)
    monkeypatch.setattr(sys.modules["peft"].PeftModel, "from_pretrained", merge_adapter)
    arguments = ["--adapter-dir", str(adapter_dir), "--notes", "hike", "--attempts", "1"]
    arguments += ["--output-jsonl", str(output_path)]
    if asked_model_id is not None:
        arguments += ["--model-id", asked_model_id]

    exit_code = infer.cli_main(arguments)

    captured = capsys.readouterr()
    assert requested == [("tokenizer", infer.DEFAULT_MODEL_ID), ("base model", infer.DEFAULT_MODEL_ID)]
    if asked_model_id is None:
        # the loaded base is the one the replaced adapter was trained on, and nobody asked for it
        assert exit_code == 1
        assert merged_adapters == []
        assert captured.err.startswith("ERROR: ")
        assert repr(infer.DEFAULT_MODEL_ID) in captured.err
        assert repr(OTHER_BASE_MODEL) in captured.err
        assert not output_path.exists()
        return
    assert exit_code == 0
    assert merged_adapters == [OTHER_BASE_MODEL]
    assert f"WARNING: merging the adapter in {adapter_dir}, trained on {OTHER_BASE_MODEL!r}" in captured.err
    assert json.loads(output_path.read_text(encoding="utf-8"))["model"] == infer.DEFAULT_MODEL_ID


@pytest.mark.parametrize("model_id", ["", " "])
@pytest.mark.parametrize("with_adapter", [False, True])
def test_infer_cli_refuses_a_blank_model_id_before_it_loads_anything(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    model_id: str,
    with_adapter: bool,
) -> None:
    requested = _stub_model_stack(monkeypatch)
    arguments = ["--zero-shot", "--notes", "hike", "--model-id", model_id]
    if with_adapter:
        adapter_dir = _write_adapter_with_config(tmp_path / "peft", _config_recording(OTHER_BASE_MODEL))
        arguments += ["--adapter-dir", str(adapter_dir)]

    assert infer.cli_main(arguments) == 2

    assert "--model-id must not be empty" in capsys.readouterr().err
    assert requested == []


@pytest.mark.parametrize("method", ["generate_post", "generate_batch"])
@pytest.mark.parametrize(("adapter_config", "asked_model_id", "expected_model_id"), BASE_MODEL_CASES)
def test_writer_loads_and_reports_the_base_model_that_the_direct_command_would(
    tmp_path: Path,
    modal_infer: ModuleType,
    start_writer: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
    adapter_config: dict[str, Any] | None,
    asked_model_id: str | None,
    expected_model_id: str,
    method: str,
) -> None:
    monkeypatch.setattr(infer, "hf_generate", _short_draft)
    loads = _mount_writer_volume(modal_infer, monkeypatch, tmp_path)
    adapter_run = ""
    adapter_dir = None
    if adapter_config is not None:
        adapter_run = "run-a"
        adapter_dir = _write_adapter_with_config(tmp_path / "adapters" / adapter_run, adapter_config)
    # the parameters the entrypoint starts a writer with for these options
    call = start_writer(adapter_run, modal_infer.writer_model_id(asked_model_id, adapter_run))

    rows = _request(call, method, [{"id": "dev-01", "notes": "hike"}], [])

    assert loads == [{"model_id": expected_model_id, "adapter_dir": adapter_dir}]
    assert [row["model"] for row in rows] == [expected_model_id]


@pytest.mark.parametrize(
    ("arguments", "writer_parameters"),
    [
        # "" leaves the base model to the adapter that the container finds on the volume
        (["--adapter-run", "run-a"], {"model_id": "", "adapter_run": "run-a"}),
        (
            ["--adapter-run", "run-a", "--model-id", OTHER_BASE_MODEL],
            {"model_id": OTHER_BASE_MODEL, "adapter_run": "run-a"},
        ),
        (["--zero-shot"], {"model_id": infer.DEFAULT_MODEL_ID, "adapter_run": ""}),
        (["--zero-shot", "--model-id", OTHER_BASE_MODEL], {"model_id": OTHER_BASE_MODEL, "adapter_run": ""}),
    ],
)
def test_modal_entrypoint_starts_its_writer_with_the_model_id_asked_for_or_leaves_it_to_the_adapter(
    modal_infer: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    arguments: list[str],
    writer_parameters: dict[str, str],
) -> None:
    started = _stub_remote_writer(modal_infer, monkeypatch)

    _modal_run(modal_infer, monkeypatch, ["--notes", "hike", *arguments])

    assert started == [writer_parameters]


@pytest.mark.parametrize("model_id", ["", " "])
@pytest.mark.parametrize("mode_arguments", [["--zero-shot"], ["--adapter-run", "run-a"]])
@pytest.mark.parametrize("dry_run_arguments", [[], ["--dry-run"]])
def test_modal_entrypoint_refuses_a_blank_model_id_before_it_starts_a_writer(
    modal_infer: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    model_id: str,
    mode_arguments: list[str],
    dry_run_arguments: list[str],
) -> None:
    started = _stub_remote_writer(modal_infer, monkeypatch)

    with pytest.raises(ValueError, match="--model-id must not be empty"):
        _modal_run(
            modal_infer,
            monkeypatch,
            ["--notes", "hike", "--model-id", model_id, *mode_arguments, *dry_run_arguments],
        )

    assert started == []


@pytest.mark.parametrize(
    ("arguments", "model_id"),
    [
        # only the container that holds the adapter can read the base model its config records
        (["--adapter-run", "run-a"], None),
        (["--adapter-run", "run-a", "--model-id", OTHER_BASE_MODEL], OTHER_BASE_MODEL),
        (["--zero-shot"], infer.DEFAULT_MODEL_ID),
    ],
)
def test_modal_dry_run_names_the_base_model_only_when_this_machine_can_know_it(
    modal_infer: ModuleType, capsys: pytest.CaptureFixture[str], arguments: list[str], model_id: str | None
) -> None:
    assert modal_infer.cli_main(["--notes", "hike", "--dry-run", *arguments]) == 0

    assert json.loads(capsys.readouterr().out)["model_id"] == model_id
