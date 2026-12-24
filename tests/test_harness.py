from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from scripts import common, generate, validate

ROOT = Path(__file__).resolve().parent.parent
NOTES_PATH = ROOT / "prompts" / "notes.jsonl"


def make_prose(word_count: int = 210, paragraphs: int = 3) -> str:
    base_sentences = [
        "I ran into this small snag during a quiet afternoon cleanup and kept notes before forgetting the details.",
        "Nothing broke dramatically at first, which made the drift harder to spot until a fresh machine behaved differently.",
        "After checking the raw output rather than guessing, the cause turned out far simpler than the original hunch.",
        "Trimming away the clever workaround left a plain setup that anyone else on the desk could follow quickly.",
        "I wrote down the exact trade-off on paper so future updates stay boring and predictable.",
        "The next morning I replayed the steps from scratch and confirmed the weird flicker had disappeared completely.",
    ]
    words: list[str] = []
    idx = 0
    while len(words) < word_count:
        sentence = base_sentences[idx % len(base_sentences)]
        words.extend(sentence.split())
        idx += 1
    words = words[:word_count]
    chunk = word_count // paragraphs
    parts: list[str] = []
    for p_idx in range(paragraphs):
        start = p_idx * chunk
        end = word_count if p_idx == paragraphs - 1 else (p_idx + 1) * chunk
        part = " ".join(words[start:end]).rstrip(",;:")
        if not part.endswith("."):
            part += "."
        parts.append(part)
    return "\n\n".join(parts)


def test_notes_jsonl_integrity_and_disjointness() -> None:
    rows = common.read_jsonl(NOTES_PATH)
    assert len(rows) == 102

    ids = [row["id"] for row in rows]
    assert len(ids) == len(set(ids))

    dev_rows = [row for row in rows if row["split"] == "dev"]
    holdout_rows = [row for row in rows if row["split"] == "holdout"]
    canary_rows = [row for row in rows if row["canary"] is True]

    assert len(dev_rows) == 30
    assert len(holdout_rows) == 72
    assert len(canary_rows) == 20
    assert {row["id"] for row in canary_rows} == {f"dev-{i:02d}" for i in range(1, 21)}
    assert all(row["canary"] is False for row in holdout_rows)

    topics = [row["topic"].lower() for row in rows]
    assert len(topics) == len(set(topics))

    for row in rows:
        combined = f"{row['topic']} {row['notes']}"
        assert common.find_non_ascii(combined) == [], f"non-ASCII in {row['id']}"
        wc = common.count_words(row["notes"])
        assert 30 <= wc <= 80, f"{row['id']} has {wc} words"


def test_validator_rules() -> None:
    good = make_prose(word_count=210, paragraphs=3)
    res_good = validate.validate_text(good)
    assert res_good["valid"] is True
    assert res_good["words"] == 210
    assert res_good["paragraphs"] == 3

    warn_draft = make_prose(word_count=270, paragraphs=3)
    res_warn = validate.validate_text(warn_draft)
    assert res_warn["valid"] is True
    assert any("warn threshold" in msg for msg in res_warn["warnings"])

    too_long = make_prose(word_count=290, paragraphs=3)
    assert not validate.validate_text(too_long)["valid"]

    too_short = make_prose(word_count=150, paragraphs=3)
    res_short = validate.validate_text(too_short)
    assert not res_short["valid"]
    assert any("below minimum" in err for err in res_short["errors"])

    res_empty = validate.validate_text("  \n")
    assert not res_empty["valid"]
    assert res_empty["words"] == 0

    two_paras = make_prose(word_count=210, paragraphs=2)
    assert not validate.validate_text(two_paras)["valid"]

    with_heading = "# Title\n\n" + good
    res_heading = validate.validate_text(with_heading)
    assert not res_heading["valid"]
    assert any("heading" in err for err in res_heading["errors"])

    with_bold_title = "**Title**\n\n" + good
    res_bold_title = validate.validate_text(with_bold_title)
    assert not res_bold_title["valid"]
    assert any("heading" in err for err in res_bold_title["errors"])

    with_url = good + " Visit https://example.com today."
    res_url = validate.validate_text(with_url)
    assert not res_url["valid"]
    assert any("URL" in err for err in res_url["errors"])

    with_email = good + " Write to someone@example.com today."
    res_email = validate.validate_text(with_email)
    assert not res_email["valid"]
    assert any("email" in err for err in res_email["errors"])

    with_unicode = good.replace(" ", " \u00e9 ", 1)
    res_uni = validate.validate_text(with_unicode)
    assert not res_uni["valid"]
    assert any("non-ASCII" in err for err in res_uni["errors"])


def test_generate_dry_run_and_guards(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exemplars_path = tmp_path / "exemplars.jsonl"
    post_text = make_prose(word_count=190, paragraphs=3)
    dry_run_args = [
        "--prompts",
        str(NOTES_PATH),
        "--exemplars",
        str(exemplars_path),
        "--split",
        "dev",
        "--canary-only",
        "--limit",
        "2",
        "--dry-run",
    ]

    with pytest.raises(SystemExit):
        generate.main(["--prompts", str(NOTES_PATH), "--dry-run"])
    assert "--exemplars is required unless --zero-shot" in capsys.readouterr().err

    exemplars_path.write_text("", encoding="utf-8")
    assert generate.main(dry_run_args) == 2
    assert "at least one exemplar" in capsys.readouterr().err

    malformed_exemplars = [
        {"notes": "one short observation.", "post": post_text},
        {"id": "ex-02", "notes": "  ", "post": post_text},
        {"id": "ex-03", "notes": "one short observation.", "post": 7},
    ]
    common.write_jsonl(exemplars_path, malformed_exemplars)
    assert generate.main(dry_run_args) == 2
    refusal = capsys.readouterr().err
    assert "exemplar 1: id must be a non-empty string" in refusal
    assert "exemplar 2: notes must be a non-empty string" in refusal
    assert "exemplar 3: post must be a non-empty string" in refusal

    common.write_jsonl(
        exemplars_path,
        [
            {
                "id": "ex-01",
                "topic": "sample",
                "notes": "one short observation. second observation. third observation.",
                "post": post_text,
            }
        ],
    )

    prompt_text = common.build_few_shot_prompt(common.read_jsonl(exemplars_path), "target note here.")
    assert prompt_text.startswith("Notes: ")
    assert "\n\nPost:\n" in prompt_text
    assert "\n\n---\n\nNotes: target note here.\n\nPost:\n" in prompt_text
    assert "<|im_start|>" not in prompt_text
    assert "<start_of_turn>" not in prompt_text

    code_ok = generate.main(dry_run_args)
    assert code_ok == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "dry-run"
    assert payload["prompts"] == 2
    assert payload["exemplars"] == 1
    assert payload["stop_sequences"] == ["\n---", "\nNotes:"]


def test_validator_paragraph_range_and_backward_compat() -> None:
    four_paras = make_prose(word_count=210, paragraphs=4)
    assert not validate.validate_text(four_paras, paragraphs=3)["valid"]

    res_in_range = validate.validate_text(
        four_paras,
        min_paragraphs=2,
        max_paragraphs=7,
    )
    assert res_in_range["valid"] is True
    assert res_in_range["paragraphs"] == 4

    res_too_few = validate.validate_text(
        make_prose(word_count=210, paragraphs=2),
        min_paragraphs=3,
        max_paragraphs=7,
    )
    assert not res_too_few["valid"]
    assert any("below minimum" in err for err in res_too_few["errors"])

    res_too_many = validate.validate_text(
        make_prose(word_count=210, paragraphs=6),
        min_paragraphs=2,
        max_paragraphs=5,
    )
    assert not res_too_many["valid"]
    assert any("exceeds maximum" in err for err in res_too_many["errors"])


def test_trim_at_stop_sequence_and_mlx_early_stop() -> None:
    raw = "First paragraph.\n\nNotes: leaked prompt\n---\ntrailing"
    trimmed, hit = generate.trim_at_stop_sequence(raw, common.FEW_SHOT_STOP_SEQUENCES)
    assert trimmed == "First paragraph.\n"
    assert hit == "\nNotes:"

    clean = "Only prose here with no markers."
    same, no_hit = generate.trim_at_stop_sequence(clean, common.FEW_SHOT_STOP_SEQUENCES)
    assert same == clean
    assert no_hit is None

    class FakeChunk:
        def __init__(self, text: str, gen_tokens: int) -> None:
            self.text = text
            self.prompt_tokens = 120
            self.generation_tokens = gen_tokens
            self.generation_tps = 14.5
            self.peak_memory = 7.2
            self.finish_reason = None

    class FakeMx:
        def __init__(self) -> None:
            self.cleared = 0

        def clear_cache(self) -> None:
            self.cleared += 1

    emitted: list[str] = []

    def fake_stream_generate(*_args: object, **_kwargs: object):
        for idx, piece in enumerate(["Hello ", "world.\n", "---", " SHOULD_NOT_RUN"], start=1):
            emitted.append(piece)
            yield FakeChunk(piece, idx)

    mx_fake = FakeMx()
    result = generate.generate_mlx_local(
        model=object(),
        tokenizer=object(),
        prompt="Notes: test\n\nPost:\n",
        max_tokens=50,
        temperature=0.8,
        top_p=0.95,
        min_p=0.0,
        stop_sequences=common.FEW_SHOT_STOP_SEQUENCES,
        mx_module=mx_fake,
        stream_generate_fn=fake_stream_generate,
        make_sampler_fn=lambda **_kw: lambda x: x,
    )
    assert result["text"] == "Hello world."
    assert result["stop_hit"] == "\n---"
    assert result["finish_reason"] == "stop"
    assert " SHOULD_NOT_RUN" not in emitted
    assert mx_fake.cleared == 1


def test_generate_early_exit_resume_and_error_resilience(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exemplars_path = tmp_path / "exemplars.jsonl"
    prompts_path = tmp_path / "prompts.jsonl"
    out_path = tmp_path / "out.jsonl"
    common.write_jsonl(
        exemplars_path,
        [
            {
                "id": "ex-1",
                "notes": "short note.",
                "post": make_prose(word_count=190, paragraphs=3),
            }
        ],
    )
    common.write_jsonl(
        prompts_path,
        [
            {"id": "p-1", "split": "dev", "notes": "first test note."},
            {"id": "p-2", "split": "dev", "notes": "second test note."},
        ],
    )
    valid_text = make_prose(word_count=200, paragraphs=4)
    calls = {"count": 0}

    def fake_call_completions(**_kwargs: object) -> str:
        calls["count"] += 1
        if calls["count"] == 1:
            raise TimeoutError("simulated timeout")
        return valid_text + "\n---\nextra"

    monkeypatch.setattr(generate, "call_completions", fake_call_completions)

    exit_code = generate.main(
        [
            "--prompts",
            str(prompts_path),
            "--exemplars",
            str(exemplars_path),
            "--split",
            "dev",
            "--attempts",
            "4",
            "--min-paragraphs",
            "2",
            "--max-paragraphs",
            "7",
            "--out",
            str(out_path),
        ]
    )
    assert exit_code == 0
    rows = common.read_jsonl(out_path)
    assert [row["id"] for row in rows] == ["p-1", "p-2"]
    assert rows[0]["status"] == "valid"
    assert rows[0]["selected_attempt"] == 2
    assert rows[0]["attempts_used"] == 2
    assert "error" in rows[0]["attempts"][0]
    assert rows[1]["status"] == "valid"
    assert rows[1]["selected_attempt"] == 1
    assert rows[1]["attempts_used"] == 1
    assert calls["count"] == 3
    assert "extra" not in rows[0]["text"]

    # Add a third prompt and verify --resume skips p-1 and p-2
    common.write_jsonl(
        prompts_path,
        [
            {"id": "p-1", "split": "dev", "notes": "first test note."},
            {"id": "p-2", "split": "dev", "notes": "second test note."},
            {"id": "p-3", "split": "dev", "notes": "third test note."},
        ],
    )
    calls_before_resume = calls["count"]
    exit_resume = generate.main(
        [
            "--prompts",
            str(prompts_path),
            "--exemplars",
            str(exemplars_path),
            "--split",
            "dev",
            "--attempts",
            "4",
            "--min-paragraphs",
            "2",
            "--max-paragraphs",
            "7",
            "--resume",
            "--out",
            str(out_path),
        ]
    )
    assert exit_resume == 0
    resumed_rows = common.read_jsonl(out_path)
    assert [row["id"] for row in resumed_rows] == ["p-1", "p-2", "p-3"]
    assert calls["count"] == calls_before_resume + 1


def test_generate_zero_shot_dry_run_skips_exemplars(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    prompts_path = tmp_path / "prompts.jsonl"
    common.write_jsonl(
        prompts_path,
        [{"id": "zs-1", "split": "dev", "notes": "- shipped fix\n- kept it plain"}],
    )

    exit_code = generate.main(
        [
            "--zero-shot",
            "--prompts",
            str(prompts_path),
            "--split",
            "dev",
            "--dry-run",
        ]
    )
    assert exit_code == 0
    dry_run_stdout = capsys.readouterr().out
    payload = json.loads(dry_run_stdout)
    assert payload["mode"] == "dry-run"
    assert payload["zero_shot"] is True
    assert payload["exemplars"] == 0
    assert payload["sample_prompt_chars"] == len("Notes:\n- shipped fix\n- kept it plain\n\nPost:\n")
    # a dry run reports prompt sizes only, never the notes themselves
    assert "shipped fix" not in dry_run_stdout


def test_generate_rejects_bad_backend_options_before_touching_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prompts_path = tmp_path / "prompts.jsonl"
    out_path = tmp_path / "out.jsonl"
    common.write_jsonl(prompts_path, [{"id": "p-1", "split": "dev", "notes": "Repainted the door."}])
    out_path.write_text('{"id": "p-0", "status": "valid"}\n', encoding="utf-8")
    base = ["--zero-shot", "--prompts", str(prompts_path)]
    for bad in (["--attempts", "0", "--out", str(out_path)], ["--attempts", "-1", "--out", str(out_path)], ["--adapter-path", str(tmp_path), "--dry-run"]):
        with pytest.raises(SystemExit):
            generate.main([*base, *bad])
    assert out_path.read_text(encoding="utf-8") == '{"id": "p-0", "status": "valid"}\n'
    capsys.readouterr()

    assert generate.main([*base, "--mlx-model", common.VERIFIED_MLX_MODEL, "--adapter-path", str(tmp_path), "--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["backend"] == "mlx-local"
    assert payload["adapter_path"] == str(tmp_path)


def test_generate_mlx_rejects_length_capped_attempts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prompts_path = tmp_path / "prompts.jsonl"
    out_path = tmp_path / "out.jsonl"
    common.write_jsonl(prompts_path, [{"id": "p-1", "split": "dev", "notes": "Repainted the door."}])
    finishes = iter(["length", "stop"])

    def fake_generate(**_kwargs: object) -> dict[str, Any]:
        return {
            "text": "I found some paint for the door.",
            "elapsed_s": 0.0,
            "stop_hit": None,
            "finish_reason": next(finishes),
            "prompt_tokens": 5,
            "generation_tokens": 8,
            "generation_tps": 1.0,
            "peak_memory_gb": 0.0,
        }

    monkeypatch.setattr(generate, "load_mlx_engine", lambda *_args, **_kwargs: (None, None, None, None, None))
    monkeypatch.setattr(generate, "generate_mlx_local", fake_generate)
    args = ["--zero-shot", "--prompts", str(prompts_path), "--out", str(out_path), "--mlx-model", common.VERIFIED_MLX_MODEL]
    assert generate.main([*args, "--min-words", "1", "--paragraphs", "1", "--attempts", "2"]) == 0
    row = common.read_jsonl(out_path)[0]
    assert row["status"] == "valid"
    assert row["selected_attempt"] == 2
    assert row["attempts"][0]["validation"]["valid"] is False
    assert any("truncated" in error for error in row["attempts"][0]["validation"]["errors"])


def test_generate_http_rejects_length_capped_attempts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prompts_path = tmp_path / "prompts.jsonl"
    out_path = tmp_path / "out.jsonl"
    common.write_jsonl(
        prompts_path,
        [
            {"id": "p-1", "split": "dev", "notes": "Repainted the door."},
            {"id": "p-2", "split": "dev", "notes": "Oiled the hinges."},
        ],
    )
    draft = make_prose(word_count=210, paragraphs=3)
    completions = iter(
        [
            {"text": draft, "finish_reason": "length"},
            {"text": draft, "finish_reason": "stop"},
            # a server that ignores `stop` runs on to the cap, but the draft before the delimiter is whole
            {"text": f"{draft}\n---\nNotes: runoff", "finish_reason": "length"},
        ]
    )

    def fake_urlopen(*_args: object, **_kwargs: object) -> MagicMock:
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({"choices": [next(completions)]}).encode("utf-8")
        return response

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    args = ["--zero-shot", "--prompts", str(prompts_path), "--out", str(out_path), "--attempts", "2"]
    assert generate.main(args) == 0
    capped_then_complete, cut_at_stop = common.read_jsonl(out_path)

    assert capped_then_complete["status"] == "valid"
    assert capped_then_complete["selected_attempt"] == 2
    assert capped_then_complete["text"] == draft
    rejected, selected = capped_then_complete["attempts"]
    assert rejected["finish_reason"] == "length"
    assert rejected["validation"]["valid"] is False
    assert rejected["validation"]["errors"] == ["truncated at max_tokens=420 without a stop sequence or EOS"]
    assert selected["finish_reason"] == "stop"

    assert cut_at_stop["selected_attempt"] == 1
    assert cut_at_stop["text"] == draft
    assert cut_at_stop["attempts"][0]["finish_reason"] == "stop"
