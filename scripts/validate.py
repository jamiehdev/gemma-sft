from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

try:
    from scripts.common import count_words, find_non_ascii, read_jsonl
except ImportError:
    from common import count_words, find_non_ascii, read_jsonl

HEADING_LINE_RE = re.compile(r"^\s*(?:#{1,6}\s+\S|\*\*[^*\n]+\*\*:?\s*$)")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def split_paragraphs(text: str) -> list[str]:
    return [block.strip() for block in re.split(r"\n\s*\n", text.strip()) if block.strip()]


def validate_text(
    text: str,
    min_words: int = 180,
    max_words: int = 275,
    warn_words: int = 265,
    paragraphs: int = 3,
    min_paragraphs: int | None = None,
    max_paragraphs: int | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    stripped = text.strip()
    word_count = count_words(stripped)
    para_list = split_paragraphs(stripped)

    if min_paragraphs is not None or max_paragraphs is not None:
        if min_paragraphs is not None and len(para_list) < min_paragraphs:
            errors.append(f"paragraph count {len(para_list)} below minimum {min_paragraphs}")
        if max_paragraphs is not None and len(para_list) > max_paragraphs:
            errors.append(f"paragraph count {len(para_list)} exceeds maximum {max_paragraphs}")
    elif len(para_list) != paragraphs:
        errors.append(f"expected exactly {paragraphs} paragraphs, found {len(para_list)}")

    for line_no, line in enumerate(stripped.splitlines(), start=1):
        if HEADING_LINE_RE.match(line):
            errors.append(f"L{line_no}: heading/title line rejected")

    if word_count < min_words:
        errors.append(f"word count {word_count} below minimum {min_words}")
    if word_count > max_words:
        errors.append(f"word count {word_count} exceeds ceiling {max_words}")
    elif word_count > warn_words:
        warnings.append(f"word count {word_count} exceeds warn threshold {warn_words}")

    urls = URL_RE.findall(stripped)
    if urls:
        errors.append(f"invented or disallowed URL count: {len(urls)}")

    emails = EMAIL_RE.findall(stripped)
    if emails:
        errors.append(f"invented or disallowed email count: {len(emails)}")

    non_ascii = find_non_ascii(stripped)
    if non_ascii:
        sample = ", ".join(code for _, code in non_ascii[:5])
        errors.append(f"non-ASCII characters found ({len(non_ascii)}): {sample}")

    return {
        "valid": len(errors) == 0,
        "words": word_count,
        "paragraphs": len(para_list),
        "errors": errors,
        "warnings": warnings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate generated posts deterministically.")
    parser.add_argument("path", nargs="?", type=Path, help="Single plain-text draft file to validate.")
    parser.add_argument("--jsonl", type=Path, default=None, help="JSONL file to validate (text or post field).")
    parser.add_argument("--min-words", type=int, default=180)
    parser.add_argument("--max-words", type=int, default=275)
    parser.add_argument("--warn-words", type=int, default=265)
    parser.add_argument("--paragraphs", type=int, default=3)
    parser.add_argument("--min-paragraphs", type=int, default=None)
    parser.add_argument("--max-paragraphs", type=int, default=None)
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    if args.path is None and args.jsonl is None:
        parser.error("Provide a file path or --jsonl.")

    results: list[dict[str, Any]] = []
    if args.path is not None:
        res = validate_text(
            args.path.read_text(encoding="utf-8"),
            min_words=args.min_words,
            max_words=args.max_words,
            warn_words=args.warn_words,
            paragraphs=args.paragraphs,
            min_paragraphs=args.min_paragraphs,
            max_paragraphs=args.max_paragraphs,
        )
        res["id"] = str(args.path)
        results.append(res)

    if args.jsonl is not None:
        for idx, record in enumerate(read_jsonl(args.jsonl), start=1):
            text = str(record.get("text") if "text" in record else record.get("post", ""))
            res = validate_text(
                text,
                min_words=args.min_words,
                max_words=args.max_words,
                warn_words=args.warn_words,
                paragraphs=args.paragraphs,
                min_paragraphs=args.min_paragraphs,
                max_paragraphs=args.max_paragraphs,
            )
            res["id"] = str(record.get("id", f"row-{idx}"))
            results.append(res)

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for res in results:
            label = "PASS" if res["valid"] else "FAIL"
            print(f"{label} {res['id']} ({res['words']} words, {res['paragraphs']} paragraphs)")
            for err in res["errors"]:
                print(f"  ERROR: {err}")
            for warn in res["warnings"]:
                print(f"  WARN: {warn}")

    return 0 if all(res["valid"] for res in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
