"""
Drop no-operation pairs where base and revised are the same text.

Reads:  data/filtered_article/*.json
Writes:
  survived  -> data/no_operation/<article>.json
  discarded -> data/discarded/no_operation/<article>.json  (only if any dropped)
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUT_FOLDER = os.path.join(BASE_DIR, "data", "filtered_article")
SURVIVED_FOLDER = os.path.join(BASE_DIR, "data", "no_operation")
DISCARDED_FOLDER = os.path.join(BASE_DIR, "data", "discarded", "no_operation")

_WHITESPACE_RE = re.compile(r"\s+")
# Space before close punct/brackets/quotes: "technical ." / "(1999 )" / 'elevation '
_SPACE_BEFORE_CLOSE_RE = re.compile(r"\s+([.,;:!?)\]}”\"'’])")
# Space after open brackets/quotes: "( PIN" / "“ (You Gotta)"
_SPACE_AFTER_OPEN_RE = re.compile(r"([(\[{“\"'‘])\s+")
# Normalize "word.Word" / "word.  Word" -> "word. Word"
_SPACE_AFTER_PUNCT_RE = re.compile(r"([.,;:!?])\s*")


def _norm_key(text: Any) -> str:
    """
    Normalize for no-op comparison so spacing/case-only edits match.

    Catches cases like:
      "technical ." vs "technical."
      "tricky ," vs "tricky,"
      "(1999 )" vs "(1999)"
      "“ (You Gotta)" vs "(You Gotta)" / "“(You Gotta)"
      runs of spaces / newlines
    Does not strip space before '(' after a word ("see (note)" stays).
    """
    t = str(text or "").strip().casefold()
    if not t:
        return ""
    t = _WHITESPACE_RE.sub(" ", t)
    t = _SPACE_BEFORE_CLOSE_RE.sub(r"\1", t)
    t = _SPACE_AFTER_OPEN_RE.sub(r"\1", t)
    t = _SPACE_AFTER_PUNCT_RE.sub(r"\1 ", t)
    t = _WHITESPACE_RE.sub(" ", t).strip()
    return t


def split_no_operation_pairs(
    pairs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep pairs that change text; discard base == revised (and empty both)."""
    kept: list[dict[str, Any]] = []
    discarded: list[dict[str, Any]] = []

    for pair in pairs:
        base = _norm_key(pair.get("base"))
        revised = _norm_key(pair.get("revised"))
        if not base and not revised:
            discarded.append(pair)
            continue
        if base == revised:
            discarded.append(pair)
            continue
        kept.append(pair)

    return kept, discarded


def article_envelope(
    article: dict[str, Any], pairs: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "article_title": article.get("article_title"),
        "start_year": article.get("start_year"),
        "end_year": article.get("end_year"),
        "pairs": pairs,
    }


def create_output_folder(folder_path: str) -> None:
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)


def make_filename(article_title: str) -> str:
    unsafe = ["<", ">", ":", '"', "/", "\\", "|", "?", "*"]
    name = article_title.strip()
    for char in unsafe:
        name = name.replace(char, "_")
    return name + ".json"


def save_article(article: dict[str, Any], output_folder: str) -> bool:
    title = article.get("article_title")
    if not title:
        return False
    file_path = os.path.join(output_folder, make_filename(title))
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(article, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return True


def resolve_article_files(input_folder: str, article: str | None) -> list[str]:
    """List JSON files to process; optional article title or filename."""
    if not article:
        files = [name for name in os.listdir(input_folder) if name.endswith(".json")]
        files.sort()
        return files

    name = os.path.basename(article.strip())
    if not name.endswith(".json"):
        name = make_filename(name)
    if os.path.isfile(os.path.join(input_folder, name)):
        return [name]
    return []


def process_folder(
    input_folder: str,
    survived_folder: str,
    discarded_folder: str,
    article: str | None = None,
) -> None:
    files = resolve_article_files(input_folder, article)
    if article and not files:
        print(f"Article not found in {input_folder}: {article}")
        return

    written = 0
    skipped = 0
    pairs_in = 0
    pairs_kept = 0
    pairs_discarded = 0

    for file_name in files:
        input_path = os.path.join(input_folder, file_name)
        try:
            with open(input_path, "r", encoding="utf-8") as f:
                article = json.load(f)
        except (json.JSONDecodeError, OSError):
            print(f"Skipping {file_name}: could not read JSON")
            skipped += 1
            continue

        raw_pairs = list(article.get("pairs") or [])
        kept, discarded = split_no_operation_pairs(raw_pairs)
        pairs_in += len(raw_pairs)
        pairs_kept += len(kept)
        pairs_discarded += len(discarded)

        if not kept:
            skipped += 1
            if discarded and save_article(
                article_envelope(article, discarded), discarded_folder
            ):
                pass
            continue

        if not save_article(article_envelope(article, kept), survived_folder):
            skipped += 1
            continue

        written += 1
        if discarded:
            save_article(article_envelope(article, discarded), discarded_folder)

        if written % 100 == 0:
            print(f"Wrote {written} articles...")

    print(f"Done. Survived articles: {written} -> {survived_folder}")
    print(f"Skipped (no survived pairs / bad JSON): {skipped}")
    print(
        f"Pairs: {pairs_in} -> kept {pairs_kept}, "
        f"discarded {pairs_discarded} -> {discarded_folder}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Drop no-operation (base == revised) pairs."
    )
    parser.add_argument(
        "--article",
        type=str,
        default=None,
        help='Process one article only, e.g. "Hack" or "Hack.json"',
    )
    args = parser.parse_args()

    if not os.path.isdir(INPUT_FOLDER):
        print(f"Input folder not found: {INPUT_FOLDER}")
        return

    create_output_folder(SURVIVED_FOLDER)
    create_output_folder(DISCARDED_FOLDER)
    process_folder(
        INPUT_FOLDER, SURVIVED_FOLDER, DISCARDED_FOLDER, article=args.article
    )


if __name__ == "__main__":
    main()
