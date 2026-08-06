"""
Filter revision groups by adjacent-pair BLEU similarity.

Keeps edges where:
    SIMILARITY_THRESHOLD_LB < BLEU <= SIMILARITY_THRESHOLD_UB

Matches MTP1 / wikihow-edit sentence BLEU (case-insensitive, method1 smoothing).
Broken edges split chains; groups with fewer than 2 versions are dropped.

Input:  data/revision_groups/*.json
Output: data/revision_groups_similar/*.json
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from typing import Any, cast


def _import_nltk_bleu():
    # Same cwd workaround as filter_article.py for project-local .venv / NLTK.
    previous = os.getcwd()
    os.chdir(tempfile.gettempdir())
    try:
        from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    finally:
        os.chdir(previous)
    return sentence_bleu, SmoothingFunction


sentence_bleu, SmoothingFunction = _import_nltk_bleu()
_SMOOTH = SmoothingFunction().method1

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_FOLDER = os.path.join(BASE_DIR, "data", "revision_groups")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "data", "revision_groups_similar")

SIMILARITY_THRESHOLD_LB = 0.3
SIMILARITY_THRESHOLD_UB = 0.9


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


def bleu_similarity(base: str, revised: str) -> float:
    """Sentence-level BLEU between base and revised (case-insensitive)."""
    reference = str(base).lower().split()
    hypothesis = str(revised).lower().split()
    if not reference or not hypothesis:
        return 0.0
    return cast(
        float,
        sentence_bleu([reference], hypothesis, smoothing_function=_SMOOTH),
    )


def keep_edge(base: str, revised: str) -> bool:
    score = bleu_similarity(base, revised)
    return SIMILARITY_THRESHOLD_LB < score <= SIMILARITY_THRESHOLD_UB


def filter_group(group: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Split a group into contiguous sub-groups whose adjacent BLEU scores pass.

    Returns zero or more groups with versions / diff_ids / old_ids aligned.
    """
    versions = group.get("versions") or []
    diff_ids = group.get("diff_ids") or []
    old_ids = group.get("old_ids") or []

    n = len(versions)
    if n < 2:
        return []

    # Pad metadata lists so indexing stays safe on imperfect inputs.
    if len(diff_ids) < n:
        diff_ids = list(diff_ids) + [None] * (n - len(diff_ids))
    if len(old_ids) < n:
        old_ids = list(old_ids) + [None] * (n - len(old_ids))

    out: list[dict[str, Any]] = []
    run_versions = [versions[0]]
    run_diff_ids = [diff_ids[0]]
    run_old_ids = [old_ids[0]]

    def flush_run() -> None:
        nonlocal run_versions, run_diff_ids, run_old_ids
        if len(run_versions) >= 2:
            out.append(
                {
                    "versions": run_versions,
                    "diff_ids": run_diff_ids,
                    "old_ids": run_old_ids,
                }
            )
        run_versions = []
        run_diff_ids = []
        run_old_ids = []

    for i in range(n - 1):
        left = versions[i]
        right = versions[i + 1]
        if keep_edge(left, right):
            if not run_versions:
                # Starting a new run mid-chain after a failed edge.
                run_versions = [left]
                run_diff_ids = [None]
                run_old_ids = [old_ids[i]]
            run_versions.append(right)
            run_diff_ids.append(diff_ids[i + 1])
            run_old_ids.append(old_ids[i + 1])
        else:
            flush_run()
            # Prepare next potential run starting at right (filled if next edge keeps).
            run_versions = [right]
            run_diff_ids = [None]
            run_old_ids = [old_ids[i + 1]]

    flush_run()
    return out


def filter_article(article: dict[str, Any]) -> dict[str, Any]:
    groups_out: list[dict[str, Any]] = []
    for group in article.get("groups") or []:
        groups_out.extend(filter_group(group))
    return {
        "article_title": article.get("article_title"),
        "start_year": article.get("start_year"),
        "end_year": article.get("end_year"),
        "groups": groups_out,
    }


def process_folder(input_folder: str, output_folder: str) -> None:
    files = [name for name in os.listdir(input_folder) if name.endswith(".json")]
    files.sort()

    articles_in = 0
    articles_out = 0
    groups_in = 0
    groups_out = 0
    pairs_in = 0
    pairs_out = 0
    skipped = 0

    for index, file_name in enumerate(files, start=1):
        input_path = os.path.join(input_folder, file_name)
        try:
            with open(input_path, "r", encoding="utf-8") as f:
                article = json.load(f)
        except (json.JSONDecodeError, OSError):
            print(f"Skipping {file_name}: could not read JSON")
            skipped += 1
            continue

        articles_in += 1
        groups = article.get("groups") or []
        groups_in += len(groups)
        for group in groups:
            versions = group.get("versions") or []
            pairs_in += max(0, len(versions) - 1)

        filtered = filter_article(article)
        out_groups = filtered["groups"]
        out_pairs = sum(max(0, len(g.get("versions") or []) - 1) for g in out_groups)

        if not out_groups:
            skipped += 1
            continue

        if save_article(filtered, output_folder):
            articles_out += 1
            groups_out += len(out_groups)
            pairs_out += out_pairs
            if articles_out % 200 == 0:
                print(
                    f"Wrote {articles_out} articles... "
                    f"({index}/{len(files)} processed)"
                )
        else:
            skipped += 1

    print(f"Done. Wrote {articles_out} files to {output_folder}")
    print(f"Skipped {skipped} files (read errors or no groups left).")
    print("--- retention ---")
    print(f"articles: {articles_in} -> {articles_out}")
    print(f"groups:   {groups_in} -> {groups_out}")
    print(f"pairs:    {pairs_in} -> {pairs_out}")
    if pairs_in:
        print(f"pair retention: {100.0 * pairs_out / pairs_in:.1f}%")
    if groups_in:
        print(f"group retention: {100.0 * groups_out / groups_in:.1f}%")


def main() -> None:
    input_folder = INPUT_FOLDER
    output_folder = OUTPUT_FOLDER

    if len(sys.argv) >= 2:
        input_folder = sys.argv[1]
    if len(sys.argv) >= 3:
        output_folder = sys.argv[2]

    if not os.path.isdir(input_folder):
        print(f"Input folder not found: {input_folder}")
        print("Run construct_revision_groups.py first, or pass another input folder.")
        return

    create_output_folder(output_folder)
    print(
        f"Filtering with {SIMILARITY_THRESHOLD_LB} < BLEU <= {SIMILARITY_THRESHOLD_UB}"
    )
    print(f"Input:  {input_folder}")
    print(f"Output: {output_folder}")
    process_folder(input_folder, output_folder)


if __name__ == "__main__":
    main()
