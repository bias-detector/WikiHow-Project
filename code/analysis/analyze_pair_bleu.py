"""
Score BLEU on cleaned base→revised pairs to find highly unrelated pairs.

Uses the same BLEU definition as bleu_utils.py (case-insensitive,
NLTK sentence_bleu, method1 smoothing).

Input:  data/vandal_free/*.json
Output: reports/pair_bleu/_summary.json
        reports/pair_bleu/lowest_bleu.json
        reports/pair_bleu/pair_bleu.csv  (optional via --csv)
"""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import os
import sys
from typing import Any

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from bleu_utils import SIMILARITY_THRESHOLD_LB, SIMILARITY_THRESHOLD_UB, bleu_similarity

BASE_DIR = os.path.dirname(_CODE_DIR)
INPUT_FOLDER = os.path.join(BASE_DIR, "data", "vandal_free")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "reports", "pair_bleu")

HISTOGRAM_EDGES = [i / 10.0 for i in range(11)]  # 0.0, 0.1, ..., 1.0
LOW_TAIL_CUTOFFS = [0.1, 0.2, 0.3]
DEFAULT_LOWEST_N = 200
PREVIEW_CHARS = 160


def create_output_folder(folder_path: str) -> None:
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)


def percentile(sorted_vals: list[float], p: float) -> float:
    """Linear-interpolated percentile; p in [0, 100]."""
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (p / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return sorted_vals[lo]
    weight = rank - lo
    return sorted_vals[lo] * (1.0 - weight) + sorted_vals[hi] * weight


def histogram_counts(scores: list[float], edges: list[float]) -> list[dict[str, Any]]:
    """Bin scores into [edges[i], edges[i+1]); last bin is closed on the right."""
    counts = [0] * (len(edges) - 1)
    for score in scores:
        if score >= edges[-1]:
            counts[-1] += 1
            continue
        placed = False
        for i in range(len(edges) - 1):
            if edges[i] <= score < edges[i + 1]:
                counts[i] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    bins = []
    n = len(scores)
    for i, count in enumerate(counts):
        lo = edges[i]
        hi = edges[i + 1]
        label = f"[{lo:.1f}, {hi:.1f})" if i < len(counts) - 1 else f"[{lo:.1f}, {hi:.1f}]"
        bins.append(
            {
                "bin": label,
                "lo": lo,
                "hi": hi,
                "count": count,
                "pct": round(100.0 * count / n, 2) if n else 0.0,
            }
        )
    return bins


def preview(text: str, limit: int = PREVIEW_CHARS) -> str:
    s = " ".join(str(text).split())
    if len(s) <= limit:
        return s
    return s[: limit - 1] + "…"


def pair_record(
    article_title: str,
    pair: dict[str, Any],
    score: float,
    *,
    full_text: bool = False,
) -> dict[str, Any]:
    base = pair.get("base", "")
    revised = pair.get("revised", "")
    rec: dict[str, Any] = {
        "article_title": article_title,
        "bleu": round(score, 6),
        "diff_id": pair.get("diff_id"),
        "old_id": pair.get("old_id"),
    }
    if full_text:
        rec["base"] = base
        rec["revised"] = revised
    else:
        rec["base_preview"] = preview(base)
        rec["revised_preview"] = preview(revised)
    return rec


def iter_article_files(input_folder: str, article: str | None) -> list[str]:
    if article:
        name = article if article.endswith(".json") else article + ".json"
        path = os.path.join(input_folder, name)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Article file not found: {path}")
        return [name]
    files = [n for n in os.listdir(input_folder) if n.endswith(".json")]
    files.sort()
    return files


def analyze(
    input_folder: str,
    output_folder: str,
    *,
    article: str | None = None,
    limit_articles: int | None = None,
    lowest_n: int = DEFAULT_LOWEST_N,
    write_csv: bool = False,
) -> dict[str, Any]:
    create_output_folder(output_folder)
    files = iter_article_files(input_folder, article)
    if limit_articles is not None:
        files = files[:limit_articles]

    scores: list[float] = []
    # max-heap of (-bleu, tie_break, record) so we keep the lowest BLEU pairs
    lowest_heap: list[tuple[float, int, dict[str, Any]]] = []
    tie = 0
    articles_ok = 0
    articles_skipped = 0
    pairs_seen = 0

    csv_path = os.path.join(output_folder, "pair_bleu.csv")
    csv_file = None
    csv_writer = None
    if write_csv:
        csv_file = open(csv_path, "w", encoding="utf-8", newline="")
        csv_writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "article_title",
                "bleu",
                "diff_id",
                "old_id",
                "base_preview",
                "revised_preview",
            ],
        )
        csv_writer.writeheader()

    try:
        for index, file_name in enumerate(files, start=1):
            path = os.path.join(input_folder, file_name)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (json.JSONDecodeError, OSError):
                articles_skipped += 1
                continue

            title = data.get("article_title") or file_name.replace(".json", "")
            pairs = data.get("pairs") or []
            articles_ok += 1

            for pair in pairs:
                base = pair.get("base", "")
                revised = pair.get("revised", "")
                if not str(base).strip() or not str(revised).strip():
                    continue
                score = bleu_similarity(base, revised)
                scores.append(score)
                pairs_seen += 1
                tie += 1

                rec_full = pair_record(title, pair, score, full_text=True)
                if len(lowest_heap) < lowest_n:
                    heapq.heappush(lowest_heap, (-score, tie, rec_full))
                else:
                    # heap root is the highest among the kept (most negative negated)
                    if score < -lowest_heap[0][0]:
                        heapq.heapreplace(lowest_heap, (-score, tie, rec_full))

                if csv_writer is not None:
                    csv_writer.writerow(pair_record(title, pair, score, full_text=False))

            if index % 500 == 0 or index == len(files):
                print(
                    f"Processed {index}/{len(files)} articles "
                    f"({pairs_seen} pairs, {articles_skipped} skipped)"
                )
    finally:
        if csv_file is not None:
            csv_file.close()

    scores_sorted = sorted(scores)
    n = len(scores_sorted)
    mean = sum(scores_sorted) / n if n else float("nan")

    retention_bands: dict[str, Any] = {}
    for cutoff in LOW_TAIL_CUTOFFS:
        count = sum(1 for s in scores_sorted if s <= cutoff)
        retention_bands[f"bleu_le_{cutoff}"] = {
            "count": count,
            "pct": round(100.0 * count / n, 2) if n else 0.0,
        }
    band_keep = sum(
        1
        for s in scores_sorted
        if SIMILARITY_THRESHOLD_LB < s <= SIMILARITY_THRESHOLD_UB
    )
    retention_bands[
        f"current_filter_{SIMILARITY_THRESHOLD_LB}_lt_bleu_le_{SIMILARITY_THRESHOLD_UB}"
    ] = {
        "count": band_keep,
        "pct": round(100.0 * band_keep / n, 2) if n else 0.0,
    }
    below_lb = sum(1 for s in scores_sorted if s <= SIMILARITY_THRESHOLD_LB)
    retention_bands[f"bleu_le_{SIMILARITY_THRESHOLD_LB}"] = {
        "count": below_lb,
        "pct": round(100.0 * below_lb / n, 2) if n else 0.0,
    }

    lowest_pairs = [
        item[2] for item in sorted(lowest_heap, key=lambda x: (x[2]["bleu"], x[1]))
    ]

    summary: dict[str, Any] = {
        "input_folder": input_folder,
        "articles_processed": articles_ok,
        "articles_skipped": articles_skipped,
        "pair_count": n,
        "bleu": {
            "mean": round(mean, 6) if n else None,
            "median": round(percentile(scores_sorted, 50), 6) if n else None,
            "p10": round(percentile(scores_sorted, 10), 6) if n else None,
            "p25": round(percentile(scores_sorted, 25), 6) if n else None,
            "p75": round(percentile(scores_sorted, 75), 6) if n else None,
            "p90": round(percentile(scores_sorted, 90), 6) if n else None,
            "min": round(scores_sorted[0], 6) if n else None,
            "max": round(scores_sorted[-1], 6) if n else None,
        },
        "histogram": histogram_counts(scores_sorted, HISTOGRAM_EDGES),
        "retention_bands": retention_bands,
        "lowest_n": len(lowest_pairs),
        "csv_written": write_csv,
    }

    summary_path = os.path.join(output_folder, "_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")

    lowest_path = os.path.join(output_folder, "lowest_bleu.json")
    with open(lowest_path, "w", encoding="utf-8") as f:
        json.dump(
            {"count": len(lowest_pairs), "pairs": lowest_pairs},
            f,
            indent=2,
            ensure_ascii=False,
        )
        f.write("\n")

    print(f"Wrote {summary_path}")
    print(f"Wrote {lowest_path} ({len(lowest_pairs)} pairs)")
    if write_csv:
        print(f"Wrote {csv_path}")
    if n:
        print("--- bleu ---")
        print(f"pairs:  {n}")
        print(f"mean:   {summary['bleu']['mean']}")
        print(f"median: {summary['bleu']['median']}")
        print(f"p10:    {summary['bleu']['p10']}")
        print(f"p25:    {summary['bleu']['p25']}")
        for key, band in retention_bands.items():
            print(f"{key}: {band['count']} ({band['pct']}%)")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="BLEU distribution on cleaned base/revised pairs (find unrelated pairs)."
    )
    parser.add_argument(
        "--input",
        default=INPUT_FOLDER,
        help=f"Folder of cleaned article JSON (default: {INPUT_FOLDER})",
    )
    parser.add_argument(
        "--output",
        default=OUTPUT_FOLDER,
        help=f"Output folder (default: {OUTPUT_FOLDER})",
    )
    parser.add_argument(
        "--article",
        default=None,
        help="Single article title or filename (e.g. 70th-Birthday-Wishes)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N article files (after sort)",
    )
    parser.add_argument(
        "--lowest-n",
        type=int,
        default=DEFAULT_LOWEST_N,
        help=f"How many lowest-BLEU pairs to keep (default: {DEFAULT_LOWEST_N})",
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Also write pair_bleu.csv with previews for every pair",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.input):
        print(f"Input folder not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    analyze(
        args.input,
        args.output,
        article=args.article,
        limit_articles=args.limit,
        lowest_n=args.lowest_n,
        write_csv=args.csv,
    )


if __name__ == "__main__":
    main()
