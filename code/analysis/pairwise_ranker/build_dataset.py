"""Build article-level train/dev/test pairs from data/revision_groups."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .paths import (
    DEFAULT_INPUT,
    ensure_run_dirs,
    make_run_id,
    set_latest,
    write_jsonl,
)


def pair_id(article: str, group_idx: int, step_idx: int) -> str:
    return f"{article}|g{group_idx}|s{step_idx}"


def depth_bucket(depth: int) -> str:
    if depth >= 5:
        return "5+"
    return str(max(depth, 1))


def iter_article_pairs(path: Path) -> tuple[str, list[dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    article = data.get("article_title") or path.stem
    pairs: list[dict[str, Any]] = []
    for group_idx, group in enumerate(data.get("groups") or []):
        versions = group.get("versions") or []
        if len(versions) < 2:
            continue
        depth = len(versions) - 1
        diff_ids = group.get("diff_ids") or []
        old_ids = group.get("old_ids") or []
        for step_idx in range(len(versions) - 1):
            base = str(versions[step_idx] or "").strip()
            revised = str(versions[step_idx + 1] or "").strip()
            if not base or not revised or base == revised:
                continue
            pairs.append(
                {
                    "pair_id": pair_id(article, group_idx, step_idx),
                    "article": article,
                    "group_idx": group_idx,
                    "step_idx": step_idx,
                    "depth": depth,
                    "depth_bucket": depth_bucket(depth),
                    "chain_length": len(versions),
                    "diff_id": diff_ids[step_idx + 1] if step_idx + 1 < len(diff_ids) else None,
                    "old_id": old_ids[step_idx + 1] if step_idx + 1 < len(old_ids) else None,
                    "base": base,
                    "revised": revised,
                }
            )
    return article, pairs


def split_articles(
    articles: list[str], seed: int, ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)
) -> dict[str, list[str]]:
    rng = random.Random(seed)
    arts = list(articles)
    rng.shuffle(arts)
    n = len(arts)
    n_train = int(n * ratios[0])
    n_dev = int(n * ratios[1])
    train = arts[:n_train]
    dev = arts[n_train : n_train + n_dev]
    test = arts[n_train + n_dev :]
    if not test and arts:
        # keep at least one article in test when corpus tiny
        test = [train.pop()] if train else [dev.pop()] if dev else []
    return {"train": train, "dev": dev, "test": test}


def subsample_stratified(
    rows: list[dict[str, Any]], max_n: int | None, seed: int
) -> list[dict[str, Any]]:
    if max_n is None or max_n <= 0 or len(rows) <= max_n:
        return rows
    rng = random.Random(seed)
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_bucket[r["depth_bucket"]].append(r)
    # proportional allocation
    total = len(rows)
    selected: list[dict[str, Any]] = []
    buckets = sorted(by_bucket.keys())
    remaining = max_n
    for i, b in enumerate(buckets):
        pool = by_bucket[b]
        if i == len(buckets) - 1:
            take = min(len(pool), remaining)
        else:
            take = min(len(pool), max(1, round(max_n * len(pool) / total)))
            take = min(take, remaining)
        rng.shuffle(pool)
        selected.extend(pool[:take])
        remaining -= take
        if remaining <= 0:
            break
    rng.shuffle(selected)
    return selected[:max_n]


def build_dataset(
    input_dir: Path,
    run_id: str,
    seed: int = 42,
    max_train_pairs: int | None = 80_000,
) -> Path:
    root = ensure_run_dirs(run_id)
    files = sorted(input_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No revision group JSON files in {input_dir}")

    article_to_pairs: dict[str, list[dict[str, Any]]] = {}
    for path in files:
        try:
            article, pairs = iter_article_pairs(path)
        except (OSError, json.JSONDecodeError):
            continue
        if pairs:
            article_to_pairs[article] = pairs

    articles = sorted(article_to_pairs.keys())
    split = split_articles(articles, seed=seed)
    split_path = root / "splits" / "article_split.json"
    split_path.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")

    counts: dict[str, int] = {}
    for name in ("train", "dev", "test"):
        rows: list[dict[str, Any]] = []
        for art in split[name]:
            rows.extend(article_to_pairs[art])
        if name == "train":
            rows = subsample_stratified(rows, max_train_pairs, seed=seed)
        write_jsonl(root / "splits" / f"{name}.jsonl", rows)
        counts[name] = len(rows)

    meta = {
        "run_id": run_id,
        "seed": seed,
        "input_dir": str(input_dir),
        "n_articles": len(articles),
        "n_articles_train": len(split["train"]),
        "n_articles_dev": len(split["dev"]),
        "n_articles_test": len(split["test"]),
        "n_pairs": counts,
        "max_train_pairs": max_train_pairs,
    }
    (root / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    set_latest(run_id)
    return root


def main() -> None:
    p = argparse.ArgumentParser(description="Build pairwise ranker dataset from revision_groups")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-pairs", type=int, default=80_000)
    args = p.parse_args()
    run_id = args.run_id or make_run_id(args.seed)
    root = build_dataset(
        args.input,
        run_id=run_id,
        seed=args.seed,
        max_train_pairs=args.max_train_pairs if args.max_train_pairs > 0 else None,
    )
    print(f"Wrote splits under {root / 'splits'}")


if __name__ == "__main__":
    main()
