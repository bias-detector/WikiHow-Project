"""Build Stanza context sidecars for train/dev/test splits."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .paths import LATEST_POINTER, ensure_run_dirs, read_jsonl, run_dir, write_jsonl


def _process_one(row: dict[str, Any]) -> dict[str, Any]:
    # Imported inside worker so each process loads its own Stanza pipeline.
    from code.analysis.pairwise_ranker.context_stanza import build_context

    ctx = build_context(row["base"], row["revised"])
    return {
        "pair_id": row["pair_id"],
        "article": row.get("article"),
        "depth": row.get("depth"),
        "depth_bucket": row.get("depth_bucket"),
        "step_idx": row.get("step_idx"),
        "base": row["base"],
        "revised": row["revised"],
        **ctx,
    }


def cache_split(
    pairs_path: Path,
    out_path: Path,
    *,
    limit: int | None = None,
    resume: bool = True,
    workers: int = 1,
) -> dict[str, Any]:
    rows = read_jsonl(pairs_path)
    if limit is not None and limit > 0:
        rows = rows[:limit]

    done: dict[str, dict[str, Any]] = {}
    if resume and out_path.is_file():
        for row in read_jsonl(out_path):
            pid = row.get("pair_id")
            if pid:
                done[pid] = row

    todo = [r for r in rows if r["pair_id"] not in done]
    print(
        f"  {pairs_path.name}: total={len(rows)} cached={len(done)} todo={len(todo)} "
        f"workers={workers}",
        flush=True,
    )

    results: list[dict[str, Any]] = list(done.values())
    if todo:
        if workers <= 1:
            for i, row in enumerate(todo, 1):
                results.append(_process_one(row))
                if i % 200 == 0 or i == len(todo):
                    print(f"  {pairs_path.name}: processed {i}/{len(todo)}", flush=True)
        else:
            # Chunk submissions to keep memory bounded
            chunk = 256
            finished = 0
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for start in range(0, len(todo), chunk):
                    batch = todo[start : start + chunk]
                    futs = [ex.submit(_process_one, row) for row in batch]
                    for fut in as_completed(futs):
                        results.append(fut.result())
                        finished += 1
                        if finished % 200 == 0 or finished == len(todo):
                            print(
                                f"  {pairs_path.name}: processed {finished}/{len(todo)}",
                                flush=True,
                            )

    # Preserve original order
    by_id = {r["pair_id"]: r for r in results}
    ordered = [by_id[r["pair_id"]] for r in rows if r["pair_id"] in by_id]
    write_jsonl(out_path, ordered)
    n_neighbors = sum(1 for r in ordered if r.get("has_neighbor_context"))
    return {
        "split": pairs_path.stem,
        "n_pairs": len(ordered),
        "n_new": len(todo),
        "n_with_neighbors": n_neighbors,
        "out": str(out_path),
    }


def build_context_cache(
    run_id: str,
    *,
    splits: tuple[str, ...] = ("train", "dev", "test"),
    limit: int | None = None,
    resume: bool = True,
    workers: int | None = None,
) -> Path:
    root = ensure_run_dirs(run_id)
    if workers is None:
        workers = max(1, min(4, (os.cpu_count() or 2) // 2))
    stats = []
    for name in splits:
        pairs_path = root / "splits" / f"{name}.jsonl"
        if not pairs_path.is_file():
            raise FileNotFoundError(pairs_path)
        out_path = root / "context" / f"{name}.jsonl"
        print(f"Stanza context: {name}", flush=True)
        stats.append(
            cache_split(
                pairs_path,
                out_path,
                limit=limit,
                resume=resume,
                workers=workers,
            )
        )
    (root / "context" / "cache_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    return root


def main() -> None:
    p = argparse.ArgumentParser(description="Cache Stanza context for ranker splits")
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--no-resume", action="store_true")
    args = p.parse_args()
    run_id = args.run_id
    if not run_id:
        if not LATEST_POINTER.is_file():
            raise SystemExit("Pass --run-id or create a dataset first")
        run_id = json.loads(LATEST_POINTER.read_text(encoding="utf-8"))["run_id"]
    build_context_cache(
        run_id,
        splits=tuple(args.splits),
        limit=args.limit,
        resume=not args.no_resume,
        workers=args.workers,
    )
    print(f"Context cache under {run_dir(run_id) / 'context'}")


if __name__ == "__main__":
    main()
