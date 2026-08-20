"""End-to-end: dataset → Stanza context → train both modes → eval report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PKG_PARENT = Path(__file__).resolve().parents[2]
if str(_PKG_PARENT.parent) not in sys.path:
    sys.path.insert(0, str(_PKG_PARENT.parent))

from code.analysis.pairwise_ranker.build_dataset import build_dataset  # noqa: E402
from code.analysis.pairwise_ranker.context_cache import build_context_cache  # noqa: E402
from code.analysis.pairwise_ranker.eval import eval_mode, write_report  # noqa: E402
from code.analysis.pairwise_ranker.paths import (  # noqa: E402
    DEFAULT_INPUT,
    make_run_id,
    run_dir,
    set_latest,
)
from code.analysis.pairwise_ranker.train import train_mode  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Run pairwise ranker pipeline")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-pairs", type=int, default=80_000)
    p.add_argument(
        "--context-limit",
        type=int,
        default=None,
        help="Limit pairs for ALL Stanza splits (smoke). Prefer --context-train-limit for demos.",
    )
    p.add_argument(
        "--context-train-limit",
        type=int,
        default=None,
        help="Limit Stanza cache for train only; always cache full dev/test",
    )
    p.add_argument("--context-workers", type=int, default=None)
    p.add_argument("--skip-dataset", action="store_true")
    p.add_argument("--skip-context", action="store_true")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--modes", nargs="+", default=["no_context", "with_context"])
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--smoke", action="store_true", help="Tiny run for wiring check")
    args = p.parse_args()

    if args.smoke:
        args.max_train_pairs = min(args.max_train_pairs, 2000)
        args.context_limit = args.context_limit or 500
        args.epochs = min(args.epochs, 2)
        args.batch_size = min(args.batch_size, 32)

    run_id = args.run_id or make_run_id(args.seed)
    train_kwargs = dict(
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_len=args.max_len,
        patience=args.patience,
    )

    if not args.skip_dataset:
        print("=== build dataset ===", flush=True)
        build_dataset(
            args.input,
            run_id=run_id,
            seed=args.seed,
            max_train_pairs=args.max_train_pairs if args.max_train_pairs > 0 else None,
        )

    # Train no_context first (no Stanza needed), then build context, then with_context.
    if not args.skip_train and "no_context" in args.modes:
        print("=== train no_context ===", flush=True)
        train_mode(run_id, "no_context", **train_kwargs)

    need_context = "with_context" in args.modes and not args.skip_context
    if need_context:
        print("=== stanza context cache ===", flush=True)
        if args.context_limit is not None:
            build_context_cache(
                run_id,
                splits=("train", "dev", "test"),
                limit=args.context_limit,
                resume=True,
                workers=args.context_workers,
            )
        else:
            # Full dev/test for fair eval; optional train cap for wall-clock.
            build_context_cache(
                run_id,
                splits=("dev", "test"),
                limit=None,
                resume=True,
                workers=args.context_workers,
            )
            build_context_cache(
                run_id,
                splits=("train",),
                limit=args.context_train_limit,
                resume=True,
                workers=args.context_workers,
            )

    if not args.skip_train and "with_context" in args.modes:
        print("=== train with_context ===", flush=True)
        train_mode(run_id, "with_context", **train_kwargs)

    print("=== eval ===", flush=True)
    root = run_dir(run_id)
    results = []
    for mode in args.modes:
        ckpt = root / "checkpoints" / f"{mode}.pt"
        if not ckpt.is_file():
            continue
        results.append(eval_mode(root, mode, split="test"))
    report = write_report(root, results)
    set_latest(run_id)
    print(json.dumps({"run_id": run_id, "report": str(report)}, indent=2))
    print(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
