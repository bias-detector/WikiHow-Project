"""Evaluate trained pairwise rankers and write slide-ready report."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .data import PairDataset, Vocab, collate_batch, load_rows_for_mode
from .model import PairwiseRanker
from .paths import LATEST_POINTER, ensure_run_dirs, run_dir
from .train import evaluate, pick_device


def load_model(ckpt_path: Path, device: torch.device) -> tuple[PairwiseRanker, Vocab, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    vocab = Vocab.load(Path(ckpt["vocab_path"]))
    model = PairwiseRanker(vocab_size=len(vocab)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, vocab, ckpt


def eval_mode(root: Path, mode: str, split: str = "test") -> dict[str, Any]:
    device = pick_device()
    ckpt_path = root / "checkpoints" / f"{mode}.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)
    model, vocab, ckpt = load_model(ckpt_path, device)
    rows = load_rows_for_mode(root, split, mode)
    ds = PairDataset(rows, vocab, mode=mode, max_len=int(ckpt.get("max_len", 64)))
    loader = DataLoader(
        ds,
        batch_size=64,
        shuffle=False,
        collate_fn=partial(collate_batch, pad_id=vocab.pad_id),
    )
    metrics = evaluate(model, loader, device, margin=float(ckpt.get("margin", 1.0)))
    return {
        "mode": mode,
        "split": split,
        "checkpoint_dev_accuracy": ckpt.get("dev_accuracy"),
        **metrics,
    }


@torch.no_grad()
def predict_mode(
    root: Path,
    mode: str,
    split: str = "test",
    *,
    batch_size: int = 64,
) -> Path:
    """Score each pair; write predictions JSONL under summaries/."""
    device = pick_device()
    ckpt_path = root / "checkpoints" / f"{mode}.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)
    model, vocab, ckpt = load_model(ckpt_path, device)
    rows = load_rows_for_mode(root, split, mode)
    max_len = int(ckpt.get("max_len", 64))
    margin = float(ckpt.get("margin", 1.0))
    ds = PairDataset(rows, vocab, mode=mode, max_len=max_len)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=partial(collate_batch, pad_id=vocab.pad_id),
    )

    out_dir = root / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{mode}_{split}.jsonl"

    n = 0
    correct = 0
    with out_path.open("w", encoding="utf-8") as f:
        row_i = 0
        for batch in loader:
            old_ids = batch["old_ids"].to(device)
            new_ids = batch["new_ids"].to(device)
            old_lens = batch["old_lens"].to(device)
            new_lens = batch["new_lens"].to(device)
            _, s_old, s_new = model(old_ids, old_lens, new_ids, new_lens, margin=margin)
            s_old_l = s_old.detach().cpu().tolist()
            s_new_l = s_new.detach().cpu().tolist()
            for j in range(len(s_old_l)):
                row = rows[row_i]
                row_i += 1
                pred_newer = s_new_l[j] > s_old_l[j]
                correct += int(pred_newer)
                n += 1
                rec = {
                    "pair_id": batch["pair_id"][j],
                    "article": row.get("article"),
                    "depth": batch["depth"][j],
                    "depth_bucket": batch["depth_bucket"][j],
                    "step_idx": batch["step_idx"][j],
                    "mode": mode,
                    "score_old": s_old_l[j],
                    "score_new": s_new_l[j],
                    "pred_newer_is_revised": bool(pred_newer),
                    "correct": bool(pred_newer),
                    "base": row.get("base"),
                    "revised": row.get("revised"),
                }
                if mode == "with_context":
                    rec["base_context_text"] = row.get("base_context_text")
                    rec["revised_context_text"] = row.get("revised_context_text")
                    rec["has_neighbor_context"] = row.get("has_neighbor_context")
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "mode": mode,
        "split": split,
        "n": n,
        "correct": correct,
        "accuracy": (correct / n if n else 0.0),
        "path": str(out_path),
    }
    (root / "summaries" / f"predict_{mode}_{split}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return out_path


def write_report(root: Path, results: list[dict[str, Any]]) -> Path:
    meta = {}
    meta_path = root / "meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    lines = [
        f"# Pairwise BiLSTM ranker (`{meta.get('run_id', root.name)}`)",
        "",
        "Task: identify which of two adjacent revision-group versions is newer "
        "(wikiHowToImprove pairwise ranking).",
        "",
        f"- Articles: **{meta.get('n_articles', '?')}** "
        f"(train/dev/test articles: "
        f"{meta.get('n_articles_train')}/"
        f"{meta.get('n_articles_dev')}/"
        f"{meta.get('n_articles_test')})",
        f"- Seed: `{meta.get('seed', 42)}`",
        f"- Max train pairs: `{meta.get('max_train_pairs')}`",
        "",
        "## Test accuracy",
        "",
        "| Mode | N | Correct | Accuracy |",
        "| --- | ---: | ---: | ---: |",
    ]
    by_mode = {r["mode"]: r for r in results}
    for mode in ("no_context", "with_context"):
        r = by_mode.get(mode)
        if not r:
            continue
        lines.append(
            f"| {mode} | {r['n']} | {r['correct']} | {r['accuracy'] * 100:.1f}% |"
        )

    for mode in ("no_context", "with_context"):
        r = by_mode.get(mode)
        if not r:
            continue
        lines += ["", f"## {mode} by depth", "", "| Depth | n | Correct | Accuracy |", "| --- | ---: | ---: | ---: |"]
        for b, stats in (r.get("by_depth") or {}).items():
            lines.append(
                f"| {b} | {stats['n']} | {stats['correct']} | {stats['accuracy'] * 100:.1f}% |"
            )

    if "no_context" in by_mode and "with_context" in by_mode:
        a = by_mode["no_context"]["accuracy"]
        b = by_mode["with_context"]["accuracy"]
        lines += [
            "",
            "## Context effect",
            "",
            f"- Δ accuracy (with − no): **{(b - a) * 100:+.1f}** points",
        ]

    lines += [
        "",
        "## Paper reference (wikiHowToImprove Table 8)",
        "",
        "| Model | Accuracy |",
        "| --- | ---: |",
        "| Naive Bayes | 60.80% |",
        "| BiLSTM Classification | 67.31% |",
        "| BiLSTM Pairwise Ranking | 74.50% |",
        "",
    ]

    out = root / "summaries" / "report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # optional plot
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4))
        modes_present = [m for m in ("no_context", "with_context") if m in by_mode]
        buckets = sorted(
            {
                b
                for m in modes_present
                for b in (by_mode[m].get("by_depth") or {})
            },
            key=lambda x: (x == "5+", x),
        )
        width = 0.35
        x = range(len(buckets))
        for i, mode in enumerate(modes_present):
            vals = [
                by_mode[mode]["by_depth"].get(b, {}).get("accuracy", 0.0) * 100
                for b in buckets
            ]
            ax.bar([xi + (i - 0.5) * width for xi in x], vals, width=width, label=mode)
        ax.set_xticks(list(x), buckets)
        ax.set_ylabel("Accuracy (%)")
        ax.set_xlabel("Revision depth")
        ax.set_title("Pairwise ranker accuracy by depth")
        ax.legend()
        ax.set_ylim(40, 100)
        fig.tight_layout()
        fig.savefig(root / "summaries" / "accuracy_by_depth.png", dpi=150)
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        lines.append(f"\n<!-- plot skipped: {exc} -->\n")

    (root / "summaries" / "test_metrics.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate pairwise ranker")
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--split", type=str, default="test")
    p.add_argument(
        "--modes",
        nargs="+",
        default=["no_context", "with_context"],
    )
    p.add_argument(
        "--predict",
        action="store_true",
        help="Write per-pair prediction JSONL under predictions/",
    )
    p.add_argument(
        "--predict-only",
        action="store_true",
        help="Only write predictions (skip aggregate report rewrite)",
    )
    args = p.parse_args()
    run_id = args.run_id
    if not run_id:
        run_id = json.loads(LATEST_POINTER.read_text(encoding="utf-8"))["run_id"]
    root = ensure_run_dirs(run_id)
    results = []
    for mode in args.modes:
        ckpt = root / "checkpoints" / f"{mode}.pt"
        if not ckpt.is_file():
            print(f"skip missing {ckpt}")
            continue
        if args.predict or args.predict_only:
            pred_path = predict_mode(root, mode, split=args.split)
            print(f"{mode}: wrote {pred_path}")
        if args.predict_only:
            continue
        metrics = eval_mode(root, mode, split=args.split)
        results.append(metrics)
        print(f"{mode}: {metrics['accuracy'] * 100:.1f}% ({metrics['correct']}/{metrics['n']})")
    if results:
        path = write_report(root, results)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
