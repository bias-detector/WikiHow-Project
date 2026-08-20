"""Train BiLSTM pairwise ranker (no_context or with_context)."""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .data import PairDataset, Vocab, collate_batch, load_rows_for_mode, text_for_mode
from .model import PairwiseRanker
from .paths import LATEST_POINTER, ensure_run_dirs, run_dir


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(
    model: PairwiseRanker,
    loader: DataLoader,
    device: torch.device,
    margin: float = 1.0,
) -> dict[str, Any]:
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    by_bucket: dict[str, list[int]] = {}
    for batch in loader:
        old_ids = batch["old_ids"].to(device)
        new_ids = batch["new_ids"].to(device)
        old_lens = batch["old_lens"].to(device)
        new_lens = batch["new_lens"].to(device)
        loss, s_old, s_new = model(old_ids, old_lens, new_ids, new_lens, margin=margin)
        pred_ok = (s_new > s_old).tolist()
        loss_sum += float(loss.item()) * len(pred_ok)
        for ok, bucket in zip(pred_ok, batch["depth_bucket"]):
            total += 1
            correct += int(ok)
            by_bucket.setdefault(str(bucket), [0, 0])
            by_bucket[str(bucket)][1] += 1
            by_bucket[str(bucket)][0] += int(ok)
    acc = correct / total if total else 0.0
    by_depth = {
        b: {"correct": c, "n": n, "accuracy": (c / n if n else 0.0)}
        for b, (c, n) in sorted(by_bucket.items(), key=lambda x: x[0])
    }
    return {
        "accuracy": acc,
        "correct": correct,
        "n": total,
        "loss": loss_sum / total if total else 0.0,
        "by_depth": by_depth,
    }


def train_mode(
    run_id: str,
    mode: str,
    *,
    epochs: int = 6,
    batch_size: int = 64,
    lr: float = 1e-3,
    max_len: int = 64,
    margin: float = 1.0,
    min_freq: int = 2,
    patience: int = 2,
    num_workers: int = 0,
    max_dev_eval: int = 5_000,
) -> dict[str, Any]:
    root = ensure_run_dirs(run_id)
    device = pick_device()
    print(f"[{mode}] device={device}", flush=True)

    train_rows = load_rows_for_mode(root, "train", mode)
    dev_rows = load_rows_for_mode(root, "dev", mode)
    if not train_rows:
        raise FileNotFoundError(f"No train rows for mode={mode}")
    if mode == "with_context" and "base_context_text" not in train_rows[0]:
        raise RuntimeError(
            "with_context requires context cache. Run context_cache first."
        )
    if max_dev_eval and len(dev_rows) > max_dev_eval:
        print(
            f"[{mode}] using {max_dev_eval}/{len(dev_rows)} dev pairs for early stop",
            flush=True,
        )
        dev_rows = dev_rows[:max_dev_eval]

    texts: list[str] = []
    for row in train_rows:
        texts.append(text_for_mode(row, mode, "base"))
        texts.append(text_for_mode(row, mode, "revised"))
    vocab = Vocab.build(texts, min_freq=min_freq)
    vocab_path = root / "checkpoints" / f"vocab_{mode}.json"
    vocab.save(vocab_path)

    train_ds = PairDataset(train_rows, vocab, mode=mode, max_len=max_len)
    dev_ds = PairDataset(dev_rows, vocab, mode=mode, max_len=max_len)
    collate = partial(collate_batch, pad_id=vocab.pad_id)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=num_workers,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=num_workers,
    )

    model = PairwiseRanker(vocab_size=len(vocab)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    best_acc = -1.0
    best_path = root / "checkpoints" / f"{mode}.pt"
    history: list[dict[str, Any]] = []
    stale = 0
    t0 = time.time()

    n_batches = len(train_loader)
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        n_seen = 0
        t_epoch = time.time()
        for bi, batch in enumerate(train_loader, 1):
            old_ids = batch["old_ids"].to(device)
            new_ids = batch["new_ids"].to(device)
            old_lens = batch["old_lens"].to(device)
            new_lens = batch["new_lens"].to(device)
            opt.zero_grad(set_to_none=True)
            loss, _, _ = model(old_ids, old_lens, new_ids, new_lens, margin=margin)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            bs = old_ids.size(0)
            running += float(loss.item()) * bs
            n_seen += bs
            if bi == 1 or bi % 100 == 0 or bi == n_batches:
                print(
                    f"[{mode}] epoch {epoch} batch {bi}/{n_batches} "
                    f"loss={running / max(n_seen, 1):.4f}",
                    flush=True,
                )
        train_loss = running / max(n_seen, 1)
        print(f"[{mode}] epoch {epoch} evaluating on dev...", flush=True)
        dev_metrics = evaluate(model, dev_loader, device, margin=margin)
        print(
            f"[{mode}] epoch {epoch} wall={time.time() - t_epoch:.1f}s",
            flush=True,
        )
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "dev_accuracy": dev_metrics["accuracy"],
            "dev_loss": dev_metrics["loss"],
        }
        history.append(row)
        print(
            f"[{mode}] epoch {epoch}/{epochs} "
            f"train_loss={train_loss:.4f} "
            f"dev_acc={dev_metrics['accuracy']:.4f}",
            flush=True,
        )
        if dev_metrics["accuracy"] > best_acc:
            best_acc = dev_metrics["accuracy"]
            stale = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "vocab_path": str(vocab_path),
                    "mode": mode,
                    "max_len": max_len,
                    "margin": margin,
                    "dev_accuracy": best_acc,
                    "epoch": epoch,
                },
                best_path,
            )
        else:
            stale += 1
            if stale >= patience:
                print(f"[{mode}] early stop at epoch {epoch}", flush=True)
                break

    # reload best
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    final_dev = evaluate(model, dev_loader, device, margin=margin)

    result = {
        "mode": mode,
        "device": str(device),
        "vocab_size": len(vocab),
        "n_train": len(train_rows),
        "n_dev": len(dev_rows),
        "best_dev_accuracy": best_acc,
        "final_dev": final_dev,
        "history": history,
        "seconds": time.time() - t0,
        "checkpoint": str(best_path),
    }
    (root / "summaries" / f"train_{mode}.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Train BiLSTM pairwise ranker")
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--mode", choices=["no_context", "with_context", "both"], default="both")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--margin", type=float, default=1.0)
    p.add_argument("--patience", type=int, default=2)
    args = p.parse_args()
    run_id = args.run_id
    if not run_id:
        run_id = json.loads(LATEST_POINTER.read_text(encoding="utf-8"))["run_id"]
    modes = ["no_context", "with_context"] if args.mode == "both" else [args.mode]
    for mode in modes:
        train_mode(
            run_id,
            mode,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            max_len=args.max_len,
            margin=args.margin,
            patience=args.patience,
        )
    print(f"Checkpoints under {run_dir(run_id) / 'checkpoints'}")


if __name__ == "__main__":
    main()
