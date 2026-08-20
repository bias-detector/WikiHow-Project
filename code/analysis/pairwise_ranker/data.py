"""Vocabulary + PyTorch datasets for pairwise ranking."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .context_stanza import format_context_text
from .paths import read_jsonl

PAD, UNK = "<pad>", "<unk>"
SPECIAL = [PAD, UNK, "[PREV]", "[FOCUS]", "[NEXT]"]

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?|[^\sA-Za-z0-9]")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


class Vocab:
    def __init__(self, stoi: dict[str, int]) -> None:
        self.stoi = stoi
        self.itos = {i: s for s, i in stoi.items()}

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD]

    @property
    def unk_id(self) -> int:
        return self.stoi[UNK]

    def __len__(self) -> int:
        return len(self.stoi)

    def encode(self, tokens: list[str], max_len: int) -> list[int]:
        ids = [self.stoi.get(t, self.unk_id) for t in tokens[:max_len]]
        if not ids:
            ids = [self.unk_id]
        return ids

    def to_dict(self) -> dict[str, int]:
        return dict(self.stoi)

    @classmethod
    def from_dict(cls, stoi: dict[str, int]) -> "Vocab":
        return cls(stoi)

    @classmethod
    def build(
        cls,
        texts: list[str],
        min_freq: int = 2,
        max_size: int = 50_000,
    ) -> "Vocab":
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(tokenize(text))
        stoi = {tok: i for i, tok in enumerate(SPECIAL)}
        for tok, freq in counts.most_common():
            if tok in stoi:
                continue
            if freq < min_freq:
                continue
            stoi[tok] = len(stoi)
            if len(stoi) >= max_size:
                break
        return cls(stoi)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.stoi, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        return cls(json.loads(path.read_text(encoding="utf-8")))


def text_for_mode(row: dict[str, Any], mode: str, side: str) -> str:
    if mode == "with_context":
        key = "base_context_text" if side == "base" else "revised_context_text"
        if row.get(key):
            return str(row[key])
        if side == "base":
            return format_context_text(
                row.get("base_prev", ""),
                row.get("base_sent") or row.get("base", ""),
                row.get("base_next", ""),
            )
        return format_context_text(
            row.get("rev_prev", ""),
            row.get("rev_sent") or row.get("revised", ""),
            row.get("rev_next", ""),
        )
    # no_context
    return str(row["base"] if side == "base" else row["revised"])


class PairDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        vocab: Vocab,
        mode: str = "no_context",
        max_len: int = 64,
    ) -> None:
        self.rows = rows
        self.vocab = vocab
        self.mode = mode
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        old_toks = tokenize(text_for_mode(row, self.mode, "base"))
        new_toks = tokenize(text_for_mode(row, self.mode, "revised"))
        old_ids = self.vocab.encode(old_toks, self.max_len)
        new_ids = self.vocab.encode(new_toks, self.max_len)
        return {
            "pair_id": row.get("pair_id"),
            "depth": row.get("depth"),
            "depth_bucket": row.get("depth_bucket"),
            "step_idx": row.get("step_idx"),
            "old_ids": torch.tensor(old_ids, dtype=torch.long),
            "new_ids": torch.tensor(new_ids, dtype=torch.long),
            "old_len": len(old_ids),
            "new_len": len(new_ids),
        }


def collate_batch(batch: list[dict[str, Any]], pad_id: int) -> dict[str, Any]:
    old = pad_sequence([b["old_ids"] for b in batch], batch_first=True, padding_value=pad_id)
    new = pad_sequence([b["new_ids"] for b in batch], batch_first=True, padding_value=pad_id)
    return {
        "pair_id": [b["pair_id"] for b in batch],
        "depth": [b["depth"] for b in batch],
        "depth_bucket": [b["depth_bucket"] for b in batch],
        "step_idx": [b["step_idx"] for b in batch],
        "old_ids": old,
        "new_ids": new,
        "old_lens": torch.tensor([b["old_len"] for b in batch], dtype=torch.long),
        "new_lens": torch.tensor([b["new_len"] for b in batch], dtype=torch.long),
    }


def load_rows_for_mode(root: Path, split: str, mode: str) -> list[dict[str, Any]]:
    if mode == "with_context":
        path = root / "context" / f"{split}.jsonl"
        if path.is_file():
            return read_jsonl(path)
    return read_jsonl(root / "splits" / f"{split}.jsonl")
