"""BiLSTM + attention pairwise ranker (wikiHowToImprove §6 style)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionPooling(nn.Module):
    def __init__(self, hidden_dim: int, attn_dim: int = 128) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, attn_dim)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # h: [B, T, H], mask: [B, T] True=pad
        scores = self.v(torch.tanh(self.proj(h))).squeeze(-1)  # [B, T]
        scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        return torch.bmm(weights.unsqueeze(1), h).squeeze(1)  # [B, H]


class BiLSTMEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 300,
        hidden_dim: int = 256,
        attn_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn = AttentionPooling(hidden_dim * 2, attn_dim=attn_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # Avoid pack_padded_sequence — very slow / flaky on Apple MPS.
        emb = self.dropout(self.embedding(token_ids))
        h, _ = self.lstm(emb)
        max_len = h.size(1)
        arange = torch.arange(max_len, device=token_ids.device).unsqueeze(0)
        mask = arange >= lengths.unsqueeze(1)
        return self.attn(h, mask)


class PairwiseRanker(nn.Module):
    """Shared encoder; score(s) = v^T φ(s); margin rank newer above older."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 300,
        hidden_dim: int = 256,
        attn_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        self.encoder = BiLSTMEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            attn_dim=attn_dim,
            num_layers=num_layers,
            dropout=dropout,
            padding_idx=padding_idx,
        )
        self.score_vec = nn.Parameter(torch.randn(hidden_dim * 2) * 0.02)

    def encode(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.encoder(token_ids, lengths)

    def score(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        phi = self.encode(token_ids, lengths)
        return torch.matmul(phi, self.score_vec)

    def forward(
        self,
        old_ids: torch.Tensor,
        old_lens: torch.Tensor,
        new_ids: torch.Tensor,
        new_lens: torch.Tensor,
        margin: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_old = self.score(old_ids, old_lens)
        s_new = self.score(new_ids, new_lens)
        loss = F.relu(margin + s_old - s_new).mean()
        return loss, s_old, s_new
