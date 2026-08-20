"""Stanza sentence segmentation and prev/target/next context windows."""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any

_NLP = None


def get_nlp():
    global _NLP
    if _NLP is None:
        import stanza

        _NLP = stanza.Pipeline(
            "en",
            processors="tokenize",
            use_gpu=False,
            verbose=False,
        )
    return _NLP


def segment_sentences(text: str) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    nlp = get_nlp()
    doc = nlp(text)
    sents = [s.text.strip() for s in doc.sentences if s.text.strip()]
    return sents if sents else [text]


def _sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def align_and_focus(
    base_sents: list[str], revised_sents: list[str]
) -> tuple[int, int, bool]:
    """Return (base_idx, revised_idx, alignment_fallback)."""
    if not base_sents and not revised_sents:
        return 0, 0, True
    if not base_sents:
        return 0, 0, True
    if not revised_sents:
        return 0, 0, True

    pairs: list[tuple[float, int, int]] = []
    used_j: set[int] = set()
    for i, b in enumerate(base_sents):
        best_j, best_s = None, -1.0
        for j, r in enumerate(revised_sents):
            if j in used_j:
                continue
            s = _sim(b, r)
            if s > best_s:
                best_s, best_j = s, j
        if best_j is None:
            continue
        used_j.add(best_j)
        pairs.append((best_s, i, best_j))

    if not pairs:
        return 0, 0, True

    changed = [p for p in pairs if p[0] < 0.999]
    if not changed:
        if len(revised_sents) > len(base_sents):
            return len(base_sents) - 1, len(revised_sents) - 1, False
        return 0, 0, False

    changed.sort(key=lambda t: t[0])
    _, i, j = changed[0]
    fallback = changed[0][0] < 0.35
    return i, j, fallback


def window(sents: list[str], idx: int) -> tuple[str, str, str]:
    if not sents:
        return "", "", ""
    idx = max(0, min(idx, len(sents) - 1))
    prev = sents[idx - 1] if idx > 0 else ""
    target = sents[idx]
    nxt = sents[idx + 1] if idx + 1 < len(sents) else ""
    return prev, target, nxt


def format_context_text(prev: str, focus: str, nxt: str) -> str:
    """Build context string; omit empty PREV/NEXT markers (no empty-token noise)."""
    parts: list[str] = []
    prev = (prev or "").strip()
    focus = (focus or "").strip()
    nxt = (nxt or "").strip()
    if prev:
        parts.extend(["[PREV]", prev])
    parts.extend(["[FOCUS]", focus])
    if nxt:
        parts.extend(["[NEXT]", nxt])
    return " ".join(parts).strip()


def build_context(base: str, revised: str) -> dict[str, Any]:
    base_sents = segment_sentences(base)
    rev_sents = segment_sentences(revised)
    i, j, fallback = align_and_focus(base_sents, rev_sents)
    b_prev, b_sent, b_next = window(base_sents, i)
    r_prev, r_sent, r_next = window(rev_sents, j)
    nonempty = bool(b_prev or b_next or r_prev or r_next)
    base_ctx = format_context_text(b_prev, b_sent or base, b_next)
    rev_ctx = format_context_text(r_prev, r_sent or revised, r_next)
    return {
        "base_prev": b_prev,
        "base_sent": b_sent or base,
        "base_next": b_next,
        "rev_prev": r_prev,
        "rev_sent": r_sent or revised,
        "rev_next": r_next,
        "base_context_text": base_ctx,
        "revised_context_text": rev_ctx,
        "n_base_sents": len(base_sents),
        "n_rev_sents": len(rev_sents),
        "focus_base_idx": i,
        "focus_rev_idx": j,
        "alignment_fallback": fallback,
        "has_neighbor_context": nonempty,
    }
