"""
Score cognitive-load proxies on revision groups and measure how they change.

Metrics (aligned with wikihow-edit linguistic_analysis):
  - mean dependency length (spaCy)
  - mean surprisal (causal LM, default distilgpt2)
  - cognitive load class from delta directions

Reads per-article JSON under data/revision_groups_similar/ by default.
Writes step-level and group-level CSVs plus a summary report under data/reports/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import spacy
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = BASE_DIR / "data" / "revision_groups_similar"
DEFAULT_REPORTS = BASE_DIR / "data" / "reports"

METRIC_EPSILON = 0.01


def mean_dependency_length(text: str, nlp) -> float:
    doc = nlp(text)
    distances = [abs(token.i - token.head.i) for token in doc if token.dep_ != "ROOT"]
    if not distances:
        return 0.0
    return sum(distances) / len(distances)


def mean_surprisal(text: str, model, tokenizer, device: str) -> float:
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    input_ids = encoded.input_ids.to(device)
    if input_ids.shape[1] < 2:
        return 0.0

    with torch.no_grad():
        logits = model(input_ids).logits

    log_probs = torch.log_softmax(logits[0, :-1], dim=-1)
    targets = input_ids[0, 1:]
    surprisals = [-log_probs[i, targets[i]].item() for i in range(len(targets))]
    return sum(surprisals) / len(surprisals)


def similarity_ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def classify_edit_type(base: str, revised: str) -> str:
    base_tokens = base.split()
    revised_tokens = revised.split()
    ratio = similarity_ratio(base.lower(), revised.lower())

    if ratio > 0.97 and base != revised:
        return "fluency"
    if len(revised_tokens) > len(base_tokens) + 1:
        return "extension"
    if len(revised_tokens) < len(base_tokens) - 1:
        return "deletion"
    if len(base_tokens) == len(revised_tokens) and ratio >= 0.75:
        return "paraphrase"
    return "modification"


def metric_direction(delta: float) -> str:
    if delta > METRIC_EPSILON:
        return "up"
    if delta < -METRIC_EPSILON:
        return "down"
    return "flat"


def classify_cognitive_load(delta_dep_len: float, delta_surprisal: float) -> str:
    dep = metric_direction(delta_dep_len)
    surp = metric_direction(delta_surprisal)
    ups = sum(1 for d in (dep, surp) if d == "up")
    downs = sum(1 for d in (dep, surp) if d == "down")

    if ups >= 1 and downs >= 1:
        return "mixed"
    if ups == 2:
        return "increased"
    if downs == 2:
        return "reduced"
    if ups == 1:
        return "increased"
    if downs == 1:
        return "reduced"
    return "unchanged"


def cognitive_load_label(verdict: str) -> str:
    return {
        "increased": "Higher cognitive load",
        "reduced": "Lower cognitive load",
        "mixed": "Mixed effect",
        "unchanged": "No clear change",
    }[verdict]


def round_metric(value: float, places: int = 3) -> float:
    return round(value, places)


def text_cache_key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def score_text(
    text: str,
    nlp,
    model,
    tokenizer,
    device: str,
    cache: dict[str, tuple[float, float]],
) -> tuple[float, float]:
    key = text_cache_key(text)
    if key in cache:
        return cache[key]
    dep_len = mean_dependency_length(text, nlp)
    surprisal = mean_surprisal(text, model, tokenizer, device)
    cache[key] = (dep_len, surprisal)
    return dep_len, surprisal


def load_article_groups(input_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Read per-article JSON files into {article_title: [group, ...]}."""
    by_article: dict[str, list[dict[str, Any]]] = {}
    files = sorted(input_dir.glob("*.json"))
    for path in files:
        try:
            article = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            print(f"Skipping {path.name}: could not read JSON")
            continue
        title = article.get("article_title") or path.stem
        groups = article.get("groups") or []
        kept = []
        for group in groups:
            versions = group.get("versions") or []
            if len(versions) < 2:
                continue
            kept.append(group)
        if kept:
            by_article[title] = kept
    return by_article


def pairs_from_group(
    article: str,
    group_idx: int,
    group: dict[str, Any],
) -> list[dict[str, Any]]:
    versions = group.get("versions") or []
    diff_ids = list(group.get("diff_ids") or [])
    old_ids = list(group.get("old_ids") or [])
    n = len(versions)
    if len(diff_ids) < n:
        diff_ids += [None] * (n - len(diff_ids))
    if len(old_ids) < n:
        old_ids += [None] * (n - len(old_ids))

    pairs: list[dict[str, Any]] = []
    for step_idx, (base, revised) in enumerate(zip(versions, versions[1:])):
        if not base or not revised or base == revised:
            continue
        pairs.append(
            {
                "article": article,
                "group_idx": group_idx,
                "step_idx": step_idx,
                "base": base,
                "revised": revised,
                "diff_id": diff_ids[step_idx + 1],
                "old_id": old_ids[step_idx + 1],
                "chain_length": n,
            }
        )
    return pairs


def sample_pairs(
    by_article: dict[str, list[dict[str, Any]]],
    max_pairs: int | None,
    seed: int,
    max_per_article: int,
) -> tuple[list[dict[str, Any]], dict[tuple[str, int], dict[str, Any]]]:
    """
    Sample adjacent edit pairs and retain the groups they come from.

    Returns (pairs, selected_groups) where selected_groups maps
    (article, group_idx) -> group dict for any group that contributed a pair.
    """
    rng = random.Random(seed)
    articles = list(by_article.keys())
    rng.shuffle(articles)

    by_article_buckets: list[list[dict[str, Any]]] = []
    selected_groups: dict[tuple[str, int], dict[str, Any]] = {}

    for article in articles:
        groups = by_article[article]
        article_pairs: list[dict[str, Any]] = []
        article_rng = random.Random(f"{seed}:{article}")

        group_indices = list(range(len(groups)))
        article_rng.shuffle(group_indices)
        for group_idx in group_indices:
            group = groups[group_idx]
            group_pairs = pairs_from_group(article, group_idx, group)
            if not group_pairs:
                continue
            selected_groups[(article, group_idx)] = group
            article_pairs.extend(group_pairs)
            if len(article_pairs) >= max_per_article:
                break

        article_rng.shuffle(article_pairs)
        if article_pairs:
            by_article_buckets.append(article_pairs[:max_per_article])

    rng.shuffle(by_article_buckets)
    pairs: list[dict[str, Any]] = []
    article_idx = 0
    while by_article_buckets and (max_pairs is None or len(pairs) < max_pairs):
        bucket = by_article_buckets[article_idx % len(by_article_buckets)]
        pairs.append(bucket.pop(0))
        if not bucket:
            by_article_buckets.pop(article_idx % len(by_article_buckets))
            if not by_article_buckets:
                break
            continue
        article_idx += 1

    # Keep only groups that appear in the final sampled pairs.
    used_keys = {(p["article"], p["group_idx"]) for p in pairs}
    selected_groups = {k: v for k, v in selected_groups.items() if k in used_keys}
    return pairs, selected_groups


def analyze_steps(
    pairs: list[dict[str, Any]],
    nlp,
    model,
    tokenizer,
    device: str,
    cache: dict[str, tuple[float, float]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, pair in enumerate(pairs, start=1):
        base = pair["base"]
        revised = pair["revised"]
        dep_len_base, surprisal_base = score_text(
            base, nlp, model, tokenizer, device, cache
        )
        dep_len_revised, surprisal_revised = score_text(
            revised, nlp, model, tokenizer, device, cache
        )
        delta_dep_len = dep_len_revised - dep_len_base
        delta_surprisal = surprisal_revised - surprisal_base
        cognitive_load = classify_cognitive_load(delta_dep_len, delta_surprisal)

        rows.append(
            {
                "article": pair["article"],
                "group_idx": pair["group_idx"],
                "step_idx": pair["step_idx"],
                "pair_idx": idx,
                "diff_id": pair.get("diff_id"),
                "old_id": pair.get("old_id"),
                "chain_length": pair.get("chain_length"),
                "base": base,
                "revised": revised,
                "dep_len_base": round_metric(dep_len_base),
                "dep_len_revised": round_metric(dep_len_revised),
                "delta_dep_len": round_metric(delta_dep_len),
                "surprisal_base": round_metric(surprisal_base),
                "surprisal_revised": round_metric(surprisal_revised),
                "delta_surprisal": round_metric(delta_surprisal),
                "cognitive_load": cognitive_load,
                "cognitive_load_label": cognitive_load_label(cognitive_load),
                "token_delta": len(revised.split()) - len(base.split()),
                "similarity_ratio": round_metric(similarity_ratio(base, revised)),
                "edit_type": classify_edit_type(base, revised),
            }
        )
        if idx % 25 == 0:
            print(f"  analyzed {idx}/{len(pairs)} pairs...")
    return rows


def analyze_groups(
    selected_groups: dict[tuple[str, int], dict[str, Any]],
    step_rows: list[dict[str, Any]],
    nlp,
    model,
    tokenizer,
    device: str,
    cache: dict[str, tuple[float, float]],
) -> list[dict[str, Any]]:
    steps_by_group: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in step_rows:
        key = (row["article"], row["group_idx"])
        steps_by_group.setdefault(key, []).append(row)

    rows: list[dict[str, Any]] = []
    for (article, group_idx), group in sorted(selected_groups.items()):
        versions = group.get("versions") or []
        if len(versions) < 2:
            continue

        first, last = versions[0], versions[-1]
        dep_first, surp_first = score_text(first, nlp, model, tokenizer, device, cache)
        dep_last, surp_last = score_text(last, nlp, model, tokenizer, device, cache)
        net_delta_dep = dep_last - dep_first
        net_delta_surp = surp_last - surp_first
        net_load = classify_cognitive_load(net_delta_dep, net_delta_surp)

        group_steps = sorted(
            steps_by_group.get((article, group_idx), []),
            key=lambda r: r["step_idx"],
        )
        trajectory = "→".join(s["cognitive_load"] for s in group_steps)

        rows.append(
            {
                "article": article,
                "group_idx": group_idx,
                "chain_length": len(versions),
                "n_steps": len(group_steps),
                "dep_len_first": round_metric(dep_first),
                "dep_len_last": round_metric(dep_last),
                "net_delta_dep_len": round_metric(net_delta_dep),
                "surprisal_first": round_metric(surp_first),
                "surprisal_last": round_metric(surp_last),
                "net_delta_surprisal": round_metric(net_delta_surp),
                "cognitive_load": net_load,
                "cognitive_load_label": cognitive_load_label(net_load),
                "trajectory": trajectory,
                "first_text": first,
                "last_text": last,
            }
        )
    return rows


def _mean(rows: list[dict[str, Any]], field: str) -> float:
    return sum(row[field] for row in rows) / len(rows)


def _pct_where(rows: list[dict[str, Any]], field: str, predicate) -> float:
    return sum(1 for row in rows if predicate(row[field])) / len(rows)


def _load_pcts(rows: list[dict[str, Any]], key: str = "cognitive_load") -> dict[str, float]:
    counts: dict[str, int] = {}
    for row in rows:
        verdict = row[key]
        counts[verdict] = counts.get(verdict, 0) + 1
    n = len(rows)
    return {
        "increased": counts.get("increased", 0) / n,
        "reduced": counts.get("reduced", 0) / n,
        "mixed": counts.get("mixed", 0) / n,
        "unchanged": counts.get("unchanged", 0) / n,
        "counts": counts,  # type: ignore[dict-item]
    }


def _headline(increased_pct: float, reduced_pct: float) -> tuple[str, str]:
    if increased_pct > reduced_pct + 0.05:
        return "increased", "Edits tend to add cognitive load."
    if reduced_pct > increased_pct + 0.05:
        return "reduced", "Edits tend to reduce cognitive load."
    return "mixed", "Edits have mixed effects on cognitive load."


def summarize_steps(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"pairs_analyzed": 0}

    load = _load_pcts(rows)
    overall_verdict, headline = _headline(load["increased"], load["reduced"])

    edit_types: dict[str, int] = {}
    for row in rows:
        edit_types[row["edit_type"]] = edit_types.get(row["edit_type"], 0) + 1

    by_edit_type: dict[str, dict[str, float | int]] = {}
    for edit_type, count in edit_types.items():
        typed = [row for row in rows if row["edit_type"] == edit_type]
        typed_loads: dict[str, int] = {}
        for row in typed:
            typed_loads[row["cognitive_load"]] = typed_loads.get(row["cognitive_load"], 0) + 1
        by_edit_type[edit_type] = {
            "count": count,
            "pct_increased_load": round(typed_loads.get("increased", 0) / count, 3),
            "pct_reduced_load": round(typed_loads.get("reduced", 0) / count, 3),
            "pct_mixed_load": round(typed_loads.get("mixed", 0) / count, 3),
            "mean_delta_dep_len": round_metric(sum(r["delta_dep_len"] for r in typed) / count),
            "mean_delta_surprisal": round_metric(
                sum(r["delta_surprisal"] for r in typed) / count
            ),
        }

    return {
        "pairs_analyzed": len(rows),
        "articles_represented": len({row["article"] for row in rows}),
        "headline": headline,
        "overall_cognitive_load_verdict": overall_verdict,
        "cognitive_load_counts": load["counts"],
        "pct_increased_load": round(load["increased"], 3),
        "pct_reduced_load": round(load["reduced"], 3),
        "pct_mixed_load": round(load["mixed"], 3),
        "pct_unchanged_load": round(load["unchanged"], 3),
        "mean_dep_len_base": round_metric(_mean(rows, "dep_len_base")),
        "mean_dep_len_revised": round_metric(_mean(rows, "dep_len_revised")),
        "mean_delta_dep_len": round_metric(_mean(rows, "delta_dep_len")),
        "mean_surprisal_base": round_metric(_mean(rows, "surprisal_base")),
        "mean_surprisal_revised": round_metric(_mean(rows, "surprisal_revised")),
        "mean_delta_surprisal": round_metric(_mean(rows, "delta_surprisal")),
        "pct_dep_len_increased": round(
            _pct_where(rows, "delta_dep_len", lambda v: v > METRIC_EPSILON), 3
        ),
        "pct_dep_len_decreased": round(
            _pct_where(rows, "delta_dep_len", lambda v: v < -METRIC_EPSILON), 3
        ),
        "pct_surprisal_increased": round(
            _pct_where(rows, "delta_surprisal", lambda v: v > METRIC_EPSILON), 3
        ),
        "pct_surprisal_decreased": round(
            _pct_where(rows, "delta_surprisal", lambda v: v < -METRIC_EPSILON), 3
        ),
        "by_edit_type": by_edit_type,
        "edit_type_counts": edit_types,
        "mean_token_delta": round_metric(_mean(rows, "token_delta")),
        "how_to_read": {
            "dependency_length": (
                "Higher values mean more syntactic complexity "
                "(more cognitive effort to parse)."
            ),
            "surprisal": (
                "Higher values mean less predictable wording "
                "(more cognitive effort to process)."
            ),
            "cognitive_load_increased": (
                "Dependency length and/or surprisal went up after the edit."
            ),
            "cognitive_load_reduced": (
                "Dependency length and/or surprisal went down after the edit."
            ),
        },
    }


def summarize_groups(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"groups_analyzed": 0}

    load = _load_pcts(rows)
    overall_verdict, headline = _headline(load["increased"], load["reduced"])
    # Reword for group-level net change
    if overall_verdict == "increased":
        headline = "Revision groups tend to increase cognitive load (first→last)."
    elif overall_verdict == "reduced":
        headline = "Revision groups tend to reduce cognitive load (first→last)."
    else:
        headline = "Revision groups have mixed net effects on cognitive load (first→last)."

    length_2 = [r for r in rows if r["chain_length"] == 2]
    length_long = [r for r in rows if r["chain_length"] > 2]

    def length_bucket(bucket: list[dict[str, Any]]) -> dict[str, Any]:
        if not bucket:
            return {"count": 0}
        bload = _load_pcts(bucket)
        return {
            "count": len(bucket),
            "pct_increased_load": round(bload["increased"], 3),
            "pct_reduced_load": round(bload["reduced"], 3),
            "pct_mixed_load": round(bload["mixed"], 3),
            "pct_unchanged_load": round(bload["unchanged"], 3),
            "mean_net_delta_dep_len": round_metric(_mean(bucket, "net_delta_dep_len")),
            "mean_net_delta_surprisal": round_metric(
                _mean(bucket, "net_delta_surprisal")
            ),
        }

    return {
        "groups_analyzed": len(rows),
        "articles_represented": len({row["article"] for row in rows}),
        "headline": headline,
        "overall_cognitive_load_verdict": overall_verdict,
        "cognitive_load_counts": load["counts"],
        "pct_increased_load": round(load["increased"], 3),
        "pct_reduced_load": round(load["reduced"], 3),
        "pct_mixed_load": round(load["mixed"], 3),
        "pct_unchanged_load": round(load["unchanged"], 3),
        "mean_dep_len_first": round_metric(_mean(rows, "dep_len_first")),
        "mean_dep_len_last": round_metric(_mean(rows, "dep_len_last")),
        "mean_net_delta_dep_len": round_metric(_mean(rows, "net_delta_dep_len")),
        "mean_surprisal_first": round_metric(_mean(rows, "surprisal_first")),
        "mean_surprisal_last": round_metric(_mean(rows, "surprisal_last")),
        "mean_net_delta_surprisal": round_metric(_mean(rows, "net_delta_surprisal")),
        "mean_chain_length": round_metric(_mean(rows, "chain_length")),
        "by_chain_length": {
            "length_2": length_bucket(length_2),
            "length_gt_2": length_bucket(length_long),
        },
    }


def summarize(
    step_rows: list[dict[str, Any]],
    group_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    steps = summarize_steps(step_rows)
    groups = summarize_groups(group_rows)
    return {
        "steps": steps,
        "groups": groups,
        "headline": steps.get("headline", "No pairs were analyzed."),
        "pairs_analyzed": steps.get("pairs_analyzed", 0),
        "groups_analyzed": groups.get("groups_analyzed", 0),
        "articles_represented": steps.get("articles_represented", 0),
        # Flatten step fields used by plot / print helpers
        **{
            k: v
            for k, v in steps.items()
            if k
            not in {
                "headline",
                "pairs_analyzed",
                "articles_represented",
            }
        },
    }


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def build_report_markdown(summary: dict[str, Any]) -> str:
    steps = summary.get("steps") or {}
    groups = summary.get("groups") or {}

    if steps.get("pairs_analyzed", 0) == 0:
        return "# Cognitive load report\n\nNo pairs were analyzed.\n"

    lines = [
        "# WikiHow revision groups: cognitive load report",
        "",
        f"**{steps['headline']}**",
        "",
        f"- Pairs analyzed: **{steps['pairs_analyzed']:,}**",
        f"- Groups analyzed: **{groups.get('groups_analyzed', 0):,}**",
        f"- Articles represented: **{steps['articles_represented']:,}**",
        f"- Step-level verdict: **{steps['overall_cognitive_load_verdict']}**",
        "",
        "## What this measures",
        "",
        "- **Dependency length** — syntactic complexity. Higher = harder to parse.",
        "- **Surprisal** — how unpredictable the wording is. Higher = harder to read.",
        "- **Cognitive load** — whether an edit makes text harder or easier to process.",
        "",
        "## Step-level results (adjacent versions)",
        "",
        "| Metric | Before edit | After edit | Change |",
        "| --- | ---: | ---: | ---: |",
        (
            f"| Dependency length | {steps['mean_dep_len_base']:.3f} | "
            f"{steps['mean_dep_len_revised']:.3f} | {steps['mean_delta_dep_len']:+.3f} |"
        ),
        (
            f"| Surprisal | {steps['mean_surprisal_base']:.3f} | "
            f"{steps['mean_surprisal_revised']:.3f} | {steps['mean_delta_surprisal']:+.3f} |"
        ),
        "",
        "### How edits affect cognitive load",
        "",
        "| Outcome | Share of edits |",
        "| --- | ---: |",
        f"| Increased load | {_pct(steps['pct_increased_load'])} |",
        f"| Reduced load | {_pct(steps['pct_reduced_load'])} |",
        f"| Mixed effect | {_pct(steps['pct_mixed_load'])} |",
        f"| No clear change | {_pct(steps['pct_unchanged_load'])} |",
        "",
        "### Metric direction",
        "",
        f"- Dependency length increased: **{_pct(steps['pct_dep_len_increased'])}**",
        f"- Dependency length decreased: **{_pct(steps['pct_dep_len_decreased'])}**",
        f"- Surprisal increased: **{_pct(steps['pct_surprisal_increased'])}**",
        f"- Surprisal decreased: **{_pct(steps['pct_surprisal_decreased'])}**",
        "",
        "### By edit type",
        "",
        (
            "| Edit type | Count | % increased load | % reduced load | "
            "Avg Δ dep len | Avg Δ surprisal |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for edit_type, stats in sorted(steps.get("by_edit_type", {}).items()):
        lines.append(
            f"| {edit_type} | {stats['count']} | {_pct(stats['pct_increased_load'])} | "
            f"{_pct(stats['pct_reduced_load'])} | {stats['mean_delta_dep_len']:+.3f} | "
            f"{stats['mean_delta_surprisal']:+.3f} |"
        )

    if groups.get("groups_analyzed", 0) > 0:
        lines.extend(
            [
                "",
                "## Group-level results (first → last version)",
                "",
                f"**{groups['headline']}**",
                "",
                f"- Groups analyzed: **{groups['groups_analyzed']:,}**",
                f"- Mean chain length: **{groups['mean_chain_length']:.2f}**",
                f"- Net verdict: **{groups['overall_cognitive_load_verdict']}**",
                "",
                "| Metric | First version | Last version | Net change |",
                "| --- | ---: | ---: | ---: |",
                (
                    f"| Dependency length | {groups['mean_dep_len_first']:.3f} | "
                    f"{groups['mean_dep_len_last']:.3f} | "
                    f"{groups['mean_net_delta_dep_len']:+.3f} |"
                ),
                (
                    f"| Surprisal | {groups['mean_surprisal_first']:.3f} | "
                    f"{groups['mean_surprisal_last']:.3f} | "
                    f"{groups['mean_net_delta_surprisal']:+.3f} |"
                ),
                "",
                "### Net cognitive load outcomes",
                "",
                "| Outcome | Share of groups |",
                "| --- | ---: |",
                f"| Increased load | {_pct(groups['pct_increased_load'])} |",
                f"| Reduced load | {_pct(groups['pct_reduced_load'])} |",
                f"| Mixed effect | {_pct(groups['pct_mixed_load'])} |",
                f"| No clear change | {_pct(groups['pct_unchanged_load'])} |",
                "",
                "### By chain length",
                "",
                (
                    "| Chain length | Count | % increased | % reduced | "
                    "Avg net Δ dep | Avg net Δ surprisal |"
                ),
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for label, key in (("2 versions", "length_2"), (">2 versions", "length_gt_2")):
            bucket = groups.get("by_chain_length", {}).get(key, {})
            if not bucket.get("count"):
                lines.append(f"| {label} | 0 | — | — | — | — |")
                continue
            lines.append(
                f"| {label} | {bucket['count']} | {_pct(bucket['pct_increased_load'])} | "
                f"{_pct(bucket['pct_reduced_load'])} | "
                f"{bucket['mean_net_delta_dep_len']:+.3f} | "
                f"{bucket['mean_net_delta_surprisal']:+.3f} |"
            )

    lines.extend(
        [
            "",
            "## How to interpret",
            "",
            "- If **dependency length** rises, sentences become syntactically more demanding.",
            "- If **surprisal** rises, wording becomes less predictable for readers.",
            "- An edit **increases cognitive load** when complexity and/or unpredictability go up.",
            "- An edit **reduces cognitive load** when complexity and/or unpredictability go down.",
            "- Group-level net change compares the **first** and **last** version in a chain.",
            "",
        ]
    )
    return "\n".join(lines)


def plot_summary(summary: dict[str, Any], output_path: Path) -> Path:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for plots. Install it with: pip install matplotlib"
        ) from exc

    steps = summary.get("steps") or summary
    groups = summary.get("groups") or {}

    fig = plt.figure(figsize=(11, 8), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1.1], hspace=0.42, wspace=0.28)

    ax_metrics = fig.add_subplot(gs[0, 0])
    labels = ["Dependency\nlength", "Surprisal"]
    before = [steps["mean_dep_len_base"], steps["mean_surprisal_base"]]
    after = [steps["mean_dep_len_revised"], steps["mean_surprisal_revised"]]
    x = range(len(labels))
    width = 0.35
    ax_metrics.bar(
        [i - width / 2 for i in x], before, width, label="Before edit", color="#4C78A8"
    )
    ax_metrics.bar(
        [i + width / 2 for i in x], after, width, label="After edit", color="#E45756"
    )
    ax_metrics.set_xticks(list(x), labels)
    ax_metrics.set_title("Step-level: before vs after", fontweight="bold")
    ax_metrics.legend()
    ax_metrics.grid(axis="y", linestyle="--", alpha=0.35)
    ax_metrics.spines[["top", "right"]].set_visible(False)

    ax_load = fig.add_subplot(gs[0, 1])
    load_labels = ["Increased", "Reduced", "Mixed", "Unchanged"]
    load_values = [
        steps["pct_increased_load"],
        steps["pct_reduced_load"],
        steps["pct_mixed_load"],
        steps["pct_unchanged_load"],
    ]
    colors = ["#E45756", "#54A24B", "#F58518", "#BAB0AC"]
    bars = ax_load.bar(load_labels, [v * 100 for v in load_values], color=colors, width=0.6)
    ax_load.set_ylabel("Share of edits (%)")
    ax_load.set_title("Step-level cognitive load", fontweight="bold")
    ax_load.grid(axis="y", linestyle="--", alpha=0.35)
    ax_load.spines[["top", "right"]].set_visible(False)
    for bar, value in zip(bars, load_values):
        ax_load.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            _pct(value),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax_type = fig.add_subplot(gs[1, 0])
    edit_types = list(steps.get("by_edit_type", {}).keys())
    if edit_types:
        increased = [
            steps["by_edit_type"][t]["pct_increased_load"] * 100 for t in edit_types
        ]
        reduced = [
            steps["by_edit_type"][t]["pct_reduced_load"] * 100 for t in edit_types
        ]
        x_type = range(len(edit_types))
        ax_type.bar(
            [i - 0.2 for i in x_type], increased, 0.4, label="Increased", color="#E45756"
        )
        ax_type.bar(
            [i + 0.2 for i in x_type], reduced, 0.4, label="Reduced", color="#54A24B"
        )
        ax_type.set_xticks(list(x_type), edit_types, rotation=20, ha="right")
    ax_type.set_ylabel("Share within edit type (%)")
    ax_type.set_title("Cognitive load by edit type", fontweight="bold")
    ax_type.legend()
    ax_type.grid(axis="y", linestyle="--", alpha=0.35)
    ax_type.spines[["top", "right"]].set_visible(False)

    ax_groups = fig.add_subplot(gs[1, 1])
    if groups.get("groups_analyzed", 0) > 0:
        g_values = [
            groups["pct_increased_load"],
            groups["pct_reduced_load"],
            groups["pct_mixed_load"],
            groups["pct_unchanged_load"],
        ]
        g_bars = ax_groups.bar(
            load_labels, [v * 100 for v in g_values], color=colors, width=0.6
        )
        for bar, value in zip(g_bars, g_values):
            ax_groups.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                _pct(value),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
    ax_groups.set_ylabel("Share of groups (%)")
    ax_groups.set_title("Group net load (first→last)", fontweight="bold")
    ax_groups.grid(axis="y", linestyle="--", alpha=0.35)
    ax_groups.spines[["top", "right"]].set_visible(False)

    fig.suptitle(summary.get("headline", ""), fontsize=15, fontweight="bold", y=0.98)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(
    step_rows: list[dict[str, Any]],
    group_rows: list[dict[str, Any]],
    steps_csv: Path,
    groups_csv: Path,
    summary_path: Path,
    report_path: Path,
    plot_path: Path | None,
) -> dict[str, Any]:
    step_fields = [
        "article",
        "group_idx",
        "step_idx",
        "pair_idx",
        "diff_id",
        "old_id",
        "chain_length",
        "edit_type",
        "cognitive_load",
        "cognitive_load_label",
        "base",
        "revised",
        "dep_len_base",
        "dep_len_revised",
        "delta_dep_len",
        "surprisal_base",
        "surprisal_revised",
        "delta_surprisal",
        "token_delta",
        "similarity_ratio",
    ]
    group_fields = [
        "article",
        "group_idx",
        "chain_length",
        "n_steps",
        "dep_len_first",
        "dep_len_last",
        "net_delta_dep_len",
        "surprisal_first",
        "surprisal_last",
        "net_delta_surprisal",
        "cognitive_load",
        "cognitive_load_label",
        "trajectory",
        "first_text",
        "last_text",
    ]

    write_csv(steps_csv, step_rows, step_fields)
    write_csv(groups_csv, group_rows, group_fields)

    summary = summarize(step_rows, group_rows)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_path.write_text(build_report_markdown(summary), encoding="utf-8")
    if plot_path is not None:
        plot_summary(summary, plot_path)
    return summary


def print_summary(summary: dict[str, Any]) -> None:
    steps = summary.get("steps") or {}
    groups = summary.get("groups") or {}
    if steps.get("pairs_analyzed", 0) == 0:
        print("No pairs analyzed.")
        return

    print()
    print(steps["headline"])
    print("-" * 48)
    print(f"Pairs analyzed:        {steps['pairs_analyzed']:,}")
    print(f"Groups analyzed:       {groups.get('groups_analyzed', 0):,}")
    print(f"Step verdict:          {steps['overall_cognitive_load_verdict']}")
    print()
    print("Step-level averages")
    print(
        f"  Dependency length:   {steps['mean_dep_len_base']:.3f} -> "
        f"{steps['mean_dep_len_revised']:.3f} ({steps['mean_delta_dep_len']:+.3f})"
    )
    print(
        f"  Surprisal:           {steps['mean_surprisal_base']:.3f} -> "
        f"{steps['mean_surprisal_revised']:.3f} ({steps['mean_delta_surprisal']:+.3f})"
    )
    print()
    print("Step cognitive load outcomes")
    print(f"  Increased load:      {_pct(steps['pct_increased_load'])}")
    print(f"  Reduced load:        {_pct(steps['pct_reduced_load'])}")
    print(f"  Mixed effect:        {_pct(steps['pct_mixed_load'])}")
    print(f"  No clear change:     {_pct(steps['pct_unchanged_load'])}")

    if groups.get("groups_analyzed", 0) > 0:
        print()
        print(groups["headline"])
        print(
            f"  Net Δ dep / surprisal: "
            f"{groups['mean_net_delta_dep_len']:+.3f} / "
            f"{groups['mean_net_delta_surprisal']:+.3f}"
        )
        print(f"  Increased (net):      {_pct(groups['pct_increased_load'])}")
        print(f"  Reduced (net):        {_pct(groups['pct_reduced_load'])}")
        print(f"  Mixed (net):          {_pct(groups['pct_mixed_load'])}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Directory of per-article revision-group JSON files.",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=300,
        help="Maximum adjacent edit pairs to analyze (0 = all).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-per-article",
        type=int,
        default=5,
        help="Cap consecutive edit pairs sampled from each article.",
    )
    parser.add_argument(
        "--output-steps-csv",
        default=str(DEFAULT_REPORTS / "cognitive_steps.csv"),
    )
    parser.add_argument(
        "--output-groups-csv",
        default=str(DEFAULT_REPORTS / "cognitive_groups.csv"),
    )
    parser.add_argument(
        "--output-summary",
        default=str(DEFAULT_REPORTS / "cognitive_summary.json"),
    )
    parser.add_argument(
        "--output-report",
        default=str(DEFAULT_REPORTS / "cognitive_report.md"),
    )
    parser.add_argument(
        "--plot-output",
        default=str(DEFAULT_REPORTS / "cognitive_report.png"),
    )
    parser.add_argument("--no-plot", action="store_true", help="Skip chart generation")
    parser.add_argument(
        "--model",
        default="distilgpt2",
        help="HuggingFace causal LM for surprisal estimation.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    max_pairs = None if args.max_pairs == 0 else args.max_pairs
    input_path = Path(args.input)

    if not input_path.is_dir():
        raise SystemExit(
            f"Input folder not found: {input_path}\n"
            "Run filter_similarity.py first, or pass another --input directory."
        )

    by_article = load_article_groups(input_path)
    pairs, selected_groups = sample_pairs(
        by_article,
        max_pairs,
        args.seed,
        max_per_article=args.max_per_article,
    )

    print(f"Loaded {len(pairs)} consecutive edit pairs from {len(by_article)} articles")
    print(f"Selected {len(selected_groups)} revision groups for net-change analysis")
    if not pairs:
        raise SystemExit("No pairs to analyze.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading spaCy + {args.model} on {device}...")
    nlp = spacy.load("en_core_web_sm")
    try:
        tokenizer = GPT2TokenizerFast.from_pretrained(args.model, local_files_only=True)
        model = GPT2LMHeadModel.from_pretrained(args.model, local_files_only=True).to(
            device
        )
    except OSError:
        tokenizer = GPT2TokenizerFast.from_pretrained(args.model)
        model = GPT2LMHeadModel.from_pretrained(args.model).to(device)
    model.eval()

    cache: dict[str, tuple[float, float]] = {}
    step_rows = analyze_steps(pairs, nlp, model, tokenizer, device, cache)
    group_rows = analyze_groups(
        selected_groups, step_rows, nlp, model, tokenizer, device, cache
    )

    steps_csv = Path(args.output_steps_csv)
    groups_csv = Path(args.output_groups_csv)
    summary_path = Path(args.output_summary)
    report_path = Path(args.output_report)
    plot_path = None if args.no_plot else Path(args.plot_output)

    summary = write_outputs(
        step_rows,
        group_rows,
        steps_csv,
        groups_csv,
        summary_path,
        report_path,
        plot_path,
    )

    print(f"\nWrote {steps_csv} ({len(step_rows)} rows)")
    print(f"Wrote {groups_csv} ({len(group_rows)} rows)")
    print(f"Wrote {summary_path}")
    print(f"Wrote {report_path}")
    if plot_path is not None:
        print(f"Wrote {plot_path}")
    print(f"Metric cache size: {len(cache)} unique texts")
    print_summary(summary)


if __name__ == "__main__":
    main()
