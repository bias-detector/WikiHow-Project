"""
Build per-article revision groups with keep-all competing edges.

Walks pairs from the bottom of each article file upward, consumes each edge
at most once, and when several unused edges share the same base (matched via
punctuation-spacing-normalized keys), extends with the chronologically next
successor. Leftover competing edges become their own groups instead of being
dropped.

No vandalism/reversion collapse is applied here, so competing edges are not
silently removed after being consumed.

Input pairs (from junk_free) look like:
    {base, revised, diff_id, old_id}

Output one JSON per article in data/revision_groups/:
    {
      "article_title": "...",
      "start_year": ...,
      "end_year": ...,
      "groups": [
        {
          "versions": ["base", "r1", "r2", ...],
          "diff_ids": [null, "d1", "d2", ...],
          "old_ids": ["o0", "o1", "o2", ...]
        }
      ]
    }
"""

import json
import os
import re
import sys
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUT_FOLDER = os.path.join(BASE_DIR, "data", "junk_free")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "data", "revision_groups")

_WHITESPACE_RE = re.compile(r"\s+")
# Align with filter_no_operation._norm_key spacing rules (lookup key only).
_SPACE_BEFORE_CLOSE_RE = re.compile(r"\s+([.,;:!?)\]}”\"'’])")
_SPACE_AFTER_OPEN_RE = re.compile(r"([(\[{“\"'‘])\s+")


def chain_key(text):
    """
    Normalize tip/base for chaining so spacing/case variants link.

    Handles: space before .,;:!? / )]} / closing quotes; space after ([{ /
    opening quotes; casefold. Does not strip space before '(' after a word.

    Keeps original version strings in output; only used as a lookup key.
    """
    t = _WHITESPACE_RE.sub(" ", str(text or "")).strip()
    if not t:
        return ""
    t = _SPACE_BEFORE_CLOSE_RE.sub(r"\1", t)
    t = _SPACE_AFTER_OPEN_RE.sub(r"\1", t)
    return t.casefold()


def create_output_folder(folder_path):
    """Create the output folder if it does not already exist."""
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)


def make_filename(article_title):
    """Convert article title into a safe .json filename."""
    unsafe = ["<", ">", ":", '"', "/", "\\", "|", "?", "*"]
    name = article_title.strip()
    for char in unsafe:
        name = name.replace(char, "_")
    return name + ".json"


def save_article(article, output_folder):
    """Save one article as a pretty-printed JSON file."""
    title = article.get("article_title")
    if not title:
        return False

    file_path = os.path.join(output_folder, make_filename(title))
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(article, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return True


def filter_pairs_for_grouping(pairs):
    """Drop empty or case/whitespace-only identical pairs before chaining."""
    kept = []
    for pair in pairs:
        base = pair.get("base", "")
        revised = pair.get("revised", "")
        if not str(base).strip() or not str(revised).strip():
            continue
        if str(base).strip().lower() == str(revised).strip().lower():
            continue
        kept.append(pair)
    return kept


def revision_time_key(pair):
    """Sortable key for chronological order (older -> newer)."""
    try:
        diff_id = int(pair.get("diff_id") or 0)
    except (TypeError, ValueError):
        diff_id = 0
    try:
        old_id = int(pair.get("old_id") or 0)
    except (TypeError, ValueError):
        old_id = 0
    return (diff_id, old_id)


def pick_chronological_successor(candidate_indices, pairs, current_index):
    """
    Among unused edges with the same base, pick the chronologically next one
    after the current edge. Returns the pair index, or None if none later.
    """
    current_key = revision_time_key(pairs[current_index])
    later = [
        j
        for j in candidate_indices
        if revision_time_key(pairs[j]) > current_key
    ]
    if not later:
        return None
    return min(later, key=lambda j: revision_time_key(pairs[j]))


def build_groups_for_article(pairs):
    """
    Chain pairs bottom-up with keep-all competing edges.

    - Walk unused pairs from the end of the list toward the start.
    - Each edge is consumed at most once (so B->C is not emitted again once
      absorbed into A->B->C).
    - When several unused edges share a tip base, extend with the
      chronologically next successor; leftover edges form their own groups.
    """
    pairs = filter_pairs_for_grouping(pairs)
    if not pairs:
        return []

    by_base = defaultdict(list)
    for index, pair in enumerate(pairs):
        by_base[chain_key(pair["base"])].append(index)

    used = set()
    groups = []

    for start in range(len(pairs) - 1, -1, -1):
        if start in used:
            continue

        edge = pairs[start]
        versions = [edge["base"], edge["revised"]]
        diff_ids = [None, edge.get("diff_id")]
        old_ids = [edge.get("old_id"), edge.get("old_id")]
        used.add(start)

        current_index = start
        visited = {chain_key(versions[0]), chain_key(versions[1])}

        while True:
            tip = versions[-1]
            # Skip edges that would cycle back into this chain; leave them
            # unused so they can still form their own groups later.
            candidates = [
                j
                for j in by_base.get(chain_key(tip), [])
                if j not in used
                and chain_key(pairs[j].get("revised", "")) not in visited
            ]
            if not candidates:
                break

            nxt_index = pick_chronological_successor(
                candidates, pairs, current_index
            )
            if nxt_index is None:
                break

            nxt = pairs[nxt_index]
            revised = nxt["revised"]
            used.add(nxt_index)
            visited.add(chain_key(revised))
            versions.append(revised)
            diff_ids.append(nxt.get("diff_id"))
            old_ids.append(nxt.get("old_id"))
            current_index = nxt_index

        if len(versions) <= 1:
            continue

        groups.append(
            {
                "versions": versions,
                "diff_ids": diff_ids,
                "old_ids": old_ids,
            }
        )

    return groups


def construct_article(article):
    """Return article dict with revision groups."""
    return {
        "article_title": article.get("article_title"),
        "start_year": article.get("start_year"),
        "end_year": article.get("end_year"),
        "groups": build_groups_for_article(article.get("pairs", [])),
    }


def process_folder(input_folder, output_folder):
    """Read each filtered article and write revision groups."""
    files = [name for name in os.listdir(input_folder) if name.endswith(".json")]
    files.sort()
    written = 0
    skipped = 0
    groups_total = 0

    for index, file_name in enumerate(files, start=1):
        input_path = os.path.join(input_folder, file_name)
        try:
            with open(input_path, "r", encoding="utf-8") as f:
                article = json.load(f)
        except (json.JSONDecodeError, OSError):
            print(f"Skipping {file_name}: could not read JSON")
            skipped += 1
            continue

        result = construct_article(article)
        if len(result["groups"]) == 0:
            skipped += 1
            continue

        if save_article(result, output_folder):
            written += 1
            groups_total += len(result["groups"])
            if written % 50 == 0:
                print(f"Wrote {written} articles... ({index}/{len(files)} processed)")
        else:
            skipped += 1

    print(f"Done. Wrote {written} files to {output_folder}")
    print(f"Skipped {skipped} files.")
    print(f"Total groups: {groups_total}")


def main():
    input_folder = INPUT_FOLDER
    output_folder = OUTPUT_FOLDER

    if len(sys.argv) >= 2:
        input_folder = sys.argv[1]
    if len(sys.argv) >= 3:
        output_folder = sys.argv[2]

    if not os.path.isdir(input_folder):
        print(f"Input folder not found: {input_folder}")
        print("Run the clean-pair filters first, or pass another input folder.")
        return

    create_output_folder(output_folder)
    process_folder(input_folder, output_folder)


if __name__ == "__main__":
    main()
