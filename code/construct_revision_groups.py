"""
Build per-article revision groups by chaining base -> revised text.

Aligned with wikihow-edit: roots-only chaining, per-chain cycle guard,
identical-pair drop, and vandalism/reversion collapse (window 5).

Input pairs (from filtered_article) look like:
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

# paths relative to this script
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_FOLDER = os.path.join(BASE_DIR, "data", "filtered_article")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "data", "revision_groups")

REVERT_WINDOW = 5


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


def revert_key(text):
    """Normalize text for vandalism / reversion detection (wikihow-edit)."""
    return re.sub(r"\s+", "", str(text)).lower()


def remove_reversions(versions, diff_ids, old_ids, revert_window=REVERT_WINDOW):
    """
    If a version reappears within revert_window steps, delete the intermediate
    versions (treated as vandalism that was reverted). Repeat until stable.
    """
    result_versions = list(versions)
    result_diff_ids = list(diff_ids)
    result_old_ids = list(old_ids)
    changed = True
    while changed:
        changed = False
        keys = [revert_key(v) for v in result_versions]
        n = len(result_versions)
        for i in range(n):
            upper = min(i + revert_window + 1, n)
            for j in range(i + 1, upper):
                if keys[i] == keys[j]:
                    del result_versions[i + 1 : j + 1]
                    del result_diff_ids[i + 1 : j + 1]
                    del result_old_ids[i + 1 : j + 1]
                    changed = True
                    break
            if changed:
                break
    return result_versions, result_diff_ids, result_old_ids


def build_groups_for_article(pairs):
    """
    Chain pairs by base -> revised into revision groups (wikihow-edit style).

    Roots only, per-chain visited set, then vandalism collapse.
    """
    pairs = filter_pairs_for_grouping(pairs)
    if not pairs:
        return []

    # last edge wins on duplicate bases (same as wikihow-edit)
    next_edge = {}
    for pair in pairs:
        next_edge[pair["base"]] = pair

    all_revised = {pair["revised"] for pair in pairs}
    roots = [pair["base"] for pair in pairs if pair["base"] not in all_revised]
    roots = list(dict.fromkeys(roots))

    groups = []
    for root in roots:
        first_edge = next_edge.get(root)
        versions = [root]
        diff_ids = [None]
        old_ids = [first_edge.get("old_id") if first_edge else None]

        current = root
        visited = {current}
        while current in next_edge:
            edge = next_edge[current]
            nxt = edge.get("revised", "")
            if not nxt or nxt in visited:
                break
            visited.add(nxt)
            versions.append(nxt)
            diff_ids.append(edge.get("diff_id"))
            old_ids.append(edge.get("old_id"))
            current = nxt

        versions, diff_ids, old_ids = remove_reversions(
            versions, diff_ids, old_ids
        )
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
        print("Run filter_article.py first, or pass another input folder.")
        return

    create_output_folder(output_folder)
    process_folder(input_folder, output_folder)


if __name__ == "__main__":
    main()
