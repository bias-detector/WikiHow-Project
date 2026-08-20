"""
Visualize spaCy dependency trees for one adjacent edit in revision_groups.

Examples:
  python code/analysis/visualize_dependency.py 00s-Music-Quiz
  python code/analysis/visualize_dependency.py 00s-Music-Quiz --group 0 --step 0
  python code/analysis/visualize_dependency.py 00s-Music-Quiz --html
  python code/analysis/visualize_dependency.py 00s-Music-Quiz --list
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import spacy
from spacy import displacy

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = BASE_DIR / "data" / "revision_groups"
DEFAULT_OUT = BASE_DIR / "reports" / "cognitive"


def resolve_article_path(article: str, input_dir: Path) -> Path:
    path = Path(article)
    if path.is_file():
        return path
    candidate = input_dir / f"{article}.json"
    if candidate.is_file():
        return candidate
    # Allow title stem without worrying about exact casing of path argument.
    matches = sorted(input_dir.glob(f"{article}.json"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(
        f"Article not found: {article!r} (looked in {input_dir})"
    )


def mean_dependency_length(doc) -> float:
    distances = [abs(token.i - token.head.i) for token in doc if token.dep_ != "ROOT"]
    if not distances:
        return 0.0
    return sum(distances) / len(distances)


def print_tree(label: str, text: str, doc) -> None:
    print(f"\n{'=' * 72}")
    print(f"{label}")
    print(f"{'=' * 72}")
    print(text)
    print(f"\nmean dependency length: {mean_dependency_length(doc):.3f}\n")
    for sent_i, sent in enumerate(doc.sents, start=1):
        print(f"--- sentence {sent_i} ---")
        for token in sent:
            if token.dep_ == "ROOT":
                print(f"  {token.text:<20} ROOT")
            else:
                dist = abs(token.i - token.head.i)
                print(
                    f"  {token.text:<20} --{token.dep_}--> "
                    f"{token.head.text:<20} (len={dist})"
                )
        print()


def list_groups(article: dict) -> None:
    title = article.get("article_title", "?")
    groups = article.get("groups") or []
    print(f"Article: {title}")
    print(f"Groups: {len(groups)}\n")
    for g_i, group in enumerate(groups):
        versions = group.get("versions") or []
        n_steps = max(0, len(versions) - 1)
        preview = (versions[0][:80] + "…") if versions and len(versions[0]) > 80 else (
            versions[0] if versions else ""
        )
        print(f"  [{g_i}] versions={len(versions)} steps={n_steps}  {preview!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "article",
        help="Article title stem (e.g. 00s-Music-Quiz) or path to a JSON file.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT,
        help="Folder of revision_groups JSON files.",
    )
    parser.add_argument("--group", type=int, default=0, help="Group index (0-based).")
    parser.add_argument(
        "--step",
        type=int,
        default=0,
        help="Adjacent pair index: versions[step] -> versions[step+1].",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List groups/steps for the article and exit.",
    )
    parser.add_argument(
        "--html",
        action="store_true",
        help="Also write a side-by-side displaCy HTML file.",
    )
    parser.add_argument(
        "--output-html",
        type=Path,
        default=None,
        help="HTML output path (default: reports/cognitive/<article>_dep.html).",
    )
    parser.add_argument(
        "--spacy-model",
        default="en_core_web_sm",
        help="spaCy model name (same family as cognitive_metrics).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    path = resolve_article_path(args.article, args.input_dir)
    article = json.loads(path.read_text(encoding="utf-8"))
    groups = article.get("groups") or []

    if args.list:
        list_groups(article)
        return

    if not groups:
        raise SystemExit(f"No groups in {path}")
    if args.group < 0 or args.group >= len(groups):
        raise SystemExit(
            f"--group {args.group} out of range (0..{len(groups) - 1}). "
            f"Use --list to inspect."
        )

    versions = groups[args.group].get("versions") or []
    if args.step < 0 or args.step + 1 >= len(versions):
        raise SystemExit(
            f"--step {args.step} out of range for group {args.group} "
            f"(need versions[step] and versions[step+1]; "
            f"len(versions)={len(versions)}). Use --list to inspect."
        )

    base = versions[args.step]
    revised = versions[args.step + 1]
    title = article.get("article_title") or path.stem

    print(f"Article: {title}")
    print(f"File:    {path.name}")
    print(f"Pair:    group={args.group} step={args.step}")
    print(f"diff_id: {(groups[args.group].get('diff_ids') or [None] * (args.step + 2))[args.step + 1]}")

    nlp = spacy.load(args.spacy_model)
    base_doc = nlp(base)
    revised_doc = nlp(revised)

    print_tree("BASE", base, base_doc)
    print_tree("REVISED", revised, revised_doc)

    delta = mean_dependency_length(revised_doc) - mean_dependency_length(base_doc)
    print(f"Δ mean dependency length: {delta:+.3f}")

    if args.html:
        out = args.output_html or (
            DEFAULT_OUT / f"{path.stem}_g{args.group}_s{args.step}_dep.html"
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        html = displacy.render(
            [base_doc, revised_doc],
            style="dep",
            page=True,
            options={"compact": True, "bg": "#ffffff"},
        )
        # Label the two diagrams in the HTML title area.
        banner = (
            f"<h2>{title} — group {args.group}, step {args.step}</h2>"
            f"<p><b>Base</b> then <b>Revised</b> (spaCy displaCy).</p>"
        )
        if "<body>" in html:
            html = html.replace("<body>", f"<body>{banner}", 1)
        else:
            html = banner + html
        out.write_text(html, encoding="utf-8")
        print(f"\nWrote HTML: {out}")


if __name__ == "__main__":
    main()
