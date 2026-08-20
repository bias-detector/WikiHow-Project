"""Scan flatten_article JSON files for wiki/WikiHow markup patterns."""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
FOLDER = BASE_DIR / "data" / "flatten_article"
MAX_EX = 3


def main():
    files = sorted(FOLDER.glob("*.json"))
    print(f"Files: {len(files)}")

    patterns = {
        "hash_step (#)": re.compile(r"(?m)^#+[^*\n]"),
        "hash_bullet (#*)": re.compile(r"(?m)^#+\*"),
        "bullet (*)": re.compile(r"(?m)^\*[^*\n]"),
        "double_hash (##)": re.compile(r"(?m)^##"),
        "triple_hash (###)": re.compile(r"(?m)^###"),
        "colon_indent (:)": re.compile(r"(?m)^:+"),
        "semicolon_indent (;)": re.compile(r"(?m)^;+"),
        "wiki_header (==...==)": re.compile(r"={2,}[^=].*?={2,}"),
        "wiki_header_=== ": re.compile(r"(?<!=)===[^=].*?===(?!=)"),
        "wiki_header_====": re.compile(r"====[^=].*?===="),
        "internal_link [[...]]": re.compile(r"\[\[[^\]]+\]\]"),
        "image_link [[Image:]]": re.compile(r"\[\[Image:[^\]]*\]\]", re.I),
        "file_link [[File:]]": re.compile(r"\[\[File:[^\]]*\]\]", re.I),
        "media_link [[Media:]]": re.compile(r"\[\[Media:[^\]]*\]\]", re.I),
        "category [[Category:]]": re.compile(r"\[\[Category:[^\]]*\]\]", re.I),
        "external_link [http...]": re.compile(r"\[https?://[^\]]+\]"),
        "bare_url http(s)": re.compile(r"https?://\S+"),
        "ref_tag <ref>..</ref>": re.compile(r"<ref\b[^>]*>.*?</ref>", re.I | re.S),
        "ref_selfclose <ref/>": re.compile(r"<ref\b[^/]*/>", re.I),
        "references_tag": re.compile(r"<references\b[^>]*/?>", re.I),
        "template {{...}}": re.compile(r"\{\{[^{}]+\}\}"),
        "html_div": re.compile(r"<div\b[^>]*>", re.I),
        "html_span": re.compile(r"<span\b[^>]*>", re.I),
        "html_br": re.compile(r"<br\s*/?>", re.I),
        "html_any_tag": re.compile(r"</?[a-zA-Z][^>]*>"),
        "bold '''": re.compile(r"'''[^']+'''"),
        "italic ''": re.compile(r"(?<!')''[^']+''(?!')"),
        "bold_italic '''''": re.compile(r"'''''.+?'''''"),
        "underline <u>": re.compile(r"<u\b[^>]*>.*?</u>", re.I | re.S),
        "strike <s>/<strike>": re.compile(r"<(s|strike)\b[^>]*>.*?</\1>", re.I | re.S),
        "magic __TOC__/__NOTOC__": re.compile(r"__[A-Z]+__"),
        "pipe_table {|": re.compile(r"\{\|"),
        "html_comment": re.compile(r"<!--.*?-->", re.S),
        "html_entity": re.compile(r"&(?:nbsp|amp|lt|gt|quot|#\d+|[a-z]+);", re.I),
        "redirect #REDIRECT": re.compile(r"#REDIRECT\b", re.I),
        "signature ~~~~": re.compile(r"~{3,5}"),
        "nowrap_template": re.compile(r"\{\{\s*nowrap", re.I),
        "video_tag": re.compile(r"\{\{\s*(?:whvid|video|EmbedVideo)", re.I),
        "math_tag": re.compile(r"<math\b", re.I),
        "code_tag": re.compile(r"<(?:code|pre|syntaxhighlight)\b", re.I),
        "gallery": re.compile(r"<gallery\b", re.I),
        "bullet_double (**)": re.compile(r"(?m)^\*\*"),
        "definition_list (; :)": re.compile(r"(?m)^;[^\n]+:"),
    }

    pattern_counts = Counter()
    pattern_articles = defaultdict(set)
    examples = defaultdict(list)
    template_names = Counter()
    link_prefixes = Counter()
    html_tags = Counter()
    hash_variants = Counter()
    header_examples = []
    image_examples = []
    ref_examples = []

    pair_count = 0
    article_count = 0

    for i, fp in enumerate(files):
        try:
            with open(fp, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        article_count += 1
        title = data.get("article_title", fp.stem)
        pairs = data.get("pairs") or []
        article_hits = set()

        for p in pairs:
            pair_count += 1
            for key in ("base", "revised"):
                text = p.get(key) or ""
                if not text:
                    continue

                for name, rx in patterns.items():
                    m = rx.search(text)
                    if not m:
                        continue
                    pattern_counts[name] += 1
                    article_hits.add(name)
                    if len(examples[name]) < MAX_EX:
                        examples[name].append(m.group(0)[:160].replace("\n", " "))

                for m in re.finditer(r"\{\{\s*([^\|{\}]+)", text):
                    name = m.group(1).strip().split("\n")[0][:80]
                    if name:
                        template_names[name] += 1

                for m in re.finditer(r"\[\[([^\]]+)\]\]", text):
                    inner = m.group(1)
                    head = inner.split("|")[0]
                    if ":" in head:
                        link_prefixes[head.split(":")[0].strip()] += 1
                    else:
                        link_prefixes["(article link)"] += 1

                for m in re.finditer(r"</?([a-zA-Z][a-zA-Z0-9]*)\b[^>]*>", text):
                    html_tags[m.group(1).lower()] += 1

                for m in re.finditer(r"(?m)^([#*;:=]+)(.*)$", text):
                    marker = m.group(1)
                    hash_variants[marker] += 1
                    k = f"line_marker:{marker}"
                    if len(examples[k]) < 2:
                        examples[k].append((marker + m.group(2)[:100]).replace("\n", " "))

                for m in re.finditer(r"={2,}[^=\n].*?={2,}", text):
                    if len(header_examples) < 20:
                        header_examples.append(m.group(0)[:120])

                for m in re.finditer(r"\[\[(?:Image|File):[^\]]*\]\]", text, re.I):
                    if len(image_examples) < 20:
                        image_examples.append(m.group(0)[:160])

                for m in re.finditer(r"<ref\b[^>]*>.*?</ref>|<ref\b[^/]*/>", text, re.I | re.S):
                    if len(ref_examples) < 12:
                        ref_examples.append(m.group(0)[:160].replace("\n", " "))

        for name in article_hits:
            pattern_articles[name].add(title)

        if i and i % 1000 == 0:
            print(f"  processed {i}/{len(files)}...")

    print("\n=== SUMMARY ===")
    print(f"Articles: {article_count}")
    print(f"Pairs (edit units): {pair_count}")
    print(f"Texts scanned (base+revised): ~{pair_count * 2}")

    print("\n=== PATTERN FREQUENCY ===")
    print("(count = how many base/revised strings contain the pattern at least once)")
    for name, c in pattern_counts.most_common():
        arts = len(pattern_articles[name])
        print(f"{c:8d} texts | {arts:5d} articles | {name}")

    print("\n=== LINE-START MARKERS ===")
    for marker, c in hash_variants.most_common(50):
        print(f"{c:8d}  {marker!r}")
        for ex in examples.get(f"line_marker:{marker}", [])[:1]:
            print(f"           ex: {ex}")

    print("\n=== TOP TEMPLATE NAMES ===")
    for name, c in template_names.most_common(50):
        print(f"{c:8d}  {{{{{name}}}}}")

    print("\n=== LINK PREFIXES ([[X:...]]) ===")
    for name, c in link_prefixes.most_common(40):
        print(f"{c:8d}  {name}")

    print("\n=== HTML TAGS ===")
    for name, c in html_tags.most_common(50):
        print(f"{c:8d}  <{name}>")

    print("\n=== HEADER EXAMPLES ===")
    for h in header_examples[:15]:
        print(" ", h)

    print("\n=== IMAGE/FILE EXAMPLES ===")
    for h in image_examples[:15]:
        print(" ", h)

    print("\n=== REF EXAMPLES ===")
    for h in ref_examples[:12]:
        print(" ", h)

    print("\n=== KEY PATTERN EXAMPLES ===")
    for name in [
        "hash_step (#)",
        "hash_bullet (#*)",
        "bullet (*)",
        "wiki_header (==...==)",
        "internal_link [[...]]",
        "image_link [[Image:]]",
        "file_link [[File:]]",
        "ref_tag <ref>..</ref>",
        "template {{...}}",
        "bold '''",
        "html_div",
        "magic __TOC__/__NOTOC__",
        "html_comment",
        "pipe_table {|",
        "video_tag",
        "gallery",
    ]:
        print(f"\n-- {name} --")
        for ex in examples.get(name, []):
            print(" ", ex)


if __name__ == "__main__":
    main()
