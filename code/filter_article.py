import json
import os
import re
import tempfile

# NLTK 3.10+ blocks imports of packages that live under cwd (inisec). With a
# project-local .venv that incorrectly blocks regex/defusedxml. Import from a
# temp directory so running from the project root works.
def _import_nltk():
    previous = os.getcwd()
    os.chdir(tempfile.gettempdir())
    try:
        import nltk
        from nltk.tokenize import word_tokenize
    finally:
        os.chdir(previous)
    return nltk, word_tokenize


nltk, word_tokenize = _import_nltk()

# paths relative to this script
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_FOLDER = os.path.join(BASE_DIR, "data", "flatten_article")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "data", "filtered_article")

# Local NLTK data (words corpus + punkt tokenizer) so the filter can run offline.
NLTK_DATA_DIR = os.path.join(BASE_DIR, "nltk_data")
ENGLISH_THRESHOLD = 0.25

_WORD_TOKEN_RE = re.compile(r"[A-Za-z]")
_ENGLISH_WORDS: set[str] | None = None
_NLTK_READY = False


def _ensure_nltk_data():
    """Point NLTK at the project data dir; download words/punkt if missing."""
    global _NLTK_READY
    if _NLTK_READY:
        return

    os.makedirs(NLTK_DATA_DIR, exist_ok=True)
    if NLTK_DATA_DIR not in nltk.data.path:
        nltk.data.path.insert(0, NLTK_DATA_DIR)

    resources = (
        ("corpora/words", "words"),
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
    )
    for resource_path, download_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(download_name, download_dir=NLTK_DATA_DIR, quiet=True)

    _NLTK_READY = True


def _english_wordset() -> set[str]:
    global _ENGLISH_WORDS
    if _ENGLISH_WORDS is None:
        _ensure_nltk_data()
        from nltk.corpus import words

        _ENGLISH_WORDS = {w.lower() for w in words.words()}
    return _ENGLISH_WORDS


def is_english_word(token: str) -> bool:
    """Return True if token is in the English word list."""
    token = token.strip("'\u2019")
    if not token:
        return False
    return token.lower() in _english_wordset()


def english_token_ratio(text: str) -> float:
    """Proportion of alphabetic tokens that are valid English words."""
    _ensure_nltk_data()
    if not text or not str(text).strip():
        return 0.0

    tokens = word_tokenize(text)
    word_tokens = [t for t in tokens if _WORD_TOKEN_RE.search(t)]
    if not word_tokens:
        return 0.0
    english = sum(1 for t in word_tokens if is_english_word(t))
    return english / len(word_tokens)


def create_output_folder(folder_path):
    """Create the output folder if it does not already exist."""
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)


def remove_xml_and_wiki_tags(text):
    """Remove XML/HTML tags and common wiki markup from text."""
    # remove citation blocks completely, including the text inside
    text = re.sub(r"<ref[^>]*>.*?</ref>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<ref[^>]*/\s*>", " ", text, flags=re.IGNORECASE)

    # remove remaining XML/HTML tags, but keep the words between them
    text = re.sub(r"<[^>]+>", " ", text)

    # remove wiki links / images / categories like [[Image:...]] or [[Category:...]]
    text = re.sub(r"\[\[[^\]]*\]\]", " ", text)

    # remove template markup like {{fa}}
    text = re.sub(r"\{\{[^}]*\}\}", " ", text)

    # remove wiki bold/italic markers
    text = text.replace("'''", " ")
    text = text.replace("''", " ")

    # remove heading markers like == Steps ==
    text = text.replace("==", " ")

    return text


def strip_special_edges(text):
    """Remove leading and trailing special characters, keep letters/numbers."""
    # also clean leftover step markers and bullets in the middle of edges
    text = text.strip()
    text = re.sub(r"^[^A-Za-z0-9]+", "", text)
    text = re.sub(r"[^A-Za-z0-9.!?\"')\]]+$", "", text)
    return text.strip()


def clean_text(text):
    """Return clean English text from a base/revised string."""
    if text is None:
        return ""

    text = str(text)
    text = remove_xml_and_wiki_tags(text)

    # collapse spaces and newlines
    text = re.sub(r"\s+", " ", text)
    text = strip_special_edges(text)

    return text


def filter_pairs(pairs):
    """Clean base/revised; drop empty or low-English pairs."""
    cleaned_pairs = []

    for pair in pairs:
        base = clean_text(pair.get("base", ""))
        revised = clean_text(pair.get("revised", ""))

        # skip if both sides have no useful text left
        if base == "" and revised == "":
            continue

        # drop pairs with too few English word tokens on either side
        if (
            english_token_ratio(base) < ENGLISH_THRESHOLD
            or english_token_ratio(revised) < ENGLISH_THRESHOLD
        ):
            continue

        cleaned_pair = {
            "base": base,
            "revised": revised,
            "diff_id": pair.get("diff_id"),
            "old_id": pair.get("old_id"),
        }
        cleaned_pairs.append(cleaned_pair)

    return cleaned_pairs


def filter_article(article):
    """Return a copy of the article with cleaned pairs."""
    return {
        "article_title": article.get("article_title"),
        "start_year": article.get("start_year"),
        "end_year": article.get("end_year"),
        "pairs": filter_pairs(article.get("pairs", [])),
    }


def make_filename(article_title):
    """Convert article title into a safe .json filename."""
    # replace characters that can cause problems in file names
    unsafe = ['<', '>', ':', '"', '/', '\\', '|', '?', '*']
    name = article_title.strip()
    for char in unsafe:
        name = name.replace(char, "_")
    return name + ".json"


def save_article(article, output_folder):
    """Save one filtered article as a pretty-printed JSON file."""
    title = article.get("article_title")
    if not title:
        return False

    file_path = os.path.join(output_folder, make_filename(title))
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(article, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return True


def process_folder(input_folder, output_folder):
    """Read each JSON in flatten_article and write a filtered version."""
    files = [name for name in os.listdir(input_folder) if name.endswith(".json")]
    written = 0
    skipped = 0

    for index, file_name in enumerate(files, start=1):
        input_path = os.path.join(input_folder, file_name)

        try:
            with open(input_path, "r", encoding="utf-8") as f:
                article = json.load(f)
        except (json.JSONDecodeError, OSError):
            print(f"Skipping {file_name}: could not read JSON")
            skipped += 1
            continue

        filtered = filter_article(article)

        # skip articles that have no usable pairs left
        if len(filtered["pairs"]) == 0:
            skipped += 1
            continue

        if save_article(filtered, output_folder):
            written += 1
            if written % 100 == 0:
                print(f"Wrote {written} articles...")
        else:
            skipped += 1

    print(f"Done. Wrote {written} files to {output_folder}")
    print(f"Skipped {skipped} files.")


def main():
    if not os.path.isdir(INPUT_FOLDER):
        print(f"Input folder not found: {INPUT_FOLDER}")
        return

    _ensure_nltk_data()
    create_output_folder(OUTPUT_FOLDER)
    process_folder(INPUT_FOLDER, OUTPUT_FOLDER)


if __name__ == "__main__":
    main()
