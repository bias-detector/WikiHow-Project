import gzip
import json
import os

# paths relative to this script
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUT_FILE = os.path.join(BASE_DIR, "data", "edit_history copy.jsonl.gz")
INPUT_FILE_FALLBACK = os.path.join(BASE_DIR, "data", "edit_history copy.jsonl")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "data", "flatten_article")


def create_output_folder(folder_path):
    """Create the output folder if it does not already exist."""
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)


def make_filename(article_title):
    """Convert article title into a safe .json filename."""
    # replace characters that can cause problems in file names
    unsafe = ['<', '>', ':', '"', '/', '\\', '|', '?', '*']
    name = article_title.strip()
    for char in unsafe:
        name = name.replace(char, "_")
    return name + ".json"


def save_article(article, output_folder):
    """Save one article dict as a pretty-printed JSON file."""
    title = article.get("article_title")
    if not title:
        return False

    file_path = os.path.join(output_folder, make_filename(title))
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(article, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return True


def _open_text(path):
    """Open a plain or gzip-compressed text file for reading."""
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def process_jsonl(input_file, output_folder):
    """Read the JSONL file and dump each line as its own JSON file."""
    written = 0
    skipped = 0

    with _open_text(input_file) as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if line == "":
                continue

            try:
                article = json.loads(line)
            except json.JSONDecodeError:
                print(f"Skipping line {line_number}: could not parse JSON")
                skipped += 1
                continue

            saved = save_article(article, output_folder)
            if saved:
                written += 1
                if written % 100 == 0:
                    print(f"Wrote {written} articles...")
            else:
                print(f"Skipping line {line_number}: missing article_title")
                skipped += 1

    print(f"Done. Wrote {written} files to {output_folder}")
    print(f"Skipped {skipped} lines.")


def main():
    input_file = INPUT_FILE if os.path.isfile(INPUT_FILE) else INPUT_FILE_FALLBACK
    if not os.path.isfile(input_file):
        print(f"Input file not found: {INPUT_FILE} (or {INPUT_FILE_FALLBACK})")
        return

    create_output_folder(OUTPUT_FOLDER)
    process_jsonl(input_file, OUTPUT_FOLDER)


if __name__ == "__main__":
    main()
