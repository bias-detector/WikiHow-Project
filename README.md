# wikihow-text-analysis

Filter wikiHow edit pairs and build revision groups for cognitive-load analysis.

## Pipeline

Run stages in order from the repo root:

| Step | Script | Input | Output |
| ---: | --- | --- | --- |
| 1 | `code/pipeline/flatten_article.py` | `data/edit_history copy.jsonl.gz` | `data/flatten_article/` |
| 2 | `code/pipeline/filter_markup.py` | `data/flatten_article/` | `data/filtered_article/` |
| 3 | `code/pipeline/filter_no_operation.py` | `data/filtered_article/` | `data/no_operation/` (+ `data/discarded/no_operation/`) |
| 4 | `code/pipeline/filter_vandalism.py` | `data/no_operation/` | `data/vandal_free/` (+ `data/discarded/vandalised/`) |
| 5 | `code/pipeline/filter_low_bleu.py` | `data/vandal_free/` | `data/bleu_filtered/` (+ `data/discarded/low_bleu/`) |
| 6 | `code/pipeline/filter_junk.py` | `data/bleu_filtered/` | `data/junk_free/` (+ `data/discarded/junk/`) |
| 7 | `code/pipeline/construct_revision_groups.py` | `data/junk_free/` | `data/revision_groups/` |

Shared BLEU helper: `code/bleu_utils.py`.

## Analysis

| Script | Default input | Default output |
| --- | --- | --- |
| `code/analysis/analyze_markup.py` | `data/flatten_article/` | stdout |
| `code/analysis/analyze_pair_bleu.py` | `data/vandal_free/` | `reports/pair_bleu/` |
| `code/analysis/cognitive_metrics.py` | `data/revision_groups/` | `reports/cognitive/` |
| `code/analysis/pairwise_ranker/run_all.py` | `data/revision_groups/` | `reports/pairwise_ranker/` |

Example:

```bash
python code/analysis/cognitive_metrics.py
# Rebuild reports from existing scored CSVs (tags micro-edits; main stats = substantive only)
python code/analysis/cognitive_metrics.py --resummarize-from-csv
python code/analysis/analyze_pair_bleu.py --csv

# BiLSTM pairwise ranker (no_context + Stanza with_context)
.venv/bin/python -m code.analysis.pairwise_ranker.run_all --smoke
.venv/bin/python -m code.analysis.pairwise_ranker.run_all --max-train-pairs 80000
```

## Layout

```text
code/
  pipeline/           # filter chain + grouping
  analysis/           # diagnostics + cognitive metrics + pairwise_ranker
  bleu_utils.py       # shared BLEU helper
data/                 # corpus intermediates + final revision_groups
  discarded/          # pairs dropped by each filter (audit)
reports/              # analysis outputs (not corpus)
  cognitive/
  pairwise_ranker/
  pair_bleu/
  probes/english/
  archive/pipeline_v1/
```

Large files (`edit_history`, some report CSVs/jsonl) are stored as `.gz` so they stay under GitHub's 100MB limit. `flatten_article.py` reads the gzipped history directly; gunzip the report archives if a tool expects the plain `.csv` / `.jsonl` name.
