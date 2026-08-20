# Pairwise BiLSTM ranker

Paper-aligned older-vs-newer ranking on `data/revision_groups/` (Anthonio et al., wikiHowToImprove §6).

## Reproduce

```bash
# Smoke
.venv/bin/python -m code.analysis.pairwise_ranker.run_all --smoke

# Demo / presentation scale
.venv/bin/python -m code.analysis.pairwise_ranker.run_all \
  --run-id 2026-08-09_seed42 \
  --max-train-pairs 40000 \
  --context-train-limit 25000 \
  --epochs 5
```

Outputs: `reports/pairwise_ranker/runs/<run_id>/summaries/report.md`  
Latest pointer: `reports/pairwise_ranker/latest.json`

## Modes

- **no_context** — encode full step text from revision groups
- **with_context** — Stanza `tokenize` prev/focus/next windows on the same step strings
