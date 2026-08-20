# LLM edit-type classification

Archived local-LLM labeling of wikiHow revision pairs (paper taxonomy), with optional Stanza sentence context.

The classifier scripts have been removed from `code/`; results below are kept for reference.

## Layout

```text
reports/llm_edit_type/
  latest.json                 # pointer to active run
  runs/<run_id>/
    meta.json
    sample_pairs.jsonl        # frozen depth-stratified sample
    cache/{no_context,with_context}.jsonl
    predictions/{no_context,with_context}.jsonl
    summaries/report.md
```

## Labels (edit type)

`spelling_grammar` | `paraphrase` | `info_deletion` | `info_modification_insertion` | `other`

## Identify revised (paper-style binary task)

Which of two shuffled texts is the newer/revised version?
Runs compared **no_context** vs **with_context** and reported the Δ.

Outputs under `runs/<id>/summaries/`:
- `identify_revised_no_context_summary.json` / `_by_depth.png`
- `identify_revised_with_context_summary.json` / `_by_depth.png`
- `identify_revised_context_effect.md` / `.json` / `_by_depth.png`
