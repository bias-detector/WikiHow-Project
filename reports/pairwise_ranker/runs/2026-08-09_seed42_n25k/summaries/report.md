# Pairwise BiLSTM ranker (`2026-08-09_seed42_n25k`)

Task: identify which of two adjacent revision-group versions is newer (wikiHowToImprove pairwise ranking).

- Articles: **7571** (train/dev/test articles: 6056/757/758)
- Seed: `42`
- Max train pairs: `25000`

## Test accuracy

| Mode | N | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| no_context | 20371 | 13229 | 64.9% |
| with_context | 20371 | 13036 | 64.0% |

## no_context by depth

| Depth | n | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| 1 | 16245 | 10662 | 65.6% |
| 2 | 3200 | 2003 | 62.6% |
| 3 | 696 | 435 | 62.5% |
| 4 | 144 | 82 | 56.9% |
| 5+ | 86 | 47 | 54.7% |

## with_context by depth

| Depth | n | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| 1 | 16245 | 10535 | 64.9% |
| 2 | 3200 | 1946 | 60.8% |
| 3 | 696 | 408 | 58.6% |
| 4 | 144 | 94 | 65.3% |
| 5+ | 86 | 53 | 61.6% |

## Context effect

- Δ accuracy (with − no): **-0.9** points

## Paper reference (wikiHowToImprove Table 8)

| Model | Accuracy |
| --- | ---: |
| Naive Bayes | 60.80% |
| BiLSTM Classification | 67.31% |
| BiLSTM Pairwise Ranking | 74.50% |

