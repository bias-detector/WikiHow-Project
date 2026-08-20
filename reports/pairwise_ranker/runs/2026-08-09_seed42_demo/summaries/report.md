# Pairwise BiLSTM ranker (`2026-08-09_seed42_demo`)

Task: identify which of two adjacent revision-group versions is newer (wikiHowToImprove pairwise ranking).

- Articles: **7571** (train/dev/test articles: 6056/757/758)
- Seed: `42`
- Max train pairs: `15000`

## Test accuracy

| Mode | N | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| no_context | 20371 | 12327 | 60.5% |
| with_context | 20371 | 12314 | 60.4% |

## no_context by depth

| Depth | n | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| 1 | 16245 | 9967 | 61.4% |
| 2 | 3200 | 1873 | 58.5% |
| 3 | 696 | 366 | 52.6% |
| 4 | 144 | 78 | 54.2% |
| 5+ | 86 | 43 | 50.0% |

## with_context by depth

| Depth | n | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| 1 | 16245 | 9979 | 61.4% |
| 2 | 3200 | 1826 | 57.1% |
| 3 | 696 | 379 | 54.5% |
| 4 | 144 | 81 | 56.2% |
| 5+ | 86 | 49 | 57.0% |

## Context effect

- Δ accuracy (with − no): **-0.1** points

## Paper reference (wikiHowToImprove Table 8)

| Model | Accuracy |
| --- | ---: |
| Naive Bayes | 60.80% |
| BiLSTM Classification | 67.31% |
| BiLSTM Pairwise Ranking | 74.50% |

