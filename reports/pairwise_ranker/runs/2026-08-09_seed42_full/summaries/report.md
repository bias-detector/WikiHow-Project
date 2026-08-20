# Pairwise BiLSTM ranker (`2026-08-09_seed42_full`)

Task: identify which of two adjacent revision-group versions is newer (wikiHowToImprove pairwise ranking).

- Articles: **7571** (train/dev/test articles: 6056/757/758)
- Seed: `42`
- Max train pairs: `None`

## Test accuracy

| Mode | N | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| no_context | 20371 | 13107 | 64.3% |
| with_context | 20371 | 13343 | 65.5% |

## no_context by depth

| Depth | n | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| 1 | 16245 | 10643 | 65.5% |
| 2 | 3200 | 1947 | 60.8% |
| 3 | 696 | 391 | 56.2% |
| 4 | 144 | 84 | 58.3% |
| 5+ | 86 | 42 | 48.8% |

## with_context by depth

| Depth | n | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| 1 | 16245 | 10762 | 66.2% |
| 2 | 3200 | 2009 | 62.8% |
| 3 | 696 | 436 | 62.6% |
| 4 | 144 | 90 | 62.5% |
| 5+ | 86 | 46 | 53.5% |

## Context effect

- Δ accuracy (with − no): **+1.2** points

## Paper reference (wikiHowToImprove Table 8)

| Model | Accuracy |
| --- | ---: |
| Naive Bayes | 60.80% |
| BiLSTM Classification | 67.31% |
| BiLSTM Pairwise Ranking | 74.50% |

