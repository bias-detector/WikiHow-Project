# Pairwise BiLSTM ranker (`2026-08-09_seed42`)

Task: identify which of two adjacent revision-group versions is newer (wikiHowToImprove pairwise ranking).

- Articles: **7571** (train/dev/test articles: 6056/757/758)
- Seed: `42`
- Max train pairs: `40000`

## Test accuracy

| Mode | N | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| no_context | 20371 | 12611 | 61.9% |
| with_context | 20371 | 12701 | 62.3% |

## no_context by depth

| Depth | n | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| 1 | 16245 | 10205 | 62.8% |
| 2 | 3200 | 1913 | 59.8% |
| 3 | 696 | 373 | 53.6% |
| 4 | 144 | 78 | 54.2% |
| 5+ | 86 | 42 | 48.8% |

## with_context by depth

| Depth | n | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| 1 | 16245 | 10297 | 63.4% |
| 2 | 3200 | 1875 | 58.6% |
| 3 | 696 | 394 | 56.6% |
| 4 | 144 | 87 | 60.4% |
| 5+ | 86 | 48 | 55.8% |

## Context effect

- Δ accuracy (with − no): **+0.4** points

## Paper reference (wikiHowToImprove Table 8)

| Model | Accuracy |
| --- | ---: |
| Naive Bayes | 60.80% |
| BiLSTM Classification | 67.31% |
| BiLSTM Pairwise Ranking | 74.50% |

