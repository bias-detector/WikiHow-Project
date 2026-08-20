# Pairwise BiLSTM ranker (`smoke_seed42`)

Task: identify which of two adjacent revision-group versions is newer (wikiHowToImprove pairwise ranking).

- Articles: **7571** (train/dev/test articles: 6056/757/758)
- Seed: `42`
- Max train pairs: `2000`

## Test accuracy

| Mode | N | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| no_context | 20371 | 11501 | 56.5% |
| with_context | 500 | 255 | 51.0% |

## no_context by depth

| Depth | n | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| 1 | 16245 | 9376 | 57.7% |
| 2 | 3200 | 1650 | 51.6% |
| 3 | 696 | 350 | 50.3% |
| 4 | 144 | 75 | 52.1% |
| 5+ | 86 | 50 | 58.1% |

## with_context by depth

| Depth | n | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| 1 | 386 | 191 | 49.5% |
| 2 | 84 | 47 | 56.0% |
| 3 | 18 | 9 | 50.0% |
| 4 | 12 | 8 | 66.7% |

## Context effect

- Δ accuracy (with − no): **-5.5** points

## Paper reference (wikiHowToImprove Table 8)

| Model | Accuracy |
| --- | ---: |
| Naive Bayes | 60.80% |
| BiLSTM Classification | 67.31% |
| BiLSTM Pairwise Ranking | 74.50% |

