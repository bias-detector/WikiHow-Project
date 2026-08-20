# Pipeline funnel & cognitive metrics

## Pipeline: articles and sentence pairs at each stage

| Stage | Articles | Groups | Sentence pairs | Notes |
| --- | ---: | ---: | ---: | --- |
| 1. Flattened (`flatten_article`) | 7,955 | — | 1,200,002 | Raw cleaned pairs per article |
| 2. Filtered (`filtered_article`) | 7,861 | — | 1,075,372 | English / quality filter (89.6% of pairs kept) |
| 3. Revision groups (`revision_groups`) | 7,607 | 283,489 | 350,749 | Chained base→revised (32.6% of filtered pairs) |
| 4. Similarity filter (`revision_groups_similar`) | 7,261 | 103,148 | 111,191 | BLEU 0.3–0.9 (31.7% of group pairs) |
| 5. Cognitive analysis | 7,261 | 103,148 | 111,191 | Full run on stage 4 |

**End-to-end pair retention:** 1,200,002 → 111,191 (**9.3%** of flattened pairs).

## Other cognitive metrics (full run)

### Overall

| Metric | Before | After | Δ |
| --- | ---: | ---: | ---: |
| Dependency length | 2.930 | 3.019 | +0.090 |
| Surprisal | 4.254 | 4.245 | −0.009 |
| Mean token Δ (whitespace) | — | — | +2.523 |
| Mean similarity ratio | — | — | 0.804 |

### Cognitive load outcomes

| Outcome | Count | Share |
| --- | ---: | ---: |
| Increased | 33,638 | 30.3% |
| Reduced | 30,829 | 27.7% |
| Mixed | 46,252 | 41.6% |
| Unchanged | 472 | 0.4% |

### By edit type

| Edit type | Count | Share |
| --- | ---: | ---: |
| extension | 43,664 | 39.3% |
| deletion | 26,936 | 24.2% |
| fluency | 19,870 | 17.9% |
| modification | 13,385 | 12.0% |
| paraphrase | 7,336 | 6.6% |

### Dependency length & surprisal by revision depth

| Depth | N | Dep before→after | Δ dep | Surp before→after | Δ surp |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 103,148 | 2.934 → 3.025 | +0.092 | 4.248 → 4.234 | -0.014 |
| 1 | 7,290 | 2.880 → 2.946 | +0.066 | 4.328 → 4.371 | +0.043 |
| 2 | 651 | 2.866 → 2.903 | +0.037 | 4.421 → 4.504 | +0.083 |
| 3 | 75 | 2.843 → 2.863 | +0.019 | 4.471 → 4.441 | -0.030 |
| 4 | 15 | 2.835 → 2.870 | +0.036 | 4.891 → 5.035 | +0.144 |
| 5 | 7 | 3.118 → 3.246 | +0.128 | 4.622 → 4.575 | -0.047 |
| 6 | 3 | 2.487 → 2.630 | +0.143 | 4.127 → 4.186 | +0.060 |
| 7 | 2 | 2.676 → 2.737 | +0.061 | 4.223 → 4.177 | -0.045 |

### Chain-length distribution (similarity-filtered groups)

| Chain length | Groups |
| ---: | ---: |
| 2 | 95,858 |
| 3 | 6,639 |
| 4 | 576 |
| 5 | 60 |
| 6 | 8 |
| 7 | 4 |
| 9 | 2 |
| 8 | 1 |
