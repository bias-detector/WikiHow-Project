# WikiHow revision groups: cognitive load report

**Edits tend to add cognitive load.**

Main step-level results use **substantive** edits only. Micro-edits (fluency / similarity ≥ 0.97 / ≤1 character change) are scored in the CSV and summarized in the appendix below.

- Pairs scored (all): **209,943** (substantive **136,824**, micro **73,119**, 34.8% micro)
- Groups analyzed: **185,867**
- Articles represented: **7,374**
- Step-level verdict: **increased**

## What this measures

- **Dependency length** — syntactic complexity. Higher = harder to parse.
- **Surprisal** — how unpredictable the wording is. Higher = harder to read.
- **Cognitive load** — whether an edit makes text harder or easier to process.

## Step-level results (adjacent versions, substantive only)

| Metric | Before edit | After edit | Change |
| --- | ---: | ---: | ---: |
| Dependency length | 2.721 | 2.770 | +0.050 |
| Surprisal | 4.581 | 4.702 | +0.121 |

### How edits affect cognitive load

| Outcome | Share of edits |
| --- | ---: |
| Increased load | 32.7% |
| Reduced load | 23.4% |
| Mixed effect | 43.5% |
| No clear change | 0.4% |

### Metric direction

- Dependency length increased: **48.6%**
- Dependency length decreased: **40.7%**
- Surprisal increased: **53.1%**
- Surprisal decreased: **44.1%**

### By edit type

| Edit type | Count | % increased load | % reduced load | Avg Δ dep len | Avg Δ surprisal |
| --- | ---: | ---: | ---: | ---: | ---: |
| deletion | 45359 | 37.7% | 19.9% | -0.072 | +0.566 |
| extension | 55776 | 29.5% | 22.5% | +0.175 | -0.164 |
| modification | 24141 | 29.3% | 27.7% | +0.014 | -0.006 |
| paraphrase | 11548 | 36.1% | 32.3% | -0.005 | +0.011 |

## Group-level results (first → last version)

**Revision groups have mixed net effects on cognitive load (first→last).**

- Groups analyzed: **185,867**
- Mean chain length: **2.13**
- Net verdict: **mixed**

| Metric | First version | Last version | Net change |
| --- | ---: | ---: | ---: |
| Dependency length | 2.819 | 2.860 | +0.041 |
| Surprisal | 4.425 | 4.490 | +0.065 |

### Net cognitive load outcomes

| Outcome | Share of groups |
| --- | ---: |
| Increased load | 32.0% |
| Reduced load | 28.5% |
| Mixed effect | 38.4% |
| No clear change | 1.0% |

### By chain length

| Chain length | Count | % increased | % reduced | Avg net Δ dep | Avg net Δ surprisal |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 versions | 166125 | 32.6% | 28.7% | +0.040 | +0.069 |
| >2 versions | 19742 | 27.1% | 27.2% | +0.050 | +0.032 |

## By revision depth

Revision depth = position of the edit within its group (0 = first edit, 1 = second, …). Substantive pairs only.

| Depth | N | % increased | % reduced | % mixed | Avg Δ dep | Avg Δ surprisal |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 122,622 | 32.6% | 23.5% | 43.5% | +0.049 | +0.120 |
| 1 | 11,787 | 33.8% | 22.4% | 43.4% | +0.053 | +0.147 |
| 2 | 1,851 | 33.5% | 22.8% | 43.4% | +0.049 | +0.051 |
| 3 | 388 | 28.6% | 27.6% | 43.0% | +0.022 | -0.030 |
| 4 | 108 | 42.6% | 21.3% | 35.2% | +0.033 | +0.047 |
| 5 | 27 | 44.4% | 22.2% | 33.3% | +0.028 | +0.144 |
| 6 | 16 | 50.0% | 31.2% | 18.8% | +0.019 | +0.017 |
| 7 | 11 | 45.5% | 27.3% | 27.3% | -0.031 | -0.097 |
| 8 | 5 | 20.0% | 40.0% | 40.0% | -0.047 | -0.091 |
| 9 | 3 | 33.3% | 0.0% | 66.7% | -0.008 | +0.208 |
| 10 | 2 | 0.0% | 100.0% | 0.0% | -0.187 | -0.364 |
| 11 | 2 | 0.0% | 50.0% | 50.0% | -0.118 | -0.060 |
| 12 | 1 | 0.0% | 0.0% | 100.0% | +0.130 | -0.122 |
| 15 | 1 | 100.0% | 0.0% | 0.0% | +0.070 | +0.258 |

See also `cognitive_by_depth.md` for full per-depth metric tables.

## Appendix: micro-edits (excluded from main step results)

These pairs are fluency-level or ≤1 character changes. Surprisal deltas here often reflect spelling familiarity rather than structural cognitive-load change.

- Micro pairs: **73,119**
- Verdict: **reduced** — Edits tend to reduce cognitive load.

| Metric | Before | After | Change |
| --- | ---: | ---: | ---: |
| Dependency length | 3.000 | 3.011 | +0.012 |
| Surprisal | 4.133 | 4.073 | -0.060 |

| Outcome | Share of micro-edits |
| --- | ---: |
| Increased load | 30.8% |
| Reduced load | 40.6% |
| Mixed effect | 25.9% |
| No clear change | 2.7% |

### Micro-edits by edit type

| Edit type | Count | % increased | % reduced | Avg Δ dep | Avg Δ surprisal |
| --- | ---: | ---: | ---: | ---: | ---: |
| deletion | 264 | 19.3% | 40.9% | -0.046 | -0.047 |
| extension | 332 | 38.9% | 16.9% | +0.051 | +0.027 |
| fluency | 70395 | 30.7% | 40.7% | +0.012 | -0.061 |
| modification | 1057 | 32.4% | 38.7% | -0.003 | -0.043 |
| paraphrase | 1071 | 37.2% | 45.5% | +0.000 | -0.076 |

## How to interpret

- If **dependency length** rises, sentences become syntactically more demanding.
- If **surprisal** rises, wording becomes less predictable for readers.
- An edit **increases cognitive load** when complexity and/or unpredictability go up.
- An edit **reduces cognitive load** when complexity and/or unpredictability go down.
- Group-level net change compares the **first** and **last** version in a chain.
- Do not treat the micro-edit appendix as primary evidence of cognitive-load change.
