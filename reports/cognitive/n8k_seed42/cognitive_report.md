# WikiHow revision groups: cognitive load report

**Edits have mixed effects on cognitive load.**

- Pairs analyzed: **8,000**
- Groups analyzed: **7,976**
- Articles represented: **7,571**
- Step-level verdict: **mixed**

## What this measures

- **Dependency length** — syntactic complexity. Higher = harder to parse.
- **Surprisal** — how unpredictable the wording is. Higher = harder to read.
- **Cognitive load** — whether an edit makes text harder or easier to process.

## Step-level results (adjacent versions)

| Metric | Before edit | After edit | Change |
| --- | ---: | ---: | ---: |
| Dependency length | 2.787 | 2.814 | +0.027 |
| Surprisal | 4.389 | 4.450 | +0.061 |

### How edits affect cognitive load

| Outcome | Share of edits |
| --- | ---: |
| Increased load | 33.2% |
| Reduced load | 28.5% |
| Mixed effect | 37.2% |
| No clear change | 1.1% |

### Metric direction

- Dependency length increased: **43.7%**
- Dependency length decreased: **36.0%**
- Surprisal increased: **49.3%**
- Surprisal decreased: **46.5%**

### By edit type

| Edit type | Count | % increased load | % reduced load | Avg Δ dep len | Avg Δ surprisal |
| --- | ---: | ---: | ---: | ---: | ---: |
| deletion | 1723 | 39.4% | 19.0% | -0.060 | +0.560 |
| extension | 2257 | 30.4% | 22.7% | +0.133 | -0.193 |
| fluency | 2475 | 30.5% | 40.9% | +0.009 | -0.057 |
| modification | 1025 | 31.9% | 26.4% | -0.006 | +0.079 |
| paraphrase | 520 | 40.0% | 30.2% | +0.005 | +0.033 |

## Group-level results (first → last version)

**Revision groups have mixed net effects on cognitive load (first→last).**

- Groups analyzed: **7,976**
- Mean chain length: **2.16**
- Net verdict: **mixed**

| Metric | First version | Last version | Net change |
| --- | ---: | ---: | ---: |
| Dependency length | 2.787 | 2.817 | +0.030 |
| Surprisal | 4.392 | 4.455 | +0.063 |

### Net cognitive load outcomes

| Outcome | Share of groups |
| --- | ---: |
| Increased load | 32.9% |
| Reduced load | 28.0% |
| Mixed effect | 38.2% |
| No clear change | 1.0% |

### By chain length

| Chain length | Count | % increased | % reduced | Avg net Δ dep | Avg net Δ surprisal |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 versions | 6946 | 33.5% | 28.2% | +0.029 | +0.074 |
| >2 versions | 1030 | 28.3% | 26.3% | +0.041 | -0.008 |

## By revision depth

Revision depth = position of the edit within its group (0 = first edit, 1 = second, …).

| Depth | N | % increased | % reduced | % mixed | Avg Δ dep | Avg Δ surprisal |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 7,454 | 33.3% | 28.5% | 37.1% | +0.026 | +0.066 |
| 1 | 484 | 31.2% | 28.3% | 39.0% | +0.038 | -0.017 |
| 2 | 47 | 34.0% | 27.7% | 36.2% | +0.022 | +0.044 |
| 3 | 13 | 38.5% | 15.4% | 30.8% | +0.127 | +0.247 |
| 4 | 1 | 0.0% | 100.0% | 0.0% | +0.000 | -0.102 |
| 6 | 1 | 0.0% | 0.0% | 100.0% | +0.011 | -0.338 |

See also `cognitive_by_depth.md` for full per-depth metric tables.

## How to interpret

- If **dependency length** rises, sentences become syntactically more demanding.
- If **surprisal** rises, wording becomes less predictable for readers.
- An edit **increases cognitive load** when complexity and/or unpredictability go up.
- An edit **reduces cognitive load** when complexity and/or unpredictability go down.
- Group-level net change compares the **first** and **last** version in a chain.
