# LLM edit-type report (`2026-08-08_n500_seed42`)

- Sample size: **500** pairs
- Articles: **424**
- Seed: `42`
- Quotas filled: `{'1': 200, '2': 120, '3': 80, '4': 50, '5+': 50}`

## No-context label counts

| Label | Count |
| --- | ---: |
| spelling_grammar | 84 |
| paraphrase | 0 |
| info_deletion | 1 |
| info_modification_insertion | 392 |
| other | 19 |

## With-context label counts

| Label | Count |
| --- | ---: |
| spelling_grammar | 317 |
| paraphrase | 0 |
| info_deletion | 101 |
| info_modification_insertion | 66 |
| other | 15 |

## Context coverage

- Pairs with neighbor context: **371** / 500
- Alignment fallback: **39**

## No-context by depth

| Depth | n | spelling_grammar | paraphrase | info_deletion | info_modification_insertion | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 199 | 36 | 0 | 1 | 154 | 8 |
| 2 | 118 | 24 | 0 | 0 | 88 | 6 |
| 3 | 80 | 11 | 0 | 0 | 68 | 1 |
| 4 | 50 | 7 | 0 | 0 | 40 | 3 |
| 5+ | 49 | 6 | 0 | 0 | 42 | 1 |

## No-context vs with-context

- Agreement: **19.4%** (96/495)
- Flips: **399** (showing up to 5)

### `70th-Birthday-Wishes|g10|s0`
- spelling_grammar → info_deletion
- article: 70th-Birthday-Wishes (depth 1)

### `Adapt-a-Mousetrap-Car-for-Distance|g30|s0`
- info_modification_insertion → spelling_grammar
- article: Adapt-a-Mousetrap-Car-for-Distance (depth 5+)

### `Add-Images-to-a-List-Using-HTML-Programming|g0|s0`
- other → info_modification_insertion
- article: Add-Images-to-a-List-Using-HTML-Programming (depth 1)

### `Avoid-Becoming-a-Weeaboo|g45|s2`
- info_modification_insertion → spelling_grammar
- article: Avoid-Becoming-a-Weeaboo (depth 4)

### `Avoid-Fructose|g0|s1`
- info_modification_insertion → spelling_grammar
- article: Avoid-Fructose (depth 3)

