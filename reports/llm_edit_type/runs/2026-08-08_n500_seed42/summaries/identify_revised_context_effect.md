# Identify revised — context vs no-context

- Model: `llama3.1:latest`
- No-context accuracy: **48.6%** (243/500)
- With-context accuracy: **53.2%** (266/500)
- Context effect (with − no): **+4.6 percentage points**
- Chance baseline: 50%

## By revision depth

| Depth | n | No-context | With-context | Δ (pp) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 200 | 44.0% | 49.0% | +5.0 |
| 2 | 120 | 60.0% | 51.7% | -8.3 |
| 3 | 80 | 52.5% | 58.8% | +6.2 |
| 4 | 50 | 42.0% | 56.0% | +14.0 |
| 5+ | 50 | 40.0% | 62.0% | +22.0 |

Plots:
- `identify_revised_no_context_by_depth.png`
- `identify_revised_with_context_by_depth.png`
- `identify_revised_context_effect_by_depth.png`

