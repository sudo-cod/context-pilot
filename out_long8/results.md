Test set: 200 unseen scenarios, 23.3 tool calls and 14300 tokens of history on average; 4 key-evidence records per scenario.

Each cell: mean share of key evidence kept / share of scenarios with all key evidence kept.

| Method | B=4000 | B=8000 | B=12000 |
|---|---|---|---|
| Random | 0.53 / 0.04 | 0.76 / 0.34 | 0.92 / 0.76 |
| Fixed window | 0.23 / 0.00 | 0.42 / 0.00 | 0.65 / 0.18 |
| Fixed window + pinned first record | 0.47 / 0.20 | 0.66 / 0.46 | 0.85 / 0.76 |
| Observation masking | 0.21 / 0.00 | 0.41 / 0.00 | 0.65 / 0.18 |
| TF-IDF retrieval | 0.62 / 0.07 | 0.81 / 0.44 | 0.97 / 0.91 |
| MLP scorer (no sequence state) | 0.90 / 0.61 ±0.03 | 1.00 / 0.99 ±0.00 | 1.00 / 1.00 |
| GRU scorer (proposed) | 0.96 / 0.85 ±0.01 | 1.00 / 1.00 ±0.00 | 1.00 / 1.00 |
| GRU scorer, no entity-overlap features | 0.82 / 0.52 ±0.02 | 0.91 / 0.75 ±0.00 | 0.97 / 0.91 ±0.02 |
| Oracle (upper bound) | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
