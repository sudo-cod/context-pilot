Test set: 200 unseen scripted investigations. Records are replayed one at a time; the record just
fetched is always shown. Each cell, at the end of the investigation: share of key evidence still shown /
share of investigations with all key evidence shown / share of ruled-out checks on the flagged trip still shown /
records per investigation that were dropped and later shown again (flicker).

| Method | B=4000 | B=8000 | B=12000 |
|---|---|---|---|
| Evict oldest (fixed window) | 0.23 / 0.00 / 0.26 / 0.0 | 0.42 / 0.00 / 0.55 / 0.0 | 0.65 / 0.18 / 0.83 / 0.0 |
| GRU re-rank (earlier scorer) | 0.95 / 0.83 / 0.45 / 12.3 | 1.00 / 0.99 / 0.89 / 4.8 | 1.00 / 1.00 / 0.99 / 1.5 |
| EMR-style GRU, imitation only | 0.76 / 0.47 / 0.37 / 0.0 | 0.97 / 0.91 / 0.88 / 0.0 | 1.00 / 1.00 / 1.00 / 0.0 |
| EMR-style GRU, imitation + reward | 0.83 / 0.41 / 0.50 / 0.0 | 0.97 / 0.91 / 0.92 / 0.0 | 1.00 / 1.00 / 1.00 / 0.0 |
| Oracle eviction (upper bound) | 0.96 / 0.85 / 0.44 / 0.0 | 1.00 / 1.00 / 0.93 / 0.0 | 1.00 / 1.00 / 1.00 / 0.0 |
