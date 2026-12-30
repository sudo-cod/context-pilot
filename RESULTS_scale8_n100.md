# Scale-8, N=100 experiment — results

Adaptive context management for a resource-constrained LLM agent, on simulated
steel-logistics anomaly investigations. A **frozen** base model (`qwen3.7-plus`,
thinking off, temperature 0) runs the agent loop; a lightweight bidirectional-GRU
controller (EMR-style, evict-one-when-over-budget, never re-add) decides which past
tool outputs stay in context under a token budget.

- **Scale 8:** each tool record padded to ~613 tokens; live investigation histories
  peak around ~14,000 tokens.
- **Budget:** 8,000 tokens.
- **N = 100** investigations (scenarios 10000–10099).

## Headline

| Method | Accuracy | Avg tool calls | Evidence in context | Avg input tokens |
|---|---|---|---|---|
| Full context | 100/100 | 20.9 | 1.00 | 321,126 |
| **EMR GRU (B=8000)** | **100/100** | **20.0** | 0.97 | **285,657** |

**The learned controller matches full-context accuracy exactly (100/100) while using
11.0% fewer input tokens and slightly fewer tool calls.** The fixed-window baseline
(see `out_long8/results_emr.md`) is worse than full context on both accuracy and tokens.

Notes:
- Evidence-in-context is 0.97 for EMR yet accuracy is still 100% — perfect key-evidence
  retention is not required for a correct answer (the model saw the record earlier, or
  the one-line archived stub carried enough).
- The ~11% figure (N=100) corrects an optimistic ~18% seen on a 20-scenario sample.

## Files

- `out_long8/runs/{full,emr,window}_B8000_qwen3.7-plus/summary.json` — aggregate metrics.
- `out_long8/results.md`, `out_long8/results_emr.md` — offline scorer comparison at scale 8.
- `out_long8/emr.pt`, `out_long8/gru.pt` — trained controllers.
- `CLAUDE.md` — full working log across all scales and the method's development.

## Not included (contain real factory data)

`data.xlsx` (source records), `out_long8/trajectories.jsonl` (generated training
scenarios), and the per-scenario run logs under `out_long8/runs/*/` are omitted: their
contents are derived from real factory data and are not published here.

## Reproduce

Code reads the base-model endpoint and key from the environment (`LLM_BASE_URL`,
`LLM_MODEL`, `LLM_API_KEY`); none are stored in the repo. See `README.md` for commands.
