# Project context

Undergraduate thesis project (intelligent sensing engineering, about 6 months, opening report due around
9 January 2027). Topic, assigned by the supervisor: **adaptive context management for resource-constrained
LLM agents**, tested on anomaly investigations in steel logistics. The full assigned proposal is in `PROPOSAL.md`.

Idea: the base LLM stays frozen. A lightweight module in the agent harness (a GRU scorer) decides which past
tool outputs stay in the context and which are archived, within a token budget. It is compared with fixed
window, observation masking, retrieval and periodic summarization on task accuracy, key-evidence retention
and token cost.

## What exists

| File | Purpose |
|---|---|
| `data.xlsx` | Real factory data: 34,585 hot-metal ladle trips, June to December 2025 (sheet "Matched Main Records") |
| `simulate.py` | Builds simulated investigations from the data: a flagged trip, one of 5 planted root causes, a scripted investigator making about 24 tool calls, key-evidence labels |
| `policies.py` | Context policies and the scorer model (features, MLP / bidirectional GRU) |
| `emr.py` | EMR-style evict-not-rerank controller: new labels, two-stage training (imitation + reward), offline eval; saves `out/emr.pt`, writes `out/results_emr.md` |
| `experiment.py` | Offline comparison on scripted trajectories (no LLM); trains the scorers and saves `out/gru.pt` |
| `world.py` | Live tool environment for one scenario; answers any tool call, including off-target and malformed ones |
| `run_agent.py` | Runs an LLM agent (OpenAI-compatible API) under one policy; logs every step; caches responses |
| `out/` | `trajectories.jsonl` (800 scripted scenarios), `results.md` (offline results), `gru.pt` (trained scorer) |

See `README.md` for commands.

## Status

- Offline experiment: done, results in `out/results.md`. The GRU scorer keeps all 4 key records in 94% of test
  scenarios at a 1,000-token budget; pinned fixed window 27%; MLP without sequence state 58%.
- Agent loop: the real API path (`chat()`) ran end to end on 2026-12-26 against a local llama.cpp server
  (Qwen3-4B-Instruct Q4_K_M, CPU) with no code changes; `tool_choice="required"` was accepted. One scenario,
  `--policy full`, capped at 19 steps: the model retrieved all 4 key records but never called `submit_answer`
  (it repeated calls and tried the example ids from the tool descriptions, e.g. `WO-12345`). So the harness
  works, but a 4B model is too weak for the task.
  Qwen3-14B Q4_K_M (thinking off) on the same scenario: no repeated calls, followed real ids only, answered
  after 11 calls, but wrongly (`transit_delay` instead of `scrap_overload`). It never called
  `get_scrap_records` or `get_shift_report`, and took a planted red herring (incident closed as a false alarm
  on an empty run) as the cause.
  After tightening `SYSTEM` (check all five causes, false alarms rule a cause out, no repeated calls) the
  same model answered the same scenario correctly, with all 4 key records, but needed 21 calls: 14 useful,
  then 7 junk calls (example ids `WO-12345` / `OUT-12345`, and `get_work_order(id=MT-97889)` three times)
  before submitting. 3 to 5 min per step on 4 CPU cores; llama-server needs `--cache-ram 0` to stay inside
  15 GB. One scenario only; no accuracy estimate yet. Not yet tested with the planned model or other providers.
- Harness changes after that run: id-lookup tools only answer ids of their own kind and say which tool to use
  (`ID_PREFIX` in `world.py`); tool descriptions no longer give example ids; key evidence is counted by
  distinct record, so it cannot exceed 1; an identical call whose result is still shown in full gets a one-line
  "Already retrieved" note (segment field `dup`; archived records can still be re-fetched); the call counts
  moved to the end of the prompt with a "steps left" counter, so an append-only context keeps a stable
  prefix and a local server only reads the new tokens.
- With those changes Qwen3-14B answered scenario 10000 correctly in 15 calls (14 useful, one wrong id
  `WO-97889`), all 4 key records, 64k input tokens, 17.5 min of model time. One scenario only; no accuracy
  estimate yet. Runs kept in `out/runs/`: `..._prompt-v1` (old prompt, wrong answer), `..._prompt-v2_prefix`
  (correct but relied on the wrong-tool bug; `evidence_found` 1.25 is that bug), `..._prompt-v2_fixed-harness`
  (looped, no answer, stopped at 28 steps), `full_B1000_qwen3-14b` (current).
- First `--policy full --n 5` (ids 10000-10004, Qwen3-14B, `--max-steps 30`): 4 of 5 correct, all answered,
  21 calls and 95k input tokens per task on average, 17 min of model time per task. Too few scenarios for an
  accuracy figure. The miss (10003) is a trip that crosses midnight (tapped 08-04 23:30, arrived 08-05 00:15):
  `World` files the day's records under the tap date only, the model queried the arrival date, got unrelated
  records and blamed an outage from the wrong day. About 1 in 75 scenarios span two dates (4 of 300 checked).
  Fixed in `world.py` (`World.days`): either date shown in the trip record now counts as the trip's own day.
  After the fix the same five scenarios are 5 of 5 correct with all key records found (20.8 calls, 95.5k
  input tokens, 17.7 min per task). The pre-fix 10003 run and summary are kept in
  `out/runs/full_B1000_qwen3-14b_prompt-v2_fixed-harness/`. Still too few scenarios for an accuracy figure.
  Repeated calls remain common (0 to 13 "Already retrieved" notes per task) and invented ids (`WO-12345`,
  `WO-20250804A11`) still appear.
- Planned model: an open-weight Qwen of about 27B through an OpenAI-compatible provider, thinking mode off,
  temperature 0.
- 2026-12-27, GRU re-rank failure: the original scorer (re-chooses the whole kept set every step) loops with a
  real model. At B=1000 it kept 90% of key records offline but the agent re-fetched archived records and never
  submitted (0 of 3 answered, 30-call cap). Cause: it was trained only to keep evidence for the true cause, it
  never saw that archiving has a cost, and the kept set flickers (a record shown, then hidden, then shown again
  ~9 times per task). See `out/runs/gru_B1000_qwen3-14b_before-*`.
- New EMR-style controller `emr.py` (inspired by Episodic Memory Reader, Han et al. ACL 2019): records shown in
  full are a memory under the budget; when over budget a bidirectional GRU reads the whole history (each record
  flagged in-memory or archived) and evicts ONE record, never re-adding it, so the kept set cannot flicker. New
  labels (`need()`): 2 = key evidence, 1 = a check on the flagged trip that rules a cause out, 0 = noise.
  Trained in two stages on the scripted set (minutes, no LLM): imitation (evict noise first), then reward
  (REINFORCE, self-critical baseline; utility = share of needed records still in memory). Offline at B=1000 it
  keeps all 4 key records in 67% of test scenarios with zero flicker (93% at B=1500), vs the re-rank GRU's 90%
  but with ~9 flickers/task. Results in `out/results_emr.md`; the memory-only variant (reads only what's in
  memory, worse: 43%) in `out/results_emr_memory-only.md`.
- 2026-12-27, live base model switched from the local 14B to `qwen3.7-plus` via Alibaba Model Studio's
  OpenAI-compatible endpoint (`.../compatible-mode/v1`, key injected by the session proxy, thinking off,
  temperature 0). About 14x faster than the local 14B (≈1 min/task vs 17 min). Note: it is a large hosted
  flagship, not the ~27B open-weight of the plan, and it loops at least as much as the 14B before the fixes.
- Loop fixes in `run_agent.py` (apply to every policy, so comparisons stay fair): (a) `SYSTEM` now tells the
  model archived summaries are reliable and not to re-fetch them, and to submit once the five causes are
  checked; (b) when ≤6 steps remain the prompt pushes it to submit now with its best cause; (c) archived
  records carry a deterministic one-line stub (`salient()`: the record's lines mentioning the trip's own
  ladle/car/ids, else its header), replacing the unreliable model-written notes, which stay behind `--notes`;
  (d) id-lookup tools refuse an id that appears in no retrieved record (segment field `real`). Model-written
  `--notes` were tried and dropped: the 14B mislabelled key evidence as "normal".
- 2026-12-27, comparison on `qwen3.7-plus`, B=1000, 5 scenarios (10000-10004), with the loop fixes — the
  headline result so far:
  full context 5/5, 15.8 calls, 71.4k input tokens;
  EMR GRU 4/5 (all 5 answered), 20.6 calls, 78.8k tokens, evidence-in-context 0.75;
  fixed window 1/5, 29.6 calls, 115.9k tokens, 0.55.
  The EMR GRU clearly beats the fixed window (accuracy and ~32% fewer tokens) but does NOT beat full context:
  full is both more accurate and cheaper, because hiding records makes the model take more steps (20.6 vs 15.8)
  and on these short investigations the extra steps cost more than the smaller per-step prompt saves. The one
  EMR miss (10002) had evidence-in-context 0.25 at answer time — the budget had archived the key records. So a
  learned context manager pays off only when the full history is large enough that per-step savings dominate.
  At B=1500 the picture flips: EMR 5/5, 15.6 calls, 66.3k tokens, evidence-in-context 1.0 — it MATCHES full
  context accuracy while using ~7% fewer tokens, and beats the fixed window (5/5 but 24.4 calls, 113.6k tokens)
  by ~40% on tokens. So there is a budget sweet spot (here ~1500 on ~2k-token histories) where the learned
  controller gives full-context accuracy at lower cost, and it dominates the fixed window at every budget;
  below it (B=1000) hiding records costs a miss and extra steps and full context wins. Runs in
  `out/runs/{full,emr,window}_B{1000,1500}_qwen3.7-plus/`. Caveat: `qwen3.7-plus` ≠ the 14B, so these do not
  extend the earlier 14B numbers.

- 2026-12-27, longer investigations (the key test of the premise). Added `SIM_SCALE` to `simulate.py`: it
  multiplies every log/history row count, padding each record with routine lines while keeping the planted
  cause and its 4 key records. `SIM_SCALE=1` is byte-identical to the original data (verified); the scaled run
  lives entirely in `out_long/` so nothing reported above is touched. At `SIM_SCALE=4` histories average ~8,160
  tokens (records ~350 each) vs ~2,000 at scale 1. Offline on 200 scale-4 test scenarios the GRU scorer still
  dominates (`out_long/results.md`, `out_long/results_emr.md`); EMR evict keeps all 4 key records in 90% of
  scenarios at B=4000 with zero flicker. `EVAL_BUDGETS` env var now sets the offline/eval budgets in
  `experiment.py` and `emr.py`.
  Live comparison on `qwen3.7-plus`, scale 4, 5 scenarios (10000-10004), with the loop fixes:
  full context 5/5, 21.2 calls, 210.2k input tokens;
  EMR GRU B=4000 5/5, 22.2 calls, 185.2k tokens, evidence-in-context 0.95;
  fixed window B=4000 3/5, 26.4 calls, 238.5k tokens.
  So with ~8k-token histories EMR now BEATS full context (same 5/5 accuracy, ~12% fewer tokens) at a
  compressing budget, where on the short scale-1 tasks it could only tie; and it beats the fixed window on both
  accuracy and tokens. Note B=6000 was too loose for these five (peak live history ~5.7k, so nothing was
  archived and EMR = window = full = 210k); B=4000 is where compression actually happens. Trend: EMR's edge
  over full context grows with history length (scale-1 B=1500 tie at ~7% fewer tokens → scale-4 B=4000 win at
  ~12%). Runs in `out_long/runs/`.

- 2026-12-27, scale 8, N=20 (the strongest result, and the first with enough scenarios for weight). `SIM_SCALE=8`
  gives ~14,400-token histories (records ~613 each). Data in `out_long8/`, scorers retrained there
  (`out_long8/gru.pt`, `out_long8/emr.pt`); offline the pattern holds (EMR keeps all 4 key records in 91% of
  scale-8 test scenarios at B=8000, zero flicker; `out_long8/results_emr.md`). Live on `qwen3.7-plus`, 20
  scenarios (10000-10019), budget 8000:
  full context 20/20, 20.9 calls, 320.7k input tokens, evidence-in-context 1.00;
  EMR GRU 20/20, 18.8 calls, 263.3k tokens, 0.97;
  fixed window 19/20 (miss 10004), 23.1 calls, 352.0k tokens, 0.97.
  So with long histories EMR BEATS full context on tokens by ~18% at identical accuracy (20/20), and beats the
  fixed window on accuracy, tokens and calls. New finding at this scale: hiding noise no longer adds steps —
  EMR takes FEWER calls than full (18.8 vs 20.9), the reverse of the short-task behaviour, because pruning a
  big noisy history helps the model stay on task. Trend across history length (EMR vs full context):
  scale 1 (~2k) B=1500 tie, ~7% fewer tokens → scale 4 (~8k) B=4000 win, ~12% → scale 8 (~14k) B=8000 win,
  ~18%. The learned controller's advantage grows monotonically with history length, as the premise predicts.
  Runs in `out_long8/runs/`. Token cost of this comparison ≈19M API tokens. Still one synthetic task family.

- 2026-12-28, scale 16, N=20 — a tie, and the reason is an important finding. `SIM_SCALE=16` gives ~26k-token
  offline histories (records ~1113). Data/scorers in `out_long16/`; offline EMR still strong (0.97 all-key at
  B=16000, zero flicker; `out_long16/results_emr.md`). But live on `qwen3.7-plus`, 20 scenarios, budget 16000:
  full 20/20, 17.2 calls, 426.7k tok; EMR 20/20, 17.2 calls, 419.3k tok (only ~2% cheaper); window 20/20,
  17.7 calls, 436.6k tok. All three essentially tie. Cause: the LIVE full-context history peaks at only
  ~14,900 tokens on average (median 14,500, max 21,452) — BELOW the 16000 budget — so the budget never bit and
  nothing was compressed. The live model is call-efficient: with bigger records it answers in FEWER calls
  (17.2 vs scale-8's 20.9), so doubling record size did not double the live history; it plateaus ~15k. Two
  conclusions: (a) the compressing budget at scale 16 must sit below the ~15k live peak but above the ~10k
  needed to hold all evidence (4 key + ~4 ruled-out checks × ~1113 tok), i.e. ~11000-12000; 16000 overshot.
  (b) Padding records has diminishing returns as a way to lengthen LIVE investigations, because a capable model
  does not consume bigger records linearly. The scale-8 point (B=8000, ~18% token win) was near the real sweet
  spot. To genuinely lengthen live investigations one must make the TASK require more calls (more hops / more
  entities to check), not just fatten each record. Runs in `out_long16/runs/`.

- 2026-12-29, scale 8, N=100 (EMR vs full context, the well-powered headline). Budget 8000. 100 scenarios
  (10000-10099), window baseline not re-run (already clearly beaten at N=20):
  full context 100/100, 20.9 calls, evidence-in-context 1.00, 321.1k input tokens;
  EMR GRU 100/100, 20.0 calls, 0.97, 285.7k tokens.
  EMR matches full accuracy exactly (100/100) at 11.0% fewer tokens and slightly fewer calls. IMPORTANT
  correction: the true token saving is ~11%, NOT the ~18% the N=20 sample gave — N=20 was optimistic noise;
  use 11% in the thesis. Note EMR's evidence-in-context is 0.97 (<1.00) yet accuracy is still 100/100, so the
  controller sometimes archives a key record without hurting the answer (the model saw it earlier or the stub
  sufficed) — perfect evidence retention is not required for perfect accuracy. Runs in `out_long8/runs/`.
  Token cost of the 80 new scenarios ≈47M API tokens.

## Next steps, in order

1. DONE (2026-12-27) for `qwen3.7-plus`: full context answers 5/5, so the model and prompt are good enough.
   Loop fixes above were needed first.
2. Budget sweep on `qwen3.7-plus`: B=1000 done (see Status), B=1500 running; add B=600. Then run `emr` vs the
   other baselines (`window_pin`, `mask`, `retrieval`, `summary`) at each budget on 10000-10004.
3. The open question: test on LONGER investigations, where a context manager should start to beat full context
   (on the short scenarios here it does not). The simulator makes ~24-call tasks; needs either longer planted
   scenarios or a harder task so full history exceeds the budget by more.
4. Collect ~300 `--policy full` runs on `qwen3.7-plus` (fresh ids, e.g. `--first 20000`; now ≈1 min each) and
   retrain the EMR scorer on real runs, adding a penalty for evictions the model then re-fetched (the signal
   the scripted data cannot provide). Keep train and test ids separate. `experiment.py`/`emr.py` need a small
   loader change to read a run directory.
5. Ablations: EMR-evict vs GRU-re-rank, bidirectional GRU vs MLP, with/without entity-overlap features. Then
   failure-case analysis (e.g. EMR miss 10002 where the budget archived the key records).

## Known limitations to keep honest in the thesis

- The simulator and its labels are hand-built, so method gaps partly reflect task design. Real investigations
  are longer and messier; the base scenarios are short (~2,000 tokens of history). `SIM_SCALE` now lengthens
  them (scale 4 ≈ 8,000 tokens) and is where the learned controller first beats full context on tokens, but
  the extra rows are still synthetic padding, not genuinely harder reasoning.
- "Key evidence in context" is a proxy; task accuracy with a real LLM is the real measure.
- The scorer's entity-overlap features take the flagged trip's ladle, car, plant and date from the simulator
  (`World.anchor`). A real system would parse them from the first trip record.
- Token budgets use characters / 4; real token counts come from the API usage field.
- Summarization cost (extra LLM calls) is included in the token totals, as the proposal requires.

## Conventions

- Never put the API key in code or commit it; read it from the environment.
- Keep the same base model, tools and budget across methods.
- Don't regenerate `out/trajectories.jsonl` with a different seed without retraining and re-reporting results.
