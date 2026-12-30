"""Offline comparison of context-management policies on the simulated investigations.

Metric (no LLM needed): at answer time, with a token budget, how much of the key evidence
is still in the context. Also saves the trained GRU scorer for the live agent.
Usage: python experiment.py out_dir
"""
import sys, json, time, os
import numpy as np, torch, torch.nn as nn
import policies as P

out = sys.argv[1]
T = [json.loads(l) for l in open(os.path.join(out, "trajectories.jsonl"))]
train, val, test = T[:500], T[500:600], T[600:]          # split by scenario instance
BUDGETS = [int(x) for x in os.environ.get("EVAL_BUDGETS", "600,1000,1500").split(",")]
_cache = {}

def feats(t, overlap=True):
    if (t["id"], overlap) not in _cache: _cache[(t["id"], overlap)] = P.feats(t["segments"], t["anchor"], overlap)
    return _cache[(t["id"], overlap)]

def fit(seq, overlap=True, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    def pack(ts):
        X = nn.utils.rnn.pad_sequence([feats(t, overlap) for t in ts], batch_first=True)
        Y = nn.utils.rnn.pad_sequence([torch.tensor([float(s["key"]) for s in t["segments"]]) for t in ts], batch_first=True)
        L = torch.tensor([len(t["segments"]) for t in ts])
        return X, Y, L, (torch.arange(X.shape[1])[None, :] < L[:, None]).float()
    Xt, Yt, Lt, Mt = pack(train); Xv, Yv, Lv, Mv = pack(val)
    m = P.Scorer(Xt.shape[2], seq); opt = torch.optim.Adam(m.parameters(), lr=2e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(4.0), reduction="none"); best, state = 1e9, None
    loss = lambda X, Y, L, M: (lossf(m(X, L), Y) * M).sum() / M.sum()
    for ep in range(150):
        m.train(); perm = torch.randperm(len(train))
        for b in perm.split(32):
            opt.zero_grad(); loss(Xt[b], Yt[b], Lt[b], Mt[b]).backward(); opt.step()
        m.eval()
        with torch.no_grad(): v = loss(Xv, Yv, Lv, Mv).item()
        if v < best: best, state = v, {k: p.clone() for k, p in m.state_dict().items()}
    m.load_state_dict(state); m.eval()
    return m

def evaluate(policy, B):
    cov, allk, tok, t0 = [], [], [], time.perf_counter()
    for t in test:
        kept, used = policy(t, B)
        keys = [i for i, s in enumerate(t["segments"]) if s["key"]]
        hit = sum(i in kept for i in keys)
        cov.append(hit / len(keys)); allk.append(hit == len(keys)); tok.append(used)
    return np.mean(cov), np.mean(allk), np.mean(tok), (time.perf_counter() - t0) / len(test) * 1000

SEEDS = [0, 1, 2]
print("training scorers...", flush=True)
models = {name: [fit(seq, ov, s) for s in SEEDS] for name, (seq, ov) in
          {"MLP scorer (no sequence state)": (False, True), "GRU scorer (proposed)": (True, True),
           "GRU scorer, no entity-overlap features": (True, False)}.items()}
torch.save(models["GRU scorer (proposed)"][0].state_dict(), os.path.join(out, "gru.pt"))
rng = np.random.default_rng(0)
single = {"Random": lambda t, B: P.greedy(t["segments"], rng.permutation(len(t["segments"])), B),
          "Fixed window": lambda t, B: P.window(t["segments"], B),
          "Fixed window + pinned first record": lambda t, B: P.window(t["segments"], B, True),
          "Observation masking": lambda t, B: P.mask(t["segments"], B),
          "TF-IDF retrieval": lambda t, B: P.retrieval(t["segments"], B, t["task"]),
          "Oracle (upper bound)": lambda t, B: P.oracle(t["segments"], B)}
rows = []
for name, pol in single.items():
    rows.append((name, [evaluate(pol, B) + (0.0,) for B in BUDGETS]))
for name, ms in models.items():
    ov = "no entity" not in name; res = []
    for B in BUDGETS:
        r = np.array([evaluate(lambda t, b, m=m: P.learned(t["segments"], b, m, feats(t, ov)), B) for m in ms])
        res.append(tuple(r.mean(0)) + (r[:, 1].std(),))
    rows.insert(-1, (name, res))

full = np.mean([sum(s["tokens"] for s in t["segments"]) for t in test])
md = [f"Test set: {len(test)} unseen scenarios, {np.mean([len(t['segments']) for t in test]):.1f} tool calls and "
      f"{full:.0f} tokens of history on average; 4 key-evidence records per scenario.\n",
      "Each cell: mean share of key evidence kept / share of scenarios with all key evidence kept.\n",
      "| Method | " + " | ".join(f"B={B}" for B in BUDGETS) + " |",
      "|---|" + "---|" * len(BUDGETS)]
for name, res in rows:
    cells = [f"{c:.2f} / {a:.2f}" + (f" ±{sd:.2f}" if sd else "") for c, a, _, _, sd in res]
    md.append(f"| {name} | " + " | ".join(cells) + " |")
open(os.path.join(out, "results.md"), "w").write("\n".join(md) + "\n")
json.dump({n: [[float(v) for v in r] for r in res] for n, res in rows}, open(os.path.join(out, "results.json"), "w"), indent=1)
print("\n".join(md))
