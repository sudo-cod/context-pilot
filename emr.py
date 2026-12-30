"""EMR-style context controller: learn what to evict, not what to keep.

Inspired by the Episodic Memory Reader (Han et al., ACL 2019). The records shown in full are a memory limited
by the token budget. A record enters when it is fetched; when the memory is over budget a bidirectional GRU
reads the whole history so far (each record marked as in memory or already archived) and picks one record in
memory to evict, until it fits. (Reading only the records in memory, as EMR does, was clearly worse here:
out/results_emr_memory-only.md.) An evicted record never comes
back by itself, so the kept set cannot flicker. The newest record is never evicted in the step it arrives.

Training (no LLM needed), on the scripted investigations:
  stage 1, imitation: evict noise first, then checks on the flagged trip that came back normal, key evidence last
  stage 2, reward (REINFORCE with a greedy baseline, as in EMR): reward = how much of what the agent needs is
           still in memory, averaged over the steps of the investigation
Usage: python emr.py out_dir        (writes out_dir/emr.pt and out_dir/results_emr.md)
"""
import json, os, re, sys, time
import numpy as np, torch
import policies as P

BUDGETS = [int(x) for x in os.environ.get("EVAL_BUDGETS", "600,1000,1500").split(",")]
W_CHECK = 0.15                                             # value of a "ruled out" record relative to key evidence
D_IN = P.N_FEATS + 1                                      # P.feats plus the in-memory flag
POS = P.N_FEATS - 2                                        # column of the position feature in P.feats


def need(S, anchor):
    """Per segment: 2 = key evidence, 1 = check on the flagged trip itself (rules a cause out), 0 = noise."""
    args = [dict(kv.split("=", 1) for kv in s["action"][s["action"].index("(") + 1:-1].split(", ") if "=" in kv) for s in S]
    def own(a):
        if "id" in a or "trip" in a: return anchor["bind"] in (a.get("id"), a.get("trip"))
        if "ladle" in a: return a["ladle"] == anchor["ladle"]
        day = a.get("date") or a.get("around", "")[:10]
        return day == anchor["day"] and (a.get("car") == anchor["car"] or a.get("plant") == anchor["plant"])
    o = [own(a) and not s.get("dup") for a, s in zip(args, S)]
    own_text = "\n".join(s["obs"] for s, x in zip(S, o) if x)
    for i, a in enumerate(args):                           # a ticket / order / incident named in one of the trip's own records
        if "id" in a and not o[i] and not S[i].get("dup") and re.search(r"\b" + re.escape(a["id"]) + r"\b", own_text): o[i] = True
    return [2 if s["key"] else int(x) for s, x in zip(S, o)]


def step_feats(X, t):
    """Features of segments 0..t as the live agent would compute them at step t (position is relative to now)."""
    Xt = X[:t + 1].clone(); Xt[:, POS] = torch.arange(t + 1) / (t + 1)
    return Xt


def evict(model, X, tokens, mem, B, sample=False, teacher=None):
    """Evict from mem (sorted list of indices, newest last) until it fits B. Returns (mem, log-probs, imitation loss)."""
    logps, loss = [], 0.0
    while sum(tokens[i] for i in mem) > B and len(mem) > 1:
        flag = torch.zeros(len(X), 1); flag[mem] = 1.0     # 1 = in memory, 0 = already archived
        logit = model(torch.cat([X, flag], 1))[mem[:-1]]   # the newest record is not a candidate
        logp = torch.log_softmax(logit, 0)
        if teacher is not None:                            # imitation target: any record of the least-needed class
            cls = torch.tensor([teacher[i] for i in mem[:-1]])
            ok = cls == cls.min()
            loss = loss - torch.logsumexp(logp[ok], 0)
        j = int(torch.multinomial(logp.exp(), 1)) if sample else int(logp.argmax())
        if teacher is not None and sample and np.random.rand() < 0.5: j = int(np.random.choice(np.flatnonzero(ok.numpy())))
        logps.append(logp[j]); mem = mem[:j] + mem[j + 1:]
    return mem, logps, loss


def utility(mem, cls, t):
    """Share of what the agent needs (seen so far) that is still in memory."""
    w = np.array([0, W_CHECK, 1.0])[np.array(cls[:t + 1])]
    return float(w[mem].sum() / max(w.sum(), 1e-9))


def replay(model, tr, B, sample=False, imitate=False):
    """Play one investigation record by record. Returns per-step memories, log-probs, imitation loss."""
    X, tok, cls = tr["X"], tr["tok"], tr["cls"]
    mem, mems, logps, loss = [], [], [], 0.0
    for t in range(len(tok)):
        mem, lp, l = evict(model, step_feats(X, t), tok, mem + [t], B, sample, cls if imitate else None)
        mems.append(mem); logps += lp; loss = loss + l
    return mems, logps, loss


def score(model, data, budgets=BUDGETS):
    with torch.no_grad():
        return float(np.mean([np.mean([utility(m, tr["cls"], t) for t, m in enumerate(replay(model, tr, B)[0])])
                              for tr in data for B in budgets]))


def train(tr_set, va_set, seed=0, ep1=25, ep2=12, log=print):
    torch.manual_seed(seed); np.random.seed(seed)
    model = P.Scorer(D_IN); best, state = -1, None
    def keep(tag, ep):
        nonlocal best, state
        model.eval(); v = score(model, va_set); log(f"{tag} epoch {ep}: validation utility {v:.3f}")
        if v > best: best, state = v, {k: p.clone() for k, p in model.state_dict().items()}
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    for ep in range(ep1):                                  # stage 1: imitation
        model.train()
        for b in np.array_split(np.random.permutation(len(tr_set)), len(tr_set) // 16):
            loss, n = 0.0, 0
            for i in b:
                _, lp, l = replay(model, tr_set[i], int(np.random.choice(BUDGETS)), sample=True, imitate=True)
                loss, n = loss + l, n + len(lp)
            if n: opt.zero_grad(); (loss / n).backward(); opt.step()
        if ep % 4 == 0 or ep == ep1 - 1: keep("imitation", ep)
    model.load_state_dict(state); stage1 = {k: p.clone() for k, p in state.items()}
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    for ep in range(ep2):                                  # stage 2: reward, self-critical REINFORCE
        model.train()
        for b in np.array_split(np.random.permutation(len(tr_set)), len(tr_set) // 16):
            loss, n = 0.0, 0
            for i in b:
                tr, B = tr_set[i], int(np.random.choice(BUDGETS))
                mems, lp, _ = replay(model, tr, B, sample=True)
                if not lp: continue
                with torch.no_grad(): base = replay(model, tr, B)[0]
                R = np.mean([utility(m, tr["cls"], t) for t, m in enumerate(mems)])
                Rb = np.mean([utility(m, tr["cls"], t) for t, m in enumerate(base)])
                loss, n = loss - (R - Rb) * torch.stack(lp).sum(), n + 1
            if n: opt.zero_grad(); (loss / n).backward(); opt.step()
        keep("reward", ep)
    model.load_state_dict(state); model.eval()
    s1 = P.Scorer(D_IN); s1.load_state_dict(stage1); s1.eval()
    return model, s1


def load(out):
    T = [json.loads(l) for l in open(os.path.join(out, "trajectories.jsonl"))]
    for t in T:
        S = t["segments"]
        t.update(X=P.feats(S, t["anchor"]), tok=[s["tokens"] for s in S], cls=need(S, t["anchor"]))
    return T[:500], T[500:600], T[600:]                    # same split as experiment.py


if __name__ == "__main__":
    out = sys.argv[1]
    tr_set, va_set, te_set = load(out)
    c = np.concatenate([t["cls"] for t in tr_set])
    print(f"labels: {np.mean(c == 2):.2f} key, {np.mean(c == 1):.2f} checks on the flagged trip, {np.mean(c == 0):.2f} noise", flush=True)
    t0 = time.perf_counter()
    model, stage1 = train(tr_set, va_set, log=lambda m: print(m, flush=True))
    print(f"trained in {time.perf_counter() - t0:.0f} s")
    torch.save(model.state_dict(), os.path.join(out, "emr.pt"))

    old = P.Scorer(); old.load_state_dict(torch.load(os.path.join(out, "gru.pt"))); old.eval()
    class Rule:                                            # eviction by a fixed rule, for reference
        def __init__(s, f): s.f = f
        def __call__(s, X): return s.f(X)
    def rerank(tr, B):                                     # the earlier GRU: re-chooses the whole kept set every step
        mems = []
        for t in range(len(tr["tok"])):
            S = [dict(tokens=k) for k in tr["tok"][:t + 1]]
            mems.append(sorted(P.learned(S, B, old, step_feats(tr["X"], t), must=[t])[0]))
        return mems
    def oracle(tr, B):
        mem, mems = [], []
        for t in range(len(tr["tok"])):
            mem = mem + [t]
            while sum(tr["tok"][i] for i in mem) > B and len(mem) > 1:
                j = min(range(len(mem) - 1), key=lambda k: (tr["cls"][mem[k]], -tr["tok"][mem[k]])); mem = mem[:j] + mem[j + 1:]
            mems.append(mem)
        return mems
    with torch.no_grad():
        methods = {"Evict oldest (fixed window)": lambda tr, B: replay(Rule(lambda X: -X[:, POS]), tr, B)[0],
                   "GRU re-rank (earlier scorer)": rerank,
                   "EMR-style GRU, imitation only": lambda tr, B: replay(stage1, tr, B)[0],
                   "EMR-style GRU, imitation + reward": lambda tr, B: replay(model, tr, B)[0],
                   "Oracle eviction (upper bound)": oracle}
        rows = []
        for name, f in methods.items():
            cells = []
            for B in BUDGETS:
                key, allk, chk, back = [], [], [], []
                for tr in te_set:
                    mems, cls = f(tr, B), np.array(tr["cls"]); last = set(mems[-1])
                    k, c1 = np.flatnonzero(cls == 2), np.flatnonzero(cls == 1)
                    key.append(np.mean([i in last for i in k])); allk.append(all(i in last for i in k))
                    chk.append(np.mean([i in last for i in c1]) if len(c1) else 1.0)
                    back.append(sum(len(set(b) - set(a) - {t + 1}) for t, (a, b) in enumerate(zip(mems, mems[1:]))))
                cells.append((np.mean(key), np.mean(allk), np.mean(chk), np.mean(back)))
            rows.append((name, cells))
    md = [f"Test set: {len(te_set)} unseen scripted investigations. Records are replayed one at a time; the record just",
          "fetched is always shown. Each cell, at the end of the investigation: share of key evidence still shown /",
          "share of investigations with all key evidence shown / share of ruled-out checks on the flagged trip still shown /",
          "records per investigation that were dropped and later shown again (flicker).\n",
          "| Method | " + " | ".join(f"B={B}" for B in BUDGETS) + " |", "|---|" + "---|" * len(BUDGETS)]
    md += [f"| {n} | " + " | ".join(f"{a:.2f} / {b:.2f} / {c:.2f} / {d:.1f}" for a, b, c, d in cells) + " |" for n, cells in rows]
    open(os.path.join(out, "results_emr.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
