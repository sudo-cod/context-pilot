"""Context-selection policies shared by the offline experiment and the live agent.

A segment is a dict with: action, obs, text, tokens, key. Every policy returns
(set of segment indices kept in full, tokens used).
"""
import re
import numpy as np, torch, torch.nn as nn
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

torch.set_num_threads(1)
ACTION_TOK, MASK_TOK = 14, 4          # cost of a kept action line / "[observation omitted]"
TOOLS = sorted(["get_trip", "get_ladle_history", "get_ladle_maintenance", "get_work_order", "get_scrap_records",
                "get_shift_report", "get_manual_ticket", "get_car_log", "get_dispatch_log", "get_incident",
                "get_plant_trips", "get_sensor_status", "get_sensor_ticket", "get_queue_log",
                "get_furnace_schedule", "get_outage"])
hv = HashingVectorizer(n_features=256, alternate_sign=False, norm="l2", token_pattern=r"[A-Za-z][A-Za-z0-9\-]+")


def feats(S, anchor, overlap=True):
    """Per-segment features: hashed words, tool type, overlap with the flagged trip's IDs, length, position."""
    X = hv.transform([s["text"] for s in S]).toarray()
    extra = []
    for i, s in enumerate(S):
        tool = [float(s["action"].startswith(k + "(")) for k in TOOLS]
        ov = [float(re.search(r"\b" + re.escape(anchor[k]) + r"\b", s["text"]) is not None)
              for k in ("bind", "ladle", "car", "plant", "day")]
        if not overlap: ov = [0.0] * 5
        extra.append(tool + ov + [sum(ov) / 5, np.log(s["tokens"]) / 6, i / len(S), float(i == 0)])
    return torch.tensor(np.hstack([X, np.array(extra)]), dtype=torch.float32)

N_FEATS = 256 + len(TOOLS) + 9


class Scorer(nn.Module):
    def __init__(self, d=N_FEATS, seq=True):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.2))
        self.gru = nn.GRU(64, 32, batch_first=True, bidirectional=True) if seq else None
        self.mid = nn.Sequential(nn.Linear(64, 64), nn.ReLU())
        self.out = nn.Linear(128 if seq else 64, 1)

    def forward(self, x, lens=None):                       # x: (batch, segments, d), zero-padded
        one = x.dim() == 2
        if one: x, lens = x.unsqueeze(0), torch.tensor([x.shape[0]])
        h = self.inp(x)
        z = self.mid(h)
        if self.gru is not None:                           # re-reads the whole history so far
            p = nn.utils.rnn.pack_padded_sequence(h, lens, batch_first=True, enforce_sorted=False)
            g = nn.utils.rnn.pad_packed_sequence(self.gru(p)[0], batch_first=True, total_length=x.shape[1])[0]
            z = torch.cat([z, g], dim=2)
        y = self.out(z).squeeze(2)
        return y[0] if one else y


def greedy(S, order, B, must=()):                         # must: indices kept regardless of score
    kept, used = set(must), sum(S[i]["tokens"] for i in must)
    for i in order:
        if int(i) not in kept and used + S[i]["tokens"] <= B: kept.add(int(i)); used += S[i]["tokens"]
    return kept, used


def window(S, B, pin=False):
    if not S: return set(), 0
    kept, used = (({0}, S[0]["tokens"]) if pin else (set(), 0))
    for i in range(len(S) - 1, 0 if pin else -1, -1):     # newest first, stop at first that doesn't fit
        if used + S[i]["tokens"] > B: break
        kept.add(i); used += S[i]["tokens"]
    return kept, used


def mask(S, B):                                            # keep every action line, mask old observations
    used, kept = len(S) * (ACTION_TOK + MASK_TOK), set()
    for i in range(len(S) - 1, -1, -1):
        extra = S[i]["tokens"] - ACTION_TOK - MASK_TOK
        if used + extra > B: break
        kept.add(i); used += extra
    return kept, used


def retrieval(S, B, task, must=()):                                # TF-IDF similarity to task + first record
    if not S: return set(), 0
    docs = [s["text"] for s in S]
    tf = TfidfVectorizer(token_pattern=r"[A-Za-z0-9][A-Za-z0-9\-]+").fit(docs)
    sim = cosine_similarity(tf.transform([task + "\n" + S[0]["text"]]), tf.transform(docs))[0]
    return greedy(S, np.argsort(-sim), B, must)


def learned(S, B, model, X, must=()):                              # X = feats(S, anchor)
    if not S: return set(), 0
    with torch.no_grad(): sc = model(X).numpy()
    return greedy(S, np.argsort(-sc), B, must)


def oracle(S, B):
    return greedy(S, sorted(range(len(S)), key=lambda i: not S[i]["key"]), B)
