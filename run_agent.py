"""Run a real LLM agent on the simulated investigations under one context-management policy.

Setup (any OpenAI-compatible provider):
    pip install openai pandas openpyxl scikit-learn torch
    set LLM_API_KEY, LLM_MODEL and, if not OpenAI, LLM_BASE_URL as environment variables
Run:
    python run_agent.py data.xlsx out --policy gru --budget 1000 --n 20
    python run_agent.py data.xlsx out --policy window --budget 1000 --n 20 --mock   (no API, smoke test)
Policies: full, window, window_pin, mask, retrieval, summary, gru, emr (train it first: python emr.py out)
--notes: archived records keep a one-line summary written by the model (mask, retrieval, gru, emr)
"""
import argparse, hashlib, json, os, re, time
import numpy as np, torch
import policies as P
from simulate import load, CAUSES
from world import World, schemas, TOOL_SPEC, ID_PREFIX

SYSTEM = ("You are an investigation agent for a steel plant's hot-metal logistics. Use the tools to find why a "
          "ladle trip was flagged. Check records for the flagged trip's own ladle, car, plant and date, and follow up "
          "any work order, ticket, incident or outage ids you find. There are five possible causes: cold_ladle, "
          "scrap_overload, transit_delay, sensor_fault, furnace_outage. Before answering, check every one of them "
          "with at least one tool call for the flagged trip, including the ones that look unlikely. A record only "
          "counts as evidence if it is abnormal compared with the other entries around it and concerns the flagged "
          "trip itself; a ticket or incident closed as a false alarm, routine or unrelated rules that cause out. "
          "Confirm the cause with at least two records that agree before answering. To save space, older records are "
          "shown only as a one-line [archived] summary of what you already saw; that summary is reliable, so trust it "
          "and do NOT call a tool again to see an archived record. Do not repeat a call whose result is still shown, "
          "and only look up an id (work order, ticket, incident, outage) that appears in a record you have seen. "
          "Once you have checked the five causes, submit_answer; do not keep gathering. Always respond with exactly "
          "one tool call.")
SUMMARY_PROMPT = ("You maintain running notes for an investigation.\nTask: {task}\n\nCurrent notes:\n{notes}\n\n"
                  "New records:\n{new}\n\nRewrite the notes in at most 150 words. Keep ids, times and values that "
                  "could explain the flagged trip, and say which checks came back normal.")
SUMMARY_TOK = 250                                           # budget reserved for the running summary

ap = argparse.ArgumentParser()
ap.add_argument("xlsx"); ap.add_argument("out")
ap.add_argument("--policy", default="gru"); ap.add_argument("--budget", type=int, default=1000)
ap.add_argument("--n", type=int, default=20); ap.add_argument("--first", type=int, default=10000)
ap.add_argument("--max-steps", type=int, default=40); ap.add_argument("--mock", action="store_true")
ap.add_argument("--notes", action="store_true")
args = ap.parse_args()
MODEL = "mock" if args.mock else os.environ["LLM_MODEL"]
usage = dict(inp=0, out=0, calls=0, seconds=0.0)

# ---------- the language model (with an on-disk cache so reruns are free) ----------
if not args.mock:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.environ.get("LLM_BASE_URL"))
CACHE = os.path.join(args.out, "llm_cache"); os.makedirs(CACHE, exist_ok=True)

def chat(messages, tools=None):
    """Returns (tool_name, tool_args, text)."""
    path = os.path.join(CACHE, hashlib.sha256(json.dumps([MODEL, messages, bool(tools)]).encode()).hexdigest() + ".json")
    if os.path.exists(path):
        r = json.load(open(path))
    else:
        t0, kw = time.perf_counter(), (dict(tools=tools, tool_choice="required") if tools else {})
        if os.environ.get("LLM_THINK_OFF"): kw["extra_body"] = {"enable_thinking": False}   # Qwen on DashScope
        try:
            resp = client.chat.completions.create(model=MODEL, messages=messages, temperature=0, **kw)
        except Exception:
            if not tools: raise
            kw["tool_choice"] = "auto"                      # some providers do not accept "required"
            resp = client.chat.completions.create(model=MODEL, messages=messages, temperature=0, **kw)
        msg, tc = resp.choices[0].message, None
        if msg.tool_calls:
            tc = [msg.tool_calls[0].function.name, msg.tool_calls[0].function.arguments]
        r = dict(tool=tc, text=msg.content or "", inp=resp.usage.prompt_tokens, out=resp.usage.completion_tokens,
                 seconds=time.perf_counter() - t0)
        json.dump(r, open(path, "w"))
    for k in ("inp", "out", "seconds"): usage[k] += r[k]
    usage["calls"] += 1
    if not r["tool"]: return None, {}, r["text"]
    try: return r["tool"][0], json.loads(r["tool"][1] or "{}"), r["text"]
    except json.JSONDecodeError: return r["tool"][0], {}, r["text"]

# ---------- rule-based stand-in for the model, only to test the harness without an API ----------
DOC_TOOL = {"WO": "get_work_order", "MT": "get_manual_ticket", "INC": "get_incident", "ST": "get_sensor_ticket", "OUT": "get_outage"}
BAD = {"second grab": "scrap_overload", "axle bearing": "transit_delay", "probe holder": "sensor_fault", "hood cooling": "furnace_outage"}

def mock(prompt, w):
    usage["inp"] += len(prompt) // 4; usage["out"] += 20; usage["calls"] += 1
    for pre, num in re.findall(r"\b(WO|MT|INC|ST|OUT)-(\d+)", prompt):
        if f"(id={pre}-{num})" not in prompt: return DOC_TOOL[pre], {"id": f"{pre}-{num}"}, ""
    e = w.e
    for tool, (cause, _, params) in TOOL_SPEC.items():
        if (cause or tool == "get_trip") and f"ACTION: {tool}(" not in prompt:
            vals = dict(id=e["bind"], trip=e["bind"], ladle=e["ladle"], car=e["car"], plant=e["plant"], date=e["day"],
                        around=e["t0"].strftime("%Y-%m-%d %H:%M"))
            return tool, {k: vals[k] for k in params}, ""
    cause = next((c for k, c in BAD.items() if k in prompt), "unknown")
    if any(int(x) < 120 for x in re.findall(r"Preheating duration: (\d+)", prompt)): cause = "cold_ladle"
    return "submit_answer", dict(root_cause=cause, evidence=[], explanation="mock"), ""

# ---------- one-line notes that stand in for archived records (written by the same model, tokens are counted) ----------
NOTE_PROMPT = ("Task: {task}\n\nRecord:\n{text}\n\nWrite one short line (at most 25 words) stating what this record shows "
               "that matters for the task: the relevant values or finding, and whether it looks normal or abnormal next "
               "to the other entries. State facts from the record only, no guesses about the cause and no next steps.")
def salient(s, w):                                         # lines of a record worth keeping in its archived stub
    lines = s["obs"].splitlines()
    ids = re.findall(r"\b(?:WO|MT|INC|ST|OUT)-\w+", s["obs"])
    ents = [w.anchor[k] for k in ("bind", "ladle", "car")] + ids
    hit = [ln.strip() for ln in lines if any(e and e in ln for e in ents)]
    pick = (hit or lines[:1])[:2]                          # entity/id lines, else the record's header line
    return " | ".join(pick)[:200]
def stub(s, w):                                             # what an archived record looks like to the agent
    if "note" not in s and not s["dup"]:
        s["note"] = " ".join(chat([{"role": "user", "content": NOTE_PROMPT.format(task=w.task, text=s["text"])}])[2].split())[:200] if (args.notes and not args.mock) else salient(s, w)
    return f"ACTION: {s['action']}\nOBSERVATION: [archived, already seen] " + (f"Summary: {s['note']}" if s.get("note") else "")

# ---------- context controller ----------
gru = None
if args.policy in ("gru", "emr"):
    gru = P.Scorer(P.N_FEATS + (args.policy == "emr")); gru.load_state_dict(torch.load(os.path.join(args.out, args.policy + ".pt"))); gru.eval()
if args.policy == "emr": from emr import evict

def build_context(S, w, state):
    """Returns (text shown to the model, indices of segments shown in full)."""
    B, pol = args.budget, args.policy
    if not S: return "(none yet)", set()
    stubs = pol in ("mask", "retrieval", "gru", "emr")             # archived records stay visible as one-line stubs,
    Bsel = max(200, B - sum(P.ACTION_TOK + len(s.get("note", "")) // 4 for s in S))              # so the agent does not fetch them again
    if pol == "full": kept = set(range(len(S)))
    elif pol == "window": kept = P.window(S, B)[0]
    elif pol == "window_pin": kept = P.window(S, B, pin=True)[0]
    # for the stub policies the record just fetched is always shown once (must=), so the agent sees what it
    # asked for; the policy decides about it from the next step on
    elif pol == "mask": kept = P.mask(S, B)[0] | {len(S) - 1}
    elif pol == "retrieval": kept = P.retrieval(S, Bsel, w.task, must=[len(S) - 1])[0]
    elif pol == "gru": kept = P.learned(S, Bsel, gru, P.feats(S, w.anchor), must=[len(S) - 1])[0]
    elif pol == "emr":                                      # memory of shown records; evict only when over budget
        state["mem"] = sorted(set(state.get("mem", [])) | {len(S) - 1})
        with torch.no_grad(): state["mem"] = evict(gru, P.feats(S, w.anchor), [s["tokens"] for s in S], state["mem"], Bsel)[0]
        kept = set(state["mem"])
    elif pol == "summary":
        kept = P.window(S, B - SUMMARY_TOK)[0]
        old = [s for i, s in enumerate(S) if i not in kept and i >= state["upto"]]
        if old:                                             # fold records that just left the window into the notes
            new = "\n\n".join(s["text"] for s in old)
            if args.mock: state["notes"] = (state["notes"] + " " + " | ".join(s["text"].split("\n")[0] for s in old))[-SUMMARY_TOK * 4:]
            else: state["notes"] = chat([{"role": "user", "content": SUMMARY_PROMPT.format(task=w.task, notes=state["notes"] or "(empty)", new=new)}])[2]
            state["upto"] = max(i for i, s in enumerate(S) if i not in kept) + 1
    else: raise SystemExit(f"unknown policy {pol}")
    if stubs:
        parts = [s["text"] if i in kept else stub(s, w) for i, s in enumerate(S)]
    else:
        parts = [S[i]["text"] for i in sorted(kept)]
    head = f"Notes on earlier records:\n{state['notes']}\n\n" if pol == "summary" and state["notes"] else ""
    return head + "\n\n".join(parts), kept

# ---------- main loop ----------
D = load(args.xlsx)
run_dir = os.path.join(args.out, "runs", f"{args.policy}{'-notes' if args.notes else ''}_B{args.budget}_{re.sub(r'[^A-Za-z0-9.-]', '_', MODEL)}")
os.makedirs(run_dir, exist_ok=True)
results, ctrl_s = [], 0.0
for sid in range(args.first, args.first + args.n):
    w, S, state, answer, steps, kept, misses = World(D, sid), [], dict(notes="", upto=0), None, [], set(), 0
    before = dict(usage)
    for step in range(args.max_steps):
        t0 = time.perf_counter(); ctx, kept = build_context(S, w, state); ctrl_s += time.perf_counter() - t0
        # the counts go last so that an append-only context keeps a stable prefix (local servers reuse it)
        left = args.max_steps - step
        push = (" You are running out of steps: call submit_answer NOW with the best-supported cause and the evidence "
                "you have, even if not everything is confirmed." if left <= 6 else
                " Call the next tool, or submit_answer once the evidence is sufficient.")
        prompt = (f"{w.task}\n\nRecords so far:\n{ctx}\n\n"
                  f"{len(S)} tool calls made, {len(kept)} shown in full, {left} steps left.{push}")
        name, a, text = mock(prompt, w) if args.mock else chat(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}], schemas())
        steps.append(dict(step=step, prompt=prompt, tool=name, args=a, text=text))
        if name == "submit_answer": answer = a; break
        if name is None:
            misses += 1
            if misses >= 3: break
            continue
        action = f"{name}({', '.join(f'{k}={v}' for k, v in a.items())})"
        idv = a.get("id", "")
        invented = name in ID_PREFIX and not any(idv and idv in seg["obs"] for seg in S if seg.get("real"))   # id not copied from a seen record
        dup = any(S[i]["action"] == action and not S[i]["dup"] for i in kept)   # same call, result still shown in full
        if invented: obs, key = f"Error: id {idv} does not appear in any record you have retrieved. Only look up ids copied from a record you have seen.", False
        elif dup: obs, key = "Already retrieved: the result of this call is shown above. Make a different call or submit_answer.", False
        else: obs, key = w.call(name, a)
        seg = dict(action=action, obs=obs, key=key, dup=dup, real=not (invented or dup), step=len(S), text=f"ACTION: {action}\nOBSERVATION:\n{obs}")
        seg["tokens"] = max(1, len(seg["text"]) // 4)
        S.append(seg)
    found = {s["obs"] for s in S if s["key"]}                # key records the agent ever retrieved (a record
    shown = {S[i]["obs"] for i in kept if S[i]["key"]}       # fetched twice counts once) / still shown at the end
    res = dict(id=sid, cause=w.cause, answer=(answer or {}).get("root_cause"), correct=bool(answer and answer.get("root_cause") == w.cause),
               answered=answer is not None, tool_calls=len(S), evidence_found=len(found) / 4, evidence_in_context=len(shown) / 4,
               input_tokens=usage["inp"] - before["inp"], output_tokens=usage["out"] - before["out"])
    results.append(res)
    # same format as trajectories.jsonl, so real-agent runs can be used to retrain the scorer
    json.dump(dict(id=sid, task=w.task, cause=w.cause, anchor=w.anchor, segments=S, steps=steps, answer=answer, result=res),
              open(os.path.join(run_dir, f"{sid}.json"), "w"), indent=1)
    print(f"{sid} {w.cause:15s} -> {str(res['answer']):15s} {'OK ' if res['correct'] else 'BAD'} calls={len(S)} in_tok={res['input_tokens']}", flush=True)

m = lambda k: float(np.mean([r[k] for r in results]))
summary = dict(policy=args.policy, budget=args.budget, model=MODEL, n=len(results), accuracy=m("correct"), answered=m("answered"),
               tool_calls=m("tool_calls"), evidence_found=m("evidence_found"), evidence_in_context=m("evidence_in_context"),
               input_tokens=m("input_tokens"), output_tokens=m("output_tokens"),
               controller_ms_per_step=1000 * ctrl_s / max(1, sum(r["tool_calls"] + 1 for r in results)),
               llm_seconds_per_task=usage["seconds"] / len(results))
json.dump(summary, open(os.path.join(run_dir, "summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
