"""Simulated steel-logistics investigation tasks built on the real ladle-trip data.

Each scenario: one flagged trip, one planted root cause, a scripted investigator that
makes ~20-30 tool calls (5 hypotheses + detours). Segments that prove the root cause
are labelled key=True. Usage: python simulate.py data.xlsx out_dir [n_scenarios]
"""
import sys, json, os
import numpy as np, pandas as pd

SCALE = int(os.environ.get("SIM_SCALE", "1"))   # >1 pads every log/history to make longer investigations

CAUSES = ["cold_ladle", "scrap_overload", "transit_delay", "sensor_fault", "furnace_outage"]
TASK = ("Investigate why trip {bind} was flagged for abnormal temperature loss. "
        "Identify the root cause and cite the supporting records.")

NOISE = {
    "maint": ["routine visual inspection, lining thickness OK", "spout cleaned", "lid seal checked",
              "slag skull removed", "thermal imaging scan normal", "trunnion lubricated",
              "refractory wear measured, within limit"],
    "shift": ["crane 3 hook inspection done", "scrap yard stock count completed", "magnet grab serviced",
              "handover notes: no safety incidents", "dust collector filter replaced",
              "scrap bay 2 floor cleaned", "radio check with ironworks OK"],
    "dispatch": ["routine shunting completed", "track 4 points greased", "crew change on time",
                 "signal test passed", "empty ladles returned to ironworks", "speed restriction lifted on track 2"],
    "sensor": ["daily self-check passed", "weighbridge zero check OK", "camera lens cleaned",
               "level radar firmware unchanged", "pyrometer window purged", "data logger sync OK"],
    "furnace": ["heat sequence on schedule", "lance tip replaced during planned gap", "slag pot exchanged",
                "oxygen pressure nominal", "taphole inspection OK", "planned 20 min gap for sampling"],
}


def fmt(t):
    return pd.Timestamp(t).strftime("%Y-%m-%d %H:%M")


def load(xlsx):
    m = pd.read_excel(xlsx, sheet_name="Matched Main Records")
    d = pd.DataFrame({
        "bind": m["BINDCODE"], "ladle": m["Ladle No."], "car": m["CARNUM"], "carname": m["Car No."],
        "plant": m["Plant"], "tap": m["Tap No."], "hot": m["Hot Metal Temperature"],
        "steel": m["Steelmaking Temperature"], "full": m["Ladle Full Time"],
        "arrive": m["Arrival at Steelworks"], "start": m["Steelmaking Start Time"],
        "net": m["Net Weight"], "empty": m["Time Empty"], "fullmin": m["Time Full"],
        "scrap": m["Scrap Type"], "sw": pd.to_numeric(m["Scrap Weight"], errors="coerce"),
    })
    d = d.dropna(subset=["hot", "steel", "full", "arrive", "start", "net", "empty", "fullmin", "tap"])
    drop = d.hot - d.steel
    d = d[drop.between(100, 280) & (d.start > d.arrive) & (d.arrive > d.full)]  # normal trips only
    return d.sort_values("full").reset_index(drop=True)


def log(rng, kind, day, n, extra=None):
    """n noise lines at random times on `day`, plus optional (time, text) anomaly line."""
    rows = [(pd.Timestamp(day) + pd.Timedelta(minutes=int(rng.integers(0, 1440))), str(rng.choice(NOISE[kind])))
            for _ in range(n)]
    if extra:
        rows.append(extra)
    return "\n".join(f"{fmt(t)}  {x}" for t, x in sorted(rows, key=lambda r: r[0]))


def newid(rng, prefix):
    return f"{prefix}-{rng.integers(10000, 99999)}"


# Each hypothesis block returns [(tool_call, observation, is_evidence, followup_or_None)].
# mode: 'true' (anomaly at the right time), 'herring' (anomaly-looking log, wrong time), 'normal'.
def block(rng, D, e, cause, mode):
    t0, day = e["t0"], e["day"]
    old = t0 - pd.Timedelta(days=int(rng.integers(15, 26)))
    when = t0 + pd.Timedelta(minutes=int(rng.integers(5, 40))) if mode == "true" else \
        t0 - pd.Timedelta(hours=int(rng.integers(7, 14)))
    bad, fu, out = mode == "true", None, []

    if cause == "cold_ladle":
        h = D[(D.ladle == e["ladle"]) & (D.full < t0)].tail(int(rng.integers(8, 14)) * SCALE)
        lines = [f"{fmt(x.full)}  trip {x.bind}  idle before {np.clip(x.empty, 45, 480):.0f} min  tap {x.hot:.0f} C  "
                 f"at steelworks {x.steel:.0f} C" for x in h.itertuples()]
        idle = int(rng.integers(900, 2000)) if bad else int(np.clip(e["empty"], 45, 480))
        lines.append(f"{fmt(t0)}  trip {e['bind']}  idle before {idle} min")
        out.append((f"get_ladle_history(ladle={e['ladle']})", "\n".join(lines), bad, None))
        extra = None
        if mode != "normal":
            wo = newid(rng, "WO")
            ts = t0 - pd.Timedelta(hours=int(rng.integers(4, 20))) if bad else old
            extra = (ts, f"full relining completed, ladle returned to service, work order {wo}")
            pre = int(rng.integers(30, 65)) if bad else int(rng.integers(130, 190))
            fu = (f"get_work_order(id={wo})", f"Work order {wo}\nType: ladle relining\nPreheating duration: "
                  f"{pre} min (standard: at least 120)\nRelease signed by shift supervisor", bad)
        obs = f"Maintenance log, ladle {e['ladle']}\n" + log(rng, "maint", day, int(rng.integers(3, 6)) * SCALE, extra)
        out.append((f"get_ladle_maintenance(ladle={e['ladle']})", obs, bad, fu))

    elif cause == "scrap_overload":
        w = float(rng.uniform(28, 36)) if bad else float(e["sw"] if e["sw"] == e["sw"] and 0 < e["sw"] < 20 else rng.uniform(8, 17))
        obs = (f"Scrap additions for trip {e['bind']}\n{fmt(t0 - pd.Timedelta(minutes=int(rng.integers(20, 90))))}  "
               f"Steel Turnings  {w:.1f} t  added at {e['plant']}")
        out.append((f"get_scrap_records(trip={e['bind']})", obs, bad, None))
        extra = None
        if mode != "normal":
            mt = newid(rng, "MT")
            extra = (when, f"scrap grab scale out of service, manual loading used, ticket {mt}")
            txt = (f"second grab loaded by mistake, estimated extra {rng.integers(14, 20)} t" if bad
                   else "single grab loaded, weight confirmed against bay scale")
            fu = (f"get_manual_ticket(id={mt})", f"Manual loading ticket {mt}\nOperator note: {txt}\nChecked by scrap yard foreman", bad)
        obs = f"Shift report, {e['plant']}, {day}\n" + log(rng, "shift", day, int(rng.integers(5, 9)) * SCALE, extra)
        out.append((f"get_shift_report(plant={e['plant']}, date={day})", obs, bad, fu))

    elif cause == "transit_delay":
        stops = ["ironworks tapping bay", "junction north", "weighbridge", "junction south", "steelworks reception"]
        t, lines = t0 - pd.Timedelta(minutes=30), []
        for i, s in enumerate(stops * (2 * SCALE)):
            gap = int(rng.integers(6, 22))
            if bad and i == 3:
                gap = int(rng.integers(95, 170))
            t += pd.Timedelta(minutes=gap)
            lines.append(f"{fmt(t)}  car {e['car']} passed {s}")
        out.append((f"get_car_log(car={e['car']}, date={day})", f"Movement log, car {e['car']} ({e['carname']})\n" + "\n".join(lines), bad, None))
        extra = None
        if mode != "normal":
            inc = newid(rng, "INC")
            extra = (when, f"car {e['car']} stopped on main line, incident {inc} opened")
            txt = (f"axle bearing overheated, loaded ladle held {rng.integers(90, 160)} min before tow" if bad
                   else "false hot-box alarm, car released after 4 min, empty run")
            fu = (f"get_incident(id={inc})", f"Incident {inc}\nSummary: {txt}\nClosed by rail dispatcher", bad)
        obs = f"Dispatch log, {e['plant']}, {day}\n" + log(rng, "dispatch", day, int(rng.integers(5, 9)) * SCALE, extra)
        out.append((f"get_dispatch_log(plant={e['plant']}, date={day})", obs, bad, fu))

    elif cause == "sensor_fault":
        h = D[(D.plant == e["plant"]) & (D.full > t0 - pd.Timedelta(hours=5)) & (D.full < t0 + pd.Timedelta(hours=5))
              & (D.bind != e["bind"])].head(int(rng.integers(8, 13)) * SCALE)
        lines = []
        for x in h.itertuples():
            st = x.steel - (rng.integers(90, 150) if bad and abs((x.full - t0).total_seconds()) < 7200 else 0)
            lines.append(f"{fmt(x.full)}  trip {x.bind}  ladle {x.ladle}  tap {x.hot:.0f} C  at steelworks {st:.0f} C")
        out.append((f"get_plant_trips(plant={e['plant']}, around={fmt(t0)})", f"Trips received at {e['plant']}\n" + "\n".join(lines), bad, None))
        extra = None
        if mode != "normal":
            st = newid(rng, "ST")
            extra = (when, f"reception thermocouple drift alarm raised, ticket {st}")
            txt = (f"probe holder cracked, readings low by about {rng.integers(90, 140)} C until replaced" if bad
                   else "alarm caused by loose connector, readings verified against reference, no offset")
            fu = (f"get_sensor_ticket(id={st})", f"Sensor ticket {st}\nFinding: {txt}\nClosed by instrumentation", bad)
        obs = f"Sensor status, {e['plant']}, {day}\n" + log(rng, "sensor", day, int(rng.integers(4, 8)) * SCALE, extra)
        out.append((f"get_sensor_status(plant={e['plant']}, date={day})", obs, bad, fu))

    else:  # furnace_outage
        lines = []
        for i in range(int(rng.integers(7, 12)) * SCALE):
            t = t0 + pd.Timedelta(minutes=int(rng.integers(-240, 240)))
            w = int(rng.integers(150, 260)) if bad and abs((t - t0).total_seconds()) < 5400 else int(rng.integers(25, 110))
            lines.append((t, f"ladle J{rng.integers(1, 60):04d} waited {w} min before charging"))
        lines.append((t0, f"ladle {e['ladle']} waited {int(rng.integers(160, 260)) if bad else int(rng.integers(30, 110))} min before charging"))
        obs = f"Charging queue, {e['plant']}, {day}\n" + "\n".join(f"{fmt(t)}  {x}" for t, x in sorted(lines))
        out.append((f"get_queue_log(plant={e['plant']}, date={day})", obs, bad, None))
        extra = None
        if mode != "normal":
            o = newid(rng, "OUT")
            extra = (when, f"converter unplanned stop, outage {o} logged")
            txt = (f"hood cooling leak, converter down {rng.integers(120, 200)} min, ladles queued" if bad
                   else "interlock test, converter restarted after 6 min, no queue")
            fu = (f"get_outage(id={o})", f"Outage {o}\nCause: {txt}\nReported by steelmaking shift lead", bad)
        obs = f"Furnace schedule, {e['plant']}, {day}\n" + log(rng, "furnace", day, int(rng.integers(4, 8)) * SCALE, extra)
        out.append((f"get_furnace_schedule(plant={e['plant']}, date={day})", obs, bad, fu))
    return out


def entity(r):
    return dict(bind=r.bind, ladle=r.ladle, car=r.car, carname=r.carname, plant=r.plant, t0=r.full,
                day=pd.Timestamp(r.full).strftime("%Y-%m-%d"), empty=r.empty, sw=r.sw)


def first_record(r, steel):
    return (f"Trip {r.bind}\nLadle: {r.ladle}   Car: {r.car} ({r.carname})   Destination: {r.plant}\n"
            f"Tap {r.tap}, ladle full {fmt(r.full)}, arrived {fmt(r.arrive)}\n"
            f"Hot metal temperature at tap: {r.hot:.0f} C\nTemperature at steelworks: {steel:.0f} C\n"
            f"Net weight: {r.net:.1f} t\nQuality flag: " + ("abnormal temperature loss" if r.hot - steel > 285 else "none"))


def scenario(rng, D, sid):
    r = D.iloc[int(rng.integers(2000, len(D)))]
    e, cause = entity(r), str(rng.choice(CAUSES))
    steel = r.hot - int(rng.integers(295, 365))
    first = first_record(r, steel)
    segs = [dict(action=f"get_trip(id={r.bind})", obs=first, key=True)]

    groups = []  # each group: list of segments kept in order; follow-ups may be detached later
    for c in rng.permutation(CAUSES):
        mode = "true" if c == cause else ("herring" if rng.random() < 0.3 else "normal")
        calls = block(rng, D, e, c, mode)
        groups.append(([calls[i] for i in rng.permutation(len(calls))], True))
    for _ in range(int(rng.integers(4, 9))):  # detours on other ladles / cars / days
        o = entity(D.iloc[int(rng.integers(2000, len(D)))])
        calls = block(rng, D, o, str(rng.choice(CAUSES)), "true" if rng.random() < 0.5 else "normal")
        calls = [calls[i] for i in rng.permutation(len(calls))][: int(rng.integers(1, 3))]
        groups.append((calls, False))

    late = []
    for gi in rng.permutation(len(groups)):
        calls, main = groups[gi]
        for action, obs, ev, fu in calls:
            segs.append(dict(action=action, obs=obs, key=bool(ev and main)))
            if fu and (main and ev or rng.random() < 0.7):
                s = dict(action=fu[0], obs=fu[1], key=bool(fu[2] and main))
                (segs if rng.random() < 0.7 else late).append(s)  # usually right after its parent
    for s in late:
        segs.insert(int(rng.integers(len(segs) // 2, len(segs) + 1)), s)

    for i, s in enumerate(segs):
        s["step"] = i
        s["text"] = f"ACTION: {s['action']}\nOBSERVATION:\n{s['obs']}"
        s["tokens"] = max(1, len(s["text"]) // 4)  # rough token estimate
    return dict(id=sid, task=TASK.format(bind=r.bind), cause=cause,
                anchor=dict(bind=e["bind"], ladle=e["ladle"], car=e["car"], plant=e["plant"], day=e["day"]),
                segments=segs)


if __name__ == "__main__":
    xlsx, out = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 800
    os.makedirs(out, exist_ok=True)
    D, rng = load(xlsx), np.random.default_rng(0)
    print("clean trips:", len(D))
    with open(os.path.join(out, "trajectories.jsonl"), "w") as f:
        for i in range(n):
            f.write(json.dumps(scenario(rng, D, i)) + "\n")
    print("wrote", n, "scenarios")
