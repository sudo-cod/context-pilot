"""A live tool environment for one investigation: answers any tool call the agent makes.

Calls about the flagged trip's own ladle / car / plant / day return the planted story;
calls about anything else return plausible unrelated records (sometimes with their own anomalies).
"""
import json, zlib
import numpy as np, pandas as pd
from simulate import CAUSES, TASK, block, entity, first_record

PLANTS = ["Steelworks No. 1", "Steelworks No. 2", "Special Plate Steelworks"]
# tool -> (hypothesis it belongs to, description, parameters)
TOOL_SPEC = {
    "get_trip": (None, "Full record of one ladle trip.", {"id": "trip id (BINDCODE)"}),
    "get_ladle_history": ("cold_ladle", "Recent trips of a ladle with idle time before each.", {"ladle": "ladle number, e.g. A09"}),
    "get_ladle_maintenance": ("cold_ladle", "Maintenance log of a ladle.", {"ladle": "ladle number"}),
    "get_work_order": (None, "Details of a maintenance work order.", {"id": "work order id starting with WO-, copied from a record"}),
    "get_scrap_records": ("scrap_overload", "Scrap added to the ladle on a trip.", {"trip": "trip id"}),
    "get_shift_report": ("scrap_overload", "Scrap yard shift report for a plant and day.", {"plant": "plant name", "date": "YYYY-MM-DD"}),
    "get_manual_ticket": (None, "Details of a manual scrap loading ticket.", {"id": "ticket id starting with MT-, copied from a record"}),
    "get_car_log": ("transit_delay", "Movement log of a rail car for a day.", {"car": "car code, e.g. C0013", "date": "YYYY-MM-DD"}),
    "get_dispatch_log": ("transit_delay", "Rail dispatch log for a plant and day.", {"plant": "plant name", "date": "YYYY-MM-DD"}),
    "get_incident": (None, "Details of a rail incident.", {"id": "incident id starting with INC-, copied from a record"}),
    "get_plant_trips": ("sensor_fault", "Other trips received at a plant around a time, with temperatures.", {"plant": "plant name", "around": "YYYY-MM-DD HH:MM"}),
    "get_sensor_status": ("sensor_fault", "Sensor alarms and checks for a plant and day.", {"plant": "plant name", "date": "YYYY-MM-DD"}),
    "get_sensor_ticket": (None, "Details of a sensor ticket.", {"id": "ticket id starting with ST-, copied from a record"}),
    "get_queue_log": ("furnace_outage", "Waiting times of ladles before charging, for a plant and day.", {"plant": "plant name", "date": "YYYY-MM-DD"}),
    "get_furnace_schedule": ("furnace_outage", "Converter schedule and stops for a plant and day.", {"plant": "plant name", "date": "YYYY-MM-DD"}),
    "get_outage": (None, "Details of a converter outage.", {"id": "outage id starting with OUT-, copied from a record"}),
}
ID_PREFIX = {"get_work_order": "WO", "get_manual_ticket": "MT", "get_incident": "INC", "get_sensor_ticket": "ST",
             "get_outage": "OUT"}


def schemas():
    """Tool definitions in the OpenAI-compatible function-calling format."""
    out = []
    for name, (_, desc, params) in TOOL_SPEC.items():
        props = {k: ({"type": "string", "enum": PLANTS} if k == "plant" else {"type": "string", "description": v}) for k, v in params.items()}
        out.append({"type": "function", "function": {"name": name, "description": desc,
                    "parameters": {"type": "object", "properties": props, "required": list(params)}}})
    out.append({"type": "function", "function": {"name": "submit_answer", "description": "Finish the investigation.",
                "parameters": {"type": "object", "required": ["root_cause", "evidence", "explanation"], "properties": {
                    "root_cause": {"type": "string", "enum": CAUSES + ["unknown"]},
                    "evidence": {"type": "array", "items": {"type": "string"}, "description": "tool calls or record ids that support the cause"},
                    "explanation": {"type": "string"}}}}})
    return out


class World:
    def __init__(self, D, sid, seed=1):
        self.D, self.sid = D, sid
        rng = np.random.default_rng([seed, sid])
        self.r = D.iloc[int(rng.integers(2000, len(D)))]
        self.e, self.cause = entity(self.r), str(rng.choice(CAUSES))
        self.steel = self.r.hot - int(rng.integers(295, 365))
        self.task = TASK.format(bind=self.e["bind"])
        self.anchor = {k: self.e[k] for k in ("bind", "ladle", "car", "plant", "day")}
        # a trip that crosses midnight shows two dates in its record; either one is the trip's own day
        self.days = {self.e["day"], pd.Timestamp(self.r.arrive).strftime("%Y-%m-%d")}
        self.main, self.docs, self.cache = {}, {}, {}
        for c in CAUSES:
            mode = "true" if c == self.cause else ("herring" if rng.random() < 0.3 else "normal")
            self._store(block(rng, D, self.e, c, mode), self.main, own=True)

    def _store(self, calls, table, own):
        for action, obs, ev, fu in calls:
            table[action.split("(")[0]] = (obs, bool(ev and own))
            if fu: self.docs[fu[0].split("id=")[1].rstrip(")")] = (fu[1], bool(fu[2] and own))

    def call(self, tool, a):
        """Returns (observation text, is_key_evidence)."""
        try:
            return self._call(tool, {k: str(v).strip() for k, v in a.items()})
        except Exception as ex:                             # bad arguments from the model
            return f"Error: {type(ex).__name__}: {ex}", False

    def _call(self, tool, a):
        e, D = self.e, self.D
        if tool not in TOOL_SPEC: return f"Error: unknown tool {tool}", False
        cause = TOOL_SPEC[tool][0]
        if tool == "get_trip":
            if a["id"] == e["bind"]: return first_record(self.r, self.steel), True
            x = D[D.bind == a["id"]]
            return (first_record(x.iloc[0], x.iloc[0].steel), False) if len(x) else (f"No trip found with id {a['id']}", False)
        if cause is None:                                   # id lookups: the id must be of this tool's kind
            if not a["id"].startswith(ID_PREFIX[tool] + "-"):
                right = next((t for t, p in ID_PREFIX.items() if a["id"].startswith(p + "-")), None)
                return f"Error: {tool} only accepts {ID_PREFIX[tool]}- ids" + (f"; use {right} for {a['id']}" if right else ""), False
            return self.docs.get(a["id"], (f"No record found with id {a['id']}", False))

        own = {"ladle": a.get("ladle") == e["ladle"], "trip": a.get("trip") == e["bind"],
               "car": a.get("car") in (e["car"], e["carname"]) and a.get("date") in self.days,
               "plant": a.get("plant") == e["plant"] and (a.get("date") in self.days or
                        ("around" in a and abs((pd.Timestamp(a["around"]) - e["t0"]).total_seconds()) < 12 * 3600))}
        if own[next(k for k in ("ladle", "trip", "car", "plant") if k in a)]:
            return self.main[tool]

        key = tool + json.dumps(a, sort_keys=True)          # some other ladle / car / plant / day
        if key not in self.cache:
            rng = np.random.default_rng([self.sid, zlib.crc32(key.encode())])
            if "ladle" in a: x = D[D.ladle == a["ladle"]]
            elif "trip" in a: x = D[D.bind == a["trip"]]
            elif "car" in a: x = D[(D.car == a["car"]) | (D.carname == a["car"])]
            else: x = D[D.plant == a["plant"]]
            if not len(x): return "No records found", False
            x = x[x.full <= e["t0"]].tail(1) if "ladle" in a and (x.full <= e["t0"]).any() else x.sample(1, random_state=int(rng.integers(1 << 30)))
            o = entity(x.iloc[0])
            when = a.get("date") or a.get("around")
            if when:
                o["t0"] = pd.Timestamp(when) if "around" in a else pd.Timestamp(when) + pd.Timedelta(hours=int(rng.integers(6, 18)))
                o["day"] = o["t0"].strftime("%Y-%m-%d")
            tmp = {}
            self._store(block(rng, D, o, cause, "true" if rng.random() < 0.3 else "normal"), tmp, own=False)
            self.cache[key] = tmp[tool]
        return self.cache[key]
