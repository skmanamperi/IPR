"""
Stage 2 - Filter, de-duplicate and balance raw trajectories, then export in AgentBank format.

    python filter_trajectories.py --raw raw_trajectories.jsonl --target 2000 \
        --compliance project_compliance.json --out hvac_agentbank.jsonl

    # optional: LLM-as-judge check that each reward label matches its content
    python filter_trajectories.py ... --judge-provider anthropic --judge-model <model-id>

Outputs
    hvac_agentbank.jsonl   AgentBank records (task_id, task_instruction, reward, conversations, meta)
    hvac_agentbank.txt     readable version for spot checks
    filter_report.json     rejection reasons and final balance
"""

try:  # read OPENAI_API_KEY / ANTHROPIC_API_KEY from a .env file next to the code, if there is one
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import argparse
import json
import os
import random
import re
import statistics
from collections import Counter, defaultdict

from generate_trajectories import (ACTIONS, CALENDARS, REWARD_MIX, UNCERTAINTIES, call_llm, describe_calendar,
                                   parse_json)

ACTION_RE = re.compile(r"^(" + "|".join(ACTIONS) + r")\[[^\[\]]{3,}\]$")
TIME_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
EVENT_DAY_RE = re.compile(r"Day\s+(\d+),\s*(\d{1,2}):(\d{2})")
CLAUSE_RE = re.compile(r"\b(clause|section|part|table)\s+[A-Z]?\d+(\.\d+)*", re.I)
STANDARD_RE = re.compile(r"\bAS(?:/NZS)?\s?\d{3,5}(?:\.\d+)*", re.I)
CODE_RE = re.compile(r"\bHVAC-\d+")
BANNED = ["workface", "trunk crew", "promised time"]

TRADE_WORDS = {
    "Electrical": ["electric"], "Plumbing": ["plumb", "drain"], "Fire protection": ["sprinkler", "fire"],
    "Ceilings": ["ceiling", "plasterboard", "plaster"], "Controls": ["controls", "sensor", "motor"],
    "Mechanical plant": ["unit", "plant"], "Crane": ["crane", "hoist"], "Formwork": ["formwork"],
    "Reinforcement": ["reinforcement", "steel fixer"], "Concrete": ["concrete", "pour", "slab"],
    "Structural steel": ["steel"],
}


def _clean_time(value):
    """Accept 7:00, 07:00, 7:00am, 3:30 pm, 07:00:00 and return HH:MM (24-hour), or the original if unreadable."""
    m = re.match(r"^\s*(\d{1,2})[:.](\d{2})(?::\d{2})?\s*([ap]\.?m\.?)?\s*$", str(value or ""), re.I)
    if not m:
        return value
    h, mi, ampm = int(m[1]), int(m[2]), (m[3] or "").lower().replace(".", "")
    if ampm == "pm" and h < 12:
        h += 12
    if ampm == "am" and h == 12:
        h = 0
    return f"{h:02d}:{mi:02d}"


def normalise(t):
    """Fix harmless format differences in model output before checking (in place)."""
    for o in [t.get("initial_observation") or {}] + [s.get("observation") or {} for s in t.get("steps") or []]:
        if isinstance(o.get("day"), str) and o["day"].strip().lstrip("Dday ").isdigit():
            o["day"] = int(o["day"].strip().lstrip("Dday "))
        o["time"] = _clean_time(o.get("time"))
        for key in ("event", "non_working"):
            if isinstance(o.get(key), str) and o[key].strip().lower() in ("", "null", "none", "n/a"):
                o[key] = None
    for s_ in t.get("steps") or []:
        a = (s_.get("action") or "").strip()
        m = re.match(r"^(\w+)\s*\[", a)
        if m:  # "Check [x]" -> "check[x]"
            a = m[1].lower() + a[m.end() - 1:]
        s_["action"] = a
    for key in ("actual_finish_day", "planned_finish_day"):
        if isinstance(t.get(key), str) and t[key].strip().isdigit():
            t[key] = int(t[key])


def minutes(day, hhmm, non_working=None):
    """Ordering key. Work on a weekend or RDO sits after the working day it follows."""
    m = TIME_RE.match(hhmm or "")
    if not m or not isinstance(day, int):
        return None
    return (day - 1) * 3000 + (1440 if non_working else 0) + int(m[1]) * 60 + int(m[2])


def hours(seed):
    c = CALENDARS[seed.get("calendar", "site_5d")]
    to_min = lambda t: int(t[:2]) * 60 + int(t[3:])
    return to_min(c["start"]), to_min(c["end"])


def working_minutes(day, hhmm, seed, non_working=None):
    """Minutes of working time on the task calendar since Day 1 start; time outside hours is clamped to the day."""
    start, end = hours(seed)
    h, m = map(int, hhmm.split(":"))
    clock_min = end if non_working else min(max(h * 60 + m, start), end)
    return (day - 1) * (end - start) + clock_min - start


def all_text(t):
    parts = [t["initial_observation"]["text"], t.get("final_outcome", "")]
    for s in t["steps"]:
        parts += [s["thought"], s["action"], s["observation"]["text"]]
    return " ".join(parts)


def norm_std(s):
    return re.sub(r"[\s/]|NZS", "", s.upper())


def normalise_novel(entries, factor):
    """Accept the shapes models actually return: a dict with other key names, or a plain sentence."""
    out = []
    for e in entries or []:
        if isinstance(e, str) and e.strip():
            out.append({"factor": factor, "description": e.strip(), "step": None})
        elif isinstance(e, dict):
            desc = next((str(v) for k, v in e.items()
                         if k.lower() in ("description", "disruption", "name", "event", "text") and v), "")
            fac = next((str(v) for k, v in e.items() if "factor" in k.lower() or k.lower() in ("type", "category")), factor)
            step = next((v for k, v in e.items() if "step" in k.lower()), None)
            fac = factor if factor.lower() in fac.lower() else fac  # "Technical factor" -> "Technical"
            if desc:
                out.append({"factor": fac, "description": desc, "step": step})
    return out


# ---------------------------------------------------------------------------
# Rule checks
# ---------------------------------------------------------------------------
def check(rec, comp):
    seed, t = rec["seed"], rec["trajectory"]
    if t is None:
        return [f"generation failed: {rec.get('error')}"]
    errs = []
    try:
        steps = t["steps"]
        init = t["initial_observation"]
        normalise(t)
    except (KeyError, TypeError, AttributeError):
        return ["missing fields"]

    lo, hi = seed["step_range"]
    if not lo - 1 <= len(steps) <= hi + 2:   # allow one step fewer or two more than asked
        errs.append(f"step count {len(steps)} outside {lo}-{hi}")

    for i, s in enumerate(steps, 1):
        if not ACTION_RE.match(s.get("action", "").strip()):
            errs.append(f"action not in verb[details] form (step {i}: {s.get('action', '')[:60]})")
            break

    # time
    obs = [init] + [s["observation"] for s in steps]
    times = [minutes(o.get("day"), o.get("time"), o.get("non_working")) for o in obs]
    if None in times:
        return errs + ["bad time format"]
    if any(b <= a for a, b in zip(times, times[1:])):
        errs.append("observation times do not move forward")

    # Earlier events. Time order is a property of the record itself, so instead of rejecting a mismatch we
    # (1) drop event times that are not actually earlier than their observation, then
    # (2) set the record's time order from what it really contains.
    valid = 0
    for s, tm in zip(steps, times[1:]):
        ev = s["observation"].get("event")
        if not ev:
            continue
        m = EVENT_DAY_RE.search(str(ev))
        if m and (int(m[1]) - 1) * 3000 + int(m[2]) * 60 + int(m[3]) >= tm:
            s["observation"]["event"] = None      # not earlier, so not a valid earlier event
        else:
            valid += 1
    if valid and seed["time_order"] == "sequential":
        seed["time_order"], seed["n_retro"], seed["time_order_relabelled"] = "non-sequential", valid, True
    elif seed["time_order"] == "non-sequential" and valid < seed["n_retro"]:
        if valid == 0:
            seed["time_order"], seed["n_retro"], seed["time_order_relabelled"] = "sequential", 0, True
        else:
            seed["n_retro"] = valid

    wt = [working_minutes(o["day"], o["time"], seed, o.get("non_working")) for o in obs]
    gaps = [b - a for a, b in zip(wt, wt[1:])]
    if len(gaps) >= 3:
        cv = statistics.pstdev(gaps) / max(statistics.mean(gaps), 1)
        if seed["time_spacing"] == "symmetric" and cv > 0.4:
            errs.append(f"gaps not even (cv={cv:.2f})")
        if seed["time_spacing"] == "non-symmetric" and cv < 0.5:
            errs.append(f"gaps too even (cv={cv:.2f})")

    # times must sit inside the task calendar's hours unless overtime or out-of-calendar work is approved
    start, end = hours(seed)
    for i, o in enumerate(obs):
        if i == 0:
            continue  # the starting situation is not a working step
        h, m = map(int, o["time"].split(":"))
        # outside the calendar's hours needs approved overtime (same rule the judge applies)
        if not o.get("non_working") and not start <= h * 60 + m <= end:
            before = " ".join(x["action"] + " " + x["observation"]["text"] for x in steps[:i]).lower()
            if "overtime" not in before and "approv" not in before:
                errs.append("observation outside calendar hours without approved overtime")
                break

    # a day marked non-working must really be off the task calendar (e.g. not "Saturday" on a 7-day calendar)
    cal_days = CALENDARS[seed.get("calendar", "site_5d")]["days"]
    for s in steps:
        nw = str(s["observation"].get("non_working") or "")
        if nw and nw.upper() != "RDO" and nw[:3].title() in cal_days:
            errs.append(f"{nw} marked as non-working but it is a working day on the task calendar")
            break
        # "Saturday after Day 4" must really fall between Day 4 and Day 5 on the calendar
        names = seed.get("day_names") or []
        d = s["observation"].get("day")
        if nw and nw.upper() != "RDO" and names and isinstance(d, int) and 0 < d < len(names):
            week = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            i, between = week.index(names[d - 1]), []
            while True:
                i = (i + 1) % 7
                if week[i] == names[d] or len(between) > 7:
                    break
                between.append(week[i])
            if nw[:3].title() not in between:
                errs.append(f"{nw} after Day {d} is not between Day {d} and Day {d + 1} on the calendar")
                break

    # site calendar: work outside the task calendar or on the RDO needs approval earlier in the record
    for i, s in enumerate(steps):
        nw = s["observation"].get("non_working")
        if nw:
            before = " ".join(x["action"] + " " + x["observation"]["text"] for x in steps[:i + 1]).lower()
            if "approv" not in before:
                errs.append(f"{nw} work without recorded approval")
                break
            if nw == "RDO" and not seed.get("rdo_after_day"):
                errs.append("RDO work in a task with no RDO")
                break

    # where each disruption first appears (used by the disruption-response ICL experiment)
    ds = t.get("disruption_steps") or []
    if seed["disruptions"] and (not ds or any(not isinstance(i, int) or not 1 <= i <= len(steps) for i in ds)):
        errs.append("disruption_steps missing or invalid")

    # model-created disruption
    if seed.get("novel"):
        factor = seed["disruptions"][-1][0]
        nd = normalise_novel(t.get("novel_disruptions"), factor)
        t["novel_disruptions"] = nd
        known = {d.lower() for d, _ in UNCERTAINTIES[factor]}
        if not nd:
            errs.append("new disruption missing")
        elif nd[0]["factor"].lower() != factor.lower():
            errs.append("new disruption in the wrong factor")
        elif nd[0]["description"].strip().lower() in known:
            errs.append("new disruption repeats the library")

    # reward label consistency
    actual = t.get("actual_finish_day")
    latest = seed["planned_days"] + seed.get("float_days", 0)
    last_day = steps[-1]["observation"].get("day") if steps else None
    if (seed["reward_type"] == "neg_outcome" and isinstance(last_day, int)
            and ("partly complete" in seed["outcome"] or "late" in seed["outcome"]) and last_day < seed["planned_days"]):
        errs.append("failure declared before the planned finish day")
    if seed["reward_type"] in ("positive", "neg_step"):
        if actual is None or actual > latest:
            errs.append("successful label but task not finished on time")
    else:
        if actual is not None and actual <= latest:
            errs.append("failure label but task finished on time")
    if seed["reward_type"] == "neg_step":
        es = t.get("error_steps") or []
        if not es or any(not isinstance(i, int) or not 1 <= i <= len(steps) for i in es):
            errs.append("error_steps missing or invalid")
    elif t.get("error_steps"):
        errs.append("error_steps given for a label without step errors")

    # language and compliance
    text = all_text(t)
    low = text.lower()
    for w in BANNED:
        if w in low:
            errs.append(f"banned phrase: {w}")
    # placeholder or instruction wording only; ordinary phrases like "need to verify the certificates" are fine
    leak = re.search(r"TO VERIFY|(still |marked |listed )(as )?to (be )?verif|(yet )?to be verified|"
                     r"\bstep reward\b|\breward label\b", text)
    if leak:
        errs.append(f"prompt wording leaked into the text: {leak.group().strip()}")
    if any(re.search(r",?\s+then\s+", st.get("action", "")) for st in steps):
        errs.append("two actions joined with 'then' in one step")
    if CODE_RE.search(text):
        errs.append("activity code in text")
    if CLAUSE_RE.search(text):
        errs.append("clause or section number mentioned")
    verified = bool((comp or {}).get("verified"))
    allowed = {norm_std(m.group()) for x in comp.get("standards", []) for m in STANDARD_RE.finditer(x)} if verified else set()
    for m in STANDARD_RE.finditer(text):
        cited = norm_std(m.group())
        # a listed series ("AS 1682") also allows its parts ("AS 1682.2"); a listed part allows only itself
        if cited not in allowed and not any("." not in a and cited.startswith(a + ".") for a in allowed):
            errs.append(f"standard not in verified inputs: {m.group()}")
    if "NCC" in text:
        if not (verified and comp.get("ncc_edition")):
            errs.append("NCC named without a verified edition")
        else:
            ok_years = set(re.findall(r"\d{4}", comp["ncc_edition"]))
            for y in re.findall(r"NCC\s?(\d{4})", text):
                if y not in ok_years:
                    errs.append(f"NCC edition {y} does not match the project")

    # interaction with other trades
    if not any(w in low for tr in seed["trades"] for w in TRADE_WORDS.get(tr, [])):
        errs.append("no interaction with the listed trades")

    # simple sentence hygiene
    for s in steps:
        for field in (s["thought"], s["observation"]["text"]):
            f = field.strip()
            if not f or not f[0].isupper() or f[-1] not in ".!?":
                errs.append("sentence not capitalised or not ended with a full stop")
                break
        else:
            continue
        break
    return errs


# ---------------------------------------------------------------------------
# Near-duplicate removal (within the same task instruction)
# ---------------------------------------------------------------------------
def shingles(t, n=4):
    words = re.findall(r"[a-z]+", " ".join(s["thought"] + " " + s["action"] for s in t["steps"]).lower())
    return {tuple(words[i:i + n]) for i in range(max(len(words) - n + 1, 1))}


def dedupe(records, threshold):
    groups, keep, dropped = defaultdict(list), [], 0
    for r in records:
        sh = shingles(r["trajectory"])
        group = groups[r["seed"]["task_instruction"].split(" in the ")[0]]
        if any(len(sh & g) / max(len(sh | g), 1) > threshold for g in group):
            dropped += 1
            continue
        group.append(sh)
        keep.append(r)
    return keep, dropped


# ---------------------------------------------------------------------------
# Optional LLM-as-judge label check
# ---------------------------------------------------------------------------
JUDGE_PROMPT = """You are checking a construction execution record used as training data for a scheduling agent.

Reward rule: 1.0 only if every step is correct for Australian commercial HVAC ductwork practice and the task finishes
by its planned finish plus float, without delaying the next activity. 0.0 if the outcome is unsuccessful or late, or if
any step is incorrect, even when the outcome looks fine.

A step is incorrect if it:
- breaks a project requirement or site rule listed below, or is plainly unsafe;
- is out of sequence for THIS task (for example closing up work before an inspection this task requires);
- has an approval from the wrong person (for example a design change approved by someone other than the designer);
- contradicts the record itself: times or durations that do not add up, a day that does not match the calendar's
  weekdays, or events the record says did not happen.

How to read the record:
- Days are working days on the task's calendar, so consecutive Days can be far apart. On a weekend-only calendar,
  Day 1 (Sun) followed by Day 2 (Sat) is correct: Day 2 is the next Saturday.
- Observations up to 30 minutes before the calendar's start or after its finish are normal (pre-start, pack-up) and
  need no approval. Beyond that, work outside the calendar needs recorded approval.

Do NOT mark a step incorrect for leaving out a test or inspection that belongs to a separate activity in the
programme (for example duct leakage testing is its own activity unless a requirement below or the task instruction
calls for it here). Judge only against the requirements below, the task and general safe practice; do not assume
requirements that are not stated.

Project requirements and site rules:
{rules}

Record:
{record}

Return ONLY JSON: {{"reward": 0.0 or 1.0, "incorrect_steps": [step numbers], "reason": "<one sentence>"}}"""


def judge(rec, provider, model, comp=None):
    from generate_trajectories import compliance_block, site_rules_block
    rules = compliance_block(comp) + "\n" + site_rules_block(comp)
    out = parse_json(call_llm("You are a strict but fair construction quality reviewer.",
                              JUDGE_PROMPT.format(rules=rules, record=render_text(rec)), provider, model, 0.0))
    return float(out["reward"]) == rec["seed"]["reward"], out


# ---------------------------------------------------------------------------
# Balancing
# ---------------------------------------------------------------------------
def balance(records, target, rng):
    by_class = defaultdict(list)
    for r in records:
        by_class[r["seed"]["reward_type"]].append(r)
    out, shortfall = [], {}
    for cls, share in REWARD_MIX.items():
        quota = round(target * share)
        strata = defaultdict(list)
        for r in by_class[cls]:
            s = r["seed"]
            strata[(s["complexity"], s["time_order"], s["time_spacing"], s["activity_code"])].append(r)
        for v in strata.values():
            rng.shuffle(v)
        keys = list(strata)
        rng.shuffle(keys)
        picked = []
        while len(picked) < quota and any(strata[k] for k in keys):
            for k in keys:  # round-robin across strata keeps every combination represented
                if strata[k] and len(picked) < quota:
                    picked.append(strata[k].pop())
        if len(picked) < quota:
            shortfall[cls] = quota - len(picked)
        out += picked
    rng.shuffle(out)
    return out, shortfall


# ---------------------------------------------------------------------------
# AgentBank rendering
# ---------------------------------------------------------------------------
def clock(day, hhmm, names=None):
    h, m = map(int, hhmm.split(":"))
    suffix = "am" if h < 12 else "pm"
    wd = f" ({names[day - 1]})" if names and 0 < day <= len(names) else ""
    return f"Day {day}{wd}, {(h % 12) or 12}:{m:02d}{suffix}"


def obs_text(o, names=None):
    stamp = clock(o["day"], o["time"], names)
    if o.get("non_working"):
        h, m = map(int, o["time"].split(":"))
        stamp = f"{o['non_working']} after Day {o['day']}, {(h % 12) or 12}:{m:02d}{'am' if h < 12 else 'pm'}"
    text = f"[{stamp}] {o['text']}"
    if o.get("event"):
        text += f" (event: {o['event']})"
    return text


def context_line(s):
    latest = s["planned_days"] + s.get("float_days", 0)
    lines = [f"Calendar: {describe_calendar(s.get('calendar', 'site_5d'))}",
             f"Planned finish: Day {s['planned_days']}. Float: {s.get('float_days', 0)} day(s), "
             f"so the latest finish is Day {latest}.",
             f"Previous activity: {s['predecessors']}. Next activity: {s['successors']}."]
    if s.get("other_calendar"):
        lines.append(f"{s['other_calendar'][0]}: {describe_calendar(s['other_calendar'][1])}")
    return "\n".join(lines)


def step_rewards(rec):
    """Step-level labels: 1.0 for a correct step, 0.0 for a step listed in error_steps."""
    errors = set(rec["trajectory"].get("error_steps") or [])
    return [0.0 if i in errors else 1.0 for i in range(1, len(rec["trajectory"]["steps"]) + 1)]


def to_agentbank(rec):
    s, t = rec["seed"], rec["trajectory"]
    names = s.get("day_names")
    conv = [{"from": "human", "value":
             f"Task Instruction: {s['task_instruction']}\n{context_line(s)}\n"
             f"Observation: {obs_text(t['initial_observation'], names)}\n"
             f"What is your next step? Let's think before acting."}]
    for st, r in zip(t["steps"], step_rewards(rec)):
        conv.append({"from": "gpt", "value": f"Thought: {st['thought']}\nAction: {st['action']}", "step_reward": r})
        conv.append({"from": "human", "value": f"Observation: {obs_text(st['observation'], names)}"})
    return {
        "task_id": s["task_id"],
        "task_instruction": s["task_instruction"],
        "reward": s["reward"],
        "conversations": conv,
        "meta": {
            "reward_type": s["reward_type"], "error_steps": t.get("error_steps", []),
            "step_rewards": step_rewards(rec), "calendar": s.get("calendar"), "other_calendar": s.get("other_calendar"),
            "complexity": s["complexity"], "activity": s["activity_code"], "zone": s["zone"],
            "factors": [f for f, _ in s["disruptions"]], "disruptions": [d for _, d in s["disruptions"]],
            "trades": s["trades"], "time_order": s["time_order"], "time_spacing": s["time_spacing"],
            "planned_finish_day": t.get("planned_finish_day"), "float_days": s.get("float_days"),
            "actual_finish_day": t.get("actual_finish_day"),
            "rdo_after_day": s.get("rdo_after_day"),
            "start_condition": s.get("start_condition"), "crew": s.get("crew"),
            "project_stage": s.get("project_stage"), "season": s.get("season"), "safety_practice": s.get("safety_practice"),
            "compliance_point": s.get("compliance_point"),
            "novel_disruptions": t.get("novel_disruptions", []),
            "disruption_steps": t.get("disruption_steps", []),
            "final_outcome": t.get("final_outcome"),
        },
    }


def render_text(rec):
    s, t = rec["seed"], rec["trajectory"]
    names = s.get("day_names")
    lines = [f"Task ID: {s['task_id']}", f"Task Instruction: {s['task_instruction']}", f"Reward: {s['reward']}",
             context_line(s), "", f"Observation: {obs_text(t['initial_observation'], names)}"]
    for i, (st, r) in enumerate(zip(t["steps"], step_rewards(rec)), 1):
        lines += [f"Thought: {st['thought']}", f"Action: {st['action']}   [step {i} reward: {r}]",
                  f"Observation: {obs_text(st['observation'], names)}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="raw_trajectories.jsonl")
    ap.add_argument("--target", type=int, default=2000)
    ap.add_argument("--compliance", default=None)
    ap.add_argument("--out", default="hvac_agentbank.jsonl")
    ap.add_argument("--dup-threshold", type=float, default=0.6)
    ap.add_argument("--judge-provider", default=None)
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--judge-workers", type=int, default=8, help="records judged at the same time")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--test-share", type=float, default=0.1, help="share for the test split")
    ap.add_argument("--eval-share", type=float, default=0.1, help="share for the eval (validation) split")
    ap.add_argument("--holdout-activities", default="", help="comma-separated activity codes kept only in the test set")
    args = ap.parse_args()

    comp = json.load(open(args.compliance)) if args.compliance else None
    out_dir = os.path.dirname(args.out) or "."
    os.makedirs(out_dir, exist_ok=True)
    raw = [json.loads(l) for l in open(args.raw) if l.strip()]
    reasons, passed = Counter(), []
    examples = {}
    for r in raw:
        errs = check(r, comp)
        if errs:
            for e in errs:
                key = re.sub(r"\s*\(.*$", "", e).split(":")[0]   # group "gaps not even (cv=0.47)" etc.
                reasons[key] += 1
                examples.setdefault(key, f"{r['seed']['task_id']}: {e}")
        else:
            passed.append(r)

    n_rule_pass = len(passed)
    passed, n_dup = dedupe(passed, args.dup_threshold)

    if args.judge_provider:
        # Verdicts are saved to judge_verdicts.jsonl as they arrive, so an interrupted run continues where it
        # stopped. Several records are judged at once (--judge-workers).
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import threading, time
        vpath = os.path.join(out_dir, "judge_verdicts.jsonl")
        cached = {}
        if os.path.exists(vpath):
            for line in open(vpath):
                if line.strip():
                    v = json.loads(line)
                    cached[v["task_id"]] = v
        todo = [r for r in passed if r["seed"]["task_id"] not in cached]
        print(f"Judge: {len(cached)} verdicts already saved, {len(todo)} records to check "
              f"with {args.judge_workers} at a time")
        lock, errors, done, t0 = threading.Lock(), [], 0, time.time()

        def run(r):
            ok, verdict = judge(r, args.judge_provider, args.judge_model, comp)
            return {"task_id": r["seed"]["task_id"], "label": r["seed"]["reward"],
                    "reward_type": r["seed"]["reward_type"], **verdict}

        with open(vpath, "a") as vf, ThreadPoolExecutor(args.judge_workers) as ex:
            futures = {ex.submit(run, r): r for r in todo}
            for fut in as_completed(futures):
                r = futures[fut]
                try:
                    v = fut.result()
                except Exception as e:  # a failed call is not a disagreement: report it and keep going
                    with lock:
                        errors.append((r["seed"]["task_id"], e))
                        if len(errors) == 1:
                            print(f"Judge call failed: {type(e).__name__}: {e}")
                        if len(errors) >= 3 and done == 0:
                            ex.shutdown(cancel_futures=True)
                            raise SystemExit("The first 3 judge calls all failed, so stopping. Check the API key "
                                             "in .env, that the 'anthropic' or 'openai' package is installed, "
                                             "and the model name.")
                    continue
                with lock:
                    cached[v["task_id"]] = v
                    vf.write(json.dumps(v) + "\n")
                    vf.flush()
                    done += 1
                    if done % 50 == 0 or done == len(todo):
                        rate = (time.time() - t0) / done
                        print(f"  judged {done}/{len(todo)}, about {rate * (len(todo) - done) / 60:.0f} min left")

        judged, n_dis = [], 0
        for r in passed:
            v = cached.get(r["seed"]["task_id"])
            if v is None:  # its call failed; re-running the filter will try it again
                reasons["judge call failed"] += 1
                examples.setdefault("judge call failed", r["seed"]["task_id"])
                continue
            if float(v.get("reward", -1)) == r["seed"]["reward"]:
                judged.append(r)
            else:
                n_dis += 1
                reasons["judge disagrees with reward label"] += 1
                examples.setdefault("judge disagrees with reward label",
                                    f"{v['task_id']}: judge {v.get('reward')} vs label {v['label']} - {v.get('reason', '')}")
        passed = judged
        print(f"Judge: {len(cached)} checked, {n_dis} disagreed, {len(errors)} calls failed "
              f"(re-run the same command to retry failed ones). Verdicts in {vpath}")

    final, shortfall = balance(passed, args.target, random.Random(args.seed))

    with open(args.out, "w") as f:
        for r in final:
            f.write(json.dumps(to_agentbank(r)) + "\n")

    # train / eval / test split, stratified by reward class and task type, so every kind of scenario appears in
    # every split in the same proportions. Held-out activities (if any) go to test only.
    rng = random.Random(args.seed)
    held = {a.strip() for a in args.holdout_activities.split(",") if a.strip()}
    splits = {"train": [], "eval": [], "test": [r for r in final if r["seed"]["activity_code"] in held]}
    groups = defaultdict(list)
    for r in final:
        if r["seed"]["activity_code"] not in held:
            groups[(r["seed"]["reward_type"], r["seed"]["activity_code"])].append(r)
    position = 0
    for key in sorted(groups):
        rng.shuffle(groups[key])
        for r in groups[key]:
            share = (position % 20) / 20  # 20-slot cycle keeps the proportions exact across small groups
            position += 1
            if share < args.test_share:
                splits["test"].append(r)
            elif share < args.test_share + args.eval_share:
                splits["eval"].append(r)
            else:
                splits["train"].append(r)
    for name, part in splits.items():
        rng.shuffle(part)  # mix classes and task types within each file
        with open(args.out.replace(".jsonl", f"_{name}.jsonl"), "w") as f:
            for r in part:
                f.write(json.dumps(to_agentbank(r)) + "\n")
    print({name: len(part) for name, part in splits.items()})
    with open(args.out.replace(".jsonl", ".txt"), "w") as f:
        f.write("\n\n".join(render_text(r) for r in final))

    report = {
        "raw": len(raw), "passed_rules": n_rule_pass, "near_duplicates_removed": n_dup,
        "final": len(final), "shortfall_by_class": shortfall,
        "rejection_reasons": dict(reasons.most_common()),
        "final_balance": {
            "reward_type": Counter(r["seed"]["reward_type"] for r in final),
            "complexity": Counter(r["seed"]["complexity"] for r in final),
            "time_mode": Counter(f"{r['seed']['time_order']}/{r['seed']['time_spacing']}" for r in final),
            "factor": Counter(f for r in final for f, _ in r["seed"]["disruptions"]),
            "activity": Counter(r["seed"]["activity_code"] for r in final),
            "with_rdo": sum(1 for r in final if r["seed"].get("rdo_after_day")),
            "calendar": Counter(r["seed"].get("calendar") for r in final),
            "with_new_disruption": sum(1 for r in final if r["seed"].get("novel")),
            "with_compliance_point": sum(1 for r in final if r["seed"].get("compliance_point")),
        },
    }
    json.dump(report, open(os.path.join(out_dir, "filter_report.json"), "w"), indent=2, default=dict)
    with open(os.path.join(out_dir, "novel_disruptions_review.jsonl"), "w") as f:  # review these and add good ones to the library
        for r in final:
            if not r["seed"].get("novel"):
                continue  # only scenarios that asked the model to create a disruption
            for d in r["trajectory"].get("novel_disruptions") or []:
                if isinstance(d, dict):
                    f.write(json.dumps({"task_id": r["seed"]["task_id"], "task": r["seed"]["task_instruction"], **d}) + "\n")
    print("Rejection reasons (number of records):")
    for reason, n in reasons.most_common(10):
        print(f"  {n:4d}  {reason}\n          e.g. {examples.get(reason, '')[:200]}")
    print(json.dumps({k: report[k] for k in ("raw", "passed_rules", "near_duplicates_removed", "final",
                                             "shortfall_by_class")}, indent=2))
    if shortfall:
        print("Shortfall: generate more seeds for these classes and re-run the filter.")


if __name__ == "__main__":
    main()