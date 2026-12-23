"""
Stage 1 - Generate raw HVAC ductwork trajectories (thought-action-observation, AgentBank style).

    python generate_trajectories.py --n 2400 --compliance project_compliance.json \
        --provider anthropic --model <model-id> --out raw_trajectories.jsonl --workers 8

    # dry run without an API key
    python generate_trajectories.py --n 300 --provider mock --out raw_mock.jsonl

Stage 2 (filter_trajectories.py) validates, de-duplicates and balances the raw file to 2,000.

Reward definition (AgentBank):
    1.0  every step is correct and the task finishes successfully by its planned finish.
         Disruptions may occur, but they must be handled correctly.
    0.0  (a) unsuccessful outcome: not complete, on hold, failed test, or finished late
         (b) successful, on-time outcome, but one or more intermediate steps are incorrect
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
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

# ---------------------------------------------------------------------------
# 1. Activities and logic (codes are metadata only and never appear in trajectory text)
# ---------------------------------------------------------------------------
ACTIVITIES = {
    "HVAC-01": "review of mechanical drawings and specifications",
    "HVAC-02": "ductwork shop drawing approval",
    "HVAC-03": "coordination of duct routes with other services",
    "HVAC-04": "confirmation of materials, fabrication, delivery and work areas",
    "HVAC-05": "site measurement",
    "HVAC-06": "duct fabrication",
    "HVAC-07": "ductwork delivery and inspection on site",
    "HVAC-08": "set-out of duct routes and hanger positions",
    "HVAC-09": "hanger and support installation",
    "HVAC-10": "main supply and return duct installation",
    "HVAC-11": "riser installation",
    "HVAC-12": "branch duct installation",
    "HVAC-13": "damper, access door and accessory installation",
    "HVAC-14": "joint sealing",
    "HVAC-15": "ductwork and damper inspection",
    "HVAC-16": "duct leakage testing",
    "HVAC-17": "duct insulation",
    "HVAC-18": "diffuser and grille connection",
    "HVAC-19": "equipment and controls connection",
    "HVAC-20": "testing, adjusting and balancing",
    "HVAC-21": "defect close-out and commissioning records",
}

LOGIC = {  # activity -> predecessors (finish-to-start unless the scenario adds overlap)
    "HVAC-02": ["HVAC-01"], "HVAC-03": ["HVAC-02"], "HVAC-04": ["HVAC-03"],
    "HVAC-05": ["HVAC-04"], "HVAC-06": ["HVAC-05"], "HVAC-07": ["HVAC-06"],
    "HVAC-08": ["HVAC-03", "HVAC-05"], "HVAC-09": ["HVAC-08"],
    "HVAC-10": ["HVAC-09", "HVAC-07"], "HVAC-11": ["HVAC-09", "HVAC-07"],
    "HVAC-12": ["HVAC-10"], "HVAC-13": ["HVAC-10", "HVAC-12"],
    "HVAC-14": ["HVAC-12", "HVAC-13"], "HVAC-15": ["HVAC-14"],
    "HVAC-16": ["HVAC-15"], "HVAC-17": ["HVAC-16"], "HVAC-18": ["HVAC-17"],
    "HVAC-19": ["HVAC-18"], "HVAC-20": ["HVAC-19"], "HVAC-21": ["HVAC-20"],
}


def names(codes):
    return ", ".join(ACTIVITIES[c] for c in codes) or "none"


def successors(code):
    return [s for s, p in LOGIC.items() if code in p]


# name, highest level, uses, refurbishment?
BUILDINGS = [
    ("12-storey commercial office building", 12, {"office", "retail", "lobby", "basement", "roof", "plant"}, False),
    ("8-storey hotel", 8, {"hotel", "lobby", "retail", "basement", "roof", "plant", "kitchen"}, False),
    ("mixed-use retail and office building", 9, {"office", "retail", "lobby", "basement", "roof", "plant", "kitchen"}, False),
    ("3-level shopping centre", 3, {"retail", "shop", "basement", "roof", "plant", "kitchen"}, False),
    ("6-storey office building refurbishment", 6, {"office", "retail", "shop", "roof", "plant", "lobby"}, True),
    ("4-level shopping centre refurbishment", 4, {"retail", "shop", "roof", "plant", "kitchen"}, True),
]

USE_WORDS = {"office": ["office", "tenancy"], "retail": ["retail"], "shop": ["shop"], "hotel": ["hotel"],
             "lobby": ["lobby", "reception"], "basement": ["basement"], "roof": ["roof"],
             "plant": ["plant room"], "kitchen": ["kitchen"]}


def building_fits(building, zone, refurb):
    name, top, uses, is_refurb = building
    if is_refurb != refurb:
        return False
    z = zone.lower()
    levels = [int(n) for n in re.findall(r"level[s]?\s+(\d+)", z)] + [int(n) for n in re.findall(r"to\s+(\d+)", z)]
    if levels and max(levels) > top:
        return False
    if "hotel" in z and "hotel" not in uses:
        return False
    for use, words in USE_WORDS.items():
        if any(w in z for w in words) and use not in uses:
            return False
    return True

# ---------------------------------------------------------------------------
# 2. Task families. Tags control which disruptions and errors can apply.
# ---------------------------------------------------------------------------
TASKS = [
    dict(code="HVAC-18", text="Connect flexible ducts to the ceiling diffusers in the {zone} before the ceiling tiles are installed",
         zones=["Level 3 office floor", "Level 4 office floor", "Level 6 tenancy"],
         tags={"ceiling", "height", "inspection", "diffuser"}, days=(1, 2), trades=["Electrical", "Ceilings", "Fire protection"]),
    dict(code="HVAC-12", text="Install additional supply ducts to the {zone} after a client design change",
         zones=["Level 5 tenancy", "Level 2 office floor", "ground floor retail area"],
         tags={"ceiling", "height", "variation", "inspection", "delivery"}, days=(3, 6), trades=["Electrical", "Fire protection", "Ceilings", "Controls"]),
    dict(code="HVAC-10", text="Install the main supply and return ducts in the {zone} ceiling space",
         zones=["Level 2", "Level 3", "Level 7"],
         tags={"ceiling", "height", "delivery", "hoist", "slab_fixing"}, days=(4, 8), trades=["Electrical", "Plumbing", "Fire protection"]),
    dict(code="HVAC-11", text="Install the kitchen exhaust riser through {zone}",
         zones=["Levels 1 to 4", "Levels 2 to 6"],
         tags={"riser", "fire", "steel", "inspection", "hoist"}, days=(5, 10), trades=["Structural steel", "Fire protection", "Concrete"]),
    dict(code="HVAC-11", text="Install the stair pressurisation ductwork in the {zone}",
         zones=["north fire stair", "south fire stair"],
         tags={"riser", "fire", "inspection", "controls"}, days=(4, 7), trades=["Fire protection", "Electrical", "Controls"]),
    dict(code="HVAC-13", text="Install fire dampers in the fire-rated walls around the {zone}",
         zones=["Level 5 core", "Level 2 plant room", "Level 3 corridor"],
         tags={"fire", "damper", "inspection", "ceiling", "controls", "delivery"}, days=(2, 4), trades=["Fire protection", "Ceilings", "Controls"]),
    dict(code="HVAC-16", text="Repair and retest the {zone} supply ductwork after a failed leakage test",
         zones=["Level 3 north", "Level 6 east"],
         tags={"testing", "retest", "ceiling", "inspection"}, days=(1, 3), trades=["Ceilings", "Electrical"]),
    dict(code="HVAC-10", text="Install the car park exhaust ductwork in {zone}",
         zones=["basement level 1", "basement level 2"],
         tags={"basement", "height", "slab_fixing", "delivery"}, days=(4, 8), trades=["Electrical", "Fire protection", "Plumbing"]),
    dict(code="HVAC-03", text="Re-route the return air duct to clear a drainage pipe clash in the {zone}",
         zones=["Level 2 toilets area", "Level 4 kitchen area"],
         tags={"ceiling", "coordination", "inspection"}, days=(1, 3), trades=["Plumbing", "Electrical", "Ceilings"]),
    dict(code="HVAC-09", text="Install duct hangers under the post-tensioned slab in the {zone}",
         zones=["Level 2 west wing", "Level 3 east wing"],
         tags={"slab_fixing", "height", "setout"}, days=(2, 4), trades=["Concrete", "Electrical"]),
    dict(code="HVAC-08", text="Set out and fix duct penetration sleeves before the {zone} slab pour",
         zones=["Level 4", "Level 5", "roof"],
         tags={"slab", "penetration", "setout"}, days=(1, 3), trades=["Formwork", "Reinforcement", "Concrete", "Plumbing"]),
    dict(code="HVAC-17", text="Insulate the {zone} supply ductwork after the leakage test",
         zones=["Level 3 north", "Level 5 south"],
         tags={"insulation", "testing", "ceiling", "delivery"}, days=(2, 4), trades=["Ceilings", "Electrical"]),
    dict(code="HVAC-20", text="Carry out air balancing on the air handling unit serving the {zone}",
         zones=["Level 4 office floor", "hotel lobby", "retail level"],
         tags={"commissioning", "controls", "plant"}, days=(2, 4), trades=["Controls", "Mechanical plant", "Ceilings"]),
    dict(code="HVAC-13", text="Install the outside air intake duct and louvre connection in the {zone}",
         zones=["roof plant room", "Level 8 plant room"],
         tags={"roof", "crane", "steel", "plant"}, days=(2, 4), trades=["Structural steel", "Mechanical plant", "Crane"]),
    dict(code="HVAC-06", text="Fabricate and deliver ductwork for the {zone} using verified site measurements",
         zones=["Level 2", "Level 6", "basement level 1"],
         tags={"fabrication", "delivery", "setout"}, days=(5, 10), trades=["Structural steel", "Electrical"]),
    dict(code="HVAC-19", text="Replace the duct connections to the refrigeration-based air conditioning unit in the {zone}",
         zones=["Level 3 tenancy", "ground floor shop"],
         tags={"refurb", "plant", "unit_connection", "controls", "hoist"}, days=(2, 4), trades=["Mechanical plant", "Electrical", "Controls"]),
    dict(code="HVAC-19", text="Connect the supply and return ducts to the new rooftop air handling unit on the {zone}",
         zones=["main roof", "podium roof"],
         tags={"roof", "crane", "plant", "unit_connection", "controls"}, days=(2, 4), trades=["Mechanical plant", "Crane", "Electrical"]),
    dict(code="HVAC-08", text="Core new duct penetrations through the existing slab in the {zone}",
         zones=["Level 2 refurbishment area", "Level 4 refurbishment area"],
         tags={"refurb", "penetration", "coring", "slab_fixing", "fire", "noise"}, days=(2, 5), trades=["Concrete", "Fire protection", "Electrical"]),
    dict(code="HVAC-21", text="Close out ductwork defects and commissioning records for the {zone} before handover",
         zones=["Level 2 tenancy", "Level 5 office floor"],
         tags={"inspection", "commissioning", "ceiling"}, days=(2, 5), trades=["Ceilings", "Controls", "Fire protection"]),
    dict(code="HVAC-10", text="Install the high-level supply duct across the {zone} using a boom lift",
         zones=["shopping centre central atrium", "hotel lobby atrium"],
         tags={"height", "high_reach", "ceiling", "delivery"}, days=(3, 6), trades=["Electrical", "Fire protection", "Ceilings"]),
    dict(code="HVAC-10", text="Install the supply duct inside the architectural bulkhead in the {zone}",
         zones=["main entry lobby", "hotel reception area"],
         tags={"ceiling", "coordination", "height"}, days=(2, 4), trades=["Ceilings", "Electrical", "Fire protection"]),
]

TRADES = {
    "Electrical": "electricians installing cable trays and lights in the same area",
    "Plumbing": "plumbers installing drainage pipes, which need a fall and usually take priority",
    "Fire protection": "sprinkler and fire-rated wall contractors",
    "Ceilings": "ceiling and plasterboard contractor who closes up after services are inspected",
    "Controls": "controls electrician wiring sensors and damper motors",
    "Mechanical plant": "mechanical plant installers connecting units",
    "Crane": "crane or hoist shared with other trades",
    "Formwork": "formworkers setting up the slab deck",
    "Reinforcement": "steel fixers placing reinforcement around penetrations",
    "Concrete": "concreters, with pour dates and curing times",
    "Structural steel": "steel erectors installing support steel",
}

# ---------------------------------------------------------------------------
# 3. Disruptions by influencing factor: (description, tags required; empty = any task)
# ---------------------------------------------------------------------------
UNCERTAINTIES = {
    "Procurement": [
        ("fire dampers delivered late", {"damper"}),
        ("ductwork delivered in the wrong sheet thickness", {"delivery", "fabrication"}),
        ("fittings missing from the delivery", {"delivery"}),
        ("duct sections dented in transport", {"delivery"}),
        ("delivery truck too long for the loading dock", {"delivery"}),
        ("insulation out of stock at the supplier", {"insulation"}),
        ("longer lead time for galvanised steel sheet at the fabricator", {"fabrication"}),
        ("replacement unit parts not available", {"refurb", "plant"}),
        ("air handling unit delivered with spigot sizes different from the submittal", {"plant"}),
        ("diffusers delivered in the wrong finish colour", {"diffuser"}),
        ("flexible duct delivered in the wrong diameter", {"diffuser"}),
        ("fire-rated penetration sealant on backorder", {"fire", "penetration"}),
        ("threaded rod and anchors run short on site", {"slab_fixing", "height"}),
        ("damper actuators delivered with the wrong voltage", {"controls"}),
        ("supplier changes the duct sealant brand without notice", {"testing", "fabrication"}),
    ],
    "Project Management": [
        ("question about a duct clash not answered by the designer", {"coordination", "ceiling"}),
        ("crew given an old revision of the shop drawing", set()),
        ("shop drawings returned approved with comments that change duct sizes", set()),
        ("site engineer on leave, so approvals take longer", set()),
        ("ceiling contractor brings their start date forward", {"ceiling"}),
        ("look-ahead programme books two trades into the same ceiling area", {"ceiling"}),
        ("builder resequences floor handovers and moves the HVAC work area", {"ceiling", "coordination"}),
        ("variation cost not yet approved", {"variation"}),
        ("client asks for an extra outlet during installation", {"diffuser", "variation"}),
        ("scissor lift booked by another trade for the same day", {"height"}),
        ("hoist booking clashes with a concrete delivery", {"hoist"}),
        ("loading dock double-booked by the site booking system", {"delivery"}),
        ("crane booking clashes with another trade's lift", {"crane"}),
        ("services inspection booked before the area is ready", {"inspection"}),
        ("commissioning plan not issued by the mechanical contractor", {"commissioning"}),
        ("late progress payment makes the subcontractor reduce its crew", set()),
    ],
    "Human": [
        ("one installer absent due to illness", set()),
        ("leading hand moved to another project mid-week", set()),
        ("labour-hire installer arrives without a site induction", set()),
        ("crew tired after several days of overtime and making small errors", set()),
        ("installer cuts a hand on sheet metal and is taken for first aid", set()),
        ("apprentice installs hangers at the wrong spacing", {"slab_fixing", "setout"}),
        ("slower progress than planned on high-level work", {"height", "riser"}),
        ("no licensed elevated work platform operator on shift", {"height"}),
        ("subcontractor crew unfamiliar with the damper installation instructions", {"damper"}),
        ("insulation crew smaller than booked", {"insulation"}),
        ("new crew members misread the duct labelling system", {"ceiling", "inspection"}),
        ("surveyor late providing set-out points", {"setout", "slab"}),
        ("welder for the support steel not available", {"steel"}),
        ("balancing technician unavailable on the booked day", {"commissioning"}),
    ],
    "Environmental": [
        ("rain stops work on the roof", {"roof"}),
        ("lightning in the area stops roof and crane work", {"roof", "crane"}),
        ("high wind stops crane lifts", {"crane"}),
        ("extreme heat limits working hours in the roof space", {"roof"}),
        ("extreme heat in the unventilated ceiling space on the upper floor", {"ceiling", "height"}),
        ("bushfire smoke leads to outdoor work being limited under the air quality advice", {"roof", "crane"}),
        ("strong wind through the open facade makes handling long duct sections unsafe", {"height", "high_reach"}),
        ("heavy rain floods the hoist landing", {"hoist"}),
        ("water entering the basement storage area", {"basement"}),
        ("storm damages materials stored in the laydown area", {"delivery", "fabrication"}),
        ("condensation on cold ducts stops the insulation adhesive from bonding", {"insulation"}),
        ("cold weather slows concrete curing, delaying anchor fixing", {"slab", "slab_fixing"}),
    ],
    "Legal": [
        ("certifier inspection slot not available", {"inspection", "fire"}),
        ("building surveyor questions the fire-rated penetration certificate", {"fire", "penetration"}),
        ("fire engineer requires a different damper type", {"damper"}),
        ("work stopped after another trade's near miss with a dropped object nearby", {"height", "riser"}),
        ("WorkSafe inspector visit pauses work at height on the floor", {"height"}),
        ("union safety representative stops work over missing edge protection", {"roof", "riser"}),
        ("hot works permit not issued because no fire watch is available", {"steel"}),
        ("lift plan rejected by the principal contractor's safety team", {"crane", "hoist"}),
        ("planning permit condition limits crane operating hours", {"crane"}),
        ("coring not allowed during restricted noise hours", {"noise"}),
        ("building owner's tenant rules restrict noisy work to after hours", {"refurb"}),
        ("suspected asbestos found in an existing ceiling space", {"refurb"}),
        ("principal contractor issues revised site rules for elevated work platforms", {"height"}),
        ("dispute over who pays for relocating another trade's services", {"coordination"}),
    ],
    "Technical": [
        ("leakage test does not meet the specified result", {"testing"}),
        ("post-tensioned slab must be scanned before drilling", {"slab_fixing"}),
        ("slab scan finds a post-tensioned cable at a planned hanger position", {"slab_fixing", "coring"}),
        ("ceiling space too shallow for the specified duct size", {"ceiling"}),
        ("structural beam deeper than shown, blocking the duct route", {"ceiling", "coordination"}),
        ("coordination model does not match installed services", {"coordination", "ceiling"}),
        ("penetration detail does not match the approved fire-rated system", {"fire", "penetration"}),
        ("sleeve positions shifted when the slab was poured", {"slab", "penetration"}),
        ("riser shaft smaller than shown on the architectural drawings", {"riser"}),
        ("existing ductwork does not match the as-built drawings", {"refurb"}),
        ("air handling unit spigot location differs from the shop drawing", {"plant"}),
        ("fabricator proposes a new duct sealant that needs approval", {"fabrication", "testing"}),
        ("laser scan shows set-out differs from the drawings", {"setout"}),
        ("flexible duct runs too long for the ceiling grid layout", {"diffuser"}),
        ("airflow readings do not match the design values", {"commissioning"}),
        ("noise from outlets in meeting rooms exceeds the specified level", {"commissioning", "diffuser"}),
        ("building management system points not mapped, so dampers cannot be tested", {"controls", "commissioning"}),
    ],
    "External": [
        ("hoist and crane operators are short over the public holiday period", {"hoist", "crane"}),
        ("language barrier with a new crew member when explaining the work method", set()),
        ("neighbour complaint about noise restricts early starts", {"roof", "noise"}),
        ("shopping centre or hotel management limits work to outside trading hours", {"refurb"}),
        ("council restricts delivery hours because of roadworks", {"delivery", "crane"}),
        ("road closure for a public event blocks deliveries for a day", {"delivery"}),
        ("council footpath occupation permit for the crane is delayed", {"crane"}),
        ("crane on the neighbouring site restricts lifting times", {"crane"}),
        ("transport drivers' industrial action delays deliveries", {"delivery"}),
        ("supplier price increase requires a new quote", {"fabrication", "refurb"}),
        ("steel price rise delays the fabricator confirming the order", {"fabrication"}),
        ("power outage at the fabrication workshop", {"fabrication"}),
    ],
}

STEP_ERRORS = [
    ("insulating a duct section before its leakage test is passed", {"insulation", "testing"}),
    ("allowing the ceiling to be closed before the services inspection", {"ceiling"}),
    ("fixing duct hangers to the ceiling grid instead of the structure", {"ceiling"}),
    ("drilling hanger anchors into a post-tensioned slab without a scan", {"slab_fixing"}),
    ("covering fire dampers before the fire engineer inspects them", {"damper"}),
    ("installing a fire damper with the blades in the wrong orientation", {"damper"}),
    ("leaving out the access door at a fire damper", {"damper"}),
    ("installing from a superseded shop drawing revision", set()),
    ("lifting ductwork without an updated lift plan", {"crane", "hoist"}),
    ("installing flexible duct runs longer than the specification allows", {"diffuser"}),
    ("connecting flexible duct with tape only instead of the specified clamps", {"diffuser"}),
    ("testing duct sections before all joints are sealed", {"testing"}),
    ("sealing joints with a sealant not approved in the specification", {"testing", "fabrication"}),
    ("carrying out air balancing with instruments that are out of calibration", {"commissioning"}),
    ("not recording air balancing readings at each outlet", {"commissioning"}),
    ("coring through the slab without scanning for services", {"coring"}),
    ("connecting to an existing unit without isolating its power", {"unit_connection"}),
    ("working inside the air handling unit without tagging it out", {"plant"}),
    ("pouring concrete before the sleeve positions are checked", {"slab"}),
    ("storing duct sections across the fire exit path", {"delivery"}),
    # safety and site-rule errors
    ("starting work at height before the crew has reviewed the SWMS for the task", {"height", "riser", "roof"}),
    ("loading a scissor lift above its safe working load with duct sections", {"height"}),
    ("letting a worker without a high risk work licence operate a boom lift of 11 m or more", {"high_reach"}),
    ("removing a guardrail to land duct sections without a permit", {"roof", "riser"}),
    ("cutting support steel without a hot works permit", {"steel"}),
    ("working below an overhead lift without an exclusion zone", {"crane", "hoist", "riser"}),
    ("booking a delivery for the industry RDO when the site is closed", {"rdo"}),
    ("disturbing an existing ceiling before checking the asbestos register", {"refurb"}),
]


# Correct site safety practice the trajectory must show (tags required; empty = any task)
SAFETY_PRACTICES = [
    ("review the SWMS for work at height with the crew before starting", {"height", "riser", "roof"}),
    ("confirm each elevating work platform operator holds the licence or training required for that machine", {"height", "high_reach"}),
    ("set up an exclusion zone below overhead work", {"height", "riser", "crane", "hoist"}),
    ("follow the approved lift plan with a licensed dogger for crane lifts", {"crane"}),
    ("obtain a penetration permit and scan the slab before coring or drilling", {"coring", "slab_fixing"}),
    ("check sleeve positions and edge protection with the formwork supervisor before the pour", {"slab"}),
    ("isolate and lock out the unit before connecting to it", {"unit_connection"}),
    ("obtain a hot works permit before cutting or welding", {"steel"}),
    ("check the asbestos register before disturbing an existing ceiling or riser", {"refurb"}),
    ("follow the site hot weather procedure for water, shade and rest breaks", {"roof"}),
    ("hold a toolbox talk on the day's hazards before work starts", set()),
    ("keep the work area clear of trip hazards and offcuts at the end of each shift", set()),
]

# Default site rules, used when the project file does not provide its own
DEFAULT_SITE_RULES = [
    "Working days and hours follow the calendar assigned to each activity in the programme.",
    "Site crews on a calendar with the industry RDO do not work on the RDO. Work outside an activity's calendar needs the builder's approval.",
    "High risk construction work, such as work with a risk of falling more than 2 metres, needs a SWMS before it starts.",
    "Boom-type elevating work platforms with a boom of 11 metres or more need an operator with a high risk work licence.",
    "Hot works, slab penetrations and crane lifts need a permit or an approved lift plan.",
    "Minor site adjustments within the intent of the approved shop drawings can be approved by the mechanical contractor's project engineer. Changes to duct sizes or routes, or anything near fire-rated elements or affecting fire and smoke systems, need the mechanical design engineer's written approval.",
]

# P6-style calendars. Each task gets one; other parties can work on a different calendar.
WEEK = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
CALENDARS = {
    "site_5d":      dict(name="Site 5-day", days=WEEK[:5], start="07:00", end="15:30", rdo=True),
    "site_6d":      dict(name="Site 6-day", days=WEEK[:6], start="07:00", end="15:30", rdo=True),
    "office_5d":    dict(name="Office 5-day", days=WEEK[:5], start="08:00", end="17:00", rdo=False),
    "workshop_5d":  dict(name="Workshop 5-day", days=WEEK[:5], start="06:00", end="14:30", rdo=False),
    "seven_day":    dict(name="7-day", days=WEEK, start="07:00", end="17:00", rdo=False),
    "weekend_only": dict(name="Weekend only", days=WEEK[5:], start="07:00", end="17:00", rdo=False),
}
CALENDAR_BY_TAG = [  # first matching tag decides the task calendar mix
    ("refurb",        [("weekend_only", 0.5), ("site_5d", 0.5)]),
    ("fabrication",   [("workshop_5d", 0.8), ("seven_day", 0.2)]),
    ("commissioning", [("office_5d", 0.5), ("site_5d", 0.3), ("seven_day", 0.2)]),
    ("",              [("site_5d", 0.7), ("site_6d", 0.2), ("seven_day", 0.1)]),
]
OTHER_CALENDARS = [  # (party, calendar, tags; empty = any task)
    ("Fire engineer inspections", "office_5d", {"damper", "fire"}),
    ("Certifier inspections", "office_5d", {"inspection"}),
    ("Ductwork fabricator and deliveries", "workshop_5d", {"delivery", "fabrication"}),
    ("Concrete curing (counts every calendar day)", "seven_day", {"slab", "slab_fixing"}),
    ("Controls contractor", "office_5d", {"controls", "commissioning"}),
    ("Crane hire", "site_6d", {"crane"}),
    ("Supplier deliveries", "office_5d", set()),
]


def describe_calendar(key):
    c = CALENDARS[key]
    days = f"{c['days'][0]} to {c['days'][-1]}" if len(c["days"]) > 2 else " and ".join(c["days"])
    return f"{c['name']} ({days}, {c['start']} to {c['end']}{', industry RDO applies' if c['rdo'] else ''})"


def day_names(key, start_idx, n_days, rdo_after):
    """Weekday of each working Day on the calendar; the RDO is skipped and gets no Day number."""
    c, out, i, rdo_done = CALENDARS[key], [], start_idx, False
    while len(out) < n_days:
        wd = WEEK[i % 7]
        i += 1
        if wd not in c["days"]:
            continue
        if rdo_after and len(out) == rdo_after and not rdo_done:
            rdo_done = True  # this working day is the RDO
            continue
        out.append(wd)
    return out


def day_minutes(key):
    c = CALENDARS[key]
    to_min = lambda t: int(t[:2]) * 60 + int(t[3:])
    return to_min(c["end"]) - to_min(c["start"])


NOVEL_SHARE = 0.20       # share of seeds where the model invents one disruption in a given factor
RDO_SHARE = 0.30         # share of seeds where an industry RDO falls inside the task window
COMPLIANCE_SHARE = 0.60  # share of seeds given one verified compliance point to show

# Starting conditions. CLEAN_STARTS are used when a scenario has no disruption.
CLEAN_STARTS = [
    "previous work is complete, materials are on site and the area is clear",
    "the area was handed over yesterday after the services inspection, and the crew is fully booked for the week",
    "materials were checked against the docket last week, and the crew did the same work on the floor below",
    "the work area is clear, the hoist is booked and the shop drawings are approved",
]
START_CONDITIONS = [  # (condition, tags required; empty = any task)
    ("previous work is about 80 percent complete and only part of the area is available", set()),
    ("materials are on site but have not been checked against the delivery docket", set()),
    ("the crew is ready, but the latest drawing revision has not been confirmed", set()),
    ("the task is starting 2 working days later than planned", set()),
    ("the task has no float before the next activity", set()),
    ("the crew is two installers short because of another project", set()),
    ("the area is still being cleaned up after the previous trade", set()),
    ("temporary power on the floor is limited to a few outlets", set()),
    ("another trade is working in the same ceiling space", {"ceiling"}),
    ("the designer has just issued a new drawing revision for this area", {"coordination", "ceiling"}),
    ("the builder wants this floor finished first for a tenant inspection", {"ceiling", "diffuser"}),
    ("the hoist is shared with several trades this week", {"hoist", "delivery", "riser", "height"}),
    ("the scissor lift on the floor is due for its service inspection", {"height"}),
    ("half the duct sections are delivered and the rest are due mid-week", {"delivery"}),
    ("the crane is booked for half days only this week", {"crane"}),
    ("the roof is reached by one stair only while the hoist is being moved", {"roof"}),
    ("the slab pour date has been brought forward by two days", {"slab"}),
    ("the previous inspection left open defects that must be closed first", {"inspection"}),
    ("the fire engineer's sign-off on the damper schedule is still pending", {"damper"}),
    ("the building is occupied and access is limited to agreed hours", {"refurb"}),
]

RECOVERY = [
    "move the crew to another area while the issue is resolved",
    "work an approved overtime or Saturday shift",
    "bring in an additional installer from another part of the project",
    "submit a request for information and proceed once a written answer is received",
    "use the available float without delaying the next activity",
    "complete part of the area and return to the rest later",
    "source the material from another supplier",
    "ask the other trade to resequence their work in the shared area",
    "prefabricate duct sections at ground level while access is blocked",
    "use a different access method approved by the site engineer",
]
(MOVE, OVERTIME, EXTRA, RFI, FLOAT, PART, SUPPLIER, RESEQ, PREFAB, ACCESS) = RECOVERY
RECOVERY_BY_FACTOR = {
    "Procurement": [SUPPLIER, MOVE, PART, FLOAT],
    "Project Management": [RFI, MOVE, FLOAT, PART, RESEQ],
    "Human": [EXTRA, OVERTIME, FLOAT],
    "Environmental": [MOVE, OVERTIME, FLOAT, PREFAB, ACCESS],
    "Legal": [RFI, MOVE, PART, FLOAT, PREFAB, ACCESS],
    "Technical": [RFI, MOVE, FLOAT, RESEQ],
    "External": [OVERTIME, EXTRA, MOVE, FLOAT, RESEQ],
}
# Some recoveries only fit certain disruptions; they are matched on the disruption's wording
RECOVERY_NEEDS = {
    PREFAB: ["rain", "wind", "heat", "lightning", "smoke", "stops work", "pauses work", "edge protection",
             "hoist landing", "near miss"],
    ACCESS: ["elevated work platform", "scissor lift", "wind", "lift plan", "edge protection", "hoist landing",
             "rain stops"],
    RESEQ:  ["trade", "booking", "booked", "clash", "resequences", "handovers"],
}

# Extra facts that make scenarios differ: who is on the crew, what stage the project is at, and the season
CREWS = ["2 installers", "3 installers", "2 installers and an apprentice", "a leading hand and 3 installers",
         "a leading hand, 2 installers and a labour-hire hand", "4 installers split across two areas"]
STAGES = ["upper floors are still being built, and lower floors are in fit-out",
          "the building is enclosed and fit-out is under way on most floors",
          "the project is about six weeks from practical completion",
          "the building is occupied while this area is refurbished"]
SEASONS = ["summer", "autumn", "winter", "spring"]
SEASON_HINTS = {"heat": "summer", "bushfire": "summer", "lightning": "summer", "condensation": "winter",
                "cold weather": "winter"}

POSITIVE_OUTCOMES = [
    "the task is completed by its planned finish",
    "the task is completed within its float without delaying the next activity",
    "the task is completed on time after the lost time is recovered",
]
FAIL_OUTCOMES = [  # (outcome, tags required; empty = any task)
    ("the task is only partly complete at the planned finish and the next activity is delayed", set()),
    ("the task is stopped at a hold point because an inspection is not passed", {"inspection", "fire", "insulation", "commissioning"}),
    ("the retest fails again and repair work delays the next activity", {"retest"}),
    ("the task is on hold waiting for an approval and misses its planned finish", set()),
    ("the task is completed, but several working days late, which delays the next activity", set()),
]

ACTIONS = ["check", "inspect", "call", "talk_to", "instruct_crew", "measure",
           "request", "order", "test", "adjust", "update_program", "wait"]

COMPLEXITY = {  # number of disruptions and steps; planned duration comes from the task itself
    "simple":   dict(k=(0, 1), steps=(5, 8)),
    "moderate": dict(k=(1, 2), steps=(8, 12)),
    "advanced": dict(k=(2, 3), steps=(12, 18)),
}
REWARD_MIX = {"positive": 0.50, "neg_outcome": 0.25, "neg_step": 0.25}
TIME_MODES = [("sequential", "symmetric"), ("sequential", "non-symmetric"),
              ("non-sequential", "symmetric"), ("non-sequential", "non-symmetric")]
SYM_INTERVALS = {"about 30 working minutes": 30, "about 1 working hour": 60, "about 2 working hours": 120,
                 "about half a working day": 0.5}  # minutes, or a share of the working day


def even_times(seed, n):
    """The first n observation times, an equal amount of working time apart, on the task's calendar."""
    c = CALENDARS[seed["calendar"]]
    start = int(c["start"][:2]) * 60 + int(c["start"][3:])
    day_len = day_minutes(seed["calendar"])
    step = interval_minutes(seed["interval"], day_len)
    out = []
    for i in range(1, n + 1):
        worked = round(i * step)
        day, minute = worked // day_len + 1, worked % day_len
        if minute == 0 and i > 0:           # exactly the end of a working day
            day, minute = day - 1, day_len
        clock = start + minute
        out.append(f"Day {day} {clock // 60:02d}:{clock % 60:02d}")
    return out


def interval_minutes(label, day_len):
    v = SYM_INTERVALS[label]
    return v * day_len if v <= 1 else v


# ---------------------------------------------------------------------------
# 4. Balanced seed plan
# ---------------------------------------------------------------------------
def spread(values_weights, n, rng):
    out = []
    for v, w in values_weights:
        out += [v] * round(n * w)
    while len(out) < n:
        out.append(values_weights[0][0])
    out = out[:n]
    rng.shuffle(out)
    return out


def pick_interval(min_steps, max_steps, planned_days, days_available, day_len, rng):
    """Choose an even interval so the steps fit inside the available days and still cover most of the planned duration."""
    budget = days_available * day_len * 0.9
    need = planned_days * day_len * 0.5
    m = {k: interval_minutes(k, day_len) for k in SYM_INTERVALS}
    fits = [k for k in m if m[k] * min_steps <= budget and m[k] * max_steps >= need]
    if not fits:
        fits = [max((k for k in m if m[k] * min_steps <= budget), key=m.get, default="about 30 working minutes")]
    return rng.choice(fits)


def applicable(pool, tags):
    return [x for x in pool if not x[1] or x[1] & tags]


ID_OFFSET = 0  # set by --id-offset so top-up runs do not reuse task IDs


def plan_seeds(n, rng, comp=None, mix=None):
    rewards = spread(list((mix or REWARD_MIX).items()), n, rng)
    complexities = spread([(c, 1 / 3) for c in COMPLEXITY], n, rng)
    times = spread([(t, 0.25) for t in TIME_MODES], n, rng)
    task_order = []
    while len(task_order) < n:
        block = list(range(len(TASKS)))
        rng.shuffle(block)
        task_order += block

    factor_use = {f: 0 for f in UNCERTAINTIES}
    seeds, seen = [], set()
    for i in range(n):
        for _ in range(20):  # retry until the scenario is unique
            task = TASKS[task_order[i]]
            reward_type, complexity = rewards[i], complexities[i]
            order, spacing = times[i]
            cfg = COMPLEXITY[complexity]

            k = rng.randint(*cfg["k"])
            if reward_type == "neg_outcome":
                k = max(k, 1)  # a failure needs a cause
            factors = sorted(UNCERTAINTIES, key=lambda f: (factor_use[f], rng.random()))
            disruptions = []
            for f in factors:
                if len(disruptions) == k:
                    break
                options = applicable(UNCERTAINTIES[f], task["tags"])
                if options:
                    disruptions.append((f, rng.choice(options)[0]))
            novel = bool(disruptions) and rng.random() < NOVEL_SHARE
            if novel:  # keep the factor (for balance) but let the model create the disruption
                disruptions[-1] = (disruptions[-1][0], "NEW")

            pairs = [(z, b) for z in task["zones"] for b in BUILDINGS if building_fits(b, z, "refurb" in task["tags"])]
            zone, building = rng.choice(pairs)
            building = building[0]
            start = (rng.choice(applicable(START_CONDITIONS, task["tags"]))[0] if disruptions
                     else rng.choice(CLEAN_STARTS))
            season = next((v for k, v in SEASON_HINTS.items() if any(k in d for _, d in disruptions)),
                          rng.choice(SEASONS))
            stage = STAGES[3] if "refurb" in task["tags"] else rng.choice(STAGES[:3])
            crew = rng.choice(CREWS)
            float_days = 0 if "no float" in start else rng.choice([0, 1, 2, 3])
            planned_days = rng.randint(*task["days"])
            task_days_avail = planned_days + float_days
            mix = next(m for tag, m in CALENDAR_BY_TAG if not tag or tag in task["tags"])
            calendar = rng.choices([c for c, _ in mix], [w for _, w in mix])[0]
            rdo_after = (rng.randint(1, task_days_avail - 1)
                         if CALENDARS[calendar]["rdo"] and task_days_avail >= 2 and rng.random() < RDO_SHARE else None)
            others = [o for o in OTHER_CALENDARS if (not o[2] or o[2] & task["tags"]) and o[1] != calendar]
            other_calendar = rng.choice(others)[:2] if others else None
            start_idx = WEEK.index(rng.choice(CALENDARS[calendar]["days"]))
            names_of_days = day_names(calendar, start_idx, task_days_avail + 15, rdo_after)
            tags = task["tags"] | ({"rdo"} if rdo_after else set())
            safety_options = [p for p in applicable(SAFETY_PRACTICES, tags)
                              if season == "summer" or "hot weather" not in p[0]]   # no heat rules in winter
            safety = rng.choice(safety_options)[0]
            compliance_point = None
            reqs = [(r["text"], set(r.get("tags", []))) for r in (comp or {}).get("project_requirements", [])
                    if isinstance(r, dict)] if (comp or {}).get("verified") else []
            if reqs and rng.random() < COMPLIANCE_SHARE:
                fits = applicable(reqs, tags)
                # prefer requirements that apply to few task types, so specific ones (e.g. fire dampers)
                # are not crowded out by ones that fit almost every task
                weights = [1 / max(1, sum(1 for tk in TASKS if not tg or tg & tk["tags"])) for _, tg in fits]
                compliance_point = rng.choices([t for t, _ in fits], weights)[0] if fits else None

            recovery = None
            if disruptions and reward_type != "neg_outcome":
                first = disruptions[0][1].lower()
                options = [r for r in RECOVERY_BY_FACTOR[disruptions[0][0]]
                           if (float_days or "float" not in r)
                           and (r not in RECOVERY_NEEDS or any(w in first for w in RECOVERY_NEEDS[r]))]
                recovery = rng.choice(options)
            if not disruptions:
                ok_outcomes = [POSITIVE_OUTCOMES[0]]  # nothing to recover from
            elif recovery and "float" in recovery:
                ok_outcomes = [o for o in POSITIVE_OUTCOMES if "float" in o]
            else:
                ok_outcomes = [o for o in POSITIVE_OUTCOMES if "float" not in o]
            if reward_type == "positive":
                outcome, error = rng.choice(ok_outcomes), None
            elif reward_type == "neg_outcome":
                outcome, error = rng.choice(applicable(FAIL_OUTCOMES, task["tags"]))[0], None
            else:
                outcome = rng.choice(ok_outcomes)
                error = rng.choice(applicable(STEP_ERRORS, tags))[0]
            key = (task["text"], zone, start, tuple(sorted(d for _, d in disruptions)), outcome, error, order, spacing)
            if key not in seen:
                break
        seen.add(key)
        for f, _ in disruptions:
            factor_use[f] += 1

        seeds.append({
            "task_id": f"HVAC-T{i + 1 + ID_OFFSET:05d}",
            "uid": str(uuid.uuid4()),
            "task_instruction": task["text"].format(zone=zone) + ".",
            "activity_code": task["code"],
            "zone": zone,
            "building": building,
            "predecessors": names(LOGIC.get(task["code"], [])),
            "successors": names(successors(task["code"])),
            "trades": rng.sample(task["trades"], k=min(len(task["trades"]), rng.choice([1, 2, 3]))),
            "complexity": complexity,
            "planned_days": planned_days,
            "step_range": cfg["steps"],
            "start_condition": start,
            "crew": crew,
            "project_stage": stage,
            "season": season,
            "float_days": float_days,
            "disruptions": disruptions,
            "recovery": recovery,
            "outcome": outcome,
            "reward_type": reward_type,
            "reward": 1.0 if reward_type == "positive" else 0.0,
            "step_error": error,
            "time_order": order,
            "time_spacing": spacing,
            "interval": (pick_interval(*cfg["steps"], planned_days, task_days_avail, day_minutes(calendar), rng)
                         if spacing == "symmetric" else None),
            "calendar": calendar,
            "other_calendar": other_calendar,
            "day_names": names_of_days,
            "n_retro": (n_retro := rng.choice([1, 2]) if order == "non-sequential" else 0),
            "retro_steps": sorted(rng.sample(range(2, cfg["steps"][0] + 1), n_retro)) if n_retro else [],
            "rdo_after_day": rdo_after,
            "safety_practice": safety,
            "compliance_point": compliance_point,
            "novel": novel,
        })
    return seeds


# ---------------------------------------------------------------------------
# 5. Compliance inputs (verified by the project team, never invented)
# ---------------------------------------------------------------------------
def filled(items):
    """Drop template lines that still say TO VERIFY, so placeholders never reach the model."""
    return [x for x in items or [] if "TO VERIFY" not in (x["text"] if isinstance(x, dict) else str(x)).upper()]


def site_rules_block(comp):
    rules = filled((comp or {}).get("site_rules")) or DEFAULT_SITE_RULES
    return "\n".join(f"- {r}" for r in rules)


def compliance_block(comp):
    if not comp or not comp.get("verified"):
        return ("No verified compliance documents were provided. Do not name any code, standard or clause. "
                "Refer only to 'the project specification' or 'the approved drawings'.")
    lines = [f"- State or territory: {comp['state']}"]
    if comp.get("ncc_edition"):
        lines.append(f"- NCC edition: {comp['ncc_edition']}")
    for doc in comp.get("specifications", []):
        lines.append(f"- Project document: {doc}")
    for std in comp.get("standards", []):
        lines.append(f"- Standard: {std}")
    for note in filled(comp.get("project_requirements")):
        lines.append(f"- Project requirement: {note['text'] if isinstance(note, dict) else note}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. Prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are an experienced HVAC site supervisor on Australian commercial building projects. "
    "You write realistic, practical records of how a site task is carried out, step by step, "
    "as training data for a construction scheduling agent."
)

OUTPUT_SCHEMA = """
Return ONLY valid JSON in this structure:
{
  "initial_observation": {"day": 1, "time": "07:00", "text": "<starting situation in 2-4 sentences>"},
  "steps": [
    {
      "thought": "<one sentence>",
      "action": "check[diffuser sizes against the Level 4 mechanical drawing]",
      "observation": {"day": 1, "time": "08:00", "text": "<1-2 sentences>", "event": null, "non_working": null}
    }
  ],
  "novel_disruptions": [],
  "disruption_steps": [],
  "final_outcome": "<one sentence>",
  "planned_finish_day": 2,
  "float_days": 0,
  "actual_finish_day": 2,
  "error_steps": []
}
"""


def build_prompt(seed, comp):
    if seed["disruptions"]:
        parts = []
        for f, d in seed["disruptions"]:
            if d == "NEW":
                known = "; ".join(x for x, _ in UNCERTAINTIES[f])
                parts.append(f"a NEW disruption from the {f} factor that you create. It must be realistic for this "
                             f"task on an Australian commercial site and different from these: {known}")
            else:
                parts.append(f"{d} ({f})")
        disruptions = "; ".join(parts)
        disruption_rule = ("Introduce each disruption at a realistic point in the work. "
                           "Do not add any other disruption.")
        disruption_rule += (" In disruption_steps, list the step number whose observation first shows each "
                            "disruption, in order.")
        if seed.get("novel"):
            disruption_rule += (f" Record the new disruption in novel_disruptions exactly like this: "
                                f'[{{"factor": "{seed["disruptions"][-1][0]}", "description": "<one short sentence>", '
                                f'"step": <step number where it first appears>}}].')
    else:
        disruptions = "None."
        disruption_rule = "The work proceeds as planned, with normal checks and coordination only."

    if seed["reward_type"] == "positive":
        reward_rule = ("Every step must be correct and in the right order. Any disruption must be handled "
                       f"correctly. The task must finish by Day {seed['planned_days'] + seed['float_days']} at the latest. error_steps = [].")
    elif seed["reward_type"] == "neg_outcome":
        reward_rule = (f"Every step is correct, and the failure comes from causes outside the crew's control "
                       f"(suppliers, weather, approvals, inspections, other trades or the scenario's disruptions), "
                       f"never from a crew mistake. The task must end with this unsuccessful outcome: "
                       f"{seed['outcome']}. actual_finish_day is null if the task is not finished, or later "
                       f"than Day {seed['planned_days'] + seed['float_days']} if it finishes late. Do not add an incorrect step. error_steps = [].")
    else:
        reward_rule = (f"The task finishes by Day {seed['planned_days'] + seed['float_days']}, but exactly one step must be incorrect: {seed['step_error']}. "
                       f"Write that step as the crew would actually do it, without saying it is wrong, but include the facts an "
                       f"experienced supervisor would need to recognise the mistake (for example the load, the missing "
                       f"permit or inspection, or the order of work). "
                       f"Put its step number (starting from 1) in error_steps. All other steps are correct.")

    if seed["time_order"] == "sequential":
        order_rule = "Every observation time is later than the previous one, and every event is null."
    else:
        steps_txt = " and ".join(f"step {k}" for k in seed.get("retro_steps") or [2])
        order_rule = (f"Observation times still move forward. In {steps_txt}, the observation reports something that "
                      f"happened EARLIER than that observation's time, such as a test result received late or a "
                      f"delivery that arrived after hours. Set event to that earlier time in the form "
                      f"\"Day 2, 16:30\" (it must be before the observation's own day and time, and match the "
                      f"description: \"after hours\" means after the calendar's finish time or before its start). "
                      f"In every other step, event is null.")

    if seed["time_spacing"] == "symmetric":
        times = even_times(seed, seed["step_range"][1])
        spacing_rule = (f"The gaps between observation times are equal, {seed['interval']} of working time each. "
                        f"Use these observation times in order, one per step, and stop when the task ends: "
                        f"{', '.join(times)}.")
    else:
        spacing_rule = "The gaps between observation times vary, from a few minutes to several days."

    trades = "\n".join(f"- {t}: {TRADES[t]}" for t in seed["trades"])
    if seed.get("rdo_after_day"):
        rdo_rule = (f"- The industry RDO falls after Day {seed['rdo_after_day']}. Site crews do not work that day, "
                    f"and no deliveries, inspections or crane lifts happen unless the builder approves RDO work. "
                    f"Plan around it.")
    else:
        rdo_rule = "- No RDO or public holiday falls inside this task."
    cal = CALENDARS[seed["calendar"]]
    shown = seed["planned_days"] + seed["float_days"] + 3
    mapping = ", ".join(f"Day {i + 1} = {d}" for i, d in enumerate(seed["day_names"][:shown]))
    other = (f"- {seed['other_calendar'][0]} work on a different calendar: {describe_calendar(seed['other_calendar'][1])}. "
             f"Anything that depends on them can only happen on their working days and hours."
             if seed.get("other_calendar") else "")
    compliance_rule = (f"- Show this verified project requirement being checked or followed: {seed['compliance_point']}"
                       if seed.get("compliance_point") else "")
    lo, hi = seed["step_range"]

    return f"""Write ONE execution record for an HVAC ductwork task.

TASK
Task instruction: {seed['task_instruction']}
Building: {seed['building']} in Australia
Project stage: {seed.get('project_stage', 'fit-out')}
Season: {seed.get('season', 'any')}
Crew: {seed.get('crew', 'an HVAC installation crew')}
Area: {seed['zone']}
Previous activity: {seed['predecessors']}
Next activity that depends on this task: {seed['successors']}
Planned duration: {seed['planned_days']} working day(s), so planned_finish_day = {seed['planned_days']}
Float: {seed['float_days']} working day(s). The task can finish up to Day {seed['planned_days'] + seed['float_days']} without delaying the next activity.
Other trades involved:
{trades}

COMPLIANCE INPUTS (verified by the project team)
{compliance_block(comp)}
- Name a document only if it is listed above and applies to this task.
- Do not quote or invent clause numbers, test values or regulatory changes.
{compliance_rule}

SITE RULES AND SAFETY
{site_rules_block(comp)}
- Show this safety practice as a step: {seed['safety_practice']}.
- Safety steps must happen before the work they control.

SCENARIO
Complexity: {seed['complexity']}
Starting condition: {seed['start_condition']}
Disruptions: {disruptions}
{disruption_rule}
Recovery approach: {(seed['recovery'] + ' (for the first disruption; handle any others with normal correct site practice)') if seed['recovery'] else 'not applicable'}
Target outcome: {seed['outcome']}

REWARD: {seed['reward']}
{reward_rule}

TIME
- Task calendar: {describe_calendar(seed['calendar'])}.
- Day n is the n-th working day of this task on its calendar: {mapping}. Never use calendar dates.
- Days that are not on the task calendar (and the RDO) have no Day number. If approved work happens on one, give it
  the number of the working day before it and set non_working to that day's name, for example "Saturday",
  "Sunday", "Monday" or "RDO". Otherwise non_working is null.
- Times use 24-hour HH:MM within {cal['start']} to {cal['end']} unless approved overtime is recorded.
- A working day lost to rain or a hold still counts as a day.
{rdo_rule}
{other}
- {order_rule}
- {spacing_rule}
- Where useful, state quantities and durations, for example "18 m of duct installed in 6 hours". Any duration you
  state must match the observation times.
- Consecutive Days can be several calendar days apart (for example Sunday to the next Saturday on a weekend-only
  calendar). Use the weekday list above when describing how much time has passed.

STEPS
- Use {lo} to {hi} steps. Stop when the target outcome is reached.
- Each thought responds to the previous observation.
- Each observation reports only the result of that step's action and any outside events. Do not add other work
  the crew did; that belongs in its own step.
- For an unsuccessful outcome, keep going until the planned finish day has passed or an instruction puts the task
  on hold. Do not declare the task late or incomplete early while time is still left.
- Show how this task affects, or is affected by, the previous activity, the next activity or the other trades listed.
- Keep it practical. Only things that commonly happen on Australian commercial sites.

ACTIONS
Each action is ONE command in the form verb[details]. Do one thing per step; never join two actions with "then".
Use only these verbs:
{", ".join(ACTIONS)}

LANGUAGE
- Simple, professional English in complete, grammatically correct sentences.
- Use plain site terms such as crew, installers, ceiling space, plasterboard, hangers, sprinkler pipe and site engineer.
- Avoid jargon or invented phrases such as "workface" or "trunk crew".
- Never use activity codes.
- Thoughts are the supervisor's own reasoning on site. Never refer to these instructions, the scenario, labels,
  rewards or anything "to be verified".
{OUTPUT_SCHEMA.replace('"time": "07:00"', f'"time": "{cal["start"]}"')}"""


# ---------------------------------------------------------------------------
# 7. LLM call
# ---------------------------------------------------------------------------
def anthropic_text(temperature=None, **kwargs):
    """Call Claude and return its text. Newer versions of the anthropic package no longer accept temperature,
    so it is sent only when the installed version supports it."""
    import anthropic
    client = anthropic.Anthropic()
    try:
        r = client.messages.create(temperature=temperature, **kwargs) if temperature is not None \
            else client.messages.create(**kwargs)
    except Exception as e:  # rejected by the installed package (TypeError) or by the API for this model
        if temperature is None or "temperature" not in str(e).lower():
            raise
        r = client.messages.create(**kwargs)
    return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")


def openai_chat(client, temperature=None, **kwargs):
    """Call an OpenAI chat model. Some models only accept their default temperature, so if the request is
    rejected because of temperature it is sent again without it."""
    try:
        return client.chat.completions.create(temperature=temperature, **kwargs) if temperature is not None \
            else client.chat.completions.create(**kwargs)
    except Exception as e:
        if temperature is None or "temperature" not in str(e).lower():
            raise
        return client.chat.completions.create(**kwargs)


def call_llm(system, user, provider, model, temperature=0.8):
    if provider == "anthropic":
        import anthropic
        return anthropic_text(model=model, max_tokens=6000, temperature=temperature, system=system,
                              messages=[{"role": "user", "content": user}])
    if provider == "openai":
        from openai import OpenAI
        r = openai_chat(OpenAI(), temperature=temperature, model=model, response_format={"type": "json_object"},
                        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        return r.choices[0].message.content
    raise ValueError(f"Unknown provider: {provider}")


def parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M)
    return json.loads(text[text.index("{"): text.rindex("}") + 1])


def mock_trajectory(seed, rng):
    """Placeholder output in the required shape, for testing the pipeline without an API."""
    n = seed["step_range"][0]
    st = CALENDARS[seed["calendar"]]["start"]
    times, day, minute = [], 1, int(st[:2]) * 60 + int(st[3:])
    for i in range(n):
        if seed["time_spacing"] == "symmetric":
            day, minute = i + 2, int(st[:2]) * 60 + 120
        else:
            if i % 2 == 0:
                minute += rng.choice([20, 45, 90])
            else:
                day, minute = day + rng.choice([1, 2]), int(st[:2]) * 60 + rng.choice([30, 90, 150])
        times.append((day, f"{minute // 60:02d}:{minute % 60:02d}"))
    steps = []
    for i, (d, t) in enumerate(times):
        event = None
        if seed["time_order"] == "non-sequential" and 1 <= i <= seed["n_retro"]:
            event = f"Day {times[i - 1][0]}, 06:30"
        steps.append({
            "thought": f"I need to confirm the next part of the work for step {i + 1} ref {seed['uid'][:8]} {rng.random():.6f}.",
            "action": f"{ACTIONS[i % 8]}[step {i + 1} work with the {seed['trades'][0].lower()} foreman]",
            "observation": {"day": d, "time": t, "text": f"Step {i + 1} is complete and the electrical crew is clear.",
                            "event": event},
        })
    planned = seed["planned_days"]
    return {
        "initial_observation": {"day": 1, "time": st, "text": "The area is ready and the crew is on site."},
        "steps": steps,
        "final_outcome": seed["outcome"],
        "planned_finish_day": planned,
        "float_days": seed["float_days"],
        "actual_finish_day": None if seed["reward_type"] == "neg_outcome" else planned,
        "error_steps": [2] if seed["reward_type"] == "neg_step" else [],
        "novel_disruptions": ([{"factor": seed["disruptions"][-1][0], "description": "mock new disruption", "step": 2}]
                              if seed.get("novel") else []),
        "disruption_steps": list(range(2, 2 + len(seed["disruptions"]))) if seed["disruptions"] else [],
    }


def generate_one(seed, args, comp):
    system, user = SYSTEM_PROMPT, build_prompt(seed, comp)
    last_error = None
    for _ in range(3):
        try:
            if args.provider == "mock":
                traj = mock_trajectory(seed, random.Random(seed["uid"]))
            else:
                traj = parse_json(call_llm(system, user, args.provider, args.model, args.temperature))
            return {"seed": seed, "trajectory": traj, "error": None}
        except Exception as e:  # malformed JSON or API error -> retry
            last_error = str(e)
    return {"seed": seed, "trajectory": None, "error": last_error}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2400, help="raw trajectories to generate (about 20% over the target)")
    ap.add_argument("--out", default="raw_trajectories.jsonl")
    ap.add_argument("--compliance", default=None, help="verified project compliance JSON")
    ap.add_argument("--provider", default="anthropic", choices=["anthropic", "openai", "mock"])
    ap.add_argument("--model", default=os.environ.get("TRAJ_MODEL", ""))
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mix", default=None,
                    help="share of each class to generate, e.g. positive=0.6,neg_outcome=0.2,neg_step=0.2 "
                         "(the filter still balances the final dataset to 50/25/25)")
    ap.add_argument("--id-offset", type=int, default=0,
                    help="for a top-up run: start task IDs after this number, and use a different --seed")
    args = ap.parse_args()

    comp = json.load(open(args.compliance)) if args.compliance else None
    if comp and not comp.get("verified"):
        print("Warning: compliance file is not marked verified, so no codes or standards will be named.")

    global ID_OFFSET
    ID_OFFSET = args.id_offset
    mix = None
    if args.mix:
        mix = {k.strip(): float(v) for k, v in (p.split("=") for p in args.mix.split(","))}
        unknown = set(mix) - set(REWARD_MIX)
        if unknown or abs(sum(mix.values()) - 1) > 0.01:
            raise SystemExit(f"--mix must use {sorted(REWARD_MIX)} and add up to 1")
    seeds = plan_seeds(args.n, random.Random(args.seed), comp, mix)
    done = set()
    if os.path.exists(args.out):  # resume
        done = {json.loads(l)["seed"]["task_id"] for l in open(args.out) if l.strip()}
    todo = [s for s in seeds if s["task_id"] not in done]
    print(f"{len(done)} already generated, {len(todo)} to go")

    with open(args.out, "a") as f, ThreadPoolExecutor(args.workers) as ex:
        futures = [ex.submit(generate_one, s, args, comp) for s in todo]
        failed = []
        for i, fut in enumerate(as_completed(futures), 1):
            result = fut.result()
            if result["error"]:
                failed.append(result["error"])
            f.write(json.dumps(result) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} generated, {len(failed)} failed")
    if failed:
        print(f"\n{len(failed)} generations failed. First error:\n  {failed[0][:500]}")


if __name__ == "__main__":
    main()
