import re
from typing import List, Tuple

EVENT_RULES: List[Tuple[str, List[str]]] = [
    ("red_card",      [r"\bred card\b", r"\bsent off\b", r"\bsecond yellow\b", r"\bdismissed\b"]),
    ("yellow_card",   [r"\byellow card\b", r"\bbooked\b", r"\bcautioned\b"]),
    ("goal",          [r"\bgoal\b", r"\bscores\b", r"\bscored\b", r"\bfinds the net\b", r"\bnets\b",
                       r"\bequalis", r"\blevels\b", r"\bmakes it\b"]),
    ("penalty",       [r"\bpenalty\b", r"\bspot kick\b", r"\bfrom the spot\b"]),
    ("substitution",  [r"\bsubstitution\b", r"\breplaced by\b", r"\bcomes on\b", r"\bcomes off\b", r"\bmakes a change\b"]),
    ("corner",        [r"\bcorner\b", r"\bcorner kick\b"]),
    ("free_kick",     [r"\bfree kick\b", r"\bfree\-kick\b"]),
    ("offside",       [r"\boffside\b"]),
    ("foul",          [r"\bfoul\b", r"\bfouled\b", r"\bcommits a foul\b"]),
    ("shot",          [r"\bshot\b", r"\bshoots\b", r"\bstrike\b", r"\beffort\b"]),
    ("save",          [r"\bsave\b", r"\bsaves\b", r"\bgoalkeeper\b", r"\bkeeper\b"]),
    ("kickoff",       [r"\bkick off\b", r"\bkickoff\b", r"\bgets underway\b"]),
    ("half_time",     [r"\bhalf time\b", r"\bhalf\-time\b", r"\bthe break\b"]),
    ("full_time",     [r"\bfull time\b", r"\bfinal whistle\b", r"\bends this match\b", r"\breferee ends\b"]),
    ("stoppage_time", [r"\bstoppage time\b", r"\badded time\b", r"\bminutes of stoppage\b"]),
]

EVENT_NAMES = [name for name, _ in EVENT_RULES] + ["other"]
EVENT2ID = {name: i for i, name in enumerate(EVENT_NAMES)}
ID2EVENT = {i: name for name, i in EVENT2ID.items()}

_COMPILED = [(name, [re.compile(p, flags=re.IGNORECASE) for p in pats]) for name, pats in EVENT_RULES]

def detect_event(text: str) -> str:
    t = text or ""
    for name, pats in _COMPILED:
        for p in pats:
            if p.search(t):
                return name
    return "other"

def event_token(ev: str) -> str:
    return f"<EV_{ev.upper()}>" if ev != "other" else "<EV_OTHER>"

EVENT_TOKENS = [event_token(n) for n in EVENT_NAMES]
