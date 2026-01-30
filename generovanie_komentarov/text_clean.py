import re

SUMMARY_CUES = {
    "according", "statistics", "match", "entertaining", "thrilling",
    "display", "better", "weapons", "counterattacks", "spells", "ascendancy"
}

EVENT_HEADS = {"goal", "penalty", "substitution", "offside", "foul"}

ACTION1 = {
    "takes","take","taking","wins","win","scores","score","scored","equalises","equalizes","levels",
    "shoots","shoot","strikes","strike","heads","head","passes","pass","crosses","cross","sends","send",
    "clears","clear","intercepts","intercept","slams","slam","latches","latch","swings","swing","rises","rise",
    "picks","pick","shows","show","blows","blow","flies","fly","forces","force","concede","concedes","connect","connects",
    "delivers","deliver","rifles","rifle","unleashes","unleash","produces","produce","sails","sail","prepares","prepare",
    "gives","give","makes","make","was",
}

ACTION2 = {
    ("picks","up"),("is","given"),("is","afforded"),("is","adjudged"),("is","about"),("is","replaced"),
    ("replaced","by"),("comes","on"),("comes","off"),("going","off"),("is","going"),("to","deliver"),
}


TEAM_LIKE_RAW = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")
RAW_EXCEPTIONS = {
    "According","There","Great","Long","The","A","An","In","On","At","From","With","After","Before",
    "And","But","For","As","To","It","This","That","These","Those"
}

def mask_teams_raw(text: str) -> str:
  
    t = (text or "").strip()
    if not t:
        return t

    def repl(m):
        chunk = m.group(1).strip()
        first = chunk.split()[0]
        if first in RAW_EXCEPTIONS:
            return chunk
        return "the team"

    return TEAM_LIKE_RAW.sub(repl, t)


def _norm(s: str) -> str:
    s = re.sub(r"[^a-z\s]", " ", (s or "").lower())
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _looks_like_summary(words):
    hits = sum(1 for w in words[:25] if w in SUMMARY_CUES)
    return hits >= 2


def is_summary_text(text: str) -> bool:
    t = _norm(text or "")
    if not t:
        return False
    return _looks_like_summary(t.split())


def _remove_leading_names(words, keep_prefix=None):
    keep_prefix = keep_prefix or []
    cut = None

    for i in range(min(14, len(words) - 1)):
        if (words[i], words[i+1]) in ACTION2:
            cut = i
            break

    if cut is None:
        for i in range(min(14, len(words))):
            if words[i] in ACTION1:
                cut = i
                break

    if cut is not None and cut >= 2:
        tail = words[cut:]
        return keep_prefix + ["the", "player"] + tail

    return keep_prefix + words


def _clean_replaced_by(t: str) -> str:
    return re.sub(r"\breplaced by\b(?: [a-z]{2,}){1,4}\b", "replaced by the player", t)


def _clean_card_to(t: str) -> str:
    return re.sub(
        r"\b(shows a (?:yellow|red) card to)\b(?: [a-z]{2,}){1,4}\b",
        r"\1 the player",
        t
    )


def _clean_from_names_only_when_followed_by_copula(t: str) -> str:
    pattern = re.compile(r"\bfrom\b ((?:[a-z]{2,}\s+){1,4})(?=(?:is|was|are|were)\b)")
    def repl(m):
        chunk = m.group(1).strip()
        if chunk.startswith(("the ", "a ", "an ")):
            return "from " + chunk + " "
        return "from the player "
    return pattern.sub(repl, t)


def _clean_by_names(t: str) -> str:
    if "by one of" in t:
        return t
    pattern = re.compile(r"\bby\b (?!the\b|a\b|an\b|one\b)(?:[a-z]{2,}\s+){1,3}[a-z]{2,}\b")
    return pattern.sub("by the player", t)


def remove_entities(text: str) -> str:

    raw = mask_teams_raw(text)

  
    t = _norm(raw)
    if not t:
        return ""

    words = t.split()
    if len(words) < 3:
        return t

    is_sum = _looks_like_summary(words)

  
    if not is_sum:
        if words[0] in EVENT_HEADS and len(words) >= 4:
            out = " ".join(_remove_leading_names(words[1:], keep_prefix=[words[0]]))
        else:
            out = " ".join(_remove_leading_names(words, keep_prefix=[]))
    else:
        out = " ".join(words)

  
    out = _clean_replaced_by(out)
    out = _clean_card_to(out)
    out = _clean_from_names_only_when_followed_by_copula(out)
    out = _clean_by_names(out)

   
    out = re.sub(r"\b(card to the player) isnt\b", r"\1 who isnt", out)
    out = re.sub(r"\bintercepted by the player move\b", "intercepted by the player and the move", out)
    out = re.sub(r"\bteamplay by the player\b", "teamplay by the team", out)

  
    out = re.sub(r"\b(the team)(\s+\1)+\b", "the team", out)
    out = re.sub(r"\b(the player)(\s+\1)+\b", "the player", out)

    return out
