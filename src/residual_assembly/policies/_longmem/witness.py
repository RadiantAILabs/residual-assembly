"""Frozen scope, witness and citation receiver from memory_empty."""
import re
from dataclasses import dataclass

from .util import require, sha


@dataclass(frozen=True)
class Turn:
    session: int
    turn: int
    date: str
    body: str


# Direct present-tense property requests. "How long" can ask for distance or duration.
FAMILIES = {
    "size": ("length",), "length": ("length",), "width": ("length",), "height": ("length",),
    "depth": ("length",), "tall": ("length",), "wide": ("length",), "deep": ("length",),
    "distance": ("length",), "far": ("length",), "duration": ("time",),
    "long": ("length", "time"), "weight": ("mass",), "heavy": ("mass",),
    "capacity": ("volume",),
}
UNITS = {
    "length": ("inch inches", "foot feet", "cm centimeter centimeters", "mm millimeter millimeters",
               "meter meters", "mile miles", "km kilometer kilometers"),
    "time": ("second seconds", "minute minutes", "hour hours"),
    "mass": ("gram grams", "kg kilogram kilograms", "lb lbs pound pounds"),
    "volume": ("ml milliliter milliliters", "liter liters", "gallon gallons"),
}
SURFACES = {word: (family, names.split()[0]) for family, sets in UNITS.items()
            for names in sets for word in names.split()}
MEASURE = re.compile(r"(?<![\w.,/+−–-])(?P<number>[0-9]+(?:\.[0-9]+)?)"
                     r"(?:[ \t-]+)(?P<unit>" + "|".join(sorted(SURFACES, key=len, reverse=True))
                     + r")(?![\w/-])", re.I)
QUESTION = re.compile(r"(?:what (?:is the (\w+) of|(\w+) is)|how (\w+) is) "
                      r"(?:my|our) ([\w'’ -]+)\?", re.I)
HISTORICAL = re.compile(r"\b(old|prior|previous|former|original|first|before|after|used to|"
                        r"total|combined|average|initial|then|last|versus|or|and)\b", re.I)
RISK = re.compile(r"\b(no|not|never|neither|if|maybe|might|could|would|want|wish|plan|"
                  r"thinking of|considering|guess|about|around|approximately|between|up to|"
                  r"at least|at most|instead|used to|old|former|previous|or|versus)\b|"
                  r"n['’]t\b|[?\"“”]|\d\s*(?:[-–×x/]|to)\s*\d", re.I)
UPDATE = re.compile(r"\b(replac\w*|return(?:ed|ing)|exchang\w*|sold|gave away|no longer|"
                    r"swapp\w*|switched|traded? in|correction|mistaken|wrong|broke|broken)\b", re.I)
SELF = re.compile(r"\b(I|my|mine|our|we)\b", re.I)
BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
STOP = {"a", "an", "the", "new", "current", "daily", "to", "for", "at", "of", "in", "on", "my", "our"}


def scope(question, users):
    match = QUESTION.fullmatch(question.strip())
    if not match or HISTORICAL.search(question):
        return None
    term = next(word.casefold() for word in match.groups()[:3] if word)
    families = FAMILIES.get(term)
    terms = set(re.findall(r"\w+", match[4].casefold())) - STOP
    if not families or not terms or not 1 <= len(users) <= 26:
        return None
    if sum(len(t.body.encode()) for t in users) > 16384:
        return None
    if "<|" in question or any(not t.body.strip() or "<|" in t.body for t in users):
        return None
    return families, terms


def scalar_key(match):
    return match["number"], SURFACES[match["unit"].casefold()]


def witness(question, users, address, emission):
    """Require a single compatible occurrence in the entire user packet and a model-bound value."""
    spec = scope(question, users)
    if spec is None:
        return None, "scope"
    families, subject = spec
    candidates = [(i, m) for i, turn in enumerate(users) for m in MEASURE.finditer(turn.body)
                  if scalar_key(m)[1][0] in families]
    if len(candidates) != 1:
        return None, "compatible_occurrence_count"
    i, match = candidates[0]
    turn = users[i]
    if address != chr(ord("A") + i):
        return None, "address"
    # Accept a source-exact phrase containing the scalar, or a bare scalar with the same digits
    # and equivalent spelling of the very same unit. Never convert units or infer a bare number.
    phrase = emission.removesuffix(".")
    scalar = MEASURE.fullmatch(phrase)
    start = turn.body.find(phrase)
    if (phrase and start >= 0 and turn.body.count(phrase) == 1
            and start <= match.start() < match.end() <= start + len(phrase)):
        binding = dict(phrase_chars=[start, start + len(phrase)])
    elif scalar is not None and scalar_key(scalar) == scalar_key(match):
        binding = dict(separator=phrase[scalar.end("number"):scalar.start("unit")], unit=scalar["unit"])
    else:
        return None, "read_value"
    binding["period"] = emission.endswith(".")
    cuts = [0, *(m.end() for m in BREAK.finditer(turn.body)), len(turn.body)]
    clause = next(turn.body[a:b] for a, b in zip(cuts, cuts[1:]) if a <= match.start() < b)
    if not SELF.search(clause) or not subject.intersection(re.findall(r"\w+", clause.casefold())):
        return None, "speaker_or_subject"
    if RISK.search(clause) or UPDATE.search(clause):
        return None, "qualified_or_unasserted"
    if any(UPDATE.search(t.body) for t in users):
        return None, "possible_update"
    a, b = match.span()
    return dict(session=turn.session, turn=turn.turn, role="user", chars=[a, b], read_binding=binding,
                bytes=[len(turn.body[:a].encode()), len(turn.body[:b].encode())],
                source_sha256=sha(turn.body.encode())), "witness"


def resolve(users, citation):
    matching = [t for t in users if (t.session, t.turn) == (citation["session"], citation["turn"])]
    require(len(matching) == 1 and citation["role"] == "user", "user citation missing")
    text = matching[0].body
    a, b = citation["chars"]
    raw = text[a:b].encode()
    require(0 <= a < b <= len(text) and sha(text.encode()) == citation["source_sha256"]
            and citation["bytes"] == [len(text[:a].encode()), len(text[:b].encode())], "span mismatch")
    return raw


def recover_read(users, citation, raw):
    """Rebuild the exact generated field from source offsets or a unit-spelling receipt."""
    binding = citation["read_binding"]
    if "phrase_chars" in binding:
        text = next(t.body for t in users if (t.session, t.turn) ==
                    (citation["session"], citation["turn"]))
        a, b = binding["phrase_chars"]
        require(0 <= a < b <= len(text), "read phrase offsets")
        phrase = text[a:b]
    else:
        scalar = MEASURE.fullmatch(raw.decode())
        require(scalar is not None, "scalar citation")
        phrase = scalar["number"] + binding["separator"] + binding["unit"]
    return phrase + ("." if binding["period"] else "")
