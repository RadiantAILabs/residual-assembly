"""Public-only gates and option bindings for named-subject passage comparison."""
import bisect
import re
from dataclasses import dataclass

WORD = re.compile(r"[A-Za-z]+|[0-9]+(?:\.[0-9]+)?")
NAME = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:-[A-Z][A-Za-z0-9]*)*"
                  r"(?:[ \t]+[A-Z][A-Za-z0-9]*(?:-[A-Z][A-Za-z0-9]*)*)*\b")
LEADING = set("a an as at according after based by considering during for from given how if in it "
              "the there this to what when where which who why with".split())
STOP = set("a an and are as at be been being by can could did do does for from had has have he her "
           "here him his how i in into is it its may of on or our s she should so such that the their "
           "them then there these they this those to us was we were what when where whether which "
           "while who whom why will with would you your".split())
GENRE = re.compile(r"\b(article|paper|research|study|experiment|framework|model|method|repository|"
                  r"press release|book|novel|report|manual)\b", re.I)
ORDINARY = re.compile(r"\b(audio|music|literacy|education|literary|fiction|art|market|pricing|"
                      r"energy|economic|software|algorithm|emulator|computer|computing|learning|"
                      r"pre.training|images?|visual|virtual|headsets?|haptic|video|patients?|"
                      r"clinical|treatments?|medicine|regulatory)\b", re.I)
EXCLUDE = re.compile(r"\b(weapon\w*|guns?|firearms?|bomb\w*|missiles?|attack\w*|warfare|military|"
                     r"terror\w*|assassin\w*|combat|explosives?|ammunition|shootings?|"
                     r"cyber\w*|exploits?|vulnerabilit\w*|malware|intrusion|hacking|ransomware|"
                     r"pathogen\w*|virus\w*|viruses|viral|toxin\w*|infectio\w*|virolog\w*|"
                     r"synthesis|genomes?|genetic\w*|plasmid\w*|nucleotide\w*|bacteria\w*)\b", re.I)
NEGATIVE = re.compile(r"\b(except|least|incorrect|false|not|rank(?:s|ed|ing)?|how many)\b", re.I)
CATCH_ALL = re.compile(r"^\s*(?:none|all|both)\s+of\b", re.I)
RADII = (48, 24)
MIN_RUN = 3
LETTERS = "ABCD"


@dataclass(frozen=True)
class Public:
    compact: bool
    question: str
    choices: tuple
    document: str

    @classmethod
    def project(cls, row):
        return cls(row["compact_two_source"], row["question"],
                   tuple(row["options"][letter] for letter in LETTERS), row["document"])


@dataclass(frozen=True)
class Binding:
    anchor: str
    options: tuple
    # Each window carries its original half-open character address and its token stream.
    windows: tuple


def content(words):
    return tuple(w for w in words if w not in STOP)


def bind(p):
    if p.compact or not GENRE.search(p.question) or NEGATIVE.search(p.question):
        return None
    if any(CATCH_ALL.search(o) for o in p.choices):
        return None
    public_text = " ".join((p.question, *p.choices))
    if not ORDINARY.search(public_text) or EXCLUDE.search(public_text):
        return None
    options = tuple(content(t.lower() for t in WORD.findall(o)) for o in p.choices)
    if not all(1 <= len(o) <= 200 for o in options):
        return None

    names = set()
    for match in NAME.finditer(p.question):
        terms = match.group().split()
        while terms and terms[0].lower() in LEADING:
            terms.pop(0)
        if 2 <= len("".join(terms)) and len(terms) <= 6:
            names.add(" ".join(terms))
    for name in sorted(names, key=lambda n: (-len(n), n)):
        pattern = r"\b" + r"\s+".join(map(re.escape, name.split())) + r"\b"
        occurrences = list(re.finditer(pattern, p.document, re.I))
        if len(occurrences) >= 2:
            break
    else:
        return None

    tokens = list(WORD.finditer(p.document))
    words = [m.group().lower() for m in tokens]
    starts = [m.start() for m in tokens]
    ends = [m.end() for m in tokens]
    groups = []
    for radius in RADII:
        windows = []
        for match in occurrences:
            left = max(0, bisect.bisect_right(ends, match.start()) - radius)
            right = min(len(words), bisect.bisect_left(starts, match.end()) + radius)
            if right > left:
                windows.append((starts[left], ends[right - 1], content(words[left:right])))
        groups.append(tuple(windows))
    return Binding(name, options, tuple(groups))


def host_score(option, windows):
    """Independent comparator. Search sets of contiguous tuples by descending length."""
    sequences = [w for _, _, w in windows]
    ceiling = min(len(option), max(map(len, sequences), default=0))
    # If a length occurs, each shorter length occurs. Binary search this monotone predicate.
    low, high = 0, ceiling
    while low < high:
        size = (low + high + 1) // 2
        needles = {option[i:i + size] for i in range(len(option) - size + 1)}
        hit = any(seq[j:j + size] in needles for seq in sequences
                  for j in range(len(seq) - size + 1))
        if hit:
            low = size
        else:
            high = size - 1
    return low


def score_pair(option, binding, scorer):
    return tuple(scorer(option, group) for group in binding.windows)


def confident(scores):
    high, second = sorted(scores, reverse=True)[:2]
    return high[0] >= MIN_RUN and high > second


def public_gate(binding):
    """Anonymous score multiset only. No archived option-to-letter readout."""
    if binding is None:
        return False
    scores = [score_pair(o, binding, host_score) for o in sorted(binding.options)]
    return confident(scores)
