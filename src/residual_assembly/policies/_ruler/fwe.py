"""Frozen FWE gate and byte policy. No roster IDs, grade keys, model or I/O."""
from collections import Counter
import hashlib
import re

HEADER = (b"Read the following coded text and track the frequency of each coded word. "
          b"Find the three most frequently appeared coded words. ")
QUESTION = (b"\nQuestion: Do not provide any explanation. Please ignore the dots '....'. "
            b"What are the three most frequently appeared words in the above coded text?")
MEMBER = re.compile(rb"\s*([1-3])\.\s+(\*\*)?([a-z]+)(?(2)\*\*)")
MAX_WORD = 8
MAX_CARDS = 2


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def parse_list(answer):
    pos, terms = 0, []
    for i in range(1, 4):
        match = MEMBER.match(answer, pos)
        if not match or int(match[1]) != i:
            return None
        terms.append(dict(word=match[3].decode(), answer_bytes=list(match.span(3))))
        pos = match.end()
    if answer[pos:].strip() or len({x["word"] for x in terms}) != 3:
        return None
    return terms


def signatures(word):
    return {word} | {word[:i] + word[i+1:] for i in range(len(word))}


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b), 1) if x != y),
                min(len(a), len(b)) + 1)


def edit(a, b):
    """Exact unit edit from emitted a to source b. Right-align equivalent gap placements."""
    if a == b:
        return None
    p = first_difference(a, b) - 1
    if len(a) == len(b):
        if a[p+1:] == b[p+1:]:
            return "substitute"
        if p+1 < len(a) and a[p:p+2][::-1] == b[p:p+2] and a[p+2:] == b[p+2:]:
            return "transpose"
    if len(a) == len(b)+1 and a[p+1:] == b[p:]:
        return "delete"
    if len(a)+1 == len(b) and a[p:] == b[p+1:]:
        return "insert"
    return None


def census(source, answer):
    require(source.startswith(HEADER) and source.endswith(QUESTION), "FWE prompt framing")
    left, right = len(HEADER), len(source) - len(QUESTION)
    body = source[left:right]
    counts, first = Counter(), {}
    for m in re.finditer(rb"\S+", body):
        word = m[0]
        if word == b"...":
            continue
        require(re.fullmatch(rb"[a-z]+", word), "invalid FWE source record")
        name = word.decode()
        counts[name] += 1
        first.setdefault(name, left + m.start())
    n = counts.total()
    require(n > 0, "empty corpus")
    terms = parse_list(answer)
    common = dict(corpus_bytes=[left, right], corpus_sha256=sha(body), words=n, types=len(counts),
                  terms=terms, absent=[], cards=[])
    if terms is None:
        return dict(common, gate="list_closed")
    for term in terms:
        w = term["word"]
        term["occurrences"] = counts[w]
        term["source_bytes"] = [first[w], first[w]+len(w)] if w in first else None
    names = [t["word"] for t in terms]
    common["absent"] = [i for i, w in enumerate(names) if not counts[w]]
    if len(common["absent"]) != 1:
        return dict(common, gate="all_present" if not common["absent"] else "multiple_absent")
    bad = names[common["absent"][0]]
    if len(bad) > MAX_WORD:
        return dict(common, gate="width")
    keys = signatures(bad)
    for name in sorted(counts):
        if (name not in names and len(name) <= MAX_WORD and counts[name] * 100 >= n
                and keys & signatures(name)):
            start = first[name]
            common["cards"].append(dict(word=name, occurrences=counts[name],
                                        source_bytes=[start, start+len(name)]))
    size = len(common["cards"])
    gate = ("no_close" if size == 0 else "too_many" if size > MAX_CARDS else
            "unique" if size == 1 else "ambiguous")
    return dict(common, gate=gate)


def eligible(case):
    return case["gate"] in ("unique", "ambiguous")


def absent(case):
    return case["terms"][case["absent"][0]]["word"]


def unit_cards(case):
    return [c for c in case["cards"] if edit(absent(case), c["word"])]


def table(case):
    words = [absent(case), *(c["word"] for c in case["cards"])]
    anchor = "slot"
    while anchor in words:
        anchor += "x"
    text, spans = "", []
    for w in words:
        spans.append([len(text), len(text) + 1 + len(w)])  # includes one BPE-leading space
        text += f" {w} {anchor}"
    return text, anchor, spans


def splice(case, source, answer, card, emitted):
    """Permit exactly the original bad-word interval to change."""
    a, b = case["terms"][case["absent"][0]]["answer_bytes"]
    s, t = card["source_bytes"]
    require(answer[a:b] == absent(case).encode() and
            emitted == source[s:t] == card["word"].encode(), "splice provenance")
    new = answer[:a] + emitted + answer[b:]
    require(parse_list(new) is not None, "duplicate or malformed splice")
    return new


