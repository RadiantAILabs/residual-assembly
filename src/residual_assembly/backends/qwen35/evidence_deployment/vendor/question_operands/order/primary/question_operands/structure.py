"""Coordinate-preserving proposals from punctuation, constituents and field witnesses."""
import re
from itertools import groupby

from . import request as grammar
from .ground import SKIP, tokenize
from .readout import ROLES, scores
from .scope import QUOTE

BLANK = re.compile(r"\n[^\S\n]*\n+")
END = re.compile(r"[.!?](?=\s|$)|[;\n]")
LINK = re.compile(grammar.SEQUENCE.pattern + r"|[:;\n—–]|\s-\s", re.I)
PHRASE = re.compile(r"\b(?:the|a|an|its|their|whether|when|which|what|how)\b", re.I)


def inside(s, t):
    return t[0] <= s[0] < s[1] <= t[1]


def stripped(q, a, b):
    while a < b and q[a].isspace():
        a += 1
    while a < b and q[b-1].isspace():
        b -= 1
    return a, b


def partitions(q, bounds, separators):
    a, b = bounds
    for lo, hi in separators:
        if a <= lo < hi <= b:
            span = stripped(q, a, lo)
            if span[0] < span[1]:
                yield span
            a = hi
    span = stripped(q, a, b)
    if span[0] < span[1]:
        yield span


def nesting(q):
    """Matched quotes/brackets only. A malformed opener cannot mask the suffix."""
    quoted = [m.span() for m in QUOTE.finditer(q)]
    hidden = QUOTE.sub(lambda m: " " * len(m.group()), q)
    parents = {")": "(", "]": "[", "}": "{"}
    stack, matched = [], []
    for i, ch in enumerate(hidden):
        if ch in "([{":
            stack.append((ch, i))
        elif ch in parents and stack and parents[ch] == stack[-1][0]:
            matched.append((stack.pop()[1], i + 1))
    return sorted(quoted + matched)


def regions(q):
    nested = nesting(q)
    paragraphs = list(partitions(q, (0, len(q)), [m.span() for m in BLANK.finditer(q)]))
    units = []
    for p in paragraphs:
        # Keep sentence punctuation with the unit so its mood is observable.
        stops = [p[0]] + [m.end() for m in END.finditer(q, *p)
                          if not any(inside(m.span(), s) for s in nested)] + [p[1]]
        units.extend((s, p) for a,b in zip(stops, stops[1:])
                     if (s := stripped(q, a, b))[0] < s[1])
    return units, nested


def anchor_runs(q, region, subject, children):
    """Opposite-role runs come from single raw content words, before choosing any split."""
    anchors = []
    for word, a, b, _ in tokenize(q, [region]):
        if word in SKIP - {"when"} or any(inside((a,b), s) for s in [*subject, *children]):
            continue
        vals = scores((word,))
        d = vals[ROLES[0]] - vals[ROLES[1]]
        if d:
            anchors.append((ROLES[int(d < 0)], (a,b), abs(d)))
    return [max(group, key=lambda s:s[2]) for _,group in groupby(anchors, key=lambda s:s[0])]


def raw_layout(q, visible, bounds, left, right, cue, level, subject):
    a = grammar.argument(q, visible, *left, subject)
    b = grammar.argument(q, visible, *right, subject)
    if not a or not b or a[1] > b[0]:
        return None
    frame = grammar.Frame(bounds, bounds, "clause structure", False)
    return grammar.layout(visible, a, b, cue, level, [frame])


def structural(q, units, nested, subject, subject_spans):
    # Pair direct children within each constituent. Re-enter each nested scope
    # independently, retaining the outer parse as a competing interpretation.
    local = []
    for unit, paragraph in units:
        layers = [(unit, None)] + [((a+1,b-1),(a,b)) for a,b in nested
                                    if inside((a,b),unit) and a+1 < b-1]
        for body, enclosing in layers:
            children = [s for s in nested if inside(s,body)]
            links = [m for m in LINK.finditer(q,*body) if not any(inside(m.span(),s) for s in children)]
            direct_children = [s for s in children if not any(s!=t and inside(s,t) for t in children)]
            anchors = anchor_runs(q, body, subject_spans, children)
            if enclosing is None:
                local.append((unit,paragraph,anchors))
            def emit(left,right,cue,level,kind,proof):
                layout = raw_layout(q,q,body,left,right,cue,level,subject)
                return (layout,kind,dict(constituent=body,enclosure=enclosing,sites=proof)) if layout else None
            for i,cut in enumerate(links):
                cue = cut.group().strip().casefold()
                level = 1 if cue in (",",":","—","–","-") else 2 if cue=="and" else 3
                before = links[i-1].end() if i else body[0]
                after = links[i+1].start() if i+1 < len(links) else body[1]
                # Both wide attachments and neighboring siblings, including
                # unequal depths, are legal when punctuation is ambiguous.
                for lo in sorted({before,body[0]}):
                    for hi in sorted({after,body[1]}):
                        item = emit((lo,cut.start()),(cut.end(),hi),cue,level,
                                    "clause", [cut.span()])
                        if item:
                            yield item
            # A parent clause can coordinate children that each contain their
            # own list or punctuation. Cite their interiors as sibling fields,
            # while the enclosing and nested parses remain separate candidates.
            for (a,b),(c,d) in zip(direct_children,direct_children[1:]):
                if b-a<=2 or d-c<=2:
                    continue
                between=[m for m in links if b<=m.start()<m.end()<=c]
                for marker in between or [None]:
                    cue=marker.group().strip().casefold() if marker else "sibling constituents"
                    level=2 if marker else 1
                    item=emit((a+1,b-1),(c+1,d-1),cue,level,"clause",
                              [(a,b),(c,d)]+([marker.span()] if marker else []))
                    if item:
                        yield item
            for left,right in zip(anchors, anchors[1:]):
                x,y = left[1],right[1]
                proof = [x,y]
                # The compact witnesses form one interpretation. Expanded NPs
                # preserve modifiers even without a recognized coordination.
                gap = q[x[1]:y[0]]
                cue = next((m.group().lower() for m in grammar.SEQUENCE.finditer(gap)
                            if m.group().lower() in grammar.REVERSE), "witness sequence")
                item = emit(x,y,cue,0,"witness",proof)
                if item:
                    yield item
                cuts = {y[0], *(m.start() for m in PHRASE.finditer(q,x[1],y[0]))}
                for cut in sorted(cuts):
                    item = emit((body[0],cut),(cut,body[1]),cue,0,"witness",proof)
                    if item:
                        yield item
    # Field descriptions can occupy separate clauses, even with intervening
    # clauses without usable content. Never bridge distinct raw paragraphs here.
    for _,group in groupby(local, key=lambda row:row[1]):
        available = [r for r in group if r[2]]
        for (a,_,xs),(b,_,ys) in zip(available,available[1:]):
            if not any(x[0] != y[0] for x in xs for y in ys):
                continue
            pair = next((x[1],y[1]) for x in reversed(xs) for y in ys if x[0]!=y[0])
            layout = raw_layout(q,q,(a[0],b[1]),a,b,"successive clauses",1,subject)
            if layout:
                yield layout,"clause pair",dict(constituent=(a[0],b[1]),enclosure=None,sites=pair)
