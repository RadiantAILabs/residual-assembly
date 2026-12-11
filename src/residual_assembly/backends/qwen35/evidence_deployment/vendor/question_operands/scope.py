"""Discourse scope in half-open character intervals in the original question."""
import re

# A quote can contain field values, an example label or the actual requested name.
# It has no discourse force of its own. Retain every original offset.
QUOTE = re.compile(r'''"[^"\n]*"|“[^”\n]*”|‘[^’\n]*’|(?<!\w)'[^'\n]+'(?!\w)''')
PAREN = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")
BORDER = re.compile(r'''[.!?;](?:["'”’])?(?=\s|$)|\n+''')
ILLUSTRATION = re.compile(
    r"\b(?:exampl\w*|sampl\w*|illustrat\w*|demonstrat\w*|mock|e\.g\.|"
    r"format(?:ting)? (?:only|guide|sample)|to show (?:how|the layout)|"
    r"as a model|suppose|imagine)\b", re.I)
# An example word used as a noun inside a subject description is not an opener.
NAMING = re.compile(r"^\s+(?:named|called|marked|label(?:l)?ed|known as|whose name)\b", re.I)
SUBJECT_PREFIX = re.compile(r"\b(?:named|called|marked|label(?:l)?ed)\s*$", re.I)
DEICTIC = re.compile(r"\b(?:actual|real)\s+(?:question|task|request)\s*:\s*", re.I)
REPORTED_ANSWER = re.compile(
    r"^(?:asked\b|when asked\b|if asked\b|the (?:result|output|answer|response)\b|"
    r"(?:its|that|this|it|one|we|you)\b.*?\b(?:answer|result|output|would|gives?|returns?)\b)", re.I)


def illustration_marker(text, match):
    before, after = text[:match.start()], text[match.end():]
    if NAMING.match(after) or SUBJECT_PREFIX.search(before):
        return False
    # A noun in a fronted topic can itself be called a sample or example.
    # The introductory phrase "for example" instead opens an illustration.
    topic = re.search(r"\b(?:for|about|regarding|concerning|look up)\s+[^,:;]*$", before, re.I)
    return not topic or topic.group().strip().casefold() == "for"


def clauses(question, *, original=False, protected=()):
    visible = QUOTE.sub(lambda m: " " * len(m.group()), question)
    if not original:
        visible = PAREN.sub(lambda m: " " * len(m.group()), visible)
    # Split at sentence ends, including punctuation before a closing quote.
    stops = {0, len(question)}
    stops.update(m.end() for m in BORDER.finditer(question)
                 if not any(a <= m.start() and m.end() < b for a,b in protected)
                 and (m.group().startswith("\n") or visible[m.start()] != " "
                 or (len(m.group()) > 1 and m.group()[-1] in "\"'”’")))
    stops.update(m.start() for m in DEICTIC.finditer(visible))
    cuts = sorted(stops)
    in_example = False
    regions = []
    for start, end in zip(cuts, cuts[1:]):
        while start < end and question[start].isspace():
            start += 1
        while start < end and question[end-1].isspace():
            end -= 1
        if start == end:
            continue
        text = visible[start:end]
        markers = ILLUSTRATION.finditer(text)
        if original:
            marker = any(not NAMING.match(text[m.end():]) and not SUBJECT_PREFIX.search(text[:m.start()])
                         for m in markers)
        else:
            marker = any(illustration_marker(text,m) for m in markers)
        if marker:
            reason = "illustration marker"
        elif in_example and REPORTED_ANSWER.search(text.lstrip()):
            reason = "reported answer continuing illustration"
        else:
            reason = "request"
        in_example = reason != "request"
        regions.append(dict(chars=[start, end], reason=reason))
    return regions
