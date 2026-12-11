"""A small English grammar for requests for two fields. All spans index the input."""
from dataclasses import dataclass
import re

from .ground import ground, tokenize
from .scope import PAREN, QUOTE, clauses

# Hide quoted literals and parenthetical asides from syntax. Quoted arguments
# themselves remain available to grounding and classification at their original sites.
DELIVER = re.compile(
    r"\b(?:give|tell(?:\s+(?:me|us))?|report|list|return|supply|provide|show|"
    r"state|specify|write|output|print|say|indicate|identify|put|place|present|"
    r"(?:continue|finish|end|close|follow)\s+with|answer(?:\s+with)?|I(?:’d|'d) like(?: to know)?|start\s+with|lead\s+with|begin\s+with|"
    r"(?:i|we)\s+(?:need|want|would like)(?:\s+to know)?)\b", re.I)
# License a delivery verb at a speech-act boundary. In particular the word
# "answer" inside a prepositional phrase is a noun, even when field words follow.
ADDRESS = re.compile(
    r"(?:(?:please|now|kindly|just|also|only|finally|first(?:ly)?|second(?:ly)?|then|next|last|"
    r"and|so|instead|in (?:this|that) order|(?:can|could|would|will) you|you (?:must|should))\s*)+$", re.I)
FORMAT_OBJECT = re.compile(
    r"\s*(?:(?:a|an|the|only|single|one|two|your)\s+)*(?:separator|delimiter|comma|"
    r"semicolon|pipe|format|template|literal|quotation|punctuation|layout)s?\b", re.I)
QUESTION = re.compile(r"\b(?:what|which|when|whether|how|has|have|is|are|does|did|will|can)\b", re.I)
TOPIC = re.compile(r"\b(?:for|about|regarding|concerning|as to|with respect to|in the case of|look up|focus on|"
                   r"interested in|asking about|concerns?|refers? to|called|named|"
                   r"(?:subject|target|one|file|entry|request)\s+(?:(?:i|we) (?:want|need) )?is)\b", re.I)
HYPOTHESIS = re.compile(r"\b(?:if|suppose|assuming|imagine|might|could|would|"
                        r"(?:do|must|should) not|don't|never|such as|for instance)\b", re.I)
REFERENCE = re.compile(
    r"\b(?:possible|permitted|allowed|valid|illustrative|suggested|hypothetical|"
    r"available|acceptable|candidate)\s+(?:output|answer|response|value|label|choice|format)s?\b|"
    r"\b(?:answer|output|response|value|label)s?\s+(?:could|may|might|can|would|include)\b", re.I)
META_OBJECT = re.compile(r"\s*(?:me\s+|us\s+)?(?:only\s+)?(?:the\s+|a\s+)?"
                         r"(?:possible|allowed|available|valid|permitted|acceptable)\s+"
                         r"(?:values?|labels?|answers?|outputs?|responses?|formats?)\b", re.I)
SUFFIX = re.compile(r",?\s+\bin (?:that|this|the requested) order\b|"
                    r"\s+(?:rather than|instead of|as opposed to)\b|"
                    r"[,;]\s*(?:using|without|formatted|separated|such as|e\.g\.|"
                    r"for instance|where (?:the |each |either )?(?:answer|value|field))\b", re.I)
SEQUENCE = re.compile(
    r"\b(?:and\s+then|followed\s+by|preceded\s+by|prior\s+to|ahead\s+of|"
    r"before|after|then|afterwards|secondly|next\s+up|and)\b|[,|/→]", re.I)
REVERSE = {"after", "preceded by"}
ORDINAL = re.compile(r"\b(first(?:ly)?|second(?:ly)?|last)\b", re.I)
ORDINAL_HEAD = re.compile(r"(?:the\s+)?(?:first(?:ly)?|second(?:ly)?|then|next|last)(?:\b|$)", re.I)
DESIGNATOR = re.compile(
    r"\b(?:look up|refer to|asking about|interested in|focus on|(?:my|our|this|the)\s+"
    r"(?:request|question|subject|target)\s+(?:is|concerns|refers to)|"
    r"the\s+\w+\s+(?:i|we)\s+(?:want|need)\s+is|(?:i|we)\s+(?:mean|refer to|am concerned with))\b", re.I)


def trim(question, a, b):
    while a < b and (question[a].isspace() or question[a] in ",;:.?!"):
        a += 1
    while b > a and (question[b-1].isspace() or question[b-1] in ",;:.?!"):
        b -= 1
    return a, b


def syntax_text(question):
    visible = QUOTE.sub(lambda m: "~" * len(m.group()), question)
    return PAREN.sub(lambda m: " " * len(m.group()), visible)


@dataclass(frozen=True)
class Frame:
    region: tuple
    body: tuple
    governor: str
    # A speech act or initial ordinal can license a single field across a boundary.
    independent: bool


def frame(question, visible, region):
    a, b = region
    text = visible[a:b]
    # Consider the governor of the matrix request. Imperatives quoted or
    # embedded under a conditional/modal/negative do not license arguments.
    verb = None
    for match in DELIVER.finditer(text):
        prefix = text[:match.start()]
        clause = re.split(r"[,;:—]", prefix)[-1].strip()
        direct = (not clause or ADDRESS.fullmatch(clause) or TOPIC.match(clause)
                  or re.match(r"(?:i|we)\b", match.group(), re.I))
        if not direct:
            continue
        if HYPOTHESIS.search(clause) and not re.fullmatch(r"(?:could|would) you(?: please)?", clause, re.I):
            continue
        if re.search(r"\b(?:to|the|an?|possible|would|might|could|should|can|says?|saying)\s*$", clause, re.I):
            continue
        if META_OBJECT.match(text[match.end():]) or FORMAT_OBJECT.match(text[match.end():]):
            continue
        # A desire for an entity can introduce the topic of the later request.
        if re.match(r"\s+is\b", text[match.end():], re.I):
            continue
        verb = match
        break
    if verb:
        start, governor = a + verb.end(), verb.group()
    else:
        if re.search(r"\b(?:do not|don't|never)\s+", text, re.I):
            return None
        if DESIGNATOR.search(text) and not ("?" in text or ORDINAL.search(text)):
            return None
        if REFERENCE.search(text) or HYPOTHESIS.match(text.lstrip()):
            return None
        start, governor = a, "field list"
        # A preposed topic ends at the first clause delimiter. Keep the rest
        # of the sentence in the frame even when the topic has a modifier.
        topic = TOPIC.match(text.lstrip())
        delim = re.search(r"[:,—]", text) if topic else None
        if delim:
            # A comma attached to an appositive name is inside the topic.
            boundary = re.search(r"[:,—]\s*(?=(?:what|which|when|whether|how|has|does|is)\b)", text, re.I)
            start = a + (boundary or delim).end()
            governor = "topic complement"
        interrogative = QUESTION.match(visible[start:b].lstrip())
        ordinal = ORDINAL_HEAD.match(visible[start:b].lstrip())
        if interrogative:
            governor = "interrogative"
        elif ordinal:
            governor = "numbered argument"
        elif re.match(r"(?:its|their|that (?:one|entry)'s)\b", text, re.I) and SEQUENCE.search(text):
            governor = "anaphoric field list"
        elif not (delim or "?" in text or re.search(r"\b(?:first|second)\s*[,;]", text, re.I)):
            return None
    body = visible[start:b]
    # Skip a delivery preamble such as an order/format description before
    # a colon. Quoted punctuation was masked before locating that delimiter.
    intro = re.match(r"\s*(?:(?:me|us)\s+)?(?:in\b[^:]*|(?:the )?following[^:]*)\s*:\s*", body, re.I)
    if intro:
        start += intro.end()
    elif ":" in body:
        header = body.split(":",1)[0]
        if not ORDINAL.search(header) and not SEQUENCE.search(header):
            start += len(header) + 1
    suffix = SUFFIX.search(visible, start, b)
    if suffix:
        b = suffix.start()
    ref = REFERENCE.search(visible, start, b)
    if ref:
        # An apposition describing possible output labels has no argument role.
        boundary = visible.rfind(",", start, ref.start())
        b = boundary if boundary >= start else ref.start()
    body = trim(question, start, b)
    if body[0] == body[1]:
        return None
    return Frame(region, body, governor, bool(verb or governor in ("interrogative", "numbered argument")))


def focus(question, visible, notes, frames, active, proposals):
    topical, postposed, complements = [], [], []
    for f in frames:
        a, b = f.region
        # Try the explicit topic of this directive, including a postposed PP.
        front = None
        for m in TOPIC.finditer(visible, a, b):
            if m.start() < f.body[0]:
                # Limit a fronted topic to its clause, so an earlier
                # instructional adjunct cannot absorb the actual topic.
                prefix = visible[a:m.start()].rstrip()
                if prefix and not re.search(r"(?:^|[,;:]|\b(?:now|and))\s*$", prefix, re.I):
                    continue
                end = f.body[0]
                if m.end() < end:
                    front = trim(question, m.end(), end)
            elif m.end() < f.body[1]:
                tail = trim(question, m.end(), f.body[1])
                if not SEQUENCE.search(visible, *tail):
                    postposed.append(tail)
                else:
                    complements.append(tail)
        if front:
            topical.append(front)
    designated = []
    for a, b in active:
        marker = DESIGNATOR.search(visible, a, b)
        if REFERENCE.search(visible, a, b) or HYPOTHESIS.match(visible, a, b):
            continue
        if marker and not HYPOTHESIS.search(visible[a:marker.start()]):
            designated.append(trim(question, marker.end(), b))
        elif TOPIC.match(visible, a, b) and not any(f.region == (a,b) for f in frames):
            designated.append((a,b))
    descriptions, detached = [], []
    for a,b in active:
        text = visible[a:b]
        if any(f.region == (a,b) for f in frames) or REFERENCE.search(text) or HYPOTHESIS.search(text):
            continue
        # A standalone topic can identify the referent on either side of a
        # copula or through a naming construction before a separate directive.
        if re.search(r"\b(?:is the one|is my|is our|in question|at issue|in view|"
                     r"named|called|marked|labeled|labelled|asking|concerns?|regarding|referring to|(?:my|our) (?:subject|target))\b", text, re.I):
            descriptions.append((a,b))
        elif not DELIVER.search(text) and re.match(r"(?:(?:use|take|select|consider)\s+)?(?:the|this|that)\b", text, re.I):
            # Detached definite NPs may introduce a referent before an
            # anaphoric request. Suppress instructions and asserted clauses.
            if not re.search(r"\b(?:is|are|was|were|has|have|must|should|will|can|"
                             r"format|answer|output|response|label|order|fields?)\b", text, re.I):
                detached.append((a,b))
    # A discourse topic can be established in its own sentence; field nouns
    # may themselves occur as document words. Prefer the explicit name slot.
    for label, spans in (("preposed topic", topical), ("discourse topic", designated),
                         ("postposed topic", postposed), ("named description", descriptions),
                         ("embedded topic", complements), ("detached topic", detached),
                         ("fronted participant", [(f.region[0], f.body[0]) for f in frames
                           if f.region[0] < f.body[0] and not REFERENCE.search(visible,*f.region)
                           and not HYPOTHESIS.search(visible,f.region[0],f.body[0])]),
                         ("request participant", [f.body for f in frames])):
        if not spans:
            continue
        tokens = tokenize(question, sorted(set(spans)))
        asides = [m.span() for m in PAREN.finditer(question)]
        words = [t for t in tokens if not any(t[1] < b and a < t[2] for a,b in asides)]
        ranking, target, hits, why = ground(words, notes, proposals, sorted(set(spans)), label, asides)
        if ranking:
            return ranking, target, hits, why, label, spans
    return [], None, [], "no grounded request participant", None, []


def resolve_participant(question, notes, active, binding, proposals):
    """Retain the independently grounded discourse referent across field frames."""
    previous_scope = [r["chars"] for r in clauses(question, original=True, protected=proposals.protected) if r["reason"] == "request"]
    prior = ground(tokenize(question, previous_scope), notes, proposals, previous_scope, "inherited discourse participant")
    proposals.discourse_ranking = prior[0]
    winner = prior[1]
    target = binding[1]
    if not winner or (target and target["terms"] == winner["terms"]):
        return binding

    if target and target.get("note_hits") and (
            set(map(tuple, winner["word_spans"])) < set(map(tuple, target["word_spans"]))
            and any(n == m and x <= a < b <= y for n,a,b in prior[2] for m,x,y in binding[2])):
        # The wider lookup rediscovered only part of this same grounded
        # description. A short name occurring at another site still competes.
        proposals.handoffs.append(dict(reason="wider lookup recovered a fragment",
                                       before=winner["chars"], after=target["chars"]))
        return binding

    # A definitive exclusion is needed to remove an existing discourse referent.
    # Multiple occurrences give the name multiple chances to be used referentially.
    mentions = [r["chars"] for r in prior[0] if r["terms"] == winner["terms"]]
    for lo,hi in active:
        visible = syntax_text(question[lo:hi])
        if REFERENCE.search(visible) or HYPOTHESIS.match(visible.lstrip()) or FORMAT_OBJECT.match(visible):
            continue
        for a,b in mentions:
            if not lo <= a < b <= hi:
                continue
            # A meta/format complement or parenthetical is a mention of the name.
            # A separately licensed topic may instead supply the discourse referent.
            if any(x.start() <= a-lo and b-lo <= x.end() for x in PAREN.finditer(question[lo:hi])):
                continue
            if target and target.get("note_hits") and binding[4] in {
                    "preposed topic", "postposed topic", "discourse topic"}:
                suffix = SUFFIX.search(visible)
                if suffix and a >= lo + suffix.start() and not any(
                        x <= a < b <= y for x,y in binding[5]):
                    proposals.handoffs.append(dict(reason="wider mention is in the delivery suffix",
                                                   before=[a,b], after=target["chars"]))
                    continue
            if target and binding[4] in {"preposed topic", "postposed topic", "discourse topic"}:
                # A distinct explicit participant wins over a name in a field argument
                # or a formatting instruction, if both names occur in that request.
                if any(lo <= x < y <= hi for x,y in target["word_spans"]):
                    if (not set(winner["terms"]) & set(target["terms"])
                            and not any(x <= a and b <= y for x,y in binding[5])):
                        return binding
            return (*prior, "inherited discourse participant", previous_scope)
    return binding


def argument(question, visible, a, b, subject):
    if subject:
        sa, sb = subject["chars"]
        # Remove the grounded postposed topic and its introducing preposition.
        for m in reversed(list(TOPIC.finditer(visible, a, b))):
            if m.end() <= sa and sb <= b and not visible[sb:b].strip(" ~.,?!"):
                b = m.start()
                break
    a,b = trim(question, a,b)
    return (a,b) if a < b else None


def ordinal_at_edge(text):
    # Match ordinals attached to the argument, avoiding internal noun modifiers.
    m = re.search(r"^\s*(?:the\s+)?(first(?:ly)?|second(?:ly)?|last)\b|"
                  r"\b(first|second|last)\s*$", text, re.I)
    return (m.group(1) or m.group(2)).lower() if m else ""


def candidates(question, visible, frames, subject):
    """Partition a single frame or coordinate two independently requested fields."""
    if len(frames) == 2:
        spans = [argument(question, visible, *f.body, subject) for f in frames]
        if all(spans):
            yield layout(visible, *spans, "successive requests", 1, frames)
        return

    f, = frames
    a,b = f.body
    fronted = re.match(r"(after|before)\s+(?:giving|reporting|listing|stating|writing|"
                       r"returning|showing|providing|answering)\s+([^,;]+)[,;]", visible[f.region[0]:a], re.I)
    if fronted:
        lhs = argument(question, visible, *(f.region[0]+i for i in fronted.span(2)), subject)
        rhs = argument(question, visible, a,b, subject)
        if lhs and rhs:
            yield layout(visible, lhs, rhs, "fronted " + fronted[1].lower(), 3, frames)
    for split in SEQUENCE.finditer(visible, a, b):
        lhs = argument(question, visible, a, split.start(), subject)
        rhs = argument(question, visible, split.end(), b, subject)
        if lhs and rhs:
            cue = split.group().lower()
            level = 1 if cue == "," else 2 if cue == "and" else 3
            yield layout(visible, lhs, rhs, cue, level, frames)


def layout(visible, lhs, rhs, cue, level, frames):
    left, right = (ordinal_at_edge(visible[a:b]) for a,b in (lhs,rhs))
    # An ordinal may precede the imperative instead of its direct object.
    left = left or ordinal_at_edge(visible[frames[0].region[0]:frames[0].body[0]])
    if len(frames) == 2:
        right = right or ordinal_at_edge(visible[frames[1].region[0]:frames[1].body[0]])
    reverse = cue in REVERSE or cue == "fronted before" or left.startswith(("second","last")) or right.startswith("first")
    ordered = [rhs,lhs] if reverse else [lhs,rhs]
    return dict(arguments=ordered, separator=cue, reversed=reverse,
                precedence=level + (3 if left or right else 0),
                governors=[f.governor for f in frames], regions=[f.region for f in frames])
