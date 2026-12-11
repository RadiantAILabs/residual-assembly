"""Matrix speech acts and their complements, in original question coordinates."""
from dataclasses import dataclass
import re

from . import request as grammar
from .scope import DEICTIC
from .ground import ground, tokenize

# These constructions describe the use of a quoted/reported request or its format.
# Their field vocabulary carries no directive force.
CONTEXT = re.compile(
    r"^\s*(?:(?:as|by way of|for|in)\s+)?(?:an?\s+|the\s+)?"
    r"(?:(?:earlier|previous|former|old|illustrative|hypothetical|sample|example|mock|quoted)\s+"
    r"(?:request|question|instruction|example|output|answer|form)|"
    r"(?:context|background|reference|comparison|illustration|formatting)(?:\s+only)?)(?:\b|:)", re.I)
REPORT = re.compile(r"\b(?:asked|said|wrote|quoted|suggested|used to|might|would|could|"
                    r"do not|don't|never|such as|for instance)\b", re.I)
PERSON = re.compile(r"\b(?:i|we)\s+(?:(?:am|are)\s+(?:asking|looking)\s+for|"
                    r"(?:request|require|seek)|(?:want|need|would like)(?:\s+to know)?)\b", re.I)
NOMINAL = re.compile(r"\b(?:(?:my|our|this|actual|current|real|requested|required|desired)\s+"
                     r"(?:request|question|fields?|outputs?|results?|values?|items?)|"
                     r"(?:fields?|items?|values?)\s+(?:requested|required|needed|to (?:return|report)))\b", re.I)
FIELD_HEAD = re.compile(r"^\s*(?:what|(?:the\s+)?(?:fields?|items?|values?|results?|information))\b", re.I)
CONTRAST = re.compile(r"(?:[,—]\s*(?:but|instead)\b|\bbut\s+(?=(?:for|i|we|please)\b))", re.I)
# With a real matrix predicate to the right, the preceding parenthetic/discourse
# material cannot serve as either of its direct objects.
DIVIDE = re.compile(r"\s*(?:[,—:]\s*(?:but\s+|instead\s+)?|\bbut\s+)", re.I)
ASIDE = re.compile(r"[,—]\s*(?:although|whereas|even (?:if|though)|because|"
                   r"as (?:in|an? |illustrated|shown)|for (?:example|instance|reference)|"
                   r"(?:which|that)\s+(?:might|could|would)|not\s+(?:the|as))\b", re.I)


@dataclass(frozen=True)
class Act:
    frame: grammar.Frame
    force: str
    anchor: tuple
    referent: str | None
    attached: bool
    conditional: bool


def local_referent(q, visible, region, body, notes):
    """Resolve only an explicit preposed/postposed topic against the real note slices."""
    lo, hi = region
    a, b = body
    for m in grammar.TOPIC.finditer(visible, lo, hi):
        if m.end() <= a:
            span = (m.end(), a)
        elif a < m.start() < b and not grammar.SEQUENCE.search(visible, m.end(), b):
            span = (m.end(), b)
        else:
            continue
        _, hit, _, _ = ground(tokenize(q, [span]), notes)
        if hit:
            return hit["subject"]
    return None


def acts(q, visible, region, subject, notes):
    lo, hi = region
    text = visible[lo:hi]
    # A context header owns its complement, even if punctuation makes a nested
    # imperative look root-initial. A separate deictic request is its own region.
    contrast = CONTRAST.search(visible, lo, hi)
    if contrast:
        right = grammar.trim(q, contrast.end(), hi)
        left = grammar.trim(q, lo, contrast.start())
        if left[0] < left[1] and right[0] < right[1]:
            rhs, _ = acts(q, visible, right, subject, notes)
            if rhs:
                lhs, _ = acts(q, visible, left, subject, notes)
                return lhs + rhs, None
    if CONTEXT.match(text):
        return [], "context header"
    head = DEICTIC.match(visible, lo, hi)
    begin = head.end() if head else lo
    # Reuse the tested complement and postposed-topic grammar at each possible
    # root. Direct address or a fronted topic can share a sentence with an aside.
    roots = {begin}
    for cut in DIVIDE.finditer(visible, begin, hi):
        tail = visible[cut.end():hi].lstrip()
        if (grammar.DELIVER.match(tail) or PERSON.match(tail) or NOMINAL.match(tail)
                or (grammar.QUESTION.match(tail) and q[lo:hi].rstrip().endswith("?")
                    and cut.group().strip() in ("—", ":", "but"))):
            prefix = visible[begin:cut.start()]
            if cut.group().strip() == ":" and (REPORT.search(prefix) or grammar.REFERENCE.search(prefix)):
                continue
            roots.add(cut.end())
    found = {}
    for start in sorted(roots):
        piece = visible[start:hi]
        f = grammar.frame(q, visible, (start, hi))
        anchor = None
        force = None
        if f and grammar.DELIVER.fullmatch(f.governor):
            m = next((m for m in grammar.DELIVER.finditer(visible, start, f.body[0])
                      if m.group() == f.governor), None)
            if m:
                prefix = visible[start:m.start()]
                if re.search(r"\b(?:the|this|that|a|an)\s+\w+\s*$", prefix, re.I) and re.match(r"(?:i|we)\b", m.group(), re.I):
                    continue
                # The verb in 'a note said: give ...' has a reporting governor.
                if not (REPORT.search(prefix) and not grammar.ADDRESS.fullmatch(prefix.strip())
                        and not re.search(r"[,—]\s*$", prefix)):
                    anchor, force = m.span(), "directive"
        elif f and f.governor in ("interrogative", "numbered argument"):
            match = (grammar.QUESTION if f.governor == "interrogative" else grammar.ORDINAL_HEAD).match(
                visible, f.body[0], f.body[1])
            if match:
                anchor, force = match.span(), f.governor
        elif f and (f.governor != "field list" or "?" in piece):
            marker = grammar.TOPIC.match(piece) or re.search(r"\S+", piece)
            anchor = (start + marker.start(), start + marker.end()) if marker else None
            force = "addressed list"
        # A nominal or first-person matrix request can license a field list even
        # without one of the legacy delivery verbs. Strip only its header.
        if force is None and not (REPORT.search(piece) or grammar.REFERENCE.search(piece)):
            nominal = NOMINAL.search(piece)
            want = PERSON.search(piece)
            # 'The file I need is ...' introduces a referent. 'What I need
            # is ...' licenses its complement. A relative desire is not a root.
            if want and piece[:want.start()].strip() and not (
                    FIELD_HEAD.match(piece) or re.search(r"[,—:]\s*$", piece[:want.start()])):
                want = None
            if want or nominal:
                m = want or nominal
                boundary = re.match(r"\s*(?::|are\b|is\b)\s*", piece[m.end():], re.I)
                if nominal and not want and not boundary:
                    continue
                end = start + m.end()
                if boundary:
                    end += boundary.end()
                a, b = grammar.trim(q, end, hi)
                if a < b:
                    anchor, force = (start + m.start(), start + m.end()), "requested complement"
                    f = grammar.Frame((start, hi), (a, b), force, True)
        if force is None:
            continue
        a, b = f.body
        aside = ASIDE.search(visible, a, b)
        if aside:
            a, b = grammar.trim(q, a, aside.start())
        if a >= b:
            continue
        # A request's own subject occurrence outside its field complement
        # distinguishes a grounded address from an unrelated topical mention.
        referent = local_referent(q, visible, (lo,hi), (a,b), notes)
        attached = bool(subject and referent == subject)
        conditional = bool(re.match(r"\s*(?:if|unless|assuming|supposing)\b", text, re.I))
        f = grammar.Frame((lo, hi), (a, b), f.governor, f.independent)
        act = Act(f, force, anchor, referent, attached, conditional)
        found[anchor, (a,b)] = act
    # If a more specific matrix verb follows an interrogative/conditional
    # preamble, its direct objects are the scope of that directive.
    direct = [act for act in found.values() if act.force in ("directive", "requested complement")]
    if direct:
        found = {k: act for k, act in found.items() if act in direct}
    return list(found.values()), None if found else "no positive matrix request"


def frame_groups(q, active, target, subject, notes):
    visible = grammar.syntax_text(q)
    ledger, available = [], []
    for reg in active:
        local, reason = acts(q, visible, reg, subject, notes)
        ledger.append(dict(region=reg, reason=reason, acts=[
            dict(governor=a.frame.governor, force=a.force, anchor=a.anchor,
                 body=a.frame.body, attached=a.attached, conditional=a.conditional,
                 local_referent=a.referent, conflicts=bool(subject and a.referent and a.referent != subject)) for a in local]))
        available.append([a for a in local if not (a.referent and subject and a.referent != subject)])

    def layouts(act):
        return list(grammar.candidates(q, visible, [act.frame], dict(chars=[
            target[0][0],target[-1][1]]) if target else None))

    singles = {a: layouts(a) for region in available for a in region}
    for region in available:
        for act in region:
            if singles[act]:
                yield (act,), singles[act], ledger
    for left, right in zip(available, available[1:]):
        for a in left:
            for b in right:
                if not a.frame.independent or not b.frame.independent:
                    continue
                # Two complete field lists cannot become each other's arguments.
                if singles[a] or singles[b]:
                    continue
                paired = grammar.candidates(q, visible, [a.frame, b.frame],
                                 dict(chars=[target[0][0],target[-1][1]]) if target else None)
                yield (a,b), list(paired), ledger
    yield (), [], ledger
