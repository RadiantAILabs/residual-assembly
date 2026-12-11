"""Select a governed frame first, then a numerical role assignment inside it."""
import re
from .frames import frame_groups
from .readout import ROLES, argument_sites
from .scope import QUOTE


def slot_scores(q, span, block, subject):
    # Standalone quoted field names are legitimate requested objects. In a
    # larger object, quoted material governed by a reporting expression is a mention.
    ignored = list(subject)
    for match in QUOTE.finditer(q, *span):
        prefix = q[span[0]:match.start()]
        if re.search(r"\b(?:said|says|read|reads|wrote|written|quoted|e\.g\.|"
                     r"for example|such as|for instance)\s*[:,]?\s*$", prefix, re.I):
            ignored.append(match.span())
    return argument_sites(q, span, block, ignored)


def bijections(slots):
    if not all(slots):
        return []
    orders = []
    for roles in (ROLES, ROLES[::-1]):
        phrases = [max(sites, key=lambda s: s["scores"][role])
                   for sites, role in zip(slots, roles, strict=True)]
        orders.append(dict(roles=list(roles), score=sum(s["scores"][r] for r,s in zip(roles,phrases)),
                           original_phrases=phrases, temporal_interrogative=0))
    return sorted(orders, key=lambda o: o["score"], reverse=True)


def owner_quality(acts, q):
    # Structural licenses only. No field vocabulary, similarities, document
    # identity, candidate enumeration order or request position enters here.
    return (any(re.match(r"\s*(?:actual|real)\s+(?:question|task|request)\s*:", q[a.frame.region[0]:], re.I)
                for a in acts),
            all(not a.conditional for a in acts), any(a.attached for a in acts),
            all(a.force != "addressed list" for a in acts))


def resolve(owners):
    """Return a unique structural owner or an explicit ambiguity."""
    if not owners:
        return None, "no governed pair"
    best = max(o["license"] for o in owners)
    top = [i for i,o in enumerate(owners) if o["license"] == best]
    if len(top) != 1:
        return None, "multiple equally licensed request frames"
    return top[0], None


def choose_layout(rows):
    # Equal numerical totals often describe the exact same two witnesses on
    # two neighboring punctuation cuts. Prefer the stronger attachment then.
    trials = [(assignment["score"], row["layout"]["precedence"], i, j)
              for i,row in enumerate(rows) for j,assignment in enumerate(row["rankings"])]
    if not trials:
        return None, "no two scorable arguments"
    highest = max(score for score,_,_,_ in trials)
    supported = {tuple(rows[i]["rankings"][j]["roles"]) for score,_,i,j in trials if score == highest}
    if len(supported) != 1:
        return None, "equal numerical support for opposite orders"
    key = max(x[:2] for x in trials)
    top = [(i,j) for score,p,i,j in trials if (score,p) == key]
    def interpretation(i,j):
        win = rows[i]["rankings"][j]
        return tuple((r, tuple(s["chars"])) for r,s in zip(win["roles"],win["original_phrases"]))
    if len({interpretation(i,j) for i,j in top}) != 1:
        return None, "equal scores support different role assignments or evidence"
    return top[0][0], None


def choose(q, base, notes):
    active = [tuple(r) for r in base["operative_intervals"]]
    subject = base["subject_word_spans"]
    owners, evidence = [], []
    for acts, layouts, ledger in frame_groups(q, active, subject, base["subject"], notes):
        if not layouts:
            continue
        alternatives, fields = [], []
        for layout in layouts:
            slots = [slot_scores(q, (a,b), next(i for i,(lo,hi) in enumerate(active)
                              if lo <= a < b <= hi), subject) for a,b in layout["arguments"]]
            rankings = bijections(slots)
            alternatives.append(dict(layout=layout, rankings=rankings))
            fields.append(slots[0] + slots[1])
        owners.append(dict(anchors=[a.anchor for a in acts], regions=[a.frame.region for a in acts],
                           license=owner_quality(acts,q), layouts=alternatives))
        evidence.append(fields)
    index, why = resolve(owners)
    selected = None
    if index is not None:
        selected, why = choose_layout(owners[index]["layouts"])
    trace = dict(active_regions=ledger, excluded=base["excluded_demonstrations"],
                 owners=owners, owner=index, layout=selected, problem=why)
    if selected is None:
        return dict(request_layout=None, ordered_roles=[], all_field_sites=[], role_order_ranking=[],
                    order_problem=why, request_frame=trace)
    row = owners[index]["layouts"][selected]
    return dict(request_layout=row["layout"], ordered_roles=row["rankings"][0]["roles"],
                all_field_sites=evidence[index][selected], role_order_ranking=row["rankings"],
                order_problem=None, request_frame=trace)
