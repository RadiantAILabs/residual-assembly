"""Union of the two released grammars and independent raw-question proposals."""
from collections import defaultdict
from itertools import chain
import re

from . import request as grammar
from . import selection
from .frames import CONTEXT, frame_groups
from .legacy import cite
from .scope import DEICTIC, ILLUSTRATION, REPORTED_ANSWER, illustration_marker
from .structure import inside, regions, structural

GRAMMARS = {"4196c97d", "ebe46cfe"}


def old_layouts(q, active, notes):
    visible = grammar.syntax_text(q)
    frames = [f for s in active if (f := grammar.frame(q,visible,s))]
    groups = chain(((f,) for f in frames), ((a,b) for a,b in zip(frames,frames[1:])
                                           if a.independent and b.independent))
    for group in groups:
        bound = grammar.resolve_participant(q, notes, active, grammar.focus(q, visible, notes, group, active))
        for layout in grammar.candidates(q, visible, group, bound[1]):
            yield layout, "ebe46cfe", dict(bodies=[f.body for f in group])


def current_layouts(q, active, op, notes):
    for acts,layouts,_ in frame_groups(q, active, op["subject_word_spans"], op["subject"], notes):
        for layout in layouts:
            yield layout, "4196c97d", dict(anchors=[a.anchor for a in acts],
                        bodies=[a.frame.body for a in acts], license=selection.owner_quality(acts,q))


def features(assignment, slots):
    """Each selected witness must distinguish its own field, independent of the sum."""
    specific = []
    dominant = []
    margins = []
    for role, site, slot in zip(assignment["roles"], assignment["original_phrases"], slots, strict=True):
        other = "weekday" if role=="status" else "status"
        margin = site["scores"][role] - site["scores"][other]
        margins.append(margin)
        specific.append(margin > 0)
        dominant.append(site["scores"][role] > max(s["scores"][other] for s in slot))
    return dict(specific=specific, dominant=dominant, margins=margins)


def ownership(q, units, rows, op, parents):
    texts = [grammar.syntax_text(q[a:b]).strip() for a,b in units]
    mentions = []
    for (a,b),text in zip(units,texts):
        marked = any(illustration_marker(text,m) for m in ILLUSTRATION.finditer(text))
        continuing = any(inside((a,b),s) for s in op["excluded_demonstrations"]) and REPORTED_ANSWER.match(text)
        mentions.append(bool(CONTEXT.match(text) or marked or continuing or grammar.REFERENCE.match(text)
                             or re.match(r"^(?:if|suppose|imagine|assuming|never|do not|don't)\b", text, re.I)))
    for a,b in parents:
        text = grammar.syntax_text(q[a:b]).strip()
        mentions.append(bool(CONTEXT.match(text) or any(illustration_marker(text,m) for m in ILLUSTRATION.finditer(text))
                             or REPORTED_ANSWER.match(text)))
    scoped = any(DEICTIC.search(t) for t in texts)
    same_topic = any(inside(s,u) for s in op["subject_word_spans"] for u in units)
    # Broad requests need positive evidence in two different arguments. A high
    # sum from one field cannot license a paragraph on its own.
    eligible = [r for r in rows if r["rankings"] and
                (GRAMMARS.intersection(r["origins"]) or all(r["rankings"][0]["specific"]))]
    corroborated = any(all(r["rankings"][0]["dominant"]) for r in eligible)
    addressed = any(t.endswith("?") or re.search(r"\b(?:you|your|please)\b",t,re.I) for t in texts)
    governed = any("4196c97d" in r["origins"] for r in eligible)
    # A participant mention is evidence for the local referent. Two arbitrary
    # content words (e.g. words in a naming instruction) lack a clause boundary.
    paired = any(all(r["rankings"][0]["specific"]) and
                 ("clause" in r["origins"] or GRAMMARS.intersection(r["origins"]))
                 for r in eligible)
    return dict(mentioned=any(mentions), deictic=scoped, subject_local=same_topic,
                independently_typed=corroborated, addressed=addressed, governed=governed, paired_structure=paired,
                viable=bool(eligible))


def interpretation(row, assignment):
    return tuple((r,tuple(s["chars"])) for r,s in zip(assignment["roles"],assignment["original_phrases"]))


def decide(rows, previous):
    trials = []
    for i,row in enumerate(rows):
        if not row["rankings"]:
            continue
        win = row["rankings"][0]
        inherited = bool(GRAMMARS.intersection(row["origins"]))
        for j,r in enumerate(row["rankings"]):
            if r["score"] != win["score"] or not (inherited or all(r["specific"])):
                continue
            structural = inherited or any(k.startswith("clause") for k in row["origins"])
            trials.append((i,j,(all(r["specific"]), structural, r["score"])))
    if not trials:
        return None,None,"no eligible pair",[]
    best = max(t[2] for t in trials)
    tied = [(i,j) for i,j,s in trials if s==best]
    stages = [dict(rule="highest supported sum",candidates=tied)]

    def reading(indices):
        return {interpretation(rows[i],rows[i]["rankings"][j]) for i,j in indices}

    def narrow(rule, candidates):
        nonlocal tied
        if len(candidates)<len(tied):
            tied=candidates
            stages.append(dict(rule=rule,candidates=tied))

    def compare(rule, key):
        if len(tied)>1:
            value=max(key(i,j) for i,j in tied)
            narrow(rule,[(i,j) for i,j in tied if key(i,j)==value])

    compare("field-specific witnesses",lambda i,j: tuple(sorted(rows[i]["rankings"][j]["margins"])))
    compare("separator attachment",lambda i,j: rows[i]["layout"]["precedence"])
    if len(tied)>1:
        prev = [(i,j) for i,j in tied if rows[i]["layout"]["arguments"]==previous
                and all(rows[i]["rankings"][j]["dominant"])]
        if prev and len(reading(prev))==1:
            narrow("retained grounded segmentation",prev)
    if len(reading(tied))>1:
        return None,None,"unresolved competing witnesses or delivery orders",stages
    # With identical ordered witnesses, retain their governed constituent
    # if available. Tightness and coordinates only order equivalent evidence.
    compare("equivalent witnesses / governed segmentation",lambda i,j: bool(GRAMMARS.intersection(rows[i]["origins"])))
    compare("equivalent witnesses / shortest segmentation",lambda i,j: -sum(b-a for a,b in rows[i]["layout"]["arguments"]))
    compare("equivalent witnesses / original coordinates",lambda i,j: tuple((-a,-b) for a,b in rows[i]["layout"]["arguments"]))
    i,j=tied[0]
    rule = stages[-1]["rule"] if len(stages)>1 else "strict assignment" if len(tied)==1 else "identical derivations"
    return i,j,rule,stages


def pareto_owners(owners, indices):
    """For structural equals require one real layout to dominate every rival pair."""
    alternatives = {}
    for i in indices:
        support = []
        for row in owners[i]["layouts"]:
            for r in row["rankings"]:
                if r["score"]!=row["rankings"][0]["score"] or not all(r["specific"]):
                    continue
                by_role = dict(zip(r["roles"],r["margins"]))
                support.append((by_role["status"],by_role["weekday"]))
        alternatives[i] = sorted(set(support))
    def dominates(left,right):
        return all(a>=b for a,b in zip(left,right)) and left!=right
    return [i for i in indices if alternatives[i] and
            any(all(alternatives[j] and all(dominates(pair,p) for p in alternatives[j])
                    for j in indices if j!=i) for pair in alternatives[i])]


def choose(q, op, notes):
    active = [tuple(s) for s in op["operative_intervals"]]
    subject = op["subject_word_spans"]
    target = dict(chars=op["subject_chars"]) if subject else None
    units,nested = regions(q)
    previous = (op["request_layout"] or {}).get("arguments")
    inventory = defaultdict(dict)
    sources = chain(old_layouts(q,active,notes),current_layouts(q,active,op,notes),
                    structural(q,units,nested,target,subject))
    for layout,origin,proof in sources:
        args = tuple(map(tuple,layout["arguments"]))
        indices = tuple(i for i,(s,p) in enumerate(units) if any(a<s[1] and s[0]<b for a,b in args))
        enclosure = min((s for s in nested if all(inside(a,s) for a in args)),
                        key=lambda s:s[1]-s[0],default=None)
        owner = indices,enclosure
        if not indices:
            continue
        # Equal boundaries with distinct attachment strengths remain distinct
        # derivations. Both role bijections are evaluated on the ordered spans.
        signature = args,layout["separator"],layout["precedence"]
        row = inventory[owner].setdefault(signature,dict(layout=layout,origins={}))
        provenance = row["origins"].setdefault(origin,[])
        if proof not in provenance:
            provenance.append(proof)
    owners = []
    slot_cache = {}
    for (indices,enclosure),proposals in inventory.items():
        parents = [units[i][0] for i in indices] if enclosure else []
        unit_spans = [(enclosure[0]+1,enclosure[1]-1)] if enclosure else [units[i][0] for i in indices]
        rows = list(proposals.values())
        for r in rows:
            slots = []
            for a,b in r["layout"]["arguments"]:
                if (a,b) not in slot_cache:
                    block = next((i for i,(lo,hi) in enumerate(active) if lo<=a<b<=hi),-1)
                    slot_cache[a,b] = selection.slot_scores(q,(a,b),block,subject)
                slots.append(slot_cache[a,b])
            r["rankings"] = selection.bijections(slots)
            for rank in r["rankings"]:
                rank.update(features(rank,slots))
        ev = ownership(q,unit_spans,rows,op,parents)
        owners.append(dict(regions=unit_spans, enclosing_units=parents, paragraphs=list(dict.fromkeys(units[i][1] for i in indices)),
                           evidence=ev,layouts=rows))
    # A multi-clause owner has no claim to a full field list already supplied
    # by one of its children. It remains in the inventory for independent audit.
    pool = [i for i,o in enumerate(owners) if o["evidence"]["viable"] and not o["evidence"]["mentioned"]]
    complete = [set(owners[i]["regions"]) for i in pool if owners[i]["evidence"]["independently_typed"]
                and any(GRAMMARS.intersection(r["origins"]) or "clause" in r["origins"]
                        for r in owners[i]["layouts"] if r["rankings"] and all(r["rankings"][0]["dominant"]))]
    for i,o in enumerate(owners):
        o["contains_complete_owner"] = any(c < set(o["regions"]) for c in complete)
        e = o["evidence"]
        o["license"] = (e["deictic"], not o["contains_complete_owner"], not o["enclosing_units"], e["paired_structure"],
                        e["addressed"], e["governed"] or e["subject_local"], e["governed"], e["subject_local"], len(o["regions"])==1)
    owner_idx = layout_idx = rank_idx = None
    tied = []
    rule = None
    problem = "no eligible operative frame"
    owner_rule = "structural license"
    structural_tie = []
    if pool:
        best = max(owners[i]["license"] for i in pool)
        winners = [i for i in pool if owners[i]["license"]==best]
        if len(winners)>1:
            structural_tie = list(winners)
            winners = pareto_owners(owners,winners)
            owner_rule = "dominance in both field witnesses"
        if len(winners)==1:
            owner_idx = winners[0]
            layout_idx,rank_idx,rule,tied = decide(owners[owner_idx]["layouts"],previous)
            problem = None if layout_idx is not None else rule
        else:
            problem = "multiple equally supported operative frames"
    trace = dict(owners=owners,owner=owner_idx,layout=layout_idx,assignment=rank_idx,rule=rule,owner_rule=owner_rule,structural_tie=structural_tie,
                 tie_stages=tied,tied_layout_assignments=tied[0]["candidates"] if tied else [],previous_segmentation=previous,problem=problem,
                 raw_units=[s for s,p in units],nested=nested,excluded=op["excluded_demonstrations"])
    # A compact shared catalogue attests all original intervals referenced by
    # any derivation, including negative and losing candidates.
    spans = set()
    def collect(value):
        if isinstance(value,dict):
            for k,v in value.items():
                if k not in {"rankings","license","scores","precedence","specific","dominant","margins"}:
                    collect(v)
        elif isinstance(value,(list,tuple)):
            if len(value)==2 and all(type(n) is int for n in value):
                spans.add(tuple(value))
            else:
                for v in value:
                    collect(v)
    for o in owners:
        collect(o)
        for r in o["layouts"]:
            for rank in r["rankings"]:
                spans.update(tuple(s["chars"]) for s in rank["original_phrases"])
    spans.update(nested)
    spans.update(s for s,p in units)
    trace["citations"] = [cite(q,s) for s in sorted(spans)]
    if layout_idx is None:
        return dict(request_layout=None,ordered_roles=[],all_field_sites=[],role_order_ranking=[],
                    order_problem=problem,request_frame=trace)
    row = owners[owner_idx]["layouts"][layout_idx]
    ordered = [row["rankings"][rank_idx],row["rankings"][1-rank_idx]]
    return dict(request_layout=row["layout"],ordered_roles=ordered[0]["roles"],role_order_ranking=ordered,
                all_field_sites=[s for arg in row["layout"]["arguments"] for s in slot_cache[tuple(arg)]],
                order_problem=None,request_frame=trace)
