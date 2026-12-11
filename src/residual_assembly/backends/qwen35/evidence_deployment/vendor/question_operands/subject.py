"""Public four-field binding and the source owner's (question, notes) operand adapter."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from .proposals import Proposals, contains
from .request import DELIVER, FORMAT_OBJECT, HYPOTHESIS, REFERENCE, candidates, focus, frame, resolve_participant, syntax_text
from .readout import argument_sites, label_arguments, tokenizer
from .scope import clauses

PLAN = Path(__file__).with_name("question.ra")
STAGES = (
    "read original question and candidate note text",
    "scope illustrations and recognize request governors and topic phrases",
    "ground the request participant against names in the original notes",
    "partition requested arguments at coordination and sequencing operators",
    "assign the two roles within those arguments with frozen input embeddings",
    "emit subject and ordered roles with original coordinates",
)


@lru_cache(maxsize=1)
def inspect_plan():
    lines = tuple(PLAN.read_text().splitlines())
    if lines != ("target qwen.question_operands", *STAGES):
        raise ValueError("unsupported operand plan")
    return dict(target="qwen.question_operands", stages=list(STAGES), roles=["status","weekday"],
                coordinates="half-open Unicode characters, zero-based original token indices",
                plan_sha256=sha256(PLAN.read_bytes()).hexdigest())


def canonical_for_source(result):
    words = {"status": "authorization status", "weekday": "next review weekday"}
    if result["subject"] is None or len(result["ordered_roles"]) != 2:
        return None
    return 'For "' + result["subject"] + '", give the ' + " and then the ".join(
        words[r] for r in result["ordered_roles"]) + "."


def parse(question, notes):
    """Binding/acceleration adapter. Note coordinates here are local to each caller slice."""
    inspect_plan()
    notes = list(notes)
    visible = syntax_text(question)
    proposals = Proposals(question, notes, {m.start() for m in DELIVER.finditer(visible)})
    regions = clauses(question, protected=proposals.protected)
    active = [tuple(r["chars"]) for r in regions if r["reason"] == "request"]
    frames = [f for region in active if (f := frame(question, visible, region))]
    groups = [[f] for f in frames]
    groups.extend([f,g] for f,g in zip(frames,frames[1:]) if f.independent and g.independent)
    best = None
    chosen_layout = None
    sites, orders = [], []

    def participant(local_frames):
        binding = focus(question, visible, notes, local_frames, active, proposals)
        return resolve_participant(question, notes, active, binding, proposals)

    discourse = subject = participant(frames)
    # Bind the subject within the same frame(s) as each proposed argument list.
    # Focus can also come from a separate naming directive in the discourse.
    for local in groups:
        binding = participant(local)
        # A field group can widen a detached designation to an incidental
        # instruction. Its local tie must not erase the actual designated site.
        target = discourse[1]
        if (target and target.get("note_hits") and discourse[4] == "discourse topic"
                and binding[1] is None and binding[3] == "multiple equally grounded names"
                and binding[4] == discourse[4] and target in binding[0]
                and all(r["subject"] == target["subject"] or not any(
                    a <= r["chars"][0] < r["chars"][1] <= b for a,b in discourse[5])
                    for r in binding[0] if r["score"] == binding[0][0]["score"])):
            proposals.handoffs.append(dict(reason="local tie widened the designated intervals",
                                           before=binding[5], after=target["chars"]))
            binding = discourse
        target = binding[1]
        spans = target["word_spans"] if target else []
        for layout in candidates(question, visible, local, binding[1]):
            field_sites, rankings = label_arguments(question, layout, active, spans)
            choice = binding
            if not rankings and target and binding[4] in {"request participant", "inherited discourse participant"}:
                # The subject mask can consume the field itself. Only try an
                # already witnessed antecedent if it restores this same layout.
                earlier = [r for r in active if r[1] <= local[0].region[0]
                           and not HYPOTHESIS.search(visible[slice(*r)])
                           and not REFERENCE.search(visible[slice(*r)])
                           and not FORMAT_OBJECT.match(visible[slice(*r)])]
                ref = proposals.earlier_title(earlier)
                if ref and any(contains(arg, target["chars"]) and
                               not argument_sites(question, arg, 0, spans) for arg in layout["arguments"]):
                    field_sites, rankings = label_arguments(question, layout, active, ref["word_spans"])
                    if rankings:
                        choice = (proposals.discourse_ranking, ref, ref["note_hits"], None,
                                  "earlier quoted participant", earlier)
                        proposals.handoffs.append(dict(reason="subject consumed field argument",
                                                       before=target["chars"], after=ref["chars"]))
            if not rankings:
                continue
            win = rankings[0]
            quality = (choice is binding, layout["precedence"], win["temporal_interrogative"], win["score"])
            if best is None or quality > best:
                best = quality
                subject, chosen_layout = choice, layout
                sites, orders = field_sites, rankings
    ranking, target, hits, reason, focus_kind, focus_intervals = subject
    spans = target["word_spans"] if target else []
    roles = orders[0]["roles"] if orders else []
    hits = proposals.finalize_citations(hits)
    return dict(operative_chars=[active[0][0],active[-1][1]] if active else None,
                operative_text=" ".join(question[a:b] for a,b in active),
                operative_intervals=[list(r) for r in active], excluded_demonstrations=[
                    r["chars"] for r in regions if r["reason"] != "request"],
                regions=regions, subject=target["subject"] if target else None,
                subject_chars=target["chars"] if target else None, subject_word_spans=spans,
                subject_ranking=ranking, subject_problem=reason,
                grounding=proposals.trace(focus_kind, focus_intervals,
                                          chosen_layout["regions"] if chosen_layout else [f.region for f in frames]),
                subject_in_notes=[dict(candidate_index=i, relative_chars=[a,b]) for i,a,b in hits],
                ordered_roles=roles, role_order_ranking=orders, all_field_sites=sites,
                request_layout=chosen_layout, subject_construction=focus_kind,
                subject_intervals=focus_intervals,
                order_problem=None if orders else "no licensed pair of field arguments",
                scope="request governors, grounded participant and ordered argument slots")


@lru_cache(maxsize=128)
def offsets(text):
    return tokenizer().encode(text, add_special_tokens=False).offsets


def cite(text, chars):
    a, b = chars
    ids = [i for i,(x,y) in enumerate(offsets(text)) if x < b and a < y]
    if not 0 <= a < b <= len(text) or not ids:
        raise ValueError("unsupported or empty original interval")
    return dict(chars=[a,b], text=text[a:b], token_indices=ids)


def bind_operands(*, doc_id, document, question, candidates):
    """Consume exactly one public request and return operands plus independently checkable coordinates."""
    if not isinstance(document,str) or not isinstance(question,str) or not isinstance(doc_id,str):
        raise ValueError("expected original text and string identifier")
    bounds = []
    for span in candidates:
        if isinstance(span,dict):
            if set(span) != {"start","end"}:
                raise ValueError("expected candidate start/end")
            span = [span["start"],span["end"]]
        a,b = span
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(document):
            raise ValueError("invalid candidate character bounds")
        bounds.append((a,b))
    result = parse(question,[document[a:b] for a,b in bounds])
    mentions = []
    for ref in result["subject_in_notes"]:
        idx = ref["candidate_index"]
        start,end = bounds[idx]
        a,b = ref["relative_chars"]
        if not 0 <= a < b <= end-start:
            raise ValueError("mention outside note")
        span = cite(document, [start+a,start+b])
        mentions.append(dict(**ref, candidate_chars=[start,end], **span))
    fields = []
    if result["role_order_ranking"]:
        win = result["role_order_ranking"][0]
        fields = [dict(role=r, **cite(question,site["chars"]))
                  for r,site in zip(win["roles"],win["original_phrases"],strict=True)]
    return dict(public=dict(doc_id=doc_id, document=document, question=question, candidates=candidates),
                document_sha256=sha256(document.encode()).hexdigest(),
                question_sha256=sha256(question.encode()).hexdigest(), operands=result,
                provenance=dict(operative=[cite(question,x) for x in result["operative_intervals"]],
                                excluded=[cite(question,x) for x in result["excluded_demonstrations"]],
                                subject_question=[cite(question,x) for x in result["subject_word_spans"]],
                                request_arguments=[cite(question,x) for x in (result["request_layout"] or {}).get("arguments",[])],
                                subject_document=mentions, role_question=fields),
                downstream=dict(subject=result["subject"], ordered_roles=result["ordered_roles"],
                                source_question=canonical_for_source(result)))


__all__ = ["parse","bind_operands","canonical_for_source","inspect_plan"]
