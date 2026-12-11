"""Public four-field binding and the source owner's (question, notes) operand adapter."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from .request import candidates, focus, frame, resolve_participant, syntax_text
from .readout import label_arguments, tokenizer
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
    regions = clauses(question)
    active = [tuple(r["chars"]) for r in regions if r["reason"] == "request"]
    visible = syntax_text(question)
    frames = [f for region in active if (f := frame(question, visible, region))]
    groups = [[f] for f in frames]
    groups.extend([f,g] for f,g in zip(frames,frames[1:]) if f.independent and g.independent)
    best = None
    chosen_layout = None
    sites, orders = [], []
    def participant(local_frames):
        binding = focus(question, visible, notes, local_frames, active)
        return resolve_participant(question, notes, active, binding)

    subject = participant(frames)
    # Bind the subject within the same frame(s) as each proposed argument list.
    # Focus can also come from a separate naming directive in the discourse.
    for local in groups:
        binding = participant(local)
        spans = binding[1]["word_spans"] if binding[1] else []
        for layout in candidates(question, visible, local, binding[1]):
            field_sites, rankings = label_arguments(question, layout, active, spans)
            if not rankings:
                continue
            win = rankings[0]
            quality = (layout["precedence"], win["temporal_interrogative"], win["score"])
            if best is None or quality > best:
                best = quality
                subject, chosen_layout = binding, layout
                sites, orders = field_sites, rankings
    ranking, target, hits, reason, focus_kind, focus_intervals = subject
    spans = target["word_spans"] if target else []
    roles = orders[0]["roles"] if orders else []
    return dict(operative_chars=[active[0][0],active[-1][1]] if active else None,
                operative_text=" ".join(question[a:b] for a,b in active),
                operative_intervals=[list(r) for r in active], excluded_demonstrations=[
                    r["chars"] for r in regions if r["reason"] != "request"],
                regions=regions, subject=target["subject"] if target else None,
                subject_chars=target["chars"] if target else None, subject_word_spans=spans,
                subject_ranking=ranking, subject_problem=reason,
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
