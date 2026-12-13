"""Run evidence operations, with the native reader and writer supplied by a deployment."""

from importlib import import_module

from .handoffs import operation
from ..compiler import evidence_plan
from ..language.operators.evidence import SUBJECT, STATUS, HANDOFF, FIELD
from ..operators.evidence_handoff import document_candidates, selected_sentence_handoff


def load_deployment(spec, *, option="--deployment"):
    module, sep, name = spec.partition(":")
    if not sep or not all(part.isidentifier() for part in module.split(".")) or not name.isidentifier():
        raise ValueError(f"{option} requires an importable MODULE:FACTORY")
    try:
        factory = getattr(import_module(module), name)
    except (ImportError, AttributeError) as error:
        raise ValueError(f"Could not load {option} factory {spec}: {error}") from error
    if not callable(factory):
        raise ValueError(f"Expected a callable deployment factory at {spec}")
    return factory()


def _require_inputs(packet, names):
    if not isinstance(packet, dict) or packet.keys() != set(names):
        raise ValueError(f"Expected evidence packet with fields {', '.join(names)}")


def execute(config, packet, *, deployment=None):
    """Execute a validated program once. Host-only instructions take JSON operands."""
    plan = evidence_plan.build(config)
    artifacts = {}

    def stage(pc, op):
        instruction = plan["instructions"][pc]
        if op == "write":
            instruction = dict(instruction, fused=[s["op"] for s in plan["instructions"][pc:]])
        return operation("qwen.evidence", pc, op, instruction, packet, artifacts)

    if len(plan["instructions"]) == 1:
        if deployment is not None:
            raise ValueError("A single evidence operation takes its operands directly")
        instruction, = plan["instructions"]
        _require_inputs(packet, instruction["inputs"])
        with stage(0, instruction["op"]) as port:
            port.send("before", packet)
            try:
                value = _operator(instruction["op"])(**packet)
            except (KeyError, TypeError, IndexError) as error:
                raise ValueError(f"Invalid operands for {instruction['op']}: {error}") from error
            return port.send("after", value)

    _require_inputs(packet, ("doc_id", "question", "document", "candidates"))
    document_candidates(packet)
    if not isinstance(packet["question"], str):
        raise ValueError("Expected the original question text")
    if not all(callable(getattr(deployment, name, None)) for name in ("bind", "select", "write")):
        raise ValueError("The semantic writer requires a deployment with bind, select and write hooks")
    with stage(0, "bind") as port:
        port.send("before", packet)
        operand = deployment.bind(packet, _operator(SUBJECT.name))
        if not isinstance(operand, dict) or operand.get("public") != packet:
            raise ValueError("Operand belongs to a different public request")
        artifacts["operand"] = port.send("after", operand)
    with stage(1, "select") as port:
        port.send("before", operand)
        source = deployment.select(packet, operand, _operator(STATUS.name))
        if isinstance(source, dict) and source.keys() == {"reason"}:
            if not isinstance(source["reason"], str) or not source["reason"]:
                raise ValueError("Source abstention requires a reason")
            port.send("after", source)
            return dict(status="abstained", reason=source["reason"], result=None, input=None)
        _require_inputs(source, ("public", "entity", "doc_id", "document_sha256", "ordered_roles", "selections", "encoding"))
        if source["public"] != packet:
            raise ValueError("Source projection belongs to a different public request")
        artifacts["source"] = port.send("after", source)
    with stage(2, HANDOFF.name) as port:
        port.send("before", source)
        hand = _selected_input(packet, operand, source)
        artifacts["handoff"] = port.send("after", hand)
    # The deployment owns one call spanning reconcile fields and emit joint answer.
    with stage(3, "write") as port:
        port.send("before", hand["ordered_spans"])
        writer = deployment.write(packet, hand["ordered_spans"], _operator(FIELD.name))
        if not isinstance(writer, dict) or writer.get("status") not in ("abstained", "complete") or "result" not in writer:
            raise ValueError("Expected a writer result with completion or abstention status")
        port.send("after", writer)
    return dict(writer, input=hand)


def _selected_input(packet, operand, source):
    hand = selected_sentence_handoff(packet, source["ordered_roles"], source["selections"], source["encoding"])
    if any(source[key] != hand[key] for key in ("doc_id", "document_sha256")):
        raise ValueError("Source projection belongs to a different original document")
    downstream = operand.get("downstream")
    if not isinstance(downstream, dict) or hand["ordered_roles"] != downstream.get("ordered_roles"):
        raise ValueError("Source role order disagrees with the bound operand")
    if set(hand["ordered_roles"]) != {"status", "weekday"}:
        raise ValueError("A resolved semantic source requires the weekday and status roles")
    hand["subject"] = downstream.get("subject")
    if not isinstance(hand["subject"], str) or not hand["subject"] or source["entity"] != hand["subject"]:
        raise ValueError("Source projection disagrees with the bound subject")
    for site in source["selections"]:
        if site.get("doc_id") != hand["doc_id"] or site.get("document_sha256") != hand["document_sha256"]:
            raise ValueError("Selected decision is missing its original document identity")
        if site.get("owner") != hand["subject"]:
            raise ValueError("Source selection disagrees with the bound subject")
        if "candidate_chars" not in site:
            raise ValueError("Selected decision is missing its enclosing candidate provenance")
        if site.get("selected") is not True or "text" not in site or "token_indices" not in site:
            raise ValueError("Expected the accepted decision with its original text and token indices")
    return hand


def _operator(name):
    if name == HANDOFF.name:
        return selected_sentence_handoff
    if name == SUBJECT.name:
        from ..operators.evidence_subject import resolve_subject
        return resolve_subject
    if name == STATUS.name:
        from ..operators.evidence_status import project_evidence
        return project_evidence
    if name == FIELD.name:
        from ..operators.evidence_field import reconcile_field
        return reconcile_field
    raise ValueError(f"Unknown host evidence operation {name!r}")
