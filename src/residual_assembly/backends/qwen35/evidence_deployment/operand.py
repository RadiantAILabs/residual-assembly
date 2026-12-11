"""Bind the public request with the subject proposal guard inside frozen grounding."""
from pathlib import Path
import sys
from unittest.mock import patch
from .environment import same

def run(q, resolve, calls):
    vendor = Path(__file__).with_name("vendor")
    sys.path.insert(0,str(vendor))
    import question_operands as combined
    import question_operands.ground as ground
    same(Path(combined.__file__).resolve().parent, vendor/"question_operands", "private combined binder")
    same(ground.resolve_subject, resolve, "core subject hook")
    calls.entries.add(combined.bind_operands,combined.subject.bind_operands,combined.order.bind_operands,ground.ground)
    proposals = []
    def checked(question, note, links, occurrence):
        value=resolve(question,note,links,occurrence)
        proposals.append(dict(question_spans=links, original_note=note, note_chars=occurrence, returned=value))
        return value
    with patch.object(ground,"resolve_subject",checked):
        op = combined.bind_operands(**q)
    same(op["public"],q,"original operand request")
    same(op["downstream"]["subject"],op["operands"]["subject"],"selected subject")
    same(op["downstream"]["ordered_roles"],op["operands"]["ordered_roles"],"ordered roles")
    op["proposal_guard_calls"] = proposals
    return op, ["question_operands.bind_operands", "question_operands.subject.bind_operands",
                "question_operands.order.bind_operands", "question_operands.ground.ground"]
