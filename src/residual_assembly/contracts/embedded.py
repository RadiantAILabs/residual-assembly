"""Fixed question-operand programs reached through the evidence deployment."""
from .schema import Family


PACKAGE = "backends.qwen35.evidence_deployment.vendor.question_operands"
question = Family(
    "question_operands", PACKAGE + ".inspect_plan", PACKAGE + ".bind_operands",
    "Fixed manifest. Supply a string document ID, original text and ordered, nonempty half-open candidate intervals within the document.",
    "Return a proposal with original text coordinates and provenance.",
    "Host request parser and fitted embedding role readouts",
    "Modified stage list or malformed candidate bounds raises ValueError. Unresolved names or role pairs can abstain.",
    "embedded", ("test_operation_contracts.EmbeddedTests", "test_evidence_subject.OperandRuntime"),
)


def plan(name, path, module, postcondition):
    prefix = PACKAGE + ("." + module if module else "")
    return question.op(name, path, "doc_id:str, document:str, question:str, candidates:sequence[span]",
                       "operand proposal", postcondition, lowering=prefix + ".inspect_plan",
                       dispatch=prefix + ".bind_operands")


QUESTION_OPERANDS = (
    plan("combined", "combined.ra", "",
         "Use the whole-name reader's subject fields and citations and the order router's role fields. Both readers must echo the same four inputs. Missing subject or missing role pair gives a null canonical question."),
    plan("subject", "question.ra", "subject",
         "Expose subject_document citations relative to the original document. Each candidate-local mention is rebased by its own candidate start. A missing subject gives a null canonical question."),
    plan("route", "order/route.ra", "order",
         "Return the primary result unchanged when its role list is nonempty. Otherwise run the earlier reader on the identical request and attach its route frame, marking an empty fallback order with a null selected digest."),
    plan("frame", "order/primary/question_operands/frame.ra", "order.primary.question_operands",
         "Retain the legacy participant and replace the order using the frame chooser. Recompute request-owner, argument and role citations, downstream fields and proposal digest from the chosen frame."),
    plan("participant", "order/primary/question_operands/question.ra", "order.primary.question_operands.legacy",
         "Read only the supplied candidate slices to bind the participant and role arguments. Cite the subject in the original question and rebase each candidate-local mention into the original document."),
    plan("earlier", "order/earlier/question_operands/question.ra", "order.earlier.question_operands",
         "Emit the highest-ranked role pair if one exists, otherwise an empty list. Its canonical question exists only for a bound subject and exactly two roles."),
)
