"""Bind one evidence operation, or the staged semantic writer, to its public port."""

from ..language.operators.evidence import DOCUMENT_COORDINATES, EVIDENCE_OPERATORS, SUBJECT, STATUS, HANDOFF, FIELD, RECEIVE

TARGET = "qwen.evidence"
SEMANTIC_PROGRAM = (SUBJECT.name, STATUS.name, HANDOFF.name, FIELD.name, RECEIVE.name)


def parse(source):
    lines = [line.partition("#")[0].rstrip() for line in source.splitlines()]
    lines = [line for line in lines if line]
    if lines[:1] != [f"target {TARGET}"]:
        raise ValueError("Expected target qwen.evidence")
    by_statement = {op.statement: op.name for op in EVIDENCE_OPERATORS.values()}
    try:
        config = {"evidence_program": [by_statement[line] for line in lines[1:]]}
    except KeyError as error:
        raise ValueError(f"Unknown evidence instruction {error.args[0]!r}") from error
    build(config)
    return config


def build(config):
    if not isinstance(config, dict) or config.keys() != {"evidence_program"}:
        raise ValueError("Invalid evidence plan operands")
    program = config["evidence_program"]
    if not isinstance(program, list) or not all(isinstance(name, str) for name in program):
        raise ValueError("Expected an evidence instruction list")
    composed = tuple(program) == SEMANTIC_PROGRAM
    if not composed and (len(program) != 1 or program[0] not in SEMANTIC_PROGRAM[:-1]):
        raise ValueError("Expected one host operation or the ordered subject-to-joint writer program")
    instructions = []
    for name in program:
        op = EVIDENCE_OPERATORS[name]
        instruction = dict(op=name, inputs=list(op.inputs), output=op.output, executor=op.executor)
        if name == HANDOFF.name:
            instruction.update(coordinates=DOCUMENT_COORDINATES, writer_input="ordered_spans",
                               order="requested role order, then selection order within each role",
                               provenance="whole_note_spans", effect="observe original document")
        instructions.append(instruction)
    return dict(format="ra.evidence/1", target=TARGET, operands=config, instructions=instructions,
                input="public request" if composed else "operation operands")
