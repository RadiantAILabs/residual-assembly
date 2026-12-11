"""The stage read and binary retrieval prompts, and the stage's one-line interface."""

import re


GROUND = "Answer the relation question by copying a short phrase from the original request. Return only that phrase."
READ = ("Answer the relation question using the notes and the facts in hand. "
        "Reply on one line: Note <letter>: <short answer>. Copy the short answer from the supporting note.")
SCORE = ("Retrieve evidence for the request, one record at a time. An evidence record can establish a link "
         "needed to interpret a later record, or supply part of the requested answer. Match the referent and "
         "conditions. Use only the supplied evidence and candidate. Reply Yes or No.")
TAIL = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _system(instruction):
    return "<|im_start|>system\n" + instruction + "<|im_end|>\n<|im_start|>user\n"


def _fact(artifact):
    text = artifact["name"] + ": " + artifact["value"]
    if artifact["address"] is not None:
        text += "\nSource text: " + artifact["source_text"]
    return text


def stage_prompt(question, relation, facts=(), notes=None):
    body = "Original request: " + question
    if facts:
        body += "\n\nFacts in hand:\n" + "\n".join(map(_fact, facts))
    if notes is not None:
        body += "\n\nNotes:\n" + "\n".join(k + ". " + v for k, v in notes.items())
    body += "\n\nRelation question: " + relation
    if notes is None:
        return _system(GROUND) + body + TAIL
    return _system(READ) + body + TAIL + "Note"


def scorer_prompts(question, facts, key, notes):
    held = "\n".join("- " + _fact(fact) for fact in facts) or "(none)"
    prefix = (_system(SCORE) + "Request: " + question + "\n\nEvidence already in hand:\n" + held
              + "\n\nRetrieval target: " + key + "\n\n")
    suffixes = ["Candidate: " + text +
                "\nDoes this candidate supply the retrieval target for the request, given the held evidence?"
                + TAIL for text in notes.values()]
    return prefix, suffixes


def decode(engine, ids):
    return engine.tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def label_token(engine, prompt, prompt_ids, form):
    token = engine.encode(form)
    if (len(token) != 1 or decode(engine, token) != form
            or engine.encode(prompt + form) != prompt_ids + token):
        raise ValueError(f"Expected one exact token for {form!r} at the read boundary")
    return token[0]


class InvalidField(ValueError):
    """The model stream did not yield a complete field."""


def parse_field(raw_text, first_raw, notes=None):
    fields = re.split(r"<\|im_end\|>|<\|endoftext\|>|[\r\n]", raw_text, maxsplit=1)
    if len(fields) == 1:
        raise InvalidField("unterminated_at_budget")
    value = fields[0].strip()
    address = None
    if notes is not None:
        address = first_raw.strip()
        label, delimiter, value = value.partition(":")
        if address not in notes or label.strip() != address:
            raise InvalidField("invalid_generated_note_label")
        if not delimiter:
            raise InvalidField("missing_field_delimiter")
    value = value.strip()
    if not value or "<|" in value:
        raise InvalidField("empty_or_control_field")
    return value, address
