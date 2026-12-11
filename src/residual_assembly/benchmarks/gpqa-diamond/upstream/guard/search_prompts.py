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

