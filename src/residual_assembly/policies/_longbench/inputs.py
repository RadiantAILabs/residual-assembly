"""LongBench public prompt framing and exact field projection."""
import re
from .frozen_filter import PROMPT_DELIMITER
from .support import need

LETTERS = tuple("ABCD")
START = "Please read the following text and answer the questions below.\n\n<text>\n"
SUFFIX = ("\n\nLet's think step by step.\n\nBased on your thoughts, what is the single, most likely answer choice? "
          "The last line of your response should be in the following format: 'Answer: \\boxed{A/B/C/D}' "
          "(e.g. 'Answer: \\boxed{A}').")


def parts(prompt):
    source, tail = prompt.rsplit(PROMPT_DELIMITER, 1)
    need(source.startswith(START) and tail.endswith(SUFFIX), "unexpected original prompt frame")
    question, block = tail.removesuffix(SUFFIX).split("\nChoices:\n", 1)
    matches = list(re.finditer(r"(?:\A|\n)\(([A-D])\) ", block))
    need([m[1] for m in matches] == list(LETTERS) and matches[0].start() == 0, "invalid options")
    choices = [block[m.end():matches[i+1].start() if i < 3 else len(block)] for i, m in enumerate(matches)]
    return source[len(START):], question, choices



def original(row):
    """Accept a raw publisher projection or its lossless public field representation."""
    need(isinstance(row, dict), "expected LongBench row")
    keys = set(row) - {"id", "benchmark", "native_observation"}
    if "benchmark" in row:
        need(row["benchmark"] == "longbench2", "expected longbench2")
    if "id" in row:
        need(isinstance(row["id"], str), "expected string sampler identity")
    if keys == {"prompt"}:
        need(isinstance(row["prompt"], str), "expected public prompt text")
        return row["prompt"]
    need(keys == {"document", "question", "options"}, "expected prompt or document/question/options")
    doc, question, opts = (row[k] for k in ("document", "question", "options"))
    if isinstance(opts, dict):
        need(set(opts) == set(LETTERS), "expected A-D options")
        opts = [opts[k] for k in LETTERS]
    need(isinstance(opts, list) and len(opts) == 4 and
         all(isinstance(s, str) for s in (doc, question, *opts)), "expected four original option strings")
    raw = (START + doc + PROMPT_DELIMITER + question + "\nChoices:\n"
           + "\n".join(f"({k}) {v}" for k, v in zip(LETTERS, opts)) + SUFFIX)
    need(parts(raw) == (doc, question, opts), "ambiguous original fields")
    return raw
