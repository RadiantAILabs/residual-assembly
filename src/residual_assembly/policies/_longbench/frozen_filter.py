"""Eligibility functions copied verbatim from the frozen exploratory audit."""
import re

PROMPT_DELIMITER = "\n</text>\n\nWhat is the correct answer to this question: "
PAIR = re.compile(r"\btwo\s+(?:articles|papers|departments|cases)\b", re.I)
COMPARE = re.compile(r"\b(?:differences?|comparison|in common)\b", re.I)
ABSTRACT = re.compile(r"^[ \t]*" + "[ \t]*".join("abstract") + r"\b", re.I | re.M)
REPORT = re.compile(r"^[ \t]*[^\n]{2,70}?\bcourt[ \t]*(?:\n[ \t]*)?report on trials\b", re.I | re.M)
CASE = re.compile(r"^the (first|second) case:", re.I | re.M)


def split_prompt(prompt):
    source, tail = prompt.rsplit(PROMPT_DELIMITER, 1)
    document = source.split("<text>\n", 1)[1]
    question, options = tail.split("\nChoices:\n", 1)
    options = options.rsplit("\n\nLet's think step by step.", 1)[0]
    labels = re.findall(r"^\(([A-D])\) ", options, re.M)
    return document, question.strip(), labels


def source_ranges(document, question, labels):
    """Public eligibility only. Return two disjoint [start,end) character ranges."""
    if labels != list("ABCD") or not PAIR.search(question) or not COMPARE.search(question):
        return None
    candidates = []
    abstracts = [m.start() for m in ABSTRACT.finditer(document)]
    if len(abstracts) == 2:
        first, second = abstracts
        seam = document.rfind("\n\n\n", first, second)
        if seam != -1 and seam + 3 > first:
            # Omit the second paper's front matter and the first paper's title.
            candidates.append(("abstracts", [(first, seam + 3), (second, len(document))]))
    reports = [m.start() for m in REPORT.finditer(document)]
    if len(reports) == 2:
        a, b = reports
        candidates.append(("court_reports", [(a, b), (b, len(document))]))
    cases = list(CASE.finditer(document))
    if [m[1].lower() for m in cases] == ["first", "second"]:
        a, b = (m.start() for m in cases)
        candidates.append(("numbered_cases", [(a, b), (b, len(document))]))
    return candidates[0] if len(candidates) == 1 else None

