import re

LETTERS = 'ABCDEFGHIJ'

MENTION = re.compile(r"(?i:\b(?:the (?:correct|best|final) (?:answer|option|choice)|(?:my|the) answer)\s+(?:is|would be|should be|must be)\s+(?:(?:option|choice)\s+)?)\(?([A-J])\)?(?![A-Za-z])")

def strict_final(text, labels):
    lines = text.strip().splitlines()
    pat = re.compile(r'Answer:[ \t]*([A-J])')
    last = pat.fullmatch(lines[-1].strip()) if lines else None
    if last and last[1] in labels:
        declared = {m[1] for line in lines if (m := pat.fullmatch(line.strip()))}
        if declared == {last[1]}:
            return last[1]
    return None
