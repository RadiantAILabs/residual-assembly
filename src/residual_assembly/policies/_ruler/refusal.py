import re

REFUSAL = re.compile(
    r'(?:The (?:provided documents|documents provided) do not contain information about '
    r'[^\n]+\.[”"]?|Not provided in the documents\.)', re.I)


def refusal(prediction):
    return bool(REFUSAL.fullmatch(prediction.strip()))

