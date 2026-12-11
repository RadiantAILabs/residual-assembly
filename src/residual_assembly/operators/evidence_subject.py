"""Validate a subject proposal using original question and document witnesses."""

import re
import unicodedata


# A separated modifier must be introduced as part of a designation. Bare
# copulas, prepositions and field nouns also occur in ordinary questions.
_MARKER = r"(?:marked|named|called|labelled|labeled|designated|tagged)"
_CLASSIFIER = r"(?:copy|entry|edition|version|variant|form|record|one)"
_NAMED = re.compile(
    rf"(?:(?:{_CLASSIFIER} )?(?:(?:that|which) (?:is|was) )?{_MARKER}(?: as)?"
    rf"|(?:{_CLASSIFIER} )?whose (?:name|label) is)(?: (?:the|an?))?"
)
_QUALIFIER_OF = re.compile(rf"{_CLASSIFIER} of(?: (?:the|an?))?")


def _fold(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def designation_direction(gap):
    """Return the source order licensed by an original gap between question words."""
    if not gap or not (gap[0].isspace() and gap[-1].isspace()):
        return None
    connector = _fold(gap)
    if _NAMED.fullmatch(connector):
        return "forward"
    if _QUALIFIER_OF.fullmatch(connector):
        return "reverse"
    return None


def _span(text, span):
    if not isinstance(span, (list, tuple)) or len(span) != 2:
        raise ValueError("expected a half-open character span")
    start, end = span
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
        raise ValueError("character span outside original text")
    return start, end


def _word_char(char):
    return char.isalnum() or char in "_#@+/" or unicodedata.category(char) in {"Pd", "Mn", "Mc", "Me"}


def _bounded(text, start, end):
    """Exclude substrings of words, IDs and hyphenated names, allowing possessives."""
    if start and (_word_char(text[start - 1]) or text[start - 1] == "."):
        return False
    if start >= 2 and text[start - 1] in "'’" and text[start - 2].isalnum():
        return False
    if end < len(text) and _word_char(text[end]):
        return False
    if end + 1 < len(text) and text[end] in ".'’" and text[end + 1].isalnum():
        return bool(re.match(r"['’]s\b", text[end:], re.IGNORECASE))
    return True


def resolve_subject(question, document, question_spans, document_span):
    """Return the original spelling supported by this proposal, or None.

    The host supplies ordered half-open question links and one half-open source
    occurrence, in Python Unicode character indices. A contiguous spelling or
    an explicit naming relation must account for the complete source spelling.
    The surrounding resolver owns nominal boundaries, scope, ties and ranking.
    Invalid coordinates raise ValueError. Empty question links abstain.
    """
    if not isinstance(question, str) or not isinstance(document, str):
        raise ValueError("expected original question and document text")
    lo, hi = _span(document, document_span)
    if not isinstance(question_spans, (list, tuple)):
        raise ValueError("expected an ordered sequence of question spans")
    links = [_span(question, span) for span in question_spans]
    if any(end > start for (_, end), (start, _) in zip(links, links[1:])):
        raise ValueError("question links must be ordered and disjoint")
    if not links or not _bounded(document, lo, hi):
        return None

    spelling = document[lo:hi]
    source = _fold(spelling)
    first, last = links[0][0], links[-1][1]
    if not source or not _bounded(question, first, last):
        return None
    # The complete original interval must witness the literal, including any
    # connectors or identifier punctuation internal to it.
    gaps = [question[end:start] for (_, end), (start, _) in zip(links, links[1:])]
    if all(gap.isspace() for gap in gaps) and _fold(question[first:last]) == source:
        return spelling

    groups = []
    group_start = first
    directions = set()
    for (_, end), (start, _), gap in zip(links, links[1:], gaps):
        if gap.isspace():
            continue
        direction = designation_direction(gap)
        if direction is None:
            return None
        directions.add(direction)
        groups.append(question[group_start:end])
        group_start = start
    groups.append(question[group_start:last])
    if directions == {"reverse"}:
        groups.reverse()
    if len(directions) == 1 and source == _fold(" ".join(groups)):
        return spelling
    return None
