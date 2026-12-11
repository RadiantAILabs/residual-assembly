import re


def quoted_value(field, source):
    if field["source_text"] != source:
        raise ValueError("Scalar source mismatch")
    value = field["value"].strip()
    span = field["value_span"]
    if span is not None:
        a, b = span
        if not (0 <= a < b <= len(source) and source[a:b].casefold() == value.casefold()):
            raise ValueError("Scalar span mismatch")
        return source[a:b], [a, b], "literal"
    if not value.endswith(".") or not any(c.isspace() for c in value) or not value[-2:-1].isalnum():
        return None
    # Preserve a unique whole phrase where the source continues into another clause.
    pattern = r"(?<!\w)" + re.escape(value[:-1]) + r"(?!\w)"
    matches = list(re.finditer(pattern, source, re.IGNORECASE))
    if len(matches) != 1:
        return None
    a, b = matches[0].span()
    if b == len(source) or source[b] not in ",;:":
        return None
    return source[a:b], [a, b], "final_period_at_clause_boundary"
