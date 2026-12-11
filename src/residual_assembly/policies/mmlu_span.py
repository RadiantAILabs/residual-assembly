import re

def _value_span(source, value):
    """Locate an unambiguous generated phrase in original source character offsets."""
    matches = re.finditer(r"(?=(" + re.escape(value) + r"))", source, re.IGNORECASE)
    first = next(matches, None)
    if first is not None and next(matches, None) is None:
        return list(first.span(1))
    return None
