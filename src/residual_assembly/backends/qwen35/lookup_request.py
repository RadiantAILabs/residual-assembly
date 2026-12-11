"""Frozen predecessor request grammars and half-open token/document coordinates."""
import re
from dataclasses import dataclass
from hashlib import sha256

WORKED = ("Ignore numbers. Give only the nearest word before the requested occurrence of the named word.\n\n"
          "cat 3 box ship 8 box\nFind: first box\nAnswer:\ncat\n\n"
          "map 4 hat dog 2 hat\nFind: second hat\nAnswer:\ndog\n\n"
          "{data}\nFind: {ordinal} {anchor}\nAnswer:\n")
DIRECT = ("Ignore integers. In the following list, what word comes immediately before the {ordinal} occurrence "
          "of {anchor}? Give only that word.\n\n{data}\nAnswer:\n")
PARAPHRASED = ("Among the words below, skip the numbers. Look for {anchor} the {ordinal} time it appears. "
               "Which word was just to its left?\n{data}\nAnswer:\n")


def pattern(template):
    fields = {"data": r"(?P<data>[^\r\n]+)", "ordinal": r"(?P<ordinal>first|second)", "anchor": r"(?P<anchor>[a-z]+)"}
    return re.compile("".join(fields[s[1:-1]] if s.startswith("{") else re.escape(s)
                              for s in re.split(r"(\{\w+\})", template)))


GRAMMARS = tuple(map(pattern, (WORKED, DIRECT, PARAPHRASED)))


@dataclass(frozen=True)
class Request:
    data: str
    ordinal: str
    anchor: str
    start: int

    @property
    def canonical(self):
        return WORKED.format(data=self.data, ordinal=self.ordinal, anchor=self.anchor)

    def relative(self, offset):
        lo, hi = offset
        lo, hi = max(0, lo - self.start), min(len(self.data), hi - self.start)
        return [lo, hi] if lo < hi else None


def parse(prompt):
    for grammar in GRAMMARS:
        match = grammar.fullmatch(prompt)
        if match:
            return Request(**match.groupdict(), start=match.start("data"))
    raise ValueError("Unsupported predecessor request grammar (include the final newline)")


def source_positions(choice, canonical_offsets, request, offsets):
    """Transport only the learned start and contiguous continuation sites."""
    start, tags = choice["source"], choice["tags"]
    if start < 0:
        return []
    if tags[start] != 1:
        raise ValueError("The selected source must be a learned word start")
    canonical = parse(request.canonical)
    spans = [request.relative(offset) for offset in offsets]
    positions = []
    for i in range(start, len(tags)):
        if i > start and tags[i] != 2:
            break
        span = canonical.relative(canonical_offsets[i])
        if span is None or span not in spans:
            raise ValueError("Source piece cannot be remapped to the original request")
        positions.append(spans.index(span))
    if len(set(positions)) != len(positions):
        raise ValueError("Source pieces must have distinct original positions")
    return positions


def bind_sites(tokenizer, prompt, canonical_offsets, choice):
    req = parse(prompt)
    original = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    doc = tokenizer(req.data, add_special_tokens=False, return_offsets_mapping=True)
    positions = source_positions(choice, canonical_offsets, req, original.offset_mapping)
    ranges = [req.relative(original.offset_mapping[i]) for i in positions]
    document_tokens = [[k for k, (a, b) in enumerate(doc.offset_mapping) if a < hi and lo < b]
                       for lo, hi in ranges]
    return dict(prompt=prompt, ids=original.input_ids, offsets=original.offset_mapping,
                document=req.data, document_sha256=sha256(req.data.encode()).hexdigest(),
                document_start=req.start, anchor=req.anchor, ordinal=req.ordinal,
                positions=positions, source_char_ranges=ranges, source_document_tokens=document_tokens)
