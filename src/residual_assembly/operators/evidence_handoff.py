"""Carry selected source sites into the quotation writer's ordered_spans port."""

from collections.abc import Mapping
from hashlib import sha256
import unicodedata

from ..language.operators.evidence import DOCUMENT_COORDINATES


def _array(value, name):
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be an array")
    return value


def _range(pair, size, name):
    if (not isinstance(pair, (list, tuple)) or len(pair) != 2
            or not all(type(i) is int for i in pair) or not 0 <= pair[0] < pair[1] <= size):
        raise ValueError(f"Invalid half-open {name} range {pair!r} for document length {size}")
    return tuple(pair)


def _reference(start, end, offsets):
    indices = [i for i, (lo, hi) in enumerate(offsets) if lo < end and start < hi]
    return {"start": start, "end": end, "token_indices": indices}


def _matches_citation(value, expected):
    if isinstance(expected, list):
        return (isinstance(value, (list, tuple)) and len(value) == len(expected)
                and all(_matches_citation(item, ref) for item, ref in zip(value, expected)))
    return type(value) is type(expected) and value == expected


def _validate_coverage(doc, offsets):
    """Catch clipped encodings while allowing the fast tokenizer's NFC contractions."""
    end = 0
    gaps = []
    for start, stop in offsets:
        if end < start:
            gaps.append((end, start))
        end = stop
    if end < len(doc):
        gaps.append((end, len(doc)))
    if not gaps:
        return
    error = "Token offsets do not cover the original document"
    if unicodedata.is_normalized("NFC", doc) or gaps[0][0] == 0:
        raise ValueError(error)

    # The NFC tokenizer can map a composed character to only its first input
    # point, e.g. e + acute or a Hangul jamo sequence. A contraction can explain
    # gaps only inside its own normalization segment. Preserve the original text.
    missing = bytearray(len(doc))
    for start, stop in gaps:
        missing[start:stop] = bytes([1]) * (stop - start)
    start = 0
    for stop in range(1, len(doc) + 1):
        if stop < len(doc):
            char = doc[stop]
            if unicodedata.combining(char):
                continue
            left = unicodedata.normalize("NFC", doc[start:stop])
            if unicodedata.normalize("NFC", left + char) != left + unicodedata.normalize("NFC", char):
                continue  # Composition can also cross two starters (e.g. Hangul).
        skipped = missing.count(1, start, stop)
        if skipped:
            segment = doc[start:stop]
            nfc = unicodedata.normalize("NFC", segment)
            compositions = len(unicodedata.normalize("NFD", segment)) - len(nfc)
            if missing[start] or nfc == segment or skipped > compositions:
                raise ValueError(error)
        start = stop


def document_candidates(request):
    """Validate the source identity and candidate ranges before addressing it."""
    if not isinstance(request, Mapping) or not isinstance(request.get("document"), str):
        raise ValueError("Expected the original request with document text")
    doc = request["document"]
    doc_id = request.get("doc_id")
    if not isinstance(doc_id, str) or not doc_id:
        raise ValueError("Expected a source doc_id")
    candidates = []
    for pair in _array(request.get("candidates"), "candidates"):
        if isinstance(pair, Mapping) and pair.keys() == {"start", "end"}:
            pair = (pair["start"], pair["end"])
        candidates.append(_range(pair, len(doc), "candidate"))
    return candidates


def selected_sentence_handoff(request, ordered_roles, selections, encoding):
    """Slice accepted sites by absolute code-point offsets in the original document.

    One writer record per role in request order, retaining selection order and
    multiplicity. encoding is the original document's no-special-tokens encoding.
    """
    candidates = document_candidates(request)
    doc, doc_id = request["document"], request["doc_id"]
    digest = sha256(doc.encode("utf-8")).hexdigest()
    roles = list(_array(ordered_roles, "ordered_roles"))
    if any(not isinstance(role, str) or not role for role in roles) or len(roles) != len(set(roles)):
        raise ValueError("ordered_roles must name distinct roles")

    if not isinstance(encoding, Mapping):
        raise ValueError("Expected an original-document encoding")
    ids = _array(encoding.get("input_ids"), "input_ids")
    offsets = [_range(pair, len(doc), "token") for pair in
               _array(encoding.get("offset_mapping"), "offset_mapping")]
    if len(ids) != len(offsets) or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Each token offset needs a nonnegative token ID")
    if any(a > c or b > d for (a, b), (c, d) in zip(offsets, offsets[1:])):
        raise ValueError("Token offsets must follow original document order")
    _validate_coverage(doc, offsets)

    spans = {role: [] for role in roles}
    notes = {role: {} for role in roles}
    witnesses = {role: [] for role in roles}
    for site in _array(selections, "selections"):
        if not isinstance(site, Mapping) or site.get("selected", True) is not True:
            raise ValueError("Expected an accepted source site")
        role = site.get("role")
        if (not isinstance(role, str) or role not in spans or site.get("doc_id", doc_id) != doc_id
                or site.get("document_sha256", digest) != digest):
            raise ValueError("Selection does not belong to this document and role list")
        index = site.get("candidate")
        if type(index) is not int or not 0 <= index < len(candidates):
            raise ValueError(f"Invalid source candidate index {index!r}")
        lo, hi = candidates[index]
        if "candidate_chars" in site and _range(site["candidate_chars"], len(doc), "provenance") != (lo, hi):
            raise ValueError("Selected sentence has different enclosing candidate provenance")
        a, b = _range(site.get("chars"), len(doc), "sentence")
        if not lo <= a < b <= hi:
            raise ValueError("Selected sentence outside its candidate")
        ref = _reference(a, b, offsets)
        indices = ref["token_indices"]
        if not indices:
            raise ValueError("Selected sentence has no source tokens in the supplied encoding")
        text = doc[a:b]
        byte_start = len(doc[:a].encode("utf-8"))
        data = text.encode("utf-8")
        witness = dict(doc_id=doc_id, document_sha256=digest, role=role, candidate=index,
                       candidate_chars=[lo, hi], chars=[a, b], text=text,
                       utf8_bytes=[byte_start, byte_start + len(data)], text_sha256=sha256(data).hexdigest(),
                       token_indices=indices, token_ids=[ids[i] for i in indices],
                       token_offsets=[list(offsets[i]) for i in indices])
        for name in ("text", "text_sha256", "utf8_bytes", "token_indices", "token_ids", "token_offsets"):
            if name in site and not _matches_citation(site[name], witness[name]):
                raise ValueError(f"Selected {name} disagrees with the original document citation")
        for name in ("owner", "margin", "other_margin", "cutoff", "reason"):
            if name in site:
                witness[name] = site[name]
        spans[role].append(ref)
        witnesses[role].append(witness)
        if index not in notes[role]:
            notes[role][index] = _reference(lo, hi, offsets)

    return dict(doc_id=doc_id, document_sha256=digest,
                coordinates=DOCUMENT_COORDINATES,
                ordered_roles=roles, ordered_spans=[dict(role=r, ranges=spans[r]) for r in roles],
                witnesses=[w for r in roles for w in witnesses[r]],
                whole_note_spans=[dict(role=r, ranges=list(notes[r].values())) for r in roles])
