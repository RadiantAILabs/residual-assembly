"""Host projection of counterbalanced sentence reads from the calibrated source reader."""

import math
import re
import unicodedata
from hashlib import sha256


_OTHER_ROLE = {"status": "weekday", "weekday": "status"}
_SENTENCE = re.compile(r"[^.!?]+(?:[.!?]+|$)")


def _signed_margin(raw):
    first, reverse = (arm["logits"] for arm in raw)
    a, b = first["A"], first["B"]
    reverse_a, reverse_b = reverse["A"], reverse["B"]
    if not all(math.isfinite(x) for x in (a, b, reverse_a, reverse_b)):
        raise ValueError("nonfinite sentence logit")
    margin = ((a - b) + (reverse_b - reverse_a)) / 2
    if not math.isfinite(margin):
        raise ValueError("nonfinite sentence margin")
    return margin


def _decision(role, margin, other_margin, cutoff):
    if margin < other_margin:
        return False, "competing_role"
    if margin > cutoff:
        return True, "above_cutoff"
    if margin == cutoff:
        if role == "status":
            return True, "status_cutoff_tie"
        return False, "strict_cutoff_tie"
    return False, "below_cutoff"


def _named_sentences(note, start, name):
    """Reconstruct the installed observer's eligible, trimmed document coordinates."""
    for match in _SENTENCE.finditer(note):
        text = match.group()
        if name.search(text):
            left = start + match.start() + len(text) - len(text.lstrip())
            yield [left, left + len(text.strip())]


def _char_pair(value, size):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(type(i) is not int for i in value) or not 0 <= value[0] < value[1] <= size):
        raise ValueError(f"invalid original character range {value!r} for document length {size}")
    return tuple(value)


def _candidate_pairs(public, size):
    pairs = []
    if not isinstance(public["candidates"], (list, tuple)):
        raise ValueError("expected an array of candidate ranges")
    for value in public["candidates"]:
        if isinstance(value, dict) and value.keys() == {"start", "end"}:
            value = (value["start"], value["end"])
        pairs.append(_char_pair(value, size))
    return pairs


def _check_citation(citation, expected, document, token_limit):
    start, end = _char_pair(citation["chars"], len(document))
    if (start, end) != tuple(expected) or citation["text"] != document[start:end]:
        raise ValueError("misaligned original character citation")
    indices = citation["token_indices"]
    if (not isinstance(indices, (list, tuple)) or not indices
            or any(type(i) is not int or not 0 <= i < token_limit for i in indices)
            or any(i >= j for i, j in zip(indices, indices[1:]))):
        raise ValueError("invalid original token indices")


def _read_sites(document, candidates, observation, subject):
    name = re.compile(r"(?<!\w)" + re.escape(subject) + r"(?!\w)", re.IGNORECASE)
    # Each no-special-tokens byte-BPE piece consumes at least one normalized byte.
    # Token indices need not fit within Python's character count.
    token_limit = len(unicodedata.normalize("NFC", document).encode("utf-8"))
    sites = []
    for i, (bounds, site) in enumerate(zip(candidates, observation["sites"], strict=True)):
        start, end = bounds
        original = site["original"]
        if type(site["candidate"]) is not int or site["candidate"] != i:
            raise ValueError("misaligned original candidate")
        _check_citation(original, bounds, document, token_limit)
        parent_indices = set(original["token_indices"])
        reads = []
        expected = _named_sentences(document[start:end], start, name)
        for chars, sentence in zip(expected, site["sentences"], strict=True):
            _check_citation(sentence, chars, document, token_limit)
            if not parent_indices.issuperset(sentence["token_indices"]):
                raise ValueError("sentence token indices outside original candidate")
            margins = {role: _signed_margin(sentence["native"][role]["raw"]) for role in _OTHER_ROLE}
            reads.append((sentence, margins))
        sites.append((site, reads))
    return sites


def _project_role(role, subject, sites, cutoff, identity):
    if not math.isfinite(cutoff):
        raise ValueError("nonfinite role cutoff")
    spans, value_codes, best_codes, decisions = [], [], [], []
    other = _OTHER_ROLE[role]
    for site, reads in sites:
        selected_chars = []
        for sentence, margins in reads:
            selected, reason = _decision(role, margins[role], margins[other], cutoff)
            decisions.append(dict(**identity, role=role, owner=subject, candidate=site["candidate"],
                                  candidate_chars=list(site["original"]["chars"]),
                                  chars=sentence["chars"], text=sentence["text"],
                                  token_indices=sentence["token_indices"], margin=margins[role],
                                  other_margin=margins[other], cutoff=cutoff, selected=selected,
                                  reason=reason))
            if selected:
                selected_chars.append(sentence["chars"])
        if selected_chars:
            spans.append(dict(candidate_index=site["candidate"], **site["original"],
                              used_sentence_chars=selected_chars))
            value = site["values"][role]
            value_codes.append(value["best_present_code"])
            best_codes.append(value["best_code"])

    state = "supported"
    if not spans:
        state = "missing"
    elif "conflict" in best_codes or len(set(value_codes)) > 1:
        state = "conflict"
    evidence = dict(role=role, spans=spans, state=state, value_codes=value_codes, best_codes=best_codes)
    return evidence, decisions


def project_evidence(request, operand, observation, mode, cutoffs):
    """Project a resolved native observation at the installed read_bound projector port.

    The normalized native prompts depend on the document, candidate ranges and
    subject. Request order comes from the active operand. Each status cutoff
    tie that survives the same-sentence role veto retains its exact signed score.
    """
    subject = operand["downstream"]["subject"]
    roles = operand["downstream"]["ordered_roles"]
    if mode != "calibrated" or not subject or not roles or sorted(roles) != ["status", "weekday"]:
        raise ValueError("calibrated projection requires a resolved subject and both roles")
    document = request["document"]
    if not isinstance(document, str) or not isinstance(request["doc_id"], str) or not request["doc_id"]:
        raise ValueError("expected original document text and doc_id")
    candidates = _candidate_pairs(request, len(document))
    # Ordinary Python equality otherwise equates boolean or float coordinates
    # in a detached operand or observation with the active request's integers.
    if (operand["public"] != request or observation["subject"] != subject or
            any(observation["public"][k] != request[k] for k in ("doc_id", "document")) or
            _candidate_pairs(operand["public"], len(document)) != candidates or
            _candidate_pairs(observation["public"], len(document)) != candidates):
        raise ValueError("misaligned source observation or operand")

    identity = dict(doc_id=request["doc_id"], document_sha256=sha256(document.encode("utf-8")).hexdigest())
    sites = _read_sites(document, candidates, observation, subject)
    evidence, decisions = [], []
    for role in roles:
        field, witnesses = _project_role(role, subject, sites, cutoffs[role], identity)
        evidence.append(field)
        decisions.extend(witnesses)
    return dict(**identity, public=request, question=request["question"], entity=subject,
                ordered_roles=roles, method=observation["method"], mode=mode,
                evidence=evidence, decisions=decisions)
