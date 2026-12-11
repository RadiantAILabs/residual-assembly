"""Type frozen scalar readings and select the producer for a free receiver slot.

The reader generates one stream per selected quotation, then a reducer stream
over those complete readings. Both producers capture the first normalized
state passed to the LM head. The host may select a producer only when its
first greedy token spells the supported code. The receiver decodes freely.
"""

from collections.abc import Mapping
from hashlib import sha256
import re


# Scalar codes from delivery.VALUES and field names used in the frozen prompts.
_VALUES = {
    "weekday": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
    "status": ("approved", "pending"),
}
_CODES = {value.lower(): value for values in _VALUES.values() for value in values}
_MARKERS = ("unknown", "conflict")
_LABELS = {
    "weekday": "weekday", "review weekday": "weekday", "next review weekday": "weekday",
    "status": "status", "final status": "status", "final permission": "status",
    "final authorization status": "status",
}


def _line(role, stream):
    """Read one complete scalar after the adapter has checked its native job."""
    if not isinstance(stream, Mapping) or stream.get("role") != role:
        raise ValueError("missing_or_misrouted_stream")
    text = stream.get("text")
    ids = stream.get("token_ids")
    trace = stream.get("greedy_trace")
    first = stream.get("first_decision")
    if not isinstance(ids, list) or not ids or any(type(token) is not int or token < 0 for token in ids):
        raise ValueError("invalid_native_stream")
    if not isinstance(trace, list) or len(trace) != len(ids):
        raise ValueError("invalid_native_stream")
    for step, token in zip(trace, ids):
        if not isinstance(step, Mapping) or type(step.get("winner")) is not int or step["winner"] != token:
            raise ValueError("invalid_native_stream")
    if not isinstance(first, Mapping) or type(first.get("winner_id")) is not int or first["winner_id"] != ids[0]:
        raise ValueError("invalid_native_stream")
    winner = first.get("winner")
    if not isinstance(winner, str) or not winner or not isinstance(text, str) or not text.startswith(winner):
        raise ValueError("invalid_native_stream")

    if stream.get("stop") == "newline":
        line, newline, tail = text.partition("\n")
        if newline and not tail.strip():
            return line.strip()
    if stream.get("stop") == "eos" and text.endswith("<|endoftext|>") and "\n" not in text:
        return text.removesuffix("<|endoftext|>").strip()
    raise ValueError("incomplete_native_stream")


def _quote_value(role, line):
    """Parse complete code clauses. A label constrains the type of its code."""
    clauses = re.split(r"[,;|]", line)
    focal = set()
    for clause in clauses:
        label, colon, word = clause.partition(":")
        if colon:
            owner = _LABELS.get(label.strip().lower())
            if owner is None:
                raise ValueError("invalid_quote")
        else:
            owner, word = None, clause
        word = word.strip().lower()
        if word in _MARKERS:
            # The scalar cue types a lone marker. A shared marker in mixed
            # output needs a label to distinguish absence/conflict by role.
            if owner is None and len(clauses) > 1:
                raise ValueError("ambiguous_quote_marker")
            if owner in (None, role):
                focal.add(word)
        else:
            code = _CODES.get(word)
            if code is None or (owner is not None and code not in _VALUES[owner]):
                raise ValueError("invalid_quote")
            if code in _VALUES[role]:
                focal.add(code)
    if not focal:
        raise ValueError("wrong_role_quote")
    if "conflict" in focal or len(focal) != 1:
        raise ValueError("conflicting_quotes")
    return focal.pop()


def _donor(kind, index, stream, value):
    # The captured state belongs to the first full-vocabulary argmax.
    winner = stream["first_decision"]["winner"].lstrip(" ")
    digest = stream.get("state_sha256")
    if winner.lower() != value.lower():
        return None
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        return None
    return dict(kind=kind, index=index, state_sha256=digest, first_token_id=stream["token_ids"][0])


def reconcile_field(role, quotes, field):
    """Return a JSON decision for one role's ordered native quotes and reducer.

    Caller checks quote coverage and effective job identity before entry.
    An explicit empty list is an observed empty selection. Only a complete
    native unknown over empty or unknown-only readings produces an unknown.
    Malformed, conflicting or unsupported evidence abstains.
    """
    if not isinstance(role, str) or role not in _VALUES:
        raise ValueError(f"unsupported evidence field {role!r}")
    result = dict(role=role, state="abstain", value=None, reason=None, donor=None)
    try:
        if not isinstance(quotes, (list, tuple)):
            raise ValueError("missing_quote_list")
        values = [_quote_value(role, _line(role, stream)) for stream in quotes]
        known = set(values) - {"unknown"}
        if len(known) > 1:
            raise ValueError("conflicting_quotes")
        supported = next(iter(known), "unknown")

        raw = _line(role, field).lower()
        reduced = _CODES.get(raw, raw)
        if reduced == supported:
            donor = _donor("field", None, field, supported)
            reason = "native_reconciliation"
        elif reduced in _CODES.values() and reduced not in _VALUES[role] and known:
            # Only a wrong-type reduction permits recovery. Duplicate readings
            # of one value can supply any one matching donor.
            donor = None
            for index, (value, stream) in enumerate(zip(values, quotes)):
                if value == supported:
                    donor = _donor("quote", index, stream, value)
                    if donor is not None:
                        break
            reason = "recovered_from_typed_quote"
        else:
            raise ValueError("unsupported_reconciliation")
        if donor is None:
            raise ValueError("no_matching_first_state")
        state = "unknown" if supported == "unknown" else "value"
        result.update(state=state, value=supported, reason=reason, donor=donor)
    except ValueError as exc:
        result["reason"] = str(exc)
    return result


def verify_field_donor(decision, stream, payload):
    """Verify the selected producer and actual BF16 bytes before intervention.

    The runner checks tokenizer/job replay, tensor shape/dtype and the receiver
    receipt. Cached scalar text alone cannot materialize a missing vector.
    """
    if not isinstance(decision, Mapping):
        raise ValueError("no typed donor selected")
    role = decision.get("role")
    value = decision.get("value")
    selected = decision.get("donor")
    if (not isinstance(role, str) or role not in _VALUES or value not in (*_VALUES[role], "unknown")
            or decision.get("state") != ("unknown" if value == "unknown" else "value")
            or not isinstance(selected, Mapping)):
        raise ValueError("no typed donor selected")
    line = _line(role, stream)
    kind, index = selected.get("kind"), selected.get("index")
    if kind == "field" and index is None:
        supported = line.lower() == value.lower()
    elif kind == "quote" and type(index) is int and index >= 0:
        supported = _quote_value(role, line) == value
    else:
        raise ValueError("invalid donor source")
    if not supported or _donor(kind, index, stream, value) != selected:
        raise ValueError("selected donor does not match native producer")
    if not isinstance(payload, bytes) or not payload or len(payload) % 2:
        raise ValueError("expected contiguous BF16 payload bytes")
    if sha256(payload).hexdigest() != selected["state_sha256"]:
        raise ValueError("donor payload hash mismatch")
