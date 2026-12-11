"""Generate and parse one search field. The caller owns bindings and read history."""

import re

from .search_prompts import InvalidField, parse_field, scorer_prompts, stage_prompt


def _value_span(source, value):
    """Locate an unambiguous generated phrase in original source character offsets."""
    matches = re.finditer(r"(?=(" + re.escape(value) + r"))", source, re.IGNORECASE)
    first = next(matches, None)
    if first is not None and next(matches, None) is None:
        return list(first.span(1))
    return None


def render(template, lookup):
    """Substitute each compiler-validated placeholder once, with the literal scalar."""
    return re.sub(r"\{(\w+)\}", lambda match: lookup(match[1])["value"], template)


def _field(event, emission, packet):
    if not isinstance(emission, dict) or not all(
        isinstance(emission.get(key), str) for key in ("raw_text", "first_raw")
    ):
        raise ValueError("Expected native search emission with raw_text and first_raw strings")
    event.update(emission)
    notes = packet["notes"] if event["op"] == "read" else None
    try:
        if notes is not None:
            # The address decision precedes value generation. Keep its source even on parse failure.
            label = emission["first_raw"].strip()
            if "selection" in emission:
                selection = emission["selection"]
                selected = label if label in notes else None
                if not isinstance(selection, dict) or selection.get("address") != selected:
                    raise ValueError("Native search selection disagrees with the emitted address token")
            if label in notes:
                if label not in event["eligible"]:
                    raise InvalidField("ineligible_generated_note_label")
                event.update(selected_address=label, source_text=notes[label])
        value, address = parse_field(emission["raw_text"], emission["first_raw"], notes)
    except InvalidField as error:
        event.update(status="invalid", reason=str(error))
        return None

    source = packet["question"] if address is None else notes[address]
    artifact = dict(name=event["name"], value=value, address=address, source_text=source,
                    value_span=_value_span(source, value))
    event.update(artifact, status="ok")
    return artifact


def ground_field(native, packet, event):
    event["prompt"] = stage_prompt(packet["question"], event["question"])
    return _field(event, native.ground(event["prompt"]), packet)


def read_field(native, packet, event, facts, eligible):
    question, notes = packet["question"], packet["notes"]
    prompt = stage_prompt(question, event["question"], facts, notes)
    event.update(prompt=prompt, eligible=eligible, selected_address=None)
    if not eligible:
        event.update(status="empty", reason="empty_candidate_pool")
        return None

    scorer = None
    if event["mode"] == "relation":
        bindings = {fact["name"]: fact for fact in facts}
        key = render(event["key"], bindings.__getitem__)
        event["relation_key"] = key
        scorer = scorer_prompts(question, facts, key, {label: notes[label] for label in eligible})
    options = {"value_limit": event["value_limit"]} if "value_limit" in event else {}
    emission = native.read(prompt, notes, event["mode"], eligible, scorer, **options)
    return _field(event, emission, packet)
